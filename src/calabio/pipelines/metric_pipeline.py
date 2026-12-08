"""High-level pipelines for Ricci-flat metric fitting on CICYs and the tetraquadric."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from calabio.geometry.cicy import tetraquadric
from calabio.geometry.sampling import make_points
from calabio.metrics.ansatz import Ansatz, MetricDataset, MetricModel
from calabio.metrics.moduli import MANIFOLDS, slope_zero_t
from calabio.metrics.optimizer import diagnostics, export_metric, optimize


def run_cicy_moduli_scan(
    manifold: str = "tian_yau",
    taus: Sequence[float] = (0.5, 0.71, 1.0, 1.41, 2.0),
    train_samples: int = 11000,
    test_samples: int = 3500,
    max_iter: int = 120,
    seed: int = 0,
    output_path: str | Path | None = None,
    verbose: bool = True,
    device: str | None = "auto",
) -> dict[str, Any]:
    """Fit Ricci-flat metrics along a 1-parameter Kahler moduli path on Tian-Yau or Schoen."""
    spec = MANIFOLDS[manifold]
    cy = spec["make"]()
    rng = np.random.default_rng(seed)

    t0 = time.time()
    train_pts = make_points(cy, manifold, train_samples, rng)
    test_pts = make_points(cy, manifold, test_samples, rng)
    ans = Ansatz(cy, spec["mixed"], spec["factor"], train_pts)
    if verbose:
        print(
            f"{cy.name}: ambient {cy.ambient}, degrees {cy.degrees.tolist()}, "
            f"train {len(train_pts['w'])} / test {len(test_pts['w'])} pts, "
            f"ESS {train_pts['ess']:.2f}, max|P| {train_pts['resid']:.1e}",
            flush=True,
        )
        print(
            f"  section dims: mixed {spec['mixed']} -> {ans.mixed.N} "
            f"(of {len(ans.mixed.E)} monomials); factor pieces "
            f"{[p.N for p in ans.factor]};  params {sum(2 * p.N ** 2 for p in ans.pieces) + 1}",
            flush=True,
        )
    train = MetricDataset(ans, train_pts, device=device)
    test = MetricDataset(ans, test_pts, device=device)
    del train_pts, test_pts
    if verbose:
        print(f"  setup {time.time() - t0:.0f}s (device={train.device})", flush=True)

    sorted_taus = sorted(taus)
    centre = int(np.argmin(np.abs(np.log(sorted_taus))))
    order = list(range(centre, len(sorted_taus))) + list(
        range(centre - 1, -1, -1)
    )
    model = MetricModel(ans, device=train.device)
    centre_state = None
    results: dict[float, dict[str, Any]] = {}
    payload: dict[str, Any] = {}
    for i in order:
        tau = float(sorted_taus[i])
        t = spec["path"](tau)
        if i == centre - 1 and centre_state is not None:
            model.load_state_dict(centre_state)
        if verbose:
            print(f"  t = {t}", flush=True)
        hist = optimize(
            model,
            train,
            test,
            t,
            cy,
            max_iter=max_iter if i == centre else max(10, max_iter // 2),
            verbose=verbose,
        )
        if i == centre:
            centre_state = {
                k: v.clone() for k, v in model.state_dict().items()
            }
        d: dict[str, Any] = diagnostics(model, test, t, cy)
        d.update(
            t=t,
            tau=tau,
            history=hist,
            sigma_warmstart=hist[0]["sigma_test"],
        )
        results[tau] = d
        if verbose:
            print(
                f"  => sigma {d['sigma']:.3e} (FS {d['sigma_FS']:.3f}), "
                f"vol MC {d['volume_mc']:.2f} vs kappa {d['volume_exact']:.2f}, "
                f"delta {d['delta']:.3f}, theta {d['theta']:.2f}, "
                f"min eig ratio {d['min_eig_ratio']:.1e}",
                flush=True,
            )
        payload = dict(
            manifold=cy.name,
            ambient=cy.ambient,
            degrees=cy.degrees.tolist(),
            N_mixed=ans.mixed.N,
            N_factor=[p.N for p in ans.factor],
            points=[results[k] for k in sorted(results)],
        )
        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with out_file.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=1)
    return payload


def run_tetraquadric_metrics(
    taus: Sequence[float] = (1.0, 1.44, 0.6),
    train_samples: int = 50000,
    test_samples: int = 15000,
    integ_samples: int = 60000,
    mixed_deg: Sequence[int] = (1, 3, 3, 1),
    factor_deg: Sequence[int] = (2, 2, 2, 2),
    max_iter_first: int = 80,
    max_iter_cont: int = 50,
    seed: int = 0,
    output_dir: str | Path = ".",
    verbose: bool = True,
    device: str | None = "auto",
) -> list[dict[str, Any]]:
    """Fit Ricci-flat metrics on the tetraquadric along the slope-zero curve and export ``g_tau*.npy``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cy = tetraquadric()
    rng = np.random.default_rng(seed)
    t0 = time.time()
    train_pts = make_points(cy, "tetraquadric", train_samples, rng)
    test_pts = make_points(cy, "tetraquadric", test_samples, rng)
    integ = make_points(
        cy, "tetraquadric", integ_samples, rng, holomorphic=True
    )
    np.savez(
        out_dir / "integ_points.npz",
        **{k: v for k, v in integ.items() if isinstance(v, np.ndarray)},
    )
    ans = Ansatz(cy, mixed_deg, factor_deg, train_pts)
    train = MetricDataset(ans, train_pts, device=device)
    test = MetricDataset(ans, test_pts, device=device)
    if verbose:
        print(
            f"sections: mixed {ans.mixed.N}, factor {[p.N for p in ans.factor]}, "
            f"train {len(train_pts['w'])}, ESS {train_pts['ess']:.2f}, "
            f"setup {time.time() - t0:.0f}s (device={train.device})",
            flush=True,
        )
    del train_pts, test_pts

    model = MetricModel(ans, device=train.device)
    centre = None
    summary: list[dict[str, Any]] = []
    for i, tau in enumerate(taus):
        t = slope_zero_t(tau)
        # Warm-start from centre (first point) when stepping to the opposite side (e.g. tau < 1 after tau > 1)
        if i > 1 and centre is not None and (tau - taus[0]) * (taus[i - 1] - taus[0]) < 0:
            model.load_state_dict(centre)
        if verbose:
            print(f"tau={tau}: t={np.round(t, 4).tolist()}", flush=True)
        hist = optimize(
            model,
            train,
            test,
            t,
            cy,
            max_iter=max_iter_first if i == 0 else max_iter_cont,
            verbose=verbose,
        )
        if i == 0:
            centre = {k: v.clone() for k, v in model.state_dict().items()}
        d: dict[str, Any] = diagnostics(model, test, t, cy)
        d.update(tau=float(tau), t=t, history=hist)
        g = export_metric(model, ans, t, integ)
        np.save(out_dir / f"g_tau{tau}.npy", g)
        summary.append(d)
        if verbose:
            print(
                f"  sigma {d['sigma']:.3e} (FS {d['sigma_FS']:.3f}), "
                f"vol {d['volume_mc']:.2f}/{d['volume_exact']:.2f}, "
                f"min eig ratio {d['min_eig_ratio']:.1e}",
                flush=True,
            )
        with (out_dir / "metric_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
    return summary


def main_cicy() -> None:
    """CLI entry point for fitting metrics along moduli paths on Tian-Yau or Schoen."""
    ap = argparse.ArgumentParser(description="Fit Ricci-flat metrics along a CICY moduli path.")
    ap.add_argument("--manifold", default="tian_yau", choices=list(MANIFOLDS))
    ap.add_argument("--taus", nargs="+", type=float, default=[0.5, 0.71, 1.0, 1.41, 2.0])
    ap.add_argument("--train-samples", type=int, default=11000)
    ap.add_argument("--test-samples", type=int, default=3500)
    ap.add_argument("--max-iter", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    out = args.output or f"moduli_{args.manifold}.json"
    run_cicy_moduli_scan(
        manifold=args.manifold,
        taus=args.taus,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        max_iter=args.max_iter,
        seed=args.seed,
        output_path=out,
        device=args.device,
    )


def main_tetraquadric() -> None:
    """CLI entry point for Exercise 3: tetraquadric slope-zero Ricci-flat metrics."""
    ap = argparse.ArgumentParser(description="Fit Ricci-flat metrics on the tetraquadric slope-zero curve.")
    ap.add_argument("--taus", nargs="+", type=float, default=[1.0, 1.44, 0.6])
    ap.add_argument("--train-samples", type=int, default=50000)
    ap.add_argument("--test-samples", type=int, default=15000)
    ap.add_argument("--integ-samples", type=int, default=60000)
    ap.add_argument("--max-iter-first", type=int, default=80)
    ap.add_argument("--max-iter-cont", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--output-dir", type=str, default="data/runs")
    args = ap.parse_args()
    run_tetraquadric_metrics(
        taus=args.taus,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        integ_samples=args.integ_samples,
        max_iter_first=args.max_iter_first,
        max_iter_cont=args.max_iter_cont,
        seed=args.seed,
        output_dir=args.output_dir,
        device=args.device,
    )
