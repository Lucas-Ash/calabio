#!/usr/bin/env python
"""Do the monad mass hierarchies depend on how well the HYM metric is fitted?

``study_monad_mass_hierarchies.py`` normalizes the exact ``27^3`` couplings of the bicubic SU(3) monad
with an amortized HYM metric that reduces the HYM residual by only 12-18%. This script trains the same
amortized model in stages (cumulative Adam budgets) and, after each stage, recomputes the physical
Yukawa tensor ``Y = lambda (G^{-1/2})^3`` (HYM metric + harmonic representatives) at three Kahler
classes. If the mass ratios move by much less than their jackknife errors while the residual improves,
the hierarchy conclusions do not depend on the fit quality.

Output: ``data/benchmarks/pheno/hierarchy_hym_robustness.json``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calabio.bundles import (
    monad_representatives,
    monad_residue_yukawa,
    nonabelian_field_metric,
    physical_yukawa,
    solve_harmonic_monad,
)
from calabio.bundles.definitions import bicubic_su3_monad
from calabio.geometry.catalog import bicubic
from calabio.geometry.cicy import pullback
from calabio.geometry.sampling import make_points
from calabio.metrics.amortized import kahler_cone_family
from calabio.metrics.amortized_hym_nonabelian import (
    AmortizedNonAbelianHYMDataset,
    amortized_nonabelian_diagnostics,
    make_conditional_nonabelian_hym,
    train_amortized_nonabelian_hym,
)
from calabio.operators import Geometry
from calabio.pheno import dominant_higgs_direction, higgs_mass_spectrum, optimize_higgs_hierarchy

ROOT = Path(__file__).resolve().parents[1]


def _portable(p: Path) -> str:
    """Repository-relative path for the JSON record (keeps committed results machine-independent)."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def log(t0: float, *a: Any) -> None:
    print(f"[{time.perf_counter() - t0:7.0f}s]", *a, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budgets", type=int, nargs="+", default=[0, 250, 1000, 4000], help="cumulative Adam steps")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.125, 1.0, 8.0])
    ap.add_argument("--anchors", type=int, default=9)
    ap.add_argument("--hym-samples", type=int, default=4000)
    ap.add_argument("--hym-test-samples", type=int, default=400)
    ap.add_argument("--yuk-samples", type=int, default=4000)
    ap.add_argument("--harm-epochs", type=int, default=35)
    ap.add_argument("--harm-lbfgs", type=int, default=20)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--opt-restarts", type=int, default=8)
    ap.add_argument("--opt-steps", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/pheno/hierarchy_hym_robustness.json")
    args = ap.parse_args()
    if args.quick:
        args.budgets, args.taus, args.anchors = [0, 20], [1.0, 8.0], 3
        args.hym_samples, args.hym_test_samples, args.yuk_samples = 150, 60, 300
        args.harm_epochs, args.harm_lbfgs, args.blocks, args.opt_restarts, args.opt_steps = 2, 2, 3, 2, 30
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    cy = bicubic()
    mon = bicubic_su3_monad(cy)
    fam = kahler_cone_family(cy)
    rng = np.random.default_rng(args.seed)

    pts = make_points(cy, "auto", args.yuk_samples, rng, holomorphic=True)
    n = len(pts["w"])
    rep = monad_representatives(mon, pts["Z"], pts["J"], device="cpu")
    nu0, free, piv = rep["nu0"], rep["free"], rep["piv"]
    h = nu0.shape[3]
    lam = monad_residue_yukawa(mon, rep["coker_data"])["lambda"]
    blocks = np.array_split(np.random.default_rng(args.seed + 1).permutation(n), args.blocks)

    anchors = np.geomspace(min(args.taus), max(args.taus), args.anchors)
    train_p = [[1.0, float(x)] for x in anchors]
    eval_p = [[1.0, float(x)] for x in args.taus]
    train = AmortizedNonAbelianHYMDataset(fam, mon, train_p, points=make_points(cy, "auto", args.hym_samples, rng))
    test = AmortizedNonAbelianHYMDataset(fam, mon, eval_p, points=make_points(cy, "auto", args.hym_test_samples, rng))
    model = make_conditional_nonabelian_hym(fam, mon, train_p, hidden=64, depth=3)

    Z_t = torch.from_numpy(pts["Z"]).to(torch.complex128)
    piv_t, free_t = torch.from_numpy(piv), torch.from_numpy(free)
    with torch.no_grad():
        K_t, _, _ = mon.holomorphic_kernel_frame_torch(Z_t, piv=piv_t, free=free_t)
        H0_t = mon.reference_metric_torch(Z_t, piv=piv_t, free=free_t, flat_det=True)
    geos = {tau: Geometry(cy, pts, pullback(cy.fs_G(pts["Z"], np.array(p)), pts["J"]), np.array(p)) for tau, p in zip(args.taus, eval_p)}

    stages: list[dict[str, Any]] = []
    done = 0
    lam_scale: float | None = None
    for budget in args.budgets:
        if budget > done:
            train_amortized_nonabelian_hym(model, train, test, adam_steps=budget - done, batch_size=256, lr=3e-3, huber=0.05,
                                           log_every=max(budget - done, 1), seed=args.seed + budget, verbose=False)
            done = budget
        diag = amortized_nonabelian_diagnostics(model, test)
        stage: dict[str, Any] = dict(adam_steps=done, per_tau=[])
        for i, (tau, p) in enumerate(zip(args.taus, eval_p)):
            geo = geos[tau]
            with torch.no_grad(), model.conditioned(fam.coords(np.array(p))):
                H = model.forward_metric(Z_t, H0_t, K=K_t).numpy()
            sol = solve_harmonic_monad(geo, mon, H, nu0, free, adam_epochs=args.harm_epochs, lbfgs_steps=args.harm_lbfgs,
                                       batch_size=1024, device="cpu", seed=args.seed)
            G = nonabelian_field_metric(geo, sol["nu_harm"], H)
            if lam_scale is None:
                lam_scale = 1.0 / float(np.linalg.svd(physical_yukawa(lam, [G] * 3).reshape(-1, h), compute_uv=False)[0])
            Y = physical_yukawa(lam * lam_scale, [G] * 3)
            m_dom = higgs_mass_spectrum(Y, dominant_higgs_direction(Y))
            best = optimize_higgs_hierarchy(Y, n_restarts=args.opt_restarts, steps=args.opt_steps, seed=args.seed)
            jk = []
            for k in range(args.blocks):
                keep = np.concatenate([b for j, b in enumerate(blocks) if j != k])
                Yk = physical_yukawa(lam * lam_scale, [nonabelian_field_metric(geo, sol["nu_harm"], H, sel=keep)] * 3)
                mk = higgs_mass_spectrum(Yk, dominant_higgs_direction(Yk))
                jk.append(np.log10(mk[1:3] / mk[0]))
            jk_a = np.asarray(jk)
            se = np.sqrt((args.blocks - 1) / args.blocks * np.sum((jk_a - jk_a.mean(0)) ** 2, axis=0))
            row = dict(
                tau=tau,
                hym_rel_residual=float(diag[i]["sigma_hym_curv"] / diag[i]["sigma_hym_curv_ref"]),
                dominant_log10=[float(np.log10(m_dom[k] / m_dom[0])) for k in (1, 2)],
                dominant_log10_se=se.tolist(),
                best_log10=[best["log10_m2_m1"], best["log10_m3_m1"]],
                G_condition=float(np.linalg.cond(G)),
            )
            stage["per_tau"].append(row)
            log(t0, f"steps={done:5d} tau={tau:6.3f}: HYM rel {row['hym_rel_residual']:.3f} | dominant {row['dominant_log10'][0]:+.3f} "
                    f"{row['dominant_log10'][1]:+.3f} (+-{se[0]:.3f}, {se[1]:.3f}) | best {row['best_log10'][0]:+.3f} {row['best_log10'][1]:+.3f}")
        stages.append(stage)
    # largest shift of each observable between the first (H_0) and last stage, in units of its jackknife error
    shifts = []
    for i, tau in enumerate(args.taus):
        a, b = stages[0]["per_tau"][i], stages[-1]["per_tau"][i]
        d = np.abs(np.subtract(b["dominant_log10"], a["dominant_log10"]))
        shifts.append(dict(tau=tau, dominant_shift=d.tolist(), dominant_shift_over_se=(d / np.maximum(b["dominant_log10_se"], 1e-12)).tolist(),
                           best_shift=np.abs(np.subtract(b["best_log10"], a["best_log10"])).tolist(),
                           residual_first=a["hym_rel_residual"], residual_last=b["hym_rel_residual"]))
    out = dict(config={k: (_portable(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, h1=int(h), n_points=int(n),
               stages=stages, shifts=shifts, time_total=time.perf_counter() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(t0, f"wrote {args.out}")


if __name__ == "__main__":
    main()
