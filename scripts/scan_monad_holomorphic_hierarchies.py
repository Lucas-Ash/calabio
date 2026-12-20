#!/usr/bin/env python
"""Holomorphic scan: how hierarchical can the 27^3 couplings of SU(3) monads get?

The Kahler-moduli study (``study_monad_mass_hierarchies.py``) found that, for one bicubic monad, the
generation hierarchy is fixed by the holomorphic couplings ``lambda_IJK``, which depend only on the
complex structure of ``X`` and on the monad map. This script scans those.

For each model (a random CY of the family and a random monad map) it computes:

* the exact couplings ``lambda = kappa l(a_I a_J a_K)`` (``monad_residue_yukawa``);
* the common zeros of the monad map (``monad_map_zeros``), their distance from ``X`` and the share of
  the residue sum carried by the largest zero (a large share means one nearly-singular point dominates
  the couplings, and also makes the Monte Carlo integral heavy-tailed);
* the field metric with the reference bundle metric and ambient forms (``naive``: within jackknife errors
  of the HYM + harmonic normalization in the Kahler study) at ``t = (1, ..., 1)``;
* dominant, random and gradient-optimized Higgs spectra of ``Y = lambda (G^{-1/2})^3``.

Families: ``bicubic`` (``O(1,0)^2 + O(0,1)^2 -> O(2,2)``, ``h^1 = 24``) and ``quintic``
(``O(1)^4 -> O(4)``, ``h^1 = 50``).

Output: ``data/benchmarks/pheno/monad_holomorphic_scan.json``.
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
    monad_map_zeros,
    monad_representatives,
    monad_residue_yukawa,
    nonabelian_field_metric,
    physical_yukawa,
)
from calabio.bundles.definitions import MonadBundle
from calabio.geometry.catalog import bicubic, quintic
from calabio.geometry.cicy import pullback
from calabio.geometry.sampling import make_points
from calabio.operators import Geometry
from calabio.pheno import dominant_higgs_direction, higgs_mass_spectrum, optimize_higgs_hierarchy, random_higgs_spectra

ROOT = Path(__file__).resolve().parents[1]

FAMILIES: dict[str, dict[str, Any]] = {
    "bicubic": dict(make_cy=bicubic, B=[[1, 0], [1, 0], [0, 1], [0, 1]], C=[[2, 2]]),
    "quintic": dict(make_cy=quintic, B=[[1], [1], [1], [1]], C=[[4]]),
}


def _portable(p: Path) -> str:
    """Repository-relative path for the JSON record (keeps committed results machine-independent)."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def log(t0: float, *a: Any) -> None:
    print(f"[{time.perf_counter() - t0:7.0f}s]", *a, flush=True)


def zero_distances(cy: Any, Z: np.ndarray) -> np.ndarray:
    """First-order Fubini-Study distance ``|p| / |grad_T p|`` of ambient points from the hypersurface."""
    Zn = Z.copy()
    for b in cy.blocks:
        Zn[:, b] /= np.linalg.norm(Z[:, b], axis=1)[:, None]
    P, dP = cy.eval(Zn)
    g = dP[:, 0].copy()
    for b in cy.blocks:
        zb = Zn[:, b]
        g[:, b] = g[:, b] - np.sum(g[:, b] * zb, axis=1)[:, None] * zb.conj()
    return np.abs(P[:, 0]) / np.linalg.norm(g, axis=1)


def analyse_model(family: str, cy_seed: int, map_seed: int, args: argparse.Namespace) -> dict[str, Any]:
    spec = FAMILIES[family]
    cy = spec["make_cy"](seed=cy_seed)
    mon = MonadBundle(cy, spec["B"], spec["C"], seed=map_seed, name=f"{family} monad")
    rng = np.random.default_rng(1000 * cy_seed + map_seed)
    pts = make_points(cy, "auto", args.samples, rng, holomorphic=True)
    rep = monad_representatives(mon, pts["Z"], pts["J"], device="cpu")
    nu0, piv, free = rep["nu0"], rep["piv"], rep["free"]
    h = nu0.shape[3]
    res = monad_residue_yukawa(mon, rep["coker_data"])
    zeros = monad_map_zeros(mon, seed=map_seed)
    dist = zero_distances(cy, zeros["Z"]) if zeros["n_zeros"] else np.array([np.nan])
    w = np.abs(zeros["residue_weights"])
    t = np.ones(cy.F)
    geo = Geometry(cy, pts, pullback(cy.fs_G(pts["Z"], t), pts["J"]), t)
    Z_t = torch.from_numpy(pts["Z"]).to(torch.complex128)
    with torch.no_grad():
        H0 = mon.reference_metric_torch(Z_t, piv=torch.from_numpy(piv), free=torch.from_numpy(free), flat_det=True).numpy()
    G = nonabelian_field_metric(geo, nu0, H0)
    lam = res["lambda"]
    Y = physical_yukawa(lam, [G] * 3)
    Y = Y / np.linalg.svd(Y.reshape(-1, h), compute_uv=False)[0]
    sv = np.linalg.svd(Y.reshape(-1, h), compute_uv=False)
    m_dom = higgs_mass_spectrum(Y, dominant_higgs_direction(Y))
    m_rand = random_higgs_spectra(Y, args.n_higgs, seed=map_seed)
    best = optimize_higgs_hierarchy(Y, n_restarts=args.opt_restarts, steps=args.opt_steps, seed=map_seed)
    q = [0.05, 0.5, 0.95]
    return dict(
        family=family,
        cy_seed=cy_seed,
        map_seed=map_seed,
        h1=int(h),
        quotient_dim=res["quotient_dim"],
        singular_gap=float(res["singular_gap"]),
        n_zeros=int(zeros["n_zeros"]),
        expected_zeros=int(zeros["expected"]),
        zero_min_distance=float(np.min(dist)),
        zero_median_distance=float(np.median(dist)),
        residue_top_share=float(np.max(w) / np.sum(w)) if len(w) else float("nan"),
        G_condition=float(np.linalg.cond(G)),
        flattening_sv=(sv / sv[0]).tolist(),
        dominant_log10=[float(np.log10(m_dom[k] / m_dom[0])) for k in (1, 2)],
        dominant_log10_min=float(np.log10(m_dom[-1] / m_dom[0])),
        random_log10_m2_m1_quantiles=np.quantile(np.log10(m_rand[:, 1] / m_rand[:, 0]), q).tolist(),
        random_log10_m3_m1_quantiles=np.quantile(np.log10(m_rand[:, 2] / m_rand[:, 0]), q).tolist(),
        best_log10_m2_m1=best["log10_m2_m1"],
        best_log10_m3_m1=best["log10_m3_m1"],
        best_gap=float(best["score"] / np.log(10.0)),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="*", default=["bicubic", "quintic"], choices=sorted(FAMILIES))
    ap.add_argument("--n-cy", type=int, default=6, help="random complex structures per family")
    ap.add_argument("--n-maps", type=int, default=6, help="random monad maps per complex structure")
    ap.add_argument("--quintic-n-cy", type=int, default=3, help="complex structures for the (slower, h = 50) quintic")
    ap.add_argument("--quintic-n-maps", type=int, default=3)
    ap.add_argument("--samples", type=int, default=1500, help="sampler draws for the field metric")
    ap.add_argument("--n-higgs", type=int, default=1500)
    ap.add_argument("--opt-restarts", type=int, default=8)
    ap.add_argument("--opt-steps", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/pheno/monad_holomorphic_scan.json")
    args = ap.parse_args()
    if args.quick:
        args.n_cy, args.n_maps, args.samples, args.n_higgs, args.opt_restarts, args.opt_steps = 1, 2, 300, 200, 2, 40
        args.quintic_n_cy, args.quintic_n_maps = 1, 2
    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []

    def write() -> None:  # after every model, so that a long scan can be inspected (and is not lost)
        out = dict(
            config={k: (_portable(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            models=rows,
            time_total=time.perf_counter() - t0,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))

    for family in args.families:
        n_cy, n_maps = (args.quintic_n_cy, args.quintic_n_maps) if family == "quintic" else (args.n_cy, args.n_maps)
        for cy_seed in range(n_cy):
            for map_seed in range(n_maps):
                try:
                    r = analyse_model(family, cy_seed + 1, map_seed, args)
                except (ValueError, np.linalg.LinAlgError) as exc:  # a degenerate random model
                    log(t0, f"{family} cy={cy_seed + 1} map={map_seed}: skipped ({exc})")
                    continue
                rows.append(r)
                write()
                log(
                    t0,
                    f"{family} cy={r['cy_seed']} map={r['map_seed']}: zeros {r['n_zeros']}/{r['expected_zeros']} "
                    f"min dist {r['zero_min_distance']:.3f} top share {r['residue_top_share']:.2f} cond(G) {r['G_condition']:.1f} | "
                    f"dominant {r['dominant_log10'][0]:+.2f} {r['dominant_log10'][1]:+.2f} | best {r['best_log10_m2_m1']:+.2f} {r['best_log10_m3_m1']:+.2f}",
                )
    write()
    log(t0, f"wrote {args.out}")


if __name__ == "__main__":
    main()
