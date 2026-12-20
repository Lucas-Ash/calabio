#!/usr/bin/env python
"""Swampland Distance Conjecture tests near the conifold point of the (mirror) quintic.

The one-parameter Dwork family ``sum z_i^5 - 5 psi prod z_i`` has a conifold point at ``psi = 1``
and the large-complex-structure (LCS) point at ``psi -> infinity``. The SDC predicts an infinite tower
of states becoming exponentially light, ``m ~ exp(-lambda d)``, only at infinite distance in moduli
space; at finite distance only finitely many states may become massless.

This script uses the exact, instanton-complete periods of :mod:`calabio.metrics.periods` (Frobenius
series + Picard-Fuchs continuation, integral basis fixed by the Gamma class and confirmed by the
numerical conifold monodromy) and the learned Ricci-flat metrics near the conifold to measure:

1. the exact Weil-Petersson metric ``g(psi)``, its ``log(1/|psi-1|)`` divergence (coefficient
   predicted by the vanishing period: ``|F_0'(1)|^2 / (pi e^{-K(1)})``) and its Gaussian curvature;
2. the proper distance to the conifold from both sides (finite) versus the distance to LCS (infinite,
   ``d ~ sqrt(3/2) log Im t``);
3. BPS masses in Planck units ``m = e^{K/2} |Z|``: the conifold state ``Z = F_0`` (a single
   hypermultiplet, vanishing linearly at finite distance) and the D0-type tower ``Z = n X^0``
   (exponentially light at LCS with rate ``sqrt(3/2)``, above the sharpened bound ``1/sqrt(2)``);
4. a Monte Carlo check of the codebase's ``int |Omega|^2`` against the exact ``e^{-K}`` on both sides
   of the conifold;
5. internal geometry versus distance: tip curvature ``|Rm|`` of the learned Ricci-flat metric (from
   ``data/benchmarks/conifold/conifold_scan.json``) and the volume-normalized first Laplacian
   eigenvalue ``lambda_1`` (the geometric KK scale) of the same metrics
   (``data/models/conifold/*.pt``), which stays finite as the curvature diverges.

Output: ``data/benchmarks/conifold/sdc_conifold.json``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calabio.geometry.catalog import fermat_quintic
from calabio.geometry.cicy import pullback
from calabio.geometry.sampling import make_points
from calabio.metrics.periods import (
    dwork_conifold_monodromy,
    dwork_kahler_potential,
    dwork_wp_curvature,
    dwork_wp_distance,
    dwork_wp_metric,
)

ROOT = Path(__file__).resolve().parents[1]


def _portable(p: Path) -> str:
    """Repository-relative path for the JSON record (keeps committed results machine-independent)."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)
SQRT32 = float(np.sqrt(1.5))


def log(t0: float, *a: Any) -> None:
    print(f"[{time.perf_counter() - t0:7.1f}s]", *a, flush=True)


def _cumulative_distance(v: np.ndarray, side: float) -> np.ndarray:
    """Distance to the conifold for ``psi = 1 + side e^v`` on an increasing grid ``v``.

    Trapezoid in ``v`` (``dpsi = e^v dv``) plus the analytic tail below the first node, where
    ``sqrt(2 g) ~ sqrt(2 (A log(1/x) + B))``.
    """
    psi = 1.0 + side * np.exp(v)
    g = dwork_wp_metric(psi)["g_wp"]
    f = np.sqrt(2.0 * g) * np.exp(v)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(v))])
    x0 = float(np.exp(v[0]))
    tail = x0 * np.sqrt(2.0 * g[0]) * (1.0 + 1.0 / (2.0 * np.log(1.0 / x0)))  # int_0^x0 sqrt(log 1/x) dx
    return cum + tail


def _slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    A = np.stack([x, np.ones_like(x)], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    s2 = float(r @ r) / max(len(x) - 2, 1)
    return float(coef[0]), float(np.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-grid", type=int, default=240, help="log-spaced points per side of the conifold")
    ap.add_argument("--n-curv", type=int, default=36, help="curvature evaluations per side")
    ap.add_argument("--mc-psi", type=float, nargs="*", default=[0.5, 0.8, 0.95, 0.99, 0.999, 1.001, 1.01, 1.05, 1.2, 2.0, 5.0])
    ap.add_argument("--mc-samples", type=int, default=20000)
    ap.add_argument("--conifold-scan", type=Path, default=ROOT / "data/benchmarks/conifold/conifold_scan.json")
    ap.add_argument("--models", type=Path, default=ROOT / "data/models/conifold")
    ap.add_argument("--kk-samples", type=int, default=10000, help="Crofton lines (5 points each) for the KK spectrum")
    ap.add_argument("--kk-basis", type=int, default=2, help="TensorBasis degree for the Laplacian")
    ap.add_argument("--kk-blocks", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/conifold/sdc_conifold.json")
    args = ap.parse_args()
    if args.quick:
        args.n_grid, args.n_curv, args.mc_psi, args.mc_samples, args.kk_samples, args.kk_basis = 60, 8, [0.9, 1.1, 2.0], 2000, 600, 1
    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    out: dict[str, Any] = dict(config={k: (_portable(v) if isinstance(v, Path) else v) for k, v in vars(args).items()})

    # ---------------- 1. exact periods: monodromy, metric, masses ----------------
    mono = dwork_conifold_monodromy()
    out["monodromy"] = dict(
        N_singular_values=mono["N_singular_values"].tolist(),
        vanishing_vs_F0_rel_mismatch=mono["rel_mismatch"],
    )
    log(t0, f"conifold monodromy: rank-1 N (sv {mono['N_singular_values'][:2]}), vanishing period = F_0 to {mono['rel_mismatch']:.1e}")

    v_lcs = np.linspace(np.log(1e-6), np.log(1e4), args.n_grid)
    v_gep = np.linspace(np.log(1e-6), np.log(0.95), args.n_grid)
    sides: dict[str, Any] = {}
    for name, v, sgn in (("lcs_side", v_lcs, 1.0), ("gepner_side", v_gep, -1.0)):
        psi = 1.0 + sgn * np.exp(v)
        P = dwork_wp_metric(psi)
        dist = _cumulative_distance(v, sgn)
        sides[name] = dict(
            psi=psi.tolist(),
            one_minus_psi_abs=np.exp(v).tolist(),
            e_minus_K=P["e_minus_K"].tolist(),
            g_wp=P["g_wp"].tolist(),
            m_D6=P["m_D6"].tolist(),
            m_D0=P["m_D0"].tolist(),
            im_t=np.imag(P["t"]).tolist() if name == "lcs_side" else None,
            distance_to_conifold=dist.tolist(),
        )
        log(t0, f"{name}: {len(psi)} points, distance to conifold at the far end {dist[-1]:.4f}")
    out.update(sides)

    # quadrature cross-check of the cumulative distance
    chk = {}
    for p in (1.2, 2.0, 0.5):
        chk[str(p)] = dict(
            quad=dwork_wp_distance(1.0, p),
            grid=float(np.interp(abs(p - 1.0), sides["lcs_side" if p > 1 else "gepner_side"]["one_minus_psi_abs"],
                                 sides["lcs_side" if p > 1 else "gepner_side"]["distance_to_conifold"])),
        )
    out["distance_checks"] = chk
    log(t0, "distance to conifold (quad vs grid): " + ", ".join(f"psi={k}: {v['quad']:.5f}/{v['grid']:.5f}" for k, v in chk.items()))

    # conifold log coefficient: g ~ A log(1/|psi-1|) + B
    near = dwork_wp_metric([1.0 + 1e-8])
    from calabio.metrics.periods import integral_periods

    dF0 = integral_periods(near["dw"])["F0"][0]
    A_pred = float(abs(dF0) ** 2 / (np.pi * near["e_minus_K"][0]))
    fits: dict[str, Any] = dict(A_pred=A_pred, e_minus_K_conifold=float(near["e_minus_K"][0]), dF0_dpsi_conifold=abs(dF0))
    for name in ("lcs_side", "gepner_side"):
        x = np.asarray(sides[name]["one_minus_psi_abs"])
        sel = x < 1e-3
        A_fit, A_err = _slope(np.log(1.0 / x[sel]), np.asarray(sides[name]["g_wp"])[sel])
        p_m, p_err = _slope(np.log(x[sel]), np.log(np.asarray(sides[name]["m_D6"])[sel]))
        fits[name] = dict(A_fit=A_fit, A_err=A_err, mD6_exponent=p_m, mD6_exponent_err=p_err)
    log(t0, f"g_WP ~ A log(1/|psi-1|): A_pred = {A_pred:.5f}, LCS side {fits['lcs_side']['A_fit']:.5f}, Gepner side {fits['gepner_side']['A_fit']:.5f}; "
            f"m_D6 ~ |psi-1|^{fits['lcs_side']['mD6_exponent']:.4f}")

    # LCS tower: distance from psi_ref = 2 and the exponential rate of the D0 tower
    lc = sides["lcs_side"]
    psi_l = np.asarray(lc["psi"])
    d_l = np.asarray(lc["distance_to_conifold"])
    d_ref = float(np.interp(0.0, np.log10(psi_l - 1.0), d_l))  # distance to conifold at psi = 2 (log10(psi-1) = 0)
    d_from_ref = d_l - d_ref
    big = psi_l > 100.0
    lam_D0, lam_err = _slope(d_from_ref[big], np.log(np.asarray(lc["m_D0"])[big]))
    rate_y, rate_y_err = _slope(np.log(np.asarray(lc["im_t"])[big]), d_from_ref[big])
    fits["lcs"] = dict(
        d_conifold_from_psi2=d_ref,
        D0_tower_rate=-lam_D0,
        D0_tower_rate_err=lam_err,
        predicted_rate=SQRT32,
        sharpened_sdc_bound=float(1.0 / np.sqrt(2.0)),
        d_vs_log_im_t_slope=rate_y,
        d_vs_log_im_t_slope_err=rate_y_err,
    )
    gs = sides["gepner_side"]
    fits["distance_conifold_to_psi_0p05"] = float(gs["distance_to_conifold"][-1])
    log(t0, f"LCS: m_D0 ~ exp(-{-lam_D0:.4f} d) (predicted sqrt(3/2) = {SQRT32:.4f}, bound 1/sqrt2); d ~ {rate_y:.4f} log Im t; "
            f"d(conifold, psi=2) = {d_ref:.4f}")
    out["fits"] = fits

    # curvature
    curv = {}
    for name, xs, sgn in (
        ("lcs_side", np.geomspace(1e-5, 1e3, args.n_curv), 1.0),
        ("gepner_side", np.geomspace(1e-5, 0.9, args.n_curv), -1.0),
    ):
        c = dwork_wp_curvature(1.0 + sgn * xs)
        # conifold asymptotics: g = (A/2) log(1/|w|^2) + B, log|w|^2 harmonic => K_G ~ A^2 / (4 |psi - 1|^2 g^3)
        pred = fits["lcs_side" if sgn > 0 else "gepner_side"]["A_fit"] ** 2 / (4.0 * xs**2 * c["g_wp"] ** 3)
        curv[name] = dict(one_minus_psi_abs=xs.tolist(), gaussian_curvature=c["gaussian_curvature"].tolist(),
                          conifold_asymptote=pred.tolist())
    out["curvature"] = curv
    log(t0, f"WP Gaussian curvature: LCS (psi=1001) {curv['lcs_side']['gaussian_curvature'][-1]:.4f} (-> -2/3), "
            f"near conifold {curv['lcs_side']['gaussian_curvature'][0]:.3g} / {curv['gepner_side']['gaussian_curvature'][0]:.3g}")

    # ---------------- 2. Monte Carlo cross-check of int |Omega|^2 ----------------
    if args.mc_psi:
        E = dwork_kahler_potential(args.mc_psi)["e_minus_K"]
        R, Re = [], []
        for p, e in zip(args.mc_psi, E):
            pts = make_points(fermat_quintic(p), "auto", args.mc_samples, np.random.default_rng(0))
            x = 1.0 / (pts["dpb2"] * pts["Drho"])
            R.append((5 * p) ** 2 * x.mean() / e)
            Re.append((5 * p) ** 2 * x.std(ddof=1) / np.sqrt(len(x)) / e)
        R_a, Re_a = np.asarray(R), np.asarray(Re)
        C = float(np.sum(R_a / Re_a**2) / np.sum(1.0 / Re_a**2))
        out["monte_carlo_check"] = dict(psi=list(args.mc_psi), ratio=R_a.tolist(), ratio_err=Re_a.tolist(), C=C,
                                        chi2=float(np.sum(((R_a - C) / Re_a) ** 2)), dof=len(R_a) - 1)
        log(t0, f"MC |5psi|^2 int|Omega|^2 / e^-K = {C:.4f}, chi2 = {out['monte_carlo_check']['chi2']:.2f} / {len(R_a) - 1}")

    # ---------------- 3. internal geometry: curvature and KK scale ----------------
    gep_x = np.asarray(gs["one_minus_psi_abs"])
    gep_d = np.asarray(gs["distance_to_conifold"])

    def dist_of(psi: float) -> float:
        return float(np.exp(np.interp(np.log(1.0 - psi), np.log(gep_x), np.log(gep_d))))

    internal: dict[str, Any] = {}
    if args.conifold_scan.exists():
        scan = json.loads(args.conifold_scan.read_text())
        recs = scan["records"]
        psis = np.array([r["psi"] for r in recs])
        D = np.array([dist_of(p) for p in psis])
        rm_cy = np.array([r["rm_tip_cy"] for r in recs])
        rm_fs = np.array([r["rm_tip_fs"] for r in recs])
        sl_cy = _slope(np.log(D), np.log(rm_cy))
        sl_fs = _slope(np.log(D), np.log(rm_fs))
        # In the deformation parameter eps ~ (1 - psi): the Candelas-de la Ossa metric on the deformed conifold has
        # |Rm|_tip ~ |eps|^{-2/3}, the induced flat (Fubini-Study) metric on sum z^2 = eps has |Rm|_tip ~ |eps|^{-1}.
        eps_cy = _slope(np.log(1.0 - psis), np.log(rm_cy))
        eps_fs = _slope(np.log(1.0 - psis), np.log(rm_fs))
        internal.update(psi=psis.tolist(), distance_to_conifold=D.tolist(), rm_tip_cy=rm_cy.tolist(), rm_tip_fs=rm_fs.tolist(),
                        rm_cy_vs_distance_exponent=sl_cy, rm_fs_vs_distance_exponent=sl_fs,
                        rm_cy_vs_eps_exponent=eps_cy, rm_fs_vs_eps_exponent=eps_fs,
                        rm_eps_exponent_predicted=dict(ricci_flat=-2.0 / 3.0, fubini_study=-1.0))
        log(t0, f"tip |Rm| ~ Delta^p: Ricci-flat p = {sl_cy[0]:.3f} +- {sl_cy[1]:.3f}, FS p = {sl_fs[0]:.3f} +- {sl_fs[1]:.3f}")
        log(t0, f"tip |Rm| ~ |1-psi|^q: Ricci-flat q = {eps_cy[0]:.3f} +- {eps_cy[1]:.3f} (CdlO -2/3), "
                f"FS q = {eps_fs[0]:.3f} +- {eps_fs[1]:.3f} (-1)")
        if args.models.exists():
            from calabio.metrics.conifold import ThroatFeatureMap
            from calabio.metrics.neural import PhiNetworkMetric
            from calabio.pipelines.moduli_scan import kk_spectrum_jackknife

            hidden, depth = int(scan["config"]["hidden"]), int(scan["config"]["depth"])
            kk = []
            for k, p in enumerate(psis):
                path = args.models / f"conifold_psi{p}.pt"
                if not path.exists():
                    continue
                fq = fermat_quintic(float(p))
                model = PhiNetworkMetric(fq, hidden=hidden, depth=depth, features=ThroatFeatureMap(fq))
                model.load_state_dict(torch.load(path, map_location="cpu"))
                pts = make_points(fq, "auto", args.kk_samples, np.random.default_rng(100 + k))
                g_fs = pullback(fq.fs_G(pts["Z"], np.array([1.0])), pts["J"])
                Zt, Jt = torch.from_numpy(pts["Z"]), torch.from_numpy(pts["J"])
                g_cy = np.concatenate([
                    model.metric_pullback(Zt[a:a + 2000], Jt[a:a + 2000], torch.from_numpy(g_fs[a:a + 2000]), create_graph=False).detach().numpy()
                    for a in range(0, len(Zt), 2000)
                ])
                r_cy = kk_spectrum_jackknife(fq, pts, g_cy, [1.0], J=args.kk_basis, n_blocks=args.kk_blocks)
                r_fs = kk_spectrum_jackknife(fq, pts, g_fs, [1.0], J=args.kk_basis, n_blocks=args.kk_blocks)
                kk.append(dict(psi=float(p), distance_to_conifold=dist_of(float(p)),
                               lambda1_cy=r_cy["lambda1"], lambda1_cy_err=r_cy["lambda1_err"],
                               lambda1_fs=r_fs["lambda1"], lambda1_fs_err=r_fs["lambda1_err"],
                               levels_cy=r_cy["eigenvalues"][1:9].tolist(), basis_dim=r_cy["basis_dim"]))
                log(t0, f"psi={p}: lambda_1 (Ricci-flat) = {r_cy['lambda1']:.2f} +- {r_cy['lambda1_err']:.2f}, FS {r_fs['lambda1']:.2f}")
            internal["kk"] = kk
    out["internal"] = internal
    out["time_total"] = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float))
    log(t0, f"wrote {args.out}")


if __name__ == "__main__":
    main()
