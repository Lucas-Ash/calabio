"""High-level pipelines for KK spectra, HYM metrics, zero modes, Yukawas, and HYM convergence."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from calabio.bases.tensor import TensorBasis
from calabio.bundles.yukawas import (
    field_metric,
    holomorphic_yukawa,
    physical_yukawa,
    yukawa_invariants,
)
from calabio.bundles.zero_modes import (
    MODEL,
    ambient_zero_modes,
    apply_projection,
    harmonic_projection,
)
from calabio.geometry.cicy import CICY, pullback, tetraquadric
from calabio.metrics.moduli import slope_zero_t
from calabio.operators.background import Geometry
from calabio.operators.hym import hym_solve, lambda_F0
from calabio.operators.laplacian import eval_function, laplacian_matrices, spectrum


def run_physics_point(
    pts: dict[str, np.ndarray],
    tau: float = 1.0,
    metric: str = "cy",
    g: np.ndarray | None = None,
    cy: CICY | None = None,
    Jlap: Sequence[int] = (2,),
    Js: Sequence[int] = (1,),
    Jhym: int = 3,
    n: int | None = None,
    batches: int = 4,
    output_path: str | Path | None = None,
    verbose: bool = True,
    device: str | None = None,
) -> dict[str, Any]:
    """Compute KK spectrum, HYM bundle metrics, harmonic zero modes, and physical Yukawas at ``tau``."""
    T0 = time.time()
    cy = cy or tetraquadric()
    t = slope_zero_t(tau)
    n_pts = n or len(pts["w"])
    sub_pts = {
        k: (v[:n_pts] if isinstance(v, np.ndarray) else v)
        for k, v in pts.items()
    }
    if metric == "cy":
        if g is None:
            raise ValueError("metric='cy' requires metric array g")
        g_use = g[:n_pts]
    elif metric == "fs":
        g_use = pullback(cy.fs_G(sub_pts["Z"], np.array(t)), sub_pts["J"])
    else:
        raise ValueError(f"Unknown metric '{metric}'; expected 'cy' or 'fs'")

    geo = Geometry(cy, sub_pts, g_use, t, device=device)
    out: dict[str, Any] = dict(tau=float(tau), t=t, metric=metric, n=int(n_pts))

    def log(*a: Any) -> None:
        if verbose:
            print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

    log(f"tau={tau} t={np.round(t, 4).tolist()} metric={metric} n={n_pts}")

    # ---------------- Laplacian spectrum ----------------
    out["spectrum"] = {}
    mats: dict[int, tuple[TensorBasis, np.ndarray, np.ndarray]] = {}
    for Jl in Jlap:
        basis = TensorBasis(cy, [0] * cy.F, Jl)
        E, O = laplacian_matrices(geo, basis)
        lam, V, T = spectrum(E, O)
        out["spectrum"][str(Jl)] = dict(
            dim=int(T.shape[1]), eigenvalues=lam[:150].tolist()
        )
        mats[Jl] = (basis, E, O)
        log(
            f"Laplacian J={Jl}: dim {T.shape[1]}, lowest: {np.round(lam[:12], 2).tolist()}"
        )

    Jh = Jhym if Jhym in mats else max(mats)
    lap_basis, lapE, lapO = mats[Jh]
    Jlow = max([j for j in mats if j < Jh], default=None)

    # ---------------- HYM metrics ----------------
    psis: list[np.ndarray] = []
    hym: list[dict[str, Any]] = []
    for d in MODEL:
        x, c = hym_solve(geo, lap_basis, lapE, lapO, d)
        psi, lap = eval_function(geo, lap_basis, x, with_laplacian=True)
        LF0 = lambda_F0(geo, d)
        res0 = np.sum(geo.v * np.abs(LF0 - c))
        res = np.sum(geo.v * np.abs(LF0 + lap - c))
        rms0 = np.sqrt(np.sum(geo.v * (LF0 - c) ** 2))
        rms = np.sqrt(np.sum(geo.v * (LF0 + lap - c) ** 2))
        conv = None
        if Jlow is not None:
            bl, El, Ol = mats[Jlow]
            xl, _ = hym_solve(geo, bl, El, Ol, d)
            psil = eval_function(geo, bl, xl)
            conv = float(
                np.sqrt(np.sum(geo.v * (psi - psil) ** 2) / np.sum(geo.v * psi**2))
            )
        psis.append(psi)
        hym.append(
            dict(
                d=list(d),
                c=c,
                J=Jh,
                residual_L1_before=float(res0),
                residual_L1_after=float(res),
                residual_rms_before=float(rms0),
                residual_rms_after=float(rms),
                psi_rms=float(np.sqrt(np.sum(geo.v * psi**2))),
                psi_range=[float(psi.min()), float(psi.max())],
                psi_rel_change_vs_lower_J=conv,
            )
        )
        log(
            f"HYM {d}: c={c:.2e}, <|LF-c|> {res0:.3f}->{res:.3f}, rms {rms0:.3f}->{rms:.3f}, "
            f"psi rms {hym[-1]['psi_rms']:.3f}, |psi_J{Jh}-psi_J{Jlow}|/|psi| = {conv}"
        )
    out["hym"] = hym
    out["psi_sum_max"] = float(np.max(np.abs(sum(psis))))

    # ---------------- Zero modes & Yukawas ----------------
    nu0 = ambient_zero_modes(cy, geo.Z, geo.J)
    nu0_alt = ambient_zero_modes(cy, geo.Z, geo.J, alt=True)[2]
    zero = np.zeros(n_pts)
    results: dict[str, Any] = {}
    batch_slices = [
        slice(i * n_pts // batches, (i + 1) * n_pts // batches)
        for i in range(batches)
    ]

    lam_amb = holomorphic_yukawa(geo, nu0)
    lam_amb_b = [holomorphic_yukawa(geo, nu0, sl) for sl in batch_slices]

    def summarize(
        nus: Sequence[np.ndarray],
        Gpsis: Sequence[np.ndarray],
        label: str,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        Gs = [
            field_metric(geo, nu, d, ps)
            for nu, d, ps in zip(nus, MODEL, Gpsis)
        ]
        Y = physical_yukawa(lam_amb, Gs)
        sv = yukawa_invariants(Y)
        sv_b = []
        for idx_b, sl in enumerate(batch_slices):
            lb = lam_amb_b[idx_b]
            Gb = [
                field_metric(geo, nu, d, ps, sl)
                for nu, d, ps in zip(nus, MODEL, Gpsis)
            ]
            sv_b.append(yukawa_invariants(physical_yukawa(lb, Gb)))
        err = np.std(sv_b, 0, ddof=1) / np.sqrt(batches)
        r = dict(
            lambda_abs_max=float(np.abs(lam_amb).max()),
            G_eigs=[np.linalg.eigvalsh(G).tolist() for G in Gs],
            Y_singular_values=sv.tolist(),
            Y_sv_err=err.tolist(),
        )
        log(
            f"{label}: |lambda|max {np.abs(lam_amb).max():.4f}; "
            f"Y singular values {np.round(sv, 4).tolist()} +- {np.round(err, 4).tolist()}"
        )
        return lam_amb, r

    lam_naive, results["naive (H0, ambient reps)"] = summarize(
        nu0, [zero] * 3, "naive H0 + ambient"
    )
    lam_alt = holomorphic_yukawa(geo, [nu0[0], nu0[1], nu0_alt])
    _, results["HYM, ambient reps"] = summarize(nu0, psis, "HYM + ambient")

    nus = nu0
    Yfin = physical_yukawa(
        lam_amb,
        [field_metric(geo, nu, d, ps) for nu, d, ps in zip(nu0, MODEL, psis)],
    )
    for Js_val in Js:
        nus = []
        for k, d in enumerate(MODEL):
            basis, x = harmonic_projection(geo, d, nu0[k], psis[k], Js_val)
            nus.append(apply_projection(geo, basis, x, nu0[k]))
            log(f"  harmonic projection L{k + 1} Js={Js_val}: {basis.B} sections")
        _, results[f"HYM, harmonic reps (Js={Js_val})"] = summarize(
            nus, psis, f"HYM + harmonic Js={Js_val}"
        )
        Gfin = [
            field_metric(geo, nu, d, ps)
            for nu, d, ps in zip(nus, MODEL, psis)
        ]
        Yfin = physical_yukawa(lam_amb, Gfin)

    lam_h = holomorphic_yukawa(geo, nus)
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))

    def diff_err(other: Sequence[np.ndarray]) -> float:
        ds = [
            np.linalg.norm(holomorphic_yukawa(geo, other, sl) - lam_amb_b[i])
            / np.linalg.norm(lam_amb)
            for i, sl in enumerate(batch_slices)
        ]
        return float(np.sqrt(np.mean(np.square(ds)) / batches))

    out["lambda_checks"] = dict(
        alt_rep_vs_rep=rel(lam_alt, lam_naive),
        alt_rep_mc_err=diff_err([nu0[0], nu0[1], nu0_alt]),
        harmonic_vs_ambient=rel(lam_h, lam_naive),
        harmonic_mc_err=diff_err(nus),
    )
    out["Y_final"] = dict(re=Yfin.real.tolist(), im=Yfin.imag.tolist())
    out["lambda"] = dict(re=lam_naive.real.tolist(), im=lam_naive.imag.tolist())
    out["yukawas"] = results
    lc = out["lambda_checks"]
    log(
        f"lambda checks: alt rep differs by {lc['alt_rep_vs_rep']:.2e} "
        f"(MC err ~{lc['alt_rep_mc_err']:.1e}), harmonic vs ambient "
        f"{lc['harmonic_vs_ambient']:.2e} (MC err ~{lc['harmonic_mc_err']:.1e})"
    )
    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return out


def run_hym_convergence(
    pts: dict[str, np.ndarray],
    g: np.ndarray,
    tau: float = 1.0,
    J_levels: Sequence[int] = (2, 3, 4),
    Js_harmonic: int = 1,
    cy: CICY | None = None,
    output_path: str | Path | None = None,
    verbose: bool = True,
    device: str | None = None,
) -> dict[str, Any]:
    """Study HYM basis truncation convergence and its effect on physical Yukawa singular values."""
    T0 = time.time()

    def log(*a: Any) -> None:
        if verbose:
            print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

    cy = cy or tetraquadric()
    t = slope_zero_t(tau)
    geo = Geometry(cy, pts, g, t, device=device)
    psis: dict[int, list[np.ndarray]] = {}
    for J in J_levels:
        b = TensorBasis(cy, [0] * cy.F, J)
        E, O = laplacian_matrices(geo, b)
        psis[J] = []
        for d in MODEL:
            x, _ = hym_solve(geo, b, E, O, d)
            psis[J].append(eval_function(geo, b, x))
        log(f"J={J} done")
        del E, O

    nrm = lambda p: float(np.sqrt(np.sum(geo.v * p**2)))
    out: dict[str, Any] = {
        "psi_rms": {str(J): [nrm(p) for p in psis[J]] for J in J_levels}
    }
    for j_lo, j_hi in zip(J_levels[:-1], J_levels[1:]):
        out[f"rel_change_{j_hi}_vs_{j_lo}"] = [
            nrm(a - b) / nrm(a) for a, b in zip(psis[j_hi], psis[j_lo])
        ]
    log(out)

    nu0 = ambient_zero_modes(cy, geo.Z, geo.J)
    lam = holomorphic_yukawa(geo, nu0)
    zero = np.zeros(geo.n)
    for J in (None, *J_levels):
        ps = [zero] * 3 if J is None else psis[J]
        nus = []
        for k, d in enumerate(MODEL):
            basis, x = harmonic_projection(geo, d, nu0[k], ps[k], Js_harmonic)
            nus.append(apply_projection(geo, basis, x, nu0[k]))
        Gs = [
            field_metric(geo, nu, d, p) for nu, d, p in zip(nus, MODEL, ps)
        ]
        sv = yukawa_invariants(physical_yukawa(lam, Gs))
        out[f"Y_sv_harmonicJs{Js_harmonic}_psiJ{J}"] = sv.tolist()
        log(
            f"psi from J={J}: Y singular values (harmonic Js={Js_harmonic}) "
            f"{np.round(sv, 4).tolist()}"
        )

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return out


def main_physics() -> None:
    """CLI entry point for Exercise 4: physics pipeline at a single Kahler modulus tau."""
    ap = argparse.ArgumentParser(description="Run KK spectrum, HYM, zero modes, and Yukawa pipeline.")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--metric", default="cy", choices=["cy", "fs"])
    ap.add_argument("--Jlap", type=int, nargs="+", default=[2])
    ap.add_argument("--Js", type=int, nargs="+", default=[1])
    ap.add_argument("--n", type=int, default=None, help="use only the first n integration points")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--Jhym", type=int, default=3)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--data-dir", type=str, default="data/runs")
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    raw = dict(np.load(data_dir / "integ_points.npz"))
    g = np.load(data_dir / f"g_tau{args.tau}.npy") if args.metric == "cy" else None
    out_path = args.output or (data_dir / f"physics_{args.metric}_tau{args.tau}.json")
    run_physics_point(
        pts=raw,
        tau=args.tau,
        metric=args.metric,
        g=g,
        Jlap=args.Jlap,
        Js=args.Js,
        Jhym=args.Jhym,
        n=args.n,
        batches=args.batches,
        output_path=out_path,
        device=args.device,
    )


def main_hym_conv() -> None:
    """CLI entry point for Exercise 5: HYM truncation convergence study."""
    ap = argparse.ArgumentParser(description="Run HYM basis truncation convergence study.")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--J", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--Js", type=int, default=1)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--data-dir", type=str, default="data/runs")
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    pts = dict(np.load(data_dir / "integ_points.npz"))
    g = np.load(data_dir / f"g_tau{args.tau}.npy")
    out_path = args.output or (data_dir / "hym_convergence.json")
    run_hym_convergence(
        pts=pts,
        g=g,
        tau=args.tau,
        J_levels=args.J,
        Js_harmonic=args.Js,
        output_path=out_path,
        device=args.device,
    )
