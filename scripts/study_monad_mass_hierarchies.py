#!/usr/bin/env python
"""Fermion mass hierarchies from the SU(3) monad bundle on the bicubic across Kahler moduli.

Bundle: ``0 -> V -> O(1,0)^2 + O(0,1)^2 -> O(2,2) -> 0`` on the bicubic ``[2 2 | 3 3]`` (``rank 3``,
``c_1 = 0``, ``h^1(V) = 24`` families of ``27`` of ``E_6``). Kahler moduli ``t = (1, tau)``.

The physical ``27^3`` couplings are

    ``Y_IJK(tau) = lambda_IJK  (G^{-1/2})_{I I'} (G^{-1/2})_{J J'} (G^{-1/2})_{K K'}``,

where

* ``lambda_IJK`` is the holomorphic coupling, computed **exactly** as the residue (socle) functional
  of ``C[x, y] / (f_1, .., f_4, p)`` on the products of cokernel polynomials
  (:func:`calabio.bundles.monad_residue_yukawa`); it is Kahler-moduli independent. The brute-force
  Monte Carlo integral is noise-dominated for this bundle (the integrand is heavy-tailed), which the
  script quantifies; the algebra is cross-checked against residues at the 33 common zeros of the
  monad map;
* ``G_IJ(tau) = int <nu_I, nu_J>_{g(tau), H(tau)} dvol`` is the matter-field Kahler metric with the
  Hermitian-Yang-Mills bundle metric ``H(tau)`` from one amortized network
  (:mod:`calabio.metrics.amortized_hym_nonabelian`) and harmonic representatives ``nu(tau)``
  (:func:`calabio.bundles.solve_harmonic_monad`), on the Fubini-Study background ``g(tau)``;
  block-jackknife errors over the point cloud.

A Higgs vev along a unit direction ``v`` in family space gives the mass matrix ``M = Y . v``. The
script reports, per ``tau``: the ``U(24)``-invariant singular values of ``Y``, the mass spectrum for
the dominant Higgs direction, an isotropic ensemble of Higgs directions, and the most hierarchical
direction found by gradient search, for three normalizations (``H_0`` + ambient representatives,
HYM + ambient, HYM + harmonic). Distances along the constant-volume path are measured with the exact
Kahler moduli metric.

Output: ``data/benchmarks/pheno/monad_mass_hierarchies.json``.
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
    calibrate_residue_yukawa,
    monad_map_zeros,
    monad_representatives,
    monad_residue_yukawa,
    nonabelian_field_metric,
    physical_yukawa,
    residue_functional_from_zeros,
    solve_harmonic_monad,
    verify_yukawa_symmetry,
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
from calabio.metrics.moduli import kahler_moduli_metric, triple_intersection_tensor
from calabio.operators import Geometry
from calabio.pheno import dominant_higgs_direction, higgs_mass_spectrum, optimize_higgs_hierarchy, random_higgs_spectra

ROOT = Path(__file__).resolve().parents[1]


def _portable(p: Path) -> str:
    """Repository-relative path for the JSON record (keeps committed results machine-independent)."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)
VARIANTS = ("naive", "hym_ambient", "physical")


def log(t0: float, *a: Any) -> None:
    print(f"[{time.perf_counter() - t0:7.0f}s]", *a, flush=True)


def const_volume_path(cy: Any, taus: np.ndarray) -> np.ndarray:
    kap = triple_intersection_tensor(cy)
    out = []
    for tau in taus:
        t = np.array([1.0, tau])
        vol = np.einsum("abc,a,b,c->", kap, t, t, t) / 6.0
        out.append(t / vol ** (1.0 / 3.0))
    return np.asarray(out)


def kahler_distance_from_one(cy: Any, taus: np.ndarray, n_fine: int = 4000) -> np.ndarray:
    """Signed constant-volume Kahler-moduli distance from ``tau = 1`` (exact metric, fine quadrature)."""
    kap = triple_intersection_tensor(cy)
    out = []
    for tau in taus:
        grid = np.geomspace(1.0, tau, n_fine) if tau != 1.0 else np.array([1.0, 1.0])
        T = const_volume_path(cy, grid)
        d = 0.0
        for a, b in zip(T[:-1], T[1:]):
            g = 2.0 * kahler_moduli_metric(cy, 0.5 * (a + b), kappa_tensor=kap)
            d += float(np.sqrt(max((b - a) @ g @ (b - a), 0.0)))
        out.append(np.sign(np.log(tau)) * d)
    return np.asarray(out)


def observables(Y: np.ndarray, *, n_higgs: int, opt_restarts: int, opt_steps: int, seed: int) -> dict[str, Any]:
    h = Y.shape[0]
    sv = np.linalg.svd(Y.reshape(-1, h), compute_uv=False)
    v_star = dominant_higgs_direction(Y)
    m_star = higgs_mass_spectrum(Y, v_star)
    m_rand = random_higgs_spectra(Y, n_higgs, seed=seed)
    r2 = np.log10(m_rand[:, 1] / m_rand[:, 0])
    r3 = np.log10(m_rand[:, 2] / m_rand[:, 0])
    rmin = np.log10(m_rand[:, -1] / m_rand[:, 0])
    best = optimize_higgs_hierarchy(Y, n_restarts=opt_restarts, steps=opt_steps, seed=seed)
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    return dict(
        flattening_sv=(sv / sv[0]).tolist(),
        flattening_sv_max=float(sv[0]),
        dominant_masses=(m_star / m_star[0]).tolist(),
        dominant_m1=float(m_star[0]),
        random_log10_m2_m1_quantiles=np.quantile(r2, q).tolist(),
        random_log10_m3_m1_quantiles=np.quantile(r3, q).tolist(),
        random_log10_mmin_m1_quantiles=np.quantile(rmin, q).tolist(),
        random_log10_m2_m1=np.round(r2[:400], 4).tolist(),
        random_log10_m3_m1=np.round(r3[:400], 4).tolist(),
        best_log10_m2_m1=best["log10_m2_m1"],
        best_log10_m3_m1=best["log10_m3_m1"],
        best_masses=(best["masses"] / best["masses"][0]).tolist(),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tau-min", type=float, default=0.125)
    ap.add_argument("--tau-max", type=float, default=8.0)
    ap.add_argument("--anchors", type=int, default=9, help="HYM training moduli (log-spaced)")
    ap.add_argument("--n-tau", type=int, default=17, help="evaluation moduli (anchors and midpoints)")
    ap.add_argument("--hym-samples", type=int, default=4000, help="sampler draws for HYM training (3 points each)")
    ap.add_argument("--hym-test-samples", type=int, default=400)
    ap.add_argument("--yuk-samples", type=int, default=5000, help="sampler draws for the field metric")
    ap.add_argument("--hym-steps", type=int, default=5000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--harm-epochs", type=int, default=35)
    ap.add_argument("--harm-lbfgs", type=int, default=20)
    ap.add_argument("--blocks", type=int, default=10, help="jackknife blocks")
    ap.add_argument("--n-higgs", type=int, default=4000)
    ap.add_argument("--opt-restarts", type=int, default=12)
    ap.add_argument("--opt-steps", type=int, default=250)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/pheno/monad_mass_hierarchies.json")
    args = ap.parse_args()
    if args.quick:
        args.anchors, args.n_tau, args.hym_samples, args.hym_test_samples, args.yuk_samples = 3, 5, 150, 60, 300
        args.hym_steps, args.hidden, args.depth, args.harm_epochs, args.harm_lbfgs = 60, 16, 2, 2, 2
        args.blocks, args.n_higgs, args.opt_restarts, args.opt_steps = 4, 200, 2, 30
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()

    cy = bicubic()
    mon = bicubic_su3_monad(cy)
    fam = kahler_cone_family(cy)
    rng = np.random.default_rng(args.seed)

    # ---------------- exact holomorphic couplings ----------------
    pts = make_points(cy, "auto", args.yuk_samples, rng, holomorphic=True)
    n = len(pts["w"])
    rep = monad_representatives(mon, pts["Z"], pts["J"], device="cpu")
    nu0, free, piv = rep["nu0"], rep["free"], rep["piv"]
    h = nu0.shape[3]
    res = monad_residue_yukawa(mon, rep["coker_data"])
    lam = res["lambda"]
    zeros = monad_map_zeros(mon, seed=args.seed)
    l_pts = residue_functional_from_zeros(mon, zeros)
    ell = res["socle_functional"]
    k_pts = np.vdot(ell, l_pts) / np.vdot(ell, ell)
    residue_check = dict(
        quotient_dim=res["quotient_dim"],
        singular_gap=res["singular_gap"],
        n_generators=res["n_generators"],
        n_zeros=zeros["n_zeros"],
        expected_zeros=zeros["expected"],
        zeros_functional_mismatch=float(np.linalg.norm(l_pts - k_pts * ell) / np.linalg.norm(l_pts)),
        symmetry_rel_err=verify_yukawa_symmetry(lam)["total_symmetry_rel_err"],
    )
    log(t0, f"{n} points, h^1(V) = {h}; residue Yukawa {residue_check}")

    # Monte Carlo comparison (heavy-tailed): fit lambda_MC = kappa lambda_res with jackknife errors
    t_one = np.array([1.0, 1.0])
    geo1 = Geometry(cy, pts, pullback(cy.fs_G(pts["Z"], t_one), pts["J"]), t_one)
    from calabio.bundles import nonabelian_holomorphic_yukawa

    perm = np.random.default_rng(args.seed + 1).permutation(n)
    blocks = np.array_split(perm, args.blocks)
    vol_V = rep["fiber_volume"]  # holomorphic volume form of V in the kernel frame (makes eps a global form)
    lam_mc = nonabelian_holomorphic_yukawa(geo1, [nu0] * 3, fiber_volume=vol_V)
    lam_mc_jk = [nonabelian_holomorphic_yukawa(geo1, [nu0] * 3, sel=np.concatenate([b for j, b in enumerate(blocks) if j != k]), fiber_volume=vol_V) for k in range(args.blocks)]
    cal = calibrate_residue_yukawa(lam_mc, lam, lam_mc_jk)
    log(t0, f"Monte Carlo vs residue: kappa = {cal['kappa']:.3g} +- {cal.get('kappa_se', float('nan')):.3g} (significance {cal.get('significance', float('nan')):.2f})")
    # overall normalization is conventional: scale lambda so that the flattening's top singular value
    # of the physical tensor at tau = 1 is 1 (set below); ratios are independent of it.

    # ---------------- amortized HYM ----------------
    taus_anchor = np.geomspace(args.tau_min, args.tau_max, args.anchors)
    taus = np.geomspace(args.tau_min, args.tau_max, args.n_tau)
    train_p = [[1.0, float(x)] for x in taus_anchor]
    eval_p = [[1.0, float(x)] for x in taus]
    hym_pts = make_points(cy, "auto", args.hym_samples, rng)
    hym_test = make_points(cy, "auto", args.hym_test_samples, rng)
    train = AmortizedNonAbelianHYMDataset(fam, mon, train_p, points=hym_pts)
    test = AmortizedNonAbelianHYMDataset(fam, mon, eval_p, points=hym_test)
    log(t0, f"HYM datasets: {len(hym_pts['w'])} train / {len(hym_test['w'])} test points, {len(train_p)} anchors")
    model = make_conditional_nonabelian_hym(fam, mon, train_p, hidden=args.hidden, depth=args.depth)
    train_amortized_nonabelian_hym(
        model, train, test, adam_steps=args.hym_steps, batch_size=256, lr=3e-3, huber=0.05,
        log_every=max(args.hym_steps // 5, 1), seed=args.seed,
    )
    diag = amortized_nonabelian_diagnostics(model, test)
    hym_rel = [d["sigma_hym_curv"] / d["sigma_hym_curv_ref"] for d in diag]
    log(t0, "HYM relative residual per tau: " + ", ".join(f"{r:.3f}" for r in hym_rel))

    # ---------------- field metrics and hierarchies per tau ----------------
    Z_t = torch.from_numpy(pts["Z"]).to(torch.complex128)
    piv_t, free_t = torch.from_numpy(piv), torch.from_numpy(free)
    with torch.no_grad():
        K_t, _, _ = mon.holomorphic_kernel_frame_torch(Z_t, piv=piv_t, free=free_t)
        H0_t = mon.reference_metric_torch(Z_t, piv=piv_t, free=free_t, flat_det=True)
    H0 = H0_t.numpy()
    d_kahler = kahler_distance_from_one(cy, taus)

    per_tau: list[dict[str, Any]] = []
    lam_scale: float | None = None
    for i, (tau, p) in enumerate(zip(taus, eval_p)):
        t = np.array(p)
        geo = Geometry(cy, pts, pullback(cy.fs_G(pts["Z"], t), pts["J"]), t)
        with torch.no_grad(), model.conditioned(fam.coords(np.array(p))):
            H = model.forward_metric(Z_t, H0_t, K=K_t).numpy()
        sol = solve_harmonic_monad(
            geo, mon, H, nu0, free, adam_epochs=args.harm_epochs, lbfgs_steps=args.harm_lbfgs,
            batch_size=1024, device="cpu", seed=args.seed,
        )
        nuh = sol["nu_harm"]
        Gs = {
            "naive": nonabelian_field_metric(geo, nu0, H0),
            "hym_ambient": nonabelian_field_metric(geo, nu0, H),
            "physical": nonabelian_field_metric(geo, nuh, H),
        }
        if lam_scale is None:  # fix the conventional normalization once (at the first tau)
            Y_ref = physical_yukawa(lam, [Gs["physical"]] * 3)
            lam_scale = 1.0 / float(np.linalg.svd(Y_ref.reshape(-1, h), compute_uv=False)[0])
        lam_n = lam * lam_scale
        row: dict[str, Any] = dict(
            tau=float(tau),
            kahler_distance=float(d_kahler[i]),
            hym_rel_residual=float(hym_rel[i]),
            hodge_energy_ambient=float(sol["energy_ambient"]),
            hodge_energy_harmonic=float(sol["energy_harmonic"]),
        )
        for name in VARIANTS:
            G = Gs[name]
            Y = physical_yukawa(lam_n, [G] * 3)
            ob = observables(Y, n_higgs=args.n_higgs, opt_restarts=args.opt_restarts, opt_steps=args.opt_steps, seed=args.seed)
            ob["G_eigenvalues"] = np.linalg.eigvalsh(G).tolist()
            row[name] = ob
        # jackknife errors (physical): flattening spectrum and dominant-Higgs mass ratios
        jk_flat, jk_dom = [], []
        for k in range(args.blocks):
            keep = np.concatenate([b for j, b in enumerate(blocks) if j != k])
            Yk = physical_yukawa(lam_n, [nonabelian_field_metric(geo, nuh, H, sel=keep)] * 3)
            s = np.linalg.svd(Yk.reshape(-1, h), compute_uv=False)
            mk = higgs_mass_spectrum(Yk, dominant_higgs_direction(Yk))
            jk_flat.append(np.log10(s / s[0]))
            jk_dom.append(np.log10(mk / mk[0]))
        nb = args.blocks
        for key, arr in (("flattening_log10_se", np.asarray(jk_flat)), ("dominant_log10_se", np.asarray(jk_dom))):
            row["physical"][key] = (np.sqrt((nb - 1) / nb * np.sum((arr - arr.mean(0)) ** 2, axis=0))).tolist()
        ph = row["physical"]
        log(
            t0,
            f"tau={tau:6.3f} d_K={d_kahler[i]:+.3f} HYM rel {hym_rel[i]:.3f} Hodge {sol['energy_ambient']:.1f}->{sol['energy_harmonic']:.1f} "
            f"| dominant m2/m1={ph['dominant_masses'][1]:.3f} m3/m1={ph['dominant_masses'][2]:.3f} mmin/m1={ph['dominant_masses'][-1]:.2e} "
            f"| best log10 m2/m1={ph['best_log10_m2_m1']:.2f} m3/m1={ph['best_log10_m3_m1']:.2f}",
        )
        per_tau.append(row)

    out = dict(
        config={k: (_portable(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        bundle=mon.name,
        h1=int(h),
        n_points=int(n),
        residue_check=residue_check,
        monte_carlo_vs_residue=dict(
            kappa_re=float(np.real(cal["kappa"])),
            kappa_im=float(np.imag(cal["kappa"])),
            kappa_se=float(cal.get("kappa_se", np.nan)),
            significance=float(cal.get("significance", np.nan)),
            rel_residual=float(cal["rel_residual"]),
        ),
        lambda_scale=float(lam_scale or 1.0),
        taus=taus.tolist(),
        taus_anchor=taus_anchor.tolist(),
        kahler_distance=d_kahler.tolist(),
        per_tau=per_tau,
        time_total=time.perf_counter() - t0,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(t0, f"wrote {args.out}")


if __name__ == "__main__":
    main()
