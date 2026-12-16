"""Tier-0 benchmarks: exact analytic limits and fast literature reproductions (CPU, minutes).

Each benchmark is deliberately small enough for every pull request. They cover the convention
chain end to end: spectra of the positive Laplacian ``Delta = -2 g^{a bbar} d_a d_bbar`` in
``Vol = 1`` units, Hodge spectra, curvature and Chern-Gauss-Bonnet normalization, topological
invariants, the Monte Carlo ``|Omega|^2`` measure, the Headrick-Nassar ``sigma`` / ``E``
measures, the special-geometry Kahler moduli metric, LCS asymptotics and flavor conventions.
"""
from __future__ import annotations

from math import comb
from typing import Any

import numpy as np

from calabio.metrics.estimators import sigma_energy_with_errors

from .core import BenchContext, Check, register
from .references import CFKM_P11226, CICY_EULER, EXACT, HN_FS_LOG10_E, HN_OPTIMAL_SIGMA


def _rng(ctx: BenchContext, offset: int = 0) -> np.random.Generator:
    return np.random.default_rng(ctx.seed + offset)


# ----------------------------------------------------------------------------
# Exact spectral benchmarks
# ----------------------------------------------------------------------------


@register(
    "cp3_scalar_spectrum",
    tier=0,
    description="Scalar Laplacian on CP^3 with Fubini-Study metric: exact 2k(k+3) = 0, 8, 20 with multiplicities 1, 15, 84.",
    checks=[
        Check("lambda_0", 0.0, "abs", 1e-8, EXACT),
        Check("mult_8", 15, "eq", source=EXACT),
        Check("mult_20", 84, "eq", source=EXACT),
        Check("mean_8", 8.0, "abs", 0.15, EXACT),
        Check("mean_20", 20.0, "abs", 0.35, EXACT),
    ],
    regression={"err_8": ("lower", 0.5), "err_20": ("lower", 0.5)},
    tags=("exact", "spectra"),
)
def cp3_scalar_spectrum(ctx: BenchContext) -> dict[str, Any]:
    from calabio.bases import TensorBasis
    from calabio.geometry import sample_cp3_points
    from calabio.operators import Geometry, laplacian_matrices, spectrum

    n = ctx.size(30000, 12000)
    cp3, pts, g = sample_cp3_points(n=n, seed=ctx.seed)
    geo = Geometry(cp3, pts, g, [1.0])
    E, O = laplacian_matrices(geo, TensorBasis.functions(cp3, 2))
    lam, _, _ = spectrum(E, O)
    lam = lam * geo.scale
    l8 = lam[(lam > 1) & (lam < 14)]
    l20 = lam[(lam > 14) & (lam < 40)]
    return {
        "n_points": n,
        "lambda_0": float(lam[0]),
        "mult_8": int(len(l8)),
        "mult_20": int(len(l20)),
        "mean_8": float(l8.mean()) if len(l8) else float("nan"),
        "mean_20": float(l20.mean()) if len(l20) else float("nan"),
        "err_8": float(abs(l8.mean() - 8.0)) if len(l8) else float("nan"),
        "err_20": float(abs(l20.mean() - 20.0)) if len(l20) else float("nan"),
    }


@register(
    "t6_hodge_spectrum",
    tier=0,
    description="(0,q)-form Hodge Laplacians on the flat unit-volume T^6: Betti numbers (1,3,3,1), shell 4 pi^2 with multiplicities (12,36,36,12), Hodge duality.",
    checks=[
        Check("b01", 3, "eq", source=EXACT),
        Check("b02", 3, "eq", source=EXACT),
        Check("shell_mult_q0", 12, "eq", source=EXACT),
        Check("shell_mult_q1", 36, "eq", source=EXACT),
        Check("shell_mult_q2", 36, "eq", source=EXACT),
        Check("shell_mult_q3", 12, "eq", source=EXACT),
        Check("hodge_duality_defect", 1e-10, "le", source=EXACT),
    ],
    tags=("exact", "spectra", "forms"),
)
def t6_hodge_spectrum(ctx: BenchContext) -> dict[str, Any]:
    from calabio.operators import torus6_hodge_spectrum

    t6 = torus6_hodge_spectrum(max_shell=1, grid_n=4, device=ctx.device)
    shell = 4.0 * np.pi**2
    out: dict[str, Any] = {f"b0{q}": int(t6["betti"][q]) for q in range(4)}
    for q in range(4):
        s = np.asarray(t6["spectra"][q])
        out[f"shell_mult_q{q}"] = int(np.sum(np.abs(s[s > 1.0] - shell) < 1e-6))
    out["hodge_duality_defect"] = float(
        max(
            np.max(np.abs(np.asarray(t6["spectra"][1]) - np.asarray(t6["spectra"][2]))),
            np.max(np.abs(np.asarray(t6["spectra"][0]) - np.asarray(t6["spectra"][3]))),
        )
    )
    return out


@register(
    "cp3_lobpcg_dense_parity",
    tier=0,
    description="Matrix-free LOBPCG vs dense generalized eigh for the CP^3 scalar Laplacian (lowest 20 modes).",
    checks=[Check("max_abs_diff", 1e-8, "le", source="dense eigh"), Check("converged", 1, "eq")],
    regression={"max_abs_diff": ("lower", 100.0)},
    tags=("exact", "spectra", "solvers"),
)
def cp3_lobpcg_dense_parity(ctx: BenchContext) -> dict[str, Any]:
    from calabio.bases import TensorBasis
    from calabio.geometry import pullback, sample_cp3_points
    from calabio.operators import Geometry, MatrixFreeScalarLaplacian, laplacian_matrices, lobpcg_generalized, spectrum

    dev = ctx.device
    cp3, pts, _ = sample_cp3_points(n=2000, seed=ctx.seed)
    g = pullback(cp3.fs_G(pts["Z"], [1.0]), pts["J"])  # type: ignore[misc]
    geo = Geometry(cp3, pts, g, [1.0], device=dev if dev.type == "cuda" else None)
    tb = TensorBasis.functions(cp3, 2)
    E, O = laplacian_matrices(geo, tb, device=dev)
    lam_d, _, _ = spectrum(E, O, device=dev)
    mf = MatrixFreeScalarLaplacian(geo, tb, chunk=1000, device=dev)
    res = lobpcg_generalized(mf.matvec_EO, tb.B, k=20, diag_E=mf.diag_E, diag_O=mf.diag_O, tol=1e-8, device=dev)
    return {
        "converged": int(bool(res["converged"])),
        "max_abs_diff": float(np.max(np.abs(np.asarray(res["eigenvalues"]) - lam_d[:20]))),
    }


@register(
    "weyl_law_cp3",
    tier=0,
    description="Leading 6D Weyl law N(L) = L^3 / (384 pi^3) (Vol = 1) against the exact CP^3 counting function at level k = 60.",
    checks=[Check("ratio", 1.0, "abs", 0.05, EXACT)],
    tags=("exact", "spectra"),
)
def weyl_law_cp3(ctx: BenchContext) -> dict[str, Any]:
    from calabio.operators import weyl_law_count

    scale = ((2.0 * np.pi) ** 3 / 6.0) ** (-1.0 / 3.0)
    k = 60
    n_exact = float(comb(k + 3, 3) ** 2)
    n_weyl = float(weyl_law_count(2.0 * k * (k + 3) / scale, vol=1.0, real_dim=6))
    return {"n_exact": n_exact, "n_weyl": n_weyl, "ratio": n_weyl / n_exact}


# ----------------------------------------------------------------------------
# Curvature, topology & measures
# ----------------------------------------------------------------------------


@register(
    "cp3_curvature_and_euler",
    tier=0,
    description="verify_metric on Fubini-Study CP^3: Ricci scalar 12, Chern-Gauss-Bonnet chi = 4, Kahler torsion and patch errors.",
    checks=[
        Check("ricci_scalar_mean", 12.0, "rel", 1e-5, EXACT),
        Check("chi_gb", 4.0, "rel", 1e-5, EXACT),
        Check("kahler_error", 1e-6, "le"),
        Check("patch_error", 1e-8, "le"),
    ],
    tags=("exact", "curvature"),
)
def cp3_curvature_and_euler(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import pullback, sample_cp3_points
    from calabio.metrics import verify_metric

    cp3, pts, _ = sample_cp3_points(n=400, seed=ctx.seed)
    rep = verify_metric(cp3, pts, [1.0], lambda Z, J: pullback(cp3.fs_G(Z, [1.0]), J), n_points=80)  # type: ignore[misc]
    return {k: float(rep[k]) for k in ("ricci_scalar_mean", "chi_gb", "kahler_error", "patch_error")}


@register(
    "cicy_topology_catalog",
    tier=0,
    description="Euler characteristics of 12 catalog CICYs (K = 1..4, h11 = 1..5) from Chern classes vs the CICY list.",
    checks=[Check(f"chi_{k}", v, "eq", source="CICY list (Candelas et al. 1988)") for k, v in CICY_EULER.items()],
    tags=("exact", "topology"),
)
def cicy_topology_catalog(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import CICY_CATALOG

    return {f"chi_{k}": int(CICY_CATALOG[k]().euler_characteristic()) for k in CICY_EULER}


@register(
    "cicy_mc_volumes",
    tier=0,
    description="Unbiased |Omega|^2 Monte Carlo volumes vs exact intersection numbers kappa(t) (quintic, bicubic, tetraquadric, Schoen).",
    checks=[
        Check(f"vol_ratio_{k}", 1.0, "sigma", 4.0, EXACT, err_metric=f"vol_ratio_err_{k}", ref_err=0.005)
        for k in ("quintic", "bicubic", "tetraquadric", "schoen")
    ],
    regression={f"vol_ratio_err_{k}": ("lower", 1.0) for k in ("quintic", "bicubic", "tetraquadric", "schoen")},
    tags=("exact", "sampling"),
)
def cicy_mc_volumes(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import CICY_CATALOG, make_points, pullback

    out: dict[str, Any] = {}
    n = ctx.size(4000, 1500)
    for i, key in enumerate(("quintic", "bicubic", "tetraquadric", "schoen")):
        cy = CICY_CATALOG[key]()
        t = np.ones(cy.F)
        pts = make_points(cy, "auto", n, _rng(ctx, i))
        g = pullback(cy.fs_G(pts["Z"], t), pts["J"])
        integrand = float(pts.get("rho_degree", 1.0)) * np.real(np.linalg.det(g)) / pts["Drho"]
        exact = float(cy.kappa(t))
        out[f"vol_ratio_{key}"] = float(np.mean(integrand) / exact)
        out[f"vol_ratio_err_{key}"] = float(np.std(integrand, ddof=1) / np.sqrt(len(integrand)) / exact)
        out[f"ess_{key}"] = float(pts.get("ess", np.nan))
    return out


@register(
    "toric_p11222_topology_and_volume",
    tier=0,
    description="Resolved toric P_11222[8] (h11 = 2): chi = -168, kappa(1, 1) = 20 and the unbiased GLSM Monte Carlo volume.",
    checks=[
        Check("chi", -168, "eq", source=EXACT),
        Check("kappa_11", 20.0, "abs", 1e-9, EXACT),
        Check("vol_ratio", 1.0, "abs", 0.05, EXACT),
    ],
    tags=("exact", "toric"),
)
def toric_p11222_topology_and_volume(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import make_toric_points, pullback, toric_p11222

    tcy = toric_p11222(seed=5)
    t = [1.0, 1.0]
    pts = make_toric_points(tcy, ctx.size(4000, 1500), _rng(ctx))
    g = pullback(tcy.glsm_G(pts["Z"], t), pts["J"])
    integrand = float(pts.get("rho_degree", 1.0)) * np.real(np.linalg.det(g)) / pts["Drho"]
    return {
        "chi": int(tcy.euler_characteristic()),
        "kappa_11": float(tcy.kappa(t)),
        "vol_ratio": float(np.mean(integrand) / tcy.kappa(t)),
    }


@register(
    "toric_p11226_orbifold_volume",
    tier=0,
    description=(
        "Non-unimodular Kreuzer-Skarke P_11226[12] (h11 = 2, Z3 orbifold cones): chi = -252, "
        "intersection ring, exact line roots on the degree-18 orbifold chart, and the GLSM "
        "Monte Carlo volume vs kappa(t) with batch errors."
    ),
    checks=[
        Check("chi", -252, "eq", source=CFKM_P11226),
        Check("kappa_111", 4, "eq", source=CFKM_P11226),
        Check("kappa_112", 2, "eq", source=CFKM_P11226),
        Check("kappa_122", 0, "eq", source=CFKM_P11226),
        Check("kappa_222", 0, "eq", source=CFKM_P11226),
        Check("max_cone_multiplicity", 3, "eq", source=EXACT),
        Check("line_root_dist_max", 1e-8, "le", source=EXACT),
        Check("vol_ratio", 1.0, "sigma", 4.0, EXACT, err_metric="vol_ratio_err", ref_err=0.005),
    ],
    regression={"vol_ratio_err": ("lower", 1.0)},
    tags=("exact", "toric", "sampling"),
)
def toric_p11226_orbifold_volume(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import make_toric_points, pullback, toric_p11226
    from calabio.geometry.toric import _sample_cone_lines

    tcy = toric_p11226(seed=1)
    t = tcy.interior_kahler_point()
    kappa = tcy.kappa(t)
    K = tcy.intersection_tensor()

    # Unpolished line roots on a degree-18 Z3 orbifold chart must lie on X (the pre-0.9.1
    # companion-matrix roots were off by up to ~1e-3 here, biasing the volume by ~8%).
    c_orb = max(range(len(tcy.cones)), key=lambda c: (tcy.cone_multiplicities[c], tcy.cone_degrees[c]))
    Z_raw = _sample_cone_lines(tcy, c_orb, ctx.size(40, 15), _rng(ctx, 99))
    Z_n, _ = tcy.normalize(Z_raw)
    P, dP = tcy.eval(Z_n, deriv=True)
    root_dist = np.abs(P[:, 0]) / np.linalg.norm(dP[:, 0, :], axis=1)

    # Roots on one CP^4 line are correlated: the error bar comes from independent batches.
    n_batches = ctx.size(8, 6)
    batch_means = []
    for b in range(n_batches):
        pts = make_toric_points(tcy, ctx.size(300, 100), _rng(ctx, b))
        g = pullback(tcy.glsm_G(pts["Z"], t), pts["J"])
        batch_means.append(float(np.mean(np.real(np.linalg.det(g)) / pts["Drho"])) / kappa)
    bm = np.asarray(batch_means)
    return {
        "chi": int(tcy.euler_characteristic()),
        "kappa_111": int(K[0, 0, 0]),
        "kappa_112": int(K[0, 0, 1]),
        "kappa_122": int(K[0, 1, 1]),
        "kappa_222": int(K[1, 1, 1]),
        "max_cone_multiplicity": int(max(tcy.cone_multiplicities)),
        "line_root_dist_max": float(root_dist.max()),
        "vol_ratio": float(bm.mean()),
        "vol_ratio_err": float(bm.std(ddof=1) / np.sqrt(len(bm))),
    }


# ----------------------------------------------------------------------------
# Literature reproductions (fast)
# ----------------------------------------------------------------------------


@register(
    "fermat_quintic_fs_sigma",
    tier=0,
    description="Fubini-Study sigma and log10 E on the Fermat quintic vs Headrick-Nassar's k = 1 values.",
    checks=[
        Check("sigma", HN_OPTIMAL_SIGMA[1].value, "sigma", 4.0, HN_OPTIMAL_SIGMA[1].source, err_metric="sigma_err"),
        Check("log10_E", HN_FS_LOG10_E[0.0].value, "abs", 0.03, HN_FS_LOG10_E[0.0].source),
    ],
    tags=("literature", "metrics"),
)
def fermat_quintic_fs_sigma(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import fermat_quintic, make_points, pullback

    fq = fermat_quintic(0.0)
    pts = make_points(fq, "auto", ctx.size(12000, 4000), _rng(ctx))
    g = pullback(fq.fs_G(pts["Z"], [1.0]), pts["J"])
    se = sigma_energy_with_errors(g, pts)
    se["log10_E"] = float(np.log10(se["E"]))
    se["n_points"] = int(len(pts["w"]))
    return se


@register(
    "dwork_fs_energy_sweep",
    tier=0,
    description="Fubini-Study log10 E along the Dwork family psi = 0.4, 0.8, 1.2 vs Headrick-Nassar Fig. 7.",
    checks=[
        Check(f"log10_E_psi{p}", HN_FS_LOG10_E[p].value, "abs", 0.04, HN_FS_LOG10_E[p].source) for p in (0.4, 0.8, 1.2)
    ],
    tags=("literature", "metrics", "moduli"),
)
def dwork_fs_energy_sweep(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import fermat_quintic, make_points, pullback

    out = {}
    for i, psi in enumerate((0.4, 0.8, 1.2)):
        cy = fermat_quintic(psi)
        pts = make_points(cy, "auto", ctx.size(8000, 3000), _rng(ctx, i))
        se = sigma_energy_with_errors(pullback(cy.fs_G(pts["Z"], [1.0]), pts["J"]), pts)
        out[f"log10_E_psi{psi}"] = float(np.log10(se["E"]))
        out[f"sigma_psi{psi}"] = se["sigma"]
    return out


@register(
    "fermat_quintic_optimal_algebraic_k2",
    tier=0,
    description="Headrick-Nassar optimal degree-2 algebraic metric on the Fermat quintic (no symmetry reduction) vs published sigma = 0.0543.",
    checks=[
        Check("sigma_test", HN_OPTIMAL_SIGMA[2].value, "rel", 0.08, HN_OPTIMAL_SIGMA[2].source),
        Check("sigma_donaldson_test", HN_OPTIMAL_SIGMA[2].value, "ge", source="balanced metric is not energy-optimal"),
    ],
    regression={"sigma_test": ("lower", 0.05)},
    tags=("literature", "metrics"),
)
def fermat_quintic_optimal_algebraic_k2(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import fermat_quintic, make_points
    from calabio.metrics import fit_optimal_algebraic_metric

    fq = fermat_quintic(0.0)
    tr = make_points(fq, "auto", ctx.size(1600, 800), _rng(ctx))
    te = make_points(fq, "auto", ctx.size(2000, 1000), _rng(ctx, 1))
    rec, _, _ = fit_optimal_algebraic_metric(fq, 2, tr, te, device=ctx.device, lbfgs_steps=ctx.size(80, 40))
    return {
        "sigma_test": rec["optimal_algebraic"]["sigma_test"],
        "sigma_train": rec["optimal_algebraic"]["sigma_train"],
        "log10_E_test": rec["optimal_algebraic"]["log10_E_test"],
        "sigma_donaldson_test": rec["donaldson"]["sigma_test"],
        "n_train": rec["n_train"],
        "n_test": rec["n_test"],
    }


# ----------------------------------------------------------------------------
# Moduli space, LCS & phenomenology conventions
# ----------------------------------------------------------------------------


@register(
    "kahler_moduli_metric_one_modulus",
    tier=0,
    description="Special-geometry Kahler moduli metric: G = 3 / (4 t^2) for h11 = 1 and exact scaling G(l t) = G(t) / l^2 on the tetraquadric.",
    checks=[Check("quintic_rel_err", 1e-12, "le", source=EXACT), Check("tq_scaling_rel_err", 1e-12, "le", source=EXACT)],
    tags=("exact", "moduli"),
)
def kahler_moduli_metric_one_modulus(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import CICY_CATALOG
    from calabio.metrics import kahler_moduli_metric

    t = 1.7
    G = kahler_moduli_metric(CICY_CATALOG["quintic"](), [t])
    tq = CICY_CATALOG["tetraquadric"]()
    t4 = np.array([1.0, 1.3, 0.8, 2.1])
    G1 = kahler_moduli_metric(tq, t4)
    G2 = kahler_moduli_metric(tq, 2.5 * t4)
    return {
        "quintic_G": float(G[0, 0]),
        "quintic_rel_err": float(abs(G[0, 0] - 3.0 / (4.0 * t**2)) / (3.0 / (4.0 * t**2))),
        "tq_scaling_rel_err": float(np.max(np.abs(G2 * 2.5**2 - G1)) / np.max(np.abs(G1))),
    }


@register(
    "dwork_lcs_zeta3_correction",
    tier=0,
    description="Dwork quintic LCS asymptotics of int |Omega|^2: the alpha'^3 zeta(3) chi term is resolved (full model fits, pure y^3 rejected).",
    checks=[
        Check("chi2_full_per_dof", 3.0, "le", source="special geometry (Candelas et al. 1991)"),
        Check("chi2_pure_per_dof", 10.0, "ge", source="pure y^3 must be excluded"),
    ],
    tags=("literature", "moduli"),
)
def dwork_lcs_zeta3_correction(ctx: BenchContext) -> dict[str, Any]:
    from calabio.metrics import dwork_lcs_asymptotics

    psis = [3.0, 5.0, 8.0, 13.0, 20.0, 32.0, 50.0]
    res = dwork_lcs_asymptotics(psis, n_samples=ctx.size(20000, 8000), seed=ctx.seed)
    dof = int(res["dof"])
    return {
        "chi2_full": float(res["chi2_full"]),
        "chi2_pure_cubic": float(res["chi2_pure_cubic"]),
        "dof": dof,
        "chi2_full_per_dof": float(res["chi2_full"]) / dof,
        "chi2_pure_per_dof": float(res["chi2_pure_cubic"]) / dof,
        "min_ess": float(np.min(res["ess"])),
    }


@register(
    "pdg_mixing_conventions",
    tier=0,
    description="CKM/PMNS extraction: PDG angles, delta and Jarlskog J recovered under random field rephasings (100 trials).",
    checks=[
        Check("max_angle_err", 1e-10, "le", source=EXACT),
        Check("max_delta_err", 1e-9, "le", source=EXACT),
        Check("max_J_err", 1e-13, "le", source=EXACT),
    ],
    tags=("exact", "pheno"),
)
def pdg_mixing_conventions(ctx: BenchContext) -> dict[str, Any]:
    from calabio.pheno import jarlskog_invariant, mixing_angles, pdg_matrix

    rng = _rng(ctx)
    a_err = d_err = j_err = 0.0
    for _ in range(100):
        th = rng.uniform(0.02, 1.5, size=3)
        delta = rng.uniform(-np.pi, np.pi)
        Du = np.diag(np.exp(1j * rng.uniform(0, 2 * np.pi, 3)))
        Dd = np.diag(np.exp(1j * rng.uniform(0, 2 * np.pi, 3)))
        V = Du @ pdg_matrix(th[0], th[1], th[2], delta) @ Dd
        ang = mixing_angles(V)
        a_err = max(a_err, *(abs(ang[f"theta{ij}"] - th[i]) for i, ij in enumerate(("12", "23", "13"))))
        d_err = max(d_err, abs(float(np.angle(np.exp(1j * (ang["delta"] - delta))))))
        s, c = np.sin(th), np.cos(th)
        J = c[0] * c[1] * c[2] ** 2 * s[0] * s[1] * s[2] * np.sin(delta)
        j_err = max(j_err, abs(ang["J"] - J), abs(jarlskog_invariant(V) - J))
    return {"max_angle_err": a_err, "max_delta_err": d_err, "max_J_err": j_err}

