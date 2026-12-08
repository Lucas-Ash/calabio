"""QA Phase 2: Universal Geometry — general CICYs, free quotients, toric CYs, and adaptive ESS."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from calabio.bases import TensorBasis
from calabio.geometry import (
    CICY_CATALOG,
    TORIC_CATALOG,
    EquivariantBasis,
    ToricCY,
    bicubic_z3,
    check_omega_invariance,
    ess_diagnostics,
    fermat_quintic,
    make_adaptive_toric_points,
    make_points,
    make_quotient_points,
    make_toric_points,
    optimize_mixture_weights,
    pullback,
    quintic,
    quintic_z5,
    tempered_resample,
    tetraquadric,
    tetraquadric_z2xz2,
    toric_p11222,
    toric_quintic,
    toric_tetraquadric,
)
from calabio.operators import Geometry, laplacian_matrices, spectrum


# ----------------------------------------------------------------------------
# 2.1 General CICY Catalog, Topology & Automatic Homotopy/Crofton Sampler
# ----------------------------------------------------------------------------


EXPECTED_CICY_TOPOLOGY = {
    "quintic": (-200, [50.0]),
    "fermat_quintic": (-200, [50.0]),
    "p5_24": (-176, [56.0]),
    "p5_33": (-144, [54.0]),
    "p6_223": (-144, [60.0]),
    "p7_2222": (-128, [64.0]),
    "bicubic": (-162, [36.0, 36.0]),
    "p1_p3_24": (-168, [24.0, 44.0]),
    "p2_p3_coupled": (-120, [36.0, 44.0]),
    "p1_p1_p2": (-144, [24.0, 24.0, 36.0]),
    "tian_yau": (-18, [36.0, 36.0]),
    "schoen": (0, [36.0, 36.0, 0.0]),
    "tetraquadric": (-128, [24.0, 24.0, 24.0, 24.0]),
    "five_p1": (-80, [24.0, 24.0, 24.0, 24.0, 24.0]),
}


def test_cicy_catalog_exact_topological_invariants():
    for name, (exp_chi, exp_c2) in EXPECTED_CICY_TOPOLOGY.items():
        cy = CICY_CATALOG[name]()
        assert cy.euler_characteristic() == exp_chi, f"{name}: wrong chi"
        assert np.allclose(cy.c2(), exp_c2, atol=1e-10), f"{name}: wrong c2"


@pytest.mark.parametrize(
    "name,n_samples",
    [
        ("quintic", 150),
        ("p5_24", 40),
        ("p5_33", 40),
        ("p6_223", 35),
        ("p7_2222", 20),
        ("bicubic", 200),
        ("p1_p3_24", 200),
        ("p2_p3_coupled", 40),
        ("p1_p1_p2", 250),
        ("tian_yau", 30),
        ("schoen", 40),
        ("five_p1", 60),
    ],
)
def test_general_cicy_sampler_across_codimensions_and_h11(name, n_samples):
    cy = CICY_CATALOG[name]()
    rng = np.random.default_rng(10)
    pts = make_points(cy, kind="auto", n_samples=n_samples, rng=rng, holomorphic=True)

    # Defining polynomials vanish to near machine precision & ESS is healthy
    assert pts["resid"] < 1e-12
    assert pts["ess"] > 0.30

    # MC volume matches exact topological kappa(1, ..., 1)
    t = np.ones(cy.F)
    gfs = pullback(cy.fs_G(pts["Z"], t), pts["J"])
    vol_mc = float(np.mean(np.real(np.linalg.det(gfs)) / pts["Drho"]))
    vol_exact = cy.kappa(t)
    assert vol_mc == pytest.approx(vol_exact, rel=0.08)

    # Poincare residue patch invariance
    Z_sub = pts["Z"][:12]
    Z0, J0, d0, om0 = cy.residue_data(Z_sub, rank=0, patch_rank=0, holomorphic=True)
    Z1, J1, d1, _ = cy.residue_data(Z_sub, rank=0, patch_rank=1, holomorphic=True)
    eta0 = np.real(np.linalg.det(pullback(cy.fs_G(Z0, t), J0))) * d0
    eta1 = np.real(np.linalg.det(pullback(cy.fs_G(Z1, t), J1))) * d1
    assert np.allclose(eta0, eta1, rtol=1e-9)
    assert np.allclose(np.abs(om0) ** 2 * d0, 1.0, rtol=1e-12)


# ----------------------------------------------------------------------------
# 2.2 Free Discrete Quotients X / Gamma & Equivariant Bases (Wilson Lines)
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory,expected_order",
    [
        (quintic_z5, 5),
        (tetraquadric_z2xz2, 4),
        (bicubic_z3, 3),
    ],
)
def test_free_quotients_symmetry_omega_and_volume(factory, expected_order):
    cy, sym = factory(seed=7)
    assert sym.order == expected_order

    pts = make_quotient_points(cy, sym, n_samples=60, rng=np.random.default_rng(1), holomorphic=True)
    assert pts["resid"] < 1e-12
    assert pts["quotient_order"] == expected_order

    # Fixed-point-free check on sampled points
    assert sym.check_free_action(pts["Z"]) > 0.15

    # Defining polynomial invariance under Gamma
    P0 = cy.eval(pts["Z"][:40], deriv=False)
    for g_idx in range(1, sym.order):
        Pg = cy.eval(sym.act(pts["Z"][:40], g_idx), deriv=False)
        assert np.max(np.abs(Pg)) < 1e-12
        assert np.max(np.abs(P0)) < 1e-12

    # Exact complex phase invariance g^* Omega = Omega
    om_check = check_omega_invariance(cy, sym, pts["Z"][:25])
    assert om_check["max_rel_complex_err"] < 1e-11
    assert om_check["max_rel_mag_err"] < 1e-11

    # Quotient volume Vol(X/Gamma) = kappa(t) / |Gamma|
    t = np.ones(cy.F)
    gfs = pullback(cy.fs_G(pts["Z"], t), pts["J"])
    vol_q = float(pts["rho_degree"] * np.mean(np.real(np.linalg.det(gfs)) / pts["Drho"]))
    assert vol_q == pytest.approx(cy.kappa(t) / expected_order, rel=0.05)


def test_equivariant_basis_trivial_and_wilson_line_characters():
    cy, sym = quintic_z5(seed=2)
    pts = make_quotient_points(cy, sym, n_samples=60, rng=np.random.default_rng(0))
    tb = TensorBasis.functions(cy, 1)

    # Trivial character (invariant functions on X / Z_5) + non-trivial Wilson-line character
    zeta = np.exp(2j * np.pi / 5.0)
    # Match group element ordering in sym.elements by measuring eigenvalues of g^k
    z_test = pts["Z"][:20]
    j_test = pts["J"][:20]

    eq_inv = EquivariantBasis(tb, sym)
    assert 0 < eq_inv.B < tb.B
    F0 = eq_inv.eval(z_test, j_test)["f"]
    for g_idx in range(1, sym.order):
        Fg = eq_inv.eval(sym.act(z_test, g_idx), j_test)["f"]
        assert np.allclose(Fg, F0, atol=1e-10, rtol=1e-10)

    # Non-trivial Wilson-line character: determine exact power k for each element of Z_5
    # For g_k = diag(1, zeta^k, zeta^{2k}, ...), element[i][1,1] = zeta^k
    wilson_char = [complex(sym.elements[i][1, 1]) for i in range(sym.order)]
    assert abs(wilson_char[1] - zeta) < 1e-10 or abs(abs(wilson_char[1]) - 1.0) < 1e-10
    eq_w = EquivariantBasis(tb, sym, character=wilson_char)
    assert eq_w.B > 0
    Fw0 = eq_w.eval(z_test, j_test)["f"]
    for g_idx in range(1, sym.order):
        Fwg = eq_w.eval(sym.act(z_test, g_idx), j_test)["f"]
        assert np.allclose(Fwg, wilson_char[g_idx] * Fw0, atol=1e-10, rtol=1e-10)

    # Verify EquivariantBasis plugs directly into Geometry + Laplacian (CPU and CUDA if available)
    t = np.ones(cy.F)
    gfs = pullback(cy.fs_G(pts["Z"], t), pts["J"])
    dev = "cuda" if torch.cuda.is_available() else None
    geo = Geometry(cy, pts, gfs, t, device=dev)
    E, O = laplacian_matrices(geo, eq_inv)
    lam, _, T = spectrum(E, O, device=dev)
    assert T.shape[1] == eq_inv.B
    assert abs(lam[0]) < 1e-10
    assert lam[1] > 0.0


# ----------------------------------------------------------------------------
# 2.3 Native Toric Hypersurfaces (h^{1,1} = 1..5) & CYTools Adapter
# ----------------------------------------------------------------------------


EXPECTED_TORIC_SPECS = {
    "toric_quintic": (1, -200, [50.0], [1.0]),
    "toric_p11222": (2, -168, [56.0, 24.0], [1.0, 1.0]),
    "toric_bicubic": (2, -162, [36.0, 36.0], [1.0, 1.0]),
    "toric_p1xp1xp2": (3, -144, [24.0, 24.0, 36.0], [1.0, 1.0, 1.0]),
    "toric_tetraquadric": (4, -128, [24.0, 24.0, 24.0, 24.0], [1.0, 1.0, 1.0, 1.0]),
    "toric_p1xp1xdp2": (5, -112, [24.0, 24.0, -12.0, 24.0, 24.0], [1.0, 1.0, 1.0, 2.0, 2.0]),
}


@pytest.mark.parametrize("name", list(EXPECTED_TORIC_SPECS.keys()))
def test_toric_hypersurfaces_topology_residue_and_volume(name):
    exp_h11, exp_chi, exp_c2, t_vec = EXPECTED_TORIC_SPECS[name]
    tcy = TORIC_CATALOG[name](seed=3)
    assert tcy.h11 == exp_h11
    assert tcy.euler_characteristic() == exp_chi
    assert np.allclose(tcy.c2(), exp_c2, atol=1e-10)

    t = np.array(t_vec, dtype=float)
    pts = make_toric_points(tcy, n_samples=250, rng=np.random.default_rng(0), holomorphic=True)
    assert pts["resid"] < 1e-12

    # Exact patch invariance across overlapping maximal cones & elimination ranks
    Z_sub = pts["Z"][:20]
    Z0, J0, d0, om0 = tcy.residue_data(Z_sub, rank=0, patch_rank=0, holomorphic=True)
    Z1, J1, d1, _ = tcy.residue_data(Z_sub, rank=1, patch_rank=0, holomorphic=True)
    Z2, J2, d2, _ = tcy.residue_data(Z_sub, rank=0, patch_rank=1, holomorphic=True)
    eta0 = np.real(np.linalg.det(pullback(tcy.glsm_G(Z0, t), J0))) * d0
    eta1 = np.real(np.linalg.det(pullback(tcy.glsm_G(Z1, t), J1))) * d1
    eta2 = np.real(np.linalg.det(pullback(tcy.glsm_G(Z2, t), J2))) * d2
    assert np.allclose(eta0, eta1, rtol=1e-11)
    assert np.allclose(eta0, eta2, rtol=1e-10)
    assert np.allclose(np.abs(om0) ** 2 * d0, 1.0, rtol=1e-12)

    # Unbiased MC volume matches exact toric kappa(t)
    g_glsm = pullback(tcy.glsm_G(pts["Z"], t), pts["J"])
    vol_mc = float(np.mean(np.real(np.linalg.det(g_glsm)) / pts["Drho"]))
    vol_ex = tcy.kappa(t)
    assert vol_mc == pytest.approx(vol_ex, rel=0.06)


def test_toric_glsm_metric_matches_cicy_fs_metric_identically():
    """On product ambients (P^4 and (P^1)^4), ToricCY.glsm_G must equal CICY.fs_G to machine precision."""
    rng = np.random.default_rng(11)
    for cy_cicy, cy_toric, t in [
        (quintic(seed=1), toric_quintic(seed=1), np.array([2.3])),
        (tetraquadric(seed=1), toric_tetraquadric(seed=1), np.array([0.8, 1.7, 2.5, 1.1])),
    ]:
        Z = (rng.normal(size=(30, cy_cicy.nh)) + 1j * rng.normal(size=(30, cy_cicy.nh))) / np.sqrt(2)
        G_fs = cy_cicy.fs_G(Z, t)
        G_glsm = cy_toric.glsm_G(Z, t)
        assert np.allclose(G_glsm, G_fs, rtol=1e-12, atol=1e-12)


def test_toric_from_cytools_adapter_with_mock():
    """Verify ToricCY.from_cytools cleanly translates CYTools conventions (origin at index 0)."""
    ref = toric_p11222(seed=5)

    class _MockPoly:
        def points(self):
            return np.vstack([np.zeros((1, 4), dtype=int), ref.rays])

    class _MockTri:
        def points(self, as_indices=False):
            return list(range(len(ref.rays) + 1))

        def simplices(self):
            return [(0, *(i + 1 for i in cone)) for cone in ref.cones]

    class _MockCYToolsCY:
        def triangulation(self):
            return _MockTri()

        def polytope(self):
            return _MockPoly()

        def glsm_charge_matrix(self):
            # CYTools prepends origin charge = -sum(Q_i)
            origin_col = -ref.glsm.sum(axis=1, keepdims=True)
            return np.hstack([origin_col, ref.glsm])

    adapted = ToricCY.from_cytools(_MockCYToolsCY(), name="MockP11222", seed=5)
    assert adapted.h11 == 2
    assert adapted.euler_characteristic() == -168
    assert np.allclose(adapted.c2(), [56.0, 24.0])
    assert adapted.kappa([1.0, 1.0]) == pytest.approx(20.0)


# ----------------------------------------------------------------------------
# 2.4 Adaptive Importance Sampling & ESS Diagnostics
# ----------------------------------------------------------------------------


def test_adaptive_importance_sampling_and_ess_diagnostics():
    tcy = toric_p11222(seed=2)
    t = np.array([1.0, 1.0])

    # Adaptive mixture weight optimizer + tempered resampling boosts ESS well above 0.5
    pts = make_adaptive_toric_points(
        tcy, n_samples=250, rng=np.random.default_rng(0), pilot_samples=100, resample_beta=0.5
    )
    diag = ess_diagnostics(pts)
    assert diag["ess"] > 0.55
    assert diag["warning"] is None

    # Volume remains strictly unbiased after tempered resampling
    g = pullback(tcy.glsm_G(pts["Z"], t), pts["J"])
    vol_mc = float(np.mean(np.real(np.linalg.det(g)) / pts["Drho"]))
    assert vol_mc == pytest.approx(tcy.kappa(t), rel=0.06)

    # Low-ESS warning triggers cleanly when threshold is violated
    bad_pts = dict(w=np.array([100.0] + [0.01] * 99), dpb2=np.ones(100))
    with pytest.warns(UserWarning, match="Low effective sample size"):
        d_bad = ess_diagnostics(bad_pts, warn_threshold=0.2, emit_warning=True)
    assert d_bad["ess"] < 0.05
    assert d_bad["warning"] is not None

    # Convex mixture optimizer decreases variance objective on synthetic anisotropic densities
    rng = np.random.default_rng(3)
    R = np.column_stack([rng.uniform(0.01, 0.1, size=200), rng.uniform(1.0, 3.0, size=200)])
    dpb = np.ones(200)
    pi_unif = np.array([0.5, 0.5])
    w0 = 1.0 / (dpb * (R @ pi_unif))
    pi_opt = optimize_mixture_weights(R, w0, dpb)
    assert pi_opt[1] > pi_opt[0]
    obj_unif = float(np.sum((w0 / w0.sum()) / (dpb * (R @ pi_unif))))
    obj_opt = float(np.sum((w0 / w0.sum()) / (dpb * (R @ pi_opt))))
    assert obj_opt < obj_unif
