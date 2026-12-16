"""Comprehensive QA & Visual QA tests for:
  1. Non-unimodular simplicial Kreuzer-Skarke toric CYs, ToricCY.from_polytope, & ToricCY.from_cytools
  2. True Kahler & Complex-Structure Weil-Petersson moduli-space metrics & geodesics
  3. Exact PyTorch autograd neural curvature verification (CICY & non-unimodular Toric)
  4. Literature-standard normalized HYM residuals (abelian & non-abelian)
"""
from __future__ import annotations


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from calabio.bundles import MonadBundle
from calabio.geometry import (
    ToricCY,
    bicubic,
    fermat_quintic,
    make_points,
    make_toric_points,
    pullback,
    tetraquadric,
    toric_p11112,
    toric_p11125,
    toric_p11169,
    toric_p11226,
)
from calabio.metrics import (
    DirectMetric,
    NeuralMetricDataset,
    PhiNetworkMetric,
    kahler_moduli_geodesic,
    kahler_moduli_metric,
    numerical_kahler_moduli_metric,
    train_neural_metric,
    triple_intersection_tensor,
    verify_metric,
    verify_metric_autograd,
    weil_petersson_distance,
    weil_petersson_metric,
)
from calabio.operators import (
    Geometry,
    NonAbelianHYMDataset,
    NonAbelianHYMModel,
    curvature_norm_F0,
    eval_nonabelian_curvature,
    hym_residual_metrics,
    hym_solve_hybrid,
    lambda_F0,
    train_nonabelian_hym,
)

from _qa_paths import QA_FIG_DIR as QA_DIR  # noqa: E402


# ============================================================================
# 1. Non-Unimodular Simplicial KS Toric Support & CYTools Adapter Tests
# ============================================================================


@pytest.mark.parametrize(
    "name,factory,expected_h11,expected_chi,expected_mults",
    [
        ("P11112[6]", toric_p11112, 1, -204, [1, 2]),
        ("P11125[10]", toric_p11125, 1, -288, [1, 2, 5]),
        ("P11169[18]", toric_p11169, 2, -540, [1, 2, 3]),
        ("P11226[12]", toric_p11226, 2, -252, [1, 3]),
    ],
)
def test_non_unimodular_ks_toric_invariants_and_patch_invariance(
    name: str,
    factory,
    expected_h11: int,
    expected_chi: int,
    expected_mults: list[int],
) -> None:
    tcy = factory(seed=1)
    assert tcy.h11 == expected_h11
    assert tcy.euler_characteristic() == expected_chi
    assert not tcy.is_ambient_smooth
    assert tcy.is_smooth_hypersurface
    assert sorted(set(tcy.cone_multiplicities)) == expected_mults

    # Mori / Kahler cone check
    t = tcy.interior_kahler_point()
    assert tcy.is_in_kahler_cone(t)
    assert not tcy.is_in_kahler_cone(-t)

    # Unbiased Crofton sampling + exact patch invariance of eta across orbifold cones.
    # 400 lines give a ~2-6% MC standard error on these models (P11125 is the noisiest);
    # the sigma-level bias check lives in test_non_unimodular_toric_volume_unbiased (slow).
    pts = make_toric_points(tcy, n_samples=400, rng=np.random.default_rng(0), holomorphic=True)
    assert pts["resid"] < 1e-11
    g = pullback(tcy.glsm_G(pts["Z"], t), pts["J"])
    vol_mc = float(np.mean(np.real(np.linalg.det(g)) / pts["Drho"]))
    vol_ex = tcy.kappa(t)
    assert abs(vol_mc - vol_ex) / vol_ex < 0.15

    Z0, J0, dpb0, _ = tcy.residue_data(pts["Z"][:40], patch_rank=0, holomorphic=True)
    Z1, J1, dpb1, _ = tcy.residue_data(pts["Z"][:40], patch_rank=1, holomorphic=True)
    eta0 = np.real(np.linalg.det(pullback(tcy.glsm_G(Z0, t), J0))) * dpb0
    eta1 = np.real(np.linalg.det(pullback(tcy.glsm_G(Z1, t), J1))) * dpb1
    patch_err = float(np.max(np.abs(eta0 - eta1) / np.maximum(eta0, 1e-30)))
    assert patch_err < 1e-10


def test_toric_line_roots_lie_on_hypersurface_before_polish() -> None:
    """Regression test for the high-degree line-root bias on orbifold charts.

    The degree-24 charts of P11169[18] used to return ~8% of companion-matrix roots with
    errors ~1e-3; the later chart-wise Newton polish then moved them *off their sampled
    line*, so the points no longer followed the Crofton density used for the weights and
    the MC volume was biased high by ~8%. Roots must now be accurate along the line itself.
    """
    from calabio.geometry.toric import _sample_cone_lines

    tcy = toric_p11169(seed=1)
    c_idx = int(np.argmax(tcy.cone_degrees))
    deg = tcy.cone_degrees[c_idx]
    assert deg == 24
    n_lines = 40
    Z_raw = _sample_cone_lines(tcy, c_idx, n_lines, np.random.default_rng(3))
    assert Z_raw.shape == (n_lines * deg, tcy.r)
    Z_n, _ = tcy.normalize(Z_raw)
    # Distance-to-X estimate |p| / |dp|: old roots reached ~1e-3; refined ones sit at
    # <= ~1e-10 (limited only by the conditioning of near-double roots on a few lines).
    P, dP = tcy.eval(Z_n, deriv=True)
    dist = np.abs(P[:, 0]) / np.linalg.norm(dP[:, 0, :], axis=1)
    assert float(np.max(dist)) < 1e-8

    # Each line still contributes deg distinct intersection points (Aberth keeps roots apart)
    u = tcy.gauge_fix_cone(Z_raw, c_idx)[:, list(tcy.cones[c_idx])].reshape(deg, n_lines, 4)
    for line in range(n_lines):
        pts_line = u[:, line, :]
        dist = np.linalg.norm(pts_line[:, None, :] - pts_line[None, :, :], axis=2)
        dist[np.arange(deg), np.arange(deg)] = np.inf
        assert float(np.min(dist)) > 1e-8


@pytest.mark.slow
@pytest.mark.parametrize("factory", [toric_p11169, toric_p11226])
def test_non_unimodular_toric_volume_unbiased(factory) -> None:
    """MC volume of the GLSM metric matches kappa(t) at the ~1% level on h11=2 orbifolds."""
    tcy = factory(seed=1)
    t = tcy.interior_kahler_point()
    kappa = tcy.kappa(t)
    batch_means = []
    for b in range(8):
        pts = make_toric_points(tcy, n_samples=200, rng=np.random.default_rng(100 + b))
        g = pullback(tcy.glsm_G(pts["Z"], t), pts["J"])
        batch_means.append(float(np.mean(np.real(np.linalg.det(g)) / pts["Drho"])) / kappa)
    bm = np.asarray(batch_means)
    # Roots of one line are correlated, so the error bar comes from independent batches.
    se = float(bm.std(ddof=1) / np.sqrt(len(bm)))
    assert abs(bm.mean() - 1.0) < max(4.0 * se, 0.02)
    assert abs(bm.mean() - 1.0) < 0.05


def test_toric_from_polytope_non_unimodular() -> None:
    # Raw 4D Kreuzer-Skarke reflexive polytope vertices for P_{11169}[18]
    verts = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [-9, -6, -1, -1]],
        dtype=int,
    )
    tcy = ToricCY.from_polytope(verts, name="KS_P11169", seed=0)
    assert tcy.r == 6
    assert tcy.h11 == 2
    assert tcy.euler_characteristic() == -540
    assert not tcy.is_ambient_smooth
    assert tcy.is_smooth_hypersurface
    assert sorted(set(tcy.cone_multiplicities)) == [1, 2, 3]


def test_toric_from_cytools_adapter_all_entry_types() -> None:
    """Test ToricCY.from_cytools with CYTools-API-compliant CalabiYau, Triangulation, and Polytope mocks,
    including non-unimodular cones and non-zero origin placement."""
    # P_{11169}[18] points with origin placed at index 2 (not index 0!) to test general origin handling
    p11169 = toric_p11169()
    pts_with_origin = np.vstack([p11169.rays[:2], np.zeros((1, 4), dtype=int), p11169.rays[2:]])
    # Map original ray index i -> index in pts_with_origin
    rmap = {i: (i if i < 2 else i + 1) for i in range(6)}
    simplices_cytools = [[2] + [rmap[i] for i in c] for c in p11169.cones]
    # GLSM charge matrix including origin column at position 2 (sum = -anticanonical)
    glsm_with_origin = np.hstack([
        p11169.glsm[:, :2],
        -p11169.glsm.sum(axis=1, keepdims=True),
        p11169.glsm[:, 2:],
    ])

    class _MockPoly:
        def points(self):
            return pts_with_origin

        def triangulate(self):
            return _MockTri()

    class _MockTri:
        def points(self, as_indices: bool = False):
            return list(range(len(pts_with_origin))) if as_indices else pts_with_origin

        def simplices(self):
            return simplices_cytools

        def get_cy(self):
            return _MockCY()

    class _MockCY:
        def triangulation(self):
            return _MockTri()

        def polytope(self):
            return _MockPoly()

        def glsm_charge_matrix(self):
            return glsm_with_origin

    for obj in (_MockCY(), _MockTri(), _MockPoly()):
        tcy = ToricCY.from_cytools(obj, name="MockCYTools_P11169", seed=3)
        assert tcy.h11 == 2
        assert tcy.euler_characteristic() == -540
        assert sorted(set(tcy.cone_multiplicities)) == [1, 2, 3]
        assert tcy.is_smooth_hypersurface


# ============================================================================
# 2. True Moduli-Space Metric Tests (Kahler & Weil-Petersson)
# ============================================================================


def test_kahler_moduli_metric_and_geodesic_exact() -> None:
    # 1-modulus Quintic: G^K = 3 / (4 t^2), exact geodesic distance d(1, 4) = sqrt(3/2) ln(4)
    fq = fermat_quintic(0.0)
    G_q = kahler_moduli_metric(fq, [2.0])
    assert G_q.shape == (1, 1)
    assert np.isclose(G_q[0, 0], 3.0 / (4.0 * 4.0), rtol=1e-12)

    geo1 = kahler_moduli_geodesic(fq, [1.0], [4.0])
    assert geo1["success"]
    assert np.isclose(geo1["distance"], np.sqrt(1.5) * np.log(4.0), rtol=5e-4)

    # Multi-modulus Swiss-cheese P_{11169}[18]: geodesic <= straight line and >= volume lower bound
    p11169 = toric_p11169()
    kap = triple_intersection_tensor(p11169)
    assert np.isclose(kap[0, 0, 0], 9.0, atol=1e-10)
    assert np.isclose(kap[0, 0, 1], 3.0, atol=1e-10)
    assert np.isclose(kap[0, 1, 1], 1.0, atol=1e-10)
    assert np.isclose(kap[1, 1, 1], 0.0, atol=1e-10)
    geo2 = kahler_moduli_geodesic(p11169, [1.0, 1.0], [3.0, 0.5])
    assert geo2["success"]
    assert geo2["distance"] <= geo2["straight_line_distance"] + 1e-6
    assert geo2["distance"] >= geo2["volume_distance_lower_bound"] - 1e-6


def test_numerical_zamolodchikov_hodge_bound() -> None:
    tq = tetraquadric()
    pts = make_points(tq, n_samples=1000, rng=np.random.default_rng(0))
    t_pt = np.array([1.2, 1.8, 0.9, 1.5])
    res = numerical_kahler_moduli_metric(
        tq, pts, t_pt, lambda tv: pullback(tq.fs_G(pts["Z"], tv), pts["J"])
    )
    assert res["G_num"].shape == (4, 4)
    # Hodge variational bound: G_num >= G_exact (smallest excess eigenvalue >= -MC noise)
    assert float(res["excess_eigenvalues"].min()) > -2e-3
    assert float(res["excess_eigenvalues"].max()) > 1e-3  # FS is non-harmonic transversely


@pytest.mark.slow
def test_weil_petersson_dwork_quintic_conifold() -> None:
    wp0 = weil_petersson_metric(fermat_quintic, 0.0, n_samples=1500, h=2e-2, seed=0)
    assert 0.14 < wp0["G_wp"] < 0.26  # CDGP (1991) exact value ~ 0.195

    # Exact holomorphic gauge invariance: scaling p(z; psi) -> exp(0.7 psi) p(z; psi) leaves G^WP invariant!
    def _rescaled_quintic(psi):
        cy = fermat_quintic(psi)
        cy.c = [cy.c[0] * np.exp(0.7 * psi)]
        return cy

    wp0_gauge = weil_petersson_metric(_rescaled_quintic, 0.0, n_samples=1500, h=2e-2, seed=0)
    assert abs(wp0["G_wp"] - wp0_gauge["G_wp"]) < 1e-9

    # Large-complex-structure (LCS) asymptotic falloff: G^WP ~ 3 / (4 |psi|^2 log^2|psi|) << G^WP(0)
    wp_lcs = weil_petersson_metric(fermat_quintic, 3.0, n_samples=1200, h=5e-2, seed=0)
    assert 0.0 < wp_lcs["G_wp"] < 0.35 * wp0["G_wp"]

    dist = weil_petersson_distance(
        fermat_quintic, np.linspace(0.0, 0.6, 4), n_samples=600, h=2e-2, seed=0
    )
    assert dist["distance"] > 0.25


# ============================================================================
# 3. Autograd Neural Curvature Engine Tests
# ============================================================================


@pytest.mark.slow
def test_autograd_curvature_matches_fd_and_hits_machine_epsilon_kahler() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fq = fermat_quintic(0.0)
    pts = make_points(fq, n_samples=60, rng=np.random.default_rng(0))

    # PhiNetworkMetric (CICY) — default verify_metric auto-dispatches to autograd!
    torch.manual_seed(0)
    phi_m = PhiNetworkMetric(fq, hidden=32, depth=2, activation="square", device=dev)
    with torch.no_grad():
        phi_m.mlp.out_proj.weight.normal_(0, 0.02)
    va = verify_metric(fq, pts, [1.0], phi_m, n_points=96, check_patches=True)
    vf = verify_metric(fq, pts, [1.0], phi_m, n_points=96, method="fd", check_patches=False)
    assert va["curvature_method"] == "autograd"
    assert vf["curvature_method"] == "fd"
    assert va["kahler_error"] < 1e-13  # 10^7x tighter than FD!
    assert abs(va["ricci_scalar_measure"] - vf["ricci_scalar_measure"]) / vf["ricci_scalar_measure"] < 1e-5
    assert abs(va["chi_gb"] - vf["chi_gb"]) / max(abs(vf["chi_gb"]), 1.0) < 1e-4

    # DirectMetric (non-Kahler CICY) — exact non-zero torsion match!
    torch.manual_seed(1)
    dir_m = DirectMetric(fq, hidden=32, depth=2, activation="gelu", device=dev)
    with torch.no_grad():
        for p in dir_m.parameters():
            if p.ndim >= 2:
                p.add_(0.02 * torch.randn_like(p))
    va_d = verify_metric_autograd(fq, pts, [1.0], dir_m, n_points=64, check_patches=False)
    vf_d = verify_metric(fq, pts, [1.0], dir_m, n_points=64, method="fd", check_patches=False)
    assert abs(va_d["kahler_error"] - vf_d["kahler_error"]) / vf_d["kahler_error"] < 1e-4
    assert abs(va_d["ricci_scalar_measure"] - vf_d["ricci_scalar_measure"]) / vf_d["ricci_scalar_measure"] < 1e-5

    # Non-unimodular Toric P11112[6] PhiNetworkMetric — exact 2-step IFT GLSM autograd!
    tcy = toric_p11112(seed=1)
    tpts = make_toric_points(tcy, n_samples=40, rng=np.random.default_rng(0))
    torch.manual_seed(2)
    t_m = PhiNetworkMetric(tcy, hidden=32, depth=2, activation="square", device=dev)
    with torch.no_grad():
        t_m.mlp.out_proj.weight.normal_(0, 0.02)
    va_t = verify_metric_autograd(tcy, tpts, [1.0], t_m, n_points=64, check_patches=False)
    vf_t = verify_metric(tcy, tpts, [1.0], t_m, n_points=64, method="fd", check_patches=False)
    assert va_t["kahler_error"] < 1e-13
    assert abs(va_t["ricci_scalar_measure"] - vf_t["ricci_scalar_measure"]) / vf_t["ricci_scalar_measure"] < 1e-5


# ============================================================================
# 4. Normalized HYM Residuals Tests
# ============================================================================


def test_hym_normalized_residuals_scale_invariant_abelian_and_nonabelian() -> None:
    # Abelian line bundle scale-invariance under g -> 5.5 g
    tq = tetraquadric()
    pts = make_points(tq, n_samples=300, rng=np.random.default_rng(0))
    t = [1.0, 2.0, 1.5, 1.0]
    g1 = pullback(tq.fs_G(pts["Z"], t), pts["J"])
    geo1 = Geometry(tq, pts, g1, t)
    geo2 = Geometry(tq, pts, 5.5 * g1, t)
    d = [1, -2, 0, 0]
    lf1 = lambda_F0(geo1, d)
    c1 = float(np.sum(geo1.v * lf1))
    m1 = hym_residual_metrics(geo1.v, lf1 - c1, ref_dev=lf1 - c1, ref_lf0=lf1, curv_norm=curvature_norm_F0(geo1, d), rank=1)
    lf2 = lambda_F0(geo2, d)
    c2 = float(np.sum(geo2.v * lf2))
    m2 = hym_residual_metrics(geo2.v, lf2 - c2, ref_dev=lf2 - c2, ref_lf0=lf2, curv_norm=curvature_norm_F0(geo2, d), rank=1)
    assert abs(m1["sigma_hym_curv"] - m2["sigma_hym_curv"]) < 1e-13
    assert 0.0 < m1["sigma_hym_curv"] < np.sqrt(3.0)

    # Hybrid line bundle solver exposes normalized residuals & reduces sigma_hym_curv
    res_hyb = hym_solve_hybrid(geo1, tq, d, adam_epochs=15, lbfgs_steps=10, hidden=32, depth=2)
    assert res_hyb["sigma_hym_curv"] < res_hyb["sigma_hym_curv_ref"]
    assert res_hyb["sigma_hym_rel"] < 0.8

    # Non-abelian Monad bundle normalized residuals
    bc = bicubic()
    pts_b = make_points(bc, n_samples=150, rng=np.random.default_rng(0))
    tb = [1.0, 1.0]
    gb = pullback(bc.fs_G(pts_b["Z"], tb), pts_b["J"])
    mon = MonadBundle(bc, B_charges=[[1, 0], [1, 0], [0, 1], [0, 1]], C_charges=[[2, 2]], seed=0)
    ds = NonAbelianHYMDataset(bc, mon, pts_b, gb, tb)
    ev0 = eval_nonabelian_curvature(ds)
    assert 0.0 < ev0["sigma_hym_curv"] < np.sqrt(3.0)
    assert np.isclose(ev0["sigma_hym_rel"], 1.0, atol=1e-12)
    assert np.isclose(ev0["l1_hym_per_rank"], ev0["l1_hym"] / np.sqrt(mon.rank), rtol=1e-12)


# ============================================================================
# 5. Visual QA-16: Observable Verification Figure for All Four Upgrades
# ============================================================================


@pytest.mark.slow
def test_visual_qa_16_toric_moduli_autograd_hym() -> None:
    """Generate QA-16 confirming non-unimodular KS toric, moduli-space geodesics/WP,
    autograd curvature precision, and normalized HYM residuals."""
    QA_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # (a) Train PhiNetworkMetric on non-unimodular P_{11112}[6] (|det|=2 orbifold ambient!)
    tcy = toric_p11112(seed=1)
    pts_tr = make_toric_points(tcy, n_samples=900, rng=np.random.default_rng(10))
    pts_te = make_toric_points(tcy, n_samples=250, rng=np.random.default_rng(11))
    ds_tr = NeuralMetricDataset(tcy, pts_tr, [1.0], device=dev)
    ds_te = NeuralMetricDataset(tcy, pts_te, [1.0], device=dev)
    torch.manual_seed(0)
    m_tor = PhiNetworkMetric(tcy, hidden=48, depth=2, activation="square", device=dev)
    hist_tor = train_neural_metric(
        m_tor, ds_tr, ds_te, tcy, adam_epochs=40, batch_size=1024, lr=3e-3,
        lbfgs_steps=30, lbfgs_log_every=10, verbose=False,
    )
    va_tor = verify_metric_autograd(tcy, pts_te, [1.0], m_tor, n_points=128, check_patches=False)
    vf_tor = verify_metric(tcy, pts_te, [1.0], m_tor, n_points=128, method="fd", check_patches=False)

    # (b) Moduli-space: Dwork Quintic Weil-Petersson metric G^WP(psi) approaching conifold psi=1
    psis = [0.0, 0.25, 0.5, 0.7, 0.85, 0.93]
    g_wps = [weil_petersson_metric(fermat_quintic, p, n_samples=900, h=1.8e-2, seed=0)["G_wp"] for p in psis]
    geo_sw = kahler_moduli_geodesic(toric_p11169(), [1.0, 1.0], [3.5, 0.4])

    # (c) Autograd vs FD curvature comparison on CICY & non-unimodular Toric
    fq = fermat_quintic(0.0)
    qpts = make_points(fq, n_samples=80, rng=np.random.default_rng(0))
    torch.manual_seed(0)
    m_q = PhiNetworkMetric(fq, hidden=32, depth=2, activation="square", device=dev)
    with torch.no_grad():
        m_q.mlp.out_proj.weight.normal_(0, 0.03)
    va_q = verify_metric_autograd(fq, qpts, [1.0], m_q, n_points=128, check_patches=False)
    vf_q = verify_metric(fq, qpts, [1.0], m_q, n_points=128, method="fd", check_patches=False)

    # (d) Normalized HYM residuals before vs after solving (Abelian + Non-Abelian Monad)
    tq = tetraquadric()
    tpts_h = make_points(tq, n_samples=400, rng=np.random.default_rng(0))
    t_tq = [1.0, 2.0, 1.5, 1.0]
    g_tq = pullback(tq.fs_G(tpts_h["Z"], t_tq), tpts_h["J"])
    geo_tq = Geometry(tq, tpts_h, g_tq, t_tq)
    hyb_lb = hym_solve_hybrid(geo_tq, tq, [1, -2, 0, 0], adam_epochs=25, lbfgs_steps=20, hidden=32, depth=2)

    bc = bicubic()
    bpts = make_points(bc, n_samples=250, rng=np.random.default_rng(0))
    g_bc = pullback(bc.fs_G(bpts["Z"], [1.0, 1.0]), bpts["J"])
    mon = MonadBundle(bc, B_charges=[[1, 0], [1, 0], [0, 1], [0, 1]], C_charges=[[2, 2]], seed=0)
    ds_mon = NonAbelianHYMDataset(bc, mon, bpts, g_bc, [1.0, 1.0], device=dev)
    ev_mon0 = eval_nonabelian_curvature(ds_mon)
    torch.manual_seed(0)
    m_mon = NonAbelianHYMModel(mon, hidden=32, depth=2, activation="square", device=dev)
    train_nonabelian_hym(m_mon, ds_mon, adam_epochs=25, lbfgs_steps=15, batch_size=256, verbose=False)
    ev_mon1 = eval_nonabelian_curvature(ds_mon, lambda _Z, _J, sl: m_mon.eval_on_stencil(ds_mon, sl))

    # Plot 2x2 Visual QA Figure
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=160)
    (ax1, ax2), (ax3, ax4) = axes

    # Panel (a): Non-unimodular KS P_{11112}[6] training trajectory
    xs = list(range(len(hist_tor)))
    ys = [h["sigma_test"] for h in hist_tor]
    ax1.semilogy(xs, ys, "o-", color="#009e73", lw=2.0, ms=5.5, label=f"P₁₁₁₁₂[6] (|det|∈{{1,2}}) σ→{ys[-1]:.4f}")
    ax1.set_xlabel("Logged Training Milestone (AdamW → fp64 L-BFGS)")
    ax1.set_ylabel(r"Held-out $\sigma$-measure")
    ax1.set_title("(a) Non-Unimodular KS Toric $P_{11112}[6]$ Neural Training")
    ax1.grid(True, alpha=0.3, ls="--")
    ax1.legend(loc="upper right", fontsize=8.8)

    # Panel (b): Weil-Petersson metric G^WP(psi) + inset Swiss-cheese geodesic
    ax2.plot(psis, g_wps, "D-", color="#1f4e79", lw=2.2, ms=6.5, label=r"Dwork Quintic $G^{\rm WP}_{\psi\bar\psi}(\psi)$")
    ax2.axvline(1.0, color="#d62728", ls=":", lw=1.4, label=r"Conifold singularity $\psi = 1$")
    ax2.set_xlabel(r"Complex-Structure Modulus $\psi$")
    ax2.set_ylabel(r"Weil–Petersson Metric $G^{\rm WP}_{\psi\bar\psi}(\psi)$")
    ax2.set_title("(b) Moduli-Space Geometry: Weil–Petersson & Geodesic")
    ax2.text(
        0.04, 0.72,
        f"Swiss-Cheese $P_{{11169}}[18]$ BVP Geodesic:\n"
        f"$t$: [1,1] → [3.5,0.4]\n"
        f"$d_{{\\rm geo}}={geo_sw['distance']:.4f}$ < $d_{{\\rm line}}={geo_sw['straight_line_distance']:.4f}$",
        transform=ax2.transAxes, fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f9fc", edgecolor="#bbbbbb"),
    )
    ax2.grid(True, alpha=0.3, ls="--")
    ax2.legend(loc="upper left", fontsize=8.5)

    # Panel (c): Autograd vs FD Kahler torsion error (log scale)
    labels_c = ["Quintic\nPhiNet (CICY)", "P₁₁₁₁₂[6]\nPhiNet (Orbifold Toric)"]
    x_c = np.arange(len(labels_c))
    fd_vals = [vf_q["kahler_error"], vf_tor["kahler_error"]]
    ad_vals = [va_q["kahler_error"], va_tor["kahler_error"]]
    w_bar = 0.34
    ax3.bar(x_c - w_bar / 2, fd_vals, w_bar, color="#ff7f0e", edgecolor="black", label="Finite-Difference (h=2e-4)")
    ax3.bar(x_c + w_bar / 2, ad_vals, w_bar, color="#1f77b4", edgecolor="black", label="PyTorch Autograd (exact)")
    ax3.set_yscale("log")
    ax3.set_ylim(1e-17, 5e-5)
    ax3.set_xticks(x_c)
    ax3.set_xticklabels(labels_c)
    ax3.set_ylabel(r"Kähler Closure Torsion $\|d\omega\| / \|dg\|$")
    ax3.set_title("(c) Autograd vs. Finite-Difference Curvature Precision")
    for i, (fv, av) in enumerate(zip(fd_vals, ad_vals)):
        ax3.text(i - w_bar / 2, fv * 2.0, f"{fv:.1e}", ha="center", fontsize=8.0, fontweight="bold")
        ax3.text(i + w_bar / 2, av * 2.5, f"{av:.1e}", ha="center", fontsize=8.0, fontweight="bold", color="#0c4a80")
    ax3.grid(True, axis="y", alpha=0.3, ls="--")
    ax3.legend(loc="center right", fontsize=8.3, framealpha=0.92)

    # Panel (d): Normalized HYM residuals sigma_hym_curv before vs after solving
    labels_d = ["Line Bundle\nO(1,-2,0,0) on TQ", "Rank-3 Monad\nV on Bicubic"]
    x_d = np.arange(len(labels_d))
    before_d = [hyb_lb["sigma_hym_curv_ref"], ev_mon0["sigma_hym_curv"]]
    after_d = [hyb_lb["sigma_hym_curv"], ev_mon1["sigma_hym_curv"]]
    ax4.bar(x_d - w_bar / 2, before_d, w_bar, color="#c44e52", edgecolor="black", label=r"Initial $H_0$ ($\sigma_{\rm HYM}^{\rm curv}$)")
    ax4.bar(x_d + w_bar / 2, after_d, w_bar, color="#009e73", edgecolor="black", label=r"Solved $H_{\rm HYM}$ ($\sigma_{\rm HYM}^{\rm curv}$)")
    ax4.set_xticks(x_d)
    ax4.set_xticklabels(labels_d)
    ax4.set_ylim(0, max(before_d) * 1.25)
    ax4.set_ylabel(r"Scale-Invariant $\sigma_{\rm HYM}^{\rm curv} = \langle\|\Lambda F - \mu I\|\rangle / \langle\|F\|_{g,H}\rangle$")
    ax4.set_title("(d) Normalized HYM Residuals (Scale- & Rank-Invariant)")
    for i, (bv, av) in enumerate(zip(before_d, after_d)):
        ax4.text(i - w_bar / 2, bv + 0.025, f"{bv:.3f}", ha="center", fontsize=8.2, fontweight="bold")
        ax4.text(i + w_bar / 2, av + 0.025, f"{av:.3f} ({100*av/bv:.0f}%)", ha="center", fontsize=8.2, fontweight="bold", color="#006644")
    ax4.grid(True, axis="y", alpha=0.3, ls="--")
    ax4.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out_png = QA_DIR / "qa_16_toric_moduli_autograd_hym.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    assert out_png.exists()
    assert ys[-1] < 0.5 * ys[0]  # strong >2x reduction in held-out sigma on orbifold KS P_{11112}[6]
    assert ev_mon1["sigma_hym_curv"] < ev_mon0["sigma_hym_curv"]
