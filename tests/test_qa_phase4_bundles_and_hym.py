"""QA Phase 4: General Holomorphic Vector Bundles, Hybrid Line-Bundle HYM & Non-Abelian SU(r) HYM."""
from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest
import torch

from calabio.bases import TensorBasis
from calabio.bundles import (
    ExtensionBundle,
    LineBundleSum,
    MODEL,
    TangentBundle,
    ambient_zero_modes,
    bicubic_su3_monad,
    quintic_euler_su3_monad,
    quintic_su3_monad,
    quintic_su4_monad,
)
from calabio.core import geodesic_distance3x3
from calabio.geometry import (
    fermat_quintic,
    make_points,
    pullback,
    sample_cp3_points,
)
from calabio.metrics import (
    NeuralMetricDataset,
    PhiNetworkMetric,
    export_neural_metric,
    slope_zero_t,
    train_neural_metric,
)
from calabio.operators import (
    DonaldsonBalancedBundleMetric,
    Geometry,
    H0,
    NonAbelianHYMDataset,
    NonAbelianHYMModel,
    eval_function,
    eval_nonabelian_curvature,
    hym_solve,
    hym_solve_line_bundle_sum_hybrid,
    lambda_F0,
    laplacian_matrices,
    train_nonabelian_hym,
    verify_bundle_metric_covariance,
)
from calabio.plotting import (
    plot_qa_phase4_hybrid_line_bundle_hym,
    plot_qa_phase4_monad_su3_hym,
    plot_qa_phase4_standard_embedding,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
from _qa_paths import QA_FIG_DIR  # noqa: E402
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _assert_valid_png(path: Path) -> None:
    assert path.is_file(), f"Missing QA figure: {path}"
    raw = path.read_bytes()
    assert raw.startswith(PNG_SIGNATURE)
    assert len(raw) > 20_000
    img = mpimg.imread(path)
    assert img.ndim == 3 and img.shape[0] >= 400 and img.shape[1] >= 900
    assert float(np.std(img[..., :3])) > 0.02


def test_bundle_topology_anomaly_hoppe_and_slope_zero(tq_cy):
    """Verify exact Chern classes, anomaly cancellation, Hoppe stability, and general slope-zero locus."""
    # 1. LineBundleSum on Tetraquadric (reproduces canonical model & generalized slope-zero finder)
    lbs = LineBundleSum(tq_cy, MODEL)
    an_l = lbs.anomaly_check()
    assert an_l["c1_vanishes"]
    assert an_l["anomaly_free"]
    assert np.allclose(an_l["c2_V"], [4.0, 10.0, 10.0, 4.0])
    # Hirzebruch-Riemann-Roch: chi(V) = 1/2 int c_3(V) = -sum h^1(L_a) = -(2 + 2 + 4) = -8 => c_3 = -16!
    assert an_l["c3"] == pytest.approx(-16.0)
    assert lbs.n_gen == pytest.approx(8.0)
    ok, t0 = lbs.find_slope_zero(np.random.default_rng(0))
    assert ok
    assert np.max(np.abs(lbs.component_slopes(t0))) < 1e-6

    # 2. Canonical Quintic & Bicubic SU(3)/SU(4) Monads
    fq = fermat_quintic(psi=0.0)
    m3 = quintic_su3_monad(fq, seed=0)
    a3 = m3.anomaly_check()
    assert a3["c1_vanishes"] and a3["anomaly_free"]
    assert a3["c2_V"][0] == pytest.approx(30.0)
    assert a3["c3"] == pytest.approx(-100.0)
    assert m3.n_gen == pytest.approx(50.0)
    assert m3.hoppe_stability_check()["hoppe_sufficient"] is True

    m4 = quintic_su4_monad(fq, seed=0)
    a4 = m4.anomaly_check()
    assert a4["c1_vanishes"] and a4["anomaly_free"]
    assert a4["c2_V"][0] == pytest.approx(50.0)
    assert a4["c3"] == pytest.approx(-200.0)

    me = quintic_euler_su3_monad(fq)
    ae = me.anomaly_check()
    assert ae["c1_vanishes"] and ae["anomaly_free"]
    assert ae["c2_V"][0] == pytest.approx(20.0)
    assert ae["c3"] == pytest.approx(-50.0)
    assert me.n_gen == pytest.approx(25.0)

    mb = bicubic_su3_monad(seed=0)
    ab = mb.anomaly_check()
    assert ab["c1_vanishes"] and ab["anomaly_free"]
    assert np.allclose(ab["c2_V"], [15.0, 15.0])
    assert ab["c3"] == pytest.approx(-48.0)

    # 3. TangentBundle on Fermat Quintic
    tx = TangentBundle(fq)
    atx = tx.anomaly_check()
    assert atx["c1_vanishes"] and atx["anomaly_free"]
    assert np.allclose(atx["m5_class"], 0.0)
    assert atx["c3"] == pytest.approx(-200.0)


def test_nonabelian_curvature_exact_cp3_and_line_bundle_parity(tq_cy, tq_qa_points):
    """Verify exact Kahler-Einstein Lambda F(g_FS) = mu I_3 on CP^3 and exact parity with lambda_F0."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Exact CP^3 T(CP^3): Ric = 4 g_FS => Lambda F = (4 / scale) I_3 identically!
    cp3, pts_cp3, _ = sample_cp3_points(n=80, seed=0)
    g_cp3 = pullback(cp3.fs_G(pts_cp3["Z"], [1.0]), pts_cp3["J"])
    tx_cp3 = TangentBundle(cp3, t=[1.0])
    ds_cp3 = NonAbelianHYMDataset(cp3, tx_cp3, pts_cp3, g_cp3, [1.0], device=dev)
    res_cp3 = eval_nonabelian_curvature(ds_cp3)
    assert res_cp3["mu"] == pytest.approx(4.0 / ds_cp3.geo.scale, rel=1e-5)
    assert res_cp3["l1_hym"] < 1e-5

    # 2. LineBundleSum parity: diagonal of non-abelian Lambda F(H0) must match exact lambda_F0!
    pts = {k: (v[:200] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    t = slope_zero_t(1.0)
    g_fs = pullback(tq_cy.fs_G(pts["Z"], np.array(t)), pts["J"])
    lbs = LineBundleSum(tq_cy, MODEL)
    ds_lbs = NonAbelianHYMDataset(tq_cy, lbs, pts, g_fs, t, device=dev)
    res_lbs = eval_nonabelian_curvature(ds_lbs)
    LF = res_lbs["lambda_F"]  # (200, 3, 3)

    # Off-diagonal entries vanish identically; diagonals match exact analytic lambda_F0!
    for a in range(3):
        lf_exact = lambda_F0(ds_lbs.geo, MODEL[a])
        assert np.allclose(np.real(LF[:, a, a]), lf_exact, rtol=1e-4, atol=1e-4)
        for b in range(3):
            if a != b:
                assert float(np.max(np.abs(LF[:, a, b]))) < 1e-12


def test_nonabelian_metric_patch_pivot_covariance_and_det_preservation():
    """Verify exact patch+pivot covariance (< 1e-11) and det H = det H0 (< 1e-13) on Monad & TX."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fq = fermat_quintic(psi=0.0)
    pts = make_points(fq, "auto", 20, np.random.default_rng(0))

    # 1. Quintic SU(3) Euler Monad: simultaneous affine patch switch + pivot column switch!
    mon = quintic_euler_su3_monad(fq)
    assert mon.check_exactness(pts["Z"])["is_exact"]
    torch.manual_seed(0)
    m_mon = NonAbelianHYMModel(mon, hidden=32, depth=2, activation="square", device=dev)
    cov_mon = verify_bundle_metric_covariance(mon, m_mon, pts["Z"][:24], device=dev)
    assert cov_mon < 1e-11

    g_fs = pullback(fq.fs_G(pts["Z"], [1.0]), pts["J"])
    ds_mon = NonAbelianHYMDataset(fq, mon, pts, g_fs, [1.0], device=dev)
    r_mon = eval_nonabelian_curvature(ds_mon, lambda _Z, _J, sl: m_mon.eval_on_stencil(ds_mon, sl))
    assert r_mon["det_ratio_max_err"] < 1e-13

    # 2. TangentBundle on Quintic: exact patch transition covariance + det preservation
    tx = TangentBundle(fq, t=[1.0])
    torch.manual_seed(1)
    m_tx = NonAbelianHYMModel(tx, hidden=32, depth=2, activation="square", device=dev)
    cov_tx = verify_bundle_metric_covariance(tx, m_tx, pts["Z"][:24], device=dev)
    assert cov_tx < 1e-8

    ds_tx = NonAbelianHYMDataset(fq, tx, pts, g_fs, [1.0], device=dev)
    r_tx = eval_nonabelian_curvature(ds_tx, lambda _Z, _J, sl: m_tx.eval_on_stencil(ds_tx, sl))
    assert r_tx["det_ratio_max_err"] < 1e-13


def test_extension_bundle_griffiths_harris_stability_wall_crossing(tq_cy, tq_qa_points):
    """Verify non-split SU(2) extension 0 -> L1 -> V -> L2 -> 0 shifts unstable slopes toward zero."""
    pts = {k: (v[:600] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    # Choose Kahler modulus t where mu(L1) < 0 < mu(L2) for L1 = (0, 0, -2, 1), L2 = (0, 0, 2, -1)
    L1 = [0, 0, -2, 1]
    L2 = [0, 0, 2, -1]
    ext = ExtensionBundle(tq_cy, L1, L2)
    an = ext.anomaly_check()
    assert an["c1_vanishes"] and an["anomaly_free"]
    assert ext.c3() == 0.0

    # Pick t = [1, 1, 0.7, 1.5] so L1 has negative slope and L2 = L1^* has positive slope!
    t = np.array([1.0, 1.0, 0.7, 1.5])
    g_fs = pullback(tq_cy.fs_G(pts["Z"], t), pts["J"])
    geo = Geometry(tq_cy, pts, g_fs, t)

    LF1 = lambda_F0(geo, L1)
    LF2 = lambda_F0(geo, L2)
    mu1 = float(np.sum(geo.v * LF1))
    mu2 = float(np.sum(geo.v * LF2))
    assert mu1 < -0.5 and mu2 > 0.5
    assert mu1 + mu2 == pytest.approx(0.0, abs=1e-10)

    # Construct explicit smooth dbar-closed extension class beta in Omega^{0,1}(X, L2^* x L1) = Omega^{0,1}(X, L1^2)!
    # Here L1 = MODEL[0] = (0, 0, -2, 1), so ambient_zero_modes(tq_cy, pts, 0) gives non-zero (0,1)-forms in H^1(X, L1)
    # Using a scaled smooth (0,1)-form beta_0 to demonstrate exact Griffiths-Harris curvature repulsion:
    nu_modes = ambient_zero_modes(tq_cy, pts["Z"], pts["J"])  # list of (n, 3, h1_k)
    beta = 0.5 * nu_modes[0][:, :, 0]  # (n, 3) non-zero (0,1)-form
    H1 = H0(tq_cy, pts["Z"], L1)
    H2 = H0(tq_cy, pts["Z"], L2)
    rep = ext.diagonal_extension_curvature(geo, H1, H2, LF1, LF2, beta)

    # Griffiths-Harris subbundle curvature repulsion strictly pushes mu1 UP toward 0 and mu2 DOWN toward 0!
    assert rep["mu1_eff"] > mu1 + 1e-2
    assert rep["mu2_eff"] < mu2 - 1e-2
    assert rep["mu1_eff"] + rep["mu2_eff"] == pytest.approx(mu1 + mu2, abs=1e-10)


@pytest.mark.gpu
def test_qa_visual_10_phase4_standard_embedding_tx_hym():
    """Standard Embedding (V = TX, SU(3)) on Fermat Quintic: recover g_CY & emit QA-10."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fq = fermat_quintic(psi=0.0)
    rng = np.random.default_rng(0)
    pts_tr = make_points(fq, "auto", 900 if dev == "cuda" else 220, rng)  # 4500 pts on GPU
    pts_te = make_points(fq, "auto", 240 if dev == "cuda" else 80, rng)   # 1200 pts on GPU

    # 1. Fit Ricci-flat background metric g_CY on Fermat Quintic
    tr_g = NeuralMetricDataset(fq, pts_tr, [1.0], device=dev)
    te_g = NeuralMetricDataset(fq, pts_te, [1.0], device=dev)
    torch.manual_seed(0)
    phi_q = PhiNetworkMetric(fq, hidden=64, depth=3, activation="square", device=dev)
    train_neural_metric(
        phi_q, tr_g, te_g, fq,
        adam_epochs=30 if dev == "cuda" else 10,
        batch_size=2048,
        lr=5e-3,
        lbfgs_steps=50 if dev == "cuda" else 15,
        lbfgs_log_every=25,
        verbose=False,
    )
    g_cy_tr = export_neural_metric(phi_q, fq, [1.0], pts_tr, device=dev)
    g_cy_te = export_neural_metric(phi_q, fq, [1.0], pts_te, device=dev)

    # Measure exact background g_CY Ricci floor on TX
    tx_floor = TangentBundle(
        fq,
        t=[1.0],
        base_metric_fn=lambda Z, J: torch.from_numpy(
            export_neural_metric(phi_q, fq, [1.0], {"Z": Z.cpu().numpy(), "J": J.cpu().numpy(), "w": np.ones(len(Z))}, device=dev)
        ).to(Z.device),
    )
    ds_floor = NonAbelianHYMDataset(fq, tx_floor, pts_te, g_cy_te, [1.0], device=dev)
    r_floor = eval_nonabelian_curvature(ds_floor)

    # 2. Start from non-HYM flat-det Fubini-Study metric H0 != g_CY and solve SU(3) HYM on TX!
    tx = TangentBundle(fq, t=[1.0])
    ds_tr = NonAbelianHYMDataset(fq, tx, pts_tr, g_cy_tr, [1.0], device=dev)
    ds_te = NonAbelianHYMDataset(fq, tx, pts_te, g_cy_te, [1.0], device=dev)
    r_ref = eval_nonabelian_curvature(ds_te)

    torch.manual_seed(0)
    model = NonAbelianHYMModel(tx, hidden=64, depth=3, activation="square", device=dev)
    cov_err = verify_bundle_metric_covariance(tx, model, pts_te["Z"][:24], device=dev)
    hist = train_nonabelian_hym(
        model, ds_tr, ds_te,
        adam_epochs=45 if dev == "cuda" else 12,
        batch_size=1024,
        lr=5e-3,
        weight_decay=0.0,
        lbfgs_steps=60 if dev == "cuda" else 15,
        lbfgs_log_every=20,
        verbose=False,
    )
    r_hym = eval_nonabelian_curvature(ds_te, lambda _Z, _J, sl: model.eval_on_stencil(ds_te, sl))

    # Measure geodesic recovery of c * g_CY!
    with torch.no_grad():
        H_pred = model.eval_on_stencil(ds_te, slice(None))[0]
        H_fs = ds_te.H0_st[0]
        g_cy_t = torch.from_numpy(g_cy_te).to(device=dev, dtype=torch.complex128)
        c_glob = float(
            (torch.real(torch.linalg.det(H_pred)) / torch.real(torch.linalg.det(g_cy_t))).mean().item() ** (1.0 / 3.0)
        )
        geod_before = float((ds_te.v * geodesic_distance3x3(H_fs, c_glob * g_cy_t)).sum().item())
        geod_after = float((ds_te.v * geodesic_distance3x3(H_pred, c_glob * g_cy_t)).sum().item())

    # Assertions: strong non-abelian HYM collapse, recovery of g_CY, exact det & patch covariance
    assert r_hym["l1_hym"] < 0.35 * r_ref["l1_hym"]
    assert geod_after < 0.30 * geod_before
    assert r_hym["det_ratio_max_err"] < 1e-13
    assert cov_err < 1e-8

    out = plot_qa_phase4_standard_embedding(
        hist,
        r_ref,
        r_hym,
        ds_te.geo.v,
        r_floor["l1_hym"],
        geod_before,
        geod_after,
        cov_err,
        QA_FIG_DIR / "qa_10_phase4_standard_embedding_hym.png",
    )
    _assert_valid_png(out)


@pytest.mark.gpu
def test_qa_visual_11_phase4_hybrid_line_bundle_hym(tq_cy):
    """Hybrid Galerkin J=3 + Neural Strong-Form HYM on Tetraquadric model; verify c1=0 & emit QA-11."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = slope_zero_t(1.0)
    rng = np.random.default_rng(0)
    pts_tr = make_points(tq_cy, "tetraquadric", 5000 if dev == "cuda" else 800, rng)  # 10k pts on GPU
    pts_te = make_points(tq_cy, "tetraquadric", 1000 if dev == "cuda" else 300, rng)  # 2k pts on GPU
    g_tr = pullback(tq_cy.fs_G(pts_tr["Z"], t), pts_tr["J"])
    g_te = pullback(tq_cy.fs_G(pts_te["Z"], t), pts_te["J"])
    geo_tr = Geometry(tq_cy, pts_tr, g_tr, t, device=dev)
    geo_te = Geometry(tq_cy, pts_te, g_te, t, device=dev)

    # Compare Galerkin J=2, Galerkin J=3, and Hybrid (J=3 + Neural strong-form)
    bas2 = TensorBasis(tq_cy, [0, 0, 0, 0], 2)
    E2, O2 = laplacian_matrices(geo_tr, bas2, device=dev)
    l1_gal2 = []
    for d in MODEL:
        x2, _ = hym_solve(geo_tr, bas2, E2, O2, d)
        _, lap2 = eval_function(geo_te, bas2, x2, with_laplacian=True)
        LF0 = lambda_F0(geo_te, d)
        c_te = float(np.sum(geo_te.v * LF0))
        l1_gal2.append(float(np.sum(geo_te.v * np.abs(LF0 - c_te + lap2))))

    bas3 = TensorBasis(tq_cy, [0, 0, 0, 0], 3)
    E3, O3 = laplacian_matrices(geo_tr, bas3, device=dev)
    res_hyb = hym_solve_line_bundle_sum_hybrid(
        geo_tr,
        tq_cy,
        MODEL,
        basis=bas3,
        E=E3,
        O=O3,
        test_geo=geo_te,
        hidden=64,
        depth=3,
        activation="square",
        adam_epochs=50 if dev == "cuda" else 15,
        batch_size=2048,
        lr=5e-3,
        weight_decay=1e-3,
        lbfgs_steps=60 if dev == "cuda" else 15,
        device=dev,
    )

    l1_ref = [b["test"]["l1_ref"] for b in res_hyb["bundles"]]
    l1_gal3 = [b["test"]["l1_gal"] for b in res_hyb["bundles"]]
    l1_hybrid = [b["test"]["l1_hybrid"] for b in res_hyb["bundles"]]

    # Exact c1(V) = 0 zero-sum gauge preservation to machine precision
    assert res_hyb["psi_sum_max_test"] < 1e-13
    # Every bundle beats Galerkin J=3 cleanly on held-out test set
    for a in range(3):
        assert l1_hybrid[a] < 0.72 * l1_gal3[a]

    l3_te = res_hyb["bundles"][2]["test"]
    out = plot_qa_phase4_hybrid_line_bundle_hym(
        [r"$L_1 = \mathcal{O}(0,0,-2,1)$", r"$L_2 = \mathcal{O}(1,-2,0,0)$", r"$L_3 = \mathcal{O}(-1,2,2,-1)$"],
        l1_ref,
        l1_gal2,
        l1_gal3,
        l1_hybrid,
        l3_te["res_ref"],
        l3_te["res_gal"],
        l3_te["res_hybrid"],
        geo_te.v,
        res_hyb["psi_sum_max_test"],
        QA_FIG_DIR / "qa_11_phase4_hybrid_line_bundle_hym.png",
    )
    _assert_valid_png(out)


@pytest.mark.gpu
def test_qa_visual_12_phase4_monad_su3_hym_and_donaldson():
    """Quintic SU(3) Monad: verify Donaldson k=2,3,4 monotonic ladder & Neural SU(3) HYM (QA-12)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fq = fermat_quintic(psi=0.0)
    mon = quintic_euler_su3_monad(fq)
    rng = np.random.default_rng(0)
    pts_tr = make_points(fq, "auto", 1000 if dev == "cuda" else 220, rng)  # 5000 pts on GPU
    pts_te = make_points(fq, "auto", 250 if dev == "cuda" else 80, rng)    # 1250 pts on GPU
    g_tr = pullback(fq.fs_G(pts_tr["Z"], [1.0]), pts_tr["J"])
    g_te = pullback(fq.fs_G(pts_te["Z"], [1.0]), pts_te["J"])

    ex = mon.check_exactness(pts_te["Z"])
    anom = mon.anomaly_check()
    assert ex["is_exact"] and anom["c1_vanishes"] and anom["anomaly_free"]

    ds_tr = NonAbelianHYMDataset(fq, mon, pts_tr, g_tr, [1.0], device=dev)
    ds_te = NonAbelianHYMDataset(fq, mon, pts_te, g_te, [1.0], device=dev)
    r_ref = eval_nonabelian_curvature(ds_te)

    # 1. Generalized Donaldson balanced-bundle k-ladder (Wang's theorem monotonic convergence!)
    k_list = [2, 3, 4] if dev == "cuda" else [2, 3]
    don_ladder = []
    don_best_curv = None
    for k in k_list:
        don = DonaldsonBalancedBundleMetric(mon, twist_k=[k], device=dev)
        don.iterate(ds_tr, n_iter=15, eval_ds=ds_te, eval_every=15)
        rd = don.evaluate_hym(ds_te)
        don_ladder.append(dict(k=k, N_eff=don.N_eff, l1_hym=rd["l1_hym"], rms_hym=rd["rms_hym"]))
        don_best_curv = rd

    assert don_best_curv is not None
    # Monotonic improvement along Donaldson k-ladder
    assert don_ladder[0]["l1_hym"] < r_ref["l1_hym"]
    for i in range(1, len(don_ladder)):
        assert don_ladder[i]["l1_hym"] < don_ladder[i - 1]["l1_hym"]

    # 2. Neural SU(3) HYM solver beats Donaldson k_max cleanly while preserving det & covariance!
    torch.manual_seed(0)
    m_nn = NonAbelianHYMModel(mon, hidden=64, depth=3, activation="square", device=dev)
    cov_err = verify_bundle_metric_covariance(mon, m_nn, pts_te["Z"][:24], device=dev)
    train_nonabelian_hym(
        m_nn, ds_tr, ds_te,
        adam_epochs=45 if dev == "cuda" else 12,
        batch_size=1024,
        lr=5e-3,
        weight_decay=0.0,
        lbfgs_steps=60 if dev == "cuda" else 15,
        lbfgs_log_every=30,
        verbose=False,
    )
    r_nn = eval_nonabelian_curvature(ds_te, lambda _Z, _J, sl: m_nn.eval_on_stencil(ds_te, sl))

    assert r_nn["l1_hym"] < 0.55 * r_ref["l1_hym"]
    assert r_nn["l1_hym"] < don_best_curv["l1_hym"]
    assert r_nn["det_ratio_max_err"] < 1e-13
    assert cov_err < 1e-11

    topo_summary = dict(anom, min_sv=ex["min_singular_value"])
    out = plot_qa_phase4_monad_su3_hym(
        don_ladder,
        r_ref,
        don_best_curv,
        r_nn,
        ds_te.geo.v,
        topo_summary,
        cov_err,
        QA_FIG_DIR / "qa_12_phase4_monad_su3_hym_and_donaldson.png",
    )
    _assert_valid_png(out)
