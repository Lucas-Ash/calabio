"""QA Phase 3: Neural Phi-Networks, Hybrid & Direct metrics, Donaldson init, Ricci R & Gauss-Bonnet."""
from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest
import torch

from calabio.geometry import (
    fermat_quintic,
    make_points,
    make_toric_points,
    pullback,
    sample_cp3_points,
    toric_p11222,
)
from calabio.metrics import (
    Ansatz,
    DirectMetric,
    HybridMetric,
    MetricDataset,
    MetricModel,
    NeuralMetricDataset,
    PhiNetworkMetric,
    SpectralFeatureMap,
    diagnostics,
    donaldson_init_model,
    export_metric,
    export_neural_metric,
    local_wirtinger_hessian,
    neural_diagnostics,
    optimize,
    slope_zero_t,
    train_neural_metric,
    verify_metric,
)
from calabio.plotting import (
    plot_qa_phase3_metric_zoo_and_kahler,
    plot_qa_phase3_quintic_phi_network,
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


def test_spectral_features_are_strictly_gauge_invariant_cicy_and_toric(tq_cy, tq_qa_points):
    rng = np.random.default_rng(1)
    # 1. CICY (Tetraquadric): (C^*)^4 gauge scaling
    f_cicy = SpectralFeatureMap(tq_cy)
    Z0 = torch.from_numpy(tq_qa_points["Z"][:32]).to(torch.complex128)
    Z_scaled = Z0.clone()
    for blk in tq_cy.blocks:
        lam = torch.from_numpy(
            (rng.normal(size=(32, 1)) + 1j * rng.normal(size=(32, 1))) * 2.0
        ).to(torch.complex128)
        Z_scaled[:, blk] = Z_scaled[:, blk] * lam
    assert torch.allclose(f_cicy(Z0), f_cicy(Z_scaled), rtol=1e-13, atol=1e-13)

    # 2. Non-product ToricCY (resolved P11222[8]): (C^*)^2 GLSM torus scaling
    p11 = toric_p11222(seed=2)
    pts_p = make_toric_points(p11, 40, rng)
    f_toric = SpectralFeatureMap(p11)
    Zt = torch.from_numpy(pts_p["Z"][:32]).to(torch.complex128)
    # Scale Z_i -> prod_a exp(alpha_a Q_{ai}) Z_i with complex alpha_a
    alpha = rng.normal(size=(32, p11.h11)) + 1j * rng.normal(size=(32, p11.h11))
    scale = np.exp(alpha @ p11.glsm)  # (32, r)
    Zt_scaled = Zt * torch.from_numpy(scale).to(torch.complex128)
    assert torch.allclose(f_toric(Zt), f_toric(Zt_scaled), rtol=1e-12, atol=1e-12)


def test_local_wirtinger_hessian_matches_exact_fubini_study(tq_cy, tq_qa_points):
    """d_a d_bbar (sum_f t_f log|Z_f|^2) via local_wirtinger_hessian must equal pullback(fs_G) to 1e-12."""
    t = slope_zero_t(1.0)
    Z_np = tq_qa_points["Z"][:32]
    J_np = tq_qa_points["J"][:32]
    g_exact = pullback(tq_cy.fs_G(Z_np, np.array(t)), J_np)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Z_t = torch.from_numpy(Z_np).to(device=dev, dtype=torch.complex128)
    J_t = torch.from_numpy(J_np).to(device=dev, dtype=torch.complex128)

    def K_fs(Z_cur: torch.Tensor) -> torch.Tensor:
        tot = torch.zeros(len(Z_cur), dtype=torch.float64, device=Z_cur.device)
        for f, blk in enumerate(tq_cy.blocks):
            r2 = (Z_cur[:, blk].real ** 2 + Z_cur[:, blk].imag ** 2).sum(dim=1)
            tot = tot + float(t[f]) * torch.log(r2)
        return tot

    g_ad = local_wirtinger_hessian(K_fs, Z_t, J_t, create_graph=False)
    assert np.allclose(g_ad.cpu().numpy(), g_exact, rtol=1e-12, atol=1e-12)


def test_verify_metric_exact_analytical_cp3():
    """On CP^3 with g_FS: exact R_scal = 12, chi_GB = +4, kahler_error ~ 0, patch_error ~ 0."""
    cp3, pts, _ = sample_cp3_points(n=120, seed=0)
    fs_fn = lambda Z, J: pullback(cp3.fs_G(Z, [1.0]), J)
    rep = verify_metric(cp3, pts, [1.0], fs_fn, n_points=80)

    assert rep["ricci_scalar_mean"] == pytest.approx(12.0, rel=1e-5)
    assert rep["chi_gb"] == pytest.approx(4.0, rel=1e-5)
    assert rep["kahler_error"] < 1e-7
    assert rep["patch_error"] < 1e-9


def test_donaldson_t_operator_warmstart_improves_tetraquadric(tq_cy, tq_qa_points):
    pts = {k: (v[:2400] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    ans = Ansatz(tq_cy, [1, 2, 2, 1], [1, 1, 1, 1], pts)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = MetricDataset(ans, pts, device=dev)
    t = slope_zero_t(1.0)

    m_id = MetricModel(ans, device=dev)
    sig_id = diagnostics(m_id, ds, t, tq_cy)["sigma"]

    m_bal = MetricModel(ans, device=dev)
    donaldson_init_model(m_bal, pts, n_iter=6, device=dev)
    sig_bal = diagnostics(m_bal, ds, t, tq_cy)["sigma"]

    assert sig_bal < sig_id


@pytest.mark.gpu
def test_qa_visual_08_phase3_quintic_phi_network_and_ricci():
    """Train PhiNetworkMetric on Fermat Quintic, verify sigma < 1.5e-2, Ricci drop, Kahlerity & chi_GB, emit QA-08."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fq = fermat_quintic(psi=0.0)
    rng = np.random.default_rng(0)
    tr_pts = make_points(fq, "auto", 2400 if dev == "cuda" else 600, rng)  # 12k pts on GPU
    te_pts = make_points(fq, "auto", 600 if dev == "cuda" else 200, rng)   # 3k pts on GPU

    tr = NeuralMetricDataset(fq, tr_pts, [1.0], device=dev)
    te = NeuralMetricDataset(fq, te_pts, [1.0], device=dev)

    fs_fn = lambda Z, J: pullback(fq.fs_G(Z, [1.0]), J)
    v_fs = verify_metric(fq, te_pts, [1.0], fs_fn, n_points=1200 if dev == "cuda" else 300)

    torch.manual_seed(0)
    model = PhiNetworkMetric(fq, hidden=64, depth=3, activation="square", device=dev)
    hist = train_neural_metric(
        model,
        tr,
        te,
        fq,
        adam_epochs=40 if dev == "cuda" else 15,
        batch_size=2048,
        lr=5e-3,
        lbfgs_steps=80 if dev == "cuda" else 20,
        lbfgs_log_every=20,
        lbfgs_chunk=4000,
        loss_kind="l2",
        verbose=False,
    )
    diag = neural_diagnostics(model, te, fq)
    assert diag["sigma"] < (0.015 if dev == "cuda" else 0.10)
    assert diag["min_eig_ratio"] > 0.05
    assert diag["volume_mc"] == pytest.approx(5.0, rel=0.01)

    cy_fn = lambda Z, J: export_neural_metric(
        model, fq, [1.0], {"Z": Z, "J": J, "w": np.ones(len(Z))}, device=dev
    )
    v_cy = verify_metric(fq, te_pts, [1.0], cy_fn, n_points=1200 if dev == "cuda" else 300)

    # Independent geometric checks: direct Ricci measure drops dramatically, exact Kahler closure & patch consistency
    assert v_cy["ricci_scalar_measure"] < 0.25 * v_fs["ricci_scalar_measure"]
    assert v_cy["kahler_error"] < 1e-5
    assert v_cy["patch_error"] < 1e-8
    assert abs(v_cy["chi_gb"] - (-200.0)) < max(3.5 * v_cy["chi_gb_err"], 35.0)

    out = plot_qa_phase3_quintic_phi_network(
        hist, v_fs, v_cy, QA_FIG_DIR / "qa_08_phase3_quintic_phi_network.png"
    )
    _assert_valid_png(out)


@pytest.mark.gpu
def test_qa_visual_09_phase3_metric_zoo_toric_and_kahler(tq_cy):
    """Compare Algebraic, PhiNet, Hybrid, Direct on Tetraquadric & Toric P11222[8]; verify Kahler closure vs drift (QA-09)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_tq = slope_zero_t(1.0)
    rng_tq = np.random.default_rng(11)
    tr_tq = make_points(tq_cy, "tetraquadric", 3000 if dev == "cuda" else 900, rng_tq)  # 6000 pts on GPU
    te_tq = make_points(tq_cy, "tetraquadric", 800 if dev == "cuda" else 300, rng_tq)   # 1600 pts on GPU

    # 1. Tetraquadric: Algebraic (Donaldson-init + LBFGS)
    ans = Ansatz(tq_cy, [1, 2, 2, 1], [1, 1, 1, 1], tr_tq)
    ds_tr = MetricDataset(ans, tr_tq, device=dev)
    ds_te = MetricDataset(ans, te_tq, device=dev)
    m_alg = MetricModel(ans, device=dev)
    donaldson_init_model(m_alg, tr_tq, n_iter=5, device=dev)
    optimize(m_alg, ds_tr, ds_te, t_tq, tq_cy, max_iter=30, log_every=10, verbose=False)
    d_alg = diagnostics(m_alg, ds_te, t_tq, tq_cy)

    # 2. Tetraquadric: PhiNetworkMetric (vectorized spectral features + single-pass L-BFGS)
    tr_n = NeuralMetricDataset(tq_cy, tr_tq, t_tq, device=dev)
    te_n = NeuralMetricDataset(tq_cy, te_tq, t_tq, device=dev)
    torch.manual_seed(1)
    m_phi = PhiNetworkMetric(tq_cy, hidden=64, depth=3, activation="square", device=dev)
    train_neural_metric(
        m_phi, tr_n, te_n, tq_cy,
        adam_epochs=35 if dev == "cuda" else 10,
        batch_size=1024,
        lr=5e-3,
        weight_decay=1e-4,
        lbfgs_steps=40 if dev == "cuda" else 10,
        lbfgs_log_every=20,
        lbfgs_chunk=6000,
        verbose=False,
    )
    d_phi = neural_diagnostics(m_phi, te_n, tq_cy)

    # 3. Tetraquadric: HybridMetric (Algebraic + PhiNet residual)
    torch.manual_seed(2)
    m_hyb = HybridMetric(ans, hidden=48, depth=3, activation="square", device=dev)
    m_hyb.alg.load_state_dict(m_alg.state_dict())
    train_neural_metric(
        m_hyb, tr_n, te_n, tq_cy,
        adam_epochs=15 if dev == "cuda" else 5,
        batch_size=1024,
        lr=3e-3,
        lbfgs_steps=20 if dev == "cuda" else 10,
        lbfgs_log_every=10,
        lbfgs_chunk=6000,
        adam_fp32=False,
        verbose=False,
    )
    d_hyb = neural_diagnostics(m_hyb, te_n, tq_cy)

    # 4. Tetraquadric: DirectMetric (HPD without exact Kahler constraint)
    torch.manual_seed(3)
    m_dir = DirectMetric(tq_cy, hidden=64, depth=3, activation="square", device=dev)
    train_neural_metric(
        m_dir, tr_n, te_n, tq_cy,
        adam_epochs=60 if dev == "cuda" else 15,
        batch_size=1024,
        lr=5e-3,
        weight_decay=1e-3,
        lbfgs_steps=40 if dev == "cuda" else 10,
        lbfgs_log_every=20,
        lbfgs_chunk=6000,
        verbose=False,
    )
    d_dir = neural_diagnostics(m_dir, te_n, tq_cy)

    # 5. Non-product Toric CY: resolved P11222[8] with PhiNetworkMetric
    p11 = toric_p11222(seed=2)
    t_p11 = [1.0, 1.0]
    rng = np.random.default_rng(7)
    tr_p11_pts = make_toric_points(p11, 500 if dev == "cuda" else 180, rng)
    te_p11_pts = make_toric_points(p11, 160 if dev == "cuda" else 80, rng)
    tr_p11 = NeuralMetricDataset(p11, tr_p11_pts, t_p11, device=dev)
    te_p11 = NeuralMetricDataset(p11, te_p11_pts, t_p11, device=dev)
    torch.manual_seed(4)
    m_tor = PhiNetworkMetric(p11, hidden=48, depth=3, activation="square", device=dev)
    train_neural_metric(
        m_tor, tr_p11, te_p11, p11,
        adam_epochs=35 if dev == "cuda" else 10,
        batch_size=1024,
        lr=5e-3,
        lbfgs_steps=40 if dev == "cuda" else 10,
        lbfgs_log_every=20,
        lbfgs_chunk=6000,
        verbose=False,
    )
    d_tor = neural_diagnostics(m_tor, te_p11, p11)

    # Assertions: every architecture reduces sigma well below FS/GLSM
    assert d_phi["sigma"] < 0.45 * d_phi["sigma_FS"]
    assert d_hyb["sigma"] < d_alg["sigma"]
    assert d_dir["sigma"] < 0.45 * d_dir["sigma_FS"]
    assert d_tor["sigma"] < 0.45 * d_tor["sigma_FS"]

    # Independent Kahler closure comparison on Tetraquadric
    n_v = 120
    fn_phi = lambda Z, J: export_neural_metric(m_phi, tq_cy, t_tq, {"Z": Z, "J": J, "w": np.ones(len(Z))}, device=dev)
    fn_hyb = lambda Z, J: export_neural_metric(m_hyb, tq_cy, t_tq, {"Z": Z, "J": J, "w": np.ones(len(Z))}, device=dev)
    fn_dir = lambda Z, J: export_neural_metric(m_dir, tq_cy, t_tq, {"Z": Z, "J": J, "w": np.ones(len(Z))}, device=dev)
    fn_alg = lambda Z, J: export_metric(m_alg, ans, t_tq, {"Z": Z, "J": J, "w": np.ones(len(Z))}, device=dev)

    v_alg = verify_metric(tq_cy, te_tq, t_tq, fn_alg, n_points=n_v, check_patches=False)
    v_phi = verify_metric(tq_cy, te_tq, t_tq, fn_phi, n_points=n_v, check_patches=False)
    v_hyb = verify_metric(tq_cy, te_tq, t_tq, fn_hyb, n_points=n_v, check_patches=False)
    v_dir = verify_metric(tq_cy, te_tq, t_tq, fn_dir, n_points=n_v, check_patches=False)

    # Exact-Kahler models have ||d omega|| ~ 1e-6 (FD floor), whereas DirectMetric has clear non-Kahler drift!
    assert v_alg["kahler_error"] < 1e-4
    assert v_phi["kahler_error"] < 1e-4
    assert v_hyb["kahler_error"] < 1e-4
    assert v_dir["kahler_error"] > 10.0 * v_phi["kahler_error"]

    manifold_comparisons = [
        dict(label="TQ FS", sigma=d_phi["sigma_FS"], color="#aec7e8"),
        dict(label="TQ Alg+Don", sigma=d_alg["sigma"], color="#ff7f0e"),
        dict(label="TQ PhiNet", sigma=d_phi["sigma"], color="#1f77b4"),
        dict(label="TQ Hybrid", sigma=d_hyb["sigma"], color="#2ca02c"),
        dict(label="TQ Direct", sigma=d_dir["sigma"], color="#9467bd"),
        dict(label="P11222 GLSM", sigma=d_tor["sigma_FS"], color="#ff9896"),
        dict(label="P11222 PhiNet", sigma=d_tor["sigma"], color="#d62728"),
    ]
    kahler_comparison = [
        dict(label="Algebraic", sigma=d_alg["sigma"], kahler_error=v_alg["kahler_error"], color="#ff7f0e"),
        dict(label="PhiNet (exact Kahler)", sigma=d_phi["sigma"], kahler_error=v_phi["kahler_error"], color="#1f77b4"),
        dict(label="Hybrid (exact Kahler)", sigma=d_hyb["sigma"], kahler_error=v_hyb["kahler_error"], color="#2ca02c"),
        dict(label="DirectMetric (non-Kahler)", sigma=d_dir["sigma"], kahler_error=v_dir["kahler_error"], color="#d62728"),
    ]

    out = plot_qa_phase3_metric_zoo_and_kahler(
        manifold_comparisons,
        kahler_comparison,
        QA_FIG_DIR / "qa_09_phase3_metrics_and_verify.png",
    )
    _assert_valid_png(out)
