"""Visual QA Suite: live verification tests that assert compliance AND emit insightful QA graphs.

Every test runs real calabio computations, enforces strict numerical assertions, renders an
observable verification graph into ``figures/qa/``, and validates the generated PNG image.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest
import torch

from calabio.bases import ProductBasis, TensorBasis
from calabio.bundles import MODEL
from calabio.core import (
    cholesky3x3,
    det3x3,
    eigvalsh3x3,
    eval_monomials_torch,
    geodesic_distance3x3,
    inv3x3,
    inv_lower3x3,
)
from calabio.geometry import (
    CICY_CATALOG,
    TORIC_CATALOG,
    EquivariantBasis,
    bicubic_z3,
    check_omega_invariance,
    ess_diagnostics,
    eval_monomials,
    fermat_quintic,
    make_points,
    make_quotient_points,
    make_toric_points,
    multidegree_monomials,
    pullback,
    quintic_z5,
    sample_cp3_points,
    tempered_resample,
    tetraquadric_z2xz2,
    toric_p11222,
)
from calabio.metrics import (
    Ansatz,
    MetricDataset,
    MetricModel,
    diagnostics,
    export_metric,
    optimize,
    slope_zero_t,
)
from calabio.operators import (
    Geometry,
    eval_function,
    hym_solve,
    lambda_F0,
    laplacian_matrices,
    spectrum,
)
from calabio.plotting import (
    plot_qa_adaptive_importance,
    plot_qa_cp3_laplacian,
    plot_qa_general_cicy_landscape,
    plot_qa_gpu_parity_and_speedup,
    plot_qa_quotients_and_wilson_lines,
    plot_qa_ricci_flat_and_hym_live,
    plot_qa_toric_hypersurfaces,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
from _qa_paths import QA_FIG_DIR  # noqa: E402
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _assert_valid_qa_png(path: Path) -> None:
    assert path.is_file(), f"Missing QA figure: {path}"
    raw = path.read_bytes()
    assert raw.startswith(PNG_SIGNATURE), f"Invalid PNG signature: {path}"
    assert len(raw) > 20_000, f"Unexpectedly small QA PNG ({len(raw)} bytes): {path}"
    img = mpimg.imread(path)
    assert img.ndim == 3 and img.shape[2] in (3, 4)
    assert img.shape[0] >= 400 and img.shape[1] >= 900
    assert float(np.std(img[..., :3])) > 0.02


@pytest.mark.slow
def test_qa_visual_01_cp3_laplacian_and_strong_form():
    cp3, pts, g = sample_cp3_points(n=25000, seed=0)
    dev = "cuda" if torch.cuda.is_available() else None
    geo = Geometry(cp3, pts, g, [1.0], device=dev)

    prod = ProductBasis.functions(cp3, 2)
    tens = TensorBasis.functions(cp3, 2)
    E_p, O_p = laplacian_matrices(geo, prod)
    lam_p, _, _ = spectrum(E_p, O_p, device=dev)
    E_t, O_t = laplacian_matrices(geo, tens)
    lam_t, V_t, _ = spectrum(E_t, O_t, device=dev)

    lam_p_raw = lam_p * geo.scale
    lam_t_raw = lam_t * geo.scale
    assert np.allclose(lam_p_raw, lam_t_raw, rtol=1e-6, atol=1e-6)

    k = 3
    f_mode, lap_mode = eval_function(geo, tens, V_t[:, k], with_laplacian=True)
    emp_slope = float(np.sum(geo.v * f_mode * lap_mode) / np.sum(geo.v * f_mode**2))
    assert emp_slope == pytest.approx(-0.5 * lam_t[k], rel=0.06)

    out = plot_qa_cp3_laplacian(
        lam_p_raw,
        lam_t_raw,
        f_mode,
        lap_mode,
        float(lam_t[k]),
        QA_FIG_DIR / "qa_01_cp3_laplacian_validation.png",
    )
    _assert_valid_qa_png(out)


def test_qa_visual_02_gpu_kernels_parity_and_speedup(tq_cy, tq_qa_points):
    has_cuda = torch.cuda.is_available()
    dev = "cuda" if has_cuda else "cpu"
    dev_label = torch.cuda.get_device_name(0) if has_cuda else "CPU"

    rng = np.random.default_rng(7)
    M1 = rng.normal(size=(256, 3, 3)) + 1j * rng.normal(size=(256, 3, 3))
    M2 = rng.normal(size=(256, 3, 3)) + 1j * rng.normal(size=(256, 3, 3))
    A = torch.from_numpy(M1 @ M1.conj().transpose(0, 2, 1) + 0.5 * np.eye(3)[None]).to(
        device=dev, dtype=torch.complex128
    )
    B = torch.from_numpy(M2 @ M2.conj().transpose(0, 2, 1) + 0.5 * np.eye(3)[None]).to(
        device=dev, dtype=torch.complex128
    )
    rel = lambda x, y: float((x - y).abs().max().item() / max(y.abs().max().item(), 1e-300))

    L_ref = torch.linalg.cholesky(A)
    Li_ref = torch.linalg.inv(L_ref)
    d_ref = torch.sqrt((torch.log(torch.linalg.eigvalsh(Li_ref @ B @ Li_ref.conj().transpose(1, 2))) ** 2).sum(1))

    # Zero-coordinate monomial parity
    E_m = multidegree_monomials([1, 2], [2, 2])
    Z_m = rng.normal(size=(32, 5)) + 1j * rng.normal(size=(32, 5))
    Z_m[0, 0] = 0.0
    Z_m[1, 3] = 0.0
    S_np, D_np = eval_monomials(Z_m, E_m, deriv=True)
    S_t, D_t = eval_monomials_torch(
        torch.from_numpy(Z_m).to(device=dev, dtype=torch.complex128),
        torch.from_numpy(E_m).to(device=dev, dtype=torch.long),
        deriv=True,
    )

    # TensorBasis parity
    sl = slice(0, 64)
    t = slope_zero_t(1.0)
    Z_b, J_b = tq_qa_points["Z"][sl], tq_qa_points["J"][sl]
    ginv_b = np.linalg.inv(pullback(tq_cy.fs_G(Z_b, np.array(t)), J_b))
    tb = TensorBasis.functions(tq_cy, 2)
    out_np = tb.eval(Z_b, J_b, ginv=ginv_b, second=True)
    out_t = tb.eval_torch(
        torch.from_numpy(Z_b).to(device=dev, dtype=torch.complex128),
        torch.from_numpy(J_b).to(device=dev, dtype=torch.complex128),
        ginv=torch.from_numpy(ginv_b).to(device=dev, dtype=torch.complex128),
        second=True,
    )

    kernel_errors = {
        "det3x3": rel(det3x3(A), torch.linalg.det(A)),
        "inv3x3": rel(inv3x3(A), torch.linalg.inv(A)),
        "cholesky3x3": rel(cholesky3x3(A), L_ref),
        "inv_lower3x3": rel(inv_lower3x3(L_ref), Li_ref),
        "eigvalsh3x3": rel(eigvalsh3x3(A), torch.linalg.eigvalsh(A)),
        "geodesic3x3": rel(geodesic_distance3x3(A, B), d_ref),
        "monomials(Z=0)": float(np.max(np.abs(D_t.cpu().numpy() - D_np)) / np.max(np.abs(D_np))),
        "TensorBasis.lap": float(
            np.max(np.abs(out_t["lap"].cpu().numpy() - out_np["lap"])) / np.max(np.abs(out_np["lap"]))
        ),
    }
    for k, err in kernel_errors.items():
        assert err < 1e-10, f"{k} error too high: {err:.2e}"

    # Optimization trajectory parity & timing (CPU vs CUDA resident & streaming)
    tr_pts = {k: (v[:2400] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    te_pts = {k: (v[2400:3400] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    ans = Ansatz(tq_cy, [1, 2, 2, 1], [1, 1, 1, 1], tr_pts)
    g_fs = pullback(tq_cy.fs_G(tr_pts["Z"], np.array(t)), tr_pts["J"])

    opt_histories: dict[str, list] = {}
    timings: dict[str, dict[str, float]] = {}

    t0 = time.perf_counter()
    ds_tr_c = MetricDataset(ans, tr_pts, chunk=1200, device="cpu", precision="fp64")
    ds_te_c = MetricDataset(ans, te_pts, chunk=1200, device="cpu", precision="fp64")
    m_c = MetricModel(ans, device="cpu")
    opt_histories["cpu"] = optimize(m_c, ds_tr_c, ds_te_c, t, tq_cy, max_iter=20, log_every=5, verbose=False)
    t_opt_c = time.perf_counter() - t0
    t1 = time.perf_counter()
    geo_c = Geometry(tq_cy, tr_pts, g_fs, t)
    laplacian_matrices(geo_c, tb, chunk=1200)
    t_lap_c = time.perf_counter() - t1
    timings["cpu"] = {"opt": t_opt_c, "lap": t_lap_c}

    if has_cuda:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ds_tr_g = MetricDataset(ans, tr_pts, chunk=1200, device="cuda", precision="fp64", resident=True)
        ds_te_g = MetricDataset(ans, te_pts, chunk=1200, device="cuda", precision="fp64", resident=True)
        m_g = MetricModel(ans, device="cuda")
        opt_histories["cuda_resident"] = optimize(m_g, ds_tr_g, ds_te_g, t, tq_cy, max_iter=20, log_every=5, verbose=False)
        torch.cuda.synchronize()
        t_opt_g = time.perf_counter() - t0

        ds_tr_s = MetricDataset(ans, tr_pts, chunk=1200, device="cuda", precision="fp64", resident=False)
        ds_te_s = MetricDataset(ans, te_pts, chunk=1200, device="cuda", precision="fp64", resident=False)
        m_s = MetricModel(ans, device="cuda")
        opt_histories["cuda_streaming"] = optimize(m_s, ds_tr_s, ds_te_s, t, tq_cy, max_iter=20, log_every=5, verbose=False)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        geo_g = Geometry(tq_cy, tr_pts, g_fs, t, device="cuda")
        laplacian_matrices(geo_g, tb, chunk=1200)
        torch.cuda.synchronize()
        t_lap_g = time.perf_counter() - t1
        timings["cuda"] = {"opt": t_opt_g, "lap": t_lap_g}

        assert opt_histories["cuda_resident"][-1]["sigma_test"] == pytest.approx(
            opt_histories["cpu"][-1]["sigma_test"], rel=1e-5
        )
        assert opt_histories["cuda_streaming"][-1]["sigma_test"] == pytest.approx(
            opt_histories["cpu"][-1]["sigma_test"], rel=1e-5
        )

    out = plot_qa_gpu_parity_and_speedup(
        kernel_errors,
        opt_histories,
        timings,
        dev_label,
        QA_FIG_DIR / "qa_02_gpu_kernels_and_parity.png",
    )
    _assert_valid_qa_png(out)


@pytest.mark.slow
def test_qa_visual_03_general_cicy_landscape():
    specs = [
        ("quintic", 150),
        ("p5_24", 35),
        ("p5_33", 35),
        ("p6_223", 30),
        ("p7_2222", 18),
        ("bicubic", 180),
        ("p1_p3_24", 180),
        ("p2_p3_coupled", 35),
        ("p1_p1_p2", 200),
        ("tian_yau", 28),
        ("schoen", 35),
        ("five_p1", 60),
    ]
    records = []
    for name, n_s in specs:
        cy = CICY_CATALOG[name]()
        pts = make_points(cy, kind="auto", n_samples=n_s, rng=np.random.default_rng(10))
        t = np.ones(cy.F)
        gfs = pullback(cy.fs_G(pts["Z"], t), pts["J"])
        vols = np.real(np.linalg.det(gfs)) / pts["Drho"]
        vol_mc = float(np.mean(vols))
        vol_err = float(np.std(vols, ddof=1) / np.sqrt(len(vols)))
        vol_ex = cy.kappa(t)

        Z_sub = pts["Z"][:10]
        Z0, J0, d0 = cy.residue_data(Z_sub, rank=0, patch_rank=0)
        Z1, J1, d1 = cy.residue_data(Z_sub, rank=0, patch_rank=1)
        eta0 = np.real(np.linalg.det(pullback(cy.fs_G(Z0, t), J0))) * d0
        eta1 = np.real(np.linalg.det(pullback(cy.fs_G(Z1, t), J1))) * d1
        patch_err = float(np.max(np.abs(eta0 - eta1) / eta0))

        assert pts["resid"] < 1e-12
        assert patch_err < 1e-9
        assert pts["ess"] > 0.30
        assert vol_mc == pytest.approx(vol_ex, rel=0.08)

        records.append(
            dict(
                name=name,
                K=cy.K,
                F=cy.F,
                vol_mc=vol_mc,
                vol_err=vol_err,
                vol_exact=vol_ex,
                resid=pts["resid"],
                patch_err=patch_err,
                ess=pts["ess"],
            )
        )

    out = plot_qa_general_cicy_landscape(
        records, QA_FIG_DIR / "qa_03_general_cicy_landscape.png"
    )
    _assert_valid_qa_png(out)


def test_qa_visual_04_free_quotients_and_wilson_lines():
    q_records = []
    for label, fn in [
        ("Quintic/Z5", quintic_z5),
        ("TQ/(Z2xZ2)", tetraquadric_z2xz2),
        ("Bicubic/Z3", bicubic_z3),
    ]:
        cy, sym = fn(seed=7)
        pts = make_quotient_points(cy, sym, n_samples=70, rng=np.random.default_rng(1), holomorphic=True)
        min_d = sym.check_free_action(pts["Z"])
        om_err = check_omega_invariance(cy, sym, pts["Z"][:20])["max_rel_complex_err"]
        t = np.ones(cy.F)
        gfs = pullback(cy.fs_G(pts["Z"], t), pts["J"])
        vol_q = float(pts["rho_degree"] * np.mean(np.real(np.linalg.det(gfs)) / pts["Drho"]))
        assert min_d > 0.15
        assert om_err < 1e-11
        q_records.append(
            dict(
                name=label,
                order=sym.order,
                min_dFS=min_d,
                om_err=om_err,
                vol_q=vol_q,
                vol_cover=cy.kappa(t),
            )
        )

    # Full Z_5 Wilson-line decomposition of Quintic J=1 Laplacian spectrum
    cy5, sym5 = quintic_z5(seed=2)
    pts5 = make_quotient_points(cy5, sym5, n_samples=120, rng=np.random.default_rng(0))
    t5 = np.ones(1)
    g5 = pullback(cy5.fs_G(pts5["Z"], t5), pts5["J"])
    dev = "cuda" if torch.cuda.is_available() else None
    geo5 = Geometry(cy5, pts5, g5, t5, device=dev)

    tb = TensorBasis.functions(cy5, 1)
    E_full, O_full = laplacian_matrices(geo5, tb)
    lam_full, _, _ = spectrum(E_full, O_full, device=dev)

    # Identify exact Z_5 character chi_q(g_i) = (g_i[1,1])^q for q = 0..4
    base_char = np.array([complex(sym5.elements[i][1, 1]) for i in range(sym5.order)])
    wilson_eigs: dict[int, np.ndarray] = {}
    for q in range(5):
        eq_b = EquivariantBasis(tb, sym5, character=base_char**q)
        Eq, Oq = laplacian_matrices(geo5, eq_b)
        lam_q, _, _ = spectrum(Eq, Oq, device=dev)
        wilson_eigs[q] = lam_q

    union = np.sort(np.concatenate(list(wilson_eigs.values())))
    assert np.allclose(union, lam_full, rtol=1e-7, atol=1e-7)

    out = plot_qa_quotients_and_wilson_lines(
        q_records,
        lam_full,
        wilson_eigs,
        QA_FIG_DIR / "qa_04_free_quotients_and_wilson_lines.png",
    )
    _assert_valid_qa_png(out)


def test_qa_visual_05_toric_hypersurfaces_and_p11222_kahler_cone():
    t_map = {
        "toric_quintic": [1.0],
        "toric_p11222": [1.0, 1.0],
        "toric_bicubic": [1.0, 1.0],
        "toric_p1xp1xp2": [1.0, 1.0, 1.0],
        "toric_tetraquadric": [1.0, 1.0, 1.0, 1.0],
        "toric_p1xp1xdp2": [1.0, 1.0, 1.0, 2.0, 2.0],
    }
    records = []
    for name, t_vec in t_map.items():
        tcy = TORIC_CATALOG[name](seed=3)
        t = np.array(t_vec, dtype=float)
        pts = make_toric_points(tcy, n_samples=220, rng=np.random.default_rng(0))
        g_glsm = pullback(tcy.glsm_G(pts["Z"], t), pts["J"])
        vols = np.real(np.linalg.det(g_glsm)) / pts["Drho"]
        vol_mc = float(np.mean(vols))
        vol_err = float(np.std(vols, ddof=1) / np.sqrt(len(vols)))
        vol_ex = tcy.kappa(t)

        Z_sub = pts["Z"][:15]
        Z0, J0, d0 = tcy.residue_data(Z_sub, rank=0, patch_rank=0)
        Z2, J2, d2 = tcy.residue_data(Z_sub, rank=0, patch_rank=1)
        eta0 = np.real(np.linalg.det(pullback(tcy.glsm_G(Z0, t), J0))) * d0
        eta2 = np.real(np.linalg.det(pullback(tcy.glsm_G(Z2, t), J2))) * d2
        patch_err = float(np.max(np.abs(eta0 - eta2) / eta0))

        assert patch_err < 1e-10
        assert vol_mc == pytest.approx(vol_ex, rel=0.06)
        records.append(
            dict(
                name=tcy.name,
                h11=tcy.h11,
                chi=tcy.euler_characteristic(),
                vol_mc=vol_mc,
                vol_err=vol_err,
                vol_exact=vol_ex,
                patch_err=patch_err,
            )
        )

    # Scan Kahler modulus t1 on resolved P11222[8] at fixed t0 = 1: exact kappa(1, t1) = 8 + 12 t1
    p11222 = toric_p11222(seed=2)
    pts_scan = make_toric_points(p11222, n_samples=260, rng=np.random.default_rng(5))
    t1_grid = np.array([0.3, 0.7, 1.2, 1.8, 2.5, 3.2])
    vmc_list, vse_list, vex_list = [], [], []
    for t1 in t1_grid:
        t_cur = np.array([1.0, float(t1)])
        g = pullback(p11222.glsm_G(pts_scan["Z"], t_cur), pts_scan["J"])
        vols = np.real(np.linalg.det(g)) / pts_scan["Drho"]
        vmc_list.append(float(np.mean(vols)))
        vse_list.append(float(np.std(vols, ddof=1) / np.sqrt(len(vols))))
        vex_list.append(p11222.kappa(t_cur))

    assert np.allclose(vmc_list, vex_list, rtol=0.05)
    p11222_scan = dict(
        t1=t1_grid,
        vol_mc=np.array(vmc_list),
        vol_err=np.array(vse_list),
        vol_exact=np.array(vex_list),
    )

    out = plot_qa_toric_hypersurfaces(
        records, p11222_scan, QA_FIG_DIR / "qa_05_toric_hypersurfaces_validation.png"
    )
    _assert_valid_qa_png(out)


def test_qa_visual_06_adaptive_importance_and_conifold():
    # Weight-tail suppression on resolved P11222[8]
    p11222 = toric_p11222(seed=2)
    t = np.array([1.0, 1.0])
    p_raw = make_toric_points(p11222, n_samples=260, rng=np.random.default_rng(0))
    p_b5 = tempered_resample(p_raw, rng=np.random.default_rng(1), beta=0.5)
    p_b8 = tempered_resample(p_raw, rng=np.random.default_rng(2), beta=0.8)

    weight_sets = {}
    for lbl, p in [("Raw cones", p_raw), ("Tempered b=0.5", p_b5), ("Tempered b=0.8", p_b8)]:
        g = pullback(p11222.glsm_G(p["Z"], t), p["J"])
        vr = float(np.mean(np.real(np.linalg.det(g)) / p["Drho"])) / p11222.kappa(t)
        weight_sets[lbl] = dict(w=p["w"], ess=p["ess"], vol_ratio=vr)

    assert weight_sets["Tempered b=0.8"]["ess"] > weight_sets["Tempered b=0.5"]["ess"] > weight_sets["Raw cones"]["ess"]

    # Conifold proximity scan on Dwork quintic as psi -> 1
    psis = np.array([0.0, 0.4, 0.7, 0.9, 0.96, 0.99, 0.999])
    ess_raw, ess_tmp, wmax_raw, wmax_tmp, vol_r = [], [], [], [], []
    for psi in psis:
        dq = fermat_quintic(psi=float(psi))
        pq = make_points(dq, "auto", n_samples=220, rng=np.random.default_rng(0))
        pq_r = tempered_resample(pq, rng=np.random.default_rng(1), beta=0.6)
        d_raw = ess_diagnostics(pq)
        d_tmp = ess_diagnostics(pq_r)
        g = pullback(dq.fs_G(pq_r["Z"], [1.0]), pq_r["J"])
        vr = float(np.mean(np.real(np.linalg.det(g)) / pq_r["Drho"])) / 5.0
        ess_raw.append(d_raw["ess"])
        ess_tmp.append(d_tmp["ess"])
        wmax_raw.append(d_raw["w_max_ratio"])
        wmax_tmp.append(d_tmp["w_max_ratio"])
        vol_r.append(vr)

    assert np.all(np.array(ess_tmp) > np.array(ess_raw))
    assert np.all(np.array(wmax_tmp) < np.array(wmax_raw))
    assert np.allclose(vol_r, 1.0, atol=0.04)

    conifold_scan = dict(
        psi=psis,
        ess_raw=np.array(ess_raw),
        ess_tempered=np.array(ess_tmp),
        wmax_raw=np.array(wmax_raw),
        wmax_tempered=np.array(wmax_tmp),
        vol_ratio=np.array(vol_r),
    )
    out = plot_qa_adaptive_importance(
        weight_sets, conifold_scan, QA_FIG_DIR / "qa_06_adaptive_importance_sampling.png"
    )
    _assert_valid_qa_png(out)


def test_qa_visual_07_live_ricci_flat_and_hym_collapse(tq_cy, tq_qa_points):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_pts = {k: (v[:3600] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    te_pts = {k: (v[3600:5600] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    t = slope_zero_t(1.0)

    ans = Ansatz(tq_cy, [1, 2, 2, 1], [2, 2, 2, 2], tr_pts)
    ds_tr = MetricDataset(ans, tr_pts, device=dev)
    ds_te = MetricDataset(ans, te_pts, device=dev)
    model = MetricModel(ans, device=dev)
    optimize(model, ds_tr, ds_te, t, tq_cy, max_iter=40, log_every=10, verbose=False)
    diag = diagnostics(model, ds_te, t, tq_cy)
    assert diag["sigma"] < 0.5 * diag["sigma_FS"]

    # Evaluate eta_FS and eta_CY on held-out test set
    g_cy = export_metric(model, ans, t, te_pts, device=dev)
    g_fs = pullback(tq_cy.fs_G(te_pts["Z"], np.array(t)), te_pts["J"])
    eta_fs = np.real(np.linalg.det(g_fs)) * te_pts["dpb2"]
    eta_cy = np.real(np.linalg.det(g_cy)) * te_pts["dpb2"]

    # Solve HYM on the freshly fitted Ricci-flat CY metric for all 3 bundles
    geo = Geometry(tq_cy, te_pts, g_cy, t, device=dev if dev == "cuda" else None)
    tb = TensorBasis.functions(tq_cy, 2)
    E, O = laplacian_matrices(geo, tb)
    psis = []
    lf_before_l3 = None
    lf_after_l3 = None
    for idx_b, d in enumerate(MODEL):
        x, c = hym_solve(geo, tb, E, O, d)
        psi, lap = eval_function(geo, tb, x, with_laplacian=True)
        psis.append(psi)
        if idx_b == 2:
            LF0 = lambda_F0(geo, d)
            lf_before_l3 = LF0 - c
            lf_after_l3 = LF0 + lap - c

    psi_sum_max = float(np.max(np.abs(sum(psis))))
    assert psi_sum_max < 1e-12
    assert lf_before_l3 is not None and lf_after_l3 is not None
    assert float(np.sum(geo.v * np.abs(lf_after_l3))) < float(np.sum(geo.v * np.abs(lf_before_l3)))

    out = plot_qa_ricci_flat_and_hym_live(
        eta_fs,
        eta_cy,
        te_pts["w"],
        lf_before_l3,
        lf_after_l3,
        geo.v,
        diag["sigma_FS"],
        diag["sigma"],
        psi_sum_max,
        QA_FIG_DIR / "qa_07_ricci_flat_and_hym_live_qa.png",
    )
    _assert_valid_qa_png(out)
