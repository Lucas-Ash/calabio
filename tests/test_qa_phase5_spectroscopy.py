"""QA Phase 5: Matrix-Free GPU LOBPCG, Weyl's Law, (0,q)-Form Hodge Laplacians & Charged Matter KK Towers."""
from __future__ import annotations

from math import comb
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest
import torch

from calabio.bases import TensorBasis
from calabio.bundles import MODEL, ambient_zero_modes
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
    neural_diagnostics,
    slope_zero_t,
    train_neural_metric,
)
from calabio.operators import (
    BundleForm01Basis,
    Form01Basis,
    Geometry,
    LocalAxisStencil,
    MatrixFreeScalarLaplacian,
    hodge01_spectrum,
    hym_solve,
    laplacian_matrices,
    lobpcg_generalized,
    spectrum,
    torus6_hodge_spectrum,
    weyl_diagnostics,
    weyl_law_count,
)
from calabio.plotting import (
    plot_qa_phase5_bundle_dolbeault_kk,
    plot_qa_phase5_hodge_t6_and_cp3,
    plot_qa_phase5_lobpcg_weyl_quintic,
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


def test_weyl_law_exact_cp3_asymptotics():
    """Verify Weyl's law N_Weyl(Lambda) = 1/(384 pi^3) * Lambda^3 against exact analytical CP^3 spectrum."""
    vol_raw = (2.0 * np.pi) ** 3 / 6.0  # 4 pi^3 / 3
    scale = vol_raw ** (-1.0 / 3.0)
    # Exact cumulative mode count up to level k on CP^3 is C(k+3, 3)^2; unit-vol eigenvalue is 2 k (k+3) / scale
    k = 60
    n_exact = float(comb(k + 3, 3) ** 2)
    lam_unit = (2.0 * k * (k + 3)) / scale
    n_weyl = float(weyl_law_count(lam_unit, vol=1.0, real_dim=6))
    # Leading-order Weyl term matches exact count within < 5% at k=60 (O(1/k) boundary/curvature subleading term)
    assert n_weyl == pytest.approx(n_exact, rel=0.05)


def test_matrix_free_lobpcg_exact_parity_with_dense():
    """Verify MatrixFreeScalarLaplacian matvec parity (< 1e-13) and LOBPCG parity (< 1e-10) on CP^3."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cp3, pts, _ = sample_cp3_points(n=2000, seed=0)
    g = pullback(cp3.fs_G(pts["Z"], [1.0]), pts["J"])
    geo = Geometry(cp3, pts, g, [1.0], device=dev if dev == "cuda" else None)
    tb = TensorBasis.functions(cp3, 2)  # B = 100

    E_d, O_d = laplacian_matrices(geo, tb, device=dev)
    lam_d, _, _ = spectrum(E_d, O_d, device=dev)

    mf = MatrixFreeScalarLaplacian(geo, tb, chunk=1000, device=dev)
    I_t = torch.eye(tb.B, dtype=torch.complex128, device=mf.device)
    E_mf, O_mf = mf.matvec_EO(I_t)
    assert np.allclose(E_mf.cpu().numpy(), E_d, rtol=1e-12, atol=1e-12)
    assert np.allclose(O_mf.cpu().numpy(), O_d, rtol=1e-12, atol=1e-12)

    res = lobpcg_generalized(
        mf.matvec_EO,
        tb.B,
        k=20,
        diag_E=mf.diag_E,
        diag_O=mf.diag_O,
        tol=1e-8,
        device=dev,
    )
    assert res["converged"]
    assert np.allclose(res["eigenvalues"], lam_d[:20], rtol=1e-10, atol=1e-10)


def test_hodge01_exact_cp3_strong_form_coclose():
    """Verify exact Kahler identity 2 dbar^dagger(dbar f) = Delta_0 f = 8 f on CP^3 via LocalAxisStencil."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cp3, pts, _ = sample_cp3_points(n=200, seed=0)
    g = pullback(cp3.fs_G(pts["Z"], [1.0]), pts["J"])
    st = LocalAxisStencil(cp3, pts, g, [1.0], device=dev)

    Z_st = torch.from_numpy(st.Z_st_np).to(st.device, torch.complex128)
    J_st = torch.from_numpy(st.J_st_np).to(st.device, torch.complex128)
    ginv = torch.from_numpy(st.geo.ginv).to(st.device, torch.complex128)

    def dbar_f0(Z, J):
        r2 = (Z.real**2 + Z.imag**2).sum(dim=1)
        Jc = J.conj()
        z_dot_Jc = torch.einsum("nk,nka->na", Z, Jc)
        hor0 = Jc[:, 0, :] - (Z[:, 0].conj()[:, None] * z_dot_Jc) / r2[:, None]
        return (Z[:, 0] / r2)[:, None] * hor0

    A_st = dbar_f0(Z_st.reshape(13 * 200, 4), J_st.reshape(13 * 200, 4, 3)).reshape(13, 200, 3)
    inv_2h = 1.0 / (2.0 * st.h)
    d_A = torch.empty((200, 3, 3), dtype=torch.complex128, device=st.device)
    db_A = torch.empty((200, 3, 3), dtype=torch.complex128, device=st.device)
    for a in range(3):
        b = 1 + 4 * a
        dx = (A_st[b] - A_st[b + 1]) * inv_2h
        dy = (A_st[b + 2] - A_st[b + 3]) * inv_2h
        d_A[:, a] = 0.5 * (dx - 1j * dy)
        db_A[:, a] = 0.5 * (dx + 1j * dy)

    dbar_A = db_A - db_A.transpose(1, 2)
    adj_A = -torch.einsum("nba,nab->n", ginv, d_A)
    Z0 = Z_st[0]
    f0 = (Z0[:, 0].real**2 + Z0[:, 0].imag**2) / (Z0.real**2 + Z0.imag**2).sum(dim=1) - 0.25
    ratio = (2.0 * adj_A * st.geo.scale / f0).real

    assert float(dbar_A.abs().max().item()) < 1e-8
    assert float((ratio - 8.0).abs().max().item()) < 1e-4


@pytest.mark.gpu
def test_qa_visual_13_phase5_lobpcg_weyl_and_quintic_kk():
    """Fermat Quintic CY KK spectrum: S_5 x Z_5^4 multiplets (1, 20, 4), Matrix-Free LOBPCG parity & Weyl (QA-13)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fq = fermat_quintic(psi=0.0)
    rng = np.random.default_rng(0)
    pts_tr = make_points(fq, "auto", 1600 if dev == "cuda" else 400, rng)  # 8000 pts on GPU
    pts_sp = make_points(fq, "auto", 2000 if dev == "cuda" else 500, rng)  # 10000 pts for crisp KK spectrum

    tr_ds = NeuralMetricDataset(fq, pts_tr, [1.0], device=dev)
    sp_ds = NeuralMetricDataset(fq, pts_sp, [1.0], device=dev)
    torch.manual_seed(0)
    phi_q = PhiNetworkMetric(fq, hidden=64, depth=3, activation="square", device=dev)
    train_neural_metric(
        phi_q,
        tr_ds,
        sp_ds,
        fq,
        adam_epochs=30 if dev == "cuda" else 10,
        batch_size=2048,
        lr=5e-3,
        lbfgs_steps=50 if dev == "cuda" else 15,
        lbfgs_log_every=25,
        verbose=False,
    )
    diag = neural_diagnostics(phi_q, sp_ds, fq)
    g_cy = export_neural_metric(phi_q, fq, [1.0], pts_sp, device=dev)
    g_fs = pullback(fq.fs_G(pts_sp["Z"], [1.0]), pts_sp["J"])

    geo_cy = Geometry(fq, pts_sp, g_cy, [1.0], device=dev if dev == "cuda" else None)
    geo_fs = Geometry(fq, pts_sp, g_fs, [1.0], device=dev if dev == "cuda" else None)
    tb = TensorBasis.functions(fq, 2)  # B = 225

    E_fs, O_fs = laplacian_matrices(geo_fs, tb, device=dev)
    lam_fs, _, _ = spectrum(E_fs, O_fs, device=dev)

    E_cy, O_cy = laplacian_matrices(geo_cy, tb, device=dev)
    lam_cy_dense, _, _ = spectrum(E_cy, O_cy, device=dev)

    mf_cy = MatrixFreeScalarLaplacian(geo_cy, tb, chunk=2500, device=dev)
    lb_cy = lobpcg_generalized(
        mf_cy.matvec_EO,
        tb.B,
        k=28,
        diag_E=mf_cy.diag_E,
        diag_O=mf_cy.diag_O,
        tol=1e-7,
        max_iter=80,
        device=dev,
    )
    assert lb_cy["converged"]
    assert np.allclose(lb_cy["eigenvalues"][:26], lam_cy_dense[:26], rtol=1e-9, atol=1e-9)

    # Verify S_5 x Z_5^4 degeneracy structure on Fermat Quintic CY: 1 zero mode, 20-plet (~41), 4-plet (~60+)
    assert lam_cy_dense[0] < 1e-10
    m20 = lam_cy_dense[1:21]
    m4 = lam_cy_dense[21:25]
    # Tight 20-plet cluster well-separated from the 4-plet!
    assert float(np.std(m20) / np.mean(m20)) < 0.08
    assert float(np.mean(m4)) > float(np.mean(m20)) + 10.0

    # Exact analytical CP^3 eigenvalues up to k=3 (1 + 15 + 84 + 300 = 400 modes) for Weyl comparison
    vol_cp3 = (2.0 * np.pi) ** 3 / 6.0
    sc_cp3 = vol_cp3 ** (-1.0 / 3.0)
    cp3_eigs = []
    for k in range(4):
        mult = comb(k + 3, 3) ** 2 - (comb(k + 2, 3) ** 2 if k > 0 else 0)
        cp3_eigs.extend([(2.0 * k * (k + 3)) / sc_cp3] * mult)
    cp3_eigs_arr = np.array(cp3_eigs, dtype=float)
    wd = weyl_diagnostics(lam_cy_dense, vol=1.0)
    assert np.isfinite(wd["tail_ratio"])

    out = plot_qa_phase5_lobpcg_weyl_quintic(
        lam_fs,
        lam_cy_dense,
        lb_cy["eigenvalues"],
        lb_cy["residual_history"],
        cp3_eigs_arr,
        weyl_law_count,
        diag["sigma"],
        QA_FIG_DIR / "qa_13_phase5_lobpcg_weyl_and_quintic_kk.png",
    )
    _assert_valid_png(out)


@pytest.mark.gpu
def test_qa_visual_14_phase5_hodge_laplacian_t6_and_cp3():
    """Exact (0,q) Hodge Laplacians on T^6 (Betti 1,3,3,1 & Hodge duality) and CP^3 (0,1) SU(4) multiplets (QA-14)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Exact flat T^6 across q = 0, 1, 2, 3
    t6 = torus6_hodge_spectrum(max_shell=1, grid_n=4, device=dev)
    assert t6["betti"] == {0: 1, 1: 3, 2: 3, 3: 1}
    assert float(np.max(np.abs(t6["spectra"][1] - t6["spectra"][2]))) < 1e-12
    assert float(np.max(np.abs(t6["spectra"][0] - t6["spectra"][3]))) < 1e-12
    exact_shell = 4.0 * np.pi**2
    for q, exp_mult in [(0, 12), (1, 36), (2, 36), (3, 12)]:
        s = t6["spectra"][q]
        nz = s[s > 1.0]
        assert int(np.sum(np.abs(nz - exact_shell) < 1e-6)) == exp_mult

    # 2. Exact CP^3 (0,1)-form Hodge spectrum (h^{0,1} = 0, SU(4) 15-plet at 8 & 45-plet at 16)
    n_cp3 = 16000 if dev == "cuda" else 3000
    cp3, pts_cp3, _ = sample_cp3_points(n=n_cp3, seed=0)
    g_cp3 = pullback(cp3.fs_G(pts_cp3["Z"], [1.0]), pts_cp3["J"])
    st_cp3 = LocalAxisStencil(cp3, pts_cp3, g_cp3, [1.0], device=dev)
    f01 = Form01Basis(cp3, J_fn=1)
    res_cp3 = hodge01_spectrum(st_cp3, f01, chunk=512, tol=1e-7, device=dev)
    lam_raw = res_cp3["eigenvalues"] * st_cp3.geo.scale

    # h^{0,1}(CP^3) = 0 (strictly positive gap!), exact 15-plet mean ~ 8.0 and 45-plet mean ~ 16.0
    assert lam_raw[0] > 6.5
    assert float(np.mean(lam_raw[:15])) == pytest.approx(8.0, rel=0.05)
    assert float(np.mean(lam_raw[15:60])) == pytest.approx(16.0, rel=0.05)

    out = plot_qa_phase5_hodge_t6_and_cp3(
        t6,
        lam_raw,
        QA_FIG_DIR / "qa_14_phase5_hodge_laplacian_t6_and_cp3.png",
    )
    _assert_valid_png(out)


@pytest.mark.gpu
def test_qa_visual_15_phase5_bundle_dolbeault_kk_tower(tq_cy):
    """Bundle-valued Dolbeault Laplacian 2 Delta_{dbar, L} on Tetraquadric: exact h^1=(2,2,4) & KK gap (QA-15)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = slope_zero_t(1.0)
    pts = make_points(tq_cy, "tetraquadric", 1400 if dev == "cuda" else 400, np.random.default_rng(0))
    g_fs = pullback(tq_cy.fs_G(pts["Z"], t), pts["J"])
    st = LocalAxisStencil(tq_cy, pts, g_fs, t, device=dev)

    # Solve HYM fiber metric H_k = H_0 e^{-psi_k} for each bundle in MODEL
    tb_hym = TensorBasis.functions(tq_cy, 2)
    Eh, Oh = laplacian_matrices(st.geo, tb_hym, device=dev)

    bundle_spectra = []
    zero_max_js1 = []
    zero_max_js2 = []
    first_massive = []
    labels = [r"$L_1 = \mathcal{O}(0,0,-2,1)$", r"$L_2 = \mathcal{O}(1,-2,0,0)$", r"$L_3 = \mathcal{O}(-1,2,2,-1)$"]

    for idx_b, (d, h1) in enumerate(zip(MODEL, (2, 2, 4))):
        x_hym, _ = hym_solve(st.geo, tb_hym, Eh, Oh, d)
        x_t = torch.from_numpy(x_hym).to(device=st.device, dtype=torch.complex128)
        d_t = torch.tensor(d, dtype=torch.float64, device=st.device)

        def H_hym_fn(Z_t, d_vec=d_t, xv=x_t):
            r2 = torch.stack(
                [(Z_t[:, blk].real ** 2 + Z_t[:, blk].imag ** 2).sum(dim=1) for blk in tq_cy.blocks],
                dim=1,
            )
            h0 = torch.exp(-(torch.log(r2) @ d_vec))
            J_dum = torch.zeros((len(Z_t), tq_cy.nh, 3), dtype=torch.complex128, device=Z_t.device)
            psi = (tb_hym.eval_torch(Z_t, J_dum)["f"] @ xv).real
            return h0 * torch.exp(-psi)

        nu_fn = lambda Z, J, k=idx_b: ambient_zero_modes(tq_cy, Z, J)[k]

        # Js = 1 (all 3 bundles)
        b1 = BundleForm01Basis(tq_cy, d, nu_fn, J_s=1, J_fn=1)
        r1 = hodge01_spectrum(st, b1, H_fn=H_hym_fn, chunk=256, tol=1e-7, device=dev)
        e1 = r1["eigenvalues"]
        zero_max_js1.append(float(e1[h1 - 1]))

        # Js = 2: exact-shift enrichment drives the h^1 zero modes strictly closer to 0!
        # Use J_fn=0 for L3 Js=2 to keep B well below n_pts and isolate exact-shift zero-mode convergence cleanly
        b2 = BundleForm01Basis(tq_cy, d, nu_fn, J_s=2, J_fn=1 if idx_b < 2 else 0)
        r2 = hodge01_spectrum(st, b2, H_fn=H_hym_fn, chunk=256, tol=1e-7, device=dev)
        e2 = r2["eigenvalues"]
        zero_max_js2.append(float(e2[h1 - 1]))

        # Assert monotonic drop of zero-mode ceiling from Js=1 -> Js=2!
        assert e2[h1 - 1] < e1[h1 - 1]

        # Use Js=2 full spectrum for L1, L2 and Js=1 full spectrum for L3 in the staircase
        e_plot = e2 if idx_b < 2 else e1
        gap = float(e_plot[h1] / max(float(e_plot[h1 - 1]), 1e-6))
        assert gap > 2.0  # Clean physical KK mass gap separating h^1 zero modes from massive charged tower!
        first_massive.append(float(e_plot[h1]))
        bundle_spectra.append(dict(label=f"L{idx_b+1}", h1=h1, eigs=e_plot, gap_ratio=gap))

    js_conv = dict(
        labels=labels,
        zero_max_js1=zero_max_js1,
        zero_max_js2=zero_max_js2,
        first_massive=first_massive,
    )
    out = plot_qa_phase5_bundle_dolbeault_kk(
        bundle_spectra,
        js_conv,
        QA_FIG_DIR / "qa_15_phase5_bundle_dolbeault_kk_tower.png",
    )
    _assert_valid_png(out)
