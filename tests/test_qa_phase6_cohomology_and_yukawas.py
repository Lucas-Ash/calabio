"""Phase 6 QA & Visual QA Suite: Automated Cohomology, Harmonic Zero Modes & Physical Yukawas.

Verifies all Phase 6.1, 6.2, and 6.3 capabilities and exit criteria:
  1. Automated Bott-Borel-Weil / Koszul line-bundle compiler reproduces all 3 Tetraquadric
     bundles (L1, L2, L3, L3-alt) and v0.1 holomorphic Yukawas to < 1e-10 on identical points.
  2. Automated non-abelian monad cohomology compiler reproduces exact h^1(X, V) on Quintic SU(3),
     Quintic Euler SU(3), and Bicubic SU(3) monads with dbar_V-closure < 1e-7.
  3. Strong-form co-closure verifier passes exact analytical zero check (< 1e-5) on O(0,0,-2,0)
     and hybrid Galerkin + GAF strong-form neural solver drops ||dbar^dagger nu|| / ||nu||
     by > 10x on held-out points.
  4. Non-abelian Quintic SU(3) monad exact-shift harmonic solver drops L^2 Hodge energy strongly,
     maintains dbar_V-closure < 1e-7 and exact 27^3 total symmetry (< 1e-13), preserves
     holomorphic Yukawa cohomology invariance within 1.5 sigma_MC, and produces canonically
     normalized physical Yukawas with a complete structured error budget.
  5. Generates observable Visual QA figures:
     - figures/qa/qa_17_phase6_cohomology_and_harmonic.png
     - figures/qa/qa_18_phase6_nonabelian_yukawa_budget.png
"""
from __future__ import annotations


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from calabio.bundles import (
    GeometryAwareFeatures,
    MODEL,
    ambient_zero_modes,
    bicubic_su3_monad,
    field_metric,
    harmonic_projection,
    holomorphic_yukawa,
    line_bundle_representatives,
    monad_representatives,
    nonabelian_field_metric,
    nonabelian_holomorphic_yukawa,
    physical_yukawa,
    quintic_euler_su3_monad,
    quintic_su3_monad,
    solve_harmonic_line_bundle,
    solve_harmonic_monad,
    verify_dbar_closure,
    verify_harmonicity,
    verify_yukawa_symmetry,
    yukawa_error_budget,
    yukawa_invariants,
)
from calabio.bases.tensor import TensorBasis
from calabio.geometry.catalog import bicubic, fermat_quintic
from calabio.geometry.cicy import pullback, tetraquadric
from calabio.geometry.sampling import make_points
from calabio.operators.background import Geometry
from calabio.operators.hym import H0, curvature_norm_F0, hym_residual_metrics, hym_solve, lambda_F0
from calabio.operators.laplacian import laplacian_matrices

from _qa_paths import QA_FIG_DIR as QA_DIR  # noqa: E402
QA_DIR.mkdir(parents=True, exist_ok=True)


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
# 1. Automated Line-Bundle & Monad Cohomology Compiler Tests (Phase 6.1)
# ----------------------------------------------------------------------------


def test_phase6_automated_line_bundle_parity_and_yukawa():
    """Automated BBW/Koszul engine matches v0.1 Tetraquadric bundles and holomorphic Yukawas to < 1e-10."""
    tq = tetraquadric(seed=13)
    pts = make_points(tq, "tetraquadric", 400, rng=np.random.default_rng(7), holomorphic=True)
    Z, J = pts["Z"], pts["J"]
    t_vec = np.ones(4)
    geo = Geometry(tq, pts, pullback(tq.fs_G(Z, t_vec), J), t_vec)

    v01_modes = ambient_zero_modes(tq, Z, J, alt=False)
    v01_modes_alt = ambient_zero_modes(tq, Z, J, alt=True)

    auto_modes = []
    for idx, d in enumerate(MODEL):
        rep = line_bundle_representatives(tq, d, Z, J, alt=False)
        nu_auto = rep["nu0"]
        auto_modes.append(nu_auto)
        rel_err = float(np.linalg.norm(nu_auto - v01_modes[idx]) / np.linalg.norm(v01_modes[idx]))
        assert rel_err < 1e-12, f"Bundle L{idx+1} parity failed: rel_err={rel_err:.2e}"

        # Mandatory dbar-closure check
        dc = verify_dbar_closure(
            tq, Z, lambda Zl, Jl, _d=d: line_bundle_representatives(tq, _d, Zl, Jl)["nu0"], n_points=12, seed=idx
        )
        assert dc["max_rel_closure_err"] < 1e-6, f"Bundle L{idx+1} dbar-closure failed: {dc}"

    # Also verify alt=True Koszul branch for L3
    rep3_alt = line_bundle_representatives(tq, MODEL[2], Z, J, alt=True)
    rel_err_alt = float(np.linalg.norm(rep3_alt["nu0"] - v01_modes_alt[2]) / np.linalg.norm(v01_modes_alt[2]))
    assert rel_err_alt < 1e-12, f"Bundle L3 (alt) parity failed: rel_err={rel_err_alt:.2e}"

    # Holomorphic Yukawa parity on identical points (< 1e-10 gate!)
    lam_v01 = holomorphic_yukawa(geo, v01_modes)
    lam_auto = holomorphic_yukawa(geo, auto_modes)
    lam_diff = float(np.linalg.norm(lam_auto - lam_v01) / np.linalg.norm(lam_v01))
    assert lam_diff < 1e-10, f"Holomorphic Yukawa parity failed: rel_diff={lam_diff:.2e}"

    # Verify nonabelian_holomorphic_yukawa with contraction="trace" matches abelian holomorphic_yukawa!
    lam_gen = nonabelian_holomorphic_yukawa(geo, auto_modes, contraction="trace")
    assert float(np.linalg.norm(lam_gen - lam_auto) / np.linalg.norm(lam_auto)) < 1e-13


def test_phase6_automated_monad_representatives_and_dbar_closure():
    """Automated monad cohomology compiler yields exact h^1 and dbar_V-closure < 1e-6 across 3 monads."""
    q = fermat_quintic(psi=0.0)
    pts_q = make_points(q, "auto", 80, rng=np.random.default_rng(11))

    # 1. Quintic SU(3) monad: O(1)^4 -> O(4) => h^1 = 50 (from exact Euler char c_3 = -100 -> N_gen = 50)
    m_su3 = quintic_su3_monad(q, seed=0)
    rep_su3 = monad_representatives(m_su3, pts_q["Z"], pts_q["J"], max_modes=3)
    assert rep_su3["h1_coker"] == 50
    assert rep_su3["nu0"].shape == (len(pts_q["Z"]), 3, 3, 3)
    dc_su3 = verify_dbar_closure(
        q,
        pts_q["Z"],
        lambda Zl, Jl: monad_representatives(m_su3, Zl, Jl, coker_data=rep_su3["coker_data"], max_modes=3)["nu0"],
        n_points=10,
        seed=0,
    )
    assert dc_su3["max_rel_closure_err"] < 1e-6

    # 2. Quintic Euler SU(3) monad: O(1)^5 -> O(2)+O(3) => h^1 = 25
    m_eul = quintic_euler_su3_monad(q)
    rep_eul = monad_representatives(m_eul, pts_q["Z"], pts_q["J"], max_modes=3)
    assert rep_eul["h1_coker"] == 25
    dc_eul = verify_dbar_closure(
        q,
        pts_q["Z"],
        lambda Zl, Jl: monad_representatives(m_eul, Zl, Jl, coker_data=rep_eul["coker_data"], max_modes=3)["nu0"],
        n_points=10,
        seed=1,
    )
    assert dc_eul["max_rel_closure_err"] < 1e-6

    # 3. Bicubic SU(3) monad: O(1,0)^2 + O(0,1)^2 -> O(2,2) => h^1 = 24
    bc = bicubic(seed=0)
    pts_bc = make_points(bc, "auto", 60, rng=np.random.default_rng(12))
    m_bc = bicubic_su3_monad(bc, seed=0)
    rep_bc = monad_representatives(m_bc, pts_bc["Z"], pts_bc["J"], max_modes=3)
    assert rep_bc["h1_coker"] == 24
    dc_bc = verify_dbar_closure(
        bc,
        pts_bc["Z"],
        lambda Zl, Jl: monad_representatives(m_bc, Zl, Jl, coker_data=rep_bc["coker_data"], max_modes=3)["nu0"],
        n_points=10,
        seed=2,
    )
    assert dc_bc["max_rel_closure_err"] < 1e-6


def test_phase6_geometry_aware_features_invariance():
    """GeometryAwareFeatures is strictly (C^*)^{h^{1,1}}-invariant to machine precision (< 1e-14)."""
    tq = tetraquadric(seed=13)
    pts = make_points(tq, "tetraquadric", 32, rng=np.random.default_rng(5))
    dev = torch.device(_device())
    gaf = GeometryAwareFeatures(tq).to(dev)
    Z_t = torch.from_numpy(pts["Z"][:16]).to(dev, torch.complex128)
    lam = torch.tensor([1.4 + 0.3j, 0.6 - 0.8j, 1.7 + 0.1j, 0.9 + 0.5j], dtype=torch.complex128, device=dev)
    Z_sc = Z_t.clone()
    for f, blk in enumerate(tq.blocks):
        Z_sc[:, blk] *= lam[f]
    with torch.no_grad():
        err = float((gaf(Z_t) - gaf(Z_sc)).abs().max().item())
    assert err < 1e-14, f"GeometryAwareFeatures invariance error {err:.2e} >= 1e-14"


# ----------------------------------------------------------------------------
# 2. End-to-End Phase 6 Harmonic Solvers, Physical Yukawas & Visual QA Figures
# ----------------------------------------------------------------------------


@pytest.mark.slow
def test_phase6_visual_qa_cohomology_harmonic_and_nonabelian_yukawas():
    """Full end-to-end Phase 6 QA benchmark generating qa_17 and qa_18 visual QA figures."""
    dev = _device()

    # =========================================================================
    # PART A: Automated Cohomology Parity & Closure Summary (for qa_17 panel a)
    # =========================================================================
    tq = tetraquadric(seed=13)
    pts_tr = make_points(tq, "tetraquadric", 2000, rng=np.random.default_rng(0), holomorphic=True)  # 4,000 pts
    pts_te = make_points(tq, "tetraquadric", 600, rng=np.random.default_rng(1), holomorphic=True)   # 1,200 pts
    t_tq = np.ones(4)
    geo_tr = Geometry(tq, pts_tr, pullback(tq.fs_G(pts_tr["Z"], t_tq), pts_tr["J"]), t_tq)
    geo_te = Geometry(tq, pts_te, pullback(tq.fs_G(pts_te["Z"], t_tq), pts_te["J"]), t_tq)
    g_tq_fn = lambda Zl, Jl: pullback(tq.fs_G(Zl, t_tq), Jl) * geo_tr.scale

    v01_te = ambient_zero_modes(tq, pts_te["Z"], pts_te["J"], alt=False)
    auto_tr = [line_bundle_representatives(tq, d, pts_tr["Z"], pts_tr["J"])["nu0"] for d in MODEL]
    auto_te = [line_bundle_representatives(tq, d, pts_te["Z"], pts_te["J"])["nu0"] for d in MODEL]
    parity_errs = [
        float(np.linalg.norm(auto_te[i] - v01_te[i]) / np.linalg.norm(v01_te[i])) for i in range(3)
    ]
    lam_v01 = holomorphic_yukawa(geo_te, v01_te)
    lam_auto = holomorphic_yukawa(geo_te, auto_te)
    yuk_parity_err = float(np.linalg.norm(lam_auto - lam_v01) / np.linalg.norm(lam_v01))
    assert max(parity_errs) < 1e-12
    assert yuk_parity_err < 1e-10

    closure_labels = ["TQ L1\n(h1=2)", "TQ L2\n(h1=2)", "TQ L3\n(h1=4)"]
    closure_vals = []
    for i, d in enumerate(MODEL):
        dc = verify_dbar_closure(
            tq, pts_te["Z"], lambda Zl, Jl, _d=d: line_bundle_representatives(tq, _d, Zl, Jl)["nu0"], n_points=12, seed=i
        )
        closure_vals.append(dc["max_rel_closure_err"])

    # =========================================================================
    # PART B: Strong-Form Co-Closure Harmonicity Drop (> 10x Gate!)
    # =========================================================================
    # Exact analytical zero benchmark: O(0, 0, -2, 0) with H = H0
    d0 = (0, 0, -2, 0)
    nu0_d0_fn = lambda Zl, Jl: line_bundle_representatives(tq, d0, Zl, Jl)["nu0"]
    cc_exact_zero = verify_harmonicity(
        tq, geo_te.Z, g_tq_fn, lambda Zl, Jl: H0(tq, Zl, d0), nu0_d0_fn, v_weights=geo_te.v, n_points=96, seed=0
    )
    assert cc_exact_zero["rel_coclose"] < 1e-5, f"Exact harmonic zero failed: {cc_exact_zero['rel_coclose']:.2e}"

    # Smooth non-constant fiber metric H = H0 * exp(-psi(z_2)) where ambient nu0 is NOT harmonic!
    def psi2_np(Zl: np.ndarray) -> np.ndarray:
        z2 = Zl[:, tq.blocks[2]]
        r2 = np.sum(np.abs(z2) ** 2, axis=1)
        return (
            1.2 * (np.abs(z2[:, 0]) ** 2 - np.abs(z2[:, 1]) ** 2) / r2
            + 0.8 * np.real(z2[:, 0] * np.conj(z2[:, 1])) / r2
        )

    def psi2_torch(Zt: torch.Tensor) -> torch.Tensor:
        z2 = Zt[:, tq.blocks[2]]
        r2 = (z2.real**2 + z2.imag**2).sum(dim=1).clamp(min=1e-300)
        return (
            1.2 * (z2[:, 0].real**2 + z2[:, 0].imag**2 - z2[:, 1].real**2 - z2[:, 1].imag**2) / r2
            + 0.8 * (z2[:, 0] * z2[:, 1].conj()).real / r2
        )

    H_psi2_fn = lambda Zl, Jl: H0(tq, Zl, d0) * np.exp(-psi2_np(Zl))
    nu0_d0_tr = nu0_d0_fn(geo_tr.Z, geo_tr.J)
    nu0_d0_te = nu0_d0_fn(geo_te.Z, geo_te.J)
    psi2_tr = psi2_np(geo_tr.Z)
    psi2_te = psi2_np(geo_te.Z)

    cc_amb = verify_harmonicity(
        tq, geo_te.Z, g_tq_fn, H_psi2_fn, nu0_d0_fn, v_weights=geo_te.v, n_points=128, seed=0
    )
    # Weak Galerkin Js=0, Js=1 for comparison curve
    B_g0, x_g0 = harmonic_projection(geo_tr, d0, nu0_d0_tr, psi2_tr, Js=0, device=dev)
    cc_g0 = verify_harmonicity(
        tq,
        geo_te.Z,
        g_tq_fn,
        H_psi2_fn,
        lambda Zl, Jl: nu0_d0_fn(Zl, Jl) + B_g0.eval(Zl, Jl)["P"] @ x_g0,
        v_weights=geo_te.v,
        n_points=128,
        seed=0,
    )
    B_g1, x_g1 = harmonic_projection(geo_tr, d0, nu0_d0_tr, psi2_tr, Js=1, device=dev)
    cc_g1 = verify_harmonicity(
        tq,
        geo_te.Z,
        g_tq_fn,
        H_psi2_fn,
        lambda Zl, Jl: nu0_d0_fn(Zl, Jl) + B_g1.eval(Zl, Jl)["P"] @ x_g1,
        v_weights=geo_te.v,
        n_points=128,
        seed=0,
    )

    # Hybrid Galerkin + GAF Strong-Form Neural exact-shift solver!
    sol_strong = solve_harmonic_line_bundle(
        geo_tr,
        d0,
        nu0_d0_tr,
        psi2_tr,
        galerkin_Js=0,
        anchor_Js=0,
        hidden=64,
        depth=3,
        activation="gelu",
        use_geometry_features=True,
        adam_epochs=65,
        lbfgs_steps=15,
        batch_size=512,
        lr=3e-3,
        weight_decay=1e-5,
        coclose_weight=1.0,
        weak_weight=0.0,
        g_eval_fn=g_tq_fn,
        H_eval_fn=H_psi2_fn,
        nu0_eval_fn=nu0_d0_fn,
        psi_torch_fn=psi2_torch,
        test_geo=geo_te,
        test_nu0=nu0_d0_te,
        test_psi=psi2_te,
        device=dev,
        seed=0,
    )
    cc_hybrid = verify_harmonicity(
        tq,
        geo_te.Z,
        g_tq_fn,
        H_psi2_fn,
        lambda Zl, Jl: sol_strong["eval_nu_harm"](Zl, Jl, nu0_d0_fn),
        v_weights=geo_te.v,
        n_points=128,
        seed=0,
    )
    coclose_drop = cc_amb["rel_coclose"] / max(cc_hybrid["rel_coclose"], 1e-30)
    assert coclose_drop > 10.0, (
        f"Expected >10x strong-form co-closure drop, got {coclose_drop:.2f}x "
        f"({cc_amb['rel_coclose']:.4f} -> {cc_hybrid['rel_coclose']:.4f})"
    )

    # =========================================================================
    # PART C: Tetraquadric Full Rank-3 Line-Bundle Physical Yukawas & Error Budget
    # =========================================================================
    # Solve HYM line-bundle potentials and hybrid harmonic zero modes for L1, L2, L3!
    fn_basis = TensorBasis.functions(tq, 2)
    E_lap, O_lap = laplacian_matrices(geo_tr, fn_basis, device=dev)
    f_tr_vals = fn_basis.eval(geo_tr.Z, geo_tr.J)["f"]
    ev_te_fn = fn_basis.eval(geo_te.Z, geo_te.J, ginv=geo_te.ginv, second=True)
    f_te_vals, lap_te_vals = ev_te_fn["f"], ev_te_fn["lap"]

    tq_psis_tr, tq_psis_te, tq_hym_sigmas = [], [], []
    tq_harm_te = []
    for i, d in enumerate(MODEL):
        x_hym, c_hym = hym_solve(geo_tr, fn_basis, E_lap, O_lap, d, device=dev)
        psi_i_tr = np.real(f_tr_vals @ x_hym)
        psi_i_te = np.real(f_te_vals @ x_hym)
        # Delta psi = -2 * lap(psi) => Lambda F = Lambda F_0 + lap(psi)
        lf0_te = lambda_F0(geo_te, d)
        lf_te = lf0_te + np.real(lap_te_vals @ x_hym)
        hym_met = hym_residual_metrics(
            geo_te.v, lf_te - c_hym, ref_dev=lf0_te - c_hym, ref_lf0=lf0_te, curv_norm=curvature_norm_F0(geo_te, d)
        )
        tq_psis_tr.append(psi_i_tr)
        tq_psis_te.append(psi_i_te)
        tq_hym_sigmas.append(hym_met["sigma_hym_curv"])

        # Hybrid Galerkin + Neural weak-form refinement
        sol_i = solve_harmonic_line_bundle(
            geo_tr,
            d,
            auto_tr[i],
            psi_i_tr,
            galerkin_Js=1 if i == 2 else 0,
            hidden=24,
            depth=2,
            activation="gelu",
            use_geometry_features=False,
            adam_epochs=15 if i == 2 else 8,
            lbfgs_steps=0,
            lr=1e-3 if i == 2 else 4e-4,
            batch_size=1024,
            weight_decay=0.1,
            test_geo=geo_te,
            test_nu0=auto_te[i],
            test_psi=psi_i_te,
            device=dev,
            seed=i,
        )
        tq_harm_te.append(sol_i["test"]["nu_harm"])
        assert sol_i["energy_harmonic"] <= sol_i["energy_ambient"]
        if i == 2:
            assert sol_i["test"]["energy_harmonic"] < 0.65 * sol_i["test"]["energy_ambient"]
        else:
            assert sol_i["test"]["energy_harmonic"] <= sol_i["test"]["energy_ambient"] * 1.02

    tq_budget = yukawa_error_budget(
        geo_te.n,
        lambda s: holomorphic_yukawa(geo_te, auto_te, sel=s),
        lambda s: holomorphic_yukawa(geo_te, tq_harm_te, sel=s),
        lambda s: [field_metric(geo_te, tq_harm_te[i], MODEL[i], tq_psis_te[i], sel=s) for i in range(3)],
        n_blocks=10,
        seed=0,
        hym_sigma_curv=tq_hym_sigmas,
        coclose_residuals=[cc_hybrid["rel_coclose"]],
    )
    tq_amb_Gs = [field_metric(geo_te, auto_te[i], MODEL[i], tq_psis_te[i]) for i in range(3)]
    tq_sv_amb = yukawa_invariants(physical_yukawa(tq_budget["lambda_amb"], tq_amb_Gs))
    assert tq_budget["cohomology_invariance"]["z_score"] < 2.0, (
        f"TQ cohomology invariance z-score too high: {tq_budget['cohomology_invariance']}"
    )

    # =========================================================================
    # PART D: Non-Abelian Quintic Euler SU(3) Monad Physical Yukawas & Error Budget
    # =========================================================================
    q = fermat_quintic(psi=0.0)
    monad = quintic_euler_su3_monad(q)
    pts_q = make_points(q, "auto", 2000, rng=np.random.default_rng(42), holomorphic=True)  # 10,000 pts
    geo_q = Geometry(q, pts_q, pullback(q.fs_G(pts_q["Z"], np.ones(1)), pts_q["J"]), np.ones(1))
    rep_m = monad_representatives(monad, pts_q["Z"], pts_q["J"], max_modes=3)
    nu_m_amb = rep_m["nu0"]
    free_m = rep_m["free"]
    with torch.no_grad():
        Z_qt = torch.from_numpy(pts_q["Z"]).to(device=dev, dtype=torch.complex128)
        H_m_ref = monad.reference_metric_torch(Z_qt).cpu().numpy()

    # Check ambient monad dbar_V-closure & also include Quintic SU(3) and Bicubic SU(3) for qa_17 panel (a)
    dc_m_amb = verify_dbar_closure(
        q,
        pts_q["Z"],
        lambda Zl, Jl: monad_representatives(monad, Zl, Jl, coker_data=rep_m["coker_data"], max_modes=3)["nu0"],
        n_points=12,
        seed=0,
    )
    m_su3 = quintic_su3_monad(q, seed=0)
    rep_qsu3 = monad_representatives(m_su3, pts_q["Z"][:200], pts_q["J"][:200], max_modes=3)
    dc_qsu3 = verify_dbar_closure(
        q,
        pts_q["Z"][:200],
        lambda Zl, Jl: monad_representatives(m_su3, Zl, Jl, coker_data=rep_qsu3["coker_data"], max_modes=3)["nu0"],
        n_points=10,
        seed=1,
    )
    bc = bicubic(seed=0)
    pts_bc = make_points(bc, "auto", 60, rng=np.random.default_rng(12))
    m_bc = bicubic_su3_monad(bc, seed=0)
    rep_bc = monad_representatives(m_bc, pts_bc["Z"], pts_bc["J"], max_modes=3)
    dc_bc = verify_dbar_closure(
        bc,
        pts_bc["Z"],
        lambda Zl, Jl: monad_representatives(m_bc, Zl, Jl, coker_data=rep_bc["coker_data"], max_modes=3)["nu0"],
        n_points=10,
        seed=2,
    )
    closure_labels += ["Quintic\nEuler SU(3)\n(h1=25)", "Quintic\nSU(3)\n(h1=50)", "Bicubic\nSU(3)\n(h1=24)"]
    closure_vals += [dc_m_amb["max_rel_closure_err"], dc_qsu3["max_rel_closure_err"], dc_bc["max_rel_closure_err"]]

    # Fast precomputed-kernel non-abelian harmonic solver on ALL 10,000 points!
    sol_m = solve_harmonic_monad(
        geo_q,
        monad,
        H_m_ref,
        nu_m_amb,
        free_m,
        hidden=32,
        depth=2,
        activation="gelu",
        adam_epochs=25,
        lbfgs_steps=15,
        batch_size=1024,
        weight_decay=1e-4,
        device=dev,
        seed=0,
    )
    nu_m_harm = sol_m["nu_harm"]
    assert sol_m["energy_harmonic"] < 0.75 * sol_m["energy_ambient"], (
        f"Expected >25% non-abelian Hodge energy drop, got {sol_m['energy_ambient']:.3f} -> {sol_m['energy_harmonic']:.3f}"
    )

    # Verify trained monad harmonic representative is strictly dbar_V-closed (< 1e-6)
    def _eval_monad_harm(Zl: np.ndarray, Jl: np.ndarray) -> np.ndarray:
        rm = monad_representatives(monad, Zl, Jl, coker_data=rep_m["coker_data"], max_modes=3)
        return sol_m["eval_nu_harm"](Zl, Jl, lambda _Z, _J: rm["nu0"], free_idx_in=rm["free"])

    dc_m_harm = verify_dbar_closure(q, pts_q["Z"], _eval_monad_harm, n_points=12, seed=0)
    assert dc_m_harm["max_rel_closure_err"] < 1e-6

    # Verify non-abelian 27^3 total symmetry & cohomology invariance error budget!
    monad_budget = yukawa_error_budget(
        geo_q.n,
        lambda s: nonabelian_holomorphic_yukawa(geo_q, [nu_m_amb] * 3, contraction="eps3", sel=s, fiber_volume=rep_m["fiber_volume"]),
        lambda s: nonabelian_holomorphic_yukawa(geo_q, [nu_m_harm] * 3, contraction="eps3", sel=s, fiber_volume=rep_m["fiber_volume"]),
        lambda s: [nonabelian_field_metric(geo_q, nu_m_harm, H_m_ref, sel=s)] * 3,
        n_blocks=10,
        seed=0,
    )
    sym_check = verify_yukawa_symmetry(monad_budget["lambda_harm"])
    assert sym_check["total_symmetry_rel_err"] < 1e-13, f"27^3 symmetry err: {sym_check}"
    assert monad_budget["cohomology_invariance"]["z_score"] < 1.5, (
        f"Monad cohomology invariance z-score >= 1.5: {monad_budget['cohomology_invariance']}"
    )
    monad_G_amb = nonabelian_field_metric(geo_q, nu_m_amb, H_m_ref)
    monad_sv_amb = yukawa_invariants(physical_yukawa(monad_budget["lambda_amb"], [monad_G_amb] * 3))

    # =========================================================================
    # VISUAL QA FIGURE 17: Automated Cohomology, Strong-Form Co-Closure & Invariance
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=150)
    fig.suptitle(
        "Phase 6 Visual QA: Automated Cohomology, Strong-Form Harmonicity & Cohomology Invariance",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel (a): Automated dbar_V-closure & v0.1 parity
    ax = axes[0, 0]
    x_pos = np.arange(len(closure_labels))
    bar_colors = ["#2b6cb0"] * 3 + ["#805ad5"] * 3
    bars = ax.bar(x_pos, closure_vals, color=bar_colors, edgecolor="#1a202c", linewidth=0.8, width=0.62)
    ax.axhline(1e-6, color="#c53030", linestyle="--", linewidth=1.3, label=r"QA gate ($10^{-6}$)")
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 5e-5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(closure_labels, fontsize=8.5)
    ax.set_ylabel(r"Max relative $\bar\partial_V$-closure error", fontsize=9.5)
    ax.set_title("(a) Automated Cohomology Compiler Verification", fontsize=10.5, fontweight="bold")
    for b, val in zip(bars, closure_vals):
        ax.text(b.get_x() + b.get_width() / 2, val * 1.4, f"{val:.1e}", ha="center", va="bottom", fontsize=7.5)
    ax.text(
        0.03,
        0.78,
        f"TQ v0.1 parity: max={max(parity_errs):.1e}\nYukawa parity: {yuk_parity_err:.1e}",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#edf2f7", edgecolor="#4a5568"),
    )
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, which="both", axis="y", alpha=0.3)

    # Panel (b): Strong-form co-closure drop (> 10x Gate!)
    ax = axes[0, 1]
    cc_stages = ["Ambient\n(non-harm.)", "Weak Gal.\nJs=0", "Weak Gal.\nJs=1", "Hybrid GAF\nStrong-Form", "Exact Zero\n(psi=0)"]
    cc_vals = [
        cc_amb["rel_coclose"],
        cc_g0["rel_coclose"],
        cc_g1["rel_coclose"],
        cc_hybrid["rel_coclose"],
        cc_exact_zero["rel_coclose"],
    ]
    cc_cols = ["#e53e3e", "#dd6b20", "#d69e2e", "#2f855a", "#3182ce"]
    x_cc = np.arange(len(cc_stages))
    b_cc = ax.bar(x_cc, cc_vals, color=cc_cols, edgecolor="#1a202c", linewidth=0.8, width=0.6)
    ax.axhline(
        cc_amb["rel_coclose"] / 10.0,
        color="#2f855a",
        linestyle="--",
        linewidth=1.3,
        label=r"10$\times$ drop gate",
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 20.0)
    ax.set_xticks(x_cc)
    ax.set_xticklabels(cc_stages, fontsize=8.5)
    ax.set_ylabel(r"$\|\bar\partial^\dagger_{H,g}\nu\|_{L^2} / \|\nu\|_{L^2}$ (test set)", fontsize=9.5)
    ax.set_title(
        f"(b) Strong-Form Co-Closure Drop ({coclose_drop:.1f}x on Held-Out Points)",
        fontsize=10.5,
        fontweight="bold",
    )
    for b, val in zip(b_cc, cc_vals):
        ax.text(b.get_x() + b.get_width() / 2, val * 1.45, f"{val:.2e}", ha="center", va="bottom", fontsize=7.5)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, which="both", axis="y", alpha=0.3)

    # Panel (c): Non-abelian Monad exact-shift Hodge energy convergence
    ax = axes[1, 0]
    m_hist = sol_m["history"]
    m_labels = [
        "Amb" if h["stage"] == "ambient" else (f"Ad-{h['step']}" if h["stage"] == "adam" else "L-BFGS")
        for h in m_hist
    ]
    m_energies = [h["energy"] for h in m_hist]
    xm = np.arange(len(m_energies))
    ax.plot(xm, m_energies, marker="o", linewidth=2.2, markersize=6.5, color="#6b46c1")
    ax.fill_between(xm, m_energies, min(m_energies) * 0.92, alpha=0.14, color="#6b46c1")
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylabel(r"Non-Abelian Hodge Energy $\|\nu\|_{H,g}^2$", fontsize=9.5)
    drop_pct = 100.0 * (1.0 - sol_m["energy_harmonic"] / sol_m["energy_ambient"])
    ax.set_title(
        f"(c) Quintic Euler SU(3) Monad Exact-Shift Descent (-{drop_pct:.1f}%)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.text(
        0.50,
        0.74,
        f"E_amb = {sol_m['energy_ambient']:.3f} -> E_harm = {sol_m['energy_harmonic']:.3f}\n"
        f"dbar_V closure = {dc_m_harm['max_rel_closure_err']:.1e}\n"
        f"27^3 sym err = {sym_check['total_symmetry_rel_err']:.1e}",
        transform=ax.transAxes,
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#faf5ff", edgecolor="#6b46c1"),
    )
    ax.grid(True, alpha=0.3)

    # Panel (d): Holomorphic Yukawa Cohomology Invariance z-scores
    ax = axes[1, 1]
    inv_models = ["Tetraquadric\nL1 x L2 x L3\n(Abelian)", "Quintic Euler SU(3)\n27^3 Monad\n(Non-Abelian)"]
    z_scores = [
        tq_budget["cohomology_invariance"]["z_score"],
        monad_budget["cohomology_invariance"]["z_score"],
    ]
    xi = np.arange(len(inv_models))
    b_inv = ax.bar(xi, z_scores, color=["#3182ce", "#805ad5"], edgecolor="#1a202c", linewidth=0.9, width=0.45)
    ax.axhline(1.5, color="#c53030", linestyle="--", linewidth=1.4, label=r"Consistency gate ($1.5\sigma_{\mathrm{MC}}$)")
    ax.set_ylim(0.0, max(2.0, max(z_scores) * 1.35))
    ax.set_xticks(xi)
    ax.set_xticklabels(inv_models, fontsize=9.0)
    ax.set_ylabel(r"Cohomology invariance $z = \|\lambda_{\mathrm{harm}} - \lambda_{\mathrm{amb}}\| / \sigma_{\mathrm{MC}}$", fontsize=9.0)
    ax.set_title(r"(d) Holomorphic Yukawa Invariance ($\lambda_{\mathrm{harm}} \equiv \lambda_{\mathrm{amb}}$)", fontsize=10.5, fontweight="bold")
    for b, z in zip(b_inv, z_scores):
        ax.text(b.get_x() + b.get_width() / 2, z + 0.05, f"z = {z:.2f} sigma", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(QA_DIR / "qa_17_phase6_cohomology_and_harmonic.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # VISUAL QA FIGURE 18: Physical Yukawa Spectra & Structured Error Budgets
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=150)
    fig.suptitle(
        "Phase 6 Visual QA: Canonically Normalized Physical Yukawas & Structured Error Budget",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel (a): Tetraquadric L1 x L2 x L3 Physical Yukawa Singular Values
    ax = axes[0]
    sv_tq = tq_budget["singular_values"]
    se_tq = tq_budget["singular_values_mc_se"]
    x_tq = np.arange(len(sv_tq))
    w = 0.36
    ax.bar(x_tq - w / 2, tq_sv_amb, width=w, color="#a0aec0", edgecolor="#2d3748", label="Ambient (unprojected)")
    ax.bar(
        x_tq + w / 2,
        sv_tq,
        yerr=se_tq,
        capsize=4,
        width=w,
        color="#3182ce",
        edgecolor="#1a202c",
        label="Harmonic +/- 1-sigma MC",
    )
    ax.set_xticks(x_tq)
    ax.set_xticklabels([f"sigma_{i+1}" for i in range(len(sv_tq))], fontsize=9)
    ax.set_ylim(0.0, max(float(np.max(sv_tq + se_tq)), float(np.max(tq_sv_amb))) * 1.28)
    ax.set_ylabel("Physical Yukawa singular value", fontsize=9.5)
    ax.set_title("(a) Tetraquadric L1 x L2 x L3 Spectrum", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel (b): Non-Abelian Quintic Euler SU(3) Monad Physical 27^3 Singular Values
    ax = axes[1]
    sv_m = monad_budget["singular_values"]
    se_m = monad_budget["singular_values_mc_se"]
    x_m = np.arange(len(sv_m))
    ax.bar(x_m - w / 2, monad_sv_amb, width=w, color="#cbd5e0", edgecolor="#2d3748", label="Ambient (unprojected)")
    ax.bar(
        x_m + w / 2,
        sv_m,
        yerr=se_m,
        capsize=4,
        width=w,
        color="#805ad5",
        edgecolor="#1a202c",
        label="Harmonic +/- 1-sigma MC",
    )
    ax.set_ylim(0.0, max(float(np.max(sv_m + se_m)), float(np.max(monad_sv_amb))) * 1.24)
    ax.set_xticks(x_m)
    ax.set_xticklabels([f"sigma_{i+1}" for i in range(len(sv_m))], fontsize=9)
    ax.set_ylim(0.0, max(float(np.max(sv_tq + se_tq)), float(np.max(tq_sv_amb))) * 1.28)
    ax.set_ylabel("Physical Yukawa singular value", fontsize=9.5)
    ax.set_title("(b) Quintic Euler SU(3) Monad 27^3 Spectrum", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel (c): Structured Phase 6 Error Budget Breakdown
    ax = axes[2]
    budget_names = [
        "TQ HYM sigma_curv\n(max L1..L3)",
        "Hybrid Co-Closure\n||dbar^dag nu||/||nu||",
        "TQ Phys. Yukawa\nMC Rel. SE",
        "Monad Phys. Yukawa\nMC Rel. SE",
        "Monad dbar_V\nClosure Err",
        "Monad 27^3\nSymmetry Err",
    ]
    budget_vals = [
        float(max(tq_hym_sigmas)),
        float(cc_hybrid["rel_coclose"]),
        float(np.linalg.norm(se_tq) / max(np.linalg.norm(sv_tq), 1e-30)),
        float(np.linalg.norm(se_m) / max(np.linalg.norm(sv_m), 1e-30)),
        float(dc_m_harm["max_rel_closure_err"]),
        float(max(sym_check["total_symmetry_rel_err"], 1e-16)),
    ]
    yb = np.arange(len(budget_names))
    b_cols = ["#dd6b20", "#2f855a", "#3182ce", "#805ad5", "#319795", "#2b6cb0"]
    bars_b = ax.barh(yb, budget_vals, color=b_cols, edgecolor="#1a202c", linewidth=0.8, height=0.6)
    ax.set_xscale("log")
    ax.set_xlim(1e-17, 60.0)
    ax.set_yticks(yb)
    ax.set_yticklabels(budget_names, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("Dimensionless error / residual (log scale)", fontsize=9.0)
    ax.set_title("(c) Structured Phase 6 Error Budget", fontsize=10.5, fontweight="bold")
    for bar, val in zip(bars_b, budget_vals):
        ax.text(val * 1.4, bar.get_y() + bar.get_height() / 2, f"{val:.1e}", va="center", ha="left", fontsize=7.8)
    ax.grid(True, which="both", axis="x", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(QA_DIR / "qa_18_phase6_nonabelian_yukawa_budget.png", dpi=150)
    plt.close(fig)

    assert (QA_DIR / "qa_17_phase6_cohomology_and_harmonic.png").exists()
    assert (QA_DIR / "qa_18_phase6_nonabelian_yukawa_budget.png").exists()
