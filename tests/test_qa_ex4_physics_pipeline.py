"""QA Exercise 4: KK spectrum, HYM bundle metrics, harmonic zero modes, and Yukawa couplings."""
from __future__ import annotations

import numpy as np
import pytest

from calabio.bases import ProductBasis, TensorBasis
from calabio.bundles import (
    dbar_primitive_P1,
    eval_primitive,
    kappa_coeffs,
    physical_yukawa,
    yukawa_invariants,
)
from calabio.geometry import make_points, pullback
from calabio.metrics import slope_zero_t
from calabio.operators import Geometry, laplacian_matrices, spectrum
from calabio.pipelines import run_physics_point


def test_p1_dbar_primitive_satisfies_exact_pde():
    """Verify dbar mu = x^e xbar^beta kappa_0 / |x|^{2(k+2)} on P^1 by finite differences."""
    rng = np.random.default_rng(5)
    w = rng.normal(size=20) + 1j * rng.normal(size=20)
    Z = np.stack([np.ones_like(w), w], axis=1)
    blk = slice(0, 2)
    eps = 1e-6

    for e in [(2, 0), (1, 1), (0, 2)]:
        for beta in [(1, 0), (0, 1)]:
            prim = dbar_primitive_P1(e, beta, k=1, m=2)
            # Wirtinger derivative d/dwbar = 0.5 * (d/dx + i d/dy)
            Z_px = Z.copy(); Z_px[:, 1] += eps
            Z_mx = Z.copy(); Z_mx[:, 1] -= eps
            Z_py = Z.copy(); Z_py[:, 1] += 1j * eps
            Z_my = Z.copy(); Z_my[:, 1] -= 1j * eps
            dx = (eval_primitive(Z_px, blk, prim) - eval_primitive(Z_mx, blk, prim)) / (2 * eps)
            dy = (eval_primitive(Z_py, blk, prim) - eval_primitive(Z_my, blk, prim)) / (2 * eps)
            dbar_mu = 0.5 * (dx + 1j * dy)

            # In patch x0 = 1, kappa_coeffs[:, 1] is the coefficient of dwbar
            k_coeff = kappa_coeffs(Z, blk, k=1, beta=beta)[:, 1]
            rhs = (Z[:, 0] ** e[0] * Z[:, 1] ** e[1]) * k_coeff
            assert np.allclose(dbar_mu, rhs, atol=1e-7, rtol=1e-7)


def test_yukawa_invariants_are_unitary_invariant():
    rng = np.random.default_rng(11)
    lam = rng.normal(size=(2, 2, 4)) + 1j * rng.normal(size=(2, 2, 4))
    Gs = []
    for h in (2, 2, 4):
        A = rng.normal(size=(h, h)) + 1j * rng.normal(size=(h, h))
        Gs.append(A @ A.conj().T + np.eye(h))
    Y = physical_yukawa(lam, Gs)
    sv = yukawa_invariants(Y)

    # Apply random unitary basis changes U_a to each generation space
    Us = []
    for h in (2, 2, 4):
        Q, _ = np.linalg.qr(rng.normal(size=(h, h)) + 1j * rng.normal(size=(h, h)))
        Us.append(Q)
    lam_rot = np.einsum("ijk,iI,jJ,kK->IJK", lam, *Us)
    Gs_rot = [U.T @ G @ U.conj() for U, G in zip(Us, Gs)]
    sv_rot = yukawa_invariants(physical_yukawa(lam_rot, Gs_rot))
    assert np.allclose(sv, sv_rot, rtol=1e-12, atol=1e-12)


def test_product_and_tensor_basis_agree_on_tetraquadric(tq_cy, tq_qa_points):
    t = slope_zero_t(1.0)
    g_fs = pullback(tq_cy.fs_G(tq_qa_points["Z"], np.array(t)), tq_qa_points["J"])
    geo = Geometry(tq_cy, tq_qa_points, g_fs, t)

    E_p, O_p = laplacian_matrices(geo, ProductBasis.functions(tq_cy, 1))
    lam_p, _, T_p = spectrum(E_p, O_p)

    E_t, O_t = laplacian_matrices(geo, TensorBasis.functions(tq_cy, 1))
    lam_t, _, T_t = spectrum(E_t, O_t)

    assert T_p.shape[1] == T_t.shape[1] == 13
    assert np.allclose(lam_p, lam_t, rtol=1e-9, atol=1e-9)


@pytest.mark.slow
def test_full_physics_pipeline_fs_invariants(tq_cy, tq_qa_points, tmp_path):
    out_json = tmp_path / "physics_fs_qa.json"
    res = run_physics_point(
        pts=tq_qa_points,
        tau=1.0,
        metric="fs",
        cy=tq_cy,
        Jlap=[2],
        Js=[0, 1],
        Jhym=2,
        batches=4,
        output_path=out_json,
        verbose=False,
    )
    assert out_json.exists()

    # Spectrum: zero mode near 0, positive KK gap
    eigs = np.array(res["spectrum"]["2"]["eigenvalues"])
    assert abs(eigs[0]) < 1e-10
    assert 20.0 < eigs[1] < 32.0

    # HYM: c1(V) = 0 => sum of psi_a vanishes to machine precision; residuals decrease
    assert res["psi_sum_max"] < 1e-13
    for h in res["hym"]:
        assert h["residual_L1_after"] < h["residual_L1_before"]
        assert h["residual_rms_after"] < h["residual_rms_before"]

    # Holomorphic Yukawa cohomology invariance checks
    lc = res["lambda_checks"]
    assert lc["alt_rep_vs_rep"] < 0.08
    assert lc["harmonic_vs_ambient"] < 0.12

    # Harmonic projection strictly lowers matter field metric eigenvalues (L^2 norm)
    g_amb = res["yukawas"]["HYM, ambient reps"]["G_eigs"][2]
    g_j0 = res["yukawas"]["HYM, harmonic reps (Js=0)"]["G_eigs"][2]
    g_j1 = res["yukawas"]["HYM, harmonic reps (Js=1)"]["G_eigs"][2]
    assert np.mean(g_j1) < np.mean(g_j0) < np.mean(g_amb)


@pytest.mark.slow
def test_regression_against_reference_fs_tau1(tq_cy, reference_results):
    """Compare FS tau=1.0 physics outputs against reference JSON baselines within MC tolerance."""
    ref_fs = reference_results["physics_fs_tau1.0"]
    ref_cy = reference_results["physics_cy_tau1.0"]

    rng = np.random.default_rng(7)
    integ = make_points(tq_cy, "tetraquadric", 10000, rng, holomorphic=True)  # 20000 points

    res = run_physics_point(
        pts=integ,
        tau=1.0,
        metric="fs",
        cy=tq_cy,
        Jlap=[2],
        Js=[0, 1],
        Jhym=2,
        batches=4,
        verbose=False,
    )

    # Exact basis dimension and KK spectrum agreement (both per-mode and cluster means)
    assert res["spectrum"]["2"]["dim"] == ref_fs["spectrum"]["2"]["dim"] == 87
    ref_eigs = np.array(ref_fs["spectrum"]["2"]["eigenvalues"][:15])
    got_eigs = np.array(res["spectrum"]["2"]["eigenvalues"][:15])
    assert np.allclose(got_eigs[1:], ref_eigs[1:], rtol=0.04)
    assert got_eigs[1:7].mean() == pytest.approx(ref_eigs[1:7].mean(), rel=0.015)
    assert got_eigs[7:15].mean() == pytest.approx(ref_eigs[7:15].mean(), rel=0.015)

    # Holomorphic Yukawa is metric-independent: compare against the high-stats 120k reference
    got_naive = res["yukawas"]["naive (H0, ambient reps)"]
    assert got_naive["lambda_abs_max"] == pytest.approx(
        ref_cy["yukawas"]["naive (H0, ambient reps)"]["lambda_abs_max"], rel=0.025
    )

    # Physical Yukawa singular values match reference across approximation stages
    for stage in (
        "naive (H0, ambient reps)",
        "HYM, ambient reps",
        "HYM, harmonic reps (Js=0)",
        "HYM, harmonic reps (Js=1)",
    ):
        assert np.allclose(
            res["yukawas"][stage]["Y_singular_values"],
            ref_fs["yukawas"][stage]["Y_singular_values"],
            rtol=0.03,
        )
