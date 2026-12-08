"""QA Exercise 0: Algebraic & differential CICY geometry invariants."""
from __future__ import annotations

import numpy as np
import pytest

from calabio.geometry import (
    eval_monomials,
    make_points,
    mixed_discriminant,
    multidegree_monomials,
    pullback,
)


def test_monomial_derivatives_match_finite_differences():
    E = multidegree_monomials([1, 2], [2, 1])
    assert E.shape == (3 * 3, 5)
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(12, 5)) + 1j * rng.normal(size=(12, 5))
    S, D = eval_monomials(Z, E, deriv=True)
    eps = 1e-7
    for m in range(5):
        Zp = Z.copy()
        Zp[:, m] += eps
        Zm = Z.copy()
        Zm[:, m] -= eps
        fd = (eval_monomials(Zp, E) - eval_monomials(Zm, E)) / (2 * eps)
        assert np.allclose(D[:, :, m], fd, atol=1e-9, rtol=1e-8)


def test_mixed_discriminant_identities():
    rng = np.random.default_rng(1)
    M = rng.normal(size=(10, 3, 3)) + 1j * rng.normal(size=(10, 3, 3))
    A = M @ M.conj().transpose(0, 2, 1)
    assert np.allclose(mixed_discriminant(A, A, A), np.real(np.linalg.det(A)), rtol=1e-12)


@pytest.mark.parametrize("kind", ["tetraquadric", "tian_yau", "schoen"])
def test_samplers_lie_on_manifold_and_match_topological_volume(
    kind, tq_cy, ty_cy, schoen_cy
):
    cy = {"tetraquadric": tq_cy, "tian_yau": ty_cy, "schoen": schoen_cy}[kind]
    rng = np.random.default_rng(123)
    n_samples = 2000 if kind == "tetraquadric" else 400
    pts = make_points(cy, kind, n_samples, rng, holomorphic=True)

    # Defining polynomials vanish to near machine precision
    assert pts["resid"] < 1e-12
    assert pts["ess"] > 0.25

    # Monte Carlo volume of FS metric in class t = (1, ..., 1) matches topological kappa(t)
    t = np.ones(cy.F)
    g_fs = pullback(cy.fs_G(pts["Z"], t), pts["J"])
    vol_mc = float(np.mean(np.real(np.linalg.det(g_fs)) / pts["Drho"]))
    vol_exact = cy.kappa(t)
    assert vol_mc == pytest.approx(vol_exact, rel=0.05)


@pytest.mark.parametrize("kind", ["tetraquadric", "tian_yau", "schoen"])
def test_poincare_residue_patch_and_elimination_invariance(
    kind, tq_cy, ty_cy, schoen_cy
):
    """|Omega|^2 / det(g_FS) and Omega_123 must be independent of affine patch & eliminated coords."""
    cy = {"tetraquadric": tq_cy, "tian_yau": ty_cy, "schoen": schoen_cy}[kind]
    rng = np.random.default_rng(99)
    pts = make_points(cy, kind, 40, rng)
    Z = pts["Z"][:40]
    t = np.ones(cy.F)

    Z0, J0, dpb0, om0 = cy.residue_data(Z, rank=0, patch_rank=0, holomorphic=True)
    Z1, J1, dpb1, om1 = cy.residue_data(Z, rank=1, patch_rank=0, holomorphic=True)
    Z2, J2, dpb2, om2 = cy.residue_data(Z, rank=0, patch_rank=1, holomorphic=True)

    eta0 = np.real(np.linalg.det(pullback(cy.fs_G(Z0, t), J0))) * dpb0
    eta1 = np.real(np.linalg.det(pullback(cy.fs_G(Z1, t), J1))) * dpb1
    eta2 = np.real(np.linalg.det(pullback(cy.fs_G(Z2, t), J2))) * dpb2

    # |Omega|^2 / det(g) is coordinate-invariant (CY condition!)
    assert np.allclose(eta0, eta1, rtol=1e-10)
    assert np.allclose(eta0, eta2, rtol=1e-9)
    # |Omega_123|^2 = 1 / dpb2
    assert np.allclose(np.abs(om0) ** 2 * dpb0, 1.0, rtol=1e-12)
    assert np.allclose(np.abs(om1) ** 2 * dpb1, 1.0, rtol=1e-12)
    assert np.allclose(np.abs(om2) ** 2 * dpb2, 1.0, rtol=1e-12)


def test_tetraquadric_kappa_matches_reference(tq_cy, reference_results):
    assert tq_cy.kappa([1, 1, 1, 1]) == pytest.approx(48.0, rel=1e-12)
    for entry in reference_results["metric_summary"]:
        assert tq_cy.kappa(entry["t"]) == pytest.approx(
            entry["volume_exact"], rel=1e-12
        )
