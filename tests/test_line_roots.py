"""Accuracy of the shared Aberth line-root solver used by every Crofton sampler."""
from __future__ import annotations

import numpy as np
import pytest

from calabio.geometry import SAMPLERS, bicubic, quintic, schoen, tetraquadric, tian_yau
from calabio.geometry.line_roots import line_point, line_roots
from calabio.geometry.monomials import eval_monomials, multidegree_monomials


def _dense_homogeneous(deg: int, n_vars: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    E = np.asarray(multidegree_monomials([n_vars - 1], [deg]), dtype=int)
    c = (rng.normal(size=len(E)) + 1j * rng.normal(size=len(E))) / np.sqrt(2.0)
    return E, c


@pytest.mark.parametrize("deg", [5, 12, 24])
def test_line_roots_are_exact_and_distinct(deg: int) -> None:
    rng = np.random.default_rng(deg)
    E, c = _dense_homogeneous(deg, 3, rng)
    n = 50
    Z0 = np.zeros((n, 3), dtype=complex)
    blk = np.arange(3)
    v0 = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
    v1 = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
    s = line_roots(E, c, Z0, blk, v0, v1, deg)
    assert s.shape == (n, deg)
    for r in range(deg):
        Z = line_point(Z0, blk, v0, v1, s[:, r])
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        S, D = eval_monomials(Z, E, deriv=True)
        dist = np.abs(S @ c) / np.linalg.norm(np.einsum("nmk,m->nk", D, c), axis=1)
        assert float(dist.max()) < 1e-11
    # Roots of one line stay distinct (Aberth repulsion), compared on the Riemann sphere
    w = s / np.sqrt(1.0 + np.abs(s) ** 2)
    gap = np.abs(w[:, :, None] - w[:, None, :]) + np.eye(deg)[None] * 9.0
    assert float(gap.min()) > 1e-9


@pytest.mark.parametrize(
    "factory,kind",
    [(quintic, "auto"), (bicubic, "auto"), (tetraquadric, "tetraquadric"), (schoen, "schoen"), (tian_yau, "tian_yau")],
)
def test_cicy_sampler_roots_lie_on_x_before_polish(factory, kind: str) -> None:
    cy = factory()
    Z, _ = SAMPLERS[kind](cy, 100, np.random.default_rng(0))
    for blk in cy.blocks:
        Z[:, blk] /= np.linalg.norm(Z[:, blk], axis=1, keepdims=True)
    P, dP = cy.eval(Z)
    dist = np.abs(P) / np.linalg.norm(dP, axis=2)
    assert float(dist.max()) < 1e-13
