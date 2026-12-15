"""QA Exercise 2: Scalar Laplacian validation on CP^3 (exact eigenvalues 0, 8, 20)."""
from __future__ import annotations

import numpy as np
import pytest

from calabio.bases import ProductBasis, TensorBasis
from calabio.geometry import sample_cp3_points
from calabio.operators import Geometry, eval_function, laplacian_matrices, spectrum


@pytest.mark.slow
def test_cp3_laplacian_product_and_tensor_bases_match_exact_spectrum():
    cp3, pts, g = sample_cp3_points(n=30000, seed=0)
    geo = Geometry(cp3, pts, g, [1.0])

    prod = ProductBasis.functions(cp3, 2)
    tens = TensorBasis.functions(cp3, 2)
    assert prod.B == 100
    assert tens.B == 100

    E_p, O_p = laplacian_matrices(geo, prod)
    lam_p, V_p, T_p = spectrum(E_p, O_p)

    E_t, O_t = laplacian_matrices(geo, tens)
    lam_t, V_t, T_t = spectrum(E_t, O_t)

    assert T_p.shape[1] == 100
    assert T_t.shape[1] == 100

    # Both bases span the identical function space and must yield identical spectra
    assert np.allclose(lam_p, lam_t, rtol=1e-6, atol=1e-6)

    # Exact eigenvalues of Delta = -2 g^{a bbar} d dbar on CP^3 are 2 k (k + 3):
    #   k = 0 -> 0  (mult 1)
    #   k = 1 -> 8  (mult 15)
    #   k = 2 -> 20 (mult 84)
    lam_raw = lam_t * geo.scale
    for lo, hi, exact, mult, tol in [
        (-1, 1, 0.0, 1, 1e-8),
        (1, 14, 8.0, 15, 0.15),
        (14, 40, 20.0, 84, 0.3),
    ]:
        sel = lam_raw[(lam_raw > lo) & (lam_raw < hi)]
        assert len(sel) == mult
        assert abs(sel.mean() - exact) < tol

    # Strong-form check: Lambda d dbar f = -(lam / 2) f on eigenfunction k = 3
    k = 3
    for basis, V, lam in [(prod, V_p, lam_p), (tens, V_t, lam_t)]:
        f, lap = eval_function(geo, basis, V[:, k], with_laplacian=True)
        slope_val = float(np.sum(geo.v * lap * f) / np.sum(geo.v * f * f))
        assert slope_val == pytest.approx(-lam[k] / 2.0, rel=0.06)
