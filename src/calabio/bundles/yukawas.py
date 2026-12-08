"""Field-space Kahler metrics, holomorphic Yukawa couplings, and physical Yukawa invariants."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from calabio.operators.background import Geometry
from calabio.operators.hym import H0


def field_metric(
    geo: Geometry,
    nu: np.ndarray,
    d: Sequence[int],
    psi: np.ndarray,
    sel: slice = slice(None),
) -> np.ndarray:
    """Matter-field Kahler metric ``G_IJ = int H <nu_I, nu_J>_g dvol`` (linear in ``I``, antilinear in ``J``)."""
    Y = np.transpose(geo.R[sel], (0, 2, 1)) @ nu[sel]
    wt = geo.v[sel] * H0(geo.cy, geo.Z[sel], d) * np.exp(-psi[sel])
    return np.einsum("n,nkI,nkJ->IJ", wt, Y, np.conj(Y)) / geo.v[sel].sum()


def holomorphic_yukawa(
    geo: Geometry,
    nus: Sequence[np.ndarray],
    sel: slice = slice(None),
) -> np.ndarray:
    """Holomorphic Yukawa tensor ``lambda_IJK = int Omega ^ nu1_I ^ nu2_J ^ nu3_K``.

    Evaluated as ``-i int Omega_123 det[nu1, nu2, nu3] / det(g) dvol``.
    """
    n1, n2, n3 = (n[sel] for n in nus)
    cr = np.cross(n2[:, :, :, None], n3[:, :, None, :], axis=1)  # (n, 3, J, K)
    det = np.einsum("naI,naJK->nIJK", n1, cr)
    pref = -1j * geo.v[sel] * geo.Omega[sel] / geo.detg[sel] / geo.v[sel].sum()
    return np.einsum("n,nIJK->IJK", pref, det)


def inv_sqrt(G: np.ndarray) -> np.ndarray:
    """Hermitian inverse square root ``G^{-1/2}`` via eigendecomposition."""
    lam, U = np.linalg.eigh(G)
    return U @ np.diag(lam**-0.5) @ U.conj().T


def physical_yukawa(lam: np.ndarray, Gs: Sequence[np.ndarray]) -> np.ndarray:
    """Canonically normalized physical Yukawa couplings ``Y_IJK``."""
    A = [inv_sqrt(G).T for G in Gs]
    return np.einsum("ijk,iI,jJ,kK->IJK", lam, *A)


def yukawa_invariants(Y: np.ndarray) -> np.ndarray:
    """``U(h1) x U(h2) x U(h3)``-invariant summary: singular values of the ``(IJ), K`` flattening."""
    return np.linalg.svd(Y.reshape(-1, Y.shape[2]), compute_uv=False)
