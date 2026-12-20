"""Mass hierarchies induced by a Higgs direction in a cubic (e.g. ``27^3``) Yukawa coupling.

For a canonically normalized, totally symmetric Yukawa tensor ``Y_IJK`` over ``h`` families, a Higgs
vacuum expectation value along the (unit, canonically normalized) direction ``v`` in family space
gives the symmetric mass matrix ``M(v)_IJ = sum_K Y_IJK v_K``. Its singular values (Takagi values)
``m_1 >= m_2 >= ... >= m_h`` are the tree-level masses in units of ``<H>``; their ratios are the
hierarchies. This module provides

* :func:`higgs_mass_spectrum` - masses for given Higgs direction(s);
* :func:`dominant_higgs_direction` - the direction maximizing ``||M(v)||_F`` (top right singular
  vector of the ``(IJ), K`` flattening);
* :func:`random_higgs_spectra` - an isotropic (Haar) ensemble of directions;
* :func:`optimize_higgs_hierarchy` - a gradient search for the direction with the most
  hierarchical top three masses (maximizing the smaller of ``log(m_1/m_2)`` and ``log(m_2/m_3)``).
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "SM_LOG10_RATIO_BANDS",
    "dominant_higgs_direction",
    "higgs_mass_spectrum",
    "optimize_higgs_hierarchy",
    "random_higgs_spectra",
]

#: Order-of-magnitude reference values of ``(log10(m_2/m_1), log10(m_3/m_1))`` (descending masses, so
#: ``m_1`` is the third-generation fermion) for the three charged-fermion sectors near the
#: unification scale. Ratios of running
#: masses change by at most a factor of about two between the electroweak and GUT scales, so these
#: bands (central values +- 0.5) are only meant as a visual guide, not a fit target.
SM_LOG10_RATIO_BANDS: dict[str, tuple[float, float]] = {
    "up quarks": (-2.5, -5.0),
    "down quarks": (-1.6, -3.0),
    "charged leptons": (-1.2, -3.5),
}


def higgs_mass_spectrum(Y: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Descending masses ``m_k`` (singular values of ``M(v) = Y . v``) for ``v`` of shape ``(h,)`` or ``(n, h)``."""
    V = np.atleast_2d(np.asarray(v, dtype=np.complex128))
    M = np.einsum("ijk,nk->nij", np.asarray(Y, dtype=np.complex128), V)
    s = np.linalg.svd(M, compute_uv=False)
    return s[0] if np.ndim(v) == 1 else s


def dominant_higgs_direction(Y: np.ndarray) -> np.ndarray:
    """Unit Higgs direction maximizing ``||Y . v||_F``: the top right singular vector of the flattening."""
    h = Y.shape[2]
    _, _, Vh = np.linalg.svd(np.asarray(Y).reshape(-1, h))
    return np.asarray(Vh[0].conj())


def random_higgs_spectra(Y: np.ndarray, n: int = 2000, seed: int = 0) -> np.ndarray:
    """Masses ``(n, h)`` for ``n`` isotropically distributed unit Higgs directions (fixed seed)."""
    h = Y.shape[2]
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n, h)) + 1j * rng.normal(size=(n, h))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return np.asarray(higgs_mass_spectrum(Y, V))


def optimize_higgs_hierarchy(
    Y: np.ndarray,
    *,
    n_restarts: int = 16,
    steps: int = 300,
    lr: float = 0.05,
    temperature: float = 0.1,
    seed: int = 0,
) -> dict[str, Any]:
    """Search for the Higgs direction with the most hierarchical top three masses.

    Maximizes ``min(log m_1/m_2, log m_2/m_3)`` (smoothed with a soft-min at ``temperature``) by Adam
    on unconstrained complex ``v`` (normalized inside the loss) from ``n_restarts`` random starts.
    Returns the best direction, its masses and ``log10`` ratios.
    """
    import torch

    Yt = torch.as_tensor(np.asarray(Y, dtype=np.complex128))
    h = Yt.shape[2]
    g = torch.Generator().manual_seed(seed)
    best: dict[str, Any] = dict(score=-np.inf)
    for _ in range(n_restarts):
        x = torch.randn(2, h, generator=g, dtype=torch.float64).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=lr)
        for _ in range(steps):
            v = torch.complex(x[0], x[1])
            v = v / torch.linalg.vector_norm(v)
            m = torch.linalg.svdvals(torch.einsum("ijk,k->ij", Yt, v))
            gaps = torch.stack([torch.log(m[0] / m[1]), torch.log(m[1] / m[2])])
            score = -temperature * torch.logsumexp(-gaps / temperature, dim=0)
            opt.zero_grad()
            (-score).backward()
            opt.step()
        with torch.no_grad():
            v = torch.complex(x[0], x[1])
            v = v / torch.linalg.vector_norm(v)
            m = torch.linalg.svdvals(torch.einsum("ijk,k->ij", Yt, v)).numpy()
        sc = float(min(np.log(m[0] / m[1]), np.log(m[1] / m[2])))
        if sc > best["score"]:
            best = dict(score=sc, v=v.numpy(), masses=m)
    m = best["masses"]
    best["log10_m2_m1"] = float(np.log10(m[1] / m[0]))
    best["log10_m3_m1"] = float(np.log10(m[2] / m[0]))
    return best
