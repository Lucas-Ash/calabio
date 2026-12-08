"""Multihomogeneous monomial enumeration and vectorized evaluation."""
from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np


def factor_monomials(n: int, degree: int) -> list[tuple[int, ...]]:
    """Return all exponent tuples of total ``degree`` in ``n + 1`` homogeneous coordinates."""
    return [
        e
        for e in itertools.product(range(degree + 1), repeat=n + 1)
        if sum(e) == degree
    ]


def multidegree_monomials(ambient: Sequence[int], deg: Sequence[int]) -> np.ndarray:
    """All monomials of the given multidegree; exponent rows over all homogeneous coords.

    Parameters
    ----------
    ambient : sequence of int
        Dimensions ``[n_1, ..., n_F]`` of projective factors ``P^{n_1} x ... x P^{n_F}``.
    deg : sequence of int
        Multidegree ``[d_1, ..., d_F]``.

    Returns
    -------
    np.ndarray
        Integer exponent array of shape ``(M, sum(n_f + 1))``.
    """
    blocks = [factor_monomials(n, d) for n, d in zip(ambient, deg)]
    return np.array(
        [sum(map(list, combo), []) for combo in itertools.product(*blocks)],
        dtype=int,
    )


def eval_monomials(
    Z: np.ndarray,
    E: np.ndarray,
    deriv: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate monomials and optionally their first holomorphic derivatives.

    Parameters
    ----------
    Z : np.ndarray, shape ``(n, n_hom)``
        Complex homogeneous coordinates.
    E : np.ndarray, shape ``(M, n_hom)``
        Integer exponent table.
    deriv : bool, default False
        If True, also return ``D`` of shape ``(n, M, n_hom)`` with ``dS/dZ``.

    Returns
    -------
    S or (S, D)
        Monomial values ``S`` of shape ``(n, M)``, and optionally derivatives ``D``.
    """
    nh = Z.shape[1]
    kmax = max(int(E.max()), 1)
    P = Z[:, :, None] ** np.arange(kmax + 1)[None, None, :]
    cols = np.arange(nh)[None, :]
    F = P[:, cols, E]  # (n, M, nh)
    S = np.prod(F, axis=2)
    if not deriv:
        return S
    Fd = P[:, cols, np.maximum(E - 1, 0)] * E[None]
    D = np.empty(F.shape, dtype=complex)
    for m in range(nh):
        others = [i for i in range(nh) if i != m]
        D[:, :, m] = Fd[:, :, m] * np.prod(F[:, :, others], axis=2)
    return S, D
