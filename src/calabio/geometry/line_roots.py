"""Accurate roots of polynomials restricted to random lines (shared by all Crofton samplers).

Every line-intersection sampler in :mod:`calabio.geometry` (CICY, toric, Schoen, Tian-Yau,
tetraquadric) needs the ``deg`` roots ``s`` of

    ``f(s) = p(Z(s)),   Z(s) = Z0 with Z[block] = v0 + s * v1``,

where ``p`` is homogeneous of degree ``deg`` in the ``block`` coordinates. The importance
weights assume each root is an *exact* intersection of the sampled line with ``X``: a root
that is off by ``delta`` and is later Newton-polished in a CY chart lands somewhere else on
``X``, so the sample no longer follows the Crofton density. Companion-matrix eigenvalues
alone are accurate only to ``~1e-3`` for a few percent of roots once ``deg >~ 15``.

:func:`line_roots` therefore takes the FFT + companion-matrix eigenvalues as starting
values and refines all roots of every line simultaneously with Aberth-Ehrlich iterations
on the exact polynomial (``|s| > 1`` is evaluated in the reversed chart
``g(tau) = tau^deg f(1/tau)`` to keep large roots at full relative precision).
:func:`line_point` builds the intersection point in the same well-conditioned chart.
"""
from __future__ import annotations

import numpy as np

from .monomials import eval_monomials

__all__ = ["line_roots", "line_point", "refine_line_roots"]

BlockIndex = slice | np.ndarray | list[int]


def _set_block(Z0: np.ndarray, block: BlockIndex, values: np.ndarray) -> np.ndarray:
    Z = Z0.copy()
    Z[:, block] = values
    return Z


def line_point(Z0: np.ndarray, block: BlockIndex, v0: np.ndarray, v1: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Point ``Z0`` with ``Z[block] = v0 + s v1``, written as ``v0 / s + v1`` when ``|s| > 1``.

    Both forms are the same point because ``p`` is homogeneous in the block coordinates;
    the second keeps the block entries ``O(1)`` for large roots.
    """
    s = np.asarray(s, dtype=complex).reshape(-1)
    big = np.abs(s) > 1.0
    s_safe = np.where(big, s, 1.0)
    vals = np.where(big[:, None], v0 / s_safe[:, None] + v1, v0 + s[:, None] * v1)
    return _set_block(Z0, block, vals)


def _newton_ratios(
    E: np.ndarray,
    coeffs: np.ndarray,
    Z0: np.ndarray,
    block: BlockIndex,
    v0: np.ndarray,
    v1: np.ndarray,
    s: np.ndarray,
    deg: int,
) -> np.ndarray:
    """Newton ratios ``f(s) / f'(s)``, evaluated in the reversed chart for ``|s| > 1``.

    With ``g(tau) = p(Z0; tau v0 + v1) = tau^deg f(1/tau)``: ``f / f' = s g / (deg g - tau g')``.
    """
    big = np.abs(s) > 1.0
    tau = np.where(big, 1.0 / np.where(big, s, 1.0), 0.0)
    vals = np.where(big[:, None], tau[:, None] * v0 + v1, v0 + s[:, None] * v1)
    Z = _set_block(Z0, block, vals)
    direction = np.where(big[:, None], v0, v1)
    S, D = eval_monomials(Z, E, deriv=True)
    val = S @ coeffs
    dval = np.einsum("nmk,m,nk->n", D[:, :, block], coeffs, direction)
    with np.errstate(all="ignore"):
        ratio_small = val / dval
        ratio_big = s * val / (deg * val - tau * dval)
    return np.where(big, ratio_big, ratio_small)


def refine_line_roots(
    E: np.ndarray,
    coeffs: np.ndarray,
    Z0: np.ndarray,
    block: BlockIndex,
    v0: np.ndarray,
    v1: np.ndarray,
    roots: np.ndarray,
    max_iter: int = 60,
    tol: float = 1e-14,
    chunk: int = 2048,
) -> np.ndarray:
    """Polish all ``deg`` roots of every line polynomial simultaneously (Aberth-Ehrlich).

    The Aberth repulsion term keeps roots of one line from collapsing onto each other,
    so every line keeps exactly ``deg`` distinct intersection points.
    """
    n_lines, deg = roots.shape
    roots = roots.astype(complex).copy()
    bad = ~np.isfinite(roots)
    if np.any(bad):
        guess = 10.0 * np.exp(2j * np.pi * (np.arange(deg) + 0.25) / deg)
        roots[bad] = np.broadcast_to(guess, roots.shape)[bad]
    if deg == 0:
        return roots
    active = np.ones(n_lines, dtype=bool)
    for _ in range(max_iter):
        idx = np.nonzero(active)[0]
        if len(idx) == 0:
            break
        r_act = roots[idx]  # (a, deg)
        flat_s = r_act.reshape(-1)
        line_of = np.repeat(idx, deg)
        ratios = np.empty_like(flat_s)
        for lo in range(0, len(flat_s), chunk):
            sl = line_of[lo : lo + chunk]
            ratios[lo : lo + chunk] = _newton_ratios(
                E, coeffs, Z0[sl], block, v0[sl], v1[sl], flat_s[lo : lo + chunk], deg
            )
        N = ratios.reshape(len(idx), deg)
        diff = r_act[:, :, None] - r_act[:, None, :]
        diff[:, np.arange(deg), np.arange(deg)] = np.inf
        with np.errstate(all="ignore"):
            rep = np.sum(1.0 / diff, axis=2)
            corr = N / (1.0 - N * rep)
        corr = np.where(np.isfinite(corr), corr, 0.0)
        r_new = r_act - corr
        roots[idx] = r_new
        done = np.all(np.abs(corr) <= tol * np.maximum(1.0, np.abs(r_new)), axis=1)
        active[idx[done]] = False
    return roots


def _companion_roots(co: np.ndarray, deg: int) -> np.ndarray:
    """Eigenvalues of the companion matrices of ``sum_j co[:, j] s^j`` (non-finite rows -> circle)."""
    n = len(co)
    with np.errstate(all="ignore"):
        mon = co[:, :deg] / co[:, deg : deg + 1]
    C = np.zeros((n, deg, deg), dtype=complex)
    if deg > 1:
        C[:, 1:, : deg - 1] = np.eye(deg - 1)
    C[:, :, deg - 1] = -mon
    out = np.empty((n, deg), dtype=complex)
    ok = np.all(np.isfinite(C.reshape(n, -1)), axis=1)
    if np.any(ok):
        out[ok] = np.linalg.eigvals(C[ok])
    if not np.all(ok):
        out[~ok] = 10.0 * np.exp(2j * np.pi * (np.arange(deg) + 0.25) / deg)[None, :]
    return out


def line_roots(
    E: np.ndarray,
    coeffs: np.ndarray,
    Z0: np.ndarray,
    block: BlockIndex,
    v0: np.ndarray,
    v1: np.ndarray,
    deg: int,
    refine: bool = True,
) -> np.ndarray:
    """Roots ``s (n, deg)`` of ``p(Z0; Z[block] = v0 + s v1)``, ``p = sum_m coeffs[m] Z^E[m]``.

    ``p`` must be homogeneous of degree ``deg`` in the ``block`` coordinates. Build the
    corresponding points with :func:`line_point`.
    """
    m = deg + 1
    om = np.exp(2j * np.pi * np.arange(m) / m)
    vals = [eval_monomials(_set_block(Z0, block, v0 + w * v1), E) @ coeffs for w in om]
    co = np.fft.fft(np.stack(vals, axis=1), axis=1) / m  # co[:, j] multiplies s^j
    roots = _companion_roots(co, deg)
    if refine:
        roots = refine_line_roots(E, coeffs, Z0, block, v0, v1, roots)
    return roots
