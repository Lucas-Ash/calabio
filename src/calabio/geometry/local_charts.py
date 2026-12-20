"""Local holomorphic charts and densities for importance sampling on CICY hypersurfaces.

Uniform (``|Omega|^2``-weighted) Monte Carlo is hopeless for integrands that are sharply peaked near a
few points of ``X``: e.g. the monad ``27^3`` integrand, which grows like ``dist^{-7}`` near the points of
``X`` closest to the common zeros of the monad map. This module supplies the pieces of a *mixture*
importance sampler with exact densities:

* :class:`HypersurfaceGraphChart`: ``X`` written locally as a holomorphic graph over its tangent plane
  at a centre point, ``y in C^3 -> Z(y) = c + e y + s(y) n`` in a fixed affine chart (``[n, e]``
  unitary), with exact inverse :meth:`~HypersurfaceGraphChart.coords` and a sheet test;
* :class:`MultiScaleGaussian`: an equal-weight mixture of truncated complex Gaussians on ``C^3`` with
  geometric widths; its envelope falls like ``|y|^{-6}``, which keeps the weights of ``dist^{-7}``
  integrands bounded on every scale;
* :func:`sampler_density`: the density of :func:`calabio.geometry.sampling.make_points` at arbitrary
  points (``Drho``, with respect to the coordinate measure ``m``);
* :data:`COORDINATE_MEASURE`: ``m = (3!/pi^3) d^6x`` for the 3 local coordinates (the measure in which
  the FS volume form of ``P^3`` has unit mass), and :func:`chart_density` converting a chart density in
  ``d^6y`` to a density with respect to ``m``.

With these, ``int_X f dm = E_mix[f / p_mix]`` for ``p_mix = a_0 Drho + sum_k a_k chart_density_k``
(deterministic-mixture / balance-heuristic estimator).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.special import gammainc

from .cicy import CICY, mixed_discriminant, pullback

COORDINATE_MEASURE = 6.0 / np.pi**3
"""``m / d^6x``: the coordinate measure of ``make_points``' ``Drho`` relative to Lebesgue measure."""

__all__ = [
    "COORDINATE_MEASURE",
    "HypersurfaceGraphChart",
    "MultiScaleGaussian",
    "chart_density",
    "sampler_density",
]


def sampler_density(cy: CICY, Z: np.ndarray, J: np.ndarray, mix: Sequence[tuple[float, np.ndarray]]) -> np.ndarray:
    """Density ``Drho`` of a Crofton sampler with mixture ``mix`` at points ``(Z, J)`` (w.r.t. ``m``).

    ``mix`` is the ``[(prob, exponents), ...]`` list returned by the samplers in
    :data:`calabio.geometry.sampling.SAMPLERS`; ``Z, J`` must be in the normalization of
    :meth:`CICY.residue_data`. Reproduces ``make_points(...)["Drho"]`` at the sampler's own points.
    """
    A = []
    for f in range(cy.F):
        tf = np.zeros(cy.F)
        tf[f] = 1.0
        A.append(pullback(cy.fs_G(Z, tf), J))
    D: Any = 0.0
    for prob, ex in mix:
        mats = sum(([A[f]] * int(ex[f]) for f in range(cy.F)), [])
        D = D + prob * mixed_discriminant(*mats) / cy.intersection([int(v) for v in ex])
    return np.asarray(D)


class HypersurfaceGraphChart:
    """``X`` as a holomorphic graph over its tangent plane at the point nearest to ``x0``.

    The centre ``c`` is found by projected Newton (:meth:`CICY.polish`) from the ambient point ``x0``;
    the chart is the affine patch in which ``c`` has unit patch coordinates. Points are
    ``Z(y) = c + e y + s(y) n`` (``n`` the unit normal of ``X`` at ``c`` within the patch, ``e`` an
    orthonormal tangent frame) with ``s(y)`` from Newton started at ``s = 0``. The sheet test of
    :meth:`on_sheet` uses the same Newton iteration, so the sampled set and the set on which
    :func:`chart_density` is non-zero coincide exactly. ``delta`` is the affine distance of ``x0``
    from ``c`` (a natural smallest scale).
    """

    def __init__(self, cy: CICY, x0: np.ndarray, polish_steps: int = 40) -> None:
        if cy.K != 1:
            raise NotImplementedError("HypersurfaceGraphChart needs a hypersurface (K = 1)")
        self.cy = cy
        c, patch = cy.normalize(cy.polish(np.asarray(x0, dtype=complex)[None], steps=polish_steps))
        self.c, self.patch = c[0], patch[0]
        self.free = np.nonzero(~self.patch)[0]
        self.pidx = [b.start + int(np.argmax(self.patch[b])) for b in cy.blocks]
        _, dP = cy.eval(self.c[None])
        g = dP[0, 0, self.free]
        n = g.conj() / np.linalg.norm(g)
        M = np.linalg.qr(np.column_stack([n, np.eye(len(n))[:, : len(n) - 1]]))[0]
        M[:, 0] = n
        self.n, self.e = M[:, 0], M[:, 1:]
        xz = self.to_chart(np.asarray(x0, dtype=complex)[None])[0]
        self.delta = float(np.linalg.norm(xz[self.free] - self.c[self.free]))

    def to_chart(self, Z: np.ndarray) -> np.ndarray:
        """Representative of ``Z`` with the chart's patch coordinates equal to one."""
        W = np.array(Z, dtype=complex, copy=True)
        with np.errstate(all="ignore"):
            for b, m in zip(self.cy.blocks, self.pidx):
                W[:, b] = W[:, b] / W[:, m][:, None]
        return W

    def embed(self, y: np.ndarray, s: np.ndarray) -> np.ndarray:
        W = np.repeat(self.c[None], len(y), 0)
        W[:, self.free] += y @ self.e.T + s[:, None] * self.n[None]
        return W

    def solve_s(self, y: np.ndarray, steps: int = 40, tol: float = 1e-14) -> np.ndarray:
        """Normal offset ``s(y)`` with ``p(Z(y)) = 0`` (Newton from ``s = 0``)."""
        s = np.zeros(len(y), complex)
        for _ in range(steps):
            if not len(y):
                break
            P, dP = self.cy.eval(self.embed(y, s))
            ds = P[:, 0] / (dP[:, 0, self.free] @ self.n)
            s = s - ds
            if np.max(np.abs(ds)) < tol:
                break
        return s

    def sample_points(self, y: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
        """Points ``Z(y)`` on ``X`` and a mask of converged Newton solves."""
        W = self.embed(y, self.solve_s(y))
        P = np.asarray(self.cy.eval(W, deriv=False))
        return W, np.abs(P[:, 0]) < tol

    def coords(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(y, s)`` of arbitrary points (any homogeneous representative)."""
        W = self.to_chart(Z)
        d = W[:, self.free] - self.c[self.free]
        return d @ self.e.conj(), d @ self.n.conj()

    def on_sheet(self, Z: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """Indices of points with ``|y| < radius`` lying on the chart's graph sheet, and their ``y``."""
        y, s = self.coords(Z)
        with np.errstate(invalid="ignore"):
            ii = np.nonzero(np.linalg.norm(y, axis=1) < radius)[0]
        ss = self.solve_s(y[ii])
        same = np.abs(ss - s[ii]) < 1e-7 * (1 + np.abs(ss))
        return ii[same], y[ii[same]]

    def tangent(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Chart representative ``W`` of ``Z`` and ``dW/dy (n, nh, 3)``."""
        W = self.to_chart(Z)
        _, dP = self.cy.eval(W)
        gf = dP[:, 0, self.free]
        dsdy = -(gf @ self.e) / (gf @ self.n)[:, None]
        V = np.zeros((len(Z), self.cy.nh, 3), complex)
        V[:, self.free, :] = self.e[None] + self.n[None, :, None] * dsdy[:, None, :]
        return W, V

    def code_jacobian(self, Zn: np.ndarray, J: np.ndarray) -> np.ndarray:
        """``dx/dy (n, 3, 3)``: local coordinates ``x`` of :meth:`CICY.residue_data` (``Zn, J``) vs ``y``."""
        W, V = self.tangent(Zn)
        idx = np.arange(len(W))
        Vn = V.copy()
        for b in self.cy.blocks:
            m = b.start + np.argmax(np.abs(Zn[:, b]), axis=1)  # the residue_data patch coordinate
            zm, dzm = W[idx, m], V[idx, m, :]
            Vn[:, b, :] = V[:, b, :] / zm[:, None, None] - W[:, b, None] * dzm[:, None, :] / zm[:, None, None] ** 2
        JH = J.conj().transpose(0, 2, 1)
        return np.asarray(np.linalg.solve(JH @ J, JH @ Vn))


class MultiScaleGaussian:
    """Equal-weight mixture of complex Gaussians on ``C^3`` (``E|y_a|^2 = sigma_j^2``), each truncated to
    ``|y| < R_j``; densities are with respect to Lebesgue ``d^6y``."""

    def __init__(self, sigmas: Sequence[float] | np.ndarray, radii: Sequence[float] | np.ndarray | float) -> None:
        self.sig = np.asarray(sigmas, dtype=float)
        self.R = np.broadcast_to(np.asarray(radii, dtype=float), self.sig.shape).copy()
        self.norm = gammainc(3, (self.R / self.sig) ** 2)

    @classmethod
    def geometric(cls, smallest: float, largest: float, ratio: float = 2.0, trunc: float = 3.0,
                  max_radius: float = 0.6) -> MultiScaleGaussian:
        """Widths ``smallest * ratio^j <= largest``, truncation ``min(trunc sigma, max_radius)``."""
        sig = [smallest]
        while sig[-1] * ratio <= largest:
            sig.append(sig[-1] * ratio)
        s = np.asarray(sig)
        return cls(s, np.minimum(trunc * s, max_radius))

    @property
    def radius(self) -> float:
        return float(self.R.max())

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        j = rng.integers(len(self.sig), size=n)
        out = np.empty((n, 3), complex)
        todo = np.arange(n)
        while len(todo):
            s = self.sig[j[todo]][:, None]
            y = (rng.normal(size=(len(todo), 3)) + 1j * rng.normal(size=(len(todo), 3))) * s / np.sqrt(2)
            ok = np.linalg.norm(y, axis=1) < self.R[j[todo]]
            out[todo[ok]] = y[ok]
            todo = todo[~ok]
        return out

    def pdf(self, y: np.ndarray) -> np.ndarray:
        r2 = np.sum(np.abs(y) ** 2, axis=1)
        p = np.zeros(len(y))
        for s, R, nz in zip(self.sig, self.R, self.norm):
            p += np.where(r2 < R**2, np.exp(-r2 / s**2) / (np.pi * s**2) ** 3 / nz, 0.0)
        return p / len(self.sig)


def chart_density(chart: HypersurfaceGraphChart, q: MultiScaleGaussian, Zn: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Density (w.r.t. the coordinate measure ``m``) of points drawn as ``chart.sample_points(q.sample())``.

    ``p = q(y) |det dy/dx|^2 / COORDINATE_MEASURE`` on the chart's sheet within ``|y| < q.radius``,
    zero elsewhere. ``Zn, J`` in the :meth:`CICY.residue_data` normalization.
    """
    p = np.zeros(len(Zn))
    ii, y = chart.on_sheet(Zn, q.radius)
    if len(ii):
        a = chart.code_jacobian(Zn[ii], J[ii])
        p[ii] = q.pdf(y) / (np.abs(np.linalg.det(a)) ** 2 * COORDINATE_MEASURE)
    return p
