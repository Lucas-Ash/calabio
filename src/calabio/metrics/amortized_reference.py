"""Moduli-interpolated optimal algebraic reference metrics for amortized Ricci-flat learning.

The amortized network of :mod:`calabio.metrics.amortized` writes ``g(z; p) = g_base(z; p) + s(p) d dbar
phi(z; p)``. With the Fubini-Study base the network has to learn the whole ``O(1)`` Ricci-flat
correction (``sigma_FS ~ 0.5`` on the tetraquadric). :class:`InterpolatedAlgebraicReference` instead
supplies a much better *exact-Kahler-class* base:

* at every anchor ``p_i`` an "optimal" algebraic metric ``g_i = sum_P c_P(t) d dbar log(s_P^dagger H_{P,i} s_P)``
  (:class:`~calabio.metrics.ansatz.Ansatz` sections of multidegree ``k``) is fitted by minimizing the
  Monge-Ampere loss with L-BFGS, warm-started along the anchors (natural-parameter continuation);
* at arbitrary ``p`` the Hermitian matrices are blended with a ``C^2`` partition of unity in the
  (1D) moduli coordinate, ``H_P(p) = sum_i beta_i(p) H_{P,i}`` with ``beta_i >= 0`` and
  ``sum_i beta_i = 1``. Convex combinations of positive-definite ``H`` stay positive-definite, so
  ``g_base(p)`` is a genuine Kahler metric in the exact class ``t(p)`` for every ``p``, coincides
  with the fitted ``g_i`` at the anchors, and is ``C^2`` in ``p``.

The reference is attached to a :class:`~calabio.metrics.amortized.ConditionalPhiNetworkMetric` via
``model.reference`` and is then used transparently by training, diagnostics, export and adaptation.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch

from calabio.core.monomials_torch import pullback_torch
from calabio.geometry.cicy import CICY
from .ansatz import Ansatz, MetricDataset, MetricModel, alg_G
from .optimizer import diagnostics as _alg_diagnostics
from .optimizer import optimize as _alg_optimize

__all__ = ["InterpolatedAlgebraicReference", "smootherstep_weights"]


def smootherstep_weights(x: float, knots: np.ndarray) -> list[tuple[int, float]]:
    """``C^2`` partition of unity on sorted ``knots``: returns ``[(i, beta_i)]`` with nonzero weights.

    Between knots ``x_i <= x <= x_{i+1}``: ``beta_{i+1} = S(u)``, ``beta_i = 1 - S(u)`` with
    ``S(u) = 6u^5 - 15u^4 + 10u^3`` (first and second derivatives vanish at the knots). Constant
    extrapolation outside the knot range.
    """
    k = np.asarray(knots, dtype=float)
    if len(k) == 1 or x <= k[0]:
        return [(0, 1.0)]
    if x >= k[-1]:
        return [(len(k) - 1, 1.0)]
    i = int(np.searchsorted(k, x, side="right") - 1)
    u = (x - k[i]) / (k[i + 1] - k[i])
    s = u**3 * (10.0 - 15.0 * u + 6.0 * u * u)
    out = []
    if 1.0 - s > 0.0:
        out.append((i, 1.0 - s))
    if s > 0.0:
        out.append((i + 1, s))
    return out


class InterpolatedAlgebraicReference:
    """Exact-Kahler-class algebraic base metric ``g_base(z; p)`` interpolated across 1D moduli anchors."""

    def __init__(
        self,
        family: Any,
        ans: Ansatz,
        anchor_params: np.ndarray,
        Hs: Sequence[Sequence[torch.Tensor]],
        thetas: Sequence[float],
        device: str | torch.device = "cpu",
    ) -> None:
        self.family = family
        self.ans = ans
        P = np.asarray(anchor_params, dtype=float).reshape(len(Hs), -1)
        coords = np.array([np.asarray(family.coords(p), dtype=float).reshape(-1) for p in P])
        if coords.shape[1] != 1:
            raise ValueError("InterpolatedAlgebraicReference supports 1D moduli families only")
        order = np.argsort(coords[:, 0])
        self.anchor_params = P[order]
        self.knots = coords[order, 0]
        self.device = torch.device(device)
        self.Hs = [[H.to(self.device, torch.complex128) for H in Hs[i]] for i in order]
        self.thetas = np.asarray(thetas, dtype=float)[order]
        self._cache: dict[tuple[int, tuple[float, ...]], torch.Tensor] = {}

    # -- construction ---------------------------------------------------------

    @classmethod
    def fit(
        cls,
        family: Any,
        anchor_params: Sequence[Sequence[float]] | np.ndarray,
        pts: dict[str, np.ndarray],
        k: int = 2,
        *,
        test_pts: dict[str, np.ndarray] | None = None,
        max_iter: int = 100,
        max_iter_cont: int | None = None,
        n_fit: int = 30000,
        precision: str = "fp64",
        device: str | torch.device = "cpu",
        verbose: bool = False,
    ) -> "InterpolatedAlgebraicReference":
        """Fit optimal-``H`` algebraic metrics of degree ``k`` at the anchors by L-BFGS continuation.

        ``n_fit`` points of ``pts`` are used; degree ``k >= 3`` has many more ``H`` parameters and
        needs ``n_fit`` of order ``10^5`` to avoid overfitting. ``precision`` is passed to
        :class:`MetricDataset` (``"mixed"`` is much faster on GPUs with slow float64).
        """
        cy = family.base_cy
        if not isinstance(cy, CICY) or family.varies_complex_structure:
            raise ValueError("Algebraic references require a fixed-complex-structure CICY family")
        P = np.asarray(anchor_params, dtype=float).reshape(len(anchor_params), -1)
        coords = np.array([np.asarray(family.coords(p), dtype=float).reshape(-1)[0] for p in P])
        order = np.argsort(coords)
        sub = {kk: (v[:n_fit] if isinstance(v, np.ndarray) else v) for kk, v in pts.items()}
        F = cy.F
        ans = Ansatz(cy, (k,) * F, (k,) * F, sub)
        dev = torch.device(device)
        train = MetricDataset(ans, sub, device=dev, precision=precision, chunk=4000)
        test = MetricDataset(ans, test_pts, device=dev, precision=precision, chunk=4000) if test_pts is not None else train
        model = MetricModel(ans, device=dev)
        # Continuation from the centre outwards (both directions warm-started from the centre fit)
        mid = len(order) // 2
        seq = [order[mid]] + list(order[mid + 1 :]) + list(order[:mid][::-1])
        Hs: dict[int, list[torch.Tensor]] = {}
        th: dict[int, float] = {}
        centre_state = None
        t0 = time.perf_counter()
        for j, i in enumerate(seq):
            if j == len(order) - mid and j > 0 and centre_state is not None:
                model.load_state_dict(centre_state)
            t = np.asarray(family.kahler(P[i]), dtype=float)
            _alg_optimize(
                model, train, test, t, cy,
                max_iter=max_iter if j == 0 else (max_iter_cont or max_iter), log_every=20, verbose=False,
            )
            if j == 0:
                centre_state = {kk: v.clone() for kk, v in model.state_dict().items()}
            with torch.no_grad():
                Hs[i] = [H.detach().clone() for H in model.Hs()]
                th[i] = float(model.theta())
            if verbose:
                d = _alg_diagnostics(model, test, t, cy)
                print(
                    f"  [alg ref k={k}] p={np.round(P[i], 4).tolist()} sigma={d['sigma']:.4f} "
                    f"(FS {d['sigma_FS']:.3f}) theta={th[i]:.3f} ({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
        del train, test
        idx = sorted(Hs)
        return cls(family, ans, P[idx], [Hs[i] for i in idx], [th[i] for i in idx], device=dev)

    # -- evaluation -----------------------------------------------------------

    def blend(self, p: np.ndarray) -> tuple[list[torch.Tensor], float]:
        """Blended ``[H_P(p)]`` and split ``theta(p)``."""
        x = float(np.asarray(self.family.coords(np.asarray(p, dtype=float)), dtype=float).reshape(-1)[0])
        wts = smootherstep_weights(x, self.knots)
        Hs = [sum(b * self.Hs[i][j] for i, b in wts) for j in range(len(self.ans.pieces))]
        theta = float(sum(b * self.thetas[i] for i, b in wts))
        return Hs, theta  # type: ignore[return-value]

    @torch.no_grad()
    def g(self, Z: torch.Tensor, J: torch.Tensor, p: np.ndarray, t: np.ndarray | None = None) -> torch.Tensor:
        """Pulled-back base metric ``(n, 3, 3)`` complex128 at moduli ``p``."""
        p = np.asarray(p, dtype=float)
        t = np.asarray(self.family.kahler(p), dtype=float) if t is None else np.asarray(t, dtype=float)
        Hs, theta = self.blend(p)
        cs = self.ans.coeffs(t, torch.tensor(theta, dtype=torch.float64))
        dev = Z.device
        Zc = Z.to(torch.complex128)
        G: torch.Tensor | int = 0
        for c, H, piece in zip(cs, Hs, self.ans.pieces):
            S, Dt = piece.eval_torch(Zc)
            G = G + float(c) * alg_G(H.to(dev), S, Dt)
        return pullback_torch(G, J.to(torch.complex128))  # type: ignore[arg-type]

    def g_cached(self, cloud: Any, p: np.ndarray, t: np.ndarray, sel: Any, chunk: int = 4096) -> torch.Tensor:
        """``g`` on a full point cloud, cached per ``(cloud, p)`` (used for fixed anchor tasks)."""
        key = (id(cloud), tuple(np.round(np.asarray(p, dtype=float).reshape(-1), 14)))
        if key not in self._cache:
            parts = [
                self.g(cloud.Z[a : a + chunk], cloud.J[a : a + chunk], p, t) for a in range(0, cloud.n, chunk)
            ]
            self._cache[key] = torch.cat(parts)
        return self._cache[key][sel]

    def save(self, path: str) -> None:
        """Pickle the fitted reference (without the family, which holds closures) and no cache."""
        import pickle

        fam, cache = self.family, self._cache
        self.family, self._cache = None, {}
        try:
            with open(path, "wb") as fh:
                pickle.dump(self, fh)
        finally:
            self.family, self._cache = fam, cache

    @staticmethod
    def load(path: str, family: Any) -> "InterpolatedAlgebraicReference":
        """Load a reference written by :meth:`save` and re-attach ``family``."""
        import pickle

        with open(path, "rb") as fh:
            ref = pickle.load(fh)
        ref.family = family
        return ref

    def __deepcopy__(self, memo: dict) -> "InterpolatedAlgebraicReference":
        # Immutable after fitting: share (incl. the potentially large per-cloud cache) between copies
        return self

    def clear_cache(self) -> None:
        self._cache.clear()
