"""Unified holomorphic vector bundle definitions, Chern classes, anomaly & stability checks.

Supports:
  * :class:`LineBundleSum` — general ``V = sum_a O(q_a)`` on any ``CICY`` or ``ToricCY``.
  * :class:`TangentBundle` — holomorphic tangent bundle ``V = TX`` (standard embedding benchmark!).
  * :class:`MonadBundle` — ``0 -> V -> B -f-> C -> 0`` with exact holomorphic kernel frame
    ``K(Z)`` (``f(Z) K(Z) = 0``), exactness check, Hoppe stability pre-check, and patch/pivot covariance.
  * :class:`ExtensionBundle` — non-split rank-2 extensions ``0 -> L_1 -> V -> L_2 -> 0`` with
    explicit ``(0,1)``-form extension class ``beta in Omega^{0,1}(X, L_2^* x L_1)``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import itertools
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize
import torch

from calabio.core.monomials_torch import eval_monomials_torch, fs_G_torch, pullback_torch
from calabio.geometry.cicy import CICY, ProjectiveSpace3
from calabio.geometry.catalog import bicubic, fermat_quintic
from calabio.geometry.monomials import eval_monomials, multidegree_monomials


# ----------------------------------------------------------------------------
# Abstract Base Class: VectorBundle
# ----------------------------------------------------------------------------


class VectorBundle(ABC):
    """Abstract base class for holomorphic vector bundles ``V -> X``."""

    def __init__(self, cy: Any, rank: int, name: str) -> None:
        self.cy = cy
        self.rank = int(rank)
        self.name = name

    @abstractmethod
    def c1(self) -> np.ndarray:
        """First Chern class ``c_1(V)`` in ambient Kahler basis ``J_f`` (shape ``(h11,)``)."""

    @abstractmethod
    def c2_dot_J(self) -> np.ndarray:
        """Second Chern class integrated against ambient Kahler classes ``int_X c_2(V) ^ J_f``."""

    @abstractmethod
    def c3(self) -> float:
        """Integrated third Chern class ``int_X c_3(V)``."""

    @property
    def n_gen(self) -> float:
        """Net chiral generation count ``N_gen = 1/2 |int_X c_3(V)|``."""
        return 0.5 * abs(self.c3())

    def _intersection_tensor(self) -> np.ndarray:
        return np.asarray(self.cy.intersection_tensor(), dtype=float)

    def slope(self, t: Sequence[float] | np.ndarray) -> float:
        """Slope ``mu_t(V) = (1 / rk V) int_X c_1(V) ^ omega^2``."""
        t_arr = np.asarray(t, dtype=float)
        kap = self._intersection_tensor()
        return float(np.einsum("f,g,h,fgh->", self.c1(), t_arr, t_arr, kap) / self.rank)

    def anomaly_check(self) -> dict[str, Any]:
        """Verify ``c_1(V) = 0`` and heterotic M5-brane anomaly bound ``c_2(V).J <= c_2(TX).J``."""
        c1_v = self.c1()
        c2_v = self.c2_dot_J()
        c2_tx = np.asarray(self.cy.c2(), dtype=float)
        m5 = c2_tx - c2_v
        return dict(
            c1=c1_v,
            c1_vanishes=bool(np.allclose(c1_v, 0.0, atol=1e-10)),
            c2_V=c2_v,
            c2_TX=c2_tx,
            m5_class=m5,
            anomaly_free=bool(np.all(m5 >= -1e-9)),
            c3=self.c3(),
            n_gen=self.n_gen,
        )

    @abstractmethod
    def reference_metric_torch(
        self,
        Z: torch.Tensor,
        J: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return reference Hermitian fiber metric ``H_0 (n, r, r)`` in local holomorphic frame."""


# ----------------------------------------------------------------------------
# 1. General Line-Bundle Sum: V = O(q_1) + ... + O(q_r)
# ----------------------------------------------------------------------------


class LineBundleSum(VectorBundle):
    """Direct sum of holomorphic line bundles ``V = sum_{a=1}^r O(q_a)`` on any ``CICY`` or ``ToricCY``."""

    def __init__(
        self,
        cy: Any,
        charges: Sequence[Sequence[int]],
        name: str | None = None,
    ) -> None:
        self.charges = np.asarray(charges, dtype=int)
        assert self.charges.ndim == 2, "charges must have shape (rank, h11)"
        h11 = getattr(cy, "h11", cy.F)
        assert self.charges.shape[1] == h11, f"Expected charge length {h11}, got {self.charges.shape[1]}"
        super().__init__(cy, rank=self.charges.shape[0], name=name or f"LineBundleSum(r={self.charges.shape[0]})")

    def c1(self) -> np.ndarray:
        return self.charges.sum(axis=0).astype(float)

    def c2_dot_J(self) -> np.ndarray:
        # ch_2(V) = 1/2 sum_a q_a^2 => c_2(V) = 1/2 c_1(V)^2 - ch_2(V)
        kap = self._intersection_tensor()
        c1_v = self.c1()
        c2_mat = 0.5 * np.outer(c1_v, c1_v) - 0.5 * np.einsum("af,ag->fg", self.charges, self.charges)
        return np.einsum("gh,fgh->f", c2_mat, kap)

    def c3(self) -> float:
        # c_3(V) = 1/6 c_1^3 - c_1 c_2 + 2 ch_3(V); for line-bundle sum, exact via elementary symmetric polynomials!
        kap = self._intersection_tensor()
        if self.rank < 3:
            return 0.0
        tot = 0.0
        for a, b, c in itertools.combinations(range(self.rank), 3):
            tot += float(
                np.einsum(
                    "f,g,h,fgh->",
                    self.charges[a].astype(float),
                    self.charges[b].astype(float),
                    self.charges[c].astype(float),
                    kap,
                )
            )
        return tot

    def component_slopes(self, t: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return slopes ``mu_t(L_a)`` for each summand ``a = 1..r``."""
        t_arr = np.asarray(t, dtype=float)
        kap = self._intersection_tensor()
        return np.einsum("af,g,h,fgh->a", self.charges.astype(float), t_arr, t_arr, kap)

    def find_slope_zero(
        self,
        rng: np.random.Generator | None = None,
        n_starts: int = 8,
    ) -> tuple[bool, np.ndarray]:
        """Locate a point ``t`` in the interior of the positive orthant where all ``mu_t(L_a) = 0``."""
        if rng is None:
            rng = np.random.default_rng(0)
        h11 = self.charges.shape[1]
        kap = self._intersection_tensor()
        Q = self.charges.astype(float)
        best = None
        for _ in range(n_starts):
            x0 = rng.normal(scale=0.5, size=h11)

            def obj(x: np.ndarray) -> float:
                t = np.exp(np.clip(x, -10.0, 10.0))
                mu = np.einsum("af,g,h,fgh->a", Q, t, t, kap)
                return float(np.sum(mu**2) / (np.sum(t) ** 4 + 1e-30))

            r = minimize(obj, x0, method="BFGS")
            if best is None or r.fun < best.fun:
                best = r
        assert best is not None
        t = np.exp(np.clip(best.x, -10.0, 10.0))
        t = h11 * t / float(t.sum())
        return bool(best.fun < 1e-12 and t.min() > 1e-3), t

    def reference_metric_torch(
        self,
        Z: torch.Tensor,
        J: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Diagonal FS fiber metric ``H_0 = diag(prod_f |Z_f|^{-2 q_{a,f}})`` of shape ``(n, r, r)``."""
        del J
        assert isinstance(self.cy, CICY), "reference_metric_torch currently requires CICY blocks"
        n = Z.shape[0]
        r2 = torch.stack(
            [(Z[:, blk].real ** 2 + Z[:, blk].imag ** 2).sum(dim=1).clamp(min=1e-30) for blk in self.cy.blocks],
            dim=1,
        )  # (n, F)
        log_r2 = torch.log(r2)  # (n, F)
        Q_t = torch.from_numpy(self.charges.astype(np.float64)).to(device=Z.device, dtype=log_r2.dtype)
        # diag_a = exp(-sum_f q_{a,f} log|Z_f|^2)
        diag = torch.exp(-(log_r2 @ Q_t.T))  # (n, r)
        H0 = torch.zeros((n, self.rank, self.rank), dtype=Z.dtype, device=Z.device)
        idx = torch.arange(self.rank, device=Z.device)
        H0[:, idx, idx] = diag.to(Z.dtype)
        return H0


# ----------------------------------------------------------------------------
# 2. Holomorphic Tangent Bundle: V = TX (Standard Embedding Benchmark)
# ----------------------------------------------------------------------------


class TangentBundle(VectorBundle):
    """Holomorphic tangent bundle ``V = TX`` (rank 3, ``SU(3)`` standard embedding).

    With a Ricci-flat Calabi-Yau background metric ``g_CY``, ``H = g_CY`` is the exact
    non-abelian ``SU(3)`` HYM solution (``Lambda F(g_CY) = Ric(g_CY) = 0``), making ``TX``
    an exact ground-truth benchmark for non-abelian HYM solvers.
    """

    def __init__(
        self,
        cy: CICY | ProjectiveSpace3,
        t: Sequence[float] | None = None,
        base_metric_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(cy, rank=3, name=name or f"T({cy.name})")
        self.t = [1.0] * cy.F if t is None else [float(x) for x in t]
        self.base_metric_fn = base_metric_fn

    def c1(self) -> np.ndarray:
        if isinstance(self.cy, ProjectiveSpace3):
            return np.array([4.0])
        return np.zeros(self.cy.F, dtype=float)

    def c2_dot_J(self) -> np.ndarray:
        if isinstance(self.cy, ProjectiveSpace3):
            return np.array([6.0])
        return np.asarray(self.cy.c2(), dtype=float)

    def c3(self) -> float:
        if isinstance(self.cy, ProjectiveSpace3):
            return 4.0
        return float(self.cy.euler_characteristic())

    def reference_metric_torch(
        self,
        Z: torch.Tensor,
        J: torch.Tensor | None = None,
        *,
        flat_det: bool = True,
        b_elim: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Return reference tangent fiber metric ``H_0 (n, 3, 3)`` in the local holomorphic frame ``J``.

        For Calabi-Yau ``CICY`` manifolds (``c_1(TX) = 0``), setting ``flat_det=True`` scales
        ``H_0`` by ``(|Omega_{123}|^2 / det H_0)^{1/3}`` so ``det H_0 = |Omega_{123}|^2`` is
        exact-pluriharmonic (``Tr F(H_0) == 0`` identically, matching ``det g_CY`` up to a constant!).
        """
        assert J is not None, "TangentBundle requires local holomorphic Jacobian J"
        if self.base_metric_fn is not None:
            H = self.base_metric_fn(Z, J)
        else:
            G_fs = fs_G_torch(Z, self.cy.blocks, self.t)
            H = pullback_torch(G_fs, J)
        if flat_det and isinstance(self.cy, CICY):
            # Compute exact |det(dP_b)|^{-2} = |Omega_{123}|^2 in the exact chart (patch, b_elim)!
            Z_np = Z.detach().cpu().numpy()
            _, dP = self.cy.eval(Z_np, deriv=True)  # (n, K, nh)
            if b_elim is None:
                # Infer eliminated columns from J: local columns have J[m, a] = delta_{m, loc[a]}
                # Simpler: pick K columns with largest |det dP_b| among non-patch cols (or exact supplied b_elim)
                n = len(Z_np)
                is_unit_col = np.isclose(np.abs(J.detach().cpu().numpy()).sum(axis=2), 1.0, atol=1e-10)
                is_one_entry = np.any(np.isclose(J.detach().cpu().numpy(), 1.0, atol=1e-10), axis=2)
                loc_mask = is_unit_col & is_one_entry
                non_zero_row = np.linalg.norm(J.detach().cpu().numpy(), axis=2) > 1e-12
                b_mask = non_zero_row & ~loc_mask
                b_elim = np.nonzero(b_mask)[1].reshape(n, self.cy.K)
            dPb = np.take_along_axis(dP, b_elim[:, None, :].repeat(self.cy.K, 1), axis=2)
            det_dPb2 = np.abs(np.linalg.det(dPb)) ** 2  # (n,)
            det_dPb2_t = torch.from_numpy(det_dPb2).to(device=Z.device, dtype=torch.float64)
            det_H = torch.real(torch.linalg.det(H)).clamp(min=1e-300)
            # det(H_flat) = 1 / |det dP_b|^2 = |Omega_{123}|^2 => scale = (|det dP_b|^2 * det H)^{-1/3}
            scale = (det_dPb2_t * det_H).clamp(min=1e-300) ** (-1.0 / 3.0)
            H = H * scale[:, None, None]
        return H


# ----------------------------------------------------------------------------
# 3. Monad Bundles: 0 -> V -> B -f-> C -> 0
# ----------------------------------------------------------------------------


class MonadBundle(VectorBundle):
    """Holomorphic monad bundle ``0 -> V -> B -f-> C -> 0`` on any ``CICY``.

    Here ``B = sum_{i=1}^{r_B} O(b_i)`` and ``C = sum_{j=1}^{r_C} O(c_j)`` with
    ``rank(V) = r_B - r_C`` and polynomial map ``f_{ji}(Z) in H^0(A, O(c_j - b_i))``.

    In any local affine patch, choosing ``r_C`` pivot columns ``piv`` maximizing
    ``|det f_{:, piv}|`` yields an exact **holomorphic** kernel frame
    ``K(Z) in C^{r_B x r}`` satisfying ``f(Z) K(Z) = 0`` identically, so any ambient
    Hermitian metric ``G_B`` on ``B`` induces the strictly HPD fiber metric
    ``H_V(Z) = K(Z)^dagger G_B(Z) K(Z)`` with exact Gauss-Codazzi curvature.
    """

    def __init__(
        self,
        cy: CICY,
        B_charges: Sequence[Sequence[int]],
        C_charges: Sequence[Sequence[int]],
        map_coeffs: dict[tuple[int, int], np.ndarray] | None = None,
        *,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        self.B_charges = np.asarray(B_charges, dtype=int)
        self.C_charges = np.asarray(C_charges, dtype=int)
        assert self.B_charges.ndim == 2 and self.C_charges.ndim == 2
        assert self.B_charges.shape[1] == cy.F and self.C_charges.shape[1] == cy.F
        self.r_B = int(self.B_charges.shape[0])
        self.r_C = int(self.C_charges.shape[0])
        rank = self.r_B - self.r_C
        assert rank >= 1, f"Monad must have r_B > r_C, got {self.r_B} <= {self.r_C}"
        super().__init__(cy, rank=rank, name=name or f"Monad(r={rank} on {cy.name})")

        rng = np.random.default_rng(seed)
        self.map_E: dict[tuple[int, int], np.ndarray] = {}
        self.map_c: dict[tuple[int, int], np.ndarray] = {}
        for j in range(self.r_C):
            for i in range(self.r_B):
                deg = self.C_charges[j] - self.B_charges[i]
                if np.all(deg >= 0):
                    E = multidegree_monomials(cy.ambient, deg.tolist())
                    self.map_E[(j, i)] = E
                    if map_coeffs is not None and (j, i) in map_coeffs:
                        c_ji = np.asarray(map_coeffs[(j, i)], dtype=complex)
                        assert len(c_ji) == len(E)
                    else:
                        c_ji = (rng.normal(size=len(E)) + 1j * rng.normal(size=len(E))) / np.sqrt(2.0 * len(E))
                    self.map_c[(j, i)] = c_ji
        self._torch_map_cache: dict[tuple[torch.device, torch.dtype], dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]] = {}

    # -- Exact Topology --------------------------------------------------------

    def c1(self) -> np.ndarray:
        return (self.B_charges.sum(axis=0) - self.C_charges.sum(axis=0)).astype(float)

    def c2_dot_J(self) -> np.ndarray:
        kap = self._intersection_tensor()
        c1_v = self.c1()
        # ch_2(V) = 1/2 (sum b_i^2 - sum c_j^2)
        ch2 = 0.5 * (
            np.einsum("if,ig->fg", self.B_charges, self.B_charges)
            - np.einsum("jf,jg->fg", self.C_charges, self.C_charges)
        )
        c2_mat = 0.5 * np.outer(c1_v, c1_v) - ch2
        return np.einsum("gh,fgh->f", c2_mat, kap)

    def c3(self) -> float:
        kap = self._intersection_tensor()
        c1_v = self.c1()
        ch2 = 0.5 * (
            np.einsum("if,ig->fg", self.B_charges, self.B_charges)
            - np.einsum("jf,jg->fg", self.C_charges, self.C_charges)
        )
        ch3 = (
            float(np.einsum("if,ig,ih,fgh->", self.B_charges, self.B_charges, self.B_charges, kap))
            - float(np.einsum("jf,jg,jh,fgh->", self.C_charges, self.C_charges, self.C_charges, kap))
        ) / 6.0
        # c_3 = 2 ch_3 + c_1 ch_2 - (1/6) c_1^3  (Wait: verify! ch_3 = 1/6 (c_1^3 - 3 c_1 c_2 + 3 c_3)
        # => c_3 = 2 ch_3 + c_1 c_2 - 1/3 c_1^3 = 2 ch_3 + c_1 (1/2 c_1^2 - ch_2) - 1/3 c_1^3 = 2 ch_3 - c_1 ch_2 + 1/6 c_1^3!)
        c1_ch2 = float(np.einsum("f,gh,fgh->", c1_v, ch2, kap))
        c1_cubed = float(np.einsum("f,g,h,fgh->", c1_v, c1_v, c1_v, kap))
        return 2.0 * ch3 - c1_ch2 + c1_cubed / 6.0

    def hoppe_stability_check(self) -> dict[str, Any]:
        """Basic Hoppe stability criterion check for ``h^{1,1}=1`` positive monads (all ``b_i, c_j > 0``).

        For ``c_1(V) = 0`` on a Picard-rank-1 CY, a monad ``0 -> V -> B -> C -> 0`` with all
        ``b_i > 0`` and ``c_j > 0`` is automatically slope-stable when ``H^0(X, Lambda^p V) = 0``
        for ``1 <= p <= rk(V) - 1`` (satisfied whenever ``min(b_i) >= 1`` and ``c_j >= max(b_i) + 1``
        for standard positive monads like ``O(1)^4 -> O(4)`` and ``O(1)^5 -> O(5)``).
        """
        c1_zero = bool(np.allclose(self.c1(), 0.0))
        all_pos = bool(np.all(self.B_charges > 0) and np.all(self.C_charges > 0))
        strict_gap = bool(np.all(self.C_charges.min(axis=0) > self.B_charges.max(axis=0)))
        if self.cy.F == 1 and c1_zero and all_pos and strict_gap:
            # Verify via exact sequence that H^0(X, V) = 0 and H^0(X, V^*) = 0 for rk=3,4 positive monads
            # Note: H^0(X, B) -> H^0(X, C) is injective on generic maps only when dim H^0(B) <= dim H^0(C),
            # wait: for V = ker(B -> C), V^* = coker(C^* -> B^*) has H^0(V^*) = 0 since B^* has all negative degrees!
            # And for rk=3, Lambda^2 V = V^* (since det V = O), so H^0(Lambda^2 V) = H^0(V^*) = 0 automatically!
            # For H^0(V) = ker(H^0(B) -> H^0(C)): check dimension bound dim H^0(B) <= dim H^0(C)!
            n0 = self.cy.ambient[0]
            from math import comb

            h0_B = sum(comb(int(b[0]) + n0, n0) for b in self.B_charges)
            h0_C = sum(comb(int(c[0]) + n0, n0) for c in self.C_charges)
            h0_V_generic_zero = h0_B <= h0_C
            return dict(
                applicable=True,
                c1_zero=c1_zero,
                h0_B=h0_B,
                h0_C=h0_C,
                hoppe_sufficient=bool(h0_V_generic_zero and self.rank <= 4),
            )
        return dict(applicable=False, c1_zero=c1_zero, hoppe_sufficient=None)

    # -- Polynomial Map & Exact Holomorphic Kernel Frame -----------------------

    def _get_torch_map(
        self, device: torch.device, dtype: torch.dtype
    ) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
        key = (device, dtype)
        if key not in self._torch_map_cache:
            self._torch_map_cache[key] = {
                ji: (
                    torch.from_numpy(self.map_E[ji]).to(device=device, dtype=torch.long),
                    torch.from_numpy(self.map_c[ji]).to(device=device, dtype=dtype),
                )
                for ji in self.map_E
            }
        return self._torch_map_cache[key]

    def eval_map(self, Z: np.ndarray) -> np.ndarray:
        """Evaluate polynomial monad map ``f(Z)`` of shape ``(n, r_C, r_B)`` in NumPy."""
        n = len(Z)
        F = np.zeros((n, self.r_C, self.r_B), dtype=complex)
        for (j, i), E in self.map_E.items():
            F[:, j, i] = eval_monomials(Z, E, deriv=False) @ self.map_c[(j, i)]
        return F

    def eval_map_torch(self, Z: torch.Tensor) -> torch.Tensor:
        """Evaluate polynomial monad map ``f(Z)`` of shape ``(n, r_C, r_B)`` in PyTorch."""
        n = Z.shape[0]
        cache = self._get_torch_map(Z.device, Z.dtype)
        F = torch.zeros((n, self.r_C, self.r_B), dtype=Z.dtype, device=Z.device)
        for (j, i), (E_t, c_t) in cache.items():
            S = eval_monomials_torch(Z, E_t, deriv=False)
            F[:, j, i] = S @ c_t
        return F

    def check_exactness(self, Z: np.ndarray) -> dict[str, Any]:
        """Verify that ``f(Z)`` is everywhere surjective (full rank ``r_C``) on sampled points."""
        F = self.eval_map(Z)
        # Scale-normalize rows by ambient norms so singular values are gauge-independent
        r2 = np.stack([np.sum(np.abs(Z[:, blk]) ** 2, axis=1) for blk in self.cy.blocks], axis=1)
        b_norm = np.prod(r2[:, None, :] ** (-0.5 * self.B_charges[None, :, :]), axis=2)  # (n, r_B)
        c_norm = np.prod(r2[:, None, :] ** (+0.5 * self.C_charges[None, :, :]), axis=2)  # (n, r_C)
        # Wait: f_{ji} has degree c_j - b_i, so dividing by |Z|^{c_j - b_i} = |Z|^{-c_j} * |Z|^{+b_i} makes it scale-invariant!
        F_norm = F * (c_norm[:, :, None] ** -1) * (b_norm[:, None, :] ** -1)
        svals = np.linalg.svd(F_norm, compute_uv=False)  # (n, r_C)
        min_sv = float(svals[:, -1].min())
        max_cond = float((svals[:, 0] / np.maximum(svals[:, -1], 1e-30)).max())
        return dict(
            min_singular_value=min_sv,
            max_condition_number=max_cond,
            is_exact=bool(min_sv > 1e-6),
        )

    def choose_pivots(self, Z: torch.Tensor, rank_choice: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Select optimal ``r_C`` pivot columns and ``r`` free columns per point maximizing ``|det f_piv|``."""
        F = self.eval_map_torch(Z)  # (n, r_C, r_B)
        n = Z.shape[0]
        combos = list(itertools.combinations(range(self.r_B), self.r_C))
        if self.r_C == 1:
            # Fast path for r_C = 1 (single line bundle C): largest |f_{0, i}|
            order = torch.argsort(-torch.abs(F[:, 0, :]), dim=1)
            piv = order[:, rank_choice : rank_choice + 1]  # (n, 1)
        else:
            dets = []
            for cols in combos:
                sub = F[:, :, list(cols)]
                dets.append(torch.abs(torch.linalg.det(sub)))
            det_stack = torch.stack(dets, dim=1)  # (n, n_combos)
            best_c = torch.argsort(-det_stack, dim=1)[:, rank_choice]  # (n,)
            combos_t = torch.tensor(combos, dtype=torch.long, device=Z.device)
            piv = combos_t[best_c]  # (n, r_C)

        mask = torch.ones((n, self.r_B), dtype=torch.bool, device=Z.device)
        mask.scatter_(1, piv, False)
        free = torch.nonzero(mask, as_tuple=False)[:, 1].reshape(n, self.rank)
        return piv, free

    def holomorphic_kernel_frame_torch(
        self,
        Z: torch.Tensor,
        piv: torch.Tensor | None = None,
        free: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact holomorphic kernel frame ``K(Z) (n, r_B, r)`` satisfying ``f(Z) K(Z) = 0``."""
        if piv is None or free is None:
            piv, free = self.choose_pivots(Z)
        F = self.eval_map_torch(Z)  # (n, r_C, r_B)
        n = Z.shape[0]
        idx = torch.arange(n, device=Z.device)

        F_piv = F[idx[:, None, None], torch.arange(self.r_C, device=Z.device)[None, :, None], piv[:, None, :]]  # (n, r_C, r_C)
        F_free = F[idx[:, None, None], torch.arange(self.r_C, device=Z.device)[None, :, None], free[:, None, :]]  # (n, r_C, r)
        if self.r_C == 1:
            sol = -F_free / F_piv  # (n, 1, r)
        else:
            sol = -torch.linalg.solve(F_piv, F_free)  # (n, r_C, r)

        K = torch.zeros((n, self.r_B, self.rank), dtype=Z.dtype, device=Z.device)
        K[idx[:, None], free, torch.arange(self.rank, device=Z.device)[None, :]] = 1.0
        K[idx[:, None, None], piv[:, :, None], torch.arange(self.rank, device=Z.device)[None, None, :]] = sol
        return K, piv, free

    def ambient_metric_torch(self, Z: torch.Tensor) -> torch.Tensor:
        """Diagonal FS Hermitian fiber metric ``G_{B,0}(Z)`` of shape ``(n, r_B, r_B)`` on ``B``."""
        n = Z.shape[0]
        r2 = torch.stack(
            [(Z[:, blk].real ** 2 + Z[:, blk].imag ** 2).sum(dim=1).clamp(min=1e-30) for blk in self.cy.blocks],
            dim=1,
        )
        log_r2 = torch.log(r2)
        B_t = torch.from_numpy(self.B_charges.astype(np.float64)).to(device=Z.device, dtype=log_r2.dtype)
        diag = torch.exp(-(log_r2 @ B_t.T))  # (n, r_B)
        G_B = torch.zeros((n, self.r_B, self.r_B), dtype=Z.dtype, device=Z.device)
        idx = torch.arange(self.r_B, device=Z.device)
        G_B[:, idx, idx] = diag.to(Z.dtype)
        return G_B

    def reference_metric_torch(
        self,
        Z: torch.Tensor,
        J: torch.Tensor | None = None,
        *,
        piv: torch.Tensor | None = None,
        free: torch.Tensor | None = None,
        flat_det: bool = True,
    ) -> torch.Tensor:
        """Induced subbundle Hermitian fiber metric ``H_{V,0}(Z) = K(Z)^T G_{B,0}(Z) K(Z)^*``.

        When ``flat_det=True`` and ``c_1(V) = 0``, normalizes by the global gauge-invariant
        scalar ``(|det f_piv(Z)|^2 det H_raw)^{-1/r}`` so that ``det H_{V,0} = |det f_piv|^{-2}``
        is strictly pluriharmonic (``Tr F(H_{V,0}) == 0`` identically everywhere on ``X``!).
        """
        del J
        if piv is None or free is None:
            piv, free = self.choose_pivots(Z)
        K, piv, free = self.holomorphic_kernel_frame_torch(Z, piv=piv, free=free)
        G_B = self.ambient_metric_torch(Z)
        H = K.transpose(1, 2) @ G_B @ K.conj()
        if flat_det and np.allclose(self.c1(), 0.0):
            F = self.eval_map_torch(Z)
            n = Z.shape[0]
            idx = torch.arange(n, device=Z.device)
            F_piv = F[idx[:, None, None], torch.arange(self.r_C, device=Z.device)[None, :, None], piv[:, None, :]]
            det_fpiv2 = (
                (F_piv[:, 0, 0].real ** 2 + F_piv[:, 0, 0].imag ** 2)
                if self.r_C == 1
                else (torch.abs(torch.linalg.det(F_piv)) ** 2)
            )
            det_H = torch.real(torch.linalg.det(H)).clamp(min=1e-300)
            # Scalar factor (|det f_piv|^2 * det H)^{-1/r} is globally (C^*)^{h11}-invariant!
            scale = (det_fpiv2 * det_H).clamp(min=1e-300) ** (-1.0 / self.rank)
            H = H * scale[:, None, None]
        return H


# ----------------------------------------------------------------------------
# 4. Non-Split Rank-2 Extension Bundles: 0 -> L_1 -> V -> L_2 -> 0
# ----------------------------------------------------------------------------


class ExtensionBundle(VectorBundle):
    """Non-split holomorphic rank-2 extension ``0 -> L_1 -> V -> L_2 -> 0``.

    Represented in the smooth splitting ``V = L_1 + L_2`` with Dolbeault operator
    ``dbar_V = [[dbar_{L_1}, beta], [0, dbar_{L_2}]]`` where
    ``beta in Omega^{0,1}(X, L_2^* x L_1)`` is a ``dbar``-closed extension class.
    """

    def __init__(
        self,
        cy: CICY,
        L1: Sequence[int],
        L2: Sequence[int],
        beta_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        name: str | None = None,
    ) -> None:
        self.L1 = np.asarray(L1, dtype=int)
        self.L2 = np.asarray(L2, dtype=int)
        assert len(self.L1) == cy.F and len(self.L2) == cy.F
        self.beta_fn = beta_fn
        super().__init__(cy, rank=2, name=name or f"Ext({tuple(self.L1)}, {tuple(self.L2)})")

    def c1(self) -> np.ndarray:
        return (self.L1 + self.L2).astype(float)

    def c2_dot_J(self) -> np.ndarray:
        kap = self._intersection_tensor()
        return np.einsum("g,h,fgh->f", self.L1.astype(float), self.L2.astype(float), kap)

    def c3(self) -> float:
        return 0.0

    def reference_metric_torch(
        self,
        Z: torch.Tensor,
        J: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Diagonal reference metric ``diag(H_0(L_1), H_0(L_2))`` in the smooth splitting."""
        lbs = LineBundleSum(self.cy, [self.L1.tolist(), self.L2.tolist()])
        return lbs.reference_metric_torch(Z, J)

    def diagonal_extension_curvature(
        self,
        geo: Any,
        H1: np.ndarray,
        H2: np.ndarray,
        LF1: np.ndarray,
        LF2: np.ndarray,
        beta: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Evaluate diagonal block of ``Lambda F_V`` for ``H = diag(H_1, H_2)`` with extension class ``beta (n, 3)``.

        By Griffiths-Harris subbundle curvature formula:
          ``Lambda F_{11} = Lambda F_1 + ||beta||^2_{g, H_1/H_2}``
          ``Lambda F_{22} = Lambda F_2 - ||beta||^2_{g, H_1/H_2}``
        where ``||beta||^2_{g, H_1/H_2} = (H_1 / H_2) g^{a bbar} beta_bbar conj(beta_a) >= 0``.
        When ``mu(L_1) < 0 < mu(L_2)``, a non-zero extension shifts the effective slopes toward
        zero, stabilizing ``V`` even though the split sum ``L_1 + L_2`` is unstable!
        """
        # g^{a bbar} = geo.ginv[n, b, a]; ||beta||_g^2 = sum_{a,b} g^{a bbar} conj(beta_a) beta_b
        # Wait: beta is a (0,1)-form beta_{bbar} dzbar^b, so |beta|_g^2 = g^{a bbar} conj(beta_a) beta_b = ginv[b, a] conj(beta_a) beta_b
        beta_norm2 = np.real(np.einsum("nba,na,nb->n", geo.ginv, beta.conj(), beta))
        shift = (H1 / np.maximum(H2, 1e-300)) * beta_norm2
        return dict(
            LF1_eff=LF1 + shift,
            LF2_eff=LF2 - shift,
            extension_shift=shift,
            mu1_eff=float(np.sum(geo.v * (LF1 + shift))),
            mu2_eff=float(np.sum(geo.v * (LF2 - shift))),
        )


# ----------------------------------------------------------------------------
# Canonical Benchmark Monad Constructors
# ----------------------------------------------------------------------------


def quintic_su3_monad(cy: CICY | None = None, seed: int = 0) -> MonadBundle:
    """Canonical ``SU(3)`` monad on the Quintic: ``0 -> V -> O(1)^4 -> O(4) -> 0``.

    Properties: ``rank = 3``, ``c_1 = 0``, ``c_2(V).J = 30 <= c_2(TX).J = 50``,
    ``c_3(V) = -100`` (``N_gen = 50``), Hoppe slope-stable.
    """
    man = fermat_quintic(psi=0.0) if cy is None else cy
    return MonadBundle(
        man,
        B_charges=[[1], [1], [1], [1]],
        C_charges=[[4]],
        seed=seed,
        name="Quintic SU(3) Monad O(1)^4 -> O(4)",
    )


def quintic_su4_monad(cy: CICY | None = None, seed: int = 0) -> MonadBundle:
    """Canonical ``SU(4)`` monad on the Quintic: ``0 -> V -> O(1)^5 -> O(5) -> 0``.

    Properties: ``rank = 4``, ``c_1 = 0``, ``c_2(V).J = 50 = c_2(TX).J``,
    ``c_3(V) = -200`` (``N_gen = 100``), Hoppe slope-stable.
    """
    man = fermat_quintic(psi=0.0) if cy is None else cy
    return MonadBundle(
        man,
        B_charges=[[1], [1], [1], [1], [1]],
        C_charges=[[5]],
        seed=seed,
        name="Quintic SU(4) Monad O(1)^5 -> O(5)",
    )


def quintic_euler_su3_monad(cy: CICY | None = None) -> MonadBundle:
    """Smooth Euler-type ``SU(3)`` monad on the Fermat Quintic: ``0 -> V -> O(1)^5 -> O(2) + O(3) -> 0``.

    Uses the explicit smooth map ``f_0 = (z_0, z_1, z_2, z_3, z_4)`` and
    ``f_1 = (z_0^2, 2 z_1^2, 3 z_2^2, 4 z_3^2, 5 z_4^2)`` (everywhere surjective on the Fermat Quintic).
    Properties: ``rank = 3``, ``c_1 = 0``, ``c_2(V).J = 20 <= 50``, ``c_3(V) = -50`` (``N_gen = 25``).
    """
    man = fermat_quintic(psi=0.0) if cy is None else cy
    E1 = multidegree_monomials([4], [1])
    E2 = multidegree_monomials([4], [2])
    coeffs: dict[tuple[int, int], np.ndarray] = {}
    for i, c_val in enumerate((1.0, 2.0, 3.0, 4.0, 5.0)):
        v1 = np.zeros(len(E1), dtype=complex)
        e1 = [0] * 5
        e1[i] = 1
        v1[np.all(E1 == e1, axis=1)] = 1.0
        coeffs[(0, i)] = v1
        v2 = np.zeros(len(E2), dtype=complex)
        e2 = [0] * 5
        e2[i] = 2
        v2[np.all(E2 == e2, axis=1)] = c_val
        coeffs[(1, i)] = v2
    return MonadBundle(
        man,
        B_charges=[[1]] * 5,
        C_charges=[[2], [3]],
        map_coeffs=coeffs,
        name="Quintic SU(3) Monad O(1)^5 -> O(2)+O(3)",
    )


def bicubic_su3_monad(cy: CICY | None = None, seed: int = 0) -> MonadBundle:
    """Canonical ``SU(3)`` monad on the Bicubic ``(3,3)`` in ``P^2 x P^2``:
    ``0 -> V -> O(1,0)^2 + O(0,1)^2 -> O(2,2) -> 0``.

    Properties: ``rank = 3``, ``c_1 = (0, 0)``, ``c_2(V).J = (15, 15) <= c_2(TX).J = (36, 36)``,
    ``c_3(V) = -48`` (``N_gen = 24``).
    """
    man = bicubic(seed=seed) if cy is None else cy
    return MonadBundle(
        man,
        B_charges=[[1, 0], [1, 0], [0, 1], [0, 1]],
        C_charges=[[2, 2]],
        seed=seed,
        name="Bicubic SU(3) Monad",
    )
