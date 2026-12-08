"""Neural and hybrid Ricci-flat metric architectures (CPU/GPU PyTorch).

Implements the Phase 3 pluggable metric model zoo for both ``CICY`` and ``ToricCY``:
  * :class:`SpectralFeatureMap` — exact ``(C^*)^{h^{1,1}}``-invariant bihomogeneous
    spectral features on products of ``P^n`` and smooth toric varieties.
  * :class:`PhiNetworkMetric` — exact-Kahler-class neural potential
    ``g = g_ref + d dbar phi_theta`` (exact ``d omega = 0`` and ``[omega] = t`` by construction),
    computed via 6D local-coordinate Wirtinger Hessian (independent of ambient dimension ``nh``!).
  * :class:`HybridMetric` — algebraic Kahler ansatz + neural ``d dbar phi_theta`` residual.
  * :class:`DirectMetric` — strictly HPD Cholesky-factorized Hermitian metric network
    ``g = L_ref (I + B_theta)(I + B_theta)^dagger L_ref^dagger``.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from calabio.core.linalg3 import cholesky3x3, det3x3_hermitian
from calabio.core.monomials_torch import eval_monomials_torch
from calabio.geometry.cicy import CICY
from calabio.geometry.toric import ToricCY
from .ansatz import Ansatz, MetricModel, alg_G_factor


# ----------------------------------------------------------------------------
# Exact (C^*)^{h^{1,1}}-invariant bihomogeneous spectral features
# ----------------------------------------------------------------------------


def _enumerate_toric_nef_sections(tcy: ToricCY, max_sections: int = 12) -> list[np.ndarray]:
    """Build base-point-free GLSM-homogeneous section exponent tables for a ``ToricCY``.

    For each elementary basis charge ``e_a`` (or minimal ample sum when a basis class has
    too few sections), enumerates monomials ``E`` satisfying ``E @ Q^T = D``. If a divisor
    has ``>= 2`` sections and is base-point-free, its normalized Gram matrix
    ``s_i conj(s_j) / ||s||^2`` is strictly ``(C^*)^{h^{1,1}}``-invariant and smooth.
    """
    Q = tcy.glsm  # (h11, r)
    h11, r = Q.shape
    section_groups: list[np.ndarray] = []

    # Helper: find non-negative integer exponent vectors e (length r) with Q @ e == deg_vec
    def _find_monomials(deg_vec: np.ndarray, max_deg: int = 6) -> np.ndarray:
        # Use dual-polytope style bounding from anticanonical monomials or direct backtracking
        # First check simple rays: coordinates with Q[:, i] == deg_vec
        sols: list[list[int]] = []
        # Fast search: coordinates with strictly non-negative charges in all rows where deg_vec == 0
        # General small bounded search using column bounds from the dual cone / anticanonical bound
        # Actually, for smooth toric ambients, any effective divisor D <= D_anti has e_i <= max(E_mono[:, i])!
        bounds = np.minimum(tcy.E_mono.max(axis=0), max_deg)
        cur = [0] * r

        def _bt(idx: int, rem: np.ndarray) -> None:
            if len(sols) >= max_sections + 4:
                return
            if idx == r:
                if np.all(rem == 0):
                    sols.append(cur.copy())
                return
            # Quick feasibility check: can remaining columns reach rem?
            q_col = Q[:, idx]
            hi = int(bounds[idx])
            # Tighten hi if all remaining columns in some row a are >= 0 and q_col[a] > 0
            for a in range(h11):
                if q_col[a] > 0 and np.all(Q[a, idx:] >= 0):
                    if rem[a] < 0:
                        return
                    hi = min(hi, int(rem[a] // q_col[a]))
                elif q_col[a] == 0 and np.all(Q[a, idx:] >= 0) and rem[a] < 0:
                    return
            for v in range(hi + 1):
                cur[idx] = v
                _bt(idx + 1, rem - v * q_col)
            cur[idx] = 0

        _bt(0, deg_vec.astype(int))
        return np.array(sols, dtype=int) if sols else np.zeros((0, r), dtype=int)

    def _is_bpf(E_mat: np.ndarray) -> bool:
        if len(E_mat) < 2:
            return False
        return all(np.any(E_mat[:, list(cone)].sum(axis=1) == 0) for cone in tcy.cones)

    def _select_compact_bpf(E_all: np.ndarray) -> np.ndarray:
        if len(E_all) <= max_sections:
            return E_all
        # First guarantee every cone has a non-vanishing monomial (pure powers / corner vertices)
        chosen: list[int] = []
        chosen_set: set[int] = set()
        # Sort by fewest active variables first (pure powers!) then smallest total degree
        scores = (E_all > 0).sum(axis=1) * 1000 + E_all.sum(axis=1)
        order = np.argsort(scores)
        for cone in tcy.cones:
            if any(E_all[idx, list(cone)].sum() == 0 for idx in chosen):
                continue
            for idx in order:
                if E_all[idx, list(cone)].sum() == 0:
                    chosen.append(int(idx))
                    chosen_set.add(int(idx))
                    break
        for idx in order:
            if len(chosen) >= max_sections:
                break
            if int(idx) not in chosen_set:
                chosen.append(int(idx))
                chosen_set.add(int(idx))
        return E_all[chosen]

    for a in range(h11):
        # Search minimal Cartier / base-point-free multiple k * e_a (k=1 for smooth, k=2,3.. for orbifolds!)
        for k_mult in (1, 2, 3, 4):
            deg = np.zeros(h11, dtype=int)
            deg[a] = k_mult
            E_a = _find_monomials(deg, max_deg=max(4, k_mult + 2))
            if _is_bpf(E_a):
                section_groups.append(_select_compact_bpf(E_a))
                break

    # Also check if any ray coordinate is not yet covered by section_groups; if so, add
    # a compact base-point-free subset of anticanonical monomials covering all rays
    covered = np.zeros(r, dtype=bool)
    for E_g in section_groups:
        covered |= np.any(E_g > 0, axis=0)
    if not np.all(covered) or not section_groups:
        section_groups.append(_select_compact_bpf(tcy.E_mono))

    return section_groups


class SpectralFeatureMap(nn.Module):
    """Maps homogeneous coordinates ``Z (n, nh)`` to smooth ``(C^*)^{h^{1,1}}``-invariant real features."""

    def __init__(self, cy: CICY | ToricCY, max_toric_sections: int = 12) -> None:
        super().__init__()
        self.is_toric = isinstance(cy, ToricCY)
        self.nh = cy.nh
        self.blocks: list[slice] = []
        self._uniform_cicy_blocks: tuple[int, int] | None = None

        if not self.is_toric:
            assert isinstance(cy, CICY)
            self.blocks = list(cy.blocks)
            block_sizes = [n + 1 for n in cy.ambient]
            self.out_dim = sum(m * m for m in block_sizes)
            if len(set(block_sizes)) == 1:
                # Vectorized path for uniform products like (P^1)^4 or P^4
                m = block_sizes[0]
                self._uniform_cicy_blocks = (len(block_sizes), m)
                ti, tj = torch.triu_indices(m, m, offset=1)
                self.register_buffer("_tri_i_0", ti)
                self.register_buffer("_tri_j_0", tj)
            else:
                for idx, m in enumerate(block_sizes):
                    ti, tj = torch.triu_indices(m, m, offset=1)
                    self.register_buffer(f"_tri_i_{idx}", ti)
                    self.register_buffer(f"_tri_j_{idx}", tj)
        else:
            assert isinstance(cy, ToricCY)
            tables = _enumerate_toric_nef_sections(cy, max_sections=max_toric_sections)
            self.n_tables = len(tables)
            for idx, E_np in enumerate(tables):
                self.register_buffer(f"E_{idx}", torch.from_numpy(E_np).to(torch.long))
                m = len(E_np)
                ti, tj = torch.triu_indices(m, m, offset=1)
                self.register_buffer(f"_tri_i_{idx}", ti)
                self.register_buffer(f"_tri_j_{idx}", tj)
            self.out_dim = sum(len(E_np) ** 2 for E_np in tables)

    @staticmethod
    def _hermitian_gram_features(
        s: torch.Tensor,
        tri_i: torch.Tensor,
        tri_j: torch.Tensor,
    ) -> torch.Tensor:
        """Given ``s (..., m)`` complex, return ``(..., m^2)`` real entries of ``s_i conj(s_j) / ||s||^2``."""
        m = s.shape[-1]
        r2 = (s.real**2 + s.imag**2).sum(dim=-1, keepdim=True).clamp(min=1e-30)
        G = (s.unsqueeze(-1) * s.conj().unsqueeze(-2)) / r2.unsqueeze(-1)  # (..., m, m)
        diag = G.diagonal(dim1=-2, dim2=-1).real  # (..., m)
        if m == 1:
            return diag
        off = G[..., tri_i, tri_j]  # (..., m*(m-1)/2)
        return torch.cat((diag, off.real, off.imag), dim=-1)

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        """Return real gauge-invariant feature tensor of shape ``(n, out_dim)``."""
        if not self.is_toric:
            if self._uniform_cicy_blocks is not None:
                nb, m = self._uniform_cicy_blocks
                s = Z.reshape(Z.shape[0], nb, m)
                out = self._hermitian_gram_features(s, self._tri_i_0, self._tri_j_0)
                return out.reshape(Z.shape[0], nb * m * m)
            feats = [
                self._hermitian_gram_features(
                    Z[:, blk], getattr(self, f"_tri_i_{idx}"), getattr(self, f"_tri_j_{idx}")
                )
                for idx, blk in enumerate(self.blocks)
            ]
            return torch.cat(feats, dim=1)

        feats = []
        for idx in range(self.n_tables):
            E_t = getattr(self, f"E_{idx}")
            s = eval_monomials_torch(Z, E_t, deriv=False)
            feats.append(
                self._hermitian_gram_features(
                    s, getattr(self, f"_tri_i_{idx}"), getattr(self, f"_tri_j_{idx}")
                )
            )
        return torch.cat(feats, dim=1)


# ----------------------------------------------------------------------------
# Smooth C^infinity activation & residual MLP backbone
# ----------------------------------------------------------------------------


class _SquareAct(nn.Module):
    """Smooth polynomial activation ``x -> x^2`` (popularized in biharmonic CY metric networks)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


def _make_activation(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "square":
        return _SquareAct()
    raise ValueError(f"Unknown smooth activation '{name}'; use 'gelu', 'silu', 'tanh', or 'square'.")


class _SmoothResMLP(nn.Module):
    """Smooth ``C^infinity`` residual MLP with zero-initialized output head."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int = 64,
        depth: int = 3,
        activation: str = "gelu",
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.act = _make_activation(activation)
        self.in_proj = nn.Linear(in_dim, hidden, dtype=dtype, device=device)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden, hidden, dtype=dtype, device=device) for _ in range(max(depth - 1, 0))]
        )
        self.out_proj = nn.Linear(hidden, out_dim, dtype=dtype, device=device)
        # Small non-zero output init breaks hidden-layer symmetry on step 0 while keeping g ~ g_ref HPD
        nn.init.normal_(self.out_proj.weight, std=1e-3)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.in_proj(x))
        for layer in self.layers:
            h = h + self.act(layer(h))
        return self.out_proj(h)


# ----------------------------------------------------------------------------
# 1. Exact-Kahler-Class Neural Phi-Network: g = g_ref + d dbar phi_theta
# ----------------------------------------------------------------------------


def local_wirtinger_hessian(
    phi_fn,
    Z: torch.Tensor,
    J: torch.Tensor,
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute exact pulled-back ``(n, 3, 3)`` complex Hermitian Hessian ``d_a d_bbar phi(Z)``.

    Evaluates ``phi(Z + J @ (xi + i eta))`` at ``xi = eta = 0`` (only 6 real local coordinates
    regardless of ambient dimension ``nh``!). Because ``Z(zeta)`` is holomorphic,
    ``d_a d_bbar Z = 0`` identically, so the 6D local Hessian gives the exact pullback ``J^T (ddbar phi) J^*``.
    """
    n = Z.shape[0]
    real_dtype = Z.real.dtype
    dev = Z.device
    with torch.enable_grad():
        # 6 real local coordinates u = (xi_0, xi_1, xi_2, eta_0, eta_1, eta_2)
        u = torch.zeros((n, 6), dtype=real_dtype, device=dev, requires_grad=True)
        zeta = torch.complex(u[:, :3], u[:, 3:])  # (n, 3)
        Z_loc = Z + torch.einsum("nma,na->nm", J, zeta)  # (n, nh)
        phi_vals = phi_fn(Z_loc)  # (n,)

        # First derivative w.r.t. u (sum over batch since each row is independent!)
        g_u = torch.autograd.grad(
            phi_vals.sum(),
            u,
            create_graph=True,
            retain_graph=True,
        )[0]  # (n, 6)

        # 6 backward passes for the 6 columns of the real 6x6 Hessian
        H_cols = []
        for k in range(6):
            hk = torch.autograd.grad(
                g_u[:, k].sum(),
                u,
                create_graph=create_graph,
                retain_graph=(k < 5) or create_graph,
            )[0]  # (n, 6)
            H_cols.append(hk)
    H = torch.stack(H_cols, dim=2)  # (n, 6, 6)

    H_xx = H[:, :3, :3]
    H_yy = H[:, 3:, 3:]
    H_xy = H[:, :3, 3:]
    H_yx = H[:, 3:, :3]

    # d_a d_bbar phi = 1/4 [ (H_xx + H_yy) + i (H_xy - H_yx) ]
    re_part = 0.25 * (H_xx + H_yy)
    im_part = 0.25 * (H_xy - H_yx)
    return torch.complex(re_part, im_part)


class PhiNetworkMetric(nn.Module):
    """Exact-Kahler-class neural Ricci-flat metric ``g = g_ref(t) + d dbar phi_theta``.

    Guarantees:
      * Exact Kahler closure ``d omega = 0`` identically everywhere.
      * Exact Kahler class ``[omega] = [omega_ref(t)] = t`` identically (since ``phi_theta`` is global).
      * Works seamlessly on both ``CICY`` and ``ToricCY`` manifolds.
    """

    def __init__(
        self,
        cy: CICY | ToricCY,
        hidden: int = 64,
        depth: int = 3,
        activation: str = "square",
        *,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.cy = cy
        dev = torch.device(device)
        self.features = SpectralFeatureMap(cy).to(device=dev)
        self.mlp = _SmoothResMLP(
            in_dim=self.features.out_dim,
            out_dim=1,
            hidden=hidden,
            depth=depth,
            activation=activation,
            dtype=dtype,
            device=dev,
        )

    @property
    def device(self) -> torch.device:
        return self.mlp.out_proj.weight.device

    @property
    def param_dtype(self) -> torch.dtype:
        return self.mlp.out_proj.weight.dtype

    def phi(self, Z: torch.Tensor) -> torch.Tensor:
        """Evaluate global scalar Kahler potential correction ``phi_theta(Z)`` of shape ``(n,)``."""
        x = self.features(Z)
        if x.dtype != self.param_dtype:
            x = x.to(self.param_dtype)
        return self.mlp(x).squeeze(-1)

    def metric_pullback(
        self,
        Z: torch.Tensor,
        J: torch.Tensor,
        g_ref: torch.Tensor,
        create_graph: bool = True,
    ) -> torch.Tensor:
        """Return pulled-back Hermitian metric ``g (n, 3, 3)`` in ``complex128``."""
        work_complex = torch.complex64 if self.param_dtype == torch.float32 else torch.complex128
        Z_w = Z.to(work_complex)
        J_w = J.to(work_complex)
        dd_phi = local_wirtinger_hessian(self.phi, Z_w, J_w, create_graph=create_graph)
        return g_ref.to(torch.complex128) + dd_phi.to(torch.complex128)


# ----------------------------------------------------------------------------
# 2. Hybrid Algebraic + Neural Metric: g = g_alg(A, theta) + d dbar phi_NN
# ----------------------------------------------------------------------------


class HybridMetric(nn.Module):
    """Combines global algebraic Kahler potential ``MetricModel`` with neural ``d dbar phi_NN`` residual."""

    def __init__(
        self,
        ans: Ansatz,
        hidden: int = 48,
        depth: int = 3,
        activation: str = "square",
        theta0: float = 0.9,
        *,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.alg = MetricModel(ans, theta0=theta0, device=device)
        self.phi_net = PhiNetworkMetric(
            ans.cy,
            hidden=hidden,
            depth=depth,
            activation=activation,
            dtype=dtype,
            device=device,
        )

    @property
    def device(self) -> torch.device:
        return self.alg.device

    def metric_pullback_from_chunk(
        self,
        ch: dict[str, Any],
        t: Sequence[float],
        create_graph: bool = True,
    ) -> torch.Tensor:
        """Compute ``g = J^T G_alg J^* + d dbar phi_NN`` directly on a ``MetricDataset`` chunk."""
        G_alg = self.alg.G(ch, t)
        g_alg = ch["J"].transpose(1, 2) @ G_alg @ ch["J"].conj()
        return self.phi_net.metric_pullback(ch["Z_t"], ch["J"], g_alg, create_graph=create_graph)

    def metric_pullback(
        self,
        Z: torch.Tensor,
        J: torch.Tensor,
        t: Sequence[float],
        create_graph: bool = True,
    ) -> torch.Tensor:
        """Evaluate ``g = g_alg(Z) + d dbar phi_NN(Z)`` on arbitrary points ``(Z, J)``."""
        As = self.alg.As()
        cs = self.alg.ans.coeffs(t, self.alg.theta())
        G_alg: torch.Tensor | int = 0
        for c, A, p in zip(cs, As, self.alg.ans.pieces):
            S, Dt = p.eval_torch(Z)
            G_alg = G_alg + c * alg_G_factor(A, S, Dt)
        g_alg = J.transpose(1, 2) @ G_alg @ J.conj()  # type: ignore[operator]
        return self.phi_net.metric_pullback(Z, J, g_alg, create_graph=create_graph)


# ----------------------------------------------------------------------------
# 3. Direct Strictly-HPD Hermitian Metric Network (cymetric-style)
# ----------------------------------------------------------------------------


class DirectMetric(nn.Module):
    """Strictly positive-definite Hermitian metric ``g = L_ref (I + B_theta)(I + B_theta)^dagger L_ref^dagger``.

    Guaranteed Hermitian positive-definite at every point without requiring second-order AD,
    at the cost of not enforcing ``d omega = 0`` identically (monitored by :func:`verify_metric`).
    """

    def __init__(
        self,
        cy: CICY | ToricCY,
        hidden: int = 64,
        depth: int = 3,
        activation: str = "square",
        *,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.cy = cy
        dev = torch.device(device)
        self.features = SpectralFeatureMap(cy).to(device=dev)
        # 18 real outputs -> 3x3 complex matrix B_theta
        self.mlp = _SmoothResMLP(
            in_dim=self.features.out_dim,
            out_dim=18,
            hidden=hidden,
            depth=depth,
            activation=activation,
            dtype=dtype,
            device=dev,
        )

    @property
    def device(self) -> torch.device:
        return self.mlp.out_proj.weight.device

    @property
    def param_dtype(self) -> torch.dtype:
        return self.mlp.out_proj.weight.dtype

    def metric_pullback(
        self,
        Z: torch.Tensor,
        J: torch.Tensor,
        g_ref: torch.Tensor,
        create_graph: bool = True,
    ) -> torch.Tensor:
        del J, create_graph
        x = self.features(Z)
        if x.dtype != self.param_dtype:
            x = x.to(self.param_dtype)
        raw = self.mlp(x).to(torch.float64)  # (n, 18)
        B = torch.complex(raw[:, :9].reshape(-1, 3, 3), raw[:, 9:].reshape(-1, 3, 3))
        eye = torch.eye(3, dtype=torch.complex128, device=Z.device)[None]
        M = eye + B
        L_ref = cholesky3x3(g_ref.to(torch.complex128))
        LM = L_ref @ M
        return LM @ LM.conj().transpose(1, 2)
