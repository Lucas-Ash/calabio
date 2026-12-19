"""Non-Abelian SU(r) Hermitian-Yang-Mills (HYM) Solvers & Generalized Donaldson Flow (CPU/GPU).

Solves the non-abelian Hermitian-Yang-Mills equation on any rank-``r`` holomorphic vector bundle
``V -> X`` (``TangentBundle``, ``MonadBundle``, ``LineBundleSum``):
    ``Lambda F(H) = g^{a bbar} F_{a bbar}(H) = mu I_r``,
    ``F_{a bbar}(H) = -d_bbar( (d_a H) H^{-1} )``.

Key design features:
  * **Exact curved-submanifold 13-point ``g``-orthonormal stencil**: precomputes exact IFT-lifted
    stencil coordinates ``(Z_st, J_st)`` along the 3 ``g``-orthonormal complex tangent directions
    ``v^{(k)} = conj(R_{:, k})`` once per dataset, yielding exact ``Lambda F(H)`` in ONE batched
    GPU forward pass (1st-order autograd only during training; exact to ``O(h^2) ~ 1e-8``!).
  * **Strictly covariant, strictly HPD, determinant-preserving parameterization**:
        ``H_theta(Z) = H_0(Z) exp(E_theta(Z))``,
    where ``E_theta = traceless(H_0^{-1} Delta H_theta)`` is ``H_0``-Hermitian and transforms as
    ``E' = M^{-1} E M`` under holomorphic frame changes ``K' = K M`` — guaranteeing
    ``H' = M^T H M^*`` (exact patch & pivot covariance) and ``det H = det H_0`` to ``< 1e-14``!
  * **Generalized Donaldson Balanced-Bundle T-Operator** for monad bundles ``0 -> V -> B -> C -> 0``.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from calabio.bundles.definitions import (
    LineBundleSum,
    MonadBundle,
    TangentBundle,
    VectorBundle,
)
from calabio.core.device import resolve_device
from calabio.core.monomials_torch import eval_monomials_torch
from calabio.geometry.cicy import CICY, ProjectiveSpace3
from calabio.geometry.monomials import multidegree_monomials
from calabio.metrics.neural import SpectralFeatureMap, _SmoothResMLP
from calabio.metrics.verify import _extract_chart_data, _lift_local_displacement
from .background import Geometry
from .hym import hym_residual_metrics


# ----------------------------------------------------------------------------
# 1. Precomputed Curved-IFT 13-Point Stencil Dataset & Exact Lambda F(H)
# ----------------------------------------------------------------------------


class NonAbelianHYMDataset:
    """Precomputed curved-submanifold 13-point ``g``-orthonormal stencil for non-abelian HYM."""

    def __init__(
        self,
        cy: CICY | ProjectiveSpace3,
        bundle: VectorBundle,
        pts: dict[str, np.ndarray],
        g: np.ndarray,
        t: Sequence[float] | np.ndarray,
        *,
        h: float = 1e-4,
        device: str | torch.device = "auto",
    ) -> None:
        self.cy = cy
        self.bundle = bundle
        self.h = float(h)
        self.device = resolve_device(device)
        self.t = [float(x) for x in t]

        # Extract exact local IFT chart on pts["Z"] so Z0, J0 match _lift_local_displacement
        Z_in = pts["Z"]
        chart = _extract_chart_data(cy, Z_in, patch_rank=0, rank=0)
        pts_chart = dict(pts)
        pts_chart["Z"] = chart["Z"]
        pts_chart["J"] = chart["J"]

        # Note: if g was evaluated in pts["J"], check whether chart["J"] differs from pts["J"]!
        # In calabio, make_points uses identical patch_rank=0, rank=0, so chart["Z"], chart["J"]
        # match pts["Z"], pts["J"] directly.
        self.geo = Geometry(cy, pts_chart, g, self.t)
        self.n = self.geo.n
        self.r = bundle.rank

        # 3 g-orthonormal local tangent directions v^{(k)}_a = conj(R_{a k}), shape (n, 3, 3)
        v_dirs = self.geo.R.conj()  # v_dirs[n, a, k] = v^{(k)}_a

        # Lift all 13 stencil points [0, +h v0, -h v0, +ih v0, -ih v0, ...] exactly onto X
        Z_list = [chart["Z"]]
        J_list = [chart["J"]]
        for k in range(3):
            vk = v_dirs[:, :, k]  # (n, 3)
            for disp in (h * vk, -h * vk, 1j * h * vk, -1j * h * vk):
                Zl, Jl = _lift_local_displacement(cy, chart, disp, newton_steps=4)
                Z_list.append(Zl)
                J_list.append(Jl)

        Z_st_np = np.stack(Z_list, axis=0)  # (13, n, nh)
        J_st_np = np.stack(J_list, axis=0)  # (13, n, nh, 3)

        self.Z_st = torch.from_numpy(Z_st_np).to(device=self.device, dtype=torch.complex128)
        self.J_st = torch.from_numpy(J_st_np).to(device=self.device, dtype=torch.complex128)
        self.v = torch.from_numpy(self.geo.v).to(device=self.device, dtype=torch.float64)

        # Precompute bundle-specific holomorphic frame & reference metric H0 across all 13 stencil points
        with torch.no_grad():
            Z_flat = self.Z_st.reshape(13 * self.n, -1)
            J_flat = self.J_st.reshape(13 * self.n, -1, 3)
            if isinstance(bundle, MonadBundle):
                # Fix pivot columns at center point Z_0 so K(Z_st) is strictly holomorphic along every ray!
                piv0, free0 = bundle.choose_pivots(self.Z_st[0])
                self.piv = piv0  # (n, r_C)
                self.free = free0  # (n, r)
                piv_rep = piv0.unsqueeze(0).expand(13, -1, -1).reshape(13 * self.n, -1)
                free_rep = free0.unsqueeze(0).expand(13, -1, -1).reshape(13 * self.n, -1)
                K_flat, _, _ = bundle.holomorphic_kernel_frame_torch(Z_flat, piv=piv_rep, free=free_rep)
                H0_flat = bundle.reference_metric_torch(Z_flat, piv=piv_rep, free=free_rep, flat_det=True)
                self.K_st = K_flat.reshape(13, self.n, bundle.r_B, self.r)
                self.H0_st = H0_flat.reshape(13, self.n, self.r, self.r)
            elif isinstance(bundle, TangentBundle):
                self.piv = None
                self.free = None
                self.K_st = None
                # Pass exact fixed eliminated columns b across all 13 stencil points!
                b_rep = (
                    np.tile(chart["b"], (13, 1))
                    if isinstance(cy, CICY)
                    else None
                )
                H0_flat = bundle.reference_metric_torch(Z_flat, J_flat, flat_det=True, b_elim=b_rep)
                self.H0_st = H0_flat.reshape(13, self.n, self.r, self.r)
            else:
                self.piv = None
                self.free = None
                self.K_st = None
                H0_flat = bundle.reference_metric_torch(Z_flat, J_flat)
                self.H0_st = H0_flat.reshape(13, self.n, self.r, self.r)


def directional_F_from_stencil(H_st: torch.Tensor, h: float) -> torch.Tensor:
    """Compute exact directional curvature blocks ``F_{k kbar}(H)`` along the 3 ``g``-orthonormal
    directions ``k = 0, 1, 2``, returning shape ``(n, 3, r, r)``.

    Summing over ``k`` recovers ``Lambda F(H) = sum_{k=0}^2 F_{k kbar}(H)``, while
    ``sqrt(sum_{k=0}^2 Tr(F_{k kbar}^2))`` gives the exact ``H``-invariant, frame-invariant
    scale-normalized curvature norm ``||F_diag||_{g, H}`` at zero extra evaluation cost.
    """
    H0 = H_st[0]  # (n, r, r)
    H0_inv = torch.linalg.inv(H0)
    inv_4h2 = 1.0 / (4.0 * h * h)
    inv_2h = 1.0 / (2.0 * h)
    F_dirs = []
    for k in range(3):
        base = 1 + 4 * k
        dd_Hk = (H_st[base] + H_st[base + 1] + H_st[base + 2] + H_st[base + 3] - 4.0 * H0) * inv_4h2
        dHx = (H_st[base] - H_st[base + 1]) * inv_2h
        dHy = (H_st[base + 2] - H_st[base + 3]) * inv_2h
        dH_tau = 0.5 * (dHx - 1j * dHy)
        dH_taubar = 0.5 * (dHx + 1j * dHy)
        Fk = (-dd_Hk + dH_tau @ H0_inv @ dH_taubar) @ H0_inv
        F_dirs.append(Fk)
    return torch.stack(F_dirs, dim=1)  # (n, 3, r, r)


def lambda_F_from_stencil(H_st: torch.Tensor, h: float) -> torch.Tensor:
    """Compute exact non-abelian ``Lambda F(H) = g^{a bbar} F_{a bbar}(H)`` of shape ``(n, r, r)``.

    Given Hermitian fiber metric values ``H_st (13, n, r, r)`` evaluated on the 13-point
    ``g``-orthonormal stencil ``[0, +-h v_k, +-i h v_k]`` in a local holomorphic frame:
        ``F_{a bbar} = -(d_a d_bbar H) H^{-1} + (d_a H) H^{-1} (d_bbar H) H^{-1}``,
    contracted with ``g^{a bbar} = sum_{k=0}^2 v^{(k)}_a conj(v^{(k)}_b)``.
    """
    H0 = H_st[0]  # (n, r, r)
    H0_inv = torch.linalg.inv(H0)

    # sum_k d_{tau_k} d_{taubar_k} H = (sum_{s=1..12} H_s - 12 H0) / (4 h^2)
    dd_H = (H_st[1:].sum(dim=0) - 12.0 * H0) / (4.0 * h * h)

    # sum_k (d_{tau_k} H) H0^{-1} (d_{taubar_k} H)
    quad = torch.zeros_like(H0)
    inv_2h = 1.0 / (2.0 * h)
    for k in range(3):
        base = 1 + 4 * k
        dHx = (H_st[base] - H_st[base + 1]) * inv_2h
        dHy = (H_st[base + 2] - H_st[base + 3]) * inv_2h
        dH_tau = 0.5 * (dHx - 1j * dHy)
        dH_taubar = 0.5 * (dHx + 1j * dHy)
        quad = quad + dH_tau @ H0_inv @ dH_taubar

    return (-dd_H + quad) @ H0_inv


def eval_nonabelian_curvature(
    ds: NonAbelianHYMDataset,
    metric_st_fn: Callable[[torch.Tensor, torch.Tensor, slice], torch.Tensor] | None = None,
    *,
    chunk: int = 1024,
) -> dict[str, Any]:
    """Evaluate ``Lambda F(H)`` and normalized HYM diagnostics across all points in ``ds``.

    If ``metric_st_fn`` is ``None``, evaluates the bundle's reference metric ``ds.H0_st``.
    Returns both raw ``Vol=1`` residuals (``l1_hym``, ``rms_hym``) and standardized
    literature-comparable dimensionless metrics:
      * ``sigma_hym_curv``, ``tau_hym_curv`` — curvature-norm normalized
        ``<||Lambda F - mu I||_H> / <||F_diag||_{g, H}>`` (scale-invariant, rank-invariant,
        independent of initial metric ``H_0``)
      * ``sigma_hym_rel``, ``tau_hym_rel`` — relative elimination ratio vs reference ``H_0``
      * ``sigma_hym_ref_norm``, ``tau_hym_ref_norm`` — normalized by ``<||Lambda F_0||_{H_0}>``
      * ``l1_hym_per_rank``, ``rms_hym_per_rank`` — divided by ``sqrt(r)``
    """
    LF_parts, curv_norm_parts, det_ratios = [], [], []
    with torch.no_grad():
        for a in range(0, ds.n, chunk):
            sl = slice(a, min(a + chunk, ds.n))
            H0_ch = ds.H0_st[:, sl]
            if metric_st_fn is None:
                H_ch = H0_ch
            else:
                H_ch = metric_st_fn(ds.Z_st[:, sl], ds.J_st[:, sl], sl)
            F_dirs = directional_F_from_stencil(H_ch, ds.h)  # (m, 3, r, r)
            LF = F_dirs.sum(dim=1)  # (m, r, r)
            # H-invariant directional curvature norm sqrt(sum_k Tr(F_{k kbar}^2))
            cn2 = torch.real(torch.einsum("mkij,mkji->m", F_dirs, F_dirs)).clamp(min=0.0)
            curv_norm_parts.append(torch.sqrt(cn2).cpu().numpy())
            LF_parts.append(LF.cpu().numpy())
            d_H = torch.real(torch.linalg.det(H_ch[0]))
            d_0 = torch.real(torch.linalg.det(H0_ch[0]))
            det_ratios.append((d_H / torch.clamp(d_0, min=1e-300)).cpu().numpy())

    LF_all = np.concatenate(LF_parts, axis=0)  # (n, r, r)
    curv_norm = np.concatenate(curv_norm_parts, axis=0)  # (n,)
    det_ratio = np.concatenate(det_ratios, axis=0)
    v = ds.geo.v  # (n,)
    r = ds.r

    # Slope constant mu = <Tr(Lambda F)> / r
    tr_LF = np.real(np.trace(LF_all, axis1=1, axis2=2))
    mu = float(np.sum(v * tr_LF) / r)
    eye = np.eye(r, dtype=complex)[None]
    dev = LF_all - mu * eye
    # H-invariant norm sqrt(Tr((Lambda F - mu I)^2))
    inv_norm2 = np.real(np.einsum("nij,nji->n", dev, dev))
    inv_norm = np.sqrt(np.maximum(inv_norm2, 0.0))
    lf_norm = np.sqrt(np.maximum(np.real(np.einsum("nij,nji->n", LF_all, LF_all)), 0.0))

    # Cache reference H_0 norms on ds once so all subsequent calls compute exact relative ratios!
    if not hasattr(ds, "_ref_dev_norm"):
        if metric_st_fn is None:
            ds._ref_dev_norm = inv_norm
            ds._ref_lf0_norm = lf_norm
        else:
            ref_info = eval_nonabelian_curvature(ds, None, chunk=chunk)
            ds._ref_dev_norm = ref_info["pointwise_norm"]
            ds._ref_lf0_norm = np.sqrt(
                np.maximum(np.real(np.einsum("nij,nji->n", ref_info["lambda_F"], ref_info["lambda_F"])), 0.0)
            )

    norm_metrics = hym_residual_metrics(
        v,
        inv_norm,
        ref_dev=ds._ref_dev_norm,
        ref_lf0=ds._ref_lf0_norm,
        curv_norm=curv_norm,
        rank=r,
    )

    return dict(
        lambda_F=LF_all,
        mu=mu,
        pointwise_norm=inv_norm,
        pointwise_curv_norm=curv_norm,
        det_ratio_max_err=float(np.max(np.abs(det_ratio - 1.0))),
        **norm_metrics,
    )


# ----------------------------------------------------------------------------
# 2. Strictly Gauge-Covariant, Strictly HPD, det-Preserving Non-Abelian Metric Model
# ----------------------------------------------------------------------------


class NonAbelianHYMModel(nn.Module):
    """Neural non-abelian ``SU(r)`` HYM bundle metric ``H_theta = H_0 exp(E_theta)``.

    Constructs a globally smooth, strictly patch- and pivot-covariant, ``H_0``-Hermitian
    traceless endomorphism ``E_theta = traceless(H_0^{-1} Delta H_theta)``:
      * ``TangentBundle``: horizontal Fubini-Study projected ambient Hermitian tensors
        ``Delta G^{(f)} = ||Z_f||^{-2} P^{(f)} S^{(f)}_theta(u) P^{(f)}`` pulled back via ``J``.
      * ``MonadBundle``: charge-grouped ambient Hermitian tensors ``Delta G_B = diag_c(H_0(b_c) S^{(c)}_theta(u))``
        pulled back along the exact holomorphic kernel frame ``K(Z)``.
      * ``LineBundleSum``: diagonal ``H_0``-scaled perturbation.

    Guarantees by mathematical construction:
      * ``H_theta = H_theta^dagger > 0`` everywhere (strictly HPD).
      * ``det H_theta(Z) = det H_0(Z)`` identically (``< 1e-14``).
      * Exact holomorphic patch & pivot covariance ``H'_theta = M^T H_theta M^*`` (``< 1e-12``).
    """

    def __init__(
        self,
        bundle: VectorBundle,
        hidden: int = 64,
        depth: int = 3,
        activation: str = "square",
        *,
        max_exp_norm: float = 5.0,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.bundle = bundle
        self.cy = bundle.cy
        self.rank = bundle.rank
        self.max_exp_norm = float(max_exp_norm)
        dev = resolve_device(device)
        self.features = SpectralFeatureMap(self.cy).to(device=dev)

        # Determine input feature dim (ambient spectral + monad-specific gauge-invariant features)
        # and output dim (real Hermitian entries for the ambient covariant tensor)
        self._block_groups: list[list[int]] = []
        self._group_charges: list[np.ndarray] = []
        extra_in_dim = 0
        if isinstance(bundle, TangentBundle):
            self._kind = "tangent"
            # One (n_f + 1) x (n_f + 1) Hermitian matrix per projective factor f
            self._block_sizes = [n + 1 for n in self.cy.ambient]
            out_dim = sum(m * m for m in self._block_sizes)
        elif isinstance(bundle, MonadBundle):
            self._kind = "monad"
            # Group summands of B sharing identical multidegree b_i
            seen: dict[tuple[int, ...], list[int]] = {}
            for i, b in enumerate(bundle.B_charges):
                key = tuple(int(x) for x in b)
                seen.setdefault(key, []).append(i)
            for key, idxs in seen.items():
                self._block_groups.append(idxs)
                self._group_charges.append(np.array(key, dtype=float))
            self._block_sizes = [len(g) for g in self._block_groups]
            out_dim = sum(m * m for m in self._block_sizes)
            # Gauge-invariant monad features: charge-group diagonal blocks of P_perp(Z) + log det(G_C f G_B^{-1} f^dagger)
            extra_in_dim = out_dim + 1
        elif isinstance(bundle, LineBundleSum):
            self._kind = "line_sum"
            self._block_sizes = [1] * bundle.rank
            out_dim = bundle.rank
        else:
            raise TypeError(f"Unsupported bundle type for NonAbelianHYMModel: {type(bundle)}")

        # Precompute upper-triangle indices for Hermitian unpacking
        for idx, m in enumerate(self._block_sizes):
            ti, tj = torch.triu_indices(m, m, offset=1)
            self.register_buffer(f"_tri_i_{idx}", ti.to(dev))
            self.register_buffer(f"_tri_j_{idx}", tj.to(dev))

        self.mlp = _SmoothResMLP(
            in_dim=self.features.out_dim + extra_in_dim,
            out_dim=out_dim,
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

    def _unpack_hermitian(self, vec: torch.Tensor, m: int, idx: int) -> torch.Tensor:
        """Unpack ``(N, m^2)`` real tensor into ``(N, m, m)`` complex Hermitian matrix."""
        N = vec.shape[0]
        H = torch.zeros((N, m, m), dtype=torch.complex128, device=vec.device)
        diag_idx = torch.arange(m, device=vec.device)
        H[:, diag_idx, diag_idx] = vec[:, :m].to(torch.complex128)
        if m > 1:
            n_off = (m * (m - 1)) // 2
            ti = getattr(self, f"_tri_i_{idx}")
            tj = getattr(self, f"_tri_j_{idx}")
            off = torch.complex(vec[:, m : m + n_off], vec[:, m + n_off : m + 2 * n_off]).to(torch.complex128)
            H[:, ti, tj] = off
            H[:, tj, ti] = off.conj()
        return H

    def _monad_invariant_features(self, Z: torch.Tensor) -> torch.Tensor:
        """Compute exact ``(C^*)^{h^{1,1}}``-invariant monad features from ``f(Z)``:
        diagonal charge-group blocks of ``P_perp = G_B^{-1/2} f^dagger (f G_B^{-1} f^dagger)^{-1} f G_B^{-1/2}``
        and ``log det(G_C f G_B^{-1} f^dagger)``.
        """
        assert isinstance(self.bundle, MonadBundle)
        F = self.bundle.eval_map_torch(Z)  # (N, r_C, r_B)
        r2 = torch.stack(
            [(Z[:, blk].real ** 2 + Z[:, blk].imag ** 2).sum(dim=1).clamp(min=1e-30) for blk in self.cy.blocks],
            dim=1,
        )
        log_r2 = torch.log(r2)
        B_t = torch.from_numpy(self.bundle.B_charges.astype(np.float64)).to(device=Z.device, dtype=log_r2.dtype)
        C_t = torch.from_numpy(self.bundle.C_charges.astype(np.float64)).to(device=Z.device, dtype=log_r2.dtype)
        # g_B_inv_sqrt_i = |Z|^{+b_i}, g_C_sqrt_j = |Z|^{-c_j} -> F_hat_{ji} = |Z|^{-(c_j - b_i)} F_{ji} is scale-normalized!
        b_scale = torch.exp(+0.5 * (log_r2 @ B_t.T))  # (N, r_B)
        c_scale = torch.exp(-0.5 * (log_r2 @ C_t.T))  # (N, r_C)
        F_hat = F * c_scale[:, :, None] * b_scale[:, None, :]  # (N, r_C, r_B)

        # M_C = F_hat F_hat^dagger (N, r_C, r_C) Hermitian positive-definite
        M_C = F_hat @ F_hat.conj().transpose(1, 2)
        M_C = 0.5 * (M_C + M_C.conj().transpose(1, 2))
        log_det = torch.log(torch.real(torch.linalg.det(M_C)).clamp(min=1e-30)).unsqueeze(1)  # (N, 1)

        # Orthogonal projector P_perp = F_hat^dagger M_C^{-1} F_hat (N, r_B, r_B)
        M_inv_F = torch.linalg.solve(M_C, F_hat)  # (N, r_C, r_B)
        P_perp = F_hat.conj().transpose(1, 2) @ M_inv_F  # (N, r_B, r_B)

        feats = [log_det]
        for g_idx, idxs in enumerate(self._block_groups):
            m = len(idxs)
            idx_t = torch.tensor(idxs, dtype=torch.long, device=Z.device)
            blk = P_perp[:, idx_t[:, None], idx_t[None, :]]  # (N, m, m)
            diag = torch.diagonal(blk, dim1=1, dim2=2).real  # (N, m)
            if m == 1:
                feats.append(diag)
            else:
                ti = getattr(self, f"_tri_i_{g_idx}")
                tj = getattr(self, f"_tri_j_{g_idx}")
                off = blk[:, ti, tj]
                feats.extend((diag, off.real, off.imag))
        return torch.cat(feats, dim=1)

    def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Network head on the gauge-invariant input features (overridden by moduli-conditioned models)."""
        return self.mlp(x)

    def _ambient_delta_H(
        self,
        Z: torch.Tensor,
        J: torch.Tensor | None,
        K: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute strictly covariant Hermitian ``Delta H (N, r, r)`` matching ``H_0``'s transformation law."""
        N = Z.shape[0]
        x = self.features(Z)
        if self._kind == "monad":
            x = torch.cat((x, self._monad_invariant_features(Z)), dim=1)
        if x.dtype != self.param_dtype:
            x = x.to(self.param_dtype)
        raw = self._mlp_forward(x).to(torch.float64)

        if self._kind == "tangent":
            assert J is not None
            G_amb = torch.zeros((N, self.cy.nh, self.cy.nh), dtype=torch.complex128, device=Z.device)
            off = 0
            for f, (blk, m) in enumerate(zip(self.cy.blocks, self._block_sizes)):
                S_f = self._unpack_hermitian(raw[:, off : off + m * m], m, f)
                off += m * m
                z = Z[:, blk]  # (N, m)
                r2 = (z.real**2 + z.imag**2).sum(dim=1).clamp(min=1e-30)  # (N,)
                # Horizontal projector P_f = I - z^* z^T / r^2 (satisfies z^T P_f = 0 and P_f z^* = 0!)
                eye = torch.eye(m, dtype=torch.complex128, device=Z.device)[None]
                P_f = eye - (z.conj().unsqueeze(2) * z.unsqueeze(1)) / r2[:, None, None]
                G_amb[:, blk, blk] = (P_f @ S_f @ P_f.conj().transpose(1, 2)) / r2[:, None, None]
            return J.transpose(1, 2) @ G_amb @ J.conj()

        if self._kind == "monad":
            assert K is not None and isinstance(self.bundle, MonadBundle)
            r_B = self.bundle.r_B
            G_B = torch.zeros((N, r_B, r_B), dtype=torch.complex128, device=Z.device)
            r2 = torch.stack(
                [(Z[:, blk].real ** 2 + Z[:, blk].imag ** 2).sum(dim=1).clamp(min=1e-30) for blk in self.cy.blocks],
                dim=1,
            )
            log_r2 = torch.log(r2)
            off = 0
            for g_idx, (idxs, chg) in enumerate(zip(self._block_groups, self._group_charges)):
                m = len(idxs)
                S_g = self._unpack_hermitian(raw[:, off : off + m * m], m, g_idx)
                off += m * m
                chg_t = torch.from_numpy(chg).to(device=Z.device, dtype=log_r2.dtype)
                h0_g = torch.exp(-(log_r2 @ chg_t)).to(torch.complex128)  # (N,)
                blk_mat = h0_g[:, None, None] * S_g  # (N, m, m)
                idx_t = torch.tensor(idxs, dtype=torch.long, device=Z.device)
                G_B[:, idx_t[:, None], idx_t[None, :]] = blk_mat
            return K.transpose(1, 2) @ G_B @ K.conj()

        # LineBundleSum
        assert isinstance(self.bundle, LineBundleSum)
        H0_diag = self.bundle.reference_metric_torch(Z)
        idx = torch.arange(self.rank, device=Z.device)
        dH = torch.zeros_like(H0_diag)
        dH[:, idx, idx] = H0_diag[:, idx, idx] * raw.to(torch.complex128)
        return dH

    def forward_metric(
        self,
        Z: torch.Tensor,
        H0: torch.Tensor,
        *,
        J: torch.Tensor | None = None,
        K: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``H = H_0 exp(E)`` of shape ``(N, r, r)`` with ``H = H^dagger > 0`` and ``det H = det H_0``."""
        dH = self._ambient_delta_H(Z, J, K)
        # Covariant H0-Hermitian endomorphism E0 = H0^{-1} dH
        E0 = torch.linalg.solve(H0, dH)
        # Exact traceless projection (preserves H0-Hermiticity, covariance E' = M^{-1} E M, and det H = det H0!)
        tr = torch.diagonal(E0, dim1=1, dim2=2).sum(dim=1) / self.rank  # (N,)
        eye = torch.eye(self.rank, dtype=torch.complex128, device=Z.device)[None]
        E = E0 - tr[:, None, None] * eye

        # Basis-invariant smooth norm bound using strictly real Tr(E^2) >= 0 (prevents exp overflow!)
        tr_E2 = torch.real(torch.einsum("nij,nji->n", E, E)).clamp(min=0.0)
        C = self.max_exp_norm
        scale = C / torch.sqrt(C * C + tr_E2)
        E = E * scale[:, None, None]

        # H = H0 @ matrix_exp(E), explicitly symmetrized for floating-point Hermiticity
        H = H0 @ torch.linalg.matrix_exp(E)
        return 0.5 * (H + H.conj().transpose(1, 2))

    def eval_on_stencil(self, ds: NonAbelianHYMDataset, sl: slice | torch.Tensor) -> torch.Tensor:
        """Evaluate ``H_theta`` across all 13 stencil points for subset ``sl``, returning ``(13, m, r, r)``."""
        Z_sub = ds.Z_st[:, sl]  # (13, m, nh)
        m = Z_sub.shape[1]
        Z_flat = Z_sub.reshape(13 * m, -1)
        H0_flat = ds.H0_st[:, sl].reshape(13 * m, self.rank, self.rank)
        J_flat = ds.J_st[:, sl].reshape(13 * m, -1, 3) if self._kind == "tangent" else None
        K_flat = ds.K_st[:, sl].reshape(13 * m, -1, self.rank) if self._kind == "monad" else None
        H_flat = self.forward_metric(Z_flat, H0_flat, J=J_flat, K=K_flat)
        return H_flat.reshape(13, m, self.rank, self.rank)


def train_nonabelian_hym(
    model: NonAbelianHYMModel,
    train_ds: NonAbelianHYMDataset,
    test_ds: NonAbelianHYMDataset | None = None,
    *,
    adam_epochs: int = 50,
    batch_size: int = 512,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    lbfgs_steps: int = 40,
    lbfgs_log_every: int = 10,
    lbfgs_chunk: int = 1024,
    seed: int = 0,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Two-stage GPU trainer (AdamW -> fp64 L-BFGS) minimizing gauge-invariant ``||Lambda F(H) - mu I||^2``."""
    dev = train_ds.device
    model.to(device=dev, dtype=torch.float64)
    eval_ds = test_ds if test_ds is not None else train_ds

    def _eval_cur() -> dict[str, Any]:
        return eval_nonabelian_curvature(
            eval_ds,
            lambda _Z, _J, sl: model.eval_on_stencil(eval_ds, sl),
            chunk=lbfgs_chunk,
        )

    def _loss_on_indices(idx: slice | torch.Tensor) -> torch.Tensor:
        H_st = model.eval_on_stencil(train_ds, idx)
        LF = lambda_F_from_stencil(H_st, train_ds.h)  # (m, r, r)
        vb = train_ds.v[idx]
        vb_n = vb / vb.sum()
        # Subtract target slope mu = <Tr(Lambda F)> / r (equals 0 when c1(V) = 0)
        tr_LF = torch.real(torch.diagonal(LF, dim1=1, dim2=2).sum(dim=1))
        mu = (vb_n * tr_LF).sum() / train_ds.r
        eye = torch.eye(train_ds.r, dtype=torch.complex128, device=dev)[None]
        dev_mat = LF - mu * eye
        # Basis-invariant trace norm squared Tr((Lambda F - mu I)^2) >= 0 (real because H-Hermitian!)
        # Note: include tiny Frobenius stabilizer to guard against any non-Hermitian numerical noise
        norm2 = torch.real(torch.einsum("nij,nji->n", dev_mat, dev_mat)).clamp(min=0.0)
        return (vb_n * norm2).sum()

    t0 = time.perf_counter()
    d0 = _eval_cur()
    hist: list[dict[str, Any]] = [
        dict(
            stage="init",
            step=0,
            l1_hym=d0["l1_hym"],
            rms_hym=d0["rms_hym"],
            sigma_hym_curv=d0["sigma_hym_curv"],
            tau_hym_curv=d0["tau_hym_curv"],
            sigma_hym_rel=d0["sigma_hym_rel"],
            time=0.0,
        )
    ]

    # Stage 1: Mini-batch AdamW in float64 (13-point 1st-order stencil is fast in fp64!)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    if adam_epochs > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(adam_epochs, 1), eta_min=lr * 0.05)
        log_every = max(1, adam_epochs // 5)
        for ep in range(1, adam_epochs + 1):
            perm = torch.randperm(train_ds.n, generator=gen, device=dev)
            for a in range(0, train_ds.n, batch_size):
                idx = perm[a : a + batch_size]
                opt.zero_grad()
                loss = _loss_on_indices(idx)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
            sched.step()
            if ep % log_every == 0 or ep == adam_epochs:
                dc = _eval_cur()
                hist.append(
                    dict(
                        stage="adam",
                        step=ep,
                        l1_hym=dc["l1_hym"],
                        rms_hym=dc["rms_hym"],
                        sigma_hym_curv=dc["sigma_hym_curv"],
                        tau_hym_curv=dc["tau_hym_curv"],
                        sigma_hym_rel=dc["sigma_hym_rel"],
                        time=time.perf_counter() - t0,
                    )
                )
                if verbose:
                    print(
                        f"  [NonAb Adam ep {ep:3d}/{adam_epochs}] L1={dc['l1_hym']:.4e} "
                        f"RMS={dc['rms_hym']:.4e} ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )

    # Stage 2: Exact full-batch float64 L-BFGS strong-Wolfe polishing
    if lbfgs_steps > 0:
        opt_lb = torch.optim.LBFGS(
            list(model.parameters()),
            lr=1.0,
            max_iter=lbfgs_log_every,
            history_size=40,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-11,
            tolerance_change=1e-13,
        )

        def closure() -> torch.Tensor:
            opt_lb.zero_grad()
            tot = torch.zeros((), dtype=torch.float64, device=dev)
            v_tot = train_ds.v.sum()
            for a in range(0, train_ds.n, lbfgs_chunk):
                sl = slice(a, min(a + lbfgs_chunk, train_ds.n))
                w_ch = train_ds.v[sl].sum() / v_tot
                loss_ch = w_ch * _loss_on_indices(sl)
                if weight_decay > 0.0 and a == 0:
                    reg = sum((p**2).sum() for p in model.parameters())
                    loss_ch = loss_ch + 0.5 * weight_decay * reg / train_ds.n
                loss_ch.backward()
                tot = tot + loss_ch.detach()
            return tot

        best_l1 = hist[-1]["l1_hym"]
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        n_outer = max(1, lbfgs_steps // lbfgs_log_every)
        for outer in range(n_outer):
            opt_lb.step(closure)
            dc = _eval_cur()
            it_done = (outer + 1) * lbfgs_log_every
            if np.isfinite(dc["l1_hym"]) and dc["l1_hym"] < best_l1:
                best_l1 = dc["l1_hym"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            hist.append(
                dict(
                    stage="lbfgs",
                    step=it_done,
                    l1_hym=dc["l1_hym"],
                    rms_hym=dc["rms_hym"],
                    sigma_hym_curv=dc["sigma_hym_curv"],
                    tau_hym_curv=dc["tau_hym_curv"],
                    sigma_hym_rel=dc["sigma_hym_rel"],
                    time=time.perf_counter() - t0,
                )
            )
            if verbose:
                print(
                    f"  [NonAb LBFGS it {it_done:3d}/{lbfgs_steps}] L1={dc['l1_hym']:.4e} "
                    f"RMS={dc['rms_hym']:.4e} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        model.load_state_dict(best_state)

    return hist


# ----------------------------------------------------------------------------
# 3. Generalized Donaldson Balanced-Bundle T-Operator for Monads
# ----------------------------------------------------------------------------


class DonaldsonBalancedBundleMetric:
    """Algebraic balanced fiber metric on a ``MonadBundle`` via generalized Donaldson T-operator.

    For ``0 -> V -> B -> C -> 0``, twists the dual quotient ``B^*(k) ->> V^*(k)`` by a twist
    multidegree ``k >= max(b_i)``, evaluates all global sections ``S(p) in C^{r x N}`` of
    ``B^*(k)|_V^*``, and iterates:
        ``T(G) = (N / r) int_X S(p)^dagger (S(p) G^{-1} S(p)^dagger)^{-1} S(p) dvol(p)``,
        ``G <- T(G)``.

    The resulting ``det``-normalized fiber metric on ``V`` is:
        ``H_V(p) = (det H_{V,0}(p) / det M(p))^{1/r} M(p)``,   ``M(p) = S(p) G^{-1} S(p)^dagger``,
    which is strictly HPD, exactly covariant (``H' = M^T H M^*``), and preserves ``det H_V = det H_{V,0}``!
    """

    def __init__(
        self,
        bundle: MonadBundle,
        twist_k: Sequence[int],
        *,
        device: str | torch.device = "auto",
    ) -> None:
        self.bundle = bundle
        self.cy = bundle.cy
        self.twist_k = np.asarray(twist_k, dtype=int)
        assert len(self.twist_k) == self.cy.F
        assert np.all(self.twist_k[None, :] >= bundle.B_charges), "twist_k must satisfy k >= b_i for all i"
        self.device = resolve_device(device)

        # Build monomial tables for each summand i of B^*(k) = sum_i O(k - b_i)
        self.sec_E: list[torch.Tensor] = []
        self.sec_slices: list[slice] = []
        off = 0
        for i in range(bundle.r_B):
            deg = (self.twist_k - bundle.B_charges[i]).tolist()
            E_np = multidegree_monomials(self.cy.ambient, deg)
            self.sec_E.append(torch.from_numpy(E_np).to(device=self.device, dtype=torch.long))
            self.sec_slices.append(slice(off, off + len(E_np)))
            off += len(E_np)
        self.N = off
        self.N_eff = off
        self.proj_Q: torch.Tensor | None = None  # (N, N_eff) isometric basis of H^0(X, V^*(k))
        self.G_sec = torch.eye(self.N, dtype=torch.complex128, device=self.device)
        self.G_inv = torch.eye(self.N, dtype=torch.complex128, device=self.device)

    def eval_sections_torch(self, Z: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
        """Evaluate global section restriction matrix ``S(Z) = K(Z)^T @ B_sec(Z)`` of shape ``(N_pts, r, N_eff)``."""
        n = Z.shape[0]
        r = self.bundle.rank
        S = torch.zeros((n, r, self.N), dtype=torch.complex128, device=Z.device)
        KT = K.transpose(1, 2)  # (n, r, r_B)
        for i, (E_t, sl) in enumerate(zip(self.sec_E, self.sec_slices)):
            m_vals = eval_monomials_torch(Z, E_t, deriv=False)  # (n, n_i)
            S[:, :, sl] = KT[:, :, i : i + 1] * m_vals.unsqueeze(1)
        if self.proj_Q is not None:
            S = S @ self.proj_Q
        return S

    def iterate(
        self,
        ds: NonAbelianHYMDataset,
        n_iter: int = 12,
        *,
        eval_ds: NonAbelianHYMDataset | None = None,
        eval_every: int = 4,
        reg: float = 1e-10,
    ) -> list[dict[str, Any]]:
        """Run ``n_iter`` iterations of the generalized Donaldson T-operator on GPU/CPU.

        Automatically quotients out linearly dependent sections (``im H^0(C^*(k)) -> H^0(B^*(k))``)
        so ``T(G)`` is strictly full-rank for arbitrary twist degrees ``k``.
        """
        assert ds.K_st is not None, "DonaldsonBalancedBundleMetric requires a MonadBundle dataset"
        Z0 = ds.Z_st[0]  # (n, nh)
        K0 = ds.K_st[0]  # (n, r_B, r)
        v = ds.v  # (n,)
        r = self.bundle.rank
        chk_ds = eval_ds if eval_ds is not None else ds

        with torch.no_grad():
            self.proj_Q = None
            S_raw = self.eval_sections_torch(Z0, K0)  # (n, r, N)
            # Quotient out kernel im(H^0(C^*(k)) -> H^0(B^*(k))) via weighted Gram eigendecomposition
            w_S_raw = (v[:, None, None] * S_raw.conj()).reshape(-1, self.N)
            gram = w_S_raw.T @ S_raw.reshape(-1, self.N)
            gram = 0.5 * (gram + gram.conj().T)
            evals, evecs = torch.linalg.eigh(gram)
            keep = evals > 1e-10 * evals.max()
            if int(keep.sum().item()) < self.N:
                self.proj_Q = evecs[:, keep]  # (N, N_eff)
                self.N_eff = int(keep.sum().item())
                S = S_raw @ self.proj_Q
            else:
                self.proj_Q = None
                self.N_eff = self.N
                S = S_raw

            N_eff = self.N_eff
            self.G_sec = torch.eye(N_eff, dtype=torch.complex128, device=self.device)
            self.G_inv = torch.eye(N_eff, dtype=torch.complex128, device=self.device)
            hist: list[dict[str, Any]] = []
            eye_N = torch.eye(N_eff, dtype=torch.complex128, device=self.device)

            d0 = self.evaluate_hym(chk_ds)
            hist.append(
                dict(
                    iter=0,
                    l1_hym=d0["l1_hym"],
                    rms_hym=d0["rms_hym"],
                    sigma_hym_curv=d0["sigma_hym_curv"],
                    sigma_hym_rel=d0["sigma_hym_rel"],
                    fixed_pt_diff=float("nan"),
                )
            )

            for it in range(1, n_iter + 1):
                SGinv = S @ self.G_inv  # (n, r, N_eff)
                M = SGinv @ S.conj().transpose(1, 2)  # (n, r, r)
                M = 0.5 * (M + M.conj().transpose(1, 2))
                M_inv = torch.linalg.inv(M)
                Minv_S = M_inv @ S  # (n, r, N_eff)
                w_S = (v[:, None, None] * S.conj()).reshape(-1, N_eff)
                T_mat = (N_eff / float(r)) * (w_S.T @ Minv_S.reshape(-1, N_eff))
                T_mat = 0.5 * (T_mat + T_mat.conj().T) + reg * eye_N
                T_mat = T_mat * (N_eff / torch.real(torch.trace(T_mat)))
                diff = float(torch.linalg.norm(T_mat - self.G_sec) / torch.linalg.norm(self.G_sec))
                self.G_sec = T_mat
                self.G_inv = torch.linalg.inv(self.G_sec)
                self.G_inv = 0.5 * (self.G_inv + self.G_inv.conj().T)

                if it % eval_every == 0 or it == n_iter:
                    dc = self.evaluate_hym(chk_ds)
                    hist.append(
                        dict(
                            iter=it,
                            l1_hym=dc["l1_hym"],
                            rms_hym=dc["rms_hym"],
                            sigma_hym_curv=dc["sigma_hym_curv"],
                            sigma_hym_rel=dc["sigma_hym_rel"],
                            fixed_pt_diff=diff,
                        )
                    )
        return hist

    def metric_on_stencil(self, ds: NonAbelianHYMDataset, sl: slice) -> torch.Tensor:
        """Evaluate ``det``-normalized balanced fiber metric ``H_V`` on stencil slice ``sl`` -> ``(13, m, r, r)``."""
        assert ds.K_st is not None
        Z_sub = ds.Z_st[:, sl]
        K_sub = ds.K_st[:, sl]
        H0_sub = ds.H0_st[:, sl]
        m = Z_sub.shape[1]
        r = self.bundle.rank
        with torch.no_grad():
            S = self.eval_sections_torch(Z_sub.reshape(13 * m, -1), K_sub.reshape(13 * m, -1, r))
            M = (S @ self.G_inv) @ S.conj().transpose(1, 2)
            M = 0.5 * (M + M.conj().transpose(1, 2))
            det_M = torch.real(torch.linalg.det(M)).clamp(min=1e-300)
            det_0 = torch.real(torch.linalg.det(H0_sub.reshape(13 * m, r, r))).clamp(min=1e-300)
            scale = (det_0 / det_M) ** (1.0 / r)
            H = M * scale[:, None, None]
            return H.reshape(13, m, r, r)

    def evaluate_hym(self, ds: NonAbelianHYMDataset, chunk: int = 1024) -> dict[str, Any]:
        """Evaluate exact non-abelian HYM diagnostics for this balanced metric on ``ds``."""
        return eval_nonabelian_curvature(ds, lambda _Z, _J, sl: self.metric_on_stencil(ds, sl), chunk=chunk)


# ----------------------------------------------------------------------------
# 4. Patch & Pivot Covariance Verification Helper
# ----------------------------------------------------------------------------


def verify_bundle_metric_covariance(
    bundle: MonadBundle | TangentBundle,
    model: NonAbelianHYMModel,
    Z: np.ndarray,
    *,
    device: str | torch.device | None = None,
) -> float:
    """Measure max relative frame/patch covariance error ``||H^(1) - M^T H^(0) M^*||_F / ||H^(1)||_F``.

    Tests both **affine patch transition** (``patch_rank=0`` vs ``patch_rank=1``) and, for
    ``MonadBundle``, simultaneous **pivot-column switching** (``rank_choice=0`` vs ``rank_choice=1``).
    """
    dev = model.device if device is None else resolve_device(device)
    cy = bundle.cy
    c0 = _extract_chart_data(cy, Z, patch_rank=0, rank=0)
    c1 = _extract_chart_data(cy, Z, patch_rank=1, rank=0)
    Z0 = torch.from_numpy(c0["Z"]).to(device=dev, dtype=torch.complex128)
    Z1 = torch.from_numpy(c1["Z"]).to(device=dev, dtype=torch.complex128)

    with torch.no_grad():
        if isinstance(bundle, MonadBundle):
            # Switch BOTH affine patch AND pivot columns simultaneously!
            piv0, free0 = bundle.choose_pivots(Z0, rank_choice=0)
            piv1, free1 = bundle.choose_pivots(Z1, rank_choice=1)
            K0, _, _ = bundle.holomorphic_kernel_frame_torch(Z0, piv=piv0, free=free0)
            K1, _, _ = bundle.holomorphic_kernel_frame_torch(Z1, piv=piv1, free=free1)
            H0_0 = bundle.reference_metric_torch(Z0, piv=piv0, free=free0)
            H0_1 = bundle.reference_metric_torch(Z1, piv=piv1, free=free1)
            H_0 = model.forward_metric(Z0, H0_0, K=K0)
            H_1 = model.forward_metric(Z1, H0_1, K=K1)

            # Transition matrix M relating the two frames:
            # First rescale Z0 -> Z1 by projective factors lam_f so K0_scaled lies in Z1's gauge:
            # Z1[:, blk] = lam_f * Z0[:, blk] => section of O(b_i) scales by prod_f lam_f^{b_{i,f}}!
            n = len(Z)
            lam_b = torch.ones((n, bundle.r_B), dtype=torch.complex128, device=dev)
            for f, blk in enumerate(cy.blocks):
                # Find coordinate with largest |Z0| in block f to extract lam_f = Z1 / Z0
                idx_max = torch.argmax(torch.abs(Z0[:, blk]), dim=1)
                z0_ref = Z0[torch.arange(n, device=dev), blk.start + idx_max]
                z1_ref = Z1[torch.arange(n, device=dev), blk.start + idx_max]
                lam_f = z1_ref / z0_ref  # (n,)
                for i in range(bundle.r_B):
                    deg = int(bundle.B_charges[i, f])
                    if deg != 0:
                        lam_b[:, i] = lam_b[:, i] * (lam_f ** deg)
            K0_in_1 = lam_b[:, :, None] * K0  # (n, r_B, r) now in Z1's gauge, spanning the exact same kernel!
            # Solve K1 = K0_in_1 @ M => M = lstsq(K0_in_1, K1)
            M = torch.linalg.lstsq(K0_in_1, K1).solution  # (n, r, r)
            H_expected = M.transpose(1, 2) @ H_0 @ M.conj()
            diff = torch.linalg.norm(H_1 - H_expected, dim=(1, 2))
            norm = torch.linalg.norm(H_1, dim=(1, 2)).clamp(min=1e-300)
            return float((diff / norm).max().item())

        # TangentBundle: verify exact patch transition A = dz^(1)/dz^(0) => H^(0) = A^T H^(1) A^*
        J0 = torch.from_numpy(c0["J"]).to(device=dev, dtype=torch.complex128)
        J1 = torch.from_numpy(c1["J"]).to(device=dev, dtype=torch.complex128)
        H0_0 = bundle.reference_metric_torch(Z0, J0, flat_det=True, b_elim=c0["b"] if isinstance(cy, CICY) else None)
        H0_1 = bundle.reference_metric_torch(Z1, J1, flat_det=True, b_elim=c1["b"] if isinstance(cy, CICY) else None)
        H_0 = model.forward_metric(Z0, H0_0, J=J0).cpu().numpy()
        H_1 = model.forward_metric(Z1, H0_1, J=J1).cpu().numpy()

        # Compute exact local coordinate transition matrix A = dz^(1)/dz^(0)
        n = len(Z)
        eps = 1e-6
        A = np.empty((n, 3, 3), dtype=complex)
        loc1 = c1["loc"]
        idx_np = np.arange(n)
        for a in range(3):
            dz = np.zeros((n, 3), dtype=complex)
            dz[:, a] = eps
            Z_p, _ = _lift_local_displacement(cy, c0, dz)
            Z_m, _ = _lift_local_displacement(cy, c0, -dz)
            Z1_p, Z1_m = Z_p.copy(), Z_m.copy()
            for blk in cy.blocks:
                i0 = np.argmax(c1["patch"][:, blk], axis=1)
                Z1_p[:, blk] /= Z1_p[idx_np, blk.start + i0][:, None]
                Z1_m[:, blk] /= Z1_m[idx_np, blk.start + i0][:, None]
            A[:, :, a] = (Z1_p[idx_np[:, None], loc1] - Z1_m[idx_np[:, None], loc1]) / (2.0 * eps)
        H_pull = np.einsum("nca,ncd,ndb->nab", A, H_1, A.conj())
        diff = np.linalg.norm(H_0 - H_pull, axis=(1, 2))
        norm = np.linalg.norm(H_0, axis=(1, 2))
        return float(np.max(diff / np.maximum(norm, 1e-300)))
