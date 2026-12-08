"""Background Riemannian/Kahler metric geometry on a numerical integration point set (CPU/GPU).

Conventions:
  * Kahler form ``omega = i g_{a bbar} dz^a ^ dzbar^b``
  * Riemannian metric ``ds^2 = 2 g_{a bbar} dz^a dzbar^b``
  * Volume form ``dvol = omega^3 / 3!``
  * Positive Laplace-Beltrami operator ``Delta = -2 g^{a bbar} d_a d_bbar``
  * Metric rescaled so ``Vol(X) = 1`` (eigenvalues in units of ``Vol^{-1/3}``).
"""
from __future__ import annotations

from typing import Any, Iterator, Sequence

import numpy as np
import torch

from calabio.core.device import DeviceContext
from calabio.core.linalg3 import cholesky3x3, det3x3_hermitian, inv3x3
from calabio.core.monomials_torch import fs_G_torch, pullback_torch
from calabio.geometry.cicy import pullback


class Geometry:
    """Metric data, volume weights, normalized ``Omega``, and factor FS traces on a point set."""

    def __init__(
        self,
        cy: Any,
        pts: dict[str, np.ndarray],
        g: np.ndarray,
        t: Sequence[float] | np.ndarray,
        *,
        ctx: DeviceContext | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        """
        Parameters
        ----------
        cy : CICY or ProjectiveSpace3
            Manifold object.
        pts : dict
            Must contain ``Z``, ``J``, ``w``, ``dpb2``, and optionally ``omega123``.
        g : np.ndarray, shape ``(n, 3, 3)``
            Pulled-back Hermitian metric ``d dbar K`` in Kahler class ``t``.
        t : sequence of float
            Kahler moduli vector.
        ctx : DeviceContext, optional
            Explicit device/precision context. When targeting CUDA, computes ``ginv``,
            ``R``, ``detg``, and ``TF`` via closed-form GPU 3x3 kernels and caches GPU buffers.
        device : str or torch.device, optional
            Shorthand to construct a ``fp64`` ``DeviceContext``.
        """
        self.cy = cy
        if ctx is None and device is not None:
            ctx = DeviceContext.create(device=device, precision="fp64")
        self.ctx = ctx

        vol_raw = (2.0 * np.pi) ** 3 * cy.kappa(np.array(t, dtype=float)) / 6.0
        self.scale = float(vol_raw ** (-1.0 / 3.0))
        self.g = g * self.scale  # Vol = 1
        self.Z = pts["Z"]
        self.J = pts["J"]
        self.n = len(pts["w"])
        self._torch_buffers: dict[torch.device, dict[str, torch.Tensor]] = {}

        if ctx is not None and ctx.is_cuda:
            self._init_gpu(cy, pts, ctx)
        else:
            self.ginv = np.linalg.inv(self.g)
            self.R = np.linalg.cholesky(self.ginv)  # ginv = R R^dagger
            detg = np.real(np.linalg.det(self.g))
            eta = detg * pts["dpb2"]
            self.v = pts["w"] * eta / np.sum(pts["w"] * eta)  # dvol weights, sum = 1 = Vol
            self.detg = detg
            self.eta = eta
            if "omega123" in pts:
                c2 = 1.0 / np.sum(self.v / eta)  # <|Omega|^2_g> = 1
                self.Omega = np.sqrt(c2) * pts["omega123"]
            self.TF = np.stack(
                [
                    np.real(
                        np.einsum(
                            "nij,nji->n",
                            self.ginv,
                            pullback(cy.fs_G(self.Z, np.eye(cy.F)[f]), self.J),
                        )
                    )
                    for f in range(cy.F)
                ],
                1,
            )  # (n, F)

    def _init_gpu(
        self, cy: Any, pts: dict[str, np.ndarray], ctx: DeviceContext
    ) -> None:
        """Compute inverse metric, Cholesky factor, and factor FS traces on GPU."""
        chunk = 16384
        ginv_parts, R_parts, detg_parts, TF_parts = [], [], [], []
        with torch.no_grad():
            for a in range(0, self.n, chunk):
                sl = slice(a, min(a + chunk, self.n))
                g_t = torch.from_numpy(self.g[sl]).to(
                    device=ctx.device, dtype=torch.complex128
                )
                Z_t = torch.from_numpy(self.Z[sl]).to(
                    device=ctx.device, dtype=torch.complex128
                )
                J_t = torch.from_numpy(self.J[sl]).to(
                    device=ctx.device, dtype=torch.complex128
                )
                ginv_t = inv3x3(g_t)
                R_t = cholesky3x3(ginv_t)
                detg_t = det3x3_hermitian(g_t)
                tf_cols = []
                for f in range(cy.F):
                    tf_vec = [1.0 if g_idx == f else 0.0 for g_idx in range(cy.F)]
                    g_f = pullback_torch(fs_G_torch(Z_t, cy.blocks, tf_vec), J_t)
                    tf_cols.append(torch.einsum("nij,nji->n", ginv_t, g_f).real)
                TF_t = torch.stack(tf_cols, dim=1)

                ginv_parts.append(ginv_t.cpu().numpy())
                R_parts.append(R_t.cpu().numpy())
                detg_parts.append(detg_t.cpu().numpy())
                TF_parts.append(TF_t.cpu().numpy())

        self.ginv = np.concatenate(ginv_parts)
        self.R = np.concatenate(R_parts)
        detg = np.concatenate(detg_parts)
        eta = detg * pts["dpb2"]
        self.v = pts["w"] * eta / np.sum(pts["w"] * eta)
        self.detg = detg
        self.eta = eta
        if "omega123" in pts:
            c2 = 1.0 / np.sum(self.v / eta)
            self.Omega = np.sqrt(c2) * pts["omega123"]
        self.TF = np.concatenate(TF_parts)

    def chunks(self, size: int) -> Iterator[slice]:
        """Yield slices partitioning the ``n`` integration points into chunks of ``size``."""
        for a in range(0, self.n, size):
            yield slice(a, min(a + size, self.n))

    def _ensure_torch_buffers(self, ctx: DeviceContext) -> dict[str, torch.Tensor]:
        cached = self._torch_buffers.get(ctx.device)
        if cached is not None:
            return cached
        # Check if full point arrays fit comfortably in VRAM
        nh = self.Z.shape[1]
        est_bytes = self.n * (nh * 16 + nh * 3 * 16 + 9 * 16 * 2 + (1 + self.cy.F) * 8)
        resident = ctx.can_hold_bytes(est_bytes)
        buf = dict(
            Z=ctx.to_tensor(self.Z, ctx.geometry_complex_dtype, resident=resident),
            J=ctx.to_tensor(self.J, ctx.geometry_complex_dtype, resident=resident),
            ginv=ctx.to_tensor(self.ginv, ctx.geometry_complex_dtype, resident=resident),
            R=ctx.to_tensor(self.R, ctx.geometry_complex_dtype, resident=resident),
            v=ctx.to_tensor(self.v, ctx.geometry_real_dtype, resident=resident),
            TF=ctx.to_tensor(self.TF, ctx.geometry_real_dtype, resident=resident),
            resident=torch.tensor(resident),
        )
        self._torch_buffers[ctx.device] = buf
        return buf

    def torch_chunks(
        self, size: int, ctx: DeviceContext
    ) -> Iterator[tuple[slice, dict[str, torch.Tensor]]]:
        """Yield ``(slice, chunk_tensors_on_device)`` with zero-copy slicing when GPU-resident."""
        buf = self._ensure_torch_buffers(ctx)
        is_resident = bool(buf["resident"].item())
        for sl in self.chunks(size):
            if is_resident or not ctx.is_cuda:
                yield sl, dict(
                    Z=buf["Z"][sl],
                    J=buf["J"][sl],
                    ginv=buf["ginv"][sl],
                    R=buf["R"][sl],
                    v=buf["v"][sl],
                    TF=buf["TF"][sl],
                )
            else:
                yield sl, dict(
                    Z=ctx.move(buf["Z"][sl]),
                    J=ctx.move(buf["J"][sl]),
                    ginv=ctx.move(buf["ginv"][sl]),
                    R=ctx.move(buf["R"][sl]),
                    v=ctx.move(buf["v"][sl]),
                    TF=ctx.move(buf["TF"][sl]),
                )
