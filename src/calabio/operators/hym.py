"""Hermitian-Yang-Mills (Hermitian-Einstein) Poisson solver for line bundles (CPU/GPU)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from calabio.core.device import DeviceContext
from .background import Geometry
from .laplacian import spectrum


def H0(cy: Any, Z: np.ndarray, d: Sequence[int]) -> np.ndarray:
    """Reference Fubini-Study Hermitian fiber metric ``H_0 = prod_f |x_f|^{-2 d_f}``."""
    r2 = np.stack([np.sum(np.abs(Z[:, blk]) ** 2, 1) for blk in cy.blocks], 1)
    return np.prod(r2 ** (-np.array(d, dtype=float)), 1)


def lambda_F0(geo: Geometry, d: Sequence[int]) -> np.ndarray:
    """Evaluate ``Lambda F_0`` for ``H_0 = prod |x_f|^{-2 d_f}`` where ``F_0 = sum_f d_f d dbar log|x_f|^2``."""
    return geo.TF @ np.array(d, dtype=float)


def hym_solve(
    geo: Geometry,
    basis: Any,
    E: np.ndarray,
    O: np.ndarray,
    d: Sequence[int],
    chunk: int = 2000,
    tol: float = 1e-9,
    *,
    ctx: DeviceContext | None = None,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, float]:
    """Solve ``Delta psi = 2 (Lambda F_0 - c)`` in ``span(basis)`` with ``psi`` orthogonal to constants.

    Here ``H = H_0 exp(-psi)`` is the HYM metric on ``O(d)`` and ``c = <Lambda F_0>`` is the
    slope constant (vanishing on the slope-zero locus up to Monte Carlo noise).
    """
    use_ctx = ctx if ctx is not None else (
        DeviceContext.create(device=device, precision="fp64") if device is not None else geo.ctx
    )
    LF0 = lambda_F0(geo, d)
    c = float(np.sum(geo.v * LF0))

    if use_ctx is not None and hasattr(basis, "eval_torch"):
        rhs_t = torch.zeros(basis.B, device=use_ctx.device, dtype=use_ctx.geometry_complex_dtype)
        src_full = torch.from_numpy((geo.v * 2.0 * (LF0 - c)).astype(np.complex128)).to(
            device=use_ctx.device, dtype=use_ctx.geometry_complex_dtype
        )
        with torch.no_grad():
            for sl, ch in geo.torch_chunks(chunk, use_ctx):
                f = basis.eval_torch(ch["Z"], ch["J"])["f"]
                rhs_t = rhs_t + f.conj().T @ src_full[sl]
        rhs = rhs_t.cpu().numpy()
    else:
        rhs = np.zeros(basis.B, complex)
        for sl in geo.chunks(chunk):
            f = basis.eval(geo.Z[sl], geo.J[sl])["f"]
            rhs += f.conj().T @ (geo.v[sl] * 2.0 * (LF0[sl] - c))

    lam, V, _ = spectrum(E, O, tol=tol, ctx=use_ctx)
    y = V.conj().T @ rhs
    keep = lam > 1e-6 * lam.max()  # drop the constant (zero) mode
    x = V[:, keep] @ (y[keep] / lam[keep])
    return x, c
