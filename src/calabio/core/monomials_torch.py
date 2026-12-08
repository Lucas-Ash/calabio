"""Vectorized GPU/CPU PyTorch monomial and Fubini-Study metric evaluation."""
from __future__ import annotations

from typing import Sequence

import torch


def eval_monomials_torch(
    Z: torch.Tensor,
    E: torch.Tensor,
    deriv: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Evaluate multihomogeneous monomials ``S (n, M)`` and optionally ``dS/dZ (n, M, nh)`` on CPU/GPU.

    Uses vectorized prefix/suffix products so there are zero Python loops over ``nh``
    and zero division-by-zero issues when any coordinate vanishes.

    Parameters
    ----------
    Z : torch.Tensor, shape ``(n, nh)``, complex
    E : torch.Tensor, shape ``(M, nh)``, integer (long)
    deriv : bool, default False
    """
    n, nh = Z.shape
    kmax = max(int(E.max().item()), 1)
    # Build integer power table by repeated multiplication (exact at Z=0 on CUDA, faster than complex pow)
    pows = [torch.ones_like(Z), Z]
    for _ in range(2, kmax + 1):
        pows.append(pows[-1] * Z)
    P = torch.stack(pows, dim=2)  # (n, nh, kmax + 1)
    cols = torch.arange(nh, device=Z.device)[None, :]  # (1, nh)
    F = P[:, cols, E]  # (n, M, nh)
    S = torch.prod(F, dim=2)
    if not deriv:
        return S

    E_minus = torch.clamp(E - 1, min=0)
    Fd = P[:, cols, E_minus] * E[None].to(Z.real.dtype)

    if nh == 1:
        return S, Fd

    ones = torch.ones((n, E.shape[0], 1), device=Z.device, dtype=Z.dtype)
    prefix = torch.cumprod(torch.cat((ones, F[:, :, :-1]), dim=2), dim=2)
    suffix_rev = torch.cumprod(
        torch.cat((ones, torch.flip(F[:, :, 1:], dims=(2,))), dim=2), dim=2
    )
    suffix = torch.flip(suffix_rev, dims=(2,))
    D = Fd * prefix * suffix
    return S, D


def fs_G_torch(
    Z: torch.Tensor,
    blocks: Sequence[slice],
    t: Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Evaluate ambient Fubini-Study matrix ``sum_f t_f d dbar log|Z_f|^2`` on CPU/GPU."""
    n, nh = Z.shape
    G = torch.zeros((n, nh, nh), device=Z.device, dtype=Z.dtype)
    for f, b in enumerate(blocks):
        tf = float(t[f]) if not isinstance(t, torch.Tensor) else t[f]
        if isinstance(tf, float) and tf == 0.0:
            continue
        z = Z[:, b]
        r2 = (z.real**2 + z.imag**2).sum(dim=1)  # (n,)
        k = b.stop - b.start
        eye = torch.eye(k, device=Z.device, dtype=Z.dtype)[None]
        outer = z.conj().unsqueeze(2) * z.unsqueeze(1)
        G[:, b, b] = G[:, b, b] + tf * (
            eye / r2[:, None, None] - outer / (r2[:, None, None] ** 2)
        )
    return G


def pullback_torch(G: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
    """Pull back ambient Hermitian tensor ``G (n, nh, nh)`` along Jacobian ``J (n, nh, 3)``."""
    return J.transpose(1, 2) @ G @ J.conj()
