"""Galerkin scalar Laplacian assembly, Rayleigh-Ritz spectrum, and function evaluation (CPU/GPU)."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from calabio.core.device import DeviceContext
from .background import Geometry


def _resolve_ctx(
    geo: Geometry,
    ctx: DeviceContext | None,
    device: str | torch.device | None,
) -> DeviceContext | None:
    if ctx is not None:
        return ctx
    if device is not None:
        return DeviceContext.create(device=device, precision="fp64")
    return geo.ctx


def laplacian_matrices(
    geo: Geometry,
    basis: Any,
    chunk: int = 2000,
    *,
    ctx: DeviceContext | None = None,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble stiffness ``E_bc = int <df_b, df_c> dvol`` and mass ``O_bc = int conj(f_b) f_c dvol``.

    Works with any basis implementing ``eval(Z, J) -> {'f', 'Q', 'P'}`` (and ``eval_torch``
    for GPU acceleration).
    """
    use_ctx = _resolve_ctx(geo, ctx, device)
    if use_ctx is not None and hasattr(basis, "eval_torch"):
        return _laplacian_matrices_torch(geo, basis, use_ctx, chunk=chunk)

    B = basis.B
    E = np.zeros((B, B), complex)
    O = np.zeros((B, B), complex)
    for sl in geo.chunks(chunk):
        d = basis.eval(geo.Z[sl], geo.J[sl])
        R = geo.R[sl]
        YQ = np.conj(np.transpose(R, (0, 2, 1))) @ d["Q"]  # |df|^2 = g^{a bbar} ...
        YP = np.transpose(R, (0, 2, 1)) @ d["P"]
        sv = np.sqrt(geo.v[sl])[:, None, None]
        Y = np.concatenate([YQ * sv, YP * sv], 1).reshape(-1, B)
        E += Y.conj().T @ Y
        F = d["f"] * np.sqrt(geo.v[sl])[:, None]
        O += F.conj().T @ F
    return E, O


def _laplacian_matrices_torch(
    geo: Geometry,
    basis: Any,
    ctx: DeviceContext,
    chunk: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    B = basis.B
    E = torch.zeros((B, B), device=ctx.device, dtype=ctx.geometry_complex_dtype)
    O = torch.zeros((B, B), device=ctx.device, dtype=ctx.geometry_complex_dtype)
    with torch.no_grad():
        for _, ch in geo.torch_chunks(chunk, ctx):
            d = basis.eval_torch(ch["Z"], ch["J"])
            R = ch["R"]
            YQ = R.transpose(1, 2).conj() @ d["Q"]
            YP = R.transpose(1, 2) @ d["P"]
            sv = torch.sqrt(ch["v"])[:, None, None]
            Y = torch.cat((YQ * sv, YP * sv), dim=1).reshape(-1, B)
            E = E + Y.conj().T @ Y
            F = d["f"] * torch.sqrt(ch["v"])[:, None]
            O = O + F.conj().T @ F
    return E.cpu().numpy(), O.cpu().numpy()


def orthonormalize(
    O: np.ndarray,
    tol: float = 1e-9,
    *,
    ctx: DeviceContext | None = None,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Return whitening matrix ``T`` such that ``T^dagger O T = I``, dropping modes below ``tol``."""
    use_ctx = ctx if ctx is not None else (
        DeviceContext.create(device=device, precision="fp64") if device is not None else None
    )
    if use_ctx is not None and use_ctx.is_cuda:
        with torch.no_grad():
            O_t = torch.from_numpy(O).to(device=use_ctx.device, dtype=torch.complex128)
            lam, U = torch.linalg.eigh(O_t)
            keep = lam > tol * lam.max()
            T = U[:, keep] / torch.sqrt(lam[keep])
            return T.cpu().numpy()
    lam, U = np.linalg.eigh(O)
    keep = lam > tol * lam.max()
    return U[:, keep] / np.sqrt(lam[keep])


def spectrum(
    E: np.ndarray,
    O: np.ndarray,
    tol: float = 1e-9,
    *,
    ctx: DeviceContext | None = None,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve generalized Hermitian eigenproblem ``E v = lam O v``.

    Returns ``(eigenvalues, eigenvectors_in_basis, whitening_T)``.
    """
    use_ctx = ctx if ctx is not None else (
        DeviceContext.create(device=device, precision="fp64") if device is not None else None
    )
    if use_ctx is not None and use_ctx.is_cuda:
        with torch.no_grad():
            E_t = torch.from_numpy(E).to(device=use_ctx.device, dtype=torch.complex128)
            O_t = torch.from_numpy(O).to(device=use_ctx.device, dtype=torch.complex128)
            lam_o, U_o = torch.linalg.eigh(O_t)
            keep = lam_o > tol * lam_o.max()
            T_t = U_o[:, keep] / torch.sqrt(lam_o[keep])
            lam, V_t = torch.linalg.eigh(T_t.conj().T @ E_t @ T_t)
            return lam.cpu().numpy(), (T_t @ V_t).cpu().numpy(), T_t.cpu().numpy()
    T = orthonormalize(O, tol=tol)
    lam, V = np.linalg.eigh(T.conj().T @ E @ T)
    return lam, T @ V, T


def eval_function(
    geo: Geometry,
    basis: Any,
    x: np.ndarray,
    chunk: int = 1000,
    with_laplacian: bool = False,
    *,
    ctx: DeviceContext | None = None,
    device: str | torch.device | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate ``psi(z) = Re(sum_b x_b f_b)`` and optionally ``Lambda d dbar psi``."""
    use_ctx = _resolve_ctx(geo, ctx, device)
    if use_ctx is not None and hasattr(basis, "eval_torch"):
        vals_t, laps_t = [], []
        with torch.no_grad():
            x_t = torch.from_numpy(np.asarray(x, dtype=complex)).to(
                device=use_ctx.device, dtype=use_ctx.geometry_complex_dtype
            )
            for _, ch in geo.torch_chunks(chunk, use_ctx):
                d = basis.eval_torch(
                    ch["Z"],
                    ch["J"],
                    ginv=ch["ginv"] if with_laplacian else None,
                    second=with_laplacian,
                    TF=ch["TF"] if with_laplacian else None,
                )
                vals_t.append((d["f"] @ x_t).real.cpu().numpy())
                if with_laplacian:
                    laps_t.append((d["lap"] @ x_t).real.cpu().numpy())
        if with_laplacian:
            return np.concatenate(vals_t), np.concatenate(laps_t)
        return np.concatenate(vals_t)

    vals, laps = [], []
    for sl in geo.chunks(chunk):
        d = basis.eval(
            geo.Z[sl],
            geo.J[sl],
            ginv=geo.ginv[sl] if with_laplacian else None,
            second=with_laplacian,
            TF=geo.TF[sl] if with_laplacian else None,
        )
        vals.append(np.real(d["f"] @ x))
        if with_laplacian:
            laps.append(np.real(d["lap"] @ x))
    if with_laplacian:
        return np.concatenate(vals), np.concatenate(laps)
    return np.concatenate(vals)
