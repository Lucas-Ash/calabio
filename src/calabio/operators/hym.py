"""Hermitian-Yang-Mills (Hermitian-Einstein) Poisson solver & normalized residuals (CPU/GPU)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from calabio.core.device import DeviceContext
from calabio.geometry.cicy import pullback
from .background import Geometry
from .laplacian import spectrum


def H0(cy: Any, Z: np.ndarray, d: Sequence[int]) -> np.ndarray:
    """Reference Fubini-Study Hermitian fiber metric ``H_0 = prod_f |x_f|^{-2 d_f}``."""
    r2 = np.stack([np.sum(np.abs(Z[:, blk]) ** 2, 1) for blk in cy.blocks], 1)
    return np.prod(r2 ** (-np.array(d, dtype=float)), 1)


def lambda_F0(geo: Geometry, d: Sequence[int]) -> np.ndarray:
    """Evaluate ``Lambda F_0`` for ``H_0 = prod |x_f|^{-2 d_f}`` where ``F_0 = sum_f d_f d dbar log|x_f|^2``."""
    return geo.TF @ np.array(d, dtype=float)


def curvature_norm_F0(geo: Geometry, d: Sequence[int]) -> np.ndarray:
    """Exact pointwise Yang-Mills curvature norm ``||F_0||_g = sqrt(Tr((g^{-1} F_0)^2))`` on ``geo``.

    Because both ``Lambda F = g^{a bbar} F_{a bbar}`` and ``||F_0||_g`` scale identically
    as ``lambda^{-1}`` under metric rescaling ``g -> lambda g``, dividing HYM residuals by
    ``<||F_0||_g>`` yields a completely convention-free, scale-invariant dimensionless number
    directly comparable to literature HYM benchmarks (Ashmore-He-Ovrut, Anderson-Gray-Lukas, cymetric).
    """
    d_arr = np.asarray(d, dtype=float)
    F0 = np.zeros_like(geo.g, dtype=np.complex128)
    for f in range(geo.cy.F):
        if d_arr[f] == 0.0:
            continue
        ef = np.zeros(geo.cy.F, dtype=float)
        ef[f] = d_arr[f]
        F0 = F0 + pullback(geo.cy.fs_G(geo.Z, ef), geo.J)
    # Mixed curvature M^a_b = g^{a cbar} F_{b cbar}; ||F_0||_g^2 = Tr(M^2)
    M = np.einsum("nba,nbc->nac", geo.ginv, F0)  # ginv[n,b,a]*F0[n,b,c] -> (g^{-1} F0)
    # Use direct matrix product geo.ginv @ F0 since geo.ginv @ geo.g == I
    M = geo.ginv @ F0
    norm2 = np.real(np.einsum("nab,nba->n", M, M))
    return np.sqrt(np.maximum(norm2, 0.0))


def hym_residual_metrics(
    v: np.ndarray,
    pointwise_dev: np.ndarray,
    *,
    ref_dev: np.ndarray | None = None,
    ref_lf0: np.ndarray | None = None,
    curv_norm: np.ndarray | None = None,
    rank: int = 1,
) -> dict[str, float]:
    """Compute standardized dimensionless HYM residual metrics for literature comparison.

    Parameters
    ----------
    v : np.ndarray, shape ``(n,)``
        Volume-form normalized quadrature weights (``sum(v) = 1``).
    pointwise_dev : np.ndarray, shape ``(n,)``
        Pointwise HYM deviation norm ``||Lambda F - mu I_r||_H`` (for line bundles, ``|Lambda F - c|``).
    ref_dev : np.ndarray, optional
        Reference metric deviation ``||Lambda F_0 - mu I_r||_{H_0}`` for relative reduction ratios.
    ref_lf0 : np.ndarray, optional
        Reference curvature trace norm ``||Lambda F_0||_{H_0}`` (well-defined even when ``mu != 0``).
    curv_norm : np.ndarray, optional
        Pointwise curvature 2-form norm ``||F||_{g, H}`` (scale-invariant denominator).
    rank : int, default 1
        Bundle rank ``r`` (for ``1 / sqrt(r)`` per-rank normalization).

    Returns
    -------
    dict
        Keys:

        * ``l1_hym``, ``rms_hym`` — raw ``Vol=1`` ``L^1`` and RMS HYM residuals
        * ``l1_hym_per_rank``, ``rms_hym_per_rank`` — divided by ``sqrt(r)``
        * ``sigma_hym_curv``, ``tau_hym_curv`` — curvature-norm normalized (dimensionless, scale-invariant,
          bounded in ``[0, sqrt(3)]``, independent of initial metric ``H_0``)
        * ``sigma_hym_rel``, ``tau_hym_rel`` — relative elimination ratio vs reference ``H_0``
          (``1.0`` at init, ``0.0`` at exact HYM)
        * ``sigma_hym_ref_norm``, ``tau_hym_ref_norm`` — normalized by ``<||Lambda F_0||>``
    """
    dev = np.abs(np.asarray(pointwise_dev, dtype=float))
    l1 = float(np.sum(v * dev))
    rms = float(np.sqrt(np.sum(v * dev**2)))
    sqrt_r = float(np.sqrt(max(int(rank), 1)))

    out: dict[str, float] = dict(
        l1_hym=l1,
        rms_hym=rms,
        l1_hym_per_rank=l1 / sqrt_r,
        rms_hym_per_rank=rms / sqrt_r,
    )

    if ref_dev is not None:
        rdev = np.abs(np.asarray(ref_dev, dtype=float))
        ref_l1 = float(np.sum(v * rdev))
        ref_rms = float(np.sqrt(np.sum(v * rdev**2)))
        out["sigma_hym_rel"] = l1 / max(ref_l1, 1e-30)
        out["tau_hym_rel"] = rms / max(ref_rms, 1e-30)

    if ref_lf0 is not None:
        rlf = np.abs(np.asarray(ref_lf0, dtype=float))
        lf_l1 = float(np.sum(v * rlf))
        lf_rms = float(np.sqrt(np.sum(v * rlf**2)))
        out["sigma_hym_ref_norm"] = l1 / max(lf_l1, 1e-30)
        out["tau_hym_ref_norm"] = rms / max(lf_rms, 1e-30)

    if curv_norm is not None:
        cn = np.abs(np.asarray(curv_norm, dtype=float))
        c_l1 = float(np.sum(v * cn))
        c_rms = float(np.sqrt(np.sum(v * cn**2)))
        out["curv_norm_l1"] = c_l1
        out["curv_norm_rms"] = c_rms
        out["sigma_hym_curv"] = l1 / max(c_l1, 1e-30)
        out["tau_hym_curv"] = rms / max(c_rms, 1e-30)

    return out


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
