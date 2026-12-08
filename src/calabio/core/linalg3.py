"""Closed-form batched 3x3 complex/Hermitian linear algebra kernels in PyTorch.

Calabi-Yau threefolds have complex dimension 3, so metric optimization, diagnostics,
and differential operators perform millions of batched 3x3 determinants, inverses,
Cholesky factorizations, and eigendecompositions. Closed-form batched tensor formulas
eliminate cuSOLVER kernel-launch overhead on GPU while maintaining full float64 /
complex128 accuracy and exact analytical autograd gradients.
"""
from __future__ import annotations

import math

import torch


def det3x3(A: torch.Tensor) -> torch.Tensor:
    """Exact closed-form determinant for batched ``(..., 3, 3)`` real or complex matrices."""
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a10, a11, a12 = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    a20, a21, a22 = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def det3x3_hermitian(A: torch.Tensor) -> torch.Tensor:
    """Real determinant of batched ``(..., 3, 3)`` Hermitian matrices."""
    return det3x3(A).real


def inv3x3(A: torch.Tensor) -> torch.Tensor:
    """Exact closed-form matrix inverse via adjugate/cofactors for ``(..., 3, 3)`` matrices."""
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a10, a11, a12 = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    a20, a21, a22 = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = a02 * a21 - a01 * a22
    c02 = a01 * a12 - a02 * a11

    c10 = a12 * a20 - a10 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a02 * a10 - a00 * a12

    c20 = a10 * a21 - a11 * a20
    c21 = a01 * a20 - a00 * a21
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c10 + a02 * c20
    inv_det = (1.0 / det)[..., None, None]

    row0 = torch.stack((c00, c01, c02), dim=-1)
    row1 = torch.stack((c10, c11, c12), dim=-1)
    row2 = torch.stack((c20, c21, c22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2) * inv_det


def cholesky3x3(A: torch.Tensor) -> torch.Tensor:
    """Closed-form lower-triangular Cholesky ``L`` (``A = L L^dagger``) for HPD ``(..., 3, 3)`` matrices."""
    a00 = A[..., 0, 0].real
    a10 = A[..., 1, 0]
    a11 = A[..., 1, 1].real
    a20 = A[..., 2, 0]
    a21 = A[..., 2, 1]
    a22 = A[..., 2, 2].real

    l00 = torch.sqrt(a00)
    l10 = a10 / l00
    l20 = a20 / l00

    l11 = torch.sqrt(a11 - (l10.real**2 + l10.imag**2))
    l21 = (a21 - l20 * l10.conj()) / l11

    l22 = torch.sqrt(
        a22 - (l20.real**2 + l20.imag**2) - (l21.real**2 + l21.imag**2)
    )

    zero = torch.zeros_like(a10)
    dtype = A.dtype
    row0 = torch.stack((l00.to(dtype), zero, zero), dim=-1)
    row1 = torch.stack((l10, l11.to(dtype), zero), dim=-1)
    row2 = torch.stack((l20, l21, l22.to(dtype)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def inv_lower3x3(L: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of batched lower-triangular ``(..., 3, 3)`` matrices."""
    l00 = L[..., 0, 0]
    l10, l11 = L[..., 1, 0], L[..., 1, 1]
    l20, l21, l22 = L[..., 2, 0], L[..., 2, 1], L[..., 2, 2]

    i00 = 1.0 / l00
    i11 = 1.0 / l11
    i22 = 1.0 / l22
    i10 = -l10 * i00 * i11
    i21 = -l21 * i11 * i22
    i20 = -(l20 * i00 + l21 * i10) * i22

    zero = torch.zeros_like(l00)
    row0 = torch.stack((i00, zero, zero), dim=-1)
    row1 = torch.stack((i10, i11, zero), dim=-1)
    row2 = torch.stack((i20, i21, i22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def eigvalsh3x3(A: torch.Tensor) -> torch.Tensor:
    """Closed-form sorted real eigenvalues ``(lam_0 <= lam_1 <= lam_2)`` of Hermitian ``(..., 3, 3)`` matrices.

    Uses the analytical trigonometric formula (Smith 1961 / Kopp 2008) with safe handling
    of scalar-multiple-of-identity matrices (``p = 0``).
    """
    a00 = A[..., 0, 0].real
    a11 = A[..., 1, 1].real
    a22 = A[..., 2, 2].real
    a01 = A[..., 0, 1]
    a02 = A[..., 0, 2]
    a12 = A[..., 1, 2]

    p1 = (
        (a01.real**2 + a01.imag**2)
        + (a02.real**2 + a02.imag**2)
        + (a12.real**2 + a12.imag**2)
    )
    q = (a00 + a11 + a22) / 3.0
    b00 = a00 - q
    b11 = a11 - q
    b22 = a22 - q
    p2 = b00**2 + b11**2 + b22**2 + 2.0 * p1
    p = torch.sqrt(torch.clamp(p2 / 6.0, min=0.0))

    # Avoid division by zero when A = q * I
    p_safe = torch.where(p > 0, p, torch.ones_like(p))
    inv_p = 1.0 / p_safe

    # det(B / p) for Hermitian traceless B:
    # b00*b11*b22 + 2 Re(a01 * a12 * conj(a02)) - b00*|a12|^2 - b11*|a02|^2 - b22*|a01|^2
    cross = 2.0 * (a01 * a12 * a02.conj()).real
    det_B = (
        b00 * b11 * b22
        + cross
        - b00 * (a12.real**2 + a12.imag**2)
        - b11 * (a02.real**2 + a02.imag**2)
        - b22 * (a01.real**2 + a01.imag**2)
    )
    r = 0.5 * det_B * (inv_p**3)
    r = torch.clamp(r, -1.0, 1.0)
    phi = torch.acos(r) / 3.0

    two_pi_3 = 2.0 * math.pi / 3.0
    lam2 = q + 2.0 * p * torch.cos(phi)
    lam0 = q + 2.0 * p * torch.cos(phi + two_pi_3)
    lam1 = 3.0 * q - lam0 - lam2

    # Degenerate diagonal-equal fallback
    is_iso = p <= 0
    lam0 = torch.where(is_iso, q, lam0)
    lam1 = torch.where(is_iso, q, lam1)
    lam2 = torch.where(is_iso, q, lam2)
    return torch.stack((lam0, lam1, lam2), dim=-1)


def geodesic_distance3x3(g_ref: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Riemannian distance ``||log eig(g_ref^{-1} g)||_2`` between HPD 3x3 metric stacks."""
    L = cholesky3x3(g_ref)
    Li = inv_lower3x3(L)
    M = Li @ g @ Li.conj().transpose(-2, -1)
    lam = torch.clamp(eigvalsh3x3(M), min=1e-300)
    return torch.sqrt((torch.log(lam) ** 2).sum(dim=-1))
