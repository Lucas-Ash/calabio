"""Core GPU/CPU execution context, precision discipline, and fast 3x3 linear algebra."""
from .device import DeviceContext, PrecisionMode, resolve_device
from .linalg3 import (
    cholesky3x3,
    det3x3,
    det3x3_hermitian,
    eigvalsh3x3,
    geodesic_distance3x3,
    inv3x3,
    inv_lower3x3,
)
from .monomials_torch import eval_monomials_torch, fs_G_torch, pullback_torch

__all__ = [
    "DeviceContext",
    "PrecisionMode",
    "cholesky3x3",
    "det3x3",
    "det3x3_hermitian",
    "eigvalsh3x3",
    "eval_monomials_torch",
    "fs_G_torch",
    "geodesic_distance3x3",
    "inv3x3",
    "inv_lower3x3",
    "pullback_torch",
    "resolve_device",
]
