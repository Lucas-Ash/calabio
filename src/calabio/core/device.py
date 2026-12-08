"""Device abstraction and strict numerical precision policy for GPU/CPU execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

PrecisionMode = Literal["fp64", "mixed", "fp32"]


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve a device specification ('auto', 'cuda', 'cpu', 'mps', or torch.device).

    When ``device is None`` or ``device == "auto"``, prefers CUDA if available,
    otherwise falls back to CPU.
    """
    if isinstance(device, torch.device):
        return device
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested CUDA device '{device}', but torch.cuda.is_available() is False."
        )
    return dev


@dataclass(frozen=True)
class DeviceContext:
    """Explicit execution device and precision policy (never mutates global torch defaults).

    Precision tiers:
      * ``"fp64"``: ``float64`` / ``complex128`` everywhere (default for exact parity).
      * ``"mixed"``: ``complex64`` for cached basis/section features, while geometry,
        determinants, Cholesky, model parameters, and reductions remain in ``float64``/``complex128``.
      * ``"fp32"``: ``float32`` / ``complex64`` for fast exploratory neural forward passes,
        while geometric invariants (residue, volume weights, final metrics) still use ``geometry_*_dtype``.
    """

    device: torch.device
    precision: PrecisionMode = "fp64"
    pin_memory: bool = True
    vram_budget_gb: float | None = None

    @classmethod
    def create(
        cls,
        device: str | torch.device | None = "auto",
        precision: PrecisionMode = "fp64",
        pin_memory: bool | None = None,
        vram_budget_gb: float | None = None,
    ) -> "DeviceContext":
        if precision not in ("fp64", "mixed", "fp32"):
            raise ValueError(f"Unsupported precision '{precision}'; use 'fp64', 'mixed', or 'fp32'.")
        dev = resolve_device(device)
        pin = (dev.type == "cuda") if pin_memory is None else bool(pin_memory)
        return cls(
            device=dev,
            precision=precision,
            pin_memory=pin,
            vram_budget_gb=vram_budget_gb,
        )

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def geometry_real_dtype(self) -> torch.dtype:
        """Always float64 for coordinate geometry, residues, Cholesky, and reductions."""
        return torch.float64

    @property
    def geometry_complex_dtype(self) -> torch.dtype:
        """Always complex128 for Jacobians, metrics, and Hermitian linear algebra."""
        return torch.complex128

    @property
    def real_dtype(self) -> torch.dtype:
        return torch.float32 if self.precision == "fp32" else torch.float64

    @property
    def complex_dtype(self) -> torch.dtype:
        return torch.complex64 if self.precision == "fp32" else torch.complex128

    @property
    def cache_complex_dtype(self) -> torch.dtype:
        """Dtype used for cached section/derivative buffers (complex64 in mixed/fp32)."""
        return torch.complex128 if self.precision == "fp64" else torch.complex64

    def to_tensor(
        self,
        data: np.ndarray | torch.Tensor,
        dtype: torch.dtype | None = None,
        resident: bool = True,
    ) -> torch.Tensor:
        """Convert array/tensor to target dtype and optionally move to ``self.device``."""
        t = data if isinstance(data, torch.Tensor) else torch.from_numpy(np.asarray(data))
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        if resident:
            return t.to(self.device, non_blocking=self.is_cuda)
        if self.is_cuda and self.pin_memory and t.device.type == "cpu":
            return t.pin_memory()
        return t

    def move(self, t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Move tensor onto ``self.device`` with optional dtype cast (non-blocking for pinned host memory)."""
        if dtype is not None and t.dtype != dtype:
            return t.to(device=self.device, dtype=dtype, non_blocking=self.is_cuda)
        if t.device == self.device:
            return t
        return t.to(self.device, non_blocking=self.is_cuda)

    def can_hold_bytes(self, nbytes: int, safety_fraction: float = 0.55) -> bool:
        """Check whether ``nbytes`` comfortably fits in GPU VRAM (always True on CPU)."""
        if not self.is_cuda:
            return True
        if self.vram_budget_gb is not None:
            return nbytes <= int(self.vram_budget_gb * (1024**3) * safety_fraction)
        try:
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
            return nbytes <= int(free_bytes * safety_fraction)
        except Exception:
            return False

    def synchronize(self) -> None:
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

    @staticmethod
    def to_numpy(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy()
