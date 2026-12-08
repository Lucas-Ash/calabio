"""Algebraic Kahler potential ansatz and Monge-Ampere metric evaluation (CPU/GPU PyTorch).

Ansatz for the Kahler class ``[omega] = sum_f t_f J_f``:

    K_t = c_mix * log(s_m^T H_m s_m-bar)  +  sum_f c_f * log(s_f^T H_f s_f-bar)

where ``s_m`` are sections of a mixed line bundle ``O(m_1, ..., m_F)`` and ``s_f`` are
sections of ``O(k_f e_f)``. Coefficients ``c_mix`` and ``c_f`` are parameterized via
``theta in (0, 1)`` so that ``[omega] = t`` holds identically.
"""
from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np
import torch

from calabio.core.device import DeviceContext, PrecisionMode
from calabio.core.linalg3 import det3x3_hermitian
from calabio.core.monomials_torch import eval_monomials_torch, pullback_torch
from calabio.geometry.cicy import CICY
from calabio.geometry.monomials import eval_monomials, multidegree_monomials


class Piece:
    """Whitened, L2(Omega)-orthonormal section basis of a line bundle ``O(deg)`` on ``X``."""

    def __init__(
        self,
        cy: CICY,
        deg: Sequence[int],
        pts: dict[str, np.ndarray] | None,
        tol: float = 1e-9,
        *,
        V: np.ndarray | None = None,
    ) -> None:
        self.deg = np.array(deg, dtype=int)
        self.E = multidegree_monomials(cy.ambient, deg)
        if V is not None:
            self.V = np.asarray(V, dtype=complex)
            self.N = int(self.V.shape[1])
        else:
            if pts is None:
                raise ValueError("Either pts or whitening matrix V must be provided.")
            S = eval_monomials(pts["Z"], self.E)
            w = pts["w"]
            M = (S.conj().T * w) @ S / w.sum()
            lam, U = np.linalg.eigh(M)
            keep = lam > tol * lam.max()
            self.V = U[:, keep] / np.sqrt(lam[keep])  # whitening: S' = S V
            self.N = int(keep.sum())
        self._torch_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_whitening(cls, cy: CICY, deg: Sequence[int], V: np.ndarray) -> "Piece":
        """Reconstruct a ``Piece`` directly from saved whitening matrix ``V``."""
        return cls(cy, deg, pts=None, V=V)

    def eval(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return whitened sections ``(n, N)`` and homogeneous derivatives ``(n, nh, N)``."""
        S, D = eval_monomials(Z, self.E, deriv=True)
        return S @ self.V, D.transpose(0, 2, 1) @ self.V

    def _get_torch_buffers(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        cached = self._torch_cache.get(key)
        if cached is None:
            E_t = torch.from_numpy(self.E).to(device=device, dtype=torch.long)
            V_t = torch.from_numpy(self.V).to(device=device, dtype=dtype)
            cached = (E_t, V_t)
            self._torch_cache[key] = cached
        return cached

    def eval_torch(self, Z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """GPU/CPU PyTorch evaluation returning ``(S (n, N), Dt (n, nh, N))``."""
        E_t, V_t = self._get_torch_buffers(Z.device, Z.dtype)
        S, D = eval_monomials_torch(Z, E_t, deriv=True)
        return S @ V_t, D.transpose(1, 2) @ V_t


class Ansatz:
    """Multi-Kahler-modulus algebraic metric ansatz with one mixed and ``F`` factor pieces."""

    def __init__(
        self,
        cy: CICY,
        mixed_deg: Sequence[int],
        factor_deg: Sequence[int],
        pts: dict[str, np.ndarray],
        tol: float = 1e-9,
    ) -> None:
        self.cy = cy
        self.mixed = Piece(cy, mixed_deg, pts, tol=tol)
        self.factor: list[Piece] = []
        for f in range(cy.F):
            d = [0] * cy.F
            d[f] = int(factor_deg[f])
            self.factor.append(Piece(cy, d, pts, tol=tol))
        self.k_f = np.array(factor_deg, dtype=float)
        self.pieces = [self.mixed] + self.factor

    @classmethod
    def from_pieces(
        cls,
        cy: CICY,
        mixed: Piece,
        factor: Sequence[Piece],
        factor_deg: Sequence[int],
    ) -> "Ansatz":
        """Reconstruct an ``Ansatz`` from precomputed or checkpointed ``Piece`` objects."""
        obj = cls.__new__(cls)
        obj.cy = cy
        obj.mixed = mixed
        obj.factor = list(factor)
        obj.k_f = np.array(factor_deg, dtype=float)
        obj.pieces = [obj.mixed] + obj.factor
        return obj

    def coeffs(
        self, t: Sequence[float], theta: torch.Tensor | float
    ) -> list[torch.Tensor | float]:
        """Compute ``[c_mix, c_1, ..., c_F]`` from Kahler moduli ``t`` and split ``theta``."""
        m = self.mixed.deg
        cmax = min(t[f] / m[f] for f in range(self.cy.F) if m[f] > 0)
        c_mix = theta * cmax
        return [c_mix] + [
            (t[f] - c_mix * m[f]) / self.k_f[f] for f in range(self.cy.F)
        ]


class MetricDataset:
    """Point set with cached piece sections/derivatives in chunks, supporting GPU residency or streaming.

    When ``ctx`` (or ``device``) targets CUDA and the dataset fits comfortably in VRAM, all chunks
    are kept resident on GPU for zero H2D transfer overhead during L-BFGS iterations. Larger
    datasets automatically stay in pinned host memory and stream chunk-by-chunk asynchronously.
    """

    def __init__(
        self,
        ans: Ansatz,
        pts: dict[str, np.ndarray],
        chunk: int = 8000,
        *,
        ctx: DeviceContext | None = None,
        device: str | torch.device | None = None,
        precision: PrecisionMode = "mixed",
        resident: bool | None = None,
    ) -> None:
        if ctx is None:
            dev_arg = "cpu" if device is None else device
            ctx = DeviceContext.create(device=dev_arg, precision=precision)
        self.ctx = ctx
        self.device = ctx.device
        self.chunks: list[dict] = []

        n = len(pts["w"])
        nh = ans.cy.nh
        cache_dtype = ctx.cache_complex_dtype
        elem_bytes = 8 if cache_dtype == torch.complex64 else 16
        # Estimate total bytes for J, Z, scalars, and cached piece sections/derivatives
        total_N = sum(p.N for p in ans.pieces)
        est_bytes = n * (
            nh * 3 * 16  # J (complex128)
            + nh * 16  # Z (complex128)
            + 3 * 8  # dpb2, w, Drho (float64)
            + total_N * (1 + nh) * elem_bytes
        )
        self.resident = (
            ctx.can_hold_bytes(est_bytes) if resident is None else bool(resident)
        )

        with torch.no_grad():
            for a in range(0, n, chunk):
                sl = slice(a, a + chunk)
                Z_np = pts["Z"][sl]
                Z_eval = torch.from_numpy(Z_np).to(
                    device=ctx.device, dtype=ctx.geometry_complex_dtype
                )
                pieces_ch = []
                for p in ans.pieces:
                    S_t, Dt_t = p.eval_torch(Z_eval)
                    S_c = S_t.to(cache_dtype)
                    Dt_c = Dt_t.to(cache_dtype)
                    if not self.resident and ctx.is_cuda:
                        S_c = S_c.cpu().pin_memory() if ctx.pin_memory else S_c.cpu()
                        Dt_c = Dt_c.cpu().pin_memory() if ctx.pin_memory else Dt_c.cpu()
                    pieces_ch.append((S_c, Dt_c))

                ch: dict = dict(
                    J=ctx.to_tensor(pts["J"][sl], ctx.geometry_complex_dtype, resident=self.resident),
                    dpb2=ctx.to_tensor(pts["dpb2"][sl], ctx.geometry_real_dtype, resident=self.resident),
                    w=ctx.to_tensor(pts["w"][sl], ctx.geometry_real_dtype, resident=self.resident),
                    Drho=ctx.to_tensor(pts["Drho"][sl], ctx.geometry_real_dtype, resident=self.resident),
                    Z_t=ctx.to_tensor(Z_np, ctx.geometry_complex_dtype, resident=self.resident),
                    Z=Z_np,
                    pieces=pieces_ch,
                )
                self.chunks.append(ch)
        self.W = float(pts["w"].sum())
        self.rho_degree = float(pts["rho_degree"])

    def iter_chunks(self) -> Iterator[dict]:
        """Yield chunks on ``self.device`` (zero-copy when resident, async H2D when streaming)."""
        if self.resident or not self.ctx.is_cuda:
            yield from self.chunks
            return
        ctx = self.ctx
        for ch in self.chunks:
            yield dict(
                J=ctx.move(ch["J"]),
                dpb2=ctx.move(ch["dpb2"]),
                w=ctx.move(ch["w"]),
                Drho=ctx.move(ch["Drho"]),
                Z_t=ctx.move(ch["Z_t"]),
                Z=ch["Z"],
                pieces=[(ctx.move(S), ctx.move(Dt)) for S, Dt in ch["pieces"]],
            )


# Backward-compatible alias
Data = MetricDataset


def alg_G(
    H: torch.Tensor, S: torch.Tensor, Dt: torch.Tensor
) -> torch.Tensor:
    """Compute ``d dbar log(s^T H s-bar)`` in homogeneous coordinates ``(n, nh, nh)``."""
    work_dtype = S.dtype
    H_w = H.to(work_dtype) if H.dtype != work_dtype else H
    Dt_w = Dt.to(work_dtype) if Dt.dtype != work_dtype else Dt
    HSb = S.conj() @ H_w.T
    phi = (S * HSb).sum(1).real
    dphi = (Dt_w @ HSb.unsqueeze(-1)).squeeze(-1)
    ddphi = Dt_w @ (Dt_w.conj() @ H_w.T).transpose(1, 2)
    out = (
        ddphi / phi[:, None, None]
        - dphi.unsqueeze(2) * dphi.conj().unsqueeze(1) / phi[:, None, None] ** 2
    )
    return out.to(torch.complex128)


def alg_G_factor(
    A: torch.Tensor, S: torch.Tensor, Dt: torch.Tensor
) -> torch.Tensor:
    """Factored ``d dbar log(|A^T s|^2)`` for ``H = A A^dagger`` in homogeneous coordinates.

    Matches :func:`alg_G` identically while avoiding forming ``H`` and halving contractions.
    Computes section contractions in ``S.dtype`` (``complex64`` in mixed precision, ``complex128``
    in ``fp64``) and returns ``complex128`` for exact pullback and determinant evaluation.
    """
    work_dtype = S.dtype
    A_w = A.to(work_dtype) if A.dtype != work_dtype else A
    Dt_w = Dt.to(work_dtype) if Dt.dtype != work_dtype else Dt
    SA = S @ A_w  # (n, N)
    DtA = Dt_w @ A_w  # (n, nh, N)
    phi = (SA.real**2 + SA.imag**2).sum(1)  # (n,)
    dphi = (DtA @ SA.conj().unsqueeze(-1)).squeeze(-1)  # (n, nh)
    ddphi = DtA @ DtA.conj().transpose(1, 2)  # (n, nh, nh)
    out = (
        ddphi / phi[:, None, None]
        - dphi.unsqueeze(2) * dphi.conj().unsqueeze(1) / phi[:, None, None] ** 2
    )
    return out.to(torch.complex128)


class MetricModel(torch.nn.Module):
    """Positive-definite Hermitian parameterization ``H = A A^dagger`` and split ``theta``."""

    def __init__(
        self,
        ans: Ansatz,
        theta0: float = 0.9,
        *,
        device: str | torch.device | None = None,
        ctx: DeviceContext | None = None,
    ) -> None:
        super().__init__()
        self.ans = ans
        if ctx is not None:
            dev = ctx.device
            dtype = ctx.geometry_real_dtype
        else:
            dev = torch.device("cpu") if device is None else torch.device(device)
            dtype = torch.float64
        self.Ar = torch.nn.ParameterList(
            [
                torch.nn.Parameter(torch.eye(p.N, dtype=dtype, device=dev))
                for p in ans.pieces
            ]
        )
        self.Ai = torch.nn.ParameterList(
            [
                torch.nn.Parameter(torch.zeros(p.N, p.N, dtype=dtype, device=dev))
                for p in ans.pieces
            ]
        )
        self.u = torch.nn.Parameter(
            torch.tensor(
                float(np.log(theta0 / (1.0 - theta0))),
                dtype=dtype,
                device=dev,
            )
        )

    @property
    def device(self) -> torch.device:
        return self.u.device

    def theta(self) -> torch.Tensor:
        return torch.sigmoid(self.u)

    def As(self) -> list[torch.Tensor]:
        return [torch.complex(Ar, Ai) for Ar, Ai in zip(self.Ar, self.Ai)]

    def Hs(self) -> list[torch.Tensor]:
        return [A @ A.conj().T for A in self.As()]

    def G(
        self,
        ch: dict,
        t: Sequence[float],
        Hs: list[torch.Tensor] | None = None,
        As: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Ambient metric tensor ``G (n, nh, nh)`` on one dataset chunk."""
        cs = self.ans.coeffs(t, self.theta())
        G_tot: torch.Tensor | int = 0
        if Hs is not None:
            for c, H, (S, Dt) in zip(cs, Hs, ch["pieces"]):
                G_tot = G_tot + c * alg_G(H, S, Dt)
        else:
            As_use = self.As() if As is None else As
            for c, A, (S, Dt) in zip(cs, As_use, ch["pieces"]):
                G_tot = G_tot + c * alg_G_factor(A, S, Dt)
        return G_tot  # type: ignore[return-value]


# Backward-compatible alias
Model = MetricModel


def eta_of(G: torch.Tensor, ch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Pull back ``G`` to ``X`` and return ``(eta = det(g) / |Omega|^2, g)``."""
    g = pullback_torch(G, ch["J"])
    return det3x3_hermitian(g) * ch["dpb2"], g
