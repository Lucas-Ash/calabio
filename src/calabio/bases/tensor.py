"""Non-redundant tensor-product bases for functions and line-bundle sections on CICYs (CPU/GPU).

Per factor ``P^n`` and bundle degree ``d``, level-``j`` functions are
    h(x) conj(a(x)) / |x|^{2j},   deg h = j + d,  deg a = j.
Each level is orthonormalized against lower levels on FS-uniform random points,
yielding only the "new" harmonics at each level. Global basis = products over
factors with level vectors subject to ``sum_f (j_f - jmin_f) <= Jtot``.
"""
from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np
import torch

from calabio.core.monomials_torch import eval_monomials_torch
from calabio.geometry.monomials import eval_monomials, factor_monomials


class FactorLevels:
    """Orthonormalized per-factor harmonic levels on a single projective factor ``P^n``."""

    def __init__(
        self,
        n: int,
        d: int,
        jmax: int,
        seed: int = 0,
        M: int = 6000,
    ) -> None:
        self.n = n
        self.d = d
        self.jmin = max(0, -d)
        H, A, J = [], [], []
        for j in range(self.jmin, jmax + 1):
            for h in factor_monomials(n, j + d):
                for a in factor_monomials(n, j):
                    H.append(h)
                    A.append(a)
                    J.append(j)
        self.H = np.array(H, dtype=int)
        self.A = np.array(A, dtype=int)
        self.Jsp = np.array(J, dtype=float)
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(M, n + 1)) + 1j * rng.normal(size=(M, n + 1))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        F = self._span_vals(x)
        G = F.conj().T @ F / M
        levels: list[int] = []
        Q = np.zeros((len(H), 0), complex)
        for j in range(self.jmin, jmax + 1):
            idx = np.nonzero(self.Jsp == j)[0]
            C = np.zeros((len(H), len(idx)), complex)
            C[idx, np.arange(len(idx))] = 1.0
            if Q.shape[1]:
                C = C - Q @ (Q.conj().T @ G @ C)  # remove lower levels
            S = C.conj().T @ G @ C
            lam, U = np.linalg.eigh(S)
            keep = lam > 1e-8 * max(lam.max(), 1e-300)
            Cn = C @ U[:, keep] / np.sqrt(lam[keep])
            Q = np.concatenate([Q, Cn], 1)
            levels += [j] * Cn.shape[1]
        self.C = Q  # spanning -> orthonormal new functions
        self.level = np.array(levels, dtype=int)
        self.K = int(Q.shape[1])
        self._torch_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    def _span_vals(self, x: np.ndarray) -> np.ndarray:
        h = eval_monomials(x, self.H)
        a = eval_monomials(x, self.A)
        r2 = np.sum(np.abs(x) ** 2, 1)
        return h * np.conj(a) * r2[:, None] ** (-self.Jsp)[None]

    def eval(self, x: np.ndarray, second: bool = False) -> list[np.ndarray]:
        """Evaluate values ``(n, K)``, ``d/dx (n, K, n+1)``, ``d/dxbar (n, K, n+1)``,
        and optionally ``d dbar (n, K, n+1, n+1)``.
        """
        h, dh = eval_monomials(x, self.H, deriv=True)
        a, da = eval_monomials(x, self.A, deriv=True)
        r2 = np.sum(np.abs(x) ** 2, 1)
        el = r2[:, None] ** (-self.Jsp)[None]
        dl = self.Jsp[None, :, None] * (np.conj(x) / r2[:, None])[:, None, :]  # d_m l
        Uh = dh - h[..., None] * dl  # (n, S, m)
        Va = da - a[..., None] * dl
        val = h * np.conj(a) * el
        dv = (el * np.conj(a))[..., None] * Uh
        dbv = (el * h)[..., None] * np.conj(Va)
        out = [
            val @ self.C,
            np.tensordot(dv, self.C, axes=([1], [0])).transpose(0, 2, 1),
            np.tensordot(dbv, self.C, axes=([1], [0])).transpose(0, 2, 1),
        ]
        if second:
            fs = (
                np.eye(self.n + 1)[None] / r2[:, None, None]
                - np.einsum("nm,nk->nmk", np.conj(x), x) / r2[:, None, None] ** 2
            )
            dd = el[..., None, None] * (
                Uh[..., :, None] * np.conj(Va)[..., None, :]
                - (h * np.conj(a))[..., None, None]
                * self.Jsp[None, :, None, None]
                * fs[:, None]
            )
            out.append(
                np.tensordot(dd, self.C, axes=([1], [0])).transpose(0, 3, 1, 2)
            )
        return out

    def _get_torch_buffers(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        cached = self._torch_cache.get(key)
        if cached is None:
            real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
            H_t = torch.from_numpy(self.H).to(device=device, dtype=torch.long)
            A_t = torch.from_numpy(self.A).to(device=device, dtype=torch.long)
            Jsp_t = torch.from_numpy(self.Jsp).to(device=device, dtype=real_dtype)
            C_t = torch.from_numpy(self.C).to(device=device, dtype=dtype)
            cached = (H_t, A_t, Jsp_t, C_t)
            self._torch_cache[key] = cached
        return cached  # type: ignore[return-value]

    def eval_torch(
        self, x: torch.Tensor, second: bool = False
    ) -> list[torch.Tensor]:
        """GPU/CPU PyTorch evaluation matching :meth:`eval`."""
        H_t, A_t, Jsp_t, C_t = self._get_torch_buffers(x.device, x.dtype)
        h, dh = eval_monomials_torch(x, H_t, deriv=True)
        a, da = eval_monomials_torch(x, A_t, deriv=True)
        r2 = (x.real**2 + x.imag**2).sum(dim=1)
        el = r2[:, None] ** (-Jsp_t)[None]
        dl = Jsp_t[None, :, None] * (x.conj() / r2[:, None])[:, None, :]
        Uh = dh - h[..., None] * dl
        Va = da - a[..., None] * dl
        val = h * a.conj() * el
        dv = (el * a.conj())[..., None] * Uh
        dbv = (el * h)[..., None] * Va.conj()
        out = [
            val @ C_t,
            torch.tensordot(dv, C_t, dims=([1], [0])).permute(0, 2, 1),
            torch.tensordot(dbv, C_t, dims=([1], [0])).permute(0, 2, 1),
        ]
        if second:
            eye = torch.eye(self.n + 1, device=x.device, dtype=x.dtype)[None]
            fs = (
                eye / r2[:, None, None]
                - (x.conj().unsqueeze(2) * x.unsqueeze(1)) / (r2[:, None, None] ** 2)
            )
            dd = el[..., None, None] * (
                Uh[..., :, None] * Va.conj()[..., None, :]
                - (h * a.conj())[..., None, None]
                * Jsp_t[None, :, None, None]
                * fs[:, None]
            )
            out.append(
                torch.tensordot(dd, C_t, dims=([1], [0])).permute(0, 3, 1, 2)
            )
        return out


class TensorBasis:
    """Non-redundant tensor-product basis across projective factors of a CICY."""

    def __init__(
        self,
        cy: Any,
        d: Sequence[int],
        Jtot: int,
        seed: int = 0,
    ) -> None:
        self.cy = cy
        self.d = list(d)
        self.Jtot = int(Jtot)
        self.fac = [
            FactorLevels(
                cy.ambient[f],
                d[f],
                max(0, -d[f]) + Jtot,
                seed=seed + f,
            )
            for f in range(cy.F)
        ]
        combos = []
        lev = [fl.level - fl.jmin for fl in self.fac]
        for lv in itertools.product(*[range(Jtot + 1)] * cy.F):
            if sum(lv) > Jtot:
                continue
            sets = [np.nonzero(lev[f] == lv[f])[0] for f in range(cy.F)]
            combos += list(itertools.product(*sets))
        self.idx = np.array(combos, dtype=int)  # (B, F)
        self.B = len(self.idx)
        self._idx_cache: dict[torch.device, list[torch.Tensor]] = {}

    @classmethod
    def functions(cls, cy: Any, Jtot: int, seed: int = 0) -> "TensorBasis":
        """Build non-redundant scalar function basis (``d = 0``) up to total level ``Jtot``."""
        return cls(cy, [0] * cy.F, Jtot, seed=seed)

    @classmethod
    def sections(
        cls, cy: Any, d: Sequence[int], Js: int, seed: int = 0
    ) -> "TensorBasis":
        """Build non-redundant line-bundle section basis for ``O(d)`` up to excess level ``Js``."""
        return cls(cy, list(d), Js, seed=seed)

    def eval(
        self,
        Z: np.ndarray,
        J: np.ndarray,
        ginv: np.ndarray | None = None,
        second: bool = False,
        TF: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate ``f (n, B)``, local holomorphic derivative ``Q (n, 3, B)``,
        antiholomorphic derivative ``P (n, 3, B)``, and optionally ``lap = Lambda d dbar f (n, B)``.
        """
        del TF  # unused; FactorLevels computes second derivatives directly
        cy = self.cy
        vals, Qf, Pf, Lf = [], [], [], []
        for f, fl in enumerate(self.fac):
            blk = cy.blocks[f]
            res = fl.eval(Z[:, blk], second=second)
            Jf = J[:, blk, :]  # (n, n_f+1, 3)
            vals.append(res[0])
            Qf.append(np.einsum("nkm,nma->nak", res[1], Jf))
            Pf.append(np.einsum("nkm,nma->nak", res[2], np.conj(Jf)))
            if second:
                if ginv is None:
                    raise ValueError("ginv is required when second=True")
                M = np.einsum("nma,nkmq,nqb->nkab", Jf, res[3], np.conj(Jf))
                Lf.append(np.einsum("nba,nkab->nk", ginv, M))
        F = cy.F
        g = [vals[f][:, self.idx[:, f]] for f in range(F)]  # (n, B) each
        prod_all = np.prod(g, axis=0)
        one = np.ones_like(g[0])
        others = [
            np.prod([one] + [g[k] for k in range(F) if k != f], axis=0)
            for f in range(F)
        ]
        f_val = prod_all
        Q = sum(
            Qf[f][:, :, self.idx[:, f]] * others[f][:, None, :]
            for f in range(F)
        )
        P = sum(
            Pf[f][:, :, self.idx[:, f]] * others[f][:, None, :]
            for f in range(F)
        )
        out = dict(f=f_val, Q=Q, P=P)
        if second:
            lap = sum(Lf[f][:, self.idx[:, f]] * others[f] for f in range(F))
            for f in range(F):
                for k in range(F):
                    if k == f:
                        continue
                    rest = np.prod(
                        [one] + [g[m] for m in range(F) if m not in (f, k)],
                        axis=0,
                    )
                    cross = np.einsum(
                        "nib,nij,njb->nb",
                        Pf[k][:, :, self.idx[:, k]],
                        ginv,
                        Qf[f][:, :, self.idx[:, f]],
                    )
                    lap = lap + cross * rest
            out["lap"] = lap
        return out

    def _get_idx_torch(self, device: torch.device) -> list[torch.Tensor]:
        cached = self._idx_cache.get(device)
        if cached is None:
            cached = [
                torch.from_numpy(self.idx[:, f]).to(device=device, dtype=torch.long)
                for f in range(self.cy.F)
            ]
            self._idx_cache[device] = cached
        return cached

    def eval_torch(
        self,
        Z: torch.Tensor,
        J: torch.Tensor,
        ginv: torch.Tensor | None = None,
        second: bool = False,
        TF: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """GPU/CPU PyTorch evaluation matching :meth:`eval`."""
        del TF
        cy = self.cy
        idxs = self._get_idx_torch(Z.device)
        vals, Qf, Pf, Lf = [], [], [], []
        for f, fl in enumerate(self.fac):
            blk = cy.blocks[f]
            res = fl.eval_torch(Z[:, blk], second=second)
            Jf = J[:, blk, :]
            vals.append(res[0])
            Qf.append(torch.einsum("nkm,nma->nak", res[1], Jf))
            Pf.append(torch.einsum("nkm,nma->nak", res[2], Jf.conj()))
            if second:
                if ginv is None:
                    raise ValueError("ginv is required when second=True")
                M = torch.einsum("nma,nkmq,nqb->nkab", Jf, res[3], Jf.conj())
                Lf.append(torch.einsum("nba,nkab->nk", ginv, M))
        F = cy.F
        g = [vals[f][:, idxs[f]] for f in range(F)]
        f_val = g[0]
        for k in range(1, F):
            f_val = f_val * g[k]

        others = []
        for f in range(F):
            prod = torch.ones_like(g[0])
            for k in range(F):
                if k != f:
                    prod = prod * g[k]
            others.append(prod)

        Q = Qf[0][:, :, idxs[0]] * others[0][:, None, :]
        P = Pf[0][:, :, idxs[0]] * others[0][:, None, :]
        for f in range(1, F):
            Q = Q + Qf[f][:, :, idxs[f]] * others[f][:, None, :]
            P = P + Pf[f][:, :, idxs[f]] * others[f][:, None, :]

        out = dict(f=f_val, Q=Q, P=P)
        if second:
            lap = Lf[0][:, idxs[0]] * others[0]
            for f in range(1, F):
                lap = lap + Lf[f][:, idxs[f]] * others[f]
            for f in range(F):
                for k in range(F):
                    if k == f:
                        continue
                    rest = torch.ones_like(g[0])
                    for m in range(F):
                        if m not in (f, k):
                            rest = rest * g[m]
                    cross = torch.einsum(
                        "nib,nij,njb->nb",
                        Pf[k][:, :, idxs[k]],
                        ginv,
                        Qf[f][:, :, idxs[f]],
                    )
                    lap = lap + cross * rest
            out["lap"] = lap
        return out
