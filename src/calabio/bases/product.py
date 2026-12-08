"""Redundant monomial-product basis for functions and line-bundle sections on CICYs (CPU/GPU)."""
from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np
import torch

from calabio.core.monomials_torch import eval_monomials_torch, fs_G_torch, pullback_torch
from calabio.geometry.cicy import pullback
from calabio.geometry.monomials import eval_monomials, factor_monomials


class ProductBasis:
    """Monomial-product spanning set for functions or line-bundle sections."""

    def __init__(
        self,
        cy: Any,
        d: Sequence[int],
        jvecs: Sequence[Sequence[int]],
    ) -> None:
        """All ``h conj(a) / prod |x_f|^{2 j_f}`` with ``deg h = j + d``, ``deg a = j``."""
        H, A, Jv = [], [], []
        for j in jvecs:
            hs = [factor_monomials(cy.ambient[f], j[f] + d[f]) for f in range(cy.F)]
            as_ = [factor_monomials(cy.ambient[f], j[f]) for f in range(cy.F)]
            for hcomb in itertools.product(*hs):
                for acomb in itertools.product(*as_):
                    H.append(sum(map(list, hcomb), []))
                    A.append(sum(map(list, acomb), []))
                    Jv.append(list(j))
        self.H = np.array(H, dtype=int)
        self.A = np.array(A, dtype=int)
        self.J = np.array(Jv, dtype=float)
        self.d = list(d)
        self.B = len(H)
        self.cy = cy
        self._torch_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    @classmethod
    def functions(cls, cy: Any, Jtot: int) -> "ProductBasis":
        """Build scalar function basis (``d = 0``) at total degree ``Jtot``."""
        js = [
            j
            for j in itertools.product(range(Jtot + 1), repeat=cy.F)
            if sum(j) == Jtot
        ]
        return cls(cy, [0] * cy.F, js)

    @classmethod
    def sections(cls, cy: Any, d: Sequence[int], Js: int) -> "ProductBasis":
        """Build line-bundle section basis for ``O(d)`` at excess degree ``Js``."""
        jmin = [max(0, -x) for x in d]
        js = [
            tuple(m + e for m, e in zip(jmin, ex))
            for ex in itertools.product(range(Js + 1), repeat=cy.F)
            if sum(ex) == Js
        ]
        return cls(cy, list(d), js)

    def eval(
        self,
        Z: np.ndarray,
        J: np.ndarray,
        ginv: np.ndarray | None = None,
        second: bool = False,
        TF: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate values ``f (n, B)``, local holomorphic derivative ``Q (n, 3, B)``,
        antiholomorphic derivative ``P (n, 3, B)``, and optionally ``lap = Lambda d dbar f (n, B)``.
        """
        cy = self.cy
        h, dh = eval_monomials(Z, self.H, deriv=True)
        a, da = eval_monomials(Z, self.A, deriv=True)
        r2 = np.stack(
            [np.sum(np.abs(Z[:, b]) ** 2, 1) for b in cy.blocks], 1
        )  # (n, F)
        el = np.exp(-np.log(r2) @ self.J.T)  # (n, B)
        q = np.conj(Z) / r2[:, cy.block_of]  # (n, nh)
        jx = self.J[:, cy.block_of]  # (B, nh)
        dl = jx[None] * q[:, None, :]  # (n, B, nh)
        u = np.einsum("nbm,nma->nab", dh - h[..., None] * dl, J)
        v = np.einsum("nbm,nma->nab", da - a[..., None] * dl, J)
        f_val = h * np.conj(a) * el
        Q = (el * np.conj(a))[:, None, :] * u  # d f (holomorphic), local
        P = (el * h)[:, None, :] * np.conj(v)  # dbar f, local
        out = dict(f=f_val, Q=Q, P=P, h=h, a=a, el=el, u=u, v=v)
        if second:
            if ginv is None:
                raise ValueError("ginv is required when second=True")
            if TF is None:
                TF = np.stack(
                    [
                        np.real(
                            np.einsum(
                                "nij,nji->n",
                                ginv,
                                pullback(cy.fs_G(Z, np.eye(cy.F)[f]), J),
                            )
                        )
                        for f in range(cy.F)
                    ],
                    1,
                )
            t1 = np.einsum("nib,nij,njb->nb", np.conj(v), ginv, u)
            t2 = h * np.conj(a) * (TF @ self.J.T)
            out["lap"] = el * (t1 - t2)
        return out

    def _get_torch_buffers(
        self, device: torch.device, real_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (device, real_dtype)
        cached = self._torch_cache.get(key)
        if cached is None:
            H_t = torch.from_numpy(self.H).to(device=device, dtype=torch.long)
            A_t = torch.from_numpy(self.A).to(device=device, dtype=torch.long)
            J_t = torch.from_numpy(self.J).to(device=device, dtype=real_dtype)
            block_of = torch.from_numpy(self.cy.block_of).to(device=device, dtype=torch.long)
            jx = J_t[:, block_of]
            cached = (H_t, A_t, J_t, block_of, jx)
            self._torch_cache[key] = cached
        return cached  # type: ignore[return-value]

    def eval_torch(
        self,
        Z: torch.Tensor,
        J: torch.Tensor,
        ginv: torch.Tensor | None = None,
        second: bool = False,
        TF: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """GPU/CPU PyTorch evaluation matching :meth:`eval`."""
        cy = self.cy
        real_dtype = Z.real.dtype
        H_t, A_t, J_t, block_of, jx = self._get_torch_buffers(Z.device, real_dtype)
        h, dh = eval_monomials_torch(Z, H_t, deriv=True)
        a, da = eval_monomials_torch(Z, A_t, deriv=True)
        r2 = torch.stack(
            [(Z[:, b].real ** 2 + Z[:, b].imag ** 2).sum(dim=1) for b in cy.blocks],
            dim=1,
        )  # (n, F)
        el = torch.exp(-torch.log(r2) @ J_t.T)  # (n, B)
        q = Z.conj() / r2[:, block_of]  # (n, nh)
        dl = jx[None] * q[:, None, :]  # (n, B, nh)
        u = torch.einsum("nbm,nma->nab", dh - h[..., None] * dl, J)
        v = torch.einsum("nbm,nma->nab", da - a[..., None] * dl, J)
        f_val = h * a.conj() * el
        Q = (el * a.conj())[:, None, :] * u
        P = (el * h)[:, None, :] * v.conj()
        out = dict(f=f_val, Q=Q, P=P)
        if second:
            if ginv is None:
                raise ValueError("ginv is required when second=True")
            if TF is None:
                tf_list = []
                for f in range(cy.F):
                    tf_vec = [1.0 if g_idx == f else 0.0 for g_idx in range(cy.F)]
                    g_f = pullback_torch(fs_G_torch(Z, cy.blocks, tf_vec), J)
                    tf_list.append(torch.einsum("nij,nji->n", ginv, g_f).real)
                TF = torch.stack(tf_list, dim=1)
            t1 = torch.einsum("nib,nij,njb->nb", v.conj(), ginv, u)
            t2 = h * a.conj() * (TF @ J_t.T)
            out["lap"] = el * (t1 - t2)
        return out
