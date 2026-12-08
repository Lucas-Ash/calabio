"""GPU-accelerated matrix-free generalized eigensolvers (LOBPCG) and Weyl's law diagnostics.

Enables Kaluza-Klein spectroscopy on large function/form bases ``B`` without allocating
``O(B^2)`` matrices, computing the lowest ``k`` eigenpairs of ``E v = lam O v`` using only
chunked GPU matrix-vector products ``V -> (E @ V, O @ V)``.
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import torch

from calabio.core.device import DeviceContext, resolve_device
from .background import Geometry


# ----------------------------------------------------------------------------
# 1. Weyl's Law Asymptotic Counting Diagnostics
# ----------------------------------------------------------------------------


def weyl_law_count(lam: np.ndarray | float, vol: float = 1.0, real_dim: int = 6) -> np.ndarray:
    """Exact leading Weyl asymptotic count ``N_Weyl(Lambda)`` for a compact Riemannian manifold.

    For a 6-real-dimensional manifold (Calabi-Yau threefold or ``CP^3`` / ``T^6``) with
    Riemannian volume ``vol`` and positive Laplace-Beltrami operator ``Delta = -2 g^{a bbar} d_a d_bbar``:
        ``N_Weyl(Lambda) = (omega_6 / (2 pi)^6) * vol * Lambda^3 = vol / (384 pi^3) * Lambda^3``.
    """
    from math import gamma

    lam_arr = np.asarray(lam, dtype=float)
    omega_d = (np.pi ** (real_dim / 2.0)) / gamma(real_dim / 2.0 + 1.0)
    coeff = omega_d * vol / ((2.0 * np.pi) ** real_dim)
    return coeff * np.power(np.maximum(lam_arr, 0.0), real_dim / 2.0)


def weyl_diagnostics(eigs: np.ndarray, vol: float = 1.0) -> dict[str, Any]:
    """Compare empirical staircase ``N(Lambda)`` against Weyl's law ``N_Weyl(Lambda)``."""
    eigs_sorted = np.sort(np.real(np.asarray(eigs, dtype=float)))
    counts = np.arange(1, len(eigs_sorted) + 1, dtype=float)
    weyl = weyl_law_count(eigs_sorted, vol=vol, real_dim=6)
    pos = eigs_sorted > 1e-6
    ratio = np.where(weyl > 1e-12, counts / np.maximum(weyl, 1e-12), np.nan)
    return dict(
        eigs=eigs_sorted,
        empirical_count=counts,
        weyl_count=weyl,
        ratio=ratio,
        tail_ratio=float(np.nanmedian(ratio[pos][-max(1, int(0.3 * pos.sum())) :])) if np.any(pos) else float("nan"),
    )


# ----------------------------------------------------------------------------
# 2. Matrix-Free Scalar Laplacian Operator on GPU/CPU
# ----------------------------------------------------------------------------


class MatrixFreeScalarLaplacian:
    """Streams ``(E @ V, O @ V)`` on GPU/CPU without ever assembling ``O(B^2)`` matrices.

    Computes:
      * ``(O @ V) = sum_p v_p f(p)^dagger (f(p) @ V)``
      * ``(E @ V) = 2 * sum_p v_p (R^dagger db(p))^dagger ((R^dagger db(p)) @ V)``
    plus exact diagonals ``diag(E), diag(O)`` in a single streaming pass for Jacobi preconditioning.
    """

    def __init__(
        self,
        geo: Geometry,
        basis: Any,
        *,
        chunk: int = 2000,
        cache_limit_mb: float = 1024.0,
        device: str | torch.device = "auto",
    ) -> None:
        self.geo = geo
        self.basis = basis
        self.B = int(basis.B)
        self.chunk = int(chunk)
        self.device = resolve_device(device)
        self.ctx = DeviceContext.create(device=self.device, precision="fp64")
        # Cache weighted (F, Y) blocks on device when total footprint fits comfortably in cache_limit_mb
        est_mb = (112.0 * geo.n * self.B) / (1024.0 * 1024.0)
        self._cached_chunks: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if est_mb <= cache_limit_mb else None
        self.diag_E, self.diag_O = self._compute_diagonals()

    def _compute_diagonals(self) -> tuple[torch.Tensor, torch.Tensor]:
        dE = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        dO = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            for _, ch in self.geo.torch_chunks(self.chunk, self.ctx):
                d = self.basis.eval_torch(ch["Z"], ch["J"])
                v = ch["v"]
                sv = torch.sqrt(v)
                f_w = d["f"] * sv[:, None]  # (nc, B)
                R = ch["R"]
                YQ = R.transpose(1, 2).conj() @ d["Q"]
                YP = R.transpose(1, 2) @ d["P"]
                nc = YQ.shape[0]
                Y_w = (torch.cat((YQ, YP), dim=1) * sv[:, None, None]).reshape(nc * 6, self.B)
                dO = dO + (f_w.real**2 + f_w.imag**2).sum(dim=0)
                dE = dE + (Y_w.real**2 + Y_w.imag**2).sum(dim=0)
                if self._cached_chunks is not None:
                    self._cached_chunks.append((f_w, Y_w))
        return dE, dO

    def matvec_EO(self, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply both ``E`` and ``O`` to a block of vectors ``V (B, m)`` in ONE streaming pass."""
        m = V.shape[1]
        EV = torch.zeros((self.B, m), dtype=torch.complex128, device=self.device)
        OV = torch.zeros((self.B, m), dtype=torch.complex128, device=self.device)
        with torch.no_grad():
            if self._cached_chunks is not None:
                for f_w, Y_w in self._cached_chunks:
                    OV = OV + f_w.conj().T @ (f_w @ V)
                    EV = EV + Y_w.conj().T @ (Y_w @ V)
                return EV, OV
            for _, ch in self.geo.torch_chunks(self.chunk, self.ctx):
                d = self.basis.eval_torch(ch["Z"], ch["J"])
                v = ch["v"]  # (nc,)
                f = d["f"]  # (nc, B)
                fV = f @ V  # (nc, m)
                OV = OV + f.conj().T @ (v[:, None] * fV)

                R = ch["R"]
                YQ = R.transpose(1, 2).conj() @ d["Q"]  # (nc, 3, B)
                YP = R.transpose(1, 2) @ d["P"]  # (nc, 3, B)
                nc = YQ.shape[0]
                Y = torch.cat((YQ, YP), dim=1).reshape(nc * 6, self.B)
                w_flat = v[:, None].expand(nc, 6).reshape(nc * 6, 1)
                YV = Y @ V  # (nc*6, m)
                EV = EV + Y.conj().T @ (w_flat * YV)
        return EV, OV


# ----------------------------------------------------------------------------
# 3. Preconditioned Complex Hermitian LOBPCG for Generalized Eigenproblems
# ----------------------------------------------------------------------------


def _o_orthonormalize(
    U: torch.Tensor,
    OU: torch.Tensor,
    tol: float = 1e-11,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Orthonormalize columns of ``U`` in the ``O``-inner product, dropping near-null directions.

    Returns ``(U_orth, OU_orth, transform_T)`` with ``U_orth^H @ OU_orth = I``.
    """
    G = U.conj().T @ OU
    G = 0.5 * (G + G.conj().T)
    evals, evecs = torch.linalg.eigh(G)
    scale = float(evals.max().item()) if len(evals) > 0 else 0.0
    keep = evals > tol * max(scale, 1e-30)
    if not torch.any(keep):
        return U[:, :0], OU[:, :0], evecs[:, :0]
    T = evecs[:, keep] / torch.sqrt(evals[keep])[None, :]
    return U @ T, OU @ T, T


def lobpcg_generalized(
    matvec_EO: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    B: int,
    k: int,
    *,
    diag_E: torch.Tensor | None = None,
    diag_O: torch.Tensor | None = None,
    extra_block: int = 8,
    max_iter: int = 120,
    tol: float = 1e-8,
    ortho_tol: float = 1e-11,
    seed: int = 0,
    device: str | torch.device = "auto",
) -> dict[str, Any]:
    """Preconditioned complex Hermitian LOBPCG for the lowest ``k`` eigenpairs of ``E v = lam O v``.

    Uses ONLY block matrix-vector products ``matvec_EO(V) -> (E @ V, O @ V)``, making memory
    ``O(B * k)`` instead of ``O(B^2)``! Handles semi-definite ``O`` cleanly by filtering
    null directions via ``ortho_tol``.
    """
    dev = resolve_device(device)
    t0 = time.perf_counter()
    m = min(k + extra_block, B)

    # Diagonal Jacobi preconditioner M^{-1} ~ (diag_E + shift * diag_O)^{-1}
    if diag_E is not None and diag_O is not None:
        dE = diag_E.to(device=dev, dtype=torch.float64)
        dO = diag_O.to(device=dev, dtype=torch.float64)
        shift = float(torch.median(dE / dO.clamp(min=1e-12)).item()) * 0.25
        precond = 1.0 / (dE + max(shift, 1.0) * dO).clamp(min=1e-12)
    else:
        precond = None

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    X0_re = torch.randn((B, m), generator=gen, dtype=torch.float64)
    X0_im = torch.randn((B, m), generator=gen, dtype=torch.float64)
    X = torch.complex(X0_re, X0_im).to(device=dev)
    if diag_O is not None:
        X = X / torch.sqrt(diag_O.to(device=dev, dtype=torch.float64).clamp(min=1e-12))[:, None]

    with torch.no_grad():
        EX, OX = matvec_EO(X)
        # Initial Rayleigh-Ritz in O-metric
        X, OX, T0 = _o_orthonormalize(X, OX, tol=ortho_tol)
        EX = EX @ T0
        H0 = X.conj().T @ EX
        H0 = 0.5 * (H0 + H0.conj().T)
        lam, C = torch.linalg.eigh(H0)
        X = X @ C
        EX = EX @ C
        OX = OX @ C
        m = X.shape[1]

        P: torch.Tensor | None = None
        EP: torch.Tensor | None = None
        OP: torch.Tensor | None = None

        res_hist: list[float] = []
        converged = False
        it_done = 0

        for it in range(1, max_iter + 1):
            it_done = it
            # Residuals R = E X - O X diag(lam)
            R = EX - OX * lam[None, :]
            # Relative residual norms for the target k eigenpairs
            r_norms = torch.linalg.norm(R[:, : min(k, m)], dim=0)
            scale_n = torch.linalg.norm(EX[:, : min(k, m)], dim=0) + 1.0
            max_rel_res = float((r_norms / scale_n).max().item())
            res_hist.append(max_rel_res)
            if max_rel_res < tol:
                converged = True
                break

            # Select active (unconverged) residuals to keep search subspace well-conditioned
            all_rel = torch.linalg.norm(R, dim=0) / (torch.linalg.norm(EX, dim=0) + 1.0)
            active = all_rel > (0.25 * tol)
            if not torch.any(active):
                converged = True
                break

            W = R[:, active]
            if precond is not None:
                W = precond[:, None] * W
            # Two-pass O-orthogonalization of W against X (prevents loss of orthogonality)
            for _ in range(2):
                W = W - X @ (OX.conj().T @ W)
            wn = torch.linalg.norm(W, dim=0)
            keep_w = wn > 1e-12
            if torch.any(keep_w):
                W = W[:, keep_w] / wn[keep_w][None, :]
                EW, OW = matvec_EO(W)
                W, OW, Tw = _o_orthonormalize(W, OW, tol=1e-7)
                EW = EW @ Tw
            else:
                W = X[:, :0]
                EW = EX[:, :0]
                OW = OX[:, :0]

            # Build trial subspace S = [X, W, P] with strictly O-orthonormalized P
            blocks_U = [X]
            blocks_EU = [EX]
            blocks_OU = [OX]
            if W.shape[1] > 0:
                blocks_U.append(W)
                blocks_EU.append(EW)
                blocks_OU.append(OW)
            if P is not None and P.shape[1] > 0:
                P_cur, EP_cur, OP_cur = P, EP, OP
                # Two-pass O-orthogonalization of P against X and W
                for _ in range(2):
                    proj_x = OX.conj().T @ P_cur
                    P_cur = P_cur - X @ proj_x
                    EP_cur = EP_cur - EX @ proj_x
                    OP_cur = OP_cur - OX @ proj_x
                    if W.shape[1] > 0:
                        proj_w = OW.conj().T @ P_cur
                        P_cur = P_cur - W @ proj_w
                        EP_cur = EP_cur - EW @ proj_w
                        OP_cur = OP_cur - OW @ proj_w
                # Drop near-zero P columns BEFORE normalizing to prevent roundoff amplification!
                p_onorm = torch.real(torch.sum(P_cur.conj() * OP_cur, dim=0))
                keep_p = p_onorm > 1e-10
                if torch.any(keep_p):
                    inv_n = 1.0 / torch.sqrt(p_onorm[keep_p])
                    P_cur = P_cur[:, keep_p] * inv_n[None, :]
                    EP_cur = EP_cur[:, keep_p] * inv_n[None, :]
                    OP_cur = OP_cur[:, keep_p] * inv_n[None, :]
                    P_cur, OP_cur, Tp = _o_orthonormalize(P_cur, OP_cur, tol=1e-6)
                    EP_cur = EP_cur @ Tp
                    if P_cur.shape[1] > 0:
                        blocks_U.append(P_cur)
                        blocks_EU.append(EP_cur)
                        blocks_OU.append(OP_cur)

            U = torch.cat(blocks_U, dim=1)
            EU = torch.cat(blocks_EU, dim=1)
            OU = torch.cat(blocks_OU, dim=1)

            # Final Rayleigh-Ritz in strictly conditioned O-orthonormal basis
            U, OU, Tu = _o_orthonormalize(U, OU, tol=1e-8)
            EU = EU @ Tu
            H_sub = U.conj().T @ EU
            H_sub = 0.5 * (H_sub + H_sub.conj().T)
            lam_sub, C_sub = torch.linalg.eigh(H_sub)

            m_keep = min(m, C_sub.shape[1])
            C_x = C_sub[:, :m_keep]
            X_new = U @ C_x
            EX_new = EU @ C_x
            OX_new = OU @ C_x

            # Conjugate direction P = X_new - X (X^H O X_new) (exact active updates only)
            proj_x = OX.conj().T @ X_new
            P_cand = X_new - X @ proj_x
            EP_cand = EX_new - EX @ proj_x
            OP_cand = OX_new - OX @ proj_x
            p_on = torch.real(torch.sum(P_cand.conj() * OP_cand, dim=0))
            keep_p = p_on > 1e-10
            if torch.any(keep_p):
                inv_n = 1.0 / torch.sqrt(p_on[keep_p])
                P = P_cand[:, keep_p] * inv_n[None, :]
                EP = EP_cand[:, keep_p] * inv_n[None, :]
                OP = OP_cand[:, keep_p] * inv_n[None, :]
            else:
                P = EP = OP = None

            X, EX, OX = X_new, EX_new, OX_new
            lam = lam_sub[:m_keep]

        k_out = min(k, X.shape[1])
        return dict(
            eigenvalues=lam[:k_out].cpu().numpy(),
            eigenvectors=X[:, :k_out].cpu().numpy(),
            converged=converged,
            iterations=it_done,
            residual_history=res_hist,
            wall_time=time.perf_counter() - t0,
        )
