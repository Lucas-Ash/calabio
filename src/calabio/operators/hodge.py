"""Higher-form (0,q) Hodge Laplacians and bundle-valued Dolbeault Laplacians (CPU/GPU).

Implements the Riemannian Hodge-de Rham / Dolbeault operator
    ``2 Delta_{dbar, L} = 2 (dbar dbar_H^dagger + dbar_H^dagger dbar)``
matching ``calabio``'s scalar Laplacian normalization ``Delta_0 = 2 dbar^dagger dbar = -2 g^{a bbar} d_a d_bbar``
(so exact ``(0,1)``-forms ``dbar f`` share the exact same eigenvalues as scalar eigenfunctions ``f``!).

Components:
  * :func:`torus6_hodge_spectrum` — exact flat 6-torus ``T^6 = (C / (Z + i Z))^3`` benchmark
    for all ``(0, q)``-forms (``q = 0, 1, 2, 3``), verifying exact Betti numbers ``(1, 3, 3, 1)``,
    shell multiplicities ``(12, 36, 36, 12)``, and Hodge duality ``spec(0,1) == spec(0,2)``.
  * :class:`LocalAxisStencil` — precomputed exact curved-IFT 13-point coordinate-axis stencil
    ``[0, +-h e_a, +-i h e_a]`` on ``ProjectiveSpace3`` or any ``CICY``.
  * :class:`Form01Basis` — smooth globally-defined ``(0,1)``-form spanning basis ``f_b(Z) theta^{(f,i,j)}(Z)``.
  * :class:`BundleForm01Basis` — complete ``Omega^{0,1}(X, L)`` spanning basis combining ambient
    cohomology reps ``nu_I``, exact modes ``dbar s_b``, and transverse modes ``f_m nu_I``.
  * :func:`hodge01_laplacian_matrices` — exact weak Galerkin matrices ``(E, O)`` on GPU/CPU for
    both trivial ``(0,1)``-forms (``H = 1``) and line-bundle-valued ``(0,1)``-forms (``H = H_0 e^{-psi}``).
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Sequence

import numpy as np
import torch

from calabio.bases.tensor import TensorBasis
from calabio.core.device import DeviceContext, resolve_device
from calabio.geometry.cicy import CICY, ProjectiveSpace3
from calabio.metrics.verify import _extract_chart_data, _lift_local_displacement
from .background import Geometry
from .laplacian import spectrum


# ----------------------------------------------------------------------------
# 1. Exact Flat 6-Torus T^6 (0, q)-Form Hodge Benchmark (q = 0, 1, 2, 3)
# ----------------------------------------------------------------------------


def torus6_hodge_spectrum(
    max_shell: int = 1,
    n_points: int = 4096,
    seed: int = 0,
    *,
    grid_n: int | None = 4,
    device: str | torch.device = "auto",
) -> dict[str, Any]:
    """Compute weak Galerkin ``2 Delta_dbar`` spectra on flat unit-volume ``T^6 = (C / (Z + iZ))^3``.

    Evaluates the exact weak inner products ``<2 dbar alpha, dbar beta> + <2 dbar^dagger alpha, dbar^dagger beta>``
    using the Fourier basis ``e^{2 pi i (m . x + n . y)} dbar z^I`` for ``||m||^2 + ||n||^2 <= max_shell``
    across all form degrees ``q = 0, 1, 2, 3``.

    When ``grid_n`` is set (default ``4``, giving ``4^6 = 4096`` points, exact for all modes
    ``|k_i| <= 1``), quadrature on ``[0, 1)^6`` is exact; pass ``grid_n=None`` for Monte Carlo sampling.
    """
    dev = resolve_device(device)
    if grid_n is not None:
        g1 = np.arange(grid_n, dtype=float) / float(grid_n)
        mesh = np.meshgrid(*([g1] * 6), indexing="ij")
        xy = np.stack([m.ravel() for m in mesh], axis=1)
        n_points = len(xy)
    else:
        rng = np.random.default_rng(seed)
        xy = rng.uniform(0.0, 1.0, size=(n_points, 6))
    x = torch.from_numpy(xy[:, :3]).to(device=dev, dtype=torch.float64)
    y = torch.from_numpy(xy[:, 3:]).to(device=dev, dtype=torch.float64)

    # Enumerate integer lattice vectors (m, n) in Z^6 with ||m||^2 + ||n||^2 <= max_shell
    r_max = int(np.floor(np.sqrt(max_shell)))
    vecs = [
        k
        for k in itertools.product(range(-r_max, r_max + 1), repeat=6)
        if sum(v * v for v in k) <= max_shell
    ]
    K_np = np.array(vecs, dtype=float)  # (M, 6)
    M = len(K_np)
    Km = torch.from_numpy(K_np[:, :3]).to(device=dev, dtype=torch.float64)  # (M, 3)
    Kn = torch.from_numpy(K_np[:, 3:]).to(device=dev, dtype=torch.float64)  # (M, 3)

    # Scalar Fourier modes phi_j(x, y) = exp(2 pi i (m_j . x + n_j . y)), shape (n, M)
    phase = 2.0 * np.pi * (x @ Km.T + y @ Kn.T)
    phi = torch.complex(torch.cos(phase), torch.sin(phase))  # (n, M)
    # Exact Wirtinger derivatives of phi_j:
    # d_a phi = 1/2 (d/dx_a - i d/dy_a) phi = pi (i m_a + n_a) phi
    # d_abar phi = 1/2 (d/dx_a + i d/dy_a) phi = pi (i m_a - n_a) phi
    coeff_d = np.pi * torch.complex(Kn, Km)    # (M, 3): n_a + i m_a
    coeff_db = np.pi * torch.complex(-Kn, Km)  # (M, 3): -n_a + i m_a

    # Flat metric g_{a bbar} = 1/2 delta_{ab} => g^{a bbar} = 2 delta^{ab}; weights v = 1/n
    inv_n = 1.0 / float(n_points)
    g_inv_s = 2.0

    # Helper to solve E v = lam O v on GPU
    def _solve(E: torch.Tensor, O: torch.Tensor) -> np.ndarray:
        E = 0.5 * (E + E.conj().T)
        O = 0.5 * (O + O.conj().T)
        lam_o, U_o = torch.linalg.eigh(O)
        keep = lam_o > 1e-10 * lam_o.max()
        T = U_o[:, keep] / torch.sqrt(lam_o[keep])[None, :]
        H = T.conj().T @ E @ T
        H = 0.5 * (H + H.conj().T)
        return torch.linalg.eigvalsh(H).cpu().numpy()

    spectra: dict[int, np.ndarray] = {}
    with torch.no_grad():
        # Scalar Gram matrix G_phi = (1/n) phi^dagger phi (M, M) -> equals I_M as n -> inf!
        # Keep explicit MC integration so the Galerkin pipeline is tested end-to-end numerically!
        # q = 0: basis phi_j (M modes)
        O0 = inv_n * (phi.conj().T @ phi)
        # 2 <dbar phi_i, dbar phi_j>_g = 2 * g^{aa} sum_a conj(d_abar phi_i) (d_abar phi_j)
        E0 = torch.zeros_like(O0)
        for a in range(3):
            da_phi = phi * coeff_db[:, a][None, :]
            E0 = E0 + (2.0 * g_inv_s * inv_n) * (da_phi.conj().T @ da_phi)
        spectra[0] = _solve(E0, O0)

        # q = 1: basis e_{j, b} = phi_j dbar z^b (3M modes, indexed b*M + j)
        # <alpha, beta>_g = g^{bb} conj(alpha_b) beta_b
        O1 = torch.zeros((3 * M, 3 * M), dtype=torch.complex128, device=dev)
        E1 = torch.zeros_like(O1)
        for b in range(3):
            sl = slice(b * M, (b + 1) * M)
            O1[sl, sl] = g_inv_s * O0

        # dbar(phi_j dbar z^b) = sum_a (d_abar phi_j) dbar z^a ^ dbar z^b
        # 3 independent (0,2) components (p, q) in {(0,1), (0,2), (1,2)}:
        # component (p, q) has g^{pp} g^{qq} = 4, and for b=q gets +d_pbar phi, for b=p gets -d_qbar phi
        pairs = [(0, 1), (0, 2), (1, 2)]
        for p, q in pairs:
            D_pq = torch.zeros((n_points, 3 * M), dtype=torch.complex128, device=dev)
            D_pq[:, q * M : (q + 1) * M] = phi * coeff_db[:, p][None, :]
            D_pq[:, p * M : (p + 1) * M] = -phi * coeff_db[:, q][None, :]
            E1 = E1 + (2.0 * (g_inv_s**2) * inv_n) * (D_pq.conj().T @ D_pq)
        # dbar^dagger(phi_j dbar z^b) = -g^{bb} d_b phi_j
        D_adj1 = torch.zeros((n_points, 3 * M), dtype=torch.complex128, device=dev)
        for b in range(3):
            D_adj1[:, b * M : (b + 1) * M] = -g_inv_s * phi * coeff_d[:, b][None, :]
        E1 = E1 + (2.0 * inv_n) * (D_adj1.conj().T @ D_adj1)
        spectra[1] = _solve(E1, O1)

        # q = 2: basis e_{j, idx} = phi_j dbar z^{p} ^ dbar z^{q} for (p,q) in pairs (3M modes)
        O2 = torch.zeros((3 * M, 3 * M), dtype=torch.complex128, device=dev)
        E2 = torch.zeros_like(O2)
        for idx in range(3):
            sl = slice(idx * M, (idx + 1) * M)
            O2[sl, sl] = (g_inv_s**2) * O0
        # dbar(omega) = (d_0bar w_12 - d_1bar w_02 + d_2bar w_01) dbar z^0 ^ dbar z^1 ^ dbar z^2
        # pairs order: 0:(0,1), 1:(0,2), 2:(1,2)
        D_012 = torch.zeros((n_points, 3 * M), dtype=torch.complex128, device=dev)
        D_012[:, 2 * M : 3 * M] = phi * coeff_db[:, 0][None, :]
        D_012[:, 1 * M : 2 * M] = -phi * coeff_db[:, 1][None, :]
        D_012[:, 0 * M : 1 * M] = phi * coeff_db[:, 2][None, :]
        E2 = E2 + (2.0 * (g_inv_s**3) * inv_n) * (D_012.conj().T @ D_012)
        # (dbar^dagger omega)_b = -sum_a g^{aa} d_a omega_{a b}
        for b in range(3):
            Adj_b = torch.zeros((n_points, 3 * M), dtype=torch.complex128, device=dev)
            for idx, (p, q) in enumerate(pairs):
                if p == b:
                    # omega_{q b} = -omega_{p q} => -g^{qq} d_q (-w_{pq}) = +g^{qq} d_q w_{pq}
                    Adj_b[:, idx * M : (idx + 1) * M] = +g_inv_s * phi * coeff_d[:, q][None, :]
                elif q == b:
                    # omega_{p b} = +omega_{p q} => -g^{pp} d_p w_{pq}
                    Adj_b[:, idx * M : (idx + 1) * M] = -g_inv_s * phi * coeff_d[:, p][None, :]
            E2 = E2 + (2.0 * g_inv_s * inv_n) * (Adj_b.conj().T @ Adj_b)
        spectra[2] = _solve(E2, O2)

        # q = 3: basis phi_j dbar z^0 ^ dbar z^1 ^ dbar z^2 (M modes)
        O3 = (g_inv_s**3) * O0
        E3 = torch.zeros_like(O3)
        # (dbar^dagger tau)_{p q} = -g^{rr} d_r tau_{r p q} = -sgn(r, p, q) g^{rr} d_r phi_j
        for p, q in pairs:
            r = ({0, 1, 2} - {p, q}).pop()
            # (r, p, q) even for (0,1,2), (2,0,1); odd for (1,0,2)
            sgn = -1.0 if (r, p, q) == (1, 0, 2) else 1.0
            Adj_pq = -sgn * g_inv_s * phi * coeff_d[:, r][None, :]
            E3 = E3 + (2.0 * (g_inv_s**2) * inv_n) * (Adj_pq.conj().T @ Adj_pq)
        spectra[3] = _solve(E3, O3)

    exact_shells = sorted(4.0 * np.pi**2 * np.sum(K_np**2, axis=1))
    return dict(
        spectra=spectra,
        exact_scalar_eigs=np.array(exact_shells, dtype=float),
        betti={q: int(np.sum(spectra[q] < 1e-6)) for q in range(4)},
        n_modes=M,
    )


# ----------------------------------------------------------------------------
# 2. Curved-Submanifold 13-Point Local Coordinate-Axis Stencil
# ----------------------------------------------------------------------------


class LocalAxisStencil:
    """Precomputed exact curved-IFT 13-point local axis stencil ``[0, +-h e_a, +-i h e_a]`` on ``X``."""

    def __init__(
        self,
        cy: CICY | ProjectiveSpace3,
        pts: dict[str, np.ndarray],
        g: np.ndarray,
        t: Sequence[float] | np.ndarray,
        *,
        h: float = 1e-4,
        device: str | torch.device = "auto",
    ) -> None:
        self.cy = cy
        self.h = float(h)
        self.device = resolve_device(device)
        self.t = [float(x) for x in t]

        chart = _extract_chart_data(cy, pts["Z"], patch_rank=0, rank=0)
        pts_c = dict(pts)
        pts_c["Z"] = chart["Z"]
        pts_c["J"] = chart["J"]
        self.geo = Geometry(cy, pts_c, g, self.t, device=self.device if self.device.type == "cuda" else None)
        self.n = self.geo.n

        # 13 points: [0, +h e0, -h e0, +ih e0, -ih e0, +h e1, ..., -ih e2]
        Z_list = [chart["Z"]]
        J_list = [chart["J"]]
        for a in range(3):
            for disp_val in (h, -h, 1j * h, -1j * h):
                dz = np.zeros((self.n, 3), dtype=complex)
                dz[:, a] = disp_val
                Zl, Jl = _lift_local_displacement(cy, chart, dz, newton_steps=4)
                Z_list.append(Zl)
                J_list.append(Jl)

        self.Z_st_np = np.stack(Z_list, axis=0)  # (13, n, nh)
        self.J_st_np = np.stack(J_list, axis=0)  # (13, n, nh, 3)


# ----------------------------------------------------------------------------
# 3. Spanning (0,1)-Form Bases: Trivial & Line-Bundle-Valued
# ----------------------------------------------------------------------------


class Form01Basis:
    """Smooth global ``(0,1)``-form spanning basis ``alpha_{b, m} = f_b(Z) theta^{(m)}(Z)`` on ``X``.

    Here ``theta^{(f, i, j)} = (z_i / ||z_f||^2) sum_k P^{(f)}_{jk} dbar z_k`` are the
    exact horizontal, scale-invariant ambient ``(0,1)``-frame forms pulled back via ``J^*``,
    and ``f_b(Z)`` spans ``TensorBasis.functions(cy, J_fn)``.
    """

    def __init__(self, cy: CICY | ProjectiveSpace3, J_fn: int = 1) -> None:
        self.cy = cy
        self.J_fn = int(J_fn)
        self.fn_basis = TensorBasis.functions(cy, J_fn)
        self.n_frames = sum((n + 1) ** 2 for n in cy.ambient)
        self.B = self.fn_basis.B * self.n_frames

    def eval_torch(self, Z: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        """Evaluate all ``B`` ``(0,1)``-forms in local frame ``J``, returning ``(N, 3, B)`` complex128."""
        N = Z.shape[0]
        f_vals = self.fn_basis.eval_torch(Z, J)["f"]  # (N, B_fn)
        frames = []
        for blk in self.cy.blocks:
            z = Z[:, blk]  # (N, m)
            m = z.shape[1]
            r2 = (z.real**2 + z.imag**2).sum(dim=1).clamp(min=1e-30)  # (N,)
            # P_jk = delta_jk - conj(z_j) z_k / r^2 -> horizontal pullback: (P @ J_blk^*)_{j, a}
            J_blk_c = J[:, blk, :].conj()  # (N, m, 3)
            # z_dot_Jc = sum_k z_k conj(J_{k, a}) -> (N, 3)
            z_dot_Jc = torch.einsum("nk,nka->na", z, J_blk_c)
            # hor_{j, a} = J_blk_c[j, a] - conj(z_j) * z_dot_Jc[a] / r^2 -> (N, m, 3)
            hor = J_blk_c - (z.conj().unsqueeze(2) * z_dot_Jc.unsqueeze(1)) / r2[:, None, None]
            # theta^{(i, j)}_a = (z_i / r^2) * hor_{j, a} -> shape (N, m, m, 3) -> (N, 3, m*m)
            th = (z[:, :, None, None] / r2[:, None, None, None]) * hor[:, None, :, :]
            frames.append(th.permute(0, 3, 1, 2).reshape(N, 3, m * m))
        theta_all = torch.cat(frames, dim=2)  # (N, 3, n_frames)
        # Outer product f_b * theta_m -> (N, 3, B_fn * n_frames)
        out = f_vals[:, None, :, None] * theta_all[:, :, None, :]
        return out.reshape(N, 3, self.B)


class BundleForm01Basis:
    """Complete spanning basis for line-bundle-valued ``(0,1)``-forms ``Omega^{0,1}(X, L)``.

    Combines:
      1. Ambient ``dbar``-closed cohomology representatives ``nu_I`` (``h^1`` modes),
      2. Exact shifts ``dbar s_b`` for ``s_b in TensorBasis(cy, d, J_s)`` (longitudinal massive KK modes
         + exact harmonic projection subspace!),
      3. Transverse modes ``f_m(Z) nu_I(Z)`` for non-constant scalar functions ``f_m`` (transverse
         charged massive KK tower!).
    """

    def __init__(
        self,
        cy: CICY,
        d: Sequence[int],
        nu_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        J_s: int = 1,
        J_fn: int = 1,
    ) -> None:
        self.cy = cy
        self.d = list(d)
        self.nu_fn = nu_fn
        self.sec_basis = TensorBasis(cy, self.d, J_s)
        self.fn_basis = TensorBasis.functions(cy, J_fn) if J_fn >= 1 else None
        # Probe h1 dimension on a dummy point? Wait: defer B until first call or infer from nu_fn
        self._B: int | None = None

    def eval_torch(self, Z: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        """Evaluate all ``(0,1)``-forms in ``Omega^{0,1}(X, L)``, returning ``(N, 3, B)`` complex128."""
        Z_np = Z.detach().cpu().numpy()
        J_np = J.detach().cpu().numpy()
        nu_np = self.nu_fn(Z_np, J_np)  # (N, 3, h1)
        nu_t = torch.from_numpy(nu_np).to(device=Z.device, dtype=torch.complex128)
        N, _, h1 = nu_t.shape

        blocks = [nu_t]
        # Exact modes dbar s_b (N, 3, B_sec) — stored as key 'P' in TensorBasis.eval_torch!
        db_s = self.sec_basis.eval_torch(Z, J)["P"]  # (N, 3, B_sec)
        blocks.append(db_s)

        # Transverse modes f_m * nu_I (skip constant mode index 0 of fn_basis to avoid duplicating nu_I!)
        if self.fn_basis is not None and self.fn_basis.B > 1:
            f_nc = self.fn_basis.eval_torch(Z, J)["f"][:, 1:]  # (N, B_fn - 1)
            trans = (f_nc[:, None, :, None] * nu_t[:, :, None, :]).reshape(N, 3, f_nc.shape[1] * h1)
            blocks.append(trans)

        out = torch.cat(blocks, dim=2)
        self._B = out.shape[2]
        return out


# ----------------------------------------------------------------------------
# 4. Exact Weak Galerkin Matrices for 2 Delta_{dbar} and 2 Delta_{dbar, L}
# ----------------------------------------------------------------------------


def hodge01_laplacian_matrices(
    stencil: LocalAxisStencil,
    basis: Form01Basis | BundleForm01Basis | Any,
    *,
    H_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    chunk: int = 256,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble exact Hermitian PSD Galerkin matrices ``(E, O)`` for ``2 Delta_{dbar, H}`` on ``Omega^{0,1}``.

    Parameters
    ----------
    stencil : LocalAxisStencil
        Precomputed curved-IFT 13-point local axis stencil on ``X``.
    basis : Form01Basis or BundleForm01Basis
        Any object implementing ``eval_torch(Z, J) -> alpha (N, 3, B)``.
    H_fn : callable, optional
        Line-bundle fiber metric ``H_fn(Z) -> H (N,)`` real positive (e.g. ``H_0 e^{-psi}``).
        When ``None``, uses trivial bundle metric ``H == 1``.

    Returns
    -------
    E, O : np.ndarray, shape ``(B, B)`` complex128
        Exact weak Galerkin energy and overlap matrices for ``2 (dbar dbar_H^dagger + dbar_H^dagger dbar)``.
    """
    dev = stencil.device if device is None else resolve_device(device)
    h = stencil.h
    inv_2h = 1.0 / (2.0 * h)
    n = stencil.n

    E_t: torch.Tensor | None = None
    O_t: torch.Tensor | None = None

    with torch.no_grad():
        for a0 in range(0, n, chunk):
            sl = slice(a0, min(a0 + chunk, n))
            m = sl.stop - sl.start
            Z_ch = torch.from_numpy(stencil.Z_st_np[:, sl]).to(device=dev, dtype=torch.complex128)  # (13, m, nh)
            J_ch = torch.from_numpy(stencil.J_st_np[:, sl]).to(device=dev, dtype=torch.complex128)  # (13, m, nh, 3)
            v_ch = torch.from_numpy(stencil.geo.v[sl]).to(device=dev, dtype=torch.float64)  # (m,)
            R_ch = torch.from_numpy(stencil.geo.R[sl]).to(device=dev, dtype=torch.complex128)  # (m, 3, 3)
            ginv_ch = torch.from_numpy(stencil.geo.ginv[sl]).to(device=dev, dtype=torch.complex128)  # (m, 3, 3)

            Z_flat = Z_ch.reshape(13 * m, -1)
            J_flat = J_ch.reshape(13 * m, -1, 3)
            A_flat = basis.eval_torch(Z_flat, J_flat)  # (13*m, 3, B)
            B = A_flat.shape[2]
            A_st = A_flat.reshape(13, m, 3, B)

            if H_fn is not None:
                H_st = H_fn(Z_flat).to(device=dev, dtype=torch.float64).reshape(13, m)
            else:
                H_st = torch.ones((13, m), dtype=torch.float64, device=dev)
            H0 = H_st[0]  # (m,)

            if E_t is None or O_t is None:
                E_t = torch.zeros((B, B), dtype=torch.complex128, device=dev)
                O_t = torch.zeros((B, B), dtype=torch.complex128, device=dev)

            # 1. Overlap matrix O: sum_p v_p H0_p g^{a bbar} conj(A0_a) A0_b
            # Since g^{a bbar} = ginv[b, a] = sum_k conj(R[a, k]) R[b, k], let Y = R^T @ A0 (m, 3, B):
            # (Y^dagger Y) = sum_k conj(R[a,k] A0[a]) (R[b,k] A0[b]) = g^{a bbar} conj(A0_a) A0_b!
            A0 = A_st[0]  # (m, 3, B)
            w_sqrt = torch.sqrt(v_ch * H0)  # (m,)
            Y0 = torch.einsum("nbk,nbl->nkl", R_ch, A0) * w_sqrt[:, None, None]  # (m, 3, B)
            Y0_flat = Y0.reshape(m * 3, B)
            O_t = O_t + Y0_flat.conj().T @ Y0_flat

            # 2. Local Wirtinger derivatives d_a (H * A_b) and d_abar A_b
            HA_st = H_st[:, :, None, None] * A_st  # (13, m, 3, B)
            d_HA = torch.empty((m, 3, 3, B), dtype=torch.complex128, device=dev)   # [n, a, b, I] = d_a (H A_b)
            db_A = torch.empty((m, 3, 3, B), dtype=torch.complex128, device=dev)   # [n, a, b, I] = d_abar A_b
            for a in range(3):
                base = 1 + 4 * a
                dAx = (A_st[base] - A_st[base + 1]) * inv_2h
                dAy = (A_st[base + 2] - A_st[base + 3]) * inv_2h
                db_A[:, a] = 0.5 * (dAx + 1j * dAy)

                dHAx = (HA_st[base] - HA_st[base + 1]) * inv_2h
                dHAy = (HA_st[base + 2] - HA_st[base + 3]) * inv_2h
                d_HA[:, a] = 0.5 * (dHAx - 1j * dHAy)

            # 3. Term A: 2 <dbar alpha, dbar beta>_{g, H}
            # (dbar A)_{a b} = db_A[a, b] - db_A[b, a] (skew-symmetric in a, b)
            dbar_A = db_A - db_A.transpose(1, 2)  # (m, 3, 3, B)
            # Contract with R_ch on both indices -> M_{k, l} = sum_{a,b} R[a, k] R[b, l] (dbar A)_{a b}
            # Since M_{k,l} is skew-symmetric, 1/2 sum_{k,l} |M_{kl}|^2 = sum_{k<l} |M_{kl}|^2!
            M_kl = torch.einsum("nak,nbl,nabI->nklI", R_ch, R_ch, dbar_A)  # (m, 3, 3, B)
            # Extract 3 upper-triangular pairs (0,1), (0,2), (1,2)
            M_pairs = torch.stack((M_kl[:, 0, 1], M_kl[:, 0, 2], M_kl[:, 1, 2]), dim=1)  # (m, 3, B)
            w2_sqrt = torch.sqrt(2.0 * v_ch * H0)
            M_w = (M_pairs * w2_sqrt[:, None, None]).reshape(m * 3, B)
            E_t = E_t + M_w.conj().T @ M_w

            # 4. Term B: 2 <dbar_H^dagger alpha, dbar_H^dagger beta>_H
            # dbar_H^dagger A = -(1 / H0) * sum_{a,b} g^{a bbar} d_a (H A_b)
            # Recall g^{a bbar} = ginv[b, a]
            adj_A = -torch.einsum("nba,nabI->nI", ginv_ch, d_HA) / H0[:, None]  # (m, B)
            adj_w = adj_A * w2_sqrt[:, None]
            E_t = E_t + adj_w.conj().T @ adj_w

    assert E_t is not None and O_t is not None
    E_np = (0.5 * (E_t + E_t.conj().T)).cpu().numpy()
    O_np = (0.5 * (O_t + O_t.conj().T)).cpu().numpy()
    return E_np, O_np


def hodge01_spectrum(
    stencil: LocalAxisStencil,
    basis: Form01Basis | BundleForm01Basis | Any,
    *,
    H_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    chunk: int = 256,
    tol: float = 1e-8,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Assemble and diagonalize ``2 Delta_{dbar, H}`` on ``Omega^{0,1}``, returning eigenvalues & modes."""
    dev = stencil.device if device is None else resolve_device(device)
    E, O = hodge01_laplacian_matrices(stencil, basis, H_fn=H_fn, chunk=chunk, device=dev)
    ctx = DeviceContext.create(device=dev, precision="fp64")
    lam, V, T = spectrum(E, O, tol=tol, ctx=ctx)
    return dict(eigenvalues=lam, eigenvectors=V, whitening_T=T, E=E, O=O)
