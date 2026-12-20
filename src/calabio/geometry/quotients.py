"""Free discrete quotients X / Gamma, equivariant CICYs, Wilson lines, and equivariant bases."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from .cicy import CICY
from .monomials import eval_monomials
from .sampling import make_points


class DiscreteSymmetry:
    """Finite projective symmetry group ``Gamma`` acting linearly on ambient homogeneous coordinates.

    Each element ``g`` is represented by a matrix ``M_g (nh, nh)`` acting on coordinate row
    vectors as ``Z -> Z @ M_g.T``. Projective equivalence is respected up to per-factor
    scalar rescaling.
    """

    def __init__(
        self,
        name: str,
        generators: Sequence[np.ndarray],
        ambient: Sequence[int],
        max_order: int = 256,
        tol: float = 1e-8,
    ) -> None:
        self.name = name
        self.ambient = list(ambient)
        self.nh = sum(n + 1 for n in ambient)
        off = np.cumsum([0] + [n + 1 for n in ambient])
        self.blocks = [slice(int(off[f]), int(off[f + 1])) for f in range(len(ambient))]
        self.generators = [np.asarray(g, dtype=complex) for g in generators]
        for g in self.generators:
            assert g.shape == (self.nh, self.nh), f"Expected ({self.nh}, {self.nh}), got {g.shape}"
        self.elements = self._close_group(
            self.generators, self.blocks, max_order=max_order, tol=tol
        )
        self.order = len(self.elements)

    @staticmethod
    def _close_group(
        gens: Sequence[np.ndarray],
        blocks: Sequence[slice],
        max_order: int = 256,
        tol: float = 1e-7,
    ) -> list[np.ndarray]:
        nh = gens[0].shape[0]
        rng = np.random.default_rng(12345)
        Z_probe = (rng.normal(size=(8, nh)) + 1j * rng.normal(size=(8, nh))) / np.sqrt(2)

        def _proj_same(M: np.ndarray, E: np.ndarray) -> bool:
            Z1 = Z_probe @ M.T
            Z2 = Z_probe @ E.T
            for blk in blocks:
                u, v = Z1[:, blk], Z2[:, blk]
                ip = np.abs(np.sum(u.conj() * v, axis=1)) / (
                    np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
                )
                if np.min(ip) < 1.0 - tol:
                    return False
            return True

        elems = [np.eye(nh, dtype=complex)]

        def _is_known(M: np.ndarray) -> bool:
            return any(_proj_same(M, E) for E in elems)

        queue = list(elems)
        while queue:
            cur = queue.pop(0)
            for g in gens:
                prod = g @ cur
                if not _is_known(prod):
                    elems.append(prod)
                    queue.append(prod)
                    if len(elems) > max_order:
                        raise ValueError(f"Group closure exceeded max_order={max_order}.")
        return elems

    def act(self, Z: np.ndarray, g_idx: int) -> np.ndarray:
        """Apply group element ``g_idx`` to homogeneous points ``Z (n, nh)``."""
        return Z @ self.elements[g_idx].T

    def orbit(self, Z: np.ndarray) -> np.ndarray:
        """Expand ``Z (n, nh)`` into its full ``Gamma``-orbit ``(|Gamma| * n, nh)``."""
        return np.concatenate([self.act(Z, i) for i in range(self.order)], axis=0)

    def projective_distance(self, Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
        """Sum of Fubini-Study distances across projective factors between ``Z1`` and ``Z2``."""
        dist = np.zeros(len(Z1), dtype=float)
        for blk in self.blocks:
            u = Z1[:, blk]
            v = Z2[:, blk]
            ip = np.abs(np.sum(u.conj() * v, axis=1)) / (
                np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            )
            dist += np.arccos(np.clip(ip, 0.0, 1.0))
        return dist

    def check_free_action(self, Z: np.ndarray) -> float:
        """Return minimum projective distance ``min_{z in Z, g != e} d_FS(z, g.z)``."""
        min_d = float("inf")
        for i in range(1, self.order):
            d = float(self.projective_distance(Z, self.act(Z, i)).min())
            min_d = min(min_d, d)
        return min_d

    def monomial_rep_matrices(
        self, E: np.ndarray, rng_seed: int = 0
    ) -> list[np.ndarray]:
        """Compute exact representation matrices ``R(g)`` on monomials ``E``: ``S(g.Z) = S(Z) @ R(g).T``."""
        M = len(E)
        rng = np.random.default_rng(rng_seed)
        n_probe = max(3 * M, 64)
        Z = (rng.normal(size=(n_probe, self.nh)) + 1j * rng.normal(size=(n_probe, self.nh))) / np.sqrt(2)
        S0 = eval_monomials(Z, E)
        # Solve S0 @ R_T = S(g.Z) via least squares (exact because S0 has full column rank)
        mats = []
        for i in range(self.order):
            Sg = eval_monomials(self.act(Z, i), E)
            R_T, *_ = np.linalg.lstsq(S0, Sg, rcond=None)
            err = float(np.max(np.abs(S0 @ R_T - Sg)))
            assert err < 1e-8, f"Monomial space not closed under {self.name} (err={err:.2e})"
            mats.append(R_T.T)
        return mats

    def project_coeffs(
        self,
        E: np.ndarray,
        coeffs: np.ndarray,
        character: Sequence[complex] | None = None,
    ) -> np.ndarray:
        """Reynolds projection of monomial coefficients onto the ``character``-equivariant subspace."""
        reps = self.monomial_rep_matrices(E)
        chars = (
            np.ones(self.order, dtype=complex)
            if character is None
            else np.asarray(character, dtype=complex)
        )
        # If p(g.Z) = chi(g) p(Z), then c^T R(g) = chi(g) c^T => R(g)^T c = chi(g) c
        proj = np.zeros_like(coeffs, dtype=complex)
        for R, chi in zip(reps, chars):
            proj += np.conj(chi) * (R.T @ coeffs)
        return proj / self.order


def equivariant_cicy(
    name: str,
    ambient: Sequence[int],
    degrees: Sequence[Sequence[int]],
    sym: DiscreteSymmetry,
    seed: int = 0,
    characters: Sequence[Sequence[complex] | None] | None = None,
) -> CICY:
    """Generate a random ``Gamma``-equivariant CICY via Reynolds projection of monomial coefficients."""
    base = CICY.random(name, ambient, degrees, seed=seed)
    chars = [None] * base.K if characters is None else list(characters)
    proj_coeffs = []
    for E, c, ch in zip(base.E, base.c, chars):
        cp = sym.project_coeffs(E, c, character=ch)
        if np.linalg.norm(cp) < 1e-12:
            raise ValueError(f"Zero equivariant polynomial subspace for {name} under {sym.name}.")
        proj_coeffs.append(cp)
    return CICY(name, ambient, degrees, proj_coeffs)


def check_omega_invariance(
    cy: CICY, sym: DiscreteSymmetry, Z: np.ndarray
) -> dict[str, float]:
    """Verify ``g^* Omega = Omega`` (both magnitude and complex phase) for all ``g in Gamma``.

    Returns ``max_rel_err`` (complex phase + magnitude) and ``max_abs_err`` (magnitude only).
    """
    Z0, J0, _, om0 = cy.residue_data(Z, holomorphic=True)
    max_rel_complex = 0.0
    max_rel_mag = 0.0

    for g_idx in range(1, sym.order):
        Mg = sym.elements[g_idx]
        Zg_raw = Z0 @ Mg.T
        Zg, Jg, _, omg = cy.residue_data(Zg_raw, holomorphic=True)

        # Compute exact 3x3 local coordinate transition A = d(z'_loc) / d(z_loc)
        # For each factor f, z'_norm = (Mg Z) / (Mg Z)_{i0}, so
        # d(z'_norm)_i = d(Mg Z)_i / s0 - (Mg Z)_i / s0^2 * d(Mg Z)_{i0}
        _, patch_g = cy.normalize(Zg_raw, patch_rank=0)
        # Identify local coordinate indices of Zg (columns where Jg is standard basis: ~patch_g & ~eliminated)
        # Easier & exact: solve Jg @ A = dZ'_norm / dz_loc via least squares (exact because tangent space is 3D!)
        dZg_raw = np.einsum("ij,nja->nia", Mg, J0)  # (n, nh, 3)
        dZg_norm = np.empty_like(dZg_raw)
        for blk in cy.blocks:
            i0 = np.argmax(patch_g[:, blk], axis=1)
            s0 = Zg_raw[np.arange(len(Z0)), blk.start + i0]  # (n,)
            ds0 = dZg_raw[np.arange(len(Z0)), blk.start + i0, :]  # (n, 3)
            z_blk = Zg_raw[:, blk]
            dz_blk = dZg_raw[:, blk, :]
            dZg_norm[:, blk, :] = (
                dz_blk / s0[:, None, None]
                - (z_blk[:, :, None] * ds0[:, None, :]) / (s0[:, None, None] ** 2)
            )

        # Project tangent pushforward onto local frame Jg: Jg (n, nh, 3) @ A (n, 3, 3) = dZg_norm (n, nh, 3)
        JgH = Jg.conj().transpose(0, 2, 1)
        A = np.linalg.solve(JgH @ Jg, JgH @ dZg_norm)  # (n, 3, 3)
        pull_om = omg * np.linalg.det(A)

        rel_c = float(np.max(np.abs(pull_om - om0) / np.abs(om0)))
        rel_m = float(np.max(np.abs(np.abs(pull_om) - np.abs(om0)) / np.abs(om0)))
        max_rel_complex = max(max_rel_complex, rel_c)
        max_rel_mag = max(max_rel_mag, rel_m)

    return {"max_rel_complex_err": max_rel_complex, "max_rel_mag_err": max_rel_mag}


def make_quotient_points(
    cy: CICY,
    sym: DiscreteSymmetry,
    n_samples: int,
    rng: np.random.Generator,
    kind: str = "auto",
    holomorphic: bool = False,
) -> dict[str, Any]:
    """Sample orbit-averaged points on ``X / Gamma`` with exact quotient volume scaling.

    Each sampled point on the covering space ``X`` is expanded into its full ``|Gamma|``-orbit
    so every integral is strictly ``Gamma``-invariant. ``rho_degree`` is set to ``1 / |Gamma|``
    so MC volumes integrate to ``Vol(X / Gamma) = kappa(t) / |Gamma|``.
    """
    base = make_points(cy, kind=kind, n_samples=n_samples, rng=rng, holomorphic=False)
    Z_orb = sym.orbit(base["Z"])
    Z_orb = cy.polish(Z_orb)
    resid = float(np.abs(cy.eval(Z_orb, deriv=False)).max())

    if holomorphic:
        Z_n, J_n, dpb2_n, om_n = cy.residue_data(Z_orb, holomorphic=True)
    else:
        Z_n, J_n, dpb2_n = cy.residue_data(Z_orb, holomorphic=False)
        om_n = None

    # Sampling density Drho is Gamma-invariant (since FS metrics are unitary-invariant when Mg is unitary!)
    # Tile base Drho/w consistently after recomputing local-coordinate ratio via dpb2:
    # Since |Omega|^2 / rho is coordinate-invariant and Gamma-invariant:
    # (dpb2_orb * Drho_orb) = (dpb2_base * Drho_base) -> Drho_orb = Drho_base * (dpb2_base / dpb2_orb)
    dpb2_tiled = np.tile(base["dpb2"], sym.order)
    Drho_tiled = np.tile(base["Drho"], sym.order)
    Drho_n = Drho_tiled * (dpb2_tiled / dpb2_n)
    w = 1.0 / (dpb2_n * Drho_n)
    w = w / w.mean()

    out: dict[str, Any] = dict(
        Z=Z_n,
        J=J_n,
        dpb2=dpb2_n,
        Drho=Drho_n,
        w=w,
        rho_degree=1.0 / float(sym.order),
        quotient_order=sym.order,
        resid=resid,
        ess=float(w.sum() ** 2 / (w**2).sum() / len(w)),
    )
    if om_n is not None:
        out["omega123"] = om_n
    return out


class EquivariantBasis:
    """Projects any ``TensorBasis`` or ``ProductBasis`` onto a ``Gamma``-equivariant (Wilson-line) subspace.

    Elements satisfy ``f(g . z) = character[g] * f(z)``. Supports both NumPy ``eval``
    and PyTorch ``eval_torch`` so it plugs directly into all Laplacian, HYM, and harmonic solvers.
    """

    def __init__(
        self,
        base_basis: Any,
        sym: DiscreteSymmetry,
        character: Sequence[complex] | None = None,
        seed: int = 0,
        tol: float = 1e-7,
    ) -> None:
        self.base = base_basis
        self.sym = sym
        self.cy = base_basis.cy
        self.d = list(base_basis.d)
        chars = (
            np.ones(sym.order, dtype=complex)
            if character is None
            else np.asarray(character, dtype=complex)
        )
        self.character = chars

        # Probe representation matrix R(g) on random ambient points: f(g.Z) = f(Z) @ R(g)^T
        rng = np.random.default_rng(seed)
        n_probe = max(4 * base_basis.B, 128)
        Z = (rng.normal(size=(n_probe, self.cy.nh)) + 1j * rng.normal(size=(n_probe, self.cy.nh))) / np.sqrt(2)
        J_dummy = np.zeros((n_probe, self.cy.nh, 3), dtype=complex)
        F0 = base_basis.eval(Z, J_dummy)["f"]  # (n_probe, B)

        # Reynolds projector on coefficient vectors: P = (1/|G|) sum_g conj(chi(g)) R(g)^T
        P = np.zeros((base_basis.B, base_basis.B), dtype=complex)
        for i in range(sym.order):
            Fg = base_basis.eval(sym.act(Z, i), J_dummy)["f"]
            R_T, *_ = np.linalg.lstsq(F0, Fg, rcond=None)
            P += np.conj(chars[i]) * R_T
        P /= sym.order

        # Extract orthonormal column basis of range(P)
        U, s, _ = np.linalg.svd(P)
        keep = s > tol
        self.proj = U[:, keep]  # (B_base, B_eq)
        self.B = int(keep.sum())
        self._proj_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def eval(
        self,
        Z: np.ndarray,
        J: np.ndarray,
        ginv: np.ndarray | None = None,
        second: bool = False,
        TF: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        d = self.base.eval(Z, J, ginv=ginv, second=second, TF=TF)
        out = dict(
            f=d["f"] @ self.proj,
            Q=d["Q"] @ self.proj,
            P=d["P"] @ self.proj,
        )
        if second and "lap" in d:
            out["lap"] = d["lap"] @ self.proj
        return out

    def eval_torch(
        self,
        Z: torch.Tensor,
        J: torch.Tensor,
        ginv: torch.Tensor | None = None,
        second: bool = False,
        TF: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        key = (Z.device, Z.dtype)
        P_t = self._proj_cache.get(key)
        if P_t is None:
            P_t = torch.from_numpy(self.proj).to(device=Z.device, dtype=Z.dtype)
            self._proj_cache[key] = P_t
        d = self.base.eval_torch(Z, J, ginv=ginv, second=second, TF=TF)
        out = dict(
            f=d["f"] @ P_t,
            Q=d["Q"] @ P_t,
            P=d["P"] @ P_t,
        )
        if second and "lap" in d:
            out["lap"] = d["lap"] @ P_t
        return out


# ----------------------------------------------------------------------------
# Canonical free quotients
# ----------------------------------------------------------------------------


def quintic_z5(seed: int = 0) -> tuple[CICY, DiscreteSymmetry]:
    """Free ``Z_5`` quotient of the quintic: ``g(z_k) = exp(2 pi i k / 5) z_k`` (``chi = -40``)."""
    zeta = np.exp(2j * np.pi / 5.0)
    g = np.diag([zeta**k for k in range(5)])
    sym = DiscreteSymmetry("Z5_quintic", [g], ambient=[4])
    cy = equivariant_cicy("Quintic/Z5", [4], [[5]], sym, seed=seed)
    return cy, sym


def tetraquadric_z2xz2(seed: int = 0) -> tuple[CICY, DiscreteSymmetry]:
    """Free ``Z_2 x Z_2`` quotient of the tetraquadric (``|Gamma|=4, chi = -32``)."""
    g1_blk = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    g2_blk = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    g1 = np.kron(np.eye(4, dtype=complex), g1_blk)
    g2 = np.kron(np.eye(4, dtype=complex), g2_blk)
    sym = DiscreteSymmetry("Z2xZ2_tetraquadric", [g1, g2], ambient=[1, 1, 1, 1])
    cy = equivariant_cicy("Tetraquadric/(Z2xZ2)", [1, 1, 1, 1], [[2, 2, 2, 2]], sym, seed=seed)
    return cy, sym


def bicubic_z3(seed: int = 0) -> tuple[CICY, DiscreteSymmetry]:
    """Free ``Z_3`` quotient of the bicubic ``P^2 x P^2 [3, 3]`` (``|Gamma|=3, chi = -54``)."""
    w = np.exp(2j * np.pi / 3.0)
    blk = np.diag([1.0, w, w**2])
    g = np.kron(np.eye(2, dtype=complex), blk)
    sym = DiscreteSymmetry("Z3_bicubic", [g], ambient=[2, 2])
    cy = equivariant_cicy("Bicubic/Z3", [2, 2], [[3, 3]], sym, seed=seed)
    return cy, sym


def bicubic_z3xz3(seed: int = 0) -> tuple[CICY, DiscreteSymmetry]:
    """Free ``Z_3 x Z_3`` quotient of the bicubic (``|Gamma| = 9``, ``chi = -18``).

    Generators ``g_1: (x_k, y_k) -> (x_{k+1}, y_{k+1})`` and ``g_2: (x_k, y_k) -> (w^k x_k, w^{-k} y_k)``
    (``w = exp(2 pi i / 3)``). On the coordinates they generate a Heisenberg group of order 27 whose centre
    ``diag(w, w^-1)`` acts trivially on ``O(a, b)`` sections with ``a = b mod 3``; ``O(1, 0)^3`` and
    ``O(0, 1)^3`` carry the coordinate representations (see :mod:`calabio.bundles.equivariant`).
    """
    w = np.exp(2j * np.pi / 3.0)
    perm = np.roll(np.eye(3, dtype=complex), 1, axis=0)  # x_k -> x_{k+1} on row vectors Z @ M.T
    g1 = np.kron(np.eye(2, dtype=complex), perm)
    g2 = np.diag([1.0, w, w**2, 1.0, w**-1, w**-2]).astype(complex)
    sym = DiscreteSymmetry("Z3xZ3_bicubic", [g1, g2], ambient=[2, 2])
    cy = equivariant_cicy("Bicubic/(Z3xZ3)", [2, 2], [[3, 3]], sym, seed=seed)
    return cy, sym
