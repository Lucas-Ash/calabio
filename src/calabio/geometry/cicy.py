"""Complete-intersection Calabi-Yau threefolds (CICYs) in products of projective spaces.

Defines:
    X = { p_1 = ... = p_K = 0 }  in  P^{n_1} x ... x P^{n_F},   sum_f n_f - K = 3,
    each p_j multihomogeneous of multidegree q_j, CY condition sum_j q_{j f} = n_f + 1.

Automated for any configuration:
  * Poincare residue: in the affine patch where the largest coordinate of each
    factor is 1, Omega = dz_{a1} ^ dz_{a2} ^ dz_{a3} / det(dp_j / dz_{b_k}),
    with the K eliminated coordinates b chosen pointwise to maximize |det|.
  * Jacobian of the embedding of the 3 local coordinates (implicit function theorem).
  * Intersection numbers int_X J_1^{a_1} ... J_F^{a_F} and cubic form kappa(t).
  * Ambient Fubini-Study metric matrices, pullbacks, and mixed discriminants.
"""
from __future__ import annotations

import itertools
from math import factorial
from typing import Sequence

import numpy as np

from .monomials import eval_monomials, multidegree_monomials


def _perm_sign(p: Sequence[int]) -> int:
    """Parity (+1 or -1) of a permutation represented as a sequence of indices."""
    p_list = list(p)
    s = 1
    for i in range(len(p_list)):
        while p_list[i] != i:
            j = p_list[i]
            p_list[i], p_list[j] = p_list[j], p_list[i]
            s = -s
    return s


def pullback(G: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Pull back Hermitian ambient tensor ``G (n, nh, nh)`` along Jacobian ``J (n, nh, 3)``."""
    return np.einsum("nma,nmk,nkb->nab", J, G, J.conj())


def mixed_discriminant(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Mixed discriminant ``D(A, B, C)`` for 3x3 Hermitian stacks, normalized so ``D(A,A,A) = det A``."""
    d = lambda X: np.real(np.linalg.det(X))
    return (
        d(A + B + C) - d(A + B) - d(A + C) - d(B + C) + d(A) + d(B) + d(C)
    ) / 6.0


class CICY:
    """Complete-intersection Calabi-Yau threefold in a product of projective spaces."""

    def __init__(
        self,
        name: str,
        ambient: Sequence[int],
        degrees: Sequence[Sequence[int]],
        coeffs: Sequence[np.ndarray],
    ) -> None:
        """
        Parameters
        ----------
        name : str
            Human-readable manifold name.
        ambient : sequence of int
            Projective factor dimensions ``[n_1, ..., n_F]``.
        degrees : sequence of sequence of int
            ``K`` multidegrees of the defining polynomials.
        coeffs : sequence of np.ndarray
            ``K`` complex coefficient vectors matching ``multidegree_monomials(ambient, degrees[j])``.
        """
        self.name = name
        self.ambient = list(ambient)
        self.F = len(ambient)
        self.K = len(degrees)
        self.degrees = np.array(degrees, dtype=int)
        self.nh = sum(n + 1 for n in ambient)
        off = np.cumsum([0] + [n + 1 for n in ambient])
        self.blocks = [slice(int(off[f]), int(off[f + 1])) for f in range(self.F)]
        self.block_of = np.concatenate(
            [[f] * (n + 1) for f, n in enumerate(ambient)]
        )
        assert sum(ambient) - self.K == 3, "not a threefold"
        assert np.all(
            self.degrees.sum(0) == np.array(ambient) + 1
        ), "not Calabi-Yau"
        self.E = [multidegree_monomials(ambient, d) for d in degrees]
        self.c = [np.asarray(c, complex) for c in coeffs]
        for E, c in zip(self.E, self.c):
            assert len(E) == len(c)

    @classmethod
    def random(
        cls,
        name: str,
        ambient: Sequence[int],
        degrees: Sequence[Sequence[int]],
        seed: int,
    ) -> "CICY":
        """Construct a generic smooth CICY with standard complex Gaussian coefficients."""
        rng = np.random.default_rng(seed)
        coeffs = []
        for d in degrees:
            M = len(multidegree_monomials(ambient, d))
            coeffs.append(
                (rng.normal(size=M) + 1j * rng.normal(size=M)) / np.sqrt(2)
            )
        return cls(name, ambient, degrees, coeffs)

    # -- Defining polynomials --------------------------------------------------

    def eval(
        self, Z: np.ndarray, deriv: bool = True
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Evaluate defining polynomials ``P (n, K)`` and optionally ``dP/dZ (n, K, nh)``."""
        Ps, dPs = [], []
        for E, c in zip(self.E, self.c):
            if deriv:
                S, D = eval_monomials(Z, E, deriv=True)
                dPs.append(np.einsum("nmh,m->nh", D, c))
            else:
                S = eval_monomials(Z, E)
            Ps.append(S @ c)
        P = np.stack(Ps, 1)
        return (P, np.stack(dPs, 1)) if deriv else P

    def normalize(
        self, Z: np.ndarray, patch_rank: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Scale each factor so its ``patch_rank``-th largest ``|coordinate|`` is 1."""
        Z = Z.copy()
        patch = np.zeros(Z.shape, bool)
        idx = np.arange(len(Z))
        for b in self.blocks:
            i0 = np.argsort(-np.abs(Z[:, b]), axis=1)[:, patch_rank]
            Z[:, b] = Z[:, b] / Z[idx, b.start + i0][:, None]
            patch[idx, b.start + i0] = True
        return Z, patch

    def polish(self, Z: np.ndarray, steps: int = 2) -> np.ndarray:
        """Projected Newton steps onto ``X`` (minimum-norm in homogeneous coordinates)."""
        for _ in range(steps):
            Z, _ = self.normalize(Z)
            P, dP = self.eval(Z)
            step = np.einsum(
                "nhk,nk->nh",
                dP.conj().transpose(0, 2, 1),
                np.linalg.solve(
                    dP @ dP.conj().transpose(0, 2, 1), P[..., None]
                )[..., 0],
            )
            Z = Z - step
        return self.normalize(Z)[0]

    # -- Poincare residue ------------------------------------------------------

    def residue_data(
        self,
        Z: np.ndarray,
        rank: int = 0,
        patch_rank: int = 0,
        holomorphic: bool = False,
    ) -> (
        tuple[np.ndarray, np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ):
        """Patch normalization, Jacobian ``J (n, nh, 3)``, and ``|det dp/dz_b|^2``.

        ``|Omega|^2 = 1 / dpb2`` in the 3 local coordinates.
        ``rank=0`` picks the best-conditioned elimination; ``rank=1`` the runner-up (for checks).
        If ``holomorphic=True``, also returns the signed complex ``Omega_{123}``.
        """
        Z, patch = self.normalize(Z, patch_rank)
        n = len(Z)
        idx = np.arange(n)
        _, dP = self.eval(Z)  # (n, K, nh)
        combos = np.array(
            list(itertools.combinations(range(self.nh), self.K))
        )
        dets = np.abs(
            np.linalg.det(dP[:, :, combos].transpose(0, 2, 1, 3))
        )  # (n, nc)
        bad = patch[:, combos].any(-1)
        dets[bad] = -1.0
        choice = np.argsort(-dets, axis=1)[:, rank]
        b = combos[choice]  # (n, K)
        inb = np.zeros((n, self.nh), bool)
        inb[idx[:, None], b] = True
        loc = np.nonzero(~patch & ~inb)[1].reshape(n, 3)
        dPb = np.take_along_axis(
            dP, b[:, None, :].repeat(self.K, 1), axis=2
        )  # (n, K, K)
        dPl = np.take_along_axis(
            dP, loc[:, None, :].repeat(self.K, 1), axis=2
        )  # (n, K, 3)
        J = np.zeros((n, self.nh, 3), complex)
        J[idx[:, None], loc, np.arange(3)[None, :]] = 1.0
        J[idx[:, None], b, :] = -np.linalg.solve(dPb, dPl)
        detb = np.linalg.det(dPb)
        if not holomorphic:
            return Z, J, np.abs(detb) ** 2
        # Omega_{123} (coefficient of dz_loc1^dz_loc2^dz_loc3) of the global residue form
        # Res[ prod_f Omega_{P^{n_f}} / (p_1...p_K) ],  Omega_{P^n} = sum_i (-1)^i Z_i dZ_0^..^dZ_n.
        # In the patch Z_{i0}=1 each factor contributes (-1)^{i0}; reordering the affine
        # coordinates to (b, loc) contributes the permutation sign.
        sign = np.ones(n)
        for blk in self.blocks:
            i0 = np.argmax(patch[:, blk], axis=1)
            sign *= (-1.0) ** i0
        aff = np.nonzero(~patch)[1].reshape(n, -1)  # increasing order
        seq = np.concatenate([b, loc], axis=1)
        pos = np.argmax(seq[:, :, None] == aff[:, None, :], axis=2)
        sign *= np.array([_perm_sign(r) for r in pos])
        return Z, J, np.abs(detb) ** 2, sign / detb

    # -- Intersection theory ---------------------------------------------------

    def intersection(self, a: Sequence[int]) -> int:
        """Compute topological intersection number ``int_X prod_f J_f^{a_f}`` (``sum a_f = 3``)."""
        poly = {tuple(a): 1}
        for q in self.degrees:
            new: dict[tuple[int, ...], int] = {}
            for e, v in poly.items():
                for f in range(self.F):
                    if q[f]:
                        e2 = list(e)
                        e2[f] += 1
                        if e2[f] <= self.ambient[f]:
                            new[tuple(e2)] = new.get(tuple(e2), 0) + v * int(
                                q[f]
                            )
            poly = new
        return poly.get(tuple(self.ambient), 0)

    def intersection_tensor(self) -> np.ndarray:
        """Full symmetric triple intersection tensor ``d[f, g, h] = int_X J_f ^ J_g ^ J_h``."""
        d = np.zeros((self.F, self.F, self.F), dtype=int)
        for f in range(self.F):
            for g in range(f, self.F):
                for h in range(g, self.F):
                    a = [0] * self.F
                    a[f] += 1
                    a[g] += 1
                    a[h] += 1
                    val = self.intersection(a)
                    for perm in set(itertools.permutations((f, g, h))):
                        d[perm] = val
        return d

    def c2(self) -> np.ndarray:
        """Second Chern class integrated against ambient Kahler classes: ``c_2(TX) . J_f``."""
        d = self.intersection_tensor().astype(float)
        # c_2(TX) = 1/2 (sum_j (q_j . J)^2 - sum_g (n_g + 1) J_g^2)
        q = self.degrees.astype(float)
        q2 = np.einsum("jg,jh->gh", q, q)
        diag_n = np.diag(np.array(self.ambient, dtype=float) + 1.0)
        C2 = 0.5 * (q2 - diag_n)
        return np.einsum("gh,fgh->f", C2, d)

    def euler_characteristic(self) -> int:
        """Topological Euler characteristic ``chi(X) = int_X c_3(TX)``."""
        d = self.intersection_tensor().astype(float)
        # c_3(TX) = 1/3 (sum_f (n_f + 1) J_f^3 - sum_j (q_j . J)^3)
        amb_term = sum(
            (self.ambient[f] + 1) * d[f, f, f] for f in range(self.F)
        )
        q = self.degrees.astype(float)
        poly_term = float(np.einsum("jf,jg,jh,fgh->", q, q, q, d))
        return int(round((amb_term - poly_term) / 3.0))

    def kappa(self, t: Sequence[float] | np.ndarray) -> float:
        """Evaluate cubic intersection form ``int_X (sum_f t_f J_f)^3``."""
        t_arr = np.asarray(t, float)
        tot = 0.0
        for a in itertools.product(range(4), repeat=self.F):
            if sum(a) == 3:
                mult = factorial(3) / np.prod([factorial(x) for x in a])
                tot += (
                    mult
                    * np.prod(np.power(t_arr, a))
                    * self.intersection(a)
                )
        return float(tot)

    # -- Ambient Fubini-Study metric -------------------------------------------

    def fs_G(
        self, Z: np.ndarray, t: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        """Evaluate ``sum_f t_f d dbar log|Z_f|^2`` in homogeneous coordinates ``(n, nh, nh)``."""
        n = len(Z)
        G = np.zeros((n, self.nh, self.nh), complex)
        for f, b in enumerate(self.blocks):
            if t[f] == 0:
                continue
            z = Z[:, b]
            r2 = np.sum(np.abs(z) ** 2, axis=1)
            k = b.stop - b.start
            G[:, b, b] += t[f] * (
                np.eye(k)[None] / r2[:, None, None]
                - np.einsum("nm,nk->nmk", z.conj(), z)
                / r2[:, None, None] ** 2
            )
        return G


class ProjectiveSpace3:
    """Minimal ``CP^3`` ambient geometry adapter for Laplacian validation against exact eigenvalues."""

    name = "CP^3"
    ambient = [3]
    F = 1
    nh = 4
    blocks = [slice(0, 4)]
    block_of = np.zeros(4, dtype=int)

    def intersection_tensor(self) -> np.ndarray:
        """Full symmetric triple intersection tensor ``d[f, g, h] = int_X J_f ^ J_g ^ J_h``."""
        d = np.zeros((self.F, self.F, self.F), dtype=int)
        for f in range(self.F):
            for g in range(f, self.F):
                for h in range(g, self.F):
                    a = [0] * self.F
                    a[f] += 1
                    a[g] += 1
                    a[h] += 1
                    val = self.intersection(a)
                    for perm in set(itertools.permutations((f, g, h))):
                        d[perm] = val
        return d

    def c2(self) -> np.ndarray:
        """Second Chern class integrated against ambient Kahler classes: ``c_2(TX) . J_f``."""
        d = self.intersection_tensor().astype(float)
        # c_2(TX) = 1/2 (sum_j (q_j . J)^2 - sum_g (n_g + 1) J_g^2)
        q = self.degrees.astype(float)
        q2 = np.einsum("jg,jh->gh", q, q)
        diag_n = np.diag(np.array(self.ambient, dtype=float) + 1.0)
        C2 = 0.5 * (q2 - diag_n)
        return np.einsum("gh,fgh->f", C2, d)

    def euler_characteristic(self) -> int:
        """Topological Euler characteristic ``chi(X) = int_X c_3(TX)``."""
        d = self.intersection_tensor().astype(float)
        # c_3(TX) = 1/3 (sum_f (n_f + 1) J_f^3 - sum_j (q_j . J)^3)
        amb_term = sum(
            (self.ambient[f] + 1) * d[f, f, f] for f in range(self.F)
        )
        q = self.degrees.astype(float)
        poly_term = float(np.einsum("jf,jg,jh,fgh->", q, q, q, d))
        return int(round((amb_term - poly_term) / 3.0))

    def kappa(self, t: Sequence[float] | np.ndarray) -> float:
        return float(t[0] ** 3)

    fs_G = CICY.fs_G


# ----------------------------------------------------------------------------
# Canonical example manifolds (generic smooth covering spaces)
# ----------------------------------------------------------------------------


def tian_yau(seed: int = 11) -> CICY:
    """Generic Tian-Yau covering space in ``P^3 x P^3``."""
    return CICY.random("Tian-Yau", [3, 3], [[3, 0], [0, 3], [1, 1]], seed)


def schoen(seed: int = 12) -> CICY:
    """Generic Schoen covering space in ``P^2 x P^2 x P^1``."""
    return CICY.random("Schoen", [2, 2, 1], [[3, 0, 1], [0, 3, 1]], seed)


def tetraquadric(seed: int = 13) -> CICY:
    """Generic tetraquadric hypersurface ``(2,2,2,2)`` in ``(P^1)^4``."""
    return CICY.random("Tetraquadric", [1, 1, 1, 1], [[2, 2, 2, 2]], seed)
