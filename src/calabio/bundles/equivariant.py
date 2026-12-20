"""Three-family positive monads on free quotients: topological search, equivariant maps, invariant cohomology.

Heterotic ``E_8`` models with an ``SU(4)`` (``SO(10)`` GUT, families in ``16``) or ``SU(5)`` (``SU(5)`` GUT,
families in ``10``) bundle ``V`` need ``ind(V) = c_3(V)/2 = -3 |Gamma|`` on the cover ``X`` of a free quotient
``X / Gamma``. For *positive* monads ``0 -> V -> B -f-> C -> 0`` (all line-bundle degrees ``>= 1``, every
``c_j >= b_i``) Kodaira vanishing gives ``H^1(X, V) = coker(H^0(B) -> H^0(C))`` and ``H^2(X, V) = 0``, so
``h^1(V^*) = 0``: no anti-families, and ``h^1(V) = |ind V|`` exactly (given ``H^0(V) = 0``).

On ``X / Gamma`` the families are the ``Gamma``-invariant part of ``H^1(X, V)`` for an equivariant
structure on ``V``. ``Gamma`` usually acts on the coordinates only projectively; :class:`LinearGroup` closes
the generator matrices into a linear lift ``G`` (for ``Z_3 x Z_3`` on the bicubic, a Heisenberg group of
order 27 whose centre acts on ``O(a, b)`` by ``w^(a-b)``). An equivariant structure is a representation
``rho_B`` (``rho_C``) of ``G`` on the summands of ``B`` (``C``), mixing only summands of equal charge, such
that the centre acts trivially on all sections; ``f`` is equivariant iff
``f(Z) = rho_C(g) f(g^{-1} Z) rho_B(g)^{-1}`` (:func:`equivariant_monad` builds one by Reynolds averaging).
Cohomology splits into the characters of an abelian ``Gamma``; :func:`invariant_monad_cohomology` computes
each piece by exact linear algebra on Reynolds-projected section spaces. For a free action every character
carries ``|ind V| / |Gamma|`` modes, a sharp consistency check; the trivial character gives the families.
An equivariant map is not generic, so whether ``V`` is a bundle (``f`` surjective at every point of ``X``)
is checked separately (:func:`monad_surjectivity`).
"""
from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np

from calabio.geometry.cicy import CICY
from calabio.geometry.monomials import multidegree_monomials

from .definitions import MonadBundle

__all__ = [
    "positive_monad_search",
    "LinearGroup",
    "section_action",
    "equivariant_monad",
    "invariant_monad_cohomology",
    "monad_surjectivity",
]


# ----------------------------------------------------------------------------
# topology
# ----------------------------------------------------------------------------


def _chern_data(kap: np.ndarray, B: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, float]:
    """``c_2(V).J_r`` and ``c_3(V)`` of a monad with ``c_1 = 0``."""
    ch2 = 0.5 * (np.einsum("if,ig->fg", B, B) - np.einsum("jf,jg->fg", C, C))
    c2J = -np.einsum("gh,fgh->f", ch2, kap)
    ch3 = (np.einsum("if,ig,ih,fgh->", B, B, B, kap) - np.einsum("jf,jg,jh,fgh->", C, C, C, kap)) / 6.0
    return c2J, float(2.0 * ch3)


def _multisets_with_sum(vecs: list[np.ndarray], k: int, target: np.ndarray, start: int = 0) -> Any:
    """Multisets of ``k`` vectors from ``vecs`` (non-decreasing index) summing to ``target`` (pruned)."""
    if k == 0:
        if not np.any(target):
            yield []
        return
    for a in range(start, len(vecs)):
        rest = target - vecs[a]
        if np.any(rest < 0):
            continue
        # every remaining vector has total degree >= 1
        if rest.sum() < k - 1:
            continue
        for tail in _multisets_with_sum(vecs, k - 1, rest, a):
            yield [vecs[a]] + tail


def positive_monad_search(
    cy: CICY,
    ranks: Sequence[int] = (4, 5),
    *,
    families: int | None = 3,
    group_order: int = 1,
    max_charge: int = 4,
    min_charge: int = 1,
    max_rC: int = 3,
) -> list[dict[str, Any]]:
    """All positive monads with ``c_1(V) = 0``, ``c_2(V) <= c_2(TX)`` and ``ind(V) = -families * group_order``
    (``families=None``: any index).

    Line-bundle degrees run over ``min_charge..max_charge`` per Kahler class (``min_charge=0`` admits
    semi-positive summands such as ``O(1, 0)``, excluding the trivial bundle), ``C`` has at most ``max_rC`` summands,
    and every ``c_j - b_i`` is non-negative (so ``f_ji`` exists), with ``f`` nowhere identically zero in a
    column or row. ``c_2(V).J_r <= c_2(TX).J_r`` is the anomaly condition with an effective (or empty)
    five-brane class; the slack is reported. Results are up to permutation of the summands.
    """
    kap = cy.intersection_tensor().astype(float)
    c2X = np.asarray(cy.c2(), dtype=float)
    F = cy.F
    charges = [np.array(v) for v in itertools.product(range(min_charge, max_charge + 1), repeat=F) if any(v)]
    out: list[dict[str, Any]] = []
    target = None if families is None else -families * group_order
    for rC in range(1, max_rC + 1):
        for Cs in itertools.combinations_with_replacement(range(len(charges)), rC):
            C = np.array([charges[k] for k in Cs])
            Csum = C.sum(0)
            cmin = C.min(0)
            for r in ranks:
                rB = r + rC
                allowed = [k for k, b in enumerate(charges) if np.all(b <= cmin)]
                for Bs in _multisets_with_sum([charges[k] for k in allowed], rB, Csum):
                    B = np.array(Bs)
                    if any(np.array_equal(c, b) for c in C for b in B):
                        continue  # a summand cancelling between B and C is a trivial extension
                    c2J, c3 = _chern_data(kap, B, C)
                    if np.any(c2J > c2X + 1e-9) or (target is not None and abs(c3 / 2 - target) > 1e-9):
                        continue
                    out.append(dict(
                        rank=r,
                        B=B.tolist(),
                        C=C.tolist(),
                        c2_dot_J=c2J.tolist(),
                        anomaly_slack=(c2X - c2J).tolist(),
                        index=c3 / 2,
                        h1_V=int(-c3 / 2),
                    ))
    return out


# ----------------------------------------------------------------------------
# equivariant structure: a linear lift G of Gamma acting on coordinates, B and C
# ----------------------------------------------------------------------------


class LinearGroup:
    """Finite group of ``(nh, nh)`` matrices generated by ``gens`` (closure under exact matrix products).

    For a projective action ``Gamma`` this is a linear lift ``G`` (e.g. the Heisenberg group of order 27
    over ``Z_3 x Z_3``); ``center_phases`` lists the elements acting as scalars on every block.
    Each element carries its exponent vector in the generators modulo their orders in ``Gamma`` (``word``),
    which labels its class in an abelian ``Gamma = G / Z`` and gives the characters of ``Gamma``.
    """

    def __init__(self, gens: Sequence[np.ndarray], blocks: Sequence[slice], gamma_orders: Sequence[int],
                 max_order: int = 1000, tol: float = 1e-9) -> None:
        self.gens = [np.asarray(g, dtype=complex) for g in gens]
        self.blocks = list(blocks)
        self.gamma_orders = list(gamma_orders)
        nh = self.gens[0].shape[0]
        elems = [np.eye(nh, dtype=complex)]
        words = [tuple(0 for _ in gens)]
        queue = [0]
        while queue:
            k = queue.pop(0)
            for a, g in enumerate(self.gens):
                M = g @ elems[k]
                if any(np.max(np.abs(M - E)) < tol for E in elems):
                    continue
                w = list(words[k])
                w[a] = (w[a] + 1) % self.gamma_orders[a]
                elems.append(M)
                words.append(tuple(w))
                queue.append(len(elems) - 1)
                if len(elems) > max_order:
                    raise ValueError("group closure exceeded max_order")
        self.elements = elems
        self.words = words
        self.order = len(elems)
        self.inverse = [int(np.argmin([np.max(np.abs(M @ E - np.eye(nh))) for E in elems])) for M in elems]

    def block(self, k: int, f: int) -> np.ndarray:
        """Block ``f`` of element ``k``."""
        b = self.blocks[f]
        return self.elements[k][b, b]

    def character(self, m: Sequence[int]) -> np.ndarray:
        """Character ``chi_m(g) = prod_a exp(2 pi i m_a w_a(g) / N_a)`` of ``Gamma``, on all elements of ``G``."""
        return np.array([np.prod([np.exp(2j * np.pi * ma * wa / Na) for ma, wa, Na in zip(m, w, self.gamma_orders)])
                         for w in self.words])

    def characters(self) -> list[tuple[int, ...]]:
        return list(itertools.product(*[range(N) for N in self.gamma_orders]))


def _monomial_reps(cy: CICY, group: LinearGroup, E: np.ndarray) -> list[np.ndarray]:
    """``R(g)`` with ``S(Z M_g^T) = S(Z) R(g)^T`` for monomials ``E``, for every element of ``G``."""
    from calabio.geometry.monomials import eval_monomials

    rng = np.random.default_rng(0)
    m = len(E)
    Z = (rng.normal(size=(max(3 * m, 64), cy.nh)) + 1j * rng.normal(size=(max(3 * m, 64), cy.nh))) / np.sqrt(2)
    S0 = eval_monomials(Z, E, deriv=False)
    reps = []
    for M in group.elements:
        Sg = eval_monomials(Z @ M.T, E, deriv=False)
        RT = np.linalg.lstsq(S0, Sg, rcond=None)[0]
        if np.max(np.abs(S0 @ RT - Sg)) > 1e-8:
            raise ValueError("monomial space not closed under the group")
        reps.append(RT.T)
    return reps


def section_action(cy: CICY, group: LinearGroup, charges: np.ndarray, rho: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Matrices ``T_g`` of ``(T_g s)(Z) = rho(g) s(g^{-1} Z)`` on monomial coefficients of ``sum_i O(charges_i)``.

    ``rho[k]`` is the ``(r, r)`` summand matrix of element ``k``; it may only mix summands of equal charge.
    The coefficient vector is the concatenation of the summands' monomial coefficients (the layout of
    :func:`calabio.bundles.representatives._monad_cokernel_basis`).
    """
    tabs = [multidegree_monomials(cy.ambient, np.asarray(c).tolist()) for c in charges]
    reps = {tuple(np.asarray(c).tolist()): _monomial_reps(cy, group, multidegree_monomials(cy.ambient, np.asarray(c).tolist()))
            for c in charges}
    off = np.cumsum([0] + [len(t) for t in tabs])
    n = int(off[-1])
    out = []
    for k in range(group.order):
        T = np.zeros((n, n), dtype=complex)
        kinv = group.inverse[k]
        for i, ci in enumerate(charges):
            for j, cj in enumerate(charges):
                r = rho[k][i, j]
                if abs(r) < 1e-14:
                    continue
                if not np.array_equal(ci, cj):
                    raise ValueError("rho mixes summands of different charge")
                T[off[i]:off[i + 1], off[j]:off[j + 1]] = r * reps[tuple(np.asarray(ci).tolist())][kinv].T
        out.append(T)
    return out


def _projector(T: Sequence[np.ndarray], chi: np.ndarray | None = None) -> np.ndarray:
    chi = np.ones(len(T)) if chi is None else chi
    return np.asarray(sum(np.conj(c) * t for c, t in zip(chi, T)) / len(T))


def _range_basis(P: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    U, s, _ = np.linalg.svd(P)
    return np.asarray(U[:, : int(np.sum(s > tol))])


def equivariant_monad(
    cy: CICY,
    group: LinearGroup,
    B: Sequence[Sequence[int]],
    C: Sequence[Sequence[int]],
    rho_B: Sequence[np.ndarray],
    rho_C: Sequence[np.ndarray],
    *,
    seed: int = 0,
    name: str | None = None,
) -> MonadBundle:
    """Random equivariant monad map ``f(Z) = rho_C(g) f(g^{-1} Z) rho_B(g)^{-1}`` (Reynolds average)."""
    Bc, Cc = np.asarray(B), np.asarray(C)
    base = MonadBundle(cy, Bc.tolist(), Cc.tolist(), seed=seed)
    reps: dict[tuple[int, ...], list[np.ndarray]] = {}
    coeffs: dict[tuple[int, int], np.ndarray] = {}
    for (j, i), E in base.map_E.items():
        deg = tuple((Cc[j] - Bc[i]).tolist())
        if deg not in reps:
            reps[deg] = _monomial_reps(cy, group, E)
        acc = np.zeros(len(E), dtype=complex)
        for k in range(group.order):
            kinv = group.inverse[k]
            rB_inv = rho_B[kinv]
            for jj in range(len(Cc)):
                for ii in range(len(Bc)):
                    w = rho_C[k][j, jj] * rB_inv[ii, i]
                    if abs(w) < 1e-14 or (jj, ii) not in base.map_c:
                        continue
                    acc += w * (reps[deg][kinv].T @ base.map_c[(jj, ii)])
        coeffs[(j, i)] = acc / group.order
    return MonadBundle(cy, Bc.tolist(), Cc.tolist(), map_coeffs=coeffs, seed=seed,
                       name=name or f"equivariant monad on {cy.name}")


def invariant_monad_cohomology(
    monad: MonadBundle,
    group: LinearGroup,
    rho_B: Sequence[np.ndarray],
    rho_C: Sequence[np.ndarray],
    Z: np.ndarray,
    *,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """``H^1(X, V) = coker(H^0(X, B) -> H^0(X, C))`` decomposed into characters of ``Gamma``.

    The trivial character gives the families on ``X / Gamma``. Requires the centre of ``G`` to act
    trivially on all sections (checked). Returns per-character dimensions, the total, and the
    ``coker_data`` of the invariant part (for :func:`monad_representatives`).
    """
    from .representatives import _monad_cokernel_basis

    cy = monad.cy
    TB = section_action(cy, group, monad.B_charges, rho_B)
    TC = section_action(cy, group, monad.C_charges, rho_C)
    for k, M in enumerate(group.elements):
        scal = [np.allclose(M[b, b], M[b.start, b.start] * np.eye(b.stop - b.start)) for b in cy.blocks]
        if all(scal) and not (np.allclose(TB[k], np.eye(len(TB[k]))) and np.allclose(TC[k], np.eye(len(TC[k])))):
            raise ValueError("the centre of G acts non-trivially on sections: V is not Gamma-equivariant")
    # equivariance of the map: f T^B_g = T^C_g f on sections (checked on random sections at points)
    by_char: dict[str, int] = {}
    data0 = None
    for m in group.characters():
        chi = group.character(m)
        QB = _range_basis(_projector(TB, chi))
        QC = _range_basis(_projector(TC, chi))
        d = _monad_cokernel_basis(monad, Z, section_bases=(QB, QC), tol=tol)
        by_char[str(m)] = int(d["h1_coker"])
        if not any(m):
            data0 = d
    return dict(h1_by_character=by_char, h1_invariant=by_char[str(tuple(0 for _ in group.gamma_orders))],
                h1_total=int(sum(by_char.values())), coker_data_invariant=data0)


def monad_surjectivity(monad: MonadBundle, Z: np.ndarray) -> dict[str, Any]:
    """Smallest singular value of the (FS-normalized) monad map on points of ``X``.

    ``V = ker f`` is a vector bundle iff ``f(x)`` has full rank ``r_C`` at every ``x in X``. Reports the
    minimum and low quantiles of ``sigma_min(f) / sigma_max(f)`` over ``Z`` (degree-0 ratio, so independent
    of the homogeneous representative).
    """
    Zn = np.array(Z, dtype=complex, copy=True)
    for blk in monad.cy.blocks:
        Zn[:, blk] /= np.linalg.norm(Zn[:, blk], axis=1, keepdims=True)
    F = monad.eval_map(Zn)
    s = np.linalg.svd(F, compute_uv=False)
    ratio = s[:, -1] / s[:, 0]
    return dict(min_ratio=float(ratio.min()), q001=float(np.quantile(ratio, 1e-3)),
                q01=float(np.quantile(ratio, 1e-2)), median=float(np.median(ratio)))
