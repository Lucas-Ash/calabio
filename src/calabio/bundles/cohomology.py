"""Cohomology, Koszul classification, anomaly checks, and line-bundle model search on the tetraquadric.

Searches rank-3 line-bundle sums ``V = L1 + L2 + L3`` (``c_1(V) = 0``) on the
tetraquadric ``X = (2,2,2,2)`` in ``(P^1)^4`` for:
  * unambiguous ``h^1`` via Koszul sequence
  * explicit ambient representatives (type 1: ``H^1(A, L)``; type 2: ``H^2(A, L x N^*)``)
  * non-vanishing Yukawa coupling structure
  * slope-zero locus inside the Kahler cone
  * heterotic anomaly cancellation ``c_2(V) . J_f <= c_2(TX) . J_f = 24``
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize


def hP1(d: int) -> tuple[int, int]:
    """Return ``(h^0, h^1)`` of ``O(d)`` on ``P^1``."""
    return (d + 1, 0) if d >= 0 else ((0, -d - 1) if d <= -2 else (0, 0))


def hA(d: Sequence[int]) -> tuple[int | None, int]:
    """Bott-Borel-Weil / Kunneth cohomology of ``O(d)`` on ``(P^1)^4``: returns ``(q, dim)``."""
    if any(x == -1 for x in d):
        return (None, 0)
    q = sum(x <= -2 for x in d)
    dim = int(np.prod([hP1(x)[1] if x <= -2 else hP1(x)[0] for x in d]))
    return (q, dim)


def classify_line_bundle(
    L: Sequence[int],
) -> tuple[str, int, dict[str, int]] | None:
    """Classify a line bundle ``O(L)`` on the tetraquadric via the Koszul sequence.

    Returns ``('1', h1, {'kappa': f})`` for type 1, ``('2', h1, {'mu': m, 'kappa': k})``
    for type 2, or ``None`` if neither applies unambiguously.
    """
    LN = tuple(x - 2 for x in L)
    qL, dL = hA(L)
    qN, dN = hA(LN)
    # type 1: H^1(A, L) != 0 and H^1(A, LN) = H^2(A, LN) = 0
    if qL == 1 and dL and not (qN in (1, 2) and dN):
        f = [i for i in range(4) if L[i] <= -2][0]
        return ("1", dL, dict(kappa=f))
    # type 2: H^2(A, LN) != 0 and H^1(A, L) = H^2(A, L) = 0
    if qN == 2 and dN and not (qL in (1, 2) and dL):
        a, b = [i for i in range(4) if LN[i] <= -2]
        opts = [
            (m, k) for (m, k) in ((a, b), (b, a)) if L[m] in (0, -1)
        ]  # mu-factor must be exact
        if opts:
            return ("2", dN, dict(mu=opts[0][0], kappa=opts[0][1]))
    return None


def tetraquadric_intersection_tensor() -> np.ndarray:
    """Triple intersection tensor ``kappa_{fgh} = 2`` for distinct ``f, g, h`` on ``(2,2,2,2)``."""
    kap = np.zeros((4, 4, 4), dtype=float)
    for f, g, h in itertools.permutations(range(4), 3):
        kap[f, g, h] = 2.0
    return kap


KAPPA_TQ = tetraquadric_intersection_tensor()


def slope(L: Sequence[int | float], t: Sequence[float] | np.ndarray) -> float:
    """Compute Kahler slope ``mu(L) = sum_{f,g,h} L_f t_g t_h kappa_{fgh}``."""
    return float(
        np.einsum("f,g,h,fgh", np.asarray(L, float), np.asarray(t, float), np.asarray(t, float), KAPPA_TQ)
    )


def c2_vector(Ls: Sequence[Sequence[int | float]]) -> np.ndarray:
    """Compute ``c_2(V) . J_f`` for a ``c_1(V) = 0`` line-bundle sum ``V = sum L_a``."""
    return np.array(
        [
            -0.5
            * sum(
                np.einsum(
                    "g,h,gh",
                    np.asarray(L, float),
                    np.asarray(L, float),
                    KAPPA_TQ[f],
                )
                for L in Ls
            )
            for f in range(4)
        ],
        dtype=float,
    )


def find_slope_zero(
    L1: Sequence[int],
    L2: Sequence[int],
    rng: np.random.Generator,
    n_starts: int = 6,
) -> tuple[bool, np.ndarray]:
    """Search for a Kahler vector ``t`` inside the Kahler cone where ``slope(L1, t) = slope(L2, t) = 0``."""
    best = None
    for _ in range(n_starts):
        x0 = rng.normal(size=4)
        obj = lambda x: (
            slope(L1, np.exp(x)) ** 2 + slope(L2, np.exp(x)) ** 2
        ) / np.sum(np.exp(x)) ** 4
        r = minimize(obj, x0, method="BFGS")
        if best is None or r.fun < best.fun:
            best = r
    assert best is not None
    t = np.exp(best.x)
    t = 4.0 * t / t.sum()
    return (bool(best.fun < 1e-14 and t.min() > 0.1), t)


@dataclass(frozen=True)
class ModelCandidate:
    """A valid rank-3 line-bundle model candidate on the tetraquadric."""

    total_h1: int
    l1_norm: int
    L1: tuple[int, int, int, int]
    L2: tuple[int, int, int, int]
    L3: tuple[int, int, int, int]
    c1: tuple[str, int, dict[str, int]]
    c2: tuple[str, int, dict[str, int]]
    c3: tuple[str, int, dict[str, int]]
    c2_dot_J: np.ndarray
    slope_zero_t: np.ndarray


def search_line_bundle_models(
    degree_range: Sequence[int] = range(-3, 4),
    seed: int = 0,
    c2_bound: float = 24.0,
) -> list[ModelCandidate]:
    """Enumerate and rank valid rank-3 line-bundle models on the tetraquadric."""
    rng = np.random.default_rng(seed)
    cands: list[ModelCandidate] = []
    classified = {
        L: classify_line_bundle(L) for L in itertools.product(degree_range, repeat=4)
    }
    for L1, c1 in classified.items():
        if not c1 or c1[0] != "1":
            continue
        for L2, c2 in classified.items():
            if not c2 or c2[0] != "1" or L2 <= L1:
                continue
            L3 = tuple(-a - b for a, b in zip(L1, L2))
            c3 = classified.get(L3)
            if not c3 or c3[0] != "2":
                continue
            ks = {c1[2]["kappa"], c2[2]["kappa"], c3[2]["kappa"]}
            if len(ks) < 3 or c3[2]["mu"] in ks:
                continue
            an = c2_vector([L1, L2, L3])
            if np.any(an > c2_bound):
                continue
            ok, t = find_slope_zero(L1, L2, rng)
            if not ok:
                continue
            cands.append(
                ModelCandidate(
                    total_h1=c1[1] + c2[1] + c3[1],
                    l1_norm=sum(map(abs, L1 + L2 + L3)),
                    L1=L1,  # type: ignore[arg-type]
                    L2=L2,  # type: ignore[arg-type]
                    L3=L3,  # type: ignore[arg-type]
                    c1=c1,
                    c2=c2,
                    c3=c3,
                    c2_dot_J=an,
                    slope_zero_t=t,
                )
            )
    cands.sort(key=lambda c: (c.l1_norm, -c.total_h1))
    return cands


def main() -> None:
    """CLI entry point for Exercise 1: line-bundle model search on the tetraquadric."""
    cands = search_line_bundle_models()
    print(len(cands), "candidates")
    for c in cands[:12]:
        print(
            f"h1=({c.c1[1]},{c.c2[1]},{c.c3[1]})  L1={c.L1} L2={c.L2} L3={c.L3}  "
            f"types {c.c1[2]} {c.c2[2]} {c.c3[2]}  c2(V).J={c.c2_dot_J}  "
            f"slope-0 t={np.round(c.slope_zero_t, 3)}"
        )
