"""Catalog of canonical CICY threefolds spanning codimensions K = 1..4 and h^{1,1} = 1..5."""
from __future__ import annotations

from typing import Callable

from .cicy import CICY, schoen, tetraquadric, tian_yau


def quintic(seed: int = 1) -> CICY:
    """Generic quintic hypersurface ``P^4[5]`` (``K=1, h^{1,1}=1, chi=-200``)."""
    return CICY.random("Quintic", [4], [[5]], seed)


def fermat_quintic(psi: float | complex = 0.0) -> CICY:
    """Dwork / Fermat quintic ``sum_i z_i^5 - 5 psi prod_i z_i = 0`` in ``P^4``."""
    from .monomials import multidegree_monomials
    import numpy as np

    E = multidegree_monomials([4], [5])
    c = np.zeros(len(E), dtype=complex)
    for idx, row in enumerate(E):
        if row.max() == 5:
            c[idx] = 1.0
        elif np.all(row == 1):
            c[idx] = -5.0 * psi
    return CICY(f"DworkQuintic(psi={psi})", [4], [[5]], [c])


def cicy_p5_24(seed: int = 2) -> CICY:
    """Complete intersection ``P^5[2, 4]`` (``K=2, h^{1,1}=1, chi=-176``)."""
    return CICY.random("P5[2,4]", [5], [[2], [4]], seed)


def cicy_p5_33(seed: int = 3) -> CICY:
    """Complete intersection ``P^5[3, 3]`` (``K=2, h^{1,1}=1, chi=-144``)."""
    return CICY.random("P5[3,3]", [5], [[3], [3]], seed)


def cicy_p6_223(seed: int = 4) -> CICY:
    """Complete intersection ``P^6[2, 2, 3]`` (``K=3, h^{1,1}=1, chi=-144``)."""
    return CICY.random("P6[2,2,3]", [6], [[2], [2], [3]], seed)


def cicy_p7_2222(seed: int = 5) -> CICY:
    """Complete intersection ``P^7[2, 2, 2, 2]`` (``K=4, h^{1,1}=1, chi=-128``)."""
    return CICY.random("P7[2,2,2,2]", [7], [[2], [2], [2], [2]], seed)


def bicubic(seed: int = 6) -> CICY:
    """Bicubic hypersurface ``P^2 x P^2 [3, 3]`` (``K=1, h^{1,1}=2, chi=-162``)."""
    return CICY.random("Bicubic", [2, 2], [[3, 3]], seed)


def cicy_p1_p3_24(seed: int = 7) -> CICY:
    """Hypersurface ``P^1 x P^3 [2, 4]`` (``K=1, h^{1,1}=2, chi=-168``)."""
    return CICY.random("P1xP3[2,4]", [1, 3], [[2, 4]], seed)


def cicy_p2_p3_coupled(seed: int = 8) -> CICY:
    """Coupled codimension-2 CICY ``P^2 x P^3 [[2, 2], [1, 2]]`` (``K=2, h^{1,1}=2``)."""
    return CICY.random("P2xP3[2,2;1,2]", [2, 3], [[2, 2], [1, 2]], seed)


def cicy_p1_p1_p2(seed: int = 9) -> CICY:
    """Hypersurface ``P^1 x P^1 x P^2 [2, 2, 3]`` (``K=1, h^{1,1}=3, chi=-144``)."""
    return CICY.random("P1xP1xP2[2,2,3]", [1, 1, 2], [[2, 2, 3]], seed)


def cicy_five_p1(seed: int = 10) -> CICY:
    """Codimension-2 ``(P^1)^5`` CICY ``[[1,1,1,1,1],[1,1,1,1,1]]`` (``K=2, h^{1,1}=5, chi=-80``)."""
    return CICY.random("(P1)^5[1^5;1^5]", [1, 1, 1, 1, 1], [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]], seed)


CICY_CATALOG: dict[str, Callable[..., CICY]] = {
    "quintic": quintic,
    "fermat_quintic": fermat_quintic,
    "p5_24": cicy_p5_24,
    "p5_33": cicy_p5_33,
    "p6_223": cicy_p6_223,
    "p7_2222": cicy_p7_2222,
    "bicubic": bicubic,
    "p1_p3_24": cicy_p1_p3_24,
    "p2_p3_coupled": cicy_p2_p3_coupled,
    "p1_p1_p2": cicy_p1_p1_p2,
    "tian_yau": tian_yau,
    "schoen": schoen,
    "tetraquadric": tetraquadric,
    "five_p1": cicy_five_p1,
}
