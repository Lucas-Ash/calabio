"""Kahler moduli-space paths, slope-zero locus, and canonical manifold ansatz specs."""
from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np
from scipy.optimize import fsolve

from calabio.geometry.cicy import schoen, tian_yau

# Canonical rank-3 line-bundle model V = L1 + L2 + L3 on the tetraquadric
TETRAQUADRIC_BUNDLES: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, -2, 1),
    (1, -2, 0, 0),
    (-1, 2, 2, -1),
)

MANIFOLDS: dict[str, dict[str, Any]] = {
    "tian_yau": dict(
        make=tian_yau,
        mixed=[2, 2],
        factor=[2, 2],
        path=lambda tau: [1.0, tau],
    ),
    "schoen": dict(
        make=schoen,
        mixed=[2, 2, 1],
        factor=[2, 2, 2],
        path=lambda tau: [1.0, 1.0, tau],
    ),
}


def esym(t: Sequence[float] | np.ndarray) -> np.ndarray:
    """Second elementary symmetric combinations ``sum_{g<h, g,h != f} t_g t_h`` on ``(P^1)^4``."""
    t_arr = np.asarray(t, dtype=float)
    return np.array(
        [
            sum(
                t_arr[g] * t_arr[h]
                for g, h in itertools.combinations(
                    [i for i in range(4) if i != f], 2
                )
            )
            for f in range(4)
        ],
        dtype=float,
    )


def slope_zero_t(
    tau: float,
    bundles: Sequence[Sequence[float]] = TETRAQUADRIC_BUNDLES,
) -> list[float]:
    """Solve for the Kahler class ``t = [tau, t1, t2, 1.0]`` on the slope-zero curve."""
    b0 = np.asarray(bundles[0], dtype=float)
    b1 = np.asarray(bundles[1], dtype=float)
    f = lambda x: [
        b0 @ esym(np.array([tau, x[0], x[1], 1.0])),
        b1 @ esym(np.array([tau, x[0], x[1], 1.0])),
    ]
    x = fsolve(f, [2.0, 2.0], xtol=1e-14)
    return [float(tau), float(x[0]), float(x[1]), 1.0]
