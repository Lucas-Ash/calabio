"""Crofton / Shiffman-Zelditch Monte Carlo point sampling on CICYs."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .cicy import CICY, ProjectiveSpace3, mixed_discriminant, pullback
from .general_sampler import sample_general_cicy
from .monomials import eval_monomials


def _gauss(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)


def _line_roots(
    cy: CICY,
    eq: int,
    Z0: np.ndarray,
    block: slice,
    a: np.ndarray,
    b: np.ndarray,
    deg: int,
) -> np.ndarray:
    """Roots ``s`` of ``p_eq(Z)`` with ``Z = Z0`` except ``Z[block] = a + s b`` (degree ``deg``)."""
    m = deg + 1
    om = np.exp(2j * np.pi * np.arange(m) / m)
    vals = []
    for w in om:
        Z = Z0.copy()
        Z[:, block] = a + w * b
        vals.append(eval_monomials(Z, cy.E[eq]) @ cy.c[eq])
    co = np.fft.fft(np.stack(vals, 1), axis=1) / m  # co[:, j] * s^j
    mon = co[:, :deg] / co[:, deg : deg + 1]
    C = np.zeros((len(Z0), deg, deg), complex)
    C[:, 1:, : deg - 1] = np.eye(deg - 1)
    C[:, :, deg - 1] = -mon
    return np.linalg.eigvals(C)  # (n, deg)


def sample_schoen(
    cy: CICY, n_samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Schoen in ``P^2_x x P^2_y x P^1_t``, eqs ``(3,0,1),(0,3,1)``.

    Random point ``t``, random lines in each ``P^2``: 9 points per sample;
    density ``omega_x ^ omega_y ^ omega_t``.
    """
    bx, by, bt = cy.blocks
    Z0 = np.zeros((n_samples, cy.nh), complex)
    Z0[:, bt] = _gauss(rng, n_samples, 2)
    Z0[:, by] = 1.0
    ax, vx = _gauss(rng, n_samples, 3), _gauss(rng, n_samples, 3)
    ay, vy = _gauss(rng, n_samples, 3), _gauss(rng, n_samples, 3)
    sx = _line_roots(cy, 0, Z0, bx, ax, vx, 3)
    sy = _line_roots(cy, 1, Z0, by, ay, vy, 3)
    pts = []
    for i in range(3):
        for j in range(3):
            Z = Z0.copy()
            Z[:, bx] = ax + sx[:, i : i + 1] * vx
            Z[:, by] = ay + sy[:, j : j + 1] * vy
            pts.append(Z)
    return np.concatenate(pts), np.array([1, 1, 1])


def sample_tian_yau(
    cy: CICY, n_samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Tian-Yau in ``P^3_x x P^3_y``, eqs ``(3,0),(0,3),(1,1)``.

    Random line ``L`` in ``P^3_x`` and random plane ``P`` in ``P^3_y``:
    ``X cap (L x P) = 9`` points; density ``omega_x^2 ^ omega_y``.
    """
    bx, by = cy.blocks
    Z0 = np.zeros((n_samples, cy.nh), complex)
    Z0[:, by] = 1.0
    ax, vx = _gauss(rng, n_samples, 4), _gauss(rng, n_samples, 4)
    nP = _gauss(rng, n_samples, 4)  # plane nP . y = 0
    sx = _line_roots(cy, 0, Z0, bx, ax, vx, 3)
    pts = []
    for i in range(3):
        Z1 = Z0.copy()
        Z1[:, bx] = ax + sx[:, i : i + 1] * vx
        _, dP = cy.eval(Z1)
        h = dP[:, 2, by]  # p3 is linear in y: p3 = h . y
        Mt = np.stack([h, nP], 1)  # (n, 2, 4)
        _, _, Vh = np.linalg.svd(Mt)
        null = Vh[:, 2:, :].conj()  # (n, 2, 4) spans {h.y = nP.y = 0}
        u, v = null[:, 0], null[:, 1]
        sy = _line_roots(cy, 1, Z1, by, u, v, 3)
        for j in range(3):
            Z = Z1.copy()
            Z[:, by] = u + sy[:, j : j + 1] * v
            pts.append(Z)
    return np.concatenate(pts), np.array([2, 1])


def sample_tetraquadric(
    cy: CICY, n_samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, list[tuple[float, np.ndarray]]]:
    """``(2,2,2,2)`` in ``(P^1)^4``.

    Sample ``i``: random points in three factors, full ``P^1`` in factor ``f = i mod 4`` -> 2 points.
    Equal-weight mixture of the four schemes.
    """
    Z0 = _gauss(rng, n_samples, 8)
    free = np.arange(n_samples) % 4
    pts: list[list[np.ndarray]] = [[], []]
    for f in range(4):
        sel = free == f
        Zf = Z0[sel]
        blk = cy.blocks[f]
        a, v = _gauss(rng, int(sel.sum()), 2), _gauss(rng, int(sel.sum()), 2)
        s = _line_roots(cy, 0, Zf, blk, a, v, 2)
        for r in range(2):
            Z = Zf.copy()
            Z[:, blk] = a + s[:, r : r + 1] * v
            pts[r].append(Z)
    Z = np.concatenate(pts[0] + pts[1])
    mix = [
        (0.25, np.array([1 if g != f else 0 for g in range(4)]))
        for f in range(4)
    ]
    return Z, mix


SAMPLERS: dict[str, Callable[..., tuple[np.ndarray, Any]]] = {
    "schoen": sample_schoen,
    "tian_yau": sample_tian_yau,
    "tetraquadric": sample_tetraquadric,
    "general": sample_general_cicy,
    "auto": sample_general_cicy,
}


def make_points(
    cy: CICY,
    kind: str = "auto",
    n_samples: int = 1000,
    rng: np.random.Generator | None = None,
    chunk: int = 4000,
    holomorphic: bool = False,
) -> dict[str, Any]:
    """Generate points on ``X`` with exact ``|Omega|^2``-measure Monte Carlo weights.

    Pass ``kind="auto"`` (or ``"general"``) to use the universal CICY Crofton/homotopy
    sampler on any configuration matrix, or one of ``"schoen"``, ``"tian_yau"``,
    ``"tetraquadric"`` for the specialized fast samplers.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    sampler = SAMPLERS[kind]
    # For general homotopy K>=2, keep chunk moderate so memory stays bounded
    eff_chunk = min(chunk, 200) if (kind in ("auto", "general") and cy.K >= 2) else chunk
    keys = ("Z", "J", "dpb2", "Drho")
    out: dict[str, Any] = {k: [] for k in keys}
    resid = 0.0
    for a in range(0, n_samples, eff_chunk):
        Z, expo = sampler(cy, min(eff_chunk, n_samples - a), rng)
        Z = cy.polish(Z)
        resid = max(resid, float(np.abs(cy.eval(Z, deriv=False)).max()))
        Z, J, dpb2 = cy.residue_data(Z)
        A = []
        for f in range(cy.F):
            tf = np.zeros(cy.F)
            tf[f] = 1.0
            A.append(pullback(cy.fs_G(Z, tf), J))
        mix = expo if isinstance(expo, list) else [(1.0, expo)]
        # probability density of the sampling scheme, as a top form ratio to the coordinate measure
        Drho = 0.0
        for prob, ex in mix:
            mats = sum(([A[f]] * int(ex[f]) for f in range(cy.F)), [])
            Drho = Drho + prob * mixed_discriminant(*mats) / cy.intersection(ex)
        for k, v in zip(keys, (Z, J, dpb2, Drho)):
            out[k].append(v)
    out = {k: np.concatenate(v) for k, v in out.items()}
    w = 1.0 / (out["dpb2"] * out["Drho"])  # |Omega|^2 / rho (local coordinates)
    out["w"] = w / w.mean()
    out["rho_degree"] = 1.0  # Drho is a normalized probability density
    out["resid"] = resid
    out["ess"] = float(w.sum() ** 2 / (w**2).sum() / len(w))
    if holomorphic:
        _, _, _, om = cy.residue_data(out["Z"], holomorphic=True)
        out["omega123"] = om
    return out


def sample_cp3_points(
    n: int = 60000, seed: int = 0
) -> tuple[ProjectiveSpace3, dict[str, np.ndarray], np.ndarray]:
    """Generate Fubini-Study uniform random points on ``CP^3`` with metric ``g``."""
    cp3 = ProjectiveSpace3()
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 4)) + 1j * rng.normal(size=(n, 4))
    i0 = np.argmax(np.abs(Z), 1)
    Z = Z / Z[np.arange(n), i0][:, None]
    J = np.zeros((n, 4, 3), complex)
    loc = np.array([[m for m in range(4) if m != i] for i in i0])
    J[np.arange(n)[:, None], loc, np.arange(3)[None]] = 1.0
    g = pullback(cp3.fs_G(Z, np.ones(1)), J)
    pts = dict(
        Z=Z,
        J=J,
        w=np.ones(n),
        dpb2=1.0 / np.real(np.linalg.det(g)),
    )
    return cp3, pts, g
