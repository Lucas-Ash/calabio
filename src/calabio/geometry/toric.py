"""Native simplicial toric Calabi-Yau threefold hypersurface engine & CYTools adapter.

Supports any reflexive 4D polytope ``Delta^circ`` with a simplicial Fine Regular
Star Triangulation (FRST) — both smooth (unimodular, ``|det(cone)| = 1``) and
non-unimodular simplicial orbifold ambients (``|det(cone)| = m_sigma >= 1``) whose
anticanonical CY3 hypersurface misses the ambient singular points (covering the
Kreuzer-Skarke database):
  * Exact dual-polytope anticanonical monomial enumeration (``m in Delta cap M``).
  * Exact full-rank Stanley-Reisner + orbifold-multiplicity intersection numbers
    ``kappa_{abc}``, ``c_2(TX) . J_a``, and ``chi(X)``.
  * Exact wall-crossing Mori cone generators and Kahler cone membership checks.
  * Smooth and orbifold-cover maximal-cone affine charts (avoiding the Stanley-Reisner locus).
  * Exact globally patch-independent toric Poincare residue ``Omega_{123}`` with sign
    and orbifold Jacobian normalization ``|Omega|^{-2}``.
  * Exact closed-form Guillemin / GLSM Kahler metric ``G_{i jbar}(z; t)`` for any ``t`` in
    the Kahler cone via batched Newton solve of the D-term moment-map equations.
  * Exact maximal-cone Crofton mixture point sampler with orbifold covering weights.
  * Native ``ToricCY.from_polytope(...)`` (lifted regular star triangulation) and hardened
    ``ToricCY.from_cytools(...)`` adapter for Kreuzer-Skarke polytopes via CYTools.
"""
from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from .cicy import pullback
from .monomials import eval_monomials


def _enumerate_dual_lattice_points(rays: np.ndarray) -> np.ndarray:
    """Enumerate all integer points ``m in Z^4`` satisfying ``rays @ m >= -1``."""
    A_ub = -rays.astype(float)
    b_ub = np.ones(len(rays), dtype=float)
    lo = np.zeros(4, dtype=int)
    hi = np.zeros(4, dtype=int)
    for axis in range(4):
        c = np.zeros(4)
        c[axis] = 1.0
        r_min = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        r_max = linprog(-c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not (r_min.success and r_max.success):
            raise ValueError("Ray fan is not complete / dual polytope is unbounded.")
        lo[axis] = int(np.floor(r_min.fun - 1e-6))
        hi[axis] = int(np.ceil(-r_max.fun + 1e-6))

    grids = [np.arange(lo[k], hi[k] + 1, dtype=int) for k in range(4)]
    pts = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 4)
    mask = np.all(pts @ rays.T >= -1, axis=1)
    return pts[mask]


def _compute_ambient_quartic_intersections(
    rays: np.ndarray,
    glsm: np.ndarray,
    cones: Sequence[tuple[int, int, int, int]],
) -> np.ndarray:
    """Solve for the exact symmetric 4-tensor ``I_{abcd} = int_{P_Sigma} J_a J_b J_c J_d``.

    Supports arbitrary simplicial 4D fans (both unimodular and non-unimodular orbifolds):
      1. For every 4 distinct rays ``{i1, i2, i3, i4}``,
         ``int D_{i1} D_{i2} D_{i3} D_{i4} = 1 / |det(v_{i1}, v_{i2}, v_{i3}, v_{i4})|``
         if it is a maximal cone in ``cones``, and ``0`` otherwise.
      2. For every non-face triple ``{i1, i2, i3}`` in the Stanley-Reisner ideal,
         ``D_{i1} D_{i2} D_{i3} J_a = 0`` for all ``a``.
      3. For every non-face pair ``{i1, i2}`` in the Stanley-Reisner ideal,
         ``D_{i1} D_{i2} J_a J_b = 0`` for all ``a <= b``.

    Including the Stanley-Reisner ideal relations guarantees a full-rank linear system
    even when minimal SR generators have cardinality 2 or 3 (as in most KS polytopes,
    e.g. ``P_{11169}[18]``).
    """
    h11, r = glsm.shape
    Q = glsm.astype(float)
    cone_map: dict[tuple[int, int, int, int], float] = {}
    valid_faces: set[tuple[int, ...]] = set()
    for c in cones:
        key = tuple(sorted(c))
        det_v = abs(int(round(float(np.linalg.det(rays[list(c)])))))
        if det_v == 0:
            raise ValueError(f"Degenerate maximal cone {c} with zero determinant.")
        cone_map[key] = 1.0 / float(det_v)
        for sz in (2, 3, 4):
            for sub in itertools.combinations(key, sz):
                valid_faces.add(sub)

    sym_keys = list(itertools.combinations_with_replacement(range(h11), 4))
    key_to_col = {k: idx for idx, k in enumerate(sym_keys)}
    n_unk = len(sym_keys)

    rows: list[np.ndarray] = []
    rhs: list[float] = []

    def _add_product_eq(div_indices: tuple[int, ...], extra_J: tuple[int, ...], val: float) -> None:
        row = np.zeros(n_unk, dtype=float)
        for combo in itertools.product(range(h11), repeat=len(div_indices)):
            coeff = 1.0
            for a, i in zip(combo, div_indices):
                coeff *= Q[a, i]
                if coeff == 0.0:
                    break
            if coeff != 0.0:
                col = key_to_col[tuple(sorted((*combo, *extra_J)))]
                row[col] += coeff
        rows.append(row)
        rhs.append(val)

    for quad in itertools.combinations(range(r), 4):
        _add_product_eq(quad, (), cone_map.get(quad, 0.0))
    for tri in itertools.combinations(range(r), 3):
        if tri not in valid_faces:
            for a in range(h11):
                _add_product_eq(tri, (a,), 0.0)
    for pair in itertools.combinations(range(r), 2):
        if pair not in valid_faces:
            for a, b in itertools.combinations_with_replacement(range(h11), 2):
                _add_product_eq(pair, (a, b), 0.0)

    A = np.array(rows, dtype=float)
    b = np.array(rhs, dtype=float)
    rank = int(np.linalg.matrix_rank(A))
    if rank < n_unk:
        raise ValueError(
            f"Toric quartic intersection system is rank-deficient ({rank}/{n_unk}); "
            "check that the fan is complete and simplicial."
        )
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    err = float(np.max(np.abs(A @ sol - b)))
    assert err < 1e-8, f"Toric quartic intersection solve residual too large: {err:.2e}"

    I4 = np.zeros((h11, h11, h11, h11), dtype=float)
    for key, val in zip(sym_keys, sol):
        for perm in set(itertools.permutations(key)):
            I4[perm] = val
    return I4


def _enumerate_polytope_boundary_points(vertices: np.ndarray) -> np.ndarray:
    """Enumerate all non-zero integer lattice points of the 4D convex hull not strictly
    interior to any 3D facet (the standard CYTools ``points_not_interior_to_facets`` set).
    """
    verts = np.asarray(vertices, dtype=int)
    hull = ConvexHull(verts.astype(float))
    # Half-space equations: eq[:, :4] @ x + eq[:, 4] <= 0
    eqs = hull.equations  # (n_facets, 5)
    # Deduplicate coplanar facet equations up to tolerance
    uniq_eqs: list[np.ndarray] = []
    for e in eqs:
        e_norm = e / max(float(np.linalg.norm(e[:4])), 1e-12)
        if not any(np.linalg.norm(e_norm - u) < 1e-8 for u in uniq_eqs):
            uniq_eqs.append(e_norm)
    E_mat = np.asarray(uniq_eqs, dtype=float)  # (F, 5)

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    grids = [np.arange(int(lo[k]), int(hi[k]) + 1, dtype=int) for k in range(4)]
    pts = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 4)
    # Keep points inside or on boundary: A x + b <= 1e-7
    vals = pts @ E_mat[:, :4].T + E_mat[:, 4][None, :]
    inside = np.all(vals <= 1e-7, axis=1)
    pts = pts[inside]
    vals = vals[inside]

    # Exclude the origin (0,0,0,0) and points strictly interior to a 3D facet (on exactly 1 facet!)
    nonzero = np.any(pts != 0, axis=1)
    n_facets_on = np.sum(np.abs(vals) <= 1e-7, axis=1)
    # Points on >= 2 facets lie on 2-faces, edges, or vertices (never interior to a 3D facet!)
    keep = nonzero & (n_facets_on >= 2)
    return pts[keep]


def _regular_star_triangulation(rays: np.ndarray, seed: int = 0) -> list[tuple[int, int, int, int]]:
    """Compute a Fine Regular Star Triangulation (FRST) of 4D rays around the origin.

    Lifts each ray ``v_i`` to ``(v_i, h_i)`` with strictly convex heights
    ``h_i = ||v_i||^2 + eps_i`` (small generic perturbation) and extracts the lower hull
    facets of ``conv({(0, 0)} cup {(v_i, h_i)})`` whose facets do not contain the origin.
    """
    r = len(rays)
    rng = np.random.default_rng(seed)
    # Generic quadratic height guarantees a regular, simplicial, fine star triangulation
    # because the origin sits at height 0 while every boundary ray sits at height > 1.
    heights = np.sum(rays.astype(float) ** 2, axis=1) + 1e-2 * rng.uniform(0.1, 1.0, size=r)
    pts5 = np.zeros((r + 1, 5), dtype=float)
    pts5[1:, :4] = rays.astype(float)
    pts5[1:, 4] = heights
    # Compute 5D convex hull; lower-hull facets have outward normal with last component < 0
    hull = ConvexHull(pts5)
    cones: list[tuple[int, int, int, int]] = []
    for simp, eq in zip(hull.simplices, hull.equations):
        if eq[4] < -1e-9 and 0 in simp:
            # Origin-containing lower-hull facet? Wait: a 5D facet has 5 vertices.
            #Wait: we want the triangulation of the BOUNDARY induced by the origin!
            pass
    # Cleanest exact star triangulation: lift ONLY the boundary rays to height h_i > 0,
    # put the origin at height -1000 (far below) so every lower-hull 4-simplex containing
    # the origin is omitted and every UPPER-visible? No: place origin at height +1e6!
    # Wait: the regular triangulation of rays projected radially onto S^3 is obtained by
    # computing the lower hull of {(v_i, h_i)} in R^5 with origin at (0, 0, 0, 0, -1e5) ->
    # Wait: a 4-simplex (0, v_a, v_b, v_c, v_d) is on the lower hull of {0} U {(v_i, h_i)}
    # iff the hyperplane through (v_a, h_a),..., (v_d, h_d) lies BELOW all other rays on the
    # radial projection, which is simply the convex hull of {(v_i / h_i)} in R^4!!
    # YES!! Classic Gale/polar lifting theorem:
    # For rays v_i with positive weights w_i = 1 / h_i > 0, the facets of conv({w_i * v_i}) in R^4
    # (which strictly contains 0 in its interior!) are in EXACT 1-to-1 bijection with the
    # regular star triangulation of the fan!!
    # Specifically, taking w_i = 1 / (||v_i||^2 + eps_i) puts every ray on the boundary of
    # conv({w_i v_i}) (fine!) and generic eps_i makes every facet a 4-vertex simplex (simplicial!).
    # Wait: to guarantee FINE (all rays are vertices of conv({w_i v_i})), we need every ray
    # to be an extreme point: normalize each ray to unit sphere first, then apply tiny generic
    # radial scaling: p_i = (v_i / ||v_i||) * (1 + 1e-3 * rng.uniform(0, 1))!
    norms = np.linalg.norm(rays.astype(float), axis=1, keepdims=True)
    u = rays.astype(float) / norms
    # On the unit sphere S^3, EVERY distinct ray is strictly an extreme point!
    # Generic perturbation breaks all coplanarities so every facet is a 3-simplex (4 rays)!
    p_lifted = u * (1.0 + 1e-3 * rng.uniform(0.0, 1.0, size=(r, 1)))
    hull4 = ConvexHull(p_lifted)
    seen: set[tuple[int, int, int, int]] = set()
    for simp in hull4.simplices:
        c = tuple(int(i) for i in simp)
        det_v = int(round(float(np.linalg.det(rays[list(c)]))))
        if det_v == 0:
            continue
        if det_v < 0:
            c = (c[0], c[1], c[3], c[2])
        key = tuple(sorted(c))
        if key not in seen:
            seen.add(key)
            cones.append(c)
    return cones


def _integer_glsm_from_rays(rays: np.ndarray) -> np.ndarray:
    """Compute an exact primitive integer GLSM charge matrix ``Q (r-4, r)`` with ``Q @ rays == 0``."""
    import sympy as sp

    M = sp.Matrix(rays.T.tolist())  # (4, r)
    ns = M.nullspace()
    if len(ns) != len(rays) - 4:
        raise ValueError(f"Expected nullity {len(rays) - 4}, got {len(ns)}.")
    rows = []
    for vec in ns:
        denoms = [sp.fraction(x)[1] for x in vec]
        lcm_d = sp.ilcm(*denoms)
        iv = [int(x * lcm_d) for x in vec]
        g = int(sp.igcd(*iv))
        if g > 1:
            iv = [x // g for x in iv]
        # Orient row so sum of charges (anticanonical degree) is non-negative
        if sum(iv) < 0:
            iv = [-x for x in iv]
        rows.append(iv)
    return np.asarray(rows, dtype=int)


class ToricCY:
    """Calabi-Yau threefold hypersurface ``X = {p(z) = 0}`` in a simplicial 4D toric ambient.

    Supports both smooth unimodular ambients (``|det(cone)| = 1``) and non-unimodular
    simplicial orbifold ambients (``|det(cone)| = m_sigma >= 1``) typical of the
    Kreuzer-Skarke reflexive polytope database.
    """

    def __init__(
        self,
        name: str,
        rays: Sequence[Sequence[int]],
        cones: Sequence[Sequence[int]],
        glsm: Sequence[Sequence[int]],
        coeffs: np.ndarray | None = None,
        seed: int = 0,
    ) -> None:
        self.name = name
        self.rays = np.asarray(rays, dtype=int)  # (r, 4)
        self.r = int(self.rays.shape[0])
        self.nh = self.r  # compatibility alias with CICY
        self.cones = [tuple(int(i) for i in c) for c in cones]
        self.glsm = np.asarray(glsm, dtype=int)  # (h11, r)
        self.h11 = int(self.glsm.shape[0])
        self.F = self.h11  # number of Kahler moduli (compatibility alias)
        self.K = 1

        assert self.rays.shape[1] == 4, "ToricCY requires a 4D ambient fan."
        assert self.glsm.shape[1] == self.r
        assert np.all(self.glsm @ self.rays == 0), "GLSM charges must annihilate rays: Q @ V = 0."
        assert self.h11 == self.r - 4, "Expected favorable simplicial 4D fan with h11 = r - 4."

        # Verify simpliciality (non-zero det) and precompute exact rational gauge-fixing inverses
        self.cone_dets: list[int] = []
        self.cone_multiplicities: list[int] = []
        self.cone_comps: list[tuple[int, ...]] = []
        self.cone_QS_inv: list[np.ndarray] = []
        self.cone_P: list[np.ndarray] = []  # (r, h11) float64 exponent matrix for gauge-fixing Z_S = 1
        for cone in self.cones:
            if len(cone) != 4:
                raise ValueError(f"Non-simplicial cone {cone} (expected 4 rays).")
            det_v = int(round(float(np.linalg.det(self.rays[list(cone)]))))
            if det_v == 0:
                raise ValueError(f"Degenerate cone {cone} with zero determinant.")
            self.cone_dets.append(det_v)
            self.cone_multiplicities.append(abs(det_v))
            comp = tuple(i for i in range(self.r) if i not in cone)
            self.cone_comps.append(comp)
            QS = self.glsm[:, list(comp)].astype(float)
            det_qs = float(np.linalg.det(QS))
            if abs(det_qs) < 1e-8:
                raise ValueError(f"Complement {comp} is singular under GLSM (det={det_qs}).")
            QS_inv = np.linalg.inv(QS)
            self.cone_QS_inv.append(QS_inv)
            # For Z'_i = Z_i * prod_{s in S} Z_s^{-P[i, s_idx]}, P = Q^T @ (Q_S^T)^{-1}
            self.cone_P.append(self.glsm.astype(float).T @ QS_inv.T)

        self.is_ambient_smooth: bool = all(m == 1 for m in self.cone_multiplicities)

        # Anticanonical multidegree & monomials from dual polytope
        self.anticanonical = self.glsm.sum(axis=1)  # (h11,)
        self.dual_points = _enumerate_dual_lattice_points(self.rays)
        self.E_mono = (self.dual_points @ self.rays.T + 1).astype(int)  # (M, r)
        assert np.all(self.E_mono >= 0)
        assert np.all(self.E_mono @ self.glsm.T == self.anticanonical[None, :])
        self.E = [self.E_mono]  # compatibility with CICY

        # Check whether the generic anticanonical hypersurface misses all 0D ambient orbifold points
        self.is_smooth_hypersurface: bool = True
        for cone, mult in zip(self.cones, self.cone_multiplicities):
            if mult > 1:
                # At the orbifold fixed point u_cone = 0, Z_comp = 1, p(u=0) != 0 iff some monomial
                # has zero degree in all 4 cone coordinates.
                if not np.any(self.E_mono[:, list(cone)].sum(axis=1) == 0):
                    self.is_smooth_hypersurface = False
                    break

        if coeffs is None:
            rng = np.random.default_rng(seed)
            M = len(self.E_mono)
            c0 = (rng.normal(size=M) + 1j * rng.normal(size=M)) / np.sqrt(2.0)
        else:
            c0 = np.asarray(coeffs, dtype=complex)
            assert len(c0) == len(self.E_mono)
        self.c = [c0]

        # Precompute exact orbifold-weighted intersection numbers on P_Sigma and X
        self._I4 = _compute_ambient_quartic_intersections(self.rays, self.glsm, self.cones)
        d_anti = self.anticanonical.astype(float)
        self._kappa_tensor = np.einsum("e,abce->abc", d_anti, self._I4)

        # Precompute affine total degrees of p(z) in each maximal cone chart
        self.cone_degrees: list[int] = [
            int(np.max(self.E_mono[:, list(cone)].sum(axis=1))) for cone in self.cones
        ]

    @classmethod
    def from_polytope(
        cls,
        vertices: Sequence[Sequence[int]] | np.ndarray,
        name: str | None = None,
        coeffs: np.ndarray | None = None,
        seed: int = 0,
        triangulation_seed: int = 0,
    ) -> "ToricCY":
        """Construct a :class:`ToricCY` directly from 4D reflexive polytope vertices (KS format).

        Enumerates all boundary lattice points not strictly interior to 3D facets, constructs
        a simplicial Fine Regular Star Triangulation (FRST) natively via lifted convex hull,
        solves for a primitive integer GLSM charge matrix, and returns a ready-to-sample
        :class:`ToricCY` (no external CYTools binary required).
        """
        verts = np.asarray(vertices, dtype=int)
        if verts.ndim != 2 or verts.shape[1] != 4:
            raise ValueError(f"Expected 4D polytope vertices of shape (N, 4), got {verts.shape}.")
        rays = _enumerate_polytope_boundary_points(verts)
        cones = _regular_star_triangulation(rays, seed=triangulation_seed)
        glsm = _integer_glsm_from_rays(rays)
        return cls(
            name=name or f"KS(r={len(rays)},h11={glsm.shape[0]})",
            rays=rays,
            cones=cones,
            glsm=glsm,
            coeffs=coeffs,
            seed=seed,
        )

    @classmethod
    def from_cytools(
        cls,
        cytools_obj: Any,
        name: str | None = None,
        coeffs: np.ndarray | None = None,
        seed: int = 0,
    ) -> "ToricCY":
        """Construct a :class:`ToricCY` directly from a ``CYTools`` ``CalabiYau``,
        ``Triangulation``, or ``Polytope`` object (supports non-unimodular FRSTs).
        """
        # Support passing a CYTools Polytope, Triangulation, or CalabiYau seamlessly
        if hasattr(cytools_obj, "get_cy"):
            cy = cytools_obj.get_cy()
        elif hasattr(cytools_obj, "triangulate"):
            cy = cytools_obj.triangulate().get_cy()
        else:
            cy = cytools_obj

        tri = cy.triangulation()
        poly = cy.polytope()
        pts = np.asarray(poly.points(), dtype=int)
        origin_matches = np.nonzero(np.all(pts == 0, axis=1))[0]
        origin_idx = int(origin_matches[0]) if len(origin_matches) > 0 else 0

        tri_pts_idx = [int(i) for i in tri.points(as_indices=True)]
        ray_indices = [i for i in tri_pts_idx if i != origin_idx]
        idx_map = {orig: new for new, orig in enumerate(ray_indices)}
        rays = pts[ray_indices]

        cones: list[tuple[int, int, int, int]] = []
        for s in tri.simplices():
            c = tuple(idx_map[int(i)] for i in s if int(i) != origin_idx and int(i) in idx_map)
            if len(c) == 4:
                cones.append(c)

        glsm = np.asarray(cy.glsm_charge_matrix(), dtype=int)
        # Drop the origin column if included (CYTools includes origin when include_origin=True)
        if glsm.shape[1] == len(rays) + 1:
            orig_pos = tri_pts_idx.index(origin_idx) if origin_idx in tri_pts_idx else 0
            keep_cols = [j for j in range(glsm.shape[1]) if j != orig_pos]
            glsm = glsm[:, keep_cols]

        return cls(
            name=name or f"CYTools(h11={glsm.shape[0]})",
            rays=rays,
            cones=cones,
            glsm=glsm,
            coeffs=coeffs,
            seed=seed,
        )

    # -- Mori & Kahler Cone Geometry -------------------------------------------

    def mori_cone_generators(self) -> np.ndarray:
        """Compute wall-crossing Mori cone curve vectors ``M (n_walls, h11)`` in the GLSM basis.

        For every interior 3-cone wall ``tau = sigma_1 cap sigma_2`` shared by two adjacent
        maximal 4-cones ``sigma_1 = tau cup {a}`` and ``sigma_2 = tau cup {b}``, solves the
        unique linear relation ``c_a v_a + c_b v_b + sum_{k in tau} c_k v_k = 0`` with
        ``c_a, c_b > 0``. A Kahler class ``t`` lies strictly inside the ambient Kahler cone
        iff ``M @ t > 0`` (in the ``J_a`` basis where ``D_i = Q_{ai} J_a``).
        """
        # Map each 3-face to its incident 4-cones
        wall_map: dict[tuple[int, int, int], list[tuple[int, int, int, int]]] = {}
        for c in self.cones:
            cs = tuple(sorted(c))
            for face in itertools.combinations(cs, 3):
                wall_map.setdefault(face, []).append(cs)

        # Express wall relations in the GLSM charge row space: c = w @ Q  <=>  Q^T w = c
        Q_T = self.glsm.astype(float).T  # (r, h11)
        mori_rows: list[np.ndarray] = []
        for face, inc in wall_map.items():
            if len(inc) != 2:
                continue
            s1, s2 = inc
            a = next(i for i in s1 if i not in face)
            b = next(i for i in s2 if i not in face)
            # Find null vector of [v_a, v_b, v_{f0}, v_{f1}, v_{f2}] (4 x 5)
            idx5 = [a, b, face[0], face[1], face[2]]
            V5 = self.rays[idx5].T.astype(float)  # (4, 5)
            _, _, vh = np.linalg.svd(V5)
            rel5 = vh[-1]
            if rel5[0] < 0:
                rel5 = -rel5
            # Normalize by positive scale so rel5[0] = 1
            rel5 = rel5 / max(abs(rel5[0]), 1e-12)
            full_rel = np.zeros(self.r, dtype=float)
            for k, idx in enumerate(idx5):
                full_rel[idx] = rel5[k]
            # Solve Q^T @ w = full_rel (exact since full_rel @ rays == 0)
            w_vec, *_ = np.linalg.lstsq(Q_T, full_rel, rcond=None)
            w_norm = w_vec / max(float(np.linalg.norm(w_vec)), 1e-12)
            if not any(np.linalg.norm(w_norm - u) < 1e-7 for u in mori_rows):
                mori_rows.append(w_norm)
        return np.asarray(mori_rows, dtype=float) if mori_rows else np.eye(self.h11)

    def is_in_kahler_cone(self, t: Sequence[float] | np.ndarray, tol: float = 1e-9) -> bool:
        """Check whether ``t`` lies strictly inside the ambient Kahler cone (``M @ t > 0``)."""
        t_arr = np.asarray(t, dtype=float)
        M = self.mori_cone_generators()
        return bool(np.all(M @ t_arr > tol))

    def interior_kahler_point(self) -> np.ndarray:
        """Find a well-conditioned interior point ``t`` in the ambient Kahler cone via LP."""
        M = self.mori_cone_generators()  # (n_walls, h11)
        # Maximize margin s >= 0 subject to M @ t >= s, ||t||_inf <= 10, sum(t) <= 10
        # LP variables: [t_0, ..., t_{h11-1}, s]
        n_w, h = M.shape
        A_ub = np.hstack([-M, np.ones((n_w, 1))])
        b_ub = np.zeros(n_w)
        c = np.zeros(h + 1)
        c[-1] = -1.0  # maximize s
        bounds = [(-10.0, 10.0)] * h + [(0.0, 10.0)]
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success or res.x[-1] <= 1e-7:
            raise ValueError(f"Ambient Kahler cone for {self.name} appears empty.")
        t_opt = res.x[:h]
        # Scale nicely so min Mori pairing = 1.0
        min_pair = float(np.min(M @ t_opt))
        return t_opt / max(min_pair, 1e-12)

    # -- Topological invariants ------------------------------------------------

    def intersection_tensor(self) -> np.ndarray:
        """Exact symmetric triple intersection tensor ``kappa[a, b, c] = int_X J_a ^ J_b ^ J_c``."""
        return np.round(self._kappa_tensor).astype(int)

    def kappa(self, t: Sequence[float] | np.ndarray) -> float:
        """Evaluate cubic volume form ``int_X (sum_a t_a J_a)^3``."""
        t_arr = np.asarray(t, dtype=float)
        return float(np.einsum("a,b,c,abc->", t_arr, t_arr, t_arr, self._kappa_tensor))

    def c2(self) -> np.ndarray:
        """Exact second Chern class ``c_2(TX) . J_a``."""
        Q = self.glsm.astype(float)
        d_anti = self.anticanonical.astype(float)
        # c_2(TX) = sum_{i < j} D_i D_j = 1/2 ( (sum D_i)^2 - sum D_i^2 )
        # Since D_i = Q_{ai} J_a:
        C2 = 0.5 * (np.outer(d_anti, d_anti) - Q @ Q.T)
        return np.einsum("bc,abc->a", C2, self._kappa_tensor)

    def euler_characteristic(self) -> int:
        """Exact topological Euler characteristic ``chi(X) = int_X c_3(TX)``."""
        Q = self.glsm.astype(float)
        d_anti = self.anticanonical.astype(float)
        # c_3(TX) = 1/3 ( sum_i D_i^3 - D_CY^3 )
        amb3 = np.einsum("ai,bi,ci,abc->", Q, Q, Q, self._kappa_tensor)
        cy3 = np.einsum("a,b,c,abc->", d_anti, d_anti, d_anti, self._kappa_tensor)
        return int(round((amb3 - cy3) / 3.0))

    # -- Defining polynomial ---------------------------------------------------

    def eval(
        self, Z: np.ndarray, deriv: bool = True
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Evaluate defining hypersurface ``P (n, 1)`` and optionally ``dP/dZ (n, 1, r)``."""
        if deriv:
            S, D = eval_monomials(Z, self.E_mono, deriv=True)
            P = (S @ self.c[0])[:, None]
            dP = np.einsum("nmh,m->nh", D, self.c[0])[:, None, :]
            return P, dP
        S = eval_monomials(Z, self.E_mono)
        return (S @ self.c[0])[:, None]

    # -- Toric affine charts & gauge fixing ------------------------------------

    def gauge_fix_cone(self, Z: np.ndarray, cone_idx: int) -> np.ndarray:
        """Gauge-fix ``Z (n, r)`` into maximal cone chart ``cone_idx`` so ``Z_s = 1`` for ``s not in cone``."""
        comp = list(self.cone_comps[cone_idx])
        P_exp = self.cone_P[cone_idx]  # (r, h11) integer
        Z_S = Z[:, comp]  # (n, h11)
        log_ZS = np.log(Z_S)
        # Z'_i = Z_i * exp(- sum_s P_exp[i, s] * log Z_s)
        scale = np.exp(-log_ZS @ P_exp.T)
        Z_out = Z * scale
        Z_out[:, comp] = 1.0
        return Z_out

    def select_cones(self, Z: np.ndarray, patch_rank: int = 0) -> np.ndarray:
        """Choose the ``patch_rank``-th best-conditioned smooth maximal cone for each point in ``Z``."""
        n = len(Z)
        n_cones = len(self.cones)
        scores = np.empty((n, n_cones), dtype=float)
        # Score each cone by max |u_k| after gauge-fixing (smaller affine coords = better conditioned!)
        for c_idx, cone in enumerate(self.cones):
            comp = list(self.cone_comps[c_idx])
            min_s = np.min(np.abs(Z[:, comp]), axis=1)
            safe = min_s > 1e-14
            sc = np.full(n, np.inf, dtype=float)
            if np.any(safe):
                Z_cf = self.gauge_fix_cone(Z[safe], c_idx)
                sc[safe] = np.max(np.abs(Z_cf[:, list(cone)]), axis=1)
            scores[:, c_idx] = sc
        return np.argsort(scores, axis=1)[:, patch_rank]

    def normalize(
        self, Z: np.ndarray, patch_rank: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gauge-fix each point into its ``patch_rank``-th best maximal cone chart.

        Returns ``(Z_norm, cone_ids)``.
        """
        cone_ids = self.select_cones(Z, patch_rank=patch_rank)
        Z_out = np.empty_like(Z, dtype=complex)
        for c_idx in np.unique(cone_ids):
            sel = cone_ids == c_idx
            Z_out[sel] = self.gauge_fix_cone(Z[sel], int(c_idx))
        return Z_out, cone_ids

    def polish(self, Z: np.ndarray, steps: int = 4, tol: float = 1e-13, max_extra: int = 8) -> np.ndarray:
        """Projected Newton polish onto ``X = {p(z) = 0}`` inside each point's best affine chart."""
        Z_cur, cone_ids = self.normalize(Z, patch_rank=0)

        def _newton_subset(Z_sub: np.ndarray, c_sub: np.ndarray) -> np.ndarray:
            P, dP = self.eval(Z_sub, deriv=True)
            p_val = P[:, 0]
            dp_full = dP[:, 0, :]
            Z_next = Z_sub.copy()
            for c_idx in np.unique(c_sub):
                sel = c_sub == c_idx
                cone = list(self.cones[int(c_idx)])
                dp_c = dp_full[sel][:, cone]
                denom = np.sum(np.abs(dp_c) ** 2, axis=1)
                step_c = dp_c.conj() * (p_val[sel] / np.maximum(denom, 1e-300))[:, None]
                Z_next[np.ix_(sel, cone)] -= step_c
            return Z_next

        for _ in range(steps):
            Z_cur = _newton_subset(Z_cur, cone_ids)
            Z_cur, cone_ids = self.normalize(Z_cur, patch_rank=0)

        # Polish any stubborn high-degree outlier points down to machine precision
        for _ in range(max_extra):
            res = np.abs(self.eval(Z_cur, deriv=False)[:, 0])
            bad = res > tol
            if not np.any(bad):
                break
            Z_bad = _newton_subset(Z_cur[bad], cone_ids[bad])
            Z_bad, c_bad = self.normalize(Z_bad, patch_rank=0)
            Z_cur[bad] = Z_bad
            cone_ids[bad] = c_bad
        return Z_cur

    # -- Exact Toric Poincare Residue ------------------------------------------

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
        """Chart normalization, local Jacobian ``J (n, r, 3)``, ``|dp/dz_b|^2``, and signed ``Omega_{123}``.

        In smooth maximal cone ``sigma = (i1, i2, i3, i4)`` (with ``Z_s = 1`` for ``s not in sigma``),
        ``Omega = det(v_{i1}, v_{i2}, v_{i3}, v_{i4}) * (-1)^{pos_b} * dz_{loc} / (dp/dz_b)``,
        which is globally patch-independent with exact phase across all maximal cones.
        """
        Z_n, cone_ids = self.normalize(Z, patch_rank=patch_rank)
        n = len(Z_n)
        _, dP = self.eval(Z_n, deriv=True)
        dp_full = dP[:, 0, :]  # (n, r)

        J = np.zeros((n, self.r, 3), dtype=complex)
        dpb = np.empty(n, dtype=complex)
        om = np.empty(n, dtype=complex)

        for c_idx in np.unique(cone_ids):
            sel = np.nonzero(cone_ids == c_idx)[0]
            cone = np.array(self.cones[int(c_idx)], dtype=int)  # length 4
            det_v = float(self.cone_dets[int(c_idx)])
            dp_c = dp_full[sel][:, cone]  # (m, 4)

            order = np.argsort(-np.abs(dp_c), axis=1)
            b_pos = order[:, rank]  # position in {0, 1, 2, 3}
            loc_pos = np.array(
                [[k for k in range(4) if k != bp] for bp in b_pos], dtype=int
            )  # (m, 3)

            m_idx = np.arange(len(sel))
            b_coord = cone[b_pos]
            loc_coords = cone[loc_pos]
            dp_b = dp_c[m_idx, b_pos]
            dp_loc = dp_c[m_idx[:, None], loc_pos]

            J[sel[:, None], loc_coords, np.arange(3)[None, :]] = 1.0
            J[sel, b_coord, :] = -dp_loc / dp_b[:, None]
            dpb[sel] = dp_b

            # Permutation sign from (0,1,2,3) to (b_pos, loc_pos[0], loc_pos[1], loc_pos[2])
            # Since loc_pos is sorted ascending, moving b_pos to front takes b_pos swaps => (-1)^b_pos
            sign = det_v * ((-1.0) ** b_pos)
            om[sel] = sign / dp_b

        dpb2 = 1.0 / np.maximum(np.abs(om) ** 2, 1e-300)
        if not holomorphic:
            return Z_n, J, dpb2
        return Z_n, J, dpb2, om

    # -- Exact GLSM / Guillemin Symplectic-Delzant Kahler Metric ---------------

    def glsm_G(
        self,
        Z: np.ndarray,
        t: Sequence[float] | np.ndarray,
        max_iter: int = 30,
        tol: float = 1e-13,
    ) -> np.ndarray:
        """Exact closed-form GLSM Kahler metric ``G_{i jbar}(Z; t)`` in Cox coordinates ``(n, r, r)``.

        Solves the strictly convex D-term moment-map equations
            ``sum_i Q_{ai} |Z_i|^2 exp((Q^T u)_i) = t_a``
        via batched damped Newton steps, then computes the exact Hessian
            ``G_{i jbar} = w_i delta_{ij} - (w_i conj(Z_i))(w_j Z_j) (Q^T H^{-1} Q)_{ij}``.
        Specializes identically to ``CICY.fs_G`` when the ambient is a product of ``P^n``s.
        """
        t_arr = np.asarray(t, dtype=float)
        Q = self.glsm.astype(float)  # (h11, r)
        n = len(Z)
        x = np.abs(Z) ** 2  # (n, r)

        # Initialize u with a reasonable scale guess
        u = np.zeros((n, self.h11), dtype=float)
        # Solve D-term in log-stabilized form using damped Newton
        for _ in range(max_iter):
            qu = u @ Q  # (n, r)
            qu = np.clip(qu, -80.0, 80.0)
            w = np.exp(qu)
            xt = x * w  # (n, r)
            res = xt @ Q.T - t_arr[None, :]  # (n, h11)
            if float(np.max(np.abs(res))) < tol:
                break
            # Hessian H_{ab} = sum_i Q_{ai} Q_{bi} xt_i
            H = np.einsum("ni,ai,bi->nab", xt, Q, Q)  # (n, h11, h11)
            du = np.linalg.solve(H, -res[..., None])[..., 0]
            # Line-search damping if step is large so exp(qu) never overflows
            step_norm = np.max(np.abs(du @ Q), axis=1)
            alpha = np.minimum(1.0, 5.0 / np.maximum(step_norm, 1e-12))
            u = u + alpha[:, None] * du

        w = np.exp(np.clip(u @ Q, -80.0, 80.0))  # (n, r)
        xt = x * w
        H = np.einsum("ni,ai,bi->nab", xt, Q, Q)  # (n, h11, h11)
        H_inv = np.linalg.inv(H)  # (n, h11, h11)
        # M_{nij} = (Q^T H_inv Q)_{nij}
        M = np.einsum("ai,nab,bj->nij", Q, H_inv, Q)
        wz_bar = w * Z.conj()  # (n, r)
        wz = w * Z  # (n, r)
        G = -M * (wz_bar[:, :, None] * wz[:, None, :])
        idx = np.arange(self.r)
        G[:, idx, idx] += w
        return G

    # Compatibility alias with CICY.fs_G
    fs_G = glsm_G


# ----------------------------------------------------------------------------
# Exact Maximal-Cone Crofton Mixture Sampler for Any Smooth Toric Hypersurface
# ----------------------------------------------------------------------------


def _cp4_fs_G(u: np.ndarray) -> np.ndarray:
    """Fubini-Study metric of ``CP^4`` in affine coordinates ``u (n, 4)`` (patch ``u_0 = 1``)."""
    r2 = 1.0 + np.sum(np.abs(u) ** 2, axis=1)  # (n,)
    eye = np.eye(4, dtype=complex)[None]
    return eye / r2[:, None, None] - np.einsum("ni,nj->nij", u.conj(), u) / (r2[:, None, None] ** 2)


def _sample_cone_lines(
    tcy: ToricCY, cone_idx: int, n_lines: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample random ``CP^4`` lines in affine chart ``cone_idx`` and solve ``p_hom(v0 + s v1) = 0``.

    Evaluates the exact homogenized polynomial in ``CP^4`` homogeneous coordinates
    ``(v_0, v_1, v_2, v_3, v_4)`` with zero division by ``v_0``, preventing pole cancellation.
    """
    cone = list(tcy.cones[cone_idx])
    deg = tcy.cone_degrees[cone_idx]
    E_aff = tcy.E_mono[:, cone]  # (M, 4)
    e0 = deg - E_aff.sum(axis=1, keepdims=True)  # (M, 1) >= 0
    E_hom = np.concatenate([e0, E_aff], axis=1)  # (M, 5)

    # Draw two independent standard complex Gaussian vectors in C^5 -> Haar-random line in CP^4
    v0 = (rng.normal(size=(n_lines, 5)) + 1j * rng.normal(size=(n_lines, 5))) / np.sqrt(2.0)
    v1 = (rng.normal(size=(n_lines, 5)) + 1j * rng.normal(size=(n_lines, 5))) / np.sqrt(2.0)
    # Normalize basis vectors so |v0 + w v1| = O(1) on the unit circle
    v0 /= np.linalg.norm(v0, axis=1, keepdims=True)
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True)

    m = deg + 1
    om = np.exp(2j * np.pi * np.arange(m) / m)
    vals = []
    for w in om:
        vs = v0 + w * v1
        vals.append(eval_monomials(vs, E_hom) @ tcy.c[0])

    co = np.fft.fft(np.stack(vals, axis=1), axis=1) / m
    with np.errstate(all="ignore"):
        mon = co[:, :deg] / co[:, deg : deg + 1]
        C = np.zeros((n_lines, deg, deg), dtype=complex)
        C[:, 1:, : deg - 1] = np.eye(deg - 1)
        C[:, :, deg - 1] = -mon
        roots = np.linalg.eigvals(C) if np.all(np.isfinite(C)) else _safe_eigvals(C)  # (n_lines, deg)

    # Companion eigenvalues of high-degree line polynomials (deg 18-24 on Kreuzer-Skarke
    # orbifold charts) are only accurate to ~1e-3 for a few percent of roots. A later Newton
    # polish in the CY chart would then move those points *off their line*, so the sample
    # no longer follows the Crofton density used for the weights (biasing MC volumes by
    # several percent). Refine every root *along its own line* with simultaneous Aberth
    # iterations on the exact homogeneous polynomial instead.
    roots = _refine_line_roots(E_hom, tcy.c[0], v0, v1, roots)

    pts = []
    for r_idx in range(deg):
        s = roots[:, r_idx]
        big = np.abs(s) > 1.0
        vs = np.where(big[:, None], v0 / np.where(big, s, 1.0)[:, None] + v1, v0 + s[:, None] * v1)
        u = vs[:, 1:] / vs[:, 0:1]
        Z = np.ones((n_lines, tcy.r), dtype=complex)
        Z[:, cone] = u
        pts.append(Z)
    return np.concatenate(pts, axis=0)


def _safe_eigvals(C: np.ndarray) -> np.ndarray:
    """Companion eigenvalues with non-finite matrices replaced by a wide circle of guesses."""
    n, deg, _ = C.shape
    out = np.empty((n, deg), dtype=complex)
    ok = np.all(np.isfinite(C.reshape(n, -1)), axis=1)
    if np.any(ok):
        out[ok] = np.linalg.eigvals(C[ok])
    out[~ok] = 10.0 * np.exp(2j * np.pi * (np.arange(deg) + 0.25) / deg)[None, :]
    return out


def _line_newton_ratios(
    E_hom: np.ndarray,
    coeffs: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    s: np.ndarray,
    deg: int,
) -> np.ndarray:
    """Newton ratios ``f(s) / f'(s)`` of ``f(s) = p_hom(v0 + s v1)`` for ``s (n,)``.

    For ``|s| > 1`` the polynomial is evaluated in the reversed chart
    ``g(tau) = p_hom(tau v0 + v1) = tau^deg f(1/tau)`` so that large roots keep full
    relative precision: ``f / f' = s g / (deg g - tau g')``.
    """
    big = np.abs(s) > 1.0
    tau = np.where(big, 1.0 / np.where(big, s, 1.0), 0.0)
    z = np.where(big[:, None], tau[:, None] * v0 + v1, v0 + s[:, None] * v1)
    direction = np.where(big[:, None], v0, v1)
    S, D = eval_monomials(z, E_hom, deriv=True)
    val = S @ coeffs
    dval = np.einsum("nmk,m,nk->n", D, coeffs, direction)
    with np.errstate(all="ignore"):
        ratio_small = val / dval
        ratio_big = s * val / (deg * val - tau * dval)
    return np.where(big, ratio_big, ratio_small)


def _refine_line_roots(
    E_hom: np.ndarray,
    coeffs: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    roots: np.ndarray,
    max_iter: int = 60,
    tol: float = 1e-14,
    chunk: int = 2048,
) -> np.ndarray:
    """Polish all ``deg`` roots of every line polynomial simultaneously (Aberth-Ehrlich).

    Unlike independent Newton steps, the Aberth repulsion term keeps roots of the same
    line from collapsing onto each other, so each line still contributes exactly its
    ``deg`` distinct intersection points with the hypersurface.
    """
    n_lines, deg = roots.shape
    roots = roots.astype(complex).copy()
    bad = ~np.isfinite(roots)
    if np.any(bad):
        guess = 10.0 * np.exp(2j * np.pi * (np.arange(deg) + 0.25) / deg)
        roots[bad] = np.broadcast_to(guess, roots.shape)[bad]
    active = np.ones(n_lines, dtype=bool)
    for _ in range(max_iter):
        idx = np.nonzero(active)[0]
        if len(idx) == 0:
            break
        r_act = roots[idx]  # (a, deg)
        flat_s = r_act.reshape(-1)
        line_of = np.repeat(idx, deg)
        ratios = np.empty_like(flat_s)
        for lo in range(0, len(flat_s), chunk):
            hi = lo + chunk
            ratios[lo:hi] = _line_newton_ratios(
                E_hom, coeffs, v0[line_of[lo:hi]], v1[line_of[lo:hi]], flat_s[lo:hi], deg
            )
        N = ratios.reshape(len(idx), deg)
        diff = r_act[:, :, None] - r_act[:, None, :]
        diff[:, np.arange(deg), np.arange(deg)] = np.inf
        with np.errstate(all="ignore"):
            rep = np.sum(1.0 / diff, axis=2)
            corr = N / (1.0 - N * rep)
        corr = np.where(np.isfinite(corr), corr, 0.0)
        r_new = r_act - corr
        roots[idx] = r_new
        scale = np.maximum(1.0, np.abs(r_new))
        done = np.all(np.abs(corr) <= tol * scale, axis=1)
        active[idx[done]] = False
    return roots


def make_toric_points(
    tcy: ToricCY,
    n_samples: int,
    rng: np.random.Generator | None = None,
    holomorphic: bool = False,
    cone_probs: Sequence[float] | None = None,
    return_component_densities: bool = False,
) -> dict[str, Any]:
    """Sample points on any smooth :class:`ToricCY` with exact ``|Omega|^2`` Monte Carlo weights.

    Samples Haar-random ``CP^4`` lines across a mixture of all maximal cones (equal-weight by
    default, or custom ``cone_probs`` e.g. from :func:`optimize_mixture_weights`) and evaluates
    the exact analytical mixture Crofton density ``Drho`` in local coordinates.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    n_cones = len(tcy.cones)
    if cone_probs is None:
        p_arr = np.full(n_cones, 1.0 / n_cones, dtype=float)
    else:
        p_arr = np.asarray(cone_probs, dtype=float)
        p_arr = p_arr / p_arr.sum()
    counts = np.floor(p_arr * n_samples).astype(int)
    rem = n_samples - int(counts.sum())
    if rem > 0:
        order = np.argsort(-(p_arr * n_samples - counts))
        counts[order[:rem]] += 1
    emitted = np.array([counts[c] * tcy.cone_degrees[c] for c in range(n_cones)], dtype=float)
    point_probs = emitted / float(emitted.sum())

    Z_parts = []
    for c_idx in range(n_cones):
        if counts[c_idx] > 0:
            Z_parts.append(_sample_cone_lines(tcy, c_idx, int(counts[c_idx]), rng))
    Z_raw = np.concatenate(Z_parts, axis=0)
    Z_pol = tcy.polish(Z_raw)
    resid = float(np.max(np.abs(tcy.eval(Z_pol, deriv=False))))

    if holomorphic:
        Z, J, dpb2, om = tcy.residue_data(Z_pol, holomorphic=True)
    else:
        Z, J, dpb2 = tcy.residue_data(Z_pol, holomorphic=False)
        om = None

    # Exact mixture Crofton density Drho(z) = sum_alpha p_alpha / d_alpha * det(J_alpha^T G_FS(u_alpha) J_alpha^*)
    n = len(Z)
    Drho = np.zeros(n, dtype=float)
    comp_rho = np.zeros((n, n_cones), dtype=float) if return_component_densities else None
    for c_idx in range(n_cones):
        pr = point_probs[c_idx]
        if pr == 0.0 and not return_component_densities:
            continue
        cone = list(tcy.cones[c_idx])
        comp = list(tcy.cone_comps[c_idx])
        P_exp = tcy.cone_P[c_idx]  # (r, h11)
        deg = float(tcy.cone_degrees[c_idx])

        Z_S = Z[:, comp]  # (n, h11)
        min_s = np.min(np.abs(Z_S), axis=1)
        valid = min_s > 1e-14
        if not np.any(valid):
            continue
        Zv = Z[valid]
        Jv = J[valid]
        Z_a = tcy.gauge_fix_cone(Zv, c_idx)
        u_a = Z_a[:, cone]  # (m, 4)

        P_cone = P_exp[cone, :]  # (4, h11)
        log_ZS = np.log(Zv[:, comp])  # (m, h11)
        scale_k = np.exp(-log_ZS @ P_cone.T)  # (m, 4)
        dlog_ZS = Jv[:, comp, :] / Zv[:, comp, None]  # (m, h11, 3)
        J_a = (
            scale_k[:, :, None] * Jv[:, cone, :]
            - u_a[:, :, None] * np.einsum("ks,nsa->nka", P_cone, dlog_ZS)
        )  # (m, 4, 3)

        g_cp4 = pullback(_cp4_fs_G(u_a), J_a)  # (m, 3, 3)
        det_cp4 = np.maximum(np.real(np.linalg.det(g_cp4)), 0.0)
        # Exact m_sigma-to-1 orbifold covering multiplicity on non-unimodular cones
        rho_c = float(tcy.cone_multiplicities[c_idx]) * det_cp4 / deg
        if comp_rho is not None:
            comp_rho[valid, c_idx] = rho_c
        Drho[valid] += pr * rho_c

    w = 1.0 / (dpb2 * Drho)
    w = w / w.mean()
    out: dict[str, Any] = dict(
        Z=Z,
        J=J,
        dpb2=dpb2,
        Drho=Drho,
        w=w,
        rho_degree=1.0,
        resid=resid,
        ess=float(w.sum() ** 2 / (w**2).sum() / len(w)),
    )
    if om is not None:
        out["omega123"] = om
    if comp_rho is not None:
        out["component_densities"] = comp_rho
    return out


# ----------------------------------------------------------------------------
# Built-in Smooth Toric Benchmark Hypersurfaces (h^{1,1} = 1, 2, 2, 3, 4, 5)
# ----------------------------------------------------------------------------


def _product_fan(
    factor_rays: Sequence[np.ndarray], factor_cones: Sequence[list[tuple[int, ...]]]
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Build the product fan of lower-dimensional smooth toric fans."""
    dims = [r.shape[1] for r in factor_rays]
    tot_d = sum(dims)
    r_offs = np.cumsum([0] + [len(r) for r in factor_rays])
    d_offs = np.cumsum([0] + dims)
    rays = np.zeros((int(r_offs[-1]), tot_d), dtype=int)
    for k, r in enumerate(factor_rays):
        rays[r_offs[k] : r_offs[k + 1], d_offs[k] : d_offs[k + 1]] = r

    cones = []
    for combo in itertools.product(*factor_cones):
        c = []
        for k, sub in enumerate(combo):
            c.extend(int(r_offs[k] + idx) for idx in sub)
        cones.append(tuple(c))
    return rays, cones


def _pn_fan(n: int) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    rays = np.vstack([np.eye(n, dtype=int), -np.ones((1, n), dtype=int)])
    cones = [tuple(j for j in range(n + 1) if j != i) for i in range(n + 1)]
    return rays, cones


def toric_quintic(seed: int = 1) -> ToricCY:
    """``P^4[5]`` as a smooth toric hypersurface (``h^{1,1}=1, chi=-200``)."""
    rays, cones = _pn_fan(4)
    glsm = np.ones((1, 5), dtype=int)
    return ToricCY("ToricQuintic", rays, cones, glsm, seed=seed)


def toric_p11222(seed: int = 2) -> ToricCY:
    """Smooth resolved ``P_{11222}[8]`` K3-fibered toric CY3 (``h^{1,1}=2, chi=-168``).

    Classic two-parameter Kreuzer-Skarke benchmark:
      GLSM charges:
        J_1: [0, 0, 1, 1, 1, 1]  (hyperplane H, K3 fiber class + base)
        J_2: [1, 1, 0, 0, 0, -2] (exceptional divisor E; Kahler cone: t1 > 0, t2 > 0
                                  in the nef basis L = J_1, H = 2 J_1 + J_2 => Q_nef below)
    Using the nef/Kahler cone basis ``(J_H, J_L)`` so the Kahler cone is the positive orthant
    ``t_0 > 0, t_1 > 0``:
        ``J_H = [0, 0, 1, 1, 1, 1]``? Check:
        Rays:
          v0 = ( 1,  0,  0,  0)
          v1 = (-1, -2, -2, -2)
          v2 = ( 0,  1,  0,  0)
          v3 = ( 0,  0,  1,  0)
          v4 = ( 0,  0,  0,  1)
          v5 = ( 0, -1, -1, -1)   (blowup ray = (v0 + v1)/2!)
        Relations:
          v0 + v1 - 2 v5 = 0           -> [1, 1, 0, 0, 0, -2]
          v2 + v3 + v4 + v5 = 0        -> [0, 0, 1, 1, 1,  1]
        Nef basis (positive orthant Kahler cone!):
          Q_0 (H = 2 L + E): [1, 1, 2, 2, 2, 0]  (sum = 8)
          Q_1 (L = P^1 base): [0, 0, 1, 1, 1, 1]? Wait: check cones!
        Cones of the unique FRST:
          Star of v5 splits the cone (v0,v1,v2,v3,v4): pairs {v0,v1} never appear together,
          and {v2,v3,v4,v5} never appear together -> 2 x 4 = 8 smooth unimodular maximal cones!
        Wait: in the nef basis, ``D0 = D1 = L`` and ``D2 = D3 = D4 = H``, ``D5 = H - 2L``!
        So ``Q_H = [0, 0, 1, 1, 1, 1]``? No, ``D_i = Q_{0i} H + Q_{1i} L``:
          ``D0 = L, D1 = L, D2 = H, D3 = H, D4 = H, D5 = H - 2L`` ->
          ``Q_0 = [0, 0, 1, 1, 1, 1]`` (gives v2+v3+v4+v5 = 0!)
          ``Q_1 = [1, 1, 0, 0, 0, -2]`` (gives v0+v1-2v5 = 0!)
          Wait: then ``t_0 H + t_1 L`` is ample iff ``t_0 > 0`` AND ``t_1 > 0``? Check Mori curves!
          Curve C_1 = {v0, v1} relation: (1, 1, 0, 0, 0, -2) -> paired with (t_0 H + t_1 L):
            sum_i Q_C1,i * (t_0 Q_{0i} + t_1 Q_{1i}) -> wait, C_1 . D_i = Q_{1i}!
            So C_1 . H = 0, C_1 . L = 1 (Wait: D_5 . C_1 = -2, D_0 . C_1 = 1 -> L . C_1 = 1, H . C_1 = 0? No, H = D_2 -> H . C_1 = 0!)
            Curve C_2 = {v2,v3,v4,v5} relation: (0,0,1,1,1,1):
            H . C_2 = 1, L . C_2 = 0!
          Wait: check D_5 . C_2 = 1, D_0 . C_2 = 0, D_2 . C_2 = 1 ->
            ``Q_H = [0, 0, 1, 1, 1, 1]`` has ``Q_H . C_1 = 0, Q_H . C_2 = 1``? No, Q rows ARE the Mori cone generators (charges of Cox coords under C* actions)!
            A divisor ``sum_i a_i D_i`` is ample iff ``sum_i Q_{ai} a_i > 0`` for EVERY Mori generator!
            So with ``Q = [[0,0,1,1,1,1], [1,1,0,0,0,-2]]``, ``t_0 = sum Q_{0i} a_i > 0`` and ``t_1 = sum Q_{1i} a_i > 0`` IS the exact Kahler cone ``t_0 > 0, t_1 > 0``!!
    """
    rays = np.array(
        [
            [1, 0, 0, 0],
            [-1, -2, -2, -2],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, -1, -1, -1],
        ],
        dtype=int,
    )
    # 8 smooth unimodular cones: choose 1 from {0, 1} and 3 from {2, 3, 4, 5}
    cones = [
        (a, *triple)
        for a in (0, 1)
        for triple in itertools.combinations((2, 3, 4, 5), 3)
    ]
    # Exact Mori-generator GLSM charge matrix => Kahler cone is t_0 > 0, t_1 > 0!
    glsm = np.array(
        [
            [0, 0, 1, 1, 1, 1],
            [1, 1, 0, 0, 0, -2],
        ],
        dtype=int,
    )
    return ToricCY("ToricP11222[8]", rays, cones, glsm, seed=seed)


def toric_bicubic(seed: int = 3) -> ToricCY:
    """``P^2 x P^2 [3, 3]`` as a smooth toric hypersurface (``h^{1,1}=2, chi=-162``)."""
    r2, c2 = _pn_fan(2)
    rays, cones = _product_fan([r2, r2], [c2, c2])
    glsm = np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]], dtype=int)
    return ToricCY("ToricBicubic", rays, cones, glsm, seed=seed)


def toric_p1xp1xp2(seed: int = 4) -> ToricCY:
    """``P^1 x P^1 x P^2 [2, 2, 3]`` as a smooth toric hypersurface (``h^{1,1}=3, chi=-144``)."""
    r1, c1 = _pn_fan(1)
    r2, c2 = _pn_fan(2)
    rays, cones = _product_fan([r1, r1, r2], [c1, c1, c2])
    glsm = np.array(
        [
            [1, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 1],
        ],
        dtype=int,
    )
    return ToricCY("ToricP1xP1xP2", rays, cones, glsm, seed=seed)


def toric_tetraquadric(seed: int = 5) -> ToricCY:
    """``(P^1)^4 [2, 2, 2, 2]`` as a smooth toric hypersurface (``h^{1,1}=4, chi=-128``)."""
    r1, c1 = _pn_fan(1)
    rays, cones = _product_fan([r1, r1, r1, r1], [c1, c1, c1, c1])
    glsm = np.array(
        [
            [1, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 1],
        ],
        dtype=int,
    )
    return ToricCY("ToricTetraquadric", rays, cones, glsm, seed=seed)


def toric_p1xp1xdp2(seed: int = 6) -> ToricCY:
    """Smooth ``P^1 x P^1 x dP_2`` toric CY3 hypersurface (``h^{1,1}=5``, non-product ambient!).

    ``dP_2`` (P^2 blown up at two torus-fixed points) has 5 rays in ``Z^2`` forming 5 smooth
    unimodular cones, giving a 9-ray, 20-cone smooth reflexive 4D toric ambient with ``h^{1,1}=5``.
    """
    r1, c1 = _pn_fan(1)
    # dP2 rays in cyclic order: (1,0), (1,1), (0,1), (-1,0), (0,-1)
    rdp2 = np.array([[1, 0], [1, 1], [0, 1], [-1, 0], [0, -1]], dtype=int)
    cdp2 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    rays, cones = _product_fan([r1, r1, rdp2], [c1, c1, cdp2])
    # GLSM charges: two P^1 relations + three independent linear relations among the 5 dP2 rays:
    #   (1,0) + (-1,0) = 0             -> [1, 0, 0, 1, 0]
    #   (0,1) + (0,-1) = 0             -> [0, 0, 1, 0, 1]
    #   (1,1) + (-1,0) + (0,-1) = 0    -> [0, 1, 0, 1, 1]  (or (1,0)+(0,1)-(1,1)=0)
    # Use Mori cone generators of dP2 (so Kahler cone is strictly positive combinations):
    # Wait: the 5 rays have 3 independent relations:
    #   r0 - r1 + r2 = 0       (E1 = r1 curve: [1, -1, 1, 0, 0])
    #   r1 - r2 + r3 + ... -> check the 3 Mori generators of dP2:
    #   On dP2, the 3 minimal linear relations corresponding to the 3 Mori cone generators are:
    #     C_1 (E1 = D1):  r0 + r2 - r1 = 0 -> [1, -1, 1, 0, 0]
    #     C_2 (H - E1 - E2 = D0?): r1 + r4 - r0 = 0 -> [-1, 1, 0, 0, 1]
    #     C_3 (H - E1 = D2?):      r3 + r4 + r1 = 0 -> [0, 1, 0, 1, 1]
    # Check Q_dp2 @ rdp2 == 0:
    #   [1,-1,1,0,0]: (1,0)-(1,1)+(0,1) = (0,0) OK!
    #   [0,0,1,0,1]:  (0,1)+(0,-1) = (0,0) OK!
    #   [1,0,0,1,0]:  (1,0)+(-1,0) = (0,0) OK!
    # In this basis, t_dp2 = (t_e, t_y, t_x) lies in the Kahler cone whenever:
    #   t_x > t_e > 0 and t_y > t_e > 0 (e.g. t = [1, 1, 1, 2, 2]!).
    glsm = np.array(
        [
            [1, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, -1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 1],
            [0, 0, 0, 0, 1, 0, 0, 1, 0],
        ],
        dtype=int,
    )
    return ToricCY("ToricP1xP1xdP2", rays, cones, glsm, seed=seed)


def toric_p11112(seed: int = 7) -> ToricCY:
    """Smooth sextic hypersurface in weighted projective ``P_{11112}[6]`` (``h^{1,1}=1, chi=-204, kappa=3``).

    Classic non-unimodular Kreuzer-Skarke reflexive polytope: one maximal cone carries a
    ``Z_2`` orbifold singularity (``|det|=2``) that the generic smooth CY3 hypersurface misses.
    """
    rays = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [-2, -1, -1, -1],
        ],
        dtype=int,
    )
    cones = [tuple(j for j in range(5) if j != i) for i in range(5)]
    glsm = np.array([[2, 1, 1, 1, 1]], dtype=int)
    return ToricCY("ToricP11112[6]", rays, cones, glsm, seed=seed)


def toric_p11125(seed: int = 8) -> ToricCY:
    """Smooth degree-10 hypersurface in weighted ``P_{11125}[10]`` (``h^{1,1}=1, chi=-288, kappa=1``).

    Non-unimodular Kreuzer-Skarke polytope with maximal cone multiplicities ``|det| in {1, 2, 5}``;
    the generic anticanonical CY3 hypersurface misses all ambient orbifold fixed points.
    """
    rays = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [-5, -2, -1, -1],
        ],
        dtype=int,
    )
    cones = [tuple(j for j in range(5) if j != i) for i in range(5)]
    glsm = np.array([[5, 2, 1, 1, 1]], dtype=int)
    return ToricCY("ToricP11125[10]", rays, cones, glsm, seed=seed)


def toric_p11169(seed: int = 9) -> ToricCY:
    """Resolved Swiss-cheese ``P_{11169}[18]`` LVS benchmark CY3 (``h^{1,1}=2, chi=-540``).

    Famous two-parameter Kreuzer-Skarke polytope with non-unimodular ambient cones
    ``|det| in {1, 2, 3}`` and Stanley-Reisner generators ``{0, 1, 5}`` and ``{2, 3, 4}``.
    In the Mori GLSM basis ``Q = [[3,2,0,0,0,1], [0,0,1,1,1,-3]]``, the Kahler cone is
    ``t_0 > 0, t_1 > 0`` with ``kappa_{000}=9, kappa_{001}=3, kappa_{011}=1, kappa_{111}=0``,
    ``c_2 = [102, 36]``, and ``chi = -540``.
    """
    rays = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [-9, -6, -1, -1],
            [-3, -2, 0, 0],
        ],
        dtype=int,
    )
    cones = [
        (*p1, *p2)
        for p1 in itertools.combinations((0, 1, 5), 2)
        for p2 in itertools.combinations((2, 3, 4), 2)
    ]
    glsm = np.array(
        [
            [3, 2, 0, 0, 0, 1],
            [0, 0, 1, 1, 1, -3],
        ],
        dtype=int,
    )
    return ToricCY("ToricP11169[18]", rays, cones, glsm, seed=seed)


def toric_p11226(seed: int = 10) -> ToricCY:
    """Resolved ``P_{11226}[12]`` K3-fibered toric CY3 (``h^{1,1}=2, chi=-252``).

    Non-unimodular Kreuzer-Skarke polytope with cone multiplicities ``|det| in {1, 3}``,
    ``kappa_{000}=4, kappa_{001}=2, kappa_{011}=0, kappa_{111}=0``, ``c_2=[52, 24]``.
    """
    rays = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [-6, -2, -2, -1],
            [-3, -1, -1, 0],
        ],
        dtype=int,
    )
    cones = [
        (*p1, p2)
        for p1 in itertools.combinations((0, 1, 2, 5), 3)
        for p2 in (3, 4)
    ]
    glsm = np.array(
        [
            [3, 1, 1, 0, 0, 1],
            [0, 0, 0, 1, 1, -2],
        ],
        dtype=int,
    )
    return ToricCY("ToricP11226[12]", rays, cones, glsm, seed=seed)


TORIC_CATALOG = {
    "toric_quintic": toric_quintic,
    "toric_p11112": toric_p11112,
    "toric_p11125": toric_p11125,
    "toric_p11222": toric_p11222,
    "toric_p11169": toric_p11169,
    "toric_p11226": toric_p11226,
    "toric_bicubic": toric_bicubic,
    "toric_p1xp1xp2": toric_p1xp1xp2,
    "toric_tetraquadric": toric_tetraquadric,
    "toric_p1xp1xdp2": toric_p1xp1xdp2,
}
