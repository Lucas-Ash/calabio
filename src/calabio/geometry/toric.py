"""Native smooth toric Calabi-Yau threefold hypersurface engine & optional CYTools adapter.

Supports any smooth 4D reflexive polytope ``Delta^circ`` with a unimodular Fine Regular
Star Triangulation (FRST):
  * Exact dual-polytope anticanonical monomial enumeration (``m in Delta cap M``).
  * Exact toric triple intersection numbers ``kappa_{abc}``, ``c_2(TX) . J_a``, and ``chi(X)``.
  * Smooth maximal-cone affine charts (avoiding the Stanley-Reisner locus).
  * Exact globally patch-independent toric Poincare residue ``Omega_{123}`` with sign.
  * Exact closed-form Guillemin / GLSM Kahler metric ``G_{i jbar}(z; t)`` for any ``t`` in
    the Kahler cone via batched Newton solve of the D-term moment-map equations.
  * Exact maximal-cone Crofton mixture point sampler with unbiased ``|Omega|^2`` weights.
  * Clean ``ToricCY.from_cytools(...)`` adapter for Kreuzer-Skarke polytopes via CYTools.
"""
from __future__ import annotations

import itertools
from math import factorial
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linprog

from .cicy import _perm_sign, pullback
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
    glsm: np.ndarray, cones: Sequence[tuple[int, int, int, int]]
) -> np.ndarray:
    """Solve for the exact symmetric 4-tensor ``I_{abcd} = int_{P_Sigma} J_a J_b J_c J_d``.

    Uses the square-free toric intersection relations: for every 4 distinct rays
    ``{i1, i2, i3, i4}``, ``int D_{i1} D_{i2} D_{i3} D_{i4} = 1`` iff it is a maximal
    smooth cone in ``cones``, and ``0`` otherwise.
    """
    h11, r = glsm.shape
    Q = glsm.astype(float)
    cone_set = {tuple(sorted(c)) for c in cones}

    # Index independent symmetric 4-tuples a <= b <= c <= d
    sym_keys = list(itertools.combinations_with_replacement(range(h11), 4))
    key_to_col = {k: idx for idx, k in enumerate(sym_keys)}
    n_unk = len(sym_keys)

    rows = []
    rhs = []
    for quad in itertools.combinations(range(r), 4):
        i1, i2, i3, i4 = quad
        row = np.zeros(n_unk, dtype=float)
        for a in range(h11):
            qa = Q[a, i1]
            if qa == 0:
                continue
            for b in range(h11):
                qab = qa * Q[b, i2]
                if qab == 0:
                    continue
                for c in range(h11):
                    qabc = qab * Q[c, i3]
                    if qabc == 0:
                        continue
                    for d in range(h11):
                        val = qabc * Q[d, i4]
                        if val != 0:
                            col = key_to_col[tuple(sorted((a, b, c, d)))]
                            row[col] += val
        rows.append(row)
        rhs.append(1.0 if quad in cone_set else 0.0)

    A = np.array(rows, dtype=float)
    b = np.array(rhs, dtype=float)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    err = float(np.max(np.abs(A @ sol - b)))
    assert err < 1e-8, f"Toric quartic intersection solve residual too large: {err:.2e}"

    I4 = np.zeros((h11, h11, h11, h11), dtype=float)
    for key, val in zip(sym_keys, sol):
        for perm in set(itertools.permutations(key)):
            I4[perm] = val
    return I4


class ToricCY:
    """Smooth Calabi-Yau threefold hypersurface ``X = {p(z) = 0}`` in a smooth 4D toric ambient."""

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
        assert self.h11 == self.r - 4, "Expected favorable smooth 4D fan with h11 = r - 4."

        # Verify unimodularity of all maximal cones and precompute gauge-fixing inverses
        self.cone_dets: list[int] = []
        self.cone_comps: list[tuple[int, ...]] = []
        self.cone_QS_inv: list[np.ndarray] = []
        self.cone_P: list[np.ndarray] = []  # (r, h11) exponent matrix for gauge-fixing to Z_S = 1
        for cone in self.cones:
            det_v = int(round(float(np.linalg.det(self.rays[list(cone)]))))
            assert abs(det_v) == 1, f"Non-unimodular cone {cone} (det={det_v}); need smooth FRST."
            self.cone_dets.append(det_v)
            comp = tuple(i for i in range(self.r) if i not in cone)
            self.cone_comps.append(comp)
            QS = self.glsm[:, list(comp)].astype(float)
            assert abs(abs(np.linalg.det(QS)) - 1.0) < 1e-8, f"Complement {comp} not unimodular under GLSM."
            QS_inv = np.round(np.linalg.inv(QS)).astype(int)
            self.cone_QS_inv.append(QS_inv)
            # For Z'_i = Z_i * prod_{s in S} Z_s^{-P[i, s_idx]}, P = Q^T @ (Q_S^T)^{-1}
            self.cone_P.append((self.glsm.T @ QS_inv.T).astype(int))

        # Anticanonical multidegree & monomials from dual polytope
        self.anticanonical = self.glsm.sum(axis=1)  # (h11,)
        self.dual_points = _enumerate_dual_lattice_points(self.rays)
        self.E_mono = (self.dual_points @ self.rays.T + 1).astype(int)  # (M, r)
        assert np.all(self.E_mono >= 0)
        assert np.all(self.E_mono @ self.glsm.T == self.anticanonical[None, :])
        self.E = [self.E_mono]  # compatibility with CICY

        if coeffs is None:
            rng = np.random.default_rng(seed)
            M = len(self.E_mono)
            c0 = (rng.normal(size=M) + 1j * rng.normal(size=M)) / np.sqrt(2.0)
        else:
            c0 = np.asarray(coeffs, dtype=complex)
            assert len(c0) == len(self.E_mono)
        self.c = [c0]

        # Precompute exact intersection numbers on P_Sigma and X
        self._I4 = _compute_ambient_quartic_intersections(self.glsm, self.cones)
        d_anti = self.anticanonical.astype(float)
        self._kappa_tensor = np.einsum("e,abce->abc", d_anti, self._I4)

        # Precompute affine total degrees of p(z) in each maximal cone chart
        self.cone_degrees: list[int] = [
            int(np.max(self.E_mono[:, list(cone)].sum(axis=1))) for cone in self.cones
        ]

    @classmethod
    def from_cytools(
        cls,
        cytools_cy: Any,
        name: str | None = None,
        coeffs: np.ndarray | None = None,
        seed: int = 0,
    ) -> "ToricCY":
        """Construct a :class:`ToricCY` directly from a ``CYTools`` ``CalabiYau`` object."""
        tri = cytools_cy.triangulation()
        poly = cytools_cy.polytope()
        pts = np.asarray(poly.points(), dtype=int)
        # Drop the origin (index 0 in CYTools) and keep triangulation rays
        ray_indices = [int(i) for i in tri.points(as_indices=True) if int(i) != 0]
        idx_map = {orig: new for new, orig in enumerate(ray_indices)}
        rays = pts[ray_indices]
        cones = [
            tuple(idx_map[int(i)] for i in s if int(i) != 0)
            for s in tri.simplices()
        ]
        glsm = np.asarray(cytools_cy.glsm_charge_matrix(), dtype=int)
        # Drop origin column if included in glsm
        if glsm.shape[1] == len(rays) + 1:
            glsm = glsm[:, 1:]
        return cls(
            name=name or f"CYTools(h11={glsm.shape[0]})",
            rays=rays,
            cones=cones,
            glsm=glsm,
            coeffs=coeffs,
            seed=seed,
        )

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

        dpb2 = np.abs(dpb) ** 2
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
    mon = co[:, :deg] / co[:, deg : deg + 1]
    C = np.zeros((n_lines, deg, deg), dtype=complex)
    C[:, 1:, : deg - 1] = np.eye(deg - 1)
    C[:, :, deg - 1] = -mon
    roots = np.linalg.eigvals(C)  # (n_lines, deg)

    pts = []
    for r_idx in range(deg):
        s = roots[:, r_idx : r_idx + 1]
        vs = v0 + s * v1
        u = vs[:, 1:] / vs[:, 0:1]
        Z = np.ones((n_lines, tcy.r), dtype=complex)
        Z[:, cone] = u
        pts.append(Z)
    return np.concatenate(pts, axis=0)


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
        rho_c = det_cp4 / deg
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


TORIC_CATALOG = {
    "toric_quintic": toric_quintic,
    "toric_p11222": toric_p11222,
    "toric_bicubic": toric_bicubic,
    "toric_p1xp1xp2": toric_p1xp1xp2,
    "toric_tetraquadric": toric_tetraquadric,
    "toric_p1xp1xdp2": toric_p1xp1xdp2,
}
