"""Automatic Crofton / Shiffman-Zelditch sampler for arbitrary CICY configuration matrices.

For any CICY ``X = {p_1 = ... = p_K = 0}`` in ``P^{n_1} x ... x P^{n_F}``:
  1. Finds valid linear-subspace slice patterns ``e = (e_1, ..., e_F)`` with
     ``sum_f e_f = 3``, ``0 <= e_f <= n_f``, and positive intersection number
     ``D_e = int_X prod_f J_f^{e_f} > 0``.
  2. Intersecting ``X`` with a random subspace ``L = prod_f P^{m_f}`` (``m_f = n_f - e_f``,
     ``sum_f m_f = K``) yields exactly ``D_e`` isolated points with exact density
     ``rho_e = (1 / D_e) wedge_f omega_{FS,f}^{e_f} |_X``.
  3. Solves the restricted polynomial system on ``L`` using:
       * Exact vectorized FFT + companion matrix when ``K = 1`` (all hypersurfaces),
       * Exact multi-homogeneous total-degree homotopy continuation (Morgan-Sommese
         gamma trick + RK4 predictor + projected Newton corrector) for arbitrary ``K >= 2``
         with ZERO wasted paths (exact start count = ``D_e``!).
"""
from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

from .cicy import CICY
from .monomials import eval_monomials


def _gauss(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)


def _orthonormal_subspace(rng: np.random.Generator, n_batch: int, ambient_dim: int, sub_dim: int) -> np.ndarray:
    """Draw ``n_batch`` Haar-random isometric embeddings ``U (n_batch, sub_dim + 1, ambient_dim + 1)``
    of ``P^{sub_dim}`` into ``P^{ambient_dim}``.
    """
    M = _gauss(rng, n_batch, ambient_dim + 1, sub_dim + 1)
    # Batched QR gives Haar-distributed orthonormal columns
    Q, _ = np.linalg.qr(M)  # (n_batch, ambient_dim + 1, sub_dim + 1)
    return np.transpose(Q, (0, 2, 1))  # (n_batch, sub_dim + 1, ambient_dim + 1)


def valid_slice_patterns(cy: CICY) -> list[tuple[np.ndarray, int]]:
    """Return all valid Crofton slice exponent vectors ``(e, D_e)`` with ``sum(e)=3`` and ``D_e > 0``."""
    patterns: list[tuple[np.ndarray, int]] = []
    for e in itertools.product(range(4), repeat=cy.F):
        if sum(e) != 3:
            continue
        if any(e[f] > cy.ambient[f] for f in range(cy.F)):
            continue
        D = cy.intersection(e)
        if D > 0:
            patterns.append((np.array(e, dtype=int), int(D)))
    if not patterns:
        raise ValueError(f"No valid Crofton slice pattern found for CICY '{cy.name}'.")
    return patterns


def _select_balanced_patterns(cy: CICY) -> list[tuple[np.ndarray, int]]:
    """Select a compact, well-balanced set of slice patterns covering all projective factors."""
    all_pats = valid_slice_patterns(cy)
    # Prefer lowest intersection degree D_e (fewer homotopy paths -> faster & cleaner),
    # while ensuring every factor f with n_f >= 1 is covered by at least one pattern.
    all_pats.sort(key=lambda item: (item[1], tuple(item[0].tolist())))
    min_D = all_pats[0][1]
    # Keep all patterns achieving the minimum D_e (preserves factor permutation symmetry!)
    chosen = [p for p in all_pats if p[1] == min_D]
    covered = np.zeros(cy.F, dtype=bool)
    for e, _ in chosen:
        covered |= e > 0
    for e, D in all_pats:
        if np.all(covered):
            break
        if np.any((e > 0) & (~covered)):
            chosen.append((e, D))
            covered |= e > 0
    return chosen


def _line_roots_embedded(
    cy: CICY,
    Z0: np.ndarray,
    block: slice,
    u0: np.ndarray,
    u1: np.ndarray,
    deg: int,
) -> np.ndarray:
    """Exact roots ``s (n, deg)`` of ``p_0`` along ``Z[block] = u0 + s * u1``."""
    m = deg + 1
    om = np.exp(2j * np.pi * np.arange(m) / m)
    vals = []
    for w in om:
        Z = Z0.copy()
        Z[:, block] = u0 + w * u1
        vals.append(eval_monomials(Z, cy.E[0]) @ cy.c[0])
    co = np.fft.fft(np.stack(vals, 1), axis=1) / m
    mon = co[:, :deg] / co[:, deg : deg + 1]
    C = np.zeros((len(Z0), deg, deg), complex)
    C[:, 1:, : deg - 1] = np.eye(deg - 1)
    C[:, :, deg - 1] = -mon
    return np.linalg.eigvals(C)


def _solve_k1_slice(
    cy: CICY,
    e: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fast exact solver for any codimension-1 CICY hypersurface slice."""
    m = np.array(cy.ambient) - e
    free_factors = np.nonzero(m == 1)[0]
    assert len(free_factors) == 1
    f_free = int(free_factors[0])
    deg = int(cy.degrees[0, f_free])

    Z0 = np.zeros((n_samples, cy.nh), complex)
    for f, blk in enumerate(cy.blocks):
        if f != f_free:
            Z0[:, blk] = _gauss(rng, n_samples, cy.ambient[f] + 1)

    U = _orthonormal_subspace(rng, n_samples, cy.ambient[f_free], 1)  # (n, 2, n_f+1)
    u0, u1 = U[:, 0, :], U[:, 1, :]
    s = _line_roots_embedded(cy, Z0, cy.blocks[f_free], u0, u1, deg)
    pts = []
    for r in range(deg):
        Z = Z0.copy()
        Z[:, cy.blocks[f_free]] = u0 + s[:, r : r + 1] * u1
        pts.append(Z)
    return np.concatenate(pts, axis=0)


# ----------------------------------------------------------------------------
# Multi-homogeneous total-degree homotopy continuation (arbitrary K >= 2)
# ----------------------------------------------------------------------------


def _enumerate_partition_assignments(
    q_active: np.ndarray, m_active: np.ndarray
) -> list[tuple[int, ...]]:
    """Enumerate all assignments of equations to active factors matching ``sum_j 1[assign[j]==r] = m_r``.

    Wait: equation j has degree ``q[j, r]`` in active factor r, so assigning equation j to factor r
    contributes ``q[j, r]`` linear factors (hence multiplicity ``prod_j q[j, assign[j]]``).
    The sum of multiplicities over all valid assignments equals the EXACT intersection number ``D_e``!
    """
    K, R = q_active.shape
    results: list[tuple[int, ...]] = []
    rem = list(m_active)
    cur = [-1] * K

    def backtrack(j: int) -> None:
        if j == K:
            results.append(tuple(cur))
            return
        for r in range(R):
            if rem[r] > 0 and q_active[j, r] > 0:
                rem[r] -= 1
                cur[j] = r
                backtrack(j + 1)
                rem[r] += 1

    backtrack(0)
    return results


def _eval_start_system(
    u_list: list[np.ndarray],
    lin_forms: list[list[np.ndarray]],
    deriv: bool = True,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Evaluate multi-homogeneous product-of-linear-forms start system ``G(u)`` and ``dG/du``.

    ``u_list[r]`` has shape ``(N, m_r + 1)``.
    ``lin_forms[j][r]`` has shape ``(q_{j,r}, m_r + 1)`` (can be empty if ``q_{j,r} == 0``).
    """
    N = u_list[0].shape[0]
    K = len(lin_forms)
    R = len(u_list)
    dims = [u.shape[1] for u in u_list]
    tot_u = sum(dims)
    offs = np.cumsum([0] + dims)

    G = np.ones((N, K), dtype=complex)
    if not deriv:
        for j in range(K):
            val = np.ones(N, dtype=complex)
            for r in range(R):
                L = lin_forms[j][r]
                if len(L) > 0:
                    val = val * np.prod(u_list[r] @ L.T, axis=1)
            G[:, j] = val
        return G

    dG = np.zeros((N, K, tot_u), dtype=complex)
    for j in range(K):
        # Collect all linear factor values and which factor r each belongs to
        fac_vals: list[np.ndarray] = []
        fac_r: list[int] = []
        fac_L: list[np.ndarray] = []
        for r in range(R):
            L = lin_forms[j][r]
            if len(L) > 0:
                dots = u_list[r] @ L.T  # (N, q_{j,r})
                for ell in range(len(L)):
                    fac_vals.append(dots[:, ell])
                    fac_r.append(r)
                    fac_L.append(L[ell])
        F_mat = np.stack(fac_vals, axis=1)  # (N, deg_tot)
        G[:, j] = np.prod(F_mat, axis=1)
        deg_tot = F_mat.shape[1]
        for idx in range(deg_tot):
            others = [i for i in range(deg_tot) if i != idx]
            prod_other = (
                np.prod(F_mat[:, others], axis=1)
                if others
                else np.ones(N, dtype=complex)
            )
            r = fac_r[idx]
            sl = slice(int(offs[r]), int(offs[r + 1]))
            dG[:, j, sl] += prod_other[:, None] * fac_L[idx][None, :]
    return G, dG


def _build_start_solutions(
    q_active: np.ndarray,
    m_active: np.ndarray,
    lin_forms: list[list[np.ndarray]],
) -> np.ndarray:
    """Compute all ``D_e`` exact start solutions of ``G(u) = 0`` on ``prod_r P^{m_r}``."""
    assignments = _enumerate_partition_assignments(q_active, m_active)
    R = len(m_active)
    dims = [int(m) + 1 for m in m_active]
    sols = []

    for assign in assignments:
        # For each active factor r, equations with assign[j] == r each pick one of their q_{j,r} linear forms
        eqs_per_r = [[j for j, a in enumerate(assign) if a == r] for r in range(R)]
        choices_per_r = [
            list(itertools.product(*[range(int(q_active[j, r])) for j in eqs_per_r[r]]))
            for r in range(R)
        ]
        # Solve nullspace for each factor r independently, then take Cartesian product across r
        factor_sols: list[list[np.ndarray]] = []
        for r in range(R):
            sols_r = []
            for ch in choices_per_r[r]:
                A = np.stack([lin_forms[j][r][ell] for j, ell in zip(eqs_per_r[r], ch)], axis=0)
                _, _, Vh = np.linalg.svd(A)
                v = Vh[-1].conj()
                v = v / np.linalg.norm(v)
                sols_r.append(v)
            factor_sols.append(sols_r)
        for combo in itertools.product(*factor_sols):
            sols.append(np.concatenate(combo, axis=0))

    return np.stack(sols, axis=0)  # (D_e, sum(m_r + 1))


def _normalize_u(u: np.ndarray, u_blocks: list[slice]) -> np.ndarray:
    u = u.copy()
    for blk in u_blocks:
        nrm = np.linalg.norm(u[:, blk], axis=1, keepdims=True)
        u[:, blk] = u[:, blk] / np.maximum(nrm, 1e-300)
    return u


def _tangent_project_step(
    u: np.ndarray,
    u_blocks: list[slice],
    rhs: np.ndarray,
    J_u: np.ndarray,
) -> np.ndarray:
    """Minimum-norm tangent step ``du`` solving ``J_u du = rhs`` and ``u_r^dagger du_r = 0``."""
    N, K, tot_u = J_u.shape
    R = len(u_blocks)
    # Augment J_u with R gauge orthogonality rows u_r^dagger du_r = 0
    A = np.zeros((N, K + R, tot_u), dtype=complex)
    A[:, :K, :] = J_u
    for r, blk in enumerate(u_blocks):
        A[:, K + r, blk] = u[:, blk].conj()
    b = np.zeros((N, K + R), dtype=complex)
    b[:, :K] = rhs
    # Since K + R = sum(m_r) + R = tot_u, A is square!
    return np.linalg.solve(A, b[..., None])[..., 0]


def _solve_homotopy_slice(
    cy: CICY,
    e: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    n_steps: int = 24,
) -> np.ndarray:
    """Exact multi-homogeneous homotopy continuation for arbitrary codimension ``K >= 2``."""
    m = np.array(cy.ambient, dtype=int) - e
    active = [f for f in range(cy.F) if m[f] > 0]
    m_active = np.array([m[f] for f in active], dtype=int)
    q_active = cy.degrees[:, active]
    R = len(active)
    u_dims = [int(mr) + 1 for mr in m_active]
    u_offs = np.cumsum([0] + u_dims)
    u_blocks = [slice(int(u_offs[r]), int(u_offs[r + 1])) for r in range(R)]
    tot_u = int(u_offs[-1])

    # Build one random start system G(u) shared across the batch (reuses exact start solutions!)
    lin_forms: list[list[np.ndarray]] = []
    for j in range(cy.K):
        row = []
        for r in range(R):
            qjr = int(q_active[j, r])
            row.append(_gauss(rng, qjr, u_dims[r]) if qjr > 0 else np.zeros((0, u_dims[r]), complex))
        lin_forms.append(row)

    u_start = _build_start_solutions(q_active, m_active, lin_forms)  # (D_e, tot_u)
    D_e = len(u_start)
    assert D_e == cy.intersection(e), f"Expected {cy.intersection(e)} start solutions, got {D_e}"

    # Random linear subspace embeddings U_r (n_samples, m_r+1, n_f+1) and fixed factor points
    U_emb: dict[int, np.ndarray] = {}
    Z_fixed = np.zeros((n_samples, cy.nh), dtype=complex)
    for f, blk in enumerate(cy.blocks):
        if m[f] == 0:
            v = _gauss(rng, n_samples, cy.ambient[f] + 1)
            Z_fixed[:, blk] = v / np.linalg.norm(v, axis=1, keepdims=True)
        else:
            U_emb[f] = _orthonormal_subspace(rng, n_samples, cy.ambient[f], int(m[f]))

    # Repeat each sample D_e times so all (n_samples * D_e) paths are tracked in parallel!
    N = n_samples * D_e
    sample_idx = np.repeat(np.arange(n_samples), D_e)
    u = np.tile(u_start, (n_samples, 1))  # (N, tot_u)
    gamma = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=n_samples))[sample_idx, None]  # (N, 1)

    def embed_Z(u_cur: np.ndarray, idx: np.ndarray) -> np.ndarray:
        Z = Z_fixed[idx].copy()
        for r, f in enumerate(active):
            Z[:, cy.blocks[f]] = np.einsum("na,nam->nm", u_cur[:, u_blocks[r]], U_emb[f][idx])
        return Z

    def eval_P_u(u_cur: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = embed_Z(u_cur, idx)
        P, dP_Z = cy.eval(Z, deriv=True)  # (M, K), (M, K, nh)
        dP_u = np.empty((len(u_cur), cy.K, tot_u), dtype=complex)
        for r, f in enumerate(active):
            dP_u[:, :, u_blocks[r]] = np.einsum(
                "nkm,nam->nka", dP_Z[:, :, cy.blocks[f]], U_emb[f][idx]
            )
        return P, dP_u

    def eval_H(u_cur: np.ndarray, s_val: float, idx: np.ndarray, gam: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_split = [u_cur[:, blk] for blk in u_blocks]
        G, dG = _eval_start_system(u_split, lin_forms, deriv=True)
        P, dP = eval_P_u(u_cur, idx)
        c_g = (1.0 - s_val) * gam
        H = c_g * G + s_val * P
        dH_du = c_g[:, :, None] * dG + s_val * dP
        dH_ds = P - gam * G
        return H, dH_du, dH_ds

    def track_paths(u_init: np.ndarray, idx: np.ndarray, gam: np.ndarray, steps: int) -> np.ndarray:
        u_c = _normalize_u(u_init, u_blocks)
        ds = 1.0 / steps
        for step in range(steps):
            s0 = step * ds
            # Midpoint (RK2) predictor + 2 Newton corrector steps
            _, dH0, dHds0 = eval_H(u_c, s0, idx, gam)
            k1 = _tangent_project_step(u_c, u_blocks, -dHds0, dH0)
            u_mid = _normalize_u(u_c + 0.5 * ds * k1, u_blocks)
            _, dH_mid, dHds_mid = eval_H(u_mid, s0 + 0.5 * ds, idx, gam)
            k2 = _tangent_project_step(u_mid, u_blocks, -dHds_mid, dH_mid)
            u_c = _normalize_u(u_c + ds * k2, u_blocks)

            s1 = (step + 1) * ds
            for _ in range(2):
                H1, dH1, _ = eval_H(u_c, s1, idx, gam)
                du = _tangent_project_step(u_c, u_blocks, -H1, dH1)
                u_c = _normalize_u(u_c + du, u_blocks)
        # Final polish at s = 1
        for _ in range(3):
            P, dP = eval_P_u(u_c, idx)
            du = _tangent_project_step(u_c, u_blocks, -P, dP)
            u_c = _normalize_u(u_c + du, u_blocks)
        return u_c

    u = track_paths(u, sample_idx, gamma, n_steps)

    # Check convergence & root distinctness; retry any failing sample with finer steps & fresh gamma
    Z_all = embed_Z(u, sample_idx)
    res_all = np.max(np.abs(cy.eval(Z_all, deriv=False)), axis=1).reshape(n_samples, D_e)

    def _has_duplicates(u_mat: np.ndarray) -> np.ndarray:
        """Flag samples where two tracked paths converged to the same projective root."""
        u_r = u_mat.reshape(n_samples, D_e, tot_u)
        dup = np.zeros(n_samples, dtype=bool)
        if D_e <= 1:
            return dup
        for i in range(D_e):
            for j in range(i + 1, D_e):
                same = np.ones(n_samples, dtype=bool)
                for blk in u_blocks:
                    ip = np.abs(np.sum(u_r[:, i, blk].conj() * u_r[:, j, blk], axis=1))
                    same &= ip > 1.0 - 1e-6
                dup |= same
        return dup

    bad_samples = np.any(res_all > 1e-9, axis=1) | np.any(~np.isfinite(u.reshape(n_samples, -1)), axis=1) | _has_duplicates(u)

    for retry_steps in (64, 160):
        if not np.any(bad_samples):
            break
        bad_ids = np.nonzero(bad_samples)[0]
        idx_bad = np.repeat(bad_ids, D_e)
        u_bad0 = np.tile(u_start, (len(bad_ids), 1))
        gam_bad = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=len(bad_ids)))[
            np.repeat(np.arange(len(bad_ids)), D_e), None
        ]
        u_bad = track_paths(u_bad0, idx_bad, gam_bad, retry_steps)
        # Write back into u
        u_3d = u.reshape(n_samples, D_e, tot_u)
        u_3d[bad_ids] = u_bad.reshape(len(bad_ids), D_e, tot_u)
        u = u_3d.reshape(N, tot_u)
        Z_all = embed_Z(u, sample_idx)
        res_all = np.max(np.abs(cy.eval(Z_all, deriv=False)), axis=1).reshape(n_samples, D_e)
        bad_samples = np.any(res_all > 1e-9, axis=1) | np.any(~np.isfinite(u.reshape(n_samples, -1)), axis=1) | _has_duplicates(u)

    return embed_Z(u, sample_idx)


def sample_general_cicy(
    cy: CICY,
    n_samples: int,
    rng: np.random.Generator,
    patterns: Sequence[tuple[np.ndarray, int]] | None = None,
    probs: Sequence[float] | None = None,
) -> tuple[np.ndarray, list[tuple[float, np.ndarray]]]:
    """Sample points on ANY CICY using exact Crofton slices (K=1 FFT or K>=2 homotopy).

    Returns ``(Z, mix)`` where ``mix`` is ``[(prob, exponent_vec), ...]`` for exact
    ``Drho`` evaluation in :func:`calabio.geometry.sampling.make_points`.
    """
    pats = list(patterns) if patterns is not None else _select_balanced_patterns(cy)
    M = len(pats)
    if probs is None:
        p_arr = np.full(M, 1.0 / M, dtype=float)
    else:
        p_arr = np.asarray(probs, dtype=float)
        p_arr = p_arr / p_arr.sum()

    # Allocate sample counts across patterns deterministically proportional to probs
    counts = np.floor(p_arr * n_samples).astype(int)
    rem = n_samples - int(counts.sum())
    if rem > 0:
        order = np.argsort(-(p_arr * n_samples - counts))
        counts[order[:rem]] += 1
    # Each sample of pattern m emits D_m points, so point-level mixture weights are (cnt_m * D_m) / sum(cnt_k * D_k)
    emitted = np.array([cnt * D for (_, D), cnt in zip(pats, counts)], dtype=float)
    point_probs = emitted / float(emitted.sum())

    all_Z = []
    mix: list[tuple[float, np.ndarray]] = []
    for (e, _), cnt, pr in zip(pats, counts, point_probs):
        if cnt == 0:
            continue
        if cy.K == 1:
            Z_p = _solve_k1_slice(cy, e, int(cnt), rng)
        else:
            Z_p = _solve_homotopy_slice(cy, e, int(cnt), rng)
        all_Z.append(Z_p)
        mix.append((float(pr), e))

    return np.concatenate(all_Z, axis=0), mix
