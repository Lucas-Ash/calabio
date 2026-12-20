"""Field-space Kahler metrics, abelian & non-abelian Yukawas, and structured error budgets."""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from calabio.operators.background import Geometry
from calabio.operators.hym import H0


def field_metric(
    geo: Geometry,
    nu: np.ndarray,
    d: Sequence[int],
    psi: np.ndarray,
    sel: slice | np.ndarray = slice(None),
) -> np.ndarray:
    """Line-bundle matter-field Kahler metric ``G_IJ = int H <nu_I, nu_J>_g dvol`` (linear in ``I``, antilinear in ``J``)."""
    Y = np.transpose(geo.R[sel], (0, 2, 1)) @ nu[sel]
    wt = geo.v[sel] * H0(geo.cy, geo.Z[sel], d) * np.exp(-psi[sel])
    return np.einsum("n,nkI,nkJ->IJ", wt, Y, np.conj(Y)) / geo.v[sel].sum()


def nonabelian_field_metric(
    geo: Geometry,
    nu: np.ndarray,
    H: np.ndarray,
    sel: slice | np.ndarray = slice(None),
) -> np.ndarray:
    """Non-abelian rank-``r`` matter-field Kahler metric ``G_IJ = int g^{a bbar} nu_{I, bbar}^T H nu_{J, abar}^* dvol``.

    Parameters
    ----------
    geo : Geometry
        Calabi-Yau background geometry.
    nu : np.ndarray, shape ``(n, 3, r, h)``
        ``V``-valued ``(0, 1)``-form zero modes in a local holomorphic frame.
    H : np.ndarray, shape ``(n, r, r)``
        Hermitian fiber metric in the identical holomorphic frame (transforming as ``H' = M^T H M^*``).
    sel : slice or index array, optional
        Subset of points (e.g., for jackknife / block error bars).

    Returns
    -------
    G : np.ndarray, shape ``(h, h)``
        Strictly Hermitian positive-definite matter-field Kahler metric (linear in ``I``, antilinear in ``J``).
    """
    ginv_T = np.transpose(geo.ginv[sel], (0, 2, 1))  # g^{a bbar}
    nu_s = nu[sel]  # (m, 3, r, h)
    H_s = H[sel]  # (m, r, r)
    v_s = geo.v[sel]
    v_norm = v_s / float(v_s.sum())
    # G_{IJ} = sum_n v_n g^{a bbar} nu[n, b, i, I] H[n, i, j] conj(nu[n, a, j, J])
    G = np.einsum("n,nab,nbiI,nij,najJ->IJ", v_norm, ginv_T, nu_s, H_s, np.conj(nu_s))
    return 0.5 * (G + G.conj().T)


def holomorphic_yukawa(
    geo: Geometry,
    nus: Sequence[np.ndarray],
    sel: slice | np.ndarray = slice(None),
) -> np.ndarray:
    """Line-bundle holomorphic Yukawa tensor ``lambda_IJK = int Omega ^ nu1_I ^ nu2_J ^ nu3_K``.

    Evaluated as ``-i int Omega_123 det[nu1, nu2, nu3] / det(g) dvol``.
    """
    n1, n2, n3 = (n[sel] for n in nus)
    cr = np.cross(n2[:, :, :, None], n3[:, :, None, :], axis=1)  # (n, 3, J, K)
    det = np.einsum("naI,naJK->nIJK", n1, cr)
    pref = -1j * geo.v[sel] * geo.Omega[sel] / geo.detg[sel] / geo.v[sel].sum()
    return np.einsum("n,nIJK->IJK", pref, det)


def _build_contraction_tensor(
    contraction: str | np.ndarray,
    ranks: tuple[int, int, int],
) -> np.ndarray:
    """Resolve a gauge-invariant trilinear contraction tensor ``T_{abc}`` of shape ``(r1, r2, r3)``."""
    if isinstance(contraction, np.ndarray):
        if contraction.shape != ranks:
            raise ValueError(f"Custom contraction shape {contraction.shape} != bundle ranks {ranks}.")
        return contraction.astype(np.complex128)
    if contraction == "eps3":
        if ranks != (3, 3, 3):
            raise ValueError(f"'eps3' SU(3) contraction requires ranks (3, 3, 3), got {ranks}.")
        eps = np.zeros((3, 3, 3), dtype=np.complex128)
        eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
        eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
        return eps
    if contraction == "trace":
        r = ranks[0]
        if ranks[1] != r or ranks[2] != 1:
            raise ValueError(f"'trace' contraction requires ranks (r, r, 1), got {ranks}.")
        T = np.zeros(ranks, dtype=np.complex128)
        for i in range(r):
            T[i, i, 0] = 1.0
        return T
    raise ValueError(f"Unknown contraction {contraction!r}; use 'eps3', 'trace', or an (r1, r2, r3) ndarray.")


def nonabelian_holomorphic_yukawa(
    geo: Geometry,
    nus: Sequence[np.ndarray],
    *,
    contraction: str | np.ndarray = "eps3",
    sel: slice | np.ndarray = slice(None),
    fiber_volume: np.ndarray | None = None,
) -> np.ndarray:
    """General non-abelian holomorphic Yukawa tensor ``lambda_IJK = int_X Omega ^ T(nu1_I ^ nu2_J ^ nu3_K)``.

    Evaluates:
        ``lambda_IJK = -i int_X (Omega_123 / det g) * T_{abc} * eps^{mu nu rho} nu1^a_{I,mu} nu2^b_{J,nu} nu3^c_{K,rho} dvol``.

    Parameters
    ----------
    geo : Geometry
        Calabi-Yau background geometry (must carry holomorphic ``geo.Omega``).
    nus : sequence of 3 arrays
        Each ``nu_p`` has shape ``(n, 3, r_p, h_p)`` (rank-``r_p`` bundle ``(0, 1)``-forms).
        Note: for a line bundle (``r_p = 1``), an array of shape ``(n, 3, h_p)`` is also accepted.
    contraction : ``"eps3"`` | ``"trace"`` | ndarray ``(r1, r2, r3)``
        Gauge-invariant fiber contraction tensor ``T_{abc}`` (e.g. ``eps_{abc}`` for ``SU(3)`` ``27^3``).
    sel : slice or index array, optional
        Point subset for jackknife/block error estimation.
    fiber_volume : ``(n,)`` array, optional
        Pointwise value of the holomorphic volume form of the bundle in the frame of ``nus``. For
        monads pass ``monad_representatives(...)["fiber_volume"]``: their frames are pointwise kernel
        frames, and ``eps_{abc}`` is a global holomorphic form only after this factor. Omit it for
        frames that are already global (line bundles, trivialized ``det V``).
    """
    if len(nus) != 3:
        raise ValueError("Expected exactly 3 (0,1)-form arrays for trilinear Yukawa.")
    norm_nus = [np.asarray(nu[sel], dtype=np.complex128) for nu in nus]
    norm_nus = [nu[:, :, None, :] if nu.ndim == 3 else nu for nu in norm_nus]
    n1, n2, n3 = norm_nus
    ranks = (int(n1.shape[2]), int(n2.shape[2]), int(n3.shape[2]))
    T_abc = _build_contraction_tensor(contraction, ranks)

    # Wedge product in 3D antiholomorphic form indices: eps^{mu nu rho}
    eps_form = np.zeros((3, 3, 3), dtype=np.complex128)
    eps_form[0, 1, 2] = eps_form[1, 2, 0] = eps_form[2, 0, 1] = 1.0
    eps_form[0, 2, 1] = eps_form[2, 1, 0] = eps_form[1, 0, 2] = -1.0

    # Pre-contract form indices & bundle indices efficiently per point:
    # Step 1: W1[n, nu, rho, b, c, I] = sum_{mu, a} eps_form[mu, nu, rho] T_abc[a, b, c] n1[n, mu, a, I]
    # Better: contract T_abc with n1 first -> (n, mu, b, c, I), then form wedge!
    # Wait: even cleaner & fast: loop over the 6 nonzero (mu, nu, rho) permutations of eps_form!
    h1, h2, h3 = int(n1.shape[3]), int(n2.shape[3]), int(n3.shape[3])
    v_s = geo.v[sel]
    pref = -1j * v_s * geo.Omega[sel] / geo.detg[sel] / float(v_s.sum())  # (m,)
    if fiber_volume is not None:
        pref = pref * np.asarray(fiber_volume)[sel]

    lam = np.zeros((h1, h2, h3), dtype=np.complex128)
    perms = [
        (0, 1, 2, 1.0),
        (1, 2, 0, 1.0),
        (2, 0, 1, 1.0),
        (0, 2, 1, -1.0),
        (2, 1, 0, -1.0),
        (1, 0, 2, -1.0),
    ]
    # Find nonzero (a, b, c) entries of T_abc so sparse contractions (like eps3: only 6 entries!) are blazingly fast!
    nz_abc = [(int(a), int(b), int(c), complex(T_abc[a, b, c])) for a, b, c in np.argwhere(np.abs(T_abc) > 1e-15)]
    for a, b, c, t_val in nz_abc:
        # Accumulate wedge det_abc[m, I, J, K] across the 6 form permutations
        for mu, nu_i, rho, sgn in perms:
            # weighted n1[:, mu, a, :] * (pref * t_val * sgn)
            w1 = (pref * (t_val * sgn))[:, None] * n1[:, mu, a, :]  # (m, h1)
            lam += np.einsum("nI,nJ,nK->IJK", w1, n2[:, nu_i, b, :], n3[:, rho, c, :])
    return lam


def inv_sqrt(G: np.ndarray) -> np.ndarray:
    """Hermitian inverse square root ``G^{-1/2}`` via eigendecomposition."""
    G_h = 0.5 * (G + G.conj().T)
    lam, U = np.linalg.eigh(G_h)
    if np.any(lam <= 0):
        raise ValueError(f"Non-positive eigenvalue in field metric G: min={float(lam.min()):.3e}")
    return U @ np.diag(lam**-0.5) @ U.conj().T


def physical_yukawa(lam: np.ndarray, Gs: Sequence[np.ndarray]) -> np.ndarray:
    """Canonically normalized physical Yukawa couplings ``Y_IJK``."""
    A = [inv_sqrt(G).T for G in Gs]
    Y = np.einsum("ijk,iI->Ijk", lam, A[0])
    Y = np.einsum("Ijk,jJ->IJk", Y, A[1])
    return np.einsum("IJk,kK->IJK", Y, A[2])


def yukawa_invariants(Y: np.ndarray) -> np.ndarray:
    """``U(h1) x U(h2) x U(h3)``-invariant summary: singular values of the ``(IJ), K`` flattening."""
    return np.linalg.svd(Y.reshape(-1, Y.shape[2]), compute_uv=False)


def yukawa_error_budget(
    n_points: int,
    eval_lambda_amb: Callable[[np.ndarray], np.ndarray],
    eval_lambda_harm: Callable[[np.ndarray], np.ndarray],
    eval_field_metrics: Callable[[np.ndarray], list[np.ndarray]],
    *,
    n_blocks: int = 5,
    seed: int = 0,
    metric_sigma: float | None = None,
    hym_sigma_curv: Sequence[float] | None = None,
    coclose_residuals: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute a structured Phase 6 error budget for holomorphic & physical Yukawa couplings.

    Uses ``n_blocks`` delete-one jackknife partitions of the point cloud to compute unbiased
    Monte Carlo standard errors on:
      * Holomorphic Yukawa tensor ``lambda_harm`` and cohomology invariance ``|lambda_harm - lambda_amb|``
      * Matter-field Kahler metrics ``G_k``
      * Canonically normalized physical Yukawa tensor ``Y`` and its unitary invariants ``sigma_i(Y)``

    Also packages metric flatness (``metric_sigma``), normalized HYM residuals (``hym_sigma_curv``),
    and strong-form harmonic co-closure residuals (``coclose_residuals``) into one provenance dict.
    """
    full = np.arange(n_points, dtype=int)
    lam_amb = eval_lambda_amb(full)
    lam_harm = eval_lambda_harm(full)
    Gs = eval_field_metrics(full)
    Y_full = physical_yukawa(lam_harm, Gs)
    sv_full = yukawa_invariants(Y_full)

    # Delete-one block jackknife over shuffled indices (robust against root-ordered samplers!)
    perm = np.random.default_rng(seed).permutation(n_points)
    blocks = np.array_split(perm, n_blocks)

    lam_amb_jk, lam_harm_jk, diff_jk, sv_jk = [], [], [], []
    for k in range(n_blocks):
        keep = np.concatenate([blocks[j] for j in range(n_blocks) if j != k])
        la = eval_lambda_amb(keep)
        lh = eval_lambda_harm(keep)
        Gk = eval_field_metrics(keep)
        Yk = physical_yukawa(lh, Gk)
        lam_amb_jk.append(la)
        lam_harm_jk.append(lh)
        diff_jk.append(lh - la)
        sv_jk.append(yukawa_invariants(Yk))

    lam_harm_arr = np.stack(lam_harm_jk, axis=0)
    diff_arr = np.stack(diff_jk, axis=0)
    sv_arr = np.stack(sv_jk, axis=0)

    # Jackknife SE formula: sqrt( (B - 1) / B * sum_k (theta_k - mean)^2 )
    jk_scale = float(np.sqrt((n_blocks - 1.0) / n_blocks))
    lam_harm_se = jk_scale * np.sqrt(np.sum(np.abs(lam_harm_arr - lam_harm_arr.mean(axis=0)) ** 2, axis=0))
    diff_se = jk_scale * np.sqrt(np.sum(np.abs(diff_arr - diff_arr.mean(axis=0)) ** 2, axis=0))
    sv_se = jk_scale * np.sqrt(np.sum((sv_arr - sv_arr.mean(axis=0)) ** 2, axis=0))

    # Cohomology invariance z-score: ||lam_harm - lam_amb|| / ||diff_se||
    diff_norm = float(np.linalg.norm(lam_harm - lam_amb))
    amb_norm = float(np.linalg.norm(lam_amb))
    diff_se_norm = float(np.linalg.norm(diff_se))
    rel_coh_diff = diff_norm / max(amb_norm, 1e-30)
    coh_zscore = diff_norm / max(diff_se_norm, 1e-30)

    return dict(
        lambda_amb=lam_amb,
        lambda_harm=lam_harm,
        lambda_harm_mc_se=lam_harm_se,
        field_metrics=Gs,
        Y_phys=Y_full,
        singular_values=sv_full,
        singular_values_mc_se=sv_se,
        cohomology_invariance=dict(
            rel_diff=rel_coh_diff,
            diff_norm=diff_norm,
            mc_se_norm=diff_se_norm,
            z_score=coh_zscore,
        ),
        systematic_diagnostics=dict(
            metric_sigma=metric_sigma,
            hym_sigma_curv=list(hym_sigma_curv) if hym_sigma_curv is not None else None,
            coclose_residuals=list(coclose_residuals) if coclose_residuals is not None else None,
        ),
        n_points=n_points,
        n_blocks=n_blocks,
    )


def verify_yukawa_symmetry(
    lam: np.ndarray,
    *,
    allowed_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Algebraic symmetry and selection-rule cross-check for a trilinear Yukawa tensor ``lambda_IJK``.

    For an ``SU(3)`` ``27^3`` coupling (``contraction="eps3"`` with identical bundle inputs),
    both ``eps_{abc}`` and the 3-fold wedge of ``(0,1)``-forms are totally antisymmetric, so
    ``lambda_IJK`` must be totally symmetric under all 6 permutations of ``(I, J, K)``.
    If ``allowed_mask`` (boolean array of shape ``lam.shape``) is provided, also reports the
    ratio of forbidden-entry norm to allowed-entry norm (selection-rule leakage).
    """
    arr = np.asarray(lam, dtype=np.complex128)
    norm_tot = float(np.linalg.norm(arr))
    out: dict[str, Any] = dict(norm=norm_tot)
    if arr.ndim == 3 and arr.shape[0] == arr.shape[1] == arr.shape[2]:
        perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
        lam_sym = sum(np.transpose(arr, p) for p in perms) / 6.0
        sym_err = float(np.linalg.norm(arr - lam_sym) / max(norm_tot, 1e-30))
        out["total_symmetry_rel_err"] = sym_err
    else:
        out["total_symmetry_rel_err"] = None

    if allowed_mask is not None:
        mask = np.asarray(allowed_mask, dtype=bool)
        if mask.shape != arr.shape:
            raise ValueError(f"allowed_mask shape {mask.shape} != lam shape {arr.shape}")
        allowed_norm = float(np.linalg.norm(arr[mask])) if np.any(mask) else 0.0
        forbidden_norm = float(np.linalg.norm(arr[~mask])) if np.any(~mask) else 0.0
        out["allowed_norm"] = allowed_norm
        out["forbidden_norm"] = forbidden_norm
        out["selection_rule_leakage"] = forbidden_norm / max(allowed_norm, 1e-30)
    return out


# ----------------------------------------------------------------------------
# Exact (algebraic) 27^3 couplings of SU(3) monad bundles
# ----------------------------------------------------------------------------


def _monomial_index(E: np.ndarray) -> dict[tuple[int, ...], int]:
    return {tuple(int(x) for x in row): i for i, row in enumerate(E)}


def monad_residue_yukawa(
    monad: Any,
    coker_data: dict[str, Any],
    *,
    rank_tol: float = 1e-9,
) -> dict[str, Any]:
    """Exact holomorphic ``27^3`` couplings of a rank-3 monad ``0 -> V -> B -f-> O(c) -> 0``.

    The representatives of :func:`~calabio.bundles.representatives.monad_representatives` are the
    images ``nu_I = delta(a_I)`` of cokernel polynomials ``a_I in H^0(X, O(c)) / f H^0(X, B)`` under the
    connecting map. Through the exterior-power sequence
    ``0 -> wedge^3 V -> wedge^3 B -> wedge^2 B (x) C -> B (x) S^2 C -> S^3 C -> 0`` the coupling
    ``lambda_IJK = int Omega ^ eps(nu_I, nu_J, nu_K)`` depends only on the product
    ``a_I a_J a_K in H^0(X, O(3c))``, and vanishes on ``f . H^0(X, B (x) S^2 C)`` and on the defining
    ideal of ``X``. When the degree-``3c`` part of ``R = C[x] / (f_1, ..., f_{r_B}, P_1, ..., P_K)`` is
    one-dimensional (``3c`` is the socle degree of the Artinian ring ``R``), the coupling is therefore
    the residue (socle) functional ``l``:

        ``lambda_IJK = kappa * l(a_I a_J a_K)``

    with a single overall constant ``kappa`` (convention dependent; fix it with
    :func:`calibrate_residue_yukawa` against a Monte Carlo estimate). This removes the heavy-tailed
    Monte Carlo noise of the integral entirely: ``lambda`` is exact up to ``kappa``, and every ratio of
    couplings (hence every mass ratio) is independent of ``kappa``.

    Parameters
    ----------
    monad : MonadBundle
        Rank-3 monad with ``c_1(V) = 0`` and a single line bundle ``C = O(c)``.
    coker_data : dict
        The ``coker_data`` returned by ``monad_representatives`` (fixes the basis ``a_I``).
    rank_tol : float
        Relative singular-value threshold for the rank of the ideal in degree ``3c``.

    Returns
    -------
    dict with ``lambda`` (``(h, h, h)``, totally symmetric, ``||l|| = 1``), ``socle_functional``,
    ``quotient_dim`` (must be 1), ``singular_gap`` (smallest kept / largest dropped singular value of
    the ideal matrix, a conditioning diagnostic), ``degree`` and ``n_generators``.
    """
    cy = monad.cy
    if monad.rank != 3:
        raise ValueError(f"monad_residue_yukawa needs a rank-3 bundle (27^3 couplings); got rank {monad.rank}")
    if monad.r_C != 1:
        raise NotImplementedError("monad_residue_yukawa supports a single line bundle C = O(c)")
    if not np.allclose(monad.c1(), 0.0):
        raise ValueError("monad_residue_yukawa needs c_1(V) = 0")
    from calabio.geometry.monomials import multidegree_monomials

    c = np.asarray(monad.C_charges[0], dtype=int)
    top = 3 * c
    E_top = multidegree_monomials(cy.ambient, top.tolist())
    idx_top = _monomial_index(E_top)
    n_top = len(E_top)

    cols: list[np.ndarray] = []

    def _add_multiples(E_poly: np.ndarray, coeffs: np.ndarray, deg: np.ndarray) -> None:
        rest = top - deg
        if np.any(rest < 0):
            return
        E_mult = multidegree_monomials(cy.ambient, rest.tolist())
        for m in E_mult:
            col = np.zeros(n_top, dtype=np.complex128)
            for e, a in zip(E_poly, coeffs):
                col[idx_top[tuple(int(x) for x in (m + e))]] += a
            cols.append(col)

    for (j, i), E in monad.map_E.items():
        _add_multiples(E, monad.map_c[(j, i)], c - monad.B_charges[i])
    for E, coeff, deg in zip(cy.E, cy.c, cy.degrees):
        _add_multiples(E, coeff, np.asarray(deg, dtype=int))
    A = np.stack(cols, axis=1)  # (n_top, n_gen)
    U, s, _ = np.linalg.svd(A, full_matrices=True)
    rank = int(np.sum(s > rank_tol * s[0]))
    q_dim = n_top - rank
    if q_dim != 1:
        raise ValueError(
            f"degree {top.tolist()} quotient of the monad ideal has dimension {q_dim} != 1: "
            "3c is not the socle degree, so the residue formula does not apply"
        )
    ell = np.conj(U[:, rank])  # ell^T A = 0
    gap = float(s[rank - 1] / max(s[rank], 1e-300)) if rank < len(s) else float("inf")

    E_c = coker_data["C_tables"][0]
    W = np.asarray(coker_data["W_coker"], dtype=np.complex128)  # (n_c, h)
    n_c = len(E_c)
    tri = E_c[:, None, None, :] + E_c[None, :, None, :] + E_c[None, None, :, :]
    flat = tri.reshape(-1, E_c.shape[1])
    T = np.array([ell[idx_top[tuple(int(x) for x in row)]] for row in flat]).reshape(n_c, n_c, n_c)
    lam = np.einsum("abc,aI->Ibc", T, W)
    lam = np.einsum("Ibc,bJ->IJc", lam, W)
    lam = np.einsum("IJc,cK->IJK", lam, W)
    return dict(
        **{"lambda": lam},
        socle_functional=ell,
        quotient_dim=q_dim,
        singular_gap=gap,
        degree=top.tolist(),
        n_generators=int(A.shape[1]),
    )


def calibrate_residue_yukawa(
    lam_mc: np.ndarray,
    lam_residue: np.ndarray,
    lam_mc_jackknife: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Fit the overall constant ``kappa`` in ``lambda_MC ~ kappa * lambda_residue`` (complex least squares).

    With delete-one jackknife replicas of ``lambda_MC`` it also returns the jackknife error of
    ``kappa`` and the significance of the fit, ``|kappa| / se(kappa)``, plus the relative residual
    ``||lambda_MC - kappa lambda_res|| / ||lambda_MC||`` (dominated by Monte Carlo noise).
    """
    a = np.asarray(lam_residue).ravel()
    den = float(np.vdot(a, a).real)

    def _fit(lmc: np.ndarray) -> complex:
        return complex(np.vdot(a, np.asarray(lmc).ravel()) / den)

    kappa = _fit(lam_mc)
    resid = float(np.linalg.norm(np.asarray(lam_mc) - kappa * np.asarray(lam_residue)) / np.linalg.norm(lam_mc))
    out: dict[str, Any] = dict(kappa=kappa, rel_residual=resid)
    if lam_mc_jackknife is not None and len(lam_mc_jackknife) > 1:
        ks = np.array([_fit(x) for x in lam_mc_jackknife])
        nb = len(ks)
        se = float(np.sqrt((nb - 1) / nb * np.sum(np.abs(ks - ks.mean()) ** 2)))
        out.update(kappa_se=se, significance=abs(kappa) / max(se, 1e-300))
    return out


def _ambient_intersection(ambient: Sequence[int], divisors: np.ndarray) -> int:
    """``int_A prod_i D_i`` on ``A = prod_f P^{n_f}`` for divisors ``D_i = sum_f d_{i,f} H_f`` (``dim A`` of them)."""
    poly: dict[tuple[int, ...], int] = {tuple([0] * len(ambient)): 1}
    for d in divisors:
        new: dict[tuple[int, ...], int] = {}
        for mono, c in poly.items():
            for f, df in enumerate(d):
                if df == 0 or mono[f] + 1 > ambient[f]:
                    continue
                m2 = list(mono)
                m2[f] += 1
                new[tuple(m2)] = new.get(tuple(m2), 0) + c * int(df)
        poly = new
    return int(poly.get(tuple(int(n) for n in ambient), 0))


def monad_map_zeros(
    monad: Any,
    *,
    n_charts: int = 12,
    n_starts: int = 3000,
    newton_steps: int = 80,
    seed: int = 0,
    tol: float = 1e-11,
) -> dict[str, Any]:
    """Common zeros of the monad map ``f_1 = ... = f_{r_B} = 0`` on the ambient space (they avoid ``X``).

    For a rank-3 monad ``B -> O(c)`` on a CY hypersurface in a 4-dimensional product of projective
    spaces (``r_B = 4 = dim A``) the zeros are isolated points, as many as the intersection number
    ``int_A prod_i (c - b_i)`` (returned as ``expected``). Damped Newton is run from random starts in
    several randomly rotated affine charts (unitary on each factor, so that no zero sits at infinity of
    every chart), and the zeros are merged projectively until all are found.

    Every zero carries its residue weight ``r_x = Res_x [Omega_A / (p f_1 ... f_4)]`` for the canonical
    ambient form ``Omega_A`` (chart-independent: ``det R`` of the chart rotation is included), so that
    the socle functional of :func:`monad_residue_yukawa` is ``l(g) ~ sum_x g(x) r_x`` evaluated on the
    returned homogeneous representatives (global residue theorem). This is an independent check of
    the linear-algebra computation.
    """
    cy = monad.cy
    if monad.r_C != 1 or cy.K != 1 or sum(cy.ambient) != monad.r_B:
        raise NotImplementedError("monad_map_zeros needs r_C = 1, a hypersurface and r_B = dim(ambient)")
    free_cols = np.concatenate([np.arange(blk.start + 1, blk.stop) for blk in cy.blocks])
    lead = np.array([blk.start for blk in cy.blocks])
    dim = len(free_cols)
    expected = _ambient_intersection(cy.ambient, np.asarray(monad.C_charges[0])[None, :] - monad.B_charges)
    rng = np.random.default_rng(seed)

    def proj_key(Z: np.ndarray) -> np.ndarray:
        parts = []
        for blk in cy.blocks:
            v = Z[blk]
            parts.append(v / v[np.argmax(np.abs(v))])
        return np.concatenate(parts)

    Zs: list[np.ndarray] = []
    weights: list[complex] = []
    keys: list[np.ndarray] = []
    max_res = 0.0
    charts_used = 0
    for _ in range(n_charts):
        charts_used += 1
        R = np.zeros((cy.nh, cy.nh), dtype=np.complex128)
        detR = 1.0 + 0.0j
        for blk in cy.blocks:
            m = blk.stop - blk.start
            Q, _ = np.linalg.qr(rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)))
            R[blk, blk] = Q
            detR *= np.linalg.det(Q)

        def to_Z(u: np.ndarray, R: np.ndarray = R) -> np.ndarray:
            W = np.zeros((len(u), cy.nh), dtype=np.complex128)
            W[:, lead] = 1.0
            W[:, free_cols] = u
            return W @ R.T

        def F(u: np.ndarray, to_Z: Any = to_Z) -> np.ndarray:
            return monad.eval_map(to_Z(u))[:, 0, :]

        def jac(u: np.ndarray, F: Any = F) -> np.ndarray:
            h = 1e-6
            cols = []
            for k in range(dim):
                e = np.zeros(dim, dtype=np.complex128)
                e[k] = h
                cols.append((F(u + e) - F(u - e)) / (2 * h))
            return np.stack(cols, axis=2)  # (n, r_B, dim)

        u = (rng.normal(size=(n_starts, dim)) + 1j * rng.normal(size=(n_starts, dim))) * 0.8
        for _ in range(newton_steps):
            Jm = jac(u)
            ok_j = np.abs(np.linalg.det(Jm)) > 1e-300
            du = np.zeros_like(u)
            du[ok_j] = np.linalg.solve(Jm[ok_j], F(u[ok_j])[..., None])[..., 0]
            step = np.linalg.norm(du, axis=1, keepdims=True)
            u = u - du * np.minimum(1.0, 2.0 / np.maximum(step, 1e-300))
            u[~np.isfinite(u).all(axis=1)] = 0.0
        res = np.linalg.norm(F(u), axis=1) / np.maximum(1.0, np.linalg.norm(u, axis=1) ** 4)
        good = (res < tol) & (np.linalg.norm(u, axis=1) < 1e4)
        for x in u[good]:
            Zx = to_Z(x[None])[0]
            k = proj_key(Zx)
            if any(np.linalg.norm(k - kk) < 1e-6 * (1 + np.linalg.norm(kk)) for kk in keys):
                continue
            keys.append(k)
            Jx = np.linalg.det(jac(x[None])[0])
            px = cy.eval(Zx[None], deriv=False)[0, 0]
            Zs.append(Zx)
            weights.append(complex(detR / (Jx * px)))
            max_res = max(max_res, float(np.linalg.norm(F(x[None]))))
        if len(Zs) >= expected:
            break
    return dict(
        Z=np.asarray(Zs),
        residue_weights=np.asarray(weights),
        n_zeros=len(Zs),
        expected=expected,
        charts_used=charts_used,
        max_residual=max_res,
    )


def residue_functional_from_zeros(monad: Any, zeros: dict[str, Any]) -> np.ndarray:
    """Socle functional on degree-``3c`` monomials from the zeros: ``l_m = sum_x x^m r_x``."""
    from calabio.geometry.monomials import eval_monomials, multidegree_monomials

    top = 3 * np.asarray(monad.C_charges[0], dtype=int)
    E_top = multidegree_monomials(monad.cy.ambient, top.tolist())
    vals = np.asarray(eval_monomials(zeros["Z"], E_top, deriv=False))  # (n_zeros, n_top)
    return np.asarray(vals.T @ zeros["residue_weights"])
