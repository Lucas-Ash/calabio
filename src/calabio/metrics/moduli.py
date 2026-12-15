"""Moduli-space geometry for Calabi-Yau threefolds: Kahler & Complex-Structure metrics.

Implements both canonical physical moduli-space metrics of 4D N=2 / N=1 effective
supergravity (Candelas & de la Ossa 1991; Strominger 1990):

  1. **Kahler Moduli-Space Metric** ``G^K_{a bbar}(t)``:
     * Exact Special-Geometry metric from triple intersections ``kappa_{abc}``:
         ``K_K(t) = -log(8 V(t))``, ``V(t) = (1/6) kappa_{abc} t^a t^b t^c``,
         ``G^K_{a bbar}(t) = (1/4) d_a d_b K_K = (1/(4 V)) (kappa_a kappa_b / V - kappa_{ab})``.
     * Exact Riemannian Christoffel symbols ``Gamma^c_{ab}(t)``, path length, and true
       shortest geodesic solver ``kahler_moduli_geodesic(cy, t_start, t_end)`` via BVP.
     * Direct numerical Zamolodchikov / Lichnerowicz inner product from a learned Ricci-flat
       metric family ``t -> g(t)``:
         ``G^num_{a bbar}(t) = (1/4) <Tr(g^{-1} (d_a g) g^{-1} (d_b g))>_{dvol_g}``,
       which satisfies the Hodge variational bound ``G^num >= G^K`` with equality iff
       ``d_a g`` is harmonic (providing an independent global test of Ricci-flatness).

  2. **Complex-Structure Weil-Petersson Metric** ``G^WP_{alpha betabar}(psi)``:
     * Computes ``K_cs(psi, psibar) = -log(int_{X_psi} i Omega_psi ^ Omegabar_psibar)``
       via correlated common-random-number (CRN) sampling and exact Wirtinger second
       derivatives ``G^WP_{alpha betabar} = d_alpha d_betabar K_cs``, plus path length
       ``weil_petersson_distance`` across complex-structure moduli space.

Also retains the canonical manifold path helpers (``MANIFOLDS``, ``TETRAQUADRIC_BUNDLES``,
``esym``, ``slope_zero_t``).
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Sequence

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import fsolve

from calabio.geometry.cicy import CICY, schoen, tian_yau
from calabio.geometry.sampling import make_points
from calabio.geometry.toric import ToricCY, make_toric_points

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


# ----------------------------------------------------------------------------
# 1. Exact Special-Geometry Kahler Moduli-Space Metric & Geodesics
# ----------------------------------------------------------------------------


def triple_intersection_tensor(cy: CICY | ToricCY) -> np.ndarray:
    """Exact symmetric triple intersection tensor ``kappa[a, b, c] = int_X J_a ^ J_b ^ J_c``.

    Works identically for any :class:`CICY` or :class:`ToricCY` via exact polarization of
    the homogeneous cubic volume polynomial ``kappa(t) = sum_{a,b,c} kappa_{abc} t^a t^b t^c``.
    """
    if isinstance(cy, ToricCY):
        return np.asarray(cy._kappa_tensor, dtype=float).copy()

    h11 = int(cy.F)
    eye = np.eye(h11, dtype=float)
    # Cache single and pairwise evaluations
    k1 = np.array([float(cy.kappa(eye[a])) for a in range(h11)], dtype=float)
    k2 = np.zeros((h11, h11), dtype=float)
    for a in range(h11):
        for b in range(a, h11):
            val = float(cy.kappa(eye[a] + eye[b]))
            k2[a, b] = val
            k2[b, a] = val

    kap = np.zeros((h11, h11, h11), dtype=float)
    for a in range(h11):
        for b in range(a, h11):
            for c in range(b, h11):
                k3 = float(cy.kappa(eye[a] + eye[b] + eye[c]))
                val = (k3 - k2[a, b] - k2[a, c] - k2[b, c] + k1[a] + k1[b] + k1[c]) / 6.0
                for perm in set(itertools.permutations((a, b, c))):
                    kap[perm] = val
    return kap


def kahler_moduli_potential(
    cy: CICY | ToricCY,
    t: Sequence[float] | np.ndarray,
    *,
    kappa_tensor: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return ``(K_K(t), V(t))`` where ``V = (1/6) kappa_{abc} t^a t^b t^c`` and ``K_K = -log(8 V)``."""
    t_arr = np.asarray(t, dtype=float)
    kap = triple_intersection_tensor(cy) if kappa_tensor is None else kappa_tensor
    vol = float(np.einsum("abc,a,b,c->", kap, t_arr, t_arr, t_arr)) / 6.0
    if vol <= 0.0:
        raise ValueError(f"Non-positive CY volume V(t)={vol:.4e} at t={t_arr}; point outside Kahler cone.")
    return float(-np.log(8.0 * vol)), vol


def kahler_moduli_metric(
    cy: CICY | ToricCY,
    t: Sequence[float] | np.ndarray,
    *,
    kappa_tensor: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Special-Geometry Hermitian Kahler moduli-space metric ``G^K_{a bbar}(t)`` of shape ``(h11, h11)``.

    Uses the standard complexified Kahler modulus ``T^a = B^a + i t^a`` convention
    (Candelas & de la Ossa 1991; Strominger 1990):
        ``G^K_{a bbar}(t) = d_{T^a} d_{Tbar^b} (-log(8 V)) = (1/(4 V)) (kappa_a kappa_b / V - kappa_{ab})``
    where ``V = (1/6) kappa_{abc} t^a t^b t^c``, ``kappa_a = (1/2) kappa_{abc} t^b t^c``,
    and ``kappa_{ab} = kappa_{abc} t^c``.

    The corresponding real Riemannian metric on the Kahler cone ``t^a`` is ``g^K_{ab} = 2 G^K_{a bbar}``,
    giving ``ds^2 = 2 G^K_{ab} dt^a dt^b`` (for 1-modulus overall scaling ``t -> lambda t``,
    ``G^K_{00} = 3 / (4 t^2)`` and ``ds = sqrt(3/2) |d log t|``).
    """
    t_arr = np.asarray(t, dtype=float)
    kap = triple_intersection_tensor(cy) if kappa_tensor is None else kappa_tensor
    k_ab = np.einsum("abc,c->ab", kap, t_arr)  # kappa_{ab}
    k_a = 0.5 * (k_ab @ t_arr)  # kappa_a
    vol = float(t_arr @ k_a) / 3.0
    if vol <= 0.0:
        raise ValueError(f"Non-positive CY volume V(t)={vol:.4e} at t={t_arr}.")
    G = (np.outer(k_a, k_a) / vol - k_ab) / (4.0 * vol)
    return 0.5 * (G + G.T)


def kahler_moduli_christoffel(
    cy: CICY | ToricCY,
    t: Sequence[float] | np.ndarray,
    *,
    kappa_tensor: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Riemannian Christoffel symbols ``Gamma^c_{ab}(t)`` of the Kahler moduli metric ``2 G^K_{ab}(t)``."""
    t_arr = np.asarray(t, dtype=float)
    h11 = len(t_arr)
    kap = triple_intersection_tensor(cy) if kappa_tensor is None else kappa_tensor
    g = 2.0 * kahler_moduli_metric(cy, t_arr, kappa_tensor=kap)
    g_inv = np.linalg.inv(g)

    # Exact central-difference derivative dg[d, a, b] = d/dt^d g_{ab}
    dg = np.empty((h11, h11, h11), dtype=float)
    for d in range(h11):
        step = eps * max(abs(float(t_arr[d])), 1.0)
        tp = t_arr.copy()
        tm = t_arr.copy()
        tp[d] += step
        tm[d] -= step
        gp = 2.0 * kahler_moduli_metric(cy, tp, kappa_tensor=kap)
        gm = 2.0 * kahler_moduli_metric(cy, tm, kappa_tensor=kap)
        dg[d] = (gp - gm) / (2.0 * step)

    # Gamma^c_{ab} = 1/2 g^{cd} (d_a g_{bd} + d_b g_{ad} - d_d g_{ab})
    return 0.5 * np.einsum("cd,abd->cab", g_inv, np.transpose(dg, (0, 1, 2)) + np.transpose(dg, (1, 0, 2)) - np.transpose(dg, (1, 2, 0)))


def kahler_moduli_path_length(
    cy: CICY | ToricCY,
    path_t: np.ndarray | Sequence[Sequence[float]],
    *,
    kappa_tensor: np.ndarray | None = None,
) -> dict[str, Any]:
    """Integrate the exact Riemannian moduli-space path length along a discrete path ``path_t (M, h11)``.

    Computes ``L = int_0^1 sqrt(2 G^K_{ab}(t(s)) dt^a dt^b)`` via midpoint quadrature.
    """
    pts_t = np.asarray(path_t, dtype=float)
    if pts_t.ndim != 2 or len(pts_t) < 2:
        raise ValueError("path_t must have shape (M, h11) with M >= 2.")
    kap = triple_intersection_tensor(cy) if kappa_tensor is None else kappa_tensor

    ds_list = []
    vols = []
    for i in range(len(pts_t)):
        _, v_i = kahler_moduli_potential(cy, pts_t[i], kappa_tensor=kap)
        vols.append(v_i)
    for i in range(len(pts_t) - 1):
        t_mid = 0.5 * (pts_t[i] + pts_t[i + 1])
        dt = pts_t[i + 1] - pts_t[i]
        g_mid = 2.0 * kahler_moduli_metric(cy, t_mid, kappa_tensor=kap)
        ds2 = float(dt @ g_mid @ dt)
        ds_list.append(float(np.sqrt(max(ds2, 0.0))))

    cum_dist = np.concatenate([[0.0], np.cumsum(ds_list)])
    return dict(
        distance=float(cum_dist[-1]),
        cumulative_distance=cum_dist,
        segment_lengths=np.asarray(ds_list, dtype=float),
        volumes=np.asarray(vols, dtype=float),
        volume_distance_lower_bound=float(abs(np.log(vols[-1] / vols[0])) / np.sqrt(6.0)),
    )


def kahler_moduli_geodesic(
    cy: CICY | ToricCY,
    t_start: Sequence[float] | np.ndarray,
    t_end: Sequence[float] | np.ndarray,
    *,
    n_grid: int = 64,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Solve the exact Riemannian geodesic BVP in Kahler moduli space between ``t_start`` and ``t_end``.

    Solves ``d^2 t^a / ds^2 + Gamma^a_{bc}(t) (dt^b/ds) (dt^c/ds) = 0`` for ``s in [0, 1]``
    using ``scipy.integrate.solve_bvp``, returning the true shortest moduli-space geodesic
    distance ``distance`` (and comparing against the straight-line path length).
    """
    t0 = np.asarray(t_start, dtype=float)
    t1 = np.asarray(t_end, dtype=float)
    h11 = len(t0)
    kap = triple_intersection_tensor(cy)

    s_grid = np.linspace(0.0, 1.0, n_grid)
    # Log-linear initial guess (exact geodesic for 1-modulus and product manifolds!)
    if np.all(t0 > 0) and np.all(t1 > 0):
        t_init = np.exp((1.0 - s_grid)[:, None] * np.log(t0)[None, :] + s_grid[:, None] * np.log(t1)[None, :])
        v_init = t_init * (np.log(t1) - np.log(t0))[None, :]
    else:
        t_init = (1.0 - s_grid)[:, None] * t0[None, :] + s_grid[:, None] * t1[None, :]
        v_init = np.broadcast_to((t1 - t0)[None, :], t_init.shape).copy()

    y_init = np.vstack([t_init.T, v_init.T])  # (2*h11, n_grid)

    def _ode(s: np.ndarray, y: np.ndarray) -> np.ndarray:
        m = y.shape[1]
        ts = y[:h11, :]  # (h11, m)
        vs = y[h11:, :]  # (h11, m)
        acc = np.empty_like(vs)
        for k in range(m):
            gam = kahler_moduli_christoffel(cy, ts[:, k], kappa_tensor=kap)
            vk = vs[:, k]
            acc[:, k] = -np.einsum("cab,a,b->c", gam, vk, vk)
        return np.vstack([vs, acc])

    def _bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.concatenate([ya[:h11] - t0, yb[:h11] - t1])

    sol = solve_bvp(_ode, _bc, s_grid, y_init, tol=tol, max_nodes=1000)
    t_geo = sol.sol(s_grid)[:h11].T if sol.success else t_init
    geo_info = kahler_moduli_path_length(cy, t_geo, kappa_tensor=kap)

    t_line = (1.0 - s_grid)[:, None] * t0[None, :] + s_grid[:, None] * t1[None, :]
    line_info = kahler_moduli_path_length(cy, t_line, kappa_tensor=kap)

    return dict(
        success=bool(sol.success),
        distance=geo_info["distance"],
        straight_line_distance=line_info["distance"],
        volume_distance_lower_bound=geo_info["volume_distance_lower_bound"],
        s_grid=s_grid,
        path_t=t_geo,
        volumes=geo_info["volumes"],
        cumulative_distance=geo_info["cumulative_distance"],
    )


# ----------------------------------------------------------------------------
# 2. Direct Numerical Zamolodchikov / Lichnerowicz Metric from Learned g(t)
# ----------------------------------------------------------------------------


def numerical_kahler_moduli_metric(
    cy: CICY | ToricCY,
    pts: dict[str, np.ndarray],
    t: Sequence[float] | np.ndarray,
    metric_of_t_fn: Callable[[np.ndarray], np.ndarray],
    *,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """Compute the direct numerical Zamolodchikov Kahler moduli metric from a metric family ``t -> g(t)``.

    Given ``metric_of_t_fn(t_vec) -> g (n, 3, 3)`` evaluated on the fixed point cloud ``pts``,
    computes the metric deformations ``delta_a g = d g(t) / d t^a`` by central differences and
    evaluates the Lichnerowicz / Hodge inner product (Candelas & de la Ossa 1991, Eq. 3.11):
        ``G^num_{a bbar}(t) = (1/4) <Tr(g^{-1} (delta_a g) g^{-1} (delta_b g))>_{dvol_g}``.

    By Hodge's theorem, ``G^num(t) >= G^K_exact(t)`` (as positive-definite matrices), with
    equality iff ``delta_a g`` are exact harmonic ``(1, 1)``-forms (i.e. ``g(t)`` is Ricci-flat).
    """
    t_arr = np.asarray(t, dtype=float)
    h11 = len(t_arr)
    g0 = np.asarray(metric_of_t_fn(t_arr), dtype=np.complex128)  # (n, 3, 3)
    g0_inv = np.linalg.inv(g0)

    detg = np.real(np.linalg.det(g0))
    eta = detg * pts["dpb2"]
    v = pts["w"] * eta
    v = v / float(v.sum())

    # Compute M_a = g0^{-1} @ (d_a g) of shape (h11, n, 3, 3)
    M = np.empty((h11, len(g0), 3, 3), dtype=np.complex128)
    for a in range(h11):
        step = eps * max(abs(float(t_arr[a])), 1.0)
        tp = t_arr.copy()
        tm = t_arr.copy()
        tp[a] += step
        tm[a] -= step
        gp = np.asarray(metric_of_t_fn(tp), dtype=np.complex128)
        gm = np.asarray(metric_of_t_fn(tm), dtype=np.complex128)
        dg_a = (gp - gm) / (2.0 * step)
        M[a] = g0_inv @ dg_a

    G_num = np.zeros((h11, h11), dtype=float)
    for a in range(h11):
        for b in range(a, h11):
            # Tr(M_a M_b) = sum_{i,j} M_a[i,j] M_b[j,i]
            tr_ab = np.real(np.einsum("nij,nji->n", M[a], M[b]))
            val = 0.25 * float(np.sum(v * tr_ab))
            G_num[a, b] = val
            G_num[b, a] = val

    G_exact = kahler_moduli_metric(cy, t_arr)
    diff = G_num - G_exact
    rel_err = float(np.linalg.norm(diff) / max(float(np.linalg.norm(G_exact)), 1e-30))
    excess_eigs = np.linalg.eigvalsh(diff)
    return dict(
        G_num=G_num,
        G_exact=G_exact,
        diff=diff,
        rel_error=rel_err,
        excess_eigenvalues=excess_eigs,
    )


# ----------------------------------------------------------------------------
# 3. Complex-Structure Weil-Petersson Moduli-Space Metric & Geodesic Distance
# ----------------------------------------------------------------------------


def _sample_vol_omega(
    cy: CICY | ToricCY,
    n_samples: int,
    seed: int,
) -> tuple[float, float]:
    """Evaluate ``Vol_Omega(X) = int_X |Omega|^2`` and its MC standard error on ``cy``."""
    rng = np.random.default_rng(seed)
    if isinstance(cy, ToricCY):
        pts = make_toric_points(cy, n_samples=n_samples, rng=rng)
    else:
        pts = make_points(cy, n_samples=n_samples, rng=rng)
    rho_deg = float(pts.get("rho_degree", 1.0))
    integrand = rho_deg / (pts["dpb2"] * pts["Drho"])
    vol_om = float(np.mean(integrand))
    vol_se = float(np.std(integrand, ddof=1) / np.sqrt(len(integrand)))
    return vol_om, vol_se


def weil_petersson_metric(
    cy_factory: Callable[[complex | np.ndarray], CICY | ToricCY],
    psi: complex | Sequence[complex] | np.ndarray,
    *,
    n_samples: int = 2500,
    h: float = 2e-2,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute the complex-structure Weil-Petersson metric ``G^WP_{alpha betabar}(psi)``.

    Evaluates ``K_cs(psi, psibar) = -log(int_{X_psi} i Omega_psi ^ Omegabar_psibar)``
    using correlated common-random-number (CRN) line sampling across a holomorphic
    second-order stencil around ``psi``, then computes the exact Wirtinger Hessian:
        ``G^WP_{alpha betabar} = d_{psi^alpha} d_{psibar^beta} K_cs(psi, psibar)``.

    Because multiplying ``Omega(psi)`` by any holomorphic gauge factor ``f(psi)`` shifts
    ``K_cs -> K_cs - log|f(psi)|^2``, whose Wirtinger Hessian vanishes identically,
    ``G^WP`` is strictly gauge-invariant.
    """
    is_scalar = np.isscalar(psi)
    psi_arr = np.atleast_1d(np.asarray(psi, dtype=complex))
    m = len(psi_arr)

    def _K(p_vec: np.ndarray) -> tuple[float, float, float]:
        arg = complex(p_vec[0]) if is_scalar else p_vec
        vol_om, vol_se = _sample_vol_omega(cy_factory(arg), n_samples=n_samples, seed=seed)
        return float(-np.log(vol_om)), vol_om, vol_se

    K0, vol0, se0 = _K(psi_arr)

    # Compute 2m x 2m real Hessian of K_cs(x, y) where psi_alpha = x_alpha + i y_alpha
    # Diagonal entries use 5-point/3-point stencil; off-diagonal entries use 4-point cross stencil
    H_xx = np.zeros((m, m), dtype=float)
    H_yy = np.zeros((m, m), dtype=float)
    H_xy = np.zeros((m, m), dtype=float)

    for a in range(m):
        ea = np.zeros(m, dtype=complex)
        ea[a] = h
        Kp_x, _, _ = _K(psi_arr + ea)
        Km_x, _, _ = _K(psi_arr - ea)
        Kp_y, _, _ = _K(psi_arr + 1j * ea)
        Km_y, _, _ = _K(psi_arr - 1j * ea)
        H_xx[a, a] = (Kp_x - 2.0 * K0 + Km_x) / (h * h)
        H_yy[a, a] = (Kp_y - 2.0 * K0 + Km_y) / (h * h)

    for a in range(m):
        for b in range(a + 1, m):
            ea = np.zeros(m, dtype=complex)
            eb = np.zeros(m, dtype=complex)
            ea[a] = h
            eb[b] = h
            H_xx[a, b] = H_xx[b, a] = (
                _K(psi_arr + ea + eb)[0]
                - _K(psi_arr + ea - eb)[0]
                - _K(psi_arr - ea + eb)[0]
                + _K(psi_arr - ea - eb)[0]
            ) / (4.0 * h * h)
            H_yy[a, b] = H_yy[b, a] = (
                _K(psi_arr + 1j * ea + 1j * eb)[0]
                - _K(psi_arr + 1j * ea - 1j * eb)[0]
                - _K(psi_arr - 1j * ea + 1j * eb)[0]
                + _K(psi_arr - 1j * ea - 1j * eb)[0]
            ) / (4.0 * h * h)
            H_xy[a, b] = (
                _K(psi_arr + ea + 1j * eb)[0]
                - _K(psi_arr + ea - 1j * eb)[0]
                - _K(psi_arr - ea + 1j * eb)[0]
                + _K(psi_arr - ea - 1j * eb)[0]
            ) / (4.0 * h * h)
            H_xy[b, a] = (
                _K(psi_arr + eb + 1j * ea)[0]
                - _K(psi_arr + eb - 1j * ea)[0]
                - _K(psi_arr - eb + 1j * ea)[0]
                + _K(psi_arr - eb - 1j * ea)[0]
            ) / (4.0 * h * h)

    # d_alpha d_betabar K = 1/4 [ (H_xx + H_yy)_{ab} + i (H_xy - H_yx)_{ab} ]
    G_wp = 0.25 * ((H_xx + H_yy) + 1j * (H_xy - H_xy.T))
    return dict(
        psi=complex(psi_arr[0]) if is_scalar else psi_arr,
        G_wp=float(np.real(G_wp[0, 0])) if is_scalar else G_wp,
        G_wp_matrix=G_wp,
        K_cs=K0,
        vol_omega=vol0,
        vol_omega_se=se0,
    )


def weil_petersson_distance(
    cy_factory: Callable[[complex | np.ndarray], CICY | ToricCY],
    psi_path: Sequence[complex] | np.ndarray,
    *,
    n_samples: int = 2500,
    h: float = 2e-2,
    seed: int = 0,
) -> dict[str, Any]:
    """Integrate the exact Weil-Petersson geodesic length along a complex-structure path ``psi_path``.

    Computes ``L_WP = int sqrt(2 Re(dpsi^dagger G^WP(psi) dpsi))`` using midpoint quadrature
    with ``G^WP`` evaluated at the segment midpoints.
    """
    arr = np.asarray(psi_path, dtype=complex)
    is_1d = arr.ndim == 1
    if is_1d:
        pts_p = arr[:, None]
    else:
        pts_p = arr
    n_seg = len(pts_p) - 1
    if n_seg < 1:
        raise ValueError("psi_path must contain at least 2 points.")

    seg_lens = []
    G_mids = []
    mids = []
    for i in range(n_seg):
        p_mid = 0.5 * (pts_p[i] + pts_p[i + 1])
        dp = pts_p[i + 1] - pts_p[i]
        arg = complex(p_mid[0]) if is_1d else p_mid
        res = weil_petersson_metric(cy_factory, arg, n_samples=n_samples, h=h, seed=seed)
        G_mat = res["G_wp_matrix"]
        ds2 = 2.0 * float(np.real(dp.conj() @ G_mat @ dp))
        seg_lens.append(float(np.sqrt(max(ds2, 0.0))))
        G_mids.append(float(np.real(G_mat[0, 0])) if is_1d else G_mat)
        mids.append(arg)

    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    return dict(
        distance=float(cum[-1]),
        cumulative_distance=cum,
        segment_lengths=np.asarray(seg_lens, dtype=float),
        midpoints=mids,
        G_wp_midpoints=G_mids,
    )


# ----------------------------------------------------------------------------
# 4. Large-Complex-Structure (LCS) asymptotics of the Dwork quintic family
# ----------------------------------------------------------------------------


def lcs_kahler_potential_model(
    y: np.ndarray | float,
    kappa: float = 5.0,
    chi: float = -200.0,
) -> np.ndarray:
    """Special-geometry LCS prediction ``e^{-K_cs} / |varpi_0|^2 = (4/3) kappa y^3 - zeta(3) chi / (4 pi^3)``.

    Follows from the mirror prepotential ``F = -(kappa/6) t^3 + zeta(3) chi / (2 (2 pi i)^3)``
    (dropping exponentially small worldsheet-instanton terms ``O(e^{-2 pi y})``), with
    ``y = Im t`` the mirror-map coordinate.
    """
    from scipy.special import zeta

    y_arr = np.asarray(y, dtype=float)
    return (4.0 / 3.0) * kappa * y_arr**3 - float(zeta(3)) * chi / (4.0 * np.pi**3)


def dwork_lcs_asymptotics(
    psis: Sequence[float],
    *,
    n_samples: int = 20000,
    seed: int = 0,
) -> dict[str, Any]:
    """Verify the LCS asymptotics of ``Vol_Omega(psi) = int |Omega_psi|^2`` on the Dwork quintic family.

    For ``p_psi = sum z_i^5 - 5 psi prod z_i`` and large ``|psi|``, the fundamental period is
    ``varpi_0 ~ 1 / (5 psi)`` and the mirror coordinate is ``y = (5 / 2 pi) log|5 psi|``, so
    ``F(psi) = |5 psi|^2 Vol_Omega(psi)`` must approach ``C [(20/3) y^3 + 200 zeta(3) / (4 pi^3)]``
    up to one unknown normalization ``C``. Samples each ``psi`` with common random numbers and fits
    ``C`` by weighted least squares for (a) the full special-geometry model including the
    ``alpha'^3`` ``zeta(3) chi`` correction and (b) a pure ``y^3`` law, returning both ``chi^2``.
    """
    from calabio.geometry.catalog import fermat_quintic

    ps = np.asarray(psis, dtype=float)
    vols, errs, ess = [], [], []
    for psi in ps:
        pts = make_points(fermat_quintic(float(psi)), "auto", n_samples, np.random.default_rng(seed))
        integrand = 1.0 / (pts["dpb2"] * pts["Drho"])
        vols.append(float(np.mean(integrand)))
        errs.append(float(np.std(integrand, ddof=1) / np.sqrt(len(integrand))))
        ess.append(float(pts["ess"]))
    V = np.asarray(vols)
    Ve = np.asarray(errs)
    y = 5.0 / (2.0 * np.pi) * np.log(5.0 * ps)
    F = (5.0 * ps) ** 2 * V
    Fe = (5.0 * ps) ** 2 * Ve

    def _fit(model: np.ndarray) -> tuple[float, float, np.ndarray]:
        C = float(np.sum(F * model / Fe**2) / np.sum(model**2 / Fe**2))
        resid = (F - C * model) / Fe
        return C, float(np.sum(resid**2)), F / (C * model)

    full = lcs_kahler_potential_model(y)
    C_full, chi2_full, ratio_full = _fit(full)
    C_pure, chi2_pure, ratio_pure = _fit((20.0 / 3.0) * y**3)
    return dict(
        psi=ps,
        y=y,
        vol_omega=V,
        vol_omega_err=Ve,
        ess=np.asarray(ess),
        F=F,
        F_err=Fe,
        C_full=C_full,
        chi2_full=chi2_full,
        ratio_full=ratio_full,
        C_pure_cubic=C_pure,
        chi2_pure_cubic=chi2_pure,
        ratio_pure_cubic=ratio_pure,
        dof=len(ps) - 1,
    )
