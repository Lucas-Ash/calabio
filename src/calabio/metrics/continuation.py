"""Phase 7.1: Moduli-space continuation, path following, stability walls & point-cloud transport.

  * :func:`pseudo_arclength` — predictor-corrector (Keller pseudo-arclength) continuation of an
    implicit curve ``F(x) = 0``, ``F: R^{m+1} -> R^m``, with adaptive step control and
    domain/boundary detection. Used to track slope-zero loci / stability walls in Kahler moduli
    space through arbitrary parameterizations (including folds where ``tau`` is not a graph
    coordinate).
  * :func:`slope_map` / :func:`track_slope_zero_locus` — the exact slope functional
    ``mu_t(L) = c_1(L) . J_t^2 = kappa_{abc} d^a t^b t^c`` and its zero locus for a line-bundle sum.
  * :func:`locate_stability_walls` — locate all sign changes of a wall function along a 1D moduli
    path (e.g. ``mu_t(L_a) = 0`` or ``mu_t(V_1) = mu_t(V)`` for extensions) to ``xtol``.
  * :func:`transport_point_cloud` — common-random-number (CRN) transport of integration points
    along a complex-structure path ``psi(s)``: the same random Crofton lines are intersected with
    each ``X_psi`` so roots move holomorphically (implicit function theorem) with exact
    ``|Omega|^2`` weights. Monitors the effective sample size (ESS) and automatically resamples with
    a boosted point count when the ESS fraction drops below a threshold (e.g. near a conifold).
  * :func:`continuation_scan` — predictor-corrector scan of an amortized metric along a moduli path:
    predictor = best of {amortized zero-shot, previous corrected weights}; corrector = few-step
    L-BFGS test-time adaptation whenever the predicted ``sigma`` exceeds a tolerance.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import brentq

from calabio.geometry.cicy import CICY
from calabio.geometry.toric import ToricCY
from .moduli import triple_intersection_tensor


# ----------------------------------------------------------------------------
# 1. Pseudo-arclength continuation of implicit curves
# ----------------------------------------------------------------------------


def _fd_jacobian(F: Callable[[np.ndarray], np.ndarray], x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    f0 = np.asarray(F(x), dtype=float)
    Jm = np.empty((len(f0), len(x)), dtype=float)
    for k in range(len(x)):
        h = eps * max(1.0, abs(float(x[k])))
        xp = x.copy()
        xm = x.copy()
        xp[k] += h
        xm[k] -= h
        Jm[:, k] = (np.asarray(F(xp)) - np.asarray(F(xm))) / (2.0 * h)
    return Jm


def _tangent(Jm: np.ndarray, prev: np.ndarray | None, direction: np.ndarray | None) -> np.ndarray:
    _, _, Vh = np.linalg.svd(Jm)
    T = Vh[-1]
    ref = prev if prev is not None else direction
    if ref is not None and float(T @ ref) < 0.0:
        T = -T
    return T / np.linalg.norm(T)


def pseudo_arclength(
    F: Callable[[np.ndarray], np.ndarray],
    x0: Sequence[float] | np.ndarray,
    *,
    ds: float = 0.05,
    n_steps: int = 200,
    direction: Sequence[float] | np.ndarray | None = None,
    jacobian: Callable[[np.ndarray], np.ndarray] | None = None,
    newton_tol: float = 1e-12,
    max_newton: int = 8,
    ds_min: float = 1e-6,
    ds_max: float = 0.5,
    in_domain: Callable[[np.ndarray], bool] | None = None,
    stop: Callable[[np.ndarray], bool] | None = None,
) -> dict[str, Any]:
    """Keller pseudo-arclength continuation of the implicit curve ``F(x) = 0``.

    Parameters
    ----------
    F : callable
        ``x (m+1,) -> F(x) (m,)``.
    x0 : array
        Starting point (polished onto the curve with Gauss-Newton first).
    direction : array, optional
        Orients the initial tangent (``T . direction > 0``).
    in_domain : callable, optional
        Returns False when ``x`` leaves the admissible region (e.g. the Kahler cone). The step is
        then bisected down to ``ds_min`` to locate the boundary crossing, and tracking stops.
    stop : callable, optional
        Returns True to terminate after accepting a point.

    Returns
    -------
    dict with ``points (N, m+1)``, ``tangents``, ``residuals``, ``arclength``, ``newton_iters``,
    ``ds_history`` and ``stop_reason`` (``"n_steps"``, ``"boundary"``, ``"stop"``, ``"ds_min"``).
    """
    jac = jacobian or (lambda x: _fd_jacobian(F, x))
    x = np.asarray(x0, dtype=float).copy()
    # Polish the initial point (minimum-norm Gauss-Newton)
    for _ in range(max_newton):
        r = np.asarray(F(x), dtype=float)
        if np.linalg.norm(r) < newton_tol:
            break
        x = x - np.linalg.pinv(jac(x)) @ r
    dirv = None if direction is None else np.asarray(direction, dtype=float)
    T = _tangent(jac(x), None, dirv)

    pts = [x.copy()]
    tans = [T.copy()]
    res = [float(np.linalg.norm(F(x)))]
    iters: list[int] = [0]
    ds_hist: list[float] = []
    arc = [0.0]
    reason = "n_steps"
    h = float(ds)

    for _step in range(n_steps):
        accepted = False
        while not accepted:
            xp = x + h * T
            xc = xp.copy()
            ok = False
            k_used = 0
            for k in range(1, max_newton + 1):
                r = np.asarray(F(xc), dtype=float)
                Jm = jac(xc)
                A = np.vstack([Jm, T[None, :]])
                b = np.concatenate([r, [float(T @ (xc - xp))]])
                dx = np.linalg.solve(A, b)
                xc = xc - dx
                k_used = k
                if np.linalg.norm(dx) < 1e-14 * max(1.0, np.linalg.norm(xc)) or np.linalg.norm(F(xc)) < newton_tol:
                    ok = np.linalg.norm(F(xc)) < max(newton_tol * 1e3, 1e-9)
                    break
            if ok and in_domain is not None and not in_domain(xc):
                if h <= ds_min:
                    reason = "boundary"
                    break
                h = max(0.5 * h, ds_min)
                continue
            if not ok:
                if h <= ds_min:
                    reason = "ds_min"
                    break
                h = max(0.5 * h, ds_min)
                continue
            accepted = True
        if not accepted:
            break
        arc.append(arc[-1] + float(np.linalg.norm(xc - x)))
        x = xc
        T = _tangent(jac(x), T, None)
        pts.append(x.copy())
        tans.append(T.copy())
        res.append(float(np.linalg.norm(F(x))))
        iters.append(k_used)
        ds_hist.append(h)
        if k_used <= 2:
            h = min(1.5 * h, ds_max)
        elif k_used >= max_newton - 1:
            h = max(0.5 * h, ds_min)
        if stop is not None and stop(x):
            reason = "stop"
            break

    return dict(
        points=np.asarray(pts),
        tangents=np.asarray(tans),
        residuals=np.asarray(res),
        arclength=np.asarray(arc),
        newton_iters=np.asarray(iters),
        ds_history=np.asarray(ds_hist),
        stop_reason=reason,
    )


# ----------------------------------------------------------------------------
# 2. Slope functionals, slope-zero loci & stability walls
# ----------------------------------------------------------------------------


def slope_map(
    cy: CICY | ToricCY,
    bundles: Sequence[Sequence[float]],
) -> Callable[[np.ndarray], np.ndarray]:
    """Return ``t -> [mu_t(L_1), ..., mu_t(L_r)]`` with ``mu_t(L) = kappa_{abc} c_1(L)^a t^b t^c``.

    This is the exact slope ``int_X c_1(L) ^ J_t ^ J_t`` (up to the conventional positive factor),
    whose simultaneous vanishing defines the polystable (supersymmetric) locus of a line-bundle sum.
    """
    kap = triple_intersection_tensor(cy)
    D = np.asarray(bundles, dtype=float)

    def _mu(t: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        return np.einsum("abc,ra,b,c->r", kap, D, t_arr, t_arr)

    return _mu


def track_slope_zero_locus(
    cy: CICY | ToricCY,
    bundles: Sequence[Sequence[float]],
    t_start: Sequence[float] | np.ndarray,
    *,
    fixed: dict[int, float] | None = None,
    independent: Sequence[int] | None = None,
    direction: Sequence[float] | np.ndarray | None = None,
    ds: float = 0.05,
    n_steps: int = 400,
    stop: Callable[[np.ndarray], bool] | None = None,
    t_min: float = 1e-6,
) -> dict[str, Any]:
    """Track the slope-zero locus ``mu_t(L_a) = 0`` (``a in independent``) inside the Kahler cone.

    Kahler coordinates listed in ``fixed`` are held constant (projective gauge, e.g. ``{3: 1.0}``);
    the remaining ``m + 1`` coordinates trace a curve when ``len(independent) = m``. Tracking stops
    at the Kahler cone boundary (any ``t_a <= t_min``), which is located by step bisection.

    Returns the :func:`pseudo_arclength` dict plus ``t_path (N, h11)`` in full Kahler coordinates.
    """
    h11 = int(cy.F)
    fixed = dict(fixed or {})
    free = [a for a in range(h11) if a not in fixed]
    mu = slope_map(cy, bundles)
    ind = list(independent) if independent is not None else list(range(len(free) - 1))

    def _full(x: np.ndarray) -> np.ndarray:
        t = np.empty(h11, dtype=float)
        for a, v in fixed.items():
            t[a] = v
        t[free] = x
        return t

    F = lambda x: mu(_full(x))[ind]
    x0 = np.asarray(t_start, dtype=float)[free]
    res = pseudo_arclength(
        F,
        x0,
        ds=ds,
        n_steps=n_steps,
        direction=None if direction is None else np.asarray(direction, dtype=float)[free],
        in_domain=lambda x: bool(np.all(_full(x) > t_min)),
        stop=None if stop is None else (lambda x: stop(_full(x))),
    )
    res["t_path"] = np.stack([_full(x) for x in res["points"]])
    res["slopes"] = np.stack([mu(t) for t in res["t_path"]])
    return res


def locate_stability_walls(
    wall_fn: Callable[[np.ndarray], float],
    path_fn: Callable[[float], np.ndarray],
    s_grid: Sequence[float] | np.ndarray,
    *,
    xtol: float = 1e-13,
) -> list[dict[str, Any]]:
    """Locate every zero crossing of ``wall_fn(path_fn(s))`` along a moduli path.

    Brackets sign changes on ``s_grid`` and refines each with Brent's method to ``xtol``.
    Returns a list of ``dict(s, x, slope)`` where ``slope = d wall / ds`` at the crossing
    (its sign tells on which side the wall function is positive, i.e. which phase is stable).
    """
    s_arr = np.asarray(s_grid, dtype=float)
    vals = np.array([float(wall_fn(path_fn(float(s)))) for s in s_arr])
    g = lambda s: float(wall_fn(path_fn(float(s))))
    walls = []
    for i in range(len(s_arr) - 1):
        a, b = s_arr[i], s_arr[i + 1]
        fa, fb = vals[i], vals[i + 1]
        if fa == 0.0:
            s_star = float(a)
        elif fa * fb < 0.0:
            s_star = float(brentq(g, a, b, xtol=xtol, rtol=4 * np.finfo(float).eps))
        else:
            continue
        h = 1e-6 * max(1.0, abs(s_star))
        walls.append(dict(s=s_star, x=np.asarray(path_fn(s_star)), slope=(g(s_star + h) - g(s_star - h)) / (2 * h)))
    return walls


# ----------------------------------------------------------------------------
# 3. CRN point-cloud transport along complex-structure paths with ESS monitoring
# ----------------------------------------------------------------------------


def _vol_omega(pts: dict[str, Any]) -> tuple[float, float]:
    integrand = float(pts.get("rho_degree", 1.0)) / (pts["dpb2"] * pts["Drho"])
    return float(np.mean(integrand)), float(np.std(integrand, ddof=1) / np.sqrt(len(integrand)))


def transport_point_cloud(
    sample_fn: Callable[[np.ndarray, int, int], dict[str, Any]],
    path: Sequence[Sequence[float]] | np.ndarray,
    *,
    n_samples: int = 2000,
    seed: int = 0,
    ess_threshold: float = 0.3,
    max_boost: float = 8.0,
) -> list[dict[str, Any]]:
    """Transport integration points along a moduli path with ESS-triggered resampling.

    ``sample_fn(p, n_samples, seed)`` must return a point dict with exact weights (e.g.
    :meth:`ModuliFamily.sample_points`). Using one fixed ``seed`` along the path makes every cloud
    the holomorphic (IFT) continuation of the previous one — identical random Crofton lines whose
    intersection roots with ``X_psi`` move smoothly — so Monte Carlo estimates along the path are
    strongly correlated (common random numbers) and derivatives in ``psi`` are low-noise.

    Whenever the ESS fraction ``(sum w)^2 / (n sum w^2)`` falls below ``ess_threshold`` (heavy
    ``|Omega|^2`` concentration, e.g. approaching a conifold), the cloud is regenerated with a
    boosted sample count ``n -> n * ess_ref / ess`` (capped by ``max_boost``) to restore the
    effective number of samples, and a fresh seed for that stretch of the path.

    Returns one record per path point: ``p, pts, ess, n_samples, seed, resampled,
    vol_omega, vol_omega_se``.
    """
    out = []
    ess_ref: float | None = None
    cur_seed = int(seed)
    cur_n = int(n_samples)
    for k, p in enumerate(np.asarray(path, dtype=float)):
        pts = sample_fn(p, cur_n, cur_seed)
        ess = float(pts.get("ess", np.nan))
        resampled = False
        if ess_ref is None:
            ess_ref = ess
        if np.isfinite(ess) and ess < ess_threshold:
            boost = min(max_boost, max(1.0, (ess_ref or ess) / max(ess, 1e-6)))
            cur_n = int(math.ceil(n_samples * boost))
            cur_seed = int(seed) + 7919 * (k + 1)
            pts = sample_fn(p, cur_n, cur_seed)
            ess = float(pts.get("ess", np.nan))
            resampled = True
        vol, se = _vol_omega(pts)
        out.append(
            dict(
                p=np.asarray(p, dtype=float),
                pts=pts,
                ess=ess,
                n_points=len(pts["w"]),
                n_samples=cur_n,
                seed=cur_seed,
                resampled=resampled,
                effective_points=float(ess * len(pts["w"])),
                vol_omega=vol,
                vol_omega_se=se,
            )
        )
    return out


# ----------------------------------------------------------------------------
# 4. Predictor-corrector continuation scan of an amortized metric
# ----------------------------------------------------------------------------


def continuation_scan(
    model: Any,
    data: Any,
    path: Sequence[Sequence[float]] | np.ndarray,
    *,
    sigma_tol: float = 2e-2,
    corrector_steps: int = 10,
    test: Any | None = None,
    keep_models: bool = False,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Predictor-corrector scan of a :class:`ConditionalPhiNetworkMetric` along ``path``.

    At each moduli point ``p_k``:
      1. **Predictor**: evaluate the held-out ``sigma`` of (a) the amortized model zero-shot and
         (b) the previous step's corrected weights (classic natural-parameter continuation), and
         take the better one.
      2. **Corrector**: if ``sigma_pred > sigma_tol``, run ``corrector_steps`` L-BFGS iterations
         at fixed ``p_k`` (:func:`adapt_to_moduli`).

    Returns one record per point: ``p, sigma_amortized, sigma_previous, predictor, sigma_pred,
    sigma_corrected, corrected, time`` (+ ``model`` when ``keep_models``).
    """
    from .amortized import adapt_to_moduli, task_diagnostics

    eval_data = test if test is not None else data
    prev = None
    out = []
    for p in np.asarray(path, dtype=float):
        t0 = time.perf_counter()
        task_eval = eval_data.make_task(p)
        s_am = task_diagnostics(model, task_eval)["sigma"]
        s_prev = task_diagnostics(prev, task_eval)["sigma"] if prev is not None else np.inf
        base, which, s_pred = (prev, "previous", s_prev) if s_prev < s_am else (model, "amortized", s_am)
        corrected = False
        cur = base
        s_corr = s_pred
        if s_pred > sigma_tol and corrector_steps > 0:
            cur, rep = adapt_to_moduli(base, data, p, steps=corrector_steps, test=eval_data)
            s_corr = rep["sigma_adapted"]
            corrected = True
        prev = cur if corrected else (copy.deepcopy(base) if base is not prev else prev)
        rec = dict(
            p=p.tolist(),
            sigma_amortized=float(s_am),
            sigma_previous=float(s_prev),
            predictor=which,
            sigma_pred=float(s_pred),
            sigma_corrected=float(s_corr),
            corrected=corrected,
            time=time.perf_counter() - t0,
        )
        if keep_models:
            rec["model"] = prev
        if verbose:
            print(
                f"  [continuation p={np.round(p, 4).tolist()}] pred({which})={s_pred:.4e} -> {s_corr:.4e}",
                flush=True,
            )
        out.append(rec)
    return out
