"""Adaptive importance sampling, mixture-weight optimization, and ESS diagnostics.

Near Kahler cone walls or complex-structure discriminants (e.g. conifolds), raw Crofton
weights ``w = 1 / (dpb2 * Drho)`` can develop heavy tails (low effective sample size).
This module provides:
  * :func:`ess_diagnostics` — Kish ESS, tail weight concentration, and discriminant spikes.
  * :func:`optimize_mixture_weights` — convex optimization of mixture probabilities across
    Crofton patterns or toric cones to maximize ESS without introducing bias.
  * :func:`tempered_resample` — exact unbiased systematic stratified importance resampling
    preserving topological volume integrals while eliminating extreme weight variance.
  * :func:`make_adaptive_toric_points` — two-stage pilot + optimized-mixture toric sampler.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .toric import ToricCY, make_toric_points


def ess_diagnostics(
    pts: dict[str, Any],
    *,
    warn_threshold: float = 0.1,
    emit_warning: bool = False,
) -> dict[str, Any]:
    """Compute effective sample size, weight tail concentration, and residue spike ratios."""
    w = np.asarray(pts["w"], dtype=float)
    n = len(w)
    ess = float(w.sum() ** 2 / ((w**2).sum() * n))
    w_mean = float(w.mean())
    w_max_ratio = float(w.max() / w_mean)

    k_top = max(1, int(np.ceil(0.01 * n)))
    top_mass = float(np.sort(w)[-k_top:].sum() / w.sum())

    dpb2 = np.asarray(pts["dpb2"], dtype=float)
    dpb2_spike_ratio = float(np.median(dpb2) / max(float(dpb2.min()), 1e-300))

    warn_msg: str | None = None
    if ess < warn_threshold:
        warn_msg = (
            f"Low effective sample size ESS={ess:.4f} < {warn_threshold:.2f} "
            f"(max_w/mean_w={w_max_ratio:.1f}, top-1% weight={100*top_mass:.1f}%). "
            "Consider adaptive mixture optimization or tempered_resample()."
        )
        if emit_warning:
            warnings.warn(warn_msg, UserWarning, stacklevel=2)

    return {
        "n": n,
        "ess": ess,
        "w_max_ratio": w_max_ratio,
        "top1pct_mass": top_mass,
        "dpb2_spike_ratio": dpb2_spike_ratio,
        "warning": warn_msg,
    }


def optimize_mixture_weights(
    component_densities: np.ndarray,
    pilot_weights: np.ndarray,
    dpb2: np.ndarray,
    *,
    min_prob: float = 1e-3,
    max_iter: int = 150,
    tol: float = 1e-7,
) -> np.ndarray:
    """Find optimal mixture weights ``pi`` on the simplex minimizing asymptotic ``|Omega|^2`` variance.

    Minimizes the convex functional
        ``J(pi) = sum_i w_pilot_i / (dpb2_i * sum_m pi_m R_{im})``
    via exact multiplicative-weights (EM / mirror-descent) updates, guaranteeing monotonic
    variance reduction and strictly positive simplex weights.
    """
    R = np.asarray(component_densities, dtype=float)  # (n, M)
    w0 = np.asarray(pilot_weights, dtype=float)
    w0 = w0 / w0.sum()
    dpb = np.asarray(dpb2, dtype=float)
    n, M = R.shape

    pi = np.full(M, 1.0 / M, dtype=float)
    prev_obj = float("inf")
    for _ in range(max_iter):
        mix_rho = np.maximum(R @ pi, 1e-300)  # (n,)
        inv_mix = 1.0 / (dpb * mix_rho)
        obj = float(np.sum(w0 * inv_mix))
        if abs(prev_obj - obj) / max(abs(obj), 1e-300) < tol:
            break
        prev_obj = obj
        # Negative gradient: -dJ/dpi_m = sum_i w0_i * R_{im} / (dpb_i * mix_rho_i^2)
        neg_grad = (w0 / (dpb * mix_rho**2)) @ R  # (M,)
        # Multiplicative update pi_m <- pi_m * sqrt(neg_grad_m) (fixed point satisfies KKT!)
        pi_new = pi * np.sqrt(np.maximum(neg_grad, 1e-300))
        pi_new = np.maximum(pi_new, min_prob)
        pi = pi_new / pi_new.sum()
    return pi


def tempered_resample(
    pts: dict[str, Any],
    n_out: int | None = None,
    rng: np.random.Generator | None = None,
    beta: float = 0.5,
) -> dict[str, Any]:
    """Unbiased systematic stratified importance resampling with tempering exponent ``beta in [0, 1]``.

    Draws ``n_out`` points with probability ``q_i propto w_i^beta`` and adjusts ``Drho`` by
    ``N * q_i`` so that ``E[det(g) / Drho_new] = E[det(g) / Drho] = kappa(t)`` remains strictly
    unbiased while dramatically boosting effective sample size (ESS -> 1 as ``beta -> 1``).
    """
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"beta must lie in [0, 1], got {beta}.")
    if rng is None:
        rng = np.random.default_rng(0)

    w = np.asarray(pts["w"], dtype=float)
    n_in = len(w)
    m = n_in if n_out is None else int(n_out)

    # Systematic stratified resampling (lower variance than multinomial)
    q = w**beta
    q = q / q.sum()
    cdf = np.cumsum(q)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / m)
    positions = u0 + np.arange(m, dtype=float) / m
    idx = np.searchsorted(cdf, positions)
    idx = np.clip(idx, 0, n_in - 1)

    # Exact unbiased adjustment of sampling density Drho
    factor = n_in * q[idx]
    out: dict[str, Any] = {}
    for k, v in pts.items():
        if isinstance(v, np.ndarray) and len(v) == n_in:
            out[k] = v[idx].copy()
        else:
            out[k] = v

    out["Drho"] = pts["Drho"][idx] * factor
    w_new = 1.0 / (out["dpb2"] * out["Drho"])
    w_new = w_new / w_new.mean()
    out["w"] = w_new
    out["ess"] = float(w_new.sum() ** 2 / (w_new**2).sum() / len(w_new))
    return out


def make_adaptive_toric_points(
    tcy: ToricCY,
    n_samples: int,
    rng: np.random.Generator | None = None,
    *,
    pilot_samples: int = 120,
    holomorphic: bool = False,
    resample_beta: float | None = None,
) -> dict[str, Any]:
    """Two-stage adaptive toric sampler: optimizes cone mixture weights on a pilot draw to boost ESS."""
    if rng is None:
        rng = np.random.default_rng(0)

    pilot = make_toric_points(
        tcy,
        pilot_samples,
        rng,
        holomorphic=False,
        return_component_densities=True,
    )
    opt_point_probs = optimize_mixture_weights(
        pilot["component_densities"], pilot["w"], pilot["dpb2"]
    )
    # Convert target point-level probabilities to sample-level cone counts (dividing by cone degree)
    degs = np.array(tcy.cone_degrees, dtype=float)
    cone_probs = opt_point_probs / degs
    cone_probs = cone_probs / cone_probs.sum()

    pts = make_toric_points(
        tcy,
        n_samples,
        rng,
        holomorphic=holomorphic,
        cone_probs=cone_probs,
    )
    pts["cone_probs"] = cone_probs
    if resample_beta is not None:
        pts = tempered_resample(pts, n_out=len(pts["w"]), rng=rng, beta=resample_beta)
    return pts
