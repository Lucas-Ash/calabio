#!/usr/bin/env python
"""Importance-sampled Monte Carlo test of the exact residue formula for the bicubic SU(3) monad ``27^3`` couplings.

The integral is ``lambda_IJK = -i int_X Omega_123 Omega_V eps_{abc} eps^{xyz} nu_I nu_J nu_K dm``, with ``m``
the coordinate measure and ``Omega_V`` the volume form of ``V`` (:func:`calabio.bundles.monad_fiber_volume`).
The ``(0,1)`` representatives grow like ``dist^{-2}`` towards the common zeros of the monad map (which lie
off ``X``), so the integrand peaks like ``dist^{-7}`` at the points of ``X`` closest to them and those
regions dominate ``lambda``. Uniform Monte Carlo is then extremely heavy-tailed (it never converges in
practice). This script uses a deterministic mixture:

* a fraction of the points from the uniform Crofton sampler (density ``Drho``);
* the rest from multi-scale Gaussian clouds in holomorphic graph charts centred at the projection onto
  ``X`` of every zero (:mod:`calabio.geometry.local_charts`), widths from the zero's distance ``delta``
  up to ``--sigma-max``;

with weights ``1 / p_mix``, ``p_mix = a_0 Drho + sum_k a_k p_k`` evaluated exactly at every point. It
accumulates the full tensor per batch and reports

* ``kappa = <lambda_res, lambda_MC> / ||lambda_res||^2`` with its batch-means standard error,
* the residual ``||lambda_MC - kappa lambda_res|| / ||lambda_MC||`` against the noise level
  ``||SE(lambda_MC)|| / ||lambda_MC||`` (consistency means residual ~ noise),
* projections on random symmetric tensors orthogonal to ``lambda_res`` (z-scores ~ N(0, 1)),
* the largest single-point share of each batch and where that point sits.

The local allocation is adapted after a pilot batch (points per chart proportional to its share of
``sum |contribution|``, 30% kept uniform); ``--no-adapt`` keeps equal allocation. ``--uniform`` switches the
local clouds off (the plain estimator, for comparison).

Output: ``data/benchmarks/pheno/monad_residue_validation.json``.
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calabio.bundles import monad_map_zeros, monad_representatives, monad_residue_yukawa
from calabio.bundles.definitions import bicubic_su3_monad
from calabio.geometry.catalog import bicubic
from calabio.geometry.local_charts import HypersurfaceGraphChart, MultiScaleGaussian, chart_density, sampler_density
from calabio.geometry.sampling import SAMPLERS, make_points

ROOT = Path(__file__).resolve().parents[1]


def _portable(p: Path) -> str:
    """Repository-relative path for the JSON record (keeps committed results machine-independent)."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _eps_pairs() -> tuple[np.ndarray, np.ndarray]:
    e = np.zeros((3, 3, 3))
    for p in permutations(range(3)):
        e[p] = np.linalg.det(np.eye(3)[list(p)])
    E = np.einsum("abc,xyz->xaybzc", e, e).reshape(9, 9, 9)  # (form x, fiber a) pairs
    return E, np.argwhere(np.abs(E) > 0)


E9, NZ = _eps_pairs()


def accumulate(nu: np.ndarray, pref: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """``sum_n pref_n eps eps nu_I nu_J nu_K`` as a full ``(h, h, h)`` tensor."""
    h = nu.shape[3]
    out = np.zeros((h, h, h), dtype=np.complex128)
    for a in range(0, len(nu), chunk):
        N = nu[a : a + chunk].reshape(-1, 9, h)
        p = pref[a : a + chunk]
        for i, j, l in NZ:
            A = (N[:, i] * p[:, None])[:, :, None] * N[:, j][:, None, :]
            out += E9[i, j, l] * np.tensordot(A, N[:, l], axes=([0], [0]))
    return out


def point_projections(nu: np.ndarray, pref: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Per-point ``pref_n <T, D_n>`` (for outlier diagnostics)."""
    h = nu.shape[3]
    N = nu.reshape(-1, 9, h)
    A = np.einsum("nai,ijk->najk", N, T.conj())
    B = np.einsum("nbj,najk->nabk", N, A)
    C = np.einsum("nck,nabk->nabc", N, B)
    return pref * sum(E9[i, j, l] * C[:, i, j, l] for i, j, l in NZ)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--n-uniform", type=int, default=3000, help="uniform sampler draws per batch (3 points each)")
    ap.add_argument("--n-local", type=int, default=300, help="mean points per zero chart per batch")
    ap.add_argument("--min-scale", type=float, default=0.5, help="smallest local width in units of the zero distance")
    ap.add_argument("--no-adapt", action="store_true",
                    help="keep equal allocation over the zero charts (default: re-allocate after a pilot batch)")
    ap.add_argument("--sigma-max", type=float, default=0.4, help="widest local Gaussian (affine chart units)")
    ap.add_argument("--uniform", action="store_true", help="no local clouds (plain |Omega|^2 Monte Carlo)")
    ap.add_argument("--n-null", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cy-seed", type=int, default=6, help="bicubic complex structure (catalog default 6)")
    ap.add_argument("--map-seed", type=int, default=0, help="monad map coefficients")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/pheno/monad_residue_validation.json")
    args = ap.parse_args()
    if args.quick:
        args.batches, args.n_uniform, args.n_local = 3, 200, 20
    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"[{time.perf_counter() - t0:7.0f}s] {msg}", flush=True)

    cy = bicubic(seed=args.cy_seed)
    mon = bicubic_su3_monad(cy, seed=args.map_seed)
    rng = np.random.default_rng(args.seed)
    pts0 = make_points(cy, "auto", 200, rng, holomorphic=True)
    coker = monad_representatives(mon, pts0["Z"], pts0["J"], device="cpu")["coker_data"]
    lam = monad_residue_yukawa(mon, coker)["lambda"]
    h = lam.shape[0]
    nrm2 = float(np.vdot(lam, lam).real)
    _, mix = SAMPLERS["auto"](cy, 64, rng)

    charts: list[HypersurfaceGraphChart] = []
    clouds: list[MultiScaleGaussian] = []
    zeros = monad_map_zeros(mon, seed=args.map_seed)
    if not args.uniform:
        for x in zeros["Z"]:
            ch = HypersurfaceGraphChart(cy, x)
            charts.append(ch)
            clouds.append(MultiScaleGaussian.geometric(args.min_scale * ch.delta, max(args.sigma_max, ch.delta)))
    deltas = np.array([c.delta for c in charts])
    log(f"h = {h}, {zeros['n_zeros']}/{zeros['expected']} zeros"
        + (f", chart distances {deltas.min():.3f}..{deltas.max():.3f}" if len(charts) else ", uniform only"))

    # random symmetric null tensors orthogonal to lambda_res, same norm
    perms = list(permutations(range(3)))
    nulls: list[np.ndarray] = []
    for _ in range(args.n_null):
        R = rng.normal(size=(h, h, h)) + 1j * rng.normal(size=(h, h, h))
        R = sum(np.transpose(R, p) for p in perms) / 6.0
        for Q in [lam] + nulls:
            R = R - np.vdot(Q, R) / np.vdot(Q, Q) * Q
        nulls.append(R * np.sqrt(nrm2) / np.linalg.norm(R))

    batches, diag = [], []
    n_points = 0
    alloc = np.full(len(charts), args.n_local, dtype=int)  # points per chart (adapted after the pilot batch)
    for b in range(args.batches):
        Zs, src = [], []
        pu = make_points(cy, "auto", args.n_uniform, rng)
        n_batch = len(pu["Z"]) + int(alloc.sum())  # deterministic mixture: a_k = N_k / N
        a0, ak = len(pu["Z"]) / n_batch, alloc / n_batch
        n_points += n_batch
        Zs.append(pu["Z"])
        src.append(np.full(len(pu["Z"]), -1))
        n_fail = 0
        for k, (ch, q) in enumerate(zip(charts, clouds)):
            W, ok = ch.sample_points(q.sample(int(alloc[k]), rng))
            n_fail += int((~ok).sum())
            Zs.append(W[ok])
            src.append(np.full(int(ok.sum()), k))
        Z, source = np.concatenate(Zs), np.concatenate(src)
        Zn, J, _dpb2, Om = cy.residue_data(Z, holomorphic=True)
        pmix = a0 * sampler_density(cy, Zn, J, mix)
        for k, (ch, q) in enumerate(zip(charts, clouds)):
            pmix = pmix + ak[k] * chart_density(ch, q, Zn, J)
        rep = monad_representatives(mon, Zn, J, coker_data=coker, device="cpu")
        pref = -1j * Om * rep["fiber_volume"] / pmix / n_batch
        batches.append(accumulate(rep["nu0"], pref))
        pp = point_projections(rep["nu0"], pref, lam)
        top = int(np.argmax(np.abs(pp)))
        if b == 0 and len(charts) and not args.no_adapt:
            # allocation proportional to each chart's share of sum |contribution| (30% kept uniform)
            share = np.array([np.sum(np.abs(pp[source == k])) for k in range(len(charts))])
            share = share / share.sum()
            tot = args.n_local * len(charts)
            alloc = np.maximum(10, np.rint(tot * (0.3 / len(charts) + 0.7 * share))).astype(int)
            log(f"pilot batch: re-allocated local points, largest shares {np.round(np.sort(share)[::-1][:4], 3).tolist()}")
        if len(charts):
            rel = []
            for ch in charts:
                y, _ = ch.coords(Zn[top : top + 1])
                rel.append(float(np.linalg.norm(y)) / ch.delta)
            near_k = int(np.argmin(rel))
            near_rel = rel[near_k]
        else:
            near_k, near_rel = -1, float("nan")
        diag.append(dict(
            max_point_share=float(np.abs(pp[top]) / np.sum(np.abs(pp))),
            max_point_source=int(source[top]),
            max_point_nearest_chart=near_k,
            max_point_r_over_delta=near_rel,
            newton_failures=n_fail,
            uniform_share=float(np.sum(np.abs(pp[source < 0])) / np.sum(np.abs(pp))),
        ))
        L = np.asarray(batches)
        m = L.mean(0)
        kb = np.array([np.vdot(lam, x) / nrm2 for x in L])
        kappa = complex(kb.mean())
        if len(L) > 1:
            kse = float(kb.std(ddof=1) / np.sqrt(len(L)))
            noise = float(np.linalg.norm(L.std(0, ddof=1)) / np.sqrt(len(L)) / np.linalg.norm(m))
            resid = float(np.linalg.norm(m - kappa * lam) / np.linalg.norm(m))
            log(f"batch {b + 1}/{args.batches} ({n_points} points): |kappa| = {abs(kappa):.1f} +- {kse:.1f} "
                f"(z = {abs(kappa) / kse:.1f}), residual {resid:.3f} vs noise {noise:.3f}, "
                f"max point share {diag[-1]['max_point_share']:.3f}")

    L = np.asarray(batches)
    m = L.mean(0)
    nb = len(L)
    kb = np.array([np.vdot(lam, x) / nrm2 for x in L])
    kappa = complex(kb.mean())
    kse = float(kb.std(ddof=1) / np.sqrt(nb))
    null_b = np.array([[np.vdot(T, x) / nrm2 for T in nulls] for x in L])  # (nb, n_null)
    null_m = null_b.mean(0)
    null_se = null_b.std(0, ddof=1) / np.sqrt(nb)
    noise = float(np.linalg.norm(L.std(0, ddof=1)) / np.sqrt(nb) / np.linalg.norm(m))
    resid = float(np.linalg.norm(m - kappa * lam) / np.linalg.norm(m))
    cosine = float(abs(np.vdot(lam, m)) / (np.sqrt(nrm2) * np.linalg.norm(m)))
    # largest independent entries (I <= J <= K) of lambda_res against lambda_MC / kappa (with batch SE)
    se_t = L.std(0, ddof=1) / np.sqrt(nb)
    iu = np.array([(i, j, k) for i in range(h) for j in range(i, h) for k in range(j, h)])
    vals = lam[iu[:, 0], iu[:, 1], iu[:, 2]]
    top = iu[np.argsort(-np.abs(vals))[:300]]
    entries = dict(
        index=top.tolist(),
        res_re=lam[top[:, 0], top[:, 1], top[:, 2]].real.tolist(),
        res_im=lam[top[:, 0], top[:, 1], top[:, 2]].imag.tolist(),
        mc_re=(m[top[:, 0], top[:, 1], top[:, 2]] / kappa).real.tolist(),
        mc_im=(m[top[:, 0], top[:, 1], top[:, 2]] / kappa).imag.tolist(),
        mc_se=(se_t[top[:, 0], top[:, 1], top[:, 2]] / abs(kappa)).tolist(),
    )
    running = [complex(np.mean(kb[: i + 1])) for i in range(nb)]
    out: dict[str, Any] = dict(
        config={k: (_portable(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        method="uniform" if args.uniform else "mixture importance sampling (uniform + multi-scale zero charts)",
        h=h,
        n_points=n_points,
        n_zero_charts=len(charts),
        zero_chart_delta=deltas.tolist(),
        uniform_fraction=float(a0),
        allocation=alloc.tolist(),
        kappa_re=kappa.real,
        kappa_im=kappa.imag,
        kappa_se=kse,
        significance=abs(kappa) / kse,
        kappa_batches_abs=np.abs(kb).tolist(),
        kappa_running_abs=[abs(x) for x in running],
        kappa_running_se=[float(np.std(kb[: i + 1], ddof=1) / np.sqrt(i + 1)) if i else float("nan") for i in range(nb)],
        entries=entries,
        null_z=(np.abs(null_m) / null_se).tolist(),
        null_over_res=(np.abs(null_m) / abs(kappa)).tolist(),
        residual_rel=resid,
        noise_rel=noise,
        cosine_similarity=cosine,
        batch_diagnostics=diag,
        time=time.perf_counter() - t0,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(f"kappa = {kappa:.4g} +- {kse:.3g} (z = {abs(kappa) / kse:.1f}); null z = {np.round(out['null_z'], 2).tolist()}; "
        f"residual {resid:.3f} vs noise {noise:.3f}; cosine {cosine:.4f}; wrote {args.out}")


if __name__ == "__main__":
    main()
