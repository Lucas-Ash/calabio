#!/usr/bin/env python
"""Large-sample Monte Carlo test of the exact residue formula for the bicubic SU(3) monad ``27^3`` couplings.

The brute-force integral ``lambda_IJK = -i int Omega_123 eps(nu_I, nu_J, nu_K) / det g dvol`` is
heavy-tailed: at ``O(10^4)`` points its signal-to-noise ratio is below one. Its projections onto fixed
tensors, however, can be accumulated over millions of points in chunks. This script accumulates

* ``P_res = <lambda_res, lambda_MC>`` (gives ``kappa = P_res / ||lambda_res||^2``), and
* ``P_null,k = <T_k, lambda_MC>`` for random totally symmetric tensors ``T_k`` orthogonal to
  ``lambda_res`` and of the same norm,

with chunk-level (batch-means) standard errors. If ``lambda_MC = kappa lambda_res`` the null
projections are consistent with zero while ``|kappa|`` is significant.

Output: ``data/benchmarks/pheno/monad_residue_validation.json``.
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from calabio.bundles import monad_representatives, monad_residue_yukawa
from calabio.bundles.definitions import bicubic_su3_monad
from calabio.geometry.catalog import bicubic
from calabio.geometry.cicy import pullback
from calabio.geometry.sampling import make_points
from calabio.operators import Geometry

ROOT = Path(__file__).resolve().parents[1]


def _portable(p: Path) -> str:
    """Repository-relative path for the JSON record (keeps committed results machine-independent)."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _eps() -> np.ndarray:
    e = np.zeros((3, 3, 3))
    for p in permutations(range(3)):
        e[p] = np.linalg.det(np.eye(3)[list(p)])
    return e


def projections(nu: np.ndarray, pref: np.ndarray, T: np.ndarray, chunk: int = 1500) -> np.ndarray:
    """``sum_n pref_n <T_k, D_n>`` for tensors ``T (m, h, h, h)``; ``D_n,IJK = eps eps nu nu nu``."""
    E = np.einsum("abc,xyz->xaybzc", _eps(), _eps()).reshape(9, 9, 9)  # (mu a),(nu b),(rho c)
    nz = np.argwhere(np.abs(E) > 0)
    Tc = T.conj()
    out = np.zeros(len(T), dtype=np.complex128)
    for a in range(0, len(nu), chunk):
        N = nu[a : a + chunk].reshape(-1, 9, nu.shape[3])  # (n, 9, h)
        for k in range(len(T)):
            A = np.einsum("nai,ijk->najk", N, Tc[k])  # (n, 9, h, h)
            B = np.einsum("nbj,najk->nabk", N, A)  # (n, 9, 9, h)
            C = np.einsum("nck,nabk->nabc", N, B)  # (n, 9, 9, 9)
            s = sum(E[i, j, l] * C[:, i, j, l] for i, j, l in nz)
            out[k] += np.sum(pref[a : a + chunk] * s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--chunk-samples", type=int, default=16000, help="sampler draws per chunk (3 points each)")
    ap.add_argument("--n-null", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/pheno/monad_residue_validation.json")
    args = ap.parse_args()
    if args.quick:
        args.chunks, args.chunk_samples = 4, 400
    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    cy = bicubic()
    mon = bicubic_su3_monad(cy)
    rng = np.random.default_rng(args.seed)
    pts0 = make_points(cy, "auto", 200, rng, holomorphic=True)
    coker = monad_representatives(mon, pts0["Z"], pts0["J"], device="cpu")["coker_data"]
    lam = monad_residue_yukawa(mon, coker)["lambda"]
    h = lam.shape[0]
    nrm = np.linalg.norm(lam)
    # random symmetric null tensors orthogonal to lambda_res, same norm
    perms = list(permutations(range(3)))
    nulls = []
    for _ in range(args.n_null):
        R = rng.normal(size=(h, h, h)) + 1j * rng.normal(size=(h, h, h))
        R = sum(np.transpose(R, p) for p in perms) / 6.0
        for Q in [lam] + nulls:
            R = R - np.vdot(Q, R) / np.vdot(Q, Q) * Q
        nulls.append(R * nrm / np.linalg.norm(R))
    T = np.stack([lam] + nulls)

    t_one = np.array([1.0, 1.0])
    per_chunk, vsum = [], []
    for c in range(args.chunks):
        pts = make_points(cy, "auto", args.chunk_samples, rng, holomorphic=True)
        nu = monad_representatives(mon, pts["Z"], pts["J"], coker_data=coker, device="cpu")["nu0"]
        geo = Geometry(cy, pts, pullback(cy.fs_G(pts["Z"], t_one), pts["J"]), t_one)
        pref = -1j * geo.v * geo.Omega / geo.detg
        per_chunk.append(projections(nu, pref, T))
        vsum.append(float(geo.v.sum()))
        if (c + 1) % max(args.chunks // 8, 1) == 0 or c == args.chunks - 1:
            P = np.asarray(per_chunk) / np.asarray(vsum)[:, None]  # per-chunk estimates
            m = P.mean(0)
            se = P.std(0, ddof=1) / np.sqrt(len(P)) if len(P) > 1 else np.full(len(m), np.nan)
            kappa = m[0] / nrm**2
            print(f"[{time.perf_counter() - t0:6.0f}s] {c + 1} chunks ({(c + 1) * 3 * args.chunk_samples} points): "
                  f"|kappa| = {abs(kappa):.3f}, significance {abs(m[0]) / se[0]:.2f}, null z = "
                  + ", ".join(f"{abs(m[k]) / se[k]:.2f}" for k in range(1, len(m))), flush=True)
    P = np.asarray(per_chunk) / np.asarray(vsum)[:, None]
    m = P.mean(0)
    se = P.std(0, ddof=1) / np.sqrt(len(P))
    out = dict(
        config={k: (_portable(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        n_points=int(3 * args.chunks * args.chunk_samples),
        kappa_re=float(np.real(m[0] / nrm**2)),
        kappa_im=float(np.imag(m[0] / nrm**2)),
        kappa_se=float(se[0] / nrm**2),
        significance=float(abs(m[0]) / se[0]),
        null_z=[float(abs(m[k]) / se[k]) for k in range(1, len(m))],
        null_over_res=[float(abs(m[k]) / abs(m[0])) for k in range(1, len(m))],
        time=time.perf_counter() - t0,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
