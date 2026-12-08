#!/usr/bin/env python3
"""Phase 1 GPU vs CPU benchmark on the tetraquadric metric optimization & Laplacian assembly."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from calabio.bases import TensorBasis
from calabio.geometry import make_points, pullback, tetraquadric
from calabio.metrics import Ansatz, MetricDataset, MetricModel, diagnostics, optimize, slope_zero_t
from calabio.operators import Geometry, laplacian_matrices, spectrum


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Phase 1 GPU speedup vs CPU.")
    ap.add_argument("--train-samples", type=int, default=12000, help="samples (x2 points)")
    ap.add_argument("--test-samples", type=int, default=4000, help="samples (x2 points)")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--Jlap", type=int, default=3)
    ap.add_argument("--skip-cpu", action="store_true", help="only run CUDA timing")
    args = ap.parse_args()

    cy = tetraquadric()
    rng = np.random.default_rng(0)
    train_pts = make_points(cy, "tetraquadric", args.train_samples, rng)
    test_pts = make_points(cy, "tetraquadric", args.test_samples, rng)
    t = slope_zero_t(1.0)
    ans = Ansatz(cy, [1, 3, 3, 1], [2, 2, 2, 2], train_pts)

    print(
        f"Benchmark: tetraquadric, train={len(train_pts['w'])} pts, test={len(test_pts['w'])} pts, "
        f"mixed N={ans.mixed.N}, factor={[p.N for p in ans.factor]}, max_iter={args.max_iter}"
    )
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")
        # Warm up CUDA context so setup timing excludes one-time driver init
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()

    devices = (["cuda"] if args.skip_cpu else ["cpu", "cuda"]) if torch.cuda.is_available() else ["cpu"]
    timings: dict[str, dict[str, float]] = {}

    for dev in devices:
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        tr = MetricDataset(ans, train_pts, device=dev)
        te = MetricDataset(ans, test_pts, device=dev)
        model = MetricModel(ans, device=dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_setup = time.perf_counter() - t0

        t1 = time.perf_counter()
        optimize(model, tr, te, t, cy, max_iter=args.max_iter, log_every=10, verbose=False)
        diag = diagnostics(model, te, t, cy)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_opt = time.perf_counter() - t1

        # Laplacian J=Jlap benchmark on train_pts with FS metric
        g_fs = pullback(cy.fs_G(train_pts["Z"], np.array(t)), train_pts["J"])
        basis = TensorBasis.functions(cy, args.Jlap)
        t2 = time.perf_counter()
        geo = Geometry(cy, train_pts, g_fs, t, device=dev if dev == "cuda" else None)
        E, O = laplacian_matrices(geo, basis, chunk=4000)
        lam, _, _ = spectrum(E, O, device=dev if dev == "cuda" else None)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_lap = time.perf_counter() - t2

        timings[dev] = dict(setup=t_setup, opt=t_opt, lap=t_lap, sigma=diag["sigma"], lam1=float(lam[1]))
        print(
            f"[{dev:4s}] setup={t_setup:6.2f}s  opt={t_opt:6.2f}s (sigma={diag['sigma']:.4f})  "
            f"lap(J={args.Jlap},B={basis.B})={t_lap:6.2f}s (lam1={lam[1]:.3f})"
        )

    if "cpu" in timings and "cuda" in timings:
        print(
            f"Speedup (CUDA vs CPU):  setup={timings['cpu']['setup']/timings['cuda']['setup']:.1f}x,  "
            f"opt={timings['cpu']['opt']/timings['cuda']['opt']:.1f}x,  "
            f"lap={timings['cpu']['lap']/timings['cuda']['lap']:.1f}x"
        )


if __name__ == "__main__":
    main()
