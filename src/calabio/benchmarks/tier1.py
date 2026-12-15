"""Tier-1 benchmarks: GPU-scale reproductions of published numerical Calabi-Yau results.

These train neural metrics and assemble large Galerkin problems, so they are marked
``requires_gpu`` and run in the nightly / release workflow (pass ``allow_cpu=True`` via
``calabio-bench run --tier 1 --allow-cpu`` to force them on CPU; expect hours).

Reference values come from :mod:`calabio.benchmarks.references`; the detailed protocol behind
each number is in ``docs/reports/literature_benchmark_report.md``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .core import BenchContext, Check, register
from .references import (
    BBDO_QUINTIC_LAMBDA1,
    CYJAX_QUINTIC_K6_SIGMA,
    CYMETRIC_QUINTIC_PHI_SIGMA,
    CYMYC_P533_DDC_SIGMA,
    EXACT,
    HN_OPTIMAL_SIGMA,
)
from .tier0 import sigma_energy_with_errors


def _train_phinet(ctx: BenchContext, cy: Any, n_train: int, n_test: int, seed_offset: int, *, hidden: int = 64,
                  adam_epochs: int = 60, lbfgs_steps: int = 80) -> dict[str, Any]:
    from calabio.geometry import make_points, pullback
    from calabio.metrics import NeuralMetricDataset, PhiNetworkMetric, export_neural_metric, train_neural_metric

    dev = ctx.device
    tr = make_points(cy, "auto", n_train, np.random.default_rng(ctx.seed + seed_offset))
    te = make_points(cy, "auto", n_test, np.random.default_rng(ctx.seed + seed_offset + 1))
    torch.manual_seed(ctx.seed)
    model = PhiNetworkMetric(cy, hidden=hidden, depth=3, activation="square", device=dev)
    ds_tr = NeuralMetricDataset(cy, tr, [1.0], device=dev)
    ds_te = NeuralMetricDataset(cy, te, [1.0], device=dev)
    train_neural_metric(
        model, ds_tr, ds_te, cy,
        adam_epochs=adam_epochs, batch_size=2048, lr=3e-3, adam_fp32=True,
        lbfgs_steps=lbfgs_steps, lbfgs_log_every=max(lbfgs_steps, 1), lbfgs_chunk=4096,
        loss_kind="l2", seed=ctx.seed, verbose=False,
    )

    def metric_fn(Z: np.ndarray, J: np.ndarray) -> np.ndarray:
        return export_neural_metric(model, cy, [1.0], {"Z": Z, "J": J, "w": np.ones(len(Z))}, chunk=2048, device=dev)

    g_te = export_neural_metric(model, cy, [1.0], te, chunk=2048, device=dev)
    g_fs = pullback(cy.fs_G(te["Z"], [1.0]), te["J"])
    return {
        "model": model,
        "metric_fn": metric_fn,
        "test_points": te,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "n_train": int(len(tr["w"])),
        "fit": sigma_energy_with_errors(g_te, te),
        "fs": sigma_energy_with_errors(g_fs, te),
    }


def _quintic_phinet(ctx: BenchContext) -> dict[str, Any]:
    if "quintic_phinet" not in ctx.cache:
        from calabio.geometry import fermat_quintic

        ctx.cache["quintic_phinet"] = _train_phinet(
            ctx, fermat_quintic(0.0), ctx.size(4000, 1000), ctx.size(5000, 1000), 100,
            adam_epochs=ctx.size(60, 10), lbfgs_steps=ctx.size(80, 10),
        )
    return ctx.cache["quintic_phinet"]


@register(
    "fermat_quintic_phinet",
    tier=1,
    description="PhiNetworkMetric 3x64 (square activation) on the Fermat quintic vs cymetric (Phi, 3x64 GELU) and CYJAX (k=6).",
    checks=[
        Check("sigma", CYMETRIC_QUINTIC_PHI_SIGMA.value * 1.5, "le", source=CYMETRIC_QUINTIC_PHI_SIGMA.source),
        Check("sigma", CYJAX_QUINTIC_K6_SIGMA.value, "le", source=CYJAX_QUINTIC_K6_SIGMA.source),
        Check("kahler_error", 1e-5, "le", source="exact Kahler class (finite-difference floor)"),
        Check("chi_gb", -200.0, "sigma", 3.0, EXACT, err_metric="chi_gb_err"),
    ],
    regression={"sigma": ("lower", 0.15), "ricci_reduction_vs_fs": ("lower", 0.25)},
    tags=("literature", "metrics", "neural"),
    requires_gpu=True,
    references={
        "cymetric_phi_sigma": CYMETRIC_QUINTIC_PHI_SIGMA.value,
        "cyjax_k6_sigma": CYJAX_QUINTIC_K6_SIGMA.value,
        "calabio_v0.6_report_sigma": 0.00998,
    },
)
def fermat_quintic_phinet(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import fermat_quintic, pullback
    from calabio.metrics import verify_metric

    run = _quintic_phinet(ctx)
    fq = fermat_quintic(0.0)
    te = run["test_points"]
    n_ver = ctx.size(1500, 200)
    v = verify_metric(fq, te, [1.0], run["metric_fn"], n_points=n_ver, seed=0)
    v_fs = verify_metric(fq, te, [1.0], lambda Z, J: pullback(fq.fs_G(Z, [1.0]), J), n_points=n_ver, seed=0,
                         check_patches=False)
    return {
        "sigma": run["fit"]["sigma"],
        "sigma_err": run["fit"]["sigma_err"],
        "log10_E": float(np.log10(run["fit"]["E"])),
        "sigma_fs": run["fs"]["sigma"],
        "ricci_reduction_vs_fs": float(v["ricci_scalar_measure"] / v_fs["ricci_scalar_measure"]),
        "kahler_error": float(v["kahler_error"]),
        "patch_error": float(v["patch_error"]),
        "chi_gb": float(v["chi_gb"]),
        "chi_gb_err": float(v["chi_gb_err"]),
        "n_params": run["n_params"],
        "n_train": run["n_train"],
    }


@register(
    "fermat_quintic_kk_spectrum",
    tier=1,
    description="Scalar KK spectrum on the learned Fermat quintic metric (ProductBasis J=2): zero mode and first 20-plet vs Braun-Brelidze-Douglas-Ovrut.",
    checks=[
        Check("lambda_0", 1e-8, "le", source=EXACT),
        Check("lambda_1_mean", BBDO_QUINTIC_LAMBDA1.value, "sigma", 3.0, BBDO_QUINTIC_LAMBDA1.source,
              err_metric="lambda_1_spread", ref_err=BBDO_QUINTIC_LAMBDA1.err),
        Check("gap_ratio", 1.3, "ge", source="20-plet separated from the next level"),
    ],
    regression={"lambda_1_spread": ("lower", 0.5)},
    tags=("literature", "spectra"),
    requires_gpu=True,
    references={"bbdo_lambda1": BBDO_QUINTIC_LAMBDA1.value, "bbdo_lambda1_err": BBDO_QUINTIC_LAMBDA1.err},
)
def fermat_quintic_kk_spectrum(ctx: BenchContext) -> dict[str, Any]:
    from calabio.bases import ProductBasis
    from calabio.geometry import fermat_quintic, make_points
    from calabio.metrics import export_neural_metric
    from calabio.operators import Geometry, laplacian_matrices, spectrum

    run = _quintic_phinet(ctx)
    fq = fermat_quintic(0.0)
    pts = make_points(fq, "auto", ctx.size(8000, 1500), np.random.default_rng(ctx.seed + 500))
    g = export_neural_metric(run["model"], fq, [1.0], pts, chunk=2048, device=ctx.device)
    geo = Geometry(fq, pts, g, [1.0], device=ctx.device)
    E, O = laplacian_matrices(geo, ProductBasis(fq, [0], [[0], [1], [2]]), chunk=2000, device=ctx.device)
    lam, _, _ = spectrum(E, O, device=ctx.device)
    m20 = lam[1:21]
    return {
        "lambda_0": float(abs(lam[0])),
        "lambda_1_mean": float(np.mean(m20)),
        "lambda_1_spread": float(np.std(m20)),
        "lambda_21": float(lam[21]),
        "gap_ratio": float(lam[21] / np.mean(m20)),
        "basis_dim": int(len(lam)),
        "n_points": int(len(pts["w"])),
    }


@register(
    "fermat_quintic_optimal_algebraic_k3",
    tier=1,
    description="Headrick-Nassar optimal degree-3 algebraic metric (1225 real parameters, no symmetry reduction) vs published sigma = 0.0300.",
    checks=[Check("sigma_test", HN_OPTIMAL_SIGMA[3].value, "rel", 0.08, HN_OPTIMAL_SIGMA[3].source)],
    regression={"sigma_test": ("lower", 0.05)},
    tags=("literature", "metrics"),
    requires_gpu=True,
)
def fermat_quintic_optimal_algebraic_k3(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import fermat_quintic, make_points
    from calabio.metrics import fit_optimal_algebraic_metric

    fq = fermat_quintic(0.0)
    tr = make_points(fq, "auto", ctx.size(3200, 800), np.random.default_rng(ctx.seed + 100))
    te = make_points(fq, "auto", ctx.size(1000, 400), np.random.default_rng(ctx.seed + 101))
    rec, _, _ = fit_optimal_algebraic_metric(fq, 3, tr, te, device=ctx.device, lbfgs_steps=ctx.size(140, 20))
    return {
        "sigma_test": rec["optimal_algebraic"]["sigma_test"],
        "log10_E_test": rec["optimal_algebraic"]["log10_E_test"],
        "sigma_donaldson_test": rec["donaldson"]["sigma_test"],
        "time_s": rec["optimal_algebraic"]["total_time_s"],
    }


@register(
    "cymyc_p5_33_mirror",
    tier=1,
    description="PhiNetworkMetric 3x64 on the cymyc P5[3,3] mirror at psi = 0.05 (near-singular) vs cymyc's ddc ansatz.",
    checks=[
        Check("sigma", CYMYC_P533_DDC_SIGMA.value, "sigma", 3.0, CYMYC_P533_DDC_SIGMA.source,
              err_metric="sigma_err", ref_err=CYMYC_P533_DDC_SIGMA.err),
        Check("kahler_error", 1e-5, "le", source="exact Kahler class"),
    ],
    regression={"sigma": ("lower", 0.15)},
    tags=("literature", "metrics", "neural"),
    requires_gpu=True,
    references={"cymyc_ddc_sigma": CYMYC_P533_DDC_SIGMA.value, "calabio_v0.6_report_sigma": 0.00721},
)
def cymyc_p5_33_mirror(ctx: BenchContext) -> dict[str, Any]:
    from calabio.geometry import p5_33_mirror
    from calabio.metrics import verify_metric

    cy = p5_33_mirror(0.05)
    run = _train_phinet(ctx, cy, ctx.size(20000, 1000), ctx.size(4000, 800), 400,
                        adam_epochs=ctx.size(60, 10), lbfgs_steps=ctx.size(80, 10))
    v = verify_metric(cy, run["test_points"], [1.0], run["metric_fn"], n_points=ctx.size(1500, 200), seed=0)
    return {
        "sigma": run["fit"]["sigma"],
        "sigma_err": run["fit"]["sigma_err"],
        "sigma_fs": run["fs"]["sigma"],
        "kahler_error": float(v["kahler_error"]),
        "chi_gb": float(v["chi_gb"]),
        "chi_gb_err": float(v["chi_gb_err"]),
        "n_train": run["n_train"],
    }
