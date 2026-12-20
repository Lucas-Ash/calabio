#!/usr/bin/env python
"""Ricci-flat metrics on the Dwork quintic approaching the conifold point psi -> 1.

Walks psi toward 1 (warm-starting each fit from the previous psi: natural continuation), trains a
throat-feature phi-network (:class:`calabio.metrics.conifold.ThroatFeatureMap`) on uniform Crofton
points plus throat collocation points, and measures

* the held-out bulk ``sigma`` and the throat collocation error ``sigma_throat``,
* the curvature ``|Rm|`` at the tip of the vanishing ``S^3`` (median over the held-out throat points
  with the smallest normal coordinate ``s``) for the learned metric and for Fubini-Study,
* ``|Ric| / |Rm|`` at the tip (zero for an exactly Ricci-flat metric),
* radial profiles ``|Rm|(s)`` through a throat.

Predicted tip scalings (fixed Kahler class): Fubini-Study ``|Rm| ∝ (1 - psi)^{-1}``, Ricci-flat
(Stenzel deformed-conifold tip) ``|Rm| ∝ (1 - psi)^{-2/3}``.

Usage::

    python scripts/study_conifold_metric.py --out data/benchmarks/conifold/conifold_scan.json
    python scripts/study_conifold_metric.py --quick           # ~5 min smoke run
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from calabio.geometry.catalog import fermat_quintic
from calabio.geometry.sampling import make_points
from calabio.metrics.conifold import (
    ThroatFeatureMap,
    conifold_diagnostics,
    dwork_conifold_nodes,
    sample_throat_points,
    train_conifold_metric,
)
from calabio.metrics.neural import PhiNetworkMetric
from calabio.metrics.trainer import NeuralMetricDataset
from calabio.metrics.verify import riemann_invariants

ROOT = Path(__file__).resolve().parents[1]


def _fit_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    A = np.stack([np.log(x), np.ones_like(x)], 1)
    coef, res, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    n = len(x)
    if n > 2:
        s2 = float(np.sum((A @ coef - np.log(y)) ** 2)) / (n - 2)
        err = float(np.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0]))
    else:
        err = float("nan")
    return float(coef[0]), err


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psi", type=float, nargs="+", default=[0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--samples", type=int, default=2000, help="Crofton lines (5 points each) for training")
    ap.add_argument("--test-samples", type=int, default=600)
    ap.add_argument("--throat-points", type=int, default=2000)
    ap.add_argument("--throat-test-points", type=int, default=1000)
    ap.add_argument("--throat-weight", type=float, default=0.3)
    ap.add_argument("--adam-epochs", type=int, default=40, help="epochs at the first psi")
    ap.add_argument("--adam-epochs-warm", type=int, default=15, help="epochs at later (warm-started) psi")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lbfgs-steps", type=int, default=200)
    ap.add_argument("--lbfgs-points", type=int, default=8000)
    ap.add_argument("--tip-points", type=int, default=24)
    ap.add_argument("--profile-points", type=int, default=160)
    ap.add_argument("--no-warm-start", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/conifold/conifold_scan.json")
    ap.add_argument("--save-models", type=Path, default=None, help="directory for per-psi state dicts")
    args = ap.parse_args()
    if args.quick:
        args.psi = [0.95, 0.99]
        args.samples, args.test_samples, args.throat_points, args.throat_test_points = 600, 300, 800, 400
        args.adam_epochs, args.adam_epochs_warm, args.lbfgs_steps, args.lbfgs_points = 10, 5, 30, 3000
        args.tip_points, args.profile_points = 12, 40
    if args.threads:
        torch.set_num_threads(args.threads)

    nodes = dwork_conifold_nodes()
    records = []
    model = None
    t_all = time.perf_counter()
    for k, psi in enumerate(args.psi):
        t0 = time.perf_counter()
        fq = fermat_quintic(psi)
        rng = np.random.default_rng(1000 + k)
        tr_pts = make_points(fq, "auto", args.samples, rng)
        te_pts = make_points(fq, "auto", args.test_samples, rng)
        th_pts = sample_throat_points(fq, nodes, args.throat_points, rng=rng)
        tt_pts = sample_throat_points(fq, nodes, args.throat_test_points, rng=rng)
        tr = NeuralMetricDataset(fq, tr_pts, [1.0], device="cpu")
        te = NeuralMetricDataset(fq, te_pts, [1.0], device="cpu")
        th = NeuralMetricDataset(fq, th_pts, [1.0], device="cpu")
        tt = NeuralMetricDataset(fq, tt_pts, [1.0], device="cpu")

        new = PhiNetworkMetric(fq, hidden=args.hidden, depth=args.depth, features=ThroatFeatureMap(fq))
        if model is not None and not args.no_warm_start:
            # same architecture; the feature buffers (defining polynomial) are psi-specific
            state = {k2: v for k2, v in model.state_dict().items() if k2.startswith("mlp.")}
            new.load_state_dict(state, strict=False)
        model = new
        epochs = args.adam_epochs if (k == 0 or args.no_warm_start) else args.adam_epochs_warm
        print(f"psi = {psi}: training ({epochs} Adam epochs + {args.lbfgs_steps} L-BFGS)", flush=True)
        hist = train_conifold_metric(
            model,
            tr,
            te,
            fq,
            th,
            tt,
            throat_weight=args.throat_weight,
            adam_epochs=epochs,
            lr=args.lr,
            lbfgs_steps=args.lbfgs_steps,
            lbfgs_points=args.lbfgs_points,
            log_every=max(epochs // 3, 1),
        )
        diag = conifold_diagnostics(model, te, tt, fq)

        # curvature at the tip of the vanishing S^3 and along the throat
        fs = PhiNetworkMetric(fq, hidden=8, depth=1)
        torch.nn.init.zeros_(fs.mlp.out_proj.weight)
        order = np.argsort(tt_pts["s"])
        tip = order[: args.tip_points]
        ri_cy = riemann_invariants(fq, tt_pts["Z"][tip], [1.0], model)
        ri_fs = riemann_invariants(fq, tt_pts["Z"][tip], [1.0], fs)
        prof = order[np.linspace(0, len(order) - 1, args.profile_points).astype(int)]
        pr_cy = riemann_invariants(fq, tt_pts["Z"][prof], [1.0], model)
        pr_fs = riemann_invariants(fq, tt_pts["Z"][prof], [1.0], fs)
        # bulk curvature for scale: uniform test points
        bulk = np.random.default_rng(7).choice(len(te_pts["w"]), size=min(200, len(te_pts["w"])), replace=False)
        bk_cy = riemann_invariants(fq, te_pts["Z"][bulk], [1.0], model)

        rec = dict(
            psi=psi,
            one_minus_psi=1.0 - psi,
            n_train=int(tr.n),
            n_throat=int(th.n),
            sigma=diag["sigma"],
            sigma_FS=diag["sigma_FS"],
            sigma_throat=diag["sigma_throat"],
            sigma_throat_FS=diag["sigma_throat_FS"],
            log_eta_throat_rms=diag["log_eta_throat_rms"],
            volume_mc=diag["volume_mc"],
            min_eig_ratio=diag["min_eig_ratio"],
            s_tip=float(np.median(tt_pts["s"][tip])),
            rm_tip_cy=float(np.median(ri_cy["riemann_norm"])),
            rm_tip_fs=float(np.median(ri_fs["riemann_norm"])),
            ric_over_rm_tip=float(np.median(ri_cy["ricci_norm"] / ri_cy["riemann_norm"])),
            ric_over_rm_tip_fs=float(np.median(ri_fs["ricci_norm"] / ri_fs["riemann_norm"])),
            rm_bulk_cy_median=float(np.median(bk_cy["riemann_norm"])),
            ric_over_rm_bulk=float(np.median(bk_cy["ricci_norm"] / bk_cy["riemann_norm"])),
            profile_s=tt_pts["s"][prof].tolist(),
            profile_rm_cy=pr_cy["riemann_norm"].tolist(),
            profile_rm_fs=pr_fs["riemann_norm"].tolist(),
            profile_ric_cy=pr_cy["ricci_norm"].tolist(),
            history=[{kk: vv for kk, vv in h.items() if isinstance(vv, (int, float, str))} for h in hist],
            time=time.perf_counter() - t0,
        )
        records.append(rec)
        print(
            f"psi = {psi}: sigma {rec['sigma']:.4f} (FS {rec['sigma_FS']:.3f}), sigma_throat "
            f"{rec['sigma_throat']:.4f} (FS {rec['sigma_throat_FS']:.3f}), s_tip {rec['s_tip']:.3e}, "
            f"|Rm|_tip CY {rec['rm_tip_cy']:.1f} FS {rec['rm_tip_fs']:.1f}, |Ric|/|Rm| tip "
            f"{rec['ric_over_rm_tip']:.3f}, {rec['time']:.0f}s",
            flush=True,
        )
        if args.save_models is not None:
            args.save_models.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.save_models / f"conifold_psi{psi}.pt")

    x = np.abs(np.array([r["one_minus_psi"] for r in records]))  # |1 - psi|: either side of the conifold
    summary = dict(config=vars(args) | {"out": str(args.out), "save_models": str(args.save_models)}, records=records)
    if len(records) >= 2:
        sl_fs = _fit_slope(x, np.array([r["rm_tip_fs"] for r in records]))
        sl_cy = _fit_slope(x, np.array([r["rm_tip_cy"] for r in records]))
        sl_s = _fit_slope(x, np.array([r["s_tip"] for r in records]))
        summary["fits"] = dict(
            rm_tip_fs_exponent=sl_fs,
            rm_tip_cy_exponent=sl_cy,
            s_tip_exponent=sl_s,
            predicted=dict(rm_tip_fs=-1.0, rm_tip_cy=-2.0 / 3.0, s_tip=1.0),
        )
        print(
            f"tip |Rm| ~ (1-psi)^p: FS p = {sl_fs[0]:.3f} ± {sl_fs[1]:.3f} (predicted -1), "
            f"Ricci-flat p = {sl_cy[0]:.3f} ± {sl_cy[1]:.3f} (predicted -2/3); s_tip p = {sl_s[0]:.3f}",
            flush=True,
        )
    summary["total_time"] = time.perf_counter() - t_all
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1))
    print(f"wrote {args.out} ({summary['total_time']:.0f}s)")


if __name__ == "__main__":
    main()
