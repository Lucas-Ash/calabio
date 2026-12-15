"""Phase 7 exit-gate benchmark: amortized slope-zero metric on the tetraquadric vs single-tau fits.

Trains one FiLM-conditioned ``ConditionalPhiNetworkMetric`` on log-spaced anchors of the slope-zero
curve ``tau in [0.4, 2.5]``, then reports held-out ``sigma`` at the anchors, zero-shot at unseen
geometric midpoints, after exactly 10 L-BFGS test-time-adaptation iterations, and (optionally) for an
independent single-tau ``PhiNetworkMetric`` given the same per-task step budget. Results are written to
``data/benchmarks/phase7/amortized_benchmark.json``.

Example (RTX-class GPU, ~1 h)::

    python scripts/benchmark_phase7_amortized.py --samples 40000 --epochs 400 --hidden 128 --depth 4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from calabio.geometry import make_points, symmetric_tetraquadric, tetraquadric
from calabio.metrics.amortized_reference import InterpolatedAlgebraicReference
from calabio.metrics import (
    AmortizedMetricDataset,
    NeuralMetricDataset,
    PhiNetworkMetric,
    adapt_to_moduli,
    amortized_diagnostics,
    make_conditional_model,
    neural_diagnostics,
    slope_zero_family,
    train_amortized_metric,
    train_neural_metric,
)

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifold", choices=["symmetric", "generic"], default="symmetric")
    ap.add_argument("--samples", type=int, default=40000, help="sampler draws (x2 points) for training")
    ap.add_argument("--test-samples", type=int, default=5000)
    ap.add_argument("--lbfgs-points", type=int, default=16000)
    ap.add_argument("--anchors", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lbfgs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--conditioning", default="film", choices=["film", "hyper", "concat", "attention"])
    ap.add_argument("--reference-k", type=int, default=0,
                    help="degree of the interpolated optimal algebraic base metric (0 = Fubini-Study)")
    ap.add_argument("--reference-iters", type=int, default=100)
    ap.add_argument("--reference-points", type=int, default=30000, help="points used to fit the algebraic base")
    ap.add_argument("--reference-precision", default="fp64", choices=["fp64", "mixed"])
    ap.add_argument("--reference-cache", default="", help="pickle path: load the fitted base if present, else save it")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--single-tau", action="store_true", help="also train an independent single-tau model at tau=1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=str(REPO / "data" / "benchmarks" / "phase7" / "amortized_benchmark.json"))
    ap.add_argument("--save-model", default="", help="optional path for the trained state_dict")
    ap.add_argument("--lbfgs-chunk", type=int, default=4096,
                    help="points per forward/backward chunk in the full-batch L-BFGS closures (memory knob)")
    ap.add_argument("--resume-model", default="",
                    help="load an Adam-stage checkpoint (see --save-model) and skip the Adam stage")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cy = symmetric_tetraquadric(3) if args.manifold == "symmetric" else tetraquadric(13)
    fam = slope_zero_family(cy)
    tr_pts = make_points(cy, "tetraquadric", args.samples, np.random.default_rng(args.seed))
    te_pts = make_points(cy, "tetraquadric", args.test_samples, np.random.default_rng(args.seed + 1))
    lb_pts = {k: (v[: args.lbfgs_points] if isinstance(v, np.ndarray) else v) for k, v in tr_pts.items()}
    anchors = np.exp(np.linspace(np.log(0.4), np.log(2.5), args.anchors))[:, None]
    unseen = np.sqrt(anchors[:-1] * anchors[1:])

    train = AmortizedMetricDataset(fam, anchors, shared_points=tr_pts, device=dev)
    lbd = AmortizedMetricDataset(fam, anchors, shared_points=lb_pts, device=dev)
    test = AmortizedMetricDataset(fam, anchors, shared_points=te_pts, device=dev)
    torch.manual_seed(args.seed)
    model = make_conditional_model(
        fam, anchors, hidden=args.hidden, depth=args.depth, conditioning=args.conditioning, device=dev
    )
    t0 = time.perf_counter()
    if args.reference_k > 0:
        if args.reference_cache and Path(args.reference_cache).exists():
            model.reference = InterpolatedAlgebraicReference.load(args.reference_cache, fam)
        else:
            model.reference = InterpolatedAlgebraicReference.fit(
                fam, anchors, tr_pts, k=args.reference_k, test_pts=te_pts, max_iter=args.reference_iters,
                max_iter_cont=max(20, args.reference_iters // 2), n_fit=args.reference_points,
                precision=args.reference_precision, device=dev, verbose=True,
            )
            if args.reference_cache:
                model.reference.save(args.reference_cache)
    t_ref = time.perf_counter() - t0
    common = dict(batch_size=args.batch_size, tasks_per_step=4, lr=args.lr, lbfgs_log_every=20,
                  lbfgs_chunk=args.lbfgs_chunk, lbfgs_data=lbd, seed=args.seed, verbose=True)
    hist = []
    if args.resume_model:
        model.load_state_dict(torch.load(args.resume_model, map_location=dev))
    else:
        # Adam stage first, checkpointed, so a failure in the (memory-hungrier) L-BFGS stage
        # does not throw away hours of training.
        hist += train_amortized_metric(model, train, test, adam_epochs=args.epochs, lbfgs_steps=0, **common)
        if args.save_model:
            torch.save(model.state_dict(), str(args.save_model) + ".adam")
    hist += train_amortized_metric(model, train, test, adam_epochs=0, lbfgs_steps=args.lbfgs, **common)
    t_train = time.perf_counter() - t0
    if args.save_model:
        torch.save(model.state_dict(), args.save_model)
    anc = amortized_diagnostics(model, test)
    uns = amortized_diagnostics(model, test, unseen)
    adapted = [adapt_to_moduli(model, lbd, p, steps=10, test=test, chunk=args.lbfgs_chunk)[1] for p in unseen]

    out = dict(
        config=vars(args),
        device=dev,
        manifold=cy.name,
        n_train_points=int(len(tr_pts["w"])),
        n_test_points=int(len(te_pts["w"])),
        n_params=int(sum(p.numel() for p in model.parameters())),
        train_time_s=t_train,
        reference_time_s=t_ref,
        sigma_base_unseen=[d.get("sigma_base") for d in uns],
        tau_anchor=anchors[:, 0].tolist(),
        sigma_anchor=[d["sigma"] for d in anc],
        tau_unseen=unseen[:, 0].tolist(),
        sigma_FS_unseen=[d["sigma_FS"] for d in uns],
        sigma_zero_shot=[d["sigma"] for d in uns],
        sigma_adapted_10_lbfgs=[r["sigma_adapted"] for r in adapted],
        adapt_time_s=[r["time"] for r in adapted],
        gate_zero_shot_2em2=bool(max(d["sigma"] for d in uns) < 2e-2),
        gate_adapted_5em3=bool(max(r["sigma_adapted"] for r in adapted) < 5e-3),
        history=[{k: v for k, v in h.items() if k != "sigmas"} for h in hist],
    )

    if args.single_tau:
        t1 = fam.kahler(np.array([1.0]))
        dtr = NeuralMetricDataset(cy, tr_pts, t1, device=dev)
        dte = NeuralMetricDataset(cy, te_pts, t1, device=dev)
        torch.manual_seed(args.seed)
        single = PhiNetworkMetric(cy, hidden=args.hidden, depth=args.depth, activation="square", device=dev)
        t0 = time.perf_counter()
        steps_per_epoch = max(1, len(tr_pts["w"]) // 4096)
        # Same number of optimizer steps the amortized model spent per task on average
        per_task_epochs = max(1, int(args.epochs * 4 / args.anchors))
        train_neural_metric(
            single, dtr, dte, cy, adam_epochs=per_task_epochs, batch_size=4096, lr=3e-3,
            lbfgs_steps=args.lbfgs, lbfgs_log_every=20, lbfgs_chunk=args.lbfgs_chunk, verbose=True,
        )
        out["single_tau"] = dict(
            tau=1.0,
            sigma=neural_diagnostics(single, dte, cy)["sigma"],
            adam_epochs=per_task_epochs,
            steps_per_epoch=steps_per_epoch,
            time_s=time.perf_counter() - t0,
        )

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
