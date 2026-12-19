#!/usr/bin/env python
"""Amortized non-abelian HYM metrics across Kahler moduli (bicubic SU(3) monad by default).

One :class:`~calabio.metrics.amortized_hym_nonabelian.ConditionalNonAbelianHYMModel` is trained on
the HYM equations ``Lambda_{g(t)} F(H) = mu I`` at log-spaced anchor Kahler classes
``t = (1, tau)`` and evaluated zero-shot at the unseen geometric midpoints, against

* the reference metric ``H_0`` (``sigma_hym_rel = 1`` by definition),
* a *frozen* model: the same architecture trained only at ``tau = 1`` and evaluated everywhere (how
  much the HYM metric actually moves with the moduli),
* *dedicated* models: one per unseen ``tau``, same architecture, same optimizer budget per task,
* few-step L-BFGS adaptation of the amortized model at each unseen ``tau``.

It also checks the exact structural guarantees at every moduli point (``det H = det H_0``, patch +
pivot covariance) and the scale covariance ``H(lambda t) = H(t)``.

Usage::

    python scripts/benchmark_amortized_nonabelian_hym.py
    python scripts/benchmark_amortized_nonabelian_hym.py --quick
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from calabio.bundles.definitions import bicubic_su3_monad
from calabio.geometry.catalog import bicubic
from calabio.geometry.sampling import make_points
from calabio.metrics.amortized import kahler_cone_family
from calabio.metrics.amortized_hym_nonabelian import (
    AmortizedNonAbelianHYMDataset,
    adapt_nonabelian_hym_to_moduli,
    amortized_nonabelian_diagnostics,
    make_conditional_nonabelian_hym,
    train_amortized_nonabelian_hym,
)
from calabio.operators.hym_nonabelian import verify_bundle_metric_covariance

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tau-min", type=float, default=0.25)
    ap.add_argument("--tau-max", type=float, default=4.0)
    ap.add_argument("--anchors", type=int, default=7)
    ap.add_argument("--samples", type=int, default=6000, help="sampler draws (3 points each on the bicubic)")
    ap.add_argument("--test-samples", type=int, default=500)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6000, help="AdamW steps of the amortized model (2 tasks per step)")
    ap.add_argument("--single-steps", type=int, default=1500, help="AdamW steps of the frozen / dedicated single-tau models")
    ap.add_argument("--huber", type=float, default=0.05, help="pseudo-Huber scale (0 = L2 loss)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lbfgs", type=int, default=0)
    ap.add_argument("--adapt-steps", type=int, default=10)
    ap.add_argument("--no-dedicated", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/phase7/amortized_nonabelian_hym.json")
    args = ap.parse_args()
    if args.quick:
        args.anchors, args.samples, args.test_samples = 4, 150, 100
        args.hidden, args.depth, args.steps, args.batch, args.lbfgs, args.adapt_steps = 32, 2, 300, 128, 10, 5
        args.single_steps = 150
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    cy = bicubic()
    mon = bicubic_su3_monad(cy)
    fam = kahler_cone_family(cy)
    taus = np.geomspace(args.tau_min, args.tau_max, args.anchors)
    mids = np.sqrt(taus[:-1] * taus[1:])
    train_p = [[1.0, float(x)] for x in taus]
    test_p = [[1.0, float(x)] for x in mids]
    rng = np.random.default_rng(args.seed)
    tr_pts = make_points(cy, "auto", args.samples, rng)
    te_pts = make_points(cy, "auto", args.test_samples, rng)
    t0 = time.perf_counter()
    train = AmortizedNonAbelianHYMDataset(fam, mon, train_p, points=tr_pts)
    test_anchor = AmortizedNonAbelianHYMDataset(fam, mon, train_p, points=te_pts)
    test_mid = AmortizedNonAbelianHYMDataset(fam, mon, test_p, points=te_pts)
    t_data = time.perf_counter() - t0
    print(f"{len(tr_pts['w'])} train / {len(te_pts['w'])} test points, {len(train_p)} anchors, datasets {t_data:.0f}s", flush=True)

    kw = dict(hidden=args.hidden, depth=args.depth)
    # 1. amortized model
    model = make_conditional_nonabelian_hym(fam, mon, train_p, **kw)
    t1 = time.perf_counter()
    hist = train_amortized_nonabelian_hym(
        model, train, test_mid, adam_steps=args.steps, batch_size=args.batch, lr=args.lr, lbfgs_steps=args.lbfgs,
        log_every=max(args.steps // 6, 1), huber=args.huber, seed=args.seed,
    )
    t_amort = time.perf_counter() - t1
    d_anchor = amortized_nonabelian_diagnostics(model, test_anchor)
    d_mid = amortized_nonabelian_diagnostics(model, test_mid)

    # 2. frozen tau = 1 model (same per-task budget as one anchor of the amortized run)
    frozen = make_conditional_nonabelian_hym(fam, mon, train_p, **kw)
    one = AmortizedNonAbelianHYMDataset(fam, mon, [[1.0, 1.0]], points=tr_pts)
    train_amortized_nonabelian_hym(
        frozen, one, adam_steps=args.single_steps, batch_size=args.batch, tasks_per_step=1, lr=args.lr,
        lbfgs_steps=args.lbfgs, log_every=args.single_steps, huber=args.huber, seed=args.seed, verbose=False,
    )
    c1 = fam.coords(np.array([1.0, 1.0]))
    frozen_mid = [d["sigma_hym_rel"] for d in amortized_nonabelian_diagnostics(frozen, test_mid, coords=c1)]

    # 3. dedicated per-tau models and 4. adaptation
    dedicated, adapted = [], []
    for p in test_p:
        m_ad, rep = adapt_nonabelian_hym_to_moduli(model, train, p, steps=args.adapt_steps, test=test_mid, huber=args.huber)
        adapted.append(rep["residual_adapted"])
        if args.no_dedicated:
            continue
        ded = make_conditional_nonabelian_hym(fam, mon, train_p, **kw)
        one_p = AmortizedNonAbelianHYMDataset(fam, mon, [p], points=tr_pts)
        train_amortized_nonabelian_hym(
            ded, one_p, adam_steps=args.single_steps, batch_size=args.batch, tasks_per_step=1, lr=args.lr,
            lbfgs_steps=args.lbfgs, log_every=args.single_steps, huber=args.huber, seed=args.seed, verbose=False,
        )
        dedicated.append(amortized_nonabelian_diagnostics(ded, test_mid, [p])[0]["sigma_hym_rel"])

    # 5. exact structure: covariance, det, scale covariance
    cov = []
    Zc = te_pts["Z"][:64]
    for p in test_p:
        with model.conditioned(fam.coords(np.asarray(p))):
            cov.append(verify_bundle_metric_covariance(mon, model, Zc))
    lam = 3.7
    d_scaled = amortized_nonabelian_diagnostics(model, test_mid, [[lam * x for x in p] for p in test_p[:2]])
    scale_dev = max(abs(a["sigma_hym_rel"] - b["sigma_hym_rel"]) for a, b in zip(d_scaled, d_mid[:2]))

    out = dict(
        config=vars(args) | {"out": str(args.out)},
        n_train_points=int(len(tr_pts["w"])),
        n_test_points=int(len(te_pts["w"])),
        taus_train=taus.tolist(),
        taus_test=mids.tolist(),
        anchors=d_anchor,
        unseen=d_mid,
        rel_anchor=[d["sigma_hym_rel"] for d in d_anchor],
        rel_zero_shot=[d["sigma_hym_rel"] for d in d_mid],
        rel_adapted=adapted,
        rel_frozen_tau1=frozen_mid,
        rel_dedicated=dedicated,
        curv_zero_shot=[d["sigma_hym_curv"] for d in d_mid],
        curv_ref=[d["sigma_hym_curv_ref"] for d in d_mid],
        det_ratio_max_err=max(d["det_ratio_max_err"] for d in d_mid + d_anchor),
        covariance_max_err=max(cov),
        scale_covariance_dev=scale_dev,
        history=[{k: v for k, v in h.items() if k != "rel"} for h in hist],
        time_data=t_data,
        time_amortized=t_amort,
        time_total=time.perf_counter() - t0,
    )
    print(json.dumps({k: v for k, v in out.items() if k.startswith(("rel_", "det", "cov", "scale", "time"))}, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
