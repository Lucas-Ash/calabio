"""``calabio-bench``: list, run, compare and render benchmark suites.

Examples::

    calabio-bench list
    calabio-bench run --tier 0 --out results.json            # every PR (CPU, minutes)
    calabio-bench run --tier 0 --quick --out quick.json      # smoke run (< 1 minute)
    calabio-bench run --tier 1 --out nightly.json            # GPU nightly
    calabio-bench compare results.json data/benchmarks/baselines/tier0_cpu.json
    calabio-bench dashboard results.json --baseline data/benchmarks/baselines/tier0_cpu.json --out site/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import compare_results, list_benchmarks, run_benchmarks
from .dashboard import load_results, results_to_markdown, write_dashboard


def _cmd_list(args: argparse.Namespace) -> int:
    for b in list_benchmarks(tiers=args.tier or None, tags=args.tag or None):
        gpu = " [gpu]" if b.requires_gpu else ""
        print(f"tier {b.tier}  {b.name:<42s}{gpu}  {b.description}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .core import REGISTRY

    tiers = args.tier or [0]
    if args.allow_cpu:
        list_benchmarks()  # populate registry
        for b in REGISTRY.values():
            b.requires_gpu = False
    doc = run_benchmarks(
        tiers=tiers,
        tags=args.tag or None,
        names=args.name or None,
        device=args.device,
        quick=args.quick,
        seed=args.seed,
        verbose=not args.quiet,
    )
    text = json.dumps(doc, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[calabio-bench] wrote {args.out}")
    else:
        print(text)
    if args.markdown:
        Path(args.markdown).write_text(results_to_markdown(doc), encoding="utf-8")
    s = doc["summary"]
    print(f"[calabio-bench] {s['pass']} passed, {s['fail']} failed, {s['error']} errors, {s['skipped']} skipped")
    return 1 if (s["fail"] or s["error"]) and not args.no_fail else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    cur, base = load_results(args.current), load_results(args.baseline)
    cmp = compare_results(cur, base, time_rel_tol=args.time_tol)
    for row in cmp["rows"]:
        for f in row["findings"]:
            if f["type"] in ("regression", "improvement") and "metric" in f:
                print(f"{f['type']:<11s} {row['name']}.{f['metric']}: {f['baseline']:.6g} -> {f['value']:.6g} ({f['rel_change']:+.1%})")
            elif f["type"] == "slowdown":
                print(f"slowdown    {row['name']}: x{f['ratio']:.2f} wall-clock")
            else:
                print(f"{f['type']:<11s} {row['name']}: {f.get('detail', '')}")
    if cmp["missing_from_current"]:
        print("missing from current run:", ", ".join(cmp["missing_from_current"]))
    print(f"[calabio-bench] {cmp['n_regressions']} regression(s) vs baseline")
    if args.out:
        Path(args.out).write_text(json.dumps(cmp, indent=2), encoding="utf-8")
    return 1 if cmp["n_regressions"] else 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    docs = [load_results(p) for p in args.results]
    base = load_results(args.baseline) if args.baseline else None
    paths = write_dashboard(docs, args.out, baseline=base)
    for k, p in paths.items():
        print(f"[calabio-bench] {k}: {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="calabio-bench", description="calabio benchmark suite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="list registered benchmarks")
    p.add_argument("--tier", type=int, action="append")
    p.add_argument("--tag", action="append")
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser("run", help="run benchmarks and write a results JSON")
    p.add_argument("--tier", type=int, action="append", help="tier(s) to run (default 0)")
    p.add_argument("--tag", action="append")
    p.add_argument("--name", action="append", help="run only these benchmarks")
    p.add_argument("--device", default="auto")
    p.add_argument("--quick", action="store_true", help="small problem sizes (smoke test)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-cpu", action="store_true", help="run GPU benchmarks on CPU")
    p.add_argument("--out", help="results JSON path (default: stdout)")
    p.add_argument("--markdown", help="also write a Markdown summary here")
    p.add_argument("--no-fail", action="store_true", help="exit 0 even if checks fail")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("compare", help="compare a results JSON against a baseline")
    p.add_argument("current")
    p.add_argument("baseline")
    p.add_argument("--time-tol", type=float, default=0.5)
    p.add_argument("--out")
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("dashboard", help="render HTML/Markdown dashboards from results JSONs (oldest first)")
    p.add_argument("results", nargs="+")
    p.add_argument("--baseline")
    p.add_argument("--out", default="benchmark-dashboard")
    p.set_defaults(func=_cmd_dashboard)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
