"""Benchmark registry, pass/fail checks, runner, and baseline regression comparison.

A :class:`Benchmark` is a named function ``fn(ctx) -> dict[str, float]`` returning measured
metrics, together with

* :class:`Check` objects that compare metrics against exact or published reference values
  (these decide ``pass`` / ``fail``), and
* ``regression`` rules ``{metric: (direction, rel_tol)}`` used by :func:`compare_results` to flag
  changes against a stored baseline run (direction ``"lower"``: lower is better, ``"higher"``:
  higher is better, ``"stable"``: any change beyond ``rel_tol`` is reported).

Results are plain JSON documents (schema :data:`SCHEMA`) carrying full provenance, so runs from
different machines and versions can be compared and rendered into dashboards.
"""
from __future__ import annotations

import math
import resource
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch

SCHEMA = "calabio.benchmark_results/1.0"

_CHECK_KINDS = ("abs", "rel", "le", "ge", "sigma", "eq")


@dataclass
class Check:
    """A pass/fail assertion on one measured metric.

    ``kind``:
      * ``"abs"``  : ``|x - target| <= tol``
      * ``"rel"``  : ``|x - target| <= tol * |target|``
      * ``"le"``   : ``x <= target`` (``tol`` ignored)
      * ``"ge"``   : ``x >= target``
      * ``"eq"``   : exact equality (integers, counts)
      * ``"sigma"``: ``|x - target| <= tol * sqrt(err^2 + ref_err^2)`` where ``err`` is the measured
        uncertainty stored under ``err_metric`` (e.g. a Monte Carlo standard error)
    """

    metric: str
    target: float
    kind: str = "rel"
    tol: float = 0.0
    source: str = ""
    err_metric: str | None = None
    ref_err: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in _CHECK_KINDS:
            raise ValueError(f"Unknown check kind {self.kind!r}; expected one of {_CHECK_KINDS}.")

    def evaluate(self, metrics: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "metric": self.metric,
            "kind": self.kind,
            "target": self.target,
            "tol": self.tol,
            "source": self.source,
        }
        if self.metric not in metrics:
            out.update(value=None, passed=False, detail="metric missing")
            return out
        x = float(metrics[self.metric])
        out["value"] = x
        if not math.isfinite(x):
            out.update(passed=False, detail="non-finite value")
            return out
        dev = abs(x - self.target)
        if self.kind == "abs":
            passed, bound = dev <= self.tol, self.tol
        elif self.kind == "rel":
            bound = self.tol * abs(self.target)
            passed = dev <= bound
        elif self.kind == "le":
            passed, bound = x <= self.target, None
        elif self.kind == "ge":
            passed, bound = x >= self.target, None
        elif self.kind == "eq":
            passed, bound = x == self.target, 0.0
        else:  # sigma
            err = float(metrics.get(self.err_metric, 0.0)) if self.err_metric else 0.0
            bound = self.tol * math.sqrt(err**2 + self.ref_err**2)
            passed = dev <= bound
            out["n_sigma"] = dev / max(math.sqrt(err**2 + self.ref_err**2), 1e-300)
        out.update(passed=bool(passed), deviation=dev, bound=bound)
        return out


@dataclass
class BenchContext:
    """Execution context handed to every benchmark function."""

    device: torch.device
    quick: bool = False
    seed: int = 0
    cache: dict[str, Any] = field(default_factory=dict)

    def size(self, full: int, quick: int) -> int:
        """Pick a problem size: ``quick`` in quick mode, ``full`` otherwise."""
        return int(quick if self.quick else full)


@dataclass
class Benchmark:
    """A registered benchmark."""

    name: str
    fn: Callable[[BenchContext], dict[str, Any]]
    tier: int
    description: str
    checks: list[Check] = field(default_factory=list)
    regression: dict[str, tuple[str, float]] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    requires_gpu: bool = False
    references: dict[str, Any] = field(default_factory=dict)


REGISTRY: dict[str, Benchmark] = {}


def register(
    name: str,
    *,
    tier: int,
    description: str,
    checks: Sequence[Check] = (),
    regression: dict[str, tuple[str, float]] | None = None,
    tags: Iterable[str] = (),
    requires_gpu: bool = False,
    references: dict[str, Any] | None = None,
) -> Callable[[Callable[[BenchContext], dict[str, Any]]], Callable[[BenchContext], dict[str, Any]]]:
    """Decorator registering ``fn(ctx) -> metrics`` as a benchmark."""

    def deco(fn: Callable[[BenchContext], dict[str, Any]]) -> Callable[[BenchContext], dict[str, Any]]:
        if name in REGISTRY:
            raise ValueError(f"Duplicate benchmark name {name!r}.")
        REGISTRY[name] = Benchmark(
            name=name,
            fn=fn,
            tier=int(tier),
            description=description,
            checks=list(checks),
            regression=dict(regression or {}),
            tags=tuple(tags),
            requires_gpu=requires_gpu,
            references=dict(references or {}),
        )
        return fn

    return deco


def _load_suites() -> None:
    # Importing the suite modules populates REGISTRY via the decorator.
    from . import tier0, tier1  # noqa: F401


def list_benchmarks(
    *, tiers: Iterable[int] | None = None, tags: Iterable[str] | None = None, names: Iterable[str] | None = None
) -> list[Benchmark]:
    """Return registered benchmarks filtered by tier, tag and/or name (registration order)."""
    _load_suites()
    tier_set = set(tiers) if tiers is not None else None
    tag_set = set(tags) if tags is not None else None
    name_list = list(names) if names is not None else None
    if name_list:
        unknown = [n for n in name_list if n not in REGISTRY]
        if unknown:
            raise KeyError(f"Unknown benchmark(s): {unknown}. Known: {sorted(REGISTRY)}")
    out = []
    for b in REGISTRY.values():
        if tier_set is not None and b.tier not in tier_set:
            continue
        if tag_set is not None and not tag_set.intersection(b.tags):
            continue
        if name_list and b.name not in name_list:
            continue
        out.append(b)
    return out


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, complex):
        return {"re": x.real, "im": x.imag}
    return x


def _peak_rss_mb() -> float:
    # ru_maxrss is KiB on Linux, bytes on macOS.
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    import sys

    return float(r) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)


def run_benchmark(bench: Benchmark, ctx: BenchContext) -> dict[str, Any]:
    """Run one benchmark and return its JSON-serializable record."""
    rec: dict[str, Any] = {
        "name": bench.name,
        "tier": bench.tier,
        "description": bench.description,
        "tags": list(bench.tags),
        "quick": ctx.quick,
    }
    if bench.requires_gpu and ctx.device.type != "cuda":
        rec.update(status="skipped", detail="requires a CUDA device")
        return rec
    torch.manual_seed(ctx.seed)
    np.random.seed(ctx.seed)
    if ctx.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(ctx.device)
    t0 = time.perf_counter()
    try:
        metrics = bench.fn(ctx)
    except Exception as exc:  # report, never abort the whole suite
        rec.update(
            status="error",
            wall_time_s=round(time.perf_counter() - t0, 3),
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(limit=8),
        )
        return rec
    if ctx.device.type == "cuda":
        torch.cuda.synchronize(ctx.device)
    wall = time.perf_counter() - t0
    checks = [c.evaluate(metrics) for c in bench.checks]
    rec.update(
        status="pass" if all(c["passed"] for c in checks) else "fail",
        wall_time_s=round(wall, 3),
        peak_cpu_rss_mb=round(_peak_rss_mb(), 1),
        peak_gpu_mem_mb=(
            round(torch.cuda.max_memory_allocated(ctx.device) / 2**20, 1) if ctx.device.type == "cuda" else None
        ),
        metrics=_jsonable(metrics),
        checks=_jsonable(checks),
        regression=_jsonable({k: list(v) for k, v in bench.regression.items()}),
    )
    return rec


def run_benchmarks(
    *,
    tiers: Iterable[int] | None = (0,),
    tags: Iterable[str] | None = None,
    names: Iterable[str] | None = None,
    device: str | torch.device = "auto",
    quick: bool = False,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run a selection of benchmarks and return a results document (schema :data:`SCHEMA`)."""
    from calabio.io.provenance import collect_provenance

    if str(device) == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    benches = list_benchmarks(tiers=None if names else tiers, tags=tags, names=names)
    ctx = BenchContext(device=dev, quick=quick, seed=seed)
    records = []
    t_all = time.perf_counter()
    for b in benches:
        if verbose:
            print(f"[calabio-bench] {b.name} (tier {b.tier}) ...", flush=True)
        rec = run_benchmark(b, ctx)
        if verbose:
            extra = f" {rec.get('error', '')}" if rec["status"] == "error" else ""
            print(f"[calabio-bench]   -> {rec['status']} in {rec.get('wall_time_s', 0.0):.1f}s{extra}", flush=True)
        records.append(rec)
    counts = {s: sum(r["status"] == s for r in records) for s in ("pass", "fail", "error", "skipped")}
    return {
        "schema": SCHEMA,
        "device": str(dev),
        "quick": quick,
        "seed": seed,
        "total_wall_time_s": round(time.perf_counter() - t_all, 3),
        "summary": counts,
        "provenance": collect_provenance(seed=seed),
        "results": records,
    }


# ----------------------------------------------------------------------------
# Baseline regression comparison
# ----------------------------------------------------------------------------


def compare_results(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    time_rel_tol: float | None = 0.5,
) -> dict[str, Any]:
    """Compare a results document against a baseline document.

    Flags, per benchmark present in both documents:
      * status changes (``pass -> fail/error`` is a regression),
      * metrics with a ``regression`` rule that moved in the worse direction by more than
        ``rel_tol`` (relative to the baseline value),
      * wall-clock slowdowns beyond ``time_rel_tol`` (reported as warnings, never failures,
        because hardware differs between runs).
    """
    base = {r["name"]: r for r in baseline.get("results", [])}
    rows = []
    n_reg = 0
    for r in current.get("results", []):
        b = base.get(r["name"])
        row: dict[str, Any] = {"name": r["name"], "status": r["status"], "baseline_status": None, "findings": []}
        if b is None:
            row["findings"].append({"type": "new", "detail": "not in baseline"})
            rows.append(row)
            continue
        row["baseline_status"] = b["status"]
        if b["status"] == "pass" and r["status"] in ("fail", "error"):
            row["findings"].append({"type": "regression", "detail": f"status {b['status']} -> {r['status']}"})
        rules = r.get("regression") or b.get("regression") or {}
        cm, bm = r.get("metrics") or {}, b.get("metrics") or {}
        for metric, rule in rules.items():
            direction, rel_tol = str(rule[0]), float(rule[1])
            if metric not in cm or metric not in bm or cm[metric] is None or bm[metric] is None:
                continue
            x, x0 = float(cm[metric]), float(bm[metric])
            scale = max(abs(x0), 1e-300)
            change = (x - x0) / scale
            worse = (
                (direction == "lower" and change > rel_tol)
                or (direction == "higher" and change < -rel_tol)
                or (direction == "stable" and abs(change) > rel_tol)
            )
            better = (direction == "lower" and change < -rel_tol) or (direction == "higher" and change > rel_tol)
            entry = {"metric": metric, "value": x, "baseline": x0, "rel_change": change, "direction": direction}
            if worse:
                row["findings"].append({"type": "regression", **entry})
            elif better:
                row["findings"].append({"type": "improvement", **entry})
        if time_rel_tol is not None and r.get("wall_time_s") and b.get("wall_time_s"):
            ratio = float(r["wall_time_s"]) / max(float(b["wall_time_s"]), 1e-9)
            if ratio > 1.0 + time_rel_tol:
                row["findings"].append({"type": "slowdown", "ratio": ratio})
        n_reg += sum(f["type"] == "regression" for f in row["findings"])
        rows.append(row)
    missing = sorted(set(base) - {r["name"] for r in current.get("results", [])})
    return {
        "schema": "calabio.benchmark_comparison/1.0",
        "n_regressions": n_reg,
        "missing_from_current": missing,
        "rows": rows,
        "current_version": (current.get("provenance") or {}).get("calabio_version"),
        "baseline_version": (baseline.get("provenance") or {}).get("calabio_version"),
    }
