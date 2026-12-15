"""Public benchmark suite: exact analytic limits and literature reproductions with regression tracking.

* Tier 0 (:mod:`calabio.benchmarks.tier0`): CPU, minutes; runs on every pull request.
* Tier 1 (:mod:`calabio.benchmarks.tier1`): GPU-scale reproductions of cymetric / CYJAX / cymyc /
  Headrick-Nassar / Braun et al. numbers; runs nightly and before releases.

Use the ``calabio-bench`` command line (:mod:`calabio.benchmarks.cli`) or::

    from calabio.benchmarks import run_benchmarks, compare_results
    doc = run_benchmarks(tiers=[0])
"""
from .core import (
    REGISTRY,
    SCHEMA,
    BenchContext,
    Benchmark,
    Check,
    compare_results,
    list_benchmarks,
    register,
    run_benchmark,
    run_benchmarks,
)
from .dashboard import load_results, plot_history, results_to_html, results_to_markdown, write_dashboard
from .references import Reference

__all__ = [
    "REGISTRY",
    "SCHEMA",
    "BenchContext",
    "Benchmark",
    "Check",
    "Reference",
    "compare_results",
    "list_benchmarks",
    "load_results",
    "plot_history",
    "register",
    "results_to_html",
    "results_to_markdown",
    "run_benchmark",
    "run_benchmarks",
    "write_dashboard",
]
