# Testing tiers

`calabio` has two kinds of automated checks.

- **Tests** (`tests/`, pytest) check code correctness: invariants, exact identities, parity
  between code paths, and regressions against stored reference results.
- **Benchmarks** (`calabio.benchmarks`, `calabio-bench`) check physics accuracy against exact
  results and published numbers. They record metrics and timings so that changes can be compared
  over time ([Benchmark suite](benchmarks/index.md)).

Both are split into tiers by cost:

| tier | what | command | where it runs | budget |
|---|---|---|---|---|
| 0 | unmarked tests | `pytest -m "not slow and not gpu"` | every push / PR (CPU, Python 3.10–3.13) | ≈ 1.5 min |
| 0 | quick Tier-0 benchmarks, compared with the stored baseline | `calabio-bench run --tier 0 --quick` | every push / PR | ≈ 2 min |
| 1 | `slow` tests: correct on CPU, but long | `pytest -m slow` | nightly | ≈ 15 min CPU |
| 1 | `gpu` tests: thresholds calibrated for the CUDA training budgets | `pytest -m gpu` | nightly GPU runner | ≈ 10 min GPU |
| 1 | full Tier-0 and Tier-1 benchmarks + dashboard | `calabio-bench run --tier 0 1` | nightly GPU runner, before every release | ≈ 1 h GPU |

The budgets were measured on a 4-core CPU. GPU budgets are estimates from development runs on
a laptop RTX-class GPU.

## Markers

- `@pytest.mark.slow`: the test passes on CPU but takes more than about 10 s.
- `@pytest.mark.gpu`: the test's accuracy thresholds assume the larger training budgets it
  selects when CUDA is available. Without CUDA these tests are **skipped**, because the reduced
  CPU budgets are not expected to meet GPU thresholds. Set
  `CALABIO_RUN_GPU_TESTS_ON_CPU=1` to run them anyway, for example to look at their figures.

New tests should run in under ~5 s on CPU unless they are marked.

## Figures written by tests

The visual QA tests write their PNGs to a temporary directory by default, so the committed
`figures/qa/` images do not change when you run the tests. To regenerate the committed
figures, run:

```bash
python scripts/generate_qa_figures.py          # sets CALABIO_WRITE_QA_FIGURES=1
# or choose a directory:
CALABIO_QA_OUTPUT_DIR=/tmp/qa pytest tests/test_qa_visual_diagnostics.py
```

## Reproducibility

Every test seeds its own `numpy.random.default_rng`. Benchmarks take a global `--seed` (default
0), from which each benchmark derives its own seeds. Two runs with the same seed, device and
library versions give identical results, up to floating-point non-associativity in BLAS and in
CUDA reductions.
