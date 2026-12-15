# Contributing to calabio

Contributions of every size are welcome: bug reports, documentation fixes, new manifolds and
bundles, benchmark results from other codes, and new solvers.

## Development setup

```bash
git clone https://github.com/lucas-ash/calabio.git
cd calabio
pip install -e ".[dev,docs]"
```

## Before opening a pull request

```bash
ruff check src tests scripts                  # lint (configuration in pyproject.toml)
pytest -m "not slow and not gpu"              # Tier-0 tests, ~1.5 min on CPU
calabio-bench run --tier 0 --quick --out /tmp/t0.json
calabio-bench compare /tmp/t0.json data/benchmarks/baselines/tier0_cpu_quick.json
mkdocs build --strict                         # if you changed docs or docstrings
```

CI runs the same commands on every push and pull request (see [Testing tiers](docs/testing.md)).
Tests marked `slow` and `gpu`, and the Tier-1 benchmarks, run nightly on a GPU runner.

## Guidelines

- **Conventions.** Follow [docs/conventions.md](docs/conventions.md). A new quantity should
  either state its normalisation in its docstring and on that page, or reuse an existing one.
- **Errors.** Every Monte-Carlo observable needs a statistical error, such as a block jackknife
  or batch spread. A number without an error bar cannot be benchmarked.
- **Tests.** New code needs Tier-0 tests that run in seconds on CPU. Prefer exact checks:
  analytic spectra, topological invariants, symmetry identities and parity between code paths.
  Mark longer tests `@pytest.mark.slow`. Mark tests whose thresholds assume GPU training
  budgets `@pytest.mark.gpu`.
- **Benchmarks.** If a change could affect accuracy, add or update a benchmark and follow the
  [community benchmark protocol](docs/benchmarks/protocol.md). Tolerances are never loosened to
  make a check pass.
- **Figures.** Tests write figures to a temporary directory. To regenerate the committed QA
  figures, run `python scripts/generate_qa_figures.py`.
- **Style.** Use type hints on public functions and NumPy-style docstrings. Keep notebooks free of
  outputs; `tests/test_tutorials.py` enforces this.
- **Changelog.** Add a line under the unreleased section of `CHANGELOG.md`.

## Reporting results from other codes

Open a *Benchmark submission* issue. The template asks for the code and version, the point set,
the value with its error, and the Fubini–Study control value on the same points.

## Releases

1. Update `CHANGELOG.md` and the version in `pyproject.toml` and `src/calabio/__init__.py`.
2. Regenerate the benchmark baselines if any metric changed, and run the nightly workflow by hand.
3. Tag `vX.Y.Z`. The release workflow builds, checks and publishes the package and creates a
   GitHub release; Zenodo archives tagged releases once it is linked to the repository.
