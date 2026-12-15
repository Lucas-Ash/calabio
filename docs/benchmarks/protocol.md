# Community benchmark protocol

This protocol describes how anyone, using `calabio` or another code, can contribute a result
that others can reproduce and compare against. It has three parts: what makes a benchmark
acceptable, how to submit a result, and how results are kept in step with the code.

## 1. What counts as a benchmark

A benchmark is acceptable if it meets all four conditions:

1. **Fixed problem.** The manifold, complex structure, Kähler class, bundle, and quantity are fully
   specified. Every manifold must be reproducible from its defining data. Report the
   `manifold_signature` SHA-256 if the manifold was built in `calabio`.
2. **A target with an uncertainty.** The value to compare against is either exact or published.
   Published values need a precise citation (paper, table or figure, and equation) and an error
   bar. If the number was read off a figure, say so and give the digitisation error, as in
   `data/benchmarks/literature_digitized.json`.
3. **A statistical error on the computed side.** Monte-Carlo quantities carry a jackknife or
   bootstrap error, from `sigma_energy_with_errors` or the `*_err` fields of `verify_metric`.
   A check of kind `sigma` then states agreement in units of the combined error.
4. **Bounded cost.** Tier 0 must run in under about 60 s on one CPU core in quick mode. Tier 1
   must run in under about 30 min on one consumer GPU. Larger studies belong in a paper and the
   model zoo, not in the regression suite.

## 2. Submitting a result

=== "A new calabio benchmark"

    1. Add a function decorated with `@register` to `calabio/benchmarks/tier0.py` or
       `tier1.py` (see [Adding a benchmark](index.md#adding-a-benchmark)), and add its reference
       value to `references.py` with the source.
    2. Run `calabio-bench run --name <your_benchmark>`, plus `--quick` for Tier 0. Attach the
       JSON output to the pull request.
    3. If you change any metric of an existing benchmark, regenerate the baselines in
       `data/benchmarks/baselines/` in the same pull request, and explain the change.

=== "A result from another code"

    Open a **Benchmark submission** issue (template in the repository). It asks for:

    - the code, its version or commit, and the hardware;
    - the point set used. This is preferably a portable point set exported by
      `calabio.io.export_pointset`, or one attached to the issue, so that every code is evaluated
      on identical points (see [Interoperability](../interop.md));
    - the reported value with its error, and the Fubini–Study control value on the same points;
    - a script or notebook that reproduces the number.

    Maintainers add the value to `calabio.benchmarks.references`, with the submitter's citation,
    and open a matching `calabio` benchmark.

## 3. Keeping results honest

- **Baselines are versioned.** `data/benchmarks/baselines/*.json` store the last accepted results.
  CI fails if a pull request makes a check fail. It also reports, without failing, any metric that
  moved in the wrong direction by more than that metric's tolerance.
- **No silent re-tuning.** If a published target is missed, the check stays red and the gap is
  documented in the report. Tolerances are never loosened to make a check pass. Every
  tolerance change needs a written reason in the pull request.
- **Provenance travels with every number.** A results file records the code version, git commit,
  hardware, seed and wall time. The nightly dashboard keeps the history, so that performance
  regressions are visible as well as accuracy regressions.
- **Negative results count.** A benchmark that `calabio` currently fails, such as the Phase 7
  amortized accuracy gate in the [Phase 7 report](../reports/phase7_accuracy_gate_report.md), is
  kept and reported, not removed.

## Versioning

- The results schema (`calabio.benchmark_results/1.0`), the point-set schema
  (`calabio.pointset/1.0`) and the zoo schema (`calabio.model_zoo/1.0`) follow semantic
  versioning. A change that breaks compatibility bumps the major version, and the loaders keep
  reading the previous major version for at least one release.
- A benchmark name, once released, always refers to the same problem. If the problem changes,
  register a new name (for example `..._v2`) and keep the old benchmark until the next major
  release.
