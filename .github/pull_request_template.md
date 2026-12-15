## Summary

<!-- What does this change and why? Link related issues. -->

## Checks

- [ ] `ruff check src tests scripts`
- [ ] `pytest -m "not slow and not gpu"`
- [ ] `calabio-bench run --tier 0 --quick`, compared with `data/benchmarks/baselines/tier0_cpu_quick.json`
- [ ] Docs and docstrings updated; `mkdocs build --strict` passes
- [ ] `CHANGELOG.md` updated

## Accuracy impact

<!-- Does this change any benchmark metric? Paste the `calabio-bench compare` table. If baselines
were regenerated, explain why. Any change to a tolerance needs a written reason. -->
