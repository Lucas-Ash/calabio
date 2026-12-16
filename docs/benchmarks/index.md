# Benchmark suite

`calabio.benchmarks` is a registry of versioned benchmarks. Each benchmark computes a set of
**metrics**, compares them with exact or published values (**checks**), and records timing and
memory. Each benchmark also declares which direction counts as an improvement for each metric,
so `calabio-bench compare` can report **regressions** between two runs.

```bash
calabio-bench list                                   # what exists
calabio-bench run --tier 0 --out results.json        # exact-result suite (CPU)
calabio-bench run --tier 1 --out results_gpu.json    # literature reproductions (GPU)
calabio-bench compare results.json data/benchmarks/baselines/tier0_cpu.json
calabio-bench dashboard results_*.json --baseline data/benchmarks/baselines/tier0_cpu.json --out dashboard/
```

`run` exits with status 1 if any check fails, and `compare` exits with status 1 if any metric
regressed, so both can be used directly as CI steps.

## Tier 0: exact results (CPU)

| benchmark | target | source |
|---|---|---|
| `cp3_scalar_spectrum` | $\hat\lambda = 0, 8, 20$ with multiplicities 1, 15, 84 | exact |
| `t6_hodge_spectrum` | Betti numbers (1,3,3,1), first shell $4\pi^2$ with multiplicities (12,36,36,12) | exact |
| `cp3_lobpcg_dense_parity` | matrix-free LOBPCG agrees with dense `eigh` | exact |
| `weyl_law_cp3` | $N(\Lambda)=\Lambda^3/(384\pi^3)$ | Weyl |
| `cp3_curvature_and_euler` | $R=12$, $\chi=4$, zero torsion on Fubini–Study $\mathbb{CP}^3$ | exact |
| `cicy_topology_catalog` | χ of 12 CICYs | CICY list |
| `cicy_mc_volumes` | MC volume equals $\kappa(t)$ within its statistical error (quintic, bicubic, tetraquadric, Schoen) | exact |
| `toric_p11222_topology_and_volume` | $\chi=-168$, $\kappa(1,1)=20$, MC volume | exact |
| `toric_p11226_orbifold_volume` | non-unimodular $\mathbb{P}_{11226}[12]$: $\chi=-252$, $J_1^3=4$, $J_1^2J_2=2$, exact line roots on a $\mathbb{Z}_3$ orbifold chart, MC volume equals $\kappa(t)$ within batch errors | Candelas–Font–Katz–Morrison 1994 |
| `fermat_quintic_fs_sigma` | σ and $\log_{10}E$ of the Fubini–Study metric | Headrick–Nassar 2013 |
| `dwork_fs_energy_sweep` | Fubini–Study $\log_{10}E$ at ψ = 0.4, 0.8, 1.2 | Headrick–Nassar 2013, Fig. 7 |
| `fermat_quintic_optimal_algebraic_k2` | optimal $k=2$ σ = 0.0543 (within 8%) | Headrick–Nassar 2013 |
| `kahler_moduli_metric_one_modulus` | $G=3/(4t^2)$; scaling $G(\ell t)=G(t)/\ell^2$ | exact |
| `dwork_lcs_zeta3_correction` | the $\zeta(3)\chi$ term is resolved: the full model fits and a pure $y^3$ model is rejected | Candelas et al. 1991 |
| `pdg_mixing_conventions` | PDG angles, δ and $J$ are invariant under random rephasings | exact |

Quick mode (`--quick`) runs all 15 in about 100 s on a 4-core CPU. Every pull request runs it
and compares the result with `data/benchmarks/baselines/tier0_cpu_quick.json`.

## Tier 1: literature reproductions (GPU)

| benchmark | reproduces |
|---|---|
| `fermat_quintic_phinet` | cymetric Φ-model σ = 0.0086 (3×64) and CYJAX $k=6$ σ = 0.0186; $\chi_{GB}=-200$ |
| `fermat_quintic_kk_spectrum` | first massive 20-plet $\hat\lambda_1 = 41.1\pm0.4$ (Braun, Brelidze, Douglas, Ovrut 2008) |
| `fermat_quintic_optimal_algebraic_k3` | Headrick–Nassar optimal $k=3$ σ = 0.0300 |
| `cymyc_p5_33_mirror` | cymyc $\mathbb{P}^5[3,3]$ mirror at ψ = 0.05 (Berglund et al. 2024) |

The reference values, with their sources, are in
`calabio.benchmarks.references`. The [literature benchmark report](../reports/literature_benchmark_report.md)
describes how each number was extracted from its paper and gives the full GPU results.

## Results format

`calabio-bench run` writes a JSON document with schema `calabio.benchmark_results/1.0`:

```json
{
  "schema": "calabio.benchmark_results/1.0",
  "device": "cpu", "quick": false, "seed": 0,
  "summary": {"pass": 14, "fail": 0, "error": 0, "skipped": 0},
  "provenance": {"calabio_version": "...", "git_commit": "...", "torch_version": "...", "...": "..."},
  "results": [
    {"name": "cp3_scalar_spectrum", "tier": 0, "status": "pass",
     "metrics": {"...": 0.0}, "checks": [{"metric": "...", "target": 8.0, "passed": true, "...": "..."}],
     "wall_time_s": 1.7, "peak_cpu_rss_mb": 512.0, "peak_gpu_mem_mb": null}
  ]
}
```

The dashboard (`calabio-bench dashboard`) turns one or more results files into a static HTML page,
a Markdown summary, a comparison against the baseline, and a history plot of chosen metrics.
The nightly GPU workflow publishes it as a build artifact.

## Adding a benchmark

```python
from calabio.benchmarks import BenchContext, Check, register

@register(
    "my_new_benchmark", tier=0,
    description="One line: what is computed and what it is compared to.",
    checks=[Check("sigma", 0.05, "le", source="Author et al. 2025, Table 2")],
    regression={"sigma": ("lower", 0.10)},     # flag if sigma rises by more than 10%
    tags=("metrics",),
)
def my_new_benchmark(ctx: BenchContext) -> dict:
    n = ctx.size(full=20_000, quick=2_000)      # problem size for full and quick mode
    ...
    return {"sigma": sigma, "sigma_err": err}
```

Check kinds:

- `abs` / `rel`: absolute or relative tolerance;
- `le` / `ge`: an upper or lower bound;
- `eq`: exact equality;
- `sigma`: agreement within `tol` combined standard deviations, using the metric's own error
  (`err_metric`) and the reference's error (`ref_err`).

Publish the benchmark as described in the [community benchmark protocol](protocol.md).
