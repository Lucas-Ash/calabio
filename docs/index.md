# calabio

`calabio` is a PyTorch library for numerical Calabi–Yau geometry. Starting from the
defining equations of a complete-intersection (CICY) or toric Calabi–Yau threefold, it computes:

- **Ricci-flat metrics**: algebraic (Donaldson balanced and Headrick–Nassar optimal), neural
  ($\phi$-network, hybrid and direct), and amortized across moduli space;
- **Hermitian–Yang–Mills connections** on line bundles, monads and extension bundles;
- **Kaluza–Klein spectra** of scalar, $(0,q)$-form and bundle-valued Laplacians, using matrix-free
  GPU LOBPCG;
- **bundle cohomology, harmonic zero modes and physical Yukawa couplings**, with error budgets;
- **moduli-space geometry**: Kähler and Weil–Petersson metrics, geodesics, continuation and
  stability walls;
- **phenomenology export**: mass hierarchies, CKM/PMNS mixing, the KK scale, and SLHA2/JSON
  boundary conditions.

Every observable is reported with a Monte-Carlo error estimate. A versioned
[benchmark suite](benchmarks/index.md) checks the code against exact results and the published
literature.

!!! warning "Research software"
    `calabio` is pre-1.0. The [conventions reference](conventions.md) fixes the normalisations,
    and the [benchmark suite](benchmarks/index.md) records which published numbers are
    reproduced, and how closely. Read both before using a number in a paper.

## Where to start

| You want to… | Read |
|---|---|
| install the package and run something in five minutes | [Installation](install.md), [Quickstart](quickstart.md) |
| learn the full workflow on a GPU | [Tutorials](tutorials/index.md) |
| check a normalisation (volume, Laplacian, Yukawa, KK scale) | [Conventions reference](conventions.md) |
| compare with cymetric / cyjax / cymyc on identical points | [Interoperability](interop.md) |
| reuse a trained metric | [Model zoo](model_zoo.md) |
| reproduce or extend a literature benchmark | [Benchmark suite](benchmarks/index.md), [Protocol](benchmarks/protocol.md) |
| contribute code | [Contributing](contributing.md), [Testing tiers](testing.md) |

## Citing

If you use `calabio` in published work, cite the software using the repository's
[`CITATION.cff`](https://github.com/lucas-ash/calabio/blob/main/CITATION.cff). Also cite the
methods each computation relies on: the docstrings and the
[literature benchmark report](reports/literature_benchmark_report.md) give the primary references.
