# Architecture

```
calabio/
├── core/        DeviceContext, closed-form 3×3 Hermitian kernels, torch monomials
├── geometry/    CICY, ToricCY, free quotients, samplers, importance resampling, catalogs
├── metrics/     algebraic (Donaldson, optimal), neural (Φ-net, hybrid, direct), amortized,
│                verification, estimators, moduli-space metrics, continuation
├── bases/       ProductBasis, orthonormalised TensorBasis, EquivariantBasis
├── operators/   Geometry (Vol = 1 background), scalar/Hodge/bundle Laplacians, LOBPCG, HYM
├── bundles/     LineBundleSum, Monad, Extension, TangentBundle; cohomology, zero modes, Yukawas
├── pheno/       flavour observables, KK scale, sensitivity, SLHA2/JSON export
├── pipelines/   end-to-end metric, physics and moduli-scan workflows
├── io/          HDF5 point clouds, SafeTensors checkpoints, portable point sets, provenance
├── benchmarks/  versioned benchmark registry, runner, comparison, dashboards (calabio-bench)
├── zoo/         pre-trained checkpoints with hash-verified manifests
└── plotting/    QA and paper figures
```

## Data flow

1. **Geometry → points.** `make_points(cy, kind, n, rng)` returns a point-set dictionary with
   coordinates, chart Jacobians, $|\Omega|^{-2}$ and importance weights. Each point set is fixed
   once it is drawn. Every later stage takes it as input, so results can be reproduced from the
   seed.
2. **Points → metric.** A *metric callable* `metric_fn(Z, J) -> g (n, 3, 3)` is the common
   interface. Algebraic metrics (`algebraic_metric_fn`), neural models (`export_neural_metric`) and
   imported metrics all provide it. `verify_metric` accepts either a callable, which it
   differentiates by finite differences, or an `nn.Module`, which it differentiates exactly with
   autograd.
3. **Metric → background.** `operators.Geometry(cy, pts, g, t)` freezes the metric on a point
   set and rescales it to Vol = 1. All spectral, HYM and Yukawa computations take a `Geometry`.
4. **Background → physics.** The Galerkin Laplacians (`laplacian_matrices` + `spectrum`, or
   matrix-free LOBPCG), the HYM solvers, harmonic projection and Yukawa integrals all consume a
   `Geometry` and a basis.
5. **Physics → phenomenology.** `pheno` turns Yukawa tensors and spectra into masses, mixings,
   the KK scale, and SLHA2/JSON files.

## Precision and devices

- Geometry and sampling run in NumPy `complex128`.
- Neural metrics train in two stages: AdamW in fp32, then L-BFGS in fp64. Diagnostics are always
  evaluated in fp64.
- `DeviceContext` / `resolve_device("auto")` choose CUDA when it is available. Every GPU code
  path has a CPU fallback that is tested for parity (QA-02).
- Large Galerkin matrices are assembled in chunks over the points. LOBPCG never forms dense
  matrices.

## Provenance

The following outputs carry a provenance block from `io.collect_provenance`:

- point clouds (HDF5);
- metric checkpoints (SafeTensors + JSON);
- zoo entries;
- portable point sets;
- benchmark results.

The block records the calabio version, git commit, platform, Python, NumPy, PyTorch and CUDA
versions, the GPU name, the seed and a UTC timestamp. Manifolds are identified by
`io.manifold_signature`, a SHA-256 hash of the ambient space, the degrees and the exact
polynomial coefficients.
