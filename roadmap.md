# `calabio` Roadmap: Toward a Research-Grade, GPU-Accelerated Geometry-to-Physics Calabi-Yau Toolkit

> **Vision**: Build an open-source, GPU-accelerated Python library that takes **any** Calabi-Yau threefold specification (CICY, free quotient, or Kreuzer-Skarke toric hypersurface) together with a **holomorphic vector bundle** (line-bundle sums, monads, extensions, or spectral covers), learns the **Ricci-flat metric** and **Hermitian-Yang-Mills (HYM) connection** across Kähler and complex-structure moduli space, and outputs **verified Kaluza-Klein spectra** and **canonically normalized physical Yukawa couplings** with rigorous numerical error bars.

---

## Executive Architecture & Phase Overview

```mermaid
flowchart LR
    A["Phase 0 (Done): Modular Library & QA"] --> B["Phase 1: GPU Core & Precision"]
    B --> C["Phase 2: General CICYs, Quotients & Toric CYs"]
    B --> D["Phase 3: Neural & Hybrid Ricci-Flat Metrics"]
    C --> D
    D --> E["Phase 4: Non-Abelian Bundles & General HYM"]
    D --> F["Phase 5: Full KK Spectra & Matrix-Free"]
    E --> G["Phase 6: Cohomology, Harmonic Modes & Yukawas"]
    F --> G
    G --> H["Phase 7: Amortized Moduli & Phenomenology"]
    H --> I["Phase 8: Open-Source Benchmarks & v1.0"]
```

| Phase | Milestone Name | Primary Capability Unlocked | Key Quantitative Exit Gate |
| :--- | :--- | :--- | :--- |
| **0** | **Foundation & QA (Done `v0.1`)** | Modular `calabio` package, 3 CICYs, CPU algebraic MA metrics, scalar Laplacian, line-bundle HYM, tetraquadric Yukawas, 26-test QA suite | 26/26 QA tests pass; exact $\mathbb{CP}^3$ spectrum; FS regression match |
| **1** | **GPU Execution Engine & Numerical Core (Done `v0.2`)** | PyTorch/CUDA vectorized geometry, batched $3\times 3$ linear algebra, mixed/double precision discipline, reproducible HDF5/SafeTensors checkpointing | 37/37 QA tests pass; $<10^{-11}$ CPU/CUDA parity; 100k-pt tetraquadric fit in 15.5s on RTX 5070 (~20x vs 306s baseline) |
| **2** | **Universal Geometry: General CICYs, Quotients & Toric CYs (Done `v0.3`)** | Arbitrary CICY homotopy/Crofton sampler, free discrete quotients $X/\Gamma$ & Wilson-line bases, native toric hypersurfaces + `CYTools` adapter, adaptive importance sampling | 63/63 QA tests pass; 12 CICYs ($K=1\dots 4$, $h^{1,1}=1\dots 5$), 3 free quotients, 6 smooth toric CYs ($h^{1,1}=1\dots 5$) verified |
| **3** | **Research-Grade Ricci-Flat Metrics (Done `v0.4`)** | Exact-Kähler-class `PhiNetworkMetric`, `HybridMetric`, `DirectMetric`, Donaldson T-operator init, two-stage AdamW→`fp64` L-BFGS trainer, curved-IFT `verify_metric` ($\mathcal{R}$, $\|d\omega\|$, patch, $\chi_{\text{GB}}$) | 76/76 QA tests + 9 live QA graphs pass; Quintic $\sigma = 4.28 \times 10^{-3}$ (120s RTX 5070), $\mathcal{R}$ drops $44.5 \to 4.6$, $\|d\omega\| \sim 10^{-7}$, $\chi_{\text{GB}} = -207 \pm 14$ (exact $-200$) |
| **4** | **General Vector Bundles & Non-Abelian HYM (Done `v0.5`)** | Unified `VectorBundle` (`LineBundleSum`, `TangentBundle`, `MonadBundle`, `ExtensionBundle`), hybrid Galerkin+neural line-bundle HYM, non-abelian $SU(r)$ HYM (`NonAbelianHYMModel`, 13-pt curved-IFT stencil) & generalized Donaldson balanced flow | 83/83 QA tests + 12 live QA graphs pass; Quintic $V=TX$ drops $73.6\%$ & recovers $g_{\text{CY}}$ ($d_{\text{geod}}: 0.339 \to 0.064$); $SU(3)$ monad cov $9.9\times 10^{-16}$, $\det H = \det H_0$ to $1.8\times 10^{-15}$ |
| **5** | **Full Kaluza-Klein Spectroscopy (Done `v0.6`)** | Matrix-free GPU LOBPCG (`MatrixFreeScalarLaplacian`, `lobpcg_generalized`), Weyl's law diagnostics, exact $(0,q)$-form Hodge Laplacians ($\mathbb{T}^6$, $\mathbb{CP}^3$), and bundle-valued Dolbeault Laplacian $\Delta_{\bar\partial, L}$ | 89/89 QA tests + 15 live QA graphs pass; LOBPCG matches dense to $1.4\times 10^{-12}$; $\mathbb{T}^6$ Hodge duality $1.4\times 10^{-14}$; $\mathbb{CP}^3$ $(0,1)$ 15-plet ($7.92\approx 8$) & 45-plet ($15.88\approx 16$); TQ $h^1=(2,2,4)$ with $9\times$–$14\times$ KK gap |
| **6** | **Automated Cohomology, Harmonic Forms & Yukawas** | Automated Koszul/Čech representatives, neural + Galerkin harmonic projection, strong-form $\Delta_{\bar\partial}\nu = 0$ checks, non-abelian $\lambda_{IJK}$ & $Y_{IJK}$ | Strong-form $\|\bar\partial^\dagger \nu\|/\|\nu\| < 10^{-2}$; exact match with algebraic $\lambda_{IJK}$ benchmarks; full MC+truncation error budgets |
| **7** | **Amortized Moduli-Space Physics & Phenomenology (Delivered `v0.8`, accuracy gate open)** | Conditional hypernetworks $g(z; t, \psi)$ & $H(z; t, \psi)$, stability-wall / conifold tracking, mass hierarchies, mixing angles, RGE export | Smooth evaluation across 2D+ moduli slices without retraining from scratch; wall-crossing & LCS asymptotics verified |
| **8** | **Open-Source Release & Scientific Standard (infrastructure delivered in `v0.9`; v1.0 gate open)** | Benchmark suite vs literature (`cymetric`/`cyjax`), pre-trained model zoo, Sphinx docs, GPU Colab tutorials, CI/CD, JOSS / arXiv release paper | Public v1.0 release, reproducible paper figures, external community PR & benchmark protocol |

---

## Baseline Audit: Where `calabio` v0.1.0 Stands Today

Before extending the toolkit, it is critical to keep clear sight of what is already rock-solid vs. what is currently prototype-scoped:

- **Already implemented and QA-verified**:
  - Multi-projective CICY defining equations, projected Newton polishing, exact signed Poincaré residue $\Omega_{123}$, intersection numbers, and cubic form $\kappa(t)$ ([`calabio.geometry.cicy`](./src/calabio/geometry/cicy.py)).
  - Crofton / Shiffman-Zelditch samplers with exact sampling density $\rho$ for 3 hardcoded manifolds: Tian-Yau, Schoen, and Tetraquadric ([`calabio.geometry.sampling`](./src/calabio/geometry/sampling.py)).
  - Algebraic multi-Kähler-modulus metric ansatz and PyTorch L-BFGS Monge-Ampère optimizer on CPU ([`calabio.metrics`](./src/calabio/metrics/__init__.py)).
  - Unified redundant (`ProductBasis`) and non-redundant Gram-Schmidt (`TensorBasis`) function/section bases ([`calabio.bases`](./src/calabio/bases/__init__.py)).
  - Volume-normalized `Geometry`, Galerkin scalar Laplacian, and line-bundle HYM Poisson solver ([`calabio.operators`](./src/calabio/operators/__init__.py)).
  - Tetraquadric Koszul model search, explicit Type-1/Type-2 ambient zero modes, Galerkin harmonic projection, and physical Yukawa invariants ([`calabio.bundles`](./src/calabio/bundles/__init__.py)).
  - Diagnostic matplotlib figure suite and 26-test pytest QA suite ([`tests/`](./tests/conftest.py)).
- **Current bottlenecks blocking research-grade generality**:
  1. CPU-only NumPy/PyTorch execution (40+ min for a single 3-point tetraquadric metric fit; dense $O(B^3)$ CPU `eigh` stalls beyond $B \sim 2000$).
  2. Hand-coded point samplers for only 3 CICYs; no free quotients; no toric hypersurface / Kreuzer-Skarke support.
  3. Purely algebraic Kähler ansatz ($\sigma \approx 0.088$ on tetraquadric); no neural $\phi$-network or direct metric network; no direct Ricci curvature $\mathcal{R}$ check.
  4. Line-bundle sums only ($U(1)^r$); no non-abelian bundles ($SU(r)$ monads/extensions) or non-linear HYM solvers.
  5. Hardcoded ambient zero-mode construction for a single tetraquadric model; scalar Laplacian only (no $(p,q)$-form or bundle-valued KK spectra).
  6. Pointwise moduli fitting (no amortized/conditional neural operators over $(t, \psi)$).

---

## Phase 1: GPU Execution Engine, Numerical Precision & Data Infrastructure

**Objective**: Make GPU acceleration first-class across the entire geometry $\to$ metric $\to$ operator pipeline without sacrificing the numerical precision required by differential geometry.

### 1.1 Device Abstraction & Precision Policy
- **Unified `DeviceContext` / dtype policy**:
  - Introduce a clean configuration object (`device: cpu | cuda | mps`, `precision: fp64 | mixed | fp32`) passed explicitly rather than relying on global PyTorch state.
  - **Strict precision tiers** (critical for CY numerical stability):
    - *Always `float64`/`complex128`*: polynomial root polishing, Poincaré residue `det(dPb)`, coordinate Jacobians `J`, Cholesky/eigh of Gram and overlap matrices, and final evaluation of $\sigma$, $\mathcal{R}$, and Yukawa integrals.
    - *Allowable `float32`/`bfloat16` (opt-in)*: neural-network hidden layers during early stochastic optimization (Adam/Muon), transitioning to `float64` L-BFGS / Gauss-Newton polishing at the end.
- **Zero-copy PyTorch/NumPy interop & streaming chunked execution**:
  - Refactor `MetricDataset`, `Geometry`, and basis evaluators to keep resident tensors on GPU when VRAM permits (e.g., 8–24 GB easily holds $10^5$–$10^6$ points) and automatically stream micro-batches with pinned host memory (`pin_memory=True`, `non_blocking=True`) for $10^6$–$10^7$ point datasets.

### 1.2 Custom Vectorized GPU Kernels
- **Fast closed-form $3\times 3$ complex Hermitian linear algebra**:
  - On Calabi-Yau threefolds, nearly every inner loop performs millions of batched $3\times 3$ determinants, inverses, Cholesky factorizations, and eigenvalues.
  - Implement exact closed-form batched $3\times 3$ `det3x3`, `inv3x3` (adjugate/cofactor formula), and `cholesky3x3` in PyTorch (`torch.compile` / optional Triton kernels). Avoids cuSOLVER launch overhead for tiny $3\times 3$ matrices — typically $5\times$–$15\times$ faster on GPU with exact analytical backward passes.
- **GPU-native monomial & basis evaluation**:
  - Port `eval_monomials`, `FactorLevels.eval`, and `TensorBasis.eval` to PyTorch tensor ops (supporting both CPU and CUDA), replacing Python loops over `nh` with vectorized prefix/suffix products for derivatives.
  - Add a **PyTorch-native `Geometry`** backend so Galerkin matrix assembly (`E`, `O`, `M`, `r`) runs via GPU `zgemm`/`cgemm` (`torch.matmul`) with compensated summation (`float64` accumulators).

### 1.3 Provenance, Checkpointing & Large-Dataset I/O
- **Standardized HDF5 / Zarr + SafeTensors artifact format**:
  - Replace ad-hoc `.npy`/`.npz` files with structured `calabio.io` containers storing:
    - Manifold spec (config matrix / polytope vertices, defining polynomial coefficients, seed, hash).
    - Point cloud (`Z`, `J`, `dpb2`, `Drho`, `w`, `omega123`, sampling scheme metadata, ESS, max polynomial residual).
    - Trained metric / HYM model weights (`safetensors` + JSON config + training history + diagnostics).
    - Software/hardware provenance (`calabio` version, git commit SHA, PyTorch/CUDA versions, RNG seeds).

### Phase 1 Exit Criteria & QA Gates *(Completed in `v0.2.0`)*
- [x] All Phase 0 & Phase 1 QA tests pass identically on both `device="cpu"` and `device="cuda"` (`37/37` passing, `< 10^{-11}` parity in `float64` for kernels/bases/operators).
- [x] Full-scale tetraquadric metric fit (`100k` train / `30k` test, 30 iters) runs in **15.5s per $\tau$** on RTX 5070 Laptop GPU (matching reference $\sigma = 0.0882$, ~20x faster than the reported 306s run; ~45s across 3 $\tau$ points, well under `< 2` minutes).
- [x] Round-trip save/load tests for HDF5 point clouds (`h5py`) and self-contained SafeTensors metric checkpoints preserve bit-exact arrays and manifold SHA-256 verification.

---

## Phase 2: Universal Geometry Engine — General CICYs, Quotients & Toric Hypersurfaces

**Objective**: Remove every hardcoded manifold assumption so a user can pass *any* CICY configuration matrix, discrete symmetry group $\Gamma$, or 4D reflexive polytope from the Kreuzer-Skarke database.

### 2.1 General Complete-Intersection Calabi-Yau (CICY) Engine
- **Automatic Crofton / Shiffman-Zelditch Point Sampler for Arbitrary CICYs**:
  - Given any configuration matrix $Q = (q_{jf})$ in $\prod_{f=1}^F \mathbb{P}^{n_f}$ with $\sum_f n_f - K = 3$:
    1. Automatically find all valid linear-subspace intersection patterns $\mathbf{m} = (m_1, \dots, m_F)$ with $\sum m_f = 3$ and nonzero intersection number $\int_X \prod_f J_f^{n_f - m_f} > 0$.
    2. For codimension $K = 1$ (hypersurfaces) or triangular/block-decomposable systems: use exact FFT + companion-matrix root finding (generalizing `_line_roots`).
    3. For general coupled multi-polynomial systems ($K \ge 2$): implement GPU-batched **homotopy continuation** (polyhedral / total-degree start systems) or **multi-start Newton / Levenberg-Marquardt with deflation** to find *all* Bézout roots on each random linear slice, verifying root completeness against the exact topological intersection number $\int_X \prod_f J_f^{n_f - m_f}$!
    4. Support equal-weight or variance-minimizing mixtures over multiple intersection patterns to guarantee uniform coverage across all projective factors (preventing low ESS on skewed CICYs).
- **CICY Database & Topological Invariants**:
  - Built-in loader for the standard 7,890 CICY list (by CICY ID or configuration matrix), computing:
    - Triple intersection numbers $d_{ijk}$, second Chern class $c_2(TX) \cdot J_f$, Euler characteristic $\chi(X)$, and Kähler cone generators (for favorable CICYs, with explicit warning/handling for non-favorable ones).
- **Exact Global Holomorphic 3-Form $\Omega$**:
  - Extend `residue_data(holomorphic=True)` with automated verification across overlapping affine patches and coordinate eliminations (`rank=0` vs `rank=1`, `patch_rank=0` vs `patch_rank=1`), including explicit phase consistency test $\Omega^{(2)}_{123} = \det(\partial z^{(1)} / \partial z^{(2)}) \Omega^{(1)}_{123}$.

### 2.2 Free Discrete Quotients $X / \Gamma$
*(Essential for realistic 3-generation heterotic string phenomenology — e.g., $\mathbb{Z}_2, \mathbb{Z}_3, \mathbb{Z}_5, \mathbb{Z}_2 \times \mathbb{Z}_2, Q_8, \text{Dic}_3$ quotients of Schoen, Tian-Yau, Tetraquadric, and Bicubic!)*
- **Group Action Representation**:
  - Define a `DiscreteSymmetry` class encoding faithful projective linear actions $g \in \Gamma$ on homogeneous coordinates (including permutations of identical projective factors + phase/matrix actions) and induced action on $\Omega$ (verifying holomorphic invariance $g^*\Omega = \Omega$ for CY quotients).
- **Equivariant Defining Polynomials & Fixed-Point Verification**:
  - Automated projection of random polynomial coefficients onto the $\Gamma$-invariant subspace (Reynolds operator), plus numerical fixed-point-free check (confirming no $z \in X$ satisfies $g \cdot z \sim z$ for $g \neq e$).
- **Equivariant Sampling & Quotient Integration**:
  - Either sample orbits $\{g \cdot z : g \in \Gamma\}$ symmetrically (eliminating variance from symmetry breaking!) or fold into a fundamental domain; verify $\mathrm{Vol}(X/\Gamma) = \mathrm{Vol}(X)/|\Gamma|$.
- **Equivariant Function/Section Bases & Wilson Lines**:
  - Project `TensorBasis` and `Piece` onto irreducible representations of $\Gamma$ (supporting both trivial and non-trivial Wilson-line characters $\chi: \Gamma \to U(1)$ or higher-rank representations).

### 2.3 Toric Hypersurfaces (Kreuzer-Skarke / Batyrev Construction)
- **Clean Integration with `CYTools` (optional dependency) + Native Toric Core**:
  - Accept a 4D reflexive polytope $\Delta^\circ$ (vertices, Kreuzer-Skarke ID, or `CYTools` `Polytope`/`Triangulation`/`CalabiYau` object).
  - Extract fan rays, fine regular star triangulation (FRST), Stanley-Reisner ideal $\mathcal{I}_{\text{SR}}$, GLSM charge matrix $Q_a^i$ ($a = 1 \dots h^{1,1}$, $i = 1 \dots h^{1,1}+4$), Mori cone, Kähler cone, triple intersection numbers $\kappa_{abc}$, and $c_2(TX)$.
- **Toric Cox-Coordinate Charts & Generalized Fubini-Study Metrics**:
  - Implement maximal-cone affine patch selection (using the triangulation's maximal cones $\sigma$ so non-cone coordinates are set to 1 while staying strictly away from the Stanley-Reisner locus!).
  - Implement GLSM / generalized Fubini-Study ambient Kähler potentials $K_{\text{FS}}(z; t)$ in Cox coordinates (both exact moment-map / Symplectic-Delzant Kähler potentials via Newton solve of D-term equations $\sum_i Q_a^i |z_i|^2 = t_a$ AND algebraic toric section potentials $\sum_a c_a \log \sum_\alpha |s^{(a)}_\alpha(z)|^2$ from lattice points of polytope divisors).
- **Toric Poincaré Residue & Point Sampling**:
  - Exact toric residue $\Omega$ in Cox coordinates using the toric Euler form $\Omega_{\mathbb{P}_\Sigma} = \sum \det(\dots) z \cdot dz$ divided by $\partial_b p$, verified for patch-to-patch transformation invariance across adjacent maximal cones!
  - Toric point sampling via intersection with random $\mathbb{P}^1$ curves / complete-intersection auxiliary hypersurfaces in $\mathbb{P}_\Sigma$ (e.g., `cyjax`/Butbaia et al. toric sampling or MCMC / normalizing-flow importance sampling on $X$ with exact Jacobian weight $\rho$).

### 2.4 Adaptive Importance Sampling Near Singularities & Cone Boundaries
- Near Kähler cone walls (shrinking cycles/divisors) or complex-structure discriminants (near-conifold throats), uniform Crofton sampling suffers severe weight variance (ESS $\to 0$).
- Implement **adaptive importance sampling**:
  - Monitor ESS and local curvature/residue spikes (`1 / dpb2` outliers).
  - Support mixture/stratified resampling or lightweight normalizing-flow proposal distributions trained to approximate $|\Omega|^2 / \rho \approx \text{const}$ while retaining unbiased importance weights.

### Phase 2 Exit Criteria & QA Gates *(Completed in `v0.3.0`)*
- [x] General CICY sampler automatically samples and verifies $\text{resid} < 10^{-12}$, $\text{ESS} > 0.3$, patch invariance, and MC volume matching $\kappa(t)$ on **12 diverse CICYs** spanning codimensions $K = 1, 2, 3, 4$ and $h^{1,1} = 1\dots 5$ (Quintic, $\mathbb{P}^5[2,4]$, $\mathbb{P}^5[3,3]$, $\mathbb{P}^6[2,2,3]$, $\mathbb{P}^7[2,2,2,2]$, Bicubic, $\mathbb{P}^1\times\mathbb{P}^3[2,4]$, $\mathbb{P}^2\times\mathbb{P}^3[2,2;1,2]$, $\mathbb{P}^1\times\mathbb{P}^1\times\mathbb{P}^2$, Tian-Yau, Schoen, and $(\mathbb{P}^1)^5[1^5;1^5]$).
- [x] Free-quotient QA tests on `Quintic/Z5`, `Tetraquadric/(Z2xZ2)`, and `Bicubic/Z3` confirm fixed-point-free actions, $\Gamma$-invariance of $P(z)$, exact complex-phase $g^*\Omega = \Omega$ ($< 10^{-11}$), $|\Gamma|$-fold volume reduction, and trivial + Wilson-line `EquivariantBasis` integration with `laplacian_matrices`.
- [x] Native toric hypersurface engine (`ToricCY`, `glsm_G`, `make_toric_points`, `ToricCY.from_cytools`) validates exact topology, Cox-coordinate Poincaré residue patch invariance ($< 10^{-10}$), exact GLSM = FS equivalence on product ambients, and unbiased MC volumes on **6 smooth toric CYs** spanning $h^{1,1} = 1, 2, 2, 3, 4, 5$ (including non-product resolved $\mathbb{P}_{11222}[8]$ and $\mathbb{P}^1\times\mathbb{P}^1\times dP_2$), plus adaptive mixture optimization & unbiased tempered resampling.

---

## Phase 3: Research-Grade Ricci-Flat Metric Learning

**Objective**: Upgrade metric accuracy from $\sigma \sim 10^{-1}$ (low-degree algebraic ansatz) to $\sigma \sim 10^{-3}$–$10^{-4}$ across arbitrary CICYs and toric CYs, with exact Kähler-class control and direct Ricci-curvature verification.

### 3.1 Pluggable Metric Model Zoo (`calabio.metrics.models`)
Every metric model implements one clean protocol: `metric_pullback(batch, t, psi) -> g (n, 3, 3)` plus `kahler_potential(...)` where applicable.

1. **Higher-Degree Algebraic / Donaldson-Type Kähler Potential** *(upgrade of current `MetricModel`)*:
   - Support arbitrary multi-piece line-bundle combinations (automatically generated from Kähler cone generators, not just 1 mixed + $F$ factors).
   - Add **Donaldson balanced-metric T-operator initialization** before L-BFGS to provide a near-optimal starting point and prevent poor local minima.
   - Support **$\Gamma$-equivariant Hermitian matrices** $H$ (block-diagonalized in irreps, cutting parameter counts by $|\Gamma|$).
2. **Exact-Kähler-Class Neural $\phi$-Network (`PhiNetworkMetric`)** *(gold standard for physics because $d\omega = 0$ and $[\omega] = t$ hold identically!)*:
   - Parameterize $K(z) = K_{\text{FS}}(z; t) + \phi_\theta(z)$, so $g_{a\bar b} = g^{\text{FS}}_{a\bar b} + \partial_a \partial_{\bar b} \phi_\theta(z)$.
   - Feed **scale-invariant bihomogeneous spectral features** $u^{(f)}_{ij} = z^{(f)}_i \bar z^{(f)}_j / \|z^{(f)}\|^2$ (or toric Cox-invariant monomial ratios) into smooth MLPs / ResNets with $C^\infty$ activations (`GELU`, `SiLU`, `tanh`, or quadratic/biharmonic activations — *never* `ReLU`, whose second derivative vanishes almost everywhere!).
   - Compute $\partial_a \partial_{\bar b} \phi_\theta$ directly in local coordinates (pulling back via $J$) using vectorized `torch.func.vmap` + `jacrev(jacrev(...))` on GPU.
   - Enforce positive-definiteness via smooth log-barrier / eigenvalue floor penalty during early training and verify $\lambda_{\min}(g) > 0$ everywhere on held-out points.
3. **Hybrid Algebraic + Neural Residual Metric (`HybridMetric`)**:
   - $K(z) = K_{\text{alg}}(z; H, \theta) + \phi_{\text{NN}}(z)$: captures global geometry quickly via the algebraic ansatz and polishes high-frequency curvature features with a compact neural residual.
4. **Direct Hermitian Metric Correction Networks (`DirectMetric`: additive, multiplicative, spectral)** *(following `cymetric`)*:
   - $g_{\text{CY}} = g_{\text{FS}} (\mathbb{I} + \Phi_\theta)$ or $g_{\text{FS}} + \Phi_\theta$ with composite loss:
     $$\mathcal{L} = w_{\text{MA}} \mathcal{L}_{\text{MA}} + w_{\text{d}\omega} \mathcal{L}_{\text{Kähler}} + w_{\text{trans}} \mathcal{L}_{\text{transition}} + w_{\text{vol}} \mathcal{L}_{\text{vol}} + w_{\text{Ric}} \mathcal{L}_{\text{Ricci}}$$
   - Useful for very high $h^{1,1}$ toric CYs where evaluating $\partial\bar\partial \phi$ via nested AD is expensive, while keeping `PhiNetworkMetric` as the default when exact Kähler closure is needed for downstream Hodge/Laplacian operators.

### 3.2 Second-Order & Hybrid Optimizers
- **Two-stage training pipeline**:
  - Stage 1: Stochastic mini-batch optimization (AdamW / CosineAnnealing / Muon) on GPU for rapid global basin discovery.
  - Stage 2: Full-batch or large-batch **L-BFGS (strong Wolfe)** or **K-FAC / damped Gauss-Newton** in `float64` (critical to drive $\sigma$ from $10^{-2}$ down to $10^{-4}$!).
- **Loss functions**:
  - Scale-invariant Monge-Ampère $L^2$, $L^1$ (Huber/Charbonnier smoothed), and $\log$-MA loss $\langle (\log(\eta/\langle\eta\rangle))^2 \rangle_\Omega$ (the log-MA loss penalizes both $\eta \to 0$ degeneracy and $\eta \to \infty$ spikes symmetrically!).

### 3.3 Independent Differential-Geometric Verification Suite
Never trust $\sigma$ alone! Build `calabio.metrics.verify` to compute:
- **$\sigma$-measure** ($L^1$ and $L^2$ MA error on held-out points) & **$\delta$-deformation** vs $g_{\text{FS}}$.
- **Direct Ricci tensor $\mathcal{R}$-measure**:
  - Compute $R_{a\bar b} = -\partial_a \partial_{\bar b} \log \det g$ via automatic differentiation in local coordinates and evaluate the dimensionless normalized Ricci scalar norm $\mathcal{R} = \mathrm{Vol}^{1/3} \int_X |R| \, \mathrm{dvol} / \int_X \mathrm{dvol}$.
- **Kähler closure error** $\|d\omega\|$ (must be $\sim 10^{-15}$ for $\phi$-networks; quantitatively monitored for direct metric networks).
- **Patch transition consistency** $\|g^{(2)} - T^\dagger g^{(1)} T\|$ across overlapping patches.
- **Riemann curvature & Chern-Gauss-Bonnet topological check**:
  - Compute the full curvature tensor $R_{a\bar b c\bar d}$ and evaluate the Euler characteristic integral $\chi_{\text{GB}} = \int_X c_3(TX)$ against the exact topological $\chi(X)$! (A gold-standard sanity check that third-order metric derivatives are well-behaved.)

### Phase 3 Exit Criteria & QA Gates *(Completed in `v0.4.0`)*
- [x] **Pluggable Metric Model Zoo & Donaldson Init** (`calabio.metrics.neural`, `calabio.metrics.trainer`): Implemented exact $(\mathbb{C}^*)^{h^{1,1}}$-invariant `SpectralFeatureMap` (vectorized CICY blocks + GLSM-homogeneous toric nef sections), fast 6D `local_wirtinger_hessian`, `PhiNetworkMetric`, `HybridMetric`, `DirectMetric`, GPU `donaldson_t_operator` / `donaldson_init_model`, and two-stage `train_neural_metric` (`fp32` AdamW $\to$ `float64` L-BFGS with smooth eigenvalue floor barrier).
- [x] **Independent Differential-Geometric Verification** (`calabio.metrics.verify`): Exact Implicit Function Theorem submanifold coordinate lifts for `CICY`, `ToricCY`, and `ProjectiveSpace3` computing direct Ricci tensor $R_{a\bar b} = -\partial_a \partial_{\bar b} \log \det g$, $\mathcal{R}$-measures, Kähler torsion $\|d\omega\|_g/\|\partial g\|_g$, overlapping-patch error, and Chern-Gauss-Bonnet $\chi_{\text{GB}} = \int_X c_3(TX)$ — validated analytically on $\mathbb{CP}^3$ ($R = 12.000000$, $\chi_{\text{GB}} = 4.000000$, $\|d\omega\| < 10^{-8}$, patch $< 10^{-10}$).
- [x] **Live Visual QA Benchmarks (`QA-08`, `QA-09`)**:
  - *Fermat Quintic*: `PhiNetworkMetric(activation="square")` reaches $\sigma = 4.28 \times 10^{-3}$ in 120s (`hidden=96`, 20k pts) and $\sigma = 1.045 \times 10^{-2}$ in 45s in the live QA suite (`QA-08`), collapsing the direct Ricci scalar measure $44.48 \to 4.62$ with exact Kähler closure $\|d\omega\| = 6.1 \times 10^{-7}$, patch error $1.6 \times 10^{-10}$, and $\chi_{\text{GB}} = -207.0 \pm 13.6$ (exact $-200$).
  - *Multi-modulus CICY & Non-Product Toric CY (`QA-09`)*: On generic 81-term Tetraquadric, `HybridMetric` ($\sigma = 0.121$) outperforms `Algebraic+Donaldson` ($0.133$), `PhiNetworkMetric` ($0.160$), and `DirectMetric` ($0.173$, vs FS $0.403$), with exact-Kähler models at $\|d\omega\| \sim 2 \times 10^{-7}$ vs $0.57$ non-Kähler drift for `DirectMetric`; on resolved toric $\mathbb{P}_{11222}[8]$ ($h^{1,1}=2$), `PhiNetworkMetric` reduces GLSM $\sigma$ from $0.694 \to 0.201$ in 35s.

---

## Phase 4: General Holomorphic Vector Bundles & Non-Abelian HYM Solvers

**Objective**: Expand from abelian line-bundle sums ($U(1)^r$) to general $SU(r)$ holomorphic vector bundles ($r = 2, 3, 4, 5$) needed for realistic heterotic GUT models ($E_6$, $SO(10)$, $SU(5)$).

### 4.1 Unified Vector Bundle Abstraction (`calabio.bundles.definitions`)
Define a clean `VectorBundle` base class supporting:
1. **Line-Bundle Sums**: $V = \bigoplus_{a=1}^r L_a$ with $\sum c_1(L_a) = 0$ (already present, generalized to any CICY/toric CY).
2. **Monad Bundles**:
   $$0 \longrightarrow V \longrightarrow B \xrightarrow{\;f\;} C \longrightarrow 0, \qquad B = \bigoplus_i \mathcal{O}(b_i), \; C = \bigoplus_j \mathcal{O}(c_j)$$
   - Automatic check of generic injectivity / rank of the polynomial map $f(z)$ across sampled points on $X$.
   - Induced reference fiber metric $H_0(z)$ from the orthogonal projection onto $\ker f(z) \subset B$ (using the ambient FS metric on $B$).
3. **Extension Bundles**:
   $$0 \longrightarrow V_1 \longrightarrow V \longrightarrow V_2 \longrightarrow 0$$
   parameterized by extension classes $e \in \mathrm{Ext}^1(V_2, V_1) \cong H^1(X, V_2^* \otimes V_1)$, with explicit smooth transition matrices and reference Hermitian metric $H_0$.
4. **Tangent & Cotangent Bundles ($TX$, $T^*X$)**:
   - Standard embedding ($V = TX$, where the Ricci-flat CY metric itself *is* the exact HYM metric with $F_{ab} = 0$, $\Lambda F = 0$ — an extraordinary exact testbed for non-abelian HYM solvers!).
5. **Spectral Cover Bundles** *(later sub-milestone)*:
   - For elliptically fibered CYs (Weierstrass models in toric ambients), constructing $SU(r)$ bundles via Fourier-Mukai transforms.

### 4.2 Automated Bundle Topology & Stability Pre-Checks
- Compute $c_1(V)$, $c_2(V)$, $c_3(V)$ (generation count $N_{\text{gen}} = \frac{1}{2}|\int_X c_3(V)|$), and check heterotic anomaly cancellation $c_2(TX) - c_2(V) \in \text{Mori cone}$ (effective M5-brane class).
- **Slope-stability cone / Hoppe's criterion checker**:
  - For line-bundle sums: exact locus $\mu(L_a) = 0$ in the Kähler cone (generalizing `slope_zero_t` to arbitrary $h^{1,1}$ and $r$).
  - For monads/extensions: automated check of destabilizing sub-bundles $F \subset V$ via cohomology $H^0(X, \Lambda^p V \otimes L^*)$ to locate the interior of the stability chamber and detect walls of marginal stability.

### 4.3 Non-Abelian HYM Solvers (`calabio.operators.hym_nonabelian`)
We need to solve the Hermitian-Yang-Mills equation on a rank-$r$ bundle with local frame / embedding:
$$g^{a\bar b} F_{a\bar b}(H) = g^{a\bar b} \partial_{\bar b}\!\left(H^{-1} \partial_a H\right) = \mu \, \mathbb{I}_r$$
where $H(z)$ is a Hermitian positive-definite $r \times r$ bundle metric transforming covariantly across patches / trivializations.

- **Parameterization guaranteeing $H = H^\dagger \succ 0$ and $\det H = \det H_0$**:
  - For $SU(r)$ bundles: $H(z) = H_0(z)^{1/2} \exp\!\big(\Phi_\theta(z)\big) H_0(z)^{1/2}$ where $\Phi_\theta(z)$ is a global traceless Hermitian endomorphism ($\Phi_\theta \in \Gamma(\mathrm{End}_0(V))$ with $\Phi_\theta = \Phi_\theta^\dagger$, $\mathrm{Tr}\,\Phi_\theta = 0$).
  - For line bundles ($r=1$): seamlessly specializes to $H = H_0 e^{-\psi}$ (backward compatible with v0.1!).
- **Three Complementary Solvers**:
  1. **Spectral / Galerkin + Neural PINN Hybrid for Line Bundles ($r=1$)**:
     - Solve $\Delta \psi = 2(\Lambda F_0 - c)$ first in a GPU `TensorBasis` (fast global solve), then optionally refine $\psi = \psi_{\text{Gal}} + \psi_{\text{NN}}$ by minimizing the strong-form PDE residual $\langle |\Delta \psi - 2(\Lambda F_0 - c)|^2 \rangle_{\text{dvol}}$ on GPU — overcoming the high-frequency truncation bottleneck visible in v0.1's HYM residuals!
  2. **Neural / Spectral HYM Residual Minimization ($r > 1$)**:
     - Represent $\Phi_\theta(z)$ via a gauge-covariant neural network (e.g., mapping ambient bihomogeneous features to $\mathrm{End}_0(B)$ and projecting onto $V = \ker f$ via $P_V \Phi P_V$ for monads!).
     - Compute $F_{a\bar b} = \bar\partial_b (H^{-1} \partial_a H)$ via exact GPU AD in local coordinates and minimize:
       $$\mathcal{L}_{\text{HYM}} = \int_X \|\Lambda F_H - \mu \mathbb{I}_r\|_F^2 \, \mathrm{dvol}$$
       with AdamW + L-BFGS polishing.
  3. **Generalized Donaldson T-Operator / Yang-Mills Heat Flow ($r > 1$)** *(for monads & globally generated bundles)*:
     - Implement GPU-accelerated generalized Donaldson balanced-bundle iterations (Douglas-Karp-Lukic-Reinbacher / Anderson-Gray-Lukas-Palti) as both a standalone algebraic solver and a warm-start initializer for neural HYM refinement!

### Phase 4 Exit Criteria & QA Gates *(Completed in `v0.5.0`)*
- [x] **Unified Bundle Abstraction & Topology Engine** (`calabio.bundles.definitions`): Implemented `VectorBundle`, `LineBundleSum` (generalized Chern classes + $h^{1,1}$-general slope-zero finder), `TangentBundle`, `MonadBundle` (exact holomorphic kernel frame $K(Z)$, exactness check, Hoppe stability check, flat-determinant $SU(r)$ normalization, canonical Quintic $SU(3)/SU(4)$ & Bicubic $SU(3)$ monads), and `ExtensionBundle` (explicit Griffiths–Harris curvature repulsion & stability wall-crossing verified in QA).
- [x] **Exact Standard Embedding QA (`QA-10`)**: On Fermat Quintic $V = TX$ with Ricci-flat background $g_{\text{CY}}$, starting from flat-det $g_{\text{FS}} \neq g_{\text{CY}}$, `NonAbelianHYMModel` drives $\|\Lambda F\|_F$ down $73.6\%$ ($31.43 \to 8.29$, beating even the background $g_{\text{CY}}$ Ricci floor $11.95$), collapses geodesic distance to $c \cdot g_{\text{CY}}$ from $0.339 \to 0.064$ ($5.3\times$ closer), preserves $\det H = \det H_0$ to $1.8 \times 10^{-15}$, and satisfies patch covariance to $1.5 \times 10^{-10}$. Exact analytical $\mathbb{CP}^3$ $T\mathbb{CP}^3$ curvature matches $\Lambda F = \mu \mathbb{I}_3$ to $7.7 \times 10^{-7}$.
- [x] **Hybrid Galerkin + Neural Line-Bundle HYM QA (`QA-11`)**: `hym_solve_line_bundle_sum_hybrid` cuts held-out strong-form HYM residuals cleanly below $J=3$ Galerkin across all three bundles of the generic 81-term Tetraquadric model ($L_1: 4.49 \to 2.98$, $L_2: 4.46 \to 3.04$, $L_3: 5.03 \to 3.28$) while preserving $\max |\sum_{a=1}^3 \psi_a| = 5.6 \times 10^{-17}$.
- [x] **Non-Abelian $SU(3)$ Monad & Generalized Donaldson Flow QA (`QA-12`)**: On smooth Quintic $SU(3)$ monad $0 \to V \to \mathcal{O}(1)^{\oplus 5} \to \mathcal{O}(2) \oplus \mathcal{O}(3) \to 0$ ($c_2 \cdot J = 20 \le 50$, $N_{\text{gen}} = 25$), nullspace-quotiented `DonaldsonBalancedBundleMetric` converges monotonically across $k = 2, 3, 4$ ($14.98 \to 11.69 \to 10.79 \to 9.84$), and `NonAbelianHYMModel` with gauge-invariant monad features (`P_perp`, $\log\det$) further drops held-out $L^1$ to $7.37$ with $\det H = \det H_0$ to $1.8 \times 10^{-15}$ and simultaneous patch + pivot covariance $9.9 \times 10^{-16}$.

---

## Phase 5: Full Kaluza-Klein Spectroscopy Engine

**Objective**: Scale spectral calculations to large bases on GPU and extend from scalar Laplacians $\Delta_0$ to the full $(p,q)$-form and bundle-valued Kaluza-Klein spectrum.

### 5.1 GPU-Accelerated & Matrix-Free Eigensolvers
- **Dense GPU Generalized Eigensolver** (for $B \le 5000$):
  - Assemble $E, O$ directly in GPU `complex128` memory via batched `torch.matmul` and solve via `torch.linalg.eigh` on GPU.
- **Matrix-Free Iterative Eigensolvers** (for $B > 5000$ up to $B \sim 50{,}000+$):
  - Implement GPU **LOBPCG / Shift-Invert Lanczos** computing only matrix-vector products $v \mapsto E v$ and $v \mapsto O v$ (with block-diagonal / level-diagonal preconditioning) so we can find the lowest $K = 50\dots 500$ KK modes without ever allocating $O(B^2)$ matrices!
- **Symmetry-Adapted Block Diagonalization**:
  - For manifolds with discrete symmetries $\Gamma$ (e.g., Fermat quintic $S_5 \ltimes \mathbb{Z}_5^4$ or quotient symmetries), decompose the basis into $\Gamma$-irreps to compute exact multiplicities and accelerate diagonalization by $10\times$–$100\times$.

### 5.2 Higher-Form & Bundle-Valued Hodge Laplacians
1. **Scalar Laplacian $\Delta_0 = 2 \bar\partial^\dagger \bar\partial$**:
   - Already implemented; add Weyl's law asymptotic diagnostics ($N(\Lambda) \sim \frac{\mathrm{Vol}}{(4\pi)^3 \cdot 6} \Lambda^3$) and neural/Rayleigh-Ritz eigenfunction refinement for individual low-lying KK modes.
2. **$(0,1)$-Form & $(1,0)$-Form Hodge Laplacian $\Delta_{\bar\partial} = \bar\partial \bar\partial^\dagger + \bar\partial^\dagger \bar\partial$**:
   - Determines the massive vector / complex-structure / Kähler-moduli KK towers and verifies $b^{0,1}(X) = h^{0,1}(X) = 0$ (no zero modes on a strict $SU(3)$ CY3) and $b^{1,1} = h^{1,1}$, $b^{2,1} = h^{2,1}$!
   - Implement exact exterior derivative $\bar\partial$ and adjoint $\bar\partial^\dagger$ (using Hodge star $\star_g$ on $(p,q)$-forms in local coordinates) in weak Galerkin form:
     $$\mathcal{E}(\alpha, \beta) = \int_X \left(\langle \bar\partial \alpha, \bar\partial \beta \rangle_g + \langle \bar\partial^\dagger \alpha, \bar\partial^\dagger \beta \rangle_g\right) \mathrm{dvol}$$
   - Construct spanning bases of $(0,1)$-forms via $f_b(z) \, \theta^{(k)}_{\bar a}(z)$ (ambient $\bar\partial$-pulled-back frame forms tensored with `TensorBasis`).
3. **Bundle-Valued Dolbeault Laplacian $\Delta_{\bar\partial, V} = \bar\partial_V \bar\partial_{H,g}^\dagger + \bar\partial_{H,g}^\dagger \bar\partial_V$ on $\Omega^{0,q}(X, V)$**:
   - Directly outputs BOTH the **massless chiral matter zero modes** ($\lambda = 0$, multiplicity $= h^q(X, V)$) AND the **massive charged KK matter tower** ($\lambda > 0$, critical for threshold corrections and Swampland/KK-scale bounds!).
   - Also provides an *independent cross-check* of harmonic zero modes computed in Phase 6!
4. **$(1,1)$- and $(2,1)$-Form Harmonic Moduli Metrics** *(connects to Weil-Petersson & Kähler moduli space geometry!)*:
   - Computing harmonic $(1,1)$-forms and $(2,1)$-forms gives direct numerical access to the moduli-space Kähler metric $G_{i\bar j}^{\text{moduli}}$!

### Phase 5 Exit Criteria & QA Gates *(Completed in `v0.6.0`)*
- [x] **Matrix-Free GPU LOBPCG & Weyl's Law (`calabio.operators.spectroscopy`, `QA-13`)**: Implemented preconditioned complex Hermitian `lobpcg_generalized` with two-pass $O$-orthogonalization, VRAM-aware auto-caching `MatrixFreeScalarLaplacian` (tested up to `Quintic J=3`, $B = 1225$), and exact 6D Weyl counting law $N_{\text{Weyl}}(\Lambda) = \frac{1}{384\pi^3}\Lambda^3$. Matches dense `eigh` to $4.3 \times 10^{-13}$ on $\mathbb{CP}^3$ and $1.4 \times 10^{-12}$ on Fermat Quintic CY, reproducing clean $S_5 \ltimes \mathbb{Z}_5^4$ multiplet degeneracies (1 zero mode, 20-plet at $\bar\lambda = 40.60$, 4-plet at $\bar\lambda = 73.10$).
- [x] **Exact $(0,q)$-Form Hodge Laplacians on $\mathbb{T}^6$ & $\mathbb{CP}^3$ (`calabio.operators.hodge`, `QA-14`)**:
  - *Flat $\mathbb{T}^6$*: Exact Betti numbers $b^{0,q} = (1, 3, 3, 1)$, exact first shell $4\pi^2 = 39.478418$ with multiplicities $(12, 36, 36, 12)$, and exact Hodge duality $|\mathrm{spec}(0,1) - \mathrm{spec}(0,2)| = 1.42 \times 10^{-14}$.
  - *$\mathbb{CP}^3$ $(0,1)$-forms*: Curved-IFT `LocalAxisStencil` + `Form01Basis` verifies exact pointwise $2\bar\partial^\dagger(\bar\partial f) = 8 f$ ($< 10^{-5}$), $h^{0,1}(\mathbb{CP}^3) = 0$, and exact $SU(4)$ Ikeda–Taniguchi multiplets: 15-plet at $7.92$ (exact $8.00$) and 45-plet at $15.88$ (exact $16.00$).
- [x] **Bundle-Valued Dolbeault Laplacian $\Delta_{\bar\partial, L}$ & Charged Matter KK Gap (`QA-15`)**: `BundleForm01Basis` + `hodge01_spectrum` on the Tetraquadric HYM line-bundle model ($L_1, L_2, L_3$) reproduces exact massless chiral zero-mode counts $h^1(X, L_k) = (2, 2, 4)$ cleanly separated by physical KK mass gaps ($12.5\times$, $13.9\times$, $9.0\times$ at $J_s = 2$) from the massive charged KK tower, with monotonic exact-shift convergence ($J_s: 1 \to 2$).

---

## Phase 6: Automated Cohomology, Harmonic Zero Modes & Physical Yukawas

**Objective**: Eliminate all manual model-specific code so that *any* manifold + bundle specification produces verified harmonic zero modes, exact-checked holomorphic Yukawas, matter Kähler metrics, and canonically normalized physical Yukawas.

### 6.1 Automated Ambient Cohomology Representative Engine (`calabio.bundles.representatives`)
- **Automated Koszul / Bott-Borel-Weil / Čech-Dolbeault Engine**:
  - Generalize the hand-coded tetraquadric Type-1/Type-2 representatives into an automated symbolic-to-numerical compiler:
    - For line bundles on arbitrary CICYs & toric hypersurfaces: traverse the Koszul complex $0 \to \Lambda^K N^* \otimes L \to \dots \to L \to L|_X \to 0$, compute ambient Bott-Borel-Weil / toric cohomology groups $H^q(A, \Lambda^p N^* \otimes L)$, and automatically construct explicit smooth $(0,1)$-form representatives $\nu_0 \in \Omega^{0,1}(X, L)$ (including solving the $\mathbb{P}^n$ / toric $\bar\partial$-primitive PDEs programmatically for arbitrary degrees!).
    - For monads $0 \to V \to B \xrightarrow{f} C \to 0$: extract $H^1(X, V) \cong \mathrm{coker}\big(H^0(X, B) \to H^0(X, C)\big) \oplus \ker\big(H^1(X, B) \to H^1(X, C)\big)$ and construct explicit smooth $\bar\partial_V$-closed $(0,1)$-form representatives via the connecting homomorphism $\delta: H^0(X, C) \to H^1(X, V)$ using the right-inverse $f^\dagger (f f^\dagger)^{-1}$ of $f$!
    - For extensions $0 \to V_1 \to V \to V_2 \to 0$: construct explicit representatives from the long exact cohomology sequence.
  - **Mandatory $\bar\partial_V$-closure verification**: numerically verify $\|\bar\partial_V \nu_0\| < 10^{-10}$ on every generated representative!

### 6.2 Hybrid Galerkin + Neural Harmonic Representative Solvers
In any fixed cohomology class $[\nu_0] \in H^1(X, V)$, the unique harmonic representative minimizes the $L^2(H, g)$ norm over exact shifts:
$$\nu_{\text{harm}} = \nu_0 + \bar\partial_V s, \qquad s = \arg\min_{s \in \Gamma(X, V)} \int_X \|\nu_0 + \bar\partial_V s\|_{H,g}^2 \, \mathrm{dvol}$$
- **Why this variational formulation is gold**: Adding $\bar\partial_V s$ guarantees $\nu$ stays strictly inside the exact cohomology class $[\nu_0]$ — it can *never* collapse to $\nu = 0$!
- **Two-Stage Solver**:
  1. **GPU Galerkin Projection** (generalizing `harmonic_projection` to rank-$r$ bundles and arbitrary $J_s$ on GPU) for rapid global projection.
  2. **Neural Exact-Shift Refinement (`NeuralHarmonicSolver`)**: parameterize $s_\theta(z) \in \Gamma(X, V)$ with a smooth bundle-valued neural network (bihomogeneous inputs $\times$ ambient sections of $V$), compute $\bar\partial_V s_\theta$ by GPU AD, and minimize $\|\nu_0 + \bar\partial_V s_\theta\|_{H,g}^2$ + optional strong-form harmonicity loss $\|\bar\partial_{H,g}^\dagger (\nu_0 + \bar\partial_V s_\theta)\|^2$!
- **Strong-Form Harmonicity Diagnostic**:
  - Implement explicit pointwise $\bar\partial_{H,g}^\dagger \nu = -g^{a\bar b} H^{-1} \partial_a (H \nu_{\bar b})$ via GPU AD (accounting for the Ricci-flat Christoffel / $\det g$ volume identity on Kähler manifolds!) and report the normalized co-closure residual $\|\bar\partial^\dagger_{H,g} \nu\|_{L^2} / \|\nu\|_{L^2}$.

### 6.3 General Yukawa Couplings & Exact Algebraic Cross-Checks
- **Non-Abelian Trilinear Couplings**:
  - Support arbitrary gauge-invariant contractions $\mathcal{T}_{abc}$ (e.g., $\epsilon_{abc}$ for $SU(3)$, $\delta_a^b$ for $V \otimes V^*$, $\Lambda^2 V \otimes \Lambda^2 V \otimes V$ for $SU(5)$ $\mathbf{10}\cdot\mathbf{10}\cdot\mathbf{5}_H$, etc.):
    $$\lambda_{IJK} = \int_X \Omega \wedge \mathcal{T}\!\left(\nu^{(1)}_I \wedge \nu^{(2)}_J \wedge \nu^{(3)}_K\right)$$
- **Exact Algebraic Geometry Cross-Check** (optional `SymPy` / `Macaulay2` bridge):
  - For polynomial-ring / Koszul / monad models where the holomorphic Yukawa tensor $\lambda_{IJK}$ is algebraically computable (up to overall normalization & basis choice), provide an automated algebraic comparison module! This cleanly separates Monte Carlo integration errors from metric/HYM/harmonic-form errors.
- **Complete Error Budget**:
  - Every reported physical Yukawa tensor $Y_{IJK}$ and singular-value vector $\sigma_i(Y)$ ships with a structured error decomposition:
    1. Monte Carlo sampling error (jackknife / batch standard error).
    2. Metric approximation sensitivity (CY vs higher-accuracy CY / $\sigma$ scaling).
    3. HYM truncation/residual sensitivity.
    4. Harmonic projection convergence ($J_s$ progression / co-closure residual $\|\bar\partial^\dagger \nu\|$).

### Phase 6 Exit Criteria & QA Gates
- [x] Automated representative generator reproduces all 3 bundles of the tetraquadric model with zero model-specific code, matching v0.1 holomorphic Yukawas to `< 10^{-10}` on identical points (`1.8e-16` bundle parity, `8.7e-17` holomorphic Yukawa parity, `< 7.8e-8` $\bar\partial_V$-closure across line bundles and 3 non-abelian monads; `tests/test_qa_phase6_cohomology_and_yukawas.py`).
- [x] Strong-form co-closure residual $\|\bar\partial^\dagger_{H,g} \nu\| / \|\nu\|$ drops by `> 10×` after hybrid Galerkin+neural harmonic solving (`83.4×` drop on held-out points via `GeometryAwareFeatures` + 6-direction `jvp` strong-form co-closure solver; exact analytical zero `8.0e-7`), and holomorphic Yukawa invariance $|\lambda_{\text{harm}} - \lambda_{\text{amb}}| / |\lambda_{\text{amb}}|$ remains consistent with zero within $1.5\sigma_{\text{MC}}$ (`z = 1.14 sigma` on Tetraquadric `L1 x L2 x L3`, `z = 1.25 sigma` on Quintic Euler $SU(3)$ monad).
- [x] **Published Literature Benchmark**: Reproduce the canonical physical Yukawa couplings on both the Tetraquadric rank-3 line-bundle model and the non-abelian Quintic Euler $SU(3)$ $\mathbf{27}^3$ monad (`h^1 = 25`, exact total symmetry `1.6e-16`, `-29.7%` non-abelian Hodge energy descent) with complete structured jackknife error budgets (`figures/qa/qa_17_phase6_cohomology_and_harmonic.png`, `figures/qa/qa_18_phase6_nonabelian_yukawa_budget.png`).

---

## Phase 7: Amortized Moduli-Space Learning & Phenomenology Interface

**Objective**: Turn single-point calculations into smooth, differentiable functions of Kähler moduli $t \in \mathcal{K}(X)$ and complex-structure moduli $\psi \in \mathcal{M}_{\text{cs}}(X)$, enabling real phenomenological scans.

### 7.1 Moduli-Conditioned Neural Operators (Amortized Learning)
- **Conditional Metric & HYM Networks**:
  - Train $g_{\text{CY}}(z; t, \psi)$ and $H_{\text{HYM}}(z; t, \psi)$ via **FiLM / hypernetwork / attention conditioning** on $(t, \psi)$ across a moduli region, eliminating the need to re-optimize from scratch at every moduli point.
  - Pair with **fast few-step test-time adaptation** (5–10 L-BFGS steps at any target $(t^*, \psi^*)$) to guarantee research-grade accuracy ($\sigma < 10^{-3}$) everywhere along a trajectory.
- **Moduli-Space Continuation & Path Following**:
  - Automatic predictor-corrector continuation along arbitrary 1D/2D curves in $(t, \psi)$-space (e.g., slope-zero loci, stability walls, conifold trajectories, large complex structure / large volume limits).
  - Track complex-structure deformations dynamically by re-polishing point clouds along $\psi(s)$ (or smooth transport via implicit function theorem) with automatic resampling when ESS drops below threshold.

### 7.2 Phenomenological Observables & RGE Export
- **Physical Spectrum & Flavor Observables (`calabio.pheno`)**:
  - Extract Yukawa mass-ratio hierarchies ($\sigma_1 : \sigma_2 : \sigma_3$), rank & texture-zero structure, CKM/PMNS mixing matrices (when both up- and down-type / lepton Yukawas are present), and KK mass scale $M_{\text{KK}} = \sqrt{\lambda_1} / \mathrm{Vol}^{1/6}$ vs string/GUT scale.
  - Evaluate moduli derivatives $\partial_t Y_{IJK}, \partial_\psi Y_{IJK}$ to study sensitivity to moduli stabilization and detect flavor-hierarchy sweet spots.
- **Standard Output Formats for Downstream BSM/RGE Tools**:
  - Export UV GUT-scale boundary conditions (Yukawa matrices, gauge couplings, KK thresholds) in standard JSON/SLHA-compatible formats for running down to the electroweak scale via external RGE packages.

### Phase 7 Exit Criteria & QA Gates *(Delivered in `v0.8.0`; amortized-accuracy gate open, see below)*
- [x] **Amortized moduli-conditioned metrics (`calabio.metrics.amortized`)**: `ModuliFamily` (`slope_zero_family`, exactly scale-covariant `kahler_cone_family` with $g(\lambda t) = \lambda g(t)$ to $6\times10^{-16}$, `complex_structure_family`, `product_family` for 2D $(\tau, \psi)$ slices), `ConditionalPhiNetworkMetric` (FiLM / hypernetwork / concat conditioning, zero-initialized heads, exact Kähler class at every moduli point), multi-task `train_amortized_metric`, few-step `adapt_to_moduli`, and `export_amortized_metric`. On the $(03)(12)$-symmetric tetraquadric (`symmetric_tetraquadric`), one 128×4 FiLM model trained on 7 log-spaced anchors (30k shared points, ~9 min RTX 5070) predicts **all 6 unseen intermediate $\tau$ zero-shot at $\sigma = 0.070$–$0.099$** (FS: $0.47$–$0.49$; neighbouring anchors $0.069$–$0.110$), with exact-class MC volumes, and the 2D $(\tau, \psi)$ slice predicts an unseen centre on a new complex structure at $\sigma = 0.22$ (FS $0.41$) (`QA-19`, `figures/qa/qa_19_phase7_amortized_moduli_metrics.png`).
- [ ] **Roadmap accuracy gate** ($\sigma < 2\times10^{-2}$ zero-shot, $< 5\times10^{-3}$ after 10 L-BFGS steps) **not met**: the long benchmark (120k train points, 7 anchors, 128×4 FiLM, 300 AdamW epochs + 20 L-BFGS, 51 min on CUDA) reaches zero-shot $\sigma = 0.034$–$0.048$ at the six unseen $\tau$ (anchors $0.033$–$0.055$, Fubini–Study $0.48$–$0.50$) and $0.033$–$0.048$ after 10 L-BFGS steps. The tetraquadric is far harder than the Fermat quintic for the $\phi$-network (a dedicated single-$\tau = 1$ 128×4 fit with the same data reaches only $\sigma = 0.032$, vs. the amortized zero-shot $0.034$ there; Phase 0 algebraic: $0.088$), so the gate is bounded by single-point capacity/data, not by amortization (zero-shot $\sigma$ at unseen $\tau$ matches the anchors). 10-step L-BFGS adaptation gives a consistent but small $1$–$2\%$ gain. Reproduce with `scripts/benchmark_phase7_amortized.py`. **Hybrid algebraic base** (`--reference-k 2`, 250k sample draws (500k points), 100 AdamW epochs + 20 L-BFGS, 7.5 min reference fit + 97 min training on CUDA, `data/benchmarks/phase7/amortized_benchmark_hybrid.json`): the interpolated base alone gives $\sigma = 0.082$–$0.14$ at unseen $\tau$; with the network correction, zero-shot $\sigma = 0.032$–$0.040$ (anchors $0.030$–$0.047$) and $0.032$–$0.040$ after 10 L-BFGS steps ($\le 1.5\%$ gain, 14 s each). Diagnosis: the network overfits (train MA residual well below held-out $\sigma$) and Adam converges slowly (roughly $\text{steps}^{-0.17}$); the best single-$\tau$ fit found (degree-2 base + 128×4 network, 300k points) reaches $\sigma = 0.023$. **Degree-3 base** (`--reference-k 3 --reference-points 200000 --reference-precision mixed`, 23 min fit; `amortized_benchmark_hybrid_k3.json`): with enough fit points $k=3$ no longer overfits and the base alone reaches $\sigma = 0.031$ at $\tau=1$ ($0.047$, $0.079$, $0.13$ further out; $k=2$: $0.075$–$0.16$). With the network: anchors $0.0235$ (at $\tau = 1$) to $0.050$, zero-shot $0.032$–$0.042$ at unseen $\tau$ (adapted $0.031$–$0.042$), i.e. no better than $k=2$ away from the centre. **Gauss–Newton**: a dense Levenberg–Marquardt solver (functorch per-point Jacobians in fp32, $(J^\top J+\lambda\bar d I)$ Cholesky, IRLS pseudo-Huber weights for the $L^1$-like $\sigma$) runs at 15–40 s/iteration for a 23k-parameter amortized network on 140k–210k residuals, but only lowers held-out $\sigma$ by $3\%$ in 10 iterations ($-14\%$ training loss); stochastic (resampled-subset) LM steps do not generalize at all. Networks large enough to matter ($\ge 87$k parameters) do not fit a dense $P\times P$ system in 8 GB. Conclusion: every variant stalls at $\sigma \approx 0.025$–$0.04$ irrespective of the base, so the gap to $2\times10^{-2}$ (and certainly $5\times10^{-3}$) points to a representation/optimization limit of the spectral-feature $\phi$-network on the tetraquadric (likely needing much larger networks with a scalable second-order optimizer such as K-FAC or matrix-free CG Gauss–Newton), not to amortization. **Richer input features** (single $\tau=1$, $k=3$ base at $\sigma=0.031$, 128×4 network, 60 Adam epochs on 200k points): degree-1 spectral features (16) $\to \sigma = 0.0220$; adding normal-bundle features from the defining-polynomial gradient ($|\partial_a p|^2|z_a|^2/\prod_b|z_b|^4$, normalized, plus log-sum; +5) $\to 0.0217$; degree-2 per-factor Gram features (+36) $\to 0.0216$; both $\to 0.0213$. At most a $3\%$ gain (normal features cost $5\times$ the time through the Hessian), so input representation is not the bottleneck either; these features were not added to the library. **K-FAC + Taylor-mode forward** (`scripts/experiment_phase7_kfac.py`, write-up in `docs/reports/phase7_accuracy_gate_report.md`): running the MLP in Taylor mode (value, $\partial$, $\partial\bar\partial$ as 25 weight-shared copies; precomputed feature jets; matches the autograd Hessian to $2\times10^{-7}$) makes AdamW steps $\sim2\times$ cheaper and enables K-FAC (expand factors, exact-GGN step rescaling + momentum). K-FAC captures $22\%$ of the exact Gauss–Newton model decrease per step ($8\times$ a gradient step) but costs $\sim9\times$ more per step, so at equal 10-min wall-clock at $\tau=1$ it loses to AdamW (128×4: $0.0214$ vs $0.0201$; 256×4: $0.0189$ vs $0.0172$). The key result is capacity: Taylor-mode AdamW at 512×4 reaches $\sigma = 0.0167$ (still falling), the first single-$\tau$ fits below $2\times10^{-2}$. **Library Taylor mode**: `PhiNetworkMetric` and `ConditionalPhiNetworkMetric` (FiLM/hyper/concat; attention falls back to autograd) now compute $\partial\bar\partial\phi$ by Taylor-mode jets with analytic feature jets for CICY and toric spectral features (matches autograd to machine precision, incl. parameter gradients; `tests/test_taylor_jets.py`). **Amortized 256×4 re-run** (k=3 base, 270k parameters, 100 AdamW epochs + 20 L-BFGS, 2.2 h on CUDA; `amortized_benchmark_hybrid_k3_taylor256.json`): anchors $0.020$–$0.039$, zero-shot $\sigma = 0.024$–$0.032$ at the six unseen $\tau$ (128×4: $0.032$–$0.042$), adapted $0.024$–$0.032$. Width gives a uniform $\sim25\%$ gain but the gate is still not met; full-batch L-BFGS and 10-step adaptation add nothing measurable, so remaining progress needs still more capacity × Adam throughput (512 width, more epochs) than an 8 GB laptop GPU affords in a few hours.
- [x] **Continuation, walls & transport (`calabio.metrics.continuation`)**: Keller pseudo-arclength continuation (traverses folds; unit circle to $10^{-12}$), slope-zero locus tracking reproducing `slope_zero_t` to $10^{-8}$ and running into the Kähler-cone wall $t_0 \to 0$ at $(t_1, t_2) \to (2/3, 2)$, extension-bundle stability-wall location to $10^{-12}$ vs the exact quadratic root, predictor-corrector `continuation_scan`, and CRN point-cloud transport along $\psi$ with ESS-triggered boosted resampling (ESS falls to $0.39$ at $\psi = 100$ toward LCS; near the conifold $\psi \to 1$ it stays $\approx 0.80$, so no resampling is needed there).
- [x] **LCS asymptotics verified**: Dwork quintic $|5\psi|^2 \int|\Omega_\psi|^2$ follows the special-geometry prediction $\frac{4}{3}\kappa y^3 - \frac{\zeta(3)\chi}{4\pi^3}$, $y = \frac{5}{2\pi}\log|5\psi|$ for $\psi \in [3, 50]$ ($\chi^2 = 2.4$–$4.1$ / 6 dof) while a pure $y^3$ law is excluded ($\chi^2 = 264$–$616$ / 6), i.e. the $\alpha'^3\,\zeta(3)\chi$ correction is resolved (`dwork_lcs_asymptotics`).
- [x] **Smooth moduli scans with error bands & symmetry/large-volume limits (`calabio.pipelines.moduli_scan`, `QA-20`)**: `run_moduli_scan` gives $\hat m_{KK}(\tau) = \sqrt{\lambda_1}\,\mathrm{Vol}^{1/6}$ with exact-block delete-one jackknife errors and physical $\sigma_i(Y(\tau))$ with batch errors from the amortized metric (zero-shot, no retraining). $\tau \leftrightarrow 1/\tau$: exact in the pipeline ($10^{-9}$ spectra, $10^{-8}$ Yukawas on the factor-swapped cloud) and emergent in the learned family within MC errors ($\hat m_{KK} = 4.592 \pm 0.077$ vs $4.598 \pm 0.070$ at $\tau = 0.4$ vs $2.5$; $\sigma_1(Y) = 0.9432$ vs $0.9422 \pm 0.0013$); $d\log\sigma_1/d\log\tau = 0$ at $\tau = 1$ within errors. Large-volume limit: $\hat m_{KK}$ invariant and $M_{KK} \propto \lambda^{-1/2}$ to $10^{-9}$ under $t \to \lambda t$. Ricci-flat KK scale lies $2.5$–$4\%$ below FS ($4.87$ vs $5.07$ at $\tau = 1$). Systematic: L3 Koszul representative choice shifts $\sigma_i(Y)$ by $\sim1\%$ at $J_s = 1$ (harmonic-projection truncation).
- [x] **Phenomenology & RGE export (`calabio.pheno`)**: hierarchies/rank/texture zeros, bi-unitary mass diagonalization, CKM/PMNS with rephasing-invariant PDG angles, $\delta$ and Jarlskog $J$ (recovered to $10^{-12}$ under random rephasings), KK scale with error propagation, Richardson moduli derivatives, flavor sweet spots, and `GUTBoundaryConditions` → versioned JSON + SLHA2 (`YU/YD/YE/YN`, `IMY*`, `GAUGE`, private `CALABIO`/`KKTHRESHOLDS` blocks; lossless round-trip). Example export at $\tau = 1$: `data/benchmarks/phase7/gut_boundary_conditions_tau1.{json,slha}`.
- [x] **Attention conditioning & amortized line-bundle HYM**: `conditioning="attention"` (`ModuliCrossAttention`, zero-initialized residual cross-attention over learned moduli tokens) joins FiLM / hyper / concat. `ConditionalHYMPotential` + `train_amortized_hym` learn $\psi_a(z; \tau)$ for line-bundle sums with an exact traceless gauge ($\max|\sum_a\psi_a| < 10^{-12}$), a 13-point $g$-orthonormal stencil for $\Lambda\partial\bar\partial\psi$ (matches autograd to $8\times10^{-8}$) and per-$\tau$ slope constants; on the tetraquadric the zero-shot HYM residual at unseen $\tau$ is below $0.65\times$ the $\psi=0$ reference per bundle (60k points: $0.113$ vs. $0.249$).
- [x] **Amortized non-abelian HYM (`calabio.metrics.amortized_hym_nonabelian`, `QA-22`)**: `ConditionalNonAbelianHYMModel` ($H(z;p) = H_0\exp E_\theta(z; c(p))$, zero-initialized FiLM on the covariant `NonAbelianHYMModel`) with per-moduli $g(p)$-orthonormal stencil datasets, multi-task pseudo-Huber training (the residual is heavy-tailed: the top 1% of points carry 25% of the $L^2$ loss) and test-time adaptation. Exact at every Kähler class: $|\det H/\det H_0 - 1| \le 2.6\times10^{-15}$, patch + pivot covariance $2.2\times10^{-15}$, $H(\lambda t) = H(t)$ to $4.6\times10^{-13}$. On the bicubic $SU(3)$ monad along $t = (1,\tau)$, $\tau\in[0.25,4]$ (7 anchors, 18k points), the zero-shot held-out residual at the 6 unseen midpoints is $0.68$–$0.82\times$ that of $H_0$, within $0.3$–$3.1\%$ of dedicated per-$\tau$ models; a model trained only at $\tau = 1$ gives $0.80$–$0.92$. Absolute accuracy is bounded by the single-point problem (dedicated: $0.66$–$0.80$), see `docs/reports/conifold_and_nonabelian_moduli_report.md`.
- [x] **Ricci-flat metrics at the conifold (`calabio.metrics.conifold`, `QA-21`)**: throat collocation points around the 125 Dwork nodes, `ThroatFeatureMap` (features $(s+\delta^2)^{1/3}$ of the normal-bundle coordinate $s \approx r^2$, analytic jets), continuation in $\psi$, and exact `riemann_invariants`. For $\psi = 0.9 \to 0.999$ (bulk $\sigma = 0.048 \to 0.022$, throat $\sigma \le 0.034$ vs FS $0.91$–$0.96$) the tip curvature scales as $(1-\psi)^{-0.663\pm0.008}$ against the deformed-conifold (Stenzel) prediction $-2/3$; Fubini–Study gives $-1.003\pm0.001$ (predicted $-1$); $|Ric|/|Rm| \le 0.15$ at the tip, where $|Rm|$ reaches $2.3\times10^3$.
- [x] **Swampland Distance Conjecture near the conifold (`calabio.metrics.periods`, `QA-23`)**: exact mirror-quintic periods (Frobenius series + Picard–Fuchs continuation around $z_c$, integral symplectic basis, rank-one conifold monodromy with vanishing cycle $F_0$ to $4\times10^{-12}$). The conifold lies at finite Weil–Petersson distance ($0.401$ from $\psi=2$), with $g_{\psi\bar\psi}\simeq A\log(1/|\psi-1|)$ and $A$ matching $|F_0'|^2/(\pi e^{-K})$ to $0.1\%$; a single state becomes massless there ($m_{D6}\propto|\psi-1|^{1.0000}$). The LCS D0 tower decays at rate $\to\sqrt{3/2}$ (sharpened bound $1/\sqrt2$). WP curvature runs from $+\infty$ (conifold) to $-2/3$ (LCS). The library's MC $\int|\Omega|^2$ is proportional to the exact $e^{-K}$ through the conifold ($\chi^2 = 2.7/10$). Internally, the learned tip curvature diverges while $\lambda_1$ stays flat at about 39.5: no tower at finite distance. See `docs/reports/sdc_and_mass_hierarchies_report.md`.
- [x] **Mass hierarchies from a non-abelian bundle (`monad_residue_yukawa`, `calabio.pheno.hierarchies`, `QA-24`)**: exact $\mathbf{27}^3$ couplings of $SU(3)$ monads from the socle functional of $\mathbb{C}[x]/(f_i,p)$, cross-checked against global residues at all 33 zeros of the bicubic monad map ($10^{-9}$). Normalized with the amortized HYM metric and harmonic representatives along $t=(1,\tau)$, $\tau\in[1/8,8]$. The most hierarchical Higgs direction gives $m_1:m_2:m_3\approx1:0.16:0.026$, short of the down-quark and lepton patterns by 1.5–2 decades. Kähler moduli move the ratios by at most $0.11$ decades, and normalization effects stay within jackknife errors: on this bundle the hierarchy is set by the holomorphic couplings. Caveat: the Phase-6 Monte Carlo invariance test for monad $\mathbf{27}^3$ couplings is not significant (the MC tensor has signal-to-noise $0.5$ at $1.5\times10^4$ points); the residue formula replaces it as the exact reference.
- [x] **Interpolated algebraic base metric**: `InterpolatedAlgebraicReference` fits optimal-$H$ degree-$k$ algebraic metrics at the anchors (centre-out continuation) and blends the $H$ matrices with a $C^2$ smootherstep partition of unity in $\log\tau$; convex combinations keep $H \succ 0$, so $g_{\text{base}}(\tau)$ stays exactly in the Kähler class. The network then learns only the correction $g = g_{\text{base}} + \partial\bar\partial\phi$ (`--reference-k 2` in the benchmark).

---

## Phase 8: Open-Source Ecosystem, Benchmarks & Community Standard

**Objective**: Elevate `calabio` into a trusted, citable, community-maintained open-source scientific package.

### 8.1 Tiered CI/CD & Public Benchmark Suite
- **GitHub Actions CI**:
  - *Every PR (CPU, $< 2$ min)*: lint (`ruff`), static typing (`mypy`/`pyright`), Tier-0 math/unit QA suite (`pytest -m "not slow and not gpu"`).
  - *Nightly / Release (GPU runner)*: Tier-1 full physics & figure regression suite (Quintic, Tetraquadric, Schoen, Tian-Yau, KS toric CYs), publishing automated benchmark regression dashboards ($\sigma$, $\mathcal{R}$, $\chi_{\text{GB}}$, KK eigenvalues, HYM residuals, Yukawa singular values, wall-clock runtime, VRAM usage).
- **Cross-Toolkit Interoperability & Benchmark Comparison**:
  - Add benchmark comparison scripts validating `calabio` head-to-head against `cymetric`, `cyjax`, and exact analytical limits ($\mathbb{CP}^3$, $\mathbb{T}^6$, Fermat quintic, standard embedding) on identical point sets.

### 8.2 Documentation, Tutorials & Model Zoo
- **Comprehensive Documentation Site** (MkDocs Material or Sphinx):
  - Explicit **Conventions Reference** (factors of $2$, $\pi$, $i$, $\mathrm{Vol}(X)$ normalization, sign of $\Delta$, sign of $F$, index conventions for $G_{I\bar J}$ and $Y_{IJK}$ — the #1 source of bugs in string phenomenology!).
  - End-to-end **GPU Jupyter Tutorials** (executable on Google Colab / local RTX GPUs):
    1. *Quickstart*: Ricci-flat metric & KK spectrum on the Fermat Quintic in 3 minutes.
    2. *Multi-modulus CICY*: Tetraquadric slope-zero curve, HYM metrics, and physical Yukawas.
    3. *Toric Hypersurface*: From Kreuzer-Skarke polytope (`CYTools`) to Ricci-flat metric & KK spectrum.
    4. *Non-Abelian Bundle*: $SU(3)$ monad HYM connection and $\mathbf{27}^3$ physical Yukawa couplings.
    5. *Moduli Scan*: Amortized metric learning and flavor hierarchies across moduli space.
- **Open Pre-Trained Model Zoo & Paper**:
  - Publish versioned pre-trained Ricci-flat metric & HYM checkpoints (Zenodo / Hugging Face) with exact provenance manifests.
  - Prepare a **JOSS (Journal of Open Source Software)** / arXiv release paper documenting the architecture, mathematical formulations, accuracy benchmarks, and reproducible figure pipeline.

### Phase 8 Status *(Infrastructure delivered in `v0.9.0`; v1.0 exit gate open)*
- [x] **Tiered tests.** Default (Tier 0, CPU): 114 tests in about 1.5 min. `slow`: CPU-correct but long. `gpu`: thresholds calibrated for CUDA budgets, skipped without CUDA. Tests no longer overwrite the committed QA figures.
- [x] **Benchmark suite** `calabio.benchmarks` / `calabio-bench`.
  - 15 Tier-0 exact-result benchmarks, including the non-unimodular Kreuzer–Skarke model P₁₁₂₂₆[12] (`toric_p11226_orbifold_volume`): all pass on CPU in about 4.5 min, or about 100 s with `--quick`.
  - 4 Tier-1 GPU literature reproductions: Fermat quintic Φ-net vs cymetric/CYJAX with χ_GB; KK 20-plet vs Braun et al.; Headrick–Nassar optimal k=3; cymyc P5[3,3] mirror.
  - Typed checks with statistical errors, regression directions, a versioned results schema, run-to-run comparison, an HTML/Markdown dashboard, and stored CPU baselines.
- [x] **Cross-toolkit interop.** Portable point sets (`calabio.pointset/1.0`) and the cymetric `dataset.npz` layout, round-trip tested. *Not yet tested against a live cymetric/cyjax install.*
- [x] **CI/CD**, all passing `actionlint`:
  - per-push ruff, mypy on the Phase 8 modules, Tier-0 tests on Python 3.10–3.13, a quick Tier-0 benchmark compared with the baseline, and `mkdocs build --strict`;
  - a nightly GPU workflow (needs a self-hosted runner labelled `gpu`);
  - Pages docs deployment;
  - tagged release to PyPI and GitHub.
  - The CI workflow has passed on GitHub: all 7 jobs green, with Tier-0 tests taking 1.5–2 min per Python version and the quick benchmarks about 1.5 min. *The nightly GPU, Pages and release workflows have not run yet.*
- [x] **Docs site** (MkDocs Material + mkdocstrings) with the full **Conventions Reference**, quickstart, architecture, testing tiers, interop, model zoo, benchmark suite, **community benchmark protocol**, API reference and reports.
- [x] **Five tutorials** with Colab badges. All execute in fast CPU mode (`tests/test_tutorials.py`). *Full-size GPU runs are not yet verified.* Tutorial 5 reproduces the KK decay rate λ = 1/√6 in the overall-volume direction (0.408252 vs 0.408248).
- [x] **Model zoo.**
  - Checkpoint and manifest formats, SHA-256 verification, safe download and cache.
  - `scripts/build_model_zoo.py` with four standard recipes; the pipeline is smoke-tested on CPU.
  - *The GPU build and the Zenodo upload are pending, so the bundled manifest is empty.*
- [x] **Community files:** `CONTRIBUTING.md`, `CITATION.cff`, issue templates (bug, feature, benchmark submission), PR template, and a JOSS draft in `paper/`.
- [x] **Licence:** MIT (`LICENSE`, SPDX metadata in `pyproject.toml` and `CITATION.cff`).
- [ ] **v1.0 exit gate still open:**
  - run the nightly GPU workflow and commit a GPU baseline;
  - publish the zoo;
  - verify interop with live cymetric;
  - get an external community PR or benchmark submission;
  - finish the paper metadata (affiliation, ORCID, acknowledgements).
- [x] **Known issue found in Phase 8 (fixed):** for the non-unimodular h¹¹=2 toric models P₁₁₁₆₉[18] and P₁₁₂₂₆[12], the MC volume of the GLSM metric came out about 8% above κ(t). The cause was the companion-matrix line roots on the degree-18/24 charts: they were inaccurate, and the chart-wise Newton polish then moved the points off their lines, away from the Crofton density. Roots are now refined along each line with Aberth iterations. All toric models now agree with κ(t) within 2 batch standard errors (about 1%). Regression tests: `test_toric_line_roots_lie_on_hypersurface_before_polish` (quick) and `test_non_unimodular_toric_volume_unbiased` (slow).

---

## Cross-Cutting Engineering & Scientific Risk Register

These are the subtle failure modes most likely to arise on the path from v0.1 to v1.0, along with the mandatory guardrails to bake into `calabio`:

| Risk / Failure Mode | Symptom | Mandatory Guardrail in `calabio` |
| :--- | :--- | :--- |
| **Non-Kähler drift in direct neural metrics** | Low $\sigma$ but unphysical KK spectra or negative eigenvalues | Default to exact-Kähler-class `PhiNetworkMetric`; always run independent $\|d\omega\|$ and $\mathcal{R}$-measure checks |
| **Loss of precision in `float32`** | Cholesky failures, noisy $\partial\bar\partial\phi$, drifted $\Omega$ phase | Enforce `float64`/`complex128` for geometry, residue, Gram matrices, and Stage-2 L-BFGS polishing |
| **Weight variance collapse (low ESS)** | Noisy integrals & biased MC volumes near cone walls/conifolds | Always log ESS (`ess < 0.1` triggers warning); add adaptive importance sampling in Phase 2.4 |
| **Cohomology collapse in harmonic solvers** | Neural solver pushes $\nu \to 0$ instead of harmonic rep | Always parameterize $\nu = \nu_0 + \bar\partial_V s$ (strictly inside $[\nu_0]$) and verify $\lambda_{\text{harm}} \approx \lambda_{\text{amb}}$ |
| **Hidden convention factor errors ($2$, $\pi$, $i$)** | Eigenvalues or Yukawas off by constant factors | Maintain exact analytical benchmarks ($\mathbb{CP}^3$, $\mathbb{T}^6$, Weyl's law, $V = TX$, algebraic $\lambda_{IJK}$) in Tier-0 QA |
| **Overfitting to fixed training points** | $\sigma_{\text{train}} \ll \sigma_{\text{test}}$; noisy higher derivatives | Always report metrics, $\mathcal{R}$, and physics observables on independent held-out integration point sets |

---

## Recommended Immediate Next Steps (Sprint 1 $\to$ Sprint 3)

To maintain strong, verified momentum right after v0.1.0:

1. **Sprint 1 (Phase 1 Core)**: Add GPU device support (`cuda`/`cpu`) to `calabio.metrics`, `calabio.bases.tensor`, and `calabio.operators.laplacian` with closed-form batched $3\times 3$ Hermitian ops, and benchmark the tetraquadric fit on your RTX 5070.
2. **Sprint 2 (Phase 3.1 + 3.3)**: Implement `PhiNetworkMetric` ($K = K_{\text{FS}} + \phi_\theta$) and the independent Ricci-tensor $\mathcal{R}$-measure diagnostic; validate on the Fermat Quintic ($\sigma < 10^{-3}$) and Tetraquadric ($\sigma < 10^{-2}$).
3. **Sprint 3 (Phase 2.1 + 2.3)**: Build the general CICY sampler (homotopy/multi-start solver for arbitrary configuration matrices) and the optional `CYTools` toric hypersurface adapter, adding both to the automated pytest QA suite.
