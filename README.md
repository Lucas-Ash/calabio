# calabio

Numerical Calabi-Yau metrics, differential operators, Hermitian-Yang-Mills (HYM) line-bundle metrics, harmonic zero modes, physical Yukawa couplings, amortized moduli-space learning, and phenomenology export on Complete-Intersection Calabi-Yau threefolds (CICYs), organized as a long-term Python library with an exercise-driven QA suite.

[![CI](https://github.com/lucas-ash/calabio/actions/workflows/ci.yml/badge.svg)](https://github.com/lucas-ash/calabio/actions/workflows/ci.yml)

- **Documentation:** `mkdocs serve` (sources in [`docs/`](docs/index.md)), including the
  [quickstart](docs/quickstart.md), the [conventions reference](docs/conventions.md) and the
  [benchmark suite](docs/benchmarks/index.md). The site is published to GitHub Pages by
  `.github/workflows/docs.yml` once Pages is enabled.
- **Tutorials:** five notebooks in [`tutorials/`](tutorials/) (see [docs/tutorials](docs/tutorials/index.md)).
- **Benchmarks:** `calabio-bench list | run | compare | dashboard`.
- **Pre-trained metrics:** `calabio.zoo.load_pretrained(...)` ([model zoo](docs/model_zoo.md)).
- **Citing:** [`CITATION.cff`](CITATION.cff); JOSS draft in [`paper/`](paper/paper.md).
- **Contributing:** [`CONTRIBUTING.md`](CONTRIBUTING.md) and the [benchmark protocol](docs/benchmarks/protocol.md).

> **Licence:** MIT; see [`LICENSE`](LICENSE).

## Repository Layout

```
calabio/
├── pyproject.toml                  # Package metadata, dependencies, CLI entrypoints, pytest config
├── src/calabio/                    # Core installable Python library
│   ├── core/                       # GPU DeviceContext, closed-form 3x3 Hermitian kernels, torch monomials
│   ├── geometry/                   # General CICYs, free quotients, native smooth ToricCYs, adaptive sampling
│   ├── io/                         # Provenance-stamped HDF5 point clouds, SafeTensors checkpoints, portable point sets / cymetric interop
│   ├── metrics/                    # Algebraic+Donaldson, PhiNetworkMetric, HybridMetric, DirectMetric, verify_metric,
│   │                               #   amortized ConditionalPhiNetworkMetric g(z; t, psi), continuation & stability walls,
│   │                               #   near-conifold throat metrics, amortized non-abelian HYM H(z; t)
│   ├── bases/                      # ProductBasis, orthonormalized TensorBasis, & EquivariantBasis
│   ├── operators/                  # Geometry, scalar/Hodge/bundle Dolbeault Laplacians, GPU LOBPCG, abelian & SU(r) HYM
│   ├── bundles/                    # VectorBundle (LineBundleSum, TangentBundle, Monad, Extension), cohomology, Yukawas
│   ├── pheno/                      # Flavor observables (hierarchies, CKM/PMNS, J), KK scale, moduli sensitivity, JSON/SLHA2 export
│   ├── pipelines/                  # End-to-end metric, physics & moduli-scan workflow orchestration
│   ├── benchmarks/                 # Versioned benchmark registry, runner, comparison & dashboard (calabio-bench)
│   ├── zoo/                        # Pre-trained neural metrics with SHA-256-verified manifests
│   └── plotting/                   # Diagnostic & live visual QA PNG figure generators, complex-curve slices
├── scripts/                        # Thin CLI wrappers, benchmark/figure scripts, build_model_zoo.py
├── data/
│   ├── reference_results/          # Original reference JSON outputs (QA regression baselines)
│   ├── models/                     # Small trained models needed to reproduce committed studies (conifold metrics)
│   └── benchmarks/                 # Literature data, benchmark results and baselines/ for calabio-bench
├── docs/                           # MkDocs site: guides, conventions, benchmark protocol, reports, API
├── tutorials/                      # Five Jupyter tutorials (fast CPU mode via CALABIO_TUTORIAL_FAST=1)
├── paper/                          # JOSS paper draft
├── figures/                        # Generated diagnostic figures
├── manifolds/                      # 3D slice pictures of the manifolds, for learning (see manifolds/README.md)
├── tests/                          # Pytest QA suite (tiers: default / slow / gpu)
└── cy_physics.zip                  # Original archive (preserved)
```

## Installation

```bash
pip install -e ".[dev]"          # add ,docs and/or ,tutorials for the docs site and notebooks
```

## Running the QA Suite & Live Visual QA Graphs

The pytest QA suite in `tests/` verifies every phase (Exercises 0–5, Phase 1 GPU parity & HDF5/SafeTensors I/O, Phase 2 general CICYs, free quotients, smooth toric hypersurfaces, and adaptive importance sampling, Phase 3 neural & hybrid Ricci-flat metrics, Donaldson T-operator init, and independent differential-geometric verification, Phase 4 general holomorphic vector bundles, hybrid line-bundle HYM, and non-abelian $SU(r)$ HYM + generalized Donaldson flow, Phase 5 matrix-free GPU LOBPCG, Weyl's law, $(0,q)$-form Hodge Laplacians, and bundle-valued charged KK towers, Phase 6 automated cohomology, strong-form harmonic solvers and non-abelian Yukawas, Phase 7 amortized moduli-space metrics (FiLM / hypernetwork / concat / cross-attention conditioning, interpolated algebraic base metric), amortized line-bundle HYM, continuation, and phenomenology export) and generates **20 live compliance verification graphs** into `figures/qa/`:

```bash
# Tier 0 (every pull request, ~1.5 min on CPU)
pytest -m "not slow and not gpu"
# Everything (slow CPU tests; `gpu` tests run only with CUDA or CALABIO_RUN_GPU_TESTS_ON_CPU=1)
pytest

# Benchmarks against exact results (Tier 0, CPU) and the literature (Tier 1, GPU)
calabio-bench run --tier 0 --quick
calabio-bench run --tier 1 --out results_gpu.json

# Regenerate the committed visual QA graphs in figures/qa/ (tests otherwise write to a temp dir)
python scripts/generate_qa_figures.py

# Phase 7 exit-gate benchmark (amortized tetraquadric slope-zero metric)
python scripts/benchmark_phase7_amortized.py --samples 60000 --epochs 300 --lbfgs 20 --single-tau

# Hybrid variant: degree-2 algebraic base metric interpolated in tau + network correction
python scripts/benchmark_phase7_amortized.py --samples 250000 --epochs 100 --lbfgs 20 --lbfgs-points 24000 --reference-k 2 --output data/benchmarks/phase7/amortized_benchmark_hybrid.json
# (--conditioning film|hyper|concat|attention, --save-model PATH)
# Degree-3 base (needs ~200k fit points; cached for reuse)
python scripts/benchmark_phase7_amortized.py --samples 250000 --epochs 100 --lbfgs 20 --lbfgs-points 24000 --reference-k 3 --reference-iters 200 --reference-points 200000 --reference-precision mixed --reference-cache ref_k3.pkl --output data/benchmarks/phase7/amortized_benchmark_hybrid_k3.json
# Wider 256x4 network (Taylor-mode jets for the ddbar-phi Hessian, chunked fp64 L-BFGS, Adam checkpoint at PATH.adam)
python scripts/benchmark_phase7_amortized.py --samples 250000 --epochs 100 --lbfgs 20 --lbfgs-points 24000 --lbfgs-chunk 4096 --hidden 256 --depth 4 --reference-k 3 --reference-iters 200 --reference-points 200000 --reference-precision mixed --reference-cache ref_k3.pkl --save-model taylor256.pt --output data/benchmarks/phase7/amortized_benchmark_hybrid_k3_taylor256.json
```

Generated live visual QA graphs in `figures/qa/`:
1. `qa_01_cp3_laplacian_validation.png` — Exact $\mathbb{CP}^3$ spectrum ($0, 8, 20$) & pointwise strong-form PDE $\Lambda\partial\bar\partial f = -(\lambda/2) f$.
2. `qa_02_gpu_kernels_and_parity.png` — Closed-form $3\times 3$ Hermitian GPU kernels ($<10^{-13}$ error), CPU/CUDA trajectory parity & speedup.
3. `qa_03_general_cicy_landscape.png` — Unbiased volumes, residuals, Poincaré residue patch invariance & ESS across 12 CICYs ($K=1\dots 4$, $h^{1,1}=1\dots 5$).
4. `qa_04_free_quotients_and_wilson_lines.png` — Free quotients $X/\Gamma$ (volume, freeness, $\Omega$-phase) & exact $\mathbb{Z}_5$ Wilson-line KK block diagonalization.
5. `qa_05_toric_hypersurfaces_validation.png` — 6 smooth toric CYs ($h^{1,1}=1\dots 5$) & resolved $\mathbb{P}_{11222}[8]$ GLSM volume law $\kappa(1, t_1) = 8 + 12 t_1$.
6. `qa_06_adaptive_importance_sampling.png` — Tempered weight-tail suppression on $\mathbb{P}_{11222}[8]$ & Dwork quintic conifold approach ($\psi \to 1$).
7. `qa_07_ricci_flat_and_hym_live_qa.png` — Live Ricci-flat concentration ($\eta/\langle\eta\rangle \to 1$) & HYM curvature collapse ($\Lambda F \to c$).
8. `qa_08_phase3_quintic_phi_network.png` — Two-stage `AdamW (fp32) -> L-BFGS (fp64)` Fermat Quintic $\Phi$-network convergence, direct Ricci curvature collapse ($\mathcal{R}: 44.5 \to 4.6$), exact Kählerity ($\|d\omega\| \sim 10^{-7}$), and Chern–Gauss–Bonnet ($\chi_{\text{GB}} = -207 \pm 14$ vs exact $-200$).
9. `qa_09_phase3_metrics_and_verify.png` — Multi-architecture comparison (`FS/GLSM`, `Algebraic+Donaldson`, `PhiNet`, `Hybrid`, `Direct`) across Tetraquadric & toric $\mathbb{P}_{11222}[8]$, plus exact Kählerity vs non-Kähler `DirectMetric` drift.
10. `qa_10_phase4_standard_embedding_hym.png` — Quintic standard embedding $V = TX$ ($SU(3)$) non-abelian HYM convergence ($31.43 \to 8.29$, beating $g_{\text{CY}}$ floor), geodesic recovery of $c \cdot g_{\text{CY}}$ ($0.339 \to 0.064$), $\det H = \det H_0$ ($1.8\times 10^{-15}$), and patch covariance ($1.5\times 10^{-10}$).
11. `qa_11_phase4_hybrid_line_bundle_hym.png` — Tetraquadric hybrid Galerkin $J=3$ + neural strong-form line-bundle HYM across $L_1, L_2, L_3$ with exact $c_1(V) = 0$ gauge ($\max|\sum \psi_a| = 5.6\times 10^{-17}$).
12. `qa_12_phase4_monad_su3_hym_and_donaldson.png` — Quintic $SU(3)$ monad $\mathcal{O}(1)^5 \to \mathcal{O}(2)\oplus\mathcal{O}(3)$: nullspace-quotiented Donaldson balanced $k$-ladder ($k = 2, 3, 4$) vs. neural $SU(3)$ HYM, with $1.8\times 10^{-15}$ determinant preservation and $9.9\times 10^{-16}$ simultaneous patch+pivot covariance.
13. `qa_13_phase5_lobpcg_weyl_and_quintic_kk.png` — Fermat Quintic CY scalar KK spectrum ($S_5 \ltimes \mathbb{Z}_5^4$ 20-plet at $40.60$ & 4-plet at $73.10$), matrix-free GPU LOBPCG parity ($1.4\times 10^{-12}$), and 6D Weyl counting law $N(\Lambda) = \frac{1}{384\pi^3}\Lambda^3$.
14. `qa_14_phase5_hodge_laplacian_t6_and_cp3.png` — Exact $\mathbb{T}^6$ $(0,q)$-form Hodge spectra ($b^{0,q} = (1,3,3,1)$, shell $4\pi^2$ multiplicities $(12,36,36,12)$, Hodge duality $1.42\times 10^{-14}$) and $\mathbb{CP}^3$ $(0,1)$-form $SU(4)$ multiplets ($h^{0,1}=0$, 15-plet $7.92\approx 8$ & 45-plet $15.88\approx 16$).
15. `qa_15_phase5_bundle_dolbeault_kk_tower.png` — Tetraquadric HYM bundle-valued Dolbeault Laplacian $2\Delta_{\bar\partial, L}$ across $L_1, L_2, L_3$: exact massless chiral zero-mode counts $h^1 = (2,2,4)$ separated by $9\times$–$14\times$ physical KK mass gaps from massive charged KK towers.
16. `qa_16_toric_moduli_autograd_hym.png` — Simplicial Kreuzer–Skarke toric support, moduli-space metrics, autograd curvature and normalized HYM residuals.
17. `qa_17_phase6_cohomology_and_harmonic.png` — Automated bundle cohomology parity and strong-form harmonic representative solvers.
18. `qa_18_phase6_nonabelian_yukawa_budget.png` — Non-abelian Yukawa couplings and their error budget.
19. `qa_19_phase7_amortized_moduli_metrics.png` — Amortized FiLM-conditioned $\Phi$-network along the tetraquadric slope-zero curve $\tau\in[0.4,2.5]$: training history, zero-shot vs 10-step L-BFGS adapted $\sigma$ at unseen $\tau$, pseudo-arclength continuation and the Kähler-cone wall.
20. `qa_20_phase7_moduli_scan_and_pheno.png` — Jackknifed $\hat m_{KK}(\tau)$ and $\sigma_i(Y)$ scans with error bands, exact $\tau\leftrightarrow 1/\tau$ symmetry, Dwork quintic large-complex-structure $\zeta(3)\chi$ correction, and CKM/PMNS flavour observables exported as JSON/SLHA GUT boundary conditions.
21. `qa_21_conifold_ricci_flat.png` — Ricci-flat Dwork quintic metrics as $\psi \to 1$ (`scripts/study_conifold_metric.py`): tip curvature $\propto (1-\psi)^{-0.663\pm0.008}$ vs the deformed-conifold prediction $-2/3$ (Fubini–Study: $-1$), throat profiles and Ricci-flatness in bulk and throats.
22. `qa_22_amortized_nonabelian_hym.png` — One moduli-conditioned network for the HYM metric of the bicubic $SU(3)$ monad at every Kähler class (`scripts/benchmark_amortized_nonabelian_hym.py`): zero-shot vs dedicated vs fixed-$\tau$ models, with exact $\det$/covariance/scale invariance.
23. `qa_23_sdc_conifold.png` — Swampland Distance Conjecture on the mirror quintic (`scripts/study_sdc_conifold.py`, exact periods from `calabio.metrics.periods`): the conifold hypermultiplet becomes massless at finite Weil–Petersson distance $0.401$ from $\psi = 2$, $g_{\psi\bar\psi} \simeq A\log(1/|\psi-1|)$ with $A$ matching $|F_0'|^2/(\pi e^{-K})$ to 0.1%, the LCS D0 tower decays at rate $\sqrt{3/2}$ (bound $1/\sqrt2$), moduli-space curvature $+\infty$ at the conifold and $-2/3$ at LCS. Internally, the learned tip curvature diverges while the KK scale $\lambda_1$ stays flat.
24. `qa_24_monad_mass_hierarchies.png` — Generation mass hierarchies of the bicubic $SU(3)$ monad across Kähler moduli (`scripts/study_monad_mass_hierarchies.py`): exact $\mathbf{27}^3$ couplings from the residue formula (`monad_residue_yukawa`), normalized with the amortized HYM metric and harmonic representatives; dominant, random and gradient-optimized Higgs directions vs Standard-Model orders of magnitude.
25. `qa_25_residue_validation_and_scan.png`: An independent check of the exact $\mathbf{27}^3$ couplings, plus a holomorphic-only hierarchy scan.
    - **Monte Carlo check** (`scripts/validate_monad_residue_yukawa.py`): importance sampling with a mixture density around the near-zeros of the monad map reproduces the residue tensor at $23\sigma$, with cosine $0.995$.
    - **Hierarchy scan** (`scripts/scan_monad_holomorphic_hierarchies.py`): runs over complex structures and monad maps.
    - **HYM robustness** (`scripts/study_hierarchy_hym_robustness.py`): the hierarchy ratios stay within one jackknife error as HYM training proceeds.
26. `qa_26_conifold_calibration.png`: Enumerative checks and calibration at the conifold.
    - **GV invariants:** the Gopakumar–Vafa invariants of the quintic, sextic, octic and decantic come out of the exact periods (`hypergeometric_gv_invariants`), and the instanton expansion matches to $10^{-11}$.
    - **Vanishing $S^3$** (`scripts/study_conifold_sphere_volume.py`): the learned Ricci-flat metrics calibrate it to 0.3–2.6% up to $\psi = 1.001$, while Fubini–Study misses by $(\psi-1)^{-1/2}$.
27. `qa_27_three_family_monad.png`: Three $\mathbf{16}$ families from an $SU(4)$ monad on Bicubic$/(\mathbb Z_3\times\mathbb Z_3)$ (`scripts/study_three_family_monad.py`, `calabio.bundles.equivariant`).
    - **Topology survey:** checks every candidate bundle.
    - **Freeness:** the group acts freely.
    - **Bundle check:** the monad map is surjective, so $V$ is a vector bundle.
    - **Cohomology:** computed character by character, with $\Gamma$-invariant harmonic family modes.

## Exercises & CLI Workflows

1. **Exercise 1 — Line-bundle model search on the tetraquadric**:
   ```bash
   python scripts/search_models.py
   ```
2. **Exercise 2 — Scalar Laplacian validation on $\mathbb{CP}^3$** (exact eigenvalues $2k(k+3) = 0, 8, 20$ with multiplicities $1, 15, 84$, plus strong-form check $\Lambda \partial\bar\partial f = -(\lambda/2) f$):
   ```bash
   python scripts/validate_cp3.py
   ```
3. **Exercise 3 — Ricci-flat metrics by Monge-Ampère minimization**:
   - Tian-Yau / Schoen moduli scan:
     ```bash
     python scripts/fit_cicy_metric.py --manifold tian_yau --taus 0.5 0.71 1.0 1.41 2.0
     ```
   - Tetraquadric along the slope-zero curve ($\tau = 1.0, 1.44, 0.6$):
     ```bash
     python scripts/fit_tetraquadric_metric.py --output-dir data/runs
     ```
4. **Exercise 4 — KK spectrum, HYM metrics, harmonic zero modes, and physical Yukawas**:
   ```bash
   python scripts/run_physics.py --tau 1.0 --Jlap 2 3 4 --Js 0 1 2 --data-dir data/runs
   # Use --metric fs for the ambient Fubini-Study metric in the same Kahler class
   ```
5. **Exercise 5 — HYM truncation convergence study**:
   ```bash
   python scripts/study_hym_convergence.py --tau 1.0 --J 2 3 4 --data-dir data/runs
   ```
6. **Diagnostic figures**:
   ```bash
   python scripts/generate_figures.py --results-dir data/reference_results --output-dir figures
   ```

## Conventions

The complete reference, covering point weights, σ/E, Ricci measure, HYM, Yukawa normalisation,
moduli metrics, PDG conventions and the KK scale, is in [docs/conventions.md](docs/conventions.md). In brief:

- Kähler form: $\omega = i g_{a\bar b}\, dz^a \wedge d\bar z^b$; Riemannian metric $ds^2 = 2 g_{a\bar b}\, dz^a d\bar z^b$.
- Volume normalization: $g$ is rescaled in `Geometry` so $\mathrm{Vol}(X) = 1$; Laplacian eigenvalues are reported in units of $\mathrm{Vol}^{-1/3}$.
- Positive Laplace-Beltrami operator: $\Delta = -2 g^{a\bar b} \partial_a \partial_{\bar b}$.
- HYM equation for $H = H_0 e^{-\psi}$: $\Delta \psi = 2(\Lambda F_0 - c)$.
