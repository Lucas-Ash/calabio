# calabio

Numerical Calabi-Yau metrics, differential operators, Hermitian-Yang-Mills (HYM) line-bundle metrics, harmonic zero modes, and physical Yukawa couplings on Complete-Intersection Calabi-Yau threefolds (CICYs), organized as a long-term Python library with an exercise-driven QA suite.

## Repository Layout

```
calabio/
├── pyproject.toml                  # Package metadata, dependencies, CLI entrypoints, pytest config
├── src/calabio/                    # Core installable Python library
│   ├── geometry/                   # CICYs, monomials, Poincare residue (with phase), Crofton samplers
│   ├── metrics/                    # Algebraic Kahler ansatz, Monge-Ampere L-BFGS optimizer, moduli paths
│   ├── bases/                      # ProductBasis & non-redundant orthonormalized TensorBasis
│   ├── operators/                  # Background Geometry, Galerkin scalar Laplacian, HYM Poisson solver
│   ├── bundles/                    # Cohomology, Koszul model search, zero modes, Yukawa couplings
│   ├── pipelines/                  # End-to-end metric & physics workflow orchestration
│   └── plotting/                   # Diagnostic PNG figure generators
├── scripts/                        # Thin CLI wrappers matching the original exercise workflows
├── data/
│   └── reference_results/          # Original reference JSON outputs (QA regression baselines)
├── figures/                        # Generated diagnostic figures
├── tests/                          # Pytest QA suite mapped to Exercises 0–5 + figure verification
└── cy_physics.zip                  # Original archive (preserved)
```

## Installation

```bash
pip install -e ".[dev]"
```

## Running the QA Suite

The QA suite in `tests/` tests every exercise from the original development progression, verifies fundamental geometric and physical invariants (patch independence of $\Omega$, exact $\mathbb{CP}^3$ Laplacian spectrum, Monge-Ampère reduction below Fubini-Study, $\bar\partial$-primitive PDE exactness, $c_1(V)=0 \Rightarrow \sum \psi_a = 0$, cohomology invariance of holomorphic Yukawas, unitary invariance of Yukawa singular values), cross-checks against `data/reference_results/`, and validates generated PNG figures:

```bash
pytest
```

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

- Kähler form: $\omega = i g_{a\bar b}\, dz^a \wedge d\bar z^b$; Riemannian metric $ds^2 = 2 g_{a\bar b}\, dz^a d\bar z^b$.
- Volume normalization: $g$ is rescaled in `Geometry` so $\mathrm{Vol}(X) = 1$; Laplacian eigenvalues are reported in units of $\mathrm{Vol}^{-1/3}$.
- Positive Laplace-Beltrami operator: $\Delta = -2 g^{a\bar b} \partial_a \partial_{\bar b}$.
- HYM equation for $H = H_0 e^{-\psi}$: $\Delta \psi = 2(\Lambda F_0 - c)$.
