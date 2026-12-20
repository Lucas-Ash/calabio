# Changelog

All notable changes to `calabio` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0, minor versions may change the API.

## [Unreleased]

### Added
- MIT licence (`LICENSE`); SPDX `license = "MIT"` in `pyproject.toml` (build backend now
  `setuptools>=77` for PEP 639 metadata) and `license: MIT` in `CITATION.cff`.
- `calabio.metrics.conifold`: Ricci-flat metrics near the conifold point of the Dwork quintic.
  - `ThroatFeatureMap`: spectral features plus $(s+\delta^2)^{1/3}$ of the normal-bundle
    coordinate $s$, the squared distance to a node, with analytic jets.
  - `dwork_conifold_nodes` and `sample_throat_points`: unweighted collocation points in the
    125 throats.
  - `train_conifold_metric` and `conifold_diagnostics`: the pointwise log-Monge–Ampère equation
    imposed on throat points, with a throat $\sigma$ reported alongside the bulk $\sigma$.

  `PhiNetworkMetric` now accepts a custom `features=` map. `scripts/study_conifold_metric.py`
  walks $\psi = 0.9 \to 0.999$. The tip curvature scales as $(1-\psi)^{-0.663\pm0.008}$,
  against the deformed-conifold prediction $-2/3$; Fubini–Study gives $-1.003\pm0.001$ (QA-21,
  also `manifolds/11_conifold_ricci_flat_curvature.png`).
- `calabio.metrics.verify.riemann_invariants`: pointwise $|Rm|$, Ricci scalar and $|Ric|$ by exact
  nested autograd.
- `calabio.metrics.amortized_hym_nonabelian`: non-abelian HYM metrics across moduli. It provides
  `ConditionalNonAbelianHYMModel` (a FiLM-conditioned `NonAbelianHYMModel`),
  `AmortizedNonAbelianHYMDataset`, `train_amortized_nonabelian_hym` (pseudo-Huber by default),
  `amortized_nonabelian_diagnostics`, `adapt_nonabelian_hym_to_moduli` and
  `amortized_background_metric`.
  - **Exact at every moduli point:** $\det H = \det H_0$, patch/pivot covariance, and
    $H(\lambda t) = H(t)$.
  - **Accuracy:** on the bicubic $SU(3)$ monad, zero-shot at unseen Kähler classes lands within
    0.3–3.1% of dedicated per-class models (`scripts/benchmark_amortized_nonabelian_hym.py`,
    QA-22).
- `docs/reports/conifold_and_nonabelian_moduli_report.md`.
- `calabio.geometry.line_roots`: a shared line-root solver (FFT + companion eigenvalues,
  then Aberth refinement on the exact polynomial). The toric sampler, the CICY samplers
  (`general`, Schoen, Tian–Yau, tetraquadric) and the general K = 1 slice solver now all use it.
  CICY roots move from about 1e-14 to about 3e-16 from $X$. CICY sampling is 15–25% slower
  end to end.
- Tier-0 benchmark `toric_p11226_orbifold_volume`, on a non-unimodular Kreuzer–Skarke model
  with $\mathbb{Z}_3$ orbifold cones. It checks:
  - $\chi = -252$ and the intersection ring ($J_1^3 = 4$, $J_1^2 J_2 = 2$, as in
    Candelas–Font–Katz–Morrison 1994);
  - unpolished line roots on a degree-18 orbifold chart;
  - the MC volume against $\kappa(t)$, with batch errors.

  Tier 0 now has 15 benchmarks, and the CPU baselines are regenerated.

- `calabio.plotting.slices`: 3D pictures of complex-curve slices through CY threefolds.
  - Reduce any K = 1 manifold (projective, product or toric) to the slice $p(a, b) = 0$.
  - Triangulate its sheets.
  - Colour by Gaussian curvature or by $\operatorname{Im} b$.
  - Render with the Hanson or the sheets ("cover") projection.
  - A z-buffer renderer draws self-intersecting projections correctly.
- `manifolds/`: generated pictures with a guide to reading them. Includes Fermat curves
  ($n = 3, 4, 5$), the Fermat quintic (with a rotating GIF), generic vs Fermat quintic, the
  conifold neck pinching as $\psi \to 1$ (with an animated GIF), bicubic and tetraquadric
  elliptic fibres, and the toric $\mathbb{P}_{11222}[8]$ and $\mathbb{P}_{11169}[18]$.
  Regenerate them with `python manifolds/make_slices.py`.
- `calabio.plotting.slices.system_slice_mesh`: curve slices through complete intersections
  of any codimension. It needs a per-manifold all-solutions callback, then does Newton polish
  of the full system, implicit derivatives, and Gaussian curvature of the curve in flat
  $\mathbb{C}^{K+1}$. It produces the new `manifolds/09_schoen_slice.png` (2 equations, 3 sheets)
  and `manifolds/10_tian_yau_slice.png` (3 equations, 9 sheets). `make_slices.py --only ...`
  regenerates single figures.
- `calabio.metrics.periods`: exact periods of the mirror quintic (Dwork family). It provides
  the Frobenius basis to $O(\epsilon^3)$ for $|z| < 0.9\,z_c$ and Picard–Fuchs continuation
  around the conifold, together with:
  - the integral symplectic periods $(F_0, F_1, X^0, X^1)$ and $e^{-K}$ (`dwork_periods`,
    `dwork_kahler_potential`, `integral_periods`, `kahler_metric_matrix`);
  - the Weil–Petersson metric, the BPS masses $m_{D6}$ and $m_{D0}$ (`dwork_wp_metric`), the
    Gaussian curvature (`dwork_wp_curvature`) and geodesic distance along the real line with an
    analytic conifold tail (`dwork_wp_distance`);
  - the conifold monodromy (`dwork_conifold_monodromy`): rank one, with vanishing cycle $F_0$ to
    $4\times10^{-12}$.
- `scripts/study_sdc_conifold.py`: the Swampland Distance Conjecture near the conifold (QA-23).
  - The conifold lies at finite WP distance ($0.401$ from $\psi = 2$).
  - The log coefficient of $g_{\psi\bar\psi}$ matches $|F_0'|^2/(\pi e^{-K})$ to 0.1%.
  - The LCS D0 tower decays at rate $1.2260 \to \sqrt{3/2}$, against the sharpened bound
    $1/\sqrt2$.
  - The moduli-space curvature runs from $+\infty$ at the conifold to $-2/3$ at LCS.
  - The library's Monte Carlo $\int|\Omega|^2$ is proportional to the exact $e^{-K}$ through the
    conifold ($\chi^2 = 2.7/10$).
  - Internally, the tip curvature of the learned Ricci-flat metric diverges while the KK scale
    $\lambda_1$ stays flat at about 39.5.

  `data/models/conifold/` holds the seven conifold metric models that the study loads.
- `calabio.bundles.yukawas`: exact $\mathbf{27}^3$ couplings of $SU(3)$ monads
  $0\to V\to B\to\mathcal{O}(c)\to0$.
  - `monad_residue_yukawa`: $\lambda_{IJK} = \ell(a_Ia_Ja_K)$, where $\ell$ is the socle functional
    of $\mathbb{C}[x]/(f_i, p)$ in degree $3c$.
  - `monad_map_zeros` and `residue_functional_from_zeros`: an independent cross-check by global
    residues at the common zeros of the monad map.
  - `calibrate_residue_yukawa`: fits the overall constant against Monte Carlo.

  On the bicubic monad, 33 of 33 zeros are found and the two routes agree to $10^{-9}$. The Monte
  Carlo 27³ integral is noise-dominated even at $10^4$–$10^6$ points, which
  `scripts/validate_monad_residue_yukawa.py` quantifies by projection onto the residue tensor and
  onto null tensors.
- `calabio.pheno.hierarchies`: Higgs-induced mass spectra of a $\mathbf{27}^3$ tensor
  (`higgs_mass_spectrum`, `dominant_higgs_direction`, `random_higgs_spectra`,
  `optimize_higgs_hierarchy`) and order-of-magnitude Standard-Model bands
  (`SM_LOG10_RATIO_BANDS`).
- `scripts/study_monad_mass_hierarchies.py`: generation hierarchies of the bicubic $SU(3)$ monad
  across Kähler moduli (QA-24). It uses exact couplings, the amortized HYM metric, and harmonic
  representatives, with jackknife errors.
- `scripts/plot_sdc_and_hierarchies.py` and `docs/reports/sdc_and_mass_hierarchies_report.md`.

- `calabio.metrics.periods.hypergeometric_gv_invariants` (and `HYPERGEOMETRIC_MODELS`): genus-0
  Gopakumar–Vafa invariants of the one-parameter hypersurfaces (quintic, sextic, octic, decantic)
  from the B-model Yukawa coupling in exact rational arithmetic. It reproduces
  $2875, 609250, 317206375, \dots$ and all 40 invariants to degree 10 are integers. The exact Dwork
  periods match the classical prepotential plus the instanton sum to $10^{-11}$ at $\psi = 1.5$.
- `calabio.geometry.local_charts`: pieces for importance sampling on CICY hypersurfaces with exact
  densities.
  - `HypersurfaceGraphChart`: $X$ as a holomorphic graph over a tangent plane, with exact inverse,
    sheet test and Jacobian to the sampler's coordinates.
  - `MultiScaleGaussian`: truncated complex Gaussians with geometric widths.
  - `sampler_density`: the Crofton density `Drho` at arbitrary points.
  - `chart_density` and `COORDINATE_MEASURE` $= 3!/\pi^3$: the sampler's coordinate measure,
    verified against hit rates.
- `scripts/validate_monad_residue_yukawa.py` rewritten as a mixture importance sampler: uniform
  Crofton points plus multi-scale clouds around the projections onto $X$ of the zeros of the
  monad map, with adaptive allocation. The Monte Carlo $27^3$ tensor now reproduces the exact
  residue couplings (QA-25 a–b); before, it was consistent with noise.
- `scripts/scan_monad_holomorphic_hierarchies.py`: a holomorphic-only hierarchy scan over complex
  structures and monad maps (bicubic and quintic $SU(3)$ monads) with exact couplings, zero
  distances and residue concentration (QA-25 c–e).
- `scripts/study_hierarchy_hym_robustness.py`: hierarchy ratios as the amortized HYM metric is
  trained further, with jackknife errors (QA-25 f).
- `scripts/study_conifold_sphere_volume.py`: special-Lagrangian calibration of the real vanishing
  $S^3$ of the Dwork quintic for $\psi > 1$.
  - $|5\psi\int_{S^3}\Omega| / |F_0| = (2\pi)^3/5^3$ to $10^{-7}$.
  - It compares $\mathrm{Vol}_g(S^3)$ with the calibration bound for the Fubini–Study and the learned
    metrics (QA-26).
- `calabio.bundles.equivariant`: three-family positive monads on free quotients.
  - `positive_monad_search`: topological search with the anomaly bound and index $-3|\Gamma|$.
  - `LinearGroup`: linear (e.g. Heisenberg) lifts of projective actions, with characters.
  - `section_action`, `equivariant_monad` (Reynolds-averaged maps), `invariant_monad_cohomology`
    (exact per-character $H^1(X, V)$) and `monad_surjectivity`.
- `calabio.geometry.quotients.bicubic_z3xz3`: the free $\mathbb{Z}_3\times\mathbb{Z}_3$ quotient of the
  bicubic ($\chi = -18$).
- `scripts/study_three_family_monad.py`: an $SU(4)$ monad
  $0\to V\to\mathcal{O}(1,0)^3\oplus\mathcal{O}(0,1)^3\to\mathcal{O}(1,1)\oplus\mathcal{O}(2,2)\to0$ on
  Bicubic/$(\mathbb{Z}_3\times\mathbb{Z}_3)$, giving three $\mathbf{16}$ families of $SO(10)$ and no
  anti-families. It checks the free action, that $V$ is a bundle, $h^0(V) = 0$, $h^1 = 3$ in each of
  the 9 characters, $\Gamma$-invariant representatives to $10^{-14}$, and the family metric (QA-27).
- `section_bases=` option of the monad cokernel construction, to restrict $H^0(B)$ and $H^0(C)$ to
  subspaces such as isotypic components.
- `scripts/plot_validation_and_three_family.py` (QA-25, QA-26, QA-27),
  `tests/test_script_smoke.py` (slow tier: every study script in `--quick` mode), and
  `docs/reports/caveats_followup_report.md`.

### Fixed
- **Monad $27^3$ Monte-Carlo integrand was not a global form.** `representatives` express
  $\nu\in H^1(X,V)$ in a pointwise kernel frame ($K_{\text{free}} = 1$) whose pivots change from
  point to point. The $\epsilon$-contraction $\epsilon_{abc}\nu^a\nu^b\nu^c$ also needs the
  holomorphic volume form of $V$ in that frame, $\Omega_V = \operatorname{sign}(\text{free},
  \text{piv})/\det f_{:,\text{piv}}$, now returned as `fiber_volume` (`monad_fiber_volume`) and
  accepted by `nonabelian_holomorphic_yukawa(..., fiber_volume=)`.
  - Without it, the pointwise density changed by up to 196% under a pivot change; with it, it
    agrees to $10^{-14}$, including for $r_C = 2$.
  - The exact residue couplings were not affected.
  - The Phase-6 test and the Monte-Carlo cross-check of `study_monad_mass_hierarchies.py` now pass
    the volume form.
- `physical_yukawa` and `monad_residue_yukawa` contracted with a single four-operand `einsum`
  ($O(h^6)$). They now contract sequentially: about 200 s down to under 1 s for the quintic
  monad ($h = 50$).
- Toric Monte-Carlo volume bias on non-unimodular Kreuzer–Skarke models. `make_toric_points`
  found the roots of each sampled $\mathbb{CP}^4$ line from companion-matrix eigenvalues
  alone, which is too inaccurate on the degree-18/24 charts of $\mathbb{P}_{11169}[18]$ and
  $\mathbb{P}_{11226}[12]$: 4–9% of roots were off by more than $10^{-3}$. The later Newton
  polish in the CY chart then moved those points off their lines, so they no longer followed
  the Crofton density used for the weights, and the volume of the GLSM metric came out about
  8% above $\kappa(t)$.
  - Roots are now refined along their own line with simultaneous Aberth iterations on the
    exact homogeneous polynomial, using the reversed chart $s \to 1/s$ for large roots.
  - Every toric catalog model and the `from_polytope` build of $\mathbb{P}_{11169}[18]$ now
    agree with $\kappa(t)$ within 2 batch standard errors (about 1%).
  - Smooth models with low chart degree are essentially unchanged.
- Tutorial 3 now quotes error bars from independent batches, because the roots of one line
  are correlated.

### Tests
- `tests/test_periods_residue_yukawa_hierarchies.py`: GV invariants of four hypersurfaces, the
  instanton expansion of the exact prepotential, and pivot independence of the $\epsilon$-density
  with `fiber_volume` (bicubic and an $r_C = 2$ monad).
- `tests/test_local_charts.py`: sampler density, chart round trip and sheet test, the Jacobian
  against finite differences, Gaussian normalization, and (slow) the coordinate-measure constant.
- `tests/test_three_family_equivariant.py`: index spectra, the Heisenberg lift and free action,
  equivariance of the map, $3$ modes per character, and $\Gamma$-invariance of the representatives.
- `tests/test_script_smoke.py` (slow): all study scripts in `--quick` mode.
- `tests/test_periods_residue_yukawa_hierarchies.py` (10 tests): the LCS limit of the exact periods, series/ODE agreement, conifold monodromy and the vanishing of $F_0$, the WP log coefficient, curvature signs, exactness of the residue Yukawa against point residues, rejection of unsupported bundles, and the Higgs spectra and optimizer.
- `tests/test_conifold_and_amortized_nonabelian.py`: Fubini–Study $\mathbb{CP}^3$ curvature, the Dwork nodes, throat feature jets and invariance, the tip scalings, and the exact structure of the conditional non-abelian model. The two training tests are marked `slow`.
- `test_toric_line_roots_lie_on_hypersurface_before_polish`: unpolished roots on the
  degree-24 chart must lie within $10^{-8}$ of $X$. The old sampler reached 0.2.
- `test_non_unimodular_toric_volume_unbiased` (slow tier): batched volume check on
  $\mathbb{P}_{11169}[18]$ and $\mathbb{P}_{11226}[12]$.
- The quick non-unimodular volume tolerance was tightened from 25% to 15% (400 lines).

## [0.9.0] — Phase 8: ecosystem, benchmarks and documentation

### Added
- `calabio.benchmarks` and the `calabio-bench` command line:
  - a versioned benchmark registry with 14 Tier-0 benchmarks (exact results, CPU) and 4 Tier-1
    benchmarks (GPU literature reproductions);
  - typed checks (`abs`, `rel`, `le`, `ge`, `eq`, and `sigma` with statistical errors);
  - per-metric regression directions;
  - a results schema `calabio.benchmark_results/1.0` that includes provenance, wall time and
    peak memory;
  - run-to-run comparison, and an HTML/Markdown dashboard with history plots;
  - stored baselines in `data/benchmarks/baselines/`.
- `calabio.metrics.fit_optimal_algebraic_metric` / `algebraic_metric_fn`: the Headrick–Nassar
  optimal algebraic metric (Donaldson initialisation, then Cholesky-parameterised fp64 L-BFGS),
  promoted from the benchmark script into the library.
- `calabio.metrics.estimators.sigma_energy_with_errors`: σ and $E$ with block-jackknife errors.
- `calabio.io` interop:
  - the portable point-set format `calabio.pointset/1.0`
    (`export_pointset` / `load_pointset`, with a manifold fingerprint check);
  - the cymetric `dataset.npz` layout (`to_cymetric_dataset` / `from_cymetric_dataset`);
  - `points_from_coordinates` for foreign points;
  - `sigma_on_pointset`.
- `calabio.zoo`: self-contained neural-metric checkpoints (`calabio.neural_checkpoint/1.0`),
  SHA-256-verified manifests (`calabio.model_zoo/1.0`), safe archive download and caching, and
  `load_pretrained`. Also `scripts/build_model_zoo.py` to train, verify and package the standard
  entries.
- `geometry.p5_33_mirror`: the cymyc $\mathbb{P}^5[3,3]$ mirror family.
- Documentation site (MkDocs Material + mkdocstrings):
  - installation, quickstart, a full conventions reference, architecture, testing tiers,
    interop, model zoo, the benchmark suite and the community benchmark protocol;
  - an API reference and the existing reports.
- Five tutorial notebooks, with a fast CPU mode and Colab badges, plus a slow-tier test that
  runs them.
- CI/CD:
  - per-push lint, CPU tests on Python 3.10–3.13, a quick Tier-0 benchmark compared with the
    baseline, and a strict docs build;
  - a nightly GPU workflow (full test suite, Tier-0 and Tier-1 benchmarks, dashboard artifact);
  - docs deployment to GitHub Pages;
  - tagged releases (build, check, publish to PyPI).
- Community files: `CONTRIBUTING.md`, `CITATION.cff`, issue templates (including benchmark
  submissions), a pull-request template, and a JOSS paper draft in `paper/`.

### Changed
- Tests are split into tiers. Unmarked tests form the CPU per-PR tier (114 tests, ≈ 1.5 min).
  `slow` tests are correct on CPU but long. `gpu` tests have accuracy thresholds calibrated for
  CUDA budgets; they are skipped without a GPU unless `CALABIO_RUN_GPU_TESTS_ON_CPU=1` is set.
- Visual QA tests write figures to a temporary directory. They no longer overwrite the committed
  `figures/qa/` images unless `CALABIO_WRITE_QA_FIGURES=1` is set, which
  `scripts/generate_qa_figures.py` does.
- Reports moved to `docs/reports/`. Absolute `file:///` links were replaced by repository-relative
  links.
- Lint: a `ruff` configuration (pyflakes and bugbear rules) was added and the code base cleaned
  to pass it.

### Fixed
- `io.load_metric_checkpoint` and `zoo.load_neural_checkpoint` now rebuild complex polynomial
  coefficients exactly. The old `re + 1j*im` reconstruction flipped signed zeros, which changed
  the manifold's SHA-256 fingerprint after a round trip.

### Known issues
- For the non-unimodular $h^{1,1}=2$ toric models $\mathbb{P}_{11169}[18]$ and
  $\mathbb{P}_{11226}[12]$, the Monte-Carlo volume of the GLSM metric comes out 4–6% above
  $\kappa(t)$, which is several standard errors. The smooth models and the $h^{1,1}=1$ orbifolds
  agree to about 1%. *Fixed after 0.9.0 (see Unreleased): the cause was inaccurate
  line roots, not the orbifold density.*
- The Phase 7 amortized accuracy gate is still open; see `docs/reports/phase7_accuracy_gate_report.md`.

## [0.8.0] — Phase 7
Amortized moduli-space metrics (FiLM / hypernetwork / concat / cross-attention), interpolated
algebraic reference metrics, amortized line-bundle HYM, continuation and stability walls,
Taylor-mode jets, and a phenomenology package (flavour observables, KK scale, SLHA2/JSON export).

## [0.7.0] — Phase 6
Automated line-bundle and monad cohomology, strong-form harmonic solvers, non-abelian Yukawa
couplings and error budgets.

## [0.6.0] — Phase 5
Matrix-free GPU LOBPCG, Weyl-law diagnostics, $(0,q)$ Hodge and bundle-valued Dolbeault
Laplacians.

## [0.5.0] — Phase 4
Unified `VectorBundle`, hybrid line-bundle HYM, non-abelian $SU(r)$ HYM, and Donaldson flow.

## [0.4.0] — Phase 3
Neural, hybrid and direct Ricci-flat metrics, Donaldson initialisation, and independent
differential-geometric verification.

## [0.3.0] — Phase 2
General CICYs, free quotients, smooth toric hypersurfaces, and adaptive importance sampling.

## [0.2.0] — Phase 1
GPU execution engine, closed-form 3×3 kernels, HDF5 / SafeTensors I/O with provenance.
