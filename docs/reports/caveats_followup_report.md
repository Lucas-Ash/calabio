# Follow-up: validating the exact couplings, holomorphic scans, calibration checks and three families

This report follows [SDC near the conifold & monad mass hierarchies](sdc_and_mass_hierarchies_report.md)
and addresses its caveats in four steps:

1. Cheap consistency checks:
   - Gopakumar–Vafa invariants from the exact periods;
   - an independent Monte Carlo test of the exact $\mathbf{27}^3$ couplings;
   - the robustness of the hierarchy ratios to the quality of the HYM metric;
   - smoke tests for every study script.
2. A holomorphic-only scan over complex structures and monad maps.
3. The calibrated volume of the vanishing $S^3$ against the conifold period.
4. A three-family model: an $SU(4)$ monad on a free quotient.

| item | outcome |
|---|---|
| GV invariants (QA-26 a–b) | All 40 genus-0 invariants of the quintic, sextic, octic and decantic to degree 10 are integers. The exact periods equal the classical prepotential plus the instanton sum to $10^{-11}$. |
| Monte Carlo of $\lambda_{IJK}$ (QA-25 a–b) | There was a **bug**: the volume form of $V$ was missing, so the old integrand was not a global form. With the fix and importance sampling around the near-zeros of the monad map, the Monte Carlo reproduces the exact residue tensor at $23\sigma$, with cosine $0.995$ and null projections $\le 1.2\sigma$. |
| holomorphic scan (QA-25 c–e) | 45 models (36 bicubic, 9 quintic). The best Higgs direction gives $m_3/m_1 = 10^{-1.0}$ to $10^{-2.5}$. The hierarchy is set by how close the monad map comes to failing on $X$: $m_3/m_1\propto\delta_{\min}^{0.94}$ and $m_2/m_1\propto\delta_{\min}^{0.47}$ (correlation 0.88). Down-quark-like ratios would need $\delta_{\min}\approx10^{-3}$. |
| HYM robustness (QA-25 f) | From $H_0$ to 4000 Adam steps (HYM residual $1\to0.83$–$0.87$), the hierarchy ratios move by at most $0.04$ decades, at most one jackknife error, with no trend. |
| vanishing $S^3$ (QA-26 c) | The learned metrics calibrate the vanishing sphere: $R_{\text{CY}} = 0.974$–$0.998$ for $\psi = 1.1\to1.001$, against $R_{\text{FS}}\propto(\psi-1)^{1/2}$ ($0.024$ at $\psi=1.001$). The wrapped D3 mass $\propto e^{K/2}\lvert F_0\rvert$ is reproduced to about 2%. |
| three families (QA-27) | $V=\ker(\mathcal O(1,0)^3\oplus\mathcal O(0,1)^3\to\mathcal O(1,1)\oplus\mathcal O(2,2))$ on Bicubic/$(\mathbb Z_3\times\mathbb Z_3)$ has exactly three $\mathbf{16}$ families of $SO(10)$ and no anti-families. Every character of $\Gamma$ carries three modes, and the invariant representatives are $\Gamma$-invariant to $10^{-14}$. |

## 1. Enumerative check of the periods

`calabio.metrics.periods.hypergeometric_gv_invariants` computes the B-model Yukawa coupling
$$Y(q) = \frac{\kappa}{(1-\mu z)\,\varpi_0^2}\Big(\frac{q}{z}\frac{dz}{dq}\Big)^3
= \kappa + \sum_{d\ge1} n_d\, d^3 \frac{q^d}{1-q^d},$$
where $q = e^{\varpi_1/\varpi_0}$ and $\mu = d^d/\prod_i w_i^{w_i}$. It works in exact rational
arithmetic for the hypergeometric one-parameter models (`HYPERGEOMETRIC_MODELS`: the quintic,
sextic $\mathbb P_{11112}[6]$, octic $\mathbb P_{11114}[8]$ and decantic $\mathbb P_{11125}[10]$).
Möbius inversion then extracts the $n_d$.

- **Quintic.** The invariants are $2875,\ 609250,\ 317206375,\ 242467530000,\ 229305888887625,\dots$
  (Candelas–de la Ossa–Green–Parkes).
- **The other three models.** The sextic starts $7884,\ 6028452$; the octic $29504,\ 128834912$;
  the decantic $231200,\ 12215785600$ (Klemm–Theisen, Font).
- **Integrality.** All 40 invariants are integers. This is a non-trivial check of the Frobenius
  basis and mirror map behind the SDC study.
- **Instanton expansion.** QA-26 b checks the Picard–Fuchs continuation and the integral basis
  through the instanton expansion of the prepotential,
  $$F_1/X^0 = -\tfrac{5}{2}t^2 - \tfrac{11}{2}t + \tfrac{25}{12}
  - \frac{1}{(2\pi i)^2}\sum_d n_d\,d\,\mathrm{Li}_2(q^d).$$
  Summing to degree 12 reaches the double-precision floor for $\psi \ge 1.5$ and $10^{-6}$ at
  $\psi = 1.05$, close to the conifold, where the radius of convergence ends.

## 2. The monad $\mathbf{27}^3$ integral, done right

### A missing volume form

The representatives $\nu_I \in H^1(X, V)$ of `monad_representatives` are given in a pointwise
holomorphic kernel frame of $V = \ker f$. That frame is normalized by $K_{\text{free}} = 1$ on
$r_B - r_C$ "free" rows and changes from point to point.

The coupling needs $\Omega \wedge \epsilon_V(\nu_I, \nu_J, \nu_K)$, where $\epsilon_V$ is the
holomorphic volume form of $V$ ($\det V$ is trivial for $c_1(V) = 0$). In the kernel frame,
$\epsilon_V = \Omega_V\,\epsilon_{abc}$ with
$$\Omega_V = \frac{\operatorname{sign}(\text{free}, \text{piv})}{\det f_{:,\text{piv}}},$$
of degree $\sum b - \sum c = 0$.

The old Monte Carlo used $\epsilon_{abc}$ alone, so its integrand was not a global form. A change
of pivot set changed the pointwise density by up to 196%. With $\Omega_V$ (now `fiber_volume`) the
density agrees to $10^{-14}$ under a pivot change, including for $r_C = 2$
(`test_monad_fiber_volume_makes_eps_density_pivot_independent`).

The exact residue couplings never used the frame and are unaffected. The Phase-6 "cohomology
invariance" test had passed only because the estimator was so noisy. It now passes the volume form.

### Why the integral is heavy-tailed

The fix alone did not make plain Monte Carlo converge. The reason is geometric:

- **The zeros of $f$.** For the bicubic monad, the $33$ common zeros of the monad map lie in the
  ambient space, off $X$. Some come within an FS distance $\delta \approx 0.05$ of it.
- **Growth of the representatives.** The smooth lift $s_B = G_B^{-1}f^\dagger(fG_B^{-1}f^\dagger)^{-1}s_C$
  blows up near the zeros. So $\nu \sim \mathrm{dist}^{-2}$ there, and the integrand grows like
  $\mathrm{dist}^{-7}$.
- **What dominates $\lambda$.** A region of volume $\delta^6$ then contributes $\sim\delta^{-1}$.
  The exact $\lambda$ is dominated by these regions: the global residue theorem writes it as a sum
  over the zeros, with the largest residue weight carrying 20–80%.
- **The effect on uniform sampling.** Uniform $|\Omega|^2$ sampling almost never visits these
  regions. When it does, a single point dominates a batch.

### Mixture importance sampling (`calabio.geometry.local_charts`)

The estimator combines two kinds of points:

- **Uniform points.** Crofton points with their exact density `Drho` with respect to the coordinate
  measure $m = (3!/\pi^3)\,d^6x$. The constant is fixed analytically: it is the measure in which the
  FS volume form of $\mathbb P^3$ has unit mass. A hit-rate test confirms it
  (`test_coordinate_measure_constant`).
- **Local clouds.** For each zero, Gaussian clouds in a holomorphic graph chart of $X$ over the
  tangent plane at its projection onto $X$. The widths are $\delta/2, \delta, 2\delta, \dots, 0.4$.
  The envelope falls like $|y|^{-6}$, which keeps the weights of a $\mathrm{dist}^{-7}$ integrand
  bounded on every scale.

The weights are $1/p_{\text{mix}}$, with
$p_{\text{mix}} = a_0\,\texttt{Drho} + \sum_k a_k\,q_k(y_k)\,|\det \partial y_k/\partial x|^2/m$
evaluated exactly at every point. This is the balance-heuristic deterministic mixture, so the
estimator is unbiased. After a pilot batch, local points are allocated in proportion to each
chart's share of $\sum|\text{contribution}|$, with 30% kept uniform.

| bicubic monad, $h = 24$ | points | $\lvert\kappa\rvert$ significance | null projections | residual / noise | cosine$(\lambda_{\text{MC}},\lambda_{\text{res}})$ |
|---|---|---|---|---|---|
| uniform sampling, fixed integrand | 756,000 | 2.6$\sigma$ | 0.7, 0.8, 1.2 | 0.96 / 0.92 | 0.27 |
| mixture, equal allocation | 756,000 | 5.5$\sigma$ | 1.5, 0.5, 0.3 | 0.13 / 0.26 | 0.992 |
| mixture, adaptive allocation | 756,000 | **23.0$\sigma$** | 0.8, 1.2, 0.5 | 0.099 / 0.124 | **0.995** |

How to read the table:

- **Agreement within noise.** With adaptive allocation, the residual of
  $\lambda_{\text{MC}} - \kappa\lambda_{\text{res}}$ is below the noise level, and the significance
  grows like $\sqrt N$.
- **Entry by entry.** QA-25 b plots the 300 largest independent entries of $\lambda_{\text{res}}$
  against $\lambda_{\text{MC}}/\kappa$; they agree within their errors.
- **The bottleneck.** In the equal-allocation run, the largest single-point shares came almost
  always from the chart of the closest zero ($\delta = 0.066$ in affine units). The pilot batch
  gives that chart 78% of the local budget.

The exact residue route remains the tool of choice: one null vector per bundle, no noise. The
Monte Carlo is now an independent check of it, not a vacuous one.

## 3. Holomorphic-only scan

The Kähler-moduli study showed that the hierarchy is fixed by the holomorphic couplings
$\lambda_{IJK}$, which depend only on the complex structure of $X$ and on the monad map $f$.
`scripts/scan_monad_holomorphic_hierarchies.py` scans exactly those. For each model it computes:

- the exact residue tensor;
- the $c_3$ common zeros of $f$ in the ambient space;
- the Fubini–Study distance $\delta_{\min}$ of the closest zero to $X$;
- the share of the residue sum carried by the largest zero;
- the field metric $G$ (reference metric, ambient forms; within jackknife errors of the HYM and
  harmonic normalization per Section 4);
- the dominant, random (1500) and gradient-optimized (8 restarts) Higgs spectra of
  $Y=\lambda(G^{-1/2})^{\otimes3}$.

| family | models | $h^1$ | zeros found / expected | $\delta_{\min}$ | dominant $\log_{10}m_3/m_1$ (median) | best $\log_{10}m_2/m_1$ | best $\log_{10}m_3/m_1$ (median) | $\operatorname{cond}G$ (median) |
|---|---|---|---|---|---|---|---|---|
| bicubic, $\mathcal O(1,0)^2\oplus\mathcal O(0,1)^2\to\mathcal O(2,2)$ | 6 CY × 6 maps | 24 | 33/33 in all | 0.004–0.095 | −0.39 … −2.16 (−1.09) | −0.50 … −1.25 | −1.00 … −2.49 (−1.56) | 9.9 |
| quintic, $\mathcal O(1)^4\to\mathcal O(4)$ | 3 CY × 3 maps | 50 | 81/81 in all | 0.005–0.032 | −0.46 … −2.01 (−1.24) | −0.71 … −1.19 | −1.42 … −2.38 (−1.55) | 23 |

The findings:

- **One variable controls the hierarchy.** Across both families the optimized hierarchy tracks the
  distance of the closest monad-map zero from $X$ (QA-25 d):
  $$\log_{10}\frac{m_3}{m_1} \simeq 0.94\log_{10}\delta_{\min} - 0.18,\qquad
    \log_{10}\frac{m_2}{m_1} \simeq 0.47\log_{10}\delta_{\min} - 0.09,$$
  with correlation $0.88$ and scatter $0.15$ decades. Per family the correlation is $0.91$
  (bicubic) and $0.84$ (quintic).
- **Why.** The scaling exponents, close to $1$ and $\tfrac12$, have a local reading. As a zero
  approaches $X$, $V$ approaches a point where $f$ drops rank (a sheaf degeneration). The modes
  localized there pick up couplings that grow like inverse powers of $\delta$, while the other
  modes stay $O(1)$.
- **What does not matter.** How concentrated the residue sum is does *not* predict the hierarchy:
  the correlation of the top-zero share with the dominant $m_3/m_1$ is $-0.05$ (QA-25 e). What
  matters is the distance itself, which sets the size of the largest residue contributions relative
  to the field metric, not their share of the sum.
- **Random Higgs directions give no hierarchy** (median $m_3/m_1\approx10^{-0.3}$).
- **No model reaches a Standard-Model band.** Down quarks sit at about $(10^{-1.6}, 10^{-3})$ and
  charged leptons at about $(10^{-1.2}, 10^{-3.5})$. The fit says
  $m_3/m_1 = 10^{-3}$ needs $\delta_{\min}\approx10^{-3}$, where it predicts
  $m_2/m_1\approx10^{-1.5}$. That is within 0.1 decade of the down-quark pattern, but it is an
  extrapolation: no sampled model comes within a factor 4 of that distance.

**Interpretation.** In these monad families, realistic hierarchies need complex structures close
to the discriminant locus of the bundle, where $V$ is about to stop being a vector bundle. The
hierarchy is then a measure of fine-tuning in complex-structure and bundle moduli, not something
generic. The natural next step is to aim for that locus directly instead of sampling randomly
(next step 6), and to check whether moduli stabilization can put the vacuum there.

The scan took 3.4 hours on two CPU threads. Finding the zeros (`monad_map_zeros`) dominates for
the quintic, at about 200 s per model.

## 4. Hierarchies vs HYM quality

`scripts/study_hierarchy_hym_robustness.py` re-trains the amortized non-abelian HYM model of the
QA-24 study in stages, with cumulative budgets of 0, 250, 1000 and 4000 Adam steps. After each stage
it recomputes the physical couplings at $\tau\in\{1/8, 1, 8\}$: harmonic representatives, the
field metric $G$ and the normalized Yukawas.

| $\tau$ | HYM residual / $H_0$ | dominant $\log_{10}m_2/m_1$, $m_3/m_1$: $H_0$ → 4000 steps | shift / jackknife SE | best-direction shift |
|---|---|---|---|---|
| $1/8$ | $1\to0.85$ | $(-1.244, -1.528)\to(-1.224, -1.509)$ | 0.73, 0.66 | 0.021, 0.045 |
| $1$ | $1\to0.87$ | $(-1.247, -1.531)\to(-1.246, -1.522)$ | 0.05, 0.63 | 0.000, 0.004 |
| $8$ | $1\to0.83$ | $(-1.266, -1.536)\to(-1.227, -1.554)$ | 0.99, 0.56 | 0.013, 0.024 |

What this shows:

- **No systematic drift.** As the HYM residual falls, all shifts stay within about one
  jackknife error.
- **The metric only reshuffles.** The condition number of $G$ grows from 8–9 to 12–13 at the ends
  of the slice, but this does not change the singular-value ratios of the holomorphic tensor.
- **QA-24's conclusion 3 stands.** Normalization is a sub-leading effect for this bundle.
- **Caveat.** The HYM fit itself still improves only 13–17% over $H_0$, so a fully converged HYM
  metric is not tested. The absence of any trend over a 16× increase in training makes a large
  effect unlikely.

## 5. The vanishing $S^3$: calibration

For real $\psi > 1$, the vanishing cycle of the conifold degeneration is the component of the real
locus of $X_\psi$ around $(1,1,1,1,1)$, an $S^3$ that shrinks as $\psi\to1$. Complex conjugation
fixes it, so it is Lagrangian for any conjugation-invariant Kähler form, and $\Omega|_L$ is real up to
a constant phase. For the Ricci-flat metric, $L$ is special Lagrangian and calibrated:
$$\mathrm{Vol}_g(L) = \frac{\lvert\int_L\Omega\rvert}{\lvert\Omega\rvert_g},\qquad
R_g \equiv \frac{\mathrm{Vol}_g(L)\,\langle|\Omega|^2_g\rangle_X^{1/2}}{\lvert\int_L\Omega\rvert} = 1 .$$
For any other Kähler metric with the same class, $R_g \ge 1$ is not guaranteed pointwise. However,
$R_g$ measures how far the metric is from calibrating the cycle.

How `scripts/study_conifold_sphere_volume.py` computes the two sides:

- **The sphere.** It parametrizes $L$ by radial Newton from the Hessian at the node and integrates
  with a hyperspherical Gauss–Legendre rule.
- **The period.** $\lvert 5\psi\int_L\Omega\rvert / \lvert F_0\rvert = (2\pi)^3/5^3 = 1.984402$, which
  identifies the cycle with the vanishing period of the integral basis used in the SDC study. The
  phase coherence of $\Omega|_L$ is 1 to $10^{-6}$, and the imaginary part of the induced metric is
  zero to machine precision (Lagrangian).

| $\psi$ | $\lvert5\psi\int\Omega\rvert/\lvert F_0\rvert$ | $R_{\text{FS}}$ | $R_{\text{CY}}$ (learned) | Lagrangian residual (CY) |
|---|---|---|---|---|
| 1.1 | 1.984401 | 0.244 | 0.977 | $2.8\times10^{-3}$ |
| 1.05 | 1.984402 | 0.174 | 0.974 | $2.7\times10^{-3}$ |
| 1.02 | 1.984402 | 0.110 | 0.998 | $2.8\times10^{-3}$ |
| 1.01 | 1.984402 | 0.078 | 0.977 | $1.2\times10^{-3}$ |
| 1.005 | 1.984402 | 0.055 | 0.984 | $5.6\times10^{-4}$ |
| 1.002 | 1.984402 | 0.035 | 0.994 | $3.8\times10^{-4}$ |
| 1.001 | 1.984402 | 0.025 | 0.991 | $2.4\times10^{-4}$ |

The learned metrics are the $\psi>1$ models of `study_conifold_metric.py`, using the throat
features of the previous report. They come within $0.3$–$2.6\%$ of calibrating the shrinking
sphere at every $\psi$, all the way to $\psi = 1.001$.

The Fubini–Study metric of the same class misses by a factor that grows like
$(\psi-1)^{-1/2}$ (fitted exponent $0.498$). It knows nothing about the shrinking cycle.

Physically, a D3-brane on $L$ has mass $T_3\mathrm{Vol}_g(L)$, and for the CY metric this equals
the BPS mass $\propto e^{K/2}\lvert F_0\rvert$ that the SDC study uses. The learned metric
reproduces this BPS mass from the geometry alone to about 2%. This closes the gap between the
"moduli-space" and "internal-geometry" sides of QA-23.

The same models give an independent check of the throat scaling on the $\psi > 1$ side
(`data/benchmarks/conifold/conifold_scan_psi_gt1.json`):

- the tip curvature goes as $|1-\psi|^{-0.668\pm0.011}$ (deformed conifold: $-2/3$; the
  $\psi<1$ side gave $-0.663$);
- Fubini–Study gives $-0.961\pm0.009$;
- the tip size goes as $s_{\text{tip}}\propto|1-\psi|^{0.984}$.

## 6. Three families: an $SU(4)$ monad on Bicubic/$(\mathbb Z_3\times\mathbb Z_3)$

### Which quotients can work

For a positive monad, Kodaira vanishing gives $h^1(V) = |\operatorname{ind}V|$ and $h^1(V^*) = 0$.
Three families on $X/\Gamma$ therefore need $\operatorname{ind} V = -3|\Gamma|$ on the cover, with
$c_2(V)\le c_2(TX)$. `positive_monad_search` (QA-27 a) shows:

| cover | (semi-)positive monads found | smallest $\lvert\operatorname{ind}V\rvert$ | three families possible for |
|---|---|---|---|
| quintic | 14 | 30 | $\lvert\Gamma\rvert = 25$ ($\mathbb Z_5\times\mathbb Z_5$), not $\mathbb Z_5$ |
| bicubic | 198 | 18 | $\lvert\Gamma\rvert = 9$ ($\mathbb Z_3\times\mathbb Z_3$), not $\mathbb Z_3$ |
| tetraquadric ($r_C = 1$, degrees $\le 2$) | 512 | 8 | not $\lvert\Gamma\rvert = 4$ (index 12 not reached); index 24 ($\lvert\Gamma\rvert = 8$) is reached |

The free cyclic quotients already in `calabio.geometry.quotients` ($\mathbb Z_5$, $\mathbb Z_3$)
are too small. Both viable groups act through a non-abelian (Heisenberg) lift on the coordinates.

### Construction

`bicubic_z3xz3` builds the bicubic invariant under
$g_1: (x_k, y_k)\mapsto(x_{k+1}, y_{k+1})$ and $g_2: (x_k, y_k)\mapsto(\omega^k x_k, \omega^{-k}y_k)$.
The action is free: no fixed point of the 8 non-trivial elements lies on $X$, with
$\min|p|/|\nabla p| = 0.24$ there.

The generators close into a Heisenberg group $G$ of order 27 (`LinearGroup`). Its centre acts on
$\mathcal O(a,b)$ by $\omega^{a-b}$. The bundle is
$$0\to V\to\mathcal O(1,0)^{\oplus3}\oplus\mathcal O(0,1)^{\oplus3}\xrightarrow{f}\mathcal O(1,1)\oplus\mathcal O(2,2)\to0,$$
with rank 4, $c_2(V)\cdot J = (18, 18) \le (36, 36)$ and $\operatorname{ind}V = -27$.

- **Equivariant structure.** $\mathcal O(1,0)^3$ and $\mathcal O(0,1)^3$ carry the coordinate
  representations of $G$, so the centre acts trivially on all sections. $C$ carries characters of
  $\Gamma$ (the Wilson-line freedom; trivial here).
- **The map.** $f$ is a Reynolds-averaged random map,
  $f(Z) = \rho_C(g) f(g^{-1}Z)\rho_B(g)^{-1}$, equivariant to $10^{-10}$.

### Checks (3 random equivariant maps)

| check | result |
|---|---|
| $V$ is a bundle: $\min_X \sigma_{\min}(f)/\sigma_{\max}(f)$ (12k samples, then Nelder–Mead from the 12 worst) | 0.18, 0.025, 0.059 |
| $h^0(V) = \dim\ker(H^0(B)\to H^0(C))$ | 0 |
| $h^1(X, V)$ per character of $\mathbb Z_3\times\mathbb Z_3$ (exact linear algebra) | $3$ in each of the 9 characters, total $27$ (= cover computation) |
| families on $X/\Gamma$ (trivial character) | **3**, with $h^1(V^*) = 0$ |
| $\Gamma$-invariance of the representative density on orbits | $8\times10^{-15}$–$1.2\times10^{-14}$ |

That each character carries $27/9 = 3$ modes is what the holomorphic Lefschetz formula demands for a
free action. It is a sharp test of the equivariant linear algebra.

### Family sector

The invariant $(0,1)$-forms have been projected to harmonic ones (Hodge energy drops 25–27%) on the
Fubini–Study background with the reference bundle metric. They give a $3\times3$ family metric $G$
whose eigenvalues spread by factors of 2–4.5 (QA-27 c). With $E_8\supset SU(4)\times SO(10)$ the
families are $\mathbf{16}$s. The $\mathbf{16}\,\mathbf{16}\,\mathbf{10}$ Yukawa couplings need the
$\mathbf{10}$ multiplets from $H^1(\wedge^2V)$, which is not computed yet (see the next steps).

### Limitations

- **Stability is not proven.** $h^0(V) = h^0(V^*) = 0$ holds, but for semi-positive charges such as
  $\mathcal O(1,0)$, slope stability needs the full $H^0(\wedge^kV)$ checks.
- **Surjectivity is numerical.** The surjectivity of $f$ is checked on samples and by local
  minimization, not by elimination.
- **Not physical yet.** The family metric uses the FS background and the reference (non-HYM)
  bundle metric.

## 7. Next steps

The items below are ordered by how much they move the physics, highest first.

**A. Make the three-family model physical**

1. **$\mathbf{10}$ multiplets and Higgs doublets.** Compute $H^1(X,\wedge^2V)$ per character with the
   equivariant machinery. For a monad, this goes through the Koszul complex
   $0\to\wedge^2V\to\wedge^2B\to B\otimes C\to S^2C\to0$.
2. **Breaking $SO(10)$.** Add a $\Gamma$ Wilson line that breaks $SO(10)\to SU(3)\times SU(2)\times U(1)^2$,
   and track which character components survive as Higgs doublets.
3. **$\mathbf{16}\,\mathbf{16}\,\mathbf{10}$ couplings.** Compute them with the residue
   route, generalized from $\mathbf{27}^3$.
4. **Stability.** Prove slope stability of $V$: $h^0(\wedge^kV\otimes L)=0$ for the
   destabilizing line bundles $L$ in the Kähler cone of the quotient. Find the stable sub-cone.
5. **Physical family metric.** Recompute the family metric with a Ricci-flat background (the
   equivariant point sampler plus Γ-invariant features) and an HYM metric for the rank-4
   bundle (amortized non-abelian HYM, rank 4, $r_C = 2$).

**B. Make the hierarchy scan quantitative**

6. **Scan in the physical frame.** Repeat the holomorphic scan at the minima of a moduli potential
   (or along geodesics) instead of at random maps, and record where in complex-structure moduli the
   monad map develops near-zeros. The scan shows that this, not the bundle metric, drives the
   hierarchy.
7. **Faster zero finding.** Speed up `monad_map_zeros` (about 200 s per quintic model) with batched
   homotopy continuation on the GPU, and parallelize the scan over models.
8. **Importance-sampled MC everywhere.** Extend it to $r_C>1$ and general cokernel ranks, so that
   every exact residue tensor has an independent check.

**C. SDC and high curvature**

9. **Multi-parameter periods.** Implement GKZ periods and GV invariants for two-parameter toric
   hypersurfaces such as $\mathbb P_{11222}[8]$ and $\mathbb P_{11169}[18]$. Test the SDC along
   several infinite-distance directions (large volume, Tyurin degenerations), not just near the
   conifold.
10. **Amortized throat metrics.** A $\psi$-amortized Ricci-flat metric that covers the whole
    approach to the conifold in one network. Use it to measure tower masses (KK spectrum of the
    throat) against $e^{K/2}|F_0|$ at many points.
11. **Calibrated cycles beyond the $S^3$.** Volumes of other special-Lagrangian cycles (the real
    locus at real $\psi$) and of holomorphic curves, compared with GV counts. This turns QA-26 c
    into a general check of metric quality.

**D. Phenomenology database**

12. **Line-bundle standard models.** Import the heterotic line-bundle standard models on CICY
    quotients, with holomorphic-only Yukawa textures and selection rules, and benchmark against
    published coupling tables.
13. **RG running.** Run the hierarchies from the compactification scale to $M_Z$ before comparing
    with the SM bands in QA-24/25.

![QA-25](../../figures/qa/qa_25_residue_validation_and_scan.png)

![QA-26](../../figures/qa/qa_26_conifold_calibration.png)

![QA-27](../../figures/qa/qa_27_three_family_monad.png)

## Reproducing

```bash
python scripts/validate_monad_residue_yukawa.py             # about 40 min (1 core)
python scripts/validate_monad_residue_yukawa.py --uniform --n-uniform 6300 \
       --out data/benchmarks/pheno/monad_residue_validation_uniform.json
python scripts/scan_monad_holomorphic_hierarchies.py        # a few hours (2 cores)
python scripts/study_hierarchy_hym_robustness.py            # about 1 h
python scripts/study_conifold_metric.py --psi 1.1 1.05 1.02 1.01 1.005 1.002 1.001 \
       --save-models data/models/conifold                   # learned metrics for psi > 1
python scripts/study_conifold_sphere_volume.py
python scripts/study_three_family_monad.py                  # about 10 min
python scripts/plot_validation_and_three_family.py          # QA-25, QA-26, QA-27
```
