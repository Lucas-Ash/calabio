# Swampland Distance Conjecture near the conifold, and mass hierarchies from a non-abelian bundle

This report covers two studies built on the conifold metrics and the amortized non-abelian HYM
metrics of the [previous report](conifold_and_nonabelian_moduli_report.md):

1. **The distance conjecture on the mirror quintic.** Exact periods give the moduli-space side:
   the Weil–Petersson geometry and BPS masses from the Gepner point through the conifold to large
   complex structure (LCS). The learned Ricci-flat metrics give the internal side: curvature and
   the Kaluza–Klein scale as the conifold is approached.
2. **Mass hierarchies from the bicubic $SU(3)$ monad across Kähler moduli.** The couplings are
   exact $\mathbf{27}^3$ couplings from a residue formula. They are normalized with the learned HYM
   metric and harmonic representatives.

| | script | raw results | figure |
|---|---|---|---|
| 1 | `scripts/study_sdc_conifold.py` | `data/benchmarks/conifold/sdc_conifold.json` | QA-23 |
| 2 | `scripts/study_monad_mass_hierarchies.py` | `data/benchmarks/pheno/monad_mass_hierarchies.json` | QA-24 |
| 2 | `scripts/validate_monad_residue_yukawa.py` | `data/benchmarks/pheno/monad_residue_validation.json` | QA-24 (f) |

`scripts/plot_sdc_and_hierarchies.py` draws both figures from the JSON files. All runs were on a
4-core CPU.

## 1. The distance conjecture near the conifold

### Setting

The Dwork family $\sum_i z_i^5 - 5\psi\prod_i z_i = 0$ has a one-dimensional complex-structure
moduli space. It meets three special points:

- **the Gepner point** $\psi = 0$;
- **the conifold** $\psi = 1$, where 125 three-spheres shrink (previous report);
- **large complex structure** $\psi\to\infty$, mirror to the large-volume quintic.

The distance conjecture predicts different behaviour at the two singular ends:

- **LCS lies at infinite distance.** A tower of states, mirror to the D0 branes, must become light
  as $m \sim e^{-\lambda d}$. The sharpened bound in four dimensions is $\lambda \ge 1/\sqrt{2}$.
- **The conifold lies at finite distance.** A single hypermultiplet becomes massless there: the D3
  brane on the vanishing $S^3$, mirror to the D6 (Strominger 1995). No tower is required, and none
  should appear.

### Exact periods: `calabio.metrics.periods`

The new module `calabio.metrics.periods` computes the periods of the mirror quintic exactly.

1. **Frobenius basis.** In $z = (5\psi)^{-5}$ the Picard–Fuchs operator is
   $\theta^4 - 3125\,z\,(\theta+\tfrac15)(\theta+\tfrac25)(\theta+\tfrac35)(\theta+\tfrac45)$.
   The basis is $\varpi(z,\epsilon)=\sum_n c_n(\epsilon) z^{n+\epsilon}$ with
   $c_n(\epsilon)=\frac{\Gamma(5(n+\epsilon)+1)\Gamma(1+\epsilon)^5}{\Gamma(1+5\epsilon)\Gamma(n+\epsilon+1)^5}$,
   expanded to $O(\epsilon^3)$ with polygamma functions. This is vectorized and used for
   $|z| < 0.9\,z_c$.
2. **Continuation to the conifold.** Nearer the conifold, the code integrates the Picard–Fuchs ODE
   in $\log z$ (DOP853, rtol $10^{-12}$). The path runs from $\psi = 1.25$ around $z_c = 5^{-5}$ on
   an arc above or below; both arcs agree.
3. **Integral symplectic basis.**
   - $F_0 = 5w_3 + \tfrac{25}{12}w_1 + \zeta(3)\chi/(2\pi i)^3\,w_0$, the D6 central charge, which
     vanishes at the conifold.
   - $F_1$, $X^0 = w_0$, $X^1 = w_1$.
   - Kähler potential $e^{-K} = w^\dagger M w$, with $\kappa = 5$, $\chi=-200$, $c_2\cdot J = 50$.
4. **Derived quantities.**
   - **Weil–Petersson metric:** $g_{\psi\bar\psi} = \partial_\psi\partial_{\bar\psi}K$.
   - **Gaussian curvature:** $K_G = -g^{-1}\partial\bar\partial\log g$.
   - **Distance:** $\int\sqrt{2g}\,|d\psi|$ in Planck units, so that the action reads
     $\tfrac12 R - \tfrac12(\partial\phi)^2$.
   - **BPS masses:** $m = e^{K/2}|Z|$.
   - **Monodromy:** the conifold monodromy is read off numerically from the jump of the periods
     around $\psi = 1$.

Checks, all in `tests/test_periods_residue_yukawa_hierarchies.py`:

- **LCS:** $e^{-K}$ matches its classical form $\tfrac{4}{3}\kappa(\operatorname{Im}t)^3 - \zeta(3)\chi/(4\pi^3)$ to $10^{-9}$ at large $\psi$.
- **Agreement of methods:** the series and the ODE agree where both converge.
- **Picard–Lefschetz:** the conifold monodromy has rank one. Its singular values are
  $6.06$ and $4\times10^{-13}$. The vanishing cycle equals the $F_0$ coefficient vector to
  $3.8\times10^{-12}$.
- **Vanishing period:** $|F_0|$ vanishes linearly at the conifold, with
  $|\partial_\psi F_0| = 1.779$ and $e^{-K}(\psi=1) = 16.03$.

### Moduli-space results (QA-23 a–c, f)

| quantity | result | prediction |
|---|---|---|
| WP log coefficient $A$ in $g \simeq A\log(1/\lvert\psi-1\rvert)$ | $0.06294$ (LCS side), $0.06283$ (Gepner side) | $\lvert F_0'\rvert^2/(\pi e^{-K}) = 0.06288$ |
| conifold mass $m_{D6}\propto\lvert\psi-1\rvert^{p}$ | $p = 0.99997$ (LCS side), $1.00003$ (Gepner side) | $1$ |
| distance from $\psi=2$ to the conifold | $0.4009$ (quadrature), $0.4008$ (grid) | finite |
| distance from $\psi=0.05$ to the conifold | $0.605$ | finite |
| D0 tower rate $\lambda = -d\log m_{D0}/dd$ | $1.2260 \pm 0.0001$ | $\sqrt{3/2} = 1.2247$; bound $1/\sqrt2$ |
| $d$ vs $\log\operatorname{Im}t$ at LCS | slope $1.2222$ | $\sqrt{3/2}$ |
| WP curvature at $\psi = 1001$ | $-0.654$ | $\to -2/3$ |
| WP curvature at $\lvert\psi-1\rvert = 10^{-5}$ | $2.06\times10^7$, both sides | $\simeq A^2/(4\lvert\psi-1\rvert^2g^3)\to+\infty$ |

How to read these:

- **Finite distance at the conifold.** The metric diverges only logarithmically, so
  $\int\sqrt{\log(1/x)}\,dx$ converges. Both sides agree with the predicted coefficient to 0.1%.
  The conifold state becomes massless linearly in $\psi - 1$, so it becomes massless at finite
  distance. This is one state, not a tower.
- **LCS tower.** The D0 tower decays with rate $\sqrt{3/2}$. The fitted $1.2260$ approaches it from
  above. The 0.1% excess is not a fit error: it comes from the $\zeta(3)\chi$ term in $e^{-K}$
  over the finite fit window, and it shrinks as $\psi$ grows. The local rate is 1.290 at $\psi=2$,
  1.237 at 10, 1.2259 at $10^3$ and 1.2253 at $9\times10^3$. The rate is $1.73\times$ the sharpened
  bound $1/\sqrt2$, and the local rate (panel f) stays above $1.2$ all the way in from $\psi = 2$.
- **Moduli-space curvature.** It changes sign along the real line. Near LCS it is negative,
  approaching the $-2/3$ of the classical cubic prepotential. Near the conifold it is positive
  and diverges like $|\psi-1|^{-2}\log^{-3}$. Panel (c) shows the exact asymptote.
- **Monte Carlo cross-check** (panel e). The library's sampler estimates $|5\psi|^2\int|\Omega|^2$,
  which must be proportional to $e^{-K}$ from the periods. The ratio is constant at
  $11.915$ across eleven $\psi$ from 0.5 to 5, through both sides of the conifold, with
  $\chi^2 = 2.7$ for 10 degrees of freedom.

### Internal-geometry results (QA-23 d)

The models are the conifold metrics of the previous report, now in `data/models/conifold/`. At
each $\psi$ the study measures:

- **tip curvature:** $|Rm|$ at the tip of the vanishing $S^3$;
- **KK scale:** the volume-normalized first eigenvalue $\lambda_1$ of the scalar Laplacian, in a
  degree-2 tensor basis on 10,000 Crofton lines, with errors from 5 blocks.

| $\psi$ | WP distance $\Delta$ to conifold | $\lvert Rm\rvert_{\text{tip}}$, Ricci-flat | $\lvert Rm\rvert_{\text{tip}}$, FS | $\lambda_1$, Ricci-flat | $\lambda_1$, FS |
|---|---|---|---|---|---|
| 0.9 | 7.47e-02 | 112 | 368 | $39.2\pm0.5$ | $40.0\pm0.3$ |
| 0.95 | 3.98e-02 | 167 | 742 | $39.5\pm0.1$ | $40.1\pm0.2$ |
| 0.98 | 1.72e-02 | 306 | 1,866 | $39.6\pm0.4$ | $40.2\pm0.2$ |
| 0.99 | 9.07e-03 | 523 | 3,732 | $39.4\pm0.3$ | $39.8\pm0.2$ |
| 0.995 | 4.76e-03 | 811 | 7,488 | $39.2\pm0.4$ | $39.8\pm0.2$ |
| 0.998 | 2.02e-03 | 1,468 | 18,718 | $39.6\pm0.4$ | $40.2\pm0.2$ |
| 0.999 | 1.05e-03 | 2,263 | 37,420 | $39.5\pm0.3$ | $40.1\pm0.2$ |

Fits:

| quantity | fit in $\Delta$ | fit in $1-\psi$ | prediction in $1-\psi$ |
|---|---|---|---|
| Ricci-flat tip curvature | $\Delta^{-0.717\pm0.009}$ | $(1-\psi)^{-0.663\pm0.008}$ | $-2/3$ (deformed conifold) |
| Fubini–Study tip curvature | $\Delta^{-1.084\pm0.004}$ | $(1-\psi)^{-1.003\pm0.001}$ | $-1$ |

What this shows:

- **The internal geometry is singular in the limit.** In terms of moduli-space distance, the tip
  curvature grows like $\Delta^{-0.72}$. The shift from the $-2/3$ in $1-\psi$ comes from the
  logarithm in $\Delta \simeq |1-\psi|\sqrt{2A\log(1/|1-\psi|)}$.
- **The KK scale does not move.** $\lambda_1$ is flat within errors, at about 39.5, over two
  decades of $\Delta$.
- **Consequence for the conjecture.** A degenerating internal geometry does not by itself force a
  light tower. That needs infinite distance. The conifold has finite distance, curvature
  diverging only locally, and no tower.

### Limitations

- **Resolution of $\lambda_1$.** The degree-2 basis resolves the bulk low modes, not modes
  localized in the throat. Such modes have $\lambda \sim |\epsilon|^{-4/3}$ and become heavier, not
  lighter, so they cannot spoil the conclusion. Still, $\lambda_1$ here is an upper bound
  (Rayleigh–Ritz) on the bulk mode.
- **Moduli covered.** The moduli-space quantities are exact, to ODE tolerance. The internal ones
  cover $\psi = 0.9$–$0.999$ only, on the $\psi < 1$ side, with CPU-budget metrics; see the
  previous report.
- **Fixed Kähler class.** The volume is held fixed. The LCS tower is mirror to the D0 tower of the
  large-volume quintic, and mirror symmetry was not run independently on the A side.

![QA-23](../../figures/qa/qa_23_sdc_conifold.png)

## 2. Mass hierarchies from the bicubic $SU(3)$ monad

### Setting

The bundle is the bicubic $SU(3)$ monad
$0\to V\to\mathcal{O}(1,0)^{2}\oplus\mathcal{O}(0,1)^{2}\to\mathcal{O}(2,2)\to0$, with $h^1(V)=24$
families of $\mathbf{27}$ under $E_6$. The Kähler class is $t=(1,\tau)$, $\tau\in[1/8, 8]$: 17
log-spaced points. The constant-volume Kähler distance from $\tau=1$ reaches $\pm1.08$ at the
ends, computed with `kahler_moduli_metric`. For a Higgs vacuum expectation value $v$ along a
direction in $H^1(V)$, the $\mathbf{27}$ mass matrix is $M(v)_{IJ} = Y_{IJK}v^K$. Its singular
values $m_1\ge m_2\ge m_3\ge\dots$ define the generation hierarchy.

The physical couplings are
$$Y_{IJK} = \lambda_{I'J'K'}\,(G^{-1/2})_{I'I}(G^{-1/2})_{J'J}(G^{-1/2})_{K'K},$$
with three ingredients:

- **Holomorphic couplings $\lambda$:** exact, from the residue formula below.
- **Field-space metric $G_{I\bar J}=\int\langle\nu_I,\nu_J\rangle_{H}$:** the HYM bundle metric
  $H(\tau)$ from one amortized network (FiLM, 9 anchors, 5,000 steps), with harmonic
  representatives $\nu_I$ from `solve_harmonic_monad` on 5,000 points per $\tau$. Errors come from
  10 jackknife blocks.
- **Reference variants**, to isolate what each step does:
  - *naive:* $H_0$ with ambient representatives;
  - *hym_ambient:* HYM with ambient representatives;
  - *physical:* HYM with harmonic representatives.

### Exact holomorphic couplings: `monad_residue_yukawa`

$\lambda_{IJK}$ is a holomorphic, Kähler-independent number. Here it is computed by an exact
algebraic route.

- **Representatives.** $H^1(V) \cong \operatorname{coker}\big(H^0(B)\to H^0(\mathcal{O}(2,2))\big)$
  is represented by polynomials $a_I$ of bidegree $(2,2)$.
- **The socle functional.** Let $p$ be the bicubic. The ring $R = \mathbb{C}[x,y]/(f_1,\dots,f_4,p)$
  is one-dimensional in the top bidegree $3c=(6,6)$. Its dual vector $\ell$ is the trace map: up to
  one constant, $\ell$ equals the global residue $\sum_{f=0}\frac{g}{J_f\,p}$. Then
  $\lambda_{IJK}=\kappa\,\ell(a_Ia_Ja_K)$.
- **Computation.** $\ell$ is the left null vector of a $1360$-generator matrix in degree $(6,6)$,
  separated from the rest by a singular gap of $1.3\times10^{12}$.
- **Cross-check.** `monad_map_zeros` finds all $33$ common zeros of the monad map, by Newton in
  random unitary charts. The point-residue sum reproduces $\ell$ to $1.2\times10^{-9}$, and
  $\lambda$ is totally symmetric to $5\times10^{-15}$.

This is the standard algebraic description of holomorphic Yukawa couplings: multiplication in
a polynomial ring followed by a trace (residue) map. Here it is made numerical and checked by
explicit residues. Both routes
test the algebra, not the integral. The agreement with
$\int\Omega\wedge\operatorname{tr}\nu^3$ for the library's own representatives rests on the
residue theorem, because Monte Carlo cannot resolve it (below).

!!! warning "Superseded by the follow-up report"
    The Monte Carlo below used an integrand **without the fiber volume form $\Omega_V$** of the
    monad, so it was not a global form. The fix is `monad_fiber_volume`. With it, and with
    importance sampling around the near-zeros of the monad map, the Monte Carlo reproduces
    $\lambda_{\text{res}}$ at $23\sigma$ (cosine $0.995$). See
    [the follow-up report](caveats_followup_report.md), section 2.
    The hierarchies in this report use the exact residue tensor and are unaffected.

The exact route matters here. The Monte Carlo integral of $\Omega\wedge\nu_I\wedge\nu_J\wedge\nu_K$
is heavy-tailed. At the study's 15,000 points it has signal-to-noise $0.50$.
`validate_monad_residue_yukawa.py` projects $\lambda_{\text{MC}}$ onto $\lambda_{\text{res}}$ and
onto three symmetric null tensors orthogonal to it:

| points | $\lvert\kappa\rvert$ | significance of $\lambda_{\text{res}}$ | null projections ($z$) |
|---|---|---|---|
| 240,000 | 21.5 | 1.24 | 0.60, 0.22, 2.68 |
| 480,000 | 8.6 | 0.83 | 0.54, 0.61, 2.07 |
| 720,000 | 201 | 0.97 | 1.05, 0.98, 0.92 |
| 960,000 | 154 | 0.99 | 1.04, 0.97, 0.90 |
| 1,440,000 | 92 | 0.89 | 0.91, 0.97, 0.94 |
| 1,920,000 | 92 | 1.07 | 0.60, 1.17, 1.37 |

These are 40 chunks of 48,000 points, with errors from the spread between chunks. The table is
the signature of an estimator dominated by rare points, not of slow convergence:

- **Jumps.** Between 480,000 and 720,000 points, $|\kappa|$ jumps by a factor of 25.
- **Everything sits at $z \approx 1$.** From then on, all four projections, signal and null alike,
  stay at $z\approx1$. That is what happens when one chunk dominates both the mean and the spread.
- **No $\sqrt{N}$ growth.** If the variance were finite, the significance would grow like
  $\sqrt N$, from 1.2 to about 3.5 over this range. It does not grow.

The integrand $\Omega\wedge\operatorname{tr}\nu^3/\det g$ is a sign-indefinite cubic form whose
mean is a small cancellation. With the Fubini–Study Crofton weights its tail is too heavy for
plain Monte Carlo to resolve at any feasible sample size. Two consequences:

- **Use the exact route.** For $\mathbf{27}^3$ couplings of monads, the exact algebraic route is
  the only usable one.
- **An earlier check was vacuous.** The Phase-6 Monte Carlo test of "harmonic vs ambient
  invariance" for monad couplings (a $z$ of about 1.25) passed only because the estimator is
  this noisy.

The overall constant $\kappa$ does not affect mass ratios. $\lambda$ is normalized so that the
top singular value of its flattening at $\tau = 1/8$ is 1.

### Results (QA-24)

| quantity, over the 17 Kähler classes | physical (HYM + harmonic) | naive ($H_0$ + ambient) |
|---|---|---|
| dominant Higgs: $\log_{10}m_2/m_1$ | $-1.16$ to $-1.05$ ($\pm0.09$) | $-1.22$ to $-1.12$ |
| dominant Higgs: $\log_{10}m_3/m_1$ | $-1.45$ to $-1.35$ ($\pm0.09$) | $-1.47$ to $-1.44$ |
| dominant Higgs: $\log_{10}m_{24}/m_1$ | $-3.8$ to $-3.1$ | $-3.7$ to $-3.3$ |
| random Higgs (Haar): median $\log_{10}m_2/m_1$, $m_3/m_1$ | $-0.32$, $-0.48$ | $-0.33$, $-0.49$ |
| random Higgs: 5% quantile | $-0.68$, $-0.81$ | $-0.70$, $-0.83$ |
| most hierarchical direction: $\log_{10}m_2/m_1$, $m_3/m_1$ | $(-0.80, -1.60)$ to $(-0.78, -1.56)$ | $(-0.82, -1.63)$ to $(-0.79, -1.57)$ |
| condition number of $G$ | $8.1$ (at $\tau\approx0.8$) to $14.3$ (at $\tau=8$) | $7.5$–$8.1$ |
| HYM residual / $H_0$ residual | $0.82$–$0.88$ | – |
| Hodge energy, harmonic / ambient | $0.45$ (ends) to $0.69$ (near $\tau=1$) | – |

Standard-Model reference: order-of-magnitude bands at the GUT scale for
$(\log_{10}m_2/m_1, \log_{10}m_3/m_1)$, with $\pm0.5$ boxes in panel (c):

- up quarks: $(-2.5, -5.0)$;
- down quarks: $(-1.6, -3.0)$;
- charged leptons: $(-1.2, -3.5)$.

What the numbers say:

1. **Some hierarchy, but too little.** The most hierarchical direction found by gradient search
   (12 restarts) has two equal gaps of about $0.8$ decades:
   $m_1 : m_2 : m_3 \approx 1 : 0.16 : 0.026$. The down quarks and charged leptons need
   $m_3/m_1 \sim 10^{-3}$–$10^{-3.5}$, which this bundle misses by $1.5$–$2$ decades. The up-quark
   pattern is out of reach. A generic Higgs direction is far less hierarchical still
   ($m_3/m_1 \approx 0.3$).
2. **Kähler moduli barely matter.** Over $2.2$ units of Kähler distance, the dominant-Higgs ratios
   move by at most $0.11$ decades and the optimized ones by $0.04$. All Kähler dependence enters
   through $G$, and $G$ stays well conditioned (condition number below 15). Normalization could only
   create hierarchies if $G$ became strongly ill-conditioned, as near a stability wall or a
   boundary of the Kähler cone, and this slice stays away from both.
3. **Normalization is within errors.** Replacing $H_0$ and ambient forms by HYM and harmonic forms
   moves $\log_{10}m_{2,3}/m_1$ by at most $0.09$, about one jackknife standard error. It does
   matter for $G$ itself: the harmonic projection removes 31–55% of the Hodge energy and nearly
   doubles the condition number of $G$ at the ends of the slice.
4. **The hierarchy is holomorphic.** The flattening spectrum of $Y_{(IJ),K}$ (panel a) drops to
   $0.38$ and $0.26$ at $k=2,3$, then slowly to about $0.05$ at $k=24$. The same shape appears at every
   $\tau$ and in every normalization. Whatever hierarchy exists is fixed by $\lambda$, which is
   exact and moduli-independent here.

**Conclusion.** For this bundle, the realistic-hierarchy question is decided by the holomorphic
couplings, not by the metric. A scan for realistic hierarchies should vary bundles and
complex structure, which changes $\lambda$; refining metrics at fixed $\lambda$ does not. The
residue formula makes that scan cheap: one null vector per bundle, with no Monte Carlo.

### Limitations

- **Not a three-family model.** The bicubic monad has $24$ families and no Wilson line. "Masses"
  here are the top three singular values of a $24\times24$ matrix, which is a diagnostic of how
  hierarchical the couplings can be, not a Standard-Model prediction. A realistic study needs a
  quotient by a freely acting symmetry, plus Higgs doublets from $\mathbf{27}$ or
  $\overline{\mathbf{27}}$ with doublet–triplet splitting.
- **Only order-of-magnitude bands.** The Standard-Model bands are order-of-magnitude GUT-scale
  ratios. Running masses at $M_{\text{GUT}}$ depend on $\tan\beta$ and thresholds, and no
  renormalization-group running is performed. `calabio.pheno` can export the couplings for an
  external RGE code.
- **Metric quality.** The HYM fit reduces the residual by only 12–18%. Errors in $H$ move $G$ by
  amounts comparable to the jackknife errors; see the previous report for the routes to better
  fits. Because conclusion 2 is about $G$ being well conditioned, it is robust to this.
- **Background.** The background is Fubini–Study, not Ricci-flat. On this slice both enter only
  through $G$, so the same argument applies.

![QA-24](../../figures/qa/qa_24_monad_mass_hierarchies.png)

## Reproducing

```bash
python scripts/study_sdc_conifold.py              # about 15 min (4 cores)
python scripts/study_monad_mass_hierarchies.py    # about 1–1.5 h (4 cores)
python scripts/validate_monad_residue_yukawa.py   # about 30 min (4 cores)
python scripts/plot_sdc_and_hierarchies.py        # QA-23 and QA-24
```

Every study script takes `--quick` for a few-minute smoke run.
