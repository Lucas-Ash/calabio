# Ricci-flat metrics near the conifold, and non-abelian HYM metrics across moduli

This report covers two capabilities added after `v0.9.0`:

1. a Ricci-flat metric on the Dwork quintic as $\psi \to 1$;
2. one network that gives the Hermitian–Yang–Mills metric of a rank-3 bundle at every Kähler class.

Raw results: `data/benchmarks/conifold/conifold_scan.json` and
`data/benchmarks/phase7/amortized_nonabelian_hym.json`. Figures: QA-21 and QA-22 below. All runs
were on a 4-core CPU.

## 1. Ricci-flat metrics near the conifold

### Setting

The Dwork quintic $\sum_i z_i^5 - 5\psi\prod_i z_i = 0$ becomes singular at $\psi = 1$. It then has
125 nodes, the orbit of $z = (1, 1, 1, 1, 1)$ under $(\mathbb{Z}_5)^3$. Near each node, $X_\psi$ looks
like the deformed conifold $\sum_{i=1}^4 w_i^2 = \epsilon^2$ with $\epsilon^2 \propto 1 - \psi$, and a
3-sphere of size $|\epsilon|$ shrinks to zero.

Hold the Kähler class fixed. Away from the tip of the throat, the Ricci-flat metric approaches the
Ricci-flat cone metric (Candelas–de la Ossa). The tip is the deformed-conifold (Stenzel) metric,
whose $S^3$ has radius $\propto |\epsilon|^{2/3}$. The curvature at the tip should therefore grow as

| metric | $\lvert Rm\rvert_{\text{tip}}$ |
|---|---|
| restricted Fubini–Study | $\propto \lvert\epsilon\rvert^{-2} \propto (1-\psi)^{-1}$ |
| Ricci-flat | $\propto \lvert\epsilon\rvert^{-4/3} \propto (1-\psi)^{-2/3}$ |

These are leading-order predictions with no free parameters. A numerical metric that is
Ricci-flat in the bulk but does not resolve the throat would follow neither line.

### What was needed

**Points in the throats.** The $|\Omega|^2$-volume of each throat is $O(|\epsilon|^2)$. Uniform
Crofton points never get within the throat: the smallest normal coordinate among 10,000 points
is about 0.06 at every $\psi$, against a tip value of $4\times10^{-4}$ at $\psi = 0.999$. As a
result, the usual held-out $\sigma$ cannot see the throats.

`sample_throat_points` adds unweighted collocation points around all 125 nodes, projected onto $X$
by Newton steps. The Monge–Ampère equation $\eta = \det g\,|\Omega|^{-2} = \text{const}$ holds
pointwise, so on these points it is imposed directly; no Monte Carlo weights are needed. The
constant is the global $|\Omega|^2$-weighted mean of $\eta$, and the throat loss uses its logarithm
because Fubini–Study is off by orders of magnitude at the tip.

**A feature that can represent a throat.** The normal-bundle coordinate
$s = \sum_f |Z_f|^2\sum_{i\in f}|\partial_i p|^2 / \prod_f |Z_f|^{2d_f}$ is global and gauge
invariant. Near a node it is the squared distance $r^2$ to the node, and on $X$ it never falls
below $O(|\epsilon|^2)$. The Stenzel potential behaves like $(r^2)^{2/3}$ away from the tip.

`ThroatFeatureMap` therefore appends the features $(s + \delta_k^2)^{1/3}$, with
$\delta_k^2 \in \{0, 10^{-3}, 10^{-2}, 10^{-1}\}$, to the spectral features. Their values and
first and mixed second derivatives are analytic, so Taylor-mode training and the autograd curvature
checks stay exact. They agree with nested autograd to $10^{-7}$ relative.

A plain spectral network trained on the same data at $\psi = 0.95$ reaches:

| network | bulk $\sigma$ | throat $\sigma$ | tip $\lvert Rm\rvert$ | $\lvert Ric\rvert/\lvert Rm\rvert$ at tip |
|---|---|---|---|---|
| plain spectral | 0.089 | 0.78 | 481 | 0.55 |
| with throat features | 0.034 | 0.030 | 167 | 0.047 |

Fubini–Study has a tip $\lvert Rm\rvert$ of 742 here, and the plain network's 481 lies between
the two. The throat feature also helps the bulk fit.

**Curvature.** `riemann_invariants` computes, by exact nested autograd:

- $|Rm|$ in a $g$-unitary frame;
- the Ricci scalar;
- $|Ric|$.

It reproduces Fubini–Study $\mathbb{CP}^3$ exactly ($|Rm|^2 = 24$, $R = 12$).

### Protocol

`scripts/study_conifold_metric.py` (default settings, about 1.6 h on 3 CPU threads):

- **Network:** a $64\times 3$ φ-network with throat features.
- **Data per $\psi$:**
  - 10,000 Crofton training points;
  - 3,000 held-out Crofton points;
  - 2,000 throat collocation points;
  - 1,000 held-out throat points.
- **Training:**
  - $\psi = 0.9$: 40 AdamW epochs, then 200 L-BFGS steps;
  - each later $\psi$: warm-started from the previous one (natural continuation in $\psi$), then
    15 AdamW epochs and 200 L-BFGS steps.
- **Tip value:** the median over the 24 held-out throat points with the smallest $s$.

### Results

| $\psi$ | bulk $\sigma$ (FS) | throat $\sigma$ (FS) | $s_{\text{tip}}$ | $\lvert Rm\rvert_{\text{tip}}$ Ricci-flat | $\lvert Rm\rvert_{\text{tip}}$ FS | $\lvert Ric\rvert/\lvert Rm\rvert$ at tip |
|---|---|---|---|---|---|---|
| 0.9 | 0.048 (0.34) | 0.031 (0.91) | $3.8\times10^{-2}$ | 112 | 368 | 0.15 |
| 0.95 | 0.034 (0.34) | 0.030 (0.93) | $1.9\times10^{-2}$ | 167 | 742 | 0.047 |
| 0.98 | 0.032 (0.34) | 0.034 (0.94) | $7.9\times10^{-3}$ | 306 | 1,866 | 0.085 |
| 0.99 | 0.031 (0.34) | 0.032 (0.95) | $4.0\times10^{-3}$ | 523 | 3,732 | 0.12 |
| 0.995 | 0.026 (0.33) | 0.028 (0.95) | $2.0\times10^{-3}$ | 811 | 7,488 | 0.071 |
| 0.998 | 0.023 (0.32) | 0.022 (0.96) | $8.0\times10^{-4}$ | 1,468 | 18,718 | 0.017 |
| 0.999 | 0.022 (0.32) | 0.023 (0.96) | $4.0\times10^{-4}$ | 2,263 | 37,420 | 0.079 |

Least-squares fits of $\log|Rm|_{\text{tip}}$ against $\log(1-\psi)$ over all seven points:

| quantity | fitted exponent | prediction |
|---|---|---|
| Fubini–Study tip curvature | $-1.003 \pm 0.001$ | $-1$ |
| Ricci-flat tip curvature | $-0.663 \pm 0.008$ | $-2/3$ |
| tip size $s_{\text{tip}}$ | $0.990 \pm 0.003$ | $1$ |

Other checks:

- **Volume:** the Monte Carlo volume stays within 1.6% of the exact value 5 (the Kähler class is
  exact by construction).
- **Positivity:** the minimum eigenvalue ratio stays above 0.11.
- **Profile through one throat** (QA-21 panel b, $\psi = 0.999$): the learned curvature falls
  like $s^{-2/3}$, the Ricci-flat cone behaviour, and Fubini–Study like $s^{-1}$.
- **Ricci residual at the tip:** $|Ric|/|Rm|$ is $\le 0.15$, and $\le 0.12$ from $\psi = 0.95$
  on.

The learned metrics therefore reproduce the deformed-conifold scaling across three decades of
$1-\psi$, with curvatures up to $|Rm| \approx 2\times10^3$, in units where the bulk median is about
8.

![QA-21](../../figures/qa/qa_21_conifold_ricci_flat.png)

### Limitations

- **Bulk accuracy.** Bulk $\sigma = 0.022$–$0.048$ is a CPU budget (10,000 points, $64\times3$), not
  the GPU-quality fits of Phase 3. In the bulk, where $|Rm| \approx 8$, $|Ric|/|Rm|$ is
  0.21–0.38. The scaling result relies on the throat being Ricci-flat relative to its own,
  much larger, curvature.
- **Tip averaging.** The tip value is a median over the held-out points nearest the tip, mixed
  across the 125 nodes. The nodes are related by symmetry, which the spectral features do not
  impose exactly.
- **Finite-$\epsilon$ corrections.** The prediction is leading order, and gluing corrections are
  not modelled. The agreement to 0.5% in the exponent suggests they are small for
  $1 - \psi \le 0.1$.
- **Prior work.** Cui & Gray (JHEP 05 (2020) 044) studied curvature growth along this family with
  Donaldson's algorithm. This study adds the throat-resolved, scaling-exponent test.

## 2. Non-abelian HYM metrics across moduli

### Model

`ConditionalNonAbelianHYMModel` makes `NonAbelianHYMModel` moduli-conditioned:
$H(z; p) = H_0(z)\exp E_\theta(z; c(p))$, with FiLM modulation of every hidden layer by a moduli
embedding. It is zero-initialized, so training starts from the moduli-independent model. The
following hold exactly at every moduli point:

| property | worst error at 13 Kähler classes |
|---|---|
| $\det H = \det H_0$ | $2.6\times10^{-15}$ |
| patch + pivot covariance | $2.2\times10^{-15}$ |
| scale covariance $H(\lambda t) = H(t)$ | $4.6\times10^{-13}$ |

Scale covariance holds because `kahler_cone_family` coordinates are scale-free and $H_{\text{HYM}}$
only shifts its slope constant under $t\to\lambda t$.

Each moduli point gets its own $g(p)$-orthonormal 13-point stencil dataset. Training is multi-task
on the residual normalized per task by $\langle\|F_0\|\rangle$. Two practical findings:

- **The residual is heavy-tailed.** On the bicubic monad the worst 1% of points carry 25% of the
  $L^2$ loss. The trainer defaults to a pseudo-Huber loss, which is L1-like.
- **Data is the binding constraint.** With 1,200 points, a dedicated single-$\tau$ fit overfits to
  a held-out residual of 1.7× the reference. At 18,000 points the gap closes: held-out 0.81 against
  0.75 on the training points. The library's existing single-point solver behaves the same way.

### Benchmark

`scripts/benchmark_amortized_nonabelian_hym.py`, about 1 h on 1 CPU thread:

- **Bundle and background:** the bicubic $SU(3)$ monad
  $0\to V\to\mathcal{O}(1,0)^2\oplus\mathcal{O}(0,1)^2\to\mathcal{O}(2,2)\to0$, with the Fubini–Study
  background $g(t)$ along $t = (1,\tau)$.
- **Training anchors:** 7 log-spaced values of $\tau \in [0.25, 4]$.
- **Evaluation:** the 6 geometric midpoints, which are never trained on.
- **Data:** 18,000 training points and 1,500 held-out points.
- **Training:** $64\times3$ network, 6,000 AdamW steps with 2 tasks per step.

The metric below is the held-out residual $\langle\|\Lambda F-\mu\|\rangle$ relative to $H_0$.

| unseen $\tau$ | amortized, zero-shot | dedicated model (same architecture, 1,500 steps) | trained at $\tau=1$ only |
|---|---|---|---|
| 0.315 | 0.694 | 0.676 | 0.917 |
| 0.50 | 0.764 | 0.762 | 0.858 |
| 0.79 | 0.820 | 0.797 | 0.810 |
| 1.26 | 0.807 | 0.783 | 0.797 |
| 2.00 | 0.742 | 0.735 | 0.819 |
| 3.17 | 0.677 | 0.660 | 0.856 |

On these results:

- **Against dedicated models.** Zero-shot is within 0.3–3.1% of a dedicated model at every unseen
  $\tau$. At the anchors it reaches 0.66–0.82.
- **The moduli dependence is real.** The HYM metric learned at $\tau = 1$ loses most of its gain
  far from $\tau = 1$: 0.92 against 0.69 at $\tau = 0.315$.
- **No useful adaptation.** Ten L-BFGS steps at an unseen $\tau$ gave no measurable gain.

![QA-22](../../figures/qa/qa_22_amortized_nonabelian_hym.png)

### Limitations

The absolute accuracy, an 18–34% residual reduction, is set by the single-point problem rather
than by amortization: dedicated models reach only 0.66–0.80. Three routes to a better single-point
fit, each also needed by the existing per-point solver:

- more points;
- a balanced (Donaldson) reference $H_0$;
- a Ricci-flat background, via `amortized_background_metric`.

Complex-structure families need a bundle defined on each $X_\psi$ and are not supported yet.
