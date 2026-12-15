# Phase 7 Accuracy Gate: Findings Report

**Why the amortized φ-network stalls at σ ≈ 0.02–0.04 on the tetraquadric, and what each lever bought**

---

## 1. Summary

The Phase 7 roadmap sets two accuracy gates. Both are measured on the slope-zero Kähler curve τ ∈ [0.4, 2.5] of the symmetric tetraquadric (`SymTetraquadric(seed=3)`):

- **zero-shot gate:** σ < 2×10⁻² at values of τ the network never saw;
- **adapted gate:** σ < 5×10⁻³ after 10 L-BFGS steps at that τ.

**Neither gate is met.** Results across every configuration tried:

| Configuration | Zero-shot σ, unseen τ | After 10 L-BFGS steps |
|---|---|---|
| Best amortized model: degree-3 algebraic base + 256×4 FiLM network (Taylor mode) | 0.024–0.032 | 0.024–0.032 |
| Previous amortized model: same base, 128×4 network | 0.032–0.042 | 0.031–0.042 |
| Best single-τ fit (τ = 1, degree-3 base + network) | 0.0213 | — |

Six levers were tried. Each moved σ by at most a few percent:

1. **Better base metric** (Fubini–Study → degree-2 → degree-3 algebraic). This roughly halved the starting error. The final error with the network on top hardly changed.
2. **More data and longer training.** Adam converges slowly, roughly as steps^−0.17, and the held-out σ plateaus.
3. **A second-order optimizer** (dense Levenberg–Marquardt / Gauss–Newton). Held-out σ fell by only 2–3% in 10 iterations.
4. **Richer input features** (normal-bundle and degree-2 Gram features). σ fell by at most 3%.
5. **Test-time adaptation** (10 L-BFGS steps). The gain was 0–2%.
6. **K-FAC.** Each step is about 8× more effective than a gradient step, but each step costs about 9× more. At equal wall-clock it loses to AdamW.

Amortization itself is not the problem: at the τ values it never saw, the amortized network matches its own training anchors. Through those six levers, the best single-τ fit stopped just above 2×10⁻².

**The K-FAC experiment found what actually moves the plateau: capacity plus cheaper steps.** Section 6 has the details.

- **Faster forward pass.** Rewriting the φ-network forward pass in Taylor mode propagates ∂ and ∂∂̄ analytically through the MLP. The feature jets are precomputed once. This makes AdamW steps about 2× cheaper than the library's nested autograd.
- **First single-τ fits below the gate.** With that speed-up, wider networks cross 2×10⁻² at τ = 1 within 10 minutes:
  - 256×4: σ = 0.0172;
  - 512×4: σ = 0.0167, still falling.
- **K-FAC does not beat AdamW on this hardware.**
- **The zero-shot gate is still open.** With the Taylor-mode forward ported into the library, the amortized FiLM network was retrained at 256×4 (270k parameters, 2.2 h). Zero-shot σ at unseen τ improved by about 25%, from 0.032–0.042 to 0.024–0.032. That is still 1.2–1.6× above the gate. Ten L-BFGS steps of adaptation still add nothing measurable.

## 2. Setup

- **Manifold:** `SymTetraquadric(seed=3)`, a bidegree-(2,2,2,2) hypersurface in (P¹)⁴ with h^{1,1} = 4. Moduli are restricted to the slope-zero curve parameterised by τ.
- **Metric ansatz:** g = g_base(τ) + s·∂∂̄φ(z; τ). The base g_base is either Fubini–Study or an *interpolated optimal-H algebraic metric* (`AmortizedAlgebraicReference`, degree k = 2 or 3). That base is a smootherstep blend in log τ of the H matrices fitted at the 7 anchors, so the Kähler class stays exact.
- **Network:** φ is a square-activation residual MLP on degree-1 spectral features z_i z̄_j / |z|² for each P¹ factor. It is FiLM-conditioned on τ: 128×4, 86,753 parameters.
- **Metric quality:** the Monge–Ampère σ = ⟨|1 − η/⟨η⟩|⟩ with η = det g / |Ω|², measured on 10k held-out points.
- **Hardware:** RTX 5070 Laptop (8 GB), fp32 training, fp64 evaluation.
- **Data:** the amortized benchmarks are in `data/benchmarks/phase7/amortized_benchmark{,_hybrid,_hybrid_k3}.json`. The single-τ and optimizer experiments are in `data/benchmarks/phase7/gate_experiments.json`.
- **Figures:** `python scripts/plot_phase7_gate_report.py` regenerates both figures.

## 3. Accuracy across the moduli curve

![Accuracy vs tau and training curves](../../figures/benchmarks/phase7_gate_01_accuracy_vs_tau.png)

**Panel a** shows, for each of the three amortized benchmarks:

- zero-shot σ at the six unseen τ (filled circles);
- σ at the 7 training anchors (open squares);
- the degree-3 interpolated base on its own (dashed).

| Benchmark | Base σ, unseen τ | Anchors | Zero-shot, unseen τ | Adapted (10 L-BFGS) | Training time |
|---|---|---|---|---|---|
| FS base (120k pts, 300 epochs) | 0.48–0.50 | 0.033–0.055 | 0.034–0.048 | 0.033–0.048 | 51 min |
| k=2 base (500k pts, 100 epochs) | 0.082–0.14 | 0.030–0.047 | 0.032–0.040 | 0.032–0.040 | 7.5 min ref + 104 min |
| k=3 base (500k pts, 100 epochs) | 0.043–0.10 | 0.023–0.050 | 0.032–0.042 | 0.031–0.042 | 23 min ref + 86 min |
| k=3 base + 256×4 network, Taylor mode (500k pts, 100 epochs) | 0.043–0.10 | 0.020–0.039 | **0.024–0.032** | 0.024–0.032 | cached ref + 133 min |

Three things stand out:

- **A 10× better base buys a 1.15× better final σ.** Going from Fubini–Study to the degree-3 base improves the starting σ more than tenfold. The network's final σ improves only from 0.034–0.048 to 0.032–0.042. Near τ = 1, where the k=3 base is best (0.031), the network adds 25–30% and reaches the 0.023 anchor. Towards the ends of the τ range, where the base is at 0.10, the network does about as well as it does on top of Fubini–Study.
- **Zero-shot tracks the anchors.** σ at unseen τ is the same as, or lower than, σ at neighbouring anchors. Interpolating in τ costs nothing measurable.
- **Adaptation is nearly free and nearly useless.** 10 L-BFGS steps take 14–66 s and gain at most 2%.

- **Width helps uniformly.** The 256×4 network (purple) is about 25% better than 128×4 at every τ, and its τ = 1 anchor reaches 0.020. The shape of the curve is unchanged: the error is still dominated by the ends of the τ range, where the base is weakest.

**Panel b** shows the held-out σ, averaged over the test τ, against training time. Every run is still falling slowly when it stops, roughly as steps^−0.17. The extrapolated time to reach 0.02 is far beyond the budget of this hardware.

## 4. Single-τ levers

![Single-tau levers and Gauss-Newton](../../figures/benchmarks/phase7_gate_02_levers_and_optimizers.png)

To separate amortization from single-point accuracy, panel a fits one network at τ = 1 alone. All network fits use the same 128×4 square-activation architecture.

| Fit at τ = 1 | Input dim | σ | Wall-clock |
|---|---|---|---|
| Fubini–Study (no network) | — | 0.478 | — |
| Degree-3 algebraic base alone | — | 0.0310 | 23 min fit |
| FS base + network (120k pts, 171 epochs) | 16 | 0.0323 | 7.6 min |
| k=2 base + network (300k pts) | 16 | 0.0230 | — |
| k=3 base + network, degree-1 features (200k pts, 60 epochs) | 16 | **0.0220** | 196 s |
| + normal-bundle features | 21 | 0.0217 | 1730 s |
| + degree-2 Gram features | 52 | 0.0216 | 390 s |
| + both | 57 | **0.0213** | 1971 s |
| Taylor-mode AdamW 128×4, 10 min | 16 | 0.0201 | 600 s |
| Taylor-mode AdamW 256×4, 10 min | 16 | **0.0172** | 600 s |
| Taylor-mode AdamW 512×4, 10 min | 16 | **0.0167** | 600 s |
| K-FAC 128×4 / 256×4, 10 min | 16 | 0.0214 / 0.0189 | 600 s |

### Richer input features

Two physically motivated feature families were added to the network input. Both are invariant under the C* rescaling of each P¹ factor.

- **Normal-bundle features** come from the gradient of the defining polynomial p:
  - N_a = |∂_a p|² |z_a|² / ∏_b |z_b|⁴.
  - The inputs are the normalized ratios N_a / Σ N plus log Σ N.
  - N_a vanishes where the projection that forgets factor a ramifies, which is where the CY metric deviates most from the ambient one.
  - The exact gradient (`PolyGrad`) was checked against the Euler identity (error 1.2×10⁻¹⁴) and against finite differences (error 5×10⁻⁸).
- **Degree-2 Gram features** are the Hermitian Gram matrix of the binomially weighted degree-2 sections [z₀², √2 z₀z₁, z₁²] for each factor, divided by |z|⁴. That is 9 real entries per factor, which supplies quadratic angular content directly.

**Result:**

- Both families together lower σ by 3% (0.0220 → 0.0213).
- The normal-bundle features cost about 9× the training time, because the polynomial gradient sits inside the double autograd that the Hessian ∂∂̄φ needs.
- The network already synthesizes these functions from the degree-1 features. The input representation is not the bottleneck.

## 5. Second-order optimization (dense Gauss–Newton)

The Monge–Ampère loss is a sum of squared residuals, so Gauss–Newton is the natural second-order method. A dense Levenberg–Marquardt solver was built from these pieces:

- per-point Jacobians of η through the Hessian of φ, using functorch `vmap(jacrev(·))` over 6 real local coordinates;
- the system G = JᵀJ in fp32;
- damped Cholesky solves of (G + λ·diag G̅·I) δ = −Jᵀr with adaptive λ;
- an optional IRLS pseudo-Huber reweighting, to target the L¹ σ rather than the L² loss.

**Panel b** of the figure above shows a 23,265-parameter 64×3 amortized FiLM network after 40 AdamW epochs:

| Variant | Held-out max σ (start 0.0738) | Training loss | Cost |
|---|---|---|---|
| LM on a fixed 140k-residual subset, 10 iterations | 0.0722 (−2.2%) | −14% | 15–40 s per iteration |
| LM with IRLS (L¹-like), 5 iterations | 0.0765 (+3.7%) | — | similar |
| LM on a resampled subset every step, 5 iterations | 0.0765 (+3.7%) | — | similar |

- **Gauss–Newton reduces the training loss, but the gain does not reach held-out points.** On a fixed subset it overfits that subset. Resampled steps do not generalize at all.
- **A dense P×P system is infeasible on 8 GB for networks big enough to matter.** At P ≥ 87k parameters, G alone is about 30 GB in fp32.
- **A scalable approximation is needed.** Kronecker-factored curvature (K-FAC) or matrix-free conjugate-gradient Gauss–Newton both avoid forming G.

## 6. K-FAC

**Implementation** (`scripts/experiment_phase7_kfac.py`):

- **Taylor-mode forward.** The MA loss depends on ∂∂̄φ rather than on φ itself. Standard K-FAC hooks would therefore see nested-autograd graphs. Instead the MLP is run in Taylor mode:
  - every hidden tensor carries the value, the 3 complex first derivatives ∂_a h, and the 3×3 complex ∂_a∂_b̄ h;
  - that is 25 real copies, and every copy shares each Linear layer's weight (the bias only acts on the value copy);
  - the square activation propagates as h² → (h², 2h∂h, 2h∂∂̄h + 2∂h ∂̄h).
- **Precomputed feature jets.** The input feature jets do not depend on the network parameters, so they are computed once per point.
- **Verified.** The Taylor-mode ∂∂̄φ matches the library's `local_wirtinger_hessian` to 2×10⁻⁷ (fp32 jets).
- **K-FAC factors** use the weight-sharing "expand" form (Eschenhagen et al. 2023), with a "reduce" variant also tested:
  - A = mean of a aᵀ over points and copies;
  - B = sum of g gᵀ, where g are Monte-Carlo-sampled GGN output gradients (backprop of Σ ε_i r_i);
  - EMA decay 0.95; inverses every 5 steps.
- **Damping.** Factor damping is set relative to each factor's mean eigenvalue and chosen greedily from {γ/√10, γ, γ√10}.
- **Step** (Martens & Grosse 2015):
  - the K-FAC direction and the previous update are combined in a 2-D subspace;
  - the coefficients minimize the *exact* GGN quadratic model, using Jacobian-vector products through the Taylor forward;
  - Levenberg–Marquardt adaptation of λ, with rejected steps rolled back.

**Approximation quality.** This was checked on an 833-parameter network against the exact Gauss–Newton matrix. The figure is the fraction of the exact Gauss–Newton quadratic-model decrease achieved by each optimally scaled direction:

| Direction | Fraction of exact GN decrease |
|---|---|
| Exact Gauss–Newton | 1.00 |
| Exact block-diagonal GN (per layer) | 0.56 |
| K-FAC expand / reduce | 0.22 / 0.23 |
| Gradient descent | 0.027 |

K-FAC therefore buys about 8× more per step than a gradient step, and expand and reduce are equivalent here. The remaining 4.5× loss relative to exact Gauss–Newton comes from cross-layer coupling and from the Kronecker approximation across the 25 heterogeneous copies.

**Wall-clock comparison.** Panel c of the figure above compares the two optimizers at τ = 1 on the same data. Both use the Taylor-mode forward with a 600 s budget.

| Width | AdamW: σ (steps) | K-FAC: σ (steps) |
|---|---|---|
| 128×4 (52k params) | **0.0201** (12,687) | 0.0214 (1,487) |
| 256×4 (202k params) | **0.0172** (5,997) | 0.0189 (646) |
| 512×4 (797k params) | **0.0167** (2,791) | — |

- **Per step, K-FAC wins by a wide margin.** At 256×4 it reaches 0.0189 in 646 steps; AdamW needed about 2,400 steps for the same σ.
- **Per second, K-FAC loses.** Each K-FAC step costs about 9× an AdamW step. That covers two backward passes, two Jacobian-vector products, a step-evaluation forward pass, and the factor updates and inverses.
- **The optimal mixing coefficient on the raw K-FAC direction was small** (about 0.01–0.08). Most of the progress came from the momentum direction combined with the exact-curvature step length, so the method behaves much like curvature-scaled momentum SGD.
- **K-FAC's per-step advantage grows with width.** That makes it a candidate for larger networks with amortized (less frequent) curvature work. On this 8 GB laptop GPU, AdamW with the Taylor-mode forward is the better optimizer.

**The more important finding is about capacity.** Once training is cheap, wider networks keep improving: 0.0201 → 0.0172 → 0.0167 from 128 to 512 hidden units, and the 512×4 run is still falling when its cosine schedule ends. The earlier plateau at about 0.022 came from training 128-wide networks through a nested-autograd Hessian. It was not an intrinsic limit of the φ-network ansatz.

## 7. Conclusions and recommendations

1. **The gap to 2×10⁻² is a single-point accuracy problem, not an amortization problem.** Zero-shot σ at unseen τ matches the anchors in every benchmark.
2. **Single-point accuracy is limited by capacity × training throughput.** Neither the base metric, the input features, nor the optimizer's curvature model is the limit:
   - the Taylor-mode forward roughly halves the cost of a step;
   - 256–512-wide networks then reach σ = 0.017 at τ = 1 in 10 minutes, the first fits below the gate.
3. **K-FAC works as designed** (8× a gradient step per iteration) but loses to AdamW at equal wall-clock on this hardware. Dense Gauss–Newton does not scale past about 25k parameters. **AdamW stays the recommended optimizer.**
4. **Taylor mode is now in the library, and width helps the amortized model too, but not enough.** `PhiNetworkMetric` and `ConditionalPhiNetworkMetric` (FiLM, hyper and concat conditioning) compute ∂∂̄φ with Taylor-mode jets. FiLM modulation is constant in z, so it scales all 25 copies and shifts only the value copy. The analytic feature jets match autograd to machine precision, including parameter gradients (`tests/test_taylor_jets.py`). The amortized 256×4 re-run reaches zero-shot σ = 0.024–0.032, 25% better than 128×4 but still above 2×10⁻². The held-out curve is flattening (0.0288 → 0.0283 over the last 20 epochs), and full-batch L-BFGS adds nothing. Closing the remaining gap on the amortized model will need 512-wide networks with several times the training budget, more than a few hours on an 8 GB laptop GPU.
5. **The 5×10⁻³ adapted gate remains far away.** The best single-τ σ is 0.0167, 3.3× above it, and 10 L-BFGS steps will not close that gap.
