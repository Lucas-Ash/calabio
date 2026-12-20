---
title: 'calabio: numerical Calabi–Yau metrics, gauge connections, Kaluza–Klein spectra and Yukawa couplings in PyTorch'
tags:
  - Python
  - PyTorch
  - string theory
  - Calabi–Yau manifolds
  - differential geometry
  - string phenomenology
authors:
  - name: Lucas Ash
    affiliation: 1
    # orcid: TODO
affiliations:
  - name: TODO (author affiliation)
    index: 1
date: 15 December 2026
bibliography: paper.bib
---

<!-- DRAFT for the Journal of Open Source Software. Fill in the TODOs before
submission (calabio is MIT-licensed). Build locally with the openjournals/inara Docker image. -->

# Summary

Compactifying string theory on a Calabi–Yau threefold $X$ turns the geometry of $X$ into
four-dimensional physics. The Ricci-flat metric on $X$ sets the masses of Kaluza–Klein (KK) modes.
Hermitian–Yang–Mills (HYM) connections on holomorphic vector bundles determine the gauge
sector. The normalised overlap integrals of harmonic bundle-valued forms give the Yukawa
couplings of the low-energy theory. Except in special limits, none of these quantities is known
in closed form, because Yau's theorem guarantees that the Ricci-flat metric exists but does not
construct it.

`calabio` computes all of these objects numerically, in one PyTorch [@Paszke:2019] code base,
with GPU support:

- **Geometry.** General complete-intersection (CICY) and toric hypersurface
  Calabi–Yau threefolds, including Kreuzer–Skarke [@Kreuzer:2000xy] polytopes with orbifold
  ambient cones and free quotients, sampled with exact Monte-Carlo weights.
- **Ricci-flat metrics.** Donaldson balanced metrics [@Donaldson:2005], Headrick–Nassar
  optimal algebraic metrics [@Headrick:2009jz], neural $\phi$-network metrics that keep the
  Kähler class exactly fixed, and metrics amortized over Kähler and complex-structure moduli.
  All are checked independently through autograd curvature, the Kähler closure error and a
  Chern–Gauss–Bonnet computation of $\chi$.
- **Gauge sector.** Abelian and $SU(r)$ HYM metrics on line-bundle sums, monads and
  extensions, with $\det H$ preserved to machine precision.
- **Spectra.** Galerkin and matrix-free LOBPCG solvers for scalar, $(0,q)$-form and
  bundle-valued Laplacians.
- **Yukawa couplings.** Automated cohomology representatives, harmonic projection, field
  metrics and physical Yukawa couplings with Monte-Carlo error budgets.
- **Moduli space.** Special-geometry Kähler metrics, Weil–Petersson metrics, geodesics,
  continuation and stability walls.
- **Phenomenology.** Mass hierarchies, CKM/PMNS mixing, the KK scale, and SLHA2/JSON export
  for renormalisation-group codes.

# Statement of need

Numerical Calabi–Yau geometry has matured quickly. Neural and algebraic metric codes now reach
Monge–Ampère accuracies $\sigma\sim10^{-3}$ [@Larfors:2022nep; @Gerdes:2022nzr; @cymyc], and
first computations of physical quantities built on such metrics have appeared, including
quark masses [@Constantin:2024yxh], line-bundle spectra [@Ashmore:2023ajy] and moduli-dependent
KK towers [@Ashmore:2021ohf]. These capabilities are spread over separate codes, however, in
different frameworks (TensorFlow, JAX, Mathematica) and with different normalisation
conventions. As a result:

1. no single code covers the chain metric → bundle → zero modes → Yukawas → observables;
2. published numbers are hard to compare, because each code uses its own test points,
   weights and conventions;
3. most results come without statistical errors or regression tests.

`calabio` addresses all three. It implements the full chain behind one metric interface. A
single *conventions reference* fixes every normalisation: volume, Laplacian, HYM, Yukawa, moduli
metric and KK scale. Every Monte-Carlo observable carries a jackknife or batch error. A
versioned benchmark suite (`calabio-bench`) compares the code with exact results and with the
literature on every change. Portable point-set files, including the cymetric dataset layout,
let different codes be evaluated on identical points, and a hash-verified model zoo distributes
trained metrics with full provenance.

The target applications include:

- testing the Swampland Distance Conjecture [@Ooguri:2006in] with KK masses of actual
  Ricci-flat metrics along geodesics in moduli space;
- scanning moduli space for realistic Yukawa hierarchies;
- locating regions of large curvature, where the supergravity approximation breaks down.

# Validation

The **Tier-0** benchmarks run on CPU in about five minutes, or under two in quick mode. They check
exact results:

- the $\mathbb{CP}^3$ Laplace spectrum $2k(k+3)$ with multiplicities 1, 15 and 84;
- flat $T^6$ Hodge spectra;
- the Weyl law;
- Euler characteristics of twelve CICYs;
- Monte-Carlo volumes against intersection numbers;
- the special-geometry moduli metric;
- the $\zeta(3)\chi$ correction at large complex structure of the Dwork quintic;
- rephasing invariance of the PDG mixing conventions;
- the Headrick–Nassar optimal $k=2$ metric on the Fermat quintic ($\sigma=0.0540$ against the
  published $0.0543$).

The **Tier-1** benchmarks reproduce published GPU-scale results. On a laptop GPU (RTX 5070):

- A $3\times96$ $\phi$-network reaches $\sigma=0.00245$ on the Fermat quintic in 16 minutes.
  For comparison, cymetric's $\Phi$-model reports 0.0086 and CYJAX at $k=6$ reports 0.0186.
- The Chern–Gauss–Bonnet integral gives $\chi=-208.5\pm11.8$, against the exact $-200$.
- The first massive scalar KK level is a 20-plet at $\hat\lambda_1=41.15$, compared with
  $41.1\pm0.4$ from @Braun:2008jp.
- On the near-singular $\mathbb{P}^5[3,3]$ mirror of @cymyc, $\sigma=0.0072$, compared with
  $0.0047\pm0.0012$ for cymyc.

The repository documents the open problems alongside these results, including an accuracy gate
not yet reached by the amortized moduli-space metrics.

# Acknowledgements

TODO.

# References
