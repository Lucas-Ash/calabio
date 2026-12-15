# Conventions reference

This page records every normalisation `calabio` uses, so that its numbers can be compared
with other codes and papers. Each entry names the function that implements it. If this page
and a docstring disagree, the code is authoritative: please open an issue.

## Geometry

### Manifolds and coordinates

- A CICY lives in $\mathbb{P}^{n_1}\times\cdots\times\mathbb{P}^{n_F}$, with $K$ defining
  polynomials $p_j$. `CICY.blocks[f]` is the slice of homogeneous coordinates in factor $f$, and
  `nh` is the total number of homogeneous coordinates.
- `CICY.normalize` picks the patch: in each factor, the coordinate of largest modulus is set to 1.
- `residue_data` uses the remaining coordinates for the local chart. It eliminates the $K$
  coordinates for which $|\det \partial p/\partial z_b|$ is largest; this is the best-conditioned
  choice.
- `J` has shape `(n, nh, 3)` and holds $\partial Z^m/\partial x^a$ with respect to the three local
  coordinates $x^a$.
- Pullback of an ambient tensor:
  $g_{a\bar b} = J^m{}_a\, G_{m\bar k}\, \overline{J^k{}_b}$
  (`pullback(G, J)` = `einsum("nma,nmk,nkb->nab", J, G, J.conj())`).

### Holomorphic volume form

- The Poincaré residue in local coordinates is
  $\Omega_{123} = 1/\det(\partial p_j/\partial z_{b_i})$, with sign fixed by the coordinate ordering.
  Signs are tracked exactly, so $\Omega$ can be used inside Yukawa integrals.
- `pts["dpb2"]` $=1/|\Omega_{123}|^2$.

### Kähler form, metric and volume

- Hermitian metric $g_{a\bar b}$; Kähler form $\omega = i\, g_{a\bar b}\, dz^a\wedge d\bar z^b$.
- Riemannian metric $ds^2 = 2 g_{a\bar b}\, dz^a d\bar z^b$.
- Volume form $d\mathrm{vol} = \omega^3/3!$, which is $\det g$ times the coordinate measure up to a
  constant common to all metrics.
- Fubini–Study (`CICY.fs_G`): $G^{FS}_t = \sum_f t_f\, \partial\bar\partial \log |Z_f|^2$.
  There is **no** factor $1/2\pi$, so $[\omega_{FS}] = 2\pi\sum_f t_f H_f$.
- Monte-Carlo volume (`volume_mc` in `verify_metric`, and the MC volume checks) is reported in
  units where $\mathrm{Vol}_{FS}(t) = \kappa(t) = d_{abc} t^a t^b t^c$. For example, the Fermat
  quintic at $t = 1$ has volume 5. Converting to $\int_X \omega^3/3!$ for the `fs_G`
  normalisation multiplies by $(2\pi)^3/3!$.
- The intersection numbers are $d_{abc}=\int_X H_a H_b H_c$ (`CICY.intersection`,
  `triple_intersection_tensor`). Every Ricci-flat metric in the class $t$ has the same volume.

### Point weights

The samplers draw points with density $\rho$ (`pts["Drho"]`, a normalised probability density
with respect to the local coordinate measure).

- Integration weight: $w = |\Omega|^2/\rho$, normalised to mean 1. With $|\Omega|^2 = 1/\texttt{dpb2}$,
  this is $w \propto 1/(\texttt{dpb2}\cdot\texttt{Drho})$.
- Integral of a function: $\int_X f\, \Omega\wedge\bar\Omega \approx \langle f\, w\rangle$, up to the
  overall normalisation. The weights do not depend on the chart.
- Effective sample size: `pts["ess"]` = $(\sum w)^2/(n\sum w^2)$.

## Accuracy measures

With $\eta = \det g\cdot\texttt{dpb2}$ (equal to $\omega^3/(\Omega\wedge\bar\Omega)$ up to a
constant) and $w$-weighted averages $\langle\cdot\rangle$:

| quantity | definition | where |
|---|---|---|
| Monge–Ampère σ | $\sigma = \langle\, \lvert \eta/\langle\eta\rangle - 1\rvert\,\rangle$ | `metrics.estimators.sigma_energy_with_errors`, `verify_metric["sigma"]` |
| Headrick–Nassar energy | $E = \langle(\eta/\langle\eta\rangle - 1)^2\rangle$ | same; published $\log_{10}E$ uses this definition |
| Ricci measure | $\mathcal{R} = \mathrm{Vol}^{1/3}\langle\lvert R\rvert\rangle_{d\mathrm{vol}}$, with $R_{a\bar b} = -\partial_a\partial_{\bar b}\log\det g$ | `verify_metric["ricci_scalar_measure"]` |
| Kähler error | $\langle\lVert d\omega\rVert_g\rangle/\langle\lVert d g\rVert_g\rangle$ | `verify_metric["kahler_error"]` |
| Euler characteristic | $\chi_{GB} = \int_X c_3(TX)$ from the full Kähler curvature, with its MC error | `verify_metric["chi_gb"]` |

!!! note "Comparing σ across codes"
    cymetric, CYJAX and cymyc all quote the same $L^1$ $\sigma$ defined above, but on different
    test sets and with different point weights. When comparing σ to better than ~5%, export the
    point set and evaluate every metric on **identical points**: see
    [Interoperability](interop.md).

## Operators and spectra

- Positive Laplace–Beltrami operator on functions: $\Delta = -2 g^{a\bar b}\partial_a\partial_{\bar b}$,
  which is the Riemannian Laplacian of $ds^2$ above.
- `operators.Geometry` rescales $g$ so that $\mathrm{Vol}(X) = 1$. All eigenvalues are therefore
  $\hat\lambda = \lambda\,\mathrm{Vol}^{1/3}$, which does not depend on the overall Kähler scale.
- Check on $\mathbb{CP}^3$ with the Fubini–Study metric in this normalisation: $\hat\lambda = 2k(k+3)$,
  with multiplicities $1, 15, 84, \dots$
  (`validate_cp3`, Tier-0 benchmark `cp3_scalar_spectrum`).
- $(0,q)$-form and bundle-valued Laplacians (`operators.hodge`) report
  $2\Delta_{\bar\partial,L} = 2(\bar\partial\bar\partial_H^\dagger+\bar\partial_H^\dagger\bar\partial)$.
  This matches the scalar normalisation $\Delta_0 = 2\bar\partial^\dagger\bar\partial$, so an exact
  $(0,1)$-form $\bar\partial f$ has the same eigenvalue as $f$ (on Kähler $X$, $2\Delta_{\bar\partial}=\Delta_d$).
  The fibre metric is $H=H_0e^{-\psi}$, and eigenvalues are in the same Vol = 1 units.

## Bundles and Hermitian–Yang–Mills

- Line bundle $L=\mathcal{O}(d_1,\dots,d_F)$. The reference fibre metric is
  $H_0=\prod_f |Z_f|^{-2d_f}$, with curvature $F_0 = \sum_f d_f\,\partial\bar\partial\log|Z_f|^2$
  (`operators.hym.H0`, `lambda_F0`).
- HYM metric: $H = H_0 e^{-\psi}$. It solves $\Delta\psi = 2(\Lambda F_0 - c)$, where
  $\Lambda F = g^{a\bar b}F_{a\bar b}$ and the constant $c$ is fixed by the slope
  $\mu(L) = \int c_1(L)\wedge\omega^2$.
- HYM residuals are divided by $\lVert F_0\rVert_g$. The resulting ratio does not depend on the
  scale of $g$.
- Non-abelian $SU(r)$ connections: $H$ evolves under a generalised Donaldson flow, with
  $\det H=\det H_0$ maintained to machine precision.

## Zero modes and Yukawa couplings

- Matter field metric: $G_{I\bar J} = \int_X H\,\langle\nu_I,\nu_J\rangle_g\, d\mathrm{vol}$
  (`field_metric`, `nonabelian_field_metric`). It is linear in $I$, antilinear in $J$, and
  averaged with Vol = 1.
- Holomorphic Yukawa couplings: $\lambda_{IJK}=\int_X\Omega\wedge\nu^1_I\wedge\nu^2_J\wedge\nu^3_K$,
  evaluated as $-i\int\Omega_{123}\det[\nu^1,\nu^2,\nu^3]/\det g\; d\mathrm{vol}$
  (`holomorphic_yukawa`).
- Physical (canonically normalised) Yukawa couplings:
  $Y_{IJK}=\lambda_{I'J'K'}\,(G_1^{-1/2})_{I'I}(G_2^{-1/2})_{J'J}(G_3^{-1/2})_{K'K}$, with
  $G^{-1/2}$ the Hermitian inverse square root (`physical_yukawa`).
- Invariant summary: the singular values of the $(IJ),K$ flattening (`yukawa_invariants`). These
  are invariant under $U(h_1)\times U(h_2)\times U(h_3)$.
- The overall normalisation of $\Omega$, and hence of $\lambda$, is a convention. Only
  $Y$, or ratios of components of $\lambda$, should be compared between codes.

## Moduli space

- Kähler potential $K_K=-\log(8V)$, with $V=\tfrac16 d_{abc}t^at^bt^c$.
- Moduli metric $G_{a\bar b}=\tfrac14\partial_a\partial_b K_K = \frac{1}{4V}\left(\frac{\kappa_a\kappa_b}{V}-\kappa_{ab}\right)$,
  with $\kappa_a = \tfrac12 d_{abc}t^bt^c$ and $\kappa_{ab}=d_{abc}t^c$ (`kahler_moduli_metric`).
  For $h^{1,1}=1$ this gives $G = 3/(4t^2)$.
- Numerical metric from a learned family $t\mapsto g(t)$:
  $G^{num}_{a\bar b}=\tfrac14\langle\mathrm{Tr}(g^{-1}\partial_a g\, g^{-1}\partial_b g)\rangle_{d\mathrm{vol}}$,
  which satisfies $G^{num}\ge G^K$ (`numerical_kahler_moduli_metric`).
- Moduli-space distances use the Riemannian line element $ds^2 = 2G_{a\bar b}\,dt^a dt^b$:
  $L=\int\sqrt{2G_{ab}\dot t^a\dot t^b}\,ds$ (`kahler_moduli_path_length`, `kahler_moduli_geodesic`).
  For $h^{1,1}=1$, the distance from $t_0$ to $t$ is $\sqrt{3/2}\,\log(t/t_0)$.
- Weil–Petersson metric: $K_{cs}=-\log\int i\,\Omega\wedge\bar\Omega$ and
  $G^{WP}=\partial\bar\partial K_{cs}$ (`weil_petersson_metric`), with distances from
  `weil_petersson_distance`.
- Dwork quintic $p=\sum z_i^5 - 5\psi\prod z_i$. At large complex structure,
  $e^{-K_{cs}}$ follows the period expansion including the $\zeta(3)\chi$ term
  (`dwork_lcs_asymptotics`; Tier-0 benchmark `dwork_lcs_zeta3_correction`).

## Phenomenology

- Mass terms: $\mathcal{L}\supset-\psi_L^\dagger M\psi_R+\text{h.c.}$, diagonalised as
  $M=U_L\,\mathrm{diag}(m)\,U_R^\dagger$, with masses in **ascending** order (PDG generation order).
- $V_{CKM}=U_{uL}^\dagger U_{dL}$ and $U_{PMNS}=U_{eL}^\dagger U_{\nu L}$.
- Mixing angles use the PDG standard parameterisation with rephasing-invariant extraction:
  $s_{13}=|V_{13}|$, $s_{12}=|V_{12}|/c_{13}$, $s_{23}=|V_{23}|/c_{13}$,
  $J=\mathrm{Im}(V_{12}V_{23}V_{13}^*V_{22}^*)$.
- KK scale: for a physical volume $\mathrm{Vol}=V\,l^6$,
  $M_{KK}=\sqrt{\lambda_1}=\sqrt{\hat\lambda_1}\,V^{-1/6}/l$ (`pheno.kk_mass_scale`).
- Export: GUT-scale boundary conditions in SLHA2 blocks and JSON (`pheno.GUTBoundaryConditions`).

## Conversions to other codes

| quantity | calabio | cymetric | CYJAX | cymyc | Headrick–Nassar 2013 |
|---|---|---|---|---|---|
| σ | $L^1$ as above | same definition | same | same | uses $E$ (they also quote σ) |
| point weights | $w=\lvert\Omega\rvert^2/\rho$, mean 1 | `y[:,0]` = weights, `y[:,1]` = $\lvert\Omega\rvert^2$ | own sampler | own sampler | own sampler |
| pullback | `J` shape (n, nh, 3) | `pullbacks` shape (n, 3, nh) = `J`ᵀ | — | — | — |
| Kähler class | $t$ with $\omega_{FS}=\sum t_f\,\partial\bar\partial\log\lvert Z_f\rvert^2$ | `kmoduli` (normalisation not cross-checked; σ is scale-invariant) | not cross-checked | not cross-checked | $t=1$ |
| eigenvalues | Vol = 1 | — | — | — | — |

Scalar eigenvalues compare directly with Braun, Brelidze, Douglas & Ovrut (2008): the Fermat
quintic's first 20-plet at $\hat\lambda\approx 41.1$ is reproduced in this normalisation (Tier-1 benchmark
`fermat_quintic_kk_spectrum`).

The cymetric column follows the cymetric documentation. `calabio.io.to_cymetric_dataset` writes
that layout, but it has **not** been tested against a live cymetric install: see
[Interoperability](interop.md).
