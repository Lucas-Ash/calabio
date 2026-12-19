# Pictures of Calabi–Yau manifolds

These images show slices through the manifolds that `calabio` works with. They are meant
for building intuition. Every picture is generated from the library's own polynomials and
sampled points by [`make_slices.py`](make_slices.py), using `calabio.plotting.slices`.

```bash
python manifolds/make_slices.py            # all images and GIFs (about 4 minutes)
python manifolds/make_slices.py --no-gif   # still images only
python manifolds/make_slices.py --quick --out /tmp/slices   # coarse smoke test
```

## How to read the pictures

A Calabi–Yau threefold has **three complex = six real dimensions**, so no picture can show
all of it. Each image is a *slice* followed by a *projection*:

1. **Slice.** Write $X$ in affine coordinates and freeze all of them except two, $a$ and
   $b$. One equation $p(a, b) = 0$ is left, and its solutions form a **complex curve**: a
   Riemann surface, which is a real 2D surface. That surface lies *inside* $X$.
2. **Projection.** The curve lives in $\mathbb{C}^2 = \mathbb{R}^4$, so one real direction
   has to be dropped to draw it in 3D. Two projections are used:
   - **Sheets view** $(\operatorname{Re} a, \operatorname{Im} a, \operatorname{Re} b)$.
     Above every point $a$ of the horizontal plane there are $\deg_b p$ solutions $b$, so the
     curve looks like a stack of sheets. The sheets are glued together at *branch points*,
     where two solutions $b$ coincide. The colour shows the coordinate that was dropped,
     $\operatorname{Im} b$. Thin seams mark branch cuts, where the drawing moves from one
     sheet to another.
   - **Hanson view** $(\operatorname{Re} a, \operatorname{Re} b,
     \cos\alpha\,\operatorname{Im} a + \sin\alpha\,\operatorname{Im} b)$, the projection
     used by A. J. Hanson (*Notices AMS* 41, 1994) for the well-known "Calabi–Yau" pictures.
     The surface passes through itself in 3D. That is an artefact of the projection; the
     curve in $\mathbb{C}^2$ does not self-intersect.

**Curvature colours.** Where a panel says "colour: curvature", it shows $\log_{10}|K|$. Here
$K = -2|b''|^2/(1+|b'|^2)^3$ is the Gaussian curvature of the slice as a surface in flat
$\mathbb{C}^2$, using the chart coordinates. Two facts are worth knowing:

* $K \le 0$ everywhere. A complex curve in flat space is saddle-shaped at every point and
  can never be dome-shaped. The dark spots are isolated points where $K = 0$.
* This is **not** the curvature of the Ricci-flat Calabi–Yau metric; computing that metric
  is what the rest of `calabio` is for. It is a cheap stand-in that still finds the same
  qualitative feature: regions where the geometry is about to degenerate. Picture 04 shows
  this.

The slices are *local*: the curve continues outside the plotted disc (in projective
space it is compact). The genus counts the curve's holes after it is closed up.

## The pictures

| file | what it shows |
|---|---|
| `01_fermat_curves_n3_n4_n5.png` | Fermat curves $z_1^n + z_2^n = 1$ for $n = 3, 4, 5$, from Hanson's exact parametrization ($n^2$ patches, one colour each). $n = 3$ is a torus, genus 1: the elliptic curves of picture 05 look like this. $n = 4$ is a slice of the Fermat quartic K3 surface, genus 3. $n = 5$ is the slice of the Fermat quintic, genus 6. The genus of a smooth plane curve of degree $n$ is $(n-1)(n-2)/2$. |
| `02_fermat_quintic_slice.png`, `02_fermat_quintic_rotating.gif` | The $n = 5$ curve on its own, rendered with exact occlusion (z-buffer) so that the self-intersections of the projection are drawn correctly. The GIF rotates it. |
| `03_quintic_fermat_vs_generic.png` | Top: the same Fermat slice $1 + a^5 + b^5 = 0$, now as 5 sheets over the $a$-plane, plus the Hanson view coloured by curvature. Bottom: a slice through a sampled point of a **generic** quintic with random complex structure. The symmetry is gone, but the topology is the same plane quintic of genus 6. Changing complex structure deforms the shape but not the topology. |
| `04_quintic_conifold_neck.png`, `04_conifold_neck_pinching.gif` | **The conifold.** The Dwork quintic $\sum z_i^5 - 5\psi\prod z_i$ becomes singular at $\psi = 1$, at the point $z = (1,1,1,1,1)$. The slice $z_0 = z_3 = z_4 = 1$ through that point shows two sheets joined by a narrow **neck** of radius $\sim\sqrt{1-\psi}$. The maximum curvature grows like $1/(1-\psi)$: about 82, 830 and 8300 at $\psi = 0.9, 0.99, 0.999$. At $\psi = 1$ the neck is gone and the sheets meet at a node. The neck is the slice's view of the *vanishing cycle*; in the full threefold it is a 3-sphere that shrinks to zero size. This is the simplest example of a high-curvature region. The GIF runs $\psi$ from 0.8 to 1. |
| `05_bicubic_slices.png` | Two different slices of the bicubic $\mathbb{P}^2\times\mathbb{P}^2[3,3]$. Top: both free coordinates in the first $\mathbb{P}^2$, so the second point is fixed and the slice is a whole **fibre** of the elliptic fibration $X \to \mathbb{P}^2$, a cubic curve and hence a torus. Bottom: one free coordinate in each $\mathbb{P}^2$, a curve of bidegree (3,3) and genus 4. Which slice you take changes what you see. |
| `06_tetraquadric_slice.png` | The tetraquadric $(\mathbb{P}^1)^4[2,2,2,2]$ with two $\mathbb{P}^1$ factors fixed. What is left is a (2,2) curve in $\mathbb{P}^1\times\mathbb{P}^1$, a torus: again a fibre of an elliptic fibration. |
| `07_toric_p11222_slice.png` | The resolved toric model $\mathbb{P}_{11222}[8]$ ($h^{1,1}=2$), sliced in a smooth cone chart of the toric ambient, with 8 sheets. |
| `08_toric_p11169_slice.png` | The Kreuzer–Skarke model $\mathbb{P}_{11169}[18]$ ($h^{1,1}=2$, orbifold ambient), sliced in a smooth cone chart, with 18 sheets. It has many more sheets and branch points than the quintic, because the polynomial has much higher degree in this chart. |
| `09_schoen_slice.png` | The Schoen manifold $\mathbb{P}^2\times\mathbb{P}^2\times\mathbb{P}^1[(3,0,1),(0,3,1)]$ ($\chi = 0$, $h^{1,1} = h^{2,1} = 19$), cut out by **two** equations. It is fibred over $\mathbb{P}^1_t$, and its fibre is a product of two elliptic curves $E_1\times E_2$ (a 4-torus). The slice frees $a = x_1$, $t_1$ and $y_1$. The first equation is linear in $t$, so every point $x$ picks out the base point $t$ whose $E_1$ it lies on. The second equation is then a cubic in $y_1$ on that fibre's $E_2$, which gives 3 sheets. Moving $a$ therefore walks along the base of the fibration. |
| `10_tian_yau_slice.png` | The Tian–Yau manifold $\mathbb{P}^3\times\mathbb{P}^3[(3,0),(0,3),(1,1)]$ ($\chi = -18$), cut out by **three** equations. A free $\mathbb{Z}_3$ quotient of it has $\chi = -6$, the classic three-generation model. The slice frees $a = x_1$, $x_2$, $y_1$, $y_2$. The cubic in $x$ gives 3 values of $x_2$. For each, the bilinear equation confines $y$ to a line, and the cubic in $y$ on that line gives 3 values of $y_1$: 9 sheets in all. |
| `11_conifold_ricci_flat_curvature.png` | **Not a slice: the actual Ricci-flat metric near the conifold** (made by `scripts/study_conifold_metric.py` + `scripts/plot_conifold_and_nonabelian.py`, not by `make_slices.py`). Picture 04 shows the neck in the flat picture, where the curvature grows like $1/(1-\psi)$. The Calabi–Yau metric, which is the one string theory uses, rounds the neck off into a *deformed-conifold throat*, and its curvature grows more slowly: like $(1-\psi)^{-2/3}$. Panel (a) shows exactly that: the learned metric's slope is $-0.663$ against the predicted $-2/3$, while the flat (Fubini–Study) metric gives $-1$. Panel (b) walks through one throat, panels (c, d) show how close to Ricci-flat the learned metrics are. |

## Method notes

* The slice polynomial $p(a,b)$ comes from the manifold's exponent table and coefficients
  (`bivariate_from_monomials`). The same code works for projective, product and toric
  (Cox-coordinate) hypersurfaces.
* The mesh is built over a square grid of $a$ values (`curve_slice_mesh`). All roots $b$ are
  computed by companion matrix plus Newton polish. Each grid triangle is lifted to every
  sheet by nearest-root matching, and triangles inconsistent with the local slope
  $|db/da|$ are dropped. The derivatives $b'$ and $b''$ come from implicit differentiation.
* Manifolds with several equations (Schoen, Tian–Yau) use `system_slice_mesh`. Freeing
  $K+1$ coordinates in a $K$-equation manifold leaves a curve. A small solver for each
  manifold (in `make_slices.py`) finds all solutions over each grid point. It uses the
  equations' structure: a linear equation is solved directly, and the rest reduce to cubics
  along lines, solved with `calabio.geometry.line_roots`. Newton polish on the full system,
  implicit derivatives and the curvature of a curve in flat $\mathbb{C}^{K+1}$,
  $K = -2(|f'|^2|f''|^2 - |\langle f', f''\rangle|^2)/|f'|^6$, are generic.
* Regenerate single figures with `--only`, e.g. `python manifolds/make_slices.py --only schoen tian_yau`.
