# Quickstart

This page computes a Ricci-flat approximation on the Fermat quintic and its first scalar
Kaluza–Klein masses. Everything runs on a laptop CPU in under a minute. The numbers shown
are from an actual run with the seeds given.

## 1. A manifold and a point set

```python
import numpy as np
from calabio.geometry import fermat_quintic, make_points, pullback
from calabio.metrics.estimators import sigma_energy_with_errors

cy = fermat_quintic(0.0)          # X = {z0^5 + ... + z4^5 = 0} in P^4
train = make_points(cy, "auto", 1000, np.random.default_rng(0))
test = make_points(cy, "auto", 1000, np.random.default_rng(1))
len(test["w"])                    # 5000: each random line meets X in 5 points
```

A point set is a dictionary of NumPy arrays:

| key | shape | meaning |
|---|---|---|
| `Z` | (n, 5) complex | homogeneous coordinates, normalised to the affine chart with the largest coordinate set to 1 |
| `J` | (n, 5, 3) complex | Jacobian $\partial Z^m/\partial x^a$ of the embedding $X\to\mathbb{P}^4$ with respect to the three local coordinates $x^a$ |
| `w` | (n,) | importance weight $\lvert\Omega\rvert^2/\rho$, normalised to mean 1 |
| `dpb2` | (n,) | $1/\lvert\Omega_{123}\rvert^2$, the inverse square of the holomorphic volume form in local coordinates |
| `Drho` | (n,) | normalised probability density of the sampler, as a ratio to the local coordinate measure, so $w\propto 1/(\texttt{dpb2}\cdot\texttt{Drho})$ |

## 2. Fubini–Study metric and the accuracy measure σ

```python
g_fs = pullback(cy.fs_G(test["Z"], [1.0]), test["J"])
sigma_energy_with_errors(g_fs, test)
# {'sigma': 0.365, 'sigma_err': 0.003, 'E': 0.264, 'E_err': 0.005}
```

The accuracy measure $\sigma$ is defined in the
[conventions reference](conventions.md#accuracy-measures). It is 0 for an exactly Ricci-flat
metric.

## 3. Headrick–Nassar optimal algebraic metric (k = 2)

```python
from calabio.metrics import fit_optimal_algebraic_metric, algebraic_metric_fn

rec, piece, H = fit_optimal_algebraic_metric(cy, 2, train, test, lbfgs_steps=60)
rec["donaldson"]["sigma_test"]           # 0.274  (Donaldson balanced metric, used as the start)
rec["optimal_algebraic"]["sigma_test"]   # 0.0540 (Headrick & Nassar 2013 quote 0.0543)

metric = algebraic_metric_fn(piece, H, 2)   # (Z, J) -> g, shape (n, 3, 3)
```

## 4. Scalar Kaluza–Klein spectrum

```python
from calabio.bases import ProductBasis
from calabio.operators import Geometry, laplacian_matrices, spectrum

pts = make_points(cy, "auto", 2000, np.random.default_rng(2))
geo = Geometry(cy, pts, metric(pts["Z"], pts["J"]), [1.0])   # rescales to Vol(X) = 1
basis = ProductBasis(cy, [0], [[0], [1], [2]])                # 225 functions, bidegree (k,k) with k <= 2
E, O = laplacian_matrices(geo, basis)
lam, vecs, _ = spectrum(E, O)
lam[:22].round(1)
# [ 0.  35.6 36.8 ... 44.3 | 72.1 ]  -> zero mode, the first 20-plet with mean ≈ 40, then the next level
```

The first massive level is a 20-plet because of the $S_5\ltimes\mathbb{Z}_5^4$ symmetry of the
Fermat quintic. Its mean is close to the value 41.1 ± 0.4 of Braun, Brelidze, Douglas and Ovrut
(2008). The spread within the multiplet measures how far the metric and basis are from
converged. With the neural metric of [Tutorial 1](tutorials/index.md), the multiplet tightens to
41.15.

## 5. Next steps

- Use a neural metric for σ ≈ 10⁻³: [Tutorial 1](tutorials/index.md).
- Work with bundles, HYM and Yukawas: [Tutorials 2 and 4](tutorials/index.md).
- Check your installation against the literature: `calabio-bench run --tier 0`.
