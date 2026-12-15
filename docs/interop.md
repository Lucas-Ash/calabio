# Interoperability and cross-toolkit comparison

The accuracy measure σ is a Monte-Carlo average, so its value depends on the test points.
Comparing σ between codes to better than a few percent therefore requires evaluating every
metric on **the same points with the same weights**. `calabio.io` provides two file formats
for this.

## Portable point set (`calabio.pointset/1.0`)

A single `.npz` file that any NumPy-capable code can read:

| key | content |
|---|---|
| `Z` | `(n, nh)` complex homogeneous coordinates |
| `w` | Monte-Carlo weights for the measure $\Omega\wedge\bar\Omega$, mean 1 (chart-independent) |
| `omega_abs2` | $\lvert\Omega_{123}\rvert^2$ in the chart described by `J` |
| `J` | `(n, nh, 3)` Jacobian of that chart |
| `Drho` | sampler density, if known |
| `poly{j}_exponents`, `poly{j}_coeffs` | defining polynomials (monomial exponents and complex coefficients) |
| `header_json` | UTF-8 JSON: schema, manifold description and SHA-256 fingerprint, number of points, user metadata |

```python
from calabio.io import export_pointset, load_pointset

export_pointset("quintic_test.npz", cy, test, metadata={"purpose": "sigma comparison"})
cy2, pts2, header = load_pointset("quintic_test.npz")   # rebuilds the manifold and checks its fingerprint
```

## cymetric dataset layout

`to_cymetric_dataset` writes the `dataset.npz` layout produced by cymetric's
`prepare_dataset`:

- `X_train` / `X_val` hold $(\mathrm{Re}\,Z, \mathrm{Im}\,Z)$;
- `y_*` hold the columns (weight, $\lvert\Omega\rvert^2$);
- `*_pullbacks` hold the pullbacks with shape `(n, 3, nh)`.

`from_cymetric_dataset` reads such a file back.

```python
from calabio.io import to_cymetric_dataset, from_cymetric_dataset, sigma_on_pointset

to_cymetric_dataset("cymetric_run/dataset.npz", cy, test, val_split=0.1, seed=0)
# ... train with cymetric on that file, then evaluate a calabio metric on cymetric's validation split:
val = from_cymetric_dataset("cymetric_run/dataset.npz", cy, split="val")
sigma_on_pointset(metric, val)
```

!!! warning "Not yet tested against a live cymetric installation"
    The layout follows cymetric's documented conventions. The round trip is tested inside
    calabio: points, weights and σ are recovered exactly. The file has not yet been read by
    cymetric in CI, because cymetric needs TensorFlow. Before relying on a comparison, check that
    both codes report the same Fubini–Study σ on the shared file. Reports either way are welcome;
    see the [benchmark protocol](benchmarks/protocol.md).

## Importing foreign points

Charts and $\lvert\Omega_{123}\rvert^2$ depend on conventions. Imported points are therefore
always re-processed by calabio's own chart machinery (`CICY.residue_data`). Only the
coordinates and the chart-independent weights are taken from the file.

`points_from_coordinates(cy, Z, weights, t_ref)` builds a full calabio point set from any array
of homogeneous coordinates. It applies Newton polishing onto $X$, normalises the weights to mean 1,
and calibrates the sampling density `Drho` so that the Fubini–Study Monte-Carlo volume equals the
exact $\kappa(t_{ref})$.

## Recommended comparison protocol

1. Generate one test set, with at least 10⁵ points for σ ≲ 10⁻², and export it in both formats.
2. Have each code evaluate its trained metric on that set. Report σ with the jackknife error
   from `sigma_energy_with_errors`.
3. Also report the Fubini–Study σ computed by each code on the same file. Agreement here checks
   that the weights and charts were read correctly.
4. Submit the numbers following the [community benchmark protocol](benchmarks/protocol.md).
