# Model zoo

The model zoo distributes trained neural Ricci-flat metrics as self-contained, hash-verified
checkpoints, so that later stages (spectra, HYM, Yukawas) can be run, or a published figure
reproduced, without retraining.

## Using a pre-trained metric

```python
from calabio.zoo import list_pretrained, load_pretrained
from calabio.metrics import export_neural_metric

[e["name"] for e in list_pretrained()]
model, cy, meta = load_pretrained("fermat_quintic_phinet_3x64", device="cuda")
meta["diagnostics"]          # held-out sigma ± err, Kähler error, Ricci measure, chi_GB ± err
g = export_neural_metric(model, cy, meta["t"], pts)
```

`load_pretrained` does the following:

1. It looks for the entry in the cache (`$CALABIO_ZOO_CACHE`, default `~/.cache/calabio/zoo`)
   and downloads the archive if it is missing.
2. It checks the SHA-256 of the archive and of each file against the manifest that ships with
   the package. The archive may contain only the two expected files.
3. It rebuilds the manifold from the stored polynomial coefficients and checks its fingerprint.
4. It builds the model and loads the weights in fp64.

A hash mismatch raises `ValueError`; the code never falls back to unchecked files.

!!! info "Status"
    The checkpoint format, manifest, download and verification code are complete and tested,
    including a tampering test. The published entries are produced by
    `scripts/build_model_zoo.py` on a GPU and uploaded to Zenodo. Until that upload exists, the
    bundled manifest is empty. You can build the same entries locally, as described below.

## Entry format

An entry is a directory containing two files.

- `model.safetensors`: the model weights (`model.*`, float64) and the real and imaginary parts
  of the defining-polynomial coefficients (`cy.c_re_j`, `cy.c_im_j`).
- `metadata.json` (schema `calabio.neural_checkpoint/1.0`):
    - the model class and its constructor arguments, and the parameter count;
    - the manifold signature (ambient space, degrees, SHA-256 fingerprint);
    - the Kähler class `t`;
    - held-out diagnostics and the training configuration;
    - the full [provenance](architecture.md#provenance) block.

The manifest (`calabio.model_zoo/1.0`) lists, for each entry:

- the name, description and tags;
- the model class and its arguments;
- the manifold;
- the diagnostics;
- per-file SHA-256 hashes;
- the URL and SHA-256 of the archive.

## Building and publishing entries

```bash
# smoke-test the pipeline on CPU (tiny, not for publication)
python scripts/build_model_zoo.py --out /tmp/zoo --quick --recipes fermat_quintic_phinet_3x64

# full build on a GPU, then upload <out>/archives/*.tar.gz to Zenodo
python scripts/build_model_zoo.py --out zoo_build --url-base https://zenodo.org/records/<id>/files
cp zoo_build/manifest.json src/calabio/zoo/manifest.json
```

Standard recipes:

| entry | manifold | network | notes |
|---|---|---|---|
| `fermat_quintic_phinet_3x64` | Fermat quintic, $t=1$ | Φ-net 3×64, square activation | the reference cymetric comparison |
| `fermat_quintic_phinet_3x128` | Fermat quintic, $t=1$ | Φ-net 3×128 | larger training set |
| `tetraquadric_phinet_4x128_t1111` | tetraquadric (seed 13), $t=(1,1,1,1)$ | Φ-net 4×128 | base for the bundle tutorials |
| `p5_33_mirror_psi005_phinet_3x64` | cymyc mirror $\mathbb{P}^5[3,3]$, $\psi=0.05$ | Φ-net 3×64 | cymyc comparison |

To contribute an entry, add a recipe to `scripts/build_model_zoo.py` and open a pull request that
includes the manifest entry the script prints. The maintainers rebuild the entry, check that the
diagnostics agree within their errors, and upload it.
