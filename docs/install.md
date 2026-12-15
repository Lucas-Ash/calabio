# Installation

`calabio` needs Python ≥ 3.10 and PyTorch ≥ 2.0. A CUDA GPU is optional for everything in
the CPU test tier, but recommended for neural metrics, large spectra and the tutorials.

```bash
git clone https://github.com/lucas-ash/calabio.git
cd calabio
pip install -e .                # library only
pip install -e ".[dev]"         # + pytest, ruff, mypy
pip install -e ".[docs]"        # + MkDocs Material / mkdocstrings (to build this site)
pip install -e ".[tutorials]"   # + Jupyter kernel and nbclient (to run the notebooks)
```

For a CUDA build of PyTorch, follow the selector at
[pytorch.org](https://pytorch.org/get-started/locally/) **before** installing `calabio`, so that
pip does not replace it.

## Checking the installation

```bash
python -c "import calabio; print(calabio.__version__)"
pytest -m "not slow and not gpu"      # Tier-0 tests, a few minutes on a laptop CPU
calabio-bench run --tier 0 --quick    # exact-result benchmarks, about 2 minutes on CPU
```

`calabio-bench run` exits with a non-zero status if any check fails. On a GPU machine,
`calabio-bench run --tier 1` also reproduces the GPU literature results; see the
[benchmark suite](benchmarks/index.md).

## Optional components

| Component | Needed for | Install |
|---|---|---|
| CUDA PyTorch | neural metrics, LOBPCG on large bases, tutorials 2–5 at full size | pytorch.org selector |
| [CYTools](https://cy.tools) | generating new Kreuzer–Skarke polytopes and triangulations (Tutorial 3). The six bundled smooth toric CYs need nothing extra | see the CYTools docs (Docker or conda) |
| cymetric / cyjax / cymyc | cross-toolkit comparisons on shared point sets ([Interoperability](interop.md)) | each project's own instructions |

`calabio` itself never imports these optional packages. Interoperability goes through
files on disk, so a TensorFlow or JAX install cannot conflict with PyTorch.
