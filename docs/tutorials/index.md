# Tutorials

Five Jupyter notebooks in [`tutorials/`](https://github.com/lucas-ash/calabio/tree/main/tutorials)
go through the main workflows. Each one opens in Colab (select a GPU runtime) and installs
`calabio` there automatically.

| # | notebook | covers | GPU time |
|---|---|---|---|
| 1 | [Fermat quintic quickstart](https://colab.research.google.com/github/lucas-ash/calabio/blob/main/tutorials/01_quickstart_fermat_quintic.ipynb) | points and weights, Φ-network training, σ, Ricci, $\chi_{GB}$, KK 20-plet vs Braun et al., checkpoints, point-set export | ~5 min |
| 2 | [Tetraquadric: slope-zero, HYM, Yukawas](https://colab.research.google.com/github/lucas-ash/calabio/blob/main/tutorials/02_tetraquadric_hym_yukawas.ipynb) | slope-zero Kähler curve, line-bundle HYM, harmonic zero modes, field metrics, physical Yukawas with errors, FS vs CY | ~10 min |
| 3 | [Toric / Kreuzer–Skarke](https://colab.research.google.com/github/lucas-ash/calabio/blob/main/tutorials/03_toric_kreuzer_skarke.ipynb) | `ToricCY` from polytope vertices or CYTools, topology and Kähler cone, sampling and the volume test, neural metric | ~5 min |
| 4 | [SU(3) monad: HYM and 27³ Yukawas](https://colab.research.google.com/github/lucas-ash/calabio/blob/main/tutorials/04_su3_monad_hym_yukawas.ipynb) | monad cohomology representatives, non-abelian HYM, harmonic projection, $\mathbf{27}^3$ couplings, error budget | ~15 min |
| 5 | [Moduli scans and the distance conjecture](https://colab.research.google.com/github/lucas-ash/calabio/blob/main/tutorials/05_moduli_scan_distance_conjecture.ipynb) | Kähler moduli distances, KK decay rate $1/\sqrt6$ in the volume direction, KK and Yukawa scans along the slope-zero curve, Weil–Petersson distance to the conifold, flavour and SLHA export | ~10 min |

## Running locally

```bash
pip install -e ".[tutorials]"
jupyter lab tutorials/
```

Every notebook reads `CALABIO_TUTORIAL_FAST`. With `CALABIO_TUTORIAL_FAST=1` it runs with tiny
problem sizes on a CPU in a minute or two. The slow-tier test `tests/test_tutorials.py` runs all
five this way, so that they keep working as the API changes. Fast-mode numbers are **not**
physically meaningful.

!!! note "Status of the full-size runs"
    In fast mode all five notebooks have been run on CPU and complete without errors. The
    timings above are estimates. Run the full-size versions on a GPU and check their numbers
    against the [benchmark suite](../benchmarks/index.md) before quoting them.
