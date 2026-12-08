#!/usr/bin/env python3
"""Exercise 2: Validate scalar Laplacian solver on CP^3 (exact eigenvalues 0, 8, 20)."""
import argparse
import numpy as np

from calabio.bases import ProductBasis, TensorBasis
from calabio.geometry import sample_cp3_points
from calabio.operators import Geometry, eval_function, laplacian_matrices, spectrum


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate Laplacian spectrum on CP^3.")
    ap.add_argument("--n", type=int, default=60000, help="number of FS-uniform points")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cp3, pts, g = sample_cp3_points(n=args.n, seed=args.seed)
    geo = Geometry(cp3, pts, g, [1.0])

    for label, basis in [
        ("ProductBasis", ProductBasis.functions(cp3, 2)),
        ("TensorBasis", TensorBasis.functions(cp3, 2)),
    ]:
        E, O = laplacian_matrices(geo, basis)
        lam, V, T = spectrum(E, O)
        lam_raw = lam * geo.scale
        print(f"=== {label}: basis={basis.B}, independent={T.shape[1]} ===")
        for lo, hi, exact, mult in [(-1, 1, 0, 1), (1, 14, 8, 15), (14, 40, 20, 84)]:
            sel = lam_raw[(lam_raw > lo) & (lam_raw < hi)]
            print(
                f"  exact {exact:3d} (x{mult}): found {len(sel)} eigenvalues, "
                f"mean {sel.mean():.3f}, spread {sel.min():.3f}..{sel.max():.3f}"
            )
        k = 3
        f, lap = eval_function(geo, basis, V[:, k], with_laplacian=True)
        slope_val = float(np.sum(geo.v * lap * f) / np.sum(geo.v * f * f))
        print(
            f"  strong-form check (mode {k}): corr(Lambda ddbar f, f) slope "
            f"{slope_val:.3f} vs -lam/2 = {-lam[k] / 2:.3f}"
        )


if __name__ == "__main__":
    main()
