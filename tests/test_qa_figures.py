"""QA Figures: Verify diagnostic figure generation produces valid non-empty PNG images."""
from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import numpy as np

from calabio.plotting import generate_all_figures

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXPECTED_FIGURES = {
    "metric_convergence": "metric_convergence.png",
    "kk_spectrum": "kk_spectrum.png",
    "hym_convergence": "hym_convergence.png",
    "yukawa_couplings": "yukawa_couplings.png",
}


def _assert_valid_png(path: Path) -> None:
    assert path.is_file(), f"Missing generated figure: {path}"
    raw = path.read_bytes()
    assert raw.startswith(PNG_SIGNATURE), f"Not a valid PNG file: {path}"
    assert len(raw) > 10_000, f"Suspiciously small PNG ({len(raw)} bytes): {path}"
    img = mpimg.imread(path)
    assert img.ndim == 3 and img.shape[2] in (3, 4)
    assert img.shape[0] >= 400 and img.shape[1] >= 800
    # Ensure the image is not blank / constant-color
    assert float(np.std(img[..., :3])) > 0.02


def test_generate_all_figures_from_reference_results(reference_dir, tmp_path):
    generated = generate_all_figures(reference_dir, tmp_path)
    assert set(generated.keys()) == set(EXPECTED_FIGURES.keys())
    for key, filename in EXPECTED_FIGURES.items():
        path = generated[key]
        assert path.name == filename
        _assert_valid_png(path)
