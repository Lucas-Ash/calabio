"""Train, verify and package the standard pre-trained model zoo.

Each recipe trains a ``PhiNetworkMetric`` with the two-stage AdamW (fp32) -> L-BFGS (fp64) trainer,
measures held-out diagnostics (σ and E with jackknife errors, Kähler error, Ricci measure, χ_GB),
saves a self-contained checkpoint (:func:`calabio.zoo.save_neural_checkpoint`), packs it as a
``.tar.gz`` for upload, and writes a manifest with SHA-256 hashes.

    # full build (GPU, ~1 h for all recipes)
    python scripts/build_model_zoo.py --out zoo_build --url-base https://zenodo.org/records/<id>/files

    # CPU smoke test of the whole pipeline (tiny sizes, not for publication)
    python scripts/build_model_zoo.py --out /tmp/zoo --quick --recipes fermat_quintic_phinet_3x64

Publishing: upload ``<out>/archives/*.tar.gz`` to Zenodo (or Hugging Face), re-run with
``--url-base`` pointing at the upload (or edit the URLs), and copy ``<out>/manifest.json`` to
``src/calabio/zoo/manifest.json``. Users then call ``calabio.zoo.load_pretrained(name)``.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from calabio.core import resolve_device
from calabio.geometry import fermat_quintic, make_points, p5_33_mirror, tetraquadric
from calabio.metrics import (
    NeuralMetricDataset,
    PhiNetworkMetric,
    export_neural_metric,
    train_neural_metric,
    verify_metric,
)
from calabio.metrics.estimators import sigma_energy_with_errors
from calabio.zoo import make_manifest_entry, package_entry, save_neural_checkpoint, write_manifest


@dataclass
class Recipe:
    description: str
    make: Callable[[], Any]
    sampler: str
    t: list[float]
    hidden: int = 64
    depth: int = 3
    activation: str = "square"
    n_train: int = 20_000  # sampler draws (points = draws x roots per draw)
    n_test: int = 4_000
    adam_epochs: int = 60
    lbfgs_steps: int = 80
    tags: list[str] = field(default_factory=list)


RECIPES: dict[str, Recipe] = {
    "fermat_quintic_phinet_3x64": Recipe(
        "Fermat quintic, t = 1, PhiNetworkMetric 3x64 (square activation).",
        lambda: fermat_quintic(0.0), "auto", [1.0], tags=["quintic", "h11=1"],
    ),
    "fermat_quintic_phinet_3x128": Recipe(
        "Fermat quintic, t = 1, PhiNetworkMetric 3x128 (square activation), larger training set.",
        lambda: fermat_quintic(0.0), "auto", [1.0], hidden=128, n_train=40_000, adam_epochs=80,
        lbfgs_steps=120, tags=["quintic", "h11=1"],
    ),
    "tetraquadric_phinet_4x128_t1111": Recipe(
        "Generic tetraquadric (seed 13), t = (1,1,1,1), PhiNetworkMetric 4x128.",
        lambda: tetraquadric(13), "tetraquadric", [1.0, 1.0, 1.0, 1.0], hidden=128, depth=4,
        n_train=60_000, n_test=8_000, tags=["tetraquadric", "h11=4"],
    ),
    "p5_33_mirror_psi005_phinet_3x64": Recipe(
        "cymyc mirror P5[3,3] at psi = 0.05 (Berglund et al. 2024 Eq. 4.1), t = 1, PhiNetworkMetric 3x64.",
        lambda: p5_33_mirror(0.05), "auto", [1.0], n_train=10_000, tags=["p5_33", "h11=1"],
    ),
}


def build(name: str, r: Recipe, out: Path, *, device: str, seed: int, quick: bool, url_base: str | None) -> dict[str, Any]:
    cy = r.make()
    n_train, n_test = (max(r.n_train // 40, 100), max(r.n_test // 20, 100)) if quick else (r.n_train, r.n_test)
    adam, lbfgs = (3, 5) if quick else (r.adam_epochs, r.lbfgs_steps)
    tr = make_points(cy, r.sampler, n_train, np.random.default_rng(seed))
    te = make_points(cy, r.sampler, n_test, np.random.default_rng(seed + 1))
    torch.manual_seed(seed)
    model = PhiNetworkMetric(cy, hidden=r.hidden, depth=r.depth, activation=r.activation, device=device)
    t0 = time.perf_counter()
    hist = train_neural_metric(
        model, NeuralMetricDataset(cy, tr, r.t, device=device), NeuralMetricDataset(cy, te, r.t, device=device), cy,
        adam_epochs=adam, lbfgs_steps=lbfgs, lbfgs_log_every=max(lbfgs, 1), seed=seed, verbose=not quick,
    )
    train_time = time.perf_counter() - t0
    g = export_neural_metric(model, cy, r.t, te, device=device)
    se = sigma_energy_with_errors(g, te)
    v = verify_metric(cy, te, r.t, model, n_points=200 if quick else 2000, device=device)
    diag = {
        **se,
        "kahler_error": float(v["kahler_error"]),
        "ricci_scalar_measure": float(v["ricci_scalar_measure"]),
        "chi_gb": float(v["chi_gb"]),
        "chi_gb_err": float(v["chi_gb_err"]),
        "chi_exact": v.get("chi_exact"),
        "volume_mc": float(v["volume_mc"]),
        "n_test_points": int(len(te["w"])),
    }
    training = {
        "trainer": "train_neural_metric (AdamW fp32 -> L-BFGS fp64)",
        "sampler": r.sampler, "n_train_points": int(len(tr["w"])), "adam_epochs": adam, "lbfgs_steps": lbfgs,
        "train_time_s": train_time, "device": device, "quick": quick,
        "final": hist[-1] if hist else None,
    }
    ck = out / "entries" / name
    save_neural_checkpoint(ck, model, cy, r.t, diagnostics=diag, training=training, seed=seed,
                           extra_metadata={"recipe": name})
    sha = package_entry(ck, out / "archives" / f"{name}.tar.gz")
    url = f"{url_base.rstrip('/')}/{name}.tar.gz" if url_base else None
    entry = make_manifest_entry(ck, name, r.description, url=url, archive_sha256=sha,
                                tags=r.tags + (["smoke-test"] if quick else []))
    print(f"[zoo] {name}: sigma = {se['sigma']:.4g} ± {se['sigma_err']:.2g}, chi_GB = {diag['chi_gb']:.1f} "
          f"± {diag['chi_gb_err']:.1f}, {train_time:.0f} s")
    return entry


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipes", nargs="*", default=list(RECIPES), choices=list(RECIPES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="tiny sizes: pipeline smoke test only")
    ap.add_argument("--url-base", default=None, help="download URL prefix of the uploaded archives")
    a = ap.parse_args(argv)
    device = str(resolve_device(a.device))
    entries = [build(n, RECIPES[n], a.out, device=device, seed=a.seed, quick=a.quick, url_base=a.url_base)
               for n in a.recipes]
    path = write_manifest(a.out / "manifest.json", entries)
    print(f"[zoo] wrote {path} ({len(entries)} entries)")
    print(json.dumps([{k: e[k] for k in ("name", "archive_sha256")} for e in entries], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
