"""Shared pytest fixtures and tier markers for the calabio QA suite.

Test tiers (see ``docs/testing.md``):

* unmarked: Tier 0, CPU, runs on every pull request (``pytest -m "not slow and not gpu"``);
* ``slow``: correct on CPU but too long for the per-PR budget (nightly);
* ``gpu``: accuracy thresholds calibrated for the CUDA training budgets in each test (nightly GPU).
  These are skipped when no CUDA device is present, because the reduced CPU budgets cannot meet
  the GPU thresholds; set ``CALABIO_RUN_GPU_TESTS_ON_CPU=1`` to run them anyway.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from calabio.geometry import make_points, schoen, tetraquadric, tian_yau


REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIR = REPO_ROOT / "data" / "reference_results"


def pytest_collection_modifyitems(config, items):
    import torch

    if torch.cuda.is_available() or os.environ.get("CALABIO_RUN_GPU_TESTS_ON_CPU") == "1":
        return
    skip = pytest.mark.skip(reason="GPU-calibrated accuracy thresholds; no CUDA device (set CALABIO_RUN_GPU_TESTS_ON_CPU=1)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def reference_dir() -> Path:
    assert REFERENCE_DIR.is_dir(), f"Missing reference results directory: {REFERENCE_DIR}"
    return REFERENCE_DIR


@pytest.fixture(scope="session")
def reference_results(reference_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in sorted(reference_dir.glob("*.json")):
        with p.open("r", encoding="utf-8") as f:
            out[p.stem] = json.load(f)
    return out


@pytest.fixture(scope="session")
def tq_cy():
    return tetraquadric(seed=13)


@pytest.fixture(scope="session")
def ty_cy():
    return tian_yau(seed=11)


@pytest.fixture(scope="session")
def schoen_cy():
    return schoen(seed=12)


@pytest.fixture(scope="session")
def tq_qa_points(tq_cy):
    """Moderate-size deterministic tetraquadric point set (6000 points) for fast QA checks."""
    rng = np.random.default_rng(42)
    return make_points(tq_cy, "tetraquadric", 3000, rng, holomorphic=True)
