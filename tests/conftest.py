"""Shared pytest fixtures for the calabio QA suite."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from calabio.geometry import make_points, schoen, tetraquadric, tian_yau


REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIR = REPO_ROOT / "data" / "reference_results"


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
