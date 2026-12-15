"""Output locations for artifacts written by the QA suite.

By default the QA suite never writes into tracked repository files: figures and exported
benchmark artifacts go to a per-run scratch directory (``$CALABIO_QA_OUTPUT_DIR`` if set,
otherwise a fresh temporary directory). To regenerate the committed live QA graphs in
``figures/qa/`` (and the Phase 7 example exports in ``data/benchmarks/phase7/``), set
``CALABIO_WRITE_QA_FIGURES=1`` -- this is what ``scripts/generate_qa_figures.py`` does.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


WRITE_TRACKED = _truthy(os.environ.get("CALABIO_WRITE_QA_FIGURES"))

if WRITE_TRACKED:
    QA_FIG_DIR = REPO_ROOT / "figures" / "qa"
    QA_DATA_DIR = REPO_ROOT / "data" / "benchmarks"
else:
    _base = os.environ.get("CALABIO_QA_OUTPUT_DIR")
    _root = Path(_base) if _base else Path(tempfile.mkdtemp(prefix="calabio-qa-"))
    QA_FIG_DIR = _root / "figures" / "qa"
    QA_DATA_DIR = _root / "data" / "benchmarks"

QA_FIG_DIR.mkdir(parents=True, exist_ok=True)
QA_DATA_DIR.mkdir(parents=True, exist_ok=True)
