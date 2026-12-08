"""Reproducibility provenance metadata and manifold content fingerprinting."""
from __future__ import annotations

import datetime
import hashlib
import json
import platform
import subprocess
import sys
from typing import Any

import numpy as np
import torch

from calabio.geometry.cicy import CICY


def _git_commit_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return out or None
    except Exception:
        return None


def collect_provenance(
    seed: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture software, hardware, and RNG provenance metadata for reproducible artifacts."""
    from calabio import __version__

    cuda_avail = torch.cuda.is_available()
    info: dict[str, Any] = {
        "schema_version": "1.0",
        "calabio_version": __version__,
        "git_commit": _git_commit_sha(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_avail,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_avail else None,
        "seed": seed,
    }
    if extra:
        info["extra"] = extra
    return info


def manifold_signature(cy: CICY) -> dict[str, Any]:
    """Return deterministic metadata and SHA-256 hash identifying a CICY complex structure."""
    h = hashlib.sha256()
    h.update(np.asarray(cy.ambient, dtype=np.int64).tobytes())
    h.update(np.asarray(cy.degrees, dtype=np.int64).tobytes())
    for c in cy.c:
        h.update(np.ascontiguousarray(c, dtype=np.complex128).tobytes())
    return {
        "name": cy.name,
        "ambient": list(cy.ambient),
        "degrees": cy.degrees.tolist(),
        "sha256": h.hexdigest(),
    }
