"""Point-set interchange with other numerical Calabi-Yau codes for identical-point comparisons.

Two formats are supported:

1. **calabio portable point set** (``.npz``, schema ``calabio.pointset/1.0``): a minimal, documented
   layout any code can read -- homogeneous coordinates ``Z (n, nh)`` (complex), Monte Carlo weights
   ``w`` for the ``|Omega|^2``-measure (mean 1), ``omega_abs2 = |Omega_123|^2`` and the local Jacobian
   ``J (n, nh, 3)`` of the chart in which ``omega_abs2`` is expressed, plus the configuration matrix
   and defining-polynomial coefficients (monomial exponents + complex coefficients).

2. **cymetric dataset layout** (``dataset.npz`` as written by cymetric's ``prepare_dataset``):
   ``X_train / X_val`` hold ``concat(Re Z, Im Z)`` and ``y_train / y_val`` hold the columns
   ``(weight, |Omega|^2)``; ``val_pullbacks`` holds pullback matrices ``(n, 3, nh)`` with
   ``g_X = pb g_A pb^dagger``. The column layout follows cymetric's documented convention; the
   round trip is tested within calabio, but not against a live cymetric installation, so check one
   file by hand (e.g. compare the FS ``sigma`` both codes report) before relying on it.

Because ``|Omega_123|^2`` and pullbacks depend on the chart, imported point sets are always
re-processed through calabio's own chart machinery (:meth:`CICY.residue_data`); only the points and
the chart-independent ``|Omega|^2``-measure weights are taken from the file. The weights fix the
measure up to a constant, which is calibrated so the Fubini-Study Monte Carlo volume equals the exact
``kappa(t_ref)`` (a ratio estimator; unbiased as the sample grows).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from calabio.geometry.cicy import CICY, pullback
from calabio.io.provenance import manifold_signature

POINTSET_SCHEMA = "calabio.pointset/1.0"


def _manifold_payload(cy: CICY) -> dict[str, Any]:
    return {
        "name": cy.name,
        "ambient": [int(a) for a in cy.ambient],
        "degrees": np.asarray(cy.degrees, dtype=int).tolist(),
        "sha256": manifold_signature(cy)["sha256"],
    }


def export_pointset(path: str | Path, cy: CICY, pts: dict[str, Any], *, metadata: dict[str, Any] | None = None) -> Path:
    """Write ``pts`` (from :func:`calabio.geometry.make_points`) as a portable ``.npz`` point set."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "Z": np.asarray(pts["Z"], dtype=np.complex128),
        "J": np.asarray(pts["J"], dtype=np.complex128),
        "w": np.asarray(pts["w"], dtype=np.float64),
        "omega_abs2": 1.0 / np.asarray(pts["dpb2"], dtype=np.float64),
    }
    if "Drho" in pts:
        arrays["Drho"] = np.asarray(pts["Drho"], dtype=np.float64)
    for j, (E, c) in enumerate(zip(cy.E, cy.c)):
        arrays[f"poly{j}_exponents"] = np.asarray(E, dtype=np.int64)
        arrays[f"poly{j}_coeffs"] = np.asarray(c, dtype=np.complex128)
    header = {"schema": POINTSET_SCHEMA, "manifold": _manifold_payload(cy), "n_points": int(len(arrays["w"]))}
    if metadata:
        header["metadata"] = metadata
    arrays["header_json"] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(out, **arrays)  # type: ignore[arg-type]
    return out


def load_pointset(path: str | Path) -> tuple[CICY, dict[str, Any], dict[str, Any]]:
    """Read a portable point set, rebuilding the :class:`CICY` from the stored coefficients."""
    with np.load(Path(path), allow_pickle=False) as f:
        header = json.loads(bytes(f["header_json"]).decode("utf-8"))
        if header.get("schema") != POINTSET_SCHEMA:
            raise ValueError(f"Unsupported point-set schema {header.get('schema')!r}")
        m = header["manifold"]
        coeffs = [f[f"poly{j}_coeffs"] for j in range(len(m["degrees"]))]
        cy = CICY(m["name"], m["ambient"], m["degrees"], coeffs)
        for j, E in enumerate(cy.E):
            if not np.array_equal(np.asarray(E), f[f"poly{j}_exponents"]):
                raise ValueError("Monomial ordering in file does not match calabio's multidegree_monomials.")
        if m.get("sha256") and manifold_signature(cy)["sha256"] != m["sha256"]:
            raise ValueError("Manifold fingerprint mismatch: the stored coefficients do not reproduce the header's SHA-256.")
        pts = {k: f[k] for k in ("Z", "J", "w", "omega_abs2", "Drho") if k in f}
    pts["dpb2"] = 1.0 / pts.pop("omega_abs2")
    pts["rho_degree"] = 1.0
    return cy, pts, header


def points_from_coordinates(
    cy: CICY,
    Z: np.ndarray,
    weights: np.ndarray,
    *,
    t_ref: Sequence[float] | None = None,
    polish_steps: int = 2,
) -> dict[str, Any]:
    """Build a calabio point dict from foreign homogeneous coordinates and ``|Omega|^2``-measure weights.

    Recomputes the chart (``J``, ``dpb2``) with calabio, normalizes ``w`` to mean 1 and calibrates
    ``Drho`` so the Fubini-Study volume at ``t_ref`` (default all ones) equals ``kappa(t_ref)``.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    if polish_steps:
        Z = cy.polish(Z, steps=polish_steps)
    Zn, J, dpb2 = cy.residue_data(Z)  # type: ignore[misc]  # 3-tuple when holomorphic=False
    w = np.asarray(weights, dtype=np.float64)
    if np.any(~np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("Weights must be finite and positive.")
    w = w / w.mean()
    t = np.ones(cy.F) if t_ref is None else np.asarray(t_ref, dtype=float)
    detg = np.real(np.linalg.det(pullback(cy.fs_G(Zn, t), J)))
    # Drho = c / (w dpb2); choose c so mean(detg / Drho) = kappa(t).
    c = float(np.mean(detg * w * dpb2)) / float(cy.kappa(t))
    Drho = c / (w * dpb2)
    return {
        "Z": Zn,
        "J": J,
        "dpb2": dpb2,
        "w": w,
        "Drho": Drho,
        "rho_degree": 1.0,
        "resid": float(np.abs(cy.eval(Zn, deriv=False)).max()),
        "ess": float(w.sum() ** 2 / (w**2).sum() / len(w)),
    }


def to_cymetric_dataset(
    path: str | Path,
    cy: CICY,
    pts: dict[str, Any],
    *,
    val_split: float = 0.1,
    seed: int = 0,
) -> Path:
    """Write ``pts`` in cymetric's ``dataset.npz`` layout (train/validation split, pullbacks)."""
    n = len(pts["w"])
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(round(val_split * n))
    val, tr = perm[:n_val], perm[n_val:]
    Z = np.asarray(pts["Z"], dtype=np.complex128)
    X = np.concatenate([Z.real, Z.imag], axis=1)
    omega = 1.0 / np.asarray(pts["dpb2"], dtype=np.float64)
    y = np.stack([np.asarray(pts["w"], dtype=np.float64), omega], axis=1)
    pb = np.transpose(np.asarray(pts["J"], dtype=np.complex128), (0, 2, 1))  # (n, 3, nh): g = pb G pb^dag
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X_train=X[tr],
        y_train=y[tr],
        X_val=X[val],
        y_val=y[val],
        train_pullbacks=pb[tr],
        val_pullbacks=pb[val],
        calabio_header=np.frombuffer(
            json.dumps({"source": "calabio", "manifold": _manifold_payload(cy)}).encode("utf-8"), dtype=np.uint8
        ),
    )
    return out


def from_cymetric_dataset(
    path: str | Path,
    cy: CICY,
    *,
    split: str = "train",
    t_ref: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Load the ``train`` or ``val`` split of a cymetric ``dataset.npz`` as a calabio point dict."""
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    with np.load(Path(path), allow_pickle=False) as f:
        X = np.asarray(f[f"X_{split}"], dtype=np.float64)
        y = np.asarray(f[f"y_{split}"], dtype=np.float64)
    nh = X.shape[1] // 2
    if nh != cy.nh:
        raise ValueError(f"Point dimension {nh} does not match the manifold's {cy.nh} homogeneous coordinates.")
    Z = X[:, :nh] + 1j * X[:, nh:]
    return points_from_coordinates(cy, Z, y[:, 0], t_ref=t_ref)


def sigma_on_pointset(metric_fn: Any, pts: dict[str, Any]) -> float:
    """Monge-Ampere ``sigma`` of ``metric_fn(Z, J) -> g (n, 3, 3)`` on a (possibly imported) point set."""
    g = metric_fn(pts["Z"], pts["J"])
    eta = np.real(np.linalg.det(g)) * pts["dpb2"]
    w = pts["w"]
    r = eta / (np.sum(w * eta) / w.sum())
    return float(np.sum(w * np.abs(r - 1.0)) / w.sum())
