"""Structured HDF5 point-cloud storage and SafeTensors metric/model checkpointing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

from calabio.geometry.cicy import CICY
from calabio.metrics.ansatz import Ansatz, MetricModel, Piece
from .provenance import collect_provenance, manifold_signature


# ----------------------------------------------------------------------------
# HDF5 Point Cloud I/O
# ----------------------------------------------------------------------------


def save_point_cloud(
    path: str | Path,
    cy: CICY,
    pts: dict[str, Any],
    *,
    kind: str | None = None,
    seed: int | None = None,
    compression: str | None = "gzip",
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a sampled CICY point cloud to HDF5 with manifold fingerprint & provenance."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    scalars: dict[str, Any] = {}
    with h5py.File(out, "w") as hf:
        grp_pts = hf.create_group("points")
        for k, v in pts.items():
            if isinstance(v, np.ndarray):
                grp_pts.create_dataset(k, data=v, compression=compression)
            else:
                scalars[k] = float(v) if isinstance(v, (int, float, np.number)) else v

        grp_cy = hf.create_group("manifold_coeffs")
        for idx, c in enumerate(cy.c):
            grp_cy.create_dataset(f"c_{idx}", data=np.asarray(c, dtype=np.complex128))

        hf.attrs["manifold_json"] = json.dumps(manifold_signature(cy))
        hf.attrs["scalars_json"] = json.dumps(scalars)
        hf.attrs["kind"] = kind or ""
        hf.attrs["provenance_json"] = json.dumps(
            collect_provenance(seed=seed, extra=extra_metadata)
        )
    return out


def load_point_cloud(
    path: str | Path,
    *,
    expected_cy: CICY | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load an HDF5 point cloud and its metadata, optionally verifying manifold SHA-256."""
    inp = Path(path)
    pts: dict[str, Any] = {}
    with h5py.File(inp, "r") as hf:
        for k in hf["points"]:
            pts[k] = hf["points"][k][...]
        scalars = json.loads(hf.attrs["scalars_json"])
        pts.update(scalars)
        meta = {
            "manifold": json.loads(hf.attrs["manifold_json"]),
            "kind": str(hf.attrs.get("kind", "")),
            "provenance": json.loads(hf.attrs["provenance_json"]),
        }
    if expected_cy is not None:
        exp_sha = manifold_signature(expected_cy)["sha256"]
        got_sha = meta["manifold"]["sha256"]
        if got_sha != exp_sha:
            raise ValueError(
                f"Manifold mismatch in {inp}: expected sha256={exp_sha[:12]}, got {got_sha[:12]}."
            )
    return pts, meta


# ----------------------------------------------------------------------------
# SafeTensors Self-Contained Metric Model Checkpoints
# ----------------------------------------------------------------------------


def save_metric_checkpoint(
    checkpoint_dir: str | Path,
    model: MetricModel,
    cy: CICY,
    t: Sequence[float],
    *,
    diagnostics: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
    seed: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a self-contained metric checkpoint (``model.safetensors`` + ``metadata.json``).

    Stores both the trained Hermitian parameters (``Ar``, ``Ai``, ``u``) AND the ansatz
    whitening matrices ``V`` (split into float64 real/imag tensors) plus defining polynomial
    coefficients so the checkpoint can be reloaded without the original training points.
    """
    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {
        "u": model.u.detach().cpu().to(torch.float64).contiguous(),
    }
    for i, (Ar, Ai, piece) in enumerate(zip(model.Ar, model.Ai, model.ans.pieces)):
        tensors[f"Ar_{i}"] = Ar.detach().cpu().to(torch.float64).contiguous()
        tensors[f"Ai_{i}"] = Ai.detach().cpu().to(torch.float64).contiguous()
        V_arr = np.asarray(piece.V, dtype=np.complex128)
        tensors[f"V_re_{i}"] = torch.from_numpy(np.ascontiguousarray(V_arr.real))
        tensors[f"V_im_{i}"] = torch.from_numpy(np.ascontiguousarray(V_arr.imag))

    for j, c in enumerate(cy.c):
        c_arr = np.asarray(c, dtype=np.complex128)
        tensors[f"cy_c_re_{j}"] = torch.from_numpy(np.ascontiguousarray(c_arr.real))
        tensors[f"cy_c_im_{j}"] = torch.from_numpy(np.ascontiguousarray(c_arr.imag))

    safetensors_save(tensors, str(out_dir / "model.safetensors"))

    meta: dict[str, Any] = {
        "manifold": manifold_signature(cy),
        "t": [float(x) for x in t],
        "ansatz": {
            "mixed_deg": [int(x) for x in model.ans.mixed.deg],
            "factor_deg": [int(x) for x in model.ans.k_f],
            "piece_dims": [int(p.N) for p in model.ans.pieces],
        },
        "diagnostics": diagnostics,
        "history": history,
        "provenance": collect_provenance(seed=seed, extra=extra_metadata),
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out_dir


def load_metric_checkpoint(
    checkpoint_dir: str | Path,
    *,
    cy: CICY | None = None,
    device: str | torch.device = "cpu",
) -> tuple[MetricModel, Ansatz, CICY, dict[str, Any]]:
    """Reload a self-contained metric checkpoint onto ``device`` (CPU or CUDA)."""
    in_dir = Path(checkpoint_dir)
    with (in_dir / "metadata.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)

    tensors = safetensors_load(str(in_dir / "model.safetensors"), device="cpu")
    m_info = meta["manifold"]

    if cy is None:
        coeffs = []
        for j in range(len(m_info["degrees"])):
            c = np.empty(tensors[f"cy_c_re_{j}"].shape, dtype=np.complex128)
            # Assign parts directly (``re + 1j * im`` flips signed zeros and breaks the SHA-256 fingerprint)
            c.real, c.imag = tensors[f"cy_c_re_{j}"].numpy(), tensors[f"cy_c_im_{j}"].numpy()
            coeffs.append(c)
        cy = CICY(m_info["name"], m_info["ambient"], m_info["degrees"], coeffs)
    else:
        exp_sha = manifold_signature(cy)["sha256"]
        if exp_sha != m_info["sha256"]:
            raise ValueError(
                f"Manifold mismatch loading {in_dir}: expected {exp_sha[:12]}, got {m_info['sha256'][:12]}."
            )

    ans_info = meta["ansatz"]
    mixed_deg = ans_info["mixed_deg"]
    factor_deg = ans_info["factor_deg"]

    def _load_V(idx: int) -> np.ndarray:
        return tensors[f"V_re_{idx}"].numpy() + 1j * tensors[f"V_im_{idx}"].numpy()

    mixed_piece = Piece.from_whitening(cy, mixed_deg, _load_V(0))
    factor_pieces = []
    for f_idx in range(cy.F):
        d = [0] * cy.F
        d[f_idx] = int(factor_deg[f_idx])
        factor_pieces.append(Piece.from_whitening(cy, d, _load_V(1 + f_idx)))

    ans = Ansatz.from_pieces(cy, mixed_piece, factor_pieces, factor_deg)
    model = MetricModel(ans, device=device)
    dev = model.device
    with torch.no_grad():
        model.u.copy_(tensors["u"].to(device=dev, dtype=torch.float64))
        for i in range(len(ans.pieces)):
            model.Ar[i].copy_(tensors[f"Ar_{i}"].to(device=dev, dtype=torch.float64))
            model.Ai[i].copy_(tensors[f"Ai_{i}"].to(device=dev, dtype=torch.float64))
    return model, ans, cy, meta
