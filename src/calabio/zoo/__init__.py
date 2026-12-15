"""Pre-trained model zoo: self-contained neural metric checkpoints with hash-verified manifests.

A zoo **entry** is a directory holding ``model.safetensors`` (weights + defining-polynomial
coefficients, ``float64``) and ``metadata.json`` (model class and constructor arguments, manifold
fingerprint, Kahler class, held-out diagnostics, full provenance). The **manifest**
(``manifest.json``, schema :data:`MANIFEST_SCHEMA`) lists entries with SHA-256 hashes of both files
and, once published, a download URL (Zenodo / Hugging Face). :func:`load_pretrained` verifies every
hash before constructing the model, so a checkpoint can never silently drift from its manifest.

Workflow::

    # build (see scripts/build_model_zoo.py) ...
    save_neural_checkpoint("zoo/quintic_phinet_3x64", model, cy, [1.0], diagnostics=diag)
    entry = make_manifest_entry("zoo/quintic_phinet_3x64", "quintic_phinet_3x64", "...")
    write_manifest("zoo/manifest.json", [entry])
    # ... and load
    model, cy, meta = load_pretrained("quintic_phinet_3x64", manifest="zoo/manifest.json")
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from safetensors.torch import load_file as _st_load
from safetensors.torch import save_file as _st_save

from calabio.geometry.cicy import CICY
from calabio.io.provenance import collect_provenance, manifold_signature

CHECKPOINT_SCHEMA = "calabio.neural_checkpoint/1.0"
MANIFEST_SCHEMA = "calabio.model_zoo/1.0"
ENTRY_FILES = ("model.safetensors", "metadata.json")
_ACTIVATIONS = {"GELU": "gelu", "SiLU": "silu", "Tanh": "tanh", "_SquareAct": "square"}


def default_cache_dir() -> Path:
    """``$CALABIO_ZOO_CACHE`` or ``~/.cache/calabio/zoo``."""
    return Path(os.environ.get("CALABIO_ZOO_CACHE", Path.home() / ".cache" / "calabio" / "zoo"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _mlp_kwargs(model: torch.nn.Module) -> dict[str, Any]:
    mlp: Any = model.mlp
    act = type(mlp.act).__name__
    if act not in _ACTIVATIONS:
        raise ValueError(f"Cannot record activation {act!r}; pass model_kwargs explicitly.")
    return {"hidden": int(mlp.in_proj.out_features), "depth": int(len(mlp.layers) + 1), "activation": _ACTIVATIONS[act]}


def _model_classes() -> dict[str, type]:
    from calabio.metrics.neural import DirectMetric, PhiNetworkMetric

    return {"PhiNetworkMetric": PhiNetworkMetric, "DirectMetric": DirectMetric}


# ----------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------


def save_neural_checkpoint(
    checkpoint_dir: str | Path,
    model: torch.nn.Module,
    cy: CICY,
    t: Sequence[float],
    *,
    model_kwargs: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
    training: dict[str, Any] | None = None,
    seed: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a self-contained ``PhiNetworkMetric`` / ``DirectMetric`` checkpoint on a CICY.

    Weights are stored in ``float64`` on CPU; the defining-polynomial coefficients are stored with
    them so :func:`load_neural_checkpoint` can rebuild the manifold without any other file.
    """
    classes = _model_classes()
    cls_name = type(model).__name__
    if cls_name not in classes:
        raise TypeError(f"Unsupported model class {cls_name}; supported: {sorted(classes)}")
    if not isinstance(cy, CICY):
        raise TypeError("Zoo checkpoints currently support CICY manifolds.")
    out = Path(checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {f"model.{k}": v.detach().to("cpu", torch.float64 if v.is_floating_point() else v.dtype).contiguous()
               for k, v in model.state_dict().items()}
    for j, c in enumerate(cy.c):
        c = np.asarray(c, dtype=np.complex128)
        tensors[f"cy.c_re_{j}"] = torch.from_numpy(np.ascontiguousarray(c.real))
        tensors[f"cy.c_im_{j}"] = torch.from_numpy(np.ascontiguousarray(c.imag))
    _st_save(tensors, str(out / "model.safetensors"))
    meta = {
        "schema": CHECKPOINT_SCHEMA,
        "model_class": cls_name,
        "model_kwargs": model_kwargs or _mlp_kwargs(model),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "manifold": manifold_signature(cy),
        "t": [float(x) for x in t],
        "diagnostics": diagnostics,
        "training": training,
        "provenance": collect_provenance(seed=seed, extra=extra_metadata),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    return out


def load_neural_checkpoint(
    checkpoint_dir: str | Path,
    *,
    cy: CICY | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.nn.Module, CICY, dict[str, Any]]:
    """Rebuild a model saved by :func:`save_neural_checkpoint`; verifies the manifold fingerprint."""
    d = Path(checkpoint_dir)
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"Unsupported checkpoint schema {meta.get('schema')!r}")
    tensors = _st_load(str(d / "model.safetensors"), device="cpu")
    m = meta["manifold"]
    if cy is None:
        coeffs = []
        for j in range(len(m["degrees"])):
            re = tensors[f"cy.c_re_{j}"].numpy()
            c = np.empty(re.shape, dtype=np.complex128)  # assign parts directly: keeps signed zeros bit-exact
            c.real, c.imag = re, tensors[f"cy.c_im_{j}"].numpy()
            coeffs.append(c)
        cy = CICY(m["name"], m["ambient"], m["degrees"], coeffs)
    got = manifold_signature(cy)["sha256"]
    if got != m["sha256"]:
        raise ValueError(f"Manifold fingerprint mismatch: checkpoint {m['sha256'][:12]} vs manifold {got[:12]}")
    cls = _model_classes()[meta["model_class"]]
    model = cls(cy, **meta["model_kwargs"], dtype=dtype, device=device)
    state = {k[len("model."):]: v for k, v in tensors.items() if k.startswith("model.")}
    model.load_state_dict({k: v.to(dtype) if v.is_floating_point() else v for k, v in state.items()}, strict=True)
    model.to(device)
    model.eval()
    return model, cy, meta


# ----------------------------------------------------------------------------
# Manifest & retrieval
# ----------------------------------------------------------------------------


def make_manifest_entry(
    checkpoint_dir: str | Path,
    name: str,
    description: str,
    *,
    url: str | None = None,
    archive_sha256: str | None = None,
    tags: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a manifest entry (file hashes + key metadata) for a checkpoint directory."""
    d = Path(checkpoint_dir)
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    return {
        "name": name,
        "description": description,
        "model_class": meta["model_class"],
        "model_kwargs": meta["model_kwargs"],
        "n_params": meta.get("n_params"),
        "manifold": {k: meta["manifold"][k] for k in ("name", "ambient", "degrees", "sha256")},
        "t": meta["t"],
        "diagnostics": meta.get("diagnostics"),
        "calabio_version": meta["provenance"].get("calabio_version"),
        "files": {fn: _sha256(d / fn) for fn in ENTRY_FILES},
        "url": url,
        "archive_sha256": archive_sha256,
        "tags": list(tags),
    }


def write_manifest(path: str | Path, entries: Sequence[dict[str, Any]]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": MANIFEST_SCHEMA, "entries": sorted(entries, key=lambda e: e["name"])}
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out


def bundled_manifest_path() -> Path:
    """Manifest shipped with the package (lists published entries)."""
    return Path(__file__).with_name("manifest.json")


def read_manifest(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else bundled_manifest_path()
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported manifest schema {doc.get('schema')!r}")
    return doc


def list_pretrained(manifest: str | Path | None = None) -> list[dict[str, Any]]:
    """Entries of a manifest (default: the bundled one)."""
    return list(read_manifest(manifest)["entries"])


def verify_entry(checkpoint_dir: str | Path, entry: dict[str, Any]) -> None:
    """Raise ``ValueError`` unless every file in ``checkpoint_dir`` matches the manifest hashes."""
    d = Path(checkpoint_dir)
    for fn, digest in entry["files"].items():
        p = d / fn
        if not p.is_file():
            raise ValueError(f"Missing zoo file {p}")
        got = _sha256(p)
        if got != digest:
            raise ValueError(f"SHA-256 mismatch for {p}: expected {digest[:12]}, got {got[:12]}")


def package_entry(checkpoint_dir: str | Path, archive_path: str | Path) -> str:
    """Create a ``.tar.gz`` of an entry for upload; returns its SHA-256."""
    d = Path(checkpoint_dir)
    out = Path(archive_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for fn in ENTRY_FILES:
            tar.add(d / fn, arcname=fn)
    return _sha256(out)


def fetch_pretrained(
    name: str,
    *,
    manifest: str | Path | None = None,
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
) -> Path:
    """Return a verified local directory for zoo entry ``name``, downloading it if needed.

    Looks in ``local_dir`` (if given), then ``cache_dir/name``; otherwise downloads the entry's
    ``url`` (a ``.tar.gz`` from :func:`package_entry`), checks ``archive_sha256`` and the per-file
    hashes, and unpacks it into the cache.
    """
    entries = {e["name"]: e for e in list_pretrained(manifest)}
    if name not in entries:
        raise KeyError(f"Unknown zoo entry {name!r}; available: {sorted(entries)}")
    entry = entries[name]
    candidates = [Path(local_dir)] if local_dir is not None else []
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    candidates.append(cache / name)
    for c in candidates:
        if all((c / fn).is_file() for fn in ENTRY_FILES):
            verify_entry(c, entry)
            return c
    if not entry.get("url"):
        raise FileNotFoundError(
            f"Zoo entry {name!r} has no download URL yet and was not found locally "
            f"(looked in {[str(c) for c in candidates]}). Build it with scripts/build_model_zoo.py."
        )
    target = cache / name
    with tempfile.TemporaryDirectory() as tmp:
        arc = Path(tmp) / "entry.tar.gz"
        with urllib.request.urlopen(entry["url"], timeout=120) as resp, arc.open("wb") as f:  # noqa: S310
            shutil.copyfileobj(resp, f)
        if entry.get("archive_sha256") and _sha256(arc) != entry["archive_sha256"]:
            raise ValueError(f"Archive hash mismatch for zoo entry {name!r}")
        stage = Path(tmp) / "stage"
        stage.mkdir()
        with tarfile.open(arc, "r:gz") as tar:
            for member in tar.getmembers():
                if member.name not in ENTRY_FILES or not member.isfile():
                    raise ValueError(f"Unexpected member {member.name!r} in zoo archive")
                src = tar.extractfile(member)
                assert src is not None
                (stage / member.name).write_bytes(src.read())
        verify_entry(stage, entry)
        target.mkdir(parents=True, exist_ok=True)
        for fn in ENTRY_FILES:
            shutil.move(str(stage / fn), target / fn)
    return target


def load_pretrained(
    name: str,
    *,
    manifest: str | Path | None = None,
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, CICY, dict[str, Any]]:
    """Fetch (if needed), verify and load a zoo entry: returns ``(model, cy, metadata)``."""
    d = fetch_pretrained(name, manifest=manifest, cache_dir=cache_dir, local_dir=local_dir)
    return load_neural_checkpoint(d, device=device)


__all__ = [
    "CHECKPOINT_SCHEMA",
    "MANIFEST_SCHEMA",
    "bundled_manifest_path",
    "default_cache_dir",
    "fetch_pretrained",
    "list_pretrained",
    "load_neural_checkpoint",
    "load_pretrained",
    "make_manifest_entry",
    "package_entry",
    "read_manifest",
    "save_neural_checkpoint",
    "verify_entry",
    "write_manifest",
]
