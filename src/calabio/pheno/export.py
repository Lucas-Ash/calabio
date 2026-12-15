"""Phase 7.2: UV boundary-condition export for downstream RGE / BSM tools (JSON & SLHA2).

:class:`GUTBoundaryConditions` collects the string-derived UV data at a matching scale ``Q``:
Yukawa matrices (``Yu, Yd, Ye, Ynu``) with optional Monte Carlo errors, gauge couplings,
Kaluza-Klein threshold masses/multiplicities, the moduli point and provenance. It serializes to

* a self-describing, versioned JSON document (``to_json`` / ``from_json``, lossless incl. complex
  entries and error matrices), and
* an SLHA2-compatible text file (``to_slha`` / :func:`read_slha`): real and imaginary Yukawas in
  ``BLOCK YU/YD/YE/YN Q=...`` and ``BLOCK IMYU/IMYD/IMYE/IMYN``, gauge couplings in
  ``BLOCK GAUGE`` (``1: g'``, ``2: g``, ``3: g3``), and the string-specific data in the private
  blocks ``CALABIO`` (scale & moduli) and ``KKTHRESHOLDS`` (``i  mass  multiplicity``).

SLHA readers ignore unknown private blocks, so the files can be fed directly to RGE codes that
accept GUT-scale ``Q=`` boundary blocks.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "calabio.gut_boundary_conditions/1.0"
_YUKAWA_BLOCKS = {"Yu": "YU", "Yd": "YD", "Ye": "YE", "Ynu": "YN"}


def _cplx_to_json(M: np.ndarray | None) -> Any:
    if M is None:
        return None
    A = np.asarray(M, dtype=complex)
    return dict(re=A.real.tolist(), im=A.imag.tolist())


def _cplx_from_json(d: Any) -> np.ndarray | None:
    if d is None:
        return None
    return np.asarray(d["re"], dtype=float) + 1j * np.asarray(d["im"], dtype=float)


@dataclass
class GUTBoundaryConditions:
    """UV boundary conditions at matching scale ``Q`` (GeV) for RGE running.

    Attributes
    ----------
    scale_gev : float
        Matching scale ``Q`` (typically ``M_GUT`` or ``M_KK``).
    yukawas : dict
        Any of ``"Yu", "Yd", "Ye", "Ynu"`` -> complex ``(3, 3)`` (or ``n x n``) matrices.
    yukawa_errors : dict
        Optional absolute MC errors on ``|Y|`` entries with the same keys.
    gauge : dict
        Optional ``{"g1": .., "g2": .., "g3": ..}`` (``g1`` = hypercharge ``g'`` in SM normalization)
        or ``{"alpha_gut": ..}`` for a unified coupling.
    kk_thresholds : list of dict
        ``{"mass_gev": .., "multiplicity": .., "label": ..}`` entries.
    moduli : dict
        Moduli point (e.g. ``{"tau": 1.0, "t": [...]}``).
    metadata : dict
        Provenance (manifold, bundle, metric sigma, code version, ...).
    """

    scale_gev: float
    yukawas: dict[str, np.ndarray] = field(default_factory=dict)
    yukawa_errors: dict[str, np.ndarray] = field(default_factory=dict)
    gauge: dict[str, float] = field(default_factory=dict)
    kk_thresholds: list[dict[str, Any]] = field(default_factory=list)
    moduli: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for k in self.yukawas:
            if k not in _YUKAWA_BLOCKS:
                raise ValueError(f"Unknown Yukawa key '{k}'; expected one of {list(_YUKAWA_BLOCKS)}")
        if "alpha_gut" in self.gauge and not any(k in self.gauge for k in ("g1", "g2", "g3")):
            g = float(np.sqrt(4.0 * np.pi * self.gauge["alpha_gut"]))
            # SU(5) normalization: g1_GUT = sqrt(5/3) g' = g  ->  g' = sqrt(3/5) g
            self.gauge.update(g1=float(np.sqrt(3.0 / 5.0) * g), g2=g, g3=g)

    # -- JSON ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        def _clean(x: Any) -> Any:
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, (np.floating, np.integer)):
                return x.item()
            if isinstance(x, dict):
                return {k: _clean(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [_clean(v) for v in x]
            return x

        return dict(
            schema=SCHEMA,
            created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            scale_gev=float(self.scale_gev),
            yukawas={k: _cplx_to_json(v) for k, v in self.yukawas.items()},
            yukawa_errors={k: np.asarray(v, dtype=float).tolist() for k, v in self.yukawa_errors.items()},
            gauge={k: float(v) for k, v in self.gauge.items()},
            kk_thresholds=_clean(self.kk_thresholds),
            moduli=_clean(self.moduli),
            metadata=_clean(self.metadata),
        )

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GUTBoundaryConditions":
        if d.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported schema {d.get('schema')!r}; expected {SCHEMA!r}")
        return cls(
            scale_gev=float(d["scale_gev"]),
            yukawas={k: _cplx_from_json(v) for k, v in d.get("yukawas", {}).items()},
            yukawa_errors={k: np.asarray(v, dtype=float) for k, v in d.get("yukawa_errors", {}).items()},
            gauge=dict(d.get("gauge", {})),
            kk_thresholds=list(d.get("kk_thresholds", [])),
            moduli=dict(d.get("moduli", {})),
            metadata=dict(d.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "GUTBoundaryConditions":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # -- SLHA2 -----------------------------------------------------------------

    def to_slha(self, path: str | Path) -> Path:
        """Write an SLHA2-compatible boundary-condition file at ``Q = scale_gev``."""
        Q = f"{self.scale_gev:.8E}"
        lines = [
            "# SLHA2-compatible UV boundary conditions generated by calabio (Phase 7)",
            f"# schema: {SCHEMA}",
        ]
        for k, v in self.metadata.items():
            lines.append(f"# {k}: {v}")
        lines += ["BLOCK MODSEL", "    1    0   # general (non-SUSY-breaking-specific) input"]
        if self.gauge:
            lines.append(f"BLOCK GAUGE Q= {Q}")
            for i, key in ((1, "g1"), (2, "g2"), (3, "g3")):
                if key in self.gauge:
                    lines.append(f"    {i}    {self.gauge[key]: .16E}   # {key}")
        for key, blk in _YUKAWA_BLOCKS.items():
            if key not in self.yukawas:
                continue
            Y = np.asarray(self.yukawas[key], dtype=complex)
            for prefix, part in (("", Y.real), ("IM", Y.imag)):
                lines.append(f"BLOCK {prefix}{blk} Q= {Q}")
                for i in range(Y.shape[0]):
                    for j in range(Y.shape[1]):
                        lines.append(f"  {i + 1:3d}  {j + 1:3d}   {part[i, j]: .16E}   # {prefix}{key}({i + 1},{j + 1})")
        lines.append("BLOCK CALABIO")
        lines.append(f"    1    {self.scale_gev: .16E}   # matching scale Q [GeV]")
        mod_items = [(k, v) for k, v in self.moduli.items() if np.isscalar(v)]
        for idx, (k, v) in enumerate(mod_items, start=10):
            lines.append(f"  {idx:3d}    {float(v): .16E}   # modulus {k}")
        if self.kk_thresholds:
            lines.append(f"BLOCK KKTHRESHOLDS Q= {Q}")
            for i, th in enumerate(self.kk_thresholds, start=1):
                lab = th.get("label", "")
                lines.append(
                    f"  {i:3d}   {float(th['mass_gev']): .16E}   {int(th.get('multiplicity', 1)):5d}   # {lab}"
                )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out


def read_slha(path: str | Path) -> dict[str, dict[str, Any]]:
    """Minimal SLHA reader: returns ``{BLOCKNAME: {"Q": float|None, "entries": {key_tuple: value}}}``.

    Keys are integer index tuples; values are the first float after the indices. For
    ``KKTHRESHOLDS`` the value is ``(mass, multiplicity)``.
    """
    blocks: dict[str, dict[str, Any]] = {}
    cur: dict[str, Any] | None = None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        if toks[0].upper() == "BLOCK":
            name = toks[1].upper()
            q = None
            if "Q=" in [t.upper() for t in toks]:
                qi = [t.upper() for t in toks].index("Q=")
                q = float(toks[qi + 1])
            cur = dict(Q=q, entries={})
            blocks[name] = cur
            continue
        if cur is None:
            continue
        name = [k for k, v in blocks.items() if v is cur][0]
        if name == "KKTHRESHOLDS":
            cur["entries"][(int(toks[0]),)] = (float(toks[1]), int(toks[2]))
            continue
        idx: list[int] = []
        val = None
        for tok in toks:
            if val is None and tok.lstrip("+-").isdigit() and "." not in tok and "E" not in tok.upper():
                idx.append(int(tok))
            else:
                val = float(tok)
                break
        if val is None and len(idx) >= 2:
            val = float(idx.pop())
        if val is not None:
            cur["entries"][tuple(idx)] = val
    return blocks


def yukawas_from_slha(blocks: dict[str, dict[str, Any]], key: str = "Yu") -> np.ndarray:
    """Reassemble a complex Yukawa matrix from ``read_slha`` output (``BLOCK Y*`` + ``IMY*``)."""
    blk = _YUKAWA_BLOCKS[key]
    re = blocks[blk]["entries"]
    im = blocks.get("IM" + blk, {"entries": {}})["entries"]
    n = max(i for i, _ in re)
    m = max(j for _, j in re)
    Y = np.zeros((n, m), dtype=complex)
    for (i, j), v in re.items():
        Y[i - 1, j - 1] += v
    for (i, j), v in im.items():
        Y[i - 1, j - 1] += 1j * v
    return Y
