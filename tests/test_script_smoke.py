"""Smoke tests: every study script of the SDC / hierarchy campaign runs end to end in ``--quick`` mode.

Each script is run in a subprocess with its output redirected to a temporary JSON, so the committed
benchmark records are never touched. Slow tier (several minutes in total on CPU).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = [
    ("study_sdc_conifold.py", []),
    ("study_monad_mass_hierarchies.py", []),
    ("validate_monad_residue_yukawa.py", []),
    ("scan_monad_holomorphic_hierarchies.py", ["--families", "bicubic"]),
    ("study_conifold_sphere_volume.py", []),
    ("study_hierarchy_hym_robustness.py", []),
    ("study_three_family_monad.py", []),
]


@pytest.mark.slow
@pytest.mark.parametrize("script, extra", SCRIPTS, ids=[s for s, _ in SCRIPTS])
def test_study_script_quick_mode(script, extra, tmp_path):
    out = tmp_path / "out.json"
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--quick", "--threads", "1", "--out", str(out), *extra]
    proc = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=3600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    data = json.loads(out.read_text())
    assert isinstance(data, dict) and data
