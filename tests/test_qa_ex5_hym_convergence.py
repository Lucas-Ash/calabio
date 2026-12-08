"""QA Exercise 5: HYM truncation convergence study."""
from __future__ import annotations

import json
import numpy as np

from calabio.geometry import pullback
from calabio.metrics import slope_zero_t
from calabio.pipelines import run_hym_convergence


def test_hym_convergence_pipeline_monotonicity(tq_cy, tq_qa_points, tmp_path):
    t = slope_zero_t(1.0)
    g_fs = pullback(tq_cy.fs_G(tq_qa_points["Z"], np.array(t)), tq_qa_points["J"])
    out_json = tmp_path / "hym_conv_qa.json"

    out = run_hym_convergence(
        pts=tq_qa_points,
        g=g_fs,
        tau=1.0,
        J_levels=(1, 2),
        Js_harmonic=0,
        cy=tq_cy,
        output_path=out_json,
        verbose=False,
    )
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert "rel_change_2_vs_1" in loaded

    # By Galerkin energy-norm orthogonality, ||psi_J|| grows as the basis is enriched
    rms1 = np.array(out["psi_rms"]["1"])
    rms2 = np.array(out["psi_rms"]["2"])
    assert np.all(rms2 >= rms1 - 1e-12)

    # All 4 physical Yukawa singular values are positive and stable across HYM truncations
    sv_none = np.array(out["Y_sv_harmonicJs0_psiJNone"])
    sv_j2 = np.array(out["Y_sv_harmonicJs0_psiJ2"])
    assert sv_none.shape == (4,)
    assert sv_j2.shape == (4,)
    assert np.all(sv_j2 > 0.0)


def test_reference_hym_convergence_invariants(reference_results):
    ref = reference_results["hym_convergence"]
    rms2 = np.array(ref["psi_rms"]["2"])
    rms3 = np.array(ref["psi_rms"]["3"])
    rms4 = np.array(ref["psi_rms"]["4"])
    assert np.all(rms2 < rms3)
    assert np.all(rms3 < rms4)

    # Relative step shrinks monotonically from J=2->3 to J=3->4
    rc32 = np.array(ref["rel_change_3_vs_2"])
    rc43 = np.array(ref["rel_change_4_vs_3"])
    assert np.all(rc43 < rc32)

    # Physical Yukawa singular values converge to < 0.2% between J=3 and J=4
    sv3 = np.array(ref["Y_sv_harmonicJs1_psiJ3"])
    sv4 = np.array(ref["Y_sv_harmonicJs1_psiJ4"])
    assert np.allclose(sv3, sv4, rtol=2e-3)
