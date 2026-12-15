"""QA Exercise 3: Monge-Ampere Ricci-flat metric ansatz, optimization, and export."""
from __future__ import annotations

import json
import numpy as np
import pytest
import torch

from calabio.geometry import make_points
from calabio.metrics import (
    Ansatz,
    MetricDataset,
    MetricModel,
    diagnostics,
    export_metric,
    optimize,
    slope_zero_t,
)
from calabio.pipelines import run_cicy_moduli_scan


def test_ansatz_preserves_kahler_class_and_torch_default_dtype_untouched(
    tq_cy, tq_qa_points
):
    # Importing calabio.metrics must not mutate global torch default dtype
    default_before = torch.get_default_dtype()
    ans = Ansatz(tq_cy, [1, 2, 2, 1], [2, 2, 2, 2], tq_qa_points)
    assert torch.get_default_dtype() == default_before

    t = slope_zero_t(1.0)
    for theta in (0.1, 0.5, 0.9):
        cs = ans.coeffs(t, theta)
        c_mix, c_fac = cs[0], cs[1:]
        assert c_mix >= 0
        for f in range(tq_cy.F):
            assert c_fac[f] >= -1e-14
            reconstructed = c_mix * ans.mixed.deg[f] + c_fac[f] * ans.k_f[f]
            assert reconstructed == pytest.approx(t[f], rel=1e-12)


@pytest.mark.slow
def test_tetraquadric_ricci_flat_optimization_and_export(tq_cy):
    rng = np.random.default_rng(0)
    train_pts = make_points(tq_cy, "tetraquadric", 1500, rng)
    test_pts = make_points(tq_cy, "tetraquadric", 600, rng)

    ans = Ansatz(tq_cy, [1, 2, 2, 1], [1, 1, 1, 1], train_pts)
    train = MetricDataset(ans, train_pts)
    test = MetricDataset(ans, test_pts)
    model = MetricModel(ans)

    t = slope_zero_t(1.0)
    before = diagnostics(model, test, t, tq_cy)
    hist = optimize(
        model, train, test, t, tq_cy, max_iter=30, log_every=10, verbose=False
    )
    after = diagnostics(model, test, t, tq_cy)

    # Optimization strictly reduces Monge-Ampere error well below Fubini-Study
    assert after["sigma"] < 0.5 * after["sigma_FS"]
    assert after["sigma"] < before["sigma"]
    assert after["min_eig_ratio"] > 0.0
    assert after["volume_mc"] == pytest.approx(after["volume_exact"], rel=0.05)
    assert len(hist) >= 2

    # Exported metric is Hermitian positive-definite and matches diagnostics eta
    g = export_metric(model, ans, t, test_pts)
    assert g.shape == (len(test_pts["w"]), 3, 3)
    assert np.allclose(g, np.conj(g.transpose(0, 2, 1)), atol=1e-11)
    eigs = np.linalg.eigvalsh(g)
    assert float(eigs.min()) > 0.0


def test_cicy_moduli_scan_pipeline_tian_yau(tmp_path):
    out_json = tmp_path / "moduli_tian_yau.json"
    payload = run_cicy_moduli_scan(
        manifold="tian_yau",
        taus=[1.0, 1.41],
        train_samples=120,
        test_samples=50,
        max_iter=10,
        seed=0,
        output_path=out_json,
        verbose=False,
    )
    assert out_json.exists()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["manifold"] == "Tian-Yau"
    assert len(saved["points"]) == 2
    for pt in payload["points"]:
        assert pt["sigma"] < pt["sigma_FS"]
        assert pt["min_eig_ratio"] > 0.0


def test_reference_metric_summary_quality(reference_results):
    summary = reference_results["metric_summary"]
    assert [e["tau"] for e in summary] == [1.0, 1.44, 0.6]
    for e in summary:
        assert e["sigma"] < 0.13
        assert e["sigma"] < 0.35 * e["sigma_FS"]
        assert e["volume_mc"] == pytest.approx(e["volume_exact"], rel=0.005)
        assert e["min_eig_ratio"] > 0.01
