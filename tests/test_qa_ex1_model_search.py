"""QA Exercise 1: Line-bundle model search and cohomology on the tetraquadric."""
from __future__ import annotations

import numpy as np
import pytest

from calabio.bundles import (
    MODEL,
    c2_vector,
    classify_line_bundle,
    hA,
    hP1,
    search_line_bundle_models,
    slope,
)
from calabio.metrics import slope_zero_t


def test_p1_and_ambient_cohomology():
    assert hP1(0) == (1, 0)
    assert hP1(2) == (3, 0)
    assert hP1(-1) == (0, 0)
    assert hP1(-2) == (0, 1)
    assert hP1(-3) == (0, 2)

    assert hA((0, 0, -2, 1)) == (1, 2)
    assert hA((1, -2, 0, 0)) == (1, 2)
    assert hA((-1, 2, 2, -1)) == (None, 0)


def test_canonical_model_classification_and_anomaly():
    c1 = classify_line_bundle(MODEL[0])
    c2 = classify_line_bundle(MODEL[1])
    c3 = classify_line_bundle(MODEL[2])
    assert c1 == ("1", 2, {"kappa": 2})
    assert c2 == ("1", 2, {"kappa": 1})
    assert c3 == ("2", 4, {"mu": 0, "kappa": 3})

    # c1(V) = L1 + L2 + L3 = 0
    assert np.all(np.sum(MODEL, axis=0) == 0)

    # Anomaly cancellation c2(V).J <= 24
    c2_vals = c2_vector(MODEL)
    assert np.allclose(c2_vals, [4.0, 10.0, 10.0, 4.0])
    assert np.all(c2_vals <= 24.0)


@pytest.mark.slow
def test_model_search_reproduces_baseline_candidates():
    cands = search_line_bundle_models(degree_range=range(-3, 4), seed=0)
    assert len(cands) == 165

    top = cands[0]
    assert (top.L1, top.L2, top.L3) == tuple(MODEL)
    assert (top.c1[1], top.c2[1], top.c3[1]) == (2, 2, 4)
    assert np.allclose(top.c2_dot_J, [4.0, 10.0, 10.0, 4.0])
    s1 = slope(top.L1, top.slope_zero_t)
    s2 = slope(top.L2, top.slope_zero_t)
    s3 = slope(top.L3, top.slope_zero_t)
    assert (s1**2 + s2**2) / np.sum(top.slope_zero_t) ** 4 < 1e-14
    assert abs(s1) < 1e-5 and abs(s2) < 1e-5 and abs(s3) < 1e-5


def test_slope_zero_curve_matches_reference(reference_results):
    for entry in reference_results["metric_summary"]:
        tau = entry["tau"]
        t = slope_zero_t(tau)
        assert np.allclose(t, entry["t"], rtol=1e-12, atol=1e-12)
        for L in MODEL:
            assert abs(slope(L, t)) < 1e-11
