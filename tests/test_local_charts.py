"""Local holomorphic charts and exact mixture densities for importance sampling (geometry.local_charts)."""
from __future__ import annotations

import numpy as np
import pytest

from calabio.geometry.catalog import bicubic
from calabio.geometry.local_charts import (
    COORDINATE_MEASURE,
    HypersurfaceGraphChart,
    MultiScaleGaussian,
    chart_density,
    sampler_density,
)
from calabio.geometry.sampling import SAMPLERS, make_points


@pytest.fixture(scope="module")
def setup():
    cy = bicubic()
    rng = np.random.default_rng(3)
    _, mix = SAMPLERS["auto"](cy, 64, rng)
    pts = make_points(cy, "auto", 60, rng)
    chart = HypersurfaceGraphChart(cy, pts["Z"][0] * 1.0)
    return cy, mix, pts, chart, rng


def test_sampler_density_reproduces_make_points(setup):
    cy, mix, pts, _, _ = setup
    D = sampler_density(cy, pts["Z"], pts["J"], mix)
    assert np.allclose(D, pts["Drho"], rtol=1e-10)


def test_chart_round_trip_and_sheet(setup):
    cy, _, _, chart, rng = setup
    y = 0.1 * (rng.normal(size=(50, 3)) + 1j * rng.normal(size=(50, 3)))
    W, ok = chart.sample_points(y)
    assert ok.all()
    Zn, _, _ = cy.residue_data(W)  # another representative
    y2, _ = chart.coords(Zn)
    assert np.allclose(y2, y, atol=1e-10)
    ii, _ = chart.on_sheet(Zn, radius=1.0)
    assert len(ii) == len(y)


def test_code_jacobian_matches_finite_differences(setup):
    cy, _, _, chart, rng = setup
    y = 0.1 * (rng.normal(size=(20, 3)) + 1j * rng.normal(size=(20, 3)))
    W, _ = chart.sample_points(y)
    Zn, J, _ = cy.residue_data(W)
    a = chart.code_jacobian(Zn, J)
    h = 1e-6
    for k in range(3):
        dy = np.zeros(3, complex)
        dy[k] = h
        W2, _ = chart.sample_points(y + dy)
        # same normalization as Zn (patch coordinate per block = 1)
        Zn2 = W2.copy()
        for b in cy.blocks:
            m = b.start + np.argmax(np.abs(Zn[:, b]), axis=1)
            Zn2[:, b] = W2[:, b] / W2[np.arange(len(W2)), m][:, None]
        fd = (Zn2 - Zn) / h
        assert np.allclose(fd, np.einsum("nhi,ni->nh", J, a[:, :, k]), atol=1e-4)


def test_multiscale_gaussian_is_normalized():
    rng = np.random.default_rng(0)
    q = MultiScaleGaussian([0.2, 0.4], [0.3, 0.6])
    y = q.sample(200000, rng)
    assert np.linalg.norm(y, axis=1).max() < 0.6
    # E_q[1 / q] = Lebesgue volume of the support (the R = 0.6 ball in R^6)
    vol = np.pi**3 * 0.6**6 / 6
    assert abs(np.mean(1.0 / q.pdf(y)) / vol - 1) < 0.03


@pytest.mark.slow
def test_coordinate_measure_constant(setup):
    """Mass of a chart region two ways: uniform-sampler hit rate vs chart integral of ``Drho``."""
    cy, mix, _, chart, _ = setup
    rng = np.random.default_rng(11)
    q = MultiScaleGaussian([1.0], [1.0])
    W, ok = chart.sample_points(q.sample(20000, rng))
    Zn, J, _ = cy.residue_data(W[ok])
    v = sampler_density(cy, Zn, J, mix) / chart_density(chart, q, Zn, J)
    v = np.concatenate([v, np.zeros((~ok).sum())])
    p_chart, se_chart = v.mean(), v.std() / np.sqrt(len(v))
    hits = n = 0
    for _ in range(10):
        pts = make_points(cy, "auto", 10000, rng)
        hits += len(chart.on_sheet(pts["Z"], 1.0)[0])
        n += len(pts["Z"])
    p_unif, se_unif = hits / n, np.sqrt(hits) / n
    assert abs(p_chart - p_unif) < 4 * np.hypot(se_chart, se_unif)
    assert COORDINATE_MEASURE == pytest.approx(6 / np.pi**3)
