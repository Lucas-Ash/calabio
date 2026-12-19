"""Near-conifold Ricci-flat metrics (calabio.metrics.conifold) and amortized non-abelian HYM
(calabio.metrics.amortized_hym_nonabelian)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from calabio.bundles.definitions import bicubic_su3_monad
from calabio.geometry.catalog import bicubic, fermat_quintic
from calabio.geometry.cicy import ProjectiveSpace3
from calabio.geometry.sampling import make_points
from calabio.metrics.amortized import kahler_cone_family
from calabio.metrics.amortized_hym_nonabelian import (
    AmortizedNonAbelianHYMDataset,
    ConditionalNonAbelianHYMModel,
    amortized_nonabelian_diagnostics,
    make_conditional_nonabelian_hym,
    train_amortized_nonabelian_hym,
)
from calabio.metrics.conifold import (
    ThroatFeatureMap,
    conifold_diagnostics,
    dwork_conifold_nodes,
    normal_coordinate,
    sample_throat_points,
    train_conifold_metric,
)
from calabio.metrics.neural import PhiNetworkMetric, feature_jets_autograd
from calabio.metrics.trainer import NeuralMetricDataset
from calabio.metrics.verify import riemann_invariants
from calabio.operators.hym_nonabelian import NonAbelianHYMModel, verify_bundle_metric_covariance


class _ReferenceMetric(torch.nn.Module):
    """g = g_ref (a metric 'model' with no free function)."""

    def __init__(self) -> None:
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

    @property
    def device(self) -> torch.device:
        return self.p.device

    @property
    def param_dtype(self) -> torch.dtype:
        return self.p.dtype

    def metric_pullback(self, Z, J, g_ref, create_graph=True):  # noqa: ANN001
        return g_ref.to(torch.complex128) + 0.0 * self.p


# ----------------------------------------------------------------------------
# Conifold
# ----------------------------------------------------------------------------


def test_riemann_invariants_fubini_study_cp3() -> None:
    Z = np.random.default_rng(0).normal(size=(5, 4)) + 1j * np.random.default_rng(1).normal(size=(5, 4))
    ri = riemann_invariants(ProjectiveSpace3(), Z, [1.0], _ReferenceMetric())
    # R_{a bbar c dbar} = g g + g g  =>  |Rm|^2 = 2 n (n + 1) = 24, Ric = (n + 1) g  =>  R = 12
    np.testing.assert_allclose(ri["riemann_norm2"], 24.0, rtol=1e-6)
    np.testing.assert_allclose(ri["ricci_scalar"], 12.0, rtol=1e-6)


def test_dwork_nodes_are_the_conifold_singularities() -> None:
    nodes = dwork_conifold_nodes()
    assert nodes.shape == (125, 5)
    # distinct projective points
    proj = np.round(nodes / nodes[:, :1], 10)
    assert len({tuple(r) for r in proj}) == 125
    P, dP = fermat_quintic(1.0).eval(nodes)
    assert np.abs(P).max() < 1e-12 and np.abs(dP).max() < 1e-12
    _, dP9 = fermat_quintic(0.9).eval(nodes)
    assert np.abs(dP9).min() > 0.1


def test_throat_feature_jets_and_invariance() -> None:
    fq = fermat_quintic(0.95)
    rng = np.random.default_rng(0)
    bulk = make_points(fq, "auto", 6, rng)
    th = sample_throat_points(fq, dwork_conifold_nodes(), 30, rng=rng)
    fm = ThroatFeatureMap(fq)
    for pts in (bulk, th):
        Z, J = torch.from_numpy(pts["Z"]), torch.from_numpy(pts["J"])
        Ta, Tb = fm.jets(Z, J), feature_jets_autograd(fm, Z, J)
        assert float(((Ta - Tb).abs() / (Tb.abs() + 1e-6)).max().detach()) < 1e-5
    # (C^*)-invariance of every feature
    Z = torch.from_numpy(th["Z"])
    lam = torch.tensor(0.7 * np.exp(0.4j), dtype=torch.complex128)
    with torch.no_grad():
        assert float((fm(Z) - fm(lam * Z)).abs().max()) < 1e-10


def test_throat_sampler_reaches_the_tip_with_s_tip_linear_in_one_minus_psi() -> None:
    tips = []
    for psi in (0.95, 0.99):
        fq = fermat_quintic(psi)
        th = sample_throat_points(fq, dwork_conifold_nodes(), 300, rng=np.random.default_rng(3))
        assert np.abs(fq.eval(th["Z"], deriv=False)).max() < 1e-11
        np.testing.assert_allclose(th["s"], normal_coordinate(fq, th["Z"]), rtol=1e-12)
        tips.append(th["s"].min())
    # s >= |eps|^2 ∝ (1 - psi) on X: the tip value scales by 5 from psi = 0.95 to 0.99
    assert 4.5 < tips[0] / tips[1] < 5.5


def test_fubini_study_tip_curvature_scales_as_inverse_one_minus_psi() -> None:
    vals = []
    for psi in (0.98, 0.99):
        fq = fermat_quintic(psi)
        th = sample_throat_points(fq, dwork_conifold_nodes(), 400, rng=np.random.default_rng(5))
        tip = np.argsort(th["s"])[:6]
        vals.append(np.median(riemann_invariants(fq, th["Z"][tip], [1.0], _ReferenceMetric())["riemann_norm"]))
    assert 1.8 < vals[1] / vals[0] < 2.2


@pytest.mark.slow
def test_throat_training_learns_the_throat_and_keeps_the_kahler_class() -> None:
    torch.manual_seed(0)
    fq = fermat_quintic(0.95)
    rng = np.random.default_rng(0)
    tr = NeuralMetricDataset(fq, make_points(fq, "auto", 200, rng), [1.0], device="cpu")
    te = NeuralMetricDataset(fq, make_points(fq, "auto", 100, rng), [1.0], device="cpu")
    nodes = dwork_conifold_nodes()
    th = NeuralMetricDataset(fq, sample_throat_points(fq, nodes, 300, rng=rng), [1.0], device="cpu")
    tt = NeuralMetricDataset(fq, sample_throat_points(fq, nodes, 150, rng=rng), [1.0], device="cpu")
    model = PhiNetworkMetric(fq, hidden=24, depth=2, features=ThroatFeatureMap(fq))
    train_conifold_metric(
        model, tr, te, fq, th, tt, adam_epochs=6, batch_size=250, throat_batch=150, log_every=6, verbose=False
    )
    d = conifold_diagnostics(model, te, tt, fq)
    assert d["sigma_throat"] < 0.4 * d["sigma_throat_FS"]
    assert d["sigma"] < 0.7 * d["sigma_FS"]
    assert d["min_eig_ratio"] > 0.0
    assert d["volume_mc"] == pytest.approx(5.0, rel=0.05)


# ----------------------------------------------------------------------------
# Amortized non-abelian HYM
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bicubic_setup():
    cy = bicubic()
    mon = bicubic_su3_monad(cy)
    fam = kahler_cone_family(cy)
    pts = make_points(cy, "auto", 60, np.random.default_rng(0))
    return cy, mon, fam, pts


def test_conditional_model_is_identity_conditioned_at_init(bicubic_setup) -> None:
    cy, mon, fam, pts = bicubic_setup
    torch.manual_seed(0)
    cond = make_conditional_nonabelian_hym(fam, mon, [[1.0, 0.5], [1.0, 2.0]], hidden=16, depth=2)
    base = NonAbelianHYMModel(mon, hidden=16, depth=2)
    base.mlp.load_state_dict(cond.mlp.state_dict())
    data = AmortizedNonAbelianHYMDataset(fam, mon, [[1.0, 0.7]], points=pts)
    ds = data.tasks[0].ds
    H_b = base.eval_on_stencil(ds, slice(0, 40))
    for c in ([0.3, -0.3], [-0.5, 0.5]):
        H_c = cond.eval_on_stencil_at(ds, slice(0, 40), c)
        assert float((H_c - H_b).detach().abs().max()) < 1e-13
    with pytest.raises(RuntimeError):
        cond.eval_on_stencil(ds, slice(0, 4))


def test_conditional_model_exact_structure_and_scale_covariance(bicubic_setup) -> None:
    cy, mon, fam, pts = bicubic_setup
    torch.manual_seed(1)
    model = make_conditional_nonabelian_hym(fam, mon, [[1.0, 0.5], [1.0, 2.0]], hidden=16, depth=2)
    with torch.no_grad():  # switch on moduli dependence
        torch.nn.init.normal_(model.film.weight, std=0.3)
        torch.nn.init.normal_(model.mlp.out_proj.weight, std=0.3)
    data = AmortizedNonAbelianHYMDataset(fam, mon, [[1.0, 0.6], [1.0, 1.7]], points=pts)
    d = amortized_nonabelian_diagnostics(model, data)
    assert max(x["det_ratio_max_err"] for x in d) < 1e-12
    assert abs(d[0]["sigma_hym_rel"] - d[1]["sigma_hym_rel"]) > 1e-4  # genuinely moduli dependent
    for p in ([1.0, 0.6], [1.0, 1.7]):
        with model.conditioned(fam.coords(np.asarray(p))):
            assert verify_bundle_metric_covariance(mon, model, pts["Z"][:20]) < 1e-10
    # H_HYM(lambda t) = H_HYM(t): the scaled problem has the same normalized residual
    d_scaled = amortized_nonabelian_diagnostics(model, data, [[2.5, 1.5], [2.5, 4.25]])
    for a, b in zip(d, d_scaled):
        assert a["sigma_hym_rel"] == pytest.approx(b["sigma_hym_rel"], abs=1e-8)


@pytest.mark.slow
def test_amortized_training_reduces_the_hym_residual(bicubic_setup) -> None:
    cy, mon, fam, pts = bicubic_setup
    torch.manual_seed(0)
    params = [[1.0, 0.5], [1.0, 1.0], [1.0, 2.0]]
    data = AmortizedNonAbelianHYMDataset(fam, mon, params, points=pts)
    model = make_conditional_nonabelian_hym(fam, mon, params, hidden=16, depth=2)
    assert isinstance(model, ConditionalNonAbelianHYMModel)
    hist = train_amortized_nonabelian_hym(model, data, adam_steps=40, batch_size=96, log_every=40, verbose=False)
    assert hist[0]["rel_mean"] == pytest.approx(1.0, abs=1e-2)  # small non-zero output init
    assert hist[-1]["rel_mean"] < 0.95
