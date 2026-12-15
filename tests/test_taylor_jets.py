"""Taylor-mode (jet) d dbar phi must match the nested-autograd Wirtinger Hessian exactly."""
import numpy as np
import pytest
import torch

from calabio.geometry import bicubic, make_points, make_toric_points, quintic, symmetric_tetraquadric, toric_bicubic
from calabio.metrics import PhiNetworkMetric
from calabio.metrics.amortized import ConditionalPhiNetworkMetric
from calabio.metrics.neural import feature_jets_autograd, local_wirtinger_hessian


def _points(name):
    if name == "toric_bicubic":
        cy = toric_bicubic()
        p = make_toric_points(cy, n_samples=120, rng=np.random.default_rng(0))
    else:
        cy = {"tetraquadric": symmetric_tetraquadric(3), "quintic": quintic(1), "bicubic": bicubic(6)}[name]
        p = make_points(cy, "auto", 120, np.random.default_rng(0))
    return cy, torch.from_numpy(p["Z"]), torch.from_numpy(p["J"])


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


@pytest.mark.parametrize("name", ["tetraquadric", "quintic", "bicubic", "toric_bicubic"])
def test_feature_jets_match_autograd(name):
    cy, Z, J = _points(name)
    m = PhiNetworkMetric(cy, hidden=8, depth=2)
    assert _rel(m.features.jets(Z, J), feature_jets_autograd(m.features, Z, J)) < 1e-12


@pytest.mark.parametrize("activation", ["square", "gelu", "tanh", "silu"])
def test_phi_network_taylor_matches_autograd(activation):
    torch.manual_seed(0)
    cy, Z, J = _points("tetraquadric")
    m = PhiNetworkMetric(cy, hidden=16, depth=3, activation=activation)
    with torch.no_grad():
        for prm in m.mlp.parameters():
            prm.normal_(0, 0.4)
    assert m.uses_taylor
    ref = local_wirtinger_hessian(m.phi, Z, J, create_graph=False)
    assert _rel(m.ddbar_phi(Z, J, create_graph=False), ref) < 1e-12


@pytest.mark.parametrize("conditioning", ["film", "hyper", "concat"])
def test_conditional_taylor_matches_autograd_with_param_grads(conditioning):
    torch.manual_seed(0)
    cy, Z, J = _points("tetraquadric")
    m = ConditionalPhiNetworkMetric(cy, 1, hidden=16, depth=3, conditioning=conditioning)
    with torch.no_grad():
        for prm in m.parameters():
            prm.normal_(0, 0.4)
    c = torch.tensor([0.3], dtype=torch.float64)
    g0 = torch.zeros(Z.shape[0], 3, 3, dtype=torch.complex128)
    out = {}
    for taylor in (True, False):
        m.taylor = taylor
        assert m.uses_taylor == taylor
        g = m.metric_pullback(Z, J, g0, c)
        grads = torch.autograd.grad(g.abs().pow(2).sum(), list(m.parameters()), allow_unused=True)
        out[taylor] = (g.detach(), grads)
    assert _rel(out[True][0], out[False][0]) < 1e-12
    for a, b in zip(out[True][1], out[False][1]):
        if a is not None and b is not None and b.abs().max() > 0:
            assert _rel(a, b) < 1e-10


def test_attention_conditioning_falls_back_to_autograd():
    cy, _, _ = _points("tetraquadric")
    m = ConditionalPhiNetworkMetric(cy, 1, hidden=8, depth=2, conditioning="attention")
    assert not m.uses_taylor
