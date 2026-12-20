"""Three-family positive monads on free quotients (bundles.equivariant)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from calabio.bundles import monad_representatives
from calabio.bundles.equivariant import (
    LinearGroup,
    equivariant_monad,
    invariant_monad_cohomology,
    monad_surjectivity,
    positive_monad_search,
)
from calabio.geometry.cicy import pullback
from calabio.geometry.quotients import bicubic_z3xz3, quintic_z5
from calabio.geometry.sampling import make_points

B = [[1, 0]] * 3 + [[0, 1]] * 3
C = [[1, 1], [2, 2]]


@pytest.fixture(scope="module")
def model():
    cy, sym = bicubic_z3xz3()
    G = LinearGroup(sym.generators, cy.blocks, [3, 3])
    rho_B = [np.block([[G.block(k, 0), np.zeros((3, 3))], [np.zeros((3, 3)), G.block(k, 1)]]) for k in range(G.order)]
    rho_C = [np.eye(2, dtype=complex) for _ in range(G.order)]
    mon = equivariant_monad(cy, G, B, C, rho_B, rho_C, seed=0)
    pts = make_points(cy, "auto", 300, np.random.default_rng(0))
    return cy, sym, G, rho_B, rho_C, mon, pts


@pytest.mark.slow
def test_positive_monad_search_index_spectrum():
    cy, _ = quintic_z5()
    allm = positive_monad_search(cy, families=None, max_charge=4, min_charge=1, max_rC=3)
    assert min(int(m["h1_V"]) for m in allm) == 30  # so Z5 alone cannot give three families
    cy2, _ = bicubic_z3xz3()
    three = positive_monad_search(cy2, families=3, group_order=9, max_charge=3, min_charge=0, max_rC=2)
    assert any(sorted(m["B"]) == sorted(B) and sorted(m["C"]) == sorted(C) and m["c2_dot_J"] == [18.0, 18.0] for m in three)


def test_heisenberg_lift_and_free_action(model):
    cy, sym, G, *_ = model
    assert sym.order == 9 and G.order == 27
    assert cy.euler_characteristic() == -162
    for g in sym.elements[1:]:  # no fixed point of a non-trivial element lies on X
        vecs = [np.linalg.eig(g[b, b])[1].T for b in sym.blocks]
        for u in vecs[0]:
            for v in vecs[1]:
                P, dP = cy.eval(np.concatenate([u, v])[None])
                assert abs(P[0, 0]) > 1e-3 * np.linalg.norm(dP[0, 0])


def test_map_is_equivariant_and_bundle(model):
    cy, _, G, rho_B, rho_C, mon, pts = model
    Z = pts["Z"][:30]
    for k in range(G.order):
        lhs = mon.eval_map(Z @ G.elements[k].T)
        rhs = np.einsum("jk,nki,il->njl", rho_C[k], mon.eval_map(Z), np.linalg.inv(rho_B[k]))
        assert np.max(np.abs(lhs - rhs)) < 1e-10 * np.max(np.abs(rhs))
    assert monad_surjectivity(mon, pts["Z"])["min_ratio"] > 0.05


def test_invariant_cohomology_three_families(model):
    _, _, G, rho_B, rho_C, mon, pts = model
    coh = invariant_monad_cohomology(mon, G, rho_B, rho_C, pts["Z"])
    assert list(coh["h1_by_character"].values()) == [3] * 9  # free action: regular representation x 3
    assert coh["h1_invariant"] == 3 and coh["h1_total"] == 27 == -int(mon.c3() / 2)


@pytest.mark.slow
def test_invariant_representatives_are_gamma_invariant(model):
    cy, sym, G, rho_B, rho_C, mon, pts = model
    coh = invariant_monad_cohomology(mon, G, rho_B, rho_C, pts["Z"])
    t = np.ones(2)

    def density(Z, J):
        r = monad_representatives(mon, Z, J, coker_data=coh["coker_data_invariant"], device="cpu")
        with torch.no_grad():
            H = mon.reference_metric_torch(torch.from_numpy(Z), piv=torch.from_numpy(r["piv"]),
                                           free=torch.from_numpy(r["free"]), flat_det=True).numpy()
        gi = np.linalg.inv(pullback(cy.fs_G(Z, t), J))
        return np.einsum("nba,nari,nsr,nbsi->n", gi, r["nu0"].conj(), H, r["nu0"]).real

    Z, J = pts["Z"][:60], pts["J"][:60]
    d0 = density(Z, J)
    for k in range(1, sym.order):
        Zg, Jg, _ = cy.residue_data(sym.act(Z, k))
        assert np.max(np.abs(density(Zg, Jg) - d0) / np.abs(d0)) < 1e-9
