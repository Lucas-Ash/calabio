"""Exact Dwork periods (SDC near the conifold), exact monad 27^3 couplings and Higgs-induced hierarchies."""
from __future__ import annotations

import numpy as np
import pytest

from calabio.metrics.periods import (
    dwork_conifold_monodromy,
    dwork_kahler_potential,
    dwork_periods,
    dwork_wp_curvature,
    dwork_wp_metric,
    integral_periods,
)
from calabio.pheno import dominant_higgs_direction, higgs_mass_spectrum, optimize_higgs_hierarchy, random_higgs_spectra

ZETA3 = 1.2020569031595942


# ----------------------------------------------------------------------------
# periods
# ----------------------------------------------------------------------------


def test_lcs_limit_and_mirror_map():
    P = dwork_kahler_potential([50.0])
    y = float(np.imag(P["t"][0]))
    assert abs(y - 5.0 / (2 * np.pi) * np.log(250.0)) < 1e-6  # Im t = (5/2pi) log|5 psi| + O(psi^-5)
    classical = (4.0 / 3.0) * 5.0 * y**3 + 50.0 * ZETA3 / np.pi**3
    assert abs(P["e_minus_K"][0] / abs(P["w"][0, 0]) ** 2 / classical - 1.0) < 1e-9


def test_series_and_picard_fuchs_continuation_agree():
    # psi = 1.05 is evaluated by the series, psi = 1.015 by the ODE; compare against each other via a
    # psi just across the switch and via the two detour sides below the conifold
    a = dwork_wp_metric([1.022, 1.018])
    assert abs(a["e_minus_K"][0] - a["e_minus_K"][1]) < 0.02 * a["e_minus_K"][0]
    up = dwork_wp_metric(0.7, side="upper")
    lo = dwork_wp_metric(0.7, side="lower")
    for k in ("e_minus_K", "g_wp", "m_D6"):
        assert abs(up[k][0] - lo[k][0]) < 1e-9 * abs(up[k][0])


def test_conifold_vanishing_period_and_monodromy():
    m = dwork_conifold_monodromy()
    assert m["N_singular_values"][1] < 1e-9 * m["N_singular_values"][0]  # rank one (Picard-Lefschetz)
    assert m["rel_mismatch"] < 1e-8  # the vanishing period is the D6 central charge F_0
    P = dwork_periods([1.0 + 1e-3, 1.0 + 1e-4])
    F0 = np.abs(P["F0"])
    assert abs(F0[0] / F0[1] - 10.0) < 0.05  # linear vanishing
    assert F0[1] < 1e-3


def test_wp_metric_log_divergence_matches_vanishing_period():
    P = dwork_wp_metric([1.0 + 1e-4, 1.0 + 1e-5, 1.0 + 1e-8])
    A_fit = (P["g_wp"][1] - P["g_wp"][0]) / np.log(10.0)
    dF0 = abs(integral_periods(P["dw"][2])["F0"])
    A_pred = dF0**2 / (np.pi * P["e_minus_K"][2])
    assert abs(A_fit / A_pred - 1.0) < 0.02


def test_wp_curvature_signs():
    c = dwork_wp_curvature([1.0 + 1e-4, 1e4])
    assert c["gaussian_curvature"][0] > 1e3  # diverges to +infinity at the conifold
    assert abs(c["gaussian_curvature"][1] + 2.0 / 3.0) < 0.06  # -> -2/3 at LCS


# ----------------------------------------------------------------------------
# exact monad couplings
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bicubic_monad_rep():
    from calabio.bundles import monad_representatives
    from calabio.bundles.definitions import bicubic_su3_monad
    from calabio.geometry.catalog import bicubic
    from calabio.geometry.sampling import make_points

    cy = bicubic()
    mon = bicubic_su3_monad(cy)
    pts = make_points(cy, "auto", 120, np.random.default_rng(1))
    rep = monad_representatives(mon, pts["Z"], pts["J"], device="cpu")
    return mon, rep


def test_residue_yukawa_is_exact_and_symmetric(bicubic_monad_rep):
    from calabio.bundles import monad_residue_yukawa, verify_yukawa_symmetry

    mon, rep = bicubic_monad_rep
    res = monad_residue_yukawa(mon, rep["coker_data"])
    assert res["quotient_dim"] == 1
    assert res["singular_gap"] > 1e6
    lam = res["lambda"]
    assert lam.shape == (24, 24, 24)
    assert verify_yukawa_symmetry(lam)["total_symmetry_rel_err"] < 1e-12
    assert np.linalg.norm(lam) > 1e-3  # non-vanishing coupling


def test_residue_functional_matches_point_residues(bicubic_monad_rep):
    from calabio.bundles import monad_map_zeros, monad_residue_yukawa, residue_functional_from_zeros
    from calabio.bundles.yukawas import _ambient_intersection

    mon, rep = bicubic_monad_rep
    assert _ambient_intersection([2, 2], np.array([[1, 2], [1, 2], [2, 1], [2, 1]])) == 33
    z = monad_map_zeros(mon, seed=0)
    assert z["n_zeros"] == z["expected"] == 33
    ell = monad_residue_yukawa(mon, rep["coker_data"])["socle_functional"]
    lp = residue_functional_from_zeros(mon, z)
    k = np.vdot(ell, lp) / np.vdot(ell, ell)
    assert np.linalg.norm(lp - k * ell) / np.linalg.norm(lp) < 1e-6


def test_residue_yukawa_rejects_unsupported_bundles():
    from calabio.bundles import monad_residue_yukawa
    from calabio.bundles.definitions import quintic_su4_monad

    with pytest.raises(ValueError):
        monad_residue_yukawa(quintic_su4_monad(), {})


# ----------------------------------------------------------------------------
# Higgs-induced hierarchies
# ----------------------------------------------------------------------------


def test_higgs_spectrum_rank_one_and_diagonal():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5) + 1j * rng.normal(size=5)
    Y = np.einsum("i,j,k->ijk", a, a, a)
    v = dominant_higgs_direction(Y)
    m = higgs_mass_spectrum(Y, v)
    assert abs(m[0] - np.linalg.norm(a) ** 3) < 1e-10 * m[0] and m[1] < 1e-10 * m[0]
    y = np.array([1.0, 0.1, 0.01])
    D = np.zeros((3, 3, 3))
    D[np.arange(3), np.arange(3), np.arange(3)] = y
    vv = np.ones(3) / np.sqrt(3)
    assert np.allclose(higgs_mass_spectrum(D, vv), y / np.sqrt(3))
    ms = random_higgs_spectra(D, 50, seed=1)
    assert ms.shape == (50, 3) and np.all(np.diff(ms, axis=1) <= 1e-12)


def test_optimize_higgs_hierarchy_beats_random():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(6, 6, 6)) + 1j * rng.normal(size=(6, 6, 6))
    Y = sum(np.transpose(Y, p) for p in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]) / 6
    best = optimize_higgs_hierarchy(Y, n_restarts=3, steps=120, seed=0)
    ms = random_higgs_spectra(Y, 300, seed=0)
    rand_score = np.minimum(np.log(ms[:, 0] / ms[:, 1]), np.log(ms[:, 1] / ms[:, 2]))
    assert best["score"] > np.quantile(rand_score, 0.9)


# ----------------------------------------------------------------------------
# Gopakumar-Vafa invariants from the B-model (exact rational arithmetic)
# ----------------------------------------------------------------------------


def test_quintic_gv_invariants_match_literature():
    from calabio.metrics import hypergeometric_gv_invariants

    gv = hypergeometric_gv_invariants("quintic", max_degree=5)
    assert gv["gv"] == [2875, 609250, 317206375, 242467530000, 229305888887625]  # Candelas et al. 1991
    assert gv["integral"]


@pytest.mark.parametrize(
    "model, n12",
    [("sextic", (7884, 6028452)), ("octic", (29504, 128834912)), ("decantic", (231200, 12215785600))],
)
def test_one_parameter_hypersurface_gv_invariants(model, n12):
    from calabio.metrics import hypergeometric_gv_invariants

    gv = hypergeometric_gv_invariants(model, max_degree=3)
    assert tuple(gv["gv"][:2]) == n12  # Klemm-Theisen / Font 1992
    assert gv["integral"]


def test_instanton_expansion_reproduces_dwork_prepotential():
    """``F_1 / X^0`` of the integral periods equals the classical prepotential plus the GV instanton sum."""
    from calabio.metrics import hypergeometric_gv_invariants

    def li2(x: complex) -> complex:
        return complex(sum(x**k / k**2 for k in range(1, 400)))

    gv = hypergeometric_gv_invariants("quintic", max_degree=8)["gv"]
    psi = 1.5
    P = dwork_periods([psi])
    I = integral_periods(P["w"])
    X0, X1, F1 = I["X0"][0], I["X1"][0], I["F1"][0]
    t = X1 / X0
    q = np.exp(2j * np.pi * t)
    inst = sum(n * d * li2(q**d) for d, n in enumerate(gv, start=1))
    pred = -2.5 * t**2 - 5.5 * t + 25.0 / 12.0 - inst / (2j * np.pi) ** 2
    assert abs(F1 / X0 - pred) < 1e-8


# ----------------------------------------------------------------------------
# volume form of a monad bundle (globality of the eps-contracted 27^3 integrand)
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["bicubic", "quintic_euler"])
def test_monad_fiber_volume_makes_eps_density_pivot_independent(which):
    import torch

    from calabio.bundles import monad_representatives
    from calabio.bundles.definitions import bicubic_su3_monad, quintic_euler_su3_monad
    from calabio.geometry.catalog import bicubic, fermat_quintic
    from calabio.geometry.sampling import make_points

    if which == "bicubic":
        cy = bicubic()
        mon = bicubic_su3_monad(cy)
    else:
        cy = fermat_quintic(psi=0.3)
        mon = quintic_euler_su3_monad(cy)  # r_C = 2
    pts = make_points(cy, "auto", 40, np.random.default_rng(0))
    r0 = monad_representatives(mon, pts["Z"], pts["J"], device="cpu", max_modes=3)
    p1, f1 = mon.choose_pivots(torch.from_numpy(pts["Z"]), rank_choice=1)
    r1 = monad_representatives(
        mon, pts["Z"], pts["J"], coker_data=r0["coker_data"], piv=p1.numpy(), free=f1.numpy(), device="cpu"
    )
    eps = np.zeros((3, 3, 3))
    for a, b, c, s in ((0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)):
        eps[a, b, c] = s

    def dens(r):
        nu = r["nu0"]
        return np.einsum("xyz,abc,nxa,nyb,nzc->n", eps, eps, nu[..., 0], nu[..., 1], nu[..., 2])

    changed = np.any(r0["piv"] != r1["piv"], axis=1)
    assert changed.sum() > 10
    d0, d1 = dens(r0)[changed], dens(r1)[changed]
    w0, w1 = d0 * r0["fiber_volume"][changed], d1 * r1["fiber_volume"][changed]
    assert np.max(np.abs(w0 - w1) / np.abs(w0)) < 1e-9  # a global form once Omega_V is included
    assert np.max(np.abs(d0 - d1) / np.abs(d0)) > 1e-2  # ... and not without it
