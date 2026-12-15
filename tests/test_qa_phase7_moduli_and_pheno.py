"""QA Phase 7: amortized moduli-space metrics, continuation, stability walls, LCS & phenomenology export."""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest
import torch

from calabio.geometry import (
    fermat_quintic,
    make_points,
    permute_factor_points,
    pullback,
    symmetric_tetraquadric,
    tetraquadric,
)
from calabio.metrics import (
    TETRAQUADRIC_BUNDLES,
    AmortizedMetricDataset,
    adapt_to_moduli,
    amortized_diagnostics,
    continuation_scan,
    dwork_lcs_asymptotics,
    export_amortized_metric,
    kahler_cone_family,
    locate_stability_walls,
    make_conditional_model,
    pseudo_arclength,
    slope_map,
    slope_zero_family,
    slope_zero_t,
    track_slope_zero_locus,
    train_amortized_metric,
    transport_point_cloud,
)
from calabio.metrics import (
    AmortizedHYMDataset,
    InterpolatedAlgebraicReference,
    adapt_hym_to_moduli,
    amortized_hym_diagnostics,
    make_conditional_hym,
    smootherstep_weights,
    train_amortized_hym,
)
from calabio.metrics.moduli import esym
from calabio.pheno import (
    GUTBoundaryConditions,
    ckm_matrix,
    effective_mass_matrix,
    flavor_observables,
    flavor_sweet_spots,
    jarlskog_invariant,
    kk_mass_scale,
    mixing_angles,
    moduli_derivative,
    pdg_matrix,
    read_slha,
    texture_zeros,
    yukawa_hierarchy,
    yukawas_from_slha,
)
from calabio.pipelines.moduli_scan import run_moduli_scan
from calabio.plotting import plot_qa_phase7_amortized_moduli, plot_qa_phase7_pheno_scan

REPO_ROOT = Path(__file__).resolve().parent.parent
from _qa_paths import QA_DATA_DIR, QA_FIG_DIR  # noqa: E402
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TAU_SWAP = (3, 2, 1, 0)  # (P1_0 <-> P1_3)(P1_1 <-> P1_2)
AMORTIZED_EPOCHS = 200  # AdamW epochs (x 7 steps x 4 tasks) for the shared QA-19/20 model on GPU
AMORTIZED_LBFGS = 20  # joint fp64 L-BFGS iterations over all 7 anchors (12k-point sub-sample)


def _assert_valid_png(path: Path) -> None:
    assert path.is_file(), f"Missing QA figure: {path}"
    raw = path.read_bytes()
    assert raw.startswith(PNG_SIGNATURE)
    assert len(raw) > 20_000
    img = mpimg.imread(path)
    assert img.ndim == 3 and img.shape[0] >= 400 and img.shape[1] >= 900
    assert float(np.std(img[..., :3])) > 0.02


# ----------------------------------------------------------------------------
# 7.2 Phenomenology: mixing, hierarchies, KK scale, derivatives, export
# ----------------------------------------------------------------------------


def test_pdg_mixing_angles_are_rephasing_invariant():
    rng = np.random.default_rng(0)
    for _ in range(20):
        th = rng.uniform(0.02, 1.5, size=3)
        delta = rng.uniform(-np.pi, np.pi)
        V = pdg_matrix(th[0], th[1], th[2], delta)
        # Arbitrary quark-field rephasing V -> D_u V D_d must not change angles, delta or J
        Du = np.diag(np.exp(1j * rng.uniform(0, 2 * np.pi, 3)))
        Dd = np.diag(np.exp(1j * rng.uniform(0, 2 * np.pi, 3)))
        ang = mixing_angles(Du @ V @ Dd)
        assert ang["unitarity_defect"] < 1e-14
        assert ang["theta12"] == pytest.approx(th[0], abs=1e-12)
        assert ang["theta23"] == pytest.approx(th[1], abs=1e-12)
        assert ang["theta13"] == pytest.approx(th[2], abs=1e-12)
        assert np.angle(np.exp(1j * (ang["delta"] - delta))) == pytest.approx(0.0, abs=1e-10)
        s, c = np.sin(th), np.cos(th)
        J_exact = c[0] * c[1] * c[2] ** 2 * s[0] * s[1] * s[2] * np.sin(delta)
        assert ang["J"] == pytest.approx(J_exact, abs=1e-14)
        assert jarlskog_invariant(Du @ V @ Dd) == pytest.approx(J_exact, abs=1e-14)


def test_ckm_from_mass_matrices_recovers_hierarchies_and_mixing():
    rng = np.random.default_rng(1)

    def haar(n: int) -> np.ndarray:
        q, r = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
        return q * (np.diag(r) / np.abs(np.diag(r)))

    mu = np.array([1.2e-5, 3.6e-3, 0.94])  # up-type Yukawas at M_GUT (illustrative)
    md = np.array([2.7e-5, 5.4e-4, 1.3e-2])
    V_true = pdg_matrix(0.2273, 0.0418, 0.0036, 1.20)
    UuL = haar(3)
    UdL = UuL @ V_true
    Mu = UuL @ np.diag(mu) @ haar(3).conj().T
    Md = UdL @ np.diag(md) @ haar(3).conj().T

    V = ckm_matrix(Mu, Md)
    assert np.allclose(np.abs(V), np.abs(V_true), atol=1e-12)
    ang = mixing_angles(V)
    assert ang["theta12"] == pytest.approx(0.2273, abs=1e-10)
    assert ang["theta13"] == pytest.approx(0.0036, abs=1e-10)
    assert ang["delta"] == pytest.approx(1.20, abs=1e-8)

    h = yukawa_hierarchy(Mu)
    assert np.allclose(h["singular_values"], mu[::-1], rtol=1e-12)
    assert h["rank"] == 3
    assert h["log10_gaps"][0] == pytest.approx(np.log10(0.94 / 3.6e-3), rel=1e-12)
    assert yukawa_hierarchy(np.diag([1.0, 1e-14, 0.0]))["rank"] == 1

    # Texture zeros with and without MC error bars
    M = np.array([[1.0, 1e-5], [0.3, 0.02]])
    assert texture_zeros(M).tolist() == [[False, True], [False, False]]
    assert texture_zeros(M, abs_err=np.full((2, 2), 0.01)).tolist() == [[False, True], [False, True]]

    # Effective mass matrix from a Yukawa tensor + Higgs VEV direction
    Y = rng.normal(size=(2, 2, 4)) + 1j * rng.normal(size=(2, 2, 4))
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    assert np.allclose(effective_mass_matrix(Y, v), np.einsum("ijk,k->ij", Y, v))
    fo = flavor_observables(Y, v, rng.normal(size=4))
    assert fo["angles"]["unitarity_defect"] < 1e-13
    assert 0.0 <= fo["angles"]["theta12"] <= np.pi / 2


def test_kk_scale_moduli_derivatives_and_sweet_spots():
    # M_KK = sqrt(lambda_hat) V^{-1/6} with propagated errors
    kk = kk_mass_scale(23.08, 64.0, lambda1_err=0.46, volume_err=1.28)
    assert kk["m_hat"] == pytest.approx(np.sqrt(23.08))
    assert kk["M_KK"] == pytest.approx(np.sqrt(23.08) / 2.0)
    rel = np.sqrt((0.5 * 0.46 / 23.08) ** 2 + (1.28 / (6 * 64.0)) ** 2)
    assert kk["M_KK_err"] == pytest.approx(kk["M_KK"] * rel)

    # Richardson-extrapolated moduli Jacobian of an analytic observable
    f = lambda p: np.array([np.sin(p[0]) * p[1] ** 2, np.exp(p[1]) / p[0]])
    p0 = np.array([0.7, 1.3])
    J_exact = np.array(
        [
            [np.cos(0.7) * 1.3**2, 2 * np.sin(0.7) * 1.3],
            [-np.exp(1.3) / 0.7**2, np.exp(1.3) / 0.7],
        ]
    )
    assert np.allclose(moduli_derivative(f, p0, eps=1e-2), J_exact, rtol=1e-7)
    assert np.abs(moduli_derivative(f, p0, eps=1e-2, richardson=False) - J_exact).max() > 1e-6

    x = np.linspace(0.4, 2.5, 15)
    spots = flavor_sweet_spots(x, -(x - 1.234) ** 2 + 3.0)
    assert len(spots) == 1 and spots[0]["p"] == pytest.approx(1.234, abs=1e-12)


def test_gut_boundary_conditions_json_and_slha_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    Yu = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Yd = rng.normal(size=(3, 3)) * 1e-3
    bc = GUTBoundaryConditions(
        scale_gev=2.0e16,
        yukawas={"Yu": Yu, "Yd": Yd},
        yukawa_errors={"Yu": np.abs(Yu) * 0.01},
        gauge={"alpha_gut": 1.0 / 24.3},
        kk_thresholds=[dict(mass_gev=5.1e16, multiplicity=20, label="scalar KK 20-plet")],
        moduli={"tau": 1.0, "t": [1.0, 2.73, 2.73, 1.0]},
        metadata={"manifold": "tetraquadric", "sigma": 0.03},
    )
    g = np.sqrt(4 * np.pi / 24.3)
    assert bc.gauge["g2"] == pytest.approx(g) and bc.gauge["g1"] == pytest.approx(np.sqrt(0.6) * g)

    bc2 = GUTBoundaryConditions.from_json(bc.to_json(tmp_path / "bc.json"))
    assert np.array_equal(bc2.yukawas["Yu"], Yu) and np.array_equal(bc2.yukawas["Yd"], Yd)
    assert np.array_equal(bc2.yukawa_errors["Yu"], np.abs(Yu) * 0.01)
    assert bc2.kk_thresholds[0]["multiplicity"] == 20 and bc2.moduli["t"][1] == 2.73

    blocks = read_slha(bc.to_slha(tmp_path / "bc.slha"))
    assert blocks["YU"]["Q"] == pytest.approx(2.0e16)
    assert np.allclose(yukawas_from_slha(blocks, "Yu"), Yu, rtol=1e-15, atol=1e-15)
    assert np.allclose(yukawas_from_slha(blocks, "Yd"), Yd, rtol=1e-15, atol=1e-18)
    assert blocks["GAUGE"]["entries"][(2,)] == pytest.approx(g, rel=1e-15)
    assert blocks["KKTHRESHOLDS"]["entries"][(1,)] == (pytest.approx(5.1e16), 20)
    assert blocks["CALABIO"]["entries"][(10,)] == pytest.approx(1.0)  # modulus tau
    assert blocks["MODSEL"]["entries"][(1,)] == 0.0
    with pytest.raises(ValueError):
        GUTBoundaryConditions(scale_gev=1.0, yukawas={"Yx": Yu})


# ----------------------------------------------------------------------------
# 7.1 Continuation, slope-zero loci, stability walls, CRN transport, LCS
# ----------------------------------------------------------------------------


def test_pseudo_arclength_passes_folds_on_closed_curve():
    """The unit circle has folds in both graph coordinates; pseudo-arclength must traverse it exactly."""
    start = np.array([1.0, 0.0])
    res = pseudo_arclength(
        lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 1.0]),
        start,
        ds=0.1,
        n_steps=500,
        direction=[0.0, 1.0],
        stop=lambda x: False,
    )
    pts = res["points"]
    assert res["residuals"].max() < 1e-12
    theta = np.unwrap(np.arctan2(pts[:, 1], pts[:, 0]))
    # Monotone traversal straight through all four folds (x = +-1 and y = +-1)
    assert np.all(np.diff(theta) > 0)
    k = int(np.argmax(theta >= 2 * np.pi))
    assert k > 0
    assert res["arclength"][k] == pytest.approx(2 * np.pi, abs=0.5)
    assert pts[:k, 1].max() > 0.95 and pts[:k, 1].min() < -0.95
    assert pts[:k, 0].min() < -0.95


def test_slope_zero_locus_tracking_matches_exact_and_hits_kahler_cone_wall():
    cy = tetraquadric(13)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t1 = np.array(slope_zero_t(1.0))
    mu = slope_map(cy, TETRAQUADRIC_BUNDLES)
    # slope_map == exact esym slope formula up to the positive factor 2 * (P^1)^4 intersection numbers
    t_rand = np.array([0.7, 1.9, 2.2, 1.0])
    ref = np.array([np.dot(b, esym(t_rand)) for b in TETRAQUADRIC_BUNDLES])
    assert np.allclose(mu(t_rand), 4.0 * ref, rtol=1e-13)

    up = track_slope_zero_locus(
        cy, TETRAQUADRIC_BUNDLES, t1, fixed={3: 1.0}, independent=[0, 1],
        direction=[1, 0, 0, 0], ds=0.1, n_steps=200, stop=lambda t: t[0] > 2.6,
    )
    down = track_slope_zero_locus(
        cy, TETRAQUADRIC_BUNDLES, t1, fixed={3: 1.0}, independent=[0, 1],
        direction=[-1, 0, 0, 0], ds=0.1, n_steps=400,
    )
    for res in (up, down):
        assert np.abs(res["slopes"]).max() < 1e-10  # all three slopes vanish (sum rule: mu3 = -mu1 - mu2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in up["t_path"]:
            assert np.allclose(t, slope_zero_t(t[0]), atol=1e-8)
    # Descending in tau, the polystable locus runs into the Kahler-cone wall t_0 -> 0 at finite (t1, t2)
    assert down["stop_reason"] == "boundary"
    t_end = down["t_path"][-1]
    assert t_end[0] < 1e-3 and t_end[1] > 0.3 and t_end[2] > 1.0


def test_stability_wall_location_for_extension_bundle():
    """Wall of 0 -> L1 -> V -> L1^* -> 0 is mu_t(L1) = 0; locate it along a Kahler path to 1e-12."""
    cy = tetraquadric(13)
    L1 = [0, 0, -2, 1]
    tA = np.array([1.0, 1.0, 0.7, 1.5])  # mu(L1) < 0: V can be stable
    tB = np.array([1.0, 1.0, 2.0, 0.5])  # mu(L1) > 0: destabilized by L1
    path = lambda s: (1 - s) * tA + s * tB
    mu = slope_map(cy, [L1])
    walls = locate_stability_walls(lambda t: mu(t)[0], path, np.linspace(0, 1, 9))
    assert len(walls) == 1
    # Independent exact solution of the quadratic L1 . esym(t(s)) = 0
    q = lambda s: float(np.dot(L1, esym(path(s))))
    coeffs = np.polyfit(np.linspace(0, 1, 5), [q(s) for s in np.linspace(0, 1, 5)], 2)
    roots = [r.real for r in np.roots(coeffs) if abs(r.imag) < 1e-12 and 0 <= r.real <= 1]
    assert len(roots) == 1
    assert walls[0]["s"] == pytest.approx(roots[0], abs=1e-12)
    assert walls[0]["slope"] > 0  # crossing from the stable to the unstable chamber


def test_crn_point_transport_and_ess_resampling_toward_lcs():
    fam_sample = lambda p, n, seed: make_points(fermat_quintic(float(p[0])), "auto", n, np.random.default_rng(seed))
    path = np.array([[5.0], [5.05], [20.0], [100.0]])
    recs = transport_point_cloud(fam_sample, path, n_samples=600, seed=3, ess_threshold=0.6, max_boost=3.0)
    # CRN: identical random lines -> the cloud at psi = 5.05 is a small holomorphic deformation of psi = 5
    Z0, Z1 = recs[0]["pts"]["Z"], recs[1]["pts"]["Z"]
    assert Z0.shape == Z1.shape
    disp = np.median(np.min(np.abs(Z0[:, None, :] - Z1[None, :200, :]).max(-1), axis=0))
    assert disp < 0.05
    assert abs(recs[1]["vol_omega"] / recs[0]["vol_omega"] - 1.0) < 0.05
    # Approaching large complex structure, |Omega|^2 concentrates: the ESS fraction falls below the
    # threshold and the cloud is automatically regenerated with a boosted sample count.
    assert not recs[0]["resampled"] and recs[0]["ess"] > 0.9
    assert recs[-1]["resampled"]
    assert recs[-1]["n_samples"] > 600
    assert recs[-1]["effective_points"] > 0.5 * recs[0]["effective_points"]


@pytest.mark.slow
def test_lcs_asymptotics_of_dwork_quintic_with_zeta3_correction():
    """|5 psi|^2 Vol_Omega -> C[(20/3) y^3 + 200 zeta(3)/(4 pi^3)] at large complex structure."""
    res = dwork_lcs_asymptotics([3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0], n_samples=8000, seed=0)
    assert res["chi2_full"] / res["dof"] < 3.0
    assert res["chi2_pure_cubic"] > 20.0 * res["chi2_full"]
    assert np.abs(res["ratio_full"] - 1.0).max() < 6e-3


# ----------------------------------------------------------------------------
# 7.1 Conditional metric structure & exact tau <-> 1/tau pipeline symmetry
# ----------------------------------------------------------------------------


def test_conditional_metric_exact_kahler_class_and_scale_covariance():
    cy = tetraquadric(13)
    pts = make_points(cy, "tetraquadric", 400, np.random.default_rng(0))
    fam = kahler_cone_family(cy, sampler_kind="tetraquadric")
    train_t = [[1.0, 2.0, 2.0, 1.0], [2.0, 3.0, 3.0, 1.0]]
    for cond in ("film", "hyper", "concat", "attention"):
        torch.manual_seed(0)
        m = make_conditional_model(fam, train_t, hidden=16, depth=3, conditioning=cond)
        # Zero-initialized conditioning heads: the untrained model is moduli-independent
        c1 = torch.tensor(fam.coords(np.array(train_t[0])))
        c2 = torch.tensor(fam.coords(np.array(train_t[1])))
        Z = torch.from_numpy(pts["Z"][:50])
        assert torch.allclose(m.phi(Z, c1), m.phi(Z, c2), atol=1e-15)
        with torch.no_grad():
            for prm in m.parameters():
                prm.add_(0.05 * torch.randn_like(prm))
        assert not torch.allclose(m.phi(Z, c1), m.phi(Z, c2), atol=1e-8)
        # Exact scale covariance g(lambda t) = lambda g(t)
        t = np.array([1.0, 2.0, 3.0, 1.5])
        g1 = export_amortized_metric(m, fam, t, pts)
        g3 = export_amortized_metric(m, fam, 3.0 * t, pts)
        assert np.abs(g3 - 3.0 * g1).max() / np.abs(g1).max() < 1e-13
        # Exact Kahler class: <det g / det g_FS> volume matches kappa(t) within MC error
        data = AmortizedMetricDataset(fam, [t], shared_points=pts, device="cpu")
        d = amortized_diagnostics(m, data)[0]
        assert d["volume_mc"] == pytest.approx(d["volume_exact"], rel=0.06)


@pytest.mark.slow
def test_interpolated_algebraic_reference_is_exact_class_and_c2_smooth():
    # C^2 partition of unity: weights >= 0, sum to 1, exact at the knots
    knots = np.array([-1.0, 0.0, 0.5, 2.0])
    for x in np.linspace(-1.5, 2.5, 41):
        wts = smootherstep_weights(float(x), knots)
        assert all(b >= 0 for _, b in wts) and sum(b for _, b in wts) == pytest.approx(1.0, abs=1e-15)
    for i, k in enumerate(knots):
        assert dict(smootherstep_weights(float(k), knots)).get(i, 0.0) == pytest.approx(1.0)
    # Smooth: second finite difference of beta_1(x) is O(h^2) across a knot
    h = 1e-3
    b1 = lambda x: dict(smootherstep_weights(x, knots)).get(1, 0.0)
    assert abs(b1(h) - 2 * b1(0.0) + b1(-h)) < 1e-4

    cy = symmetric_tetraquadric(3)
    fam = slope_zero_family(cy)
    tr = make_points(cy, "tetraquadric", 1500, np.random.default_rng(0))
    te = make_points(cy, "tetraquadric", 1000, np.random.default_rng(1))
    anchors = np.array([[0.6], [1.0], [1.6]])
    ref = InterpolatedAlgebraicReference.fit(fam, anchors, tr, k=2, test_pts=te, max_iter=20, max_iter_cont=20)
    torch.manual_seed(0)
    m = make_conditional_model(fam, anchors, hidden=16, depth=3)
    m.reference = ref
    data = AmortizedMetricDataset(fam, anchors, shared_points=te, device="cpu")
    diags = amortized_diagnostics(m, data, [[0.6], [0.8], [1.0], [1.3], [1.6]])
    for d in diags:
        # Untrained network (1e-3 read-out init): the model is the base metric; exact Kahler class
        assert d["sigma"] == pytest.approx(d["sigma_base"], rel=2e-2)
        assert d["sigma_base"] < 0.5 * d["sigma_FS"]
        assert d["volume_mc"] == pytest.approx(d["volume_exact"], rel=0.05)
    # Cached anchor evaluation == direct evaluation; deepcopy shares the (immutable) reference
    tk = data.tasks[1]
    cl = tk.cloud
    assert float((ref.g_cached(cl, tk.p, tk.t, slice(0, 64)) - ref.g(cl.Z[:64], cl.J[:64], tk.p, tk.t)).abs().max()) < 1e-12
    import copy

    assert copy.deepcopy(m).reference is ref
    # save/load round trip (family re-attached; the cache is not persisted)
    import tempfile, os

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ref.pkl")
        ref.save(path)
        assert ref.family is fam and ref._cache
        ref2 = InterpolatedAlgebraicReference.load(path, fam)
    assert ref2.family is fam and not ref2._cache
    g1 = ref.g(cl.Z[:64], cl.J[:64], [0.8])
    g2 = ref2.g(cl.Z[:64], cl.J[:64], [0.8])
    assert float((g1 - g2).abs().max()) == 0.0


@pytest.mark.gpu
def test_amortized_line_bundle_hym_zero_shot_with_exact_gauge():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cy = symmetric_tetraquadric(3)
    fam = slope_zero_family(cy)
    anchors = np.exp(np.linspace(np.log(0.6), np.log(1.6), 3))[:, None]
    unseen = np.sqrt(anchors[:-1] * anchors[1:])
    n_tr = 30000 if dev == "cuda" else 600  # strong-form HYM is data-limited: 60k points on GPU
    tr = AmortizedMetricDataset(fam, anchors, shared_points=make_points(cy, "tetraquadric", n_tr, np.random.default_rng(0)), device=dev)
    te = AmortizedMetricDataset(fam, anchors, shared_points=make_points(cy, "tetraquadric", 800, np.random.default_rng(1)), device=dev)
    H, Ht = AmortizedHYMDataset(tr, TETRAQUADRIC_BUNDLES), AmortizedHYMDataset(te, TETRAQUADRIC_BUNDLES)
    torch.manual_seed(0)
    m = make_conditional_hym(fam, TETRAQUADRIC_BUNDLES, anchors, hidden=32, depth=3, conditioning="film", device=dev)
    assert m.traceless  # c_1(V) = 0 for the tetraquadric SU(3) line-bundle sum

    # 13-point tangent stencil == exact autograd Wirtinger Hessian trace
    with torch.no_grad():
        for q in m.parameters():
            q.add_(0.05 * torch.randn_like(q))
    from calabio.metrics.amortized_hym import _hym_residual

    a = _hym_residual(m, H.tasks[0], slice(0, 64), False, "stencil")
    b = _hym_residual(m, H.tasks[0], slice(0, 64), False, "autograd")
    assert float((a - b).detach().abs().max() / b.detach().abs().max()) < 1e-5

    torch.manual_seed(0)
    hid = 64 if dev == "cuda" else 32
    m = make_conditional_hym(fam, TETRAQUADRIC_BUNDLES, anchors, hidden=hid, depth=3, conditioning="film", device=dev)
    hist = train_amortized_hym(m, H, Ht, adam_steps=600 if dev == "cuda" else 250, batch_size=2048 if dev == "cuda" else 400,
                               log_every=10_000, verbose=False)
    gain = 0.6 if dev == "cuda" else 0.85
    assert hist[-1]["residual_mean"] < gain * hist[0]["residual_mean"]
    for d in amortized_hym_diagnostics(m, Ht, unseen):
        # Zero-shot at unseen tau beats the reference connection for every bundle, with sum psi = 0 exactly
        assert all(r < (gain + 0.05) * r0 for r, r0 in zip(d["residual"], d["residual_ref"]))
        assert d["gauge_sum_psi"] < 1e-12
        # On the slope-zero locus all three slopes vanish: c_a(t) ~ 0 relative to the curvature scale
        assert max(abs(c) for c in d["slope_c"]) < 0.05
    _, rep = adapt_hym_to_moduli(m, H, unseen[0], steps=5, n_points=4000, test=Ht)
    assert rep["residual_adapted"] <= rep["residual_zero_shot"]


def test_tau_inversion_symmetry_is_exact_in_physics_pipeline():
    """On the (03)(12)-symmetric tetraquadric, observables at tau on a cloud equal those at 1/tau on the
    factor-swapped cloud *exactly* (FS metric): t(1/tau) = swap(t(tau)) / tau along the slope-zero curve."""
    cy = symmetric_tetraquadric(3)
    fam = slope_zero_family(cy)
    t2, th = fam.kahler(np.array([2.0])), fam.kahler(np.array([0.5]))
    assert np.allclose(th, t2[list(TAU_SWAP)] / 2.0, atol=1e-12)

    pts = make_points(cy, "tetraquadric", 900, np.random.default_rng(0), holomorphic=True)
    pts_sw = permute_factor_points(cy, pts, TAU_SWAP)
    assert np.abs(cy.eval(pts_sw["Z"], deriv=False)).max() < 1e-12
    fs = lambda p, pp: pullback(cy.fs_G(pp["Z"], fam.kahler(p)), pp["J"])
    dev = "cuda" if torch.cuda.is_available() else None
    a = run_moduli_scan(fam, [[2.0]], fs, lambda p: pts, n_blocks=3, Js=1, device=dev)
    b = run_moduli_scan(fam, [[0.5]], fs, lambda p: pts_sw, n_blocks=3, Js=1, l3_rep="alt", device=dev)
    assert np.allclose(a["lambda_levels"], b["lambda_levels"], rtol=1e-9, atol=1e-9)
    assert a["m_hat_err"][0] == pytest.approx(b["m_hat_err"][0], rel=1e-7)
    assert np.allclose(a["Y_sv"], b["Y_sv"], rtol=1e-8)


# ----------------------------------------------------------------------------
# End-to-end QA-19 / QA-20: amortized tetraquadric metric along the slope-zero curve
# ----------------------------------------------------------------------------

ANCHORS = np.exp(np.linspace(np.log(0.4), np.log(2.5), 7))[:, None]  # log-symmetric: tau_k * tau_{6-k} = 1
UNSEEN = np.sqrt(ANCHORS[:-1] * ANCHORS[1:])  # geometric midpoints, never trained on


def _symmetrize_cloud(cy, pts):
    """Union of a cloud and its (P1_0<->P1_3)(P1_1<->P1_2) image: exactly swap-invariant MC sample."""
    sw = permute_factor_points(cy, pts, TAU_SWAP)
    n = len(pts["w"])
    return {
        k: (np.concatenate([pts[k], sw[k]]) if isinstance(pts[k], np.ndarray) and len(pts[k]) == n else pts[k])
        for k in pts
    }


@pytest.fixture(scope="module")
def amortized_tq():
    """Train one FiLM-conditioned PhiNetwork on 7 slope-zero anchors of the symmetric tetraquadric."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    on_gpu = dev == "cuda"
    cy = symmetric_tetraquadric(3)
    fam = slope_zero_family(cy)
    tr_pts = make_points(cy, "tetraquadric", 15000 if on_gpu else 1500, np.random.default_rng(0))
    te_pts = make_points(cy, "tetraquadric", 3000 if on_gpu else 600, np.random.default_rng(1))
    lb_pts = {k: (v[:12000] if isinstance(v, np.ndarray) else v) for k, v in tr_pts.items()}
    train = AmortizedMetricDataset(fam, ANCHORS, shared_points=tr_pts, device=dev)
    lbfgs = AmortizedMetricDataset(fam, ANCHORS, shared_points=lb_pts, device=dev)
    test = AmortizedMetricDataset(fam, ANCHORS, shared_points=te_pts, device=dev)
    torch.manual_seed(0)
    model = make_conditional_model(
        fam, ANCHORS, hidden=128 if on_gpu else 48, depth=4 if on_gpu else 3, conditioning="film", device=dev
    )
    hist = train_amortized_metric(
        model,
        train,
        test,
        adam_epochs=AMORTIZED_EPOCHS if on_gpu else 12,
        batch_size=4096 if on_gpu else 1024,
        tasks_per_step=4,
        lr=3e-3,
        lbfgs_steps=AMORTIZED_LBFGS if on_gpu else 10,
        lbfgs_log_every=20 if on_gpu else 5,
        lbfgs_chunk=12000,
        lbfgs_data=lbfgs,
        verbose=False,
    )
    return dict(cy=cy, fam=fam, model=model, train=train, test=test, hist=hist, dev=dev, te_pts=te_pts)


@pytest.mark.gpu
def test_qa_visual_19_phase7_amortized_slope_zero_metric(amortized_tq):
    """Amortized g(z; tau): zero-shot at unseen tau, 10-step L-BFGS adaptation, continuation, locus (QA-19)."""
    A = amortized_tq
    model, train, test, fam, cy = A["model"], A["train"], A["test"], A["fam"], A["cy"]

    anchor_diag = amortized_diagnostics(model, test)
    unseen_diag = amortized_diagnostics(model, test, UNSEEN)
    s_anchor = np.array([d["sigma"] for d in anchor_diag])
    s_zero = np.array([d["sigma"] for d in unseen_diag])
    s_fs = np.array([d["sigma_FS"] for d in unseen_diag])

    # 1. Genuine amortization: every unseen intermediate tau is predicted zero-shot far below FS and
    #    as accurately as the neighbouring training anchors (no retraining).
    assert np.all(s_zero < 0.5 * s_fs)
    neighbour_max = np.maximum(s_anchor[:-1], s_anchor[1:])
    assert np.all(s_zero < 1.25 * neighbour_max)
    for d in unseen_diag:  # exact Kahler class at unseen moduli -> exact MC volume
        assert d["volume_mc"] == pytest.approx(d["volume_exact"], rel=0.03)
        assert d["min_eig_ratio"] > 0.0

    # 2. Few-step test-time adaptation (exactly 10 L-BFGS iterations) at unseen tau never hurts and helps on average
    adapted = [adapt_to_moduli(model, train, p, steps=10, test=test)[1] for p in UNSEEN]
    s_adapt = np.array([r["sigma_adapted"] for r in adapted])
    assert np.all(s_adapt <= s_zero + 1e-12)
    assert s_adapt.mean() < 0.995 * s_zero.mean()
    assert all(r["lbfgs_iterations"] == 10 for r in adapted)

    # 3. Emergent tau <-> 1/tau symmetry of the *learned* family on a swap-symmetrized held-out cloud
    sym_pts = _symmetrize_cloud(cy, A["te_pts"])
    sym = AmortizedMetricDataset(fam, [], shared_points=sym_pts, device=A["dev"])
    s_sym = np.array([d["sigma"] for d in amortized_diagnostics(model, sym, ANCHORS)])
    assert np.all(np.abs(s_sym - s_sym[::-1]) < 0.15 * np.maximum(s_sym, s_sym[::-1]))

    # 4. Predictor-corrector continuation along a dense path through anchors and unseen points
    path = np.exp(np.linspace(np.log(0.45), np.log(2.2), 9))[:, None]
    tol = float(np.median(s_anchor))
    cont = continuation_scan(model, train, path, sigma_tol=tol, corrector_steps=10, test=test)
    s_pred = np.array([r["sigma_pred"] for r in cont])
    s_corr = np.array([r["sigma_corrected"] for r in cont])
    s_fs_path = np.array([d["sigma_FS"] for d in amortized_diagnostics(model, test, path)])
    assert np.all(s_corr <= s_pred + 1e-12)
    assert np.all(s_corr < 0.5 * s_fs_path)
    assert any(r["corrected"] for r in cont)

    # 5. Slope-zero locus to the Kahler-cone wall for panel (d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t1 = np.array(slope_zero_t(1.0))
    up = track_slope_zero_locus(cy, TETRAQUADRIC_BUNDLES, t1, fixed={3: 1.0}, independent=[0, 1],
                                direction=[1, 0, 0, 0], ds=0.05, stop=lambda t: t[0] > 3.0)
    down = track_slope_zero_locus(cy, TETRAQUADRIC_BUNDLES, t1, fixed={3: 1.0}, independent=[0, 1],
                                  direction=[-1, 0, 0, 0], ds=0.05, n_steps=600)
    assert down["stop_reason"] == "boundary"
    t_path = np.concatenate([down["t_path"][::-1], up["t_path"][1:]])
    assert np.all(np.diff(t_path[:, 0]) > 0)  # tau is a good graph coordinate on this branch
    for p in ANCHORS:  # anchors lie on the tracked locus (linear interpolation of the arclength samples)
        t_exact = fam.kahler(p)
        t_int = [np.interp(p[0], t_path[:, 0], t_path[:, a]) for a in (1, 2)]
        assert np.allclose(t_int, t_exact[1:3], rtol=2e-2)

    tau_fs = np.exp(np.linspace(np.log(0.4), np.log(2.5), 25))[:, None]
    fs_curve = amortized_diagnostics(model, test, tau_fs)
    out = plot_qa_phase7_amortized_moduli(
        A["hist"],
        dict(
            tau_fs=tau_fs[:, 0],
            sigma_fs=[d["sigma_FS"] for d in fs_curve],
            tau_anchor=ANCHORS[:, 0],
            sigma_anchor=s_anchor,
            tau_unseen=UNSEEN[:, 0],
            sigma_zero_shot=s_zero,
            sigma_adapted=s_adapt,
        ),
        cont,
        dict(t_path=t_path, wall_t=down["t_path"][-1], t_marks=np.stack([fam.kahler(p) for p in ANCHORS])),
        QA_FIG_DIR / "qa_19_phase7_amortized_moduli_metrics.png",
    )
    _assert_valid_png(out)
    print(
        "\n[QA-19] sigma anchors", np.round(s_anchor, 4).tolist(),
        "\n[QA-19] sigma zero-shot unseen", np.round(s_zero, 4).tolist(),
        "\n[QA-19] sigma adapted (10 L-BFGS)", np.round(s_adapt, 4).tolist(),
        "\n[QA-19] sigma FS unseen", np.round(s_fs, 4).tolist(),
    )


@pytest.mark.gpu
def test_qa_visual_20_phase7_moduli_scan_pheno_and_export(amortized_tq):
    """Smooth M_KK(tau) & sigma_i(Y(tau)) bands, tau <-> 1/tau symmetry, LCS, flavor & GUT export (QA-20)."""
    A = amortized_tq
    model, fam, cy, dev = A["model"], A["fam"], A["cy"], A["dev"]
    on_gpu = dev == "cuda"
    scan_dev = "cuda" if on_gpu else None

    # Swap-symmetrized held-out cloud with holomorphic Omega for Yukawas: any tau <-> 1/tau asymmetry
    # in the scan below is then due to the learned metric alone (MC fluctuations cancel exactly).
    base = make_points(cy, "tetraquadric", 2500 if on_gpu else 400, np.random.default_rng(5), holomorphic=True)
    cloud = _symmetrize_cloud(cy, base)
    taus = np.exp(np.linspace(np.log(0.4), np.log(2.5), 9))[:, None]  # log-symmetric grid
    g_model = lambda p, pts: export_amortized_metric(model, fam, p, pts)
    g_fs = lambda p, pts: pullback(cy.fs_G(pts["Z"], fam.kahler(p)), pts["J"])

    scan = run_moduli_scan(fam, taus, g_model, lambda p: cloud, n_blocks=6, Js=1, l3_rep="symmetric", device=scan_dev)
    scan_fs = run_moduli_scan(fam, taus, g_fs, lambda p: cloud, n_blocks=6, yukawas=False, device=scan_dev)

    m, me = scan["m_hat"], scan["m_hat_err"]
    Y, Ye = scan["Y_sv"], scan["Y_sv_err"]
    # FS reference: exactly symmetric on the symmetrized cloud (pipeline/convention check)
    assert np.allclose(scan_fs["m_hat"], scan_fs["m_hat"][::-1], rtol=1e-9)
    # Learned family: tau <-> 1/tau symmetric within MC error bars at every grid point
    assert np.all(np.abs(m - m[::-1]) < 3.0 * np.hypot(me, me[::-1]) + 1e-12)
    assert np.all(np.abs(Y - Y[::-1]) < 3.0 * np.hypot(Ye, Ye[::-1]) + 1e-12)
    # Smooth curves: discrete curvature well inside the error band
    assert np.all(np.abs(np.diff(m, 2)) < 3.0 * me[1:-1])
    assert np.all(np.abs(np.diff(Y, 2, axis=0)) < 3.0 * Ye[1:-1] + 0.02 * Y[1:-1])
    # Ricci-flat KK masses sit strictly inside a physical window and differ from FS
    assert np.all(m > 3.0) and np.all(m < 7.0)
    assert np.all(np.isfinite(Y)) and np.all(Y > 0)

    # Large-volume / overall-scale limit: exact for the scale-covariant Kahler-cone family
    fam_k = kahler_cone_family(cy, sampler_kind="tetraquadric")
    t1 = np.asarray(fam.kahler(np.array([1.0])))
    sc_k = run_moduli_scan(
        fam_k, [t1, 4.0 * t1, 64.0 * t1],
        lambda p, pts: pullback(cy.fs_G(pts["Z"], p), pts["J"]),
        lambda p: base, n_blocks=3, yukawas=False, device=scan_dev,
    )
    assert np.allclose(sc_k["m_hat"], sc_k["m_hat"][0], rtol=1e-9)
    assert np.allclose(sc_k["M_KK"] / sc_k["M_KK"][0], [1.0, 0.5, 0.125], rtol=1e-9)

    # Flavor observables with two fixed Higgs directions in H^1(X, L3) (illustrative)
    v_u = np.array([1.0, 0.0, 0.3, 0.0])
    v_d = np.array([0.0, 1.0, 0.0, 0.3])
    flav = [flavor_observables(r["yukawa"]["Y"], v_u, v_d) for r in scan["records"]]
    theta = np.array([f["angles"]["theta12"] for f in flav])
    r_up = np.array([f["masses_up"][0] / f["masses_up"][1] for f in flav])
    r_dn = np.array([f["masses_down"][0] / f["masses_down"][1] for f in flav])
    assert all(f["angles"]["unitarity_defect"] < 1e-12 for f in flav)
    assert np.all((r_up > 0) & (r_up <= 1) & (r_dn > 0) & (r_dn <= 1))

    # Moduli sensitivity d log sigma_1 / d log tau at tau = 1 (symmetric point => vanishes within errors)
    i1 = len(taus) // 2
    dlog = np.gradient(np.log(Y[:, 0]), np.log(taus[:, 0]))[i1]
    dlog_err = np.hypot(Ye[i1 + 1, 0] / Y[i1 + 1, 0], Ye[i1 - 1, 0] / Y[i1 - 1, 0]) / (
        np.log(taus[i1 + 1, 0]) - np.log(taus[i1 - 1, 0])
    )
    assert abs(dlog) < 3.0 * dlog_err + 1e-12

    # LCS asymptotics panel (complex-structure side)
    lcs = dwork_lcs_asymptotics([3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0], n_samples=8000 if on_gpu else 2000, seed=0)
    assert lcs["chi2_full"] < lcs["chi2_pure_cubic"]

    # UV boundary-condition export at the symmetric point tau = 1 (M_c = Vol^{-1/6} identified with M_GUT)
    M_GUT = 2.0e16
    rec = scan["records"][i1]
    lam = rec["kk"]["eigenvalues"]
    bc = GUTBoundaryConditions(
        scale_gev=M_GUT,
        yukawas={"Yu": flav[i1]["M_up"], "Yd": flav[i1]["M_down"]},
        gauge={"alpha_gut": 1.0 / 25.0},
        kk_thresholds=[dict(mass_gev=float(np.sqrt(lam[k]) * M_GUT), multiplicity=1, label=f"scalar KK level {k}")
                       for k in range(1, 5)],
        moduli={"tau": float(taus[i1, 0])},
        metadata=dict(manifold=cy.name, bundle="O(0,0,-2,1)+O(1,-2,0,0)+O(-1,2,2,-1)",
                      metric="amortized ConditionalPhiNetworkMetric (zero-shot)",
                      convention="M_c = Vol^{-1/6} := M_GUT; toy Higgs directions v_u, v_d"),
    )
    out_dir = QA_DATA_DIR / "phase7"
    j = bc.to_json(out_dir / "gut_boundary_conditions_tau1.json")
    s = bc.to_slha(out_dir / "gut_boundary_conditions_tau1.slha")
    rt = read_slha(s)
    assert np.allclose(yukawas_from_slha(rt, "Yu"), flav[i1]["M_up"], rtol=1e-14, atol=1e-16)
    assert GUTBoundaryConditions.from_json(j).kk_thresholds[0]["mass_gev"] == pytest.approx(np.sqrt(lam[1]) * M_GUT)

    out = plot_qa_phase7_pheno_scan(
        dict(tau=taus[:, 0], m_hat=m, m_hat_err=me, Y_sv=Y, Y_sv_err=Ye, m_hat_fs=scan_fs["m_hat"]),
        lcs,
        dict(tau=taus[:, 0], theta12=theta, mass_ratio_up=r_up, mass_ratio_down=r_dn,
             sweet_spots=flavor_sweet_spots(taus[:, 0], r_up, kind="both")),
        QA_FIG_DIR / "qa_20_phase7_moduli_scan_and_pheno.png",
    )
    _assert_valid_png(out)
    print("\n[QA-20] m_hat", np.round(m, 4).tolist(), "+-", np.round(me, 4).tolist())
    print("[QA-20] m_hat FS", np.round(scan_fs["m_hat"], 4).tolist())
    print("[QA-20] sigma_1(Y)", np.round(Y[:, 0], 4).tolist(), "+-", np.round(Ye[:, 0], 4).tolist())


@pytest.mark.gpu
def test_amortized_metric_on_2d_kahler_x_complex_structure_slice():
    """2D (tau, psi) slice: slope-zero Kahler modulus x linear complex-structure deformation of the tetraquadric.

    Each complex structure gets its own CRN point cloud; the model trained on a 2x2 anchor grid predicts
    the unseen centre (tau, psi) zero-shot without retraining.
    """
    from calabio.metrics import complex_structure_family, interpolated_cicy, product_family

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    on_gpu = dev == "cuda"
    cyA, cyB = symmetric_tetraquadric(3), symmetric_tetraquadric(11)
    cs = complex_structure_family(lambda s: interpolated_cicy(cyA, cyB, s), t=[1.0, 1.0, 1.0, 1.0],
                                  sampler_kind="tetraquadric", name="TQ deformation")
    fam = product_family(slope_zero_family(cyA), cs)
    assert fam.param_dim == 2 and fam.coord_dim == 2 and fam.varies_complex_structure
    anchors = [[0.6, 0.0], [0.6, 0.5], [1.6, 0.0], [1.6, 0.5]]
    centre = [[1.0, 0.25]]
    train = AmortizedMetricDataset(fam, anchors, n_samples=4000 if on_gpu else 600, seed=0, device=dev)
    test = AmortizedMetricDataset(fam, anchors, n_samples=1500 if on_gpu else 300, seed=1, device=dev)
    assert len(train.clouds) == 2  # one CRN cloud per complex structure, shared across tau
    # the centre point lives on a new complex structure -> a third cloud is sampled on demand
    torch.manual_seed(0)
    model = make_conditional_model(fam, anchors, hidden=64, depth=3, conditioning="film", device=dev)
    train_amortized_metric(model, train, test, adam_epochs=250 if on_gpu else 10, batch_size=2048,
                           tasks_per_step=4, lr=4e-3, lbfgs_steps=0, verbose=False)
    s_anchor = [d["sigma"] for d in amortized_diagnostics(model, test)]
    dc = amortized_diagnostics(model, test, centre)[0]
    assert len(test.clouds) == 3
    print("\n[2D slice] sigma anchors", np.round(s_anchor, 4).tolist(), "centre", round(dc["sigma"], 4), "FS", round(dc["sigma_FS"], 4))
    assert dc["sigma"] < 0.6 * dc["sigma_FS"]
    assert dc["sigma"] < 1.3 * max(s_anchor)
    assert dc["volume_mc"] == pytest.approx(dc["volume_exact"], rel=0.05)
