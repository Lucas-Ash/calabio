"""Phase 8: benchmark harness, regression comparison, dashboards, point-set interop and model zoo."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from calabio.benchmarks import (
    REGISTRY,
    Check,
    compare_results,
    list_benchmarks,
    register,
    results_to_html,
    results_to_markdown,
    run_benchmarks,
    write_dashboard,
)
from calabio.benchmarks.cli import main as bench_main
from calabio.geometry import fermat_quintic, make_points, pullback
from calabio.io.interop import (
    export_pointset,
    from_cymetric_dataset,
    load_pointset,
    sigma_on_pointset,
    to_cymetric_dataset,
)
from calabio.metrics import PhiNetworkMetric, export_neural_metric
from calabio.zoo import (
    list_pretrained,
    load_neural_checkpoint,
    load_pretrained,
    make_manifest_entry,
    package_entry,
    read_manifest,
    save_neural_checkpoint,
    write_manifest,
)

# ---------------------------------------------------------------------------
# Benchmark harness
# ---------------------------------------------------------------------------


def test_check_kinds():
    m = {"x": 1.02, "e": 0.01, "n": 15}
    assert Check("x", 1.0, "abs", 0.05).evaluate(m)["passed"]
    assert not Check("x", 1.0, "abs", 0.01).evaluate(m)["passed"]
    assert Check("x", 1.0, "rel", 0.03).evaluate(m)["passed"]
    assert Check("x", 2.0, "le").evaluate(m)["passed"]
    assert not Check("x", 2.0, "ge").evaluate(m)["passed"]
    assert Check("n", 15, "eq").evaluate(m)["passed"]
    s = Check("x", 1.0, "sigma", 3.0, err_metric="e").evaluate(m)
    assert s["passed"] and s["n_sigma"] == pytest.approx(2.0)
    assert not Check("x", 1.0, "sigma", 1.0, err_metric="e").evaluate(m)["passed"]
    assert not Check("missing", 1.0).evaluate(m)["passed"]
    with pytest.raises(ValueError):
        Check("x", 1.0, "approx")


def test_registry_contains_tier0_and_tier1_suites():
    names = {b.name for b in list_benchmarks(tiers=[0])}
    assert {"cp3_scalar_spectrum", "t6_hodge_spectrum", "fermat_quintic_fs_sigma", "dwork_lcs_zeta3_correction"} <= names
    tier1 = list_benchmarks(tiers=[1])
    assert tier1 and all(b.requires_gpu for b in tier1)
    assert all(b.checks for b in list_benchmarks())  # every benchmark asserts something


def test_fast_exact_benchmarks_pass_on_cpu():
    doc = run_benchmarks(
        names=["weyl_law_cp3", "pdg_mixing_conventions", "kahler_moduli_metric_one_modulus", "cicy_topology_catalog",
               "cp3_curvature_and_euler"],
        device="cpu",
        verbose=False,
    )
    assert doc["schema"] == "calabio.benchmark_results/1.0"
    assert doc["summary"]["pass"] == 5, [(r["name"], r["status"], r.get("checks")) for r in doc["results"]]
    json.dumps(doc)  # fully serializable
    assert doc["provenance"]["calabio_version"]


def _toy_doc(value: float, status: str = "pass", wall: float = 1.0) -> dict:
    return {
        "schema": "calabio.benchmark_results/1.0",
        "device": "cpu",
        "summary": {"pass": int(status == "pass"), "fail": int(status == "fail"), "error": 0, "skipped": 0},
        "provenance": {"calabio_version": "test", "timestamp_utc": "2026-01-01T00:00:00"},
        "results": [
            {
                "name": "toy",
                "tier": 0,
                "status": status,
                "wall_time_s": wall,
                "metrics": {"sigma": value},
                "checks": [Check("sigma", 0.1, "le").evaluate({"sigma": value})],
                "regression": {"sigma": ["lower", 0.1]},
            }
        ],
    }


def test_compare_results_flags_regressions_improvements_and_slowdowns():
    base = _toy_doc(0.050)
    assert compare_results(_toy_doc(0.052), base)["n_regressions"] == 0
    worse = compare_results(_toy_doc(0.060, wall=3.0), base)
    assert worse["n_regressions"] == 1
    kinds = {f["type"] for f in worse["rows"][0]["findings"]}
    assert kinds == {"regression", "slowdown"}
    better = compare_results(_toy_doc(0.040), base)
    assert better["n_regressions"] == 0 and better["rows"][0]["findings"][0]["type"] == "improvement"
    broken = compare_results(_toy_doc(0.2, status="fail"), base)
    assert broken["n_regressions"] == 2  # status change + metric


def test_dashboard_and_cli(tmp_path):
    base, cur = _toy_doc(0.05), _toy_doc(0.07)
    md = results_to_markdown(cur, compare_results(cur, base))
    assert "| `toy` |" in md and "regression" in md
    assert "<table>" in results_to_html(cur)
    paths = write_dashboard([cur], tmp_path / "dash", baseline=base)
    assert paths["html"].is_file() and paths["comparison"].is_file() and paths["history"].is_file()
    (tmp_path / "base.json").write_text(json.dumps(base))
    (tmp_path / "cur.json").write_text(json.dumps(cur))
    assert bench_main(["compare", str(tmp_path / "cur.json"), str(tmp_path / "base.json")]) == 1
    assert bench_main(["compare", str(tmp_path / "base.json"), str(tmp_path / "base.json")]) == 0
    assert bench_main(["list", "--tier", "0"]) == 0


def test_custom_benchmark_registration_and_error_capture():
    @register("phase8_tmp_error", tier=9, description="raises", checks=[Check("x", 0.0)])
    def _boom(ctx):
        raise RuntimeError("boom")

    try:
        doc = run_benchmarks(names=["phase8_tmp_error"], device="cpu", verbose=False)
        rec = doc["results"][0]
        assert rec["status"] == "error" and "boom" in rec["error"]
        with pytest.raises(ValueError):
            register("phase8_tmp_error", tier=9, description="dup")(lambda ctx: {})
    finally:
        REGISTRY.pop("phase8_tmp_error", None)


# ---------------------------------------------------------------------------
# Point-set interop
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def quintic_points():
    fq = fermat_quintic(0.0)
    return fq, make_points(fq, "auto", 400, np.random.default_rng(3))


def _fs_fn(cy):
    return lambda Z, J: pullback(cy.fs_G(Z, [1.0]), J)


def test_portable_pointset_roundtrip(tmp_path, quintic_points):
    fq, pts = quintic_points
    path = export_pointset(tmp_path / "q.npz", fq, pts, metadata={"note": "test"})
    cy2, pts2, header = load_pointset(path)
    assert header["metadata"]["note"] == "test"
    assert np.array_equal(cy2.c[0], fq.c[0])
    assert np.array_equal(pts2["Z"], pts["Z"]) and np.allclose(pts2["dpb2"], pts["dpb2"], rtol=1e-15)
    assert sigma_on_pointset(_fs_fn(fq), pts2) == pytest.approx(sigma_on_pointset(_fs_fn(fq), pts), rel=1e-14)


def test_cymetric_layout_roundtrip_preserves_sigma_and_volume(tmp_path, quintic_points):
    fq, pts = quintic_points
    path = to_cymetric_dataset(tmp_path / "dataset.npz", fq, pts, val_split=0.25, seed=1)
    with np.load(path) as f:
        n_tr, n_val = len(f["X_train"]), len(f["X_val"])
        assert f["X_train"].shape[1] == 2 * fq.nh and f["y_train"].shape[1] == 2
        assert f["val_pullbacks"].shape == (n_val, 3, fq.nh)
    tr = from_cymetric_dataset(path, fq, split="train")
    va = from_cymetric_dataset(path, fq, split="val")
    assert len(tr["w"]) == n_tr and len(va["w"]) == n_val and n_tr + n_val == len(pts["w"])
    assert tr["resid"] < 1e-10
    # Reconstruct the split used by to_cymetric_dataset and compare point by point.
    perm = np.random.default_rng(1).permutation(len(pts["w"]))
    tr_idx = perm[n_val:]
    assert np.allclose(tr["Z"], pts["Z"][tr_idx], atol=1e-12)
    w_ref = pts["w"][tr_idx] / pts["w"][tr_idx].mean()
    assert np.allclose(tr["w"], w_ref, rtol=1e-12)
    # sigma is chart independent: recomputed charts give the same value on the same points.
    ref = {k: pts[k][tr_idx] for k in ("Z", "J", "dpb2", "w")}
    assert sigma_on_pointset(_fs_fn(fq), tr) == pytest.approx(sigma_on_pointset(_fs_fn(fq), ref), rel=1e-9)
    # Calibrated measure: FS Monte Carlo volume equals kappa = 5 by construction
    g = pullback(fq.fs_G(tr["Z"], [1.0]), tr["J"])
    assert float(np.mean(np.real(np.linalg.det(g)) / tr["Drho"])) == pytest.approx(5.0, rel=1e-12)


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------


def _tiny_model(fq):
    torch.manual_seed(0)
    model = PhiNetworkMetric(fq, hidden=8, depth=2, activation="square")
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    return model


def test_zoo_checkpoint_manifest_and_tamper_detection(tmp_path, quintic_points):
    fq, pts = quintic_points
    model = _tiny_model(fq)
    ck = save_neural_checkpoint(tmp_path / "zoo" / "tiny", model, fq, [1.0], diagnostics={"sigma": 0.3}, seed=0)
    m2, cy2, meta = load_neural_checkpoint(ck)
    assert meta["model_kwargs"] == {"hidden": 8, "depth": 2, "activation": "square"}
    sub = {k: v[:64] if isinstance(v, np.ndarray) else v for k, v in pts.items()}
    g1 = export_neural_metric(model, fq, [1.0], sub)
    g2 = export_neural_metric(m2, cy2, [1.0], sub)
    assert np.allclose(g1, g2, rtol=1e-13, atol=1e-15)

    entry = make_manifest_entry(ck, "tiny", "test entry", tags=["test"])
    man = write_manifest(tmp_path / "zoo" / "manifest.json", [entry])
    assert read_manifest(man)["entries"][0]["files"]["model.safetensors"] == entry["files"]["model.safetensors"]
    m3, _, _ = load_pretrained("tiny", manifest=man, local_dir=ck)
    assert np.allclose(export_neural_metric(m3, fq, [1.0], sub), g1, rtol=1e-13, atol=1e-15)

    # Download path via a file:// URL into an empty cache
    arc_sha = package_entry(ck, tmp_path / "dist" / "tiny.tar.gz")
    entry_url = dict(entry, url=(tmp_path / "dist" / "tiny.tar.gz").as_uri(), archive_sha256=arc_sha)
    man2 = write_manifest(tmp_path / "zoo2" / "manifest.json", [entry_url])
    m4, _, _ = load_pretrained("tiny", manifest=man2, cache_dir=tmp_path / "cache")
    assert (tmp_path / "cache" / "tiny" / "model.safetensors").is_file()
    assert np.allclose(export_neural_metric(m4, fq, [1.0], sub), g1, rtol=1e-13, atol=1e-15)

    # Tampering is detected
    md = ck / "metadata.json"
    md.write_text(md.read_text().replace('"sigma": 0.3', '"sigma": 0.001'))
    with pytest.raises(ValueError, match="SHA-256"):
        load_pretrained("tiny", manifest=man, local_dir=ck)
    with pytest.raises(KeyError):
        load_pretrained("nope", manifest=man)


def test_bundled_manifest_is_valid():
    for e in list_pretrained():
        assert {"name", "files", "manifold", "model_class"} <= set(e)
