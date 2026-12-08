"""QA Phase 1: GPU execution engine, batched 3x3 kernels, CPU/CUDA parity, and structured I/O."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from calabio.bases import ProductBasis, TensorBasis
from calabio.bundles import MODEL, ambient_zero_modes, apply_projection, harmonic_projection
from calabio.core import (
    DeviceContext,
    cholesky3x3,
    det3x3,
    det3x3_hermitian,
    eigvalsh3x3,
    eval_monomials_torch,
    geodesic_distance3x3,
    inv3x3,
    inv_lower3x3,
)
from calabio.geometry import eval_monomials, multidegree_monomials, pullback, tetraquadric
from calabio.io import (
    collect_provenance,
    load_metric_checkpoint,
    load_point_cloud,
    manifold_signature,
    save_metric_checkpoint,
    save_point_cloud,
)
from calabio.metrics import (
    Ansatz,
    MetricDataset,
    MetricModel,
    diagnostics,
    export_metric,
    optimize,
    slope_zero_t,
)
from calabio.operators import (
    Geometry,
    eval_function,
    hym_solve,
    laplacian_matrices,
    spectrum,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _random_hpd3(n: int, device: str, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3))
    A = M @ M.conj().transpose(0, 2, 1) + 0.5 * np.eye(3)[None]
    return torch.from_numpy(A).to(device=device, dtype=torch.complex128)


def test_device_context_precision_tiers_and_no_global_mutation():
    before = torch.get_default_dtype()
    for prec in ("fp64", "mixed", "fp32"):
        ctx = DeviceContext.create(device="cpu", precision=prec)
        # Geometry & reductions are strictly float64/complex128 in all modes
        assert ctx.geometry_real_dtype == torch.float64
        assert ctx.geometry_complex_dtype == torch.complex128
    assert DeviceContext.create("cpu", "fp64").cache_complex_dtype == torch.complex128
    assert DeviceContext.create("cpu", "mixed").cache_complex_dtype == torch.complex64
    assert torch.get_default_dtype() == before


@pytest.mark.parametrize("device", DEVICES)
def test_closed_form_3x3_hermitian_kernels_exact_parity(device):
    A = _random_hpd3(256, device=device, seed=1)
    B = _random_hpd3(256, device=device, seed=2)

    # Determinant (general + Hermitian)
    assert torch.allclose(det3x3(A), torch.linalg.det(A), rtol=1e-12, atol=1e-12)
    assert torch.allclose(det3x3_hermitian(A), torch.linalg.det(A).real, rtol=1e-12, atol=1e-12)

    # Inverse
    A_inv = inv3x3(A)
    assert torch.allclose(A_inv, torch.linalg.inv(A), rtol=1e-12, atol=1e-12)

    # Cholesky and lower-triangular inverse
    L = cholesky3x3(A)
    assert torch.allclose(L, torch.linalg.cholesky(A), rtol=1e-12, atol=1e-12)
    assert torch.allclose(inv_lower3x3(L), torch.linalg.inv(L), rtol=1e-12, atol=1e-12)

    # Eigenvalues (including degenerate scalar-multiple-of-identity case)
    ev = eigvalsh3x3(A)
    ev_ref = torch.linalg.eigvalsh(A)
    assert torch.allclose(ev, ev_ref, rtol=1e-12, atol=1e-12)

    iso = 3.5 * torch.eye(3, device=device, dtype=torch.complex128).expand(8, 3, 3)
    assert torch.allclose(eigvalsh3x3(iso), torch.full((8, 3), 3.5, device=device, dtype=torch.float64))

    # Geodesic distance vs torch.linalg reference
    L_ref = torch.linalg.cholesky(A)
    Li_ref = torch.linalg.inv(L_ref)
    lam_ref = torch.linalg.eigvalsh(Li_ref @ B @ Li_ref.conj().transpose(1, 2))
    d_ref = torch.sqrt((torch.log(lam_ref) ** 2).sum(1))
    assert torch.allclose(geodesic_distance3x3(A, B), d_ref, rtol=1e-11, atol=1e-11)

    # Autograd parity for det3x3_hermitian
    A1 = A[:16].detach().clone().requires_grad_(True)
    A2 = A[:16].detach().clone().requires_grad_(True)
    det3x3_hermitian(A1).sum().backward()
    torch.linalg.det(A2).real.sum().backward()
    assert torch.allclose(A1.grad, A2.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_eval_monomials_torch_parity_including_zero_coords(device):
    E = multidegree_monomials([1, 2], [2, 2])
    rng = np.random.default_rng(19)
    Z = rng.normal(size=(32, 5)) + 1j * rng.normal(size=(32, 5))
    # Force exact zeros in several coordinates to verify zero-safe prefix/suffix products
    Z[0, 0] = 0.0
    Z[1, 2] = 0.0
    Z[2, 4] = 0.0

    S_np, D_np = eval_monomials(Z, E, deriv=True)
    Z_t = torch.from_numpy(Z).to(device=device, dtype=torch.complex128)
    E_t = torch.from_numpy(E).to(device=device, dtype=torch.long)
    S_t, D_t = eval_monomials_torch(Z_t, E_t, deriv=True)

    assert np.allclose(S_t.cpu().numpy(), S_np, rtol=1e-12, atol=1e-12)
    assert np.allclose(D_t.cpu().numpy(), D_np, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_bases_eval_torch_exact_parity(tq_cy, tq_qa_points, device):
    sl = slice(0, 64)
    Z = tq_qa_points["Z"][sl]
    J = tq_qa_points["J"][sl]
    t = slope_zero_t(1.0)
    g = pullback(tq_cy.fs_G(Z, np.array(t)), J)
    ginv = np.linalg.inv(g)

    Z_t = torch.from_numpy(Z).to(device=device, dtype=torch.complex128)
    J_t = torch.from_numpy(J).to(device=device, dtype=torch.complex128)
    ginv_t = torch.from_numpy(ginv).to(device=device, dtype=torch.complex128)

    for basis in (
        ProductBasis.functions(tq_cy, 1),
        TensorBasis.functions(tq_cy, 2),
        TensorBasis.sections(tq_cy, MODEL[0], 1),
    ):
        want_second = all(d == 0 for d in basis.d)
        out_np = basis.eval(Z, J, ginv=ginv if want_second else None, second=want_second)
        out_t = basis.eval_torch(
            Z_t, J_t, ginv=ginv_t if want_second else None, second=want_second
        )
        for key in ("f", "Q", "P") + (("lap",) if want_second else ()):
            assert np.allclose(
                out_t[key].cpu().numpy(), out_np[key], rtol=1e-11, atol=1e-11
            )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_metric_optimization_and_export_cpu_cuda_parity(tq_cy, tq_qa_points):
    train_pts = {k: (v[:1200] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    test_pts = {k: (v[1200:1800] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    ans = Ansatz(tq_cy, [1, 2, 2, 1], [1, 1, 1, 1], train_pts)
    t = slope_zero_t(1.0)

    # Full fp64 parity between CPU, CUDA resident, and CUDA pinned streaming
    ds_cpu_tr = MetricDataset(ans, train_pts, chunk=600, device="cpu", precision="fp64")
    ds_cpu_te = MetricDataset(ans, test_pts, chunk=600, device="cpu", precision="fp64")
    m_cpu = MetricModel(ans, device="cpu")
    optimize(m_cpu, ds_cpu_tr, ds_cpu_te, t, tq_cy, max_iter=10, log_every=10, verbose=False)
    diag_cpu = diagnostics(m_cpu, ds_cpu_te, t, tq_cy)
    g_cpu = export_metric(m_cpu, ans, t, test_pts, device="cpu")

    for resident in (True, False):
        ds_gpu_tr = MetricDataset(
            ans, train_pts, chunk=600, device="cuda", precision="fp64", resident=resident
        )
        ds_gpu_te = MetricDataset(
            ans, test_pts, chunk=600, device="cuda", precision="fp64", resident=resident
        )
        assert ds_gpu_tr.resident is resident
        m_gpu = MetricModel(ans, device="cuda")
        optimize(m_gpu, ds_gpu_tr, ds_gpu_te, t, tq_cy, max_iter=10, log_every=10, verbose=False)
        diag_gpu = diagnostics(m_gpu, ds_gpu_te, t, tq_cy)
        g_gpu = export_metric(m_gpu, ans, t, test_pts, device="cuda")

        assert diag_gpu["sigma"] == pytest.approx(diag_cpu["sigma"], rel=1e-7)
        assert diag_gpu["volume_mc"] == pytest.approx(diag_cpu["volume_mc"], rel=1e-10)
        assert diag_gpu["delta"] == pytest.approx(diag_cpu["delta"], rel=1e-7)
        assert np.allclose(g_gpu, g_cpu, rtol=1e-6, atol=1e-7)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_operators_and_harmonic_projection_cpu_cuda_parity(tq_cy, tq_qa_points):
    pts = {k: (v[:2000] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    t = slope_zero_t(1.0)
    g = pullback(tq_cy.fs_G(pts["Z"], np.array(t)), pts["J"])

    geo_cpu = Geometry(tq_cy, pts, g, t)
    geo_gpu = Geometry(tq_cy, pts, g, t, device="cuda")

    assert np.allclose(geo_gpu.ginv, geo_cpu.ginv, rtol=1e-12, atol=1e-12)
    assert np.allclose(geo_gpu.R, geo_cpu.R, rtol=1e-12, atol=1e-12)
    assert np.allclose(geo_gpu.v, geo_cpu.v, rtol=1e-12, atol=1e-12)
    assert np.allclose(geo_gpu.TF, geo_cpu.TF, rtol=1e-12, atol=1e-12)

    basis = TensorBasis.functions(tq_cy, 2)
    E_c, O_c = laplacian_matrices(geo_cpu, basis, chunk=1000)
    E_g, O_g = laplacian_matrices(geo_gpu, basis, chunk=1000)
    assert np.allclose(E_g, E_c, rtol=1e-11, atol=1e-11)
    assert np.allclose(O_g, O_c, rtol=1e-11, atol=1e-11)

    lam_c, _, _ = spectrum(E_c, O_c)
    lam_g, _, _ = spectrum(E_g, O_g, device="cuda")
    assert np.allclose(lam_g, lam_c, rtol=1e-10, atol=1e-10)

    x_c, c_c = hym_solve(geo_cpu, basis, E_c, O_c, MODEL[0], chunk=1000)
    x_g, c_g = hym_solve(geo_gpu, basis, E_g, O_g, MODEL[0], chunk=1000)
    assert c_g == pytest.approx(c_c, rel=1e-12)
    psi_c, lap_c = eval_function(geo_cpu, basis, x_c, chunk=1000, with_laplacian=True)
    psi_g, lap_g = eval_function(geo_gpu, basis, x_g, chunk=1000, with_laplacian=True)
    assert np.allclose(psi_g, psi_c, rtol=1e-10, atol=1e-10)
    assert np.allclose(lap_g, lap_c, rtol=1e-10, atol=1e-10)

    nu0 = ambient_zero_modes(tq_cy, geo_cpu.Z, geo_cpu.J)[0]
    b_c, xc = harmonic_projection(geo_cpu, MODEL[0], nu0, psi_c, Js=0, chunk=1000)
    b_g, xg = harmonic_projection(geo_gpu, MODEL[0], nu0, psi_g, Js=0, chunk=1000)
    nu_c = apply_projection(geo_cpu, b_c, xc, nu0, chunk=1000)
    nu_g = apply_projection(geo_gpu, b_g, xg, nu0, chunk=1000)
    assert np.allclose(nu_g, nu_c, rtol=1e-10, atol=1e-10)


def test_hdf5_point_cloud_roundtrip_and_signature_guard(tq_cy, tq_qa_points, tmp_path):
    h5_path = tmp_path / "tq_points.h5"
    save_point_cloud(h5_path, tq_cy, tq_qa_points, kind="tetraquadric", seed=42)
    assert h5_path.is_file()

    loaded_pts, meta = load_point_cloud(h5_path, expected_cy=tq_cy)
    assert meta["manifold"]["sha256"] == manifold_signature(tq_cy)["sha256"]
    assert meta["kind"] == "tetraquadric"
    assert meta["provenance"]["seed"] == 42
    assert meta["provenance"]["schema_version"] == "1.0"

    for key in ("Z", "J", "dpb2", "Drho", "w", "omega123"):
        assert np.array_equal(loaded_pts[key], tq_qa_points[key])
    assert loaded_pts["ess"] == pytest.approx(tq_qa_points["ess"], rel=1e-15)
    assert loaded_pts["resid"] == pytest.approx(tq_qa_points["resid"], rel=1e-15)

    # Loading with a different complex structure must raise ValueError
    other_cy = tetraquadric(seed=999)
    with pytest.raises(ValueError, match="Manifold mismatch"):
        load_point_cloud(h5_path, expected_cy=other_cy)


def test_safetensors_metric_checkpoint_self_contained_roundtrip(tq_cy, tq_qa_points, tmp_path):
    pts = {k: (v[:800] if isinstance(v, np.ndarray) else v) for k, v in tq_qa_points.items()}
    ans = Ansatz(tq_cy, [1, 2, 2, 1], [1, 1, 1, 1], pts)
    ds = MetricDataset(ans, pts, device="cpu", precision="fp64")
    model = MetricModel(ans, device="cpu")
    t = slope_zero_t(1.0)
    hist = optimize(model, ds, ds, t, tq_cy, max_iter=10, log_every=10, verbose=False)
    diag = diagnostics(model, ds, t, tq_cy)
    g_orig = export_metric(model, ans, t, pts, device="cpu")

    ckpt_dir = tmp_path / "metric_tau1.0"
    save_metric_checkpoint(
        ckpt_dir, model, tq_cy, t, diagnostics=diag, history=hist, seed=42
    )
    assert (ckpt_dir / "model.safetensors").is_file()
    assert (ckpt_dir / "metadata.json").is_file()

    # Reload completely standalone (without passing cy or training points)
    target_dev = "cuda" if torch.cuda.is_available() else "cpu"
    model2, ans2, cy2, meta = load_metric_checkpoint(ckpt_dir, device=target_dev)
    assert manifold_signature(cy2)["sha256"] == manifold_signature(tq_cy)["sha256"]
    assert meta["t"] == pytest.approx(t, rel=1e-15)
    assert meta["diagnostics"]["sigma"] == pytest.approx(diag["sigma"], rel=1e-15)
    assert collect_provenance()["calabio_version"] == meta["provenance"]["calabio_version"]

    g_reloaded = export_metric(model2, ans2, t, pts, device=target_dev)
    assert np.allclose(g_reloaded, g_orig, rtol=1e-13, atol=1e-13)
