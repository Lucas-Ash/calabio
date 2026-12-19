"""Complex-curve slice visualisation helpers (calabio.plotting.slices)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from calabio.geometry import fermat_quintic  # noqa: E402
from calabio.plotting.slices import (  # noqa: E402
    BivariatePoly,
    bivariate_from_monomials,
    curve_slice_mesh,
    fermat_curve_patches,
    patches_to_triangles,
    plot_mesh_3d,
    render_zbuffer,
    system_slice_mesh,
)


def _dwork_slice(psi: float) -> BivariatePoly:
    fq = fermat_quintic(psi)
    return bivariate_from_monomials(fq.E[0], fq.c[0], [1, 1, 1, 1, 1], 1, 2)


def test_bivariate_reduction_matches_direct_evaluation() -> None:
    fq = fermat_quintic(0.7)
    rng = np.random.default_rng(0)
    Z = rng.normal(size=5) + 1j * rng.normal(size=5)
    p = bivariate_from_monomials(fq.E[0], fq.c[0], Z, 1, 3)
    for _ in range(5):
        a, b = rng.normal(size=2) + 1j * rng.normal(size=2)
        Zs = Z.copy()
        Zs[1], Zs[3] = a, b
        direct = fq.eval(Zs[None], deriv=False)[0, 0]
        assert p(a, b) == pytest.approx(direct, rel=1e-12, abs=1e-12)
    # 3 + a^5 + b^5 - 5 psi a b on the conifold slice
    q = _dwork_slice(0.5)
    assert q.C[0, 0] == pytest.approx(3.0)
    assert q.C[5, 0] == pytest.approx(1.0) and q.C[0, 5] == pytest.approx(1.0)
    assert q.C[1, 1] == pytest.approx(-2.5)


def test_curve_mesh_lies_on_curve_and_is_negatively_curved() -> None:
    p = _dwork_slice(0.9)
    mesh = curve_slice_mesh(p, 1.0, 0.3, 41, b_center=1.0, b_radius=0.5)
    assert mesh.info["deg_b"] == 5
    assert len(mesh.triangles) > 500
    used = np.unique(mesh.triangles)
    res = np.abs(p(mesh.a[used], mesh.b[used]))
    assert float(res.max()) < 1e-9
    assert np.all(mesh.curvature[used] <= 0.0)
    # Implicit derivative b' = -p_a / p_b against a finite difference along the curve
    k = used[len(used) // 2]
    h = 1e-6
    roots = p.b_roots(np.array([mesh.a[k] + h]))[0]
    b_next = roots[np.argmin(np.abs(roots - mesh.b[k]))]
    assert (b_next - mesh.b[k]) / h == pytest.approx(mesh.db[k], rel=1e-4)


def test_conifold_neck_curvature_grows_like_inverse_distance() -> None:
    kmax = []
    for psi in (0.9, 0.99):
        mesh = curve_slice_mesh(_dwork_slice(psi), 1.0, 0.25, 161, b_center=1.0, b_radius=0.35)
        kmax.append(float(np.max(-mesh.curvature[np.unique(mesh.triangles)])))
    assert 5.0 < kmax[1] / kmax[0] < 20.0  # ~10x per decade of (1 - psi)


def test_fermat_patches_and_zbuffer_render() -> None:
    patches = fermat_curve_patches(3, n_xi=8, n_eta=10)
    assert len(patches) == 9
    for z1, z2, _ in patches:
        assert np.max(np.abs(z1**3 + z2**3 - 1.0)) < 1e-12
    T, c = patches_to_triangles(patches)
    img = render_zbuffer(T, c, size=64, ssaa=2)
    assert img.shape == (64, 64, 3)
    assert np.all((img >= 0) & (img <= 1))
    assert np.mean(np.any(img < 0.99, axis=2)) > 0.2  # the surface covers a good part of the frame


def test_plot_mesh_3d_smoke() -> None:
    mesh = curve_slice_mesh(_dwork_slice(0.5), 0.0, 1.0, 25)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    for mode, color in (("hanson", "curvature"), ("cover", "imb"), ("cover", "argb")):
        sm = plot_mesh_3d(ax, mesh, projection=mode, color_by=color)
        assert sm.label
    plt.close(fig)


class _TwistedCubic:
    """Two equations in C^3, b = a^2 and c = a b: the curve (a, a^2, a^3)."""

    def eval(self, Z: np.ndarray, deriv: bool = True):
        a, b, c = Z[:, 0], Z[:, 1], Z[:, 2]
        P = np.stack([b - a**2, c - a * b], 1)
        if not deriv:
            return P
        one, zero = np.ones_like(a), np.zeros_like(a)
        dP = np.stack([np.stack([-2 * a, one, zero], 1), np.stack([-b, -a, one], 1)], 1)
        return P, dP


def test_system_slice_mesh_matches_exact_twisted_cubic_curvature() -> None:
    def solve(a: np.ndarray) -> np.ndarray:  # deliberately perturbed: Newton must polish
        return np.stack([a**2 + 1e-7, a**3 - 1e-7], 1)[:, None, :]

    mesh = system_slice_mesh(_TwistedCubic(), [0, 0, 0], 0, [1, 2], solve, 0.3 + 0.1j, 0.8, 31, display=1)
    used = np.unique(mesh.triangles)
    a = mesh.a[used]
    W = mesh.info["W"][used]
    assert np.max(np.abs(W[:, 0] - a**2)) < 1e-12 and np.max(np.abs(W[:, 1] - a**3)) < 1e-12
    f1 = np.stack([np.ones_like(a), 2 * a, 3 * a**2], 1)
    f2 = np.stack([np.zeros_like(a), 2 * np.ones_like(a), 6 * a], 1)
    n1 = np.sum(np.abs(f1) ** 2, 1)
    exact = -2 * (n1 * np.sum(np.abs(f2) ** 2, 1) - np.abs(np.sum(f1.conj() * f2, 1)) ** 2) / n1**3
    assert np.allclose(mesh.curvature[used], exact, rtol=1e-5)
    assert len(mesh.triangles) > 1000


def test_system_slice_mesh_agrees_with_single_equation_mesh() -> None:
    fq = fermat_quintic(0.9)
    p = _dwork_slice(0.9)
    ref = curve_slice_mesh(p, 1.0, 0.3, 31, b_center=1.0, b_radius=0.5)

    def solve(a: np.ndarray) -> np.ndarray:
        return p.b_roots(a)[..., None]

    mesh = system_slice_mesh(fq, [1, 1, 1, 1, 1], 1, [2], solve, 1.0, 0.3, 31, w_center=[1.0], w_radius=0.5)
    used = np.intersect1d(np.unique(ref.triangles), np.unique(mesh.triangles))
    assert len(used) > 500
    assert np.allclose(mesh.b[used], ref.b[used], atol=1e-10)
    assert np.allclose(mesh.curvature[used], ref.curvature[used], rtol=1e-4)
