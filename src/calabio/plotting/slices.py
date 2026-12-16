"""3D pictures of complex-curve slices through Calabi-Yau threefolds (for learning and outreach).

A Calabi-Yau threefold has six real dimensions, so any picture is a *slice* plus a
*projection*:

1. **Slice.** Fix every affine coordinate of ``X`` except two, ``(a, b)``. What is left is a
   complex curve ``C = {p(a, b) = 0}`` inside ``X``: a Riemann surface, i.e. a real
   two-dimensional surface sitting in ``C^2 = R^4``.
2. **Projection.** Map ``R^4 -> R^3``. Two projections are offered:

   * ``"cover"``: ``(Re a, Im a, Re b)``. Over each value of ``a`` there are ``deg_b(p)``
     points ``b``; the picture shows the ``deg_b`` *sheets* of the branched cover ``C -> a``
     and how they are glued at branch points.
   * ``"hanson"``: ``(Re a, Re b, cos(alpha) Im a + sin(alpha) Im b)``. This is the projection
     A. J. Hanson used for his pictures of Fermat curves (Notices AMS 41, 1994).

Colour can show ``Im b`` (which sheet you are on), or the Gaussian curvature of ``C`` in
the flat metric of ``C^2``, ``K = -2 |b''|^2 / (1 + |b'|^2)^3``. ``K`` is never positive
(complex curves in flat space are saddle-shaped everywhere), and it blows up like
``1/epsilon`` on the shrinking neck of a curve that is about to degenerate. That is how a
conifold looks in a slice.

The main entry points are:

* :func:`bivariate_from_monomials`, which reduces any polynomial given by an exponent table
  to the slice polynomial ``p(a, b)``;
* :func:`curve_slice_mesh`, which triangulates the curve over a disc of ``a`` values;
* :func:`fermat_curve_patches`, Hanson's exact parametrization of ``z1^n + z2^n = 1``;
* :func:`plot_mesh_3d` / :func:`plot_patches_3d`, which render to a Matplotlib 3D axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

__all__ = [
    "BivariatePoly",
    "CurveMesh",
    "bivariate_from_monomials",
    "curve_slice_mesh",
    "fermat_curve_patches",
    "plot_mesh_3d",
    "patches_to_triangles",
    "plot_patches_3d",
    "project_to_3d",
    "render_zbuffer",
]


# ----------------------------------------------------------------------------
# The slice polynomial p(a, b)
# ----------------------------------------------------------------------------


@dataclass
class BivariatePoly:
    """``p(a, b) = sum_{i, j} C[i, j] a^i b^j`` with complex coefficients."""

    C: np.ndarray

    @property
    def deg_a(self) -> int:
        return self.C.shape[0] - 1

    @property
    def deg_b(self) -> int:
        nz = np.nonzero(np.any(np.abs(self.C) > 0, axis=0))[0]
        return int(nz.max()) if len(nz) else 0

    def derivative(self, ka: int = 0, kb: int = 0) -> "BivariatePoly":
        """``d^{ka + kb} p / da^ka db^kb``."""
        C = self.C.copy()
        for _ in range(ka):
            C = C[1:, :] * np.arange(1, C.shape[0])[:, None] if C.shape[0] > 1 else np.zeros((1, C.shape[1]), complex)
        for _ in range(kb):
            C = C[:, 1:] * np.arange(1, C.shape[1])[None, :] if C.shape[1] > 1 else np.zeros((C.shape[0], 1), complex)
        return BivariatePoly(C)

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=complex)
        b = np.asarray(b, dtype=complex)
        A = a[..., None] ** np.arange(self.C.shape[0])
        B = b[..., None] ** np.arange(self.C.shape[1])
        return np.einsum("...i,ij,...j->...", A, self.C, B)

    def b_coefficients(self, a: np.ndarray) -> np.ndarray:
        """Coefficients ``q_k(a)`` of ``p(a, b) = sum_k q_k(a) b^k``, shape ``(n, deg_b + 1)``."""
        a = np.asarray(a, dtype=complex).reshape(-1)
        A = a[:, None] ** np.arange(self.C.shape[0])
        return A @ self.C[:, : self.deg_b + 1]

    def b_roots(self, a: np.ndarray, newton_steps: int = 4) -> np.ndarray:
        """All roots ``b`` of ``p(a, .)`` for each ``a``, shape ``(n, deg_b)``; ``nan`` where undefined."""
        q = self.b_coefficients(a)
        n, d1 = q.shape
        d = d1 - 1
        if d < 1:
            return np.full((n, 0), np.nan, complex)
        with np.errstate(all="ignore"):
            mon = q[:, :d] / q[:, d : d + 1]
            Cm = np.zeros((n, d, d), complex)
            if d > 1:
                Cm[:, 1:, : d - 1] = np.eye(d - 1)
            Cm[:, :, d - 1] = -mon
        roots = np.full((n, d), np.nan, complex)
        ok = np.all(np.isfinite(Cm.reshape(n, -1)), axis=1)
        if np.any(ok):
            roots[ok] = np.linalg.eigvals(Cm[ok])
        # Newton polish on the exact univariate polynomial in b
        k = np.arange(d1)
        for _ in range(newton_steps):
            B = roots[..., None] ** k
            f = np.einsum("nrk,nk->nr", B, q)
            Bd = np.where(k > 0, roots[..., None] ** np.maximum(k - 1, 0) * k, 0.0)
            fd = np.einsum("nrk,nk->nr", Bd, q)
            with np.errstate(all="ignore"):
                step = f / fd
            roots = np.where(np.isfinite(step), roots - step, roots)
        return roots


def bivariate_from_monomials(
    E: np.ndarray,
    coeffs: np.ndarray,
    Z_fixed: Sequence[complex] | np.ndarray,
    i: int,
    j: int,
) -> BivariatePoly:
    """Restrict ``p(Z) = sum_m coeffs[m] prod_l Z_l^E[m, l]`` to the slice ``Z_i = a``, ``Z_j = b``.

    All other coordinates are held at ``Z_fixed`` (its entries ``i`` and ``j`` are ignored).
    Works for any monomial table: projective hypersurfaces, CICY hypersurfaces in products
    of projective spaces, and toric hypersurfaces in Cox coordinates.
    """
    E = np.asarray(E, dtype=int)
    coeffs = np.asarray(coeffs, dtype=complex)
    Z = np.asarray(Z_fixed, dtype=complex).copy()
    Z[i] = 1.0
    Z[j] = 1.0
    with np.errstate(all="ignore"):
        rest = np.prod(np.where(E > 0, Z[None, :] ** E, 1.0), axis=1)
    C = np.zeros((int(E[:, i].max()) + 1, int(E[:, j].max()) + 1), complex)
    np.add.at(C, (E[:, i], E[:, j]), coeffs * rest)
    return BivariatePoly(C)


# ----------------------------------------------------------------------------
# Triangulating the curve
# ----------------------------------------------------------------------------


@dataclass
class CurveMesh:
    """A triangulated piece of the complex curve ``p(a, b) = 0``.

    ``a``, ``b``, ``db``, ``d2b`` and ``curvature`` are per-vertex arrays; ``triangles`` holds
    integer vertex indices ``(n_tri, 3)``.
    """

    a: np.ndarray
    b: np.ndarray
    db: np.ndarray
    d2b: np.ndarray
    curvature: np.ndarray
    triangles: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)


def _nearest(cands: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Index of the candidate root (per row) closest to ``target``; non-finite entries never win."""
    with np.errstate(invalid="ignore"):
        dist = np.abs(cands - target[:, None])
    dist = np.where(np.isfinite(dist), dist, np.inf)
    return np.argmin(dist, axis=1)


def curve_slice_mesh(
    poly: BivariatePoly,
    a_center: complex = 0.0,
    a_radius: float = 1.5,
    n_grid: int = 121,
    b_center: complex = 0.0,
    b_radius: float | None = None,
    match_factor: float = 4.0,
) -> CurveMesh:
    """Triangulate ``{p(a, b) = 0}`` over the disc ``|a - a_center| <= a_radius``.

    Over a square grid of ``a`` values all ``deg_b`` roots ``b`` are computed. Each grid
    triangle is lifted to the curve once per root at its first vertex, matching the nearest
    root at the other two vertices. A lifted triangle is kept only if its ``b`` values are
    consistent with the local slope ``|db/da|``. Triangles that straddle a branch cut, where
    sheets are exchanged, are dropped, so the mesh shows the sheets with thin seams. Parts
    of the curve with ``|b - b_center| > b_radius`` are clipped.
    """
    x = np.linspace(-a_radius, a_radius, n_grid)
    h = float(x[1] - x[0])
    XX, YY = np.meshgrid(x, x, indexing="ij")
    a_grid = (a_center + XX + 1j * YY).reshape(-1)
    roots = poly.b_roots(a_grid)  # (N, d)
    N, d = roots.shape
    if d == 0:
        raise ValueError("The slice polynomial does not depend on b; choose other coordinates.")

    a_v = np.repeat(a_grid, d)
    b_v = roots.reshape(-1)
    pa, pb = poly.derivative(1, 0), poly.derivative(0, 1)
    paa, pab, pbb = poly.derivative(2, 0), poly.derivative(1, 1), poly.derivative(0, 2)
    with np.errstate(all="ignore"):
        Pb = pb(a_v, b_v)
        db = -pa(a_v, b_v) / Pb
        d2b = -(paa(a_v, b_v) + 2.0 * pab(a_v, b_v) * db + pbb(a_v, b_v) * db**2) / Pb
        K = -2.0 * np.abs(d2b) ** 2 / (1.0 + np.abs(db) ** 2) ** 3

    inside_a = np.abs(a_grid - a_center) <= a_radius + 1e-12
    finite = np.isfinite(b_v) & np.isfinite(db)
    if b_radius is not None:
        finite &= np.abs(b_v - b_center) <= b_radius
    good_v = finite & np.repeat(inside_a, d)

    # Grid triangles (two per cell)
    idx = np.arange(N).reshape(n_grid, n_grid)
    v00, v10, v01, v11 = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()
    grid_tris = np.concatenate([np.stack([v00, v10, v11], 1), np.stack([v00, v11, v01], 1)])

    tris = []
    slope = np.where(np.isfinite(db), np.abs(db), np.inf).reshape(N, d)
    for k in range(d):
        n1, n2, n3 = grid_tris.T
        b1 = roots[n1, k]
        k2 = _nearest(roots[n2], b1)
        k3 = _nearest(roots[n3], b1)
        b2 = roots[n2, k2]
        b3 = roots[n3, k3]
        s_loc = np.maximum.reduce([slope[n1, k], slope[n2, k2], slope[n3, k3]])
        thr = match_factor * h * np.sqrt(2.0) * (s_loc + 1e-3)
        spread = np.maximum.reduce([np.abs(b1 - b2), np.abs(b1 - b3), np.abs(b2 - b3)])
        vid = np.stack([n1 * d + k, n2 * d + k2, n3 * d + k3], 1)
        ok = (spread < thr) & np.all(good_v[vid], axis=1)
        tris.append(vid[ok])
    triangles = np.concatenate(tris) if tris else np.zeros((0, 3), int)
    if len(triangles):
        triangles = np.unique(np.sort(triangles, axis=1), axis=0)
    return CurveMesh(
        a=a_v, b=b_v, db=db, d2b=d2b, curvature=K, triangles=triangles,
        info=dict(deg_b=d, h=h, a_center=a_center, a_radius=a_radius),
    )


# ----------------------------------------------------------------------------
# Hanson's exact Fermat-curve patches
# ----------------------------------------------------------------------------


def fermat_curve_patches(
    n: int, n_xi: int = 24, n_eta: int = 36, eta_max: float = 1.2
) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]:
    """Exact parametrization of the Fermat curve ``z1^n + z2^n = 1`` in ``n^2`` patches.

    With ``w = xi + i eta``, ``xi in [0, pi/2]``, ``eta in [-eta_max, eta_max]``:
    ``z1 = exp(2 pi i k1 / n) cos(w)^(2/n)``, ``z2 = exp(2 pi i k2 / n) sin(w)^(2/n)``, so
    ``z1^n + z2^n = cos^2 w + sin^2 w = 1``. Returns ``(z1, z2, (k1, k2))`` grids per patch.
    This is the slice through the Fermat quintic (``n = 5``) that Hanson made famous; for
    ``n = 3`` it is a torus and for ``n = 4`` a slice through the Fermat quartic K3.
    """
    xi = np.linspace(0.0, np.pi / 2, n_xi)
    eta = np.linspace(-eta_max, eta_max, n_eta)
    XI, ETA = np.meshgrid(xi, eta, indexing="ij")
    w = XI + 1j * ETA
    c = np.cos(w) ** (2.0 / n)
    s = np.sin(w) ** (2.0 / n)
    out = []
    for k1 in range(n):
        for k2 in range(n):
            out.append((np.exp(2j * np.pi * k1 / n) * c, np.exp(2j * np.pi * k2 / n) * s, (k1, k2)))
    return out


# ----------------------------------------------------------------------------
# Projection and rendering
# ----------------------------------------------------------------------------


def project_to_3d(a: np.ndarray, b: np.ndarray, mode: str = "hanson", alpha: float = np.pi / 4) -> np.ndarray:
    """Project points ``(a, b)`` of ``C^2 = R^4`` to ``R^3`` (see the module docstring)."""
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    if mode == "hanson":
        return np.stack([a.real, b.real, np.cos(alpha) * a.imag + np.sin(alpha) * b.imag], axis=-1)
    if mode == "cover":
        return np.stack([a.real, a.imag, b.real], axis=-1)
    raise ValueError(f"Unknown projection {mode!r}; use 'hanson' or 'cover'.")


def _shade(rgba: np.ndarray, tri_xyz: np.ndarray, light: Sequence[float] = (0.4, -0.5, 0.75)) -> np.ndarray:
    """Lambert-style shading from face normals (two-sided), keeping alpha."""
    v1 = tri_xyz[:, 1] - tri_xyz[:, 0]
    v2 = tri_xyz[:, 2] - tri_xyz[:, 0]
    nrm = np.cross(v1, v2)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    L = np.asarray(light, float)
    L = L / np.linalg.norm(L)
    lam = 0.45 + 0.55 * np.abs(nrm @ L)
    out = rgba.copy()
    out[:, :3] *= lam[:, None]
    return out


def _equal_aspect(ax: Any, xyz: np.ndarray) -> None:
    lo, hi = np.nanmin(xyz, axis=0), np.nanmax(xyz, axis=0)
    mid, rad = (lo + hi) / 2, float(np.nanmax(hi - lo)) / 2
    ax.set_xlim(mid[0] - rad, mid[0] + rad)
    ax.set_ylim(mid[1] - rad, mid[1] + rad)
    ax.set_zlim(mid[2] - rad, mid[2] + rad)
    try:
        ax.set_box_aspect((1, 1, 1))
    except AttributeError:  # pragma: no cover - very old Matplotlib
        pass


def plot_mesh_3d(
    ax: Any,
    mesh: CurveMesh,
    projection: str = "hanson",
    color_by: str = "curvature",
    alpha: float = np.pi / 4,
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    axis_labels: bool = True,
) -> Any:
    """Render a :class:`CurveMesh` on a Matplotlib 3D axis; returns a ``ScalarMappable`` for a colorbar.

    ``color_by``: ``"curvature"`` (``log10 |K|``), ``"imb"`` (``Im b``) or ``"argb"`` (``arg b``).
    """
    import matplotlib
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    xyz = project_to_3d(mesh.a, mesh.b, projection, alpha)
    tri_xyz = xyz[mesh.triangles]
    if color_by == "curvature":
        val = np.log10(np.maximum(-mesh.curvature, 1e-12))[mesh.triangles].mean(axis=1)
        cmap = cmap or "magma"
        label = r"$\log_{10}|K|$ (Gaussian curvature)"
    elif color_by == "imb":
        val = mesh.b.imag[mesh.triangles].mean(axis=1)
        cmap = cmap or "coolwarm"
        label = r"$\mathrm{Im}\, b$"
    elif color_by == "argb":
        val = np.angle(mesh.b[mesh.triangles].mean(axis=1))
        cmap = cmap or "twilight"
        label = r"$\arg b$"
    else:
        raise ValueError(f"Unknown color_by {color_by!r}.")
    lo = float(np.nanpercentile(val, 1)) if vmin is None else vmin
    hi = float(np.nanpercentile(val, 99.5)) if vmax is None else vmax
    norm = mcolors.Normalize(lo, hi)
    cmap_obj = matplotlib.colormaps[cmap]
    rgba = _shade(cmap_obj(norm(val)), tri_xyz)
    coll = Poly3DCollection(tri_xyz, facecolors=rgba, edgecolors="none", linewidths=0.0, antialiased=False)
    ax.add_collection3d(coll)
    _equal_aspect(ax, xyz[np.unique(mesh.triangles)] if len(mesh.triangles) else xyz)
    if axis_labels:
        names = {
            "hanson": (r"Re $a$", r"Re $b$", r"$\cos\alpha\,$Im $a$ + $\sin\alpha\,$Im $b$"),
            "cover": (r"Re $a$", r"Im $a$", r"Re $b$"),
        }[projection]
        ax.set_xlabel(names[0])
        ax.set_ylabel(names[1])
        ax.set_zlabel(names[2])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap_obj)
    sm.set_array([])
    sm.label = label  # type: ignore[attr-defined]
    return sm


def plot_patches_3d(
    ax: Any,
    patches: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    alpha: float = np.pi / 4,
    cmap: str = "viridis",
) -> None:
    """Render Hanson Fermat-curve patches, one colour per patch label ``(k1, k2)``."""
    import matplotlib

    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    n = int(round(np.sqrt(len(patches))))
    cmap_obj = matplotlib.colormaps[cmap]
    polys, cols, allxyz = [], [], []
    for z1, z2, (k1, k2) in patches:
        xyz = project_to_3d(z1, z2, "hanson", alpha)
        allxyz.append(xyz.reshape(-1, 3))
        quad = np.stack([xyz[:-1, :-1], xyz[1:, :-1], xyz[1:, 1:], xyz[:-1, 1:]], axis=2).reshape(-1, 4, 3)
        base = np.asarray(cmap_obj((k1 * n + k2 + 0.5) / (n * n)))
        polys.append(quad)
        cols.append(np.repeat(base[None], len(quad), axis=0))
    quads = np.concatenate(polys)
    rgba = _shade(np.concatenate(cols), quads[:, :3])
    ax.add_collection3d(
        Poly3DCollection(quads, facecolors=rgba, edgecolors="none", linewidths=0.0, antialiased=False)
    )
    _equal_aspect(ax, np.concatenate(allxyz))
    ax.set_axis_off()


# ----------------------------------------------------------------------------
# Exact-occlusion rendering (z-buffer) for self-intersecting projections
# ----------------------------------------------------------------------------


def patches_to_triangles(
    patches: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    alpha: float = np.pi / 4,
    cmap: str = "viridis",
) -> tuple[np.ndarray, np.ndarray]:
    """Triangles ``(n, 3, 3)`` and shaded colours ``(n, 4)`` for Hanson Fermat patches."""
    import matplotlib

    n = int(round(np.sqrt(len(patches))))
    cmap_obj = matplotlib.colormaps[cmap]
    tris, cols = [], []
    for z1, z2, (k1, k2) in patches:
        xyz = project_to_3d(z1, z2, "hanson", alpha)
        p00, p10, p01, p11 = xyz[:-1, :-1], xyz[1:, :-1], xyz[:-1, 1:], xyz[1:, 1:]
        t = np.concatenate([np.stack([p00, p10, p11], 2).reshape(-1, 3, 3), np.stack([p00, p11, p01], 2).reshape(-1, 3, 3)])
        tris.append(t)
        cols.append(np.repeat(np.asarray(cmap_obj((k1 * n + k2 + 0.5) / (n * n)))[None], len(t), axis=0))
    T = np.concatenate(tris)
    return T, np.concatenate(cols)


def render_zbuffer(
    tri_xyz: np.ndarray,
    rgba: np.ndarray,
    elev: float = 24.0,
    azim: float = -58.0,
    size: int = 800,
    background: Sequence[float] = (1.0, 1.0, 1.0),
    light: Sequence[float] = (0.35, 0.45, 0.82),
    ssaa: int = 1,
) -> np.ndarray:
    """Render triangles with exact occlusion into an ``(size, size, 3)`` float image.

    Matplotlib's 3D backend sorts whole polygons (painter's algorithm), which cannot draw a
    surface that passes through itself. Hanson's projection of a complex curve does exactly
    that, so for those pictures each triangle is densely sampled and the nearest sample per
    pixel is kept. Lighting is two-sided Lambert in camera space. ``ssaa > 1`` renders at
    ``ssaa`` times the resolution and averages down (anti-aliasing).
    """
    if ssaa > 1:
        big = render_zbuffer(tri_xyz, rgba, elev, azim, size * ssaa, background, light, ssaa=1)
        return big.reshape(size, ssaa, size, ssaa, 3).mean(axis=(1, 3))
    T = np.asarray(tri_xyz, float)
    lo = T.reshape(-1, 3).min(0)
    hi = T.reshape(-1, 3).max(0)
    T = T - (lo + hi) / 2.0
    # Camera: rotate by azimuth about z, then tilt by elevation (Matplotlib-like convention)
    az, el = np.deg2rad(azim), np.deg2rad(elev)
    Rz = np.array([[np.cos(az), np.sin(az), 0], [-np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.sin(el), np.cos(el)], [0, -np.cos(el), np.sin(el)]])
    R = Rx @ Rz @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    C = T @ R.T  # (n, 3, 3): x right, y up, z toward the viewer
    scale = 0.92 * size / (2.0 * np.max(np.abs(C[..., :2])))
    P = C[..., :2] * scale + size / 2.0
    depth = C[..., 2]

    nrm = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    lam = 0.35 + 0.65 * np.abs(nrm @ L)
    col = np.clip(rgba[:, :3] * lam[:, None], 0.0, 1.0)

    # Sample each triangle on a barycentric grid finer than one pixel along every edge
    edges = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 1], P[:, 0] - P[:, 2]], 1)
    longest = np.max(np.linalg.norm(edges, axis=2), axis=1)
    m_sub = np.clip(np.ceil(1.5 * longest) + 1, 2, 400).astype(int)

    pix_all, dep_all, col_idx = [], [], []
    for m in np.unique(m_sub):
        sel = np.nonzero(m_sub == m)[0]
        ii, jj = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        keep = ii + jj <= m
        u = ii[keep] / m
        v = jj[keep] / m
        w = 1.0 - u - v
        bary = np.stack([w, u, v], 1)  # (k, 3)
        pts = np.einsum("kv,nvd->nkd", bary, P[sel])
        dps = np.einsum("kv,nv->nk", bary, depth[sel])
        px = np.clip(np.round(pts[..., 0]).astype(int), 0, size - 1)
        py = np.clip(np.round(size - 1 - pts[..., 1]).astype(int), 0, size - 1)
        pix_all.append((py * size + px).ravel())
        dep_all.append(dps.ravel())
        col_idx.append(np.repeat(sel, bary.shape[0]))
    pix = np.concatenate(pix_all)
    dep = np.concatenate(dep_all)
    cidx = np.concatenate(col_idx)
    order = np.lexsort((-dep, pix))  # nearest (largest z) first within each pixel
    pix_s = pix[order]
    first = np.ones(len(pix_s), bool)
    first[1:] = pix_s[1:] != pix_s[:-1]
    img = np.empty((size * size, 3))
    img[:] = np.asarray(background, float)
    img[pix_s[first]] = col[cidx[order][first]]
    return img.reshape(size, size, 3)
