"""Regenerate the slice pictures in ``manifolds/``.

    python manifolds/make_slices.py            # all figures and GIFs (a few minutes)
    python manifolds/make_slices.py --no-gif   # still images only
    python manifolds/make_slices.py --quick    # coarse meshes, for a smoke test

See ``manifolds/README.md`` for what each picture shows, and
:mod:`calabio.plotting.slices` for the method.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from calabio.geometry import (  # noqa: E402
    bicubic,
    fermat_quintic,
    make_points,
    make_toric_points,
    quintic,
    schoen,
    tetraquadric,
    tian_yau,
    toric_p11169,
    toric_p11222,
)
from calabio.plotting.slices import (  # noqa: E402
    bivariate_from_monomials,
    curve_slice_mesh,
    fermat_curve_patches,
    patches_to_triangles,
    plot_mesh_3d,
    render_zbuffer,
    system_slice_mesh,
)
from calabio.geometry.line_roots import line_roots  # noqa: E402
from calabio.geometry.monomials import eval_monomials  # noqa: E402

OUT = Path(__file__).resolve().parent
DPI = 130


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def _pair_panels(fig, pos, mesh, title, curv_range=None, elev=24, azim=-58):
    """Left: branched-cover view coloured by Im b. Right: Hanson view coloured by curvature."""
    ax1 = fig.add_subplot(*pos[0], projection="3d")
    sm1 = plot_mesh_3d(ax1, mesh, projection="cover", color_by="imb")
    ax1.view_init(elev=elev, azim=azim)
    ax1.set_title(title + "\nsheets over the $a$-plane (colour: Im $b$)", fontsize=9)
    fig.colorbar(sm1, ax=ax1, shrink=0.55, pad=0.08).set_label(sm1.label, fontsize=8)
    ax2 = fig.add_subplot(*pos[1], projection="3d")
    vmin, vmax = curv_range if curv_range else (None, None)
    sm2 = plot_mesh_3d(ax2, mesh, projection="hanson", color_by="curvature", vmin=vmin, vmax=vmax)
    ax2.view_init(elev=elev, azim=azim)
    ax2.set_title(title + "\nHanson projection (colour: curvature)", fontsize=9)
    fig.colorbar(sm2, ax=ax2, shrink=0.55, pad=0.08).set_label(sm2.label, fontsize=8)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=6)
        for lab in (ax.xaxis.label, ax.yaxis.label, ax.zaxis.label):
            lab.set_fontsize(7)


def _sampled_point(cy, seed: int = 0, kind: str = "auto") -> np.ndarray:
    """A random point of a CICY, each projective block scaled so its largest entry is 1."""
    pts = make_points(cy, kind, 40, np.random.default_rng(seed))
    Z = pts["Z"][0].copy()
    for blk in cy.blocks:
        z = Z[blk]
        Z[blk] = z / z[np.argmax(np.abs(z))]
    return Z


def _free_pair(cy, Z, blocks: tuple[int, int]) -> tuple[int, int]:
    """Two free coordinates: the non-patch entries of the given blocks (first and second choice)."""
    picks = []
    used = set()
    for bi in blocks:
        rng_idx = np.arange(cy.nh)[cy.blocks[bi]]
        cand = [int(k) for k in rng_idx if abs(abs(Z[k]) - 1.0) > 1e-9 and int(k) not in used]
        picks.append(cand[0])
        used.add(cand[0])
    return picks[0], picks[1]


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------


def _zbuffer_image(ax, n: int, q: bool, elev: float = 24.0, azim: float = -58.0, size: int = 700) -> None:
    T, c = patches_to_triangles(fermat_curve_patches(n, 16 if q else 40, 24 if q else 64, 1.3))
    ax.imshow(render_zbuffer(T, c, elev, azim, size=size, ssaa=1 if q else 2))
    ax.set_axis_off()


def fig_fermat_curves(q: bool) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    titles = {
        3: "$n=3$: $z_1^3+z_2^3=1$, genus 1 (a torus)\nthe elliptic-curve slice of a cubic",
        4: "$n=4$: $z_1^4+z_2^4=1$, genus 3\na slice of the Fermat quartic K3 surface",
        5: "$n=5$: $z_1^5+z_2^5=1$, genus 6\nthe classic slice of the Fermat quintic",
    }
    for ax, n in zip(axes, (3, 4, 5)):
        _zbuffer_image(ax, n, q, size=500)
        ax.set_title(titles[n], fontsize=11)
    fig.suptitle(
        "Fermat curves $z_1^n + z_2^n = 1$ in $\\mathbb{C}^2$, projected to 3D "
        "(one colour per patch, $n^2$ patches)",
        fontsize=13,
    )
    _save(fig, "01_fermat_curves_n3_n4_n5.png")


def fig_fermat_quintic(q: bool, gif: bool) -> None:
    fig, ax = plt.subplots(figsize=(8, 8.4))
    _zbuffer_image(ax, 5, q, size=900)
    ax.set_title(
        "A 2D slice of the Fermat quintic Calabi-Yau threefold\n"
        "$z_1^5 + z_2^5 = 1$ (fix $z_3, z_4$; $\\mathbb{C}^2 \\to \\mathbb{R}^3$ by Hanson's projection)",
        fontsize=12,
    )
    _save(fig, "02_fermat_quintic_slice.png")
    if gif:
        from PIL import Image

        T, c = patches_to_triangles(fermat_curve_patches(5, 16 if q else 36, 24 if q else 56, 1.3))
        frames = 24 if q else 48
        imgs = []
        for k in range(frames):
            img = render_zbuffer(T, c, elev=22 + 8 * np.sin(2 * np.pi * k / frames), azim=-60 + 360.0 * k / frames,
                                 size=440)
            imgs.append(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).quantize(colors=128))
        imgs[0].save(OUT / "02_fermat_quintic_rotating.gif", save_all=True, append_images=imgs[1:],
                     duration=80, loop=0, optimize=True)
        print("wrote", OUT / "02_fermat_quintic_rotating.gif")


def fig_quintic_compare(q: bool) -> None:
    n = 61 if q else 161
    fq = fermat_quintic(0.0)
    p_f = bivariate_from_monomials(fq.E[0], fq.c[0], [1, 0, 0, 0, 0], 1, 2)  # 1 + a^5 + b^5
    mesh_f = curve_slice_mesh(p_f, 0.0, 1.4, n, b_radius=2.0)

    cy = quintic()
    Z = _sampled_point(cy, seed=3)
    i, j = _free_pair(cy, Z, (0, 0))
    p_g = bivariate_from_monomials(cy.E[0], cy.c[0], Z, i, j)
    mesh_g = curve_slice_mesh(p_g, Z[i], 1.4, n, b_center=Z[j], b_radius=2.5)

    fig = plt.figure(figsize=(13, 11))
    _pair_panels(fig, ((2, 2, 1), (2, 2, 2)), mesh_f, "Fermat quintic, slice $1 + a^5 + b^5 = 0$")
    _pair_panels(fig, ((2, 2, 3), (2, 2, 4)), mesh_g, "Generic quintic (random complex structure)")
    fig.suptitle(
        "Quintic threefold $\\mathbb{P}^4[5]$: fix 2 of the 4 affine coordinates and a complex curve "
        "(a plane quintic, genus 6) is left",
        fontsize=12,
    )
    _save(fig, "03_quintic_fermat_vs_generic.png")


def _conifold_mesh(psi: float, q: bool):
    fq = fermat_quintic(psi)
    p = bivariate_from_monomials(fq.E[0], fq.c[0], [1, 1, 1, 1, 1], 1, 2)  # 3 + a^5 + b^5 - 5 psi a b
    return curve_slice_mesh(p, 1.0, 0.25, 101 if q else 241, b_center=1.0, b_radius=0.35)


CONIFOLD_STYLE = dict(projection="cover", color_by="curvature", vmin=-0.5, vmax=3.5, cmap="YlOrRd")


def _conifold_title(psi: float, mesh) -> str:
    if psi >= 1.0:
        return "$\\psi = 1$: conifold.\nThe neck has collapsed to a node"
    kmax = float(np.nanmax(-mesh.curvature[np.unique(mesh.triangles)]))
    return f"$\\psi = {psi}$\nmax $|K| \\approx$ {kmax:.3g}"


def fig_conifold(q: bool, gif: bool) -> None:
    psis = (0.9, 0.99, 0.999, 1.0)
    fig = plt.figure(figsize=(16, 5.0))
    for k, psi in enumerate(psis):
        mesh = _conifold_mesh(psi, q)
        ax = fig.add_subplot(1, 4, k + 1, projection="3d")
        sm = plot_mesh_3d(ax, mesh, **CONIFOLD_STYLE)
        ax.view_init(elev=20, azim=-55)
        ax.set_title(_conifold_title(psi, mesh), fontsize=10)
        ax.tick_params(labelsize=6)
    fig.colorbar(sm, ax=fig.axes, shrink=0.6, pad=0.02).set_label(sm.label)
    fig.suptitle(
        "Approaching the conifold of the Dwork quintic $\\sum z_i^5 - 5\\psi \\prod z_i = 0$. "
        "Slice $z_0=z_3=z_4=1$ near $a=b=1$, sheets over the $a$-plane.\n"
        "Two sheets are joined by a neck of size $\\sim\\sqrt{1-\\psi}$ whose curvature grows like "
        "$1/(1-\\psi)$; at $\\psi=1$ the neck (the vanishing cycle) is gone.",
        fontsize=11,
    )
    _save(fig, "04_quintic_conifold_neck.png")
    if gif:
        from matplotlib.animation import FuncAnimation, PillowWriter

        frames = 16 if q else 44
        # 1 - psi from 0.2 down to 1e-4, then hold on the singular curve
        psi_seq = list(1.0 - 0.2 * 10.0 ** (-np.linspace(0.0, 3.3, frames - 6))) + [1.0] * 6
        fig = plt.figure(figsize=(5.5, 5.5))
        ax = fig.add_subplot(111, projection="3d")

        def update(k: int):
            ax.cla()
            mesh = _conifold_mesh(psi_seq[k], q)
            plot_mesh_3d(ax, mesh, axis_labels=False, **CONIFOLD_STYLE)
            ax.view_init(elev=20, azim=-55 + 40.0 * k / frames)
            ax.set_title(f"Dwork quintic slice, $\\psi = {psi_seq[k]:.5f}$", fontsize=11)
            return []

        anim = FuncAnimation(fig, update, frames=frames, blit=False)
        anim.save(OUT / "04_conifold_neck_pinching.gif", writer=PillowWriter(fps=8), dpi=80)
        plt.close(fig)
        print("wrote", OUT / "04_conifold_neck_pinching.gif")


def fig_bicubic(q: bool) -> None:
    n = 61 if q else 151
    cy = bicubic()
    Z = _sampled_point(cy, seed=1)
    i, j = _free_pair(cy, Z, (0, 0))
    mesh_fib = curve_slice_mesh(bivariate_from_monomials(cy.E[0], cy.c[0], Z, i, j), Z[i], 1.5, n,
                                b_center=Z[j], b_radius=2.5)
    i2, j2 = _free_pair(cy, Z, (0, 1))
    mesh_x = curve_slice_mesh(bivariate_from_monomials(cy.E[0], cy.c[0], Z, i2, j2), Z[i2], 1.5, n,
                              b_center=Z[j2], b_radius=2.5)
    fig = plt.figure(figsize=(13, 11))
    _pair_panels(fig, ((2, 2, 1), (2, 2, 2)), mesh_fib, "Both free coordinates in the first $\\mathbb{P}^2$:\n"
                 "an elliptic curve (torus) fibre")
    _pair_panels(fig, ((2, 2, 3), (2, 2, 4)), mesh_x, "One free coordinate in each $\\mathbb{P}^2$:\n"
                 "a bidegree (3,3) curve, genus 4")
    fig.suptitle("Bicubic $\\mathbb{P}^2\\times\\mathbb{P}^2[3,3]$: two different slices of the same threefold",
                 fontsize=12)
    _save(fig, "05_bicubic_slices.png")


def fig_tetraquadric(q: bool) -> None:
    n = 61 if q else 151
    cy = tetraquadric()
    Z = _sampled_point(cy, seed=2)
    i, j = _free_pair(cy, Z, (0, 1))
    mesh = curve_slice_mesh(bivariate_from_monomials(cy.E[0], cy.c[0], Z, i, j), Z[i], 1.5, n,
                            b_center=Z[j], b_radius=3.0)
    fig = plt.figure(figsize=(13, 5.8))
    _pair_panels(fig, ((1, 2, 1), (1, 2, 2)), mesh, "Tetraquadric $(\\mathbb{P}^1)^4[2,2,2,2]$:\n"
                 "fix two $\\mathbb{P}^1$s, a (2,2) curve = torus")
    _save(fig, "06_tetraquadric_slice.png")


def _toric_slice(tcy, seed: int, q: bool):
    pts = make_toric_points(tcy, 30, np.random.default_rng(seed))
    Z = pts["Z"][0]
    # Use a smooth (multiplicity-1) cone chart with the smallest affine coordinates
    best = None
    for c, (cone, mult) in enumerate(zip(tcy.cones, tcy.cone_multiplicities)):
        if mult != 1 or np.min(np.abs(Z[list(tcy.cone_comps[c])])) < 1e-8:
            continue
        Zc = tcy.gauge_fix_cone(Z[None], c)[0]
        size = float(np.max(np.abs(Zc[list(cone)])))
        if best is None or size < best[0]:
            best = (size, c, Zc)
    _, c, Zc = best
    cone = list(tcy.cones[c])
    order = sorted(cone, key=lambda k: abs(Zc[k]))
    i, j = order[-1], order[-2]  # free the two largest cone coordinates
    p = bivariate_from_monomials(tcy.E_mono, tcy.c[0], Zc, i, j)
    r = 1.2 * max(1.0, abs(Zc[i]))
    return curve_slice_mesh(p, Zc[i], r, 61 if q else 151, b_center=Zc[j], b_radius=2.5 * max(1.0, abs(Zc[j]))), p


def fig_toric(q: bool) -> None:
    for name, factory, seed, label in (
        ("07_toric_p11222_slice.png", toric_p11222, 4, "Resolved $\\mathbb{P}_{11222}[8]$ (toric, $h^{1,1}=2$)"),
        ("08_toric_p11169_slice.png", toric_p11169, 6,
         "Kreuzer-Skarke $\\mathbb{P}_{11169}[18]$ ($h^{1,1}=2$, orbifold ambient)"),
    ):
        mesh, p = _toric_slice(factory(), seed, q)
        fig = plt.figure(figsize=(13, 5.8))
        _pair_panels(fig, ((1, 2, 1), (1, 2, 2)), mesh, f"{label}\nslice in a smooth cone chart, {p.deg_b} sheets")
        _save(fig, name)


def _block_roles(cy, Z, block: int, n_free: int) -> tuple[int, list[int], list[int]]:
    """Split a projective block into its patch coordinate (``|Z| = 1``), ``n_free`` free ones and the rest."""
    idx = [int(k) for k in np.arange(cy.nh)[cy.blocks[block]]]
    patch = max(idx, key=lambda k: abs(Z[k]))
    others = [k for k in idx if k != patch]
    return patch, others[:n_free], others[n_free:]


def _schoen_slice(q: bool):
    """Schoen P2 x P2 x P1 [(3,0,1), (0,3,1)]: a = x_1; unknowns (t_1, y_1).

    Equation 1 is linear in t, so t is fixed by the point x. Equation 2 is then a cubic in
    y_1, giving 3 sheets. As a moves, the base point t of the elliptic fibration
    X -> P1 moves with it, and y follows the second elliptic factor of the fibre E1 x E2.
    """
    cy = schoen()
    Z = _sampled_point(cy, seed=5, kind="schoen")
    _, (xa,), _ = _block_roles(cy, Z, 0, 1)
    _, (yu,), _ = _block_roles(cy, Z, 1, 1)
    _, (tt,), _ = _block_roles(cy, Z, 2, 1)
    y_blk = np.arange(cy.nh)[cy.blocks[1]]
    E0, c0, E1, c1 = cy.E[0], cy.c[0], cy.E[1], cy.c[1]

    def solve(a: np.ndarray) -> np.ndarray:
        n = len(a)
        Zb = np.broadcast_to(Z, (n, cy.nh)).copy()
        Zb[:, xa] = a
        Z0, Z1 = Zb.copy(), Zb.copy()
        Z0[:, tt], Z1[:, tt] = 0.0, 1.0
        p_0 = eval_monomials(Z0, E0) @ c0
        p_1 = eval_monomials(Z1, E0) @ c0
        with np.errstate(all="ignore"):
            t1 = -p_0 / (p_1 - p_0)  # equation 1 is linear in t
        Zb[:, tt] = t1
        v0 = Zb[:, y_blk].copy()
        v0[:, list(y_blk).index(yu)] = 0.0
        v1 = np.zeros_like(v0)
        v1[:, list(y_blk).index(yu)] = 1.0
        ok = np.isfinite(t1)
        W = np.full((n, 3, 2), np.nan, complex)
        if np.any(ok):
            s = line_roots(E1, c1, Zb[ok], y_blk, v0[ok], v1[ok], 3)  # cubic in y_1
            W[ok, :, 0] = t1[ok, None]
            W[ok, :, 1] = s
        return W

    mesh = system_slice_mesh(cy, Z, xa, [tt, yu], solve, Z[xa], 1.3, 61 if q else 151, display=1,
                             w_center=Z[[tt, yu]], w_radius=3.0)
    return mesh


def _tian_yau_slice(q: bool):
    """Tian-Yau P3 x P3 [(3,0), (0,3), (1,1)]: a = x_1; unknowns (x_2, y_1, y_2).

    The cubic in x gives 3 values of x_2. The bilinear equation is linear in y, which
    leaves a line in y-space. The cubic in y restricted to that line gives 3 values of
    y_1, so there are 9 sheets in all.
    """
    cy = tian_yau()
    Z = _sampled_point(cy, seed=7, kind="tian_yau")
    _, (xa, xu), _ = _block_roles(cy, Z, 0, 2)
    py, (y1, y2), _ = _block_roles(cy, Z, 1, 2)
    x_blk = np.arange(cy.nh)[cy.blocks[0]]
    y_blk = np.arange(cy.nh)[cy.blocks[1]]
    jx = list(x_blk).index(xu)
    j1, j2 = list(y_blk).index(y1), list(y_blk).index(y2)

    def solve(a: np.ndarray) -> np.ndarray:
        n = len(a)
        Zb = np.broadcast_to(Z, (n, cy.nh)).copy()
        Zb[:, xa] = a
        v0 = Zb[:, x_blk].copy()
        v0[:, jx] = 0.0
        v1 = np.zeros_like(v0)
        v1[:, jx] = 1.0
        sx = line_roots(cy.E[0], cy.c[0], Zb, x_blk, v0, v1, 3)  # cubic in x_2: 3 roots
        W = np.full((n, 9, 3), np.nan, complex)
        for r in range(3):
            Zr = Zb.copy()
            Zr[:, xu] = sx[:, r]
            _, dP = cy.eval(Zr, deriv=True)
            hy = dP[:, 2, :][:, y_blk]  # the bilinear equation is h(x) . y = 0
            yv0 = Zr[:, y_blk].copy()
            with np.errstate(all="ignore"):
                fixed_part = np.einsum("nj,nj->n", hy, np.where(np.isin(np.arange(len(y_blk)), [j1, j2]), 0.0, yv0))
                yv0[:, j1] = 0.0
                yv0[:, j2] = -fixed_part / hy[:, j2]
                yv1 = np.zeros_like(yv0)
                yv1[:, j1] = 1.0
                yv1[:, j2] = -hy[:, j1] / hy[:, j2]
            ok = np.all(np.isfinite(yv0), axis=1) & np.all(np.isfinite(yv1), axis=1)
            if not np.any(ok):
                continue
            sy = line_roots(cy.E[1], cy.c[1], Zr[ok], y_blk, yv0[ok], yv1[ok], 3)  # cubic in y on that line
            for k in range(3):
                W[ok, 3 * r + k, 0] = sx[ok, r]
                W[ok, 3 * r + k, 1] = sy[:, k]
                W[ok, 3 * r + k, 2] = yv0[ok, j2] + sy[:, k] * yv1[ok, j2]
        return W

    mesh = system_slice_mesh(cy, Z, xa, [xu, y1, y2], solve, Z[xa], 1.3, 61 if q else 151, display=1,
                             w_center=Z[[xu, y1, y2]], w_radius=3.0)
    return mesh, py


def fig_schoen(q: bool) -> None:
    mesh = _schoen_slice(q)
    fig = plt.figure(figsize=(13, 5.8))
    _pair_panels(fig, ((1, 2, 1), (1, 2, 2)), mesh,
                 "Schoen $\\mathbb{P}^2\\times\\mathbb{P}^2\\times\\mathbb{P}^1[(3,0,1),(0,3,1)]$, "
                 "2 equations\nfree $a = x_1$; $t_1$ fixed by $x$, $b = y_1$: 3 sheets")
    _save(fig, "09_schoen_slice.png")


def fig_tian_yau(q: bool) -> None:
    mesh, _ = _tian_yau_slice(q)
    fig = plt.figure(figsize=(13, 5.8))
    _pair_panels(fig, ((1, 2, 1), (1, 2, 2)), mesh,
                 "Tian-Yau $\\mathbb{P}^3\\times\\mathbb{P}^3[(3,0),(0,3),(1,1)]$, 3 equations\n"
                 "free $a = x_1$; 3 roots $x_2$ $\\times$ 3 roots $y$: 9 sheets, $b = y_1$")
    _save(fig, "10_tian_yau_slice.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="coarse meshes")
    ap.add_argument("--no-gif", action="store_true", help="skip the rotating GIFs")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: this folder)")
    ap.add_argument("--only", nargs="+", default=None, help="figure names to make, e.g. schoen tian_yau")
    args = ap.parse_args()
    global OUT
    OUT = args.out or OUT
    OUT.mkdir(parents=True, exist_ok=True)
    q, gif = args.quick, not args.no_gif
    figures = {
        "fermat_curves": lambda: fig_fermat_curves(q),
        "fermat_quintic": lambda: fig_fermat_quintic(q, gif),
        "quintic_compare": lambda: fig_quintic_compare(q),
        "conifold": lambda: fig_conifold(q, gif),
        "bicubic": lambda: fig_bicubic(q),
        "tetraquadric": lambda: fig_tetraquadric(q),
        "toric": lambda: fig_toric(q),
        "schoen": lambda: fig_schoen(q),
        "tian_yau": lambda: fig_tian_yau(q),
    }
    for name in args.only or list(figures):
        if name not in figures:
            raise SystemExit(f"unknown figure {name!r}; choose from {sorted(figures)}")
        figures[name]()


if __name__ == "__main__":
    main()
