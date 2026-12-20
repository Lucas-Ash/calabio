#!/usr/bin/env python
"""Three-family SU(4) monad on the free quotient Bicubic/(Z3 x Z3): construction and family sector.

1. **Topological search** (:func:`calabio.bundles.equivariant.positive_monad_search`): positive and
   semi-positive monads ``0 -> V -> B -> C -> 0`` with ``c_1 = 0``, ``c_2(V) <= c_2(TX)`` and
   ``ind V = -3 |Gamma|`` on the covers of the free quotients in :mod:`calabio.geometry.quotients`.
   The minimal ``|ind V|`` reachable on each cover decides which groups can give three families.
2. **Equivariant bundle** on Bicubic/(Z3 x Z3) (``|Gamma| = 9``, ``chi = -18``):
   ``V = ker(O(1,0)^3 + O(0,1)^3 -> O(1,1) + O(2,2))``, rank 4, ``c_2.J = (18, 18)``, ``ind V = -27``.
   ``Gamma`` lifts to a Heisenberg group ``G`` of order 27 on the coordinates; ``O(1,0)^3`` and ``O(0,1)^3``
   carry the coordinate representations (so the centre of ``G`` acts trivially), ``C`` carries characters
   (the Wilson-line freedom). The map is a Reynolds-averaged random equivariant map.
3. **Checks**: free action (no fixed point of any non-trivial element lies on ``X``), ``V`` is a bundle
   (``f`` surjective: smallest singular-value ratio sampled and locally minimized over ``X``),
   ``H^0(V) = 0``, and ``H^1(X, V)`` decomposed into the 9 characters of ``Gamma`` by exact linear algebra
   (each must carry ``27 / 9 = 3`` modes; the invariant ones are the families on ``X / Gamma``).
4. **Family sector**: invariant ``(0,1)``-form representatives, their ``Gamma``-invariance on orbits,
   harmonic projection (:func:`calabio.bundles.solve_harmonic_monad`) and the ``3 x 3`` family metric
   on the Fubini-Study background with the reference bundle metric (not HYM; see the report).

Output: ``data/benchmarks/pheno/three_family_monad.json``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

from calabio.bundles import monad_representatives, nonabelian_field_metric, solve_harmonic_monad
from calabio.bundles.equivariant import (
    LinearGroup,
    equivariant_monad,
    invariant_monad_cohomology,
    monad_surjectivity,
    positive_monad_search,
)
from calabio.geometry.cicy import pullback
from calabio.geometry.local_charts import HypersurfaceGraphChart
from calabio.geometry.monomials import multidegree_monomials
from calabio.geometry.quotients import bicubic_z3, bicubic_z3xz3, quintic_z5, tetraquadric_z2xz2
from calabio.geometry.sampling import make_points
from calabio.operators import Geometry

ROOT = Path(__file__).resolve().parents[1]


def _portable(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def log(t0: float, msg: str) -> None:
    print(f"[{time.perf_counter() - t0:7.0f}s] {msg}", flush=True)


def topology_survey(quick: bool) -> list[dict[str, Any]]:
    """Minimal |index| of (semi-)positive monads on each cover vs the 3|Gamma| needed."""
    rows = []
    specs = [
        ("quintic", quintic_z5, [5, 25], dict(max_charge=4 if quick else 6, min_charge=1, max_rC=3)),
        ("bicubic", bicubic_z3, [3, 9], dict(max_charge=3, min_charge=0, max_rC=2)),
    ]
    if not quick:
        specs.append(("tetraquadric", tetraquadric_z2xz2, [4, 8, 16], dict(max_charge=2, min_charge=0, max_rC=1)))  # r_C = 1 keeps it fast
    for name, make, orders, kw in specs:
        cy, _ = make()
        allm = positive_monad_search(cy, families=None, **kw)
        idx = sorted({int(m["h1_V"]) for m in allm if m["h1_V"] > 0})
        rows.append(dict(
            cover=name,
            search=kw,
            n_monads=len(allm),
            min_index=idx[0] if idx else None,
            indices=idx[:40],
            three_family=[dict(group_order=N, needed=3 * N, available=3 * N in idx,
                               examples=[dict(rank=m["rank"], B=m["B"], C=m["C"], c2_dot_J=m["c2_dot_J"])
                                         for m in allm if int(m["h1_V"]) == 3 * N][:6]) for N in orders],
        ))
    return rows


def fixed_point_check(cy: Any, sym: Any) -> float:
    """``min |p| / |dp|`` over the fixed points in the ambient space of every non-trivial element."""
    worst = np.inf
    for g in sym.elements[1:]:
        vecs = []
        for b in sym.blocks:
            ev, V = np.linalg.eig(g[b, b])
            if len(set(np.round(ev, 8))) != len(ev):
                raise NotImplementedError("degenerate eigenvalues: positive-dimensional fixed loci")
            vecs.append(V.T)
        for u in vecs[0]:
            for v in vecs[1]:
                P, dP = cy.eval(np.concatenate([u, v])[None])
                worst = min(worst, float(abs(P[0, 0]) / np.linalg.norm(dP[0, 0])))
    return worst


def local_min_surjectivity(mon: Any, Z: np.ndarray, n_starts: int) -> float:
    """Minimize ``sigma_min / sigma_max`` of ``f`` over ``X`` from the worst sampled points (graph charts)."""
    cy = mon.cy

    def ratio(Zs: np.ndarray) -> np.ndarray:
        Zn = np.array(Zs, dtype=complex, copy=True)
        for blk in cy.blocks:
            Zn[:, blk] /= np.linalg.norm(Zn[:, blk], axis=1, keepdims=True)
        sv = np.linalg.svd(mon.eval_map(Zn), compute_uv=False)
        return np.asarray(sv[:, -1] / sv[:, 0])

    r = ratio(Z)
    best = float(r.min())
    for k in np.argsort(r)[:n_starts]:
        ch = HypersurfaceGraphChart(cy, Z[k])

        def obj(x: np.ndarray, ch: HypersurfaceGraphChart = ch) -> float:
            y = (x[:3] + 1j * x[3:])[None]
            if np.linalg.norm(y) > 0.5:
                return 1.0
            W, ok = ch.sample_points(y)
            return float(ratio(W)[0]) if ok[0] else 1.0

        res = minimize(obj, np.zeros(6), method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=600))
        best = min(best, float(res.fun))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cy-seed", type=int, default=0)
    ap.add_argument("--map-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--wilson", type=int, nargs=4, default=[0, 0, 0, 0],
                    help="characters (m1 n1 m2 n2) of Z3xZ3 on the two summands of C")
    ap.add_argument("--samples", type=int, default=4000, help="sampler draws (3 points each)")
    ap.add_argument("--surj-starts", type=int, default=12)
    ap.add_argument("--harm-epochs", type=int, default=35)
    ap.add_argument("--harm-lbfgs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/pheno/three_family_monad.json")
    args = ap.parse_args()
    if args.quick:
        args.map_seeds, args.samples, args.surj_starts, args.harm_epochs, args.harm_lbfgs = [0], 600, 2, 2, 2
    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    out: dict[str, Any] = dict(config={k: (_portable(v) if isinstance(v, Path) else v) for k, v in vars(args).items()})

    out["topology"] = topology_survey(args.quick)
    for row in out["topology"]:
        log(t0, f"{row['cover']}: {row['n_monads']} monads, min |ind V| = {row['min_index']}; three families: "
            + ", ".join(f"|Gamma|={t['group_order']}: {'yes' if t['available'] else 'no'}" for t in row["three_family"]))

    cy, sym = bicubic_z3xz3(seed=args.cy_seed)
    G = LinearGroup(sym.generators, cy.blocks, [3, 3])
    fp = fixed_point_check(cy, sym)
    log(t0, f"{cy.name}: |G| = {G.order} (lift of |Gamma| = {sym.order}), chi(cover) = {cy.euler_characteristic()}, "
        f"min |p|/|dp| at fixed points = {fp:.3f}")
    B = [[1, 0]] * 3 + [[0, 1]] * 3
    C = [[1, 1], [2, 2]]
    rho_B = [np.block([[G.block(k, 0), np.zeros((3, 3))], [np.zeros((3, 3)), G.block(k, 1)]]) for k in range(G.order)]
    w1, w2 = G.character(args.wilson[:2]), G.character(args.wilson[2:])
    rho_C = [np.diag([w1[k], w2[k]]) for k in range(G.order)]
    rng = np.random.default_rng(1)
    pts = make_points(cy, "auto", args.samples, rng, holomorphic=True)
    t = np.ones(2)
    geo = Geometry(cy, pts, pullback(cy.fs_G(pts["Z"], t), pts["J"]), t)
    out["quotient"] = dict(name=cy.name, group_order=sym.order, lift_order=G.order, chi_cover=cy.euler_characteristic(),
                           chi_quotient=cy.euler_characteristic() / sym.order, fixed_point_min_p_over_dp=fp,
                           sampled_min_orbit_distance=float(sym.check_free_action(pts["Z"][:3000])))
    models = []
    for ms in args.map_seeds:
        mon = equivariant_monad(cy, G, B, C, rho_B, rho_C, seed=ms)
        c2 = mon.c2_dot_J().tolist()
        ind = mon.c3() / 2
        surj = monad_surjectivity(mon, pts["Z"])
        surj_min = local_min_surjectivity(mon, pts["Z"], args.surj_starts)
        coh = invariant_monad_cohomology(mon, G, rho_B, rho_C, pts["Z"])
        rep_full = monad_representatives(mon, pts["Z"][:600], pts["J"][:600], device="cpu", max_modes=1)
        cd = rep_full["coker_data"]
        n_B_sec = sum(len(multidegree_monomials(cy.ambient, b)) for b in B)
        h0_V = n_B_sec - int(cd["dim_im_f"])  # ker(H^0(B) -> H^0(C)); H^0(B) has no relations on X here
        log(t0, f"map seed {ms}: c2.J = {c2}, ind = {ind:.0f}, sigma ratio min sampled {surj['min_ratio']:.3f} / "
            f"locally minimized {surj_min:.3f}; h^0(V) = {h0_V}; h^1 by character {list(coh['h1_by_character'].values())}, "
            f"invariant {coh['h1_invariant']}, total {coh['h1_total']} (cover {cd['h1_coker']})")
        # invariant family representatives
        rep = monad_representatives(mon, pts["Z"], pts["J"], coker_data=coh["coker_data_invariant"], device="cpu")
        nu0, piv, free = rep["nu0"], rep["piv"], rep["free"]
        Z_t = torch.from_numpy(pts["Z"]).to(torch.complex128)
        with torch.no_grad():
            H0 = mon.reference_metric_torch(Z_t, piv=torch.from_numpy(piv), free=torch.from_numpy(free), flat_det=True).numpy()
        # Gamma-invariance of the pointwise family density on orbits
        inv_err = []
        for k in range(1, sym.order):
            Zg = sym.act(pts["Z"][:300], k)
            Zg_n, Jg, _ = cy.residue_data(Zg)
            rg = monad_representatives(mon, Zg_n, Jg, coker_data=coh["coker_data_invariant"], device="cpu")
            Zg_t = torch.from_numpy(Zg_n).to(torch.complex128)
            with torch.no_grad():
                Hg = mon.reference_metric_torch(Zg_t, piv=torch.from_numpy(rg["piv"]), free=torch.from_numpy(rg["free"]),
                                                flat_det=True).numpy()
            # chart- and frame-independent family density (index conventions of pullback / reference_metric)
            gk = pullback(cy.fs_G(Zg_n, t), Jg)
            g0 = pullback(cy.fs_G(pts["Z"][:300], t), pts["J"][:300])
            d_g = np.einsum("nba,nari,nsr,nbsj->nij", np.linalg.inv(gk), rg["nu0"].conj(), Hg, rg["nu0"]).real
            d_0 = np.einsum("nba,nari,nsr,nbsj->nij", np.linalg.inv(g0), nu0[:300].conj(), H0[:300], nu0[:300]).real
            inv_err.append(float(np.max(np.abs(np.trace(d_g, axis1=1, axis2=2) - np.trace(d_0, axis1=1, axis2=2)))
                                 / np.max(np.abs(np.trace(d_0, axis1=1, axis2=2)))))
        G_amb = nonabelian_field_metric(geo, nu0, H0) / sym.order
        sol = solve_harmonic_monad(geo, mon, H0, nu0, free, adam_epochs=args.harm_epochs, lbfgs_steps=args.harm_lbfgs,
                                   batch_size=1024, device="cpu", seed=ms)
        G_h = nonabelian_field_metric(geo, sol["nu_harm"], H0) / sym.order
        ev_a, ev_h = np.linalg.eigvalsh(G_amb), np.linalg.eigvalsh(G_h)
        log(t0, f"   Gamma-invariance of the family density: max rel err {max(inv_err):.1e}; family metric eigenvalues "
            f"ambient {np.round(ev_a / ev_a.max(), 3).tolist()} -> harmonic {np.round(ev_h / ev_h.max(), 3).tolist()} "
            f"(Hodge energy {sol['energy_ambient']:.3g} -> {sol['energy_harmonic']:.3g})")
        models.append(dict(
            map_seed=ms,
            c2_dot_J=c2,
            index=ind,
            surjectivity_sampled=surj,
            surjectivity_local_min=surj_min,
            h0_V=h0_V,
            h1_by_character=coh["h1_by_character"],
            h1_invariant=coh["h1_invariant"],
            h1_total=coh["h1_total"],
            h1_cover=int(cd["h1_coker"]),
            invariance_rel_error=max(inv_err),
            family_metric_eigs_ambient=ev_a.tolist(),
            family_metric_eigs_harmonic=ev_h.tolist(),
            hodge_energy_ambient=float(sol["energy_ambient"]),
            hodge_energy_harmonic=float(sol["energy_harmonic"]),
        ))
    out["bundle"] = dict(B=B, C=C, rank=4, structure_group="SU(4)", gut="SO(10)", family_rep="16",
                         wilson_characters=args.wilson)
    out["models"] = models
    out["time"] = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(t0, f"wrote {args.out}")


if __name__ == "__main__":
    main()
