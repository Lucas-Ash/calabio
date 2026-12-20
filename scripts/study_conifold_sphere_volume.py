#!/usr/bin/env python
"""Volume of the vanishing 3-sphere of the Dwork quintic versus the exact period (D3-brane mass).

For real ``psi > 1`` the vanishing cycle of the conifold ``psi -> 1`` is the component of the real
locus ``X_psi(R)`` around ``z = (1, 1, 1, 1, 1)``: in the chart ``z_0 = 1`` it bounds the region where
``f = 1 + sum x_i^5 - 5 psi prod x_i < 0`` around its minimum ``x = (psi, psi, psi, psi)``. Complex
conjugation is an anti-holomorphic involution of ``X_psi`` with ``sigma^* Omega = conj(Omega)``, so
for any conjugation-invariant Kahler metric the sphere ``L`` is Lagrangian and ``Omega|_L`` is real.
For the Ricci-flat metric ``|Omega|_g`` is constant, ``L`` is special Lagrangian and calibrated:

    ``Vol_g(L) = |int_L Omega| / |Omega|_g``.

A D3-brane on ``L`` is Strominger's hypermultiplet, with mass ``e^{K/2} |F_0|`` from the periods; the
calibration identity is the statement that the geometric (DBI) mass equals the BPS mass. This script
measures, per ``psi``:

* ``|5 psi int_L Omega| / |F_0(psi)|`` -- must be a ``psi``-independent constant (``L`` is the cycle whose
  period is ``F_0``): an internal-geometry check of the period computation, independent of any metric;
* the Lagrangian residual ``max |omega(V_i, V_j)|`` on ``L`` for the Fubini-Study and learned metrics;
* ``R_g = Vol_g(L) |Omega|_rms / |int_L Omega|`` with ``|Omega|_rms^2 = <|Omega|_g^2>_X``: ``R = 1`` for the
  Ricci-flat metric, and the deviation measures how far the metric is from calibrating the cycle.

The sphere is parametrized radially, ``x(u) = c + r(u) u`` for ``u`` in the unit ``S^3`` (Newton for
``r``), and integrated with hyperspherical Gauss-Legendre quadrature (spectrally convergent; checked
against a coarser rule). Models: ``data/models/conifold/conifold_psi{psi}.pt`` (``study_conifold_metric.py``).

Output: ``data/benchmarks/conifold/sphere_volume.json``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calabio.geometry.catalog import fermat_quintic
from calabio.geometry.cicy import pullback
from calabio.geometry.sampling import make_points
from calabio.metrics.conifold import ThroatFeatureMap
from calabio.metrics.neural import PhiNetworkMetric
from calabio.metrics.periods import dwork_periods

ROOT = Path(__file__).resolve().parents[1]


def _portable(p: Path) -> str:
    """Repository-relative path for the JSON record (keeps committed results machine-independent)."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def log(t0: float, *a: Any) -> None:
    print(f"[{time.perf_counter() - t0:7.0f}s]", *a, flush=True)


def _f_and_grad(x: np.ndarray, psi: float) -> tuple[np.ndarray, np.ndarray]:
    """``f(1, x)`` and its gradient for real ``x (n, 4)``."""
    P = np.prod(x, axis=1)
    f = 1.0 + np.sum(x**5, axis=1) - 5.0 * psi * P
    g = 5.0 * x**4 - 5.0 * psi * P[:, None] / x
    return f, g


def sphere_quadrature(n_chi: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors ``u (m, 4)`` and weights (sum ``2 pi^2``): Gauss-Legendre in the two polar angles."""
    xc, wc = np.polynomial.legendre.leggauss(n_chi)
    chi, wchi = 0.5 * np.pi * (xc + 1.0), 0.5 * np.pi * wc
    th, wth = chi.copy(), wchi.copy()
    n_phi = 2 * n_chi
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    C, T, P = np.meshgrid(chi, th, phi, indexing="ij")
    W = (wchi[:, None, None] * np.sin(chi)[:, None, None] ** 2) * (wth[None, :, None] * np.sin(th)[None, :, None]) * (2.0 * np.pi / n_phi)
    u = np.stack([np.cos(C), np.sin(C) * np.cos(T), np.sin(C) * np.sin(T) * np.cos(P), np.sin(C) * np.sin(T) * np.sin(P)], -1)
    W = np.broadcast_to(W, C.shape)
    return u.reshape(-1, 4), W.reshape(-1)


def sphere_points(psi: float, u: np.ndarray, newton: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Points ``x (m, 4)`` on the real vanishing sphere and tangent vectors ``V (m, 3, 4)`` along an oriented
    orthonormal frame of ``T_u S^3`` (so that ``int_L F = int_{S^3} F(V) dsigma``)."""
    c = np.full(4, psi)
    f0, _ = _f_and_grad(c[None], psi)
    if f0[0] >= 0:
        raise ValueError("the real vanishing sphere exists for real psi > 1 only")
    # Hessian at c along u: 20 psi^3 |u|^2 - 5 psi^3 ((sum u)^2 - |u|^2) (exact at the diagonal point)
    quad = 20.0 * psi**3 - 5.0 * psi**3 * (np.sum(u, axis=1) ** 2 - 1.0)
    r = np.sqrt(np.maximum(-2.0 * f0[0] / np.maximum(quad, 1e-3), 1e-12))
    for _ in range(newton):
        x = c + r[:, None] * u
        f, g = _f_and_grad(x, psi)
        step = f / np.sum(g * u, axis=1)
        r = np.clip(r - step, 0.2 * r, 5.0 * r)
        if np.max(np.abs(step) / r) < 1e-15:
            break
    x = c + r[:, None] * u
    f, g = _f_and_grad(x, psi)
    if np.max(np.abs(f)) > 1e-10 or np.any(np.sum(g * u, axis=1) <= 0):
        raise RuntimeError("radial parametrization of the sphere failed (not star-shaped?)")
    # oriented orthonormal frame of u-perp: complete u with a Householder reflection
    m = len(u)
    E = np.zeros((m, 4, 4))
    for i in range(m):
        q, _ = np.linalg.qr(np.column_stack([u[i], np.eye(4)[:, :3]]))
        q[:, 0] *= np.sign(q[:, 0] @ u[i])
        if np.linalg.det(q) < 0:
            q[:, 3] *= -1.0
        E[i] = q
    T = E[:, :, 1:].transpose(0, 2, 1)  # (m, 3, 4)
    gu = np.sum(g * u, axis=1)
    dr = -r[:, None] * np.einsum("mkd,md->mk", T, g) / gu[:, None]  # (m, 3)
    V = r[:, None, None] * T + dr[:, :, None] * u[:, None, :]
    return x, V


def sphere_integrals(fq: Any, psi: float, model: PhiNetworkMetric | None, n_chi: int) -> dict[str, Any]:
    """Volume (FS and learned), ``int_L Omega`` and the Lagrangian residuals on the real vanishing sphere."""
    u, w = sphere_quadrature(n_chi)
    x, V = sphere_points(psi, u)
    m = len(x)
    Z = np.concatenate([np.ones((m, 1)), x], axis=1).astype(complex)
    Vh = np.concatenate([np.zeros((m, 3, 1)), V], axis=2).astype(complex)
    Zn, J, _, Om = fq.residue_data(Z, holomorphic=True)
    lam = Z[:, 0] / Zn[:, 0]
    Vn = Vh / lam[:, None, None]
    i0 = np.argmax(np.abs(Zn), axis=1)
    Vn = Vn - Vn[np.arange(m), :, i0][:, :, None] * Zn[:, None, :]  # projective tangent in the patch Z_{i0} = 1
    # local coordinates a (m, 3, 3): V_k = J a_k
    a = np.stack([np.linalg.lstsq(J[i], Vn[i].T, rcond=None)[0].T for i in range(m)])
    resid = np.max(np.abs(np.einsum("mhl,mkl->mkh", J, a) - Vn))
    om_L = Om * np.linalg.det(a.transpose(0, 2, 1))
    out: dict[str, Any] = dict(n_quad=m, tangent_resid=float(resid), int_omega=complex(np.sum(w * om_L)), int_abs_omega=float(np.sum(w * np.abs(om_L))))
    g_fs = pullback(fq.fs_G(Zn, np.array([1.0])), J)
    metrics = {"fs": g_fs}
    if model is not None:
        Zt, Jt = torch.from_numpy(Zn), torch.from_numpy(J)
        metrics["cy"] = np.concatenate([
            model.metric_pullback(Zt[s : s + 2000], Jt[s : s + 2000], torch.from_numpy(g_fs[s : s + 2000]), create_graph=False).detach().numpy()
            for s in range(0, m, 2000)
        ])
    for name, g in metrics.items():
        h = np.einsum("mki,mij,mlj->mkl", a, g, a.conj())
        vol = np.sqrt(np.maximum(np.linalg.det(h.real), 0.0))
        lag = np.max(np.abs(h.imag)) / np.max(np.abs(h.real))
        out[f"vol_{name}"] = float(np.sum(w * vol))
        out[f"lagrangian_resid_{name}"] = float(lag)
        out[f"omega_norm_on_L_{name}"] = (np.abs(Om) ** 2 / np.real(np.linalg.det(g))).tolist()[:: max(m // 200, 1)]
    return out


def omega_rms(fq: Any, model: PhiNetworkMetric | None, n_samples: int, seed: int) -> dict[str, float]:
    """``<|Omega|_g^2>`` over ``X`` (``g``-volume average) for the FS and learned metrics."""
    pts = make_points(fq, "auto", n_samples, np.random.default_rng(seed))
    g_fs = pullback(fq.fs_G(pts["Z"], np.array([1.0])), pts["J"])
    gs = {"fs": g_fs}
    if model is not None:
        Zt, Jt = torch.from_numpy(pts["Z"]), torch.from_numpy(pts["J"])
        gs["cy"] = np.concatenate([
            model.metric_pullback(Zt[s : s + 2000], Jt[s : s + 2000], torch.from_numpy(g_fs[s : s + 2000]), create_graph=False).detach().numpy()
            for s in range(0, len(Zt), 2000)
        ])
    out = {}
    for name, g in gs.items():
        eta = np.real(np.linalg.det(g)) * pts["dpb2"]  # = 1 / |Omega|_g^2 pointwise
        out[name] = float(np.sum(pts["w"]) / np.sum(pts["w"] * eta))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psi", type=float, nargs="+", default=[1.1, 1.05, 1.02, 1.01, 1.005, 1.002, 1.001])
    ap.add_argument("--models", type=Path, default=ROOT / "data/models/conifold")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-chi", type=int, default=28, help="Gauss-Legendre nodes per polar angle (2x for the azimuth)")
    ap.add_argument("--x-samples", type=int, default=8000, help="Crofton lines (5 points each) for <|Omega|^2>_X")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/conifold/sphere_volume.json")
    args = ap.parse_args()
    if args.quick:
        args.psi, args.n_chi, args.x_samples = args.psi[:2], 10, 600
    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    rows = []
    for k, psi in enumerate(args.psi):
        fq = fermat_quintic(psi)
        path = args.models / f"conifold_psi{psi}.pt"
        model = None
        if path.exists():
            model = PhiNetworkMetric(fq, hidden=args.hidden, depth=args.depth, features=ThroatFeatureMap(fq))
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model.eval()
        si = sphere_integrals(fq, psi, model, args.n_chi)
        si_c = sphere_integrals(fq, psi, None, max(args.n_chi * 2 // 3, 6))  # quadrature convergence (FS volume, Omega)
        rms = omega_rms(fq, model, args.x_samples, seed=100 + k)
        F0 = complex(np.ravel(dwork_periods(psi)["F0"])[0])
        row: dict[str, Any] = dict(
            psi=psi,
            psi_minus_one=psi - 1.0,
            has_model=model is not None,
            int_omega_abs=abs(si["int_omega"]),
            int_omega_phase_coherence=abs(si["int_omega"]) / si["int_abs_omega"],
            period_ratio=abs(5.0 * psi * si["int_omega"]) / abs(F0),
            F0_abs=abs(F0),
            quadrature_rel_change_vol_fs=abs(si["vol_fs"] - si_c["vol_fs"]) / si["vol_fs"],
            quadrature_rel_change_omega=abs(abs(si["int_omega"]) - abs(si_c["int_omega"])) / abs(si["int_omega"]),
            tangent_resid=si["tangent_resid"],
        )
        for name in ("fs", "cy"):
            if f"vol_{name}" not in si:
                continue
            cal = abs(si["int_omega"]) / np.sqrt(rms[name])
            row[f"vol_{name}"] = si[f"vol_{name}"]
            row[f"vol_calibrated_{name}"] = float(cal)
            row[f"R_{name}"] = float(si[f"vol_{name}"] / cal)
            row[f"lagrangian_resid_{name}"] = si[f"lagrangian_resid_{name}"]
            row[f"omega_norm_on_L_over_rms_{name}"] = (np.asarray(si[f"omega_norm_on_L_{name}"]) / rms[name]).tolist()
        rows.append(row)
        log(
            t0,
            f"psi={psi}: |5 psi int Omega|/|F0| = {row['period_ratio']:.6f}, phase coherence {row['int_omega_phase_coherence']:.6f}, "
            f"R_FS = {row['R_fs']:.4f}" + (f", R_CY = {row['R_cy']:.4f}" if "R_cy" in row else "")
            + f", Lagrangian resid FS {row['lagrangian_resid_fs']:.1e}" + (f" CY {row['lagrangian_resid_cy']:.1e}" if "R_cy" in row else "")
            + f", quadrature {row['quadrature_rel_change_vol_fs']:.1e}",
        )
    out = dict(config={k: (_portable(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, rows=rows,
               time_total=time.perf_counter() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(t0, f"wrote {args.out}")


if __name__ == "__main__":
    main()
