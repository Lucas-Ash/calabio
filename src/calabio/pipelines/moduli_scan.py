"""Phase 7: moduli scans of KK scales and physical Yukawas with continuous error bands.

For every moduli point ``p`` of a :class:`~calabio.metrics.amortized.ModuliFamily` the scan

1. evaluates a metric ``g(z; p)`` on a fixed (CRN) integration cloud — typically the amortized
   :class:`~calabio.metrics.amortized.ConditionalPhiNetworkMetric`, optionally after few-step
   test-time adaptation, or any user callable;
2. computes the volume-normalized scalar Laplacian spectrum and the KK scale
   ``m_hat = sqrt(lambda_1)`` (``Vol = 1`` units) with a **delete-one-block jackknife** error built
   from exact block decompositions of the Galerkin matrices ``E = sum_b (W_b / W) E_b``;
3. (tetraquadric line-bundle model) solves HYM for ``L_1, L_2, L_3``, projects the ambient zero
   modes onto harmonic representatives, and returns the canonically normalized physical Yukawa
   singular values ``sigma_i(Y)`` with batch Monte Carlo errors.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np

from calabio.bases.tensor import TensorBasis
from calabio.bundles.yukawas import field_metric, holomorphic_yukawa, physical_yukawa, yukawa_invariants
from calabio.bundles.zero_modes import MODEL, ambient_zero_modes, apply_projection, harmonic_projection
from calabio.operators.background import Geometry
from calabio.operators.hym import hym_solve
from calabio.operators.laplacian import eval_function, laplacian_matrices, spectrum


def _subset(pts: dict[str, Any], sel: slice) -> dict[str, Any]:
    return {k: (v[sel] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(pts["w"]) else v) for k, v in pts.items()}


def kk_spectrum_jackknife(
    cy: Any,
    pts: dict[str, Any],
    g: np.ndarray,
    t: Sequence[float],
    *,
    J: int = 2,
    n_blocks: int = 5,
    n_levels: int = 12,
    device: str | None = None,
) -> dict[str, Any]:
    """Volume-normalized Laplacian spectrum with delete-one-block jackknife errors.

    The full-sample Galerkin matrices are assembled exactly from per-block matrices,
    ``E = sum_b (W_b / W) E_b`` with ``W_b = sum_{i in b} w_i eta_i``, so the full estimate and
    the leave-one-out replicates ``E_{-b} = (W E - W_b E_b) / (W - W_b)`` cost a single pass.
    """
    n = len(pts["w"])
    basis = TensorBasis(cy, [0] * cy.F, J)
    Es, Os, Ws = [], [], []
    for b in range(n_blocks):
        sl = slice(b * n // n_blocks, (b + 1) * n // n_blocks)
        sub = _subset(pts, sl)
        geo_b = Geometry(cy, sub, g[sl], t, device=device)
        E_b, O_b = laplacian_matrices(geo_b, basis)
        detg = np.real(np.linalg.det(geo_b.g))
        Ws.append(float(np.sum(sub["w"] * detg * sub["dpb2"])))
        Es.append(E_b)
        Os.append(O_b)
    W = float(sum(Ws))
    E = sum(Wb * Eb for Wb, Eb in zip(Ws, Es)) / W
    O = sum(Wb * Ob for Wb, Ob in zip(Ws, Os)) / W
    lam, _, _ = spectrum(E, O)
    lam = np.sort(lam)
    reps = []
    for b in range(n_blocks):
        Eb = (W * E - Ws[b] * Es[b]) / (W - Ws[b])
        Ob = (W * O - Ws[b] * Os[b]) / (W - Ws[b])
        reps.append(np.sort(spectrum(Eb, Ob)[0])[: n_levels + 1])
    reps_arr = np.stack(reps)
    jk_err = np.sqrt((n_blocks - 1) / n_blocks * np.sum((reps_arr - reps_arr.mean(0)) ** 2, axis=0))
    # lambda_0 = 0 is the constant mode
    return dict(
        eigenvalues=lam[: n_levels + 1],
        eigenvalue_errors=jk_err,
        lambda1=float(lam[1]),
        lambda1_err=float(jk_err[1]),
        m_hat=float(np.sqrt(lam[1])),
        m_hat_err=float(0.5 * jk_err[1] / np.sqrt(lam[1])),
        basis_dim=int(basis.B),
    )


def tetraquadric_yukawa_point(
    cy: Any,
    pts: dict[str, Any],
    g: np.ndarray,
    t: Sequence[float],
    *,
    Jhym: int = 2,
    Js: int = 1,
    batches: int = 4,
    l3_rep: str = "default",
    device: str | None = None,
) -> dict[str, Any]:
    """HYM + harmonic zero modes + physical Yukawa singular values (with batch errors) at one point.

    Requires ``pts["omega123"]`` (sample with ``holomorphic=True``). ``l3_rep`` selects the
    ambient Koszul representative of ``H^1(X, L_3)``: ``"default"`` (``mu(x_0) kappa(x_3)``),
    ``"alt"`` (``mu(x_3) kappa(x_0)``, differing by a ``dbar``-exact form and equal to the image of
    the default one under the ``(P^1_0 <-> P^1_3)(P^1_1 <-> P^1_2)`` factor swap) or ``"symmetric"``
    (their average: same cohomology class, swap-equivariant).
    """
    geo = Geometry(cy, pts, g, t, device=device)
    n = geo.n
    hb = TensorBasis(cy, [0] * cy.F, Jhym)
    E, O = laplacian_matrices(geo, hb)
    psis, slopes = [], []
    for d in MODEL:
        x, c = hym_solve(geo, hb, E, O, d)
        psis.append(eval_function(geo, hb, x))
        slopes.append(float(c))
    nu0 = ambient_zero_modes(cy, geo.Z, geo.J)
    if l3_rep != "default":
        alt = ambient_zero_modes(cy, geo.Z, geo.J, alt=True)[2]
        if l3_rep == "alt":
            nu0[2] = alt
        elif l3_rep == "symmetric":
            nu0[2] = 0.5 * (nu0[2] + alt)
        else:
            raise ValueError(f"Unknown l3_rep '{l3_rep}'")
    nus = []
    for k, d in enumerate(MODEL):
        basis, x = harmonic_projection(geo, d, nu0[k], psis[k], Js)
        nus.append(apply_projection(geo, basis, x, nu0[k]))
    lam = holomorphic_yukawa(geo, nu0)
    Gs = [field_metric(geo, nu, d, ps) for nu, d, ps in zip(nus, MODEL, psis)]
    Y = physical_yukawa(lam, Gs)
    sv = yukawa_invariants(Y)
    sv_b = []
    for b in range(batches):
        sl = slice(b * n // batches, (b + 1) * n // batches)
        lb = holomorphic_yukawa(geo, nu0, sl)
        Gb = [field_metric(geo, nu, d, ps, sl) for nu, d, ps in zip(nus, MODEL, psis)]
        sv_b.append(yukawa_invariants(physical_yukawa(lb, Gb)))
    err = np.std(np.stack(sv_b), 0, ddof=1) / np.sqrt(batches)
    return dict(
        Y=Y,
        lambda_holo=lam,
        field_metric_eigs=[np.linalg.eigvalsh(G) for G in Gs],
        Y_singular_values=sv,
        Y_sv_err=err,
        hym_slope_constants=slopes,
    )


def run_moduli_scan(
    family: Any,
    params: Sequence[Sequence[float]] | np.ndarray,
    metric_fn: Callable[[np.ndarray, dict[str, Any]], np.ndarray],
    pts_fn: Callable[[np.ndarray], dict[str, Any]],
    *,
    Jlap: int = 2,
    n_blocks: int = 5,
    yukawas: bool = True,
    Jhym: int = 2,
    Js: int = 1,
    batches: int = 4,
    l3_rep: str = "default",
    volume_fn: Callable[[np.ndarray], float] | None = None,
    device: str | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Scan KK scale and (optionally) tetraquadric physical Yukawas over moduli ``params``.

    Parameters
    ----------
    metric_fn : callable
        ``(p, pts) -> g (n, 3, 3)`` metric on the cloud at moduli ``p``.
    pts_fn : callable
        ``p -> pts`` integration cloud on ``X(p)`` (keep it CRN/fixed for smooth curves).
    volume_fn : callable, optional
        ``p -> V`` physical volume (``l^6`` units) to also report dimensionful ``M_KK = m_hat V^{-1/6}``;
        defaults to the exact intersection volume ``kappa(t) / 6``.

    Returns arrays ``params, m_hat, m_hat_err, M_KK, M_KK_err, lambda_levels`` and, when
    ``yukawas``, ``Y_sv (P, h)``, ``Y_sv_err`` plus per-point records.
    """
    from calabio.pheno.observables import kk_mass_scale

    P = np.atleast_2d(np.asarray(params, dtype=float))
    if P.shape[0] == 1 and P.shape[1] > 1 and family.param_dim == 1:
        P = P.T
    recs = []
    t0 = time.perf_counter()
    for p in P:
        cy = family.cy(p)
        t = np.asarray(family.kahler(p), dtype=float)
        pts = pts_fn(p)
        g = metric_fn(p, pts)
        kk = kk_spectrum_jackknife(cy, pts, g, t, J=Jlap, n_blocks=n_blocks, device=device)
        vol = float(volume_fn(p)) if volume_fn is not None else float(cy.kappa(t)) / 6.0
        kk.update(kk_mass_scale(kk["lambda1"], vol, lambda1_err=kk["lambda1_err"]))
        kk["volume"] = vol
        rec: dict[str, Any] = dict(p=p.tolist(), t=t.tolist(), kk=kk)
        if yukawas:
            rec["yukawa"] = tetraquadric_yukawa_point(cy, pts, g, t, Jhym=Jhym, Js=Js, batches=batches, l3_rep=l3_rep, device=device)
        recs.append(rec)
        if verbose:
            msg = f"  [scan p={np.round(p, 4).tolist()}] m_hat={kk['m_hat']:.4f}+-{kk['m_hat_err']:.4f}"
            if yukawas:
                msg += f" sv(Y)={np.round(rec['yukawa']['Y_singular_values'], 4).tolist()}"
            print(msg + f" ({time.perf_counter() - t0:.1f}s)", flush=True)

    out: dict[str, Any] = dict(
        params=P,
        m_hat=np.array([r["kk"]["m_hat"] for r in recs]),
        m_hat_err=np.array([r["kk"]["m_hat_err"] for r in recs]),
        M_KK=np.array([r["kk"]["M_KK"] for r in recs]),
        M_KK_err=np.array([r["kk"].get("M_KK_err", np.nan) for r in recs]),
        lambda_levels=np.stack([r["kk"]["eigenvalues"] for r in recs]),
        records=recs,
    )
    if yukawas:
        out["Y_sv"] = np.stack([r["yukawa"]["Y_singular_values"] for r in recs])
        out["Y_sv_err"] = np.stack([r["yukawa"]["Y_sv_err"] for r in recs])
    return out
