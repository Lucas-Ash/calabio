"""Monge-Ampere L-BFGS optimizer, metric diagnostics, and metric export (CPU/GPU)."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch

from calabio.core.device import DeviceContext
from calabio.core.linalg3 import (
    det3x3_hermitian,
    eigvalsh3x3,
    geodesic_distance3x3,
)
from calabio.core.monomials_torch import fs_G_torch, pullback_torch
from calabio.geometry.cicy import CICY
from .ansatz import Ansatz, MetricDataset, MetricModel, alg_G_factor, eta_of


def diagnostics(
    model: MetricModel,
    data: MetricDataset,
    t: Sequence[float],
    cy: CICY,
) -> dict[str, float]:
    """Compute held-out Ricci-flatness and geometric diagnostics on ``data.device``.

    Returns ``sigma``, ``sigma_FS``, ``volume_mc``, ``volume_exact``,
    ``delta`` (deformation vs FS_t), ``min_eig_ratio``, and ``theta``.
    """
    if model.device != data.device:
        model = model.to(data.device)
    etas, vols, dels, etafs, mineig, ws = [], [], [], [], [], []
    with torch.no_grad():
        As = model.As()
        for ch in data.iter_chunks():
            e, g = eta_of(model.G(ch, t, As=As), ch)
            gfs = pullback_torch(fs_G_torch(ch["Z_t"], cy.blocks, t), ch["J"])
            efs = det3x3_hermitian(gfs) * ch["dpb2"]
            ev = eigvalsh3x3(g)
            etas.append(e)
            etafs.append(efs)
            vols.append(det3x3_hermitian(g) / ch["Drho"])
            dels.append(geodesic_distance3x3(gfs, g))
            mineig.append(ev[:, 0] / ev[:, -1])
            ws.append(ch["w"])
    w = torch.cat(ws)
    w_sum = w.sum()
    sig = lambda e: float(
        (w * (e / ((w * e).sum() / w_sum) - 1.0).abs()).sum() / w_sum
    )
    return dict(
        sigma=sig(torch.cat(etas)),
        sigma_FS=sig(torch.cat(etafs)),
        volume_mc=float(data.rho_degree * torch.cat(vols).mean()),
        volume_exact=float(cy.kappa(np.array(t))),
        delta=float((w * torch.cat(dels)).sum() / w_sum),
        min_eig_ratio=float(torch.cat(mineig).min()),
        theta=float(model.theta().detach()),
    )


def optimize(
    model: MetricModel,
    train: MetricDataset,
    test: MetricDataset,
    t: Sequence[float],
    cy: CICY,
    max_iter: int = 120,
    log_every: int = 10,
    verbose: bool = True,
) -> list[dict[str, float | int]]:
    """Minimize ``L_MA = <(eta / <eta> - 1)^2>_Omega`` using strong-Wolfe L-BFGS on ``train.device``."""
    if model.device != train.device:
        model.to(train.device)
    params = list(model.parameters())
    opt = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=log_every,
        history_size=50,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
    )
    W = torch.tensor(train.W, dtype=torch.float64, device=train.device)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        with torch.no_grad():
            As = model.As()
            A1 = torch.zeros((), dtype=torch.float64, device=train.device)
            A2 = torch.zeros((), dtype=torch.float64, device=train.device)
            for ch in train.iter_chunks():
                e, _ = eta_of(model.G(ch, t, As=As), ch)
                A1 = A1 + (ch["w"] * e).sum()
                A2 = A2 + (ch["w"] * e**2).sum()
        c2 = W / (A1**2)
        c1 = 2.0 * W * A2 / (A1**3)
        for ch in train.iter_chunks():
            e, _ = eta_of(model.G(ch, t), ch)
            sur = c2 * (ch["w"] * e**2).sum() - c1 * (ch["w"] * e).sum()
            sur.backward()
        return W * A2 / (A1**2) - 1.0

    def test_sigma() -> float:
        with torch.no_grad():
            As = model.As()
            es, ws = [], []
            for ch in test.iter_chunks():
                es.append(eta_of(model.G(ch, t, As=As), ch)[0])
                ws.append(ch["w"])
            w = torch.cat(ws)
            e = torch.cat(es)
            w_sum = w.sum()
            e = e / ((w * e).sum() / w_sum)
            return float((w * (e - 1.0).abs()).sum() / w_sum)

    hist: list[dict[str, float | int]] = [dict(it=0, sigma_test=test_sigma())]
    t0 = time.time()
    n_outer = max(1, max_iter // log_every) if max_iter > 0 else 0
    for outer in range(n_outer):
        opt.step(closure)
        hist.append(
            dict(
                it=(outer + 1) * log_every,
                sigma_test=test_sigma(),
                time=time.time() - t0,
            )
        )
        if verbose:
            print(
                f"      it {hist[-1]['it']:4d} sigma_test={hist[-1]['sigma_test']:.3e} "
                f"theta={float(model.theta().detach()):.3f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        if len(hist) > 3 and hist[-1]["sigma_test"] > 0.99 * hist[-3]["sigma_test"]:
            break
    return hist


def export_metric(
    model: MetricModel,
    ans: Ansatz,
    t: Sequence[float],
    pts: dict[str, np.ndarray],
    chunk: int = 6000,
    *,
    ctx: DeviceContext | None = None,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Evaluate the fitted Ricci-flat pullback metric ``g (n, 3, 3)`` on a point set (CPU or GPU)."""
    if ctx is not None:
        dev = ctx.device
    elif device is not None:
        dev = DeviceContext.create(device=device).device
    else:
        dev = model.device
    if model.device != dev:
        model = model.to(dev)

    out = []
    with torch.no_grad():
        As = model.As()
        cs = ans.coeffs(t, model.theta())
        n = len(pts["w"])
        for a in range(0, n, chunk):
            Z_t = torch.from_numpy(pts["Z"][a : a + chunk]).to(
                device=dev, dtype=torch.complex128
            )
            J_t = torch.from_numpy(pts["J"][a : a + chunk]).to(
                device=dev, dtype=torch.complex128
            )
            G: torch.Tensor | int = 0
            for c, A, p in zip(cs, As, ans.pieces):
                S, Dt = p.eval_torch(Z_t)
                G = G + c * alg_G_factor(A, S, Dt)
            g_ch = pullback_torch(G, J_t)  # type: ignore[arg-type]
            out.append(g_ch.cpu().numpy())
    return np.concatenate(out)
