"""Headrick-Nassar optimal single-log algebraic Kahler potentials ``K = (1/k) log(s^dag H s)``.

Promoted from ``scripts/benchmark_literature.py`` so that the literature benchmark suite
(:mod:`calabio.benchmarks`) and user code share one implementation. For a degree-``k``
whitened section basis ``s`` (:class:`~calabio.metrics.ansatz.Piece`) this:

1. computes Donaldson's balanced matrix ``H_bal`` with the T-operator, then
2. minimizes the Headrick-Nassar energy ``E = <(eta / <eta> - 1)^2>_Omega`` over Hermitian
   ``H = L L^dagger`` (Cholesky parameterization, ``fp64`` L-BFGS with strong Wolfe line search),
   starting from ``H_bal``. No discrete symmetry of the manifold is assumed.

Both the ``L^1`` Monge-Ampere measure ``sigma`` and ``E`` are reported on held-out points.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch

from calabio.geometry.cicy import CICY
from .ansatz import Piece, alg_G
from .trainer import donaldson_t_operator


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _prepare_sections(
    piece: Piece, pts: dict[str, np.ndarray], device: torch.device, chunk: int = 2048
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Z_t = torch.as_tensor(pts["Z"], dtype=torch.complex128, device=device)
    J_t = torch.as_tensor(pts["J"], dtype=torch.complex128, device=device)
    S_list, Dt_list = [], []
    with torch.no_grad():
        for i in range(0, len(Z_t), chunk):
            S, dS = piece.eval_torch(Z_t[i : i + chunk])
            S_list.append(S)
            Dt_list.append(torch.einsum("bdm,bdk->bkm", dS, J_t[i : i + chunk]))
    return (
        torch.cat(S_list, dim=0),
        torch.cat(Dt_list, dim=0),
        torch.as_tensor(pts["dpb2"], dtype=torch.float64, device=device),
        torch.as_tensor(pts["w"], dtype=torch.float64, device=device),
    )


def _sigma_and_energy(
    H: torch.Tensor,
    k: int,
    S: torch.Tensor,
    Dt: torch.Tensor,
    dpb2: torch.Tensor,
    w: torch.Tensor,
    chunk: int = 4096,
) -> tuple[float, float]:
    wn = w / w.sum()
    etas = []
    for i in range(0, len(S), chunk):
        G = alg_G(H, S[i : i + chunk], Dt[i : i + chunk]) / float(k)
        etas.append(torch.linalg.det(G).real.clamp_min(1e-30) * dpb2[i : i + chunk])
    eta = torch.cat(etas)
    ratio = eta / torch.sum(wn * eta)
    return float(torch.sum(wn * torch.abs(ratio - 1.0))), float(torch.sum(wn * (ratio - 1.0) ** 2))


def fit_optimal_algebraic_metric(
    cy: CICY,
    k: int,
    pts_train: dict[str, np.ndarray],
    pts_test: dict[str, np.ndarray],
    *,
    device: str | torch.device = "cpu",
    donaldson_iters: int = 20,
    lbfgs_steps: int = 150,
) -> tuple[dict[str, Any], Piece, np.ndarray]:
    """Fit the Headrick-Nassar optimal degree-``k`` algebraic metric (multidegree ``(k, ..., k)``).

    Returns ``(record, piece, H_opt)`` where ``record`` holds the Donaldson-balanced and the
    energy-optimal held-out ``sigma`` / ``E`` (and timings), ``piece`` is the whitened section
    basis and ``H_opt`` the optimal Hermitian matrix (use :func:`algebraic_metric_fn` to wrap
    it as a ``metric_fn(Z, J)`` for :func:`calabio.metrics.verify_metric`).
    """
    dev = torch.device(device)
    t0 = time.perf_counter()
    piece = Piece(cy, [k] * cy.F, pts_train)
    m = int(piece.V.shape[1])

    S_tr, Dt_tr, dpb2_tr, w_tr = _prepare_sections(piece, pts_train, dev)
    S_te, Dt_te, dpb2_te, w_te = _prepare_sections(piece, pts_test, dev)
    w_tr_n = w_tr / w_tr.sum()

    _sync(dev)
    t_don0 = time.perf_counter()
    H_bal = torch.as_tensor(
        donaldson_t_operator(piece, pts_train, n_iter=donaldson_iters, device=dev),
        dtype=torch.complex128,
        device=dev,
    )
    _sync(dev)
    t_don = time.perf_counter() - t_don0
    with torch.no_grad():
        sig_bal, E_bal = _sigma_and_energy(H_bal, k, S_te, Dt_te, dpb2_te, w_te)

    # Cholesky parameterization H = L L^dag, initialized from the balanced metric.
    H_sym = 0.5 * (H_bal + H_bal.conj().T)
    ev, U = torch.linalg.eigh(H_sym)
    L0 = torch.linalg.cholesky((U * ev.clamp_min(1e-6)) @ U.conj().T)
    L0 = L0 / L0[0, 0].real.clamp_min(1e-8)
    ti, tj = torch.tril_indices(m, m, device=dev)
    strict = ti > tj
    diag = torch.arange(m, device=dev)
    p_diag = torch.nn.Parameter(torch.log(L0[diag, diag].real.clamp_min(1e-8)).clone())
    p_re = torch.nn.Parameter(L0[ti[strict], tj[strict]].real.clone())
    p_im = torch.nn.Parameter(L0[ti[strict], tj[strict]].imag.clone())

    def build_H() -> torch.Tensor:
        L = torch.zeros((m, m), dtype=torch.complex128, device=dev)
        L[diag, diag] = torch.exp(p_diag.clamp(-10.0, 10.0)).to(torch.complex128)
        L[ti[strict], tj[strict]] = torch.complex(p_re, p_im)
        return L @ L.conj().T

    opt = torch.optim.LBFGS(
        [p_diag, p_re, p_im],
        lr=1.0,
        max_iter=max(int(lbfgs_steps), 1),
        history_size=min(50, max(20, int(lbfgs_steps) // 2)),
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-11,
        tolerance_change=1e-14,
    )

    def closure() -> torch.Tensor:
        opt.zero_grad()
        H = build_H()
        etas = []
        for i in range(0, len(S_tr), 4096):
            G = alg_G(H, S_tr[i : i + 4096], Dt_tr[i : i + 4096]) / float(k)
            etas.append(torch.linalg.det(G).real * dpb2_tr[i : i + 4096])
        eta = torch.cat(etas)
        if not bool(torch.all(eta > 0)):
            return torch.tensor(1e6, dtype=torch.float64, device=dev, requires_grad=True)
        ratio = eta / torch.sum(w_tr_n * eta)
        loss = torch.sum(w_tr_n * (ratio - 1.0) ** 2)
        loss.backward()
        return loss

    _sync(dev)
    t_opt0 = time.perf_counter()
    if k > 1 and lbfgs_steps > 0:
        opt.step(closure)
    _sync(dev)
    t_opt = time.perf_counter() - t_opt0

    with torch.no_grad():
        H_opt = build_H()
        sig_tr, E_tr = _sigma_and_energy(H_opt, k, S_tr, Dt_tr, dpb2_tr, w_tr)
        sig_te, E_te = _sigma_and_energy(H_opt, k, S_te, Dt_te, dpb2_te, w_te)

    record = {
        "k": int(k),
        "n_sections": m,
        "n_real_params": m * m,
        "n_train": int(len(pts_train["w"])),
        "n_test": int(len(pts_test["w"])),
        "donaldson": {
            "n_iter": int(donaldson_iters),
            "time_s": round(t_don, 3),
            "sigma_test": sig_bal,
            "E_test": E_bal,
            "log10_E_test": math.log10(max(E_bal, 1e-30)),
        },
        "optimal_algebraic": {
            "lbfgs_steps": int(lbfgs_steps) if k > 1 else 0,
            "time_s": round(t_opt, 3),
            "total_time_s": round(time.perf_counter() - t0, 3),
            "sigma_train": sig_tr,
            "sigma_test": sig_te,
            "E_train": E_tr,
            "E_test": E_te,
            "log10_E_test": math.log10(max(E_te, 1e-30)),
        },
    }
    return record, piece, H_opt.cpu().numpy()


def algebraic_metric_fn(
    piece: Piece, H: np.ndarray, k: int, *, device: str | torch.device = "cpu", chunk: int = 1024
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Wrap ``g = (1/k) d dbar log(s^dag H s)`` pulled back by ``J`` as ``metric_fn(Z, J) -> (n, 3, 3)``."""
    dev = torch.device(device)
    H_t = torch.as_tensor(H, dtype=torch.complex128, device=dev)

    def metric_fn(Z: np.ndarray, J: np.ndarray) -> np.ndarray:
        out = np.empty((len(Z), 3, 3), dtype=np.complex128)
        with torch.no_grad():
            for i in range(0, len(Z), chunk):
                Zb = torch.as_tensor(Z[i : i + chunk], dtype=torch.complex128, device=dev)
                Jb = torch.as_tensor(J[i : i + chunk], dtype=torch.complex128, device=dev)
                S, dS = piece.eval_torch(Zb)
                Dt = torch.einsum("bdm,bdk->bkm", dS, Jb)
                out[i : i + chunk] = (alg_G(H_t, S, Dt) / float(k)).cpu().numpy()
        return out

    return metric_fn
