"""Two-stage GPU metric trainer (AdamW -> float64 L-BFGS), Donaldson T-operator init, and export."""
from __future__ import annotations

import time
from typing import Any, Literal, Sequence

import numpy as np
import torch

from calabio.core.device import resolve_device
from calabio.core.linalg3 import (
    det3x3_hermitian,
    eigvalsh3x3,
    geodesic_distance3x3,
)
from calabio.geometry.cicy import CICY, pullback
from calabio.geometry.toric import ToricCY
from .ansatz import MetricModel, Piece
from .neural import DirectMetric, HybridMetric, PhiNetworkMetric

LossKind = Literal["l2", "log", "huber"]


# ----------------------------------------------------------------------------
# Donaldson Balanced-Metric T-Operator Initialization (Algebraic Kähler Ansatz)
# ----------------------------------------------------------------------------


def donaldson_t_operator(
    piece: Piece,
    pts: dict[str, np.ndarray],
    n_iter: int = 8,
    *,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Compute Donaldson's balanced Hermitian matrix ``H (N, N)`` for a single :class:`Piece`.

    Iterates the T-operator fixed point
        ``T(H) = (N / W) sum_p w_p * s(p) s(p)^dagger / (s(p)^T H conj(s(p)))``,
        ``H <- (T(H)^{-1})^T``,
    on CPU or CUDA in ``complex128``.
    """
    dev = resolve_device(device)
    N = piece.N
    S_np, _ = piece.eval(pts["Z"])
    S = torch.from_numpy(S_np).to(device=dev, dtype=torch.complex128)  # (n, N)
    w = torch.from_numpy(np.asarray(pts["w"], dtype=np.float64)).to(device=dev)
    W = w.sum()
    H = torch.eye(N, device=dev, dtype=torch.complex128)

    with torch.no_grad():
        for _ in range(n_iter):
            HSb = S.conj() @ H.T  # (n, N)
            phi = (S * HSb).sum(dim=1).real.clamp(min=1e-300)  # (n,)
            wt = (w / phi) * (N / W)
            # T_{ij} = sum_p wt_p * S_{pi} * conj(S_{pj}) -> S.T @ (wt[:, None] * S.conj())
            T = S.T @ (wt[:, None] * S.conj())
            # Symmetrize for numerical Hermiticity
            T = 0.5 * (T + T.conj().T)
            H = torch.linalg.inv(T).T
            H = 0.5 * (H + H.conj().T)
            # Normalize trace(H) = N so scale stays O(1)
            H = H * (N / H.diagonal().real.sum())
    return H.cpu().numpy()


def donaldson_init_model(
    model: MetricModel,
    pts: dict[str, np.ndarray],
    n_iter: int = 8,
    *,
    device: str | torch.device | None = None,
) -> MetricModel:
    """Warm-start all Hermitian blocks ``H_k = A_k A_k^dagger`` of ``MetricModel`` via Donaldson's T-operator."""
    dev = model.device if device is None else resolve_device(device)
    with torch.no_grad():
        for idx, piece in enumerate(model.ans.pieces):
            H_bal = donaldson_t_operator(piece, pts, n_iter=n_iter, device=dev)
            L = np.linalg.cholesky(H_bal)
            model.Ar[idx].copy_(torch.from_numpy(L.real).to(device=model.device, dtype=torch.float64))
            model.Ai[idx].copy_(torch.from_numpy(L.imag).to(device=model.device, dtype=torch.float64))
    return model


# ----------------------------------------------------------------------------
# Dataset & Loss Functions for Neural / Hybrid Ricci-Flat Metric Training
# ----------------------------------------------------------------------------


class NeuralMetricDataset:
    """Precomputed ``(Z, J, g_ref, dpb2, w, Drho)`` point set on CPU/GPU for CICY or ToricCY."""

    def __init__(
        self,
        cy: CICY | ToricCY,
        pts: dict[str, np.ndarray],
        t: Sequence[float] | np.ndarray,
        *,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = resolve_device(device)
        self.t = [float(x) for x in t]
        self.n = len(pts["w"])
        self.rho_degree = float(pts.get("rho_degree", 1.0))

        # Reference ambient Kahler metric pulled back to X: fs_G for CICY, glsm_G for ToricCY
        g_ref_np = pullback(cy.fs_G(pts["Z"], np.asarray(t, dtype=float)), pts["J"])

        self.Z = torch.from_numpy(pts["Z"]).to(device=self.device, dtype=torch.complex128)
        self.J = torch.from_numpy(pts["J"]).to(device=self.device, dtype=torch.complex128)
        self.g_ref = torch.from_numpy(g_ref_np).to(device=self.device, dtype=torch.complex128)
        self.dpb2 = torch.from_numpy(pts["dpb2"]).to(device=self.device, dtype=torch.float64)
        self.w = torch.from_numpy(pts["w"]).to(device=self.device, dtype=torch.float64)
        self.Drho = torch.from_numpy(pts["Drho"]).to(device=self.device, dtype=torch.float64)
        self.W = float(self.w.sum().item())


def _ma_loss_and_barrier(
    g: torch.Tensor,
    dpb2: torch.Tensor,
    w: torch.Tensor,
    *,
    loss_kind: LossKind = "l2",
    eig_floor: float = 1e-4,
    barrier_weight: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scale-invariant Monge-Ampere loss plus smooth positive-definiteness barrier."""
    ev = eigvalsh3x3(g)  # (n, 3) real sorted ascending
    min_ev = ev[:, 0]
    # Smooth penalty if any eigenvalue dips below eig_floor (keeps PhiNetworkMetric strictly HPD!)
    viol = torch.relu(eig_floor - min_ev)
    barrier = barrier_weight * (viol**2).mean()

    det_g = det3x3_hermitian(g)
    eta = det_g * dpb2
    w_sum = w.sum()
    # Clamp only for log-loss safety when barrier is active
    if loss_kind == "log":
        eta_pos = torch.clamp(eta, min=1e-12)
        log_eta = torch.log(eta_pos)
        mean_log = (w * log_eta).sum() / w_sum
        ma = (w * (log_eta - mean_log) ** 2).sum() / w_sum
    else:
        eta_mean = (w * eta).sum() / w_sum
        ratio = eta / torch.clamp(eta_mean, min=1e-30) - 1.0
        if loss_kind == "l2":
            ma = (w * (ratio**2)).sum() / w_sum
        elif loss_kind == "huber":
            delta = 0.05
            ma = (w * (torch.sqrt(ratio**2 + delta**2) - delta)).sum() / w_sum
        else:
            raise ValueError(f"Unknown loss_kind '{loss_kind}'")
    return ma + barrier, eta


def neural_diagnostics(
    model: PhiNetworkMetric | DirectMetric | HybridMetric,
    data: NeuralMetricDataset,
    cy: CICY | ToricCY,
    chunk: int = 4096,
) -> dict[str, float]:
    """Evaluate held-out Ricci-flatness diagnostics for a neural or hybrid metric model."""
    dev = data.device
    if model.device != dev:
        model = model.to(dev)
    etas, etafs, vols, dels, mineig, ws = [], [], [], [], [], []
    # Note: PhiNetworkMetric needs grad w.r.t. local dummy coords u, so enable grad locally
    # without building parameter graphs (create_graph=False).
    for a in range(0, data.n, chunk):
        sl = slice(a, min(a + chunk, data.n))
        Z_ch, J_ch, gref_ch = data.Z[sl], data.J[sl], data.g_ref[sl]
        if isinstance(model, HybridMetric):
            g = model.metric_pullback(Z_ch, J_ch, data.t, create_graph=False).detach()
        else:
            g = model.metric_pullback(Z_ch, J_ch, gref_ch, create_graph=False).detach()
        with torch.no_grad():
            e = det3x3_hermitian(g) * data.dpb2[sl]
            efs = det3x3_hermitian(gref_ch) * data.dpb2[sl]
            ev = eigvalsh3x3(g)
            etas.append(e)
            etafs.append(efs)
            vols.append(det3x3_hermitian(g) / data.Drho[sl])
            dels.append(geodesic_distance3x3(gref_ch, g))
            mineig.append(ev[:, 0] / torch.clamp(ev[:, -1], min=1e-300))
            ws.append(data.w[sl])

    w = torch.cat(ws)
    w_sum = w.sum()
    sig = lambda e: float((w * (e / ((w * e).sum() / w_sum) - 1.0).abs()).sum() / w_sum)
    return dict(
        sigma=sig(torch.cat(etas)),
        sigma_FS=sig(torch.cat(etafs)),
        volume_mc=float(data.rho_degree * torch.cat(vols).mean()),
        volume_exact=float(cy.kappa(np.asarray(data.t, dtype=float))),
        delta=float((w * torch.cat(dels)).sum() / w_sum),
        min_eig_ratio=float(torch.cat(mineig).min()),
    )


def export_neural_metric(
    model: PhiNetworkMetric | DirectMetric | HybridMetric,
    cy: CICY | ToricCY,
    t: Sequence[float] | np.ndarray,
    pts: dict[str, np.ndarray],
    chunk: int = 4096,
    *,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Evaluate any trained neural/hybrid metric on ``pts`` and return ``g (n, 3, 3)`` complex128."""
    dev = model.device if device is None else resolve_device(device)
    if model.device != dev:
        model = model.to(dev)
    t_arr = np.asarray(t, dtype=float)
    n = len(pts["w"])
    out = []
    for a in range(0, n, chunk):
        sl = slice(a, min(a + chunk, n))
        Z_ch = torch.from_numpy(pts["Z"][sl]).to(device=dev, dtype=torch.complex128)
        J_ch = torch.from_numpy(pts["J"][sl]).to(device=dev, dtype=torch.complex128)
        if isinstance(model, HybridMetric):
            g = model.metric_pullback(Z_ch, J_ch, t_arr, create_graph=False).detach()
        else:
            gref_np = pullback(cy.fs_G(pts["Z"][sl], t_arr), pts["J"][sl])
            gref_ch = torch.from_numpy(gref_np).to(device=dev, dtype=torch.complex128)
            g = model.metric_pullback(Z_ch, J_ch, gref_ch, create_graph=False).detach()
        out.append(g.cpu().numpy())
    return np.concatenate(out, axis=0)


def train_neural_metric(
    model: PhiNetworkMetric | DirectMetric | HybridMetric,
    train: NeuralMetricDataset,
    test: NeuralMetricDataset,
    cy: CICY | ToricCY,
    *,
    adam_epochs: int = 60,
    batch_size: int = 2048,
    lr: float = 3e-3,
    weight_decay: float = 0.0,
    adam_fp32: bool = True,
    lbfgs_steps: int = 60,
    lbfgs_log_every: int = 10,
    lbfgs_chunk: int = 4096,
    loss_kind: LossKind = "l2",
    seed: int = 0,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Two-stage GPU trainer: Stage 1 mini-batch AdamW (optional fp32) -> Stage 2 float64 L-BFGS.

    Parameters
    ----------
    adam_fp32 : bool, default True
        When True and targeting CUDA (or CPU), runs Stage 1 AdamW in ``float32`` for high GPU
        throughput, then automatically promotes parameters to ``float64`` for Stage 2 L-BFGS.
    """
    dev = train.device
    model.to(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    def _eval_sigma_test() -> float:
        d = neural_diagnostics(model, test, cy, chunk=lbfgs_chunk)
        return d["sigma"]

    t0 = time.perf_counter()
    hist: list[dict[str, Any]] = [
        dict(stage="init", step=0, sigma_test=_eval_sigma_test(), time=0.0)
    ]

    # ---------------- Stage 1: Mini-batch AdamW + CosineAnnealing ----------------
    if adam_epochs > 0:
        if adam_fp32 and not isinstance(model, HybridMetric):
            model.to(torch.float32)
        opt_adam = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_adam, T_max=max(adam_epochs, 1), eta_min=lr * 0.05
        )
        log_interval = max(1, adam_epochs // 6)
        n_tr = train.n
        for ep in range(1, adam_epochs + 1):
            perm = torch.randperm(n_tr, generator=gen, device=dev)
            last_loss = 0.0
            for a in range(0, n_tr, batch_size):
                idx = perm[a : a + batch_size]
                opt_adam.zero_grad()
                if isinstance(model, HybridMetric):
                    g = model.metric_pullback(train.Z[idx], train.J[idx], train.t, create_graph=True)
                else:
                    g = model.metric_pullback(
                        train.Z[idx], train.J[idx], train.g_ref[idx], create_graph=True
                    )
                loss, _ = _ma_loss_and_barrier(g, train.dpb2[idx], train.w[idx], loss_kind=loss_kind)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                opt_adam.step()
                last_loss = float(loss.detach().item())
            sched.step()
            if ep % log_interval == 0 or ep == adam_epochs:
                sig = _eval_sigma_test()
                hist.append(
                    dict(
                        stage="adam",
                        step=ep,
                        loss=last_loss,
                        sigma_test=sig,
                        time=time.perf_counter() - t0,
                    )
                )
                if verbose:
                    print(
                        f"  [Adam ep {ep:3d}/{adam_epochs}] loss={last_loss:.3e} "
                        f"sigma_test={sig:.4e} ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    # ---------------- Stage 2: Exact float64 L-BFGS polishing ----------------
    model.to(torch.float64)
    if lbfgs_steps > 0:
        opt_lb = torch.optim.LBFGS(
            list(model.parameters()),
            lr=1.0,
            max_iter=lbfgs_log_every,
            history_size=50,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
        )
        W = torch.tensor(train.W, dtype=torch.float64, device=dev)

        def closure() -> torch.Tensor:
            opt_lb.zero_grad()
            # Fast single-pass exact full-batch evaluation when dataset fits in one chunk
            if train.n <= lbfgs_chunk:
                if isinstance(model, HybridMetric):
                    g = model.metric_pullback(train.Z, train.J, train.t, create_graph=True)
                else:
                    g = model.metric_pullback(train.Z, train.J, train.g_ref, create_graph=True)
                loss, _ = _ma_loss_and_barrier(g, train.dpb2, train.w, loss_kind="l2")
                loss.backward()
                return loss.detach()

            # Two-pass chunked exact full-batch loss & gradient (zero mini-batch noise!)
            A1 = torch.zeros((), dtype=torch.float64, device=dev)
            A2 = torch.zeros((), dtype=torch.float64, device=dev)
            for a in range(0, train.n, lbfgs_chunk):
                sl = slice(a, min(a + lbfgs_chunk, train.n))
                if isinstance(model, HybridMetric):
                    g = model.metric_pullback(train.Z[sl], train.J[sl], train.t, create_graph=False).detach()
                else:
                    g = model.metric_pullback(
                        train.Z[sl], train.J[sl], train.g_ref[sl], create_graph=False
                    ).detach()
                e = det3x3_hermitian(g) * train.dpb2[sl]
                A1 = A1 + (train.w[sl] * e).sum()
                A2 = A2 + (train.w[sl] * e**2).sum()

            c2 = W / torch.clamp(A1**2, min=1e-30)
            c1 = 2.0 * W * A2 / torch.clamp(A1**3, min=1e-30)
            tot_barrier = torch.zeros((), dtype=torch.float64, device=dev)
            for a in range(0, train.n, lbfgs_chunk):
                sl = slice(a, min(a + lbfgs_chunk, train.n))
                if isinstance(model, HybridMetric):
                    g = model.metric_pullback(train.Z[sl], train.J[sl], train.t, create_graph=True)
                else:
                    g = model.metric_pullback(
                        train.Z[sl], train.J[sl], train.g_ref[sl], create_graph=True
                    )
                ev = eigvalsh3x3(g)
                viol = torch.relu(1e-4 - ev[:, 0])
                bar = 10.0 * (viol**2).sum() / train.n
                e = det3x3_hermitian(g) * train.dpb2[sl]
                sur = c2 * (train.w[sl] * e**2).sum() - c1 * (train.w[sl] * e).sum() + bar
                sur.backward()
                tot_barrier = tot_barrier + bar.detach()
            return W * A2 / torch.clamp(A1**2, min=1e-30) - 1.0 + tot_barrier

        n_outer = max(1, lbfgs_steps // lbfgs_log_every)
        best_sig = hist[-1]["sigma_test"]
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for outer in range(n_outer):
            opt_lb.step(closure)
            sig = _eval_sigma_test()
            it_done = (outer + 1) * lbfgs_log_every
            if np.isfinite(sig) and sig < best_sig:
                best_sig = sig
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            hist.append(
                dict(
                    stage="lbfgs",
                    step=it_done,
                    sigma_test=sig,
                    time=time.perf_counter() - t0,
                )
            )
            if verbose:
                print(
                    f"  [LBFGS it {it_done:3d}/{lbfgs_steps}] sigma_test={sig:.4e} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
            if not np.isfinite(sig):
                model.load_state_dict(best_state)
                break
        model.load_state_dict(best_state)

    return hist
