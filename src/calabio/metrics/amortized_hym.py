"""Phase 7.1: Amortized moduli-conditioned Hermitian-Yang-Mills (HYM) line-bundle metrics.

For a sum of line bundles ``V = sum_a L_a``, ``L_a = O(d_a)``, on a moduli family ``X_p`` with
(amortized) Ricci-flat metric ``g(z; p)``, the HYM fiber metrics ``h_a = h_{0,a} e^{-psi_a}`` solve

    Lambda_g F_a = Lambda_g F_{0,a} + Lambda_g d dbar psi_a(z; p) = c_a(p),

with ``F_{0,a} = sum_f d_{a,f} omega_f`` the Fubini-Study reference curvature and
``c_a(p) = <Lambda F_{0,a}>_{dvol_g}`` (proportional to the slope ``mu_t(L_a)``). A single
moduli-conditioned network ``psi_a(z; p)`` (the same FiLM / hyper / concat / attention conditioned
backbone as :class:`~calabio.metrics.amortized.ConditionalPhiNetworkMetric`) is trained on the
exact strong-form residual over many moduli at once, and evaluated zero-shot (or after a few
L-BFGS adaptation steps) at unseen moduli.

For ``c_1(V) = 0`` the gauge ``sum_a psi_a = 0`` is imposed identically (to machine precision).
Residuals are reported in the convention-free normalization ``<|Lambda F - c|> / <||F_0||_g>``
used by :func:`calabio.operators.hym_residual_metrics`.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from calabio.core.linalg3 import det3x3_hermitian, inv3x3
from .amortized import (
    AmortizedMetricDataset,
    ConditionalPhiNetworkMetric,
    Conditioning,
    _as_param,
    _Task,
    _task_metric,
)
from .neural import local_wirtinger_hessian

__all__ = [
    "AmortizedHYMDataset",
    "ConditionalHYMPotential",
    "adapt_hym_to_moduli",
    "make_conditional_hym",
    "refit_hym_readout",
    "amortized_hym_diagnostics",
    "train_amortized_hym",
]


class ConditionalHYMPotential(nn.Module):
    """Moduli-conditioned HYM potentials ``psi_a(z; p)`` for ``r`` line bundles ``O(d_a)``.

    One conditional backbone per bundle. When ``sum_a d_a = 0`` (``c_1(V) = 0``) the potentials
    are projected to ``psi_a - mean_b psi_b`` so that ``sum_a psi_a = 0`` identically.
    """

    def __init__(
        self,
        cy: Any,
        bundles: Sequence[Sequence[float]],
        coord_dim: int,
        hidden: int = 64,
        depth: int = 3,
        activation: str = "square",
        conditioning: Conditioning = "film",
        embed_dim: int = 32,
        *,
        coord_center: np.ndarray | None = None,
        coord_width: np.ndarray | None = None,
        traceless: bool | None = None,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.bundles = np.asarray(bundles, dtype=float)
        self.r = len(self.bundles)
        if traceless is None:
            traceless = self.r > 1 and np.allclose(self.bundles.sum(0), 0.0)
        self.traceless = bool(traceless)
        self.nets = nn.ModuleList(
            [
                ConditionalPhiNetworkMetric(
                    cy,
                    coord_dim,
                    hidden=hidden,
                    depth=depth,
                    activation=activation,
                    conditioning=conditioning,
                    embed_dim=embed_dim,
                    coord_center=coord_center,
                    coord_width=coord_width,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(self.r)
            ]
        )

    @property
    def device(self) -> torch.device:
        return self.nets[0].device

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=-1, keepdim=True) if self.traceless else x

    def psi(self, Z: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Potentials ``(n, r)``."""
        return self._project(torch.stack([net.phi(Z, coords) for net in self.nets], dim=-1))

    def lambda_ddbar_psi_stencil(
        self, Z: torch.Tensor, W: torch.Tensor, coords: torch.Tensor, h: float = 1e-4
    ) -> torch.Tensor:
        """``Lambda_g d dbar psi_a`` via the 13-point ``g``-orthonormal tangent stencil (``O(h^2)``).

        ``W (n, nh, 3)`` are ``g``-orthonormal holomorphic tangent vectors (``W = J R^*``,
        ``R R^dagger = g^{-1}``). Needs only first-order autograd for training.
        """
        n = Z.shape[0]
        shifts = [Z]
        for k in range(3):
            wk = h * W[:, :, k]
            shifts.extend((Z + wk, Z - wk, Z + 1j * wk, Z - 1j * wk))
        Z_all = torch.cat(shifts, dim=0)
        c_all = coords if coords.ndim == 1 else coords.repeat(13, 1)
        vals = torch.stack([net.phi(Z_all, c_all) for net in self.nets], dim=-1).reshape(13, n, self.r)
        lap = (vals[1:].sum(dim=0) - 12.0 * vals[0]) / (4.0 * h * h)
        return self._project(lap.to(torch.float64))

    def lambda_ddbar_psi(
        self, Z: torch.Tensor, J: torch.Tensor, ginv: torch.Tensor, coords: torch.Tensor, create_graph: bool = True
    ) -> torch.Tensor:
        """Exact ``Lambda_g d dbar psi_a = tr(g^{-1} d dbar psi_a)`` of shape ``(n, r)`` (autograd Hessian)."""
        work = torch.complex64 if self.nets[0].param_dtype == torch.float32 else torch.complex128
        Zw, Jw = Z.to(work), J.to(work)
        out = []
        for net in self.nets:
            dd = local_wirtinger_hessian(lambda Zl, _n=net: _n.phi(Zl, coords), Zw, Jw, create_graph=create_graph)
            out.append(torch.einsum("nab,nba->n", ginv.to(dd.dtype), dd).real.to(torch.float64))
        return self._project(torch.stack(out, dim=-1))


def make_conditional_hym(
    family: Any, bundles: Sequence[Sequence[float]], train_params: Sequence[Sequence[float]] | np.ndarray, **kw: Any
) -> ConditionalHYMPotential:
    """Build a :class:`ConditionalHYMPotential` with encoder normalized to the training moduli range."""
    C = np.stack([family.coords(_as_param(p)) for p in train_params])
    return ConditionalHYMPotential(
        family.base_cy,
        bundles,
        coord_dim=C.shape[1],
        coord_center=0.5 * (C.max(0) + C.min(0)),
        coord_width=0.5 * (C.max(0) - C.min(0)),
        **kw,
    )


@dataclass
class _HYMTask:
    task: _Task
    ginv: torch.Tensor  # (n, 3, 3)
    W: torch.Tensor  # (n, nh, 3) g-orthonormal tangent directions
    mu: torch.Tensor  # (n,) normalized volume weights w * eta / sum
    LF0: torch.Tensor  # (n, r)
    normF0: torch.Tensor  # (n, r)
    c: torch.Tensor  # (r,)
    scale_F: torch.Tensor  # (r,) <||F_0||_g>

    @property
    def p(self) -> np.ndarray:
        return self.task.p


class AmortizedHYMDataset:
    """HYM training data on top of an :class:`AmortizedMetricDataset` and an (amortized) CY metric.

    Parameters
    ----------
    data : AmortizedMetricDataset
        Point clouds / Kahler moduli for every task.
    bundles : sequence of multi-degrees ``d_a``.
    metric_model : ConditionalPhiNetworkMetric or None
        Background CY metric ``g(z; p)``; ``None`` uses the Fubini-Study reference ``g_ref(t(p))``.
    """

    def __init__(
        self,
        data: AmortizedMetricDataset,
        bundles: Sequence[Sequence[float]],
        metric_model: ConditionalPhiNetworkMetric | None = None,
        params: Sequence[Sequence[float]] | np.ndarray | None = None,
        chunk: int = 8192,
    ) -> None:
        self.data = data
        self.bundles = np.asarray(bundles, dtype=float)
        self.metric_model = metric_model
        self.chunk = chunk
        self.device = data.device
        self.tasks = [self.make_task(tk.p) for tk in data.tasks] if params is None else [self.make_task(p) for p in params]

    def make_task(self, p: Sequence[float] | np.ndarray) -> _HYMTask:
        task = self.data.make_task(p)
        cl = task.cloud
        d_t = torch.as_tensor(self.bundles, dtype=torch.complex128, device=self.device)  # (r, F)
        gs, ginvs, Ws, etas, lf0, nf0 = [], [], [], [], [], []
        for a in range(0, cl.n, self.chunk):
            sl = slice(a, min(a + self.chunk, cl.n))
            if self.metric_model is None:
                g = cl.g_ref(task.t, sl)
            else:
                g = _task_metric(self.metric_model, task, sl, create_graph=False).detach()
            with torch.no_grad():
                gi = inv3x3(g)
                F0 = torch.einsum("rf,nfij->nrij", d_t, cl.g_f[sl])  # (n, r, 3, 3)
                M = gi.unsqueeze(1) @ F0
                lf0.append(torch.einsum("nraa->nr", M).real)
                nf0.append(torch.sqrt(torch.clamp(torch.einsum("nrab,nrba->nr", M, M).real, min=0.0)))
                etas.append(det3x3_hermitian(g) * cl.dpb2[sl])
                ginvs.append(gi)
                gi_h = 0.5 * (gi + gi.conj().transpose(1, 2))
                R = torch.linalg.cholesky(gi_h)
                Ws.append(torch.einsum("nma,nak->nmk", cl.J[sl], R.conj()))
        eta = torch.cat(etas)
        mu = cl.w * eta
        mu = mu / mu.sum()
        LF0 = torch.cat(lf0)
        normF0 = torch.cat(nf0)
        c = (mu[:, None] * LF0).sum(0)
        return _HYMTask(
            task=task, ginv=torch.cat(ginvs), W=torch.cat(Ws), mu=mu, LF0=LF0, normF0=normF0, c=c, scale_F=(mu[:, None] * normF0).sum(0)
        )


def _stencil_hidden_laplacian(
    net: ConditionalPhiNetworkMetric, Z: torch.Tensor, W: torch.Tensor, coords: torch.Tensor, h: float = 1e-4
) -> torch.Tensor:
    """``Lambda_g d dbar h_k`` for every last-layer feature ``h_k`` of ``net``, shape ``(n, hidden)``."""
    n = Z.shape[0]
    shifts = [Z]
    for k in range(3):
        wk = h * W[:, :, k]
        shifts.extend((Z + wk, Z - wk, Z + 1j * wk, Z - 1j * wk))
    H, _ = net.hidden_features(torch.cat(shifts, dim=0), coords)
    H = H.reshape(13, n, -1).to(torch.float64)
    return (H[1:].sum(dim=0) - 12.0 * H[0]) / (4.0 * h * h)


@torch.no_grad()
def refit_hym_readout(
    model: ConditionalHYMPotential,
    tasks: Sequence["_HYMTask"],
    n_points: int = 6000,
    ridge: float = 1e-8,
    chunk: int = 2048,
) -> float:
    """Exact joint least-squares refit of the moduli-independent read-out weights of every bundle.

    Since ``Lambda d dbar psi_a`` is linear in the read-out ``w_a`` (``psi_a = <w_a, h_a(z; p)> + ...``),
    the optimal correction ``delta w`` minimizing the ``dvol``-weighted normalized strong-form residual
    over ``tasks`` (including the ``sum_a psi_a = 0`` projection) is a small ``(r * hidden)`` linear
    least-squares problem. Returns the weighted residual RMS after the refit.
    """
    r = model.r
    hid = model.nets[0].out_proj.weight.shape[1]
    AtA = torch.zeros(r * hid, r * hid, dtype=torch.float64, device=model.device)
    Atb = torch.zeros(r * hid, dtype=torch.float64, device=model.device)
    btb = 0.0
    P = torch.eye(r, dtype=torch.float64, device=model.device)
    if model.traceless:
        P = P - 1.0 / r
    for ht in tasks:
        cl = ht.task.cloud
        n = min(n_points, ht.mu.shape[0])
        msum = ht.mu[:n].sum()
        for a in range(0, n, chunk):
            sl = slice(a, min(a + chunk, n))
            R = _hym_residual(model, ht, sl, create_graph=False)  # (m, r) normalized
            Ls = [
                _stencil_hidden_laplacian(net, cl.Z[sl], ht.W[sl], ht.task.coords) / ht.scale_F[b]
                for b, net in enumerate(model.nets)
            ]
            sw = torch.sqrt(ht.mu[sl] / msum / len(tasks))
            # A[(i, a), (b, k)] = P[a, b] * L_b[i, k] * scale_F[b] / scale_F[a]
            blocks = []
            for aa in range(r):
                row = [P[aa, b] * Ls[b] * (ht.scale_F[b] / ht.scale_F[aa]) for b in range(r)]
                blocks.append(torch.cat(row, dim=1) * sw[:, None])
            A = torch.cat(blocks, dim=0)
            bvec = torch.cat([R[:, aa] * sw for aa in range(r)])
            AtA += A.T @ A
            Atb += A.T @ bvec
            btb += float(bvec @ bvec)
    lam = ridge * float(AtA.diagonal().mean())
    delta = -torch.linalg.solve(AtA + lam * torch.eye(r * hid, dtype=AtA.dtype, device=AtA.device), Atb)
    for b, net in enumerate(model.nets):
        net.out_proj.weight[0] += delta[b * hid : (b + 1) * hid].to(net.out_proj.weight.dtype)
    return float(np.sqrt(max(btb + float(Atb @ delta), 0.0)))


def _hym_residual(
    model: ConditionalHYMPotential, ht: _HYMTask, idx: Any, create_graph: bool, method: str = "stencil"
) -> torch.Tensor:
    cl = ht.task.cloud
    if method == "stencil":
        L = model.lambda_ddbar_psi_stencil(cl.Z[idx], ht.W[idx], ht.task.coords)
    else:
        L = model.lambda_ddbar_psi(cl.Z[idx], cl.J[idx], ht.ginv[idx], ht.task.coords, create_graph=create_graph)
    return (ht.LF0[idx] - ht.c + L) / ht.scale_F  # (n, r), normalized


def _hym_loss(model: ConditionalHYMPotential, ht: _HYMTask, idx: Any, create_graph: bool = True) -> torch.Tensor:
    R = _hym_residual(model, ht, idx, create_graph)
    mu = ht.mu[idx]
    return ((mu[:, None] * R**2).sum(0) / mu.sum()).mean()


def amortized_hym_diagnostics(
    model: ConditionalHYMPotential,
    hdata: AmortizedHYMDataset,
    params: Sequence[Sequence[float]] | np.ndarray | None = None,
    chunk: int = 4096,
) -> list[dict[str, Any]]:
    """Per-moduli normalized HYM residuals ``<|Lambda F - c|>/<||F_0||>`` (trained and ``psi = 0``)."""
    tasks = hdata.tasks if params is None else [hdata.make_task(p) for p in params]
    out = []
    for ht in tasks:
        n = ht.mu.shape[0]
        Rs, gauge = [], 0.0
        for a in range(0, n, chunk):
            sl = slice(a, min(a + chunk, n))
            Rs.append(_hym_residual(model, ht, sl, create_graph=False).detach())
            with torch.no_grad():
                if model.traceless:
                    gauge = max(gauge, float(model.psi(ht.task.cloud.Z[sl], ht.task.coords).sum(-1).abs().max()))
        R = torch.cat(Rs)
        R0 = (ht.LF0 - ht.c) / ht.scale_F
        res = (ht.mu[:, None] * R.abs()).sum(0)
        res0 = (ht.mu[:, None] * R0.abs()).sum(0)
        out.append(
            dict(
                p=ht.p.tolist(),
                t=ht.task.t.tolist(),
                residual=res.cpu().numpy().tolist(),
                residual_ref=res0.cpu().numpy().tolist(),
                residual_mean=float(res.mean()),
                residual_ref_mean=float(res0.mean()),
                slope_c=(ht.c * ht.task.scale).cpu().numpy().tolist(),
                gauge_sum_psi=gauge,
            )
        )
    return out


def train_amortized_hym(
    model: ConditionalHYMPotential,
    train: AmortizedHYMDataset,
    test: AmortizedHYMDataset | None = None,
    *,
    adam_steps: int = 2000,
    batch_size: int = 2048,
    tasks_per_step: int = 2,
    lr: float = 3e-3,
    lbfgs_steps: int = 0,
    lbfgs_points: int = 4000,
    log_every: int = 250,
    refit_readout: bool = True,
    readout_points: int = 6000,
    seed: int = 0,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Multi-task AdamW (cosine schedule) -> optional joint float64 L-BFGS -> exact least-squares
    read-out refit (:func:`refit_hym_readout`) on the strong-form residual."""
    dev = train.device
    model.to(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    rng = np.random.default_rng(seed)
    test = test or train
    t0 = time.perf_counter()

    def _eval() -> dict[str, Any]:
        d = amortized_hym_diagnostics(model, test)
        r = [x["residual_mean"] for x in d]
        return dict(residual_mean=float(np.mean(r)), residual_max=float(np.max(r)), residuals=r)

    hist = [dict(stage="init", step=0, time=0.0, **_eval())]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(adam_steps, 1), eta_min=0.05 * lr)
    for step in range(1, adam_steps + 1):
        opt.zero_grad()
        for _ in range(tasks_per_step):
            ht = train.tasks[int(rng.integers(len(train.tasks)))]
            n = ht.mu.shape[0]
            idx = torch.randint(0, n, (min(batch_size, n),), generator=gen, device=dev)
            (_hym_loss(model, ht, idx) / tasks_per_step).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == adam_steps:
            ev = _eval()
            hist.append(dict(stage="adam", step=step, time=time.perf_counter() - t0, **ev))
            if verbose:
                print(f"  [HYM Adam {step:5d}] residual mean {ev['residual_mean']:.3e} max {ev['residual_max']:.3e}", flush=True)
    if lbfgs_steps > 0:
        sub = [torch.arange(min(lbfgs_points, ht.mu.shape[0]), device=dev) for ht in train.tasks]
        opt_lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_steps, history_size=50, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt_lb.zero_grad()
            tot = sum(_hym_loss(model, ht, ix) for ht, ix in zip(train.tasks, sub)) / len(train.tasks)
            tot.backward()
            return tot

        best = copy.deepcopy(model.state_dict())
        opt_lb.step(closure)
        ev = _eval()
        if ev["residual_mean"] <= hist[-1]["residual_mean"]:
            hist.append(dict(stage="lbfgs", step=lbfgs_steps, time=time.perf_counter() - t0, **ev))
        else:
            model.load_state_dict(best)
    if refit_readout:
        best = copy.deepcopy(model.state_dict())
        refit_hym_readout(model, train.tasks, n_points=readout_points)
        ev = _eval()
        if ev["residual_mean"] <= hist[-1]["residual_mean"]:
            hist.append(dict(stage="readout", step=0, time=time.perf_counter() - t0, **ev))
            if verbose:
                print(f"  [HYM read-out LS] residual mean {ev['residual_mean']:.3e} max {ev['residual_max']:.3e}", flush=True)
        else:
            model.load_state_dict(best)
    return hist


def adapt_hym_to_moduli(
    model: ConditionalHYMPotential,
    hdata: AmortizedHYMDataset,
    p: Sequence[float] | np.ndarray,
    steps: int = 10,
    n_points: int = 4000,
    test: AmortizedHYMDataset | None = None,
    readout: bool = True,
) -> tuple[ConditionalHYMPotential, dict[str, float]]:
    """Test-time adaptation of a copy of ``model`` at moduli ``p``: exact least-squares read-out
    refit at ``p`` (``readout=True``) followed by ``steps`` L-BFGS iterations."""
    m = copy.deepcopy(model)
    ht = hdata.make_task(p)
    ev_data = test or hdata
    r0 = amortized_hym_diagnostics(m, ev_data, [p])[0]["residual_mean"]
    if readout:
        refit_hym_readout(m, [ht], n_points=n_points)
    if steps > 0:
        idx = torch.arange(min(n_points, ht.mu.shape[0]), device=hdata.device)
        opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=steps, history_size=20, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = _hym_loss(m, ht, idx)
            loss.backward()
            return loss

        state = copy.deepcopy(m.state_dict())
        r_mid = amortized_hym_diagnostics(m, ev_data, [p])[0]["residual_mean"]
        opt.step(closure)
        if amortized_hym_diagnostics(m, ev_data, [p])[0]["residual_mean"] > r_mid:
            m.load_state_dict(state)
    r1 = amortized_hym_diagnostics(m, ev_data, [p])[0]["residual_mean"]
    if not np.isfinite(r1) or r1 > r0:
        m, r1 = copy.deepcopy(model), r0
    return m, dict(residual_zero_shot=r0, residual_adapted=r1)
