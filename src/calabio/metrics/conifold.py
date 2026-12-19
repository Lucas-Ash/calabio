"""Ricci-flat metrics near a conifold point of complex-structure moduli space.

As ``psi -> 1`` the Dwork quintic ``sum z_i^5 - 5 psi prod z_i = 0`` develops 125 nodes (the
``(Z_5)^3`` orbit of ``z = (1, 1, 1, 1, 1)``). Near each node ``X_psi`` is locally the deformed
conifold ``sum_{i=1}^4 w_i^2 = eps^2`` with ``eps^2 ∝ 1 - psi``, and its Ricci-flat metric in a fixed
Kahler class approaches the Candelas-de la Ossa / Stenzel cone metric away from a tip ``S^3`` of
radius ``∝ |eps|^{2/3}``. Two consequences make the conifold a sharp test of a numerical metric:

* **Uniform Crofton points never reach the throats.** Their ``|Omega|^2``-volume is ``O(|eps|^2)``
  per node, so the held-out ``sigma`` is blind to them. :func:`sample_throat_points` adds unweighted
  *collocation* points around the nodes, on which the pointwise Monge-Ampere equation
  ``eta = det g |Omega|^{-2} = const`` is imposed directly (it holds pointwise, so no Monte Carlo
  weights are needed).
* **A spectral-feature network cannot resolve a throat of width** ``|eps|``.
  :class:`ThroatFeatureMap` appends global, gauge-invariant features
  ``(s + delta^2)^{1/3}`` of the normal-bundle coordinate
  ``s = sum_f |Z_f|^2 sum_{i in f} |d_i p|^2 / prod_f |Z_f|^{2 d_f}``, which near a node is the squared
  distance ``r^2 = sum |w_i|^2`` (and ``s >= O(|eps|^2)`` on ``X``). The Stenzel potential is
  ``∝ (r^2)^{2/3}`` away from the tip, i.e. a square of these features.

Curvature scalings to compare against (fixed Kahler class, ``|Rm|`` at the tip ``S^3``):

* restricted Fubini-Study: ``|Rm| ∝ 1/|eps|^2 ∝ |1 - psi|^{-1}``,
* Ricci-flat (Stenzel tip): ``|Rm| ∝ |eps|^{-4/3} ∝ |1 - psi|^{-2/3}``.

All feature jets are analytic (Taylor mode), so training and the autograd curvature checks of
:func:`calabio.metrics.verify.riemann_invariants` stay exact.
"""
from __future__ import annotations

import copy
import itertools
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from calabio.core.linalg3 import det3x3_hermitian, eigvalsh3x3
from calabio.core.monomials_torch import eval_monomials_torch
from calabio.geometry.cicy import CICY
from .neural import SpectralFeatureMap, jet_pack
from .trainer import NeuralMetricDataset, neural_diagnostics

__all__ = [
    "ThroatFeatureMap",
    "conifold_diagnostics",
    "dwork_conifold_nodes",
    "normal_coordinate",
    "sample_throat_points",
    "train_conifold_metric",
]


def _loglen_jets(v: torch.Tensor, dv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Jets of ``log |v|^2`` for a holomorphic vector ``v (n, m)`` with ``dv (n, m, 3) = dv / d zeta``."""
    N = (v.real**2 + v.imag**2).sum(-1).clamp(min=1e-300)
    p = torch.einsum("nka,nk->na", dv, v.conj())
    q = torch.einsum("nka,nkb->nab", dv, dv.conj())
    d = p / N[:, None]
    D = q / N[:, None, None] - d[:, :, None] * d.conj()[:, None, :]
    return torch.log(N), d, D


class ThroatFeatureMap(nn.Module):
    """Spectral features plus conifold-throat features ``(s / s_scale + delta_k^2)^{power}``.

    ``s`` is the normal-bundle coordinate of a hypersurface CICY (``K = 1``)
    ``s = sum_f |Z_f|^2 sum_{i in f} |d_i p|^2 / prod_g |Z_g|^{2 d_g}``: a smooth, global,
    ``(C^*)^F``-invariant function, positive on a smooth ``X`` and vanishing at its nodes as the
    squared distance to the node. Feature jets (value, ``d``, ``d dbar``) are analytic.
    """

    def __init__(
        self,
        cy: CICY,
        deltas2: Sequence[float] = (0.0, 1e-3, 1e-2, 1e-1),
        power: float = 1.0 / 3.0,
        s_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if not isinstance(cy, CICY) or cy.K != 1:
            raise ValueError("ThroatFeatureMap needs a hypersurface CICY (K = 1).")
        self.base = SpectralFeatureMap(cy)
        self.blocks = list(cy.blocks)
        self.nh = cy.nh
        self.d = [int(x) for x in cy.degrees[0]]
        self.deltas2 = [float(x) for x in deltas2]
        self.power = float(power)
        self.s_scale = float(s_scale)
        self.out_dim = self.base.out_dim + len(self.deltas2)
        E = np.asarray(cy.E[0], dtype=np.int64)
        c = np.asarray(cy.c[0], dtype=np.complex128)
        for i in range(cy.nh):
            rows = E[:, i] > 0
            Ei = E[rows].copy()
            Ei[:, i] -= 1
            self.register_buffer(f"_Eg_{i}", torch.from_numpy(Ei))
            self.register_buffer(f"_cg_{i}", torch.from_numpy(c[rows] * E[rows, i]))

    # -- the normal-bundle coordinate --------------------------------------------------------

    def _gradient(self, Z: torch.Tensor, hessian: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``d_i p (n, nh)`` and optionally ``d_k d_i p (n, nh, nh)`` (index order ``[n, i, k]``)."""
        sig, hes = [], []
        for i in range(self.nh):
            E, c = getattr(self, f"_Eg_{i}"), getattr(self, f"_cg_{i}").to(Z.dtype)
            if hessian:
                S, D = eval_monomials_torch(Z, E, deriv=True)
                sig.append(S @ c)
                hes.append(torch.einsum("nmk,m->nk", D, c))
            else:
                sig.append(eval_monomials_torch(Z, E) @ c)
        return torch.stack(sig, 1), (torch.stack(hes, 1) if hessian else None)

    def normal_coordinate(self, Z: torch.Tensor) -> torch.Tensor:
        """The coordinate ``s(Z)`` of shape ``(n,)`` (not divided by ``s_scale``)."""
        sig, _ = self._gradient(Z, hessian=False)
        num = torch.zeros(Z.shape[0], dtype=Z.real.dtype, device=Z.device)
        den = torch.zeros_like(num)
        for f, b in enumerate(self.blocks):
            Nf = (Z[:, b].real ** 2 + Z[:, b].imag ** 2).sum(-1)
            num = num + Nf * (sig[:, b].real ** 2 + sig[:, b].imag ** 2).sum(-1)
            den = den + self.d[f] * torch.log(Nf)
        return num * torch.exp(-den)

    def _log_s_jets(self, Z: torch.Tensor, J: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sig, hes = self._gradient(Z, hessian=True)
        assert hes is not None
        dsig = hes @ J  # (n, nh, 3)
        ws, dws = [], []
        v = torch.zeros(Z.shape[0], dtype=Z.real.dtype, device=Z.device)
        d = torch.zeros(Z.shape[0], 3, dtype=Z.dtype, device=Z.device)
        D = torch.zeros(Z.shape[0], 3, 3, dtype=Z.dtype, device=Z.device)
        n = Z.shape[0]
        for f, b in enumerate(self.blocks):
            z, Jf, s_f, ds_f = Z[:, b], J[:, b, :], sig[:, b], dsig[:, b, :]
            m = z.shape[1]
            ws.append((z[:, :, None] * s_f[:, None, :]).reshape(n, m * m))
            dws.append(
                (Jf[:, :, None, :] * s_f[:, None, :, None] + z[:, :, None, None] * ds_f[:, None, :, :]).reshape(n, m * m, 3)
            )
            lv, ld, lD = _loglen_jets(z, Jf)
            v, d, D = v - self.d[f] * lv, d - self.d[f] * ld, D - self.d[f] * lD
        lv, ld, lD = _loglen_jets(torch.cat(ws, 1), torch.cat(dws, 1))
        return v + lv, d + ld, D + lD

    def _throat_values(self, log_s: torch.Tensor) -> torch.Tensor:
        u = torch.exp(log_s) / self.s_scale
        return torch.stack([(u + d2) ** self.power for d2 in self.deltas2], dim=-1)

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        s = self.normal_coordinate(Z)
        return torch.cat((self.base(Z), self._throat_values(torch.log(s.clamp(min=1e-300)))), dim=1)

    def jets(self, Z: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        """Packed jets ``(n, 25, out_dim)``: spectral jets, then the throat-feature jets."""
        L, dL, DL = self._log_s_jets(Z, J)
        u = torch.exp(L) / self.s_scale
        a = self.power
        vs, ds, Ds = [], [], []
        outer = dL[:, :, None] * dL.conj()[:, None, :]
        for d2 in self.deltas2:
            x = u + d2
            f0 = x**a
            # f(L) = (e^L / s_scale + d2)^a:  f' = a u x^{a-1},  f'' = a u x^{a-2} (x + (a - 1) u)
            f1 = a * u * x ** (a - 1.0)
            f2 = a * u * x ** (a - 2.0) * (x + (a - 1.0) * u)
            vs.append(f0)
            ds.append(f1[:, None] * dL)
            Ds.append(f1[:, None, None] * DL + f2[:, None, None] * outer)
        T = jet_pack(torch.stack(vs, -1), torch.stack(ds, -1), torch.stack(Ds, -1))
        return torch.cat((self.base.jets(Z, J), T.to(Z.real.dtype)), dim=-1)


def normal_coordinate(cy: CICY, Z: np.ndarray) -> np.ndarray:
    """NumPy convenience wrapper for the normal-bundle coordinate ``s(Z)`` of a hypersurface."""
    fm = ThroatFeatureMap(cy, deltas2=())
    with torch.no_grad():
        return fm.normal_coordinate(torch.from_numpy(np.asarray(Z, dtype=np.complex128))).numpy()


# ----------------------------------------------------------------------------
# Throat collocation points
# ----------------------------------------------------------------------------


def dwork_conifold_nodes() -> np.ndarray:
    """The 125 nodes ``z_i = alpha^{k_i}`` (``alpha = e^{2 pi i/5}``, ``sum k_i = 0 mod 5``) of the
    Dwork quintic at ``psi = 1``, normalized with ``z_0 = 1``; shape ``(125, 5)``."""
    a = np.exp(2j * np.pi / 5)
    out = []
    for k1, k2, k3 in itertools.product(range(5), repeat=3):
        k4 = (-(k1 + k2 + k3)) % 5
        out.append([1.0, a**k1, a**k2, a**k3, a**k4])
    return np.array(out, dtype=complex)


def sample_throat_points(
    cy: CICY,
    nodes: np.ndarray,
    n: int,
    *,
    rho: tuple[float, float] = (1e-3, 0.3),
    rng: np.random.Generator | None = None,
    polish_steps: int = 12,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Unweighted collocation points on ``X`` in the throats around ``nodes``.

    Each point starts at a random node displaced by ``rho |node|`` (``rho`` log-uniform in the given
    range) in a random tangent direction of the ambient ``P^n`` and is projected onto ``X`` by
    minimum-norm Newton steps. Points that do not converge to ``|p| < tol`` are dropped. Returns a
    point dict accepted by :class:`~calabio.metrics.trainer.NeuralMetricDataset` (with unit weights)
    plus ``s`` (the normal coordinate) and ``node`` (index of the seed node).
    """
    rng = rng or np.random.default_rng(0)
    nodes = np.asarray(nodes, dtype=complex)
    out_Z, out_node = [], []
    need = int(n)
    for _ in range(20):
        m = int(1.3 * need) + 16
        k = rng.integers(len(nodes), size=m)
        z0 = nodes[k]
        v = rng.normal(size=z0.shape) + 1j * rng.normal(size=z0.shape)
        nz = np.linalg.norm(z0, axis=1)
        v = v - (np.sum(v * z0.conj(), axis=1) / nz**2)[:, None] * z0  # tangent to P^n at z0
        v = v / np.linalg.norm(v, axis=1)[:, None]
        r = np.exp(rng.uniform(np.log(rho[0]), np.log(rho[1]), size=m))
        Z = cy.polish(z0 + (r * nz)[:, None] * v, steps=polish_steps)
        res = np.abs(cy.eval(Z, deriv=False)).max(axis=1)
        ok = np.isfinite(res) & (res < tol)
        out_Z.append(Z[ok])
        out_node.append(k[ok])
        need -= int(ok.sum())
        if need <= 0:
            break
    Z = np.concatenate(out_Z)[:n]
    node = np.concatenate(out_node)[:n]
    Z, J, dpb2 = cy.residue_data(Z)[:3]
    ones = np.ones(len(Z))
    return dict(Z=Z, J=J, dpb2=dpb2, w=ones, Drho=ones, rho_degree=1.0, s=normal_coordinate(cy, Z), node=node)


# ----------------------------------------------------------------------------
# Training with throat collocation, and diagnostics
# ----------------------------------------------------------------------------


def _eta(model: Any, data: NeuralMetricDataset, idx: Any, create_graph: bool) -> tuple[torch.Tensor, torch.Tensor]:
    g = model.metric_pullback(data.Z[idx], data.J[idx], data.g_ref[idx], create_graph=create_graph)
    return det3x3_hermitian(g) * data.dpb2[idx], eigvalsh3x3(g)[:, 0]


def _conifold_loss(
    model: Any,
    train: NeuralMetricDataset,
    idx: Any,
    throat: NeuralMetricDataset | None,
    tidx: Any,
    throat_weight: float,
    eig_floor: float = 1e-4,
) -> torch.Tensor:
    eta, mev = _eta(model, train, idx, True)
    w = train.w[idx]
    eta_bar = (w * eta).sum() / w.sum()
    loss = (w * (eta / eta_bar - 1.0) ** 2).sum() / w.sum() + 10.0 * (torch.relu(eig_floor - mev) ** 2).mean()
    if throat is not None and throat_weight > 0:
        eta_t, mev_t = _eta(model, throat, tidx, True)
        # log form: the Fubini-Study start is off by orders of magnitude at the tip
        lt = torch.log(eta_t.clamp(min=1e-30)) - torch.log(eta_bar)
        # relative eigenvalue floor in the throat (absolute scales shrink like |eps|^{4/3})
        ev_ref = eigvalsh3x3(throat.g_ref[tidx])[:, 0].detach()
        bar_t = (torch.relu(0.02 * ev_ref - mev_t) / ev_ref) ** 2
        loss = loss + throat_weight * ((lt**2).mean() + 10.0 * bar_t.mean())
    return loss


@torch.no_grad()
def _eta_eval(model: Any, data: NeuralMetricDataset, chunk: int = 2048) -> torch.Tensor:
    out = []
    for a in range(0, data.n, chunk):
        sl = slice(a, min(a + chunk, data.n))
        with torch.enable_grad():
            g = model.metric_pullback(data.Z[sl], data.J[sl], data.g_ref[sl], create_graph=False)
        out.append(det3x3_hermitian(g.detach()) * data.dpb2[sl])
    return torch.cat(out)


def conifold_diagnostics(
    model: Any, test: NeuralMetricDataset, throat: NeuralMetricDataset | None, cy: CICY
) -> dict[str, float]:
    """Held-out ``sigma`` plus the throat collocation error ``sigma_throat = <|eta_t / <eta> - 1|>``
    (unweighted mean over throat points, ``<eta>`` the global ``|Omega|^2``-weighted mean) and its
    Fubini-Study value ``sigma_throat_FS``."""
    d = neural_diagnostics(model, test, cy)
    if throat is None:
        return d
    eta = _eta_eval(model, test)
    eta_bar = float((test.w * eta).sum() / test.w.sum())
    eta_t = _eta_eval(model, throat)
    eta_fs = det3x3_hermitian(test.g_ref) * test.dpb2
    eta_fs_bar = float((test.w * eta_fs).sum() / test.w.sum())
    eta_t_fs = det3x3_hermitian(throat.g_ref) * throat.dpb2
    d["sigma_throat"] = float((eta_t / eta_bar - 1.0).abs().mean())
    d["sigma_throat_FS"] = float((eta_t_fs / eta_fs_bar - 1.0).abs().mean())
    d["log_eta_throat_rms"] = float(torch.log(eta_t / eta_bar).pow(2).mean().sqrt())
    return d


def train_conifold_metric(
    model: Any,
    train: NeuralMetricDataset,
    test: NeuralMetricDataset,
    cy: CICY,
    throat: NeuralMetricDataset | None = None,
    throat_test: NeuralMetricDataset | None = None,
    *,
    throat_weight: float = 0.3,
    adam_epochs: int = 40,
    batch_size: int = 2048,
    throat_batch: int = 512,
    lr: float = 3e-3,
    lbfgs_steps: int = 0,
    lbfgs_points: int = 6000,
    log_every: int = 10,
    seed: int = 0,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """AdamW (cosine schedule) -> optional full-batch L-BFGS on the Monge-Ampere loss of the uniform
    points plus ``throat_weight`` times the log-Monge-Ampere collocation loss on ``throat``.

    Runs in the model's dtype (keep ``float64`` near a conifold: ``eta`` spans orders of magnitude).
    """
    dev = train.device
    model.to(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    tt = throat_test if throat_test is not None else throat
    t0 = time.perf_counter()

    def _ev(stage: str, step: int) -> dict[str, Any]:
        d = conifold_diagnostics(model, test, tt, cy)
        rec = dict(stage=stage, step=step, time=time.perf_counter() - t0, **d)
        if verbose:
            st = f" sigma_throat={d['sigma_throat']:.4f}" if "sigma_throat" in d else ""
            print(f"  [{stage} {step:4d}] sigma={d['sigma']:.4f}{st} ({rec['time']:.0f}s)", flush=True)
        return rec

    hist = [_ev("init", 0)]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(adam_epochs, 1), eta_min=0.05 * lr)
    for ep in range(1, adam_epochs + 1):
        perm = torch.randperm(train.n, generator=gen, device=dev)
        for a in range(0, train.n, batch_size):
            idx = perm[a : a + batch_size]
            tidx = (
                torch.randint(0, throat.n, (min(throat_batch, throat.n),), generator=gen, device=dev)
                if throat is not None
                else None
            )
            opt.zero_grad()
            loss = _conifold_loss(model, train, idx, throat, tidx, throat_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if ep % log_every == 0 or ep == adam_epochs:
            hist.append(_ev("adam", ep))
    if lbfgs_steps > 0:
        idx = torch.arange(min(lbfgs_points, train.n), device=dev)
        tidx = torch.arange(throat.n, device=dev) if throat is not None else None
        best = copy.deepcopy(model.state_dict())
        opt_lb = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=lbfgs_steps, history_size=50, line_search_fn="strong_wolfe"
        )

        def closure() -> torch.Tensor:
            opt_lb.zero_grad()
            loss = _conifold_loss(model, train, idx, throat, tidx, throat_weight)
            loss.backward()
            return loss

        opt_lb.step(closure)
        rec = _ev("lbfgs", lbfgs_steps)
        prev = hist[-1]
        worse = rec["sigma"] > 1.05 * prev["sigma"] or (
            "sigma_throat" in rec and rec["sigma_throat"] > 1.05 * prev["sigma_throat"]
        )
        if worse or not np.isfinite(rec["sigma"]):
            model.load_state_dict(best)
        else:
            hist.append(rec)
    return hist
