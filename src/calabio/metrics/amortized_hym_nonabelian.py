"""Amortized (moduli-conditioned) non-abelian Hermitian-Yang-Mills bundle metrics.

For a rank-``r`` holomorphic bundle ``V`` (``MonadBundle``, ``TangentBundle``, ``LineBundleSum``) on a
Calabi-Yau ``X`` with a family of Kahler metrics ``g(p)`` over moduli ``p``, the HYM metrics
``H(z; p)`` solve ``Lambda_{g(p)} F(H) = mu(p) I_r``. A single conditional network learns all of
them at once:

    ``H_theta(z; p) = H_0(z) exp(E_theta(z; c(p)))``,

with the strictly covariant, ``H_0``-Hermitian, traceless ``E_theta`` of
:class:`~calabio.operators.hym_nonabelian.NonAbelianHYMModel` (exact patch / pivot covariance,
``H = H^dagger > 0``, ``det H = det H_0`` identically) and FiLM modulation of every hidden layer by a
moduli embedding of the family's conditioning coordinates ``c(p)`` (zero-initialized, so training
starts from the moduli-independent model). With :func:`~calabio.metrics.amortized.kahler_cone_family`
the coordinates are scale-free, and since ``H_HYM`` is invariant under ``t -> lambda t`` (only
``mu`` rescales) the learned family is exactly scale covariant.

Every moduli point is a :class:`~calabio.operators.hym_nonabelian.NonAbelianHYMDataset` (its own
``g(p)``-orthonormal 13-point stencil), trained jointly on the per-task normalized gauge-invariant
residual ``<Tr (Lambda F - mu I)^2> / <||F_0||_{g,H_0}>^2``.
"""
from __future__ import annotations

import copy
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn

from calabio.bundles.definitions import TangentBundle, VectorBundle
from calabio.geometry.cicy import CICY, pullback
from calabio.operators.hym_nonabelian import (
    NonAbelianHYMDataset,
    NonAbelianHYMModel,
    eval_nonabelian_curvature,
    lambda_F_from_stencil,
)
from .amortized import ModuliEncoder, ModuliFamily, _as_param

__all__ = [
    "AmortizedNonAbelianHYMDataset",
    "ConditionalNonAbelianHYMModel",
    "adapt_nonabelian_hym_to_moduli",
    "amortized_background_metric",
    "amortized_nonabelian_diagnostics",
    "make_conditional_nonabelian_hym",
    "train_amortized_nonabelian_hym",
]


class ConditionalNonAbelianHYMModel(NonAbelianHYMModel):
    """Moduli-conditioned :class:`NonAbelianHYMModel`: ``H(z; p) = H_0 exp(E_theta(z; c(p)))``.

    The residual MLP of the base model is FiLM-modulated (``h -> h (1 + gamma(c)) + beta(c)`` after
    every hidden layer) by a :class:`~calabio.metrics.amortized.ModuliEncoder` embedding of the
    conditioning coordinates ``c``. All covariance / positivity / determinant guarantees of the base
    model hold at every ``c``.
    """

    def __init__(
        self,
        bundle: VectorBundle,
        coord_dim: int,
        hidden: int = 64,
        depth: int = 3,
        activation: str = "square",
        embed_dim: int = 32,
        *,
        coord_center: np.ndarray | None = None,
        coord_width: np.ndarray | None = None,
        max_exp_norm: float = 5.0,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(bundle, hidden, depth, activation, max_exp_norm=max_exp_norm, dtype=dtype, device=device)
        dev = self.device
        self.coord_dim = int(coord_dim)
        self.encoder = ModuliEncoder(coord_dim, embed_dim, center=coord_center, width=coord_width, dtype=dtype, device=dev)
        self.n_film = 1 + len(self.mlp.layers)
        self.film = nn.Linear(embed_dim, 2 * hidden * self.n_film, dtype=dtype, device=dev)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self._emb: torch.Tensor | None = None

    @contextmanager
    def conditioned(self, coords: torch.Tensor | np.ndarray | Sequence[float]) -> Iterator[None]:
        """Evaluate the model at moduli coordinates ``coords`` inside this context."""
        c = torch.as_tensor(np.asarray(coords, dtype=float) if not torch.is_tensor(coords) else coords)
        c = c.to(device=self.device, dtype=self.param_dtype).reshape(1, -1)
        prev = self._emb
        self._emb = self.encoder(c)
        try:
            yield
        finally:
            self._emb = prev

    def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._emb is None:
            raise RuntimeError("ConditionalNonAbelianHYMModel must be evaluated inside `with model.conditioned(c):`")
        m = self.mlp
        mods = self.film(self._emb).chunk(2 * self.n_film, dim=1)  # each (1, hidden)
        h = m.act(m.in_proj(x)) * (1.0 + mods[0]) + mods[1]
        for li, layer in enumerate(m.layers):
            h = h + m.act(layer(h)) * (1.0 + mods[2 * li + 2]) + mods[2 * li + 3]
        return m.out_proj(h)

    def eval_on_stencil_at(self, ds: NonAbelianHYMDataset, sl: slice | torch.Tensor, coords: Any) -> torch.Tensor:
        """``H`` on the 13-point stencil of ``ds`` at moduli coordinates ``coords``: ``(13, m, r, r)``."""
        with self.conditioned(coords):
            return self.eval_on_stencil(ds, sl)


def make_conditional_nonabelian_hym(
    family: ModuliFamily,
    bundle: VectorBundle,
    train_params: Sequence[Sequence[float]] | np.ndarray,
    **kw: Any,
) -> ConditionalNonAbelianHYMModel:
    """Build a :class:`ConditionalNonAbelianHYMModel` with the encoder normalized to the training moduli range."""
    C = np.stack([family.coords(_as_param(p)) for p in train_params])
    return ConditionalNonAbelianHYMModel(
        bundle,
        coord_dim=C.shape[1],
        coord_center=0.5 * (C.max(0) + C.min(0)),
        coord_width=0.5 * (C.max(0) - C.min(0)),
        **kw,
    )


def amortized_background_metric(model: Any, family: ModuliFamily) -> Callable[[np.ndarray, dict[str, Any]], np.ndarray]:
    """Background ``g(p)`` from an amortized Ricci-flat metric (:class:`ConditionalPhiNetworkMetric`),
    as a ``metric_fn(p, pts) -> g (n, 3, 3)`` for :class:`AmortizedNonAbelianHYMDataset`."""
    from .amortized import _Cloud, _Task, _task_metric

    clouds: dict[int, _Cloud] = {}

    def fn(p: np.ndarray, pts: dict[str, Any]) -> np.ndarray:
        p = _as_param(p)
        key = id(pts)
        if key not in clouds:
            clouds[key] = _Cloud(family.cy(p), pts, model.device)
        cl = clouds[key]
        task = _Task(
            p=p,
            t=np.asarray(family.kahler(p), dtype=float),
            coords=torch.as_tensor(family.coords(p), dtype=torch.float64, device=model.device),
            scale=float(family.scale(p)),
            cloud=cl,
        )
        out = []
        for a in range(0, cl.n, 4096):
            out.append(_task_metric(model, task, slice(a, min(a + 4096, cl.n)), create_graph=False).detach())
        return torch.cat(out).cpu().numpy()

    return fn


@dataclass
class _NATask:
    p: np.ndarray
    t: np.ndarray
    coords: torch.Tensor
    ds: NonAbelianHYMDataset
    scale: float  # <||F_0||_{g, H_0}> (dvol-weighted), the residual normalizer
    ref: dict[str, Any]  # diagnostics of the reference metric H_0


class AmortizedNonAbelianHYMDataset:
    """Per-moduli non-abelian HYM stencil datasets on one point cloud of a fixed complex structure.

    Parameters
    ----------
    family : ModuliFamily
        A fixed-complex-structure family (e.g. :func:`~calabio.metrics.amortized.kahler_cone_family`).
    bundle : VectorBundle
        The bundle; a :class:`TangentBundle` is re-instantiated per moduli point with reference
        ``H_0 = g_FS(t(p))`` (flat determinant).
    params : moduli vectors of the training tasks.
    points : dict, optional
        Point cloud (``make_points`` output); sampled from ``family`` if omitted.
    metric_fn : callable, optional
        ``metric_fn(p, points) -> g (n, 3, 3)`` background Kahler metric. Defaults to the restricted
        Fubini-Study metric ``g_FS(t(p))``; use :func:`amortized_background_metric` for an amortized
        Ricci-flat background.
    """

    def __init__(
        self,
        family: ModuliFamily,
        bundle: VectorBundle,
        params: Sequence[Sequence[float]] | np.ndarray,
        *,
        points: dict[str, Any] | None = None,
        n_samples: int = 400,
        seed: int = 0,
        metric_fn: Callable[[np.ndarray, dict[str, Any]], np.ndarray] | None = None,
        h: float = 1e-4,
        device: str | torch.device = "cpu",
    ) -> None:
        if family.varies_complex_structure:
            raise NotImplementedError("AmortizedNonAbelianHYMDataset needs a fixed complex structure (Kahler family).")
        self.family = family
        self.bundle = bundle
        self.cy = family.base_cy
        self.pts = points if points is not None else family.sample_points(_as_param(params[0]), n_samples, seed)
        self.metric_fn = metric_fn
        self.h = float(h)
        self.device = device
        self.tasks = [self.make_task(p) for p in params]

    def background_metric(self, p: np.ndarray) -> np.ndarray:
        if self.metric_fn is not None:
            return self.metric_fn(p, self.pts)
        t = np.asarray(self.family.kahler(p), dtype=float)
        return pullback(self.cy.fs_G(self.pts["Z"], t), self.pts["J"])

    def bundle_at(self, p: np.ndarray) -> VectorBundle:
        if isinstance(self.bundle, TangentBundle) and isinstance(self.cy, CICY):
            return TangentBundle(self.cy, t=np.asarray(self.family.kahler(p), dtype=float).tolist())
        return self.bundle

    def make_task(self, p: Sequence[float] | np.ndarray) -> _NATask:
        p_arr = _as_param(p)
        t = np.asarray(self.family.kahler(p_arr), dtype=float)
        cy = self.cy
        if not isinstance(cy, CICY):
            raise TypeError("non-abelian HYM stencils need a CICY")
        ds = NonAbelianHYMDataset(cy, self.bundle_at(p_arr), self.pts, self.background_metric(p_arr), t, h=self.h, device=self.device)
        ref = eval_nonabelian_curvature(ds)
        scale = float(np.sum(ds.geo.v * ref["pointwise_curv_norm"]))
        return _NATask(
            p=p_arr,
            t=t,
            coords=torch.as_tensor(self.family.coords(p_arr), dtype=torch.float64, device=ds.device),
            ds=ds,
            scale=scale,
            ref={k: v for k, v in ref.items() if np.isscalar(v)},
        )

    @property
    def params(self) -> np.ndarray:
        return np.stack([tk.p for tk in self.tasks])


def _task_loss(model: ConditionalNonAbelianHYMModel, task: _NATask, idx: Any, huber: float = 0.0) -> torch.Tensor:
    ds = task.ds
    H_st = model.eval_on_stencil_at(ds, idx, task.coords)
    LF = lambda_F_from_stencil(H_st, ds.h)
    vb = ds.v[idx]
    vb = vb / vb.sum()
    tr = torch.real(torch.diagonal(LF, dim1=1, dim2=2).sum(dim=1))
    mu = (vb * tr).sum() / ds.r
    dev = LF - mu * torch.eye(ds.r, dtype=LF.dtype, device=LF.device)[None]
    norm2 = torch.real(torch.einsum("nij,nji->n", dev, dev)).clamp(min=0.0) / task.scale**2
    if huber > 0.0:
        # pseudo-Huber ~ L1 of the normalized residual: the reference residual is heavy-tailed (top 1% of
        # points carry ~25% of the L2 loss on the bicubic monad), and an L2 fit chases those points
        return (vb * (torch.sqrt(norm2 + huber**2) - huber)).sum() / huber
    return (vb * norm2).sum()


def amortized_nonabelian_diagnostics(
    model: ConditionalNonAbelianHYMModel,
    data: AmortizedNonAbelianHYMDataset,
    params: Sequence[Sequence[float]] | np.ndarray | None = None,
    chunk: int = 512,
    *,
    coords: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Per-moduli HYM diagnostics: ``sigma_hym_rel`` (``<||Lambda F - mu||>`` relative to ``H_0``),
    ``sigma_hym_curv`` (relative to ``<||F||>``), the ``H_0`` values (``*_ref``), and
    ``det_ratio_max_err`` (``|det H / det H_0 - 1|``).

    ``coords`` pins the network's conditioning to fixed moduli coordinates for every task (e.g. to
    measure how a metric learned at one moduli point fares elsewhere)."""
    tasks = data.tasks if params is None else [data.make_task(p) for p in params]
    out = []
    for tk in tasks:
        with model.conditioned(tk.coords if coords is None else coords):
            ds = tk.ds

            def _H(_Z: torch.Tensor, _J: torch.Tensor, sl: slice, _ds: NonAbelianHYMDataset = ds) -> torch.Tensor:
                return model.eval_on_stencil(_ds, sl)

            ev = eval_nonabelian_curvature(ds, _H, chunk=chunk)
        out.append(
            dict(
                p=tk.p.tolist(),
                t=tk.t.tolist(),
                sigma_hym_rel=float(ev["sigma_hym_rel"]),
                sigma_hym_curv=float(ev["sigma_hym_curv"]),
                l1_hym=float(ev["l1_hym"]),
                mu=float(ev["mu"]),
                sigma_hym_curv_ref=float(tk.ref["sigma_hym_curv"]),
                l1_hym_ref=float(tk.ref["l1_hym"]),
                det_ratio_max_err=float(ev["det_ratio_max_err"]),
            )
        )
    return out


def train_amortized_nonabelian_hym(
    model: ConditionalNonAbelianHYMModel,
    train: AmortizedNonAbelianHYMDataset,
    test: AmortizedNonAbelianHYMDataset | None = None,
    *,
    adam_steps: int = 1500,
    batch_size: int = 256,
    tasks_per_step: int = 2,
    lr: float = 3e-3,
    weight_decay: float = 0.0,
    lbfgs_steps: int = 0,
    lbfgs_points: int = 800,
    log_every: int = 250,
    huber: float = 0.05,
    seed: int = 0,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Multi-task AdamW (cosine schedule) -> optional joint float64 L-BFGS on the normalized
    non-abelian HYM residual of every training moduli point.

    ``huber > 0`` uses the pseudo-Huber (L1-like) loss with that transition scale on the residual
    normalized by ``<||F_0||>`` (recommended: the residual is heavy-tailed); ``0`` gives plain L2."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=train.tasks[0].ds.device)
    gen.manual_seed(seed)
    test = test or train
    t0 = time.perf_counter()

    def _eval(stage: str, step: int) -> dict[str, Any]:
        d = amortized_nonabelian_diagnostics(model, test)
        r = [x["sigma_hym_rel"] for x in d]
        rec = dict(stage=stage, step=step, time=time.perf_counter() - t0, rel_mean=float(np.mean(r)), rel_max=float(np.max(r)), rel=r)
        if verbose:
            print(f"  [NonAb amortized {stage} {step:5d}] rel residual mean {rec['rel_mean']:.4f} max {rec['rel_max']:.4f} ({rec['time']:.0f}s)", flush=True)
        return rec

    hist = [_eval("init", 0)]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(adam_steps, 1), eta_min=0.05 * lr)
    for step in range(1, adam_steps + 1):
        opt.zero_grad()
        for _ in range(tasks_per_step):
            tk = train.tasks[int(rng.integers(len(train.tasks)))]
            idx = torch.randint(0, tk.ds.n, (min(batch_size, tk.ds.n),), generator=gen, device=tk.ds.device)
            (_task_loss(model, tk, idx, huber) / tasks_per_step).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == adam_steps:
            hist.append(_eval("adam", step))
    if lbfgs_steps > 0:
        subs = [torch.arange(min(lbfgs_points, tk.ds.n), device=tk.ds.device) for tk in train.tasks]
        best = copy.deepcopy(model.state_dict())
        opt_lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_steps, history_size=40, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt_lb.zero_grad()
            tot = torch.zeros((), dtype=torch.float64)
            for tk, ix in zip(train.tasks, subs):
                loss = _task_loss(model, tk, ix, huber) / len(train.tasks)
                loss.backward()
                tot = tot + loss.detach()
            return tot

        opt_lb.step(closure)
        rec = _eval("lbfgs", lbfgs_steps)
        if np.isfinite(rec["rel_mean"]) and rec["rel_mean"] <= hist[-1]["rel_mean"]:
            hist.append(rec)
        else:
            model.load_state_dict(best)
    return hist


def adapt_nonabelian_hym_to_moduli(
    model: ConditionalNonAbelianHYMModel,
    data: AmortizedNonAbelianHYMDataset,
    p: Sequence[float] | np.ndarray,
    steps: int = 10,
    n_points: int = 800,
    test: AmortizedNonAbelianHYMDataset | None = None,
    huber: float = 0.05,
) -> tuple[ConditionalNonAbelianHYMModel, dict[str, float]]:
    """Test-time adaptation: ``steps`` L-BFGS iterations of a copy of ``model`` at moduli ``p``
    (training points of ``data``), evaluated on ``test`` (default ``data``)."""
    m = copy.deepcopy(model)
    tk = data.make_task(p)
    ev_data = test or data
    p_list = np.stack([_as_param(p)])
    r0 = amortized_nonabelian_diagnostics(m, ev_data, p_list)[0]["sigma_hym_rel"]
    idx = torch.arange(min(n_points, tk.ds.n), device=tk.ds.device)
    opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=steps, history_size=20, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = _task_loss(m, tk, idx, huber)
        loss.backward()
        return loss

    opt.step(closure)
    r1 = amortized_nonabelian_diagnostics(m, ev_data, p_list)[0]["sigma_hym_rel"]
    if not np.isfinite(r1) or r1 > r0:
        m, r1 = copy.deepcopy(model), r0
    return m, dict(residual_zero_shot=float(r0), residual_adapted=float(r1))
