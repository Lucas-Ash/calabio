"""Phase 7.1: Amortized moduli-conditioned Ricci-flat metric learning.

Turns single-point metric fits into a smooth, differentiable family ``g(z; p)`` over a
region of moduli space ``p = (t, psi)`` (Kahler and/or complex-structure moduli):

  * :class:`ModuliFamily` — a parameterized CY family ``p -> (t(p), X_psi(p), coords(p), scale(p))``
    with canonical builders :func:`slope_zero_family`, :func:`kahler_cone_family`,
    :func:`complex_structure_family` and :func:`product_family` (e.g. a 2D ``(tau, psi)`` slice).
  * :class:`ConditionalPhiNetworkMetric` — exact-Kahler-class conditional potential
    ``g(z; p) = g_ref(z; t(p)) + scale(p) * d dbar phi_theta(z; coords(p))`` with FiLM,
    hypernetwork, concatenation or cross-attention conditioning. For every ``p`` the metric lies exactly in the
    Kahler class ``t(p)`` (``d omega = 0`` identically), and when ``coords`` are projective
    (scale-free) Kahler coordinates the family is exactly scale covariant:
    ``g(z; lambda t) = lambda g(z; t)``.
  * :class:`AmortizedMetricDataset` — multi-task point clouds. Families with a fixed complex
    structure share one point cloud across all Kahler moduli (sampling weights are
    ``t``-independent) and evaluate ``g_ref(t) = sum_f t_f g_f`` in closed form for *any*
    ``t``; complex-structure families carry one common-random-number (CRN) cloud per ``psi``.
  * :func:`train_amortized_metric` — two-stage multi-task trainer (AdamW over random task
    mini-batches -> joint float64 L-BFGS over all anchors).
  * :func:`adapt_to_moduli` — few-step test-time adaptation (L-BFGS at a fixed target ``p*``).
  * :func:`amortized_diagnostics` / :func:`export_amortized_metric` — held-out ``sigma`` and
    exported metric arrays at arbitrary (including unseen) moduli.
"""
from __future__ import annotations

import copy
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn

from calabio.core.device import resolve_device
from calabio.core.linalg3 import det3x3_hermitian, eigvalsh3x3, geodesic_distance3x3
from calabio.geometry.cicy import CICY, pullback
from calabio.geometry.toric import ToricCY
from .moduli import TETRAQUADRIC_BUNDLES, slope_zero_t
from .neural import (
    SpectralFeatureMap,
    _make_activation,
    feature_jets,
    jet_activation,
    jet_affine,
    jet_linear,
    jet_unpack,
    local_wirtinger_hessian,
    supports_jets,
)

Conditioning = Literal["film", "hyper", "concat", "attention"]
ParamVec = np.ndarray


def _as_param(p: float | Sequence[float] | np.ndarray) -> np.ndarray:
    return np.atleast_1d(np.asarray(p, dtype=float)).copy()


# ----------------------------------------------------------------------------
# 1. Moduli families
# ----------------------------------------------------------------------------


@dataclass
class ModuliFamily:
    """A parameterized family of Calabi-Yau metrics problems ``p -> (t, X, coords, scale)``.

    Attributes
    ----------
    name : str
        Human-readable family name.
    param_dim : int
        Dimension of the raw moduli parameter vector ``p``.
    kahler : callable
        ``p -> t`` Kahler class vector (length ``h11``).
    coords : callable
        ``p -> c`` real conditioning coordinates fed to the network encoder.
    scale : callable
        ``p -> s > 0`` overall Kahler scale multiplying ``d dbar phi``. Choosing scale-free
        ``coords`` and ``scale(lambda p) = lambda scale(p)`` makes the family exactly scale
        covariant (``g(lambda t) = lambda g(t)``).
    cy_factory : callable or None
        ``p -> CICY/ToricCY`` when the complex structure varies with ``p``; ``None`` means a fixed
        manifold ``base_cy`` shared by every ``p``.
    cs_key : callable
        ``p -> hashable`` identifying the complex structure (points are shared within a key).
    base_cy : CICY or ToricCY
        Manifold used when ``cy_factory`` is ``None`` (and as a template otherwise).
    sampler_kind : str
        ``make_points`` sampler kind for CICYs (``"auto"``, ``"tetraquadric"``, ...).
    param_names : list of str
        Labels for each component of ``p``.
    """

    name: str
    param_dim: int
    kahler: Callable[[np.ndarray], np.ndarray]
    coords: Callable[[np.ndarray], np.ndarray]
    scale: Callable[[np.ndarray], float]
    base_cy: CICY | ToricCY
    cy_factory: Callable[[np.ndarray], CICY | ToricCY] | None = None
    cs_key: Callable[[np.ndarray], Any] = field(default=lambda p: None)
    sampler_kind: str = "auto"
    param_names: list[str] = field(default_factory=list)

    @property
    def coord_dim(self) -> int:
        return int(len(self.coords(self._probe())))

    def _probe(self) -> np.ndarray:
        return np.ones(self.param_dim, dtype=float)

    @property
    def varies_complex_structure(self) -> bool:
        return self.cy_factory is not None

    def cy(self, p: Sequence[float] | np.ndarray) -> CICY | ToricCY:
        """Return the manifold at moduli ``p``."""
        if self.cy_factory is None:
            return self.base_cy
        return self.cy_factory(_as_param(p))

    def sample_points(
        self,
        p: Sequence[float] | np.ndarray,
        n_samples: int,
        seed: int,
    ) -> dict[str, Any]:
        """Sample integration points on ``X(p)`` with exact ``|Omega|^2`` weights.

        Uses a fixed ``seed`` so that clouds at nearby complex structures are common-random-number
        (CRN) transports of each other: the same random Crofton lines intersected with ``X_psi``,
        whose roots move holomorphically (implicit function theorem) with exact weights.
        """
        from calabio.geometry.sampling import make_points
        from calabio.geometry.toric import make_toric_points

        cy = self.cy(p)
        rng = np.random.default_rng(seed)
        if isinstance(cy, ToricCY):
            return make_toric_points(cy, n_samples=n_samples, rng=rng)
        return make_points(cy, self.sampler_kind, n_samples, rng)


def slope_zero_family(
    cy: CICY,
    bundles: Sequence[Sequence[float]] = TETRAQUADRIC_BUNDLES,
    *,
    sampler_kind: str = "tetraquadric",
) -> ModuliFamily:
    """1D family along the tetraquadric slope-zero curve ``t(tau) = [tau, t1(tau), t2(tau), 1]``.

    The conditioning coordinate is ``log(tau)``, so the ``tau <-> 1/tau`` symmetry of the curve
    acts as the reflection ``log(tau) -> -log(tau)``.
    """
    bund = [list(b) for b in bundles]
    cache: dict[float, np.ndarray] = {}

    def _t(p: np.ndarray) -> np.ndarray:
        tau = float(p[0])
        key = round(tau, 14)
        if key not in cache:
            with warnings.catch_warnings():
                # fsolve's xtol=1e-14 progress warning fires at machine-precision residuals
                warnings.simplefilter("ignore", RuntimeWarning)
                cache[key] = np.asarray(slope_zero_t(tau, bund), dtype=float)
        return cache[key].copy()

    return ModuliFamily(
        name=f"{cy.name} slope-zero curve",
        param_dim=1,
        kahler=_t,
        coords=lambda p: np.array([np.log(float(p[0]))]),
        scale=lambda p: 1.0,
        base_cy=cy,
        sampler_kind=sampler_kind,
        param_names=["tau"],
    )


def kahler_cone_family(cy: CICY | ToricCY, *, sampler_kind: str = "auto") -> ModuliFamily:
    """Full Kahler-cone family ``p = t`` with exact scale covariance.

    Coordinates are the scale-free projective log-moduli ``log(t_a / gm(t))`` and the overall
    scale is the geometric mean ``gm(t) = (prod_a t_a)^(1/h11)``, so ``g(lambda t) = lambda g(t)``
    holds identically for any trained network (the large-volume limit is exact by construction).
    """
    h11 = int(cy.F)

    def _gm(p: np.ndarray) -> float:
        return float(np.exp(np.mean(np.log(np.asarray(p, dtype=float)))))

    return ModuliFamily(
        name=f"{cy.name} Kahler cone",
        param_dim=h11,
        kahler=lambda p: np.asarray(p, dtype=float).copy(),
        coords=lambda p: np.log(np.asarray(p, dtype=float) / _gm(p)),
        scale=_gm,
        base_cy=cy,
        sampler_kind=sampler_kind,
        param_names=[f"t{a}" for a in range(h11)],
    )


def interpolated_cicy(cy0: CICY, cy1: CICY, s: complex, name: str | None = None) -> CICY:
    """Linear complex-structure interpolation ``p_s = p_0 + s (p_1 - p_0)`` of two CICYs with equal configuration."""
    assert cy0.ambient == cy1.ambient and np.array_equal(cy0.degrees, cy1.degrees)
    coeffs = [c0 + s * (c1 - c0) for c0, c1 in zip(cy0.c, cy1.c)]
    return CICY(name or f"{cy0.name}~{cy1.name}(s={s:.4g})", cy0.ambient, cy0.degrees.tolist(), coeffs)


def complex_structure_family(
    cy_of_psi: Callable[[complex], CICY],
    *,
    t: Sequence[float],
    complex_param: bool = False,
    sampler_kind: str = "auto",
    name: str = "complex-structure family",
) -> ModuliFamily:
    """Complex-structure family ``psi -> X_psi`` at fixed Kahler class ``t``.

    With ``complex_param=False`` the parameter is a real ``psi`` (``p = [psi]``); otherwise
    ``p = [Re psi, Im psi]``.
    """
    t_arr = np.asarray(t, dtype=float)

    def _psi(p: np.ndarray) -> complex:
        return complex(p[0], p[1]) if complex_param else complex(p[0], 0.0)

    cache: dict[Any, CICY] = {}

    def _cy(p: np.ndarray) -> CICY:
        key = tuple(np.round(p, 14))
        if key not in cache:
            cache[key] = cy_of_psi(_psi(p))
        return cache[key]

    return ModuliFamily(
        name=name,
        param_dim=2 if complex_param else 1,
        kahler=lambda p: t_arr.copy(),
        coords=lambda p: np.asarray(p, dtype=float).copy(),
        scale=lambda p: 1.0,
        base_cy=cy_of_psi(0.0),
        cy_factory=_cy,
        cs_key=lambda p: tuple(np.round(np.asarray(p, dtype=float), 12)),
        sampler_kind=sampler_kind,
        param_names=["Re psi", "Im psi"] if complex_param else ["psi"],
    )


def product_family(kahler_fam: ModuliFamily, cs_fam: ModuliFamily, name: str | None = None) -> ModuliFamily:
    """Product of a fixed-complex-structure Kahler family and a complex-structure family.

    ``p = (p_K, p_cs)`` with ``t = kahler_fam.kahler(p_K)``, ``X = cs_fam.cy(p_cs)`` and
    concatenated conditioning coordinates — e.g. the 2D ``(tau, psi)`` slice of the tetraquadric.
    """
    dk = kahler_fam.param_dim
    assert cs_fam.cy_factory is not None, "cs_fam must vary the complex structure"
    return ModuliFamily(
        name=name or f"{kahler_fam.name} x {cs_fam.name}",
        param_dim=dk + cs_fam.param_dim,
        kahler=lambda p: kahler_fam.kahler(np.asarray(p)[:dk]),
        coords=lambda p: np.concatenate([kahler_fam.coords(np.asarray(p)[:dk]), cs_fam.coords(np.asarray(p)[dk:])]),
        scale=lambda p: kahler_fam.scale(np.asarray(p)[:dk]),
        base_cy=cs_fam.base_cy,
        cy_factory=lambda p: cs_fam.cy(np.asarray(p)[dk:]),
        cs_key=lambda p: cs_fam.cs_key(np.asarray(p)[dk:]),
        sampler_kind=cs_fam.sampler_kind,
        param_names=list(kahler_fam.param_names) + list(cs_fam.param_names),
    )


# ----------------------------------------------------------------------------
# 2. Conditional exact-Kahler-class potential network
# ----------------------------------------------------------------------------


class ModuliEncoder(nn.Module):
    """Affine-normalized moduli coordinates -> smooth conditioning embedding ``c(p)``."""

    def __init__(
        self,
        coord_dim: int,
        embed_dim: int = 32,
        *,
        center: np.ndarray | None = None,
        width: np.ndarray | None = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        c = np.zeros(coord_dim) if center is None else np.asarray(center, dtype=float)
        w = np.ones(coord_dim) if width is None else np.asarray(width, dtype=float)
        w = np.where(np.abs(w) < 1e-12, 1.0, w)
        self.register_buffer("center", torch.as_tensor(c, dtype=dtype, device=device))
        self.register_buffer("width", torch.as_tensor(w, dtype=dtype, device=device))
        self.net = nn.Sequential(
            nn.Linear(coord_dim, embed_dim, dtype=dtype, device=device),
            nn.Tanh(),
            nn.Linear(embed_dim, embed_dim, dtype=dtype, device=device),
            nn.Tanh(),
        )
        self.embed_dim = embed_dim

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = (coords.to(self.center.dtype) - self.center) / self.width
        return self.net(x)


class ModuliCrossAttention(nn.Module):
    """Smooth cross-attention from point features to a set of moduli tokens.

    The moduli embedding ``c`` is expanded into ``n_tokens`` key/value tokens; every hidden
    feature vector ``h`` queries them, ``h <- h + W_o softmax(q(h) k(c)^T / sqrt(d)) v(c)``.
    ``W_o`` is zero-initialized, so the block is the identity (moduli-independent) at init.
    All operations are ``C^infinity`` so the Wirtinger Hessian of ``phi`` stays smooth.
    """

    def __init__(
        self,
        hidden: int,
        embed_dim: int,
        n_tokens: int = 8,
        d_attn: int = 32,
        n_heads: int = 4,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if d_attn % n_heads:
            raise ValueError("d_attn must be divisible by n_heads")
        self.n_tokens, self.d_attn, self.n_heads = n_tokens, d_attn, n_heads
        self.q = nn.Linear(hidden, d_attn, dtype=dtype, device=device)
        self.kv = nn.Linear(embed_dim, 2 * n_tokens * d_attn, dtype=dtype, device=device)
        self.o = nn.Linear(d_attn, hidden, dtype=dtype, device=device)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        n = h.shape[0]
        H, dh = self.n_heads, self.d_attn // self.n_heads
        q = self.q(h).view(n, H, 1, dh)
        k, v = self.kv(emb).view(n, 2, self.n_tokens, H, dh).unbind(dim=1)
        k = k.transpose(1, 2)  # (n, H, T, dh)
        v = v.transpose(1, 2)
        att = torch.softmax((q * k).sum(-1, keepdim=True) / dh**0.5, dim=2)  # (n, H, T, 1)
        ctx = (att * v).sum(dim=2).reshape(n, self.d_attn)
        return h + self.o(ctx)


class ConditionalPhiNetworkMetric(nn.Module):
    """Moduli-conditioned exact-Kahler-class potential ``g(z; p) = g_ref(t(p)) + s(p) d dbar phi(z; c(p))``.

    Conditioning modes
    ------------------
    ``"film"``
        Feature-wise linear modulation of every hidden layer, ``h <- h * (1 + gamma_l(c)) + beta_l(c)``.
    ``"hyper"``
        Hypernetwork generating the output head ``phi = <w(c), h> + b(c)`` plus FiLM on the first layer.
    ``"concat"``
        Plain concatenation of the moduli embedding to the spectral features.
    ``"attention"``
        Multi-head cross-attention of every hidden layer to learned moduli tokens
        (:class:`ModuliCrossAttention`).

    All conditioning heads are zero-initialized so the untrained model is moduli-independent.
    """

    def __init__(
        self,
        cy: CICY | ToricCY,
        coord_dim: int,
        hidden: int = 64,
        depth: int = 3,
        activation: str = "square",
        conditioning: Conditioning = "film",
        embed_dim: int = 32,
        *,
        coord_center: np.ndarray | None = None,
        coord_width: np.ndarray | None = None,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if conditioning not in ("film", "hyper", "concat", "attention"):
            raise ValueError(f"Unknown conditioning '{conditioning}'")
        dev = torch.device(device)
        self.conditioning = conditioning
        self.coord_dim = int(coord_dim)
        self.hidden = hidden
        self.features = SpectralFeatureMap(cy).to(device=dev)
        self.encoder = ModuliEncoder(
            coord_dim, embed_dim, center=coord_center, width=coord_width, dtype=dtype, device=dev
        )
        self.act = _make_activation(activation)
        in_dim = self.features.out_dim + (embed_dim if conditioning == "concat" else 0)
        self.in_proj = nn.Linear(in_dim, hidden, dtype=dtype, device=dev)
        if conditioning == "concat":
            with torch.no_grad():
                self.in_proj.weight[:, self.features.out_dim :].zero_()
        self.layers = nn.ModuleList(
            [nn.Linear(hidden, hidden, dtype=dtype, device=dev) for _ in range(max(depth - 1, 0))]
        )
        self.out_proj = nn.Linear(hidden, 1, dtype=dtype, device=dev)
        nn.init.normal_(self.out_proj.weight, std=1e-3)
        nn.init.zeros_(self.out_proj.bias)

        n_film = (1 + len(self.layers)) if conditioning == "film" else (1 if conditioning == "hyper" else 0)
        self.film = nn.Linear(embed_dim, 2 * hidden * n_film, dtype=dtype, device=dev) if n_film else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        self.hyper = nn.Linear(embed_dim, hidden + 1, dtype=dtype, device=dev) if conditioning == "hyper" else None
        if self.hyper is not None:
            nn.init.zeros_(self.hyper.weight)
            nn.init.zeros_(self.hyper.bias)
        # Optional exact-Kahler-class base metric provider (e.g. InterpolatedAlgebraicReference);
        # ``None`` uses the Fubini-Study reference g_ref(t).
        self.reference: Any = None
        self.attn = (
            nn.ModuleList(
                [ModuliCrossAttention(hidden, embed_dim, dtype=dtype, device=dev) for _ in range(1 + len(self.layers))]
            )
            if conditioning == "attention"
            else None
        )
        # Taylor-mode d dbar phi (one jet forward pass); attention conditioning uses nested autograd.
        self.taylor = True

    # -- properties -----------------------------------------------------------

    @property
    def device(self) -> torch.device:
        return self.out_proj.weight.device

    @property
    def param_dtype(self) -> torch.dtype:
        return self.out_proj.weight.dtype

    # -- forward --------------------------------------------------------------

    def phi(self, Z: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Evaluate ``phi_theta(Z; c)`` for ``Z (n, nh)`` and ``coords (n, coord_dim)`` or ``(coord_dim,)``."""
        h, emb = self.hidden_features(Z, coords)
        out = self.out_proj(h).squeeze(-1)
        if self.hyper is not None:
            hw = self.hyper(emb)
            out = out + (hw[:, :-1] * h).sum(dim=1) + hw[:, -1]
        return out

    def output_weights(self, coords: torch.Tensor) -> torch.Tensor:
        """Effective linear read-out ``w(c)`` with ``phi = <w(c), h(z; c)> + b(c)``, shape ``(hidden,)``."""
        w = self.out_proj.weight[0]
        if self.hyper is not None:
            c = coords.to(device=w.device, dtype=w.dtype).reshape(1, -1)
            w = w + self.hyper(self.encoder(c))[0, :-1]
        return w

    def hidden_features(self, Z: torch.Tensor, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Last hidden layer ``h(z; c)`` (``phi`` is linear in it) and the moduli embedding."""
        x = self.features(Z)
        if x.dtype != self.param_dtype:
            x = x.to(self.param_dtype)
        cvec = coords.to(device=x.device, dtype=self.param_dtype)
        if cvec.ndim == 1:
            cvec = cvec.unsqueeze(0).expand(x.shape[0], -1)
        emb = self.encoder(cvec)  # (n, E)

        if self.conditioning == "concat":
            x = torch.cat((x, emb), dim=1)
        mods = self.film(emb).chunk(2 * ((1 + len(self.layers)) if self.conditioning == "film" else 1), dim=1) if self.film is not None else ()

        h = self.act(self.in_proj(x))
        if mods:
            h = h * (1.0 + mods[0]) + mods[1]
        if self.attn is not None:
            h = self.attn[0](h, emb)
        for li, layer in enumerate(self.layers):
            u = self.act(layer(h))
            if self.conditioning == "film":
                u = u * (1.0 + mods[2 * (li + 1)]) + mods[2 * (li + 1) + 1]
            h = h + u
            if self.attn is not None:
                h = self.attn[li + 1](h, emb)
        return h, emb

    @property
    def uses_taylor(self) -> bool:
        """Whether :meth:`metric_pullback` takes the Taylor-mode (jet) path."""
        return bool(getattr(self, "taylor", False)) and self.attn is None and supports_jets(self.act)

    def _ddbar_phi_jet(self, Z: torch.Tensor, J: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Taylor-mode ``d_a d_bbar phi (n, 3, 3)``; mirrors :meth:`hidden_features` + :meth:`phi`.

        FiLM / hyper-network modulations depend only on the moduli, so they act on every jet copy
        (shifts and biases on the value copy only); concatenated embeddings have zero derivatives.
        """
        T = feature_jets(self.features, Z, J).to(self.param_dtype)
        n = T.shape[0]
        cvec = coords.to(device=T.device, dtype=self.param_dtype)
        if cvec.ndim == 1:
            cvec = cvec.unsqueeze(0).expand(n, -1)
        emb = self.encoder(cvec)
        if self.conditioning == "concat":
            e = torch.zeros(n, T.shape[1], emb.shape[1], dtype=T.dtype, device=T.device)
            e[:, 0] = emb
            T = torch.cat((T, e), dim=2)
        n_mod = 2 * ((1 + len(self.layers)) if self.conditioning == "film" else 1)
        mods = self.film(emb).chunk(n_mod, dim=1) if self.film is not None else ()

        h = jet_activation(self.act, jet_linear(T, self.in_proj))
        if mods:
            h = jet_affine(h, 1.0 + mods[0], mods[1])
        for li, layer in enumerate(self.layers):
            u = jet_activation(self.act, jet_linear(h, layer))
            if self.conditioning == "film":
                u = jet_affine(u, 1.0 + mods[2 * (li + 1)], mods[2 * (li + 1) + 1])
            h = h + u
        _, _, Dh = jet_unpack(h)  # (n, 3, 3, hidden) complex
        w = self.out_proj.weight[0].expand(n, -1)
        if self.hyper is not None:
            w = w + self.hyper(emb)[:, :-1]
        return (Dh * w.to(Dh.dtype)[:, None, None, :]).sum(-1)

    def metric_pullback(
        self,
        Z: torch.Tensor,
        J: torch.Tensor,
        g_ref: torch.Tensor,
        coords: torch.Tensor,
        scale: float | torch.Tensor = 1.0,
        create_graph: bool = True,
    ) -> torch.Tensor:
        """Return ``g = g_ref + scale * d dbar phi(Z; coords)`` of shape ``(n, 3, 3)`` (complex128)."""
        work_complex = torch.complex64 if self.param_dtype == torch.float32 else torch.complex128
        Z_w = Z.to(work_complex)
        J_w = J.to(work_complex)
        c_w = coords.to(device=Z.device)
        if self.uses_taylor:
            with torch.set_grad_enabled(create_graph and torch.is_grad_enabled()):
                dd_phi = self._ddbar_phi_jet(Z_w, J_w, c_w)
        else:
            dd_phi = local_wirtinger_hessian(lambda Zl: self.phi(Zl, c_w), Z_w, J_w, create_graph=create_graph)
        return g_ref.to(torch.complex128) + scale * dd_phi.to(torch.complex128)


def make_conditional_model(
    family: ModuliFamily,
    train_params: Sequence[Sequence[float]] | np.ndarray,
    **kwargs: Any,
) -> ConditionalPhiNetworkMetric:
    """Build a :class:`ConditionalPhiNetworkMetric` whose encoder is normalized to the training moduli range."""
    C = np.stack([family.coords(_as_param(p)) for p in train_params])
    center = 0.5 * (C.max(axis=0) + C.min(axis=0))
    width = 0.5 * (C.max(axis=0) - C.min(axis=0))
    return ConditionalPhiNetworkMetric(
        family.base_cy,
        coord_dim=C.shape[1],
        coord_center=center,
        coord_width=width,
        **kwargs,
    )


# ----------------------------------------------------------------------------
# 3. Multi-task amortized dataset
# ----------------------------------------------------------------------------


class _Cloud:
    """One point cloud on a fixed complex structure with closed-form ``g_ref(t)``."""

    def __init__(self, cy: CICY | ToricCY, pts: dict[str, Any], device: torch.device) -> None:
        self.cy = cy
        self.pts = pts
        self.n = len(pts["w"])
        self.device = device
        self.rho_degree = float(pts.get("rho_degree", 1.0))
        self.Z = torch.from_numpy(pts["Z"]).to(device=device, dtype=torch.complex128)
        self.J = torch.from_numpy(pts["J"]).to(device=device, dtype=torch.complex128)
        self.dpb2 = torch.from_numpy(np.asarray(pts["dpb2"], dtype=np.float64)).to(device=device)
        self.w = torch.from_numpy(np.asarray(pts["w"], dtype=np.float64)).to(device=device)
        self.Drho = torch.from_numpy(np.asarray(pts["Drho"], dtype=np.float64)).to(device=device)
        self.W = float(self.w.sum().item())
        self.ess = float(pts.get("ess", np.nan))
        # Linear FS decomposition g_ref(t) = sum_f t_f g_f is exact for products of P^n
        self.linear = isinstance(cy, CICY)
        self._gref_cache: dict[tuple[float, ...], torch.Tensor] = {}
        if self.linear:
            gf = []
            for f in range(cy.F):
                e = np.zeros(cy.F)
                e[f] = 1.0
                gf.append(pullback(cy.fs_G(pts["Z"], e), pts["J"]))
            self.g_f = torch.from_numpy(np.stack(gf, 1)).to(device=device, dtype=torch.complex128)  # (n, F, 3, 3)

    def g_ref(self, t: np.ndarray, idx: torch.Tensor | slice | None = None) -> torch.Tensor:
        sel = slice(None) if idx is None else idx
        if self.linear:
            t_t = torch.as_tensor(np.asarray(t, dtype=float), dtype=torch.float64, device=self.device).to(torch.complex128)
            return torch.einsum("f,nfij->nij", t_t, self.g_f[sel])
        key = tuple(np.round(np.asarray(t, dtype=float), 14))
        if key not in self._gref_cache:
            g_np = pullback(self.cy.fs_G(self.pts["Z"], np.asarray(t, dtype=float)), self.pts["J"])
            self._gref_cache[key] = torch.from_numpy(g_np).to(device=self.device, dtype=torch.complex128)
        return self._gref_cache[key][sel]


@dataclass
class _Task:
    p: np.ndarray
    t: np.ndarray
    coords: torch.Tensor
    scale: float
    cloud: _Cloud
    cache_ref: bool = False


class AmortizedMetricDataset:
    """Multi-task training/evaluation data for an amortized metric over a :class:`ModuliFamily`.

    Parameters
    ----------
    family : ModuliFamily
    params : sequence of moduli vectors ``p`` (the training anchors).
    n_samples : int
        Sampler draws per complex structure (the tetraquadric sampler yields 2 points per draw).
    seed : int
        CRN seed shared by all complex structures (smooth transport of clouds along ``psi``).
    shared_points : dict, optional
        Pre-sampled points to reuse for a fixed-complex-structure family.
    """

    def __init__(
        self,
        family: ModuliFamily,
        params: Sequence[Sequence[float]] | np.ndarray,
        *,
        n_samples: int = 2000,
        seed: int = 0,
        shared_points: dict[str, Any] | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.family = family
        self.device = resolve_device(device)
        self.clouds: dict[Any, _Cloud] = {}
        self.tasks: list[_Task] = []
        self.n_samples = n_samples
        self.seed = seed
        self._shared = shared_points
        for p in params:
            self.add_task(p)

    def cloud_for(self, p: Sequence[float] | np.ndarray) -> _Cloud:
        p_arr = _as_param(p)
        key = self.family.cs_key(p_arr) if self.family.varies_complex_structure else None
        if key not in self.clouds:
            if self._shared is not None and not self.family.varies_complex_structure:
                pts = self._shared
            else:
                pts = self.family.sample_points(p_arr, self.n_samples, self.seed)
            self.clouds[key] = _Cloud(self.family.cy(p_arr), pts, self.device)
        return self.clouds[key]

    def make_task(self, p: Sequence[float] | np.ndarray) -> _Task:
        p_arr = _as_param(p)
        return _Task(
            p=p_arr,
            t=np.asarray(self.family.kahler(p_arr), dtype=float),
            coords=torch.as_tensor(self.family.coords(p_arr), dtype=torch.float64, device=self.device),
            scale=float(self.family.scale(p_arr)),
            cloud=self.cloud_for(p_arr),
        )

    def add_task(self, p: Sequence[float] | np.ndarray) -> _Task:
        task = self.make_task(p)
        task.cache_ref = True
        self.tasks.append(task)
        return task

    @property
    def params(self) -> np.ndarray:
        return np.stack([tk.p for tk in self.tasks])


# ----------------------------------------------------------------------------
# 4. Losses, diagnostics, export
# ----------------------------------------------------------------------------


def _task_metric(
    model: ConditionalPhiNetworkMetric,
    task: _Task,
    idx: torch.Tensor | slice | None = None,
    create_graph: bool = True,
) -> torch.Tensor:
    cl = task.cloud
    sel = slice(None) if idx is None else idx
    return model.metric_pullback(
        cl.Z[sel], cl.J[sel], _base_metric(model, task, sel), task.coords, task.scale, create_graph=create_graph
    )


def _base_metric(model: ConditionalPhiNetworkMetric, task: _Task, sel: Any) -> torch.Tensor:
    """Base metric of ``model`` on ``task``: the attached reference if any, else Fubini-Study ``g_ref(t)``."""
    ref = getattr(model, "reference", None)
    cl = task.cloud
    if ref is None:
        return cl.g_ref(task.t, sel)
    if task.cache_ref:
        return ref.g_cached(cl, task.p, task.t, sel)
    return ref.g(cl.Z[sel], cl.J[sel], task.p, task.t)


def _ma_l2(g: torch.Tensor, dpb2: torch.Tensor, w: torch.Tensor, eig_floor: float = 1e-4) -> torch.Tensor:
    """Scale-invariant Monge-Ampere L2 loss ``<(eta/<eta> - 1)^2>`` plus HPD barrier (per task)."""
    ev = eigvalsh3x3(g)
    # Barrier relative to the metric scale so that it is scale-covariant
    scale = ev[:, -1].detach().mean()
    barrier = 10.0 * (torch.relu(eig_floor * scale - ev[:, 0]) / scale).pow(2).mean()
    eta = det3x3_hermitian(g) * dpb2
    eta_mean = (w * eta).sum() / w.sum()
    ratio = eta / torch.clamp(eta_mean, min=1e-300) - 1.0
    return (w * ratio**2).sum() / w.sum() + barrier


@torch.no_grad()
def _sigma_from_eta(eta: torch.Tensor, w: torch.Tensor) -> float:
    w_sum = w.sum()
    return float((w * (eta / ((w * eta).sum() / w_sum) - 1.0).abs()).sum() / w_sum)


def task_diagnostics(
    model: ConditionalPhiNetworkMetric,
    task: _Task,
    chunk: int = 8192,
) -> dict[str, float]:
    """Held-out Ricci-flatness diagnostics of ``model`` on a single task (moduli point)."""
    cl = task.cloud
    has_ref = getattr(model, "reference", None) is not None
    etas, etafs, etarefs, vols, dels, mineig = [], [], [], [], [], []
    for a in range(0, cl.n, chunk):
        sl = slice(a, min(a + chunk, cl.n))
        g = _task_metric(model, task, sl, create_graph=False).detach()
        gref = cl.g_ref(task.t, sl)
        with torch.no_grad():
            dg = det3x3_hermitian(g)
            etas.append(dg * cl.dpb2[sl])
            etafs.append(det3x3_hermitian(gref) * cl.dpb2[sl])
            if has_ref:
                etarefs.append(det3x3_hermitian(_base_metric(model, task, sl)) * cl.dpb2[sl])
            vols.append(dg / cl.Drho[sl])
            dels.append(geodesic_distance3x3(gref, g))
            ev = eigvalsh3x3(g)
            mineig.append(ev[:, 0] / torch.clamp(ev[:, -1], min=1e-300))
    w = cl.w
    extra = dict(sigma_base=_sigma_from_eta(torch.cat(etarefs), w)) if has_ref else {}
    return dict(
        **extra,
        sigma=_sigma_from_eta(torch.cat(etas), w),
        sigma_FS=_sigma_from_eta(torch.cat(etafs), w),
        volume_mc=float(cl.rho_degree * torch.cat(vols).mean()),
        volume_exact=float(cl.cy.kappa(task.t)),
        delta=float((w * torch.cat(dels)).sum() / w.sum()),
        min_eig_ratio=float(torch.cat(mineig).min()),
    )


def amortized_diagnostics(
    model: ConditionalPhiNetworkMetric,
    data: AmortizedMetricDataset,
    params: Sequence[Sequence[float]] | np.ndarray | None = None,
    chunk: int = 8192,
) -> list[dict[str, Any]]:
    """Evaluate diagnostics at each moduli point in ``params`` (default: the dataset's tasks).

    Moduli not in ``data`` are evaluated zero-shot on the dataset's point cloud for the matching
    complex structure (sampled on demand for new complex structures).
    """
    tasks = data.tasks if params is None else [data.make_task(p) for p in params]
    out = []
    for task in tasks:
        d = task_diagnostics(model, task, chunk=chunk)
        d.update(p=task.p.tolist(), t=task.t.tolist())
        out.append(d)
    return out


def export_amortized_metric(
    model: ConditionalPhiNetworkMetric,
    family: ModuliFamily,
    p: Sequence[float] | np.ndarray,
    pts: dict[str, np.ndarray],
    chunk: int = 4096,
) -> np.ndarray:
    """Evaluate ``g(z; p)`` on arbitrary points ``pts`` (on ``X(p)``) and return ``(n, 3, 3)`` complex128."""
    p_arr = _as_param(p)
    t = np.asarray(family.kahler(p_arr), dtype=float)
    cy = family.cy(p_arr)
    dev = model.device
    coords = torch.as_tensor(family.coords(p_arr), dtype=torch.float64, device=dev)
    scale = float(family.scale(p_arr))
    n = len(pts["Z"])
    out = []
    for a in range(0, n, chunk):
        sl = slice(a, min(a + chunk, n))
        Z_t = torch.from_numpy(pts["Z"][sl]).to(device=dev, dtype=torch.complex128)
        J_t = torch.from_numpy(pts["J"][sl]).to(device=dev, dtype=torch.complex128)
        if getattr(model, "reference", None) is not None:
            gref_t = model.reference.g(Z_t, J_t, p_arr, t)
        else:
            gref_t = torch.from_numpy(pullback(cy.fs_G(pts["Z"][sl], t), pts["J"][sl])).to(device=dev, dtype=torch.complex128)
        g = model.metric_pullback(
            Z_t,
            J_t,
            gref_t,
            coords,
            scale,
            create_graph=False,
        ).detach()
        out.append(g.cpu().numpy())
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------
# 5. Multi-task trainer & few-step test-time adaptation
# ----------------------------------------------------------------------------


def _full_batch_closure(
    model: ConditionalPhiNetworkMetric,
    tasks: Sequence[_Task],
    chunk: int,
) -> torch.Tensor:
    """Accumulate exact full-batch multi-task MA-L2 loss gradients; returns the mean loss.

    Each task's loss is ``W A2 / A1^2 - 1`` with ``A1 = sum w eta``, ``A2 = sum w eta^2``. When a
    task does not fit into one chunk, the exact gradient is obtained via the two-pass surrogate
    ``c2 sum(w eta^2) - c1 sum(w eta)`` with detached ``c1, c2`` (identical gradient).
    """
    total = torch.zeros((), dtype=torch.float64, device=model.device)
    inv_k = 1.0 / len(tasks)
    for task in tasks:
        cl = task.cloud
        if cl.n <= chunk:
            g = _task_metric(model, task, None, create_graph=True)
            loss = _ma_l2(g, cl.dpb2, cl.w) * inv_k
            loss.backward()
            total = total + loss.detach()
            continue
        A1 = torch.zeros((), dtype=torch.float64, device=model.device)
        A2 = torch.zeros((), dtype=torch.float64, device=model.device)
        for a in range(0, cl.n, chunk):
            sl = slice(a, min(a + chunk, cl.n))
            g = _task_metric(model, task, sl, create_graph=False).detach()
            e = det3x3_hermitian(g) * cl.dpb2[sl]
            A1 = A1 + (cl.w[sl] * e).sum()
            A2 = A2 + (cl.w[sl] * e**2).sum()
        W = cl.W
        c2 = W / torch.clamp(A1**2, min=1e-300)
        c1 = 2.0 * W * A2 / torch.clamp(A1**3, min=1e-300)
        bar_tot = torch.zeros((), dtype=torch.float64, device=model.device)
        for a in range(0, cl.n, chunk):
            sl = slice(a, min(a + chunk, cl.n))
            g = _task_metric(model, task, sl, create_graph=True)
            ev = eigvalsh3x3(g)
            sc = ev[:, -1].detach().mean()
            bar = 10.0 * (torch.relu(1e-4 * sc - ev[:, 0]) / sc).pow(2).sum() / cl.n
            e = det3x3_hermitian(g) * cl.dpb2[sl]
            sur = (c2 * (cl.w[sl] * e**2).sum() - c1 * (cl.w[sl] * e).sum() + bar) * inv_k
            sur.backward()
            bar_tot = bar_tot + bar.detach()
        total = total + (W * A2 / torch.clamp(A1**2, min=1e-300) - 1.0 + bar_tot) * inv_k
    return total


def train_amortized_metric(
    model: ConditionalPhiNetworkMetric,
    train: AmortizedMetricDataset,
    test: AmortizedMetricDataset | None = None,
    *,
    adam_epochs: int = 60,
    batch_size: int = 2048,
    tasks_per_step: int = 4,
    lr: float = 3e-3,
    weight_decay: float = 0.0,
    adam_fp32: bool = True,
    lbfgs_steps: int = 60,
    lbfgs_log_every: int = 20,
    lbfgs_chunk: int = 8192,
    continuous_sampler: Callable[[np.random.Generator], np.ndarray] | None = None,
    lbfgs_data: AmortizedMetricDataset | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Two-stage multi-task trainer for :class:`ConditionalPhiNetworkMetric`.

    Stage 1 (AdamW): every step draws ``tasks_per_step`` moduli — uniformly from the training
    anchors, or from ``continuous_sampler(rng)`` for fixed-complex-structure families (true
    continuous amortization) — and a random point mini-batch per task; the per-task normalized
    MA loss is averaged. Stage 2 (float64 L-BFGS): exact full-batch joint loss over all anchors.

    ``lbfgs_data`` optionally supplies a smaller (sub-sampled) dataset with the same anchors for the
    full-batch L-BFGS stage, whose cost scales with ``n_tasks x n_points``.

    Returns a history list with the mean/max held-out ``sigma`` over the ``test`` tasks.
    """
    dev = train.device
    model.to(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    rng = np.random.default_rng(seed)
    test = test if test is not None else train
    t0 = time.perf_counter()

    def _eval() -> dict[str, float]:
        sig = [task_diagnostics(model, tk)["sigma"] for tk in test.tasks]
        return dict(sigma_mean=float(np.mean(sig)), sigma_max=float(np.max(sig)), sigmas=sig)

    hist: list[dict[str, Any]] = [dict(stage="init", step=0, time=0.0, **_eval())]

    if adam_epochs > 0:
        if adam_fp32:
            model.to(torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        n_ref = max(cl.n for cl in train.clouds.values())
        steps_per_epoch = max(1, n_ref // batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(adam_epochs * steps_per_epoch, 1), eta_min=lr * 0.05
        )
        log_interval = max(1, adam_epochs // 6)
        for ep in range(1, adam_epochs + 1):
            last = 0.0
            for _ in range(steps_per_epoch):
                opt.zero_grad()
                loss_tot = 0.0
                for _k in range(tasks_per_step):
                    if continuous_sampler is not None and not train.family.varies_complex_structure:
                        task = train.make_task(continuous_sampler(rng))
                    else:
                        task = train.tasks[int(rng.integers(len(train.tasks)))]
                    cl = task.cloud
                    idx = torch.randint(0, cl.n, (min(batch_size, cl.n),), generator=gen, device=dev)
                    g = _task_metric(model, task, idx, create_graph=True)
                    loss = _ma_l2(g, cl.dpb2[idx], cl.w[idx]) / tasks_per_step
                    loss.backward()
                    loss_tot += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                opt.step()
                sched.step()
                last = loss_tot
            if ep % log_interval == 0 or ep == adam_epochs:
                ev = _eval()
                hist.append(dict(stage="adam", step=ep, loss=last, time=time.perf_counter() - t0, **ev))
                if verbose:
                    print(
                        f"  [Amortized Adam ep {ep:3d}/{adam_epochs}] loss={last:.3e} "
                        f"sigma_mean={ev['sigma_mean']:.4e} sigma_max={ev['sigma_max']:.4e} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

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

        def closure() -> torch.Tensor:
            opt_lb.zero_grad()
            return _full_batch_closure(model, (lbfgs_data or train).tasks, lbfgs_chunk)

        best = hist[-1]["sigma_mean"]
        best_state = copy.deepcopy(model.state_dict())
        for outer in range(max(1, lbfgs_steps // lbfgs_log_every)):
            opt_lb.step(closure)
            ev = _eval()
            it = (outer + 1) * lbfgs_log_every
            hist.append(dict(stage="lbfgs", step=it, time=time.perf_counter() - t0, **ev))
            if verbose:
                print(
                    f"  [Amortized LBFGS it {it:3d}/{lbfgs_steps}] sigma_mean={ev['sigma_mean']:.4e} "
                    f"sigma_max={ev['sigma_max']:.4e} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
            if np.isfinite(ev["sigma_mean"]) and ev["sigma_mean"] < best:
                best = ev["sigma_mean"]
                best_state = copy.deepcopy(model.state_dict())
            if not np.isfinite(ev["sigma_mean"]):
                break
        model.load_state_dict(best_state)
    return hist


def adapt_to_moduli(
    model: ConditionalPhiNetworkMetric,
    data: AmortizedMetricDataset,
    p: Sequence[float] | np.ndarray,
    *,
    steps: int = 10,
    test: AmortizedMetricDataset | None = None,
    chunk: int = 8192,
    inplace: bool = False,
) -> tuple[ConditionalPhiNetworkMetric, dict[str, Any]]:
    """Few-step test-time adaptation at a fixed target moduli point ``p*``.

    Runs exactly ``steps`` float64 L-BFGS iterations (strong-Wolfe line search) of the
    single-task MA loss on ``data``'s cloud at ``p*``, starting from the amortized weights.
    Returns ``(adapted_model, report)`` with held-out ``sigma`` before/after on ``test``
    (defaults to ``data``). The original model is untouched unless ``inplace=True``.
    """
    m = model if inplace else copy.deepcopy(model)
    m.to(torch.float64)
    state0 = copy.deepcopy(m.state_dict())
    task = data.make_task(p)
    eval_task = (test or data).make_task(p)
    # The base metric does not depend on the network weights: evaluate it once per cloud
    task.cache_ref = eval_task.cache_ref = True
    t0 = time.perf_counter()
    sig0 = task_diagnostics(m, eval_task, chunk=chunk)["sigma"]
    opt = torch.optim.LBFGS(
        list(m.parameters()),
        lr=1.0,
        max_iter=int(steps),
        history_size=max(10, int(steps)),
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-14,
        tolerance_change=1e-16,
    )
    n_eval = [0]

    def closure() -> torch.Tensor:
        opt.zero_grad()
        n_eval[0] += 1
        return _full_batch_closure(m, [task], chunk)

    opt.step(closure)
    sig1 = task_diagnostics(m, eval_task, chunk=chunk)["sigma"]
    if not np.isfinite(sig1) or sig1 > sig0:
        # Never return a worse model than the amortized prediction
        m.load_state_dict(state0)
        sig1 = sig0
    return m, dict(
        p=_as_param(p).tolist(),
        sigma_zero_shot=float(sig0),
        sigma_adapted=float(sig1),
        lbfgs_iterations=int(steps),
        function_evals=int(n_eval[0]),
        time=time.perf_counter() - t0,
    )
