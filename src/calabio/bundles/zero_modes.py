"""Bundle-valued (0,1)-forms, P^1 dbar-primitives, ambient zero modes, and harmonic projection."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch

from calabio.bases.tensor import TensorBasis
from calabio.core.device import DeviceContext
from calabio.geometry.cicy import CICY
from calabio.operators.background import Geometry
from calabio.operators.hym import H0

# Canonical rank-3 line-bundle model on the tetraquadric:
#   L1 = O(0, 0, -2, 1)    type 1 (h^1 = 2)
#   L2 = O(1, -2, 0, 0)    type 1 (h^1 = 2)
#   L3 = O(-1, 2, 2, -1)   type 2 (h^1 = 4)
MODEL: list[tuple[int, int, int, int]] = [
    (0, 0, -2, 1),
    (1, -2, 0, 0),
    (-1, 2, 2, -1),
]


def kappa_coeffs(
    Z: np.ndarray,
    block: slice,
    k: int = 0,
    beta: Sequence[int] | None = None,
) -> np.ndarray:
    """Homogeneous ``dZbar``-coefficients of ``xbar^beta (xbar_0 dxbar_1 - xbar_1 dxbar_0)/|x|^{2(k+2)}``
    on a ``P^1`` factor (weight ``-(k + 2)``). ``beta`` is an exponent tuple with ``|beta| = k``.
    """
    x = Z[:, block]
    r2 = np.sum(np.abs(x) ** 2, 1)
    pre = (
        np.ones(len(Z), complex)
        if beta is None
        else np.prod(np.conj(x) ** np.array(beta), 1)
    )
    pre = pre / r2 ** (k + 2)
    c = np.zeros(Z.shape, complex)
    c[:, block.start] = -np.conj(x[:, 1]) * pre
    c[:, block.start + 1] = np.conj(x[:, 0]) * pre
    return c


def dbar_primitive_P1(
    e: Sequence[int],
    beta: Sequence[int],
    k: int = 1,
    m: int = 2,
) -> tuple[list[tuple[int, int]], np.ndarray, int]:
    """Find ``mu = sum c_{ij} x1^i x0^{(m-1)-i} xbar1^j xbar0^{m-j} / |x|^{2m}``
    with ``dbar mu = x^e xbar^beta kappa_0 / |x|^{2(k+2)}``, ``|e| = 2``, ``|beta| = k = 1``.

    Solved exactly in the patch ``x0 = 1`` (``w = x1``) by matching polynomial coefficients of
        ``P_wbar (1 + w wbar) - m w P = w^{e1} wbar^{beta1} (1 + w wbar)^{m+1-(k+2)}``.
    """
    nh, na = m, m + 1  # P has deg_w <= m - 1, deg_wbar <= m
    unk = [(i, j) for i in range(nh) for j in range(na)]
    rows: dict[tuple[int, int], np.ndarray] = {}

    def add(key: tuple[int, int], col: int, val: float) -> None:
        rows.setdefault(key, np.zeros(len(unk), complex))[col] += val

    for col, (i, j) in enumerate(unk):
        if j > 0:  # P_wbar (1 + w wbar)
            add((i, j - 1), col, j)
            add((i + 1, j), col, j)
        add((i + 1, j), col, -m)  # - m w P

    extra = m + 1 - (k + 2)  # (1 + w wbar)^extra
    target: dict[tuple[int, int], int] = {}
    for r in range(extra + 1):
        key = (e[1] + r, beta[1] + r)
        target[key] = target.get(key, 0) + math.comb(extra, r)
    keys = sorted(set(rows) | set(target))
    A = np.array([rows.get(kk, np.zeros(len(unk))) for kk in keys])
    b = np.array([target.get(kk, 0) for kk in keys], complex)
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    err = np.linalg.norm(A @ c - b)
    assert err < 1e-10, f"no primitive in this ansatz (residual {err})"
    return unk, c, m


def eval_primitive(
    Z: np.ndarray,
    block: slice,
    prim: tuple[list[tuple[int, int]], np.ndarray, int],
) -> np.ndarray:
    """Evaluate a ``P^1`` ``dbar``-primitive returned by :func:`dbar_primitive_P1`."""
    unk, c, m = prim
    x = Z[:, block]
    r2 = np.sum(np.abs(x) ** 2, 1)
    out = np.zeros(len(Z), complex)
    for (i, j), cc in zip(unk, c):
        out += (
            cc
            * x[:, 1] ** i
            * x[:, 0] ** (m - 1 - i)
            * np.conj(x[:, 1]) ** j
            * np.conj(x[:, 0]) ** (m - j)
        )
    return out / r2**m


def _pull_01(coeff: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Local ``(0, 1)`` components of ``sum_m coeff_m dZbar_m``."""
    return np.einsum("nm,nma->na", coeff, np.conj(J))


def ambient_zero_modes(
    cy: CICY,
    Z: np.ndarray,
    J: np.ndarray,
    alt: bool = False,
) -> list[np.ndarray]:
    """Explicit ambient representatives for ``H^1(X, L_k)`` in the tetraquadric model.

    Returns a list of 3 arrays of shapes ``(n, 3, 2)``, ``(n, 3, 2)``, ``(n, 3, 4)``.
    Setting ``alt=True`` chooses the alternative Koszul representative for ``L3``
    (differing by a ``dbar``-exact form).
    """
    b = cy.blocks
    modes: list[np.ndarray] = []
    # L1 = O(0, 0, -2, 1)
    k2 = kappa_coeffs(Z, b[2])
    modes.append(
        np.stack([_pull_01(k2 * Z[:, b[3]][:, c : c + 1], J) for c in range(2)], 2)
    )
    # L2 = O(1, -2, 0, 0)
    k1 = kappa_coeffs(Z, b[1])
    modes.append(
        np.stack([_pull_01(k1 * Z[:, b[0]][:, c : c + 1], J) for c in range(2)], 2)
    )
    # L3 = O(-1, 2, 2, -1) (type 2 via Koszul)
    E, cE = cy.E[0], cy.c[0]
    exps2 = [(2, 0), (1, 1), (0, 2)]
    betas = [(1, 0), (0, 1)]
    prim = {(e, bb): dbar_primitive_P1(e, bb) for e in exps2 for bb in betas}
    mu_x0 = {key: eval_primitive(Z, b[0], pr) for key, pr in prim.items()}
    mu_x3 = {key: eval_primitive(Z, b[3], pr) for key, pr in prim.items()}
    nu3 = []
    for beta in betas:
        for gamma in betas:
            coeff = np.zeros(Z.shape, complex)
            for e, ce in zip(E, cE):
                e0, e1, e2, e3 = (tuple(e[blk]) for blk in b)
                mono12 = np.prod(Z[:, b[1]] ** np.array(e1), 1) * np.prod(
                    Z[:, b[2]] ** np.array(e2), 1
                )
                if not alt:
                    k3 = kappa_coeffs(Z, b[3], k=1, beta=gamma)
                    coeff += (
                        ce
                        * (
                            mono12
                            * mu_x0[(e0, beta)]
                            * np.prod(Z[:, b[3]] ** np.array(e3), 1)
                        )[:, None]
                        * k3
                    )
                else:
                    k0 = kappa_coeffs(Z, b[0], k=1, beta=beta)
                    coeff -= (
                        ce
                        * (
                            mono12
                            * mu_x3[(e3, gamma)]
                            * np.prod(Z[:, b[0]] ** np.array(e0), 1)
                        )[:, None]
                        * k0
                    )
            nu3.append(_pull_01(coeff, J))
    modes.append(np.stack(nu3, 2))
    return modes


def harmonic_projection(
    geo: Geometry,
    d: Sequence[int],
    nu0: np.ndarray,
    psi: np.ndarray,
    Js: int,
    chunk: int = 2000,
    basis_cls: Any = TensorBasis,
    *,
    ctx: DeviceContext | None = None,
    device: str | torch.device | None = None,
) -> tuple[Any, np.ndarray]:
    """Compute coefficients ``x (B, h)`` of ``s = sum x_b s_b`` minimizing ``||nu0 + dbar s||_{H,g}``.

    The Hermitian fiber metric is ``H = H_0 exp(-psi)``. Uses ``TensorBasis`` by default
    (or any class with ``.sections(cy, d, Js)`` and ``.eval(Z, J) -> {'P': ...}``).
    """
    basis = basis_cls.sections(geo.cy, d, Js)
    B, h = basis.B, nu0.shape[2]
    use_ctx = ctx if ctx is not None else (
        DeviceContext.create(device=device, precision="fp64") if device is not None else geo.ctx
    )
    if use_ctx is not None and hasattr(basis, "eval_torch"):
        M_t = torch.zeros((B, B), device=use_ctx.device, dtype=use_ctx.geometry_complex_dtype)
        r_t = torch.zeros((B, h), device=use_ctx.device, dtype=use_ctx.geometry_complex_dtype)
        wt_full = np.sqrt(geo.v * H0(geo.cy, geo.Z, d) * np.exp(-psi))
        with torch.no_grad():
            for sl, ch in geo.torch_chunks(chunk, use_ctx):
                P = basis.eval_torch(ch["Z"], ch["J"])["P"]
                RT = ch["R"].transpose(1, 2)
                wt = torch.from_numpy(wt_full[sl]).to(
                    device=use_ctx.device, dtype=use_ctx.geometry_real_dtype
                )[:, None, None]
                nu_ch = torch.from_numpy(nu0[sl]).to(
                    device=use_ctx.device, dtype=use_ctx.geometry_complex_dtype
                )
                A = (RT @ P * wt).reshape(-1, B)
                An = (RT @ nu_ch * wt).reshape(-1, h)
                M_t = M_t + A.conj().T @ A
                r_t = r_t + A.conj().T @ An
            lam, U = torch.linalg.eigh(M_t)
            keep = lam > 1e-10 * lam.max()
            x_t = -U[:, keep] @ ((U[:, keep].conj().T @ r_t) / lam[keep][:, None])
        return basis, x_t.cpu().numpy()

    M = np.zeros((B, B), complex)
    r = np.zeros((B, h), complex)
    for sl in geo.chunks(chunk):
        P = basis.eval(geo.Z[sl], geo.J[sl])["P"]  # (n, 3, B) dbar s_b
        RT = np.transpose(geo.R[sl], (0, 2, 1))
        wt = np.sqrt(
            geo.v[sl] * H0(geo.cy, geo.Z[sl], d) * np.exp(-psi[sl])
        )[:, None, None]
        A = (RT @ P * wt).reshape(-1, B)
        An = (RT @ nu0[sl] * wt).reshape(-1, h)
        M += A.conj().T @ A
        r += A.conj().T @ An
    lam, U = np.linalg.eigh(M)
    keep = lam > 1e-10 * lam.max()
    x = -U[:, keep] @ ((U[:, keep].conj().T @ r) / lam[keep][:, None])
    return basis, x


def apply_projection(
    geo: Geometry,
    basis: Any,
    x: np.ndarray,
    nu0: np.ndarray,
    chunk: int = 2000,
    *,
    ctx: DeviceContext | None = None,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Return the projected ``(0, 1)``-form ``nu = nu0 + dbar(sum x_b s_b)``."""
    use_ctx = ctx if ctx is not None else (
        DeviceContext.create(device=device, precision="fp64") if device is not None else geo.ctx
    )
    out = nu0.copy()
    if use_ctx is not None and hasattr(basis, "eval_torch"):
        with torch.no_grad():
            x_t = torch.from_numpy(np.asarray(x, dtype=complex)).to(
                device=use_ctx.device, dtype=use_ctx.geometry_complex_dtype
            )
            for sl, ch in geo.torch_chunks(chunk, use_ctx):
                P = basis.eval_torch(ch["Z"], ch["J"])["P"]
                out[sl] += (P @ x_t).cpu().numpy()
        return out
    for sl in geo.chunks(chunk):
        out[sl] += basis.eval(geo.Z[sl], geo.J[sl])["P"] @ x
    return out
