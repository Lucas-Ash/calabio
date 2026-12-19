"""Independent differential-geometric verification for numerical Calabi-Yau metrics.

Evaluates curved-submanifold holomorphic/antiholomorphic derivatives of any metric callable
``metric_fn(Z, J) -> g (n, 3, 3)`` using exact Implicit Function Theorem coordinate lifts
onto ``X`` (supporting ``CICY``, ``ToricCY``, and ``ProjectiveSpace3``):
  * Exact Kahler closure torsion ``T_{ca bbar} = d_c g_{a bbar} - d_a g_{c bbar}`` (``||d omega||``).
  * Direct Ricci tensor ``R_{a bbar} = -d_a d_bbar log det(g)``, Ricci scalar ``R``,
    and dimensionless ``R_measure`` & ``R_tensor_measure``.
  * Full Kahler Riemann curvature ``R^e_{c a bbar}`` and Chern-Gauss-Bonnet topological
    Euler characteristic ``chi_GB = int_X c_3(TX)``.
  * Patch-transition consistency ``||g^(0) - A^T g^(1) A^*|| / ||g^(0)||`` across overlapping patches.
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn

from calabio.core.device import resolve_device
from calabio.geometry.cicy import CICY, ProjectiveSpace3, _perm_sign
from calabio.geometry.toric import ToricCY

# Precompute S_3 permutations and signs for Chern-Gauss-Bonnet c_3(TX)
_S3_PERMS = list(itertools.permutations(range(3)))
_S3_SIGNS = np.array([_perm_sign(p) for p in _S3_PERMS], dtype=float)


def _extract_chart_data(
    cy: CICY | ToricCY | ProjectiveSpace3,
    Z: np.ndarray,
    patch_rank: int = 0,
    rank: int = 0,
) -> dict[str, Any]:
    """Return normalized coordinates, chart indices ``(patch/cone, b, loc)``, and Jacobian ``J``."""
    n = len(Z)
    idx = np.arange(n)

    if isinstance(cy, ProjectiveSpace3):
        i0 = np.argsort(-np.abs(Z), axis=1)[:, patch_rank]
        Z_n = Z / Z[idx, i0][:, None]
        loc = np.array([[m for m in range(4) if m != i] for i in i0], dtype=int)
        J = np.zeros((n, 4, 3), dtype=complex)
        J[idx[:, None], loc, np.arange(3)[None, :]] = 1.0
        return dict(kind="p3", Z=Z_n, J=J, loc=loc, b=np.zeros((n, 0), dtype=int))

    if isinstance(cy, CICY):
        Z_n, patch = cy.normalize(Z, patch_rank=patch_rank)
        _, dP = cy.eval(Z_n)
        combos = np.array(list(itertools.combinations(range(cy.nh), cy.K)))
        dets = np.abs(np.linalg.det(dP[:, :, combos].transpose(0, 2, 1, 3)))
        bad = patch[:, combos].any(-1)
        dets[bad] = -1.0
        choice = np.argsort(-dets, axis=1)[:, rank]
        b = combos[choice]  # (n, K)
        inb = np.zeros((n, cy.nh), bool)
        inb[idx[:, None], b] = True
        loc = np.nonzero(~patch & ~inb)[1].reshape(n, 3)
        dPb = np.take_along_axis(dP, b[:, None, :].repeat(cy.K, 1), axis=2)
        dPl = np.take_along_axis(dP, loc[:, None, :].repeat(cy.K, 1), axis=2)
        J = np.zeros((n, cy.nh, 3), dtype=complex)
        J[idx[:, None], loc, np.arange(3)[None, :]] = 1.0
        J[idx[:, None], b, :] = -np.linalg.solve(dPb, dPl)
        return dict(kind="cicy", Z=Z_n, J=J, loc=loc, b=b, patch=patch)

    if isinstance(cy, ToricCY):
        Z_n, cone_ids = cy.normalize(Z, patch_rank=patch_rank)
        _, dP = cy.eval(Z_n, deriv=True)
        dp_full = dP[:, 0, :]
        J = np.zeros((n, cy.r, 3), dtype=complex)
        b = np.empty((n, 1), dtype=int)
        loc = np.empty((n, 3), dtype=int)
        for c_idx in np.unique(cone_ids):
            sel = np.nonzero(cone_ids == c_idx)[0]
            cone = np.array(cy.cones[int(c_idx)], dtype=int)
            dp_c = dp_full[sel][:, cone]
            order = np.argsort(-np.abs(dp_c), axis=1)
            b_pos = order[:, rank]
            loc_pos = np.array([[k for k in range(4) if k != bp] for bp in b_pos], dtype=int)
            m_idx = np.arange(len(sel))
            b_coord = cone[b_pos]
            loc_coords = cone[loc_pos]
            dp_b = dp_c[m_idx, b_pos]
            dp_loc = dp_c[m_idx[:, None], loc_pos]
            J[sel[:, None], loc_coords, np.arange(3)[None, :]] = 1.0
            J[sel, b_coord, :] = -dp_loc / dp_b[:, None]
            b[sel, 0] = b_coord
            loc[sel] = loc_coords
        return dict(kind="toric", Z=Z_n, J=J, loc=loc, b=b, cone_ids=cone_ids)

    raise TypeError(f"Unsupported manifold type: {type(cy)}")


def _lift_local_displacement(
    cy: CICY | ToricCY | ProjectiveSpace3,
    chart: dict[str, Any],
    dz: np.ndarray,
    newton_steps: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift local holomorphic coordinate displacement ``dz (n, 3)`` exactly onto ``X``.

    Keeps the affine patch and ``loc`` coordinates fixed at ``Z0[loc] + dz`` and solves
    ``P(Z) = 0`` for the eliminated coordinates ``b`` via exact Newton steps, returning
    ``(Z_lifted, J_lifted)`` in the identical local coordinate chart.
    """
    Z0, J0, loc, b = chart["Z"], chart["J"], chart["loc"], chart["b"]
    n = len(Z0)
    idx = np.arange(n)

    # First-order tangent lift
    Z_new = Z0.copy()
    Z_new[idx[:, None], loc] = Z0[idx[:, None], loc] + dz
    if chart["kind"] == "p3":
        return Z_new, J0.copy()

    db_pred = np.einsum("nka,na->nk", J0[idx[:, None], b, :], dz)
    Z_new[idx[:, None], b] = Z0[idx[:, None], b] + db_pred

    K = b.shape[1]
    for _ in range(newton_steps):
        P, dP = cy.eval(Z_new, deriv=True)  # (n, K), (n, K, nh)
        dPb = np.take_along_axis(dP, b[:, None, :].repeat(K, 1), axis=2)  # (n, K, K)
        step = np.linalg.solve(dPb, P[..., None])[..., 0]  # (n, K)
        Z_new[idx[:, None], b] -= step
        if float(np.max(np.abs(P))) < 1e-14:
            break

    # Exact local Jacobian J_new in the SAME (patch, b, loc) chart
    _, dP = cy.eval(Z_new, deriv=True)
    dPb = np.take_along_axis(dP, b[:, None, :].repeat(K, 1), axis=2)
    dPl = np.take_along_axis(dP, loc[:, None, :].repeat(K, 1), axis=2)
    J_new = np.zeros_like(J0)
    J_new[idx[:, None], loc, np.arange(3)[None, :]] = 1.0
    J_new[idx[:, None], b, :] = -np.linalg.solve(dPb, dPl)
    return Z_new, J_new


def _compute_local_metric_jets(
    cy: CICY | ToricCY | ProjectiveSpace3,
    Z: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    h: float = 2e-4,
) -> dict[str, np.ndarray]:
    """Compute exact ``g``, ``d_c g_{a bbar}``, ``d_c d_dbar g_{a bbar}``, and ``d_c d_dbar log det(g)`` on ``X``.

    Uses a 6D local real coordinate stencil (1 + 12 + 60 = 73 batched evaluations) lifted
    exactly onto the curved submanifold ``X`` via the Implicit Function Theorem.
    """
    chart = _extract_chart_data(cy, Z, patch_rank=0, rank=0)
    n = len(Z)

    def _eval_at_u(u_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """u_vec: shape (6,) real displacement -> returns (g (n,3,3), logdet (n,))."""
        dz_single = u_vec[:3] + 1j * u_vec[3:]
        dz = np.broadcast_to(dz_single, (n, 3))
        Z_l, J_l = _lift_local_displacement(cy, chart, dz)
        g_l = metric_fn(Z_l, J_l)
        ld_l = np.log(np.maximum(np.real(np.linalg.det(g_l)), 1e-300))
        return g_l, ld_l

    g0 = metric_fn(chart["Z"], chart["J"])
    ld0 = np.log(np.maximum(np.real(np.linalg.det(g0)), 1e-300))

    # 12 axis points (+h e_k, -h e_k) -> 1st derivatives & diagonal 2nd derivatives
    g_p = np.empty((6, n, 3, 3), dtype=complex)
    g_m = np.empty((6, n, 3, 3), dtype=complex)
    ld_p = np.empty((6, n), dtype=float)
    ld_m = np.empty((6, n), dtype=float)

    for k in range(6):
        ek = np.zeros(6, dtype=float)
        ek[k] = h
        g_p[k], ld_p[k] = _eval_at_u(ek)
        g_m[k], ld_m[k] = _eval_at_u(-ek)

    # First real derivatives dg_u[k] = d/du_k g
    dg_u = (g_p - g_m) / (2.0 * h)  # (6, n, 3, 3)
    # Holomorphic derivative d_c g_{a bbar} = 1/2 (d/dxi_c - i d/deta_c) g
    dg_hol = 0.5 * (dg_u[:3] - 1j * dg_u[3:])  # (3, n, 3, 3) -> index (c, n, a, b)
    dg_hol = np.transpose(dg_hol, (1, 0, 2, 3))  # (n, c, a, b)

    # Second real Hessian arrays: H_g[k, l] = d^2/(du_k du_l) g; H_ld[k, l] = d^2/(du_k du_l) log det g
    H_g = np.empty((6, 6, n, 3, 3), dtype=complex)
    H_ld = np.empty((6, 6, n), dtype=float)
    for k in range(6):
        H_g[k, k] = (g_p[k] - 2.0 * g0 + g_m[k]) / (h**2)
        H_ld[k, k] = (ld_p[k] - 2.0 * ld0 + ld_m[k]) / (h**2)

    for k in range(6):
        for l in range(k + 1, 6):
            ek = np.zeros(6, dtype=float)
            el = np.zeros(6, dtype=float)
            ek[k] = h
            el[l] = h
            g_pp, ld_pp = _eval_at_u(ek + el)
            g_pm, ld_pm = _eval_at_u(ek - el)
            g_mp, ld_mp = _eval_at_u(-ek + el)
            g_mm, ld_mm = _eval_at_u(-ek - el)
            val_g = (g_pp - g_pm - g_mp + g_mm) / (4.0 * h**2)
            val_ld = (ld_pp - ld_pm - ld_mp + ld_mm) / (4.0 * h**2)
            H_g[k, l] = val_g
            H_g[l, k] = val_g
            H_ld[k, l] = val_ld
            H_ld[l, k] = val_ld

    # Complex Wirtinger 2nd derivatives:
    # d_c d_dbar f = 1/4 [ (H_xx + H_yy)_{cd} + i (H_xy - H_yx)_{cd} ]
    dd_g = 0.25 * (
        (H_g[:3, :3] + H_g[3:, 3:]) + 1j * (H_g[:3, 3:] - H_g[3:, :3])
    )  # (c, d, n, a, b)
    dd_g = np.transpose(dd_g, (2, 0, 1, 3, 4))  # (n, c, d, a, b) = d_c d_dbar g_{a bbar}

    dd_ld = 0.25 * (
        (H_ld[:3, :3] + H_ld[3:, 3:]) + 1j * (H_ld[:3, 3:] - H_ld[3:, :3])
    )  # (c, d, n)
    dd_ld = np.transpose(dd_ld, (2, 0, 1))  # (n, c, d) = d_c d_dbar log det(g)

    return dict(
        Z=chart["Z"],
        J=chart["J"],
        g=g0,
        dg_hol=dg_hol,
        dd_g=dd_g,
        dd_logdet=dd_ld,
    )


# ----------------------------------------------------------------------------
# Exact PyTorch Autograd Curvature Engine (Zero Finite Differences!)
# ----------------------------------------------------------------------------


def _eval_defining_hessian(cy: CICY | ToricCY, Z: np.ndarray) -> np.ndarray:
    """Analytic 2nd partial derivatives ``d^2 P_k / (dZ_I dZ_J)`` of shape ``(n, K, nh, nh)``."""
    n = len(Z)
    nh = int(cy.nh)
    K = int(cy.K)
    H = np.zeros((n, K, nh, nh), dtype=np.complex128)
    for k in range(K):
        E = cy.E[k]  # (M, nh)
        c = cy.c[k]  # (M,)
        # Precompute Z^p for all exponents p occurring in E[:, i]
        max_p = int(E.max()) if E.size else 0
        # Z_pow[p] = Z**p, shape (max_p + 1, n, nh)
        Z_pow = np.ones((max_p + 1, n, nh), dtype=np.complex128)
        for p in range(1, max_p + 1):
            Z_pow[p] = Z_pow[p - 1] * Z
        for i in range(nh):
            ei = E[:, i]
            for j in range(i, nh):
                ej = E[:, j]
                if i == j:
                    fac = ei * (ei - 1)
                    mask = fac > 0
                    if not np.any(mask):
                        continue
                    Em = E[mask].copy()
                    Em[:, i] -= 2
                else:
                    fac = ei * ej
                    mask = fac > 0
                    if not np.any(mask):
                        continue
                    Em = E[mask].copy()
                    Em[:, i] -= 1
                    Em[:, j] -= 1
                # Evaluate monomials Z^Em using precomputed powers: (n, M_sub)
                m_sub = len(Em)
                mon = np.ones((n, m_sub), dtype=np.complex128)
                for col in range(nh):
                    ecol = Em[:, col]
                    nz = ecol > 0
                    if np.any(nz):
                        mon[:, nz] *= Z_pow[ecol[nz], :, col].T
                val = mon @ (c[mask] * fac[mask])
                H[:, k, i, j] = val
                if i != j:
                    H[:, k, j, i] = val
    return H


def _compute_holomorphic_2jet(
    cy: CICY | ToricCY | ProjectiveSpace3,
    chart: dict[str, Any],
) -> np.ndarray:
    """Exact analytic 2nd-order holomorphic embedding jet ``H0[n, I, c, a] = d^2 Z^I / (du^c du^a)``."""
    Z0 = chart["Z"]
    J0 = chart["J"]
    n, nh = Z0.shape
    H0 = np.zeros((n, nh, 3, 3), dtype=np.complex128)
    if chart["kind"] == "p3":
        return H0

    b = chart["b"]  # (n, K)
    K = b.shape[1]
    idx = np.arange(n)
    _, dP0 = cy.eval(Z0, deriv=True)  # (n, K, nh)
    d2P0 = _eval_defining_hessian(cy, Z0)  # (n, K, nh, nh)
    dPb = np.take_along_axis(dP0, b[:, None, :].repeat(K, 1), axis=2)  # (n, K, K)
    rhs = np.einsum("nkij,nic,nja->nkca", d2P0, J0, J0)  # (n, K, 3, 3)
    H0_b = -np.linalg.solve(dPb, rhs.reshape(n, K, 9)).reshape(n, K, 3, 3)
    H0[idx[:, None], b, :, :] = H0_b
    return H0


def _ref_metric_pullback_torch(
    cy: CICY | ToricCY | ProjectiveSpace3,
    Z_u: torch.Tensor,
    J_u: torch.Tensor,
    t: Sequence[float] | np.ndarray,
    *,
    u_glsm_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable PyTorch reference metric pullback ``g_ref(Z_u, J_u)`` of shape ``(n, 3, 3)``."""
    t_arr = np.asarray(t, dtype=float)
    dev = Z_u.device
    n = Z_u.shape[0]

    if isinstance(cy, ProjectiveSpace3):
        r2 = (Z_u.real**2 + Z_u.imag**2).sum(dim=1, keepdim=True)
        eye = torch.eye(4, dtype=torch.complex128, device=dev)[None]
        G_amb = float(t_arr[0]) * (
            eye / r2[:, :, None] - Z_u.conj().unsqueeze(2) * Z_u.unsqueeze(1) / (r2[:, :, None] ** 2)
        )
        return torch.einsum("nia,nij,njb->nab", J_u, G_amb, J_u.conj())

    if isinstance(cy, CICY):
        g_ref = torch.zeros((n, 3, 3), dtype=torch.complex128, device=dev)
        for f, blk in enumerate(cy.blocks):
            tf = float(t_arr[f])
            if tf == 0.0:
                continue
            zf = Z_u[:, blk]  # (n, m)
            jf = J_u[:, blk, :]  # (n, m, 3)
            r2 = (zf.real**2 + zf.imag**2).sum(dim=1)  # (n,)
            # J^T (I / r2 - z* z^T / r2^2) J*
            j_dot_j = torch.einsum("nia,nib->nab", jf, jf.conj())
            j_z = torch.einsum("nia,ni->na", jf, zf.conj())
            g_ref = g_ref + tf * (
                j_dot_j / r2[:, None, None]
                - j_z.unsqueeze(2) * j_z.conj().unsqueeze(1) / (r2[:, None, None] ** 2)
            )
        return g_ref

    if isinstance(cy, ToricCY):
        Q = torch.as_tensor(cy.glsm, dtype=torch.float64, device=dev)  # (h11, r)
        t_t = torch.as_tensor(t_arr, dtype=torch.float64, device=dev)  # (h11,)
        x = Z_u.real**2 + Z_u.imag**2  # (n, r) differentiable in Z_u!
        # Converge u detached first, then run 2 differentiable Newton steps (exact 1st & 2nd IFT derivs!)
        if u_glsm_init is None:
            with torch.no_grad():
                u = torch.zeros((n, cy.h11), dtype=torch.float64, device=dev)
                xd = x.detach()
                for _ in range(30):
                    qu = (u @ Q).clamp(-80.0, 80.0)
                    xt = xd * torch.exp(qu)
                    res = xt @ Q.T - t_t[None, :]
                    if float(res.abs().max().item()) < 1e-13:
                        break
                    H_mat = torch.einsum("ni,ai,bi->nab", xt, Q, Q)
                    du = torch.linalg.solve(H_mat, -res.unsqueeze(-1)).squeeze(-1)
                    sn = (du @ Q).abs().amax(dim=1).clamp_min(1e-12)
                    alpha = torch.clamp(5.0 / sn, max=1.0)
                    u = u + alpha[:, None] * du
        else:
            u = u_glsm_init.detach().clone()

        # 2 differentiable Newton steps propagate exact 1st AND 2nd autograd jets of u*(Z_u)!
        for _ in range(2):
            qu = (u @ Q).clamp(-80.0, 80.0)
            xt = x * torch.exp(qu)
            res = xt @ Q.T - t_t[None, :]
            H_mat = torch.einsum("ni,ai,bi->nab", xt, Q, Q)
            du = torch.linalg.solve(H_mat, -res.unsqueeze(-1)).squeeze(-1)
            u = u + du

        w = torch.exp((u @ Q).clamp(-80.0, 80.0))  # (n, r)
        xt = x * w
        H_mat = torch.einsum("ni,ai,bi->nab", xt, Q, Q)
        H_inv = torch.linalg.inv(H_mat)
        M = torch.einsum("ai,nab,bj->nij", Q, H_inv, Q).to(torch.complex128)
        w_c = w.to(torch.complex128)
        wz_bar = w_c * Z_u.conj()
        wz = w_c * Z_u
        G_amb = -M * (wz_bar.unsqueeze(2) * wz.unsqueeze(1))
        idx_r = torch.arange(cy.r, device=dev)
        G_amb[:, idx_r, idx_r] = G_amb[:, idx_r, idx_r] + w_c
        return torch.einsum("nia,nij,njb->nab", J_u, G_amb, J_u.conj())

    raise TypeError(f"Unsupported manifold type for autograd reference metric: {type(cy)}")


def _compute_local_metric_jets_autograd(
    cy: CICY | ToricCY | ProjectiveSpace3,
    Z: np.ndarray,
    t: Sequence[float] | np.ndarray,
    model: nn.Module,
    *,
    chunk_size: int = 256,
    device: str | torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact ``g``, ``d_c g_{a bbar}``, ``d_c d_dbar g_{a bbar}``, and ``d_c d_dbar log det(g)``
    for any differentiable PyTorch metric model via exact nested autograd (zero finite differences).

    Uses the exact analytic 2nd-order holomorphic embedding jet
        ``Z(u) = Z_0 + J_0 u + 1/2 H_0(u, u)``,  ``J(u) = J_0 + H_0(., u)``
    which is algebraically exact at ``u = 0`` for all 1st derivatives ``d_c g`` and all mixed
    ``(1, 1)`` 2nd derivatives ``d_c d_dbar g`` (and hence exact for Kahler torsion ``d omega``,
    Ricci tensor ``R_{a bbar}``, full Riemann curvature ``R^e_{c a bbar}``, and ``c_3(TX)``).
    """
    from .neural import HybridMetric

    dev = model.device if (device is None and hasattr(model, "device")) else resolve_device(device or "auto")
    if hasattr(model, "device") and model.device != dev:
        model = model.to(dev)
    orig_dtype = model.param_dtype if hasattr(model, "param_dtype") else torch.float64
    promoted = orig_dtype != torch.float64
    if promoted:
        model = model.to(dtype=torch.float64)

    chart = _extract_chart_data(cy, Z, patch_rank=0, rank=0)
    H0_all = _compute_holomorphic_2jet(cy, chart)  # (n, nh, 3, 3)
    Z0_all = chart["Z"]
    J0_all = chart["J"]
    n = len(Z0_all)
    t_arr = np.asarray(t, dtype=float)
    is_hybrid = isinstance(model, HybridMetric)

    g_out = np.empty((n, 3, 3), dtype=np.complex128)
    dg_out = np.empty((n, 3, 3, 3), dtype=np.complex128)
    ddg_out = np.empty((n, 3, 3, 3, 3), dtype=np.complex128)
    ddld_out = np.empty((n, 3, 3), dtype=np.complex128)

    try:
        for a in range(0, n, chunk_size):
            sl = slice(a, min(a + chunk_size, n))
            m = sl.stop - sl.start
            Z0_t = torch.from_numpy(Z0_all[sl]).to(device=dev, dtype=torch.complex128)
            J0_t = torch.from_numpy(J0_all[sl]).to(device=dev, dtype=torch.complex128)
            H0_t = torch.from_numpy(H0_all[sl]).to(device=dev, dtype=torch.complex128)
            x = torch.zeros((m, 6), dtype=torch.float64, device=dev, requires_grad=True)

            u = torch.complex(x[:, :3], x[:, 3:])  # (m, 3)
            Z_u = (
                Z0_t
                + torch.einsum("nia,na->ni", J0_t, u)
                + 0.5 * torch.einsum("nica,nc,na->ni", H0_t, u, u)
            )
            J_u = J0_t + torch.einsum("nica,nc->nia", H0_t, u)

            if is_hybrid:
                g_u = model.metric_pullback(Z_u, J_u, t_arr, create_graph=True)
            else:
                g_ref = _ref_metric_pullback_torch(cy, Z_u, J_u, t_arr)
                g_u = model.metric_pullback(Z_u, J_u, g_ref, create_graph=True)

            # 9 independent real components of Hermitian 3x3 matrix g_u
            comps = [
                g_u[:, 0, 0].real,
                g_u[:, 1, 1].real,
                g_u[:, 2, 2].real,
                g_u[:, 0, 1].real,
                g_u[:, 0, 2].real,
                g_u[:, 1, 2].real,
                g_u[:, 0, 1].imag,
                g_u[:, 0, 2].imag,
                g_u[:, 1, 2].imag,
            ]
            grads = [torch.autograd.grad(c.sum(), x, create_graph=True)[0] for c in comps]
            # Stack 1st real derivatives: (m, 9, 6)
            G1 = torch.stack(grads, dim=1)
            # 2nd real derivatives H_comp[comp, k, l] = d^2 comp / (dx_k dx_l): (m, 9, 6, 6)
            H_comps = []
            for ci, g1 in enumerate(grads):
                h_rows = [
                    torch.autograd.grad(
                        g1[:, k].sum(),
                        x,
                        retain_graph=(ci < 8 or k < 5),
                    )[0]
                    for k in range(6)
                ]
                H_comps.append(torch.stack(h_rows, dim=1))
            G2 = torch.stack(H_comps, dim=1)  # (m, 9, 6, 6)

            with torch.no_grad():
                # Reconstruct dg_u (m, 6, 3, 3) and H_g (m, 6, 6, 3, 3) complex128
                dg_u = torch.zeros((m, 6, 3, 3), dtype=torch.complex128, device=dev)
                dg_u[:, :, 0, 0] = G1[:, 0, :]
                dg_u[:, :, 1, 1] = G1[:, 1, :]
                dg_u[:, :, 2, 2] = G1[:, 2, :]
                H_g = torch.zeros((m, 6, 6, 3, 3), dtype=torch.complex128, device=dev)
                H_g[:, :, :, 0, 0] = G2[:, 0]
                H_g[:, :, :, 1, 1] = G2[:, 1]
                H_g[:, :, :, 2, 2] = G2[:, 2]
                for p_idx, (i_a, i_b) in enumerate(((0, 1), (0, 2), (1, 2))):
                    v1 = torch.complex(G1[:, 3 + p_idx, :], G1[:, 6 + p_idx, :])
                    dg_u[:, :, i_a, i_b] = v1
                    dg_u[:, :, i_b, i_a] = v1.conj()
                    v2 = torch.complex(G2[:, 3 + p_idx], G2[:, 6 + p_idx])
                    H_g[:, :, :, i_a, i_b] = v2
                    H_g[:, :, :, i_b, i_a] = v2.conj()

                # Complex Wirtinger derivatives
                dg_hol_t = 0.5 * (dg_u[:, :3] - 1j * dg_u[:, 3:])  # (m, c, a, b)
                dd_g_t = 0.25 * (
                    (H_g[:, :3, :3] + H_g[:, 3:, 3:])
                    + 1j * (H_g[:, :3, 3:] - H_g[:, 3:, :3])
                )  # (m, c, d, a, b) = d_c d_dbar g_{a bbar}

                # Exact Jacobi identity for d_c d_dbar log det(G):
                #   d_c d_dbar log det(G) = Tr(G^{-1} d_c d_dbar G) - Tr(G^{-1} (d_c G) G^{-1} (d_dbar G))
                g0_t = g_u.detach()
                ginv_t = torch.linalg.inv(g0_t)  # ginv_t @ g0_t == I
                dg_bar_t = dg_hol_t.transpose(2, 3).conj()  # (m, d, a, b) = d_dbar g_{a bbar}
                t1 = torch.einsum("nba,ncdab->ncd", ginv_t, dd_g_t)
                A = torch.einsum("nba,ncap->ncbp", ginv_t, dg_hol_t)
                B = torch.einsum("nba,ndap->ndbp", ginv_t, dg_bar_t)
                t2 = torch.einsum("ncbp,ndpb->ncd", A, B)
                dd_ld_t = t1 - t2

                g_out[sl] = g0_t.cpu().numpy()
                dg_out[sl] = dg_hol_t.cpu().numpy()
                ddg_out[sl] = dd_g_t.cpu().numpy()
                ddld_out[sl] = dd_ld_t.cpu().numpy()
    finally:
        if promoted:
            model = model.to(dtype=orig_dtype)

    return dict(
        Z=Z0_all,
        J=J0_all,
        g=g_out,
        dg_hol=dg_out,
        dd_g=ddg_out,
        dd_logdet=ddld_out,
    )


def riemann_invariants(
    cy: CICY | ToricCY | ProjectiveSpace3,
    Z: np.ndarray,
    t: Sequence[float] | np.ndarray,
    model: nn.Module,
    *,
    chunk_size: int = 128,
    device: str | torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Pointwise curvature invariants of a PyTorch metric model by exact nested autograd.

    ``model`` is any module with ``metric_pullback(Z, J, g_ref, create_graph)`` (e.g.
    :class:`~calabio.metrics.neural.PhiNetworkMetric`; a zero network gives the reference metric).
    Returns, per point, the Kahler curvature norm
    ``|Rm|^2 = sum |R_{k lbar p qbar}|^2`` in a ``g``-unitary frame (``R_{c fbar a bbar} =
    -d_a d_bbar g_{c fbar} + g^{d hbar} d_a g_{c hbar} d_bbar g_{d fbar}``; for Fubini-Study ``CP^n``,
    ``R = g g + g g`` and ``|Rm|^2 = 2 n (n + 1)``), the Ricci scalar ``R = g^{a bbar} R_{a bbar}``,
    ``|Ric|_g``, and ``Z`` (the chart-normalized points).
    """
    jets = _compute_local_metric_jets_autograd(cy, np.asarray(Z), t, model, chunk_size=chunk_size, device=device)
    g, dg, dd_g = jets["g"], jets["dg_hol"], jets["dd_g"]
    ginv_T = np.transpose(np.linalg.inv(g), (0, 2, 1))
    dg_bar = np.conj(np.transpose(dg, (0, 1, 3, 2)))
    term2 = np.einsum("ndh,nach,nbdf->ncfab", ginv_T, dg, dg_bar)
    R_down = -np.transpose(dd_g, (0, 3, 4, 1, 2)) + term2  # R_{c fbar a bbar}
    L = np.linalg.cholesky(0.5 * (g + np.conj(np.transpose(g, (0, 2, 1)))))
    E = np.linalg.inv(L)  # E g E^dagger = I
    Eb = E.conj()
    Rh = np.einsum("nkc,nlf,npa,nqb,ncfab->nklpq", E, Eb, E, Eb, R_down)
    rm2 = np.sum(np.abs(Rh) ** 2, axis=(1, 2, 3, 4))
    Ric = -jets["dd_logdet"]
    R_scal = np.real(np.einsum("nab,nab->n", ginv_T, Ric))
    Ric_mixed = np.einsum("neb,nab->nea", ginv_T, Ric)
    ric_norm = np.sqrt(np.maximum(np.real(np.einsum("nea,nae->n", Ric_mixed, Ric_mixed)), 0.0))
    return dict(Z=jets["Z"], g=g, riemann_norm2=rm2, riemann_norm=np.sqrt(rm2), ricci_scalar=R_scal, ricci_norm=ric_norm)


def patch_consistency_error(
    cy: CICY | ToricCY | ProjectiveSpace3,
    Z: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> float:
    """Measure max relative discrepancy ``||g^(0) - A^T g^(1) A^*||_F / ||g^(0)||_F`` across overlapping patches."""
    c0 = _extract_chart_data(cy, Z, patch_rank=0, rank=0)
    c1 = _extract_chart_data(cy, Z, patch_rank=1, rank=0)
    g0 = metric_fn(c0["Z"], c0["J"])
    g1 = metric_fn(c1["Z"], c1["J"])

    # Compute exact local coordinate transition A = d(z^(1)_loc) / d(z^(0)_loc) by lifting small basis steps
    n = len(Z)
    h = 1e-6
    A = np.empty((n, 3, 3), dtype=complex)
    loc1 = c1["loc"]
    idx = np.arange(n)

    for a in range(3):
        dz = np.zeros((n, 3), dtype=complex)
        dz[:, a] = h
        Z_p, _ = _lift_local_displacement(cy, c0, dz)
        Z_m, _ = _lift_local_displacement(cy, c0, -dz)
        # Re-express Z_p and Z_m in chart c1's exact gauge (same patch/cone as c1!)
        if isinstance(cy, ToricCY):
            Z1_p = np.empty_like(Z_p)
            Z1_m = np.empty_like(Z_m)
            for cid in np.unique(c1["cone_ids"]):
                sel = c1["cone_ids"] == cid
                Z1_p[sel] = cy.gauge_fix_cone(Z_p[sel], int(cid))
                Z1_m[sel] = cy.gauge_fix_cone(Z_m[sel], int(cid))
        elif isinstance(cy, CICY):
            Z1_p, Z1_m = Z_p.copy(), Z_m.copy()
            for blk in cy.blocks:
                i0 = np.argmax(c1["patch"][:, blk], axis=1)
                Z1_p[:, blk] /= Z1_p[idx, blk.start + i0][:, None]
                Z1_m[:, blk] /= Z1_m[idx, blk.start + i0][:, None]
        else:
            # ProjectiveSpace3
            i0 = np.argmax(np.abs(c1["Z"] - 1.0) < 1e-12, axis=1)
            Z1_p = Z_p / Z_p[idx, i0][:, None]
            Z1_m = Z_m / Z_m[idx, i0][:, None]
        A[:, :, a] = (Z1_p[idx[:, None], loc1] - Z1_m[idx[:, None], loc1]) / (2.0 * h)

    g_pull = np.einsum("nca,ncd,ndb->nab", A, g1, A.conj())
    diff = np.linalg.norm(g0 - g_pull, axis=(1, 2))
    norm = np.linalg.norm(g0, axis=(1, 2))
    return float(np.max(diff / np.maximum(norm, 1e-300)))


def verify_metric(
    cy: CICY | ToricCY | ProjectiveSpace3,
    pts: dict[str, np.ndarray],
    t: Sequence[float] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | nn.Module,
    *,
    n_points: int = 1000,
    fd_step: float = 2e-4,
    method: Literal["auto", "autograd", "fd"] = "auto",
    chunk_size: int = 256,
    device: str | torch.device | None = None,
    check_patches: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Run full independent differential-geometric verification on ``n_points`` of ``pts``.

    When ``metric_fn`` is a PyTorch ``nn.Module`` (e.g. :class:`PhiNetworkMetric`,
    :class:`HybridMetric`, or :class:`DirectMetric`) and ``method`` is ``"auto"`` or
    ``"autograd"``, computes all derivatives (Kahler torsion, Ricci tensor/scalar, full
    Riemann curvature, and Chern-Gauss-Bonnet ``chi_GB``) via exact nested PyTorch autograd
    with zero finite-difference truncation error. For raw NumPy callables (or ``method="fd"``),
    uses the curved-submanifold finite-difference jet engine.

    Returns a dictionary containing:
      * ``curvature_method`` — ``"autograd"`` or ``"fd"``
      * ``sigma`` — held-out Monge-Ampere ``L^1`` error ``<|eta/<eta> - 1|>``
      * ``kahler_error`` — relative torsion ``<||d omega||_g> / <||d g||_g>`` (``~1e-15`` with autograd)
      * ``ricci_scalar_measure`` — dimensionless ``R = Vol^{1/3} <|R_scal|>_{dvol}``
      * ``ricci_tensor_measure`` — dimensionless ``R_ten = Vol^{1/3} <||Ric||_g>_{dvol}``
      * ``ricci_scalar_samples`` — pointwise Ricci scalar array ``(m,)`` (for QA histograms!)
      * ``chi_gb`` — Chern-Gauss-Bonnet topological Euler characteristic ``int_X c_3(TX)``
      * ``chi_gb_err`` — Monte Carlo standard error of ``chi_gb``
      * ``chi_exact`` — exact topological Euler characteristic (when available)
      * ``patch_error`` — max relative patch-transition discrepancy across overlapping charts
      * ``volume_mc`` and ``volume_exact``
    """
    n_total = len(pts["w"])
    m = min(int(n_points), n_total)
    if m < n_total:
        # Unbiased random subsample (point clouds from line-root samplers are ordered by root index)
        sel = np.random.default_rng(seed).choice(n_total, size=m, replace=False)
        Z = pts["Z"][sel]
        dpb2 = pts["dpb2"][sel]
        w = pts["w"][sel]
        Drho = pts["Drho"][sel] if "Drho" in pts else np.ones(m)
    else:
        Z = pts["Z"]
        dpb2 = pts["dpb2"]
        w = pts["w"]
        Drho = pts["Drho"] if "Drho" in pts else np.ones(m)
    rho_deg = float(pts.get("rho_degree", 1.0))

    is_nn = isinstance(metric_fn, nn.Module)
    if method == "autograd" and not is_nn:
        raise TypeError("method='autograd' requires a PyTorch nn.Module metric (PhiNetworkMetric, HybridMetric, DirectMetric).")
    use_autograd = is_nn and method in ("auto", "autograd")

    if is_nn:
        from .trainer import export_neural_metric

        model_ref = metric_fn
        eval_callable: Callable[[np.ndarray, np.ndarray], np.ndarray] = lambda Z_in, J_in: export_neural_metric(
            model_ref,
            cy,
            t,
            {"Z": Z_in, "J": J_in, "w": np.ones(len(Z_in), dtype=float)},
            chunk=max(chunk_size, 1024),
            device=device,
        )
    else:
        eval_callable = metric_fn

    if use_autograd:
        assert isinstance(metric_fn, nn.Module)
        jets = _compute_local_metric_jets_autograd(
            cy, Z, t, metric_fn, chunk_size=chunk_size, device=device
        )
        used_method = "autograd"
    else:
        jets = _compute_local_metric_jets(cy, Z, eval_callable, h=fd_step)
        used_method = "fd"
    g = jets["g"]  # (m, 3, 3)
    dg = jets["dg_hol"]  # (m, c, a, b) = d_c g_{a bbar}
    dd_g = jets["dd_g"]  # (m, c, d, a, b) = d_c d_dbar g_{a bbar}
    dd_ld = jets["dd_logdet"]  # (m, c, d) = d_c d_dbar log det(g)

    ginv = np.linalg.inv(g)  # (m, 3, 3): g^{bbar a} stored as ginv[b, a] so ginv @ g = I -> ginv[n, b, a] * g[n, a, c] = delta_{bc}
    # Wait: verify index order of np.linalg.inv(g)!
    # g has entries g_{a bbar}. Let G = g, so (G^{-1} G)_{b c} = sum_a G^{-1}_{b a} G_{a c} = delta_{b c}.
    # Thus g^{c bbar} = (G^{-1})_{b c} = Ginv^T_{c b}!
    ginv_T = np.transpose(ginv, (0, 2, 1))  # g^{a bbar} at index [n, a, b]

    detg = np.real(np.linalg.det(g))
    eta = detg * dpb2
    w_sum = float(w.sum())
    eta_mean = float(np.sum(w * eta) / w_sum)
    sigma = float(np.sum(w * np.abs(eta / eta_mean - 1.0)) / w_sum)

    # Volume-form normalized weights v_i proportional to w_i * eta_i
    v = w * eta
    v = v / float(v.sum())

    vol_exact = float(cy.kappa(np.asarray(t, dtype=float)))
    vol_raw_exact = (2.0 * np.pi) ** 3 * vol_exact / 6.0
    vol_mc = float(rho_deg * np.mean(detg / Drho)) if "Drho" in pts else vol_exact
    vol_scale_13 = vol_raw_exact ** (1.0 / 3.0)

    # 1. Exact Kahler closure error: T_{c a bbar} = d_c g_{a bbar} - d_a g_{c bbar}
    T = dg - np.transpose(dg, (0, 2, 1, 3))  # (m, c, a, b)
    # Metric-contracted norm ||T||_g^2 = g^{c c'} g^{a a'} g^{b' b} T_{cab} conj(T_{c'a'b'})
    T_norm2 = np.real(
        np.einsum(
            "ncp,naq,nrb,ncab,npqr->n",
            ginv_T,
            ginv_T,
            ginv_T,
            T,
            T.conj(),
        )
    )
    dg_norm2 = np.real(
        np.einsum(
            "ncp,naq,nrb,ncab,npqr->n",
            ginv_T,
            ginv_T,
            ginv_T,
            dg,
            dg.conj(),
        )
    )
    kahler_err = float(
        np.sum(v * np.sqrt(np.maximum(T_norm2, 0.0)))
        / max(float(np.sum(v * np.sqrt(np.maximum(dg_norm2, 0.0)))), 1e-300)
    )

    # 2. Direct Ricci tensor R_{a bbar} = -d_a d_bbar log det(g)
    Ric = -dd_ld  # (m, a, b)
    # Ricci scalar R = g^{a bbar} R_{a bbar} (note: on CP^3 with g_FS, R_{ab} = 4 g_{ab} => R = 12)
    R_scal = np.real(np.einsum("nab,nab->n", ginv_T, Ric))
    # ||Ric||_g^2 = g^{a c'} g^{d b'} R_{a b'} R_{d c'} = Tr((g^{-1} Ric)^2)
    Ric_mixed = np.einsum("neb,nab->nea", ginv_T, Ric)  # R^e_a = g^{e bbar} R_{a bbar}
    R_ten_norm = np.sqrt(
        np.maximum(np.real(np.einsum("nea,nae->n", Ric_mixed, Ric_mixed)), 0.0)
    )
    # Scale-invariant dimensionless Ricci measures (units of Vol^{1/3})
    ricci_scalar_measure = float(vol_scale_13 * np.sum(v * np.abs(R_scal)))
    ricci_tensor_measure = float(vol_scale_13 * np.sum(v * R_ten_norm))

    # 3. Full Kahler Riemann curvature & Chern-Gauss-Bonnet chi_GB = int_X c_3(TX)
    # R_{c fbar a bbar} = -d_a d_bbar g_{c fbar} + g^{d hbar} (d_a g_{c hbar}) (d_bbar g_{d fbar})
    # Note: d_bbar g_{d fbar} = conj(d_b g_{f dbar}) = conj(dg[n, b, f, d])
    dg_bar = np.conj(np.transpose(dg, (0, 1, 3, 2)))  # (m, b, d, f) = d_bbar g_{d fbar}
    term2 = np.einsum("ndh,nach,nbdf->ncfab", ginv_T, dg, dg_bar)
    R_down = -np.transpose(dd_g, (0, 3, 4, 1, 2)) + term2  # (m, c, f, a, b) = R_{c fbar a bbar}
    # Raise fbar -> e: R^e_{c a bbar} = g^{e fbar} R_{c fbar a bbar}
    R_curv = np.einsum("nef,ncfab->necab", ginv_T, R_down)  # (m, e, c, a, b)

    # Compute c_3 top-form scalar S_3(R) = sum_{pi, sigma, tau in S_3} sgn(pi)sgn(sigma)sgn(tau)
    #   R^{pi0}_{0, sig0, tau0} R^{pi1}_{1, sig1, tau1} R^{pi2}_{2, sig2, tau2}
    # Factor the sum over pi as det_3x3 of M^{(sig, tau)}_{e, c} = R^e_{c, sig[c], tau[c]}!
    S3_val = np.zeros(m, dtype=complex)
    for s_idx, sig in enumerate( _S3_PERMS ):
        sgn_s = _S3_SIGNS[s_idx]
        for t_idx, tau in enumerate( _S3_PERMS ):
            sgn_st = sgn_s * _S3_SIGNS[t_idx]
            # Build (m, 3, 3) matrix M[:, e, c] = R_curv[:, e, c, sig[c], tau[c]]
            M = np.stack(
                [R_curv[:, :, c, sig[c], tau[c]] for c in range(3)],
                axis=2,
            )  # (m, 3, 3)
            S3_val += sgn_st * np.linalg.det(M)
    c3_density = np.real(S3_val) / 6.0  # ratio c_3(TX) / (omega / 2pi)^3 * det(g)

    if "Drho" in pts:
        chi_samples = rho_deg * c3_density / Drho
        chi_gb = float(np.mean(chi_samples))
        chi_gb_err = float(np.std(chi_samples, ddof=1) / np.sqrt(m))
    else:
        # Uniform-measure manifold (e.g. CP^3): dvol weight = v, total int (omega/2pi)^3 = kappa(t)
        chi_samples = vol_exact * c3_density / detg
        chi_gb = float(np.sum(v * chi_samples))
        chi_gb_err = float(np.sqrt(np.sum(v * (chi_samples - chi_gb) ** 2) / m))

    chi_exact = (
        4
        if isinstance(cy, ProjectiveSpace3)
        else int(cy.euler_characteristic())
    )

    patch_err = (
        patch_consistency_error(cy, Z[: min(32, m)], eval_callable)
        if check_patches
        else float("nan")
    )

    return dict(
        curvature_method=used_method,
        n_verified=m,
        sigma=sigma,
        kahler_error=kahler_err,
        ricci_scalar_measure=ricci_scalar_measure,
        ricci_tensor_measure=ricci_tensor_measure,
        ricci_scalar_mean=float(np.sum(v * R_scal)),
        ricci_scalar_samples=R_scal,
        v_weights=v,
        chi_gb=chi_gb,
        chi_gb_err=chi_gb_err,
        chi_exact=chi_exact,
        patch_error=patch_err,
        volume_mc=vol_mc,
        volume_exact=vol_exact,
    )


def verify_metric_autograd(
    cy: CICY | ToricCY | ProjectiveSpace3,
    pts: dict[str, np.ndarray],
    t: Sequence[float] | np.ndarray,
    model: nn.Module,
    *,
    n_points: int = 1000,
    chunk_size: int = 256,
    device: str | torch.device | None = None,
    check_patches: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Exact PyTorch autograd differential-geometric verification for neural/hybrid metrics."""
    return verify_metric(
        cy,
        pts,
        t,
        model,
        n_points=n_points,
        method="autograd",
        chunk_size=chunk_size,
        device=device,
        check_patches=check_patches,
        seed=seed,
    )
