"""Phase 7.2: Physical spectrum & flavor observables from numerical Yukawa couplings.

Conventions
-----------
* Mass matrices follow the left-right convention ``L = -psi_L^dagger M psi_R + h.c.`` and are
  diagonalized bi-unitarily as ``M = U_L diag(m) U_R^dagger`` with masses sorted **ascending**
  (light -> heavy, PDG generation ordering).
* ``V_CKM = U_{uL}^dagger U_{dL}`` and ``U_PMNS = U_{eL}^dagger U_{nuL}``.
* Mixing angles use the PDG standard parameterization with rephasing-invariant extraction:
  ``s13 = |V_13|``, ``s12 = |V_12| / c13``, ``s23 = |V_23| / c13``,
  ``J = Im(V_12 V_23 V_13^* V_22^*)`` and
  ``e^{i delta} = (V_12 V_23 V_13^* V_22^*) / (s12 s23 s13 c13^2) + s12 s23 s13`` / ``(c12 c23)``.
* ``calabio`` Laplacian eigenvalues are reported for the volume-normalized metric
  (``Vol(X) = 1``), i.e. ``lambda_hat = lambda Vol^{1/3}``. The Kaluza-Klein scale for a physical
  volume ``Vol = V l^6`` is ``M_KK = sqrt(lambda_1) = sqrt(lambda_hat_1) V^{-1/6} / l``.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np


# ----------------------------------------------------------------------------
# Yukawa hierarchies, rank & textures
# ----------------------------------------------------------------------------


def yukawa_hierarchy(M: np.ndarray, *, rank_tol: float = 1e-10) -> dict[str, Any]:
    """Singular-value hierarchy of a mass/Yukawa matrix (or the ``(IJ),K`` flattening of a 3-tensor).

    Returns descending singular values, ratios ``sigma_i / sigma_1``, ``log10`` hierarchies between
    consecutive singular values, numerical rank (relative tolerance ``rank_tol``) and condition number.
    """
    A = np.asarray(M)
    if A.ndim == 3:
        A = A.reshape(-1, A.shape[2])
    sv = np.linalg.svd(A, compute_uv=False)
    smax = float(sv[0]) if len(sv) else 0.0
    rank = int(np.sum(sv > rank_tol * max(smax, 1e-300)))
    ratios = sv / max(smax, 1e-300)
    with np.errstate(divide="ignore"):
        log_gaps = np.log10(sv[:-1] / np.maximum(sv[1:], 1e-300)) if len(sv) > 1 else np.zeros(0)
    return dict(
        singular_values=sv,
        ratios=ratios,
        log10_gaps=log_gaps,
        rank=rank,
        condition_number=float(smax / sv[-1]) if len(sv) and sv[-1] > 0 else float("inf"),
    )


def texture_zeros(M: np.ndarray, *, rel_tol: float = 1e-3, abs_err: np.ndarray | None = None, n_sigma: float = 3.0) -> np.ndarray:
    """Boolean texture-zero mask of a Yukawa/mass matrix or tensor.

    An entry is a texture zero if ``|M_ij| < rel_tol * max|M|`` or, when Monte Carlo errors
    ``abs_err`` are supplied, if it is consistent with zero at ``n_sigma``.
    """
    A = np.abs(np.asarray(M))
    mask = A < rel_tol * max(float(A.max()), 1e-300)
    if abs_err is not None:
        mask |= A < n_sigma * np.asarray(abs_err)
    return mask


def effective_mass_matrix(Y: np.ndarray, higgs_vev: Sequence[complex] | np.ndarray, *, higgs_index: int = 2) -> np.ndarray:
    """Contract a Yukawa tensor ``Y_IJK`` with a Higgs VEV direction ``v_K`` -> mass matrix ``M_IJ``.

    ``higgs_index`` selects which tensor slot carries the Higgs multiplet (default last).
    """
    Yt = np.moveaxis(np.asarray(Y), higgs_index, 2)
    v = np.asarray(higgs_vev, dtype=complex)
    if Yt.shape[2] != len(v):
        raise ValueError(f"Higgs VEV length {len(v)} does not match Yukawa slot dimension {Yt.shape[2]}")
    return np.einsum("ijk,k->ij", Yt, v)


def diagonalize_mass_matrix(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bi-unitary diagonalization ``M = U_L diag(m) U_R^dagger`` with ``m`` sorted ascending.

    Returns ``(m, U_L, U_R)``.
    """
    U, s, Vh = np.linalg.svd(np.asarray(M, dtype=complex))
    order = np.argsort(s)
    return s[order], U[:, order], Vh.conj().T[:, order]


# ----------------------------------------------------------------------------
# Mixing matrices & angles
# ----------------------------------------------------------------------------


def mixing_matrix(M_up: np.ndarray, M_down: np.ndarray) -> np.ndarray:
    """Left-handed mixing matrix ``V = U_{upL}^dagger U_{downL}`` (CKM for quarks, PMNS for leptons)."""
    _, UuL, _ = diagonalize_mass_matrix(M_up)
    _, UdL, _ = diagonalize_mass_matrix(M_down)
    return UuL.conj().T @ UdL


def ckm_matrix(Mu: np.ndarray, Md: np.ndarray) -> np.ndarray:
    """CKM matrix ``V_CKM = U_{uL}^dagger U_{dL}`` from up- and down-type mass matrices."""
    return mixing_matrix(Mu, Md)


def pmns_matrix(Me: np.ndarray, Mnu: np.ndarray) -> np.ndarray:
    """PMNS matrix ``U_PMNS = U_{eL}^dagger U_{nuL}`` (Dirac phase only; Majorana phases dropped)."""
    return mixing_matrix(Me, Mnu)


def pdg_matrix(theta12: float, theta23: float, theta13: float, delta: float) -> np.ndarray:
    """PDG standard-parameterization unitary matrix ``V(theta12, theta23, theta13, delta)``."""
    s12, c12 = np.sin(theta12), np.cos(theta12)
    s23, c23 = np.sin(theta23), np.cos(theta23)
    s13, c13 = np.sin(theta13), np.cos(theta13)
    e = np.exp(1j * delta)
    return np.array(
        [
            [c12 * c13, s12 * c13, s13 / e],
            [-s12 * c23 - c12 * s23 * s13 * e, c12 * c23 - s12 * s23 * s13 * e, s23 * c13],
            [s12 * s23 - c12 * c23 * s13 * e, -c12 * s23 - s12 * c23 * s13 * e, c23 * c13],
        ],
        dtype=complex,
    )


def jarlskog_invariant(V: np.ndarray) -> float:
    """Rephasing-invariant CP measure ``J = Im(V_12 V_23 V_13^* V_22^*)`` (0-based ``V[0,1] V[1,2] ...``)."""
    V = np.asarray(V)
    return float(np.imag(V[0, 1] * V[1, 2] * np.conj(V[0, 2]) * np.conj(V[1, 1])))


def mixing_angles(V: np.ndarray) -> dict[str, float]:
    """Rephasing-invariant PDG angles of a ``2x2`` or ``3x3`` unitary mixing matrix.

    For ``2x2`` returns the Cabibbo-like angle ``theta12 = arctan(|V_12| / |V_11|)``. For ``3x3``
    returns ``theta12, theta23, theta13`` (radians), ``delta`` in ``(-pi, pi]``, the Jarlskog
    invariant ``J`` and the unitarity defect ``||V^dagger V - 1||``.
    """
    V = np.asarray(V, dtype=complex)
    n = V.shape[0]
    unit = float(np.linalg.norm(V.conj().T @ V - np.eye(n)))
    if n == 2:
        return dict(theta12=float(np.arctan2(abs(V[0, 1]), abs(V[0, 0]))), unitarity_defect=unit)
    if n != 3:
        raise ValueError("mixing_angles supports 2x2 and 3x3 matrices")
    s13 = min(abs(V[0, 2]), 1.0)
    c13 = np.sqrt(max(1.0 - s13**2, 0.0))
    s12 = min(abs(V[0, 1]) / max(c13, 1e-300), 1.0)
    s23 = min(abs(V[1, 2]) / max(c13, 1e-300), 1.0)
    c12 = np.sqrt(max(1.0 - s12**2, 0.0))
    c23 = np.sqrt(max(1.0 - s23**2, 0.0))
    Q = V[0, 1] * V[1, 2] * np.conj(V[0, 2]) * np.conj(V[1, 1])
    denom = s12 * s23 * s13 * c13**2
    if denom < 1e-14 or c12 * c23 < 1e-14:
        delta = 0.0
    else:
        delta = float(np.angle((Q / denom + s12 * s23 * s13) / (c12 * c23)))
    return dict(
        theta12=float(np.arcsin(s12)),
        theta23=float(np.arcsin(s23)),
        theta13=float(np.arcsin(s13)),
        delta=delta,
        J=float(np.imag(Q)),
        unitarity_defect=unit,
    )


def flavor_observables(
    Y: np.ndarray,
    higgs_up: Sequence[complex] | np.ndarray,
    higgs_down: Sequence[complex] | np.ndarray,
    *,
    higgs_index: int = 2,
) -> dict[str, Any]:
    """Masses, hierarchies and mixing from a single Yukawa tensor with two Higgs VEV directions.

    Builds ``M_u = Y . v_u`` and ``M_d = Y . v_d``, then returns ascending masses, hierarchies and
    the left mixing matrix ``V = U_{uL}^dagger U_{dL}`` with its PDG angles.
    """
    Mu = effective_mass_matrix(Y, higgs_up, higgs_index=higgs_index)
    Md = effective_mass_matrix(Y, higgs_down, higgs_index=higgs_index)
    mu, _, _ = diagonalize_mass_matrix(Mu)
    md, _, _ = diagonalize_mass_matrix(Md)
    V = mixing_matrix(Mu, Md)
    return dict(
        M_up=Mu,
        M_down=Md,
        masses_up=mu,
        masses_down=md,
        hierarchy_up=yukawa_hierarchy(Mu),
        hierarchy_down=yukawa_hierarchy(Md),
        mixing=V,
        angles=mixing_angles(V),
    )


# ----------------------------------------------------------------------------
# Kaluza-Klein scale
# ----------------------------------------------------------------------------


def first_nonzero_eigenvalue(eigenvalues: Sequence[float] | np.ndarray, *, zero_tol: float = 1e-6) -> float:
    """Lowest eigenvalue above ``zero_tol * max|lambda|`` (skips the constant zero mode)."""
    lam = np.sort(np.asarray(eigenvalues, dtype=float))
    thr = zero_tol * max(float(np.abs(lam).max()), 1.0)
    nz = lam[lam > thr]
    if len(nz) == 0:
        raise ValueError("No non-zero eigenvalue found")
    return float(nz[0])


def kk_mass_scale(
    lambda1_normalized: float,
    volume: float | None = None,
    *,
    lambda1_err: float | None = None,
    volume_err: float | None = None,
) -> dict[str, float]:
    """Kaluza-Klein mass scale from the first non-zero (volume-normalized) Laplacian eigenvalue.

    ``lambda1_normalized`` is ``lambda_1 Vol^{1/3}`` (``calabio``'s ``Vol = 1`` convention), so the
    dimensionless invariant is ``m_hat = sqrt(lambda1_normalized)``. For a physical volume
    ``Vol = V l^6`` the KK mass is ``M_KK = sqrt(lambda_1) = m_hat V^{-1/6} / l`` (roadmap formula
    ``M_KK = sqrt(lambda_1) / Vol^{1/6}`` with ``lambda_1`` in volume-normalized units).
    Propagates independent MC errors on ``lambda1`` and ``V``.
    """
    m_hat = float(np.sqrt(lambda1_normalized))
    out = dict(m_hat=m_hat, lambda1_normalized=float(lambda1_normalized))
    m_hat_err = 0.5 * m_hat * (lambda1_err / lambda1_normalized) if lambda1_err is not None else None
    if m_hat_err is not None:
        out["m_hat_err"] = float(m_hat_err)
    if volume is not None:
        M = m_hat * volume ** (-1.0 / 6.0)
        out["M_KK"] = float(M)
        rel2 = 0.0
        if m_hat_err is not None:
            rel2 += (m_hat_err / m_hat) ** 2
        if volume_err is not None:
            rel2 += (volume_err / (6.0 * volume)) ** 2
        if m_hat_err is not None or volume_err is not None:
            out["M_KK_err"] = float(M * np.sqrt(rel2))
    return out


def kk_gap_ratio(eigenvalues: Sequence[float] | np.ndarray, zero_tol: float = 1e-6) -> float:
    """Ratio ``lambda_2 / lambda_1`` of the first two distinct non-zero levels (spectral gap structure)."""
    lam = np.sort(np.asarray(eigenvalues, dtype=float))
    thr = zero_tol * max(float(np.abs(lam).max()), 1.0)
    nz = lam[lam > thr]
    return float(nz[1] / nz[0]) if len(nz) > 1 else float("nan")


# ----------------------------------------------------------------------------
# Moduli derivatives & sensitivity
# ----------------------------------------------------------------------------


def moduli_derivative(
    fn: Callable[[np.ndarray], np.ndarray],
    p: Sequence[float] | np.ndarray,
    *,
    eps: float = 1e-3,
    richardson: bool = True,
) -> np.ndarray:
    """Jacobian ``d fn / d p`` of an array-valued observable w.r.t. real moduli ``p``.

    Central differences with optional one-level Richardson extrapolation
    (``D = (4 D(h/2) - D(h)) / 3``, error ``O(h^4)``). Result has shape ``fn(p).shape + (len(p),)``.
    Use correlated (common-random-number) point clouds inside ``fn`` to keep MC noise out of the
    difference quotient.
    """
    p0 = np.atleast_1d(np.asarray(p, dtype=float))
    f0 = np.asarray(fn(p0))
    jac = np.empty(f0.shape + (len(p0),), dtype=np.result_type(f0.dtype, float))

    def _cd(k: int, h: float) -> np.ndarray:
        e = np.zeros_like(p0)
        e[k] = h
        return (np.asarray(fn(p0 + e)) - np.asarray(fn(p0 - e))) / (2.0 * h)

    for k in range(len(p0)):
        h = eps * max(1.0, abs(float(p0[k])))
        d1 = _cd(k, h)
        jac[..., k] = (4.0 * _cd(k, 0.5 * h) - d1) / 3.0 if richardson else d1
    return jac


def log_sensitivity(values: np.ndarray, jacobian: np.ndarray, p: Sequence[float] | np.ndarray) -> np.ndarray:
    """Elasticities ``d log|f| / d log p = (p / f) df/dp`` for positive moduli ``p``."""
    p_arr = np.atleast_1d(np.asarray(p, dtype=float))
    f = np.asarray(values, dtype=float)
    return jacobian * p_arr / np.where(np.abs(f) > 1e-300, f, np.nan)[..., None]


def flavor_sweet_spots(
    params: Sequence[float] | np.ndarray,
    hierarchy: Sequence[float] | np.ndarray,
    *,
    kind: str = "max",
) -> list[dict[str, float]]:
    """Locate interior extrema of a hierarchy observable along a 1D moduli scan.

    Fits a local parabola through each discrete extremum and its two neighbours and returns the
    refined location ``p*`` and value. ``kind`` is ``"max"``, ``"min"`` or ``"both"``.
    """
    x = np.asarray(params, dtype=float)
    y = np.asarray(hierarchy, dtype=float)
    out = []
    for i in range(1, len(x) - 1):
        is_max = y[i] >= y[i - 1] and y[i] >= y[i + 1]
        is_min = y[i] <= y[i - 1] and y[i] <= y[i + 1]
        if not ((kind in ("max", "both") and is_max) or (kind in ("min", "both") and is_min)):
            continue
        c = np.polyfit(x[i - 1 : i + 2], y[i - 1 : i + 2], 2)
        xs = float(-c[1] / (2 * c[0])) if abs(c[0]) > 1e-300 else float(x[i])
        xs = float(np.clip(xs, x[i - 1], x[i + 1]))
        out.append(dict(p=xs, value=float(np.polyval(c, xs)), kind="max" if is_max else "min"))
    return out
