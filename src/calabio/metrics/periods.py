"""Exact periods, Weil-Petersson geometry and BPS masses of the Dwork quintic family.

The family ``X_psi = {sum z_i^5 - 5 psi prod z_i = 0}`` has one complex-structure modulus with
large-complex-structure (LCS) point ``psi -> infinity``, conifold points ``psi^5 = 1`` and the Gepner
point ``psi = 0``. In ``z = (5 psi)^{-5}`` the holomorphic three-form periods solve the Picard-Fuchs
equation

    ``[theta^4 - 5^5 z (theta + 1/5)(theta + 2/5)(theta + 3/5)(theta + 4/5)] varpi = 0``, ``theta = z d/dz``,

with singular points ``z = 0`` (LCS), ``z_c = 5^{-5}`` (conifold) and ``z = infinity`` (Gepner).

**Frobenius basis.** ``varpi(z, eps) = z^eps sum_n c_n(eps) z^n`` with
``c_n(eps) = Gamma(5(n+eps)+1) Gamma(1+eps)^5 / (Gamma(1+5 eps) Gamma(n+eps+1)^5)`` (so ``c_0 = 1``), and
``w_k = [eps^k] varpi / (2 pi i)^k``, ``k = 0..3``. Then ``t = w_1 / w_0`` is the mirror map and
``w_k / w_0 = t^k / k! + O(e^{2 pi i t})``. Matching the special-geometry prepotential
``F = -(kappa/6) t^3 - (11/4) t^2 + (c_2.J / 24) t + zeta(3) chi / (2 (2 pi i)^3)`` (``kappa = 5``,
``c_2.J = 50``, ``chi = -200``) on its polynomial part fixes the exact, instanton-complete integral
periods

    ``X^0 = w_0``, ``X^1 = w_1``, ``F_1 = -5 w_2 - (11/2) w_1 + (25/12) w_0``,
    ``F_0 = 5 w_3 + (25/12) w_1 + zeta(3) chi / (2 pi i)^3 w_0``,

and ``e^{-K} = i (Xbar^I F_I - X^I Fbar_I) = w^dagger M w`` with the constant Hermitian ``M`` below.
``F_0`` is the central charge of the D6-brane mirror cycle, which vanishes at the conifold: it is
the period of the vanishing ``S^3`` (Strominger's massless hypermultiplet). ``X^0`` is the D0 (mirror
``T^3``) central charge that generates the infinite tower of the LCS limit.

Inside ``|z| < z_c`` (``|psi| > 1``) the series is summed directly; elsewhere the four solutions are
continued with the Picard-Fuchs ODE along a path that detours around ``z_c``. ``e^{-K}`` is
single-valued (the conifold monodromy is symplectic), so the side of the detour does not matter, which
:func:`dwork_periods` uses as a self-check.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy import integrate, special

__all__ = [
    "DWORK_CHI",
    "DWORK_C2J",
    "DWORK_KAPPA",
    "HYPERGEOMETRIC_MODELS",
    "dwork_conifold_monodromy",
    "dwork_kahler_potential",
    "dwork_periods",
    "dwork_wp_curvature",
    "dwork_wp_distance",
    "dwork_wp_metric",
    "hypergeometric_gv_invariants",
    "integral_periods",
    "kahler_metric_matrix",
]

DWORK_KAPPA = 5.0
DWORK_C2J = 50.0
DWORK_CHI = -200.0
Z_CONIFOLD = 5.0**-5
_L_CONIFOLD = -5.0 * np.log(5.0)
_ZETA3 = float(special.zeta(3.0))
_TWO_PI_I = 2j * np.pi


def kahler_metric_matrix(kappa: float = DWORK_KAPPA, chi: float = DWORK_CHI) -> np.ndarray:
    """Constant Hermitian ``M`` with ``e^{-K} = w^dagger M w`` in the scaled Frobenius basis ``w``."""
    M = np.zeros((4, 4), dtype=np.complex128)
    M[0, 0] = -_ZETA3 * chi / (4.0 * np.pi**3)
    M[0, 3], M[3, 0] = 1j * kappa, -1j * kappa
    M[1, 2], M[2, 1] = -1j * kappa, 1j * kappa
    return M


def integral_periods(w: np.ndarray, kappa: float = DWORK_KAPPA, c2j: float = DWORK_C2J, chi: float = DWORK_CHI) -> dict[str, np.ndarray]:
    """Integral symplectic periods ``(F_0, F_1, X^0, X^1)`` from the scaled Frobenius periods ``w (..., 4)``."""
    w = np.asarray(w)
    zc = _ZETA3 * chi / _TWO_PI_I**3
    F0 = kappa * w[..., 3] + (c2j / 24.0) * w[..., 1] + zc * w[..., 0]
    F1 = -kappa * w[..., 2] - (11.0 / 2.0) * w[..., 1] + (c2j / 24.0) * w[..., 0]
    return dict(F0=F0, F1=F1, X0=w[..., 0], X1=w[..., 1])


# ----------------------------------------------------------------------------
# Frobenius series (|z| < z_c)
# ----------------------------------------------------------------------------


def _eps_exp(c: np.ndarray) -> np.ndarray:
    """Taylor coefficients (to eps^3) of exp(c1 eps + c2 eps^2 + c3 eps^3) for rows c = (c1, c2, c3)."""
    c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2]
    one = np.ones_like(c1)
    return np.stack([one, c1, c2 + c1**2 / 2.0, c3 + c1 * c2 + c1**3 / 6.0], axis=-1)


def _series_theta_jets(z: complex, n_theta: int = 3, rtol: float = 1e-17) -> np.ndarray:
    """``theta^j varpi_k`` (unscaled Frobenius components) at ``z``: array ``(n_theta + 1, 4)``."""
    r = abs(z) / Z_CONIFOLD
    if r >= 1.0:
        raise ValueError(f"series needs |z| < z_c (|psi| > 1); got |z|/z_c = {r:.6f}")
    n_terms = int(min(max(np.log(rtol) / np.log(max(r, 1e-300)), 1.0) * 1.05 + 60.0 / (1.0 - r) + 50, 8_000_000))
    L = complex(np.log(z))
    S = np.zeros((n_theta + 1, 4), dtype=np.complex128)
    chunk = 400_000
    for a in range(0, n_terms, chunk):
        n = np.arange(a, min(a + chunk, n_terms), dtype=float)
        g0 = special.gammaln(5 * n + 1) - 5 * special.gammaln(n + 1)
        g1 = 5 * special.digamma(5 * n + 1) - 5 * special.digamma(n + 1)
        g2 = 25 * special.polygamma(1, 5 * n + 1) - 5 * special.polygamma(1, n + 1) - 20 * special.polygamma(1, 1)
        g3 = 125 * special.polygamma(2, 5 * n + 1) - 5 * special.polygamma(2, n + 1) - 120 * special.polygamma(2, 1)
        A = _eps_exp(np.stack([g1, g2 / 2.0, g3 / 6.0], axis=-1))  # (m, 4): Taylor of c_n(eps)/c_n(0)
        mag = np.exp(g0 + n * L)  # c_n(0) z^n (complex)
        P = np.zeros((len(n), 4))  # (n + eps)^j Taylor, built iteratively
        P[:, 0] = 1.0
        for j in range(n_theta + 1):
            # product A * P truncated at eps^3
            prod = np.zeros((len(n), 4))
            for p in range(4):
                for q in range(4 - p):
                    prod[:, p + q] += A[:, p] * P[:, q]
            S[j] += np.einsum("m,mk->k", mag, prod)
            # P <- P * (n + eps)
            P_new = n[:, None] * P
            P_new[:, 1:] += P[:, :-1]
            P = P_new
    # multiply by z^eps = exp(eps L)
    e = np.array([1.0, L, L**2 / 2.0, L**3 / 6.0], dtype=np.complex128)
    out = np.zeros_like(S)
    for p in range(4):
        for q in range(4 - p):
            out[:, p + q] += e[p] * S[:, q]
    return out


# ----------------------------------------------------------------------------
# Picard-Fuchs continuation
# ----------------------------------------------------------------------------


def _pf_rhs(L: complex, y: np.ndarray) -> np.ndarray:
    z = np.exp(L)
    Y = y.reshape(4, 4)  # (theta order, solution)
    t4 = 3125.0 * z * (2.0 * Y[3] + 1.4 * Y[2] + 0.4 * Y[1] + 0.0384 * Y[0]) / (1.0 - 3125.0 * z)
    return np.concatenate([Y[1], Y[2], Y[3], t4])


def _continue(y0: np.ndarray, path: Sequence[complex], rtol: float = 1e-12) -> np.ndarray:
    """Integrate the PF system along the piecewise-linear path in ``L = log z``."""
    y = y0.reshape(-1).astype(np.complex128)
    for La, Lb in zip(path[:-1], path[1:]):
        d = Lb - La
        if abs(d) == 0:
            continue

        def f(s: float, yy: np.ndarray, La: complex = La, d: complex = d) -> np.ndarray:
            return _pf_rhs(La + s * d, yy) * d

        sol = integrate.solve_ivp(f, (0.0, 1.0), y, method="DOP853", rtol=rtol, atol=1e-14 * max(1.0, float(np.abs(y).max())))
        y = sol.y[:, -1]
    return y.reshape(4, 4)


def _arc(Lc: complex, r: float, phi0: float, phi1: float, n: int = 24) -> list[complex]:
    return [Lc + r * np.exp(1j * p) for p in np.linspace(phi0, phi1, n)]


_PSI_START = 1.25


def _jets_at(psi: complex, side: str = "upper") -> np.ndarray:
    """``theta^j varpi_k`` (unscaled, ``(4, 4)``) at ``psi``; series for ``|psi| > 1``, else PF continuation."""
    z = (5.0 * psi) ** -5
    if abs(z) < 0.9 * Z_CONIFOLD:
        return _series_theta_jets(z)
    L_t = complex(-5.0 * np.log(5.0 * complex(psi)))
    L_s = complex(-5.0 * np.log(5.0 * _PSI_START))
    y0 = _series_theta_jets(np.exp(L_s))
    dist = abs(L_t - _L_CONIFOLD)
    if dist < 1e-9:
        raise ValueError("psi is at the conifold point")
    r = min(0.08, 0.5 * dist)
    # straight towards the conifold, around it on a circle of radius r (above or below), then out
    phi_t = float(np.angle(L_t - _L_CONIFOLD))  # in (-pi, pi]
    if side == "upper":
        arc = _arc(_L_CONIFOLD, r, np.pi, phi_t if phi_t > -0.5 * np.pi else phi_t + 2 * np.pi)
    elif side == "lower":
        arc = _arc(_L_CONIFOLD, r, -np.pi, phi_t - 2 * np.pi if phi_t > 0.5 * np.pi else phi_t)
    else:
        raise ValueError("side must be 'upper' or 'lower'")
    path = [L_s, _L_CONIFOLD - r] + arc + [L_t]
    return _continue(y0, path)


def dwork_periods(psi: complex | Sequence[complex] | np.ndarray, *, side: str = "upper") -> dict[str, Any]:
    """Scaled Frobenius periods ``w_k(psi)`` and their first two ``psi``-derivatives.

    Returns ``w``, ``dw``, ``d2w`` of shape ``(n, 4)`` (``w_k = varpi_k / (2 pi i)^k``) together with the
    integral periods :func:`integral_periods` and the mirror map ``t = w_1 / w_0``.
    """
    ps = np.atleast_1d(np.asarray(psi, dtype=np.complex128))
    scale = np.array([_TWO_PI_I**-k for k in range(4)])
    W, DW, D2W = [], [], []
    for p in ps:
        jets = _jets_at(complex(p), side=side)  # (theta order j, k)
        # d/dpsi = (dL/dpsi) theta with dL/dpsi = -5/psi ; d2/dpsi2 = (25/psi^2) theta^2 + (5/psi^2) theta
        w = jets[0] * scale
        dw = (-5.0 / p) * jets[1] * scale
        d2w = ((25.0 / p**2) * jets[2] + (5.0 / p**2) * jets[1]) * scale
        W.append(w)
        DW.append(dw)
        D2W.append(d2w)
    w_arr = np.asarray(W)
    out = dict(psi=ps, w=w_arr, dw=np.asarray(DW), d2w=np.asarray(D2W), t=w_arr[:, 1] / w_arr[:, 0])
    out.update(integral_periods(w_arr))
    return out


def dwork_kahler_potential(psi: complex | Sequence[complex] | np.ndarray, **kw: Any) -> dict[str, Any]:
    """Exact ``e^{-K}(psi) = i int Omega ^ Omegabar`` (periods normalized as above) and ``K``."""
    P = dwork_periods(psi, **kw)
    M = kahler_metric_matrix()
    E = np.real(np.einsum("ni,ij,nj->n", P["w"].conj(), M, P["w"]))
    return dict(P, e_minus_K=E, K=-np.log(E))


def dwork_wp_metric(psi: complex | Sequence[complex] | np.ndarray, **kw: Any) -> dict[str, Any]:
    """Exact Weil-Petersson metric ``g_{psi psibar} = d dbar K`` from analytic period derivatives.

    Also returns the BPS masses (reduced Planck units) ``m = e^{K/2} |Z|`` of the conifold D6 state
    (``Z = F_0``) and of the D0 tower generator (``Z = X^0``).
    """
    P = dwork_kahler_potential(psi, **kw)
    M = kahler_metric_matrix()
    w, dw = P["w"], P["dw"]
    E = P["e_minus_K"]
    dE = np.einsum("ni,ij,nj->n", w.conj(), M, dw)
    ddE = np.real(np.einsum("ni,ij,nj->n", dw.conj(), M, dw))
    g = -ddE / E + np.abs(dE) ** 2 / E**2
    eK2 = 1.0 / np.sqrt(E)
    return dict(P, g_wp=g, m_D6=eK2 * np.abs(P["F0"]), m_D0=eK2 * np.abs(P["X0"]))


def dwork_wp_curvature(psi: float | Sequence[float] | np.ndarray, *, rel_h: float = 2e-3, **kw: Any) -> dict[str, Any]:
    """Gaussian curvature ``K_G = -(1/g) d dbar log g`` of the Weil-Petersson metric (``ds^2 = 2 g |dpsi|^2``).

    ``d dbar = Laplacian / 4`` is evaluated with a 5-point complex stencil of exact metric values,
    ``h = rel_h * |psi - 1|``. At LCS ``K_G -> -2/3`` (``R = 2 K_G -> -4/3``).
    """
    ps = np.atleast_1d(np.asarray(psi, dtype=float))
    K_G, g0 = [], []
    for p in ps:
        h = rel_h * abs(p - 1.0)  # |psi - 1| is the distance to the nearest singular point for psi >= 1/2
        st = np.array([p, p + h, p - h, p + 1j * h, p - 1j * h])
        g = dwork_wp_metric(st, **kw)["g_wp"]
        lg = np.log(g)
        lap = (lg[1] + lg[2] + lg[3] + lg[4] - 4 * lg[0]) / h**2
        K_G.append(-(lap / 4.0) / g[0])
        g0.append(g[0])
    return dict(psi=ps, gaussian_curvature=np.asarray(K_G), g_wp=np.asarray(g0))


def dwork_wp_distance(psi_a: float, psi_b: float, *, epsabs: float = 1e-10, **kw: Any) -> float:
    """Weil-Petersson geodesic-path length ``int sqrt(2 g) |dpsi|`` along the real segment ``[psi_a, psi_b]``.

    The segment must not cross ``psi = 1`` in its interior; the integrable ``sqrt(log)`` singularity at
    an endpoint ``psi = 1`` is handled with the substitution ``psi = 1 +- e^u``.
    """
    a, b = sorted((float(psi_a), float(psi_b)))
    if a < 1.0 < b:
        raise ValueError("segment crosses the conifold; split it at psi = 1")

    def sqrt2g(p: float) -> float:
        return float(np.sqrt(2.0 * dwork_wp_metric(p, **kw)["g_wp"][0]))

    if a == 1.0 or b == 1.0:
        other = b if a == 1.0 else a
        s = 1.0 if other > 1.0 else -1.0
        u_hi = np.log(abs(other - 1.0))
        u_lo = np.log(1e-7)

        def f(u: float) -> float:
            return sqrt2g(1.0 + s * np.exp(u)) * np.exp(u)

        val, _ = integrate.quad(f, u_lo, u_hi, epsabs=epsabs, limit=200)
        x0 = float(np.exp(u_lo))  # analytic tail: int_0^x0 sqrt(2 g) ~ x0 sqrt(2 g(x0)) (1 + 1 / (2 log(1/x0)))
        return float(val + x0 * sqrt2g(1.0 + s * x0) * (1.0 + 0.5 / np.log(1.0 / x0)))
    val, _ = integrate.quad(sqrt2g, a, b, epsabs=epsabs, limit=200)
    return float(val)


def dwork_conifold_monodromy(radius: float = 0.05) -> dict[str, Any]:
    """Numerical monodromy ``T`` of ``w`` around ``z_c`` (``w -> T w``) and its rank-one logarithm.

    Picard-Lefschetz predicts ``T = 1 - N`` with ``N`` of rank one whose image is spanned by the
    vanishing period: returns ``T``, the singular values of ``N`` and the coefficient vector ``u`` with
    ``N w = (u . w) n`` normalized so that ``u . w`` is proportional to ``F_0``.
    """
    L0 = _L_CONIFOLD - radius
    scale = np.array([_TWO_PI_I**-k for k in range(4)])
    y0 = _series_theta_jets(np.exp(L0))
    path = [L0] + _arc(_L_CONIFOLD, radius, np.pi, -np.pi, 64)
    y1 = _continue(y0, path)
    W0 = y0 * scale[None, :]  # (theta order, k) at the base point
    W1 = y1 * scale[None, :]
    # continued solutions w1_k = sum_j T_kj w0_j (as functions): solve with the 4 theta-jets
    T = np.linalg.solve(W0, W1).T
    N = np.eye(4) - T
    _, s, Vh = np.linalg.svd(N)
    u = Vh[0]  # N = s_0 U_0 (Vh_0 . w): the row space is the vanishing period
    # rotate/scale u to match the F0 coefficient vector
    f0 = np.array([_ZETA3 * DWORK_CHI / _TWO_PI_I**3, DWORK_C2J / 24.0, 0.0, DWORK_KAPPA])
    lam = np.vdot(u, f0) / np.vdot(u, u)
    return dict(T=T, N_singular_values=s, vanishing_coeffs=lam * u, F0_coeffs=f0, rel_mismatch=float(np.linalg.norm(lam * u - f0) / np.linalg.norm(f0)))


# ----------------------------------------------------------------------------
# Genus-0 Gopakumar-Vafa invariants from the B-model (exact rational series)
# ----------------------------------------------------------------------------

#: One-parameter hypergeometric models: (degree d, weights w_i, triple intersection kappa).
HYPERGEOMETRIC_MODELS: dict[str, tuple[int, tuple[int, ...], int]] = {
    "quintic": (5, (1, 1, 1, 1, 1), 5),
    "sextic": (6, (1, 1, 1, 1, 2), 3),
    "octic": (8, (1, 1, 1, 1, 4), 2),
    "decantic": (10, (1, 1, 1, 2, 5), 1),
}


def _ser_mul(a: list[Any], b: list[Any], n: int) -> list[Any]:
    from fractions import Fraction

    out = [Fraction(0)] * n
    for i, ai in enumerate(a[:n]):
        if ai:
            for j, bj in enumerate(b[: n - i]):
                out[i + j] += ai * bj
    return out


def _ser_inv(a: list[Any], n: int) -> list[Any]:
    from fractions import Fraction

    out = [Fraction(0)] * n
    out[0] = Fraction(1) / a[0]
    for k in range(1, n):
        out[k] = -sum((a[j] * out[k - j] for j in range(1, min(k, len(a) - 1) + 1)), Fraction(0)) / a[0]
    return out


def _ser_exp(a: list[Any], n: int) -> list[Any]:
    """exp of a series with ``a[0] = 0`` (``f' = a' f``)."""
    from fractions import Fraction

    out = [Fraction(0)] * n
    out[0] = Fraction(1)
    for k in range(1, n):
        out[k] = sum((j * a[j] * out[k - j] for j in range(1, min(k, len(a) - 1) + 1)), Fraction(0)) / k
    return out


def _ser_compose(a: list[Any], z: list[Any], n: int) -> list[Any]:
    """``a(z(q))`` for ``z[0] = 0``."""
    from fractions import Fraction

    out = [Fraction(0)] * n
    p = [Fraction(1)] + [Fraction(0)] * (n - 1)
    for ak in a[:n]:
        if ak:
            out = [o + ak * pk for o, pk in zip(out, p)]
        p = _ser_mul(p, z, n)
    return out


def hypergeometric_gv_invariants(model: str | tuple[int, tuple[int, ...], int] = "quintic", max_degree: int = 5) -> dict[str, Any]:
    """Genus-0 Gopakumar-Vafa invariants ``n_d`` of a one-parameter hypergeometric CY from its mirror.

    Exact rational arithmetic: with ``varpi_0 = sum_n c_n z^n``, ``c_n = (dn)! / prod_i (w_i n)!`` and
    ``varpi_1 = varpi_0 log z + sum_n c_n (d H_{dn} - sum_i w_i H_{w_i n}) z^n``, the mirror map is
    ``q = exp(varpi_1 / varpi_0)`` and the A-model Yukawa coupling is

        ``Y(q) = kappa / ((1 - mu z) varpi_0^2) * (q dz/dq / z)^3 = kappa + sum_d n_d d^3 q^d / (1 - q^d)``,

    ``mu = d^d / prod_i w_i^{w_i}``. Returns the integer invariants (non-integrality would signal an
    error in the periods), the Yukawa coefficients and the model data.
    """
    from fractions import Fraction
    from math import factorial, prod

    d, weights, kappa = HYPERGEOMETRIC_MODELS[model] if isinstance(model, str) else model
    if sum(weights) != d:
        raise ValueError("Calabi-Yau condition requires sum(weights) == degree")
    n = max_degree + 1

    def H(m: int) -> Fraction:
        return sum((Fraction(1, k) for k in range(1, m + 1)), Fraction(0))

    c = [Fraction(factorial(d * k), prod(factorial(w * k) for w in weights)) for k in range(n)]
    s = [c[k] * (d * H(d * k) - sum((w * H(w * k) for w in weights), Fraction(0))) for k in range(n)]
    mu = Fraction(d**d, prod(w**w for w in weights))
    # q = z * E(z), E = exp(S / w0)
    ratio = _ser_mul(s, _ser_inv(c, n), n)
    E = _ser_exp(ratio, n)
    # invert q = z E(z): z = q F(q), iterate z <- q / E(z)
    zq = [Fraction(0), Fraction(1)] + [Fraction(0)] * (n - 2)
    Einv = _ser_inv(E, n)
    for _ in range(n):
        zq = [Fraction(0)] + _ser_compose(Einv, zq, n)[: n - 1]
    # theta_z log q = 1 + theta_z (S / w0); (q dz/dq)/z = 1 / theta_z log q
    th = [Fraction(1)] + [k * ratio[k] for k in range(1, n)]
    yz = _ser_mul(_ser_mul(_ser_inv(_ser_mul(c, c, n), n), _ser_inv([Fraction(1), -mu], n), n), _ser_inv(_ser_mul(_ser_mul(th, th, n), th, n), n), n)
    yz = [kappa * v for v in yz]
    yq = _ser_compose(yz, zq, n)
    # a_k = sum_{m | k} n_m m^3  (expand q^m/(1-q^m))
    nd: dict[int, Fraction] = {}
    for k in range(1, n):
        acc = sum((nd[m] * m**3 for m in nd if k % m == 0), Fraction(0))
        nd[k] = (yq[k] - acc) / k**3
    integral = all(v.denominator == 1 for v in nd.values())
    return dict(
        model=model if isinstance(model, str) else "custom",
        degree=d,
        weights=list(weights),
        kappa=kappa,
        mu=int(mu) if mu.denominator == 1 else float(mu),
        yukawa_q_coefficients=[int(v) if v.denominator == 1 else float(v) for v in yq],
        gv=[int(nd[k]) if nd[k].denominator == 1 else float(nd[k]) for k in range(1, n)],
        integral=integral,
    )
