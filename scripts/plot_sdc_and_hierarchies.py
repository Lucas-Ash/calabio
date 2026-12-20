#!/usr/bin/env python
"""Figures for the Swampland Distance Conjecture study near the conifold and the monad mass hierarchies.

Reads ``data/benchmarks/conifold/sdc_conifold.json`` and ``data/benchmarks/pheno/monad_mass_hierarchies.json``
(and, if present, ``data/benchmarks/pheno/monad_residue_validation.json``) and writes
``figures/qa/qa_23_sdc_conifold.png`` and ``figures/qa/qa_24_monad_mass_hierarchies.png``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SQRT32 = float(np.sqrt(1.5))


def _style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)


def _title(ax: plt.Axes, s: str) -> None:
    ax.set_title(s, loc="left", fontsize=11, color=INK)


# ----------------------------------------------------------------------------
# SDC near the conifold
# ----------------------------------------------------------------------------


def plot_sdc(path: Path, out: Path) -> None:
    d = json.loads(path.read_text())
    L, G = d["lcs_side"], d["gepner_side"]
    fits = d["fits"]
    d_ref = fits["lcs"]["d_conifold_from_psi2"]
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=150)
    (a, b, c), (e, f, h) = axes

    # (a) BPS masses versus signed distance (0 at psi = 2; conifold at -d_ref; Gepner side beyond)
    xL = np.asarray(L["distance_to_conifold"]) - d_ref
    xG = -d_ref - np.asarray(G["distance_to_conifold"])
    mD0L, mD6L = np.asarray(L["m_D0"]), np.asarray(L["m_D6"])
    mD0G, mD6G = np.asarray(G["m_D0"]), np.asarray(G["m_D6"])
    for nmul, al in ((1, 1.0), (2, 0.45), (3, 0.3), (4, 0.2)):
        lab = "D0 tower  m_n = n e^{K/2}|X⁰|" if nmul == 1 else None
        a.semilogy(xL, nmul * mD0L, color=BLUE, lw=2 if nmul == 1 else 1.2, alpha=al, label=lab)
    a.semilogy(xL, mD6L, color=ORANGE, lw=2.4, label="conifold state  m = e^{K/2}|F₀|  (one hypermultiplet)")
    a.semilogy(xG, mD6G, color=ORANGE, lw=2.4)
    a.semilogy(xG, mD0G, color=BLUE, lw=2, alpha=0.55)
    a.axvline(-d_ref, color=INK2, ls="--", lw=1)
    a.text(-d_ref + 0.06, 3e-5, f"conifold ψ = 1:\none hypermultiplet massless\nat finite distance {d_ref:.3f} from ψ = 2", fontsize=8.5, color=INK, va="bottom")
    xs = np.linspace(2.0, xL.max(), 10)
    sel = np.asarray(L["psi"]) > 100
    c0 = np.exp(np.mean(np.log(mD0L[sel]) + SQRT32 * xL[sel]))
    a.semilogy(xs, c0 * np.exp(-SQRT32 * xs), color=INK, ls=":", lw=1.3, label=f"e^(−√(3/2) d); fitted rate {fits['lcs']['D0_tower_rate']:.4f}")
    a.set_xlim(xG.min(), xL.max())
    a.set_ylim(1e-7, 5)
    a.set_xlabel("Weil–Petersson distance from ψ = 2  (← Gepner side | LCS →)")
    a.set_ylabel("m / M_Pl")
    _title(a, "(a) Light states: finite distance vs infinite distance")
    a.legend(frameon=False, fontsize=8.3, loc="lower right")
    _style(a)

    # (b) WP metric and its log divergence
    A = fits["A_pred"]
    for S, col, lab in ((L, BLUE, "ψ > 1 (towards LCS)"), (G, AQUA, "ψ < 1 (towards Gepner)")):
        x = np.asarray(S["one_minus_psi_abs"])
        b.semilogx(x, S["g_wp"], color=col, lw=2.2, label=lab)
    x = np.asarray(L["one_minus_psi_abs"])
    sel = x < 1e-3
    B = float(np.mean(np.asarray(L["g_wp"])[sel] - A * np.log(1 / x[sel])))
    xx = np.geomspace(1e-6, 3e-2, 20)
    b.semilogx(xx, A * np.log(1 / xx) + B, color=INK, ls=":", lw=1.5,
               label=f"A log(1/|ψ−1|) + B,  A = |F₀′|²/(π e^{{-K}}) = {A:.4f}")
    b.set_xlim(1e-6, 1e4)
    b.set_ylim(0, None)
    b.set_xlabel("|ψ − 1|")
    b.set_ylabel(r"$g_{\psi\bar\psi}$  (exact Weil–Petersson metric)")
    _title(b, f"(b) Log-divergent metric (fits: A = {fits['lcs_side']['A_fit']:.4f} / {fits['gepner_side']['A_fit']:.4f})")
    b.legend(frameon=False, fontsize=8.5, loc="upper right")
    _style(b)

    # (c) Gaussian curvature of moduli space
    C = d["curvature"]
    for key, col, lab in (("lcs_side", BLUE, "ψ > 1"), ("gepner_side", AQUA, "ψ < 1")):
        x = np.asarray(C[key]["one_minus_psi_abs"])
        c.semilogx(x, C[key]["gaussian_curvature"], "o-", color=col, lw=1.8, ms=4 if key == "gepner_side" else 3, label=lab,
                   zorder=4 if key == "lcs_side" else 3)
        if key == "lcs_side":
            near = x < 0.3
            c.semilogx(x[near], np.asarray(C[key]["conifold_asymptote"])[near], color=INK, ls=":", lw=1.6, zorder=5,
                       label="A² / (4 |ψ−1|² g³)  (conifold asymptote)")
    c.axhline(-2.0 / 3.0, color=ORANGE, ls="--", lw=1.3, label="−2/3  (LCS limit)")
    c.set_yscale("symlog", linthresh=1.0)
    c.set_ylim(-3.0, None)
    c.set_xlabel("|ψ − 1|")
    c.set_ylabel("Gaussian curvature of moduli space")
    _title(c, "(c) Curvature: +∞ at the conifold, −2/3 at LCS")
    c.legend(frameon=False, fontsize=8.5, loc="upper right")
    _style(c)

    # (e) internal geometry versus distance to the conifold
    I = d.get("internal", {})
    if I:
        D = np.asarray(I["distance_to_conifold"])
        p_cy, pe_cy = I["rm_cy_vs_distance_exponent"]
        p_fs, pe_fs = I["rm_fs_vs_distance_exponent"]
        q_cy = I.get("rm_cy_vs_eps_exponent", [np.nan])[0]
        q_fs = I.get("rm_fs_vs_eps_exponent", [np.nan])[0]
        e.loglog(D, I["rm_tip_fs"], "s-", color=ORANGE, lw=1.8, ms=7, mec="white", label=f"tip |Rm|, Fubini–Study:  ∝ Δ^{p_fs:.2f}, ∝ |1−ψ|^{q_fs:.3f}  (flat: −1)")
        e.loglog(D, I["rm_tip_cy"], "o-", color=BLUE, lw=1.8, ms=7, mec="white", label=f"tip |Rm|, Ricci-flat:  ∝ Δ^{p_cy:.2f}, ∝ |1−ψ|^{q_cy:.3f}  (CdlO: −2/3)")
        e.set_xlabel("Weil–Petersson distance to the conifold  Δ")
        e.set_ylabel("|Rm| at the tip of the vanishing S³")
        e2 = e.twinx()
        kk = I.get("kk", [])
        if kk:
            Dk = np.array([k["distance_to_conifold"] for k in kk])
            e2.errorbar(Dk, [k["lambda1_cy"] for k in kk], yerr=[k["lambda1_cy_err"] for k in kk], fmt="D", color=AQUA, ms=6,
                        mec="white", capsize=3, label="λ₁ (KK scale²), Ricci-flat")
            e2.errorbar(Dk * 1.04, [k["lambda1_fs"] for k in kk], yerr=[k["lambda1_fs_err"] for k in kk], fmt="^", color=INK2, ms=6,
                        mfc="white", capsize=3, label="λ₁, Fubini–Study")
            e2.set_ylim(0, 1.5 * max(k["lambda1_fs"] for k in kk))
            e2.set_ylabel("volume-normalized λ₁ of the Laplacian", color=INK)
            e2.legend(frameon=False, fontsize=8.3, loc="lower left")
            for sp in ("top",):
                e2.spines[sp].set_visible(False)
        e.legend(frameon=False, fontsize=7.8, loc="upper right")
        _title(e, "(d) Curvature diverges, the KK scale does not")
        _style(e)

    # (f) Monte Carlo check of int |Omega|^2 against the exact periods
    M = d.get("monte_carlo_check")
    if M:
        ps = np.asarray(M["psi"])
        f.errorbar(ps, M["ratio"], yerr=M["ratio_err"], fmt="o", color=BLUE, ms=7, mec="white", capsize=3,
                   label="calabio MC  |5ψ|² ∫|Ω|²  /  exact e^(−K)")
        f.axhline(M["C"], color=INK2, ls="--", lw=1.2, label=f"constant fit: χ² = {M['chi2']:.1f} / {M['dof']} dof")
        f.axvline(1.0, color=ORANGE, lw=1, ls=":")
        f.set_xscale("log")
        f.set_xlabel("ψ")
        f.set_ylabel("MC volume / exact period norm")
        span = 6 * float(np.max(M["ratio_err"]))
        f.set_ylim(M["C"] - span, M["C"] + span)
        _title(f, "(e) Validation: sampler vs exact periods across the conifold")
        f.legend(frameon=False, fontsize=8.5, loc="lower right")
        _style(f)

    # (h) local SDC rate of the D0 tower
    psiL = np.asarray(L["psi"])
    sel = psiL > 1.5
    rate = -np.gradient(np.log(mD0L[sel]), xL[sel])
    h.plot(xL[sel], rate, color=BLUE, lw=2.2, label="−d log m_D0 / d(distance)")
    h.axhline(SQRT32, color=INK, ls=":", lw=1.3, label="√(3/2): asymptotic rate")
    h.axhline(1 / np.sqrt(2), color=ORANGE, ls="--", lw=1.3, label="1/√2: sharpened SDC bound (d = 4)")
    h.set_ylim(0, 1.6)
    h.set_xlabel("Weil–Petersson distance from ψ = 2")
    h.set_ylabel("local decay rate λ")
    _title(h, "(f) Exponential rate of the LCS tower")
    h.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style(h)

    fig.suptitle("Swampland Distance Conjecture near the conifold of the (mirror) quintic — exact periods + learned Ricci-flat metrics",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


# ----------------------------------------------------------------------------
# Monad mass hierarchies
# ----------------------------------------------------------------------------


def _tau_ticks(ax: plt.Axes, taus: np.ndarray) -> None:
    """Power-of-two ticks on a log tau axis (matplotlib's default minor labels collide)."""
    ks = np.arange(np.floor(np.log2(taus.min()) + 1e-9), np.ceil(np.log2(taus.max()) - 1e-9) + 1)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(2.0**ks))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{2.0**k:g}" if k >= 0 else f"1/{2.0**-k:g}" for k in ks]))


def plot_hierarchies(path: Path, out: Path, validation: Path | None = None) -> None:
    from calabio.pheno import SM_LOG10_RATIO_BANDS

    d = json.loads(path.read_text())
    T = d["per_tau"]
    taus = np.array([r["tau"] for r in T])
    dK = np.array([r["kahler_distance"] for r in T])
    cmap = LinearSegmentedColormap.from_list("tau", [AQUA, BLUE, ORANGE])
    cols = [cmap(i / max(len(T) - 1, 1)) for i in range(len(T))]
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=150)
    (a, b, c), (e, f, h) = axes

    # (a) U(24)-invariant spectrum of the physical Yukawa tensor
    for r, col in zip(T, cols):
        sv = np.asarray(r["physical"]["flattening_sv"])
        a.semilogy(np.arange(1, len(sv) + 1), sv, "-", color=col, lw=1.6, alpha=0.9)
    a.set_xlabel("index k")
    a.set_ylabel(r"$\sigma_k/\sigma_1$  of the flattening $Y_{(IJ),K}$")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.LogNorm(taus.min(), taus.max()))
    cb = fig.colorbar(sm, ax=a, pad=0.01)
    cb.set_label("τ  (t = (1, τ))")
    _title(a, f"(a) Singular values of the physical 27³ tensor ({d['h1']} families)")
    _style(a)

    # (b) dominant-Higgs mass spectrum vs Kahler distance
    ph = [r["physical"] for r in T]
    for k, col, lab in ((1, BLUE, "m₂/m₁"), (2, AQUA, "m₃/m₁"), (-1, ORANGE, "m_min/m₁")):
        y = np.array([np.log10(p["dominant_masses"][k]) for p in ph])
        ye = np.array([p["dominant_log10_se"][k] for p in ph])
        b.errorbar(dK, y, yerr=ye, fmt="o-", color=col, ms=5, mec="white", capsize=2, lw=1.8, label=f"{lab}  (HYM + harmonic)")
        yn = np.array([np.log10(r["naive"]["dominant_masses"][k]) for r in T])
        b.plot(dK, yn, "--", color=col, lw=1.2, alpha=0.7)
    b.plot([], [], "--", color=INK2, lw=1.2, label="same, naive H₀ + ambient forms")
    b.set_xlabel("constant-volume Kähler distance from τ = 1  (← τ < 1 | τ > 1 →)")
    b.set_ylabel("log₁₀ mass ratio")
    _title(b, "(b) Masses for the dominant Higgs direction")
    b.legend(frameon=False, fontsize=8.2, loc="center right", ncol=1)
    _style(b)

    # (c) random Higgs ensemble vs Standard-Model bands
    for idx, col in ((0, AQUA), (len(T) // 2, BLUE), (len(T) - 1, ORANGE)):
        r = T[idx]["physical"]
        c.scatter(r["random_log10_m2_m1"], r["random_log10_m3_m1"], s=6, color=col, alpha=0.35, lw=0, label=f"random Higgs, τ = {taus[idx]:.3g}")
        c.scatter([r["best_log10_m2_m1"]], [r["best_log10_m3_m1"]], s=90, marker="*", color=col, edgecolor=INK, lw=0.6)
    for name, (x2, x3) in SM_LOG10_RATIO_BANDS.items():
        c.add_patch(plt.Rectangle((x2 - 0.5, x3 - 0.5), 1.0, 1.0, fill=False, ec=INK2, lw=1, ls="--"))
        c.text(x2, x3 + 0.55, name, fontsize=8, color=INK, ha="center")
    c.scatter([], [], s=90, marker="*", color=INK2, label="most hierarchical direction (gradient search)")
    c.set_xlabel("log₁₀ m₂/m₁")
    c.set_ylabel("log₁₀ m₃/m₁")
    c.set_xlim(-3.2, 0.1)
    c.set_ylim(-6.2, 0.1)
    _title(c, "(c) Generation hierarchy vs Standard-Model orders of magnitude")
    c.legend(frameon=False, fontsize=8, loc="lower right")
    _style(c)

    # (e) best achievable hierarchy vs moduli
    for key, col, lab in (("best_log10_m2_m1", BLUE, "best log₁₀ m₂/m₁"), ("best_log10_m3_m1", AQUA, "best log₁₀ m₃/m₁")):
        e.plot(dK, [p[key] for p in ph], "o-", color=col, lw=1.8, ms=5, mec="white", label=lab)
    for key, col in (("random_log10_m2_m1_quantiles", BLUE), ("random_log10_m3_m1_quantiles", AQUA)):
        q = np.array([p[key] for p in ph])
        e.fill_between(dK, q[:, 1], q[:, 3], color=col, alpha=0.18, lw=0)
        e.plot(dK, q[:, 2], ":", color=col, lw=1.2)
    e.plot([], [], ":", color=INK2, label="random Higgs: median and 25–75% band")
    e.set_xlabel("constant-volume Kähler distance from τ = 1")
    e.set_ylabel("log₁₀ mass ratio")
    _title(e, "(d) How hierarchical can the top three get?")
    lo = min(min(p["best_log10_m3_m1"] for p in ph), float(np.min([p["random_log10_m3_m1_quantiles"][1] for p in ph])))
    e.set_ylim(lo - 0.35, None)
    e.legend(frameon=False, fontsize=8.3, loc="lower left", ncol=2)
    _style(e)

    # (f) normalization: field-metric condition number per variant
    for key, col, lab in (("naive", INK2, "H₀ + ambient"), ("hym_ambient", ORANGE, "HYM + ambient"), ("physical", BLUE, "HYM + harmonic")):
        cond = [np.max(r[key]["G_eigenvalues"]) / np.min(r[key]["G_eigenvalues"]) for r in T]
        f.semilogy(taus, cond, "o-", color=col, lw=1.8, ms=5, mec="white", label=lab)
    f.set_xscale("log")
    _tau_ticks(f, taus)
    f.set_xlabel("τ")
    f.set_ylabel(r"condition number of the field metric $G_{I\bar J}$")
    _title(f, "(e) Kinetic-term normalization across moduli")
    f.legend(frameon=False, fontsize=8.5)
    _style(f)

    # (h) validation summary
    h.semilogx(taus, [r["hym_rel_residual"] for r in T], "o-", color=BLUE, lw=1.8, ms=5, mec="white", label="HYM residual / H₀ residual")
    h.semilogx(taus, [r["hodge_energy_harmonic"] / r["hodge_energy_ambient"] for r in T], "s-", color=AQUA, lw=1.8, ms=5, mec="white",
               label="Hodge energy: harmonic / ambient")
    for x in d["taus_anchor"]:
        h.axvline(x, color=GRID, lw=3, zorder=0)
    h.set_ylim(0, 1.1)
    _tau_ticks(h, taus)
    h.set_xlabel("τ  (grey: HYM training anchors)")
    h.set_ylabel("ratio")
    rc = d["residue_check"]
    txt = (f"exact λ: socle dim {rc['quotient_dim']}, gap {rc['singular_gap']:.1e},\n"
           f"{rc['n_zeros']}/{rc['expected_zeros']} zeros of f, residue mismatch {rc['zeros_functional_mismatch']:.1e}")
    mc = d["monte_carlo_vs_residue"]
    txt += f"\nMC λ at {d['n_points']} pts: signal/noise {mc['significance']:.2f}"
    if validation is not None and validation.exists():
        v = json.loads(validation.read_text())
        txt += (f"\nMC at {v['n_points'] / 1e6:.1f}M pts: κ significance {v['significance']:.1f}σ,"
                f"\n  null projections {', '.join(f'{z:.1f}' for z in v['null_z'])}σ")
    h.text(0.02, 0.03, txt, transform=h.transAxes, fontsize=8, color=INK, va="bottom")
    _title(h, "(f) Numerical quality")
    h.legend(frameon=False, fontsize=8.3, loc="upper right")
    _style(h)

    fig.suptitle("Mass hierarchies from the SU(3) monad on the bicubic across Kähler moduli — exact 27³ couplings, HYM + harmonic normalization",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def main(argv: Any = None) -> None:
    sdc = ROOT / "data/benchmarks/conifold/sdc_conifold.json"
    hier = ROOT / "data/benchmarks/pheno/monad_mass_hierarchies.json"
    if sdc.exists():
        plot_sdc(sdc, ROOT / "figures/qa/qa_23_sdc_conifold.png")
    if hier.exists():
        plot_hierarchies(hier, ROOT / "figures/qa/qa_24_monad_mass_hierarchies.png", ROOT / "data/benchmarks/pheno/monad_residue_validation.json")


if __name__ == "__main__":
    main()
