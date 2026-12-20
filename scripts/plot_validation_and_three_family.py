#!/usr/bin/env python
"""Figures for the follow-up campaign: residue-Yukawa validation, holomorphic scan, conifold calibration, three families.

* ``figures/qa/qa_25_residue_validation_and_scan.png``: importance-sampled vs uniform Monte Carlo of the monad
  ``27^3`` integral against the exact residue couplings; holomorphic-only scan over complex structure and
  monad maps; robustness of the hierarchy ratios under HYM training.
* ``figures/qa/qa_26_conifold_calibration.png``: Gopakumar-Vafa invariants and the instanton expansion of the
  exact periods; calibrated volume of the vanishing ``S^3`` for the Fubini-Study and the learned metrics.
* ``figures/qa/qa_27_three_family_monad.png``: index spectra of positive monads, character decomposition of
  ``H^1(X, V)`` on Bicubic/(Z3 x Z3), bundle checks and the family metric.

Missing inputs are skipped (the panel says so).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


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


def _load(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text()) if p.exists() else None


def _missing(ax: plt.Axes, what: str) -> None:
    ax.text(0.5, 0.5, f"{what}\nnot available", ha="center", va="center", color=INK2, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def _save(fig: plt.Figure, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


# ----------------------------------------------------------------------------
# QA-25
# ----------------------------------------------------------------------------


def plot_validation_and_scan(val: dict | None, uni: dict | None, scan: dict | None, rob: dict | None, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=150)
    (a, b, c), (e, f, h) = axes

    # (a) running kappa estimates
    if val is not None:
        for d, col, lab in ((val, BLUE, "mixture importance sampling"), (uni, ORANGE, "uniform |Ω|² sampling")):
            if d is None or "kappa_running_abs" not in d:
                continue
            npts = np.arange(1, len(d["kappa_running_abs"]) + 1) * d["n_points"] / len(d["kappa_running_abs"])
            k = np.asarray(d["kappa_running_abs"])
            se = np.nan_to_num(np.asarray(d["kappa_running_se"]), nan=0.0)
            a.plot(npts, k, color=col, lw=2, label=f"{lab}: {d['significance']:.1f}σ at {d['n_points'] / 1e3:.0f}k points")
            a.fill_between(npts, k - se, k + se, color=col, alpha=0.18, lw=0)
        a.set_xscale("log")
        a.set_yscale("log")
        a.xaxis.set_minor_formatter(mticker.NullFormatter())
        a.set_xlabel("Monte Carlo points")
        a.set_ylabel("|κ| = |⟨λ_res, λ_MC⟩| / ‖λ_res‖²   (±1 SE)")
        a.legend(frameon=False, fontsize=8.5, loc="upper right")
    else:
        _missing(a, "validation run")
    _title(a, "(a) Monte Carlo of the 27³ integral: running normalization")
    _style(a)

    # (b) entries
    if val is not None and "entries" in val:
        E = val["entries"]
        x = np.concatenate([E["res_re"], E["res_im"]])
        y = np.concatenate([E["mc_re"], E["mc_im"]])
        s = np.concatenate([E["mc_se"], E["mc_se"]])
        lim = 1.15 * np.max(np.abs(x))
        b.plot([-lim, lim], [-lim, lim], color=INK2, lw=1, ls="--", zorder=0)
        b.errorbar(x, y, yerr=s, fmt="o", ms=3.2, color=BLUE, ecolor=BLUE, elinewidth=0.6, alpha=0.75, mec="none")
        b.set_xlim(-lim, lim)
        b.set_ylim(-lim, lim)
        b.set_xlabel("exact residue coupling  λ_IJK  (Re and Im, 300 largest)")
        b.set_ylabel("Monte Carlo  λ_IJK / κ   (±1 SE)")
        b.text(0.03, 0.97, f"cosine(λ_MC, λ_res) = {val['cosine_similarity']:.4f}\nresidual {val['residual_rel']:.3f} vs noise "
               f"{val['noise_rel']:.3f}\nnull projections: " + ", ".join(f"{z:.1f}σ" for z in val["null_z"]),
               transform=b.transAxes, va="top", fontsize=8.5, color=INK)
    else:
        _missing(b, "validation entries")
    _title(b, "(b) Exact couplings reproduced entry by entry")
    _style(b)

    # (c) scan: best achievable hierarchies
    if scan is not None and scan["models"]:
        for fam, col, mk in (("bicubic", BLUE, "o"), ("quintic", ORANGE, "s")):
            M = [m for m in scan["models"] if m["family"] == fam]
            if not M:
                continue
            c.scatter([m["best_log10_m2_m1"] for m in M], [m["best_log10_m3_m1"] for m in M], s=34, color=col, marker=mk,
                      edgecolor="white", lw=0.6, label=f"{fam}: best Higgs ({len(M)} models)", zorder=3)
            c.scatter([m["dominant_log10"][0] for m in M], [m["dominant_log10"][1] for m in M], s=18, facecolor="none",
                      edgecolor=col, marker=mk, lw=0.9, alpha=0.7, label=f"{fam}: dominant Higgs")
        from calabio.pheno.hierarchies import SM_LOG10_RATIO_BANDS

        for nm, (x2, x3) in SM_LOG10_RATIO_BANDS.items():
            c.plot(x2, x3, "*", ms=12, color=INK)
            c.annotate(nm, (x2, x3), textcoords="offset points", xytext=(6, -3), fontsize=8.5, color=INK)
        c.set_xlabel("log₁₀ m₂/m₁")
        c.set_ylabel("log₁₀ m₃/m₁")
        c.legend(frameon=False, fontsize=8, loc="lower right")
    else:
        _missing(c, "holomorphic scan")
    _title(c, "(c) Holomorphic scan: complex structure × monad map")
    _style(c)

    # (e) scan: hierarchy vs zero distance
    if scan is not None and scan["models"]:
        for fam, col, mk in (("bicubic", BLUE, "o"), ("quintic", ORANGE, "s")):
            M = [m for m in scan["models"] if m["family"] == fam]
            if M:
                e.scatter([m["zero_min_distance"] for m in M], [m["best_log10_m3_m1"] for m in M], s=34, color=col, marker=mk,
                          edgecolor="white", lw=0.6, label=fam)
        allm = scan["models"]
        x = np.log10([m["zero_min_distance"] for m in allm])
        y = np.array([m["best_log10_m3_m1"] for m in allm])
        r = float(np.corrcoef(x, y)[0, 1])
        e.set_xscale("log")
        e.set_xlabel("FS distance of the closest monad-map zero from X")
        e.set_ylabel("best log₁₀ m₃/m₁")
        e.text(0.03, 0.95, f"corr(log δ_min, best log m₃/m₁) = {r:+.2f}", transform=e.transAxes, fontsize=8.5, color=INK,
               va="top")
        e.legend(frameon=False, fontsize=8.5, loc="lower right")
    else:
        _missing(e, "holomorphic scan")
    _title(e, "(d) Hierarchies follow near-zeros of the monad map")
    _style(e)

    # (f) scan: dominant hierarchy vs residue concentration
    if scan is not None and scan["models"]:
        for fam, col, mk in (("bicubic", BLUE, "o"), ("quintic", ORANGE, "s")):
            M = [m for m in scan["models"] if m["family"] == fam]
            if M:
                f.scatter([m["residue_top_share"] for m in M], [m["dominant_log10"][1] for m in M], s=34, color=col, marker=mk,
                          edgecolor="white", lw=0.6, label=fam)
        xs_all = np.array([m["residue_top_share"] for m in scan["models"]])
        ys_all = np.array([m["dominant_log10"][1] for m in scan["models"]])
        f.text(0.03, 0.04, f"corr(top share, dominant log m₃/m₁) = {np.corrcoef(xs_all, ys_all)[0, 1]:+.2f}",
               transform=f.transAxes, fontsize=8.5, color=INK)
        f.set_xlabel("largest single-zero share of Σ|residue weights|")
        f.set_ylabel("dominant-Higgs log₁₀ m₃/m₁")
        f.legend(frameon=False, fontsize=8.5, loc="upper right")
    else:
        _missing(f, "holomorphic scan")
    _title(f, "(e) Residue concentration does not set the hierarchy")
    _style(f)

    # (h) robustness under HYM training
    if rob is not None:
        steps = np.array([s["adam_steps"] for s in rob["stages"]])
        xs = np.arange(len(steps), dtype=float)
        cols = [BLUE, AQUA, ORANGE]
        for i, tau in enumerate(rob["config"]["taus"]):
            for k, ls in ((0, "-"), (1, "--")):
                y = [s["per_tau"][i]["dominant_log10"][k] for s in rob["stages"]]
                se = [s["per_tau"][i]["dominant_log10_se"][k] for s in rob["stages"]]
                h.errorbar(xs, y, yerr=se, color=cols[i % 3], ls=ls, marker="o", ms=4, lw=1.6, capsize=2,
                           label=f"τ = {tau:g}: log m₂/m₁" if k == 0 else f"τ = {tau:g}: log m₃/m₁")
        h.set_xticks(xs)
        h.set_xticklabels(["H₀"] + [str(int(s)) for s in steps[1:]] if steps[0] == 0 else [str(int(s)) for s in steps])
        h.set_xlabel("amortized HYM Adam steps (cumulative)")
        h.set_ylabel("dominant-Higgs log₁₀ mass ratio  (±1 jackknife SE)")
        res = [f"{s['residual_first']:.2f}→{s['residual_last']:.2f}" for s in rob["shifts"]]
        h.text(0.02, 0.03, "HYM residual / H₀: " + ", ".join(res), transform=h.transAxes, fontsize=8, color=INK)
        h.legend(frameon=False, fontsize=7.6, ncol=3, loc="center")
    else:
        _missing(h, "HYM robustness run")
    _title(h, "(f) Hierarchies vs HYM quality (bicubic SU(3) monad)")
    _style(h)

    fig.suptitle("Exact monad Yukawas validated by importance-sampled Monte Carlo; holomorphic scan and HYM robustness",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, out)


# ----------------------------------------------------------------------------
# QA-26
# ----------------------------------------------------------------------------


def plot_conifold_calibration(sphere: dict | None, out: Path) -> None:
    from calabio.metrics import dwork_periods, hypergeometric_gv_invariants
    from calabio.metrics.periods import integral_periods

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=150)
    a, b, c = axes

    # (a) GV invariants of the one-parameter hypersurfaces
    for (name, col) in (("quintic", BLUE), ("sextic", AQUA), ("octic", ORANGE), ("decantic", INK2)):
        gv = hypergeometric_gv_invariants(name, max_degree=10)
        d = np.arange(1, len(gv["gv"]) + 1)
        a.semilogy(d, np.abs(np.array(gv["gv"], dtype=float)), "o-", color=col, ms=4, lw=1.6,
                   label=f"{name}: n₁ = {gv['gv'][0]}, n₂ = {gv['gv'][1]}")
    a.set_xlabel("degree d")
    a.set_ylabel("|n_d|  (genus-0 Gopakumar–Vafa invariants)")
    a.text(0.03, 0.97, "exact rational B-model computation;\nall 40 invariants integral", transform=a.transAxes,
           va="top", fontsize=8.5, color=INK)
    a.legend(frameon=False, fontsize=8.3, loc="lower right")
    _title(a, "(a) Enumerative check of the periods")
    _style(a)

    # (b) instanton expansion of the exact prepotential
    gv = hypergeometric_gv_invariants("quintic", max_degree=12)["gv"]
    psis = np.array([1.05, 1.1, 1.2, 1.35, 1.5, 2.0, 3.0, 5.0])
    for dmax, col in ((1, ORANGE), (3, AQUA), (6, BLUE), (12, INK)):
        err = []
        for psi in psis:
            P = dwork_periods([psi])
            ip = integral_periods(P["w"])
            X0, X1, F1 = ip["X0"][0], ip["X1"][0], ip["F1"][0]
            t = X1 / X0
            q = np.exp(2j * np.pi * t)
            li2 = lambda x: sum(x**k / k**2 for k in range(1, 300))  # noqa: E731
            inst = sum(n * dd * li2(q**dd) for dd, n in enumerate(gv[:dmax], start=1))
            pred = -2.5 * t**2 - 5.5 * t + 25.0 / 12.0 - inst / (2j * np.pi) ** 2
            err.append(abs(F1 / X0 - pred))
        b.semilogy(psis - 1, np.maximum(err, 1e-15), "o-", color=col, ms=4, lw=1.6, label=f"GV sum to degree {dmax}")
    b.axhspan(1e-16, 1e-14, color=GRID, zorder=0)
    b.text(0.055, 3e-16, "double-precision floor", fontsize=8, color=INK2, ha="left")
    b.set_ylim(1e-16, 1e-1)
    b.set_xscale("log")
    b.set_xlabel("ψ − 1   (conifold at 0, LCS at ∞)")
    b.set_ylabel("|F₁/X⁰ − (classical + Σ n_d d Li₂(q^d))|")
    b.legend(frameon=False, fontsize=8.5)
    _title(b, "(b) Exact periods = classical + instanton sum")
    _style(b)

    # (c) calibrated volume of the vanishing sphere
    if sphere is not None:
        R = sphere["rows"]
        x = np.array([r["psi_minus_one"] for r in R])
        c.loglog(x, [r["R_fs"] for r in R], "o-", color=ORANGE, lw=1.8, ms=5, label="Fubini–Study metric")
        cy = [(r["psi_minus_one"], r["R_cy"]) for r in R if "R_cy" in r]
        if cy:
            c.loglog(*zip(*cy), "s-", color=BLUE, lw=1.8, ms=5, label="learned Ricci-flat metric (throat features)")
        c.axhline(1.0, color=INK, lw=1, ls="--")
        c.text(x.min(), 1.07, "calibrated: Vol_g(S³) = |∫Ω| / |Ω|_g", fontsize=8.5, color=INK)
        pr = np.array([r["period_ratio"] for r in R])
        c.text(0.97, 0.04, f"|5ψ ∫_S³ Ω| / |F₀| = {pr.mean():.6f} ± {pr.std():.1e}\n(= (2π)³/5³ = {(2 * np.pi) ** 3 / 125:.6f})",
               transform=c.transAxes, fontsize=8.5, color=INK, ha="right")
        c.set_xlabel("ψ − 1")
        c.set_ylabel("R = Vol_g(S³) · ⟨|Ω|²_g⟩^{1/2} / |∫_S³ Ω|")
        c.legend(frameon=False, fontsize=8.5, loc="center right")
    else:
        _missing(c, "sphere-volume run")
    _title(c, "(c) Special-Lagrangian calibration of the vanishing S³")
    _style(c)

    fig.suptitle("Conifold side: enumerative and calibration checks of the exact periods and the learned metrics",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out)


# ----------------------------------------------------------------------------
# QA-27
# ----------------------------------------------------------------------------


def plot_three_family(tf: dict | None, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=150)
    a, b, c = axes
    if tf is None:
        for ax in axes:
            _missing(ax, "three-family run")
        _save(fig, out)
        return

    # (a) index spectra and three-family availability
    covers = tf["topology"]
    for i, row in enumerate(covers):
        idx = np.array(row["indices"])
        a.scatter(idx, np.full(len(idx), i), s=16, color=INK2, zorder=2)
        for t in row["three_family"]:
            col = AQUA if t["available"] else ORANGE
            a.scatter([t["needed"]], [i], s=120, facecolor="none", edgecolor=col, lw=2, zorder=3)
            a.annotate(f"|Γ|={t['group_order']}", (t["needed"], i), textcoords="offset points", xytext=(-8, 9), fontsize=8, color=col)
    a.set_yticks(range(len(covers)))
    a.set_yticklabels([r["cover"] for r in covers])
    a.set_ylim(-0.6, len(covers) - 0.4)
    a.set_xlim(0, 110)
    a.set_xlabel("|ind V| of (semi-)positive monads with c₂(V) ≤ c₂(TX)  (dots)")
    a.text(0.98, 0.03, "circles: 3|Γ| needed for three families\n(green: realized, orange: impossible)", transform=a.transAxes,
           ha="right", fontsize=8.3, color=INK)
    _title(a, "(a) Which free quotients admit three families?")
    _style(a)

    # (b) character decomposition
    m0 = tf["models"][0]
    chars = list(m0["h1_by_character"].keys())
    for k, m in enumerate(tf["models"]):
        b.bar(np.arange(len(chars)) + 0.25 * (k - (len(tf["models"]) - 1) / 2), list(m["h1_by_character"].values()), width=0.24,
              color=[AQUA if ch == "(0, 0)" else BLUE for ch in chars], alpha=1 - 0.25 * k, label=f"map seed {m['map_seed']}")
    b.set_xticks(range(len(chars)))
    b.set_xticklabels([ch.replace(" ", "") for ch in chars], fontsize=8)
    b.set_xlabel("character χ_(m,n) of Γ = Z₃ × Z₃")
    b.set_ylabel("dim H¹(X, V)_χ")
    b.set_ylim(0, 4.2)
    b.text(0.02, 0.97, f"V = ker(O(1,0)³ + O(0,1)³ → O(1,1) + O(2,2)), rank 4\nc₂·J = {m0['c2_dot_J']}, ind V = {m0['index']:.0f} on the cover\n"
           f"invariant part (green) = {m0['h1_invariant']} families of 16 on X/Γ;  h¹(V*) = 0",
           transform=b.transAxes, va="top", fontsize=8.2, color=INK)
    _title(b, "(b) H¹(V) splits as 3 × regular representation")
    _style(b)

    # (c) family metric + checks
    xs = np.arange(3)
    for k, m in enumerate(tf["models"]):
        ea = np.sort(m["family_metric_eigs_ambient"])[::-1]
        eh = np.sort(m["family_metric_eigs_harmonic"])[::-1]
        c.plot(xs, eh / eh[0], "o-", color=BLUE, alpha=1 - 0.25 * k, lw=1.8, label="harmonic reps" if k == 0 else None)
        c.plot(xs, ea / ea[0], "s--", color=ORANGE, alpha=1 - 0.25 * k, lw=1.4, label="ambient (δ̄-lift) reps" if k == 0 else None)
    c.set_xticks(xs)
    c.set_xticklabels(["family 1", "family 2", "family 3"])
    c.set_ylabel("eigenvalue of the family metric G / largest")
    c.set_ylim(0, 1.08)
    txt = "\n".join(f"seed {m['map_seed']}: min σ_min/σ_max of f on X = {m['surjectivity_local_min']:.3f}, "
                    f"Γ-invariance {m['invariance_rel_error']:.0e}" for m in tf["models"])
    c.text(0.02, 0.03, txt, transform=c.transAxes, fontsize=7.8, color=INK)
    c.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, 0.14))
    _title(c, "(c) Family metric on X/Γ (FS background, reference H)")
    _style(c)

    fig.suptitle(f"Three families on {tf['quotient']['name']} (χ = {tf['quotient']['chi_quotient']:.0f}) from an equivariant "
                 "SU(4) monad (SO(10) GUT)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    D = ROOT / "data/benchmarks"
    ap.add_argument("--validation", type=Path, default=D / "pheno/monad_residue_validation.json")
    ap.add_argument("--uniform", type=Path, default=D / "pheno/monad_residue_validation_uniform.json")
    ap.add_argument("--scan", type=Path, default=D / "pheno/monad_holomorphic_scan.json")
    ap.add_argument("--robustness", type=Path, default=D / "pheno/hierarchy_hym_robustness.json")
    ap.add_argument("--sphere", type=Path, default=D / "conifold/sphere_volume.json")
    ap.add_argument("--three-family", type=Path, default=D / "pheno/three_family_monad.json")
    ap.add_argument("--outdir", type=Path, default=ROOT / "figures/qa")
    args = ap.parse_args()
    plot_validation_and_scan(_load(args.validation), _load(args.uniform), _load(args.scan), _load(args.robustness),
                             args.outdir / "qa_25_residue_validation_and_scan.png")
    plot_conifold_calibration(_load(args.sphere), args.outdir / "qa_26_conifold_calibration.png")
    plot_three_family(_load(args.three_family), args.outdir / "qa_27_three_family_monad.png")


if __name__ == "__main__":
    main()
