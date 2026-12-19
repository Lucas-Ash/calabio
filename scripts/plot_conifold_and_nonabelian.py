#!/usr/bin/env python
"""Figures for the near-conifold Ricci-flat study and the amortized non-abelian HYM benchmark.

Reads ``data/benchmarks/conifold/conifold_scan.json`` and
``data/benchmarks/phase7/amortized_nonabelian_hym.json`` and writes
``figures/qa/qa_21_conifold_ricci_flat.png`` (also copied to ``manifolds/11_conifold_ricci_flat_curvature.png``)
and ``figures/qa/qa_22_amortized_nonabelian_hym.png``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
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


def plot_conifold(path: Path, out: Path) -> None:
    d = json.loads(path.read_text())
    R = d["records"]
    x = np.array([r["one_minus_psi"] for r in R])
    fs = np.array([r["rm_tip_fs"] for r in R])
    cy = np.array([r["rm_tip_cy"] for r in R])
    fits = d.get("fits", {})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.4), dpi=160)
    (a, b), (c, e) = axes

    # (a) tip curvature scaling
    xx = np.geomspace(x.min(), x.max(), 50)
    for y, col, name, key, pred in (
        (fs, ORANGE, "Fubini–Study", "rm_tip_fs_exponent", "−1"),
        (cy, BLUE, "Ricci-flat (learned)", "rm_tip_cy_exponent", "−2/3"),
    ):
        p, pe = fits.get(key, (np.polyfit(np.log(x), np.log(y), 1)[0], float("nan")))
        cc = np.exp(np.mean(np.log(y) - p * np.log(x)))
        a.loglog(xx, cc * xx**p, color=col, lw=2, alpha=0.55)
        a.loglog(x, y, "o", color=col, ms=8, mec="white", mew=1.5, label=f"{name}: slope {p:.3f} ± {pe:.3f}  (predicted {pred})")
    a.set_xlabel("1 − ψ")
    a.set_ylabel("|Rm| at the tip of the vanishing S³")
    a.set_title("(a) Tip curvature as the conifold is approached", loc="left", fontsize=11, color=INK)
    a.legend(frameon=False, fontsize=9, loc="lower left")
    _style(a)

    # (b) radial profiles through a throat, closest and farthest psi
    for r, ls in ((R[-1], "-"), (R[0], "--")):
        s = np.array(r["profile_s"])
        o = np.argsort(s)
        a_cy = np.array(r["profile_rm_cy"])[o]
        a_fs = np.array(r["profile_rm_fs"])[o]
        b.loglog(s[o], a_fs, ls, color=ORANGE, lw=2)
        b.loglog(s[o], a_cy, ls, color=BLUE, lw=2)
        b.text(s[o][0] * 0.92, a_fs[0], f"FS, ψ={r['psi']}", color=INK, fontsize=8.5, ha="right", va="center")
        b.text(s[o][0] * 0.92, a_cy[0], f"Ricci-flat, ψ={r['psi']}", color=INK, fontsize=8.5, ha="right", va="center")
    b.set_xlim(R[-1]["s_tip"] * 0.08, None)
    b.set_xlabel("normal coordinate s  (≈ squared distance to the node)")
    b.set_ylabel("|Rm|")
    b.set_title("(b) Curvature profile through one throat", loc="left", fontsize=11, color=INK)
    _style(b)

    # (c) Monge–Ampère accuracy: bulk and throat
    c.semilogx(x, [r["sigma"] for r in R], "o-", color=BLUE, lw=2, ms=8, mec="white", mew=1.5, label="σ  (bulk, held out)")
    c.semilogx(x, [r["sigma_throat"] for r in R], "s-", color=AQUA, lw=2, ms=8, mec="white", mew=1.5, label=f"σ_throat  (held-out throat points; FS ≈ {np.mean([r['sigma_throat_FS'] for r in R]):.2f})")
    c.semilogx(x, [r["sigma_FS"] for r in R], "o:", color=ORANGE, lw=2, ms=6, label="σ  Fubini–Study")
    c.set_yscale("log")
    c.set_xlabel("1 − ψ")
    c.set_ylabel("Monge–Ampère error  <|η/<η> − 1|>")
    c.set_title("(c) Ricci-flatness of the learned metrics", loc="left", fontsize=11, color=INK)
    c.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _style(c)

    # (e) |Ric| / |Rm| at the tip
    e.semilogx(x, [r["ric_over_rm_tip"] for r in R], "o-", color=BLUE, lw=2, ms=8, mec="white", mew=1.5, label="learned metric")
    e.semilogx(x, [r["ric_over_rm_tip_fs"] for r in R], "o:", color=ORANGE, lw=2, ms=6, label="Fubini–Study")
    e.set_yscale("log")
    e.set_xlabel("1 − ψ")
    e.set_ylabel("|Ric| / |Rm| at the tip")
    e.set_title("(d) Residual Ricci curvature where |Rm| is largest", loc="left", fontsize=11, color=INK)
    e.legend(frameon=False, fontsize=9)
    _style(e)

    fig.suptitle("Dwork quintic near the conifold point ψ → 1 (fixed Kähler class)", fontsize=13, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def plot_nonabelian(path: Path, out: Path) -> None:
    d = json.loads(path.read_text())
    tr, te = np.array(d["taus_train"]), np.array(d["taus_test"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160, gridspec_kw=dict(width_ratios=[1.35, 1]))
    a.axhline(1.0, color=INK2, lw=1.2, ls="--")
    a.text(tr[0], 1.005, "reference H₀", color=INK2, fontsize=8.5, va="bottom")
    a.semilogx(te, d["rel_frozen_tau1"], "v-", color=ORANGE, lw=2, ms=8, mec="white", mew=1.5, label="single model trained at τ = 1 only")
    if d.get("rel_dedicated"):
        a.semilogx(te, d["rel_dedicated"], "s-", color=AQUA, lw=2, ms=8, mec="white", mew=1.5, label="dedicated model per τ (same budget)")
    a.semilogx(te, d["rel_zero_shot"], "o-", color=BLUE, lw=2, ms=8, mec="white", mew=1.5, label="amortized, zero-shot at unseen τ")
    a.semilogx(tr, d["rel_anchor"], "o", color=BLUE, ms=8, mfc="white", mew=1.8, label="amortized at training anchors")
    a.set_xlabel("Kähler modulus τ   (t = (1, τ))")
    a.set_ylabel("held-out HYM residual  <‖ΛF − μ‖> / <‖ΛF₀ − μ₀‖>")
    a.set_title("(a) Bicubic SU(3) monad: one network for every Kähler class", loc="left", fontsize=11, color=INK)
    a.legend(frameon=False, fontsize=9, loc="lower center")
    _style(a)

    H = [h for h in d["history"] if h["stage"] in ("init", "adam", "lbfgs")]
    b.plot([h["step"] for h in H], [h["rel_mean"] for h in H], "o-", color=BLUE, lw=2, ms=7, mec="white", mew=1.5, label="mean over unseen τ")
    b.plot([h["step"] for h in H], [h["rel_max"] for h in H], "o--", color=BLUE, lw=1.5, ms=6, alpha=0.6, label="worst unseen τ")
    b.set_xlabel("AdamW step (2 moduli tasks per step)")
    b.set_ylabel("held-out HYM residual (relative to H₀)")
    b.set_title("(b) Zero-shot residual during training", loc="left", fontsize=11, color=INK)
    b.text(
        0.98, 0.95,
        f"exact at every τ:\n|det H/det H₀ − 1| ≤ {d['det_ratio_max_err']:.1e}\npatch + pivot covariance ≤ {d['covariance_max_err']:.1e}\n"
        f"H(λt) = H(t) to {d['scale_covariance_dev']:.1e}",
        transform=b.transAxes, ha="right", va="top", fontsize=8.5, color=INK2,
    )
    b.legend(frameon=False, fontsize=9, loc="center right")
    _style(b)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    con = ROOT / "data/benchmarks/conifold/conifold_scan.json"
    if con.exists():
        out = ROOT / "figures/qa/qa_21_conifold_ricci_flat.png"
        plot_conifold(con, out)
        shutil.copy(out, ROOT / "manifolds/11_conifold_ricci_flat_curvature.png")
        print(f"wrote {out}")
    na = ROOT / "data/benchmarks/phase7/amortized_nonabelian_hym.json"
    if na.exists():
        out = ROOT / "figures/qa/qa_22_amortized_nonabelian_hym.png"
        plot_nonabelian(na, out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
