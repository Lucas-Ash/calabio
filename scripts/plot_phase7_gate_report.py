"""Figures for docs/reports/phase7_accuracy_gate_report.md.

Reads the amortized benchmark JSONs and data/benchmarks/phase7/gate_experiments.json
and writes figures/benchmarks/phase7_gate_*.png.

    python scripts/plot_phase7_gate_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "benchmarks" / "phase7"
OUT = ROOT / "figures" / "benchmarks"

# Reference categorical palette (fixed order), text inks and recessive grid.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID, GATE = "#191919", "#666666", "#e4e4e4", "#9a9a9a"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 7, "figure.dpi": 150,
})


def _load(name):
    return json.loads((DATA / name).read_text())


def _gate_lines(ax, gate, xpos):
    for val, txt in ((gate["zero_shot"], "zero-shot gate 2e-2"), (gate["adapted"], "adapted gate 5e-3")):
        ax.axhline(val, color=GATE, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(xpos, val * 1.06, txt, color=INK2, fontsize=8.5, ha="left", va="bottom")


def figure_accuracy_vs_tau(exp, kfac=None):
    fs, k2, k3, t256 = (_load(f) for f in ("amortized_benchmark.json", "amortized_benchmark_hybrid.json",
                                             "amortized_benchmark_hybrid_k3.json",
                                             "amortized_benchmark_hybrid_k3_taylor256.json"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})

    series = [
        (fs, "FS base + network", C1),
        (k2, "k=2 base + network", C2),
        (k3, "k=3 base + network", C3),
        (t256, "k=3 base + 256-wide net (Taylor)", C4),
    ]
    for d, lab, c in series:
        ax.plot(d["tau_unseen"], d["sigma_zero_shot"], "-o", color=c, label=f"{lab} (zero-shot, unseen τ)", zorder=3,
                mec="white", mew=1.5)
        ax.plot(d["tau_anchor"], d["sigma_anchor"], "s", color=c, mfc="white", mew=1.6, ms=6, zorder=3)
    ax.plot(k3["tau_unseen"], k3["sigma_base_unseen"], "--", color=C3, lw=1.5, alpha=0.8,
            label="k=3 algebraic base alone")
    if kfac:
        ax.plot(kfac["tau_unseen"], kfac["sigma_zero_shot"], "-D", color=C4, label=kfac["label"], zorder=4,
                mec="white", mew=1.5)
    ax.plot([], [], "s", color=INK2, mfc="white", mew=1.6, ms=6, label="training anchors (open squares)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(4e-3, 0.3)
    ax.set_xticks([0.4, 0.6, 1.0, 1.5, 2.5], labels=["0.4", "0.6", "1", "1.5", "2.5"])
    ax.minorticks_off()
    ax.set_xlabel("Kähler modulus τ (slope-zero curve)")
    ax.set_ylabel("held-out Monge–Ampère σ")
    ax.set_title("a. Accuracy across the moduli curve", loc="left", color=INK, fontsize=11)
    _gate_lines(ax, exp["gate"], 0.41)
    ax.legend(loc="upper center", fontsize=8.3, ncol=2, bbox_to_anchor=(0.5, 1.0))

    # b. training curve: held-out sigma (mean over test tau) vs wall-clock
    for d, lab, c in series:
        h = []
        for r in d["history"]:  # Adam stage only; a second "init" marks a separately-run L-BFGS stage
            if r["stage"] == "lbfgs" or (r["stage"] == "init" and h):
                break
            h.append(r)
        t = [r["time"] / 60 for r in h]
        s = [r["sigma_mean"] for r in h]
        bx.plot(t[1:], s[1:], "-o", color=c, label=lab, mec="white", mew=1.5)
        bx.annotate(f"{s[-1]:.3f}", (t[-1], s[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    bx.set_yscale("log")
    bx.set_ylim(1.5e-2, 0.08)
    bx.set_yticks([0.02, 0.03, 0.04, 0.06], labels=["0.02", "0.03", "0.04", "0.06"])
    bx.minorticks_off()
    bx.axhline(exp["gate"]["zero_shot"], color=GATE, lw=1.2, ls=(0, (4, 3)))
    bx.text(1, exp["gate"]["zero_shot"] * 1.03, "zero-shot gate 2e-2", color=INK2, fontsize=8.5, va="bottom")
    bx.set_xlabel("AdamW training time (min, RTX 5070 Laptop)")
    bx.set_ylabel("mean held-out σ over test τ")
    bx.set_title("b. Training plateaus well above the gate", loc="left", color=INK, fontsize=11)
    bx.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    path = OUT / "phase7_gate_01_accuracy_vs_tau.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def figure_levers(exp):
    lv = exp["single_tau_levers"]["entries"]
    gn = exp["gauss_newton"]
    runs = exp.get("kfac", {}).get("runs", [])
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(18.5, 5.2), gridspec_kw={"width_ratios": [1.35, 0.8, 1]})

    colors = {"base": GATE, "network": C1, "features": C3, "taylor": C2, "kfac": C4}
    rows = [e for e in lv if e["sigma"] < 0.2][::-1]  # FS (0.48) quoted in the text instead
    y = list(range(len(rows)))
    ax.barh(y, [e["sigma"] for e in rows], color=[colors[e["group"]] for e in rows], height=0.62,
            edgecolor="white", linewidth=2)
    ax.set_yticks(y, labels=[e["label"] for e in rows], fontsize=8.6)
    for i, e in enumerate(rows):
        ax.text(e["sigma"] + 0.0012, i, f"{e['sigma']:.4f}", va="center", fontsize=8.3, color=INK,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=4)
    ax.axvline(exp["gate"]["zero_shot"], color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=3)
    ax.text(exp["gate"]["zero_shot"] + 0.0008, len(rows) - 0.5, "gate 2e-2", color=INK2, fontsize=8.5)
    ax.set_xlim(0, 0.095)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("held-out σ at τ = 1 (single-τ fits)")
    ax.set_title("a. Only width + faster training crosses 2e-2", loc="left", color=INK, fontsize=11)
    groups = [g for g in ("base", "network", "features", "taylor", "kfac") if any(e["group"] == g for e in rows)]
    names = {"base": "algebraic base only", "network": "network, library AdamW (base / data variants)",
             "features": "network, richer input features", "taylor": "network, Taylor-mode AdamW (10 min)",
             "kfac": "network, K-FAC (10 min)"}
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=colors[g]) for g in groups], [names[g] for g in groups],
              loc="lower right", fontsize=8.2)

    # b. dense Gauss-Newton on the amortized network
    fx, st = gn["fixed_subset"], gn["stochastic_subsets"]
    bx.plot(fx["iters"], fx["max_unseen_sigma"], "-o", color=C4, label="dense LM (fixed subset)", mec="white", mew=1.5)
    bx.plot(st["iters"], st["max_unseen_sigma"], "--o", color=INK2, label="dense LM (resampled subsets)",
            mec="white", mew=1.5)
    bx.annotate("start: 40 AdamW epochs\n(64×3 FiLM, 23k params)", (0, fx["max_unseen_sigma"][0]),
                xytext=(12, -34), textcoords="offset points", fontsize=8.2, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    bx.set_xlabel("Levenberg–Marquardt iterations")
    bx.set_ylabel("max held-out σ over unseen τ (amortized)")
    bx.set_title("b. Dense Gauss–Newton: −2%", loc="left", color=INK, fontsize=11)
    bx.set_ylim(0.06, 0.08)
    bx.legend(loc="lower left", fontsize=8.3)

    # c. K-FAC vs AdamW at equal wall-clock (single tau, Taylor-mode forward)
    marks = {128: "o", 256: "s", 512: "^"}
    for r in runs:
        c = C4 if r["optimizer"] == "kfac" else C2
        ls = "--" if r["optimizer"] == "kfac" else "-"
        cx.plot([v / 60 for v in r["time_s"]], r["sigma"], ls, marker=marks[r["hidden"]], markevery=4, color=c,
                mec="white", mew=1.2, ms=6, label=f"{'K-FAC' if r['optimizer'] == 'kfac' else 'AdamW'} {r['hidden']}×4")
        cx.annotate(f"{r['sigma'][-1]:.4f}", (r["time_s"][-1] / 60, r["sigma"][-1]), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=8.2, color=INK)
    cx.axhline(exp["gate"]["zero_shot"], color=GATE, lw=1.2, ls=(0, (4, 3)))
    cx.text(0.15, exp["gate"]["zero_shot"] * 0.995, "zero-shot gate 2e-2", color=INK2, fontsize=8.5, va="top")
    cx.set_ylim(0.014, 0.032)
    cx.set_xlim(0, 11.5)
    cx.set_xlabel("wall-clock (min, RTX 5070 Laptop)")
    cx.set_ylabel("held-out σ at τ = 1")
    cx.set_title("c. K-FAC vs AdamW at equal wall-clock", loc="left", color=INK, fontsize=11)
    cx.legend(loc="upper right", fontsize=8.3, ncol=2)
    fig.tight_layout()
    path = OUT / "phase7_gate_02_levers_and_optimizers.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main():
    exp = _load("gate_experiments.json")
    OUT.mkdir(parents=True, exist_ok=True)
    print(figure_accuracy_vs_tau(exp, exp.get("kfac", {}).get("amortized")))
    print(figure_levers(exp))


if __name__ == "__main__":
    main()
