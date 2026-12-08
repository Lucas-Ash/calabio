"""Diagnostic and publication-quality figure generation for Calabi-Yau physics results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_metric_convergence(
    metric_summary: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot Monge-Ampere Ricci-flatness convergence and metric diagnostics across tau."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for idx, entry in enumerate(metric_summary):
        tau = entry["tau"]
        hist = entry["history"]
        its = [h["it"] for h in hist]
        sigs = [h["sigma_test"] for h in hist]
        col = colors[idx % len(colors)]
        ax1.plot(its, sigs, marker="o", lw=2, color=col, label=f"CY $\\tau={tau}$")
        ax1.axhline(
            entry["sigma_FS"],
            ls="--",
            lw=1.1,
            alpha=0.65,
            color=col,
            label=f"FS $\\tau={tau}$ ($\\sigma_{{\\mathrm{{FS}}}}={entry['sigma_FS']:.2f}$)",
        )
    ax1.set_yscale("log")
    ax1.set_xlabel("L-BFGS iteration")
    ax1.set_ylabel(r"Monge-Ampere error $\sigma_{\mathrm{test}}$")
    ax1.set_title("Ricci-Flat Metric Optimization")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8, ncol=2)

    ordered = sorted(metric_summary, key=lambda d: d["tau"])
    taus = [d["tau"] for d in ordered]
    sig_cy = [d["sigma"] for d in ordered]
    sig_fs = [d["sigma_FS"] for d in ordered]
    vol_err_pct = [
        100.0 * abs(d["volume_mc"] - d["volume_exact"]) / d["volume_exact"]
        for d in ordered
    ]

    x = np.arange(len(taus))
    w = 0.28
    ax2.bar(x - w, sig_fs, width=w, color="#aec7e8", edgecolor="#1f77b4", label=r"$\sigma_{\mathrm{FS}}$")
    ax2.bar(x, sig_cy, width=w, color="#1f77b4", label=r"$\sigma_{\mathrm{CY}}$")
    ax2.bar(x + w, [e / 10.0 for e in vol_err_pct], width=w, color="#ff7f0e", label=r"$|\Delta V / V| \times 10$")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$\\tau={t}$" for t in taus])
    ax2.set_ylabel("Diagnostic magnitude")
    ax2.set_ylim(0, max(sig_fs) * 1.22)
    ax2.set_title("Held-Out Ricci-Flatness & Volume Accuracy")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5, loc="upper right", ncol=3)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_kk_spectrum(
    cy_by_tau: dict[float, dict[str, Any]],
    fs_tau1: dict[str, Any] | None,
    output_path: str | Path,
) -> Path:
    """Plot KK scalar Laplacian spectrum: CY vs FS and J-convergence at tau=1, plus tau dependence."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)

    # Panel 1: tau = 1.0 J-convergence and FS comparison
    tau_ref = 1.0 if 1.0 in cy_by_tau else sorted(cy_by_tau)[0]
    ref = cy_by_tau[tau_ref]
    n_show = 25
    idx_modes = np.arange(1, n_show + 1)
    for J_str, spec in sorted(ref["spectrum"].items(), key=lambda kv: int(kv[0])):
        eigs = np.array(spec["eigenvalues"][1 : n_show + 1])
        ax1.plot(
            idx_modes[: len(eigs)],
            eigs,
            marker="o",
            ms=3.5,
            lw=1.6,
            label=f"CY $J={J_str}$ (dim {spec['dim']})",
        )
    if fs_tau1 is not None:
        max_fs_J = str(max(int(k) for k in fs_tau1["spectrum"]))
        eigs_fs = np.array(fs_tau1["spectrum"][max_fs_J]["eigenvalues"][1 : n_show + 1])
        ax1.plot(
            idx_modes[: len(eigs_fs)],
            eigs_fs,
            marker="s",
            ms=3.5,
            lw=1.6,
            ls="--",
            color="black",
            label=f"FS $J={max_fs_J}$",
        )
    ax1.set_xlabel("Non-zero KK mode index $n$")
    ax1.set_ylabel(r"Eigenvalue $\lambda_n$ (units of $\mathrm{Vol}^{-1/3}$)")
    ax1.set_title(f"KK Scalar Spectrum at $\\tau={tau_ref}$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Panel 2: Moduli dependence across tau (using highest common J)
    taus = sorted(cy_by_tau)
    common_Js = set.intersection(
        *(set(int(k) for k in cy_by_tau[t]["spectrum"]) for t in taus)
    )
    J_use = str(max(common_Js))
    n_track = 12
    eigs_mat = np.array(
        [cy_by_tau[t]["spectrum"][J_use]["eigenvalues"][1 : n_track + 1] for t in taus]
    )
    for m in range(n_track):
        ax2.plot(taus, eigs_mat[:, m], marker="o", lw=1.4, ms=4, alpha=0.85)
    ax2.set_xlabel(r"Kahler modulus $\tau$ (slope-zero curve)")
    ax2.set_ylabel(r"Eigenvalue $\lambda_n$ (units of $\mathrm{Vol}^{-1/3}$)")
    ax2.set_title(f"Lowest {n_track} KK Modes Across Moduli Space ($J={J_use}$)")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_hym_convergence(
    hym_conv: dict[str, Any],
    physics_tau1: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot HYM curvature residuals and basis-truncation convergence of psi and Yukawas."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)

    # Panel 1: HYM L1 & RMS residuals before vs after
    hym_list = physics_tau1["hym"]
    labels = [f"$L_{i+1}$\n{tuple(h['d'])}" for i, h in enumerate(hym_list)]
    x = np.arange(len(hym_list))
    w = 0.2
    ax1.bar(x - 1.5 * w, [h["residual_L1_before"] for h in hym_list], width=w, color="#aec7e8", label="L1 before")
    ax1.bar(x - 0.5 * w, [h["residual_L1_after"] for h in hym_list], width=w, color="#1f77b4", label="L1 after")
    ax1.bar(x + 0.5 * w, [h["residual_rms_before"] for h in hym_list], width=w, color="#ffbb78", label="RMS before")
    ax1.bar(x + 1.5 * w, [h["residual_rms_after"] for h in hym_list], width=w, color="#ff7f0e", label="RMS after")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel(r"Curvature residual $|\Lambda F - c|$")
    ax1.set_ylim(0, max(h["residual_rms_before"] for h in hym_list) * 1.18)
    ax1.set_title(r"HYM Poisson Residuals ($\tau=1.0$)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8, loc="upper left", ncol=2)

    # Panel 2: Yukawa singular value stability vs HYM basis truncation J
    j_keys = [
        k for k in hym_conv if k.startswith("Y_sv_harmonicJs")
    ]
    def _sort_key(k: str) -> int:
        tail = k.split("psiJ")[-1]
        return -1 if tail == "None" else int(tail)

    j_keys.sort(key=_sort_key)
    xlabels = ["None ($H_0$)" if k.endswith("None") else f"$J={k.split('psiJ')[-1]}$" for k in j_keys]
    sv_arr = np.array([hym_conv[k] for k in j_keys])  # (n_J, 4)
    xs = np.arange(len(j_keys))
    for i in range(sv_arr.shape[1]):
        ax2.plot(xs, sv_arr[:, i], marker="o", lw=1.8, label=f"$\\sigma_{i+1}(Y)$")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(xlabels)
    ax2.set_xlabel("HYM potential basis truncation")
    ax2.set_ylabel("Physical Yukawa singular values")
    ax2.set_title("Stability of Physical Yukawas vs HYM Truncation")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_yukawa_summary(
    cy_by_tau: dict[float, dict[str, Any]],
    fs_tau1: dict[str, Any] | None,
    output_path: str | Path,
) -> Path:
    """Plot physical Yukawa singular value progression across methods and moduli tau."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=150)

    # Panel 1: Approximation stages at tau = 1.0 (CY vs FS)
    tau_ref = 1.0 if 1.0 in cy_by_tau else sorted(cy_by_tau)[0]
    ref_yuk = cy_by_tau[tau_ref]["yukawas"]
    stages = list(ref_yuk.keys())
    short_labels = [
        s.replace("naive (H0, ambient reps)", "Naive\n($H_0$, amb)")
        .replace("HYM, ambient reps", "HYM\n(ambient)")
        .replace("HYM, harmonic reps ", "HYM+Harm\n")
        for s in stages
    ]
    xs = np.arange(len(stages))
    cy_means = [np.mean(ref_yuk[s]["Y_singular_values"]) for s in stages]
    cy_mins = [np.min(ref_yuk[s]["Y_singular_values"]) for s in stages]
    cy_maxs = [np.max(ref_yuk[s]["Y_singular_values"]) for s in stages]
    ax1.fill_between(xs, cy_mins, cy_maxs, color="#1f77b4", alpha=0.18, label="CY min-max band")
    ax1.plot(xs, cy_means, marker="o", lw=2, color="#1f77b4", label="CY mean $\\sigma(Y)$")

    if fs_tau1 is not None:
        fs_yuk = fs_tau1["yukawas"]
        common_s = [s for s in stages if s in fs_yuk]
        xs_fs = [stages.index(s) for s in common_s]
        fs_means = [np.mean(fs_yuk[s]["Y_singular_values"]) for s in common_s]
        fs_mins = [np.min(fs_yuk[s]["Y_singular_values"]) for s in common_s]
        fs_maxs = [np.max(fs_yuk[s]["Y_singular_values"]) for s in common_s]
        ax1.fill_between(xs_fs, fs_mins, fs_maxs, color="#d62728", alpha=0.15, label="FS min-max band")
        ax1.plot(xs_fs, fs_means, marker="s", ls="--", lw=2, color="#d62728", label="FS mean $\\sigma(Y)$")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(short_labels, fontsize=8)
    ax1.set_ylabel("Physical Yukawa singular values")
    ax1.set_title(f"Yukawa Couplings vs Approximation Level ($\\tau={tau_ref}$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 2: Moduli dependence of all 4 singular values (harmonic Js=1)
    taus = sorted(cy_by_tau)
    stage_key = "HYM, harmonic reps (Js=1)"
    svs = np.array([cy_by_tau[t]["yukawas"][stage_key]["Y_singular_values"] for t in taus])
    errs = np.array([cy_by_tau[t]["yukawas"][stage_key]["Y_sv_err"] for t in taus])
    for i in range(svs.shape[1]):
        ax2.errorbar(
            taus,
            svs[:, i],
            yerr=errs[:, i],
            marker="o",
            capsize=3,
            lw=1.8,
            label=f"$\\sigma_{i+1}(Y)$",
        )
    ax2.set_xlabel(r"Kahler modulus $\tau$ (slope-zero curve)")
    ax2.set_ylabel("Physical Yukawa singular values")
    ax2.set_ylim(float(np.min(svs - errs)) - 0.012, float(np.max(svs + errs)) + 0.015)
    ax2.set_title("Physical Yukawas Across Kahler Moduli Space (Harmonic $J_s=1$)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="upper right", ncol=2)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_figures(
    results_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Generate the full diagnostic figure suite from a directory of JSON result files."""
    res_dir = Path(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    metric_path = res_dir / "metric_summary.json"
    if metric_path.exists():
        metric_summary = _load_json(metric_path)
        generated["metric_convergence"] = plot_metric_convergence(
            metric_summary, out_dir / "metric_convergence.png"
        )

    cy_by_tau: dict[float, dict[str, Any]] = {}
    for p in sorted(res_dir.glob("physics_cy_tau*.json")):
        d = _load_json(p)
        cy_by_tau[float(d["tau"])] = d

    fs_path = res_dir / "physics_fs_tau1.0.json"
    fs_tau1 = _load_json(fs_path) if fs_path.exists() else None

    if cy_by_tau:
        generated["kk_spectrum"] = plot_kk_spectrum(
            cy_by_tau, fs_tau1, out_dir / "kk_spectrum.png"
        )
        generated["yukawa_couplings"] = plot_yukawa_summary(
            cy_by_tau, fs_tau1, out_dir / "yukawa_couplings.png"
        )

    hym_path = res_dir / "hym_convergence.json"
    if hym_path.exists() and 1.0 in cy_by_tau:
        hym_conv = _load_json(hym_path)
        generated["hym_convergence"] = plot_hym_convergence(
            hym_conv, cy_by_tau[1.0], out_dir / "hym_convergence.png"
        )

    return generated


def main() -> None:
    """CLI entry point for generating all diagnostic figures."""
    ap = argparse.ArgumentParser(description="Generate diagnostic plots from Calabi-Yau JSON results.")
    ap.add_argument("--results-dir", type=str, default="data/reference_results")
    ap.add_argument("--output-dir", type=str, default="figures")
    args = ap.parse_args()
    paths = generate_all_figures(args.results_dir, args.output_dir)
    for name, path in paths.items():
        print(f"Generated {name}: {path}")
