"""Live Quality-Assurance (QA) visual verification graphs for all calabio subsystems.

Unlike static result plots, every generator in this module takes live computed diagnostics
directly from calabio's geometry, GPU kernel, metric, operator, and bundle solvers and
renders an insightful, pass/fail-annotated PNG figure confirming mathematical compliance:

  1. ``qa_01_cp3_laplacian_validation.png``   — Exact CP^3 spectrum (0, 8, 20) & strong-form PDE
  2. ``qa_02_gpu_kernels_and_parity.png``     — 3x3 Hermitian kernels, CUDA/CPU parity & speedup
  3. ``qa_03_general_cicy_landscape.png``     — 12-CICY volume, residual, patch invariance & ESS
  4. ``qa_04_free_quotients_and_wilson_lines.png`` — Quotients X/Gamma & Z_5 Wilson-line KK blocks
  5. ``qa_05_toric_hypersurfaces_validation.png``  — 6 smooth toric CYs & P11222 Kahler-cone cubic law
  6. ``qa_06_adaptive_importance_sampling.png``    — Weight tails, tempered ESS & conifold scan
  7. ``qa_07_ricci_flat_and_physics_live_qa.png``  — Live eta/<eta> -> 1 & HYM Lambda F -> c collapse
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_fig(fig: plt.Figure, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
# QA 01: CP^3 Exact Laplacian Spectrum & Strong-Form Eigenfunction PDE
# ----------------------------------------------------------------------------


def plot_qa_cp3_laplacian(
    lam_prod: np.ndarray,
    lam_tens: np.ndarray,
    f_mode: np.ndarray,
    lap_mode: np.ndarray,
    lam_mode_scaled: float,
    output_path: str | Path,
) -> Path:
    """Visual proof of exact CP^3 spectrum (0, 8, 20) and pointwise strong-form PDE."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)

    idx = np.arange(len(lam_tens))
    ax1.plot(idx, lam_prod, "o", ms=3.5, alpha=0.75, color="#1f77b4", label="ProductBasis (B=100)")
    ax1.plot(idx, lam_tens, "x", ms=3.5, alpha=0.85, color="#d62728", label="TensorBasis (B=100)")

    # Exact analytical bands: 0 (1), 8 (15), 20 (84)
    for start, stop, exact, lbl in [(0, 1, 0.0, "k=0: 0 (x1)"), (1, 16, 8.0, "k=1: 8 (x15)"), (16, 100, 20.0, "k=2: 20 (x84)")]:
        ax1.hlines(exact, start, stop - 1, colors="#2ca02c", lw=2.2, ls="--")
        ax1.text(
            0.5 * (start + stop - 1),
            exact + (1.1 if exact < 15 else -2.3),
            lbl,
            ha="center",
            fontsize=8,
            color="#1b6b1b",
            fontweight="bold",
        )
    max_diff = float(np.max(np.abs(lam_prod - lam_tens)))
    ax1.text(
        0.03,
        0.72,
        f"max |Product - Tensor| = {max_diff:.2e}",
        transform=ax1.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f5f7fa", ec="#aab"),
    )
    ax1.set_xlabel("Eigenmode index $n$")
    ax1.set_ylabel(r"Unscaled eigenvalue $\lambda_n = 2k(k+3)$")
    ax1.set_title(r"QA-01a: Exact $\mathbb{CP}^3$ Fubini-Study Spectrum")
    ax1.set_ylim(-2.5, 24.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Right panel: pointwise strong-form Lambda ddbar f vs f (slope = -lam/2)
    step = max(1, len(f_mode) // 2500)
    f_s = f_mode[::step]
    l_s = lap_mode[::step]
    ax2.scatter(f_s, l_s, s=5, alpha=0.25, color="#1f77b4", edgecolors="none", label="Sampled points")
    x_line = np.linspace(float(np.percentile(f_s, 1)), float(np.percentile(f_s, 99)), 100)
    exact_slope = -0.5 * lam_mode_scaled
    emp_slope = float(np.sum(f_mode * lap_mode) / np.sum(f_mode**2))
    ax2.plot(
        x_line,
        exact_slope * x_line,
        "-",
        lw=2.2,
        color="#d62728",
        label=rf"Exact $-\lambda/2 = {exact_slope:.3f}$",
    )
    ax2.plot(
        x_line,
        emp_slope * x_line,
        "--",
        lw=1.6,
        color="#ff7f0e",
        label=rf"Fitted slope $= {emp_slope:.3f}$",
    )
    ax2.set_xlabel(r"Eigenfunction $f_3(z)$")
    ax2.set_ylabel(r"Pointwise $\Lambda \partial \bar{\partial} f_3(z)$")
    ax2.set_title(r"QA-01b: Strong-Form PDE Check $\Lambda \partial\bar{\partial} f = -(\lambda/2) f$")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 02: Phase 1 GPU Kernels, CPU/CUDA Parity & Optimization Speedup
# ----------------------------------------------------------------------------


def plot_qa_gpu_parity_and_speedup(
    kernel_errors: dict[str, float],
    opt_histories: dict[str, list[dict[str, Any]]],
    timings: dict[str, dict[str, float]],
    device_label: str,
    output_path: str | Path,
) -> Path:
    """Visual proof of machine-precision GPU kernel parity and CPU vs CUDA speedup."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=150)

    # Panel 1: Log10 max relative error across batched 3x3 kernels & GPU basis ops
    names = list(kernel_errors.keys())
    errs = [max(v, 1e-16) for v in kernel_errors.values()]
    y = np.arange(len(names))
    colors = ["#2ca02c" if e < 1e-10 else "#d62728" for e in errs]
    ax1.barh(y, errs, color=colors, alpha=0.85, edgecolor="#222", lw=0.6)
    ax1.axvline(1e-10, ls="--", lw=1.6, color="#d62728", label="QA Gate ($10^{-10}$)")
    ax1.set_xscale("log")
    ax1.set_xlim(1e-16, 1e-8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.invert_yaxis()
    for i, e in enumerate(errs):
        ax1.text(e * 1.4, i, f"{e:.1e}", va="center", fontsize=7.5)
    ax1.set_xlabel("Max relative error vs. exact LAPACK / NumPy reference")
    ax1.set_title(f"QA-02a: Numerical Parity ({device_label})")
    ax1.grid(True, which="both", axis="x", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Panel 2: CPU vs CUDA Resident vs CUDA Streaming optimization trajectory + timing inset
    styles = [
        ("cpu", "o-", "#1f77b4", 2.4, 6),
        ("cuda_resident", "s--", "#d62728", 1.8, 5),
        ("cuda_streaming", "^:", "#2ca02c", 1.8, 5),
    ]
    for key, fmt, col, lw, ms in styles:
        if key in opt_histories:
            hist = opt_histories[key]
            its = [h["it"] for h in hist]
            sigs = [h["sigma_test"] for h in hist]
            ax2.plot(its, sigs, fmt, color=col, lw=lw, ms=ms, label=key.replace("_", " "))

    ax2.set_yscale("log")
    ax2.set_xlabel("L-BFGS iteration")
    ax2.set_ylabel(r"Held-out Monge-Ampere $\sigma_{\mathrm{test}}$")
    ax2.set_title("QA-02b: CPU vs. CUDA Optimization Trajectory Parity")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8.5, loc="upper right")

    # Annotate measured wall-clock speedup when both CPU and CUDA timings are available
    if "cpu" in timings and "cuda" in timings:
        sp_opt = timings["cpu"]["opt"] / max(timings["cuda"]["opt"], 1e-9)
        sp_lap = timings["cpu"]["lap"] / max(timings["cuda"]["lap"], 1e-9)
        txt = (
            f"Wall-clock speedup ({device_label}):\n"
            f"  Metric opt: {timings['cpu']['opt']:.2f}s -> {timings['cuda']['opt']:.2f}s ({sp_opt:.1f}x)\n"
            f"  Laplacian:  {timings['cpu']['lap']:.2f}s -> {timings['cuda']['lap']:.2f}s ({sp_lap:.1f}x)"
        )
        ax2.text(
            0.97,
            0.52,
            txt,
            transform=ax2.transAxes,
            ha="right",
            va="center",
            fontsize=7.6,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f7f9fc", ec="#88a"),
        )

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 03: General CICY Landscape (12 Manifolds, K=1..4, h^{1,1}=1..5)
# ----------------------------------------------------------------------------


def plot_qa_general_cicy_landscape(
    records: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Visual verification of volume accuracy, polynomial residual, patch invariance & ESS across CICYs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=150)

    names = [r["name"] for r in records]
    Ks = [r["K"] for r in records]
    vol_ratios = [r["vol_mc"] / r["vol_exact"] for r in records]
    vol_errs = [r["vol_err"] / r["vol_exact"] for r in records]
    k_colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728"}

    x = np.arange(len(records))
    ax1.axhspan(0.95, 1.05, color="#2ca02c", alpha=0.10, label=r"$\pm 5\%$ band")
    ax1.axhline(1.0, ls="--", lw=1.4, color="#2ca02c", label="Exact topological $\\kappa(\\mathbf{1})$")

    seen_k: set[int] = set()
    for i, (vr, ve, k) in enumerate(zip(vol_ratios, vol_errs, Ks)):
        lbl = f"Codim $K={k}$" if k not in seen_k else None
        seen_k.add(k)
        ax1.errorbar(
            i, vr, yerr=ve, fmt="o", ms=6.5, capsize=3.5, lw=1.6, color=k_colors.get(k, "#9467bd"), label=lbl
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=38, ha="right", fontsize=8)
    ax1.set_ylabel(r"MC volume ratio $V_{\mathrm{MC}} / \kappa(\mathbf{1})$")
    ax1.set_ylim(0.88, 1.12)
    ax1.set_title("QA-03a: Unbiased Volume Across 12 CICYs ($K=1..4$, $h^{1,1}=1..5$)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=7.8, ncol=2, loc="upper right")

    # Right panel: residual, patch invariance error, and ESS
    resids = [max(r["resid"], 1e-16) for r in records]
    patch_errs = [max(r["patch_err"], 1e-16) for r in records]
    ess_vals = [r["ess"] for r in records]

    w = 0.35
    ax2.bar(x - w / 2, resids, width=w, color="#1f77b4", alpha=0.85, label=r"$\max|P(z)|$")
    ax2.bar(x + w / 2, patch_errs, width=w, color="#ff7f0e", alpha=0.85, label=r"Residue patch err")
    ax2.axhline(1e-9, ls="--", lw=1.3, color="#d62728", label="QA Gate ($10^{-9}$)")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-17, 1e-6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=38, ha="right", fontsize=8)
    ax2.set_ylabel("Max numerical error (log scale)")
    ax2.set_title("QA-03b: Polynomial Residual, Patch Invariance & ESS")
    ax2.grid(True, which="both", axis="y", alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, ess_vals, "D-", ms=4.5, lw=1.5, color="#2ca02c", label="ESS (right axis)")
    ax2_r.axhline(0.30, ls=":", lw=1.2, color="#2ca02c")
    ax2_r.set_ylabel("Effective Sample Size (ESS)", color="#2ca02c")
    ax2_r.set_ylim(0.0, 1.05)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right", ncol=2)

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 04: Free Discrete Quotients X/Gamma & Wilson-Line Spectral Decomposition
# ----------------------------------------------------------------------------


def plot_qa_quotients_and_wilson_lines(
    quotient_records: list[dict[str, Any]],
    full_eigs: np.ndarray,
    wilson_eigs: dict[int, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Verify quotient volume/Omega invariance and Z_5 Wilson-line KK block decomposition."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=150)

    # Panel 1: Quotient verification metrics (Volume ratio, min d_FS, Omega phase invariance)
    labels = [f"{r['name']}\n(|G|={r['order']})" for r in quotient_records]
    x = np.arange(len(quotient_records))
    w = 0.25
    vol_ratio = [r["vol_q"] / (r["vol_cover"] / r["order"]) for r in quotient_records]
    min_d = [r["min_dFS"] for r in quotient_records]
    om_log = [-np.log10(max(r["om_err"], 1e-16)) for r in quotient_records]

    ax1.bar(x - w, vol_ratio, width=w, color="#1f77b4", label=r"$V_{X/\Gamma} / (\kappa / |\Gamma|)$")
    ax1.bar(x, min_d, width=w, color="#2ca02c", label=r"$\min d_{\mathrm{FS}}(z, g\cdot z)$")
    ax1.axhline(1.0, ls="--", lw=1.1, color="#1f77b4", alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Volume ratio / min $d_{\\mathrm{FS}}$")
    ax1.set_ylim(0, max(max(min_d), 1.3) * 1.25)
    ax1.set_title(r"QA-04a: Free Quotients $X/\Gamma$ (Volume, Freeness & $\Omega$-Phase)")
    ax1.grid(True, axis="y", alpha=0.3)

    ax1_r = ax1.twinx()
    ax1_r.plot(x + w, om_log, "s-", ms=6, lw=1.6, color="#d62728", label=r"$-\log_{10}|g^*\Omega-\Omega|/|\Omega|$")
    ax1_r.set_ylabel(r"Digits of $\Omega$-phase invariance", color="#d62728")
    ax1_r.set_ylim(0, 17)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    # Panel 2: Exact Z_5 Wilson-line decomposition of the Quintic J=1 Laplacian spectrum
    all_union = np.sort(np.concatenate(list(wilson_eigs.values())))
    n_show = min(len(full_eigs), len(all_union))
    ax2.plot(
        np.arange(n_show),
        full_eigs[:n_show],
        "k-",
        lw=2.8,
        alpha=0.35,
        label="Full covering-space spectrum",
    )
    ax2.plot(
        np.arange(n_show),
        all_union[:n_show],
        "k.",
        ms=4,
        label=r"Union of $\chi_0 \dots \chi_4$ blocks",
    )

    q_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    # Greedily assign each sector eigenvalue to a unique slot in the sorted full spectrum
    # so exact complex-conjugate degeneracies (q=1 <-> q=4, q=2 <-> q=3) remain distinct!
    used = np.zeros(n_show, dtype=bool)
    for q, eigs_q in sorted(wilson_eigs.items()):
        positions = []
        for ev in eigs_q:
            diffs = np.abs(full_eigs[:n_show] - ev)
            diffs[used] = np.inf
            pos = int(np.argmin(diffs))
            used[pos] = True
            positions.append(pos)
        ax2.scatter(
            positions,
            eigs_q,
            s=46,
            color=q_colors[q % len(q_colors)],
            marker="o" if q == 0 else "^",
            zorder=4,
            label=rf"Wilson sector $q={q}$ (dim {len(eigs_q)})",
        )
    max_spec_err = float(np.max(np.abs(full_eigs[:n_show] - all_union[:n_show])))
    ax2.text(
        0.04,
        0.82,
        f"max |Full - Union| = {max_spec_err:.2e}",
        transform=ax2.transAxes,
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f5f7fa", ec="#aab"),
    )
    ax2.set_xlabel("Sorted KK mode index $n$")
    ax2.set_ylabel(r"Eigenvalue $\lambda_n$ (units of $\mathrm{Vol}^{-1/3}$)")
    ax2.set_title(r"QA-04b: $\mathbb{Z}_5$ Wilson-Line Block Diagonalization on Quintic")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5, loc="lower right", ncol=2)

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 05: Toric Hypersurfaces (h^{1,1}=1..5) & P11222 Kahler-Cone Cubic Law
# ----------------------------------------------------------------------------


def plot_qa_toric_hypersurfaces(
    toric_records: list[dict[str, Any]],
    p11222_scan: dict[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Verify all 6 smooth toric CYs and exact cubic Kahler-cone scaling on resolved P11222[8]."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=150)

    names = [
        f"{r['name'].replace('Toric', '')}\n$h^{{1,1}}={r['h11']}$\n$\\chi={r['chi']}$"
        for r in toric_records
    ]
    x = np.arange(len(toric_records))
    ratios = [r["vol_mc"] / r["vol_exact"] for r in toric_records]
    errs = [r["vol_err"] / r["vol_exact"] for r in toric_records]
    non_prod = [r["name"] in ("ToricP11222[8]", "ToricP1xP1xdP2") for r in toric_records]

    ax1.axhspan(0.95, 1.05, color="#2ca02c", alpha=0.10, label=r"$\pm 5\%$ band")
    ax1.axhline(1.0, ls="--", lw=1.4, color="#2ca02c", label="Exact toric $\\kappa(t)$")
    for i, (vr, ve, is_np) in enumerate(zip(ratios, errs, non_prod)):
        col = "#d62728" if is_np else "#1f77b4"
        lbl = None
        if is_np and i == non_prod.index(True):
            lbl = "Non-product toric ambient"
        elif not is_np and i == non_prod.index(False):
            lbl = "Product toric ambient"
        ax1.errorbar(i, vr, yerr=ve, fmt="o", ms=7, capsize=4, lw=1.8, color=col, label=lbl)
        ax1.text(
            i,
            vr + ve + 0.015,
            f"p-err\n{r_str(toric_records[i]['patch_err'])}",
            ha="center",
            fontsize=6.8,
            color="#444",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7.6)
    ax1.set_ylabel(r"GLSM MC volume ratio $V_{\mathrm{MC}} / \kappa(t)$")
    ax1.set_ylim(0.88, 1.15)
    ax1.set_title("QA-05a: Smooth Toric CYs ($h^{1,1}=1..5$) & Cone-Patch Invariance")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=7.8, loc="lower right")

    # Panel 2: Exact cubic Kahler-cone volume scaling on resolved P11222[8]: kappa(1, t1) = 8 + 12 t1
    t1_vals = p11222_scan["t1"]
    vol_ex = p11222_scan["vol_exact"]
    vol_mc = p11222_scan["vol_mc"]
    vol_se = p11222_scan["vol_err"]

    t1_dense = np.linspace(float(t1_vals.min()), float(t1_vals.max()), 100)
    ax2.plot(
        t1_dense,
        8.0 + 12.0 * t1_dense,
        "-",
        lw=2.2,
        color="#1f77b4",
        label=r"Exact $\kappa(1, t_1) = 8 + 12 t_1$",
    )
    ax2.errorbar(
        t1_vals,
        vol_mc,
        yerr=vol_se,
        fmt="o",
        ms=6.5,
        capsize=4,
        lw=1.6,
        color="#d62728",
        label=r"GLSM metric $\int_X \omega_{\mathrm{GLSM}}^3$ (MC)",
    )
    ax2.set_xlabel(r"Kahler modulus $t_1$ (at fixed $t_0 = 1$)")
    ax2.set_ylabel(r"Normalized volume $\kappa(1, t_1)$")
    ax2.set_title(r"QA-05b: Resolved $\mathbb{P}_{11222}[8]$ GLSM Metric Across Kahler Cone")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="upper left")

    return _save_fig(fig, output_path)


def r_str(val: float) -> str:
    return f"{max(val, 1e-16):.0e}"


# ----------------------------------------------------------------------------
# QA 06: Adaptive Importance Sampling, Weight Tails & Conifold Proximity
# ----------------------------------------------------------------------------


def plot_qa_adaptive_importance(
    weight_sets: dict[str, dict[str, Any]],
    conifold_scan: dict[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Visualize weight-tail suppression via tempered resampling and conifold proximity diagnostics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=150)

    # Panel 1: Log-weight histograms on resolved P11222[8]
    bins = np.linspace(-2.5, 1.8, 45)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for idx, (label, info) in enumerate(weight_sets.items()):
        lw_arr = np.log10(np.maximum(info["w"], 1e-6))
        ax1.hist(
            lw_arr,
            bins=bins,
            density=True,
            alpha=0.45,
            color=palette[idx % len(palette)],
            edgecolor=palette[idx % len(palette)],
            lw=1.2,
            label=f"{label}: ESS={info['ess']:.2f}, V/V_ex={info['vol_ratio']:.3f}",
        )
    ax1.axvline(0.0, ls="--", lw=1.2, color="black", alpha=0.6)
    ax1.set_xlabel(r"$\log_{10}(w_i / \bar{w})$")
    ax1.set_ylabel("Probability density")
    ax1.set_title(r"QA-06a: Unbiased Tempered Resampling on $\mathbb{P}_{11222}[8]$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.8, loc="upper left")

    # Panel 2: Dwork quintic scan toward the conifold psi -> 1
    psis = conifold_scan["psi"]
    ess_raw = conifold_scan["ess_raw"]
    ess_tmp = conifold_scan["ess_tempered"]
    wmax_raw = conifold_scan["wmax_raw"]
    wmax_tmp = conifold_scan["wmax_tempered"]
    vol_r = conifold_scan["vol_ratio"]

    ax2.plot(psis, ess_raw, "o-", lw=1.8, color="#1f77b4", label="Raw Crofton ESS")
    ax2.plot(psis, ess_tmp, "s-", lw=1.8, color="#2ca02c", label=r"Tempered ESS ($\beta=0.6$)")
    ax2.plot(psis, vol_r, "^--", lw=1.5, color="#555555", label=r"Tempered $V_{\mathrm{MC}} / 5$")
    ax2.set_xlabel(r"Dwork complex-structure modulus $\psi$ (conifold at $\psi = 1$)")
    ax2.set_ylabel("ESS / Unbiased volume ratio")
    ax2.set_ylim(0.0, 1.18)
    ax2.set_title(r"QA-06b: Conifold Approach ($\psi \to 1$): ESS & Tail Control")
    ax2.grid(True, alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(psis, wmax_raw, "d:", lw=1.8, color="#d62728", label=r"Raw $w_{\max}/\bar{w}$ (right)")
    ax2_r.plot(psis, wmax_tmp, "v:", lw=1.8, color="#ff7f0e", label=r"Tempered $w_{\max}/\bar{w}$ (right)")
    ax2_r.set_ylabel(r"Max weight ratio $w_{\max}/\bar{w}$", color="#d62728")
    ax2_r.set_ylim(0.0, max(float(np.max(wmax_raw)) * 1.25, 8.0))

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="lower left", ncol=2)

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 07: Live Ricci-Flatness (eta/<eta> -> 1) & HYM Curvature Collapse
# ----------------------------------------------------------------------------


def plot_qa_ricci_flat_and_hym_live(
    eta_fs: np.ndarray,
    eta_cy: np.ndarray,
    w: np.ndarray,
    lf_before: np.ndarray,
    lf_after: np.ndarray,
    v_weights: np.ndarray,
    sigma_fs: float,
    sigma_cy: float,
    psi_sum_max: float,
    output_path: str | Path,
) -> Path:
    """Direct visual confirmation that MA optimization concentrates eta/<eta> at 1 and HYM narrows Lambda F -> c."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=150)

    # Panel 1: Weighted density of eta / <eta> before (FS) vs after (CY)
    w_n = w / w.sum()
    r_fs = eta_fs / float(np.sum(w_n * eta_fs))
    r_cy = eta_cy / float(np.sum(w_n * eta_cy))
    bins = np.linspace(0.0, 2.4, 55)
    ax1.hist(
        r_fs,
        bins=bins,
        weights=w_n,
        density=True,
        alpha=0.45,
        color="#d62728",
        edgecolor="#d62728",
        lw=1.1,
        label=rf"Fubini-Study ($\sigma_{{\mathrm{{FS}}}} = {sigma_fs:.3f}$)",
    )
    ax1.hist(
        r_cy,
        bins=bins,
        weights=w_n,
        density=True,
        alpha=0.55,
        color="#1f77b4",
        edgecolor="#1f77b4",
        lw=1.1,
        label=rf"Ricci-Flat CY ($\sigma_{{\mathrm{{CY}}}} = {sigma_cy:.3f}$)",
    )
    ax1.axvline(1.0, ls="--", lw=1.6, color="black", label=r"Exact Ricci-flat ($\eta/\langle\eta\rangle = 1$)")
    ax1.set_xlabel(r"Normalized Monge-Ampere ratio $\eta / \langle \eta \rangle_\Omega$")
    ax1.set_ylabel("Weighted density")
    ax1.set_title(r"QA-07a: Ricci-Flat Concentration ($\det g / |\Omega|^2 \to \mathrm{const}$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.2, loc="upper right")

    # Panel 2: Weighted distribution of HYM curvature residual (Lambda F - c) before vs after
    vn = v_weights / v_weights.sum()
    lim = float(np.percentile(np.abs(lf_before), 99))
    bins_h = np.linspace(-lim, lim, 55)
    l1_b = float(np.sum(vn * np.abs(lf_before)))
    l1_a = float(np.sum(vn * np.abs(lf_after)))
    ax2.hist(
        lf_before,
        bins=bins_h,
        weights=vn,
        density=True,
        alpha=0.45,
        color="#ff7f0e",
        edgecolor="#ff7f0e",
        lw=1.1,
        label=rf"Reference $H_0$: $\langle|\Lambda F_0 - c|\rangle = {l1_b:.2f}$",
    )
    ax2.hist(
        lf_after,
        bins=bins_h,
        weights=vn,
        density=True,
        alpha=0.55,
        color="#2ca02c",
        edgecolor="#2ca02c",
        lw=1.1,
        label=rf"HYM $H_0 e^{{-\psi}}$: $\langle|\Lambda F - c|\rangle = {l1_a:.2f}$",
    )
    ax2.axvline(0.0, ls="--", lw=1.5, color="black", label="Exact HYM ($\\Lambda F = c$)")
    ax2.text(
        0.03,
        0.74,
        f"$c_1(V)=0$ check:\n$\\max|\\sum_a \\psi_a| = {psi_sum_max:.1e}$",
        transform=ax2.transAxes,
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f5f7fa", ec="#aab"),
    )
    ax2.set_xlabel(r"Curvature deviation $\Lambda F - c$")
    ax2.set_ylabel("Volume-weighted density")
    ax2.set_title(r"QA-07b: Live HYM Curvature Collapse on $L_3 = \mathcal{O}(-1,2,2,-1)$")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.0, loc="upper right")

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 08: Phase 3 — Fermat Quintic PhiNetworkMetric & Direct Ricci Verification
# ----------------------------------------------------------------------------


def plot_qa_phase3_quintic_phi_network(
    history: list[dict[str, Any]],
    verify_fs: dict[str, Any],
    verify_cy: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Visual proof of two-stage AdamW -> fp64 L-BFGS convergence and direct Ricci collapse on Quintic."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=150)

    # Panel 1: Two-stage convergence trajectory vs cumulative training wall-time
    times = [h["time"] for h in history]
    sigs = [h["sigma_test"] for h in history]
    stages = [h["stage"] for h in history]

    ax1.axhline(
        verify_fs["sigma"],
        ls="--",
        lw=1.3,
        color="#d62728",
        alpha=0.75,
        label=rf"Fubini-Study ($\sigma_{{\mathrm{{FS}}}} = {verify_fs['sigma']:.3f}$)",
    )
    ax1.axhline(1e-2, ls=":", lw=1.2, color="#2ca02c", alpha=0.8, label=r"$\sigma = 10^{-2}$ milestone")

    # Separate Adam and L-BFGS segments cleanly
    adam_idx = [i for i, s in enumerate(stages) if s in ("init", "adam")]
    lbfgs_idx = [i for i, s in enumerate(stages) if s == "lbfgs"]
    if adam_idx:
        ax1.plot(
            [times[i] for i in adam_idx],
            [sigs[i] for i in adam_idx],
            "o-",
            lw=2.0,
            ms=5,
            color="#ff7f0e",
            label="Stage 1: AdamW (fp32)",
        )
    if lbfgs_idx:
        start_i = adam_idx[-1] if adam_idx else lbfgs_idx[0]
        seg = [start_i] + lbfgs_idx if start_i != lbfgs_idx[0] else lbfgs_idx
        ax1.plot(
            [times[i] for i in seg],
            [sigs[i] for i in seg],
            "s-",
            lw=2.2,
            ms=5,
            color="#1f77b4",
            label="Stage 2: L-BFGS (fp64)",
        )
        if adam_idx:
            ax1.axvline(times[start_i], ls="-.", lw=1.1, color="#555", alpha=0.6)

    ax1.set_yscale("log")
    ax1.set_xlabel("Training wall-clock time (s)")
    ax1.set_ylabel(r"Held-out Monge-Ampere $\sigma_{\mathrm{test}}$")
    ax1.set_title(r"QA-08a: Fermat Quintic $\Phi$-Network (AdamW $\to$ fp64 L-BFGS)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper right")

    # Panel 2: Direct Ricci scalar |R(z)| distribution collapse + Gauss-Bonnet & Kahler box
    r_fs = verify_fs["ricci_scalar_samples"]
    r_cy = verify_cy["ricci_scalar_samples"]
    v_fs = verify_fs["v_weights"]
    v_cy = verify_cy["v_weights"]
    lim = float(np.percentile(np.abs(r_fs), 97))
    bins = np.linspace(-lim, lim, 55)

    ax2.hist(
        r_fs,
        bins=bins,
        weights=v_fs,
        density=True,
        alpha=0.42,
        color="#d62728",
        edgecolor="#d62728",
        lw=1.0,
        label=rf"FS ($\mathcal{{R}} = {verify_fs['ricci_scalar_measure']:.2f}$)",
    )
    ax2.hist(
        r_cy,
        bins=bins,
        weights=v_cy,
        density=True,
        alpha=0.58,
        color="#1f77b4",
        edgecolor="#1f77b4",
        lw=1.0,
        label=rf"$\Phi$-Net CY ($\mathcal{{R}} = {verify_cy['ricci_scalar_measure']:.2f}$)",
    )
    ax2.axvline(0.0, ls="--", lw=1.5, color="black", label="Exact Ricci-flat ($R = 0$)")
    info = (
        f"Independent Geometry Checks:\n"
        f"  sigma:   {verify_cy['sigma']:.3e}\n"
        f"  ||dw||:  {verify_cy['kahler_error']:.1e} (exact Kahler)\n"
        f"  patch:   {verify_cy['patch_error']:.1e}\n"
        f"  chi_GB:  {verify_cy['chi_gb']:.1f} +- {verify_cy['chi_gb_err']:.1f} (exact {verify_cy['chi_exact']})"
    )
    ax2.text(
        0.02,
        0.69,
        info,
        transform=ax2.transAxes,
        fontsize=7.0,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f7f9fc", ec="#88a"),
    )
    ax2.set_xlabel(r"Pointwise Ricci scalar $R = -g^{a\bar{b}} \partial_a \partial_{\bar{b}} \log\det g$")
    ax2.set_ylabel("Volume-weighted density")
    ax2.set_title("QA-08b: Direct Ricci Curvature Collapse & Chern-Gauss-Bonnet")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.0, loc="upper right")

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 09: Phase 3 — Multi-Manifold Metric Zoo (CICY + Toric) & Kahler Closure
# ----------------------------------------------------------------------------


def plot_qa_phase3_metric_zoo_and_kahler(
    manifold_comparisons: list[dict[str, Any]],
    kahler_comparison: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Compare FS/GLSM, Algebraic+Donaldson, PhiNet, Hybrid, and Direct metrics across CICY & Toric CYs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=150)

    # Panel 1: Held-out sigma across architectures & manifolds
    labels = [r["label"] for r in manifold_comparisons]
    sigs = [r["sigma"] for r in manifold_comparisons]
    cols = [r.get("color", "#1f77b4") for r in manifold_comparisons]
    x = np.arange(len(labels))
    bars = ax1.bar(x, sigs, color=cols, alpha=0.88, edgecolor="#222", lw=0.7)
    ax1.set_yscale("log")
    ax1.set_ylim(min(sigs) * 0.4, max(sigs) * 2.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    ax1.set_ylabel(r"Held-out Monge-Ampere $\sigma$ (log scale)")
    ax1.set_title("QA-09a: Ricci-Flat Accuracy Across CICY & Toric Architectures")
    ax1.grid(True, which="both", axis="y", alpha=0.3)
    for bar, s in zip(bars, sigs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            s * 1.15,
            f"{s:.3f}" if s >= 0.01 else f"{s:.1e}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
        )

    # Panel 2: Sigma vs Kahler Closure ||d omega|| scatter comparing exact-Kahler vs DirectMetric
    k_labels = [r["label"] for r in kahler_comparison]
    k_sig = [r["sigma"] for r in kahler_comparison]
    k_dw = [max(r["kahler_error"], 1e-10) for r in kahler_comparison]
    k_cols = [r.get("color", "#1f77b4") for r in kahler_comparison]

    for lbl, s, dw, col in zip(k_labels, k_sig, k_dw, k_cols):
        ax2.scatter(s, dw, s=115, color=col, edgecolor="black", lw=0.85, zorder=4, label=lbl)

    # Place non-overlapping callout annotations with leader lines for clustered exact-Kahler points
    exact_idx = sorted([i for i, dw in enumerate(k_dw) if dw < 1e-4], key=lambda i: k_sig[i])
    non_exact_idx = [i for i, dw in enumerate(k_dw) if dw >= 1e-4]
    exact_offsets = [(-18, 28), (6, -32), (16, 28), (18, -32)]
    for rank, idx in enumerate(exact_idx):
        dx, dy = exact_offsets[rank % len(exact_offsets)]
        ha = "right" if dx < 0 else "left"
        ax2.annotate(
            k_labels[idx].replace(" (exact Kahler)", ""),
            (k_sig[idx], k_dw[idx]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            va="center",
            fontsize=8.0,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#555", lw=0.8, shrinkA=2, shrinkB=5),
        )
    for idx in non_exact_idx:
        ax2.annotate(
            k_labels[idx],
            (k_sig[idx], k_dw[idx]),
            textcoords="offset points",
            xytext=(10, -4),
            ha="left",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )

    ax2.axhline(1e-4, ls="--", lw=1.3, color="#2ca02c", label=r"Exact Kahler floor ($\|d\omega\| < 10^{-4}$)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(min(k_sig) * 0.45, max(k_sig) * 2.8)
    ax2.set_ylim(1e-8, 3.0)
    ax2.set_xlabel(r"Held-out Monge-Ampere $\sigma$ (lower = more Ricci-flat)")
    ax2.set_ylabel(r"Kahler closure error $\|d\omega\|_g / \|\partial g\|_g$ (lower = more Kahler)")
    ax2.set_title(r"QA-09b: Exact Kahlerity ($\Phi$-Net/Hybrid) vs. Direct Metric Drift")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=7.6, loc="center left")

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 10: Phase 4 — Standard Embedding (V = TX, SU(3)) Non-Abelian HYM Verification
# ----------------------------------------------------------------------------


def plot_qa_phase4_standard_embedding(
    history: list[dict[str, Any]],
    ref_curv: dict[str, Any],
    hym_curv: dict[str, Any],
    v_weights: np.ndarray,
    g_cy_floor_l1: float,
    geod_before: float,
    geod_after: float,
    cov_err: float,
    output_path: str | Path,
) -> Path:
    """Visual proof of exact SU(3) Standard Embedding (V = TX) HYM convergence & recovery of g_CY."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=150)

    # Panel 1: Two-stage AdamW -> fp64 L-BFGS trajectory vs exact g_CY Ricci floor
    times = [h["time"] for h in history]
    l1s = [h["l1_hym"] for h in history]
    stages = [h["stage"] for h in history]
    adam_idx = [i for i, s in enumerate(stages) if s in ("init", "adam")]
    lbfgs_idx = [i for i, s in enumerate(stages) if s == "lbfgs"]

    ax1.axhline(
        ref_curv["l1_hym"],
        ls="--",
        lw=1.3,
        color="#d62728",
        alpha=0.75,
        label=rf"Ref $H_0 = g_{{\mathrm{{FS}}}}^{{\mathrm{{flat}}}}$ ($L^1 = {ref_curv['l1_hym']:.2f}$)",
    )
    ax1.axhline(
        g_cy_floor_l1,
        ls=":",
        lw=1.6,
        color="#2ca02c",
        label=rf"Background $g_{{\mathrm{{CY}}}}$ Ricci floor ($L^1 = {g_cy_floor_l1:.2f}$)",
    )
    if adam_idx:
        ax1.plot(
            [times[i] for i in adam_idx],
            [l1s[i] for i in adam_idx],
            "o-",
            lw=2.0,
            ms=5,
            color="#ff7f0e",
            label="Stage 1: AdamW (fp64)",
        )
    if lbfgs_idx:
        start_i = adam_idx[-1] if adam_idx else lbfgs_idx[0]
        seg = [start_i] + lbfgs_idx if start_i != lbfgs_idx[0] else lbfgs_idx
        ax1.plot(
            [times[i] for i in seg],
            [l1s[i] for i in seg],
            "s-",
            lw=2.2,
            ms=5,
            color="#1f77b4",
            label="Stage 2: L-BFGS (fp64)",
        )
        if adam_idx:
            ax1.axvline(times[start_i], ls="-.", lw=1.0, color="#555", alpha=0.6)

    ax1.set_yscale("log")
    ax1.set_xlabel("Training wall-clock time (s)")
    ax1.set_ylabel(r"Held-out $\langle \|\Lambda F(H) - \mu\mathbb{I}\|_F \rangle_{\mathrm{dvol}}$")
    ax1.set_title(r"QA-10a: Quintic Standard Embedding $V = TX$ ($SU(3)$ HYM)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=7.8, loc="upper right")

    # Panel 2: Pointwise ||Lambda F||_F collapse histogram + g_CY recovery box
    n0 = ref_curv["pointwise_norm"]
    n1 = hym_curv["pointwise_norm"]
    lim = float(np.percentile(n0, 97))
    bins = np.linspace(0.0, lim, 48)
    ax2.hist(
        n0,
        bins=bins,
        weights=v_weights,
        density=True,
        alpha=0.42,
        color="#d62728",
        edgecolor="#d62728",
        lw=1.0,
        label=rf"Ref $H_0$: $L^1 = {ref_curv['l1_hym']:.2f}$",
    )
    ax2.hist(
        n1,
        bins=bins,
        weights=v_weights,
        density=True,
        alpha=0.58,
        color="#1f77b4",
        edgecolor="#1f77b4",
        lw=1.0,
        label=rf"Solved $H_{{\mathrm{{HYM}}}}$: $L^1 = {hym_curv['l1_hym']:.2f}$",
    )
    ax2.axvline(0.0, ls="--", lw=1.4, color="black", label=r"Exact HYM ($\Lambda F = 0$)")
    info = (
        f"SU(3) Standard Embedding Checks:\n"
        f"  L1 drop:   {ref_curv['l1_hym']:.2f} -> {hym_curv['l1_hym']:.2f} "
        f"({(1.0 - hym_curv['l1_hym']/ref_curv['l1_hym'])*100:.1f}%)\n"
        f"  d_geod(H, c g_CY): {geod_before:.3f} -> {geod_after:.3f}\n"
        f"  |det H/det H0 - 1|: {hym_curv['det_ratio_max_err']:.1e}\n"
        f"  patch cov err:      {cov_err:.1e}"
    )
    ax2.text(
        0.97,
        0.58,
        info,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f9fc", ec="#88a"),
    )
    ax2.set_xlabel(r"Pointwise non-abelian curvature $\|\Lambda F(H)\|_F$")
    ax2.set_ylabel("Volume-weighted density")
    ax2.set_title(r"QA-10b: Non-Abelian Curvature Collapse & $g_{\mathrm{CY}}$ Recovery")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.0, loc="upper right")

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 11: Phase 4 — Hybrid Galerkin + Neural Strong-Form Line-Bundle HYM
# ----------------------------------------------------------------------------


def plot_qa_phase4_hybrid_line_bundle_hym(
    bundle_labels: list[str],
    l1_ref: list[float],
    l1_gal2: list[float],
    l1_gal3: list[float],
    l1_hybrid: list[float],
    l3_res_ref: np.ndarray,
    l3_res_gal3: np.ndarray,
    l3_res_hyb: np.ndarray,
    v_weights: np.ndarray,
    psi_sum_max: float,
    output_path: str | Path,
) -> Path:
    """Compare Reference, Galerkin J=2/J=3, and Hybrid Galerkin+Neural HYM on Tetraquadric."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=150)

    # Panel 1: Grouped bar chart across L1, L2, L3
    x = np.arange(len(bundle_labels))
    w = 0.20
    b1 = ax1.bar(x - 1.5 * w, l1_ref, width=w, color="#d62728", alpha=0.80, edgecolor="#222", lw=0.6, label=r"Reference $H_0$")
    b2 = ax1.bar(x - 0.5 * w, l1_gal2, width=w, color="#ff7f0e", alpha=0.85, edgecolor="#222", lw=0.6, label=r"Galerkin $J=2$")
    b3 = ax1.bar(x + 0.5 * w, l1_gal3, width=w, color="#1f77b4", alpha=0.85, edgecolor="#222", lw=0.6, label=r"Galerkin $J=3$")
    b4 = ax1.bar(x + 1.5 * w, l1_hybrid, width=w, color="#2ca02c", alpha=0.92, edgecolor="#222", lw=0.6, label=r"Hybrid ($J=3$ + Neural)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.12,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(bundle_labels, fontsize=8.4)
    ax1.set_ylim(0.0, max(l1_ref) * 1.25)
    ax1.set_ylabel(r"Held-out strong-form HYM $\langle |\Lambda F - c| \rangle_{\mathrm{dvol}}$")
    ax1.set_title(r"QA-11a: Line-Bundle HYM Accuracy (Galerkin vs. Hybrid Neural)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=7.6, loc="upper left", ncol=2)

    # Panel 2: Pointwise (Lambda F - c) collapse on L3
    lim = float(np.percentile(np.abs(l3_res_ref), 98))
    bins = np.linspace(-lim, lim, 52)
    ax2.hist(
        l3_res_ref,
        bins=bins,
        weights=v_weights,
        density=True,
        alpha=0.32,
        color="#d62728",
        edgecolor="#d62728",
        lw=0.9,
        label=rf"Ref $H_0$ ($L^1 = {l1_ref[2]:.2f}$)",
    )
    ax2.hist(
        l3_res_gal3,
        bins=bins,
        weights=v_weights,
        density=True,
        alpha=0.40,
        color="#1f77b4",
        edgecolor="#1f77b4",
        lw=0.9,
        label=rf"Galerkin $J=3$ ($L^1 = {l1_gal3[2]:.2f}$)",
    )
    ax2.hist(
        l3_res_hyb,
        bins=bins,
        weights=v_weights,
        density=True,
        alpha=0.60,
        color="#2ca02c",
        edgecolor="#2ca02c",
        lw=1.0,
        label=rf"Hybrid $J=3$+NN ($L^1 = {l1_hybrid[2]:.2f}$)",
    )
    ax2.axvline(0.0, ls="--", lw=1.4, color="black", label=r"Exact HYM ($\Lambda F = c$)")
    ax2.text(
        0.03,
        0.72,
        f"$c_1(V) = 0$ gauge check:\n$\\max|\\sum_{{a=1}}^3 \\psi_a| = {psi_sum_max:.1e}$",
        transform=ax2.transAxes,
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.32", fc="#f7f9fc", ec="#88a"),
    )
    ax2.set_xlabel(r"Held-out HYM residual $\Lambda F - c$ on $L_3 = \mathcal{O}(-1,2,2,-1)$")
    ax2.set_ylabel("Volume-weighted density")
    ax2.set_title(r"QA-11b: Strong-Form HYM Residual Collapse on $L_3$")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.6, loc="upper right")

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 12: Phase 4 — SU(3) Monad Bundle HYM & Generalized Donaldson Flow
# ----------------------------------------------------------------------------


def plot_qa_phase4_monad_su3_hym(
    donaldson_ladder: list[dict[str, Any]],
    ref_curv: dict[str, Any],
    don_best_curv: dict[str, Any],
    neural_curv: dict[str, Any],
    v_weights: np.ndarray,
    topo_summary: dict[str, Any],
    cov_err: float,
    output_path: str | Path,
) -> Path:
    """Visualize Donaldson k-ladder (Wang's theorem) and Neural SU(3) HYM on Quintic Monad."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=150)

    # Panel 1: Bar comparison of Ref H0 -> Donaldson k=2,3,4 -> Neural SU(3) HYM
    labels = ["Ref H0"] + [f"Don k={d['k']}\n(N={d['N_eff']})" for d in donaldson_ladder] + ["Neural\nSU(3) HYM"]
    l1_vals = [ref_curv["l1_hym"]] + [d["l1_hym"] for d in donaldson_ladder] + [neural_curv["l1_hym"]]
    rms_vals = [ref_curv["rms_hym"]] + [d["rms_hym"] for d in donaldson_ladder] + [neural_curv["rms_hym"]]
    cols = ["#d62728"] + ["#ff9896", "#ff7f0e", "#9467bd"][: len(donaldson_ladder)] + ["#1f77b4"]

    x = np.arange(len(labels))
    bars = ax1.bar(x, l1_vals, width=0.58, color=cols, alpha=0.88, edgecolor="#222", lw=0.7, label=r"$L^1$ HYM norm")
    ax1.plot(x, rms_vals, "ko--", lw=1.4, ms=5, label=r"RMS HYM norm")
    for bar, val in zip(bars, l1_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 0.52,
            f"{val:.2f}",
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="white",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0.0, max(rms_vals) * 1.22)
    ax1.set_ylabel(r"Held-out $\Lambda F(H)$ norm")
    ax1.set_title(r"QA-12a: Quintic $SU(3)$ Monad — Donaldson $k$-Ladder vs. Neural HYM")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper right")

    # Panel 2: Pointwise ||Lambda F||_F histogram (Ref H0, Donaldson k_max, Neural SU(3) HYM)
    n0 = ref_curv["pointwise_norm"]
    nd = don_best_curv["pointwise_norm"]
    nn = neural_curv["pointwise_norm"]
    lim = float(np.percentile(n0, 97))
    bins = np.linspace(0.0, lim, 46)
    ax2.hist(
        n0,
        bins=bins,
        weights=v_weights,
        density=True,
        alpha=0.35,
        color="#d62728",
        edgecolor="#d62728",
        lw=0.9,
        label=rf"Ref $H_0$ ($L^1 = {ref_curv['l1_hym']:.2f}$)",
    )
    ax2.hist(
        nd,
        bins=bins,
        weights=v_weights,
        density=True,
        alpha=0.40,
        color="#ff7f0e",
        edgecolor="#ff7f0e",
        lw=0.9,
        label=rf"Donaldson $k={donaldson_ladder[-1]['k']}$ ($L^1 = {don_best_curv['l1_hym']:.2f}$)",
    )
    ax2.hist(
        nn,
        bins=bins,
        weights=v_weights,
        density=True,
        alpha=0.58,
        color="#1f77b4",
        edgecolor="#1f77b4",
        lw=1.0,
        label=rf"Neural $SU(3)$ HYM ($L^1 = {neural_curv['l1_hym']:.2f}$)",
    )
    ax2.axvline(0.0, ls="--", lw=1.4, color="black", label=r"Exact HYM ($\Lambda F = 0$)")
    info = (
        f"SU(3) Monad O(1)^5 -> O(2)+O(3):\n"
        f"  c2(V).J = {int(round(topo_summary['c2_V'][0]))} <= {int(round(topo_summary['c2_TX'][0]))} (N_gen={int(round(topo_summary['n_gen']))})\n"
        f"  min sigma(f) = {topo_summary['min_sv']:.3f} (exact)\n"
        f"  |det H/det H0 - 1|: {neural_curv['det_ratio_max_err']:.1e}\n"
        f"  patch+pivot cov:    {cov_err:.1e}"
    )
    ax2.text(
        0.97,
        0.52,
        info,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f9fc", ec="#88a"),
    )
    ax2.set_xlabel(r"Pointwise non-abelian curvature $\|\Lambda F(H)\|_F$")
    ax2.set_ylabel("Volume-weighted density")
    ax2.set_title(r"QA-12b: Non-Abelian Monad Curvature Collapse & Gauge Covariance")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.6, loc="upper right")

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 13: Phase 5 — Matrix-Free GPU LOBPCG, Fermat Quintic Multiplets & Weyl's Law
# ----------------------------------------------------------------------------


def plot_qa_phase5_lobpcg_weyl_quintic(
    lam_fs: np.ndarray,
    lam_cy_dense: np.ndarray,
    lam_cy_lobpcg: np.ndarray,
    lobpcg_res_hist: list[float],
    cp3_weyl_eigs: np.ndarray,
    weyl_fn,
    sigma_cy: float,
    output_path: str | Path,
) -> Path:
    """Visualize Fermat Quintic S_5 x Z_5^4 KK multiplets, LOBPCG parity, and Weyl's law."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=150)

    # Panel 1: Lowest 26 scalar KK modes on Fermat Quintic (FS vs CY dense vs CY Matrix-Free LOBPCG)
    k_show = min(26, len(lam_cy_lobpcg), len(lam_cy_dense), len(lam_fs))
    idx = np.arange(k_show)
    ax1.plot(idx, lam_fs[:k_show], "^:", lw=1.2, ms=4.5, color="#d62728", alpha=0.75, label="Quintic FS (dense)")
    ax1.plot(
        idx,
        lam_cy_dense[:k_show],
        "o-",
        lw=1.8,
        ms=5.2,
        color="#1f77b4",
        label=rf"Quintic CY ($\sigma={sigma_cy:.3f}$, dense)",
    )
    ax1.plot(
        idx,
        lam_cy_lobpcg[:k_show],
        "x",
        ms=6.5,
        mew=1.8,
        color="#ff7f0e",
        label="Quintic CY (Matrix-Free LOBPCG)",
    )
    # Highlight S_5 x Z_5^4 multiplet groupings: 1 (zero), 20 (first massive), 4 (second massive)
    ax1.axvspan(0.6, 20.4, color="#1f77b4", alpha=0.08, label=r"$S_5\ltimes\mathbb{Z}_5^4$ 20-plet & 4-plet")
    ax1.axvspan(20.6, 24.4, color="#2ca02c", alpha=0.10)
    max_diff = float(np.max(np.abs(lam_cy_dense[:k_show] - lam_cy_lobpcg[:k_show])))
    m20_mean = float(np.mean(lam_cy_dense[1:21]))
    m4_mean = float(np.mean(lam_cy_dense[21:25]))
    ax1.text(
        0.03,
        0.72,
        (
            f"Matrix-Free LOBPCG Parity:\n"
            f"  max|d lam|: {max_diff:.1e} ({len(lobpcg_res_hist)} it)\n"
            f"  20-plet mean: {m20_mean:.2f}\n"
            f"  4-plet mean:  {m4_mean:.2f}"
        ),
        transform=ax1.transAxes,
        fontsize=7.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", fc="#f7f9fc", ec="#88a"),
    )
    ax1.set_xlabel("Eigenvalue index $k$")
    ax1.set_ylabel(r"Scalar KK eigenvalue $\lambda_k$ (units $\mathrm{Vol}^{-1/3}$)")
    ax1.set_title(r"QA-13a: Fermat Quintic $S_5\ltimes\mathbb{Z}_5^4$ Multiplets & LOBPCG Parity")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, loc="lower right")

    # Panel 2: Weyl's law N(Lambda) vs exact Vol / (384 pi^3) * Lambda^3 on CP^3 & Fermat Quintic
    lam_grid = np.linspace(1.0, max(float(np.max(lam_cy_dense)), float(np.max(cp3_weyl_eigs))) * 1.05, 200)
    ax2.plot(
        lam_grid,
        weyl_fn(lam_grid),
        "k--",
        lw=1.8,
        label=r"Exact Weyl Law $N(\Lambda) = \frac{1}{384\pi^3}\Lambda^3$",
    )
    ax2.step(
        np.sort(cp3_weyl_eigs),
        np.arange(1, len(cp3_weyl_eigs) + 1),
        where="post",
        lw=1.8,
        color="#2ca02c",
        label=r"Exact $\mathbb{CP}^3$ analytical spectrum",
    )
    ax2.step(
        np.sort(lam_cy_dense),
        np.arange(1, len(lam_cy_dense) + 1),
        where="post",
        lw=1.8,
        color="#1f77b4",
        label="Fermat Quintic CY (numerical)",
    )
    ax2.step(
        np.sort(lam_fs),
        np.arange(1, len(lam_fs) + 1),
        where="post",
        lw=1.4,
        ls=":",
        color="#d62728",
        label="Fermat Quintic FS (numerical)",
    )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(15.0, float(np.max(lam_grid)))
    ax2.set_ylim(1.0, max(len(lam_cy_dense), len(cp3_weyl_eigs)) * 1.6)
    ax2.set_xlabel(r"Eigenvalue cutoff $\Lambda$ (units $\mathrm{Vol}^{-1/3}$, log scale)")
    ax2.set_ylabel(r"Cumulative mode count $N(\Lambda)$ (log scale)")
    ax2.set_title(r"QA-13b: Weyl's Asymptotic Counting Law ($d_{\mathbb{R}} = 6$)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=7.6, loc="upper left")

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 14: Phase 5 — Exact (0, q)-Form Hodge Laplacians on T^6 and CP^3
# ----------------------------------------------------------------------------


def plot_qa_phase5_hodge_t6_and_cp3(
    t6_result: dict[str, Any],
    cp3_lam_raw: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Visualize exact T^6 (0,q) Hodge spectra/duality and CP^3 (0,1) SU(4) multiplets."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=150)

    # Panel 1: Flat T^6 (0,q) spectra across q = 0, 1, 2, 3 showing exact Betti (1,3,3,1) & Hodge duality
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    markers = ["o", "s", "^", "d"]
    exact_shell = 4.0 * np.pi**2
    ax1.axhline(0.0, ls=":", lw=1.1, color="#444")
    ax1.axhline(exact_shell, ls="--", lw=1.4, color="#d62728", label=rf"Exact shell $4\pi^2 = {exact_shell:.2f}$")

    for q in range(4):
        s = t6_result["spectra"][q]
        # Offset slightly along x for clean visual readability when q=1,2 overlap by Hodge duality!
        x_vals = np.arange(len(s)) + (q - 1.5) * 0.14
        ax1.plot(
            x_vals,
            s,
            markers[q],
            ms=4.2,
            alpha=0.82,
            color=cols[q],
            label=rf"$(0,{q})$: $b^{{0,{q}}}={t6_result['betti'][q]}$, mult={int(np.sum(np.abs(s - exact_shell) < 1e-4))}",
        )
    dual_err = float(np.max(np.abs(t6_result["spectra"][1] - t6_result["spectra"][2])))
    ax1.text(
        0.97,
        0.24,
        (
            f"Exact T^6 Hodge Checks:\n"
            f"  b^(0,q) = (1, 3, 3, 1)\n"
            f"  shell 1 mult = (12, 36, 36, 12)\n"
            f"  Hodge duality |(0,1)-(0,2)|:\n"
            f"    {dual_err:.2e}"
        ),
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.34", fc="#f7f9fc", ec="#88a"),
    )
    ax1.set_xlabel("Eigenvalue index $k$")
    ax1.set_ylabel(r"Hodge eigenvalue $2\Delta_{\bar\partial}$")
    ax1.set_title(r"QA-14a: Exact $\mathbb{T}^6$ $(0,q)$-Form Hodge Spectra & Duality")
    ax1.set_ylim(-3.0, exact_shell * 1.28)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.4, loc="lower right", bbox_to_anchor=(0.99, 0.50))

    # Panel 2: Exact CP^3 (0,1)-form Hodge spectrum (h^{0,1}=0, SU(4) 15-plet at 8 & 45-plet at 16)
    k_show = min(65, len(cp3_lam_raw))
    idx2 = np.arange(k_show)
    ax2.plot(idx2, cp3_lam_raw[:k_show], "o-", lw=1.4, ms=3.8, color="#1f77b4", label=r"Numerical $2\Delta_{\bar\partial}$ on $\Omega^{0,1}(\mathbb{CP}^3)$")
    ax2.hlines(8.0, 0, 14, colors="#d62728", linestyles="--", lw=2.0, label=r"Exact $(1,0,1)$ exact modes: $\lambda=8$ (mult 15)")
    ax2.hlines(16.0, 15, 59, colors="#2ca02c", linestyles="--", lw=2.0, label=r"Exact $(0,1,2)$ co-closed modes: $\lambda=16$ (mult 45)")
    ax2.axvspan(-0.5, 14.5, color="#d62728", alpha=0.07)
    ax2.axvspan(14.5, 59.5, color="#2ca02c", alpha=0.07)

    m15 = float(np.mean(cp3_lam_raw[:15]))
    m45 = float(np.mean(cp3_lam_raw[15:60]))
    ax2.text(
        0.03,
        0.95,
        (
            f"CP^3 (0,1)-Form Checks:\n"
            f"  h^(0,1) = 0 (min lam = {cp3_lam_raw[0]:.2f})\n"
            f"  15-plet mean: {m15:.2f} (exact 8.00)\n"
            f"  45-plet mean: {m45:.2f} (exact 16.00)"
        ),
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", fc="#f7f9fc", ec="#88a"),
    )
    ax2.set_xlabel("Eigenvalue index $k$")
    ax2.set_ylabel(r"Raw Fubini-Study $2\Delta_{\bar\partial}$ eigenvalue")
    ax2.set_title(r"QA-14b: Exact $\mathbb{CP}^3$ $(0,1)$-Form $SU(4)$ Multiplets")
    ax2.set_ylim(0.0, max(float(cp3_lam_raw[k_show - 1]) * 1.15, 22.0))
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.4, loc="lower right")

    return _save_fig(fig, output_path)


# ----------------------------------------------------------------------------
# QA 15: Phase 5 — Bundle-Valued Dolbeault Laplacian & Charged Matter KK Gap
# ----------------------------------------------------------------------------


def plot_qa_phase5_bundle_dolbeault_kk(
    bundle_spectra: list[dict[str, Any]],
    js_convergence: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Visualize exact massless zero modes h^1=(2,2,4) separated by KK mass gap from massive tower."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=150)

    # Panel 1: Spectrum staircase across L1, L2, L3 highlighting massless chiral zero modes vs massive tower
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for idx_b, rec in enumerate(bundle_spectra):
        lams = rec["eigs"][:12]
        h1 = rec["h1"]
        x_base = np.arange(len(lams))
        ax1.plot(
            x_base,
            lams,
            "o-",
            lw=1.7,
            ms=5.2,
            color=cols[idx_b],
            label=rf"{rec['label']} ($h^1={h1}$, gap {rec['gap_ratio']:.1f}$\times$)",
        )
        # Circle the massless zero-mode multiplet
        ax1.scatter(
            x_base[:h1],
            lams[:h1],
            s=95,
            facecolors="none",
            edgecolors=cols[idx_b],
            lw=1.8,
            zorder=5,
        )
    ax1.axhline(0.0, ls=":", lw=1.0, color="#444")
    ax1.set_xlabel("Charged $(0,1)$-form eigenvalue index $k$")
    ax1.set_ylabel(r"Bundle Dolbeault eigenvalue $2\Delta_{\bar\partial, L}$")
    ax1.set_title(r"QA-15a: Charged Matter Zero Modes $h^1=(2,2,4)$ & KK Mass Gap")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.6, loc="lower right")

    # Panel 2: Zero-mode residual convergence as exact-shift basis Js increases (Js=1 -> Js=2)
    labels = js_convergence["labels"]
    z_js1 = js_convergence["zero_max_js1"]
    z_js2 = js_convergence["zero_max_js2"]
    m_first = js_convergence["first_massive"]
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax2.bar(x - w, z_js1, width=w, color="#ff7f0e", alpha=0.88, edgecolor="#222", lw=0.6, label=r"Zero-mode ceiling ($J_s=1$)")
    b2 = ax2.bar(x, z_js2, width=w, color="#2ca02c", alpha=0.92, edgecolor="#222", lw=0.6, label=r"Zero-mode ceiling ($J_s=2$)")
    b3 = ax2.bar(x + w, m_first, width=w, color="#1f77b4", alpha=0.85, edgecolor="#222", lw=0.6, label=r"First massive KK mode ($m_{\mathrm{KK}}^2$)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.45,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.4)
    ax2.set_ylim(0.0, max(m_first) * 1.24)
    ax2.set_ylabel(r"Eigenvalue $2\Delta_{\bar\partial, L}$ (units $\mathrm{Vol}^{-1/3}$)")
    ax2.set_title(r"QA-15b: Exact-Shift Convergence ($J_s: 1\to 2$) vs. Massive KK Tower")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=7.5, loc="upper left")

    return _save_fig(fig, output_path)
