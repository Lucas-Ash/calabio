"""Phase 7 visual QA figures: amortized moduli-space metrics (QA-19) and phenomenology scans (QA-20)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .qa_figures import _save_fig  # noqa: E402


def plot_qa_phase7_amortized_moduli(
    history: list[dict[str, Any]],
    sigma_curve: dict[str, Any],
    continuation: list[dict[str, Any]],
    locus: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """QA-19: amortized training, zero-shot vs adapted ``sigma(tau)``, continuation scan, slope-zero locus.

    ``sigma_curve`` keys: ``tau_fs, sigma_fs, tau_anchor, sigma_anchor, tau_unseen, sigma_zero_shot,
    sigma_adapted`` (+ optional ``tau_single, sigma_single`` independent single-point fits).
    ``locus`` keys: ``t_path (N, 4)``, ``wall_t`` (Kahler-cone exit point), optional ``t_marks``.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.6), dpi=150)
    (ax1, ax2), (ax3, ax4) = axes

    # (a) training history
    adam_last = max([h["step"] for h in history if h["stage"] == "adam"], default=0)
    steps = [h["step"] if h["stage"] != "lbfgs" else adam_last + h["step"] for h in history]
    s_mean = [h["sigma_mean"] for h in history]
    s_max = [h["sigma_max"] for h in history]
    colors = [{"init": "#7f7f7f", "adam": "#1f77b4", "lbfgs": "#d62728"}[h["stage"]] for h in history]
    ax1.semilogy(steps, s_mean, "-", color="#444", lw=1.2, zorder=1)
    ax1.scatter(steps, s_mean, c=colors, s=34, zorder=3, label=r"mean held-out $\sigma$ over anchors")
    ax1.semilogy(steps, s_max, "--", color="#9467bd", lw=1.3, label=r"max held-out $\sigma$")
    if adam_last:
        ax1.axvline(adam_last, ls=":", color="#d62728", lw=1.0)
        ax1.text(adam_last, max(s_max), "  fp64 L-BFGS", color="#d62728", va="top", fontsize=8)
    ax1.set_xlabel("AdamW epoch  |  + joint L-BFGS iteration")
    ax1.set_ylabel(r"held-out Monge-Ampere $\sigma$")
    ax1.set_title(r"QA-19a: Multi-task FiLM-conditioned $\phi$-network training")
    ax1.grid(alpha=0.3, which="both")
    ax1.legend(fontsize=8)

    # (b) sigma(tau): FS vs anchors vs unseen zero-shot vs adapted
    sc = sigma_curve
    ax2.semilogy(sc["tau_fs"], sc["sigma_fs"], "-", color="#aec7e8", lw=2.0, label=r"Fubini-Study $g_{FS}(t(\tau))$")
    ax2.semilogy(sc["tau_anchor"], sc["sigma_anchor"], "s", color="#1f77b4", ms=7, label="amortized @ training anchors")
    ax2.semilogy(sc["tau_unseen"], sc["sigma_zero_shot"], "o", color="#ff7f0e", ms=7, label=r"amortized zero-shot @ unseen $\tau$")
    ax2.semilogy(sc["tau_unseen"], sc["sigma_adapted"], "*", color="#2ca02c", ms=11, label=r"+ 10 L-BFGS steps @ unseen $\tau$")
    for tu, s0, s1 in zip(sc["tau_unseen"], sc["sigma_zero_shot"], sc["sigma_adapted"]):
        ax2.annotate("", xy=(tu, s1), xytext=(tu, s0), arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.0))
    if "tau_single" in sc:
        ax2.semilogy(sc["tau_single"], sc["sigma_single"], "D", mfc="none", color="#d62728", ms=8,
                     label=r"independent single-$\tau$ fit")
    for gate, lab in ((2e-2, r"roadmap gate zero-shot $2\times10^{-2}$"), (5e-3, r"roadmap gate adapted $5\times10^{-3}$")):
        ax2.axhline(gate, ls=":", color="#555", lw=1.0)
        ax2.text(sc["tau_fs"][0], gate * 1.08, lab, fontsize=7, color="#555")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"slope-zero modulus $\tau$")
    ax2.set_ylabel(r"held-out $\sigma$")
    ax2.set_title("QA-19b: Zero-shot generalization across the slope-zero curve")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(0.995, 0.07))

    # (c) predictor-corrector continuation scan
    tau_c = np.array([r["p"][0] for r in continuation])
    s_pred = np.array([r["sigma_pred"] for r in continuation])
    s_corr = np.array([r["sigma_corrected"] for r in continuation])
    pred_prev = np.array([r["predictor"] == "previous" for r in continuation])
    corrected = np.array([r["corrected"] for r in continuation])
    ax3.semilogy(tau_c, s_pred, "o-", color="#ff7f0e", lw=1.3, ms=5, label="predictor (best of amortized / previous)")
    ax3.semilogy(tau_c, s_corr, "-", color="#2ca02c", lw=2.0, label="after corrector")
    if corrected.any():
        ax3.scatter(tau_c[corrected], s_corr[corrected], marker="*", s=90, color="#2ca02c", zorder=4,
                    label="corrector fired (L-BFGS)")
    if pred_prev.any():
        ax3.scatter(tau_c[pred_prev], s_pred[pred_prev], marker="x", s=50, color="#9467bd", zorder=5,
                    label="previous-step weights won")
    ax3.set_xscale("log")
    ax3.set_xlabel(r"$\tau$ along continuation path")
    ax3.set_ylabel(r"held-out $\sigma$")
    ax3.set_title("QA-19c: Predictor-corrector moduli continuation")
    ax3.grid(alpha=0.3, which="both")
    ax3.legend(fontsize=7.5)

    # (d) slope-zero locus tracked by pseudo-arclength into the Kahler-cone wall
    tp = np.asarray(locus["t_path"])
    ax4.plot(tp[:, 0], tp[:, 1], "-", color="#1f77b4", lw=2.0, label=r"$t_1$ on $\mu_t(L_a)=0$ (pseudo-arclength)")
    ax4.plot(tp[:, 0], tp[:, 2], "-", color="#ff7f0e", lw=2.0, label=r"$t_2$ on $\mu_t(L_a)=0$")
    if "t_marks" in locus:
        tm = np.asarray(locus["t_marks"])
        ax4.plot(tm[:, 0], tm[:, 1], "s", color="#1f77b4", ms=5)
        ax4.plot(tm[:, 0], tm[:, 2], "s", color="#ff7f0e", ms=5, label="training anchors")
    wt = np.asarray(locus["wall_t"])
    ax4.plot([wt[0], wt[0]], [wt[1], wt[2]], "kX", ms=10,
             label=rf"Kahler-cone wall $t_0\to0$: $(t_1,t_2)\to({wt[1]:.3f},{wt[2]:.3f})$")
    ax4.set_xscale("log")
    ax4.set_xlabel(r"$t_0 = \tau$  (gauge $t_3 = 1$)")
    ax4.set_ylabel("Kahler parameters")
    ax4.set_title(r"QA-19d: Polystable locus tracked to the Kahler-cone wall")
    ax4.grid(alpha=0.3, which="both")
    ax4.legend(fontsize=7.5)
    return _save_fig(fig, output_path)


def plot_qa_phase7_pheno_scan(
    scan: dict[str, Any],
    lcs: dict[str, Any],
    flavor: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """QA-20: ``m_KK(tau)`` & ``sigma_i(Y(tau))`` bands with ``tau <-> 1/tau`` mirror, LCS check, flavor.

    ``scan`` keys: ``tau, m_hat, m_hat_err, Y_sv (P, h), Y_sv_err`` (+ optional ``m_hat_fs``).
    ``lcs``: output of :func:`calabio.metrics.moduli.dwork_lcs_asymptotics`.
    ``flavor`` keys: ``tau, theta12, mass_ratio_up, mass_ratio_down`` (+ optional ``sweet_spots``).
    """
    from calabio.metrics.moduli import lcs_kahler_potential_model

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.6), dpi=150)
    (ax1, ax2), (ax3, ax4) = axes
    tau = np.asarray(scan["tau"])

    # (a) KK scale with jackknife band + mirrored curve
    m, e = np.asarray(scan["m_hat"]), np.asarray(scan["m_hat_err"])
    ax1.fill_between(tau, m - e, m + e, color="#1f77b4", alpha=0.25, label=r"jackknife $\pm1\sigma$ band")
    ax1.plot(tau, m, "o-", color="#1f77b4", lw=1.8, ms=4.5, label=r"$\hat m_{KK}=\sqrt{\lambda_1}\,\mathrm{Vol}^{1/6}$ (amortized $g$)")
    ax1.plot(1.0 / tau, m, "--", color="#d62728", lw=1.4, label=r"mirror $\hat m_{KK}(1/\tau)$")
    if "m_hat_fs" in scan:
        ax1.plot(tau, scan["m_hat_fs"], ":", color="#7f7f7f", lw=1.4, label=r"$g_{FS}$ reference")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"$\tau$")
    ax1.set_ylabel(r"$\hat m_{KK}$  [units of $\mathrm{Vol}^{-1/6}$]")
    ax1.set_title(r"QA-20a: KK scale along slope-zero curve & $\tau\leftrightarrow1/\tau$")
    ax1.grid(alpha=0.3, which="both")
    ax1.legend(fontsize=7.5)

    # (b) physical Yukawa singular values with bands
    Y = np.asarray(scan["Y_sv"])
    Ye = np.asarray(scan["Y_sv_err"])
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for i in range(Y.shape[1]):
        c = cols[i % len(cols)]
        ax2.fill_between(tau, Y[:, i] - Ye[:, i], Y[:, i] + Ye[:, i], color=c, alpha=0.22)
        ax2.plot(tau, Y[:, i], "o-", color=c, lw=1.6, ms=3.8, label=rf"$\sigma_{i + 1}(Y)$")
        ax2.plot(1.0 / tau, Y[:, i], "--", color=c, lw=1.0, alpha=0.8)
    ax2.set_xscale("log")
    ax2.set_xlabel(r"$\tau$")
    ax2.set_ylabel(r"physical Yukawa singular values $\sigma_i(Y)$")
    ax2.set_title(r"QA-20b: Canonically normalized $Y_{IJK}(\tau)$ (dashed: mirror $1/\tau$)")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=7.5, ncol=2)

    # (c) LCS asymptotics of the Dwork quintic
    y = np.asarray(lcs["y"])
    F, Fe = np.asarray(lcs["F"]), np.asarray(lcs["F_err"])
    yy = np.linspace(y.min() * 0.95, y.max() * 1.03, 200)
    ax3.errorbar(y, F, yerr=Fe, fmt="o", color="k", ms=4.5, capsize=2, label=r"MC $|5\psi|^2\int|\Omega_\psi|^2$")
    ax3.plot(yy, lcs["C_full"] * lcs_kahler_potential_model(yy), "-", color="#2ca02c", lw=1.8,
             label=rf"$\frac{{4}}{{3}}\kappa y^3-\frac{{\zeta(3)\chi}}{{4\pi^3}}$  ($\chi^2$={lcs['chi2_full']:.1f}/{lcs['dof']})")
    ax3.plot(yy, lcs["C_pure_cubic"] * (20.0 / 3.0) * yy**3, "--", color="#d62728", lw=1.4,
             label=rf"pure $y^3$  ($\chi^2$={lcs['chi2_pure_cubic']:.0f}/{lcs['dof']})")
    ax3.set_xlabel(r"mirror coordinate $y=\frac{5}{2\pi}\log|5\psi|$")
    ax3.set_ylabel(r"$|5\psi|^2\,\mathrm{Vol}_\Omega(\psi)$")
    ax3.set_title(r"QA-20c: Dwork quintic LCS asymptotics incl. $\alpha'^3\,\zeta(3)\chi$")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=7.5, loc="upper left")
    ins = ax3.inset_axes([0.58, 0.08, 0.38, 0.3])
    ins.axhline(1.0, color="#555", lw=0.8)
    ins.plot(y, lcs["ratio_full"], "o-", color="#2ca02c", ms=3)
    ins.plot(y, lcs["ratio_pure_cubic"], "s--", color="#d62728", ms=3)
    ins.set_title("data / fit", fontsize=7)
    ins.tick_params(labelsize=6)

    # (d) flavor observables
    ft = np.asarray(flavor["tau"])
    ax4.plot(ft, np.degrees(flavor["theta12"]), "o-", color="#1f77b4", lw=1.6, ms=4, label=r"mixing angle $\theta_{12}$ [deg]")
    ax4.set_xscale("log")
    ax4.set_xlabel(r"$\tau$")
    ax4.set_ylabel(r"$\theta_{12}$ [deg]", color="#1f77b4")
    ax4b = ax4.twinx()
    ax4b.plot(ft, flavor["mass_ratio_up"], "s--", color="#ff7f0e", lw=1.3, ms=4, label=r"$m_1/m_2$ (up-type)")
    ax4b.plot(ft, flavor["mass_ratio_down"], "^--", color="#2ca02c", lw=1.3, ms=4, label=r"$m_1/m_2$ (down-type)")
    for sp in flavor.get("sweet_spots", []):
        ax4b.axvline(sp["p"], color="#9467bd", ls=":", lw=1.2)
    ax4b.set_ylabel("mass ratio")
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4b.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="best")
    ax4.set_title(r"QA-20d: Toy two-Higgs flavor observables from $Y_{IJK}(\tau)$")
    ax4.grid(alpha=0.3, which="both")
    return _save_fig(fig, output_path)
