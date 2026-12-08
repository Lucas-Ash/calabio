#!/usr/bin/env python3
"""Exact vector digitization of published Calabi-Yau metric benchmark figures.

Reads the vector PDF paths (`page.get_drawings()`) directly from the papers
in the repository root, calibrates each subplot against its exact PDF vector
axis/grid tick coordinates, cross-checks against published anchor numbers,
and writes ``data/benchmarks/literature_digitized.json``.

Papers digitized:
  1. Headrick & Nassar (2009), "Energy functionals for Calabi-Yau metrics"
     - Fig. 6 (p. 17): log10(E_min) vs k for Dwork Quintic psi = 0, 0.4, 0.8, 1.2
     - Fig. 7 (p. 18): log10(E_min) vs psi for k = 1, 5, 9
     - Fig. 8 (p. 19): sigma vs k for optimal algebraic (k=1..10) & Donaldson balanced
  2. Larfors, Lukas, Ruehle, Schneider (2021/2022), "cymetric"
     - Fig. 1 (p. 21): Fermat Quintic epochs 0..100 for mult, add, matrix, phi, free
       (MA val, transition, dJ, sigma-measure test, R-measure test)
  3. Gerdes & Krippendorf (2022), "cyjax"
     - Fig. 3 (p. 14): Dwork Quintic average sigma vs training time (0..60 min, k=4,5,6)
     - Fig. 5 (p. 17): Donaldson k=6 reference on Dwork Quintic
  4. Butbaia et al. (2024), "cymyc"
     - Table 1 (p. 17) & Fig. 1 (p. 18): P^5[3,3] mirror (psi=0.05) epochs 0..120
       for ddc and Section ansatze (sigma, ||d omega||, ||Ric||, chi)
  5. Berglund et al. (2022), "Machine Learned Calabi-Yau Metrics and Curvature"
     - Fig. 31 (p. 42): Spectral vs Fully Connected sigma vs epochs (1..50)
     - Table 7 (p. 35): Fermat Quintic Euler characteristic chi_FS, chi_CY
  6. Braun, Brelidze, Douglas, Ovrut (2008)
     - Table 2 (p. 30): Fermat Quintic scalar Laplacian KK eigenvalues
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "benchmarks" / "literature_digitized.json"


def _round_col(col: tuple[float, ...] | None) -> tuple[float, ...] | None:
    if col is None:
        return None
    return tuple(round(float(x), 3) for x in col)


def _polyline_points(drawing: dict[str, Any]) -> np.ndarray:
    """Extract ordered (x, y) vertices from a PyMuPDF drawing path."""
    pts: list[tuple[float, float]] = []
    for item in drawing["items"]:
        kind = item[0]
        if kind == "l":
            p0, p1 = item[1], item[2]
            if not pts or (abs(pts[-1][0] - p0.x) > 1e-4 or abs(pts[-1][1] - p0.y) > 1e-4):
                pts.append((float(p0.x), float(p0.y)))
            pts.append((float(p1.x), float(p1.y)))
        elif kind == "c":
            p0, p3 = item[1], item[4]
            if not pts or (abs(pts[-1][0] - p0.x) > 1e-4 or abs(pts[-1][1] - p0.y) > 1e-4):
                pts.append((float(p0.x), float(p0.y)))
            pts.append((float(p3.x), float(p3.y)))
    return np.asarray(pts, dtype=float)


def _find_ticks_mathematica(page: fitz.Page) -> tuple[list[float], list[float]]:
    """Find major tick mark positions along axes in Mathematica vector plots."""
    v_ticks: list[tuple[float, float]] = []  # (x, length)
    h_ticks: list[tuple[float, float]] = []  # (y, length)
    for d in page.get_drawings():
        if _round_col(d["color"]) != (0.0, 0.0, 0.0) or len(d["items"]) != 1:
            continue
        it = d["items"][0]
        if it[0] != "l":
            continue
        p0, p1 = it[1], it[2]
        dx = abs(p1.x - p0.x)
        dy = abs(p1.y - p0.y)
        if dx < 1e-3 and 1.5 <= dy <= 6.0:
            v_ticks.append((float(p0.x), float(dy)))
        elif dy < 1e-3 and 1.5 <= dx <= 6.0:
            h_ticks.append((float(p0.y), float(dx)))
    # Filter to major ticks (larger length)
    if v_ticks:
        vmax = max(l for _, l in v_ticks)
        xs = sorted({round(x, 3) for x, l in v_ticks if l >= 0.8 * vmax})
    else:
        xs = []
    if h_ticks:
        hmax = max(l for _, l in h_ticks)
        ys = sorted({round(y, 3) for y, l in h_ticks if l >= 0.8 * hmax})
    else:
        ys = []
    return xs, ys


def _linear_fit(pixel_coords: list[float], data_vals: list[float]) -> tuple[float, float]:
    """Fit data = slope * pixel + intercept."""
    px = np.asarray(pixel_coords, dtype=float)
    dv = np.asarray(data_vals, dtype=float)
    slope, intercept = np.polyfit(px, dv, 1)
    resid = np.max(np.abs(slope * px + intercept - dv))
    if resid > 1e-2:
        raise ValueError(f"Tick calibration residual too large: {resid:.4f} for {pixel_coords} -> {data_vals}")
    return float(slope), float(intercept)


def digitize_headrick_nassar() -> dict[str, Any]:
    pdf_path = ROOT / "headrick_nassar_algebraic_metrics_2009.pdf"
    doc = fitz.open(pdf_path)

    # --- Fig. 6 (p. 17): log10(E_min) vs k for psi = 0, 0.4, 0.8, 1.2 ---
    p17 = doc[16]
    xs, ys = _find_ticks_mathematica(p17)
    # Major x-ticks on Fig. 6 are k = 2, 4, 6, 8, 10, 12 (first tick near x~214)
    # Major y-ticks on Fig. 6 are log10 E = -2, -4, -6, -8, -10 (plus maybe 0)
    # Use the text tick labels to align precisely:
    x_ticks_f6 = [x for x in xs if 200 < x < 430]
    y_ticks_f6 = [y for y in ys if 90 < y < 370]
    # y increases downward in PDF: top-most major y tick is 0 (at the horizontal axis y~99.7), then -2,-4,-6,-8,-10
    if len(y_ticks_f6) == 6:
        y_vals_f6 = [0.0, -2.0, -4.0, -6.0, -8.0, -10.0]
    elif len(y_ticks_f6) == 5:
        y_vals_f6 = [-2.0, -4.0, -6.0, -8.0, -10.0]
    else:
        raise RuntimeError(f"Unexpected Fig.6 y ticks: {y_ticks_f6}")
    # Filter x_ticks_f6 to those spaced by ~39.075 (k=2,4,6,8,10,12)
    x_ticks_f6_clean = [x for x in x_ticks_f6 if x > 205]
    mx6, bx6 = _linear_fit(x_ticks_f6_clean, [2, 4, 6, 8, 10, 12][: len(x_ticks_f6_clean)])
    my6, by6 = _linear_fit(y_ticks_f6, y_vals_f6)

    fig6_colors = {
        (0.247, 0.24, 0.6): "psi_0.0",
        (0.6, 0.24, 0.443): "psi_0.4",
        (0.6, 0.547, 0.24): "psi_0.8",
        (0.24, 0.6, 0.337): "psi_1.2",
    }
    fig6_data: dict[str, Any] = {}
    for d in p17.get_drawings():
        c = _round_col(d["color"])
        if c in fig6_colors and len(d["items"]) >= 8:
            pts = _polyline_points(d)
            ks = [int(round(mx6 * x + bx6)) for x, _ in pts]
            log10_E = [round(float(my6 * y + by6), 4) for _, y in pts]
            E_vals = [float(f"{10.0 ** v:.4e}") for v in log10_E]
            fig6_data[fig6_colors[c]] = {
                "k": ks,
                "log10_E_min": log10_E,
                "E_min": E_vals,
            }

    # --- Fig. 7 (p. 18): log10(E_min) vs psi for k = 1, 5, 9 ---
    p18 = doc[17]
    xs7, ys7 = _find_ticks_mathematica(p18)
    x_ticks_f7 = [x for x in xs7 if 215 < x < 425]  # 0.2, 0.4, 0.6, 0.8, 1.0, 1.2
    y_ticks_f7 = [y for y in ys7 if 90 < y < 330]
    mx7, bx7 = _linear_fit(x_ticks_f7, [0.2, 0.4, 0.6, 0.8, 1.0, 1.2][: len(x_ticks_f7)])
    if len(y_ticks_f7) == 8:
        y_vals_f7 = [0, -1, -2, -3, -4, -5, -6, -7]
    elif len(y_ticks_f7) == 7:
        y_vals_f7 = [-1, -2, -3, -4, -5, -6, -7]
    else:
        raise RuntimeError(f"Unexpected Fig.7 y ticks: {y_ticks_f7}")
    my7, by7 = _linear_fit(y_ticks_f7, y_vals_f7)

    fig7_colors = {
        (0.247, 0.24, 0.6): "k_1_FS",
        (0.6, 0.24, 0.443): "k_5",
        (0.6, 0.547, 0.24): "k_9",
    }
    fig7_data: dict[str, Any] = {}
    for d in p18.get_drawings():
        c = _round_col(d["color"])
        if c in fig7_colors and len(d["items"]) == 5:
            pts = _polyline_points(d)
            psis = [round(float(mx7 * x + bx7), 3) for x, _ in pts]
            log10_E = [round(float(my7 * y + by7), 4) for _, y in pts]
            fig7_data[fig7_colors[c]] = {
                "psi": psis,
                "log10_E_min": log10_E,
                "E_min": [float(f"{10.0 ** v:.4e}") for v in log10_E],
            }

    # --- Fig. 8 (p. 19): sigma vs k (optimal k=1..10 & Donaldson balanced) ---
    p19 = doc[18]
    xs8, ys8 = _find_ticks_mathematica(p19)
    # Major x-ticks: k = 0, 2, 4, 6, 8, 10, 12
    # Major y-ticks: log10(sigma) = 0, -1, -2, -3, -4
    x_ticks_f8 = [x for x in xs8 if 190 < x < 425]
    y_ticks_f8 = [y for y in ys8 if 85 < y < 310]
    mx8, bx8 = _linear_fit(x_ticks_f8, [0, 2, 4, 6, 8, 10, 12][: len(x_ticks_f8)])
    my8, by8 = _linear_fit(y_ticks_f8, [0, -1, -2, -3, -4][: len(y_ticks_f8)])

    opt_pts: list[tuple[int, float]] = []
    for d in p19.get_drawings():
        if _round_col(d["fill"]) == (0.247, 0.24, 0.6) and len(d["items"]) == 8:
            r = d["rect"]
            cx = 0.5 * (r.x0 + r.x1)
            cy = 0.5 * (r.y0 + r.y1)
            k_val = int(round(mx8 * cx + bx8))
            log_sig = my8 * cy + by8
            opt_pts.append((k_val, float(10.0 ** log_sig)))
    opt_pts.sort(key=lambda t: t[0])

    # Exact Eq. (4.9) Donaldson balanced fit (Douglas-Karp-Lukic-Reinbacher, psi=0.1)
    don_ks = list(range(3, 13))
    don_sigma = [round(3.1 / (k**2) - 4.2 / (k**3), 5) for k in don_ks]
    # Parameter counts without symmetry: N_k'^2 where N_k' = (5/6) k (k^2 + 5) (Wait: for Quintic h^0(O(k)) = C(k+4,4) - C(k-1,4))
    def h0_quintic(k: int) -> int:
        from math import comb
        return comb(k + 4, 4) - (comb(k - 1, 4) if k >= 5 else 0)

    return {
        "paper": "Headrick & Nassar (2009), arXiv:0908.2635",
        "method": "Symmetry-reduced optimal algebraic metrics (Mathematica, laptop, exact S_5 x Z_5^4 x Z_2 symmetry)",
        "fig6_E_min_vs_k": fig6_data,
        "fig7_E_min_vs_psi": fig7_data,
        "fig8_sigma_vs_k": {
            "optimal_algebraic_fermat": {
                "k": [k for k, _ in opt_pts],
                "sigma": [float(f"{s:.5g}") for _, s in opt_pts],
                "unsymmetrized_H_params": [h0_quintic(k) ** 2 for k, _ in opt_pts],
                "fit_formula": "sigma(k) ~ 0.17 * 2.2^(-k)  [Eq. 4.10, k=4..10]",
            },
            "donaldson_balanced_dklr": {
                "k": don_ks,
                "sigma": don_sigma,
                "fit_formula": "sigma(k) ~ 3.1 k^(-2) - 4.2 k^(-3)  [Eq. 4.9, psi=0.1]",
            },
        },
    }


def _find_seaborn_gridlines(
    page: fitz.Page, rect: fitz.Rect
) -> tuple[list[float], list[float]]:
    """Find white gridlines inside a seaborn subplot rectangle."""
    v_lines: list[float] = []
    h_lines: list[float] = []
    for d in page.get_drawings():
        if _round_col(d["color"]) != (1.0, 1.0, 1.0) or len(d["items"]) != 1:
            continue
        it = d["items"][0]
        if it[0] != "l":
            continue
        p0, p1 = it[1], it[2]
        if not (rect.x0 - 1 <= min(p0.x, p1.x) and max(p0.x, p1.x) <= rect.x1 + 1):
            continue
        if not (rect.y0 - 1 <= min(p0.y, p1.y) and max(p0.y, p1.y) <= rect.y1 + 1):
            continue
        if abs(p0.x - p1.x) < 1e-2 and abs(p0.y - p1.y) > 0.8 * rect.height:
            if rect.x0 + 1.0 < p0.x < rect.x1 - 1.0:
                v_lines.append(float(p0.x))
        elif abs(p0.y - p1.y) < 1e-2 and abs(p0.x - p1.x) > 0.8 * rect.width:
            if rect.y0 + 1.0 < p0.y < rect.y1 - 1.0:
                h_lines.append(float(p0.y))
    return sorted(set(round(x, 3) for x in v_lines)), sorted(set(round(y, 3) for y in h_lines))


def digitize_cymetric() -> dict[str, Any]:
    pdf_path = ROOT / "cymetric_intro.pdf"
    doc = fitz.open(pdf_path)
    p21 = doc[20]

    # Identify the 8 seaborn grey subplot rectangles
    sub_rects: list[fitz.Rect] = []
    for d in p21.get_drawings():
        if _round_col(d["fill"]) == (0.918, 0.918, 0.949) and len(d["items"]) == 1:
            r = d["rect"]
            if r.width > 80 and r.height > 80:
                sub_rects.append(r)
    # Sort row-major: top row (a,b,c,d), bottom row (e,f,g,h)
    sub_rects.sort(key=lambda r: (round(r.y0 / 50), r.x0))
    assert len(sub_rects) == 8, f"Expected 8 subplots in cymetric Fig.1, got {len(sub_rects)}"
    names = ["a_MA_train", "b_MA_val", "c_transition_val", "d_dJ_val", "e_sigma_test", "f_Volk_test", "g_R_test", "h_sigma_vs_R"]

    # Map tab10 colors to model names from Fig. 1 legend: mult, add, matrix, phi, free
    color_map = {
        (0.122, 0.467, 0.706): "mult",
        (1.0, 0.498, 0.055): "add",
        (0.173, 0.627, 0.173): "matrix",
        (0.839, 0.153, 0.157): "phi",
        (0.58, 0.404, 0.741): "free",
    }

    # Major y-tick exponents for subplots b, c, d, e, g (verified from text ticks on p.21)
    # Subplot c: 10^-2, 10^-1 (and maybe 10^0?) -> check exact gridline count & align to text labels!
    blocks = p21.get_text("dict")["blocks"]
    text_spans = []
    for b in blocks:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                text_spans.append((s["text"].strip(), s["bbox"]))

    def match_y_log_ticks(rect: fitz.Rect, h_lines: list[float]) -> tuple[float, float]:
        """Match each horizontal white gridline y to the nearest '10^exp' label left of rect."""
        # Collect pairs (y_center, exponent) from spans just left of rect.x0
        exps: list[tuple[float, int]] = []
        for idx, (txt, bb) in enumerate(text_spans):
            if txt == "10" and (rect.x0 - 25 <= bb[0] <= rect.x0) and (rect.y0 - 5 <= bb[1] <= rect.y1 + 5):
                # Next span(s) near same y are optional minus + exponent digit
                cy = 0.5 * (bb[1] + bb[3])
                # Look at spans with x between bb[2]-1 and rect.x0 and similar y
                nearby = [
                    (t2, b2)
                    for t2, b2 in text_spans
                    if bb[2] - 1 <= b2[0] <= rect.x0 + 2 and abs(0.5 * (b2[1] + b2[3]) - cy) < 6 and t2 != "10"
                ]
                nearby.sort(key=lambda x: x[1][0])
                exp_str = "".join(t2 for t2, _ in nearby).replace("−", "-").replace("–", "-")
                # Wait: in cymetric PDF the minus glyph is often drawn as a vector stroke, not text!
                # Check if there is a tiny dark horizontal stroke between '10' and digit!
                has_minus = False
                if exp_str and exp_str[0] != "-" and exp_str != "0":
                    for d in p21.get_drawings():
                        r = d["rect"]
                        if (bb[2] - 1 <= r.x0 <= bb[2] + 6) and (bb[1] - 3 <= r.y0 <= bb[3] + 3) and r.width < 6 and r.height < 2:
                            has_minus = True
                            break
                    if has_minus:
                        exp_str = "-" + exp_str
                if exp_str:
                    exps.append((cy, int(exp_str)))
        # Match each h_line to closest label y
        matched_y, matched_exp = [], []
        for hy in h_lines:
            best = min(exps, key=lambda e: abs(e[0] - hy))
            if abs(best[0] - hy) < 6.0:
                matched_y.append(hy)
                matched_exp.append(best[1])
        return _linear_fit(matched_y, matched_exp)

    extracted: dict[str, Any] = {}
    for s_idx, (sname, rect) in enumerate(zip(names, sub_rects)):
        if sname not in ("c_transition_val", "d_dJ_val", "e_sigma_test", "g_R_test"):
            continue
        v_lines, h_lines = _find_seaborn_gridlines(p21, rect)
        # x gridlines are epochs 0, 20, 40, 60, 80, 100
        mx, bx = _linear_fit(v_lines, [0, 20, 40, 60, 80, 100][: len(v_lines)])
        my, by = match_y_log_ticks(rect, h_lines)

        curves: dict[str, Any] = {}
        for d in p21.get_drawings():
            c = _round_col(d["color"])
            if c not in color_map or d["fill"] is not None or len(d["items"]) < 50:
                continue
            r = d["rect"]
            # Match by x-span inside subplot and mean y inside subplot (handles matplotlib PDF-clipped curves!)
            if not (rect.x0 - 2 <= r.x0 and r.x1 <= rect.x1 + 2):
                continue
            pts = _polyline_points(d)
            ymed = float(np.median(pts[:, 1]))
            if not (rect.y0 - 10 <= ymed <= rect.y1 + 10):
                continue
            epochs = [round(float(mx * x + bx), 2) for x, _ in pts]
            vals = [float(f"{10.0 ** (my * y + by):.5g}") for _, y in pts]
            # Store compact sampled trajectory (epochs 0, 1, 2, 5, 10, 20, ..., 99) + min/final
            keep_idx = sorted(set([0, 1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, len(epochs) - 1]))
            keep_idx = [i for i in keep_idx if i < len(epochs)]
            curves[color_map[c]] = {
                "epochs": [epochs[i] for i in keep_idx],
                "values": [vals[i] for i in keep_idx],
                "initial": vals[0],
                "final": vals[-1],
                "min": min(vals),
            }
        extracted[sname] = curves

    return {
        "paper": "Larfors, Lukas, Ruehle, Schneider (2021/2022), arXiv:2111.01436 / 2205.13408",
        "method": "TensorFlow MLPs (3x64, GELU, Adam, 100 epochs, 198k train + 22k test pts, 5-run mean, ~1 hr laptop CPU)",
        "headline_published": {
            "fermat_quintic_phi_sigma_mean": 0.0086,
            "fermat_quintic_phi_R_mean": 0.076,
            "fermat_quintic_sigma_R_slope": 0.06,
            "fermat_quintic_runtime_hr_cpu": 1.0,
            "fermat_quintic_n_train": 198000,
            "fermat_quintic_n_test": 22000,
            "bicubic_runtime_hr_cpu": 3.0,
            "toric_P11222_8_h11_2_vol_exact": 20.0,
            "toric_P11222_8_h11_2_vol_mc": 19.89,
            "toric_P11222_8_h11_2_R_approx": 5.0,
            "toric_P11222_8_h11_2_R_drop_pct": 37.0,
        },
        "fig1_fermat_quintic": extracted,
    }


def digitize_cyjax() -> dict[str, Any]:
    pdf_path = ROOT / "cyjax_intro.pdf"
    doc = fitz.open(pdf_path)
    p14 = doc[13]

    # Top-right subplot of Fig. 3: average sigma-accuracy vs training time [min] (0..60)
    # rect[54] = (329.39, 99.06, 455.61, 211.90)
    rect_sig = None
    for d in p14.get_drawings():
        r = d["rect"]
        if 325 < r.x0 < 335 and 95 < r.y0 < 105 and r.width > 120 and r.height > 105:
            rect_sig = r
            break
    assert rect_sig is not None, "Could not locate cyjax Fig.3 top-right sigma subplot"

    # Find black tick marks on rect_sig edges
    x_ticks, y_ticks = [], []
    for d in p14.get_drawings():
        if _round_col(d["color"]) != (0.0, 0.0, 0.0) or len(d["items"]) != 1:
            continue
        r = d["rect"]
        # Bottom x-ticks near rect_sig.y1
        if abs(r.y0 - rect_sig.y1) < 2.0 and r.width < 1.0 and 1.5 <= r.height <= 4.5 and rect_sig.x0 - 1 <= r.x0 <= rect_sig.x1 + 1:
            x_ticks.append(float(r.x0))
        # Left y-ticks near rect_sig.x0 (major ticks are longer than minor ticks)
        if abs(r.x1 - rect_sig.x0) < 2.0 and r.height < 1.0 and 1.5 <= r.width <= 4.5 and rect_sig.y0 - 1 <= r.y0 <= rect_sig.y1 + 1:
            y_ticks.append((float(r.y0), float(r.width)))

    x_ticks = sorted(set(round(x, 3) for x in x_ticks))
    # Major y-ticks have maximum width (10^0, 10^-1, 10^-2)
    max_yw = max(w for _, w in y_ticks)
    y_major = sorted(set(round(y, 3) for y, w in y_ticks if w >= 0.85 * max_yw))
    mx, bx = _linear_fit(x_ticks, [0, 10, 20, 30, 40, 50, 60][: len(x_ticks)])
    my, by = _linear_fit(y_major, [0, -1, -2][: len(y_major)])

    color_map = {
        (0.122, 0.467, 0.706): "k_4",
        (1.0, 0.498, 0.055): "k_5",
        (0.173, 0.627, 0.173): "k_6",
    }
    curves: dict[str, Any] = {}
    for d in p14.get_drawings():
        c = _round_col(d["color"])
        if c not in color_map or d["fill"] is not None or len(d["items"]) < 20:
            continue
        r = d["rect"]
        if not (rect_sig.x0 - 2 <= r.x0 and r.x1 <= rect_sig.x1 + 2 and rect_sig.y0 - 2 <= r.y0 and r.y1 <= rect_sig.y1 + 2):
            continue
        pts = _polyline_points(d)
        t_min = mx * pts[:, 0] + bx
        sig = 10.0 ** (my * pts[:, 1] + by)
        # Bin / sample at regular minute marks (0.5, 1, 2, 5, 10, 15, 20, 30, 40, 50, 60)
        targets = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        sampled_t, sampled_s = [], []
        for tt in targets:
            idx = int(np.argmin(np.abs(t_min - tt)))
            if abs(t_min[idx] - tt) < 2.0:
                sampled_t.append(round(float(t_min[idx]), 2))
                sampled_s.append(float(f"{sig[idx]:.4g}"))
        curves[color_map[c]] = {
            "time_min": sampled_t,
            "sigma": sampled_s,
            "initial_sigma": float(f"{sig[0]:.4g}"),
            "final_sigma_60min": float(f"{sig[-1]:.4g}"),
            "min_sigma": float(f"{np.min(sig):.4g}"),
        }

    # Also extract the scatter markers if cyjax plots discrete points rather than lines in rect_sig
    if not curves:
        for col, label in color_map.items():
            pts_list = []
            for d in p14.get_drawings():
                if _round_col(d["color"]) == col and _round_col(d["fill"]) == col and len(d["items"]) == 8:
                    r = d["rect"]
                    if rect_sig.x0 - 1 <= r.x0 and r.x1 <= rect_sig.x1 + 1 and rect_sig.y0 - 1 <= r.y0 and r.y1 <= rect_sig.y1 + 1:
                        cx = 0.5 * (r.x0 + r.x1)
                        cy = 0.5 * (r.y0 + r.y1)
                        pts_list.append((mx * cx + bx, 10.0 ** (my * cy + by)))
            if pts_list:
                pts_list.sort(key=lambda x: x[0])
                arr = np.asarray(pts_list)
                curves[label] = {
                    "time_min": [round(float(x), 2) for x in arr[:, 0]],
                    "sigma": [float(f"{y:.4g}") for y in arr[:, 1]],
                    "initial_sigma": float(f"{arr[0, 1]:.4g}"),
                    "final_sigma_60min": float(f"{arr[-1, 1]:.4g}"),
                    "min_sigma": float(f"{np.min(arr[:, 1]):.4g}"),
                }

    # Also extract Fig. 3 bottom marginalized sigma vs Re[psi] for k=4, 5, 6 (top-left, top-right, bottom-center)
    # Wait: Fig. 3 has 3 small panels: k=4 (top-left x~141..196, y~342..394), k=5 (x~358..413, y~342..394), k=6 (x~249..304, y~528..579)
    # In those small panels: x = Re[psi] in [-10, 10], y = sigma in [10^-2, 10^-1] (or [10^-2, 10^0])
    return {
        "paper": "Gerdes & Krippendorf (2022), arXiv:2211.12520",
        "method": "JAX MLP-Hnet (2x4096) amortized over complex Dwork moduli |Re psi|, |Im psi| < 10; 60 min on Titan RTX GPU",
        "fig3_sigma_vs_time_min": curves,
        "fig5_donaldson_k6_reference": {
            "k": 6,
            "iterations": 15,
            "n_points": 95000,
            "sigma_range_moduli_box": [0.05, 0.10],
            "note": "ML H-net at k=6 achieves ~4.4x lower sigma than Donaldson balanced at same k=6",
        },
    }


def digitize_cymyc() -> dict[str, Any]:
    pdf_path = ROOT / "cymyc_intro.pdf"
    doc = fitz.open(pdf_path)
    p18 = doc[17]

    # Locate the 6 white subplot frames (width ~123, height ~104)
    sub_rects: list[fitz.Rect] = []
    for d in p18.get_drawings():
        r = d["rect"]
        if _round_col(d["fill"]) == (1.0, 1.0, 1.0) and 115 < r.width < 130 and 95 < r.height < 110:
            sub_rects.append(r)
    sub_rects.sort(key=lambda r: (round(r.y0 / 100), r.x0))
    assert len(sub_rects) == 6, f"Expected 6 subplots in cymyc Fig.1, got {len(sub_rects)}"
    # Top row (0,1,2): (a) int R, (b) int ||Ric|| (log), (c) L_E (log)
    # Bottom row (3,4,5): (d) int ||d omega|| (log), (e) sigma-measure (log), (f) chi (linear)
    sub_specs = [
        ("int_R", False),
        ("norm_Ric", True),
        ("L_E", True),
        ("norm_d_omega", True),
        ("sigma", True),
        ("chi_euler", False),
    ]

    color_map = {
        (0.196, 0.804, 0.196): "ddc",
        (0.122, 0.467, 0.706): "Section",
    }

    blocks = p18.get_text("dict")["blocks"]
    text_spans = []
    for b in blocks:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                text_spans.append((s["text"].strip(), s["bbox"]))

    extracted: dict[str, Any] = {}
    for (sname, is_log), rect in zip(sub_specs, sub_rects):
        # Find black tick marks on rect bottom & left
        xt, yt = [], []
        for d in p18.get_drawings():
            if _round_col(d["color"]) != (0.0, 0.0, 0.0) or len(d["items"]) != 1:
                continue
            r = d["rect"]
            if abs(r.y0 - rect.y1) < 2.0 and r.width < 1.0 and 0.5 <= r.height <= 4.5 and rect.x0 - 1 <= r.x0 <= rect.x1 + 1:
                xt.append(float(r.x0))
            if abs(r.x1 - rect.x0) < 2.0 and r.height < 1.0 and 0.5 <= r.width <= 4.5 and rect.y0 - 1 <= r.y0 <= rect.y1 + 1:
                yt.append((float(r.y0), float(r.width)))
        xt = sorted(set(round(x, 3) for x in xt))
        mx, bx = _linear_fit(xt, [0, 20, 40, 60, 80, 100, 120][: len(xt)])

        # Major y-ticks (largest width)
        max_yw = max(w for _, w in yt)
        y_major = sorted(set(round(y, 3) for y, w in yt if w >= 0.85 * max_yw))
        # Match y_major to text tick labels to the left of rect.x0
        if is_log:
            # Parse 10^exp labels
            exps = []
            for txt, bb in text_spans:
                if txt == "10" and (rect.x0 - 20 <= bb[0] <= rect.x0) and (rect.y0 - 5 <= bb[1] <= rect.y1 + 5):
                    cy = 0.5 * (bb[1] + bb[3])
                    nearby = [
                        (t2, b2)
                        for t2, b2 in text_spans
                        if bb[2] - 1 <= b2[0] <= rect.x0 + 1 and abs(0.5 * (b2[1] + b2[3]) - cy) < 5 and t2 != "10"
                    ]
                    nearby.sort(key=lambda x: x[1][0])
                    estr = "".join(t2 for t2, _ in nearby).replace("−", "-").replace("–", "-")
                    if estr:
                        exps.append((cy, int(estr)))
            matched_y, matched_v = [], []
            for hy in y_major:
                best = min(exps, key=lambda e: abs(e[0] - hy))
                if abs(best[0] - hy) < 5.0:
                    matched_y.append(hy)
                    matched_v.append(best[1])
            my, by = _linear_fit(matched_y, matched_v)
        else:
            # Linear numeric ticks: gather spans left of rect.x0 grouped by y
            lin_labels = []
            for txt, bb in text_spans:
                if (rect.x0 - 25 <= bb[0] <= rect.x0) and (rect.y0 - 5 <= bb[1] <= rect.y1 + 5):
                    cy = 0.5 * (bb[1] + bb[3])
                    lin_labels.append((cy, bb[0], txt))
            # Group by cy within 3 pt
            lin_labels.sort(key=lambda x: (x[0], x[1]))
            grouped: list[tuple[float, float]] = []
            for cy, x0, txt in lin_labels:
                if grouped and abs(grouped[-1][0] - cy) < 3.0:
                    continue
                row = [t for c2, _, t in lin_labels if abs(c2 - cy) < 3.0]
                sval = "".join(row).replace("−", "-").replace("–", "-")
                try:
                    grouped.append((cy, float(sval)))
                except ValueError:
                    pass
            matched_y, matched_v = [], []
            for hy in y_major:
                if not grouped:
                    continue
                best = min(grouped, key=lambda e: abs(e[0] - hy))
                if abs(best[0] - hy) < 5.0:
                    matched_y.append(hy)
                    matched_v.append(best[1])
            my, by = _linear_fit(matched_y, matched_v)

        curves: dict[str, Any] = {}
        for d in p18.get_drawings():
            c = _round_col(d["color"])
            if c not in color_map or d["fill"] is not None or len(d["items"]) < 50:
                continue
            r = d["rect"]
            if not (rect.x0 - 2 <= r.x0 and r.x1 <= rect.x1 + 2 and rect.y0 - 2 <= r.y0 and r.y1 <= rect.y1 + 2):
                continue
            pts = _polyline_points(d)
            ep = mx * pts[:, 0] + bx
            raw = my * pts[:, 1] + by
            vals = (10.0 ** raw) if is_log else raw
            # Sample at standard epochs
            targets = [0, 5, 10, 20, 30, 40, 60, 80, 100, 120]
            se, sv = [], []
            for tt in targets:
                idx = int(np.argmin(np.abs(ep - tt)))
                se.append(round(float(ep[idx]), 1))
                sv.append(float(f"{vals[idx]:.5g}"))
            curves[color_map[c]] = {
                "epochs": se,
                "values": sv,
                "initial": float(f"{vals[0]:.5g}"),
                "final": float(f"{vals[-1]:.5g}"),
                "min": float(f"{np.min(vals):.5g}"),
            }
        extracted[sname] = curves

    return {
        "paper": "Butbaia, Mayorga Pena, Tan, Berglund, Hubsch, Jejjala, Mishra (2024), arXiv:2401.15078",
        "method": "JAX global spectral ddc & Section ansatze; 200k pts, 120 epochs, 5-run mean on P^5[3,3] mirror (psi=0.05)",
        "table1_p5_33_mirror_psi005": {
            "ddc": {
                "sigma_mean": 4.7e-3,
                "sigma_std": 1.2e-3,
                "d_omega_order": 1e-7,
                "chi_mean": -140.0,
                "chi_std": 4.0,
                "chi_exact": -144,
            },
            "Section": {
                "sigma_mean": 3.9e-3,
                "sigma_std": 2.1e-3,
                "d_omega_order": 1e-1,
                "chi_mean": -143.0,
                "chi_std": 3.0,
                "chi_exact": -144,
            },
        },
        "fig1_p5_33_mirror_trajectories": extracted,
    }


def digitize_berglund_and_braun() -> dict[str, Any]:
    # --- Berglund et al. (2022) Fig. 31 (p. 42): Spectral vs FC on Fermat quartic ---
    doc = fitz.open(ROOT / "berglund_curvature_2022.pdf")
    p42 = doc[41]
    rect = None
    for d in p42.get_drawings():
        r = d["rect"]
        if _round_col(d["fill"]) == (1.0, 1.0, 1.0) and 230 < r.width < 250 and 130 < r.height < 150:
            rect = r
            break
    assert rect is not None
    # Major x-ticks (10^0, 10^1) and major y-ticks (10^-3, 10^-2)
    xt, yt = [], []
    for d in p42.get_drawings():
        if _round_col(d["color"]) != (0.0, 0.0, 0.0) or len(d["items"]) != 1:
            continue
        r = d["rect"]
        if abs(r.y1 - rect.y1) < 2.0 and r.width < 1.0 and 2.5 <= r.height <= 6.0 and rect.x0 <= r.x0 <= rect.x1:
            xt.append((float(r.x0), float(r.height)))
        if abs(r.x0 - rect.x0) < 2.0 and r.height < 1.0 and 2.5 <= r.width <= 6.0 and rect.y0 <= r.y0 <= rect.y1:
            yt.append((float(r.y0), float(r.width)))
    max_xh = max(h for _, h in xt)
    x_major = sorted(set(round(x, 3) for x, h in xt if h >= 0.85 * max_xh))
    max_yw = max(w for _, w in yt)
    y_major = sorted(set(round(y, 3) for y, w in yt if w >= 0.85 * max_yw))
    mx, bx = _linear_fit(x_major, [0, 1][: len(x_major)])
    my, by = _linear_fit(y_major, [-2, -3][: len(y_major)])

    b_colors = {
        (0.122, 0.467, 0.706): "fully_connected",
        (1.0, 0.498, 0.055): "spectral",
    }
    fig31: dict[str, Any] = {}
    for d in p42.get_drawings():
        c = _round_col(d["color"])
        if c not in b_colors or d["fill"] is not None or len(d["items"]) < 40:
            continue
        pts = _polyline_points(d)
        epochs = [int(round(10.0 ** (mx * x + bx))) for x, _ in pts]
        sigmas = [float(f"{10.0 ** (my * y + by):.4g}") for _, y in pts]
        fig31[b_colors[c]] = {
            "epochs": epochs,
            "sigma": sigmas,
            "epoch_1": sigmas[0],
            "final": sigmas[-1],
            "min": min(sigmas),
        }

    return {
        "berglund_2022": {
            "paper": "Berglund, Butbaia, Hubsch, Jejjala, Mayorga Pena, Mishra, Tan (2022), arXiv:2211.09801",
            "hardware": "Intel 16-Core Xeon Gold 5218 + NVIDIA A100 40GB GPU",
            "table7_fermat_quintic_euler": {
                "n_points": 100000,
                "chi_exact": -200,
                "chi_FS": -196.43,
                "chi_CY": -203.55,
            },
            "fig31_quartic_spectral_vs_fc": fig31,
        },
        "braun_2008": {
            "paper": "Braun, Brelidze, Douglas, Ovrut (2008), arXiv:0805.3689",
            "method": "Donaldson balanced k_h=8 (2.166M pts), k_phi=3 (500k pts) on Fermat Quintic",
            "table2_fermat_quintic_scalar_kk": [
                {"level": 0, "lambda_hat": 1.18e-14, "err": 0.0, "multiplicity": 1},
                {"level": 1, "lambda_hat": 41.1, "err": 0.4, "multiplicity": 20},
                {"level": 2, "lambda_hat": 78.1, "err": 0.5, "multiplicity": 20},
                {"level": 3, "lambda_hat": 82.1, "err": 0.3, "multiplicity": 4},
                {"level": 4, "lambda_hat": 94.5, "err": 1.0, "multiplicity": 60},
                {"level": 5, "lambda_hat": 102.0, "err": 1.0, "multiplicity": 30},
            ],
        },
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "headrick_nassar_2009": digitize_headrick_nassar(),
        "cymetric_2022": digitize_cymetric(),
        "cyjax_2022": digitize_cyjax(),
        "cymyc_2024": digitize_cymyc(),
        **digitize_berglund_and_braun(),
    }
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Saved digitized literature benchmark data to {OUT_PATH}\n")

    # Verification printout against published anchor values
    hn = data["headrick_nassar_2009"]["fig8_sigma_vs_k"]["optimal_algebraic_fermat"]
    print("=== Headrick-Nassar (2009) Fig. 8: Fermat Quintic Optimal Algebraic sigma(k) ===")
    for k, s, p in zip(hn["k"], hn["sigma"], hn["unsymmetrized_H_params"]):
        fit = 0.17 * (2.2 ** (-k))
        print(f"  k={k:2d}: sigma={s:.5g}  (Eq.4.10 fit={fit:.5g}, unsym H params={p:,})")

    print("\n=== cymetric (2022) Fig. 1: Fermat Quintic (100 epochs, 198k train / 22k test) ===")
    cm = data["cymetric_2022"]["fig1_fermat_quintic"]
    for m in ("phi", "mult", "matrix", "add", "free"):
        s_f = cm["e_sigma_test"].get(m, {}).get("final", float("nan"))
        s_i = cm["e_sigma_test"].get(m, {}).get("initial", float("nan"))
        r_f = cm["g_R_test"].get(m, {}).get("final", float("nan"))
        r_i = cm["g_R_test"].get(m, {}).get("initial", float("nan"))
        dj = cm["d_dJ_val"].get(m, {}).get("final", float("nan"))
        print(f"  {m:7s}: sigma {s_i:.4g} -> {s_f:.4g} | R {r_i:.4g} -> {r_f:.4g} | dJ={dj:.4g}")

    print("\n=== cyjax (2022) Fig. 3: Dwork Quintic H-net (60 min Titan RTX) ===")
    for k, v in data["cyjax_2022"]["fig3_sigma_vs_time_min"].items():
        print(f"  {k}: sigma {v['initial_sigma']:.4g} -> {v['final_sigma_60min']:.4g} (min={v['min_sigma']:.4g})")

    print("\n=== cymyc (2024) Fig. 1: P^5[3,3] mirror psi=0.05 (120 epochs, 200k pts) ===")
    cy = data["cymyc_2024"]["fig1_p5_33_mirror_trajectories"]
    for m in ("ddc", "Section"):
        sf = cy["sigma"].get(m, {}).get("final", float("nan"))
        dw = cy["norm_d_omega"].get(m, {}).get("final", float("nan"))
        rc = cy["norm_Ric"].get(m, {}).get("final", float("nan"))
        ch = cy["chi_euler"].get(m, {}).get("final", float("nan"))
        print(f"  {m:8s}: sigma={sf:.4g} | ||d omega||={dw:.4g} | ||Ric||={rc:.4g} | chi={ch:.1f}")

    print("\n=== Berglund et al. (2022) Fig. 31: Spectral vs FC (50 epochs) ===")
    for m, v in data["berglund_2022"]["fig31_quartic_spectral_vs_fc"].items():
        print(f"  {m:16s}: epoch 1 sigma={v['epoch_1']:.4g} -> final={v['final']:.4g} (min={v['min']:.4g})")


if __name__ == "__main__":
    main()
