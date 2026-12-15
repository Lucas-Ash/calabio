"""Render benchmark results (and their history) as Markdown, standalone HTML and trend plots."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Sequence

_STATUS_ICON = {"pass": "PASS", "fail": "FAIL", "error": "ERROR", "skipped": "skip"}
_STATUS_COLOR = {"pass": "#1b7f3b", "fail": "#b3261e", "error": "#b3261e", "skipped": "#6b6b6b"}


def load_results(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _fmt(x: Any) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if x == 0.0:
            return "0"
        ax = abs(x)
        return f"{x:.3e}" if (ax < 1e-3 or ax >= 1e5) else f"{x:.5g}"
    return str(x)


def _check_summary(rec: dict[str, Any]) -> list[str]:
    out = []
    for c in rec.get("checks") or []:
        op = {"abs": "~", "rel": "~", "sigma": "~", "le": "<=", "ge": ">=", "eq": "=="}[c["kind"]]
        tol = ""
        if c["kind"] in ("abs", "rel"):
            tol = f" (tol {_fmt(c['tol'])}{' rel' if c['kind'] == 'rel' else ''})"
        elif c["kind"] == "sigma":
            tol = f" ({_fmt(c.get('n_sigma'))} sigma; limit {_fmt(c['tol'])})"
        mark = "ok" if c.get("passed") else "FAILED"
        out.append(f"{c['metric']} = {_fmt(c.get('value'))} {op} {_fmt(c['target'])}{tol} [{mark}]")
    return out


def results_to_markdown(doc: dict[str, Any], comparison: dict[str, Any] | None = None) -> str:
    """Markdown report for one results document (optionally annotated with a baseline comparison)."""
    prov = doc.get("provenance") or {}
    cmp_rows = {r["name"]: r for r in (comparison or {}).get("rows", [])}
    s = doc.get("summary", {})
    lines = [
        "# calabio benchmark results",
        "",
        f"- calabio `{prov.get('calabio_version')}` (commit `{(prov.get('git_commit') or 'unknown')[:10]}`), "
        f"torch `{prov.get('torch_version')}`, device `{doc.get('device')}`"
        + (f" ({prov.get('cuda_device_name')})" if prov.get("cuda_device_name") else ""),
        f"- run at {prov.get('timestamp_utc')} | quick mode: {doc.get('quick')} | total {_fmt(doc.get('total_wall_time_s'))} s",
        f"- **{s.get('pass', 0)} passed, {s.get('fail', 0)} failed, {s.get('error', 0)} errors, {s.get('skipped', 0)} skipped**",
    ]
    if comparison is not None:
        lines.append(
            f"- baseline `{comparison.get('baseline_version')}`: **{comparison.get('n_regressions', 0)} regression(s)**"
        )
    lines += ["", "| Benchmark | Tier | Status | Time (s) | Checks | vs. baseline |", "|---|---:|---|---:|---|---|"]
    for r in doc.get("results", []):
        checks = "<br>".join(_check_summary(r)) or html.escape(r.get("error") or r.get("detail") or "")
        findings = []
        for f in (cmp_rows.get(r["name"]) or {}).get("findings", []):
            if f["type"] in ("regression", "improvement") and "metric" in f:
                findings.append(f"{f['type']}: {f['metric']} {f['rel_change']:+.1%}")
            elif f["type"] == "slowdown":
                findings.append(f"slowdown x{f['ratio']:.2f}")
            else:
                findings.append(f.get("detail", f["type"]))
        lines.append(
            f"| `{r['name']}` | {r['tier']} | {_STATUS_ICON.get(r['status'], r['status'])} | "
            f"{_fmt(r.get('wall_time_s'))} | {checks} | {'<br>'.join(findings) or '-'} |"
        )
    lines += ["", "## Descriptions", ""]
    for r in doc.get("results", []):
        lines.append(f"- `{r['name']}`: {r.get('description', '')}")
    return "\n".join(lines) + "\n"


def results_to_html(doc: dict[str, Any], comparison: dict[str, Any] | None = None, title: str = "calabio benchmarks") -> str:
    """Self-contained HTML dashboard (no external assets) for one results document."""
    prov = doc.get("provenance") or {}
    cmp_rows = {r["name"]: r for r in (comparison or {}).get("rows", [])}
    s = doc.get("summary", {})
    rows = []
    for r in doc.get("results", []):
        color = _STATUS_COLOR.get(r["status"], "#333")
        checks = "<br>".join(html.escape(c) for c in _check_summary(r)) or html.escape(
            r.get("error") or r.get("detail") or ""
        )
        metrics = r.get("metrics") or {}
        metric_txt = ", ".join(f"{html.escape(k)}={html.escape(_fmt(v))}" for k, v in list(metrics.items())[:12])
        finds = []
        for f in (cmp_rows.get(r["name"]) or {}).get("findings", []):
            if f["type"] in ("regression", "improvement") and "metric" in f:
                c = "#b3261e" if f["type"] == "regression" else "#1b7f3b"
                finds.append(f'<span style="color:{c}">{f["type"]}: {html.escape(f["metric"])} {f["rel_change"]:+.1%}</span>')
            elif f["type"] == "slowdown":
                finds.append(f"slowdown x{f['ratio']:.2f}")
            else:
                finds.append(html.escape(f.get("detail", f["type"])))
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(r['name'])}</code><div class='desc'>{html.escape(r.get('description', ''))}</div></td>"
            f"<td class='num'>{r['tier']}</td>"
            f"<td style='color:{color};font-weight:600'>{_STATUS_ICON.get(r['status'], r['status'])}</td>"
            f"<td class='num'>{_fmt(r.get('wall_time_s'))}</td>"
            f"<td>{checks}</td><td class='metrics'>{metric_txt}</td><td>{'<br>'.join(finds) or '-'}</td>"
            "</tr>"
        )
    reg = ""
    if comparison is not None:
        reg = f" &middot; baseline {html.escape(str(comparison.get('baseline_version')))}: <b>{comparison.get('n_regressions', 0)} regression(s)</b>"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:2rem;color:#1d1d1f;background:#fff}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border-bottom:1px solid #ddd;padding:6px 8px;vertical-align:top;text-align:left}}
th{{background:#f4f4f6;position:sticky;top:0}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}}
.desc{{color:#555;font-size:12px;max-width:34rem}}
.metrics{{font-family:ui-monospace,monospace;font-size:11px;color:#333;max-width:28rem}}
@media (prefers-color-scheme: dark){{body{{background:#161618;color:#e8e8ea}}th{{background:#232326}}td,th{{border-color:#333}}.desc,.metrics{{color:#aaa}}}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>calabio <code>{html.escape(str(prov.get('calabio_version')))}</code> &middot; commit <code>{html.escape(str(prov.get('git_commit') or 'unknown')[:10])}</code>
&middot; torch <code>{html.escape(str(prov.get('torch_version')))}</code> &middot; device <code>{html.escape(str(doc.get('device')))}</code>
&middot; {html.escape(str(prov.get('timestamp_utc')))}</p>
<p><b>{s.get('pass', 0)} passed</b>, {s.get('fail', 0)} failed, {s.get('error', 0)} errors, {s.get('skipped', 0)} skipped{reg}</p>
<table><thead><tr><th>Benchmark</th><th>Tier</th><th>Status</th><th>Time (s)</th><th>Checks</th><th>Metrics</th><th>vs. baseline</th></tr></thead>
<tbody>
{chr(10).join(rows)}
</tbody></table></body></html>
"""


def plot_history(docs: Sequence[dict[str, Any]], out_path: str | Path, metrics: dict[str, str] | None = None) -> Path | None:
    """Plot the history of selected metrics across result documents (ordered as given).

    ``metrics`` maps ``"benchmark.metric"`` to a display label; by default every metric with a
    regression rule is plotted. Returns ``None`` if fewer than two documents are given.
    """
    if len(docs) < 2:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if metrics is None:
        metrics = {}
        for r in docs[-1].get("results", []):
            for m in (r.get("regression") or {}):
                metrics[f"{r['name']}.{m}"] = f"{r['name']}\n{m}"
    if not metrics:
        return None
    keys = list(metrics)
    ncol = min(3, len(keys))
    nrow = (len(keys) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.8 * nrow), squeeze=False)
    labels = [
        f"{(d.get('provenance') or {}).get('calabio_version')}\n{str((d.get('provenance') or {}).get('timestamp_utc', ''))[:10]}"
        for d in docs
    ]
    for ax, key in zip(axes.ravel(), keys):
        bname, mname = key.split(".", 1)
        ys = []
        for d in docs:
            rec = next((r for r in d.get("results", []) if r["name"] == bname), None)
            v = ((rec or {}).get("metrics") or {}).get(mname)
            ys.append(float(v) if isinstance(v, (int, float)) else float("nan"))
        ax.plot(range(len(docs)), ys, marker="o", color="#3366cc", lw=1.5)
        ax.set_title(metrics[key], fontsize=9)
        ax.set_xticks(range(len(docs)))
        ax.set_xticklabels(labels, fontsize=7, rotation=0)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(keys):]:
        ax.set_visible(False)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def write_dashboard(
    docs: Sequence[dict[str, Any]],
    out_dir: str | Path,
    *,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write ``index.html``, ``README.md``, ``comparison.json`` and ``history.png`` for the latest document."""
    from .core import compare_results

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    latest = docs[-1]
    comparison = compare_results(latest, baseline) if baseline is not None else None
    paths = {
        "html": out / "index.html",
        "markdown": out / "README.md",
    }
    paths["html"].write_text(results_to_html(latest, comparison), encoding="utf-8")
    paths["markdown"].write_text(results_to_markdown(latest, comparison), encoding="utf-8")
    if comparison is not None:
        paths["comparison"] = out / "comparison.json"
        paths["comparison"].write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    hist = plot_history(list(docs) if baseline is None else [baseline, *docs], out / "history.png")
    if hist is not None:
        paths["history"] = hist
    return paths
