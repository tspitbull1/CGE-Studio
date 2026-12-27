"""Offline standalone exporters (JSON, Markdown, inline-SVG HTML with zero CDNs and strict XSS escaping)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from cge_bench.reporting.analyzer import generate_analysis
from cge_bench.schemas import BenchmarkRun


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _md_esc(val: Any) -> str:
    # Escape HTML-significant characters so raw <script>/<img> payloads never leak into Markdown renderers
    return html.escape("" if val is None else str(val), quote=False).replace("|", "\\|").replace("\n", " ")


def export_json(run: BenchmarkRun) -> str:
    """Serialize the complete BenchmarkRun (with manifest_sha256 and analyses) as pretty JSON."""
    payload = run.model_dump(mode="json")
    if not payload.get("analysis_uk"):
        payload["analysis_uk"] = generate_analysis(run, lang="uk")
    if not payload.get("analysis_en"):
        payload["analysis_en"] = generate_analysis(run, lang="en")
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def _fmt_models(r: Any) -> str:
    if r.compared_model_ids:
        return ", ".join(r.compared_model_ids)
    if r.model_id:
        return r.model_id
    return "no_llm"


def _fmt_num(val: Any, spec: str, suffix: str = "") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val:{spec}}{suffix}"
    return "—"


def export_markdown(run: BenchmarkRun, lang: str = "uk") -> str:
    """Render a bilingual XSS-escaped Markdown report separating Passed vs Positive axes."""
    is_uk = lang.lower().startswith("uk")
    analysis = (run.analysis_uk if is_uk else run.analysis_en) or generate_analysis(run, lang="uk" if is_uk else "en")
    hm = analysis["headline_metrics"]
    model_rows = analysis.get("model_comparison") or []
    h2h = analysis.get("head_to_head")

    lines: list[str] = []
    if is_uk:
        lines.append(f"# Звіт CGE-Bench — `{_md_esc(run.run_id)}`")
        lines.append("")
        lines.append(f"**Репозиторій:** `tspitbull1/CGE-Studio` ({_md_esc(run.repo_version)} / `{_md_esc(run.repo_commit)}`)  ")
        lines.append(f"**Режим / пристрій:** `{_md_esc(run.mode)}` / `{_md_esc(run.device)}`  ")
        lines.append(f"**SHA-256 маніфест:** `{_md_esc(run.manifest_sha256 or 'pending')}`")
        lines.append("")
        lines.append("## Підсумковий аналіз")
    else:
        lines.append(f"# CGE-Bench Report — `{_md_esc(run.run_id)}`")
        lines.append("")
        lines.append(f"**Repository:** `tspitbull1/CGE-Studio` ({_md_esc(run.repo_version)} / `{_md_esc(run.repo_commit)}`)  ")
        lines.append(f"**Mode / device:** `{_md_esc(run.mode)}` / `{_md_esc(run.device)}`  ")
        lines.append(f"**SHA-256 manifest:** `{_md_esc(run.manifest_sha256 or 'pending')}`")
        lines.append("")
        lines.append("## Executive Summary")

    lines.append("")
    lines.append(_md_esc(analysis["executive_summary"]))
    lines.append("")

    if run.models:
        lines.append("## Моделі" if is_uk else "## Models")
        lines.append("")
        lines.append("| Model | Kind | Arch | Accessor | Black-box |")
        lines.append("|---|---|---|---|---|")
        for m in run.models:
            lines.append(
                f"| {_md_esc(m.display_name)} | `{_md_esc(m.kind.value)}` | `{_md_esc(m.arch_class or 'n/a')}` "
                f"| `{_md_esc(m.block_accessor or 'n/a')}` | `{_md_esc(m.black_box_only)}` |"
            )
        lines.append("")

    if model_rows:
        lines.append("## Порівняння моделей" if is_uk else "## Model Comparison")
        lines.append("")
        lines.append("| Model | Tests | Passed | Positive | Negative | Avg Latency (s) | Avg Throughput (tok/s) | Mean Entropy | Anisotropy | INT8 Cosine |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in model_rows:
            lines.append(
                f"| {_md_esc(row.get('display_name') or row.get('model_id'))} "
                f"| {int(row.get('tests_count', 0))} "
                f"| {int(row.get('passed', 0))} "
                f"| {int(row.get('positive', 0))} "
                f"| {int(row.get('negative', 0))} "
                f"| {_fmt_num(row.get('avg_latency_sec'), '.3f')} "
                f"| {_fmt_num(row.get('avg_throughput_tok_s'), '.2f')} "
                f"| {_fmt_num(row.get('mean_entropy'), '.5f')} "
                f"| {_fmt_num(row.get('hidden_anisotropy'), '.5f')} "
                f"| {_fmt_num(row.get('int8_logit_cosine'), '.6f')} |"
            )
        lines.append("")
        if isinstance(h2h, dict):
            lines.append("### Дельти віч-на-віч (B − A)" if is_uk else "### Head-to-Head Deltas (B − A)")
            lines.append("")
            lines.append(
                f"- **A:** {_md_esc(h2h.get('model_a_name') or h2h.get('model_a_id'))} · "
                f"**B:** {_md_esc(h2h.get('model_b_name') or h2h.get('model_b_id'))}"
            )
            lines.append(f"- **passed_delta:** {_fmt_num(h2h.get('passed_delta'), '+d')}")
            lines.append(f"- **positive_delta:** {_fmt_num(h2h.get('positive_delta'), '+d')}")
            lines.append(f"- **latency_delta_sec:** {_fmt_num(h2h.get('latency_delta_sec'), '+.3f', 's')}")
            lines.append(f"- **throughput_ratio_b_over_a:** {_fmt_num(h2h.get('throughput_ratio_b_over_a'), '.4f', 'x')}")
            lines.append(f"- **mean_entropy_delta:** {_fmt_num(h2h.get('mean_entropy_delta'), '+.5f')}")
            lines.append(f"- **anisotropy_delta:** {_fmt_num(h2h.get('anisotropy_delta'), '+.5f')}")
            lines.append(f"- **int8_cosine_delta:** {_fmt_num(h2h.get('int8_cosine_delta'), '+.6f')}")
            lines.append("")

    lines.append("## Двоосьова зведена таблиця (Execution vs Scientific)" if is_uk else "## Two-Axis Summary (Execution vs Scientific)")
    lines.append("")
    lines.append(
        f"- **PASSED (exec):** {hm['passed']}/{hm['total']} ({hm['pass_rate_pct']}%)\n"
        f"- **POSITIVE (scientific):** {hm['positive']}/{hm['total']} ({hm['positive_rate_pct']}%)\n"
        f"- **CONTRACT_VERIFIED:** {hm['contract_verified']}\n"
        f"- **RECORDED_NO_THRESHOLD:** {hm['recorded_no_threshold']}\n"
        f"- **INCONCLUSIVE:** {hm['inconclusive']}\n"
        f"- **NEGATIVE / FALSIFIED:** {hm['negative']}\n"
        f"- **STUB_EXCLUDED:** {hm['stub_excluded']}\n"
        f"- **FAILED / ERROR / TIMEOUT:** {hm['failed_or_error']}"
    )
    lines.append("")

    lines.append("## Детальні результати" if is_uk else "## Detailed Results")
    lines.append("")
    lines.append("| Test ID | Model(s) | Execution Status | Scientific Verdict | Latency (s) | Caveats |")
    lines.append("|---|---|---|---|---|---|")
    for r in run.results:
        cav = ", ".join(r.caveat_codes) if r.caveat_codes else "-"
        lines.append(
            f"| `{_md_esc(r.test_id)}` | `{_md_esc(_fmt_models(r))}` | `{_md_esc(r.execution_status.value)}` "
            f"| `{_md_esc(r.scientific_verdict.value)}` | {r.latency_sec:.3f} | {_md_esc(cav)} |"
        )
    lines.append("")

    if analysis["caveats"]:
        lines.append("## Методологічні застереження" if is_uk else "## Methodological Caveats")
        lines.append("")
        for c in analysis["caveats"]:
            lines.append(f"- **`{_md_esc(c['code'])}`:** {_md_esc(c['note'])}")
        lines.append("")

    if analysis["negative_findings"]:
        lines.append("## Негативні та невизначені знахідки" if is_uk else "## Negative & Inconclusive Findings")
        lines.append("")
        for nf in analysis["negative_findings"]:
            lines.append(
                f"- `{_md_esc(nf['test_id'])}`: `{_md_esc(nf['execution_status'])}` / "
                f"`{_md_esc(nf['scientific_verdict'])}` ({_md_esc(nf['verdict_raw'])})"
            )
        lines.append("")

    lines.append("## Рекомендації" if is_uk else "## Recommendations")
    lines.append("")
    for rec in analysis["recommendations"]:
        lines.append(f"- {_md_esc(rec)}")
    lines.append("")
    return "\n".join(lines)


def _svg_stacked_bar(hm: dict[str, Any]) -> str:
    segments = [
        ("POSITIVE", int(hm["positive"]), "#22c55e"),
        ("CONTRACT", int(hm["contract_verified"]), "#38bdf8"),
        ("RECORDED", int(hm["recorded_no_threshold"]), "#94a3b8"),
        ("INCONCLUSIVE", int(hm["inconclusive"]), "#f59e0b"),
        ("NEGATIVE", int(hm["negative"]), "#ef4444"),
        ("STUB", int(hm["stub_excluded"]), "#64748b"),
        ("ERR/SKIP", int(hm["failed_or_error"]) + int(hm["skipped"]), "#a855f7"),
    ]
    total = max(1, sum(v for _, v, _ in segments))
    width = 640
    x = 0.0
    rects: list[str] = []
    legend: list[str] = []
    lx = 0
    for label, val, color in segments:
        if val <= 0:
            continue
        w = max(2.0, (val / total) * width)
        rects.append(f'<rect x="{x:.1f}" y="8" width="{w:.1f}" height="28" fill="{color}"><title>{_esc(label)}: {val}</title></rect>')
        x += w
        legend.append(
            f'<rect x="{lx}" y="48" width="10" height="10" rx="2" fill="{color}"/>'
            f'<text x="{lx + 14}" y="57" fill="#cbd5e1" font-size="11">{_esc(label)}: {val}</text>'
        )
        lx += 110
    return (
        f'<svg viewBox="0 0 {width} 68" width="100%" height="68" role="img" aria-label="Verdict breakdown">'
        + "".join(rects)
        + "".join(legend)
        + "</svg>"
    )


def export_html(run: BenchmarkRun, lang: str = "uk") -> str:
    """Render a standalone, zero-CDN, zero-script, XSS-escaped offline HTML report."""
    is_uk = lang.lower().startswith("uk")
    analysis = (run.analysis_uk if is_uk else run.analysis_en) or generate_analysis(run, lang="uk" if is_uk else "en")
    hm = analysis["headline_metrics"]
    model_rows = analysis.get("model_comparison") or []
    h2h = analysis.get("head_to_head")

    rows_html = []
    for r in run.results:
        cav = ", ".join(r.caveat_codes) if r.caveat_codes else "-"
        rows_html.append(
            "<tr>"
            f"<td><code>{_esc(r.test_id)}</code></td>"
            f"<td><code>{_esc(_fmt_models(r))}</code></td>"
            f"<td><span class='badge exec'>{_esc(r.execution_status.value)}</span></td>"
            f"<td><span class='badge sci'>{_esc(r.scientific_verdict.value)}</span></td>"
            f"<td>{r.latency_sec:.3f}s</td>"
            f"<td>{_esc(cav)}</td>"
            "</tr>"
        )

    models_html = ""
    if run.models:
        m_items = [
            f"<li><strong>{_esc(m.display_name)}</strong> — <code>{_esc(m.kind.value)}</code> / "
            f"<code>{_esc(m.arch_class or 'n/a')}</code> / <code>{_esc(m.block_accessor or 'n/a')}</code></li>"
            for m in run.models
        ]
        models_html = f"<section><h2>{'Моделі' if is_uk else 'Models'}</h2><ul>{''.join(m_items)}</ul></section>"

    comparison_html = ""
    if model_rows:
        mc_rows = []
        for row in model_rows:
            mc_rows.append(
                "<tr>"
                f"<td><strong>{_esc(row.get('display_name') or row.get('model_id'))}</strong></td>"
                f"<td>{int(row.get('tests_count', 0))}</td>"
                f"<td>{int(row.get('passed', 0))}</td>"
                f"<td>{int(row.get('positive', 0))}</td>"
                f"<td>{int(row.get('negative', 0))}</td>"
                f"<td>{_esc(_fmt_num(row.get('avg_latency_sec'), '.3f', 's'))}</td>"
                f"<td>{_esc(_fmt_num(row.get('avg_throughput_tok_s'), '.2f'))}</td>"
                f"<td>{_esc(_fmt_num(row.get('mean_entropy'), '.5f'))}</td>"
                f"<td>{_esc(_fmt_num(row.get('hidden_anisotropy'), '.5f'))}</td>"
                f"<td>{_esc(_fmt_num(row.get('int8_logit_cosine'), '.6f'))}</td>"
                "</tr>"
            )
        h2h_html = ""
        if isinstance(h2h, dict):
            h2h_items = [
                f"<li><strong>passed_delta:</strong> <code>{_esc(_fmt_num(h2h.get('passed_delta'), '+d'))}</code></li>",
                f"<li><strong>positive_delta:</strong> <code>{_esc(_fmt_num(h2h.get('positive_delta'), '+d'))}</code></li>",
                f"<li><strong>latency_delta_sec:</strong> <code>{_esc(_fmt_num(h2h.get('latency_delta_sec'), '+.3f', 's'))}</code></li>",
                f"<li><strong>throughput_ratio_b_over_a:</strong> <code>{_esc(_fmt_num(h2h.get('throughput_ratio_b_over_a'), '.4f', 'x'))}</code></li>",
                f"<li><strong>mean_entropy_delta:</strong> <code>{_esc(_fmt_num(h2h.get('mean_entropy_delta'), '+.5f'))}</code></li>",
                f"<li><strong>anisotropy_delta:</strong> <code>{_esc(_fmt_num(h2h.get('anisotropy_delta'), '+.5f'))}</code></li>",
                f"<li><strong>int8_cosine_delta:</strong> <code>{_esc(_fmt_num(h2h.get('int8_cosine_delta'), '+.6f'))}</code></li>",
            ]
            h2h_html = (
                f"<h3>{'Дельти віч-на-віч (B − A)' if is_uk else 'Head-to-Head Deltas (B − A)'}</h3>"
                f"<p class='meta'>A: {_esc(h2h.get('model_a_name') or h2h.get('model_a_id'))} · "
                f"B: {_esc(h2h.get('model_b_name') or h2h.get('model_b_id'))}</p>"
                f"<ul class='deltas'>{''.join(h2h_items)}</ul>"
            )
        comparison_html = (
            f"<section><h2>{'Порівняння моделей' if is_uk else 'Model Comparison'}</h2>"
            "<table><thead><tr>"
            "<th>Model</th><th>Tests</th><th>Passed</th><th>Positive</th><th>Negative</th>"
            "<th>Avg Latency</th><th>Avg tok/s</th><th>Entropy</th><th>Anisotropy</th><th>INT8 Cos</th>"
            f"</tr></thead><tbody>{''.join(mc_rows)}</tbody></table>"
            f"{h2h_html}</section>"
        )

    cav_html = ""
    if analysis["caveats"]:
        c_items = [f"<li><code>{_esc(c['code'])}</code>: {_esc(c['note'])}</li>" for c in analysis["caveats"]]
        cav_html = f"<section><h2>{'Методологічні застереження' if is_uk else 'Methodological Caveats'}</h2><ul>{''.join(c_items)}</ul></section>"

    rec_items = "".join(f"<li>{_esc(rec)}</li>" for rec in analysis["recommendations"])
    title = f"CGE-Bench — {_esc(run.run_id)}"
    svg = _svg_stacked_bar(hm)

    return f"""<!DOCTYPE html>
<html lang="{_esc(analysis['lang'])}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  body{{margin:0;padding:24px;font-family:system-ui,-apple-system,sans-serif;background:#0b1120;color:#e2e8f0;line-height:1.5}}
  main{{max-width:1080px;margin:0 auto}}
  h1,h2,h3{{color:#f8fafc;margin-top:0}}
  h3{{font-size:15px;margin-top:16px}}
  section{{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:18px;margin-bottom:16px;overflow-x:auto}}
  .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-bottom:14px}}
  .card{{background:#0f172a;border:1px solid #334155;border-radius:10px;padding:12px;text-align:center}}
  .card .num{{font-size:24px;font-weight:700;color:#38bdf8}}
  .card .lbl{{font-size:12px;color:#94a3b8}}
  table{{width:100%;border-collapse:collapse;font-size:13px}}
  th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #1f2937}}
  th{{color:#94a3b8;font-weight:600}}
  code{{background:#1e293b;padding:2px 5px;border-radius:4px;font-size:12px}}
  .badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600}}
  .badge.exec{{background:#1e3a8a;color:#bfdbfe}}
  .badge.sci{{background:#064e3b;color:#a7f3d0}}
  .meta{{color:#94a3b8;font-size:13px}}
  .deltas{{display:flex;flex-wrap:wrap;gap:8px 18px;padding-left:18px;margin:6px 0 0}}
</style>
</head>
<body>
<main>
  <section>
    <h1>{title}</h1>
    <p class="meta">CGE-Studio {_esc(run.repo_version)} (<code>{_esc(run.repo_commit)}</code>) · {_esc(run.mode)} · {_esc(run.device)} · SHA-256: <code>{_esc(run.manifest_sha256 or 'pending')}</code></p>
    <p>{_esc(analysis['executive_summary'])}</p>
    <div class="cards">
      <div class="card"><div class="num">{hm['passed']}/{hm['total']}</div><div class="lbl">PASSED (exec)</div></div>
      <div class="card"><div class="num">{hm['positive']}/{hm['total']}</div><div class="lbl">POSITIVE (sci)</div></div>
      <div class="card"><div class="num">{hm['contract_verified']}</div><div class="lbl">CONTRACT_VERIFIED</div></div>
      <div class="card"><div class="num">{hm['recorded_no_threshold']}</div><div class="lbl">RECORDED</div></div>
      <div class="card"><div class="num">{hm['negative']}</div><div class="lbl">NEGATIVE</div></div>
      <div class="card"><div class="num">{hm['stub_excluded']}</div><div class="lbl">STUB_EXCLUDED</div></div>
    </div>
    {svg}
  </section>
  {models_html}
  {comparison_html}
  <section>
    <h2>{'Результати тестів' if is_uk else 'Test Results'}</h2>
    <table>
      <thead><tr><th>Test ID</th><th>Model(s)</th><th>Execution</th><th>Scientific Verdict</th><th>Latency</th><th>Caveats</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </section>
  {cav_html}
  <section>
    <h2>{'Рекомендації' if is_uk else 'Recommendations'}</h2>
    <ul>{rec_items}</ul>
  </section>
</main>
</body>
</html>
"""


def write_export_bundle(run: BenchmarkRun, out_dir: Path, lang: str = "uk") -> dict[str, str]:
    """Write JSON, Markdown, standalone HTML, and SHA-256 manifest files into ``out_dir``."""
    target = Path(out_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    norm_lang = "uk" if lang.lower().startswith("uk") else "en"

    json_path = target / f"{run.run_id}.json"
    md_path = target / f"{run.run_id}_{norm_lang}.md"
    html_path = target / f"{run.run_id}_{norm_lang}.html"
    sha_path = target / "manifest.sha256"

    json_path.write_text(export_json(run), encoding="utf-8")
    md_path.write_text(export_markdown(run, lang=norm_lang), encoding="utf-8")
    html_path.write_text(export_html(run, lang=norm_lang), encoding="utf-8")
    sha_path.write_text(f"{run.manifest_sha256 or 'pending'}  {json_path.name}\n", encoding="utf-8")

    return {
        "json": str(json_path),
        "md": str(md_path),
        "html": str(html_path),
        "manifest": str(sha_path),
    }
