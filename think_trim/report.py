"""Terminal, SVG, HTML, and JSON reporters for think-trim."""

from __future__ import annotations

import html
import json
from typing import Sequence

from think_trim.models import AggregateReport, CATEGORIES, TraceReport

PALETTE = {
    "bg": "#0d1117",
    "panel": "#161b22",
    "panel_alt": "#1c2128",
    "border": "#30363d",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "useful": "#3fb950",
    "hedge": "#d29922",
    "loop": "#f85149",
    "tail": "#6e7681",
    "accent": "#58a6ff",
    "trunc_bg": "#3d1d20",
    "trunc_fg": "#ff7b72",
    "pass_bg": "#15321e",
    "pass_fg": "#56d364",
    "fail_bg": "#3d1d20",
    "fail_fg": "#ff7b72",
}

ASCII_CHARS = {
    "useful": "#",
    "hedge": "~",
    "loop": "!",
    "tail": ".",
}

CATEGORY_LABELS = {
    "useful": "Useful",
    "hedge": "Hedge",
    "loop": "Loop",
    "tail": "Tail",
}


def _pct(part: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return 100.0 * part / total


def _segment_widths(counts: Sequence[int], width: int) -> list[int]:
    """Allocate integer bar widths summing to ``width`` (or 0 if all counts 0)."""
    total = sum(counts)
    if total <= 0 or width <= 0:
        return [0] * len(counts)
    exact = [c * width / total for c in counts]
    floors = [int(x) for x in exact]
    rem = width - sum(floors)
    order = sorted(range(len(counts)), key=lambda i: (exact[i] - floors[i], counts[i]), reverse=True)
    for i in order[:rem]:
        floors[i] += 1
    return floors


def _ascii_bar(useful: int, hedge: int, loop: int, tail: int, width: int = 48) -> str:
    counts = (useful, hedge, loop, tail)
    if sum(counts) <= 0:
        return "[" + (" " * width) + "]"
    widths = _segment_widths(counts, width)
    chars = (
        ASCII_CHARS["useful"] * widths[0]
        + ASCII_CHARS["hedge"] * widths[1]
        + ASCII_CHARS["loop"] * widths[2]
        + ASCII_CHARS["tail"] * widths[3]
    )
    return f"[{chars}]"


def _truncate_label(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    return text[: max_len - 3] + "..."


def _status_label(trace: TraceReport) -> str:
    if trace.truncated:
        return "TRUNC"
    if trace.passed is True:
        return "PASS"
    if trace.passed is False:
        return "FAIL"
    return "ok"


def _sorted_offenders(traces: Sequence[TraceReport]) -> list[TraceReport]:
    return sorted(
        traces,
        key=lambda t: (t.waste_pct, t.waste_tokens, 1 if t.truncated else 0, t.trace_id),
        reverse=True,
    )


def format_terminal(report: AggregateReport, bar_width: int = 48, top_n: int = 10) -> str:
    """Render a crisp terminal summary report with ASCII stacked bar."""
    lines: list[str] = []
    divider = "=" * 78
    thin = "-" * 78

    lines.append(divider)
    lines.append("think-trim :: reasoning trace waste report")
    lines.append(divider)

    models_str = ", ".join(report.models) if report.models else "none"
    pass_str = ""
    if report.passed_count is not None:
        pass_total = sum(1 for t in report.traces if t.passed is not None)
        pass_str = f"  |  Passed: {report.passed_count}/{pass_total}"

    lines.append(
        f"Traces: {report.trace_count}  |  Truncated: {report.truncated_count}{pass_str}  |  Models: {models_str}"
    )
    lines.append(
        f"Thinking tokens: {report.total_thinking_tokens:,}  |  "
        f"Wasted: {report.waste_tokens:,} ({report.waste_pct:.1f}%)  |  "
        f"Avg to convergence: {report.avg_tokens_to_convergence:.0f} tok"
    )
    lines.append("")

    bar = _ascii_bar(
        report.useful_tokens,
        report.hedge_tokens,
        report.loop_tokens,
        report.tail_tokens,
        width=bar_width,
    )
    lines.append(f"Breakdown  {bar}  {report.waste_pct:5.1f}% waste")
    lines.append(
        f"  # useful {report.useful_tokens:>6,} ({_pct(report.useful_tokens, report.total_thinking_tokens):4.1f}%)   "
        f"~ hedge {report.hedge_tokens:>6,} ({_pct(report.hedge_tokens, report.total_thinking_tokens):4.1f}%)   "
        f"! loop {report.loop_tokens:>6,} ({_pct(report.loop_tokens, report.total_thinking_tokens):4.1f}%)   "
        f". tail {report.tail_tokens:>6,} ({_pct(report.tail_tokens, report.total_thinking_tokens):4.1f}%)"
    )

    if report.traces:
        lines.append("")
        lines.append("Worst-offender traces")
        lines.append(thin)
        header = (
            f"{'Trace':<24} {'Model':<14} {'Think':>6} {'Use':>5} {'Hdg':>5} "
            f"{'Loop':>5} {'Tail':>5} {'Waste':>6} {'Conv@':>6} {'Stat':>5}"
        )
        lines.append(header)
        lines.append(thin)

        offenders = _sorted_offenders(report.traces)[: max(1, top_n)]
        for tr in offenders:
            conv_str = f"{tr.tokens_to_convergence}" if tr.convergence_step is not None else "none"
            lines.append(
                f"{_truncate_label(tr.trace_id, 24):<24} "
                f"{_truncate_label(tr.model, 14):<14} "
                f"{tr.total_thinking_tokens:>6} "
                f"{tr.useful_tokens:>5} "
                f"{tr.hedge_tokens:>5} "
                f"{tr.loop_tokens:>5} "
                f"{tr.tail_tokens:>5} "
                f"{tr.waste_pct:>5.1f}% "
                f"{conv_str:>6} "
                f"{_status_label(tr):>5}"
            )
        if len(report.traces) > len(offenders):
            lines.append(f"  ... and {len(report.traces) - len(offenders)} more trace(s) (increase --top to show)")

    rec = report.recommendation
    lines.append("")
    lines.append(f"Recommended num_predict (buffer = +{rec.safety_buffer} tok, n = {rec.sample_size})")
    lines.append(thin)
    if rec.sample_size == 0:
        lines.append("No non-empty traces available to recommend a cutoff.")
    else:
        lines.append(
            f"Current total (think + answer): avg {rec.current_avg_total_tokens:.0f} tok  |  "
            f"max {rec.current_max_total_tokens:,} tok"
        )
        lines.append(
            f"  p50 (aggressive): {rec.p50:>5} tok   (est. {rec.savings_pct_p50:4.1f}% token savings)"
        )
        lines.append(
            f"  p75 (balanced)  : {rec.p75:>5} tok   (est. {rec.savings_pct_p75:4.1f}% token savings)"
        )
        lines.append(
            f"  p90 (safe)      : {rec.p90:>5} tok   (est. {rec.savings_pct_p90:4.1f}% token savings)"
        )
    lines.append(divider)
    return "\n".join(lines)


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def render_svg(report: AggregateReport) -> str:
    """Render a pure-Python dark-mode SVG stacked bar chart."""
    width = 880
    pad_x = 28
    label_w = 210
    bar_x = pad_x + label_w
    bar_w = 430
    meta_x = bar_x + bar_w + 16
    row_h = 30
    bar_h = 18

    ordered = _sorted_offenders(report.traces)
    header_h = 78
    agg_h = 44
    footer_h = 38
    body_h = len(ordered) * row_h + (16 if ordered else 28)
    height = header_h + agg_h + body_h + footer_h

    font = "-apple-system, BlinkMacSystemFont, 'SF Mono', Menlo, Consolas, monospace"
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="think-trim waste breakdown chart">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="{PALETTE["bg"]}" stroke="{PALETTE["border"]}" stroke-width="1"/>',
        f'  <text x="{pad_x}" y="34" fill="{PALETTE["text"]}" font-family="{font}" font-size="16" font-weight="700">think-trim · reasoning token breakdown</text>',
        f'  <text x="{pad_x}" y="54" fill="{PALETTE["muted"]}" font-family="{font}" font-size="11.5">'
        f'{report.trace_count} trace(s) · {report.total_thinking_tokens:,} thinking tokens · '
        f'{report.waste_pct:.1f}% waste · rec num_predict p75={report.recommendation.p75} / p90={report.recommendation.p90}</text>',
    ]

    # Legend (top right)
    legend_x = width - pad_x - 270
    legend_y = 26
    for i, cat in enumerate(CATEGORIES):
        lx = legend_x + i * 68
        parts.append(
            f'  <rect x="{lx}" y="{legend_y}" width="10" height="10" rx="2" fill="{PALETTE[cat]}"/>'
        )
        parts.append(
            f'  <text x="{lx + 15}" y="{legend_y + 9}" fill="{PALETTE["muted"]}" font-family="{font}" font-size="11">{cat}</text>'
        )

    def _draw_row(
        y: int,
        label: str,
        counts: tuple[int, int, int, int],
        total: int,
        waste_pct: float,
        bold: bool = False,
        truncated: bool = False,
    ) -> None:
        text_y = y + 13
        weight = "700" if bold else "400"
        fill = PALETTE["trunc_fg"] if truncated else PALETTE["text"]
        parts.append(
            f'  <text x="{pad_x}" y="{text_y}" fill="{fill}" font-family="{font}" font-size="11.5" font-weight="{weight}">{_esc(label)}</text>'
        )
        parts.append(
            f'  <rect x="{bar_x}" y="{y}" width="{bar_w}" height="{bar_h}" rx="4" fill="{PALETTE["panel"]}"/>'
        )
        if total > 0:
            widths = _segment_widths(counts, bar_w)
            cx = bar_x
            for cat, seg_w in zip(CATEGORIES, widths):
                if seg_w <= 0:
                    continue
                parts.append(
                    f'  <rect x="{cx}" y="{y}" width="{seg_w}" height="{bar_h}" fill="{PALETTE[cat]}"/>'
                )
                cx += seg_w
        parts.append(
            f'  <rect x="{bar_x}" y="{y}" width="{bar_w}" height="{bar_h}" rx="4" fill="none" stroke="{PALETTE["border"]}" stroke-width="0.75"/>'
        )
        meta = f"{waste_pct:5.1f}% waste · {total:>5,} tok"
        parts.append(
            f'  <text x="{meta_x}" y="{text_y}" fill="{PALETTE["muted"]}" font-family="{font}" font-size="11">{_esc(meta)}</text>'
        )

    # Aggregate row
    agg_y = header_h + 6
    _draw_row(
        agg_y,
        "ALL TRACES (total)",
        (report.useful_tokens, report.hedge_tokens, report.loop_tokens, report.tail_tokens),
        report.total_thinking_tokens,
        report.waste_pct,
        bold=True,
    )

    sep_y = header_h + agg_h - 6
    parts.append(
        f'  <line x1="{pad_x}" y1="{sep_y}" x2="{width - pad_x}" y2="{sep_y}" stroke="{PALETTE["border"]}" stroke-width="1"/>'
    )

    cur_y = header_h + agg_h + 8
    if not ordered:
        parts.append(
            f'  <text x="{pad_x}" y="{cur_y + 14}" fill="{PALETTE["muted"]}" font-family="{font}" font-size="12">No traces to display.</text>'
        )
    else:
        for tr in ordered:
            suffix = " [TRUNC]" if tr.truncated else ""
            label = _truncate_label(tr.trace_id, 27 - len(suffix)) + suffix
            _draw_row(
                cur_y,
                label,
                (tr.useful_tokens, tr.hedge_tokens, tr.loop_tokens, tr.tail_tokens),
                tr.total_thinking_tokens,
                tr.waste_pct,
                truncated=tr.truncated,
            )
            cur_y += row_h

    foot_y = height - 14
    parts.append(
        f'  <text x="{pad_x}" y="{foot_y}" fill="{PALETTE["muted"]}" font-family="{font}" font-size="10.5">'
        f'Generated locally by think-trim · zero dependencies · sorted by waste % descending</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_html(report: AggregateReport) -> str:
    """Render a standalone dark-mode HTML timeline report embedding the SVG chart."""
    svg_markup = render_svg(report)
    rec = report.recommendation
    ordered = _sorted_offenders(report.traces)
    open_attr = " open" if len(ordered) <= 10 else ""

    trace_blocks: list[str] = []
    for tr in ordered:
        badges: list[str] = []
        if tr.truncated:
            badges.append('<span class="badge badge-trunc">TRUNCATED</span>')
        if tr.passed is True:
            badges.append('<span class="badge badge-pass">PASS</span>')
        elif tr.passed is False:
            badges.append('<span class="badge badge-fail">FAIL</span>')

        total = tr.total_thinking_tokens
        u_pct = _pct(tr.useful_tokens, total)
        h_pct = _pct(tr.hedge_tokens, total)
        l_pct = _pct(tr.loop_tokens, total)
        t_pct = _pct(tr.tail_tokens, total)
        mini_bar = (
            '<div class="mini-bar">'
            f'<span style="width:{u_pct:.2f}%;background:{PALETTE["useful"]}"></span>'
            f'<span style="width:{h_pct:.2f}%;background:{PALETTE["hedge"]}"></span>'
            f'<span style="width:{l_pct:.2f}%;background:{PALETTE["loop"]}"></span>'
            f'<span style="width:{t_pct:.2f}%;background:{PALETTE["tail"]}"></span>'
            "</div>"
        )

        step_rows: list[str] = []
        if not tr.steps:
            step_rows.append('<p class="muted">No thinking steps captured in this trace.</p>')
        else:
            for step in tr.steps:
                step_rows.append(
                    f'<div class="step step-{_esc(step.category)}">'
                    '  <div class="step-head">'
                    f'    <span class="step-idx">#{step.index + 1}</span>'
                    f'    <span class="pill pill-{_esc(step.category)}">{_esc(CATEGORY_LABELS.get(step.category, step.category))}</span>'
                    f'    <span class="step-tok">{step.tokens} tok</span>'
                    f'    <span class="step-reason">{_esc(step.reason)}</span>'
                    "  </div>"
                    f'  <pre class="step-text">{_esc(step.text)}</pre>'
                    "</div>"
                )
                if tr.convergence_step is not None and step.index == tr.convergence_step:
                    step_rows.append(
                        f'<div class="conv-line"><span>CONVERGED HERE · step {step.index + 1} · '
                        f'{tr.tokens_to_convergence} tokens spent</span></div>'
                    )

        answer_html = ""
        if tr.content_preview:
            answer_html = (
                '<div class="answer-box">'
                '<div class="answer-label">Final answer preview '
                f'({tr.estimated_answer_tokens} est. tok)</div>'
                f'<div class="answer-text">{_esc(tr.content_preview)}</div>'
                "</div>"
            )
        else:
            answer_html = '<div class="answer-box answer-empty">Final answer: <em>(empty)</em></div>'

        conv_text = (
            f"step {tr.convergence_step + 1} ({tr.tokens_to_convergence} tok)"
            if tr.convergence_step is not None
            else "did not converge"
        )

        trace_blocks.append(
            f'<details class="trace-card"{open_attr}>'
            "  <summary>"
            '    <div class="trace-title-row">'
            f'      <span class="trace-id">{_esc(tr.trace_id)}</span>'
            f'      <span class="trace-model">{_esc(tr.model)}</span>'
            f'      {"".join(badges)}'
            f'      <span class="trace-waste">{tr.waste_pct:.1f}% waste ({tr.waste_tokens}/{tr.total_thinking_tokens} tok)</span>'
            "    </div>"
            f"    {mini_bar}"
            '    <div class="trace-sub">'
            f'      Useful {tr.useful_tokens} · Hedge {tr.hedge_tokens} · Loop {tr.loop_tokens} · Tail {tr.tail_tokens} · '
            f'      Convergence: {_esc(conv_text)} · Token source: {_esc(tr.token_source)}'
            "    </div>"
            "  </summary>"
            f'  <div class="trace-body">{"".join(step_rows)}{answer_html}</div>'
            "</details>"
        )

    traces_section = "\n".join(trace_blocks) if trace_blocks else '<p class="muted">No traces to display.</p>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>think-trim report</title>
  <style>
    :root {{
      --bg: {PALETTE["bg"]};
      --panel: {PALETTE["panel"]};
      --panel-alt: {PALETTE["panel_alt"]};
      --border: {PALETTE["border"]};
      --text: {PALETTE["text"]};
      --muted: {PALETTE["muted"]};
      --useful: {PALETTE["useful"]};
      --hedge: {PALETTE["hedge"]};
      --loop: {PALETTE["loop"]};
      --tail: {PALETTE["tail"]};
      --accent: {PALETTE["accent"]};
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 20px 60px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 960px; margin: 0 auto; }}
    h1 {{ margin: 0 0 4px; font-size: 24px; letter-spacing: -0.02em; }}
    h2 {{ margin: 28px 0 12px; font-size: 16px; color: var(--text); }}
    .subtitle {{ color: var(--muted); font-size: 13px; margin-bottom: 20px; }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }}
    .kpi-label {{ font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-value {{ font-size: 22px; font-weight: 700; margin-top: 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .kpi-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
    .chart-box {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px;
      overflow-x: auto;
    }}
    .chart-box svg {{ display: block; max-width: 100%; height: auto; margin: 0 auto; }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      font-size: 12.5px;
      color: var(--muted);
      margin: 12px 0 16px;
    }}
    .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
    .dot {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}
    .trace-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      margin-bottom: 14px;
      overflow: hidden;
    }}
    .trace-card summary {{
      cursor: pointer;
      padding: 12px 16px;
      list-style: none;
      background: var(--panel-alt);
    }}
    .trace-card summary::-webkit-details-marker {{ display: none; }}
    .trace-title-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}
    .trace-id {{ font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 14px; }}
    .trace-model {{ color: var(--muted); font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .trace-waste {{ margin-left: auto; font-size: 12.5px; font-weight: 600; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .trace-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 6px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .mini-bar {{
      display: flex;
      height: 8px;
      border-radius: 4px;
      overflow: hidden;
      background: var(--bg);
      margin-top: 8px;
      border: 1px solid var(--border);
    }}
    .badge {{
      font-size: 10.5px;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 999px;
      letter-spacing: 0.03em;
    }}
    .badge-trunc {{ background: {PALETTE["trunc_bg"]}; color: {PALETTE["trunc_fg"]}; }}
    .badge-pass {{ background: {PALETTE["pass_bg"]}; color: {PALETTE["pass_fg"]}; }}
    .badge-fail {{ background: {PALETTE["fail_bg"]}; color: {PALETTE["fail_fg"]}; }}
    .trace-body {{ padding: 14px 16px; border-top: 1px solid var(--border); }}
    .step {{
      border-left: 4px solid var(--border);
      border-radius: 0 6px 6px 0;
      padding: 8px 12px;
      margin-bottom: 8px;
      background: rgba(255, 255, 255, 0.02);
    }}
    .step-useful {{ border-left-color: var(--useful); background: rgba(63, 185, 80, 0.07); }}
    .step-hedge {{ border-left-color: var(--hedge); background: rgba(210, 153, 34, 0.09); }}
    .step-loop {{ border-left-color: var(--loop); background: rgba(248, 81, 73, 0.11); }}
    .step-tail {{ border-left-color: var(--tail); background: rgba(110, 118, 129, 0.10); }}
    .step-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-size: 11.5px;
      margin-bottom: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    .step-idx {{ color: var(--muted); }}
    .step-tok {{ color: var(--muted); }}
    .step-reason {{ color: var(--muted); font-style: italic; }}
    .pill {{
      font-size: 10.5px;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 4px;
      text-transform: uppercase;
    }}
    .pill-useful {{ background: rgba(63, 185, 80, 0.22); color: #56d364; }}
    .pill-hedge {{ background: rgba(210, 153, 34, 0.25); color: #e3b341; }}
    .pill-loop {{ background: rgba(248, 81, 73, 0.25); color: #ff7b72; }}
    .pill-tail {{ background: rgba(110, 118, 129, 0.30); color: #b1bac4; }}
    .step-text {{
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.5px;
      color: var(--text);
    }}
    .conv-line {{
      display: flex;
      align-items: center;
      text-align: center;
      margin: 12px 0;
      color: var(--accent);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    .conv-line::before, .conv-line::after {{
      content: "";
      flex: 1;
      border-bottom: 1px dashed var(--accent);
    }}
    .conv-line span {{ padding: 0 10px; }}
    .answer-box {{
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 6px;
      background: var(--bg);
      border: 1px solid var(--border);
      font-size: 12.5px;
    }}
    .answer-label {{ color: var(--muted); font-size: 11px; margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.04em; }}
    .answer-text {{ white-space: pre-wrap; word-break: break-word; }}
    .answer-empty {{ color: var(--muted); }}
    .muted {{ color: var(--muted); }}
    footer {{ margin-top: 32px; font-size: 11.5px; color: var(--muted); text-align: center; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>think-trim report</h1>
    <div class="subtitle">100% local reasoning-trace waste analysis · zero external dependencies</div>

    <div class="kpis">
      <div class="kpi">
        <div class="kpi-label">Traces</div>
        <div class="kpi-value">{report.trace_count}</div>
        <div class="kpi-sub">{report.truncated_count} truncated</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Thinking Tokens</div>
        <div class="kpi-value">{report.total_thinking_tokens:,}</div>
        <div class="kpi-sub">avg {report.avg_thinking_tokens:.0f} / trace</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Overall Waste</div>
        <div class="kpi-value">{report.waste_pct:.1f}%</div>
        <div class="kpi-sub">{report.waste_tokens:,} wasted tokens</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Rec num_predict (p75)</div>
        <div class="kpi-value">{rec.p75}</div>
        <div class="kpi-sub">p50={rec.p50} · p90={rec.p90} (buf +{rec.safety_buffer})</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Est. Savings (p75)</div>
        <div class="kpi-value">{rec.savings_pct_p75:.1f}%</div>
        <div class="kpi-sub">p50={rec.savings_pct_p50:.1f}% · p90={rec.savings_pct_p90:.1f}%</div>
      </div>
    </div>

    <div class="chart-box">{svg_markup}</div>

    <h2>Trace timelines (worst offenders first)</h2>
    <div class="legend">
      <span><i class="dot" style="background:var(--useful)"></i>Useful (new reasoning)</span>
      <span><i class="dot" style="background:var(--hedge)"></i>Hedge (filler / backtracking)</span>
      <span><i class="dot" style="background:var(--loop)"></i>Loop (repeated step)</span>
      <span><i class="dot" style="background:var(--tail)"></i>Tail (post-convergence)</span>
    </div>

    {traces_section}

    <footer>Generated locally by think-trim · no network requests · standalone HTML</footer>
  </div>
</body>
</html>
"""


def render_json(report: AggregateReport) -> str:
    """Render machine-readable JSON for the aggregate report."""
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
