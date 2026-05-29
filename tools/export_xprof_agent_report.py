#!/usr/bin/env python
"""Export compact Markdown reports from raw XProf traces for agent analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_xprof_trace import analyze_trace
from reconstruct_production_semantics import reconstruct_semantics


DEFAULT_TOP = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace",
        type=Path,
        help="Path to a trace file or session directory containing *.xplane.pb.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory for Markdown reports and JSON sidecars.",
    )
    parser.add_argument("--top", type=int, default=DEFAULT_TOP)
    parser.add_argument(
        "--name-regex",
        action="append",
        default=[],
        help="Additional event-name regex groups to include in the structured summary.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trace = _resolve_trace(args.trace)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = analyze_trace(trace, top_n=int(args.top), name_regexes=list(args.name_regex))
    semantics = reconstruct_semantics(trace, top_ops=int(args.top))

    _write_json(out_dir / "summary.json", summary)
    _write_json(out_dir / "semantic_reconstruction.json", semantics)

    docs = {
        "README.md": _readme(trace, summary),
        "00_agent_brief.md": _agent_brief(summary, semantics),
        "01_trace_overview.md": _trace_overview(summary),
        "02_physics_timeline.md": _physics_timeline(summary),
        "03_hlo_hotspots.md": _hlo_hotspots(summary),
        "04_semantic_reconstruction.md": _semantic_reconstruction(semantics),
        "05_xprof_tables.md": _xprof_tables(summary),
    }
    for name, text in docs.items():
        (out_dir / name).write_text(text.rstrip() + "\n", encoding="utf-8")

    print(f"trace: {trace}")
    print(f"wrote: {out_dir}")
    for name in docs:
        print(f"  {name}")
    print("  summary.json")
    print("  semantic_reconstruction.json")
    return 0


def _resolve_trace(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(path)
    candidates = sorted(path.rglob("*.xplane.pb"))
    if not candidates:
        candidates = sorted(path.rglob("*.trace.json.gz")) + sorted(path.rglob("*.trace.json"))
    if not candidates:
        raise FileNotFoundError(f"No XProf trace files found under {path}")
    return candidates[0]


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _readme(trace: Path, summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# GeneJAX XProf Agent Report",
            "",
            f"- Trace: `{trace}`",
            f"- Input format: `{summary.get('input_format', 'unknown')}`",
            f"- Event count: `{summary.get('event_count')}`",
            f"- Duration event count: `{summary.get('duration_event_count')}`",
            "",
            "Recommended reading order:",
            "",
            "1. `00_agent_brief.md`",
            "2. `02_physics_timeline.md`",
            "3. `03_hlo_hotspots.md`",
            "4. `04_semantic_reconstruction.md`",
            "",
            "`summary.json` and `semantic_reconstruction.json` are machine-readable sidecars.",
        ]
    )


def _agent_brief(summary: dict[str, Any], semantics: dict[str, Any]) -> str:
    coverage = summary.get("coverage", {})
    lines = [
        "# Agent Brief",
        "",
        "## Timing Envelope",
        "",
        f"- Measured step total: {_fmt_ms(coverage.get('measured_step_total_ms'))}",
        f"- GeneJAX physics annotations: {_fmt_ms(coverage.get('genejax_physics_total_ms'))}",
        f"- HLO event total: {_fmt_ms(coverage.get('hlo_event_total_ms'))}",
        f"- Host wait marker total: {_fmt_ms(coverage.get('host_wait_marker_total_ms'))}",
        "",
        "## Main Observations",
        "",
    ]
    insights = summary.get("insights") or []
    for insight in insights[:8]:
        lines.append(f"- {insight}")
    warnings = list(summary.get("warnings") or []) + list(semantics.get("warnings") or [])
    if warnings:
        lines.extend(["", "## Warnings", ""])
        for warning in warnings:
            lines.append(f"- {warning}")
    lines.extend(
        [
            "",
            "## Interpretation Rules",
            "",
            "- Top-level `genejax.physics.*` durations are direct trace annotations.",
            "- HLO totals can overlap and should be used for ranking, not additive accounting.",
            "- Stage-internal physics sections are source-order reconstruction unless separately annotated.",
        ]
    )
    return "\n".join(lines)


def _trace_overview(summary: dict[str, Any]) -> str:
    coverage = summary.get("coverage", {})
    lines = [
        "# Trace Overview",
        "",
        "| Field | Value |",
        "|---|---:|",
        f"| Event count | {summary.get('event_count')} |",
        f"| Duration event count | {summary.get('duration_event_count')} |",
        f"| Measured step total | {_fmt_ms(coverage.get('measured_step_total_ms'))} |",
        f"| Physics annotation total | {_fmt_ms(coverage.get('genejax_physics_total_ms'))} |",
        f"| HLO event total | {_fmt_ms(coverage.get('hlo_event_total_ms'))} |",
        f"| Execution marker total | {_fmt_ms(coverage.get('execution_marker_total_ms'))} |",
        f"| Host wait marker total | {_fmt_ms(coverage.get('host_wait_marker_total_ms'))} |",
        "",
        "## Top Event Names",
        "",
    ]
    lines.extend(_records_table(summary.get("top_event_names") or [], ["total_ms", "max_ms", "count", "name"]))
    lines.extend(["", "## Execution Markers", ""])
    lines.extend(_records_table(summary.get("execution_events_by_name") or [], ["total_ms", "max_ms", "count", "name"]))
    lines.extend(["", "## Host Wait Markers", ""])
    lines.extend(_records_table(summary.get("host_wait_events_by_name") or [], ["total_ms", "max_ms", "count", "name"]))
    return "\n".join(lines)


def _physics_timeline(summary: dict[str, Any]) -> str:
    lines = ["# Physics Timeline", "", "## Measured Steps", ""]
    lines.extend(_event_table(summary.get("measured_steps") or []))
    lines.extend(["", "## GeneJAX Physics Events", ""])
    lines.extend(_event_table(summary.get("genejax_physics_events") or []))
    lines.extend(["", "## HLO Inside Physics Scopes", ""])
    for record in summary.get("hlo_by_physics_scope") or []:
        lines.append(
            f"### {record.get('name')} {_args_suffix(record.get('args'))}".rstrip()
        )
        lines.append("")
        lines.append(f"- Scope duration: {_fmt_ms(record.get('duration_ms'))}")
        lines.append(f"- HLO total: {_fmt_ms(record.get('hlo_total_ms'))}")
        lines.append(f"- HLO events: `{record.get('hlo_event_count')}`")
        lines.append("")
        lines.append("Top modules:")
        lines.extend(_records_table(record.get("hlo_by_module") or [], ["total_ms", "count", "name"], limit=5))
        lines.append("")
        lines.append("Top ops:")
        lines.extend(_records_table(record.get("hlo_by_op") or [], ["total_ms", "count", "name"], limit=8))
        lines.append("")
    return "\n".join(lines)


def _hlo_hotspots(summary: dict[str, Any]) -> str:
    lines = ["# HLO Hotspots", "", "## By Module", ""]
    lines.extend(_records_table(summary.get("hlo_by_module") or [], ["total_ms", "max_ms", "count", "name"]))
    lines.extend(["", "## By Op", ""])
    lines.extend(_records_table(summary.get("hlo_by_op") or [], ["total_ms", "max_ms", "count", "name"]))
    lines.extend(["", "## By PJRT Run", ""])
    for record in summary.get("hlo_by_run") or []:
        modules = ", ".join(record.get("modules") or []) or "<unknown>"
        lines.append(f"### run `{record.get('run_id')}`")
        lines.append("")
        lines.append(f"- Modules: `{modules}`")
        lines.append(f"- Wait: {_fmt_ms(record.get('wait_total_ms'))}")
        lines.append(f"- Execute helper: {_fmt_ms(record.get('execute_helper_total_ms'))}")
        lines.append(f"- HLO total: {_fmt_ms(record.get('hlo_total_ms'))}")
        lines.append(f"- HLO events: `{record.get('hlo_event_count')}`")
        lines.append("")
        lines.extend(_records_table(record.get("top_ops") or [], ["total_ms", "max_ms", "count", "name"], limit=8))
        lines.append("")
    return "\n".join(lines)


def _semantic_reconstruction(semantics: dict[str, Any]) -> str:
    lines = [
        "# Semantic Reconstruction",
        "",
        f"- Measured step: {_fmt_ms(semantics.get('measured_step_ms'))}",
        "",
        "## Top-Level Production Semantics",
        "",
        "| Semantic | Duration | Fraction | Dominant labels | Dominant modules |",
        "|---|---:|---:|---|---|",
    ]
    for item in semantics.get("top_level_reconstruction") or []:
        labels = ", ".join(label.get("label", "") for label in item.get("heuristic_semantic_labels", [])[:4])
        modules = ", ".join(module.get("name", "") for module in item.get("dominant_hlo_modules", [])[:3])
        fraction = item.get("fraction_of_measured_step")
        fraction_text = f"{100.0 * fraction:.1f}%" if isinstance(fraction, (int, float)) else ""
        lines.append(
            f"| `{item.get('semantic')}` | {_fmt_ms(item.get('duration_ms'))} | {fraction_text} | {labels} | {modules} |"
        )
    lines.extend(["", "## Global HLO Semantic Heuristics", ""])
    lines.extend(
        _records_table(
            semantics.get("hlo_semantic_heuristics") or [],
            ["total_ms", "max_ms", "count", "label"],
        )
    )
    lines.extend(["", "## Stage-Internal Source Model", ""])
    for stage in semantics.get("stage_internal_source_model") or []:
        lines.append(f"### Stage {stage.get('stage')}")
        lines.append("")
        lines.append(f"- Duration: {_fmt_ms(stage.get('stage_duration_ms'))}")
        lines.append(f"- Expected module: `{stage.get('expected_stage_module')}`")
        lines.append(f"- Evidence modules: `{', '.join(stage.get('compiled_module_evidence') or [])}`")
        lines.append("")
        lines.append("| Source segment | Candidate HLO labels | Timing |")
        lines.append("|---|---|---|")
        for segment in stage.get("segments_in_source_order") or []:
            labels = ", ".join(label.get("label", "") for label in segment.get("candidate_hlo_labels", [])[:4])
            lines.append(
                f"| `{segment.get('segment')}` | {labels or 'none'} | {segment.get('timing')} |"
            )
        lines.append("")
    return "\n".join(lines)


def _xprof_tables(summary: dict[str, Any]) -> str:
    tools = summary.get("xplane_tool_summaries") or {}
    lines = ["# XProf Tool Tables", ""]
    available = tools.get("available_tools")
    if available:
        lines.append(f"- Available tools: `{', '.join(available)}`")
        lines.append("")
    for tool, payload in tools.items():
        if tool == "available_tools":
            continue
        lines.append(f"## {tool}")
        lines.append("")
        if isinstance(payload, dict) and payload.get("error"):
            lines.append(f"- Error: `{payload['error']}`")
            lines.append("")
            continue
        tables = payload.get("tables") if isinstance(payload, dict) else None
        if tables is None:
            tables = [payload] if isinstance(payload, dict) else []
        for index, table in enumerate(tables):
            if not isinstance(table, dict):
                continue
            if len(tables) > 1:
                lines.append(f"### Table {index + 1}")
                lines.append("")
            props = table.get("properties")
            if isinstance(props, dict) and props:
                interesting = {
                    key: value
                    for key, value in props.items()
                    if key.endswith("_percent") or "time" in key or "latency" in key
                }
                for key, value in sorted(interesting.items())[:12]:
                    lines.append(f"- `{key}`: `{value}`")
                if interesting:
                    lines.append("")
            rows = table.get("top_rows") or []
            if rows:
                keys = list(rows[0].keys())[:8]
                lines.extend(_generic_table(rows, keys))
            else:
                lines.append(f"- Rows: `{table.get('row_count', 0)}`")
            lines.append("")
    return "\n".join(lines)


def _event_table(records: list[dict[str, Any]]) -> list[str]:
    lines = ["| Duration | Name | Args |", "|---:|---|---|"]
    for record in records:
        lines.append(
            f"| {_fmt_ms(record.get('duration_ms'))} | `{record.get('name')}` | `{record.get('args') or ''}` |"
        )
    if len(lines) == 2:
        lines.append("|  |  |  |")
    return lines


def _records_table(records: list[dict[str, Any]], keys: list[str], *, limit: int | None = None) -> list[str]:
    rows = records[:limit] if limit is not None else records
    return _generic_table(rows, keys)


def _generic_table(records: list[dict[str, Any]], keys: list[str]) -> list[str]:
    if not records:
        return ["_No records._"]
    lines = [
        "| " + " | ".join(keys) + " |",
        "| " + " | ".join("---:" if key.endswith("_ms") or key == "count" else "---" for key in keys) + " |",
    ]
    for record in records:
        values = []
        for key in keys:
            value = record.get(key, "")
            if key.endswith("_ms"):
                values.append(_fmt_ms(value))
            elif isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(f"`{value}`" if key in {"name", "label", "operation", "hlo_op_name"} else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _fmt_ms(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.3f} ms"
    return ""


def _args_suffix(args: Any) -> str:
    if not args:
        return ""
    return f" `{args}`"


if __name__ == "__main__":
    raise SystemExit(main())
