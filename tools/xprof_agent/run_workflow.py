#!/usr/bin/env python
"""Run the hinted raw-XProf analysis workflow and emit Markdown reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from analyze_xprof_trace import analyze_trace  # noqa: E402
from reconstruct_production_semantics import reconstruct_semantics  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Trace file or session directory.")
    parser.add_argument("--hints", type=Path, required=True, help="Hint JSON from generate_hints.py.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top", type=int, default=25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trace = _resolve_trace(args.trace)
    hints = json.loads(args.hints.read_text(encoding="utf-8"))
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    regexes = list(hints.get("event_name_regexes") or [])
    summary = analyze_trace(trace, top_n=int(args.top), name_regexes=regexes)
    semantics = reconstruct_semantics(trace, top_ops=int(args.top))
    hinted = _apply_hints(summary, semantics, hints)

    _write_json(out_dir / "hints.json", hints)
    _write_json(out_dir / "summary.json", summary)
    _write_json(out_dir / "semantic_reconstruction.json", semantics)
    _write_json(out_dir / "hinted_findings.json", hinted)

    docs = {
        "README.md": _readme(trace, args.hints),
        "00_agent_brief.md": _agent_brief(summary, semantics, hinted),
        "01_hinted_findings.md": _hinted_findings_md(hinted),
        "02_physics_timeline.md": _physics_timeline_md(summary),
        "03_hlo_hotspots.md": _hlo_hotspots_md(summary),
        "04_semantic_reconstruction.md": _semantic_reconstruction_md(semantics),
        "05_source_hints.md": _source_hints_md(hints),
    }
    for name, content in docs.items():
        (out_dir / name).write_text(content.rstrip() + "\n", encoding="utf-8")

    print(f"trace: {trace}")
    print(f"hints: {args.hints}")
    print(f"wrote: {out_dir}")
    for name in docs:
        print(f"  {name}")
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


def _apply_hints(
    summary: dict[str, Any],
    semantics: dict[str, Any],
    hints: dict[str, Any],
) -> dict[str, Any]:
    semantic_rules = hints.get("semantic_rules") or []
    hlo_ops = summary.get("hlo_by_op") or []
    modules = summary.get("hlo_by_module") or []
    module_expectations = hints.get("expected_modules") or []
    return {
        "schema": "genejax.xprof_agent_hinted_findings.v1",
        "rule_hits": [_rule_hits(rule, hlo_ops) for rule in semantic_rules],
        "optimization_hypotheses": _optimization_hypotheses(summary, semantics, semantic_rules, hlo_ops),
        "expected_module_hits": _expected_module_hits(modules, module_expectations),
        "physics_scope_modules": _physics_scope_modules(summary, module_expectations),
        "top_level_semantics": semantics.get("top_level_reconstruction") or [],
        "agent_notes": hints.get("agent_notes") or [],
    }


def _rule_hits(rule: dict[str, Any], hlo_ops: list[dict[str, Any]]) -> dict[str, Any]:
    patterns = [str(pattern).lower() for pattern in rule.get("patterns") or []]
    exclude_patterns = [str(pattern).lower() for pattern in rule.get("exclude_patterns") or []]
    hits = []
    total_ms = 0.0
    for op in hlo_ops:
        name = str(op.get("name", "")).lower()
        if any(pattern in name for pattern in patterns) and not any(pattern in name for pattern in exclude_patterns):
            hits.append(op)
            total_ms += float(op.get("total_ms") or 0.0)
    return {
        "label": rule.get("label"),
        "patterns": rule.get("patterns") or [],
        "exclude_patterns": rule.get("exclude_patterns") or [],
        "physics_segments": rule.get("physics_segments") or [],
        "optimization_focus": rule.get("optimization_focus"),
        "candidate_actions": rule.get("candidate_actions") or [],
        "matched_total_ms": total_ms,
        "matched_ops": hits[:12],
    }


def _optimization_hypotheses(
    summary: dict[str, Any],
    semantics: dict[str, Any],
    rules: list[dict[str, Any]],
    hlo_ops: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    measured_ms = float((summary.get("coverage") or {}).get("measured_step_total_ms") or 0.0)
    top_level = semantics.get("top_level_reconstruction") or []
    stage_fraction = sum(
        float(item.get("fraction_of_measured_step") or 0.0)
        for item in top_level
        if str(item.get("semantic", "")).startswith("rk4_stage")
    )
    hypotheses = []
    for rule in rules:
        hit = _rule_hits(rule, hlo_ops)
        total_ms = float(hit.get("matched_total_ms") or 0.0)
        if total_ms <= 0.0:
            continue
        fraction = total_ms / measured_ms if measured_ms > 0 else None
        confidence = _hypothesis_confidence(rule, hit, stage_fraction)
        hypotheses.append(
            {
                "focus": rule.get("optimization_focus") or rule.get("label"),
                "label": rule.get("label"),
                "impact_ms": total_ms,
                "fraction_of_measured_step": fraction,
                "confidence": confidence,
                "evidence": _hypothesis_evidence(hit, top_level, stage_fraction),
                "suggested_experiments": rule.get("candidate_actions") or [],
                "matched_ops": hit.get("matched_ops") or [],
                "physics_segments": rule.get("physics_segments") or [],
            }
        )
    hypotheses.sort(
        key=lambda item: (
            float(item.get("impact_ms") or 0.0),
            {"high": 3, "medium": 2, "low": 1}.get(str(item.get("confidence")), 0),
        ),
        reverse=True,
    )
    return hypotheses


def _hypothesis_confidence(rule: dict[str, Any], hit: dict[str, Any], stage_fraction: float) -> str:
    label = str(rule.get("label", ""))
    matched_ops = hit.get("matched_ops") or []
    if label in {"stencil_or_advection_update", "reduction", "iterative_solver_loop", "linear_solver_or_gmg"}:
        return "high" if stage_fraction > 0.7 and matched_ops else "medium"
    if label in {"copy_or_layout", "broadcast_elementwise"}:
        return "medium" if matched_ops else "low"
    return "medium"


def _hypothesis_evidence(
    hit: dict[str, Any],
    top_level: list[dict[str, Any]],
    stage_fraction: float,
) -> list[str]:
    evidence = [
        f"Matched HLO op total is {_fmt_ms(hit.get('matched_total_ms'))}.",
        f"RK stages account for {100.0 * stage_fraction:.1f}% of measured step.",
    ]
    ops = hit.get("matched_ops") or []
    if ops:
        top = ops[0]
        evidence.append(
            f"Top matched op is {top.get('name')} with {_fmt_ms(top.get('total_ms'))} total."
        )
    dominant_stage = next(
        (item for item in top_level if str(item.get("semantic", "")).startswith("rk4_stage")),
        None,
    )
    if dominant_stage:
        evidence.append(
            f"Largest stage scope is {dominant_stage.get('semantic')} at {_fmt_ms(dominant_stage.get('duration_ms'))}."
        )
    return evidence


def _expected_module_hits(
    modules: list[dict[str, Any]],
    expectations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_name = {record.get("name"): record for record in modules}
    hits = []
    for expectation in expectations:
        module = expectation.get("module")
        record = by_name.get(module)
        hits.append(
            {
                "module": module,
                "semantic": expectation.get("semantic"),
                "found": record is not None,
                "record": record,
            }
        )
    return hits


def _physics_scope_modules(
    summary: dict[str, Any],
    expectations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    expected = {item.get("module"): item.get("semantic") for item in expectations}
    records = []
    for scope in summary.get("hlo_by_physics_scope") or []:
        modules = []
        for module in scope.get("hlo_by_module") or []:
            modules.append(
                {
                    **module,
                    "expected_semantic": expected.get(module.get("name")),
                }
            )
        records.append(
            {
                "scope": scope.get("name"),
                "args": scope.get("args"),
                "duration_ms": scope.get("duration_ms"),
                "hlo_total_ms": scope.get("hlo_total_ms"),
                "modules": modules,
            }
        )
    return records


def _readme(trace: Path, hints: Path) -> str:
    return "\n".join(
        [
            "# GeneJAX XProf Agent Workflow Report",
            "",
            f"- Trace: `{trace}`",
            f"- Hints: `{hints}`",
            "",
            "Read these files in order:",
            "",
            "1. `00_agent_brief.md`",
            "2. `01_hinted_findings.md`",
            "3. `03_hlo_hotspots.md`",
            "4. `04_semantic_reconstruction.md`",
            "",
            "JSON sidecars contain the full structured data.",
        ]
    )


def _agent_brief(summary: dict[str, Any], semantics: dict[str, Any], hinted: dict[str, Any]) -> str:
    coverage = summary.get("coverage") or {}
    lines = [
        "# Agent Brief",
        "",
        "## Timing Envelope",
        "",
        f"- Measured step: {_fmt_ms(coverage.get('measured_step_total_ms'))}",
        f"- Physics annotations: {_fmt_ms(coverage.get('genejax_physics_total_ms'))}",
        f"- HLO event total: {_fmt_ms(coverage.get('hlo_event_total_ms'))}",
        f"- Host wait markers: {_fmt_ms(coverage.get('host_wait_marker_total_ms'))}",
        "",
        "## Trace-Derived Observations",
        "",
    ]
    for insight in summary.get("insights") or []:
        lines.append(f"- {insight}")
    lines.extend(["", "## Optimization Hypotheses", ""])
    for item in (hinted.get("optimization_hypotheses") or [])[:6]:
        lines.append(
            f"- `{item.get('label')}` {item.get('confidence')} confidence: "
            f"{item.get('focus')} impact={_fmt_ms(item.get('impact_ms'))}"
        )
    lines.extend(["", "## Interpretation Contract", ""])
    for note in semantics.get("notes") or hinted.get("agent_notes") or []:
        lines.append(f"- {note}")
    return "\n".join(lines)


def _hinted_findings_md(hinted: dict[str, Any]) -> str:
    lines = ["# Hinted Findings", "", "## Optimization Hypotheses", ""]
    for item in hinted.get("optimization_hypotheses") or []:
        fraction = item.get("fraction_of_measured_step")
        fraction_text = f"{100.0 * fraction:.1f}%" if isinstance(fraction, (int, float)) else ""
        lines.append(f"### {item.get('focus')}")
        lines.append("")
        lines.append(f"- Label: `{item.get('label')}`")
        lines.append(f"- Estimated impact: {_fmt_ms(item.get('impact_ms'))} ({fraction_text} of measured step)")
        lines.append(f"- Confidence: `{item.get('confidence')}`")
        lines.append(f"- Related physics segments: `{', '.join(item.get('physics_segments') or [])}`")
        lines.append("")
        lines.append("Evidence:")
        for evidence in item.get("evidence") or []:
            lines.append(f"- {evidence}")
        lines.append("")
        lines.append("Suggested experiments:")
        for experiment in item.get("suggested_experiments") or []:
            lines.append(f"- {experiment}")
        lines.append("")
        lines.append("Matched ops:")
        lines.extend(_table(item.get("matched_ops") or [], ["total_ms", "max_ms", "count", "name"], limit=8))
        lines.append("")

    lines.extend(["", "## Rule Hits", ""])
    lines.extend(
        [
            "| Label | Matched total | Optimization focus | Physics segments | Top matched ops |",
            "|---|---:|---|---|---|",
        ]
    )
    for hit in sorted(hinted.get("rule_hits") or [], key=lambda item: item.get("matched_total_ms") or 0.0, reverse=True):
        ops = ", ".join(str(op.get("name")) for op in hit.get("matched_ops", [])[:5])
        lines.append(
            f"| `{hit.get('label')}` | {_fmt_ms(hit.get('matched_total_ms'))} | "
            f"{hit.get('optimization_focus') or ''} | "
            f"{', '.join(hit.get('physics_segments') or [])} | {ops} |"
        )
    lines.extend(["", "## Expected Module Hits", ""])
    lines.extend(["| Module | Semantic | Found | Total |", "|---|---|---:|---:|"])
    for hit in hinted.get("expected_module_hits") or []:
        record = hit.get("record") or {}
        lines.append(
            f"| `{hit.get('module')}` | `{hit.get('semantic')}` | {hit.get('found')} | {_fmt_ms(record.get('total_ms'))} |"
        )
    lines.extend(["", "## Physics Scope Modules", ""])
    for scope in hinted.get("physics_scope_modules") or []:
        lines.append(f"### {scope.get('scope')} {_args(scope.get('args'))}".rstrip())
        lines.append("")
        lines.append(f"- Duration: {_fmt_ms(scope.get('duration_ms'))}")
        lines.append(f"- HLO total: {_fmt_ms(scope.get('hlo_total_ms'))}")
        lines.append("")
        lines.extend(_table(scope.get("modules") or [], ["total_ms", "count", "name", "expected_semantic"], limit=8))
        lines.append("")
    return "\n".join(lines)


def _physics_timeline_md(summary: dict[str, Any]) -> str:
    lines = ["# Physics Timeline", "", "## Physics Events", ""]
    lines.extend(["| Duration | Name | Args |", "|---:|---|---|"])
    for event in summary.get("genejax_physics_events") or []:
        lines.append(f"| {_fmt_ms(event.get('duration_ms'))} | `{event.get('name')}` | `{event.get('args') or ''}` |")
    lines.extend(["", "## HLO Inside Physics Scopes", ""])
    for scope in summary.get("hlo_by_physics_scope") or []:
        lines.append(f"### {scope.get('name')} {_args(scope.get('args'))}".rstrip())
        lines.append("")
        lines.append(f"- Scope duration: {_fmt_ms(scope.get('duration_ms'))}")
        lines.append(f"- HLO total: {_fmt_ms(scope.get('hlo_total_ms'))}")
        lines.append("")
        lines.append("Top ops:")
        lines.extend(_table(scope.get("hlo_by_op") or [], ["total_ms", "count", "name"], limit=8))
        lines.append("")
    return "\n".join(lines)


def _hlo_hotspots_md(summary: dict[str, Any]) -> str:
    lines = ["# HLO Hotspots", "", "## By Module", ""]
    lines.extend(_table(summary.get("hlo_by_module") or [], ["total_ms", "max_ms", "count", "name"]))
    lines.extend(["", "## By Op", ""])
    lines.extend(_table(summary.get("hlo_by_op") or [], ["total_ms", "max_ms", "count", "name"]))
    lines.extend(["", "## By Run", ""])
    for run in summary.get("hlo_by_run") or []:
        modules = ", ".join(run.get("modules") or [])
        lines.append(f"### run `{run.get('run_id')}`")
        lines.append("")
        lines.append(f"- Modules: `{modules}`")
        lines.append(f"- Wait: {_fmt_ms(run.get('wait_total_ms'))}")
        lines.append(f"- HLO total: {_fmt_ms(run.get('hlo_total_ms'))}")
        lines.append("")
        lines.extend(_table(run.get("top_ops") or [], ["total_ms", "max_ms", "count", "name"], limit=8))
        lines.append("")
    return "\n".join(lines)


def _semantic_reconstruction_md(semantics: dict[str, Any]) -> str:
    lines = ["# Semantic Reconstruction", "", "## Top-Level", ""]
    lines.extend(["| Semantic | Duration | Fraction | Labels | Modules |", "|---|---:|---:|---|---|"])
    for item in semantics.get("top_level_reconstruction") or []:
        fraction = item.get("fraction_of_measured_step")
        fraction_text = f"{100.0 * fraction:.1f}%" if isinstance(fraction, (int, float)) else ""
        labels = ", ".join(label.get("label", "") for label in item.get("heuristic_semantic_labels", [])[:4])
        modules = ", ".join(module.get("name", "") for module in item.get("dominant_hlo_modules", [])[:3])
        lines.append(f"| `{item.get('semantic')}` | {_fmt_ms(item.get('duration_ms'))} | {fraction_text} | {labels} | {modules} |")
    lines.extend(["", "## Global HLO Semantic Heuristics", ""])
    lines.extend(_table(semantics.get("hlo_semantic_heuristics") or [], ["total_ms", "max_ms", "count", "label"]))
    lines.extend(["", "## Stage-Internal Source Model", ""])
    for stage in semantics.get("stage_internal_source_model") or []:
        lines.append(f"### Stage {stage.get('stage')}")
        lines.append("")
        lines.append(f"- Duration: {_fmt_ms(stage.get('stage_duration_ms'))}")
        lines.append(f"- Expected module: `{stage.get('expected_stage_module')}`")
        lines.append("")
        lines.extend(["| Segment | Candidate labels | Timing |", "|---|---|---|"])
        for segment in stage.get("segments_in_source_order") or []:
            labels = ", ".join(label.get("label", "") for label in segment.get("candidate_hlo_labels", [])[:4])
            lines.append(f"| `{segment.get('segment')}` | {labels or 'none'} | {segment.get('timing')} |")
        lines.append("")
    return "\n".join(lines)


def _source_hints_md(hints: dict[str, Any]) -> str:
    lines = ["# Source Hints", "", "## Semantic Rules", ""]
    lines.extend(["| Label | Patterns | Physics segments |", "|---|---|---|"])
    for rule in hints.get("semantic_rules") or []:
        lines.append(
            f"| `{rule.get('label')}` | `{', '.join(rule.get('patterns') or [])}` | "
            f"{', '.join(rule.get('physics_segments') or [])} |"
        )
    lines.extend(["", "## Source Facts", ""])
    for fact in hints.get("source_facts") or []:
        lines.append(f"### `{fact.get('path')}`")
        lines.append("")
        scopes = fact.get("named_scopes") or []
        annotations = fact.get("trace_annotations") or []
        jits = fact.get("jit_functions") or []
        if scopes:
            lines.append("- Named scopes: " + ", ".join(f"`{item['name']}`:{item['line']}" for item in scopes[:20]))
        if annotations:
            lines.append("- Trace annotations: " + ", ".join(f"`{item['name']}`:{item['line']}" for item in annotations[:20]))
        if jits:
            lines.append("- JIT functions: " + ", ".join(f"`{item['name']}`:{item['line']}" for item in jits[:20]))
        lines.append("")
    return "\n".join(lines)


def _table(records: list[dict[str, Any]], keys: list[str], *, limit: int | None = None) -> list[str]:
    rows = records[:limit] if limit is not None else records
    if not rows:
        return ["_No records._"]
    lines = [
        "| " + " | ".join(keys) + " |",
        "| " + " | ".join("---:" if key.endswith("_ms") or key == "count" else "---" for key in keys) + " |",
    ]
    for row in rows:
        values = []
        for key in keys:
            value = row.get(key, "")
            if key.endswith("_ms"):
                values.append(_fmt_ms(value))
            elif key in {"name", "label", "expected_semantic"}:
                values.append(f"`{value}`" if value else "")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _fmt_ms(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.3f} ms"
    return ""


def _args(args: Any) -> str:
    return f"`{args}`" if args else ""


if __name__ == "__main__":
    raise SystemExit(main())
