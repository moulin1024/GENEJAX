#!/usr/bin/env python
"""Run the hinted raw-XProf analysis workflow and emit Markdown reports."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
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
    parser.add_argument(
        "--xla-dump-dir",
        type=Path,
        default=None,
        help="Optional XLA dump directory to scan for command-buffer/HLO mapping clues.",
    )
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
    command_buffers = _command_buffer_analysis(summary, xla_dump_dir=args.xla_dump_dir, top_n=int(args.top))

    _write_json(out_dir / "hints.json", hints)
    _write_json(out_dir / "summary.json", summary)
    _write_json(out_dir / "semantic_reconstruction.json", semantics)
    _write_json(out_dir / "hinted_findings.json", hinted)
    _write_json(out_dir / "command_buffers.json", command_buffers)

    docs = {
        "README.md": _readme(trace, args.hints),
        "00_agent_brief.md": _agent_brief(summary, semantics, hinted),
        "01_hinted_findings.md": _hinted_findings_md(hinted),
        "02_physics_timeline.md": _physics_timeline_md(summary),
        "03_hlo_hotspots.md": _hlo_hotspots_md(summary),
        "04_semantic_reconstruction.md": _semantic_reconstruction_md(semantics),
        "05_source_hints.md": _source_hints_md(hints),
        "06_command_buffers.md": _command_buffers_md(command_buffers),
        "07_xla_dump_mapping.md": _xla_dump_mapping_md(command_buffers, args.xla_dump_dir),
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


def _command_buffer_analysis(
    summary: dict[str, Any],
    *,
    xla_dump_dir: Path | None,
    top_n: int,
) -> dict[str, Any]:
    scopes = summary.get("hlo_by_physics_scope") or []
    records = []
    by_scope: dict[str, dict[str, Any]] = {}
    by_stage: dict[str, dict[str, Any]] = {}
    by_command: dict[str, dict[str, Any]] = {}

    for scope in scopes:
        scope_name = str(scope.get("name") or "")
        args = scope.get("args") or {}
        stage = str(args.get("stage", "")) if isinstance(args, dict) else ""
        scope_key = f"{scope_name}[stage={stage}]" if stage else scope_name
        commands = [_command_record(op, scope=scope) for op in scope.get("hlo_by_op") or [] if _is_command_buffer(op)]
        if not commands:
            continue
        records.extend(commands)

        scope_group = by_scope.setdefault(
            scope_key,
            {
                "scope": scope_name,
                "stage": stage,
                "scope_count": 0,
                "scope_duration_ms_total": 0.0,
                "command_total_ms": 0.0,
                "commands": {},
            },
        )
        scope_group["scope_count"] += 1
        scope_group["scope_duration_ms_total"] += float(scope.get("duration_ms") or 0.0)

        if scope_name == "genejax.physics.rk4_stage":
            stage_group = by_stage.setdefault(
                stage,
                {
                    "stage": stage,
                    "scope_count": 0,
                    "scope_duration_ms_total": 0.0,
                    "hlo_total_ms": 0.0,
                    "command_total_ms": 0.0,
                    "commands": {},
                },
            )
            stage_group["scope_count"] += 1
            stage_group["scope_duration_ms_total"] += float(scope.get("duration_ms") or 0.0)
            stage_group["hlo_total_ms"] += float(scope.get("hlo_total_ms") or 0.0)
        else:
            stage_group = None

        for command in commands:
            _merge_command(scope_group["commands"], command)
            scope_group["command_total_ms"] += command["total_ms"]
            _merge_command(by_command, command)
            if stage_group is not None:
                _merge_command(stage_group["commands"], command)
                stage_group["command_total_ms"] += command["total_ms"]

    scope_records = [_finalize_scope_group(group, top_n=top_n) for group in by_scope.values()]
    scope_records.sort(key=lambda item: item["command_total_ms"], reverse=True)
    stage_records = [_finalize_stage_group(group, top_n=top_n) for group in by_stage.values()]
    stage_records.sort(key=lambda item: _stage_sort_key(item["stage"]))
    command_records = [_finalize_command_group(name, group) for name, group in by_command.items()]
    command_records.sort(key=lambda item: item["total_ms"], reverse=True)

    return {
        "schema": "genejax.xprof_agent_command_buffers.v1",
        "trace": summary.get("trace"),
        "input_format": summary.get("input_format"),
        "top_commands": command_records[:top_n],
        "by_physics_scope": scope_records,
        "by_rk_stage": stage_records,
        "stage_comparison": _stage_comparison(stage_records, top_n=top_n),
        "xla_dump_dir": str(xla_dump_dir) if xla_dump_dir is not None else None,
        "xla_dump_mapping": _scan_xla_dump_mapping(xla_dump_dir, command_records[:top_n]) if xla_dump_dir else [],
        "xla_dump_semantic_mapping": _map_command_buffers_from_xla_dump(
            xla_dump_dir,
            command_records[:top_n],
            top_n=top_n,
        )
        if xla_dump_dir
        else [],
        "notes": [
            "command_buffer_* names are GPU/XLA launch containers; they are not physical semantics by themselves.",
            "Scope attribution uses HLO event midpoint inside genejax.physics.* trace intervals.",
            "Per-call time is total_ms/count from trace events, not a direct kernel occupancy metric.",
            "XLA dump semantic mapping is heuristic: thunk children are matched to same-module HLO instructions by profile annotation.",
        ],
    }


def _is_command_buffer(op: dict[str, Any]) -> bool:
    name = str(op.get("name", ""))
    return name.startswith("command_buffer_")


def _command_record(op: dict[str, Any], *, scope: dict[str, Any]) -> dict[str, Any]:
    count = int(op.get("count") or 0)
    total_ms = float(op.get("total_ms") or 0.0)
    return {
        "name": str(op.get("name")),
        "total_ms": total_ms,
        "max_ms": float(op.get("max_ms") or 0.0),
        "mean_ms": total_ms / count if count else 0.0,
        "count": count,
        "scope": scope.get("name"),
        "args": scope.get("args"),
    }


def _merge_command(group: dict[str, Any], command: dict[str, Any]) -> None:
    item = group.setdefault(
        command["name"],
        {
            "name": command["name"],
            "total_ms": 0.0,
            "max_ms": 0.0,
            "count": 0,
            "scopes": set(),
        },
    )
    item["total_ms"] += float(command.get("total_ms") or 0.0)
    item["max_ms"] = max(float(item["max_ms"]), float(command.get("max_ms") or 0.0))
    item["count"] += int(command.get("count") or 0)
    scope = command.get("scope")
    if scope:
        item["scopes"].add(str(scope))


def _finalize_command_group(name: str, group: dict[str, Any]) -> dict[str, Any]:
    count = int(group.get("count") or 0)
    return {
        "name": name,
        "total_ms": float(group.get("total_ms") or 0.0),
        "max_ms": float(group.get("max_ms") or 0.0),
        "mean_ms": float(group.get("total_ms") or 0.0) / count if count else 0.0,
        "count": count,
        "scopes": sorted(group.get("scopes") or []),
    }


def _finalize_scope_group(group: dict[str, Any], *, top_n: int) -> dict[str, Any]:
    commands = [_finalize_command_group(name, item) for name, item in group["commands"].items()]
    commands.sort(key=lambda item: item["total_ms"], reverse=True)
    scope_count = int(group.get("scope_count") or 0)
    return {
        "scope": group["scope"],
        "stage": group.get("stage"),
        "scope_count": scope_count,
        "scope_duration_ms_total": float(group.get("scope_duration_ms_total") or 0.0),
        "scope_duration_ms_mean": float(group.get("scope_duration_ms_total") or 0.0) / scope_count if scope_count else 0.0,
        "command_total_ms": float(group.get("command_total_ms") or 0.0),
        "top_commands": commands[:top_n],
    }


def _finalize_stage_group(group: dict[str, Any], *, top_n: int) -> dict[str, Any]:
    commands = [_finalize_command_group(name, item) for name, item in group["commands"].items()]
    commands.sort(key=lambda item: item["total_ms"], reverse=True)
    scope_count = int(group.get("scope_count") or 0)
    return {
        "stage": group["stage"],
        "scope_count": scope_count,
        "scope_duration_ms_total": float(group.get("scope_duration_ms_total") or 0.0),
        "scope_duration_ms_mean": float(group.get("scope_duration_ms_total") or 0.0) / scope_count if scope_count else 0.0,
        "hlo_total_ms": float(group.get("hlo_total_ms") or 0.0),
        "command_total_ms": float(group.get("command_total_ms") or 0.0),
        "top_commands": commands[:top_n],
    }


def _stage_comparison(stage_records: list[dict[str, Any]], *, top_n: int) -> list[dict[str, Any]]:
    command_totals: dict[str, float] = {}
    for stage in stage_records:
        for command in stage.get("top_commands") or []:
            name = command.get("name")
            if name:
                command_totals[str(name)] = command_totals.get(str(name), 0.0) + float(command.get("total_ms") or 0.0)
    command_names = [
        name
        for name, _total in sorted(command_totals.items(), key=lambda item: item[1], reverse=True)
    ]
    rows = []
    for name in command_names[:top_n]:
        row = {"command": name, "stages": {}}
        for stage in stage_records:
            stage_id = str(stage.get("stage"))
            command = next((item for item in stage.get("top_commands") or [] if item.get("name") == name), None)
            if command is None:
                row["stages"][stage_id] = {"total_ms": 0.0, "count": 0, "mean_ms": 0.0, "max_ms": 0.0}
            else:
                row["stages"][stage_id] = {
                    "total_ms": command.get("total_ms"),
                    "count": command.get("count"),
                    "mean_ms": command.get("mean_ms"),
                    "max_ms": command.get("max_ms"),
                }
        rows.append(row)
    return rows


def _stage_sort_key(stage: Any) -> tuple[int, str]:
    text = str(stage)
    return (int(text) if text.isdigit() else 999, text)


def _scan_xla_dump_mapping(xla_dump_dir: Path | None, commands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if xla_dump_dir is None or not xla_dump_dir.exists():
        return []
    names = [str(command.get("name")) for command in commands]
    files = [path for path in xla_dump_dir.rglob("*") if path.is_file() and path.stat().st_size < 20_000_000]
    mappings = []
    for name in names:
        hits = []
        for path in files:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            index = text.find(name)
            if index < 0:
                continue
            start = max(0, index - 400)
            end = min(len(text), index + 800)
            hits.append({"file": str(path), "snippet": text[start:end]})
            if len(hits) >= 8:
                break
        mappings.append({"command": name, "hits": hits})
    return mappings


def _map_command_buffers_from_xla_dump(
    xla_dump_dir: Path | None,
    commands: list[dict[str, Any]],
    *,
    top_n: int,
) -> list[dict[str, Any]]:
    if xla_dump_dir is None or not xla_dump_dir.exists():
        return []

    wanted = {str(command.get("name")) for command in commands if command.get("name")}
    if not wanted:
        return []

    module_files = _xla_dump_module_files(xla_dump_dir)
    mappings: dict[str, dict[str, Any]] = {
        name: {
            "command": name,
            "occurrences": [],
            "source_scope_totals": Counter(),
            "op_name_totals": Counter(),
            "child_annotation_totals": Counter(),
            "thunk_kind_totals": Counter(),
            "matched_child_count": 0,
            "unmatched_child_count": 0,
        }
        for name in wanted
    }

    for module_key, files in module_files.items():
        thunk_file = files.get("thunk")
        if thunk_file is None:
            continue
        try:
            entries = _parse_thunk_metadata(thunk_file)
        except OSError:
            continue
        if not entries:
            continue
        command_children = _command_children_from_thunks(entries, wanted)
        if not command_children:
            continue

        hlo_index = _hlo_metadata_index(files.get("hlo", []))
        for command, children in command_children.items():
            item = mappings[command]
            child_records = []
            source_counter: Counter[str] = Counter()
            op_counter: Counter[str] = Counter()
            annotation_counter: Counter[str] = Counter()
            kind_counter: Counter[str] = Counter()
            matched_count = 0
            unmatched_count = 0
            for child in children:
                annotation = child.get("profile_annotation") or ""
                kind = child.get("thunk_kind") or ""
                annotation_counter[annotation or "<empty>"] += 1
                kind_counter[kind or "<unknown>"] += 1
                matches = _hlo_matches_for_annotation(hlo_index, annotation)
                if matches:
                    matched_count += 1
                    for match in matches[:8]:
                        source = _source_scope_from_op_name(match.get("op_name") or "")
                        source_counter[source] += 1
                        op_counter[match.get("op_name") or "<no op_name>"] += 1
                else:
                    unmatched_count += 1
                child_records.append(
                    {
                        "annotation": annotation,
                        "thunk_id": child.get("thunk_id"),
                        "thunk_kind": kind,
                        "matched_hlo_count": len(matches),
                        "top_source_scopes": _counter_records(
                            Counter(_source_scope_from_op_name(match.get("op_name") or "") for match in matches[:8]),
                            top_n=4,
                        ),
                        "top_op_names": [match.get("op_name") for match in matches[:4] if match.get("op_name")],
                    }
                )

            item["occurrences"].append(
                {
                    "module": module_key,
                    "thunk_file": str(thunk_file),
                    "hlo_files": [str(path) for path in files.get("hlo", [])],
                    "child_count": len(children),
                    "matched_child_count": matched_count,
                    "unmatched_child_count": unmatched_count,
                    "top_source_scopes": _counter_records(source_counter, top_n=top_n),
                    "top_child_annotations": _counter_records(annotation_counter, top_n=top_n),
                    "thunk_kinds": _counter_records(kind_counter, top_n=top_n),
                    "children": child_records[: max(0, top_n)],
                }
            )
            item["source_scope_totals"].update(source_counter)
            item["op_name_totals"].update(op_counter)
            item["child_annotation_totals"].update(annotation_counter)
            item["thunk_kind_totals"].update(kind_counter)
            item["matched_child_count"] += matched_count
            item["unmatched_child_count"] += unmatched_count

    results = []
    command_totals = {str(command.get("name")): float(command.get("total_ms") or 0.0) for command in commands}
    for command, item in mappings.items():
        if not item["occurrences"]:
            results.append(
                {
                    "command": command,
                    "trace_total_ms": command_totals.get(command, 0.0),
                    "occurrences": [],
                    "top_source_scopes": [],
                    "top_op_names": [],
                    "top_child_annotations": [],
                    "thunk_kinds": [],
                    "matched_child_count": 0,
                    "unmatched_child_count": 0,
                }
            )
            continue
        source_totals = item["source_scope_totals"]
        op_totals = item["op_name_totals"]
        annotation_totals = item["child_annotation_totals"]
        kind_totals = item["thunk_kind_totals"]
        results.append(
            {
                "command": command,
                "trace_total_ms": command_totals.get(command, 0.0),
                "occurrence_count": len(item["occurrences"]),
                "matched_child_count": item["matched_child_count"],
                "unmatched_child_count": item["unmatched_child_count"],
                "top_source_scopes": _counter_records(source_totals, top_n=top_n),
                "top_op_names": _counter_records(op_totals, top_n=top_n),
                "top_child_annotations": _counter_records(annotation_totals, top_n=top_n),
                "thunk_kinds": _counter_records(kind_totals, top_n=top_n),
                "occurrences": item["occurrences"],
            }
        )
    results.sort(key=lambda record: record.get("trace_total_ms") or 0.0, reverse=True)
    return results


def _xla_dump_module_files(xla_dump_dir: Path) -> dict[str, dict[str, Any]]:
    modules: dict[str, dict[str, Any]] = defaultdict(lambda: {"hlo": []})
    for path in xla_dump_dir.rglob("*.txt"):
        if path.stat().st_size >= 50_000_000:
            continue
        name = path.name
        if ".module_" not in name:
            continue
        if name.endswith(".thunk_metadata.txt"):
            key = name[: -len(".thunk_metadata.txt")]
            modules[key]["thunk"] = path
        elif name.endswith("after_optimizations.txt"):
            key = name.split(".sm_")[0]
            modules[key]["hlo"].append(path)
    return modules


def _parse_thunk_metadata(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    blocks = _metadata_blocks(text, "thunk_metadata")
    entries = []
    for block in blocks:
        annotation_match = re.search(r'profile_annotation:\s*"([^"]*)"', block)
        thunk_id_match = re.search(r"thunk_id:\s*(\d+)", block)
        kind_match = re.search(r'thunk_kind:\s*"?(k[A-Za-z0-9_]+)"?', block)
        entries.append(
            {
                "profile_annotation": annotation_match.group(1) if annotation_match else "",
                "thunk_id": int(thunk_id_match.group(1)) if thunk_id_match else None,
                "thunk_kind": kind_match.group(1) if kind_match else "",
            }
        )
    return entries


def _metadata_blocks(text: str, marker: str) -> list[str]:
    blocks = []
    start_pattern = re.compile(rf"^{re.escape(marker)}\s*\{{", re.MULTILINE)
    for match in start_pattern.finditer(text):
        start = match.start()
        brace_depth = 0
        for index in range(match.start(), len(text)):
            char = text[index]
            if char == "{":
                brace_depth += 1
            elif char == "}":
                brace_depth -= 1
                if brace_depth == 0:
                    blocks.append(text[start : index + 1])
                    break
    return blocks


def _command_children_from_thunks(entries: list[dict[str, Any]], wanted: set[str]) -> dict[str, list[dict[str, Any]]]:
    children: dict[str, list[dict[str, Any]]] = {}
    current_command: str | None = None
    for entry in entries:
        annotation = str(entry.get("profile_annotation") or "")
        kind = str(entry.get("thunk_kind") or "")
        if annotation in wanted and kind == "kCommandBuffer":
            current_command = annotation
            children.setdefault(current_command, [])
            continue
        if kind == "kCommandBuffer":
            current_command = None
            continue
        if current_command is None:
            continue
        if not annotation and kind == "kSequential":
            continue
        if annotation:
            children[current_command].append(entry)
    return children


def _hlo_metadata_index(paths: list[Path]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    instruction_index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    deduplicated_index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for lineno, line in enumerate(lines, start=1):
            instruction_match = re.match(r"\s*%([A-Za-z0-9_.-]+)\s*=", line)
            if not instruction_match:
                continue
            instruction = instruction_match.group(1)
            op_match = re.search(r'metadata=\{op_name="([^"]+)"', line)
            dedup_match = re.search(r'deduplicated_name="([^"]+)"', line)
            record = {
                "instruction": instruction,
                "op_name": op_match.group(1) if op_match else "",
                "deduplicated_name": dedup_match.group(1) if dedup_match else "",
                "file": str(path),
                "line": lineno,
            }
            instruction_index[instruction].append(record)
            if record["deduplicated_name"]:
                deduplicated_index[record["deduplicated_name"]].append(record)
    return {"instruction": instruction_index, "deduplicated": deduplicated_index}


def _hlo_matches_for_annotation(index: dict[str, dict[str, list[dict[str, Any]]]], annotation: str) -> list[dict[str, Any]]:
    if not annotation:
        return []
    exact = index.get("instruction", {}).get(annotation)
    if exact:
        return exact
    base = annotation.rsplit(".", 1)[0] if "." in annotation else ""
    if base:
        base_exact = index.get("instruction", {}).get(base)
        if base_exact:
            return base_exact
    deduplicated = index.get("deduplicated", {}).get(annotation)
    if deduplicated:
        return deduplicated
    if base:
        return index.get("deduplicated", {}).get(base, [])
    return []


def _source_scope_from_op_name(op_name: str) -> str:
    if not op_name:
        return "<no metadata>"
    parts = op_name.split("/")
    # Drop jit(stage_fn), rk4_stage_N, and the leaf operation to expose physics semantics.
    semantic = [part for part in parts if part and not part.startswith("jit(") and not part.startswith("rk4_stage_")]
    if len(semantic) <= 1:
        return "/".join(semantic) if semantic else "<unknown>"
    return "/".join(semantic[:-1])


def _counter_records(counter: Counter[str], *, top_n: int) -> list[dict[str, Any]]:
    return [{"name": name, "count": count} for name, count in counter.most_common(max(0, int(top_n)))]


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
            "5. `06_command_buffers.md`",
            "6. `07_xla_dump_mapping.md`",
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


def _command_buffers_md(command_buffers: dict[str, Any]) -> str:
    lines = [
        "# GPU Command Buffer Analysis",
        "",
        "This report is specific to GPU traces where XLA lowers many operations to `command_buffer_*` events.",
        "",
        "Interpretation:",
        "",
        "- Scope attribution is based on which `genejax.physics.*` interval contains the command buffer event midpoint.",
        "- Per-call time is `total_ms / count` from trace events.",
        "- Command buffer IDs are not stable semantic names; compare within one trace or against XLA dumps.",
        "",
        "## Top Command Buffers",
        "",
    ]
    lines.extend(_table(command_buffers.get("top_commands") or [], ["total_ms", "mean_ms", "max_ms", "count", "name"], limit=30))
    lines.extend(["", "## By RK Stage", ""])
    for stage in command_buffers.get("by_rk_stage") or []:
        lines.append(f"### Stage {stage.get('stage')}")
        lines.append("")
        lines.append(f"- Stage scopes: `{stage.get('scope_count')}`")
        lines.append(f"- Mean scope duration: {_fmt_ms(stage.get('scope_duration_ms_mean'))}")
        lines.append(f"- HLO total: {_fmt_ms(stage.get('hlo_total_ms'))}")
        lines.append(f"- Command buffer total: {_fmt_ms(stage.get('command_total_ms'))}")
        lines.append("")
        lines.extend(_table(stage.get("top_commands") or [], ["total_ms", "mean_ms", "max_ms", "count", "name"], limit=20))
        lines.append("")

    lines.extend(["", "## Stage Comparison", ""])
    comparison = command_buffers.get("stage_comparison") or []
    if comparison:
        stage_ids = sorted(
            {stage_id for row in comparison for stage_id in (row.get("stages") or {}).keys()},
            key=_stage_sort_key,
        )
        header = ["command"] + [f"s{stage}_total" for stage in stage_ids] + [f"s{stage}_mean" for stage in stage_ids]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join("---" if key == "command" else "---:" for key in header) + " |")
        for row in comparison:
            values = [f"`{row.get('command')}`"]
            stages = row.get("stages") or {}
            for stage in stage_ids:
                values.append(_fmt_ms((stages.get(stage) or {}).get("total_ms")))
            for stage in stage_ids:
                values.append(_fmt_ms((stages.get(stage) or {}).get("mean_ms")))
            lines.append("| " + " | ".join(values) + " |")
    else:
        lines.append("_No stage comparison records._")

    lines.extend(["", "## By Physics Scope", ""])
    for scope in command_buffers.get("by_physics_scope") or []:
        stage = scope.get("stage")
        title = f"{scope.get('scope')} stage={stage}" if stage else str(scope.get("scope"))
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"- Scope count: `{scope.get('scope_count')}`")
        lines.append(f"- Mean scope duration: {_fmt_ms(scope.get('scope_duration_ms_mean'))}")
        lines.append(f"- Command buffer total: {_fmt_ms(scope.get('command_total_ms'))}")
        lines.append("")
        lines.extend(_table(scope.get("top_commands") or [], ["total_ms", "mean_ms", "max_ms", "count", "name"], limit=15))
        lines.append("")
    return "\n".join(lines)


def _xla_dump_mapping_md(command_buffers: dict[str, Any], xla_dump_dir: Path | None) -> str:
    lines = [
        "# XLA Dump Mapping",
        "",
        "Use this when command buffer names dominate the GPU trace and the trace alone does not expose enough HLO/source metadata.",
        "",
        "## Capture Command",
        "",
        "On the A100 run, let `genejax.profile` emit XProf and XLA dump files together:",
        "",
        "```bash",
        "python -m genejax.profile /u/limo/genejax/case/tcv-21/params_in.txt \\",
        "  --mesh /u/limo/genejax/case/tcv-21/mesh.nc \\",
        "  --equilibrium /u/limo/genejax/case/tcv-21/TCV-X21.nc \\",
        "  --input-restart /u/limo/genejax/case/tcv-21/restart_initial.h5 \\",
        "  --field-solver multigrid \\",
        "  --ohms-law-backend multigrid \\",
        "  --jit-mode stage-fused-lowmem \\",
        "  --warmup-steps 1 \\",
        "  --steps 4 \\",
        "  --no-full-step-profile \\",
        "  --xprof-trace-dir /u/limo/genejax/traces/tcv21-a100 \\",
        "  --xla-dump-dir /u/limo/genejax/traces/tcv21-a100/xla_dump",
        "```",
        "",
        "Then rerun local analysis with:",
        "",
        "```bash",
        "python tools/xprof_agent/run_workflow.py ./traces/tcv21-a100 \\",
        "  --hints ./traces/tcv21-a100/hints.json \\",
        "  --out-dir ./traces/tcv21-a100/agent_report \\",
        "  --xla-dump-dir ./traces/tcv21-a100/xla_dump \\",
        "  --top 50",
        "```",
        "",
        "## Mapping Scan Results",
        "",
    ]
    if xla_dump_dir is None:
        lines.append("_No `--xla-dump-dir` was provided._")
        return "\n".join(lines)
    lines.append(f"- XLA dump dir: `{xla_dump_dir}`")
    lines.append("")
    mappings = command_buffers.get("xla_dump_mapping") or []
    if not mappings:
        lines.append("_No command buffer strings were found in the provided XLA dump directory._")
        return "\n".join(lines)
    for mapping in mappings:
        lines.append(f"## {mapping.get('command')}")
        lines.append("")
        hits = mapping.get("hits") or []
        if not hits:
            lines.append("_No hits._")
            lines.append("")
            continue
        for hit in hits:
            lines.append(f"- File: `{hit.get('file')}`")
            lines.append("")
            lines.append("```text")
            lines.append(str(hit.get("snippet", "")).strip())
            lines.append("```")
            lines.append("")
    semantic_mappings = command_buffers.get("xla_dump_semantic_mapping") or []
    lines.extend(["", "## Parsed Command Buffer Semantics", ""])
    if not semantic_mappings:
        lines.append("_No parsed command-buffer semantic mappings were produced._")
        return "\n".join(lines)
    for mapping in semantic_mappings:
        lines.append(f"## {mapping.get('command')} Semantic Mapping")
        lines.append("")
        lines.append(f"- Trace total: {_fmt_ms(mapping.get('trace_total_ms'))}")
        lines.append(f"- XLA dump occurrences: `{mapping.get('occurrence_count', 0)}`")
        lines.append(f"- Matched child thunks: `{mapping.get('matched_child_count', 0)}`")
        lines.append(f"- Unmatched child thunks: `{mapping.get('unmatched_child_count', 0)}`")
        lines.append("")
        lines.append("Top source scopes:")
        lines.extend(_counter_table(mapping.get("top_source_scopes") or [], limit=12))
        lines.append("")
        lines.append("Top child thunk annotations:")
        lines.extend(_counter_table(mapping.get("top_child_annotations") or [], limit=12))
        lines.append("")
        lines.append("Top HLO op names:")
        lines.extend(_counter_table(mapping.get("top_op_names") or [], limit=8))
        lines.append("")
        for occurrence in (mapping.get("occurrences") or [])[:4]:
            lines.append(f"### Occurrence in `{occurrence.get('module')}`")
            lines.append("")
            lines.append(f"- Child thunks: `{occurrence.get('child_count')}`")
            lines.append(f"- Matched child thunks: `{occurrence.get('matched_child_count')}`")
            lines.append(f"- Unmatched child thunks: `{occurrence.get('unmatched_child_count')}`")
            lines.append("")
            lines.append("Source scopes in this occurrence:")
            lines.extend(_counter_table(occurrence.get("top_source_scopes") or [], limit=8))
            lines.append("")
            lines.append("Child thunk sequence sample:")
            lines.extend(
                _table(
                    occurrence.get("children") or [],
                    ["thunk_id", "thunk_kind", "matched_hlo_count", "annotation"],
                    limit=12,
                )
            )
            lines.append("")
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


def _counter_table(records: list[dict[str, Any]], *, limit: int) -> list[str]:
    rows = records[:limit]
    if not rows:
        return ["_No records._"]
    lines = ["| Name | Count |", "|---|---:|"]
    for row in rows:
        lines.append(f"| `{row.get('name')}` | {row.get('count')} |")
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
