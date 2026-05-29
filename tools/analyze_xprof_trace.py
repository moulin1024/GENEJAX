#!/usr/bin/env python
"""Summarize JAX/XProf traces for GeneJAX performance analysis.

The preferred input is the profiler's raw ``*.xplane.pb`` file.  The script can
also read exported ``*.trace.json`` / ``*.trace.json.gz`` files directly.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


GENEJAX_PREFIXES = (
    "genejax.profile.",
    "genejax.physics.",
)
EXECUTION_MARKERS = (
    "CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice",
    "ThunkExecutor::Execute",
    "ThunkExecutor::Execute (wait for completion)",
)
HOST_WAIT_PATTERNS = (
    "wait for completion",
    "block_until_ready",
    "ExecuteHelperOnSingleDevice",
)
HLO_ARG_KEYS = ("hlo_module", "hlo_op", "run_id", "device_ordinal")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace",
        type=Path,
        help="Path to *.xplane.pb, *.trace.json, or *.trace.json.gz.",
    )
    parser.add_argument("--top", type=int, default=25, help="Number of top event names to print.")
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional machine-readable summary path.",
    )
    parser.add_argument(
        "--name-regex",
        action="append",
        default=[],
        help="Additional regex for grouped event-name summaries. Can be passed more than once.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = analyze_trace(args.trace, top_n=int(args.top), name_regexes=list(args.name_regex))
    print_summary(summary)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json_output}")
    return 0


def analyze_trace(path: Path, *, top_n: int, name_regexes: list[str]) -> dict[str, Any]:
    trace = _load_trace(path)
    events = trace.get("traceEvents", [])
    duration_events = [event for event in events if _duration_us(event) is not None and event.get("name")]

    by_name = _aggregate_by_name(duration_events)
    genejax_events = _genejax_events(duration_events)
    measured_steps = [event for event in genejax_events if str(event.get("name")) == "genejax.profile.measured_step"]
    physics_events = [event for event in genejax_events if str(event.get("name", "")).startswith("genejax.physics.")]
    execution_events = _events_named(duration_events, EXECUTION_MARKERS)
    wait_events = [
        event
        for event in duration_events
        if any(pattern in str(event.get("name", "")) for pattern in HOST_WAIT_PATTERNS)
    ]
    hlo_events = _hlo_events(duration_events)
    run_summaries = _summarize_runs(duration_events)
    hlo_by_physics = _aggregate_hlo_by_enclosing_physics(hlo_events, physics_events, top_n=top_n)

    regex_groups = {}
    for pattern in name_regexes:
        compiled = re.compile(pattern)
        matches = [event for event in duration_events if compiled.search(str(event.get("name", "")))]
        regex_groups[pattern] = _aggregate_event_list(matches, top_n=top_n)

    measured_total_us = sum(_duration_us(event) or 0.0 for event in measured_steps)
    physics_total_us = sum(_duration_us(event) or 0.0 for event in physics_events)
    execution_total_us = sum(_duration_us(event) or 0.0 for event in execution_events)
    wait_total_us = sum(_duration_us(event) or 0.0 for event in wait_events)

    xplane_tools = _xplane_tool_summaries(path, top_n=top_n) if _is_xplane(path) else {}

    return {
        "schema": "genejax.xprof_trace_summary.v1",
        "trace": str(path),
        "input_format": "xplane.pb" if _is_xplane(path) else "trace.json",
        "event_count": len(events),
        "duration_event_count": len(duration_events),
        "time_unit": "microseconds",
        "measured_steps": [_event_record(event) for event in measured_steps],
        "genejax_physics_events": [_event_record(event) for event in physics_events],
        "genejax_physics_by_name": _aggregate_event_list(physics_events, top_n=100),
        "top_event_names": _top_aggregates(by_name, top_n=top_n),
        "hlo_by_module": _aggregate_hlo_args(hlo_events, "hlo_module", top_n=top_n),
        "hlo_by_op": _aggregate_hlo_args(hlo_events, "hlo_op", top_n=top_n),
        "hlo_by_run": run_summaries[:top_n],
        "hlo_by_physics_scope": hlo_by_physics,
        "execution_events_by_name": _aggregate_event_list(execution_events, top_n=top_n),
        "host_wait_events_by_name": _aggregate_event_list(wait_events, top_n=top_n),
        "xplane_tool_summaries": xplane_tools,
        "regex_groups": regex_groups,
        "warnings": _trace_warnings(events=events, duration_events=duration_events, physics_events=physics_events),
        "coverage": {
            "measured_step_total_ms": _ms(measured_total_us),
            "genejax_physics_total_ms": _ms(physics_total_us),
            "hlo_event_total_ms": _ms(sum(_duration_us(event) or 0.0 for event in hlo_events)),
            "execution_marker_total_ms": _ms(execution_total_us),
            "host_wait_marker_total_ms": _ms(wait_total_us),
        },
        "insights": _derive_insights(
            measured_steps=measured_steps,
            physics_events=physics_events,
            execution_events=execution_events,
            wait_events=wait_events,
        ),
    }


def _load_trace(path: Path) -> dict[str, Any]:
    if _is_xplane(path):
        return _load_trace_from_xplane(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _is_xplane(path: Path) -> bool:
    return path.name.endswith(".xplane.pb")


def _load_trace_from_xplane(path: Path) -> dict[str, Any]:
    try:
        from xprof.convert.raw_to_tool_data import xspace_to_tool_data
    except Exception as exc:  # pragma: no cover - depends on local profiler install.
        raise RuntimeError(
            "Reading *.xplane.pb requires the xprof Python package. "
            "Install xprof, or pass the exported *.trace.json.gz file instead."
        ) from exc

    data, _content_type = xspace_to_tool_data(
        [str(path)],
        "trace_viewer",
        {"use_saved_result": False},
    )
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    if not isinstance(data, str):
        raise RuntimeError(f"xprof returned unsupported trace_viewer@ payload: {type(data).__name__}")
    return json.loads(data)


def _xplane_tool_summaries(path: Path, *, top_n: int) -> dict[str, Any]:
    try:
        from xprof.convert.raw_to_tool_data import xspace_to_tool_data
        from xprof.convert.raw_to_tool_data import xspace_to_tool_names
    except Exception as exc:
        return {"error": f"xprof import failed: {type(exc).__name__}: {exc}"}

    tools: dict[str, Any] = {}
    try:
        tools["available_tools"] = list(xspace_to_tool_names([str(path)]))
    except Exception as exc:
        tools["available_tools_error"] = f"{type(exc).__name__}: {exc}"

    for tool in ("overview_page", "hlo_stats", "kernel_stats", "framework_op_stats"):
        try:
            data, _content_type = xspace_to_tool_data(
                [str(path)],
                tool,
                {"use_saved_result": False},
            )
            if isinstance(data, bytes):
                data = data.decode("utf-8")
            parsed = json.loads(data) if isinstance(data, str) else data
            tools[tool] = _summarize_xprof_tool_payload(parsed, top_n=top_n)
        except Exception as exc:
            tools[tool] = {"error": f"{type(exc).__name__}: {exc}"}
    return tools


def _summarize_xprof_tool_payload(payload: Any, *, top_n: int) -> dict[str, Any]:
    if isinstance(payload, dict):
        return _summarize_xprof_table(payload, top_n=top_n)
    if isinstance(payload, list):
        tables = []
        for item in payload:
            if isinstance(item, dict) and "cols" in item:
                table = _summarize_xprof_table(item, top_n=top_n)
                if isinstance(item.get("p"), dict):
                    table["properties"] = item["p"]
                tables.append(table)
        return {"tables": tables}
    return {"payload_type": type(payload).__name__, "repr": repr(payload)[:500]}


def _summarize_xprof_table(table: dict[str, Any], *, top_n: int) -> dict[str, Any]:
    cols = table.get("cols") or []
    rows = table.get("rows") or []
    col_ids = [str(col.get("id", index)) for index, col in enumerate(cols) if isinstance(col, dict)]
    records = []
    for row in rows[: max(0, int(top_n))]:
        cells = row.get("c") if isinstance(row, dict) else None
        if not isinstance(cells, list):
            continue
        record = {}
        for index, cell in enumerate(cells):
            key = col_ids[index] if index < len(col_ids) else str(index)
            if isinstance(cell, dict):
                record[key] = cell.get("v", cell.get("f"))
            else:
                record[key] = cell
        records.append(record)
    return {
        "column_ids": col_ids,
        "row_count": len(rows),
        "top_rows": records,
    }


def _duration_us(event: dict[str, Any]) -> float | None:
    value = event.get("dur")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _ms(duration_us: float) -> float:
    return float(duration_us) / 1000.0


def _aggregate_by_name(events: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"count": 0, "total_us": 0.0, "max_us": 0.0}
    )
    for event in events:
        name = str(event.get("name"))
        duration = _duration_us(event)
        if duration is None:
            continue
        item = grouped[name]
        item["count"] = int(item["count"]) + 1
        item["total_us"] = float(item["total_us"]) + duration
        item["max_us"] = max(float(item["max_us"]), duration)
    return grouped


def _top_aggregates(grouped: dict[str, dict[str, float | int]], *, top_n: int) -> list[dict[str, Any]]:
    records = []
    for name, item in grouped.items():
        total_us = float(item["total_us"])
        count = int(item["count"])
        records.append(
            {
                "name": name,
                "count": count,
                "total_ms": _ms(total_us),
                "max_ms": _ms(float(item["max_us"])),
                "mean_ms": _ms(total_us / count) if count else 0.0,
            }
        )
    records.sort(key=lambda item: item["total_ms"], reverse=True)
    return records[: max(0, int(top_n))]


def _aggregate_event_list(events: list[dict[str, Any]], *, top_n: int) -> list[dict[str, Any]]:
    return _top_aggregates(_aggregate_by_name(events), top_n=top_n)


def _genejax_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        event
        for event in events
        if any(str(event.get("name", "")).startswith(prefix) for prefix in GENEJAX_PREFIXES)
    ]


def _events_named(events: list[dict[str, Any]], names: tuple[str, ...]) -> list[dict[str, Any]]:
    names_set = set(names)
    return [event for event in events if str(event.get("name", "")) in names_set]


def _hlo_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        event
        for event in events
        if isinstance(event.get("args"), dict)
        and ("hlo_module" in event["args"] or "hlo_op" in event["args"])
    ]


def _aggregate_hlo_args(events: list[dict[str, Any]], key: str, *, top_n: int) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"count": 0, "total_us": 0.0, "max_us": 0.0}
    )
    for event in events:
        args = event.get("args") or {}
        value = args.get(key)
        duration = _duration_us(event)
        if value is None or duration is None:
            continue
        item = grouped[str(value)]
        item["count"] = int(item["count"]) + 1
        item["total_us"] = float(item["total_us"]) + duration
        item["max_us"] = max(float(item["max_us"]), duration)
    return _top_aggregates(grouped, top_n=top_n)


def _summarize_runs(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "run_id": "",
            "modules": set(),
            "hlo_event_count": 0,
            "hlo_total_us": 0.0,
            "hlo_max_us": 0.0,
            "wait_total_us": 0.0,
            "execute_helper_total_us": 0.0,
            "top_ops": defaultdict(lambda: {"count": 0, "total_us": 0.0, "max_us": 0.0}),
        }
    )
    for event in events:
        args = event.get("args")
        if not isinstance(args, dict):
            continue
        run_id = args.get("run_id")
        if run_id is None:
            continue
        duration = _duration_us(event) or 0.0
        item = runs[str(run_id)]
        item["run_id"] = str(run_id)
        if "hlo_module" in args or "hlo_op" in args:
            item["hlo_event_count"] += 1
            item["hlo_total_us"] += duration
            item["hlo_max_us"] = max(item["hlo_max_us"], duration)
            if args.get("hlo_module") is not None:
                item["modules"].add(str(args["hlo_module"]))
            if args.get("hlo_op") is not None:
                op = item["top_ops"][str(args["hlo_op"])]
                op["count"] += 1
                op["total_us"] += duration
                op["max_us"] = max(op["max_us"], duration)
        name = str(event.get("name", ""))
        if name == "ThunkExecutor::Execute (wait for completion)":
            item["wait_total_us"] += duration
        elif name == "CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice":
            item["execute_helper_total_us"] += duration

    records = []
    for item in runs.values():
        top_ops = _top_aggregates(item["top_ops"], top_n=8)
        records.append(
            {
                "run_id": item["run_id"],
                "modules": sorted(item["modules"]),
                "hlo_event_count": int(item["hlo_event_count"]),
                "hlo_total_ms": _ms(float(item["hlo_total_us"])),
                "hlo_max_ms": _ms(float(item["hlo_max_us"])),
                "wait_total_ms": _ms(float(item["wait_total_us"])),
                "execute_helper_total_ms": _ms(float(item["execute_helper_total_us"])),
                "top_ops": top_ops,
            }
        )
    records.sort(
        key=lambda record: max(
            float(record["wait_total_ms"]),
            float(record["execute_helper_total_ms"]),
            float(record["hlo_total_ms"]),
        ),
        reverse=True,
    )
    return records


def _aggregate_hlo_by_enclosing_physics(
    hlo_events: list[dict[str, Any]],
    physics_events: list[dict[str, Any]],
    *,
    top_n: int,
) -> list[dict[str, Any]]:
    intervals = []
    for event in physics_events:
        start = event.get("ts")
        duration = _duration_us(event)
        if not isinstance(start, (int, float)) or duration is None:
            continue
        intervals.append(
            {
                "name": str(event.get("name")),
                "args": event.get("args"),
                "start": float(start),
                "end": float(start) + duration,
                "duration_us": duration,
                "events": [],
            }
        )
    intervals.sort(key=lambda item: (item["start"], item["duration_us"]))
    for event in hlo_events:
        start = event.get("ts")
        duration = _duration_us(event)
        if not isinstance(start, (int, float)) or duration is None:
            continue
        midpoint = float(start) + 0.5 * duration
        candidates = [item for item in intervals if item["start"] <= midpoint <= item["end"]]
        if not candidates:
            continue
        owner = min(candidates, key=lambda item: item["duration_us"])
        owner["events"].append(event)

    records = []
    for item in intervals:
        events = item["events"]
        records.append(
            {
                "name": item["name"],
                "args": item["args"],
                "duration_ms": _ms(float(item["duration_us"])),
                "hlo_event_count": len(events),
                "hlo_total_ms": _ms(sum(_duration_us(event) or 0.0 for event in events)),
                "hlo_by_module": _aggregate_hlo_args(events, "hlo_module", top_n=top_n),
                "hlo_by_op": _aggregate_hlo_args(events, "hlo_op", top_n=top_n),
            }
        )
    records.sort(key=lambda item: item["duration_ms"], reverse=True)
    return records


def _trace_warnings(
    *,
    events: list[dict[str, Any]],
    duration_events: list[dict[str, Any]],
    physics_events: list[dict[str, Any]],
) -> list[str]:
    warnings = []
    if len(events) >= 999_000 or len(duration_events) >= 999_000:
        warnings.append(
            "Trace contains about one million events and may be truncated by the profiler/export path."
        )
    stage_events = [event for event in physics_events if str(event.get("name")) == "genejax.physics.rk4_stage"]
    if stage_events and len(stage_events) not in {4, 8, 12, 16}:
        warnings.append(
            f"Found {len(stage_events)} rk4_stage events; expected a multiple of 4 for complete measured steps."
        )
    return warnings


def _event_record(event: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(event.get("name")),
        "duration_ms": _ms(_duration_us(event) or 0.0),
        "timestamp_us": event.get("ts"),
        "pid": event.get("pid"),
        "tid": event.get("tid"),
        "args": event.get("args"),
    }


def _derive_insights(
    *,
    measured_steps: list[dict[str, Any]],
    physics_events: list[dict[str, Any]],
    execution_events: list[dict[str, Any]],
    wait_events: list[dict[str, Any]],
) -> list[str]:
    insights = []
    measured_ms = _ms(sum(_duration_us(event) or 0.0 for event in measured_steps))
    physics_ms = _ms(sum(_duration_us(event) or 0.0 for event in physics_events))
    wait_ms = _ms(sum(_duration_us(event) or 0.0 for event in wait_events))
    execution_ms = _ms(sum(_duration_us(event) or 0.0 for event in execution_events))

    if measured_steps:
        insights.append(f"Found {len(measured_steps)} measured step annotation(s), total {measured_ms:.3f} ms.")
    else:
        insights.append("No genejax.profile.measured_step annotation found; rerun with genejax.profile --xprof-trace-dir.")

    if physics_events:
        ratio = physics_ms / measured_ms if measured_ms > 0 else 0.0
        insights.append(
            f"Found {len(physics_events)} GeneJAX physics annotation(s), total {physics_ms:.3f} ms "
            f"({ratio:.1%} of measured-step annotated time)."
        )
    else:
        insights.append("No genejax.physics.* annotations found; use the annotated production path before tracing.")

    if wait_ms > 0 and measured_ms > 0:
        insights.append(
            f"Host wait/executable markers sum to {wait_ms:.3f} ms ({wait_ms / measured_ms:.1%} of measured-step time)."
        )
    if execution_ms > 0 and measured_ms > 0:
        insights.append(
            f"PJRT/XLA execution markers sum to {execution_ms:.3f} ms ({execution_ms / measured_ms:.1%} of measured-step time)."
        )

    stage_events = [event for event in physics_events if str(event.get("name")) == "genejax.physics.rk4_stage"]
    if stage_events:
        stage_records = sorted(
            (
                (int((event.get("args") or {}).get("stage", 0)), _ms(_duration_us(event) or 0.0))
                for event in stage_events
            ),
            key=lambda item: item[0],
        )
        formatted = ", ".join(f"s{stage}={duration:.3f} ms" for stage, duration in stage_records)
        insights.append(f"RK stage annotated durations: {formatted}.")
    return insights


def print_summary(summary: dict[str, Any]) -> None:
    print("XProf Trace Summary")
    print(f"trace: {summary['trace']}")
    print(f"events: {summary['event_count']} duration_events={summary['duration_event_count']}")
    coverage = summary["coverage"]
    print(
        "coverage: "
        f"measured={coverage['measured_step_total_ms']:.3f} ms "
        f"physics={coverage['genejax_physics_total_ms']:.3f} ms "
        f"hlo_events={coverage['hlo_event_total_ms']:.3f} ms "
        f"execution_markers={coverage['execution_marker_total_ms']:.3f} ms "
        f"host_wait_markers={coverage['host_wait_marker_total_ms']:.3f} ms"
    )
    if summary.get("warnings"):
        print("\nWarnings")
        for warning in summary["warnings"]:
            print(f"- {warning}")
    print("\nInsights")
    for insight in summary["insights"]:
        print(f"- {insight}")

    _print_table("\nMeasured Steps", summary["measured_steps"], explicit_events=True)
    _print_table("\nGeneJAX Physics Events", summary["genejax_physics_events"], explicit_events=True)
    _print_physics_hlo_attribution(summary["hlo_by_physics_scope"])
    _print_table("\nTop Event Names", summary["top_event_names"])
    _print_table("\nHLO By Module", summary["hlo_by_module"])
    _print_table("\nHLO By Op", summary["hlo_by_op"])
    _print_hlo_runs(summary["hlo_by_run"])
    _print_table("\nExecution Markers", summary["execution_events_by_name"])
    _print_table("\nHost Wait Markers", summary["host_wait_events_by_name"])
    for pattern, records in summary["regex_groups"].items():
        _print_table(f"\nRegex Group: {pattern}", records)


def _print_table(title: str, records: list[dict[str, Any]], *, explicit_events: bool = False) -> None:
    if not records:
        return
    print(title)
    if explicit_events:
        for record in records:
            args = record.get("args")
            args_text = f" args={args}" if args else ""
            print(f"  {record['duration_ms']:10.3f} ms  {record['name']}{args_text}")
        return
    for record in records:
        print(
            f"  total={record['total_ms']:10.3f} ms "
            f"max={record['max_ms']:10.3f} ms "
            f"count={record['count']:7d}  {record['name']}"
        )


def _print_physics_hlo_attribution(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    print("\nHLO Events Inside GeneJAX Physics Scopes")
    for record in records:
        args = record.get("args")
        args_text = f" args={args}" if args else ""
        print(
            f"  {record['duration_ms']:10.3f} ms scope "
            f"hlo_total={record['hlo_total_ms']:10.3f} ms "
            f"hlo_events={record['hlo_event_count']:6d}  {record['name']}{args_text}"
        )
        for module in record.get("hlo_by_module", [])[:3]:
            print(
                f"      module total={module['total_ms']:10.3f} ms "
                f"count={module['count']:6d} {module['name']}"
            )
        for op in record.get("hlo_by_op", [])[:5]:
            print(
                f"      op     total={op['total_ms']:10.3f} ms "
                f"count={op['count']:6d} {op['name']}"
            )


def _print_hlo_runs(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    print("\nHLO/PJRT Runs")
    for record in records:
        modules = ", ".join(record["modules"]) if record["modules"] else "<unknown>"
        print(
            f"  run={record['run_id']} wait={record['wait_total_ms']:10.3f} ms "
            f"exec={record['execute_helper_total_ms']:10.3f} ms "
            f"hlo_total={record['hlo_total_ms']:10.3f} ms "
            f"hlo_events={record['hlo_event_count']:6d} modules={modules}"
        )
        for op in record.get("top_ops", [])[:4]:
            print(
                f"      op total={op['total_ms']:10.3f} ms "
                f"max={op['max_ms']:10.3f} ms "
                f"count={op['count']:6d} {op['name']}"
            )


if __name__ == "__main__":
    raise SystemExit(main())
