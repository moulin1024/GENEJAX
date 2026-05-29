#!/usr/bin/env python
"""Reconstruct GeneJAX production-step semantics from JAX/XProf traces.

This tool combines three evidence levels:

1. Direct ``genejax.physics.*`` trace annotations.
2. XLA/HLO events inside those annotations, using ``hlo_module``/``hlo_op``.
3. A source-code execution model for the stage-fused production runner.

It intentionally reports confidence for each layer.  Stage-internal physics
segments are structural in a fused production executable; their exact durations
are not directly observable without changing the execution shape.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


SOURCE_STAGE_SEGMENTS = (
    "field_inputs",
    "field_solve",
    "field_assembly",
    "quasineutrality_solve",
    "ampere_solve",
    "replace_stage_fields",
    "static_vlasov_rhs",
    "collision_rhs",
    "pre_dynamic_rhs_add",
    "ohms_inputs",
    "ohms_assembly",
    "ohms_linear_solve",
    "dynamic_induction_rhs",
    "rhs_add",
    "rhs_max_abs",
)

TOP_LEVEL_MODEL = (
    "collision_coulomb_logarithm",
    "rk4_stage[1]",
    "rk_accumulate[1]",
    "rk4_stage[2]",
    "rk_accumulate[2]",
    "rk4_stage[3]",
    "rk_accumulate[3]",
    "rk4_stage[4]",
    "rk_accumulate[4]",
    "final_field_solve",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace",
        type=Path,
        help="Path to *.xplane.pb, *.trace.json, or *.trace.json.gz.",
    )
    parser.add_argument("--top-ops", type=int, default=12)
    parser.add_argument("--json-output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = reconstruct_semantics(args.trace, top_ops=int(args.top_ops))
    print_report(report)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json_output}")
    return 0


def reconstruct_semantics(path: Path, *, top_ops: int) -> dict[str, Any]:
    events = _load_trace(path).get("traceEvents", [])
    duration_events = [event for event in events if _duration_us(event) is not None and event.get("name")]
    physics_events = _physics_events(duration_events)
    measured_steps = [event for event in physics_events if event.get("name") == "genejax.profile.measured_step"]
    hlo_events = _hlo_events(duration_events)

    scopes = _physics_scopes(physics_events, hlo_events, top_ops=top_ops)
    measured_ms = sum(_duration_ms(event) for event in measured_steps)
    top_level = _top_level_reconstruction(scopes, measured_ms=measured_ms)
    stage_internal_model = _stage_internal_model(scopes)

    return {
        "schema": "genejax.production_semantic_reconstruction.v1",
        "trace": str(path),
        "event_count": len(events),
        "duration_event_count": len(duration_events),
        "measured_step_ms": measured_ms,
        "top_level_model": list(TOP_LEVEL_MODEL),
        "top_level_reconstruction": top_level,
        "stage_internal_source_model": stage_internal_model,
        "hlo_semantic_heuristics": _global_hlo_semantics(hlo_events, top_ops=top_ops),
        "warnings": _warnings(events, physics_events),
        "notes": [
            "Top-level GeneJAX physics annotations are direct measured durations.",
            "Stage-internal source segments are structural because stage-fused production compiles them into one executable.",
            "HLO semantic labels are heuristic and should be used for attribution, not exact physical-section timing.",
        ],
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
        raise RuntimeError(f"xprof returned unsupported trace_viewer payload: {type(data).__name__}")
    return json.loads(data)


def _duration_us(event: dict[str, Any]) -> float | None:
    value = event.get("dur")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _duration_ms(event: dict[str, Any]) -> float:
    return (_duration_us(event) or 0.0) / 1000.0


def _event_start(event: dict[str, Any]) -> float | None:
    value = event.get("ts")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _physics_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        event
        for event in events
        if str(event.get("name", "")).startswith(("genejax.profile.", "genejax.physics."))
    ]


def _hlo_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        event
        for event in events
        if isinstance(event.get("args"), dict)
        and ("hlo_module" in event["args"] or "hlo_op" in event["args"])
    ]


def _physics_scopes(
    physics_events: list[dict[str, Any]],
    hlo_events: list[dict[str, Any]],
    *,
    top_ops: int,
) -> list[dict[str, Any]]:
    intervals = []
    for event in physics_events:
        start = _event_start(event)
        duration = _duration_us(event)
        if start is None or duration is None:
            continue
        intervals.append(
            {
                "name": str(event.get("name")),
                "args": event.get("args") or {},
                "start_us": start,
                "end_us": start + duration,
                "duration_ms": duration / 1000.0,
                "hlo_events": [],
            }
        )
    intervals.sort(key=lambda item: (item["start_us"], item["duration_ms"]))

    for event in hlo_events:
        start = _event_start(event)
        duration = _duration_us(event)
        if start is None or duration is None:
            continue
        midpoint = start + 0.5 * duration
        owners = [scope for scope in intervals if scope["start_us"] <= midpoint <= scope["end_us"]]
        if not owners:
            continue
        # Use the tightest enclosing scope for nested annotations.
        owner = min(owners, key=lambda scope: scope["duration_ms"])
        owner["hlo_events"].append(event)

    return [_scope_record(scope, top_ops=top_ops) for scope in intervals]


def _scope_record(scope: dict[str, Any], *, top_ops: int) -> dict[str, Any]:
    hlo_events = scope["hlo_events"]
    labels = _aggregate_semantic_labels(hlo_events)
    return {
        "name": scope["name"],
        "args": scope["args"],
        "duration_ms": scope["duration_ms"],
        "confidence": "direct_trace_annotation",
        "hlo_event_count": len(hlo_events),
        "hlo_total_ms": sum(_duration_ms(event) for event in hlo_events),
        "hlo_by_module": _aggregate_hlo_key(hlo_events, "hlo_module", top_n=top_ops),
        "hlo_by_op": _aggregate_hlo_key(hlo_events, "hlo_op", top_n=top_ops),
        "heuristic_semantic_labels": labels[:top_ops],
    }


def _top_level_reconstruction(scopes: list[dict[str, Any]], *, measured_ms: float) -> list[dict[str, Any]]:
    records = []
    for scope in scopes:
        name = scope["name"]
        if name == "genejax.profile.measured_step":
            continue
        if not name.startswith("genejax.physics."):
            continue
        duration = float(scope["duration_ms"])
        records.append(
            {
                "semantic": _semantic_name_from_scope(scope),
                "duration_ms": duration,
                "fraction_of_measured_step": duration / measured_ms if measured_ms > 0 else None,
                "source": "TraceAnnotation",
                "confidence": "high",
                "hlo_event_count": scope["hlo_event_count"],
                "dominant_hlo_modules": scope["hlo_by_module"][:3],
                "dominant_hlo_ops": scope["hlo_by_op"][:6],
                "heuristic_semantic_labels": scope["heuristic_semantic_labels"][:6],
            }
        )
    records.sort(key=lambda item: item["duration_ms"], reverse=True)
    return records


def _semantic_name_from_scope(scope: dict[str, Any]) -> str:
    base = str(scope["name"]).removeprefix("genejax.physics.")
    args = scope.get("args") or {}
    if "stage" in args:
        return f"{base}[{args['stage']}]"
    return base


def _stage_internal_model(scopes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stage_scopes = [
        scope for scope in scopes if scope["name"] == "genejax.physics.rk4_stage"
    ]
    records = []
    for scope in sorted(stage_scopes, key=lambda item: int((item.get("args") or {}).get("stage", 0))):
        stage = int((scope.get("args") or {}).get("stage", 0))
        module_names = [item["name"] for item in scope.get("hlo_by_module", [])]
        expected_module = "jit_first_stage_fn" if stage == 1 else "jit_stage_fn"
        records.append(
            {
                "stage": stage,
                "stage_duration_ms": scope["duration_ms"],
                "compiled_module_evidence": module_names,
                "expected_stage_module": expected_module,
                "segments_in_source_order": [
                    _source_segment_record(segment, stage=stage, scope=scope)
                    for segment in SOURCE_STAGE_SEGMENTS
                    if not (segment == "replace_stage_fields" and stage == 1)
                ],
                "confidence": (
                    "structural_source_model; exact segment timings are not observable inside fused executable"
                ),
            }
        )
    return records


def _source_segment_record(segment: str, *, stage: int, scope: dict[str, Any]) -> dict[str, Any]:
    candidates = _candidate_labels_for_segment(segment)
    matching = []
    for label in scope.get("heuristic_semantic_labels", []):
        if label["label"] in candidates:
            matching.append(label)
    return {
        "segment": segment,
        "stage": stage,
        "timing": "not_separately_observable_in_stage_fused_production",
        "candidate_hlo_labels": matching,
        "confidence": "source_order_high; timing_low",
    }


def _candidate_labels_for_segment(segment: str) -> set[str]:
    mapping = {
        "field_inputs": {"velocity_moment_reduction", "reduction", "broadcast_elementwise"},
        "field_solve": {"iterative_solver_loop", "linear_solver_or_gmg", "scatter_gather_stencil"},
        "field_assembly": {"scatter_gather_stencil", "broadcast_elementwise"},
        "quasineutrality_solve": {"iterative_solver_loop", "linear_solver_or_gmg"},
        "ampere_solve": {"iterative_solver_loop", "linear_solver_or_gmg"},
        "static_vlasov_rhs": {"stencil_or_advection_update", "scatter_gather_stencil", "reduction"},
        "collision_rhs": {"velocity_moment_reduction", "broadcast_elementwise"},
        "ohms_inputs": {"velocity_moment_reduction", "reduction"},
        "ohms_assembly": {"scatter_gather_stencil", "broadcast_elementwise"},
        "ohms_linear_solve": {"iterative_solver_loop", "linear_solver_or_gmg"},
        "dynamic_induction_rhs": {"stencil_or_advection_update", "scatter_gather_stencil"},
        "rhs_add": {"broadcast_elementwise", "state_update"},
        "pre_dynamic_rhs_add": {"broadcast_elementwise", "state_update"},
        "rhs_max_abs": {"reduction"},
        "replace_stage_fields": {"copy_or_layout"},
    }
    return mapping.get(segment, set())


def _global_hlo_semantics(hlo_events: list[dict[str, Any]], *, top_ops: int) -> list[dict[str, Any]]:
    return _aggregate_semantic_labels(hlo_events)[:top_ops]


def _aggregate_semantic_labels(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"label": "", "count": 0, "total_ms": 0.0, "max_ms": 0.0, "example_ops": defaultdict(float)}
    )
    for event in events:
        args = event.get("args") or {}
        op = str(args.get("hlo_op", event.get("name", "")))
        label = _semantic_label_for_hlo_op(op)
        duration = _duration_ms(event)
        item = grouped[label]
        item["label"] = label
        item["count"] += 1
        item["total_ms"] += duration
        item["max_ms"] = max(float(item["max_ms"]), duration)
        item["example_ops"][op] += duration
    records = []
    for item in grouped.values():
        examples = sorted(item["example_ops"].items(), key=lambda pair: pair[1], reverse=True)[:6]
        records.append(
            {
                "label": item["label"],
                "count": int(item["count"]),
                "total_ms": float(item["total_ms"]),
                "max_ms": float(item["max_ms"]),
                "example_ops": [{"op": op, "total_ms": total} for op, total in examples],
                "confidence": "heuristic_from_hlo_op_name",
            }
        )
    records.sort(key=lambda item: item["total_ms"], reverse=True)
    return records


def _semantic_label_for_hlo_op(op: str) -> str:
    text = op.lower()
    if "while" in text:
        return "iterative_solver_loop"
    if "spsolve" in text or "vcycle" in text or "triangular" in text:
        return "linear_solver_or_gmg"
    if "dynamic-update-slice" in text or "dynamic-slice" in text or "slice_pad" in text:
        return "stencil_or_advection_update"
    if "scatter" in text or "gather" in text:
        return "scatter_gather_stencil"
    if "reduce" in text or "dot" in text:
        return "reduction"
    if "concatenate" in text or "multiply_add" in text or "add" in text:
        return "state_update"
    if "copy" in text or "bitcast" in text:
        return "copy_or_layout"
    if "broadcast" in text or "select" in text or "multiply" in text or "divide" in text:
        return "broadcast_elementwise"
    return "other_hlo"


def _aggregate_hlo_key(events: list[dict[str, Any]], key: str, *, top_n: int) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"name": "", "count": 0, "total_ms": 0.0, "max_ms": 0.0}
    )
    for event in events:
        args = event.get("args") or {}
        value = args.get(key)
        if value is None:
            continue
        duration = _duration_ms(event)
        item = grouped[str(value)]
        item["name"] = str(value)
        item["count"] += 1
        item["total_ms"] += duration
        item["max_ms"] = max(float(item["max_ms"]), duration)
    records = list(grouped.values())
    records.sort(key=lambda item: item["total_ms"], reverse=True)
    return records[:top_n]


def _warnings(events: list[dict[str, Any]], physics_events: list[dict[str, Any]]) -> list[str]:
    warnings = []
    if len(events) >= 999_000:
        warnings.append("Trace has about one million events; it may be truncated.")
    stage_count = sum(1 for event in physics_events if event.get("name") == "genejax.physics.rk4_stage")
    measured_count = sum(1 for event in physics_events if event.get("name") == "genejax.profile.measured_step")
    if measured_count and stage_count != measured_count * 4:
        warnings.append(
            f"Found {stage_count} rk4_stage annotations for {measured_count} measured step(s); expected {measured_count * 4}."
        )
    return warnings


def print_report(report: dict[str, Any]) -> None:
    print("GeneJAX Production Semantic Reconstruction")
    print(f"trace: {report['trace']}")
    print(f"measured_step: {report['measured_step_ms']:.3f} ms")
    if report["warnings"]:
        print("\nWarnings")
        for warning in report["warnings"]:
            print(f"- {warning}")
    print("\nTop-Level Production Semantics")
    for item in report["top_level_reconstruction"]:
        fraction = item["fraction_of_measured_step"]
        fraction_text = f"{fraction:.1%}" if fraction is not None else "n/a"
        print(
            f"  {item['duration_ms']:10.3f} ms {fraction_text:>8s} "
            f"{item['semantic']}  source={item['source']} confidence={item['confidence']}"
        )
        for module in item["dominant_hlo_modules"][:2]:
            print(f"      module {module['total_ms']:10.3f} ms {module['name']}")
        for label in item["heuristic_semantic_labels"][:4]:
            print(f"      label  {label['total_ms']:10.3f} ms {label['label']}")

    print("\nStage-Internal Source Model")
    for stage in report["stage_internal_source_model"]:
        print(
            f"  stage {stage['stage']} duration={stage['stage_duration_ms']:.3f} ms "
            f"module={stage['expected_stage_module']}"
        )
        print("    source order:")
        for segment in stage["segments_in_source_order"]:
            labels = ", ".join(label["label"] for label in segment["candidate_hlo_labels"][:3])
            if not labels:
                labels = "no direct HLO label match"
            print(f"      - {segment['segment']}: {segment['timing']} ({labels})")

    print("\nGlobal HLO Semantic Heuristics")
    for label in report["hlo_semantic_heuristics"]:
        print(
            f"  total={label['total_ms']:10.3f} ms "
            f"max={label['max_ms']:9.3f} ms "
            f"count={label['count']:7d} {label['label']}"
        )
        for example in label["example_ops"][:3]:
            print(f"      {example['total_ms']:10.3f} ms {example['op']}")


if __name__ == "__main__":
    raise SystemExit(main())
