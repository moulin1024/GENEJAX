#!/usr/bin/env python3
"""Profile decomposed GENEX static-RHS stages from a device-runtime restart."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vlasov.initialization import load_config, load_device_restart_h5
from vlasov.timestep.static import estimate_static_rhs_working_set, profile_static_rhs_phase
from vlasov.timestep.static_rhs import check_full_static_rhs_ready
from vlasov.timestep.timestep import BoundaryConditionConfig, build_runtime_context, _to_jax_state

jax.config.update("jax_enable_x64", True)


PHASES = (
    "weights",
    "scalar-mapping",
    "distribution-mapping",
    "rz-derivatives",
    "vp-derivatives",
    "arakawa-bracket",
    "arakawa-streaming",
    "full-rhs",
)


def _resolve(path: Path, *, base: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    return base / path


def _fmt_bytes(value: int) -> str:
    return f"{value / 1024.0**3:8.3f} GiB"


def _print_estimates(estimates: list[Any]) -> None:
    print("Static RHS working-set estimate")
    print("  These are tensor sizes for the current implementation, not an exact XLA peak.")
    print("")
    print(f"{'name':32s} {'shape':34s} {'size':>12s}  note")
    print("-" * 96)
    total = 0
    for item in estimates:
        if item.include_in_sum:
            total += int(item.bytes)
        shape = "(" + ", ".join(str(v) for v in item.shape) + ")"
        if len(shape) > 33:
            shape = shape[:30] + "...)"
        prefix = "" if item.include_in_sum else "excluded: "
        print(f"{item.name:32s} {shape:34s} {_fmt_bytes(item.bytes):>12s}  {prefix}{item.note}")
    print("-" * 96)
    print(f"{'naive sum of listed tensors':32s} {'':34s} {_fmt_bytes(total):>12s}")
    print("")


def _print_phase(result: dict[str, Any]) -> None:
    print(f"Static RHS phase: {result['phase']}")
    print(f"  warmup: {result['warmup']}")
    print(f"  repeat: {result['repeat']}")
    if result.get("warmup_times_seconds"):
        formatted = ", ".join(f"{value:.6f}" for value in result["warmup_times_seconds"])
        print(f"  warmup times: [{formatted}]")
    print(f"  mean: {result['mean_seconds']:.6f} s")
    print(f"  min:  {result['min_seconds']:.6f} s")
    print(f"  max:  {result['max_seconds']:.6f} s")
    if int(result["repeat"]) > 1:
        formatted = ", ".join(f"{value:.6f}" for value in result["times_seconds"])
        print(f"  times: [{formatted}]")
    if "shape" in result:
        print(f"  shape: {result['shape']}")
    if "outputs" in result:
        print("  outputs:")
        for name, shape in result["outputs"].items():
            print(f"    {name}: {shape}")
    print("")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Vlasov JSON config.")
    parser.add_argument("--restart", type=Path, default=None, help="Device-runtime restart HDF5.")
    parser.add_argument(
        "--run",
        nargs="+",
        default=["estimate"],
        choices=("estimate", "all", *PHASES),
        help="Which static-RHS pieces to run. Default only estimates tensor sizes.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count for timed phases.")
    parser.add_argument("--warmup", type=int, default=0, help="Warmup runs excluded from timed statistics.")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    config = load_config(args.config)
    restart = args.restart or config.output_h5
    restart = _resolve(restart, base=args.config.parent)
    init = load_device_restart_h5(restart, config)
    state = _to_jax_state(init)
    context = build_runtime_context(init, BoundaryConditionConfig())

    backend = jax.default_backend()
    devices = ", ".join(str(device) for device in jax.devices())
    print("Static RHS profiler")
    print(f"  JAX backend: {backend}")
    print(f"  JAX devices: {devices}")
    print(f"  restart: {restart}")
    print(f"  state shape: {tuple(int(v) for v in state.distribution.shape)}")
    print(f"  active points: {int(context.active_points.size)}")
    print(f"  compute points: {int(context.compute_points.size)}")
    print("")

    report: dict[str, Any] = {
        "backend": backend,
        "devices": devices,
        "restart": str(restart),
        "state_shape": tuple(int(v) for v in state.distribution.shape),
        "active_points": int(context.active_points.size),
        "compute_points": int(context.compute_points.size),
    }

    requested = list(args.run)
    if "all" in requested:
        requested = ["estimate", *PHASES]

    if "estimate" in requested:
        estimates = estimate_static_rhs_working_set(init, context)
        _print_estimates(estimates)
        report["working_set"] = [
            {
                "name": item.name,
                "shape": item.shape,
                "bytes": item.bytes,
                "gib": item.gib,
                "note": item.note,
                "include_in_sum": item.include_in_sum,
            }
            for item in estimates
        ]

    timed_requested = [phase for phase in PHASES if phase in requested]
    if timed_requested:
        readiness = check_full_static_rhs_ready(init, context)
        if not readiness.ready:
            missing = {
                "mesh": readiness.missing_mesh_fields,
                "context": readiness.missing_context_fields,
                "config": readiness.missing_config_fields,
            }
            raise SystemExit(
                "Timed static-RHS phases require a current device-runtime restart. "
                f"Missing inputs: {missing}"
            )

    phase_reports = []
    for phase in timed_requested:
        result = profile_static_rhs_phase(
            init,
            state,
            context,
            phase,
            repeat=max(1, int(args.repeat)),
            warmup=max(0, int(args.warmup)),
        )
        _print_phase(result)
        phase_reports.append(result)
    report["phases"] = phase_reports

    if args.json is not None:
        output = _resolve(args.json, base=Path.cwd())
        output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        print(f"JSON report: {output}")


if __name__ == "__main__":
    main()
