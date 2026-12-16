"""Serialize completed timestep profiles and warmup-excluded summaries."""

import json
import statistics
from pathlib import Path

from genejax.runtime.profiling import COMPONENTS


def write_step_profile(path: Path, records, *, warmup_steps: int):
    """Atomically write ``genejax.step_profile.v4`` JSON with warmup-excluded summary statistics."""
    measured = records[warmup_steps:]
    seen_keys: list[str] = []
    for row in measured:
        for key in row["seconds"]:
            if key not in seen_keys and key not in {"rest", "total"}:
                seen_keys.append(key)
    keys = (*seen_keys, "rest", "total") if seen_keys else (*COMPONENTS, "rest", "total")
    report = {
        "schema": "genejax.step_profile.v4",
        "units": "seconds",
        "scope": "production HYPRE + Pallas-Triton runner; synchronized host wall time; initialization and output excluded",
        "definitions": {
            "maxwell": "Maxwell source evaluation + HYPRE quasineutrality/Ampere solve + broadcast",
            "ohm": "Ohm source evaluation + HYPRE Ohm solve + broadcast",
            "kinetic_fused": "Fused kinetic RHS + RK4/FERK4 stage update",
            "lsrk_stage": "Fused 2N LSRK54 kinetic + residual + state update (device or pinned_host)",
            "input_synchronization": "Input readiness waits before instrumented section calls",
            "rest": "Residual host orchestration, buffer release, and profiling overhead",
            "total": "Entire synchronized timestep, excluding observers and output",
        },
        "caveat": "Profiling preserves the production fused kernels but introduces synchronization; timings may differ from unprofiled execution.",
        "warmup_steps": warmup_steps,
        "completed_steps": len(records),
        "measured_steps": len(measured),
        "summary": {
            key: {
                "mean": statistics.mean(row["seconds"].get(key, 0.0) for row in measured),
                "median": statistics.median(row["seconds"].get(key, 0.0) for row in measured),
                "min": min(row["seconds"].get(key, 0.0) for row in measured),
                "max": max(row["seconds"].get(key, 0.0) for row in measured),
            }
            for key in keys
        } if measured else None,
        "steps": [dict(row, warmup=index < warmup_steps) for index, row in enumerate(records)],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
