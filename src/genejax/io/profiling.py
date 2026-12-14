"""Serialize completed timestep profiles and warmup-excluded summaries."""

import json
import statistics
from pathlib import Path

from genejax.runtime.profiling import COMPONENTS


def write_step_profile(path: Path, records, *, warmup_steps: int):
    measured = records[warmup_steps:]
    keys = (*COMPONENTS, "rest", "total")
    report = {
        "schema": "genejax.step_profile.v3",
        "units": "seconds",
        "scope": "single-layout HYPRE RK4; synchronized host wall time; initialization and output excluded",
        "definitions": {
            "static_rhs_collision": "Fused static Vlasov and collision RHS, including composition and any prescribed kinetic source, summed over all evaluations",
            "exchange": "Zero: no inter-device exchange in the supported single layout",
            "maxwell_solver": "Maxwell solver calls, including the endpoint solve; input construction excluded",
            "ohm_solver": "Ohm solver calls; input construction excluded",
            "maxwell_inputs_stage": "Maxwell input construction for the four RK stages, including any stage Maxwell sources",
            "maxwell_inputs_endpoint": "Endpoint Maxwell input construction using the production endpoint builder; sources excluded",
            "ohm_inputs": "Ohm coefficient and source construction from the distribution and pre-dynamic RHS",
            "induction_rhs": "Dynamic induction RHS plus completion of the total kinetic RHS",
            "rk_stage_update": "Three intermediate RK distribution updates",
            "rk_accumulation_initial": "First weighted RK accumulation into a new buffer",
            "rk_accumulation_update": "Remaining three weighted RK accumulations with buffer donation",
            "input_synchronization": "Input readiness waits and recursive input inspection before all component calls",
            "rest": "Residual host orchestration, buffer release, record construction, uninstrumented source corrections and profiling overhead",
            "total": "Entire synchronized timestep, excluding observers and output",
        },
        "caveat": "Profiling preserves the production fused kernels but introduces synchronization; timings may differ from unprofiled execution.",
        "warmup_steps": warmup_steps,
        "completed_steps": len(records),
        "measured_steps": len(measured),
        "summary": {
            key: {
                "mean": statistics.mean(row["seconds"][key] for row in measured),
                "median": statistics.median(row["seconds"][key] for row in measured),
                "min": min(row["seconds"][key] for row in measured),
                "max": max(row["seconds"][key] for row in measured),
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
