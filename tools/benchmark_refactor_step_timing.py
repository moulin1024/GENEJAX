#!/usr/bin/env python
"""In-process per-step timing benchmark for genejax_refactor.

Runs warmup steps to trigger JIT compilation, then measures steady-state
per-step time using jax.block_until_ready() to force device synchronization.
Outputs a JSON report to stdout.

Usage (called by run_refactor_cpu_gpu_benchmark.py, or directly):
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python benchmark_refactor_step_timing.py \\
        --params /path/to/params_in.txt \\
        --mesh /path/to/mesh.nc \\
        --equilibrium /path/to/TCV-X21.nc \\
        --field-solver gmg \\
        --warmup-steps 2 \\
        --benchmark-steps 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from genejax_refactor.field_solver.runtime import solve_fields_for_state  # noqa: E402
from genejax_refactor.runtime.step import run_one_step  # noqa: E402
from genejax_refactor.timestep.adams_bashforth import AdamsBashforth4Runner  # noqa: E402
from genejax_refactor.timestep.direct_runner import step_direct_3_8_case  # noqa: E402
from genejax_refactor.workflows import (  # noqa: E402
    RunRequest,
    allocate_initial_state_from_request,
    build_static_model_from_request,
    build_step_context,
)
from genejax_refactor.workflows.execution import runtime_layout_for_request  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--equilibrium", type=Path, required=True)
    parser.add_argument("--field-solver", choices=("direct", "gmg"), default="gmg")
    parser.add_argument(
        "--time-scheme",
        choices=("rk4", "rk4-3/8", "ab4"),
        default="rk4",
        help="Time stepping implementation to benchmark.",
    )
    parser.add_argument(
        "--preconditioner-precision",
        choices=("fp32", "fp64"),
        default="fp32",
        help="GMG preconditioner precision (fp32 = mixed, fp64 = full double)",
    )
    parser.add_argument("--warmup-steps", type=int, default=2,
                        help="Steps run before timing starts (trigger JIT compilation)")
    parser.add_argument("--benchmark-steps", type=int, default=5,
                        help="Steps timed after warmup")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    devices = jax.devices()
    platform = devices[0].platform
    device_kind = getattr(devices[0], "device_kind", str(devices[0]))

    print(
        f"[timing] platform={platform} device={device_kind} "
        f"field_solver={args.field_solver} time_scheme={args.time_scheme} "
        f"preconditioner={args.preconditioner_precision}",
        file=sys.stderr, flush=True,
    )

    # ------------------------------------------------------------------
    # Setup: build model and initial state (not timed).
    # ------------------------------------------------------------------
    print("[timing] building static model ...", file=sys.stderr, flush=True)
    request = RunRequest.from_paths(
        args.params,
        mesh=args.mesh,
        equilibrium=args.equilibrium,
        field_solver=args.field_solver,
        gmg_preconditioner_precision=args.preconditioner_precision,
        time_scheme=args.time_scheme,
    )
    static_model = build_static_model_from_request(request)
    initial_state = solve_fields_for_state(
        static_model,
        allocate_initial_state_from_request(
            request,
            static_model,
            layout_builder=runtime_layout_for_request,
        ),
    )
    ctx = build_step_context(request, static_model=static_model, initial_state=initial_state)
    step_function = _step_function_for_time_scheme(args, ctx.step_function)

    # ------------------------------------------------------------------
    # Warmup: run steps to trigger JIT compilation and device warm-up.
    # ------------------------------------------------------------------
    print(f"[timing] warmup ({args.warmup_steps} step(s)) ...", file=sys.stderr, flush=True)
    state = ctx.state
    for i in range(args.warmup_steps):
        t0 = time.perf_counter()
        result = run_one_step(ctx.plan, state, step_function=step_function)
        jax.block_until_ready(result.state.distribution)
        state = result.state
        elapsed = time.perf_counter() - t0
        print(f"[timing]   warmup step {i + 1}: {elapsed:.3f}s", file=sys.stderr, flush=True)

    # ------------------------------------------------------------------
    # Benchmark: time steady-state steps.
    # ------------------------------------------------------------------
    print(f"[timing] benchmark ({args.benchmark_steps} step(s)) ...", file=sys.stderr, flush=True)
    step_times: list[float] = []
    for i in range(args.benchmark_steps):
        t0 = time.perf_counter()
        result = run_one_step(ctx.plan, state, step_function=step_function)
        jax.block_until_ready(result.state.distribution)
        elapsed = time.perf_counter() - t0
        step_times.append(elapsed)
        state = result.state
        print(f"[timing]   step {i + 1}: {elapsed:.3f}s", file=sys.stderr, flush=True)

    step_times_arr = np.array(step_times)
    report = {
        "platform": str(platform),
        "device": str(device_kind),
        "field_solver": str(args.field_solver),
        "time_scheme": str(args.time_scheme),
        "preconditioner_precision": str(args.preconditioner_precision),
        "warmup_steps": int(args.warmup_steps),
        "benchmark_steps": int(args.benchmark_steps),
        "step_times_s": [round(float(t), 4) for t in step_times],
        "mean_s": round(float(step_times_arr.mean()), 4),
        "min_s": round(float(step_times_arr.min()), 4),
        "max_s": round(float(step_times_arr.max()), 4),
        "std_s": round(float(step_times_arr.std()), 4),
    }
    print(json.dumps(report), flush=True)
    return 0


def _step_function_for_time_scheme(args: argparse.Namespace, default_step_function):
    if args.time_scheme == "rk4":
        return default_step_function
    if args.time_scheme == "rk4-3/8":
        return step_direct_3_8_case
    if args.time_scheme == "ab4":
        return AdamsBashforth4Runner().step
    raise ValueError(f"unsupported time scheme: {args.time_scheme!r}")


if __name__ == "__main__":
    raise SystemExit(main())
