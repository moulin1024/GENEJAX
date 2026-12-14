"""Measure the same prepared execution path used by run_case."""

import argparse
import json
import statistics
import time
from pathlib import Path

import jax

from genejax.workflows import (
    RunRequest,
    build_static_model_from_request,
    build_step_context,
)
from genejax.workflows.execution import (
    runtime_context_for_request,
    runtime_layout_for_request,
    solve_initial_fields_for_runtime_state,
)
from genejax.workflows.initial_state import allocate_initial_state_from_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("params", type=Path)
    parser.add_argument("--field-solver", choices=("direct", "hypre"), default="hypre")
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    request = RunRequest.from_paths(args.params, field_solver=args.field_solver)
    model = build_static_model_from_request(request)
    context = runtime_context_for_request(request, model)
    state = allocate_initial_state_from_request(
        request,
        model,
        layout_builder=runtime_layout_for_request,
        process_context=context.process_context,
    )
    state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=context)
    prepared = build_step_context(
        request, static_model=model, initial_state=state, runtime_context=context
    )
    samples = []
    for _ in range(args.steps + 1):
        start = time.perf_counter()
        result = prepared.step_function(prepared.plan, state)
        jax.block_until_ready(result.state.distribution)
        samples.append(time.perf_counter() - start)
        state = result.state
    print(
        json.dumps(
            {
                "first_step_seconds": samples[0],
                "median_warmed_step_seconds": statistics.median(samples[1:]),
                "warmed_samples_seconds": samples[1:],
                "device": str(jax.devices()[0]),
                "device_memory_stats": jax.devices()[0].memory_stats(),
                "steps": args.steps,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
