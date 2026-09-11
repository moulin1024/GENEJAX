"""Measure one-host phi × species RK4 scaling and save states for comparison."""

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from genejax.runtime.profiling import synchronize
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, runtime_layout_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("params", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phi-partitions", type=int, required=True)
    parser.add_argument("--species-partitions", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--scheme", choices=("rk4", "ferk4"), default=None)
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 1:
        parser.error("warmup and steps must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    request = RunRequest.from_paths(
        args.params, sharding="phi_species", distributed_backend="jax",
        phi_partitions=args.phi_partitions, species_partitions=args.species_partitions,
        time_stepping_scheme=args.scheme,
        iterative_tol=1.e-10, iterative_atol=1.e-12, iterative_maxiter=50,
    )
    start = time.perf_counter()
    print("Building model", flush=True)
    model = build_static_model_from_request(request)
    context = runtime_context_for_request(request, model)
    state = allocate_initial_state_from_request(request, model, layout_builder=runtime_layout_for_request)
    state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=context)
    prepared = build_step_context(request, static_model=model, initial_state=state, runtime_context=context)
    synchronize((state.distribution, state.fields))
    setup = time.perf_counter() - start

    def save(label):
        for name in ("distribution", "phi", "apar", "bpar", "epar"):
            value = state.distribution if name == "distribution" else getattr(state.fields, name)
            host = np.asarray(value)
            if not np.isfinite(host).all():
                raise ValueError(f"non-finite {label} {name}")
            np.save(args.output / f"{label}_{name}.npy", host)

    save("initial")
    samples = []
    for index in range(args.warmup + args.steps):
        start = time.perf_counter()
        state = prepared.step_function(prepared.plan, state).state
        synchronize((state.distribution, state.fields))
        elapsed = time.perf_counter() - start
        samples.append(elapsed)
        expected = context.device_sharding.distribution
        if not state.distribution.sharding.is_equivalent_to(expected, 5):
            raise ValueError(f"distribution lost requested sharding: {state.distribution.sharding}")
        print(f"step={index + 1} seconds={elapsed:.6f} sharding={state.distribution.sharding}", flush=True)
    save("final")
    report = {
        "phi_partitions": args.phi_partitions, "species_partitions": args.species_partitions,
        "shape": list(state.distribution.shape), "params": str(args.params),
        "step": int(state.step), "time": float(state.time), "dt": request.dt,
        "jax_version": jax.__version__, "device": jax.devices()[0].device_kind,
        "setup_seconds": setup, "warmup_seconds": samples[:args.warmup],
        "step_seconds": samples[args.warmup:],
        "mean_seconds": float(np.mean(samples[args.warmup:])),
        "distribution_shards": [list(s.data.shape) for s in state.distribution.addressable_shards],
        "device_memory": [d.memory_stats() for d in context.device_sharding.mesh.devices.flat],
    }
    (args.output / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
