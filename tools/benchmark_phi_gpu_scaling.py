"""Benchmark prepared one-GPU or process-local phi execution and save comparison data."""

import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("params", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 1:
        parser.error("warmup and measured steps must be positive")

    import jax
    import numpy as np

    from genejax.backend.jax_process import initialize_jax_distributed

    if args.distributed:
        initialize_jax_distributed(
            coordinator_address=os.environ["PHI_BENCH_COORDINATOR"],
            num_processes=int(os.environ["SLURM_NTASKS"]),
            process_id=int(os.environ["SLURM_PROCID"]),
            local_device_ids=(int(os.environ.get("GENEJAX_JAX_LOCAL_DEVICE_IDS", "0")),),
        )
    devices = jax.local_devices()
    assert len(devices) == 1 and devices[0].platform == "gpu", devices
    print(f"local_devices={devices} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    rank = jax.process_index()
    parts = jax.process_count()
    output = args.output / f"rank_{rank:05d}"
    output.mkdir(parents=True, exist_ok=True)

    from genejax.runtime.profiling import synchronize
    from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
    from genejax.workflows.execution import (
        runtime_context_for_request,
        runtime_layout_for_request,
        solve_initial_fields_for_runtime_state,
    )
    from genejax.workflows.initial_state import allocate_initial_state_from_request

    def barrier(label):
        if parts > 1:
            from jax.experimental.multihost_utils import sync_global_devices
            sync_global_devices(label)

    def save_state(state, label):
        np.save(output / f"{label}_distribution.npy", np.asarray(state.distribution))
        for name in ("phi", "apar", "bpar", "epar"):
            value = np.asarray(getattr(state.fields, name))
            assert np.isfinite(value).all(), (label, name)
            np.save(output / f"{label}_{name}.npy", value)
        assert bool(jax.device_get(jax.numpy.all(jax.numpy.isfinite(state.distribution))))

    request = RunRequest.from_paths(
        args.params, field_solver="gmg", output_dir=args.output,
        iterative_tol=1.e-10, iterative_atol=1.e-12, iterative_maxiter=50,
        gmg_preconditioner_precision="fp32",
        sharding="phi" if args.distributed else "single",
        distributed_backend="jax" if args.distributed else "local",
        jax_mode="distributed" if args.distributed else "single_host",
        field_solve_distribution="source_reduce" if args.distributed else "owner_broadcast",
    )
    start_setup = time.perf_counter()
    print(f"rank={rank} build model", flush=True)
    model = build_static_model_from_request(request)
    assert model.kinetic_static_arrays["static"]["production_static_rhs"]
    context = runtime_context_for_request(request, model)
    state = allocate_initial_state_from_request(
        request, model, layout_builder=runtime_layout_for_request,
        process_context=context.process_context,
    )
    state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=context)
    prepared = build_step_context(request, static_model=model, initial_state=state, runtime_context=context)
    synchronize((state.distribution, state.fields))
    setup_seconds = time.perf_counter() - start_setup
    save_state(state, "initial")
    print(f"rank={rank} shape={state.distribution.shape} setup={setup_seconds:.3f}s", flush=True)
    samples = []
    for index in range(args.warmup + args.steps):
        barrier(f"step_{index}_start")
        start = time.perf_counter()
        result = prepared.step_function(prepared.plan, state)
        synchronize((result.state.distribution, result.state.fields))
        elapsed = time.perf_counter() - start
        state = result.state
        samples.append(elapsed)
        print(f"rank={rank} step={index + 1} warmup={index < args.warmup} elapsed={elapsed:.6f}s", flush=True)
    barrier("steps_done")
    save_state(state, "final")
    partition = context.process_context.process_local_slice if context.process_context else (0, int(model.mesh["n_phi"]))
    report = {
        "rank": rank, "parts": parts, "phi_slice": partition,
        "shape": list(state.distribution.shape), "step": int(state.step), "time": float(state.time),
        "params": str(args.params), "dt": request.dt, "jax_version": jax.__version__,
        "device": devices[0].device_kind, "hostname": os.uname().nodename,
        "solver": "gmg", "tol": 1.e-10, "atol": 1.e-12, "maxiter": 50,
        "preconditioner_precision": "fp32", "setup_seconds": setup_seconds,
        "warmup_seconds": samples[:args.warmup], "step_seconds": samples[args.warmup:],
        "device_memory": devices[0].memory_stats(), "all_finite": True,
        "runner": prepared.step_function.__name__,
    }
    (output / "timing.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, default=str), flush=True)
    barrier("reports_written")
    if args.distributed:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main()
