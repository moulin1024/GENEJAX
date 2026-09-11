"""Bounded FERK4 benchmark for single- and multi-host phi/vp/mu/species layouts."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

import jax

if os.environ.get("GENEJAX_STARTUP_DEBUG") == "1":
    import faulthandler
    faulthandler.dump_traceback_later(120, repeat=True)

if int(os.environ.get("SLURM_NTASKS", "1")) > 1:
    jax.distributed.initialize(
        coordinator_address=os.environ["GENEJAX_COORDINATOR"],
        num_processes=int(os.environ["SLURM_NTASKS"]),
        process_id=int(os.environ["SLURM_PROCID"]),
        local_device_ids=tuple(range(4)))

import jax.numpy as jnp
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("params", type=Path)
parser.add_argument("--phi-parts", type=int, default=16)
parser.add_argument("--mu-parts", type=int, default=1)
parser.add_argument("--vp-parts", type=int, default=1)
parser.add_argument("--species-parts", type=int, default=2)
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--steps", type=int, default=10)
args = parser.parse_args()
if args.warmup < 5 or args.steps < 5:
    parser.error("use at least five warmup and five measured steps")
requested_devices = args.phi_parts * args.vp_parts * args.mu_parts * args.species_parts
if requested_devices != jax.device_count():
    parser.error(f"layout requires {requested_devices} GPUs, JAX exposes {jax.device_count()}")
request = RunRequest.from_paths(args.params, field_solver="gmg",
    sharding="single" if requested_devices == 1 else "phi_species",
    distributed_backend="local" if requested_devices == 1 else "jax",
    jax_mode="distributed" if jax.process_count() > 1 else "single_host",
    phi_partitions=args.phi_parts, mu_partitions=args.mu_parts, species_partitions=args.species_parts,
    vp_partitions=args.vp_parts,
    time_stepping_scheme="ferk4", memory_mode="bounded", cache_endpoint_rhs=True)
print(json.dumps({"phase": "start", "layout": [args.phi_parts, args.vp_parts, args.mu_parts, args.species_parts],
    "process_index": jax.process_index(), "process_count": jax.process_count(),
    "device_count": jax.device_count(), "warmup": args.warmup, "timed_steps": args.steps,
    "params": str(args.params), "jax_version": jax.__version__,
    "environment": {k: os.environ.get(k) for k in (
        "GENEJAX_MAP_BATCH_ROWS", "GENEJAX_PHI_HALO_SCHEDULE", "GENEJAX_OVERLAP_PLANES",
        "GENEJAX_PACK_FIELD_BRIDGE", "NCCL_NCHANNELS_PER_NET_PEER", "NCCL_P2P_NET_CHUNKSIZE",
        "NCCL_PROTO", "NCCL_ALGO",
        "GENEJAX_MU_MESH_ORDER",
        "GENEJAX_VP_MESH_ORDER",
        "GENEJAX_REUSE_VP_HALOS",
        "GENEJAX_BPAR_ONLY",
        "GENEJAX_FIELD_OWNERS",
        "GENEJAX_FIELD_OWNER_PLACEMENT",
        "GENEJAX_BATCH_FIELD_DISPATCH",
        "GENEJAX_PHI_HALO_SELECT",
        "GENEJAX_FUSE_Y_MAPS",
        "GENEJAX_LOCAL_PREFIX_UNROLL",
        "GENEJAX_MAP_BACKEND",
        "GENEJAX_GMG_SMOOTHER_UNROLL",
        "GENEJAX_TUPLE_STENCIL",
        "GENEJAX_OVERLAP_ALLOW_PARTIAL",
        "GENEJAX_SOLVER_DETAIL", "GENEJAX_TRACE_WRAPPER",
        "JAX_ENABLE_PGLE", "JAX_PGLE_PROFILING_RUNS",
        "XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION")}}), flush=True)
model = build_static_model_from_request(request)
print(json.dumps({"phase": "model_ready"}), flush=True)
context = runtime_context_for_request(request, model)
state = allocate_initial_state_from_request(request, model)
print(json.dumps({"phase": "distribution_ready"}), flush=True)
state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=context)
print(json.dumps({"phase": "initial_fields_ready"}), flush=True)
prepared = build_step_context(request, static_model=model, initial_state=state, runtime_context=context)
print(json.dumps({"phase": "stepper_ready"}), flush=True)
plan, step, state = prepared.plan, prepared.step_function, prepared.state
del prepared
if os.environ.get("GENEJAX_COMPILE_STATS") == "1":
    runner = plan.stepper
    f, fields = state.distribution, state.fields
    log = runner.tiles.log_for(f)
    inputs = (fields.phi, fields.apar, fields.bpar, fields.epar, log)
    directory = Path("mu_hlo") / os.environ.get("SLURM_JOB_ID", "local")
    if jax.process_index() == 0:
        directory.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("first", (f, *inputs, plan.dt / 6, plan.dt / 2)),
        ("advance", (f, f, f, *inputs, plan.dt / 3, plan.dt / 2)),
        ("final", (f, f, *inputs, plan.dt / 6)),
        ("ohm_cached", (f, *inputs[:3], log)),
    ):
        compiled = getattr(runner.tiles, name).lower(*values).compile()
        if jax.process_index() == 0:
            stats = compiled.memory_analysis()
            print(json.dumps({"phase": "compile", "kernel": name,
                **{k: getattr(stats, k) for k in ("argument_size_in_bytes", "output_size_in_bytes",
                    "alias_size_in_bytes", "temp_size_in_bytes")}}), flush=True)
            (directory / (name + ".hlo")).write_text(compiled.as_text())
    del f, fields, log, inputs, values, compiled
samples = []
detail_times = {}
if os.environ.get("GENEJAX_SOLVER_DETAIL") == "1":
    from dataclasses import replace
    def measured(name, fn, *, fields=False):
        def call(*values, **kwargs):
            begin = time.perf_counter()
            result = fn(*values, **kwargs)
            jax.block_until_ready((result.phi, result.apar, result.bpar) if fields else result)
            detail_times[name] = detail_times.get(name, 0.) + time.perf_counter() - begin
            return result
        return call
    runner = plan.stepper
    runner.tiles.maxwell = measured("maxwell_source", runner.tiles.maxwell)
    runner.tiles.bpar = measured("bpar_source", runner.tiles.bpar)
    runner.tiles.ohm_cached = measured("ohm_source_cached", runner.tiles.ohm_cached)
    runner.tiles.ohm = measured("ohm_source", runner.tiles.ohm)
    runner.tiles.finish_rhs = measured("endpoint_induction", runner.tiles.finish_rhs)
    if runner.tiles.reuse_vp_halos:
        runner.tiles.ohm_cached_halos = measured("ohm_source_cached", runner.tiles.ohm_cached_halos)
        runner.tiles.finish_rhs_halos = measured("endpoint_induction", runner.tiles.finish_rhs_halos)
    runner.resources = replace(runner.resources,
        field_solver=measured("maxwell_solve", runner.resources.field_solver, fields=True),
        ohm_solver=measured("ohm_solve", runner.resources.ohm_solver))
    if runner.phi_field_owner is not None:
        runner.phi_field_owner.maxwell = measured("phi_maxwell_solve_broadcast", runner.phi_field_owner.maxwell)
        runner.phi_field_owner.ohm = measured("phi_ohm_solve_broadcast", runner.phi_field_owner.ohm)
    elif runner.field_owner is not None:
        runner.field_owner.gather_many = measured("field_gather", runner.field_owner.gather_many)
        runner.field_owner.call = measured("owner_solve_broadcast", runner.field_owner.call)
capture_step = int(os.environ.get("GENEJAX_CAPTURE_STEP", "0"))
if capture_step:
    import ctypes
    cuda_profiler = ctypes.CDLL("libcudart.so")
for i in range(args.warmup + args.steps):
    detail_times.clear()
    if i + 1 == capture_step and cuda_profiler.cudaProfilerStart() != 0:
        raise RuntimeError("cudaProfilerStart failed")
    start = time.perf_counter()
    result = step(plan, state)
    jax.block_until_ready(result.state.distribution)
    state = result.state
    del result
    elapsed = time.perf_counter() - start
    if i + 1 == capture_step and cuda_profiler.cudaProfilerStop() != 0:
        raise RuntimeError("cudaProfilerStop failed")
    if i >= args.warmup:
        samples.append(elapsed)
    print(json.dumps({"step": i + 1, "seconds": elapsed, "timed": i >= args.warmup,
        "timing": plan.stepper.last_timing,
        "detail": detail_times,
        "memory": [d.memory_stats() for d in jax.local_devices()]}), flush=True)
finite = [bool(jnp.all(jnp.isfinite(state.distribution)))]
finite += [bool(jnp.all(jnp.isfinite(getattr(state.fields, key))))
           for key in ("phi", "apar", "bpar", "epar")]
print(json.dumps({"phase": "complete", "all_finite": all(finite),
    "median_seconds": statistics.median(samples),
    "memory": [d.memory_stats() for d in jax.local_devices()]}), flush=True)
if not all(finite):
    raise RuntimeError("non-finite final state")
if jax.process_count() > 1:
    jax.distributed.shutdown()
