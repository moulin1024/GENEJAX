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
parser.add_argument("--rz-parts", type=int, default=1)
parser.add_argument("--species-parts", type=int, default=2)
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--steps", type=int, default=10)
parser.add_argument("--memory-mode", choices=("bounded", "minimum"), default="bounded")
parser.add_argument("--scheme", choices=("ferk4", "fe-lsrk54"), default="ferk4")
parser.add_argument("--maxiter", type=int, default=None,
                    help="explicit field-solver iteration cap; default uses the case file")
parser.add_argument("--lsrk-residual-storage", choices=("device", "hbm", "pinned_host"),
                    default=os.environ.get("GENEJAX_LSRK_RESIDUAL_STORAGE"))
args = parser.parse_args()
if args.lsrk_residual_storage is not None:
    if args.scheme != "fe-lsrk54":
        parser.error("--lsrk-residual-storage requires --scheme fe-lsrk54")
    os.environ["GENEJAX_LSRK_RESIDUAL_STORAGE"] = args.lsrk_residual_storage
if args.warmup < 5 or args.steps < 5:
    parser.error("use at least five warmup and five measured steps")
requested_devices = args.phi_parts * args.rz_parts * args.vp_parts * args.mu_parts * args.species_parts
if requested_devices != jax.device_count():
    parser.error(f"layout requires {requested_devices} GPUs, JAX exposes {jax.device_count()}")
request = RunRequest.from_paths(args.params, field_solver="gmg",
    iterative_maxiter=args.maxiter,
    sharding="single" if requested_devices == 1 else "phi_species",
    distributed_backend="local" if requested_devices == 1 else "jax",
    jax_mode="distributed" if jax.process_count() > 1 else "single_host",
    phi_partitions=args.phi_parts, mu_partitions=args.mu_parts, species_partitions=args.species_parts,
    vp_partitions=args.vp_parts, rz_partitions=args.rz_parts,
    time_stepping_scheme=args.scheme, memory_mode=args.memory_mode,
    cache_endpoint_rhs=args.memory_mode != "minimum")
print(json.dumps({"phase": "start", "layout": [args.phi_parts, args.vp_parts, args.mu_parts, args.species_parts],
    "rz_parts": args.rz_parts, "layout_axes": ["phi", "vp", "mu", "species"],
    "memory_mode": request.memory_mode, "cache_endpoint_rhs": request.cache_endpoint_rhs,
    "scheme": args.scheme,
    "process_index": jax.process_index(), "process_count": jax.process_count(),
    "device_count": jax.device_count(), "warmup": args.warmup, "timed_steps": args.steps,
    "params": str(args.params), "jax_version": jax.__version__,
    "environment": {k: os.environ.get(k) for k in (
        "GENEJAX_TIMING",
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
        "GENEJAX_SOLVER_DETAIL", "GENEJAX_TRACE_WRAPPER", "GENEJAX_LSRK_RESIDUAL_STORAGE",
        "XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB", "GENEJAX_HBM_FRACTION",
        "GENEJAX_LSRK_PINNED_REUSE", "GENEJAX_MINIMUM_RHS_MU_TILE",
        "GENEJAX_FUSED_INITIAL_BROADCAST", "GENEJAX_FIELD_MAXITER",
        "GENEJAX_LSRK_UPLOAD_PREFETCH",
        "GENEJAX_LSRK_DOWNLOAD_OVERLAP",
        "GENEJAX_LSRK_REUSE_ENDPOINT_RHS", "GENEJAX_LSRK_REUSE_ENDPOINT_DFDVP",
        "GENEJAX_LSRK_BATCH_PREDICT", "GENEJAX_LSRK_EXTRAPOLATE_ENDPOINT_GUESS",
        "JAX_ENABLE_PGLE", "JAX_PGLE_PROFILING_RUNS",
        "XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_ALLOCATOR",
        "XLA_PYTHON_CLIENT_PREALLOCATE", "TF_FORCE_UNIFIED_MEMORY",
        "GENEJAX_MEMORY_ALLOCATOR", "GENEJAX_UNIFIED_MEMORY_FRACTION")}}), flush=True)
model = build_static_model_from_request(request)
policy = model.policies["field"]["policy"]
print(json.dumps({"phase": "model_ready", "field_policy": {
    "rtol": policy.tol, "atol": policy.atol, "maxiter": policy.maxiter,
    "preconditioner_precision": policy.preconditioner_precision}}), flush=True)
context = runtime_context_for_request(request, model)
if args.rz_parts > 1:
    rz_plan = context.device_sharding.rz_plan
    print(json.dumps({"phase": "rz_partition", "distribution": rz_plan.distribution.statistics(),
                      "fields": rz_plan.fields.statistics()}), flush=True)
state = allocate_initial_state_from_request(request, model)
print(json.dumps({"phase": "distribution_ready",
    "distribution_shape": list(state.distribution.shape),
    "global_distribution_bytes": state.distribution.nbytes,
    "local_shard_bytes": [s.data.nbytes for s in state.distribution.addressable_shards],
    "hbm_two_register_bytes_per_gpu": ([2*s.data.nbytes for s in state.distribution.addressable_shards]
        if args.lsrk_residual_storage == "hbm" else None)}), flush=True)
compile_only = os.environ.get("GENEJAX_COMPILE_STATS") == "1" and os.environ.get("GENEJAX_COMPILE_ONLY") == "1"
if not compile_only:
    state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=context)
print(json.dumps({"phase": "compile_only_zero_fields" if compile_only else "initial_fields_ready"}), flush=True)
prepared = build_step_context(request, static_model=model, initial_state=state, runtime_context=context)
print(json.dumps({"phase": "stepper_ready", "effective_memory_policy": {
    "mode": prepared.plan.memory_mode, "endpoint_rhs_cache": prepared.plan.stepper.cache_endpoint_rhs,
    "residual_storage": getattr(prepared.plan.stepper,"residual_storage","device"),
    "lsrk_endpoint_rhs_reuse": getattr(prepared.plan.stepper,"reuse_endpoint_rhs",False),
    "endpoint_vp_halo_reuse": prepared.plan.stepper.tiles.reuse_vp_halos,
    "lsrk_endpoint_dfdvp_reuse": prepared.plan.stepper.tiles.reuse_endpoint_dfdvp,
    "lsrk_extrapolate_endpoint_guess": getattr(prepared.plan.stepper,"extrapolate_endpoint_guess",False),
    "lsrk_batch_predict": getattr(prepared.plan.stepper,"batch_predict",False),
    "pinned_reuse": getattr(getattr(prepared.plan.stepper.tiles,"host_residual",None),"pinned_pool",None) is not None,
    "upload_prefetch": getattr(getattr(prepared.plan.stepper.tiles,"host_residual",None),"upload_prefetch",False),
    "download_overlap": getattr(getattr(prepared.plan.stepper.tiles,"host_residual",None),"download_overlap",False),
    "residual_pool_scope": "process_local" if getattr(
        getattr(prepared.plan.stepper.tiles,"host_residual",None),"pinned_pool",None) is not None else None,
    "mu_stencil_tile": prepared.plan.stepper.tiles.minimum_rhs_mu_tile if prepared.plan.stepper.minimum_memory else None,
    "overlap_planes": prepared.plan.stepper.tiles.overlap_planes,
    "tuple_stencil": prepared.plan.stepper.tiles.tuple_stencil,
    "bpar_only": prepared.plan.stepper.bpar_only}}), flush=True)
if args.rz_parts > 1:
    print(json.dumps({"phase": "rz_gmg_hierarchy", "levels": [
        {"active_owners": level.active, **level.rows.statistics()}
        for level in prepared.plan.stepper.phi_field_owner.solver.levels]}), flush=True)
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
    kernels = (
        ("maxwell", (f,)),
        ("first", (f, *inputs, plan.dt / 6, plan.dt / 2)),
        ("advance", (f, f, f, *inputs, plan.dt / 3, plan.dt / 2)),
        ("final", (f, f, *inputs, plan.dt / 6)),
        ("ohm" if runner.minimum_memory else "ohm_cached", (f, *inputs[:3], log)),
    )
    if args.scheme == "fe-lsrk54":
        from genejax.timestep.lsrk54_runner import A, B
        r = (jax.ShapeDtypeStruct(f.shape, f.dtype,
             sharding=f.sharding.with_memory_kind("pinned_host"))
             if runner.residual_storage == "pinned_host" else f)
        kernels = (("maxwell", (f,)), ("lsrk_first", (f, *inputs, plan.dt)),
                   ("lsrk_residual", (f, r, *inputs, A[1], plan.dt)),
                   ("lsrk_update", (f, r, B[1])), ("ohm", (f, *inputs[:3], log)))
        if runner.residual_storage == "pinned_host":
            host = runner.tiles.host_residual
            ctx = jax.eval_shape(host.prepare, f, *inputs[:3], log)
            tile = jax.ShapeDtypeStruct((args.phi_parts,*f.shape[1:]),f.dtype)
            previous = jax.ShapeDtypeStruct((2*args.phi_parts,*f.shape[1:]),f.dtype)
            prefix = (f,ctx,inputs[3],log,0,previous)
            kernels = (("lsrk_prepare", (f,*inputs[:3],log)), ("maxwell", (f,)),
                ("lsrk_rolling_first", (*prefix,plan.dt)),
                ("lsrk_rolling_advance", (*prefix,tile,A[1],plan.dt)),
                ("lsrk_rolling_rotate", (f,previous,0)),
                ("lsrk_rolling_update", (f,tile,B[1],0)),
                ("ohm", (f,*inputs[:3],log)))
            del host, ctx, tile, previous, prefix
        del r
    for name, values in kernels:
        compiled = getattr(runner.tiles, name).lower(*values).compile()
        if jax.process_index() == 0:
            stats = compiled.memory_analysis()
            print(json.dumps({"phase": "compile", "kernel": name,
                "tile_kernel_only": (args.scheme == "fe-lsrk54" and runner.residual_storage == "pinned_host"
                                     and name.startswith("lsrk_rolling_")),
                **{k: getattr(stats, k) for k in ("argument_size_in_bytes", "output_size_in_bytes",
                    "alias_size_in_bytes", "temp_size_in_bytes",
                    "host_argument_size_in_bytes", "host_output_size_in_bytes",
                    "host_alias_size_in_bytes", "host_temp_size_in_bytes")}}), flush=True)
            (directory / (name + ".hlo")).write_text(compiled.as_text())
    del f, fields, log, inputs, values, compiled, kernels
    if os.environ.get("GENEJAX_COMPILE_ONLY") == "1":
        if jax.process_count() > 1:
            jax.distributed.shutdown()
        raise SystemExit(0)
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
    final_diagnostics = result.stage_diagnostics[-1]
    del result
    elapsed = time.perf_counter() - start
    if i + 1 == capture_step and cuda_profiler.cudaProfilerStop() != 0:
        raise RuntimeError("cudaProfilerStop failed")
    if i >= args.warmup:
        samples.append(elapsed)
    residual_pool = getattr(getattr(plan.stepper.tiles,"host_residual",None),"pinned_pool",None)
    print(json.dumps({"step": i + 1, "seconds": elapsed, "timed": i >= args.warmup,
        "endpoint_rhs_local_shard_bytes": ([s.data.nbytes for s in plan.stepper.endpoint_rhs.addressable_shards]
            if plan.stepper.endpoint_rhs is not None else []),
        "local_residual_pool": None if residual_pool is None else {
            "allocated_bytes": residual_pool.allocated_bytes,
            "limit_bytes": residual_pool.limit_bytes,
            "slots": len(residual_pool.slots),
            "live_handles": sum(s["used"] for s in residual_pool.slots)},
        "endpoint_diagnostics": {name: {key: float(getattr(getattr(final_diagnostics, name), key))
            for key in ("max_relative_residual", "iterations")}
            for name in ("quasineutrality", "ampere", "ohm")},
        "timing": plan.stepper.last_timing or {},
        "detail": {**detail_times, **{"residual_"+k:v for k,v in
            getattr(plan.stepper,"last_host_timing",{}).items()}},
        "memory": [d.memory_stats() for d in jax.local_devices()]}), flush=True)
finite = [bool(jnp.all(jnp.isfinite(state.distribution)))]
finite += [bool(jnp.all(jnp.isfinite(getattr(state.fields, key))))
           for key in ("phi", "apar", "bpar", "epar")]
print(json.dumps({"phase": "complete", "all_finite": all(finite),
    "median_seconds": statistics.median(samples),
    "endpoint_diagnostics": {name: {key: float(getattr(getattr(final_diagnostics, name), key))
        for key in ("max_residual_norm", "max_relative_residual", "iterations")}
        for name in ("quasineutrality", "ampere", "ohm")},
    "memory": [d.memory_stats() for d in jax.local_devices()]}), flush=True)
if not all(finite):
    raise RuntimeError("non-finite final state")
if os.environ.get("GENEJAX_PROFILE_OWNED_COMPONENTS") == "1":
    from profile_owned_components import profile_owned_components
    profile_owned_components(plan.stepper.tiles, state)
if jax.process_count() > 1:
    jax.distributed.shutdown()
