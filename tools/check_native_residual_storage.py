"""Full-size fixed-field CK54 replay: FFI host-offloaded vs device residual equivalence."""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from genejax.timestep.lsrk54_runner import A, B
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import (
    runtime_context_for_request,
    solve_initial_fields_for_runtime_state,
)
from genejax.workflows.initial_state import allocate_initial_state_from_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("params")
    args = parser.parse_args()
    if jax.process_count() != 1 or jax.device_count() != 4:
        parser.error("requires one four-GPU node")
    req = RunRequest.from_paths(
        args.params,
        field_solver="hypre",
        sharding="phi_species",
        distributed_backend="jax",
        jax_mode="single_host",
        phi_partitions=2,
        species_partitions=2,
        time_stepping_scheme="fe-lsrk54",
        memory_mode="minimum",
        cache_endpoint_rhs=False,
    )
    model = build_static_model_from_request(req)
    ctx = runtime_context_for_request(req, model)
    state = allocate_initial_state_from_request(req, model)
    state = solve_initial_fields_for_runtime_state(req, model, state, runtime_context=ctx)
    prepared = build_step_context(req, static_model=model, initial_state=state, runtime_context=ctx)
    tiles = prepared.plan.stepper.tiles
    tiles.enable_lsrk_host_residual()
    host = tiles.host_residual
    current = prepared.state.distribution
    fields = prepared.state.fields
    inputs = tuple(getattr(fields, k) for k in ("phi", "apar", "bpar", "epar")) + (tiles.log_for(current),)
    ref = jnp.copy(current)
    print(json.dumps({"phase": "initial_snapshot", "shape": current.shape, "bytes": current.nbytes}), flush=True)

    residual = None
    for i, (a, b) in enumerate(zip(A, B, strict=True)):
        begin = time.perf_counter()
        current, residual = host.stage(current, residual, *inputs, a, b, prepared.plan.dt, i == 4)
        current.block_until_ready()
        print(json.dumps({"phase": "ffi_host_stage", "stage": i + 1, "seconds": time.perf_counter() - begin}), flush=True)
    assert residual is None
    host.close()

    ref_r = None
    for i, (a, b) in enumerate(zip(A, B, strict=True)):
        rhs = tiles.rhs(ref, *inputs)
        ref_r = prepared.plan.dt * rhs if i == 0 else a * ref_r + prepared.plan.dt * rhs
        ref = ref + b * ref_r
    diff = jnp.abs(current - ref)
    max_abs = float(jnp.max(diff))
    max_ref = float(jnp.max(jnp.abs(ref)))
    max_norm = float(jnp.max(diff / (1e-12 + 1e-12 * jnp.abs(ref))))
    passed = bool(np.isfinite(max_norm) and max_norm <= 1.0)
    print(
        json.dumps(
            {
                "phase": "complete",
                "max_abs_error": max_abs,
                "max_reference": max_ref,
                "max_normalized_error": max_norm,
                "passed": passed,
            }
        ),
        flush=True,
    )
    if not passed:
        raise RuntimeError("full-size residual storage equivalence failed")


if __name__ == "__main__":
    main()
