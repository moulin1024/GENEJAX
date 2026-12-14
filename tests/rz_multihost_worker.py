"""Multi-host TCV-X21 spatial-ownership gate against native single-GPU FERK4.

The optional small-velocity override changes only this correctness fixture;
production scaling uses the unchanged input deck.
"""
import os
import sys
import json
from dataclasses import replace
import jax
import numpy as np

jax.distributed.initialize(coordinator_address=os.environ["GENEJAX_COORDINATOR"],
    num_processes=int(os.environ["SLURM_NTASKS"]), process_id=int(os.environ["SLURM_PROCID"]),
    local_device_ids=tuple(range(4)))

from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request

base = RunRequest.from_paths(sys.argv[1], field_solver="hypre", time_stepping_scheme="ferk4",
                             memory_mode="bounded", cache_endpoint_rhs=True,
                             iterative_tol=1.e-14, iterative_atol=1.e-16, iterative_maxiter=150)
if os.environ.get("GENEJAX_RZ_GATE_SMALL_VELOCITY") == "1":
    base = replace(base, run=replace(base.run, mesh=replace(base.run.mesh, n_points_vp=8, n_points_mu=4)))
request = replace(base, sharding="phi_species", distributed_backend="jax", jax_mode="distributed",
    phi_partitions=int(os.environ["GENEJAX_PHI_PARTS"]), rz_partitions=int(os.environ["GENEJAX_RZ_PARTS"]),
    mu_partitions=int(os.environ["GENEJAX_MU_PARTS"]), species_partitions=int(os.environ["GENEJAX_SPECIES_PARTS"]))
model = build_static_model_from_request(base)
print(json.dumps({"phase": "model_ready", "mesh_rows": int(model.mesh["n_mesh"]),
                  "vp": int(model.velocity_grid.vp.size), "mu": int(model.velocity_grid.mu.size)}), flush=True)

def prepare(req):
    context = runtime_context_for_request(req, model)
    state = allocate_initial_state_from_request(req, model)
    state = solve_initial_fields_for_runtime_state(req, model, state, runtime_context=context)
    return build_step_context(req, static_model=model, initial_state=state, runtime_context=context), context

reference, _ = prepare(base)
print("reference ready", flush=True)
distributed, context = prepare(request)
rows = context.device_sharding.rz_plan.distribution
print(json.dumps({"phase": "distributed_ready", **rows.statistics()}), flush=True)

def compare(actual, expected, axis, label):
    # Only local GPU shards are copied. Never gather the global distribution.
    expected = np.asarray(expected)
    largest = 0.
    for shard in actual.addressable_shards:
        ids = rows.owned_ids.ravel()[shard.index[axis]]
        valid = rows.owned_valid.ravel()[shard.index[axis]]
        index = list(shard.index); index[axis] = slice(None)
        wanted = np.take(expected[tuple(index)], ids, axis=axis)
        shape = [1] * wanted.ndim; shape[axis] = len(ids)
        wanted = wanted * valid.reshape(shape)
        got = np.asarray(shard.data)
        largest = max(largest, float(np.max(np.abs(got - wanted))))
        np.testing.assert_allclose(got, wanted, rtol=3.e-9, atol=3.e-10, err_msg=label)
    print(json.dumps({"comparison": label, "max_abs_error": largest}), flush=True)

a, b = reference.state, distributed.state
compare(b.distribution, a.distribution, 2, "initial_f")
for key in ("phi", "apar", "bpar", "epar"):
    compare(getattr(b.fields, key), getattr(a.fields, key), 1, f"initial_{key}")
for i in range(4):
    result_a = reference.step_function(reference.plan, a)
    a = result_a.state
    print(json.dumps({"phase": "reference_step_ready", "step": i + 1}), flush=True)
    result_b = distributed.step_function(distributed.plan, b)
    b = result_b.state
    for name, result in (("native", result_a), ("rz", result_b)):
        diagnostic = result.stage_diagnostics[-1]
        print(json.dumps({"phase": "diagnostics", "implementation": name, "step": i + 1,
            "equations": {key: {quantity: float(getattr(getattr(diagnostic, key), quantity))
                for quantity in ("max_residual_norm", "max_relative_residual", "iterations")}
                for key in ("quasineutrality", "ampere", "ohm")}}), flush=True)
    del result_a, result_b
    compare(b.distribution, a.distribution, 2, f"step{i + 1}_f")
    for key in ("phi", "apar", "bpar", "epar"):
        compare(getattr(b.fields, key), getattr(a.fields, key), 1, f"step{i + 1}_{key}")
    cached = distributed.plan.stepper.endpoint_rhs
    if cached is not None:
        compare(cached, reference.plan.stepper.endpoint_rhs, 2, f"step{i + 1}_endpoint_rhs")
    else:
        assert reference.plan.stepper.endpoint_rhs is None
print("multi-host RZ numerical gate passed", flush=True)
jax.distributed.shutdown()
