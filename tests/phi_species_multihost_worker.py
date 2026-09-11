"""Subprocess numerical gate: global phi/species mesh versus local FERK4."""
import sys
import os
from dataclasses import replace
import jax
import numpy as np

from genejax.backend.jax_process import initialize_jax_distributed

slurm = "GENEJAX_COORDINATOR" in os.environ
initialize_jax_distributed(
    coordinator_address=os.environ["GENEJAX_COORDINATOR"] if slurm else sys.argv[2],
    num_processes=2,
    process_id=int(os.environ["SLURM_PROCID"] if slurm else sys.argv[1]),
    local_device_ids=tuple(range(4)) if slurm else (0, 1))
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state

request = RunRequest.from_paths(sys.argv[1] if slurm else sys.argv[3], field_solver="gmg",
    time_stepping_scheme="ferk4", memory_mode="bounded", cache_endpoint_rhs=True)
model = build_static_model_from_request(request)
distributed = replace(request, sharding="phi_species", distributed_backend="jax",
                      jax_mode="distributed", phi_partitions=jax.device_count() // 2, species_partitions=2)

def prepare(req):
    ctx = runtime_context_for_request(req, model)
    state = allocate_initial_state_from_request(req, model)
    state = solve_initial_fields_for_runtime_state(req, model, state, runtime_context=ctx)
    return build_step_context(req, static_model=model, initial_state=state, runtime_context=ctx)

local = prepare(request)
owned = prepare(distributed)
owner_calls = []
def counted(fn):
    def call(*args, **kwargs):
        assert jax.process_index() == 0, "field solver executed off the owner host"
        owner_calls.append(1)
        return fn(*args, **kwargs)
    return call
runner = owned.plan.stepper
runner.resources = replace(runner.resources, field_solver=counted(runner.resources.field_solver),
                           ohm_solver=counted(runner.resources.ohm_solver))
local_state, owned_state = local.state, owned.state
for _ in range(4):
    local_state = local.step_function(local.plan, local_state).state
    owned_state = owned.step_function(owned.plan, owned_state).state
    pairs = [(owned_state.distribution, local_state.distribution)]
    pairs += [(getattr(owned_state.fields, key), getattr(local_state.fields, key))
              for key in ("phi", "apar", "bpar", "epar")]
    if owned.plan.stepper.endpoint_rhs is not None:
        pairs.append((owned.plan.stepper.endpoint_rhs, local.plan.stepper.endpoint_rhs))
    for global_value, expected in pairs:
        host = np.asarray(expected)
        for shard in global_value.addressable_shards:
            np.testing.assert_allclose(np.asarray(shard.data), host[shard.index],
                                       rtol=3.e-9, atol=3.e-10)
print("multi-host phi/species numerical gate passed", flush=True)
assert bool(owner_calls) == (jax.process_index() == 0)
jax.distributed.shutdown()
