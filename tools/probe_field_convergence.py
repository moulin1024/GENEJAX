"""Compare GMG iteration limits on identical target-case Maxwell sources."""
import argparse
from dataclasses import replace
import json
import time

import jax
import numpy as np
from genejax.workflows import RunRequest, build_static_model_from_request
from genejax.workflows.request import field_policy_for_request
from genejax.workflows.execution import runtime_context_for_request
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.timestep.preparation import prepare_solver_resources
from genejax.backend.jax.phi_field_owner import PhiFieldOwner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('params')
    args = parser.parse_args()
    if jax.device_count() != 4 or jax.process_count() != 1:
        parser.error('requires one four-GPU node')
    request = RunRequest.from_paths(args.params,field_solver='gmg',sharding='phi_species',
        distributed_backend='jax',jax_mode='single_host',phi_partitions=2,species_partitions=2,
        time_stepping_scheme='fe-lsrk54',memory_mode='minimum',cache_endpoint_rhs=False)
    model = build_static_model_from_request(request)
    layout = runtime_context_for_request(request,model).device_sharding
    state = layout.place_state(allocate_initial_state_from_request(request,model))
    tiles = OwnedTileKernels(model,layout=layout,minimum_memory=True)
    sources = tiles.maxwell(state.distribution)
    jax.block_until_ready(sources)
    shape = state.distribution.shape
    state.distribution.delete()  # Subsequent experiments are field-only.
    print(json.dumps({'phase':'sources_ready','distribution_shape':shape,
                      'distribution_released':True,'gmg_levels':int(model.mesh['n_levels'])
                      if 'n_levels' in model.mesh else int(request.run.mesh.n_levels)}),flush=True)
    for precision,cap in (('fp32',15),('fp32',30),('fp32',60),('fp32',120),('fp64',120)):
        trial = replace(request,iterative_maxiter=cap,gmg_preconditioner_precision=precision)
        candidate = replace(model,policies={**model.policies,'field':field_policy_for_request(trial)})
        owner = PhiFieldOwner(candidate,prepare_solver_resources(candidate),layout)
        for repeat in range(2):
            begin = time.perf_counter()
            result = owner.maxwell(*sources,state.fields.phi,state.fields.apar)
            jax.block_until_ready(result)
            print(json.dumps({'phase':'solve','preconditioner':precision,'maxiter':cap,
                'repeat':repeat,'seconds':time.perf_counter()-begin,
                'diagnostic_columns':['max_abs_residual','max_relative_residual','iterations'],
                'diagnostics':np.asarray(result[-1]).tolist(),
                'all_finite':all(bool(np.isfinite(np.asarray(x)).all()) for x in result[:3])}),flush=True)
            del result
        del owner,candidate
    print(json.dumps({'phase':'complete'}),flush=True)


if __name__ == '__main__':
    main()
