"""Compile target-sized resident RHS variants without allocating distribution f."""
import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
from genejax.workflows import RunRequest, build_static_model_from_request
from genejax.workflows.execution import runtime_context_for_request
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.backend.jax.host_residual import StreamedResidualKernels
from genejax.timestep.lsrk54_runner import A


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('params')
    parser.add_argument('--kernels',choices=('all','rhs','ohm'),default='all')
    args = parser.parse_args()
    if jax.device_count() != 4 or jax.process_count() != 1:
        parser.error('requires one four-GPU process')
    request = RunRequest.from_paths(args.params,field_solver='hypre',
        sharding='phi_species',distributed_backend='jax',jax_mode='single_host',
        phi_partitions=2,species_partitions=2,time_stepping_scheme='fe-lsrk54',
        memory_mode='minimum',cache_endpoint_rhs=False)
    model = build_static_model_from_request(request)
    layout = runtime_context_for_request(request,model).device_sharding
    shape = (int(model.mesh['n_phi']),len(request.run.species),int(model.mesh['n_mesh']),
             int(model.velocity_grid.vp.size),int(model.velocity_grid.mu.size))
    f = jax.ShapeDtypeStruct(shape,jnp.float64,sharding=layout.distribution)
    field = jax.ShapeDtypeStruct((shape[0],shape[2]),jnp.float64,sharding=layout.fields)
    ring = jax.ShapeDtypeStruct((4,*shape[1:]),jnp.float64)
    residual = jax.ShapeDtypeStruct((2,*shape[1:]),jnp.float64)
    print(json.dumps({'phase':'abstract_shape','shape':shape,'distribution_allocated':False}),flush=True)
    for width in (2,4,8):
        os.environ['GENEJAX_MINIMUM_RHS_MU_TILE'] = str(width)
        # The production runner passes a cached Coulomb-log field; this
        # abstract marker selects the same kernel branch without allocating it.
        tiles = OwnedTileKernels(model,layout=layout,cached_collog=field,minimum_memory=True)
        host = StreamedResidualKernels(tiles)
        ctx = jax.eval_shape(host.prepare,f,field,field,field,field)
        prefix = (f,ctx,field,field,0,ring)
        kernels = (
            ('first',host.rolling_first,(*prefix,.0004)),
            ('advance',host.rolling_advance,(*prefix,residual,A[1],.0004)),
            ('ohm',tiles.ohm,(f,field,field,field,field)))
        for name,kernel,values in kernels:
            if args.kernels == 'rhs' and name == 'ohm' or args.kernels == 'ohm' and name != 'ohm':
                continue
            begin = time.perf_counter()
            compiled = kernel.lower(*values).compile()
            stats = compiled.memory_analysis()
            print(json.dumps({'phase':'workspace','mu_tile':width,'kernel':name,
                'compile_seconds':time.perf_counter()-begin,
                **{key:getattr(stats,key) for key in ('argument_size_in_bytes',
                    'output_size_in_bytes','alias_size_in_bytes','temp_size_in_bytes')}}),flush=True)
            del compiled
        del host,tiles,ctx


if __name__ == '__main__':
    main()
