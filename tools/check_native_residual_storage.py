"""Full-size fixed-field CK54 replay: native vs JAX-pinned residual storage.

This is a storage-equivalence test, not a physical trajectory benchmark. Both
replays use identical initial f, fixed fields and compiled kinetic kernels.
Snapshots stay in Grace; only one full distribution lives in HBM at a time.
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.timestep.lsrk54_runner import A, B


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('params')
    args = parser.parse_args()
    if jax.process_count() != 1 or jax.device_count() != 4:
        parser.error('requires one four-GPU node')
    req = RunRequest.from_paths(args.params,field_solver='hypre',sharding='phi_species',
        distributed_backend='jax',jax_mode='single_host',phi_partitions=2,species_partitions=2,
        time_stepping_scheme='fe-lsrk54',memory_mode='minimum',cache_endpoint_rhs=False)
    model = build_static_model_from_request(req)
    ctx = runtime_context_for_request(req,model)
    state = allocate_initial_state_from_request(req,model)
    state = solve_initial_fields_for_runtime_state(req,model,state,runtime_context=ctx)
    prepared = build_step_context(req,static_model=model,initial_state=state,runtime_context=ctx)
    tiles = prepared.plan.stepper.tiles
    host = tiles.host_residual
    pool = host.pinned_pool
    if pool is None:
        raise ValueError('enable native pinned reuse for the first replay')
    current = prepared.state.distribution
    sharding = current.sharding
    fields = prepared.state.fields
    inputs = tuple(getattr(fields,k) for k in ('phi','apar','bpar','epar'))+(tiles.log_for(current),)
    initial = jax.device_put(current,sharding.with_memory_kind('pinned_host'))
    initial.block_until_ready()
    print(json.dumps({'phase':'initial_snapshot','shape':current.shape,'bytes':current.nbytes}),flush=True)
    residual = None
    for i,(a,b) in enumerate(zip(A,B)):
        begin = time.perf_counter()
        current,residual = host.stage(current,residual,*inputs,a,b,prepared.plan.dt,i==4)
        print(json.dumps({'phase':'native_stage','stage':i+1,'seconds':time.perf_counter()-begin}),flush=True)
    assert residual is None and not any(s['used'] for s in pool.slots)
    d = tiles.layout.distribution_spec
    snapshot = tiles._lift(lambda f,i: f[i][None],(d,P()),d)
    expected = [pool.store(snapshot(current,i)) for i in range(current.shape[0]//2)]
    # Reuse the native register's now-free physical slots for the final-f snapshot.
    assert len(pool.slots) == len(expected)
    current.delete()
    current = jax.device_put(initial,sharding)
    current.block_until_ready()
    initial.delete()
    del initial
    host.pinned_pool = None
    for i,(a,b) in enumerate(zip(A,B)):
        begin = time.perf_counter()
        current,residual = host.stage(current,residual,*inputs,a,b,prepared.plan.dt,i==4)
        print(json.dumps({'phase':'jax_stage','stage':i+1,'seconds':time.perf_counter()-begin}),flush=True)
    assert residual is None
    def compare(f,reference,i):
        difference = jnp.abs(f[i]-reference[0])
        metrics = jnp.stack((jnp.max(difference),jnp.max(jnp.abs(reference[0])),
            jnp.max(difference/(1e-12+1e-12*jnp.abs(reference[0])))))
        return jax.lax.pmax(metrics,tuple(tiles.layout.mesh.axis_names))
    check = tiles._lift(compare,(d,d,P()),P())
    maxima = np.zeros(3)
    for i,reference in enumerate(expected):
        gpu = reference.to_device(sharding)
        maxima = np.maximum(maxima,np.asarray(check(current,gpu,i)))
        gpu.delete()
        reference.delete()
    pool.close()
    passed = bool(np.all(np.isfinite(maxima)) and maxima[2] <= 1)
    print(json.dumps({'phase':'complete','all_distribution_values_checked':True,
        'max_abs_error':float(maxima[0]),'max_reference':float(maxima[1]),
        'max_normalized_error':float(maxima[2]),'rtol':1e-12,'atol':1e-12,
        'passed':passed}),flush=True)
    if not passed:
        raise RuntimeError('full-size residual storage equivalence failed')


if __name__ == '__main__':
    main()
