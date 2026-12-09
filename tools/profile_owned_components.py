"""Diagnostic split-kernel timings; never modifies the evolving production state."""
import json
import time

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from genejax.backend.jax.phi_species import phi_halos, vp_halos, stencil_tile
from genejax.field_solver.ohm.builders import ohm_inputs_from_distribution_kernel
from genejax.kinetic.collision_operator import _jax_collision_raw_moments, _jax_normalize_collision_moments
from genejax.kinetic.terms.induction.epar import accumulate_dynamic_induction


def profile_owned_components(tiles, state, *, repeats=10):
    if tiles.layout is None or tiles.block.vp_parts <= 1 or tiles.overlap_planes:
        raise ValueError('probe requires VP-sharded owned tiles without overlap')
    d, fs = tiles.layout.distribution_spec, tiles.layout.field_spec
    lift = tiles._lift
    f = state.distribution
    phi, apar, bpar, epar = (getattr(state.fields, k) for k in ('phi', 'apar', 'bpar', 'epar'))
    log = tiles.log_for(f)
    field = jnp.stack((phi, apar, bpar), axis=-1)
    samples = {}

    def measure(name, fn, *args):
        # Compilation and two warm calls excluded. Do not donate probe inputs.
        out = jax.block_until_ready(fn(*args))
        out = jax.block_until_ready(fn(*args))
        values = []
        for sample in range(repeats):
            if jax.process_count() > 1:
                from jax.experimental.multihost_utils import sync_global_devices
                sync_global_devices(f'component-{name}-{sample}')
            begin = time.perf_counter()
            out = jax.block_until_ready(fn(*args))
            values.append(time.perf_counter() - begin)
        samples[name] = values
        print(json.dumps({'phase': 'component_profile', 'rank': jax.process_index(),
                          'component': name, 'seconds': values}), flush=True)
        return out

    def check(name, actual, expected):
        # Reductions stay on device; no distribution-sized host copies.
        result = jax.jit(lambda a, b: (jnp.all(jnp.isfinite(a)),
            jnp.all(jnp.abs(a-b) <= 3e-10 + 3e-9*jnp.abs(b)),
            jnp.max(jnp.abs(a-b))))(actual, expected)
        finite, close, error = map(float, result)
        print(json.dumps({'phase': 'component_validation', 'name': name,
                          'finite': bool(finite), 'allclose': bool(close),
                          'max_abs_error': error}), flush=True)
        if not finite or not close:
            raise RuntimeError('component mismatch: ' + name)

    fh = measure('phi_distribution_halos', lift(lambda x: phi_halos(x, tiles.block.phi_parts), (d,), (d,d)), f)
    eh = measure('phi_field_halos', lift(lambda x: phi_halos(x, tiles.block.phi_parts), (fs,), (fs,fs)), field)
    vh = measure('vp_distribution_halos', lift(lambda x: vp_halos(x, tiles.block.vp_parts), (d,), (d,d)), f)
    moments = measure('collision_moments_and_collectives', lift(
        lambda x: tiles._collision_moment_stack(x, tiles._coefficients(x)[2]), (d,), fs), f)

    # Explicit singleton ownership axes preserve unreduced velocity partials
    # across JIT boundaries; never label different rank-local partials replicated.
    raw_spec = P('phi','mu','vp',None,None,'species')
    def raw_collision(x):
        arrays = tiles._coefficients(x)[2]
        raw = jax.lax.map(lambda plane: _jax_collision_raw_moments(
            plane,arrays,tiles.collision['collision_params']),x)
        return raw[:,None,None,...]
    raw = measure('collision_local_moments',lift(raw_collision,(d,),raw_spec),f)
    def reduce_collision(partials):
        raw = jax.lax.psum(partials[:,0,0],tiles.velocity_axes)
        result = _jax_normalize_collision_moments(raw,tiles.collision['collision_params'])
        return jax.lax.all_gather(result,'species',axis=result.ndim-1,tiled=True)
    reduced = measure('collision_reduce_normalize_gather',lift(reduce_collision,(raw_spec,),fs),raw)
    check('collision_moment_split',reduced,moments)
    del raw,reduced

    def static(x, fields, lower, upper, elower, eupper, vlower, vupper, *, part):
        coeff = tiles._coefficients(x)
        return jax.lax.map(lambda i: tiles._static_part(
            stencil_tile(x, (lower,upper), i, stack=False),
            stencil_tile(fields, (elower,eupper), i), coeff, part,
            (vlower[i],vupper[i])), jnp.arange(x.shape[0]))
    static_args = (f, field, *fh, *eh, *vh)
    static_specs = (d,fs,d,d,fs,fs,d,d)
    full = measure('static_stencils_maps_full', lift(lambda *a: static(*a,part='full'), static_specs,d), *static_args)
    local = measure('static_local_stencils', lift(lambda *a: static(*a,part='local'), static_specs,d), *static_args)
    toroidal = measure('static_toroidal_maps_stencils', lift(lambda *a: static(*a,part='toroidal'), static_specs,d), *static_args)
    check('local_plus_toroidal', local+toroidal, full)
    del local,toroidal

    def collisions(x, m, logs):
        coeff = (*tiles._coefficients(x),m,None,None)
        return jax.lax.map(lambda i: tiles._collision_part(x[i],i,coeff,logs), jnp.arange(x.shape[0]))
    coll = measure('bgk_collision_algebra',lift(collisions,(d,fs,fs),d),f,moments,log)
    pre = jax.block_until_ready(full+coll)
    del full,coll

    def ohm_moments(x, pre):
        coeff = tiles._coefficients(x)[5]
        values = jax.lax.map(lambda i: tuple(v[0] for v in
            ohm_inputs_from_distribution_kernel(x[i][None],pre[i][None],coeff)),jnp.arange(x.shape[0]))
        lam,rhs = tiles._sum_species(values)
        arrays = tiles.model.ohm_arrays
        boundary = (arrays['is_compute'] != 1) & (arrays['not_in_target'] == 0)
        return jnp.where(boundary[None],1.,lam),rhs
    sources = measure('ohm_moments_and_collectives', lift(ohm_moments,(d,d),(fs,fs)),f,pre)

    partial_spec = P('phi','mu','vp','species',None)
    def ohm_local(x,p):
        arrays = tiles._coefficients(x)[5]
        values = jax.lax.map(lambda i: tuple(v[0] for v in
            ohm_inputs_from_distribution_kernel(x[i][None],p[i][None],arrays)),jnp.arange(x.shape[0]))
        return tuple(v[:,None,None,None,:] for v in values)
    partials = measure('ohm_local_moments',lift(ohm_local,(d,d),(partial_spec,partial_spec)),f,pre)
    def ohm_reduce(lam,rhs):
        lam,rhs = tiles._sum_species((lam[:,0,0,0],rhs[:,0,0,0]))
        arrays = tiles.model.ohm_arrays
        boundary = (arrays['is_compute'] != 1) & (arrays['not_in_target'] == 0)
        return jnp.where(boundary[None],1.,lam),rhs
    reduced = measure('ohm_source_allreduce',lift(ohm_reduce,(partial_spec,partial_spec),(fs,fs)),*partials)
    for name,a,b in zip(('ohm_lambda_reduction','ohm_rhs_reduction'),reduced,sources):
        check(name,a,b)
    del partials,reduced

    def induction(x, p, e, lower, upper):
        coeff = tiles._coefficients(x)[3]
        return jax.lax.map(lambda i: accumulate_dynamic_induction(
            p[i][None],x[i][None],e[i][None],coeff,
            vp_halos=(lower[i][None],upper[i][None]))[0],jnp.arange(x.shape[0]))
    rhs = measure('induction_addition',lift(induction,(d,d,fs,d,d),d),f,pre,epar,*vh)
    reference_rhs = measure('fused_rhs_control',tiles.rhs,f,phi,apar,bpar,epar,log)
    check('split_rhs_vs_fused',rhs,reference_rhs)
    del rhs,reference_rhs
    reference = measure('fused_ohm_cached_halos_control',tiles.ohm_cached_halos,f,phi,apar,bpar,log)
    for name,a,b in zip(('ohm_lambda','ohm_rhs','pre_rhs','vp_lower','vp_upper'),(*sources,pre,*vh),reference):
        check(name,a,b)
    print(json.dumps({'phase':'component_profile_complete','rank':jax.process_index(),
                      'repeats':repeats,'components':list(samples),
                      'caveat':'Frozen evolved state; split kernels change fusion, materialization and overlap. Times are not additive production-step costs.'}),flush=True)
