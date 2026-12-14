"""Endpoint derivative ownership, VP interfaces, and coupled LSRK reuse."""
from dataclasses import replace
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.math_ops.stencils import centered_vp_derivative_4th
from genejax.timestep.lsrk54_runner import FeLsrk54Runner
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request
from phi_distributed_case import write_phi_case


@pytest.mark.parametrize('rhs_reuse', ['0', '1'])
def test_derivative_reuse_guardrails(monkeypatch, rhs_reuse):
    monkeypatch.setenv('GENEJAX_LSRK_REUSE_ENDPOINT_DFDVP', '1')
    monkeypatch.setenv('GENEJAX_LSRK_REUSE_ENDPOINT_RHS', rhs_reuse)
    with pytest.raises(ValueError, match='endpoint RHS reuse' if rhs_reuse == '0' else 'VP sharding'):
        FeLsrk54Runner(residual_storage='hbm')


@pytest.mark.parametrize('phi,vp,mu,sp', [(1, 2, 1, 1), (2, 2, 2, 2)])
@pytest.mark.parametrize('width', [4, 5])
@pytest.mark.parametrize('retention', ['dfdvp', 'halos'])
def test_retained_derivative_and_finish(tmp_path, monkeypatch, phi, vp, mu, sp, width, retention):
    if jax.device_count() < phi * vp * mu * sp:
        pytest.skip('requires up to sixteen devices')
    monkeypatch.setenv('GENEJAX_MINIMUM_RHS_MU_TILE', str(width))
    params = write_phi_case(tmp_path, n_phi=4, n_vp=8, n_mu=5*mu)
    base = RunRequest.from_paths(params, field_solver='hypre', memory_mode='minimum',
                                time_stepping_scheme='fe-lsrk54')
    req = replace(base, sharding='phi_species', distributed_backend='jax',
                  phi_partitions=phi, vp_partitions=vp, mu_partitions=mu, species_partitions=sp)
    model = build_static_model_from_request(base)
    state = allocate_initial_state_from_request(base, model)
    rng = np.random.default_rng(822)
    state = replace(state, distribution=jnp.asarray(rng.uniform(.1, 1., state.distribution.shape)),
                    fields=replace(state.fields, **{k: jnp.asarray(rng.normal(size=(4, 9))*.001)
                                                  for k in ('phi', 'apar', 'bpar', 'epar')}))
    layout = runtime_context_for_request(req, model).device_sharding
    owned = layout.place_state(state)
    tiles = OwnedTileKernels(model, layout=layout, minimum_memory=True)
    f = owned.distribution
    args = (*(getattr(owned.fields, k) for k in ('phi', 'apar', 'bpar')), tiles.log_for(f))
    ordinary = tiles.ohm_cached(f, *args)
    retained = getattr(tiles, 'ohm_cached_' + retention)(f, *args)
    for actual, expected in zip(retained[:3], ordinary):
        np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-11)
    if retention == 'dfdvp':
        expected_d = centered_vp_derivative_4th(state.distribution, model.ohm_arrays['vp'])
        np.testing.assert_allclose(retained[3], expected_d, rtol=3e-13, atol=3e-13)
        finish_args = (retained[2], retained[3], owned.fields.epar)
    else:
        finish_args = (retained[2], f, owned.fields.epar, *retained[3:])
    finish_fn = getattr(tiles, 'finish_rhs_' + retention)
    finish = finish_fn.lower(*finish_args).compile()
    stats = finish.memory_analysis()
    assert stats.alias_size_in_bytes == f.addressable_shards[0].data.nbytes
    assert not re.search(r'(?:collective-permute|all-gather|all-reduce)(?:-start)?\(', finish.as_text())
    expected = tiles.finish_rhs(ordinary[2], f, owned.fields.epar)
    pre = retained[2]
    actual = finish_fn(*finish_args)
    actual.block_until_ready()
    assert pre.is_deleted()
    np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-11)


@pytest.mark.parametrize('retention', ['dfdvp', 'halos'])
@pytest.mark.parametrize('vp', [2, 4])
def test_coupled_endpoint_derivative_reuse(tmp_path, monkeypatch, retention, vp):
    if jax.device_count() < 2 * vp:
        pytest.skip('requires up to eight devices')
    monkeypatch.setenv('GENEJAX_FIELD_OWNERS', 'phi')
    monkeypatch.setenv('GENEJAX_LSRK_RESIDUAL_STORAGE', 'hbm')
    monkeypatch.setenv('GENEJAX_MINIMUM_RHS_MU_TILE', '5')
    params = write_phi_case(tmp_path, n_phi=4, n_vp=8, n_mu=5)
    req = RunRequest.from_paths(params, field_solver='hypre', memory_mode='minimum',
        time_stepping_scheme='fe-lsrk54', sharding='phi_species', distributed_backend='jax',
        phi_partitions=1, vp_partitions=vp, species_partitions=2)
    model = build_static_model_from_request(req)
    def prepare(reuse):
        monkeypatch.setenv('GENEJAX_LSRK_REUSE_ENDPOINT_RHS', str(int(reuse)))
        monkeypatch.setenv('GENEJAX_LSRK_REUSE_ENDPOINT_DFDVP', str(int(reuse and retention == 'dfdvp')))
        monkeypatch.setenv('GENEJAX_REUSE_VP_HALOS', str(int(reuse and retention == 'halos')))
        ctx = runtime_context_for_request(req, model)
        state = allocate_initial_state_from_request(req, model)
        state = solve_initial_fields_for_runtime_state(req, model, state, runtime_context=ctx)
        return build_step_context(req, static_model=model, initial_state=state, runtime_context=ctx)
    reference, cached = prepare(False), prepare(True)
    a, b = reference.state, cached.state
    calls = []
    finish_name = 'finish_rhs_' + retention
    original = getattr(cached.plan.stepper.tiles, finish_name)
    def finish(*args):
        calls.append(1)
        return original(*args)
    setattr(cached.plan.stepper.tiles, finish_name, finish)
    def forbidden(*args):
        raise AssertionError('endpoint induction recomputed its velocity derivative')
    cached.plan.stepper.tiles.finish_rhs = forbidden
    other_name = 'finish_rhs_halos' if retention == 'dfdvp' else 'finish_rhs_dfdvp'
    setattr(cached.plan.stepper.tiles, other_name, forbidden)
    for step in range(6):
        if step == 5:
            a = replace(a, distribution=jnp.copy(a.distribution))
            b = replace(b, distribution=jnp.copy(b.distribution))
        calls.clear()
        a = reference.step_function(reference.plan, a).state
        b = cached.step_function(cached.plan, b).state
        assert len(calls) == (2 if step in (0, 5) else 1)
        for actual, expected in [(b.distribution, a.distribution),
                *((getattr(b.fields,k), getattr(a.fields,k)) for k in ('phi','apar','bpar','epar'))]:
            np.testing.assert_allclose(actual, expected, rtol=3e-9, atol=3e-10)
        runner = reference.plan.stepper
        fresh = runner.tiles.rhs(a.distribution,
            *(getattr(a.fields,k) for k in ('phi','apar','bpar','epar')),
            runner.tiles.log_for(a.distribution))
        np.testing.assert_allclose(cached.plan.stepper.endpoint_rhs, fresh, rtol=3e-9, atol=3e-10)


@pytest.mark.parametrize('rhs_reuse', ['0', '1'])
def test_endpoint_halo_guardrails(monkeypatch, rhs_reuse):
    monkeypatch.setenv('GENEJAX_REUSE_VP_HALOS', '1')
    monkeypatch.setenv('GENEJAX_LSRK_REUSE_ENDPOINT_DFDVP', '0')
    monkeypatch.setenv('GENEJAX_LSRK_REUSE_ENDPOINT_RHS', rhs_reuse)
    with pytest.raises(ValueError, match='endpoint RHS reuse' if rhs_reuse == '0' else 'VP sharding'):
        FeLsrk54Runner(residual_storage='hbm')
