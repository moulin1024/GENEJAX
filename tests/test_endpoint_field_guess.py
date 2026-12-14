"""Endpoint field guesses change solver initialization, not the stage equations."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.state import FieldState
from genejax.timestep import lsrk54_runner
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request
from phi_distributed_case import write_phi_case


def test_endpoint_guess_reproduces_cubic_and_preserves_bpar():
    names = ('phi', 'apar', 'bpar', 'epar')
    grid = jnp.arange(12, dtype=jnp.float64).reshape(3, 4)
    def fields(t):
        return FieldState(**{name: grid + (i+1)*(2+t-3*t*t+.25*t**3)
                             for i,name in enumerate(names)})
    history = [fields(t) for t in (-3., -2., -1., 0.)]
    actual = lsrk54_runner.predict_endpoint_guess(history, history[-1])
    for name in ('phi', 'apar', 'epar'):
        np.testing.assert_allclose(getattr(actual,name), getattr(fields(1.),name), rtol=1e-14, atol=1e-14)
    assert actual.bpar is history[-1].bpar


@pytest.mark.parametrize('invalidate', ['state', 'dt'])
def test_endpoint_guess_coupled_and_history_invalidation(tmp_path, monkeypatch, invalidate):
    if jax.device_count() < 8:
        pytest.skip('requires eight devices')
    monkeypatch.setenv('GENEJAX_FIELD_OWNERS','phi')
    monkeypatch.setenv('GENEJAX_LSRK_RESIDUAL_STORAGE','hbm')
    monkeypatch.setenv('GENEJAX_LSRK_REUSE_ENDPOINT_RHS','1')
    monkeypatch.setenv('GENEJAX_REUSE_VP_HALOS','1')
    monkeypatch.setenv('GENEJAX_LSRK_REUSE_ENDPOINT_DFDVP','0')
    monkeypatch.setenv('GENEJAX_MINIMUM_RHS_MU_TILE','5')
    params = write_phi_case(tmp_path,n_phi=4,n_vp=8,n_mu=5)
    req = RunRequest.from_paths(params,field_solver='hypre',memory_mode='minimum',
        time_stepping_scheme='fe-lsrk54',sharding='phi_species',distributed_backend='jax',
        phi_partitions=1,vp_partitions=4,species_partitions=2)
    model = build_static_model_from_request(req)
    def prepare(enabled):
        monkeypatch.setenv('GENEJAX_LSRK_EXTRAPOLATE_ENDPOINT_GUESS',str(int(enabled)))
        ctx = runtime_context_for_request(req,model)
        state = allocate_initial_state_from_request(req,model)
        state = solve_initial_fields_for_runtime_state(req,model,state,runtime_context=ctx)
        return build_step_context(req,static_model=model,initial_state=state,runtime_context=ctx)
    reference, predicted = prepare(False), prepare(True)
    a,b = reference.state,predicted.state
    ref_plan, plan = reference.plan,predicted.plan
    runner = plan.stepper
    calls, maxwell_guesses, ohm_guesses = [],[],[]
    helper = lsrk54_runner.predict_endpoint_guess
    def tracked(history, fields):
        result = helper(history,fields)
        calls.append(result)
        return result
    monkeypatch.setattr(lsrk54_runner,'predict_endpoint_guess',tracked)
    original_maxwell, original_ohm = runner._maxwell,runner._ohm
    def maxwell(f,fields):
        maxwell_guesses.append(fields)
        return original_maxwell(f,fields)
    def ohm(f,fields,*args):
        ohm_guesses.append(fields.epar)
        return original_ohm(f,fields,*args)
    runner._maxwell,runner._ohm = maxwell,ohm
    for step in range(6):
        if step == 5:
            if invalidate == 'state':
                a,b = replace(a,distribution=jnp.copy(a.distribution)),replace(b,distribution=jnp.copy(b.distribution))
            else:
                ref_plan,plan = replace(ref_plan,dt=ref_plan.dt/2),replace(plan,dt=plan.dt/2)
        calls.clear(); maxwell_guesses.clear(); ohm_guesses.clear()
        a = reference.step_function(ref_plan,a).state
        result = predicted.step_function(plan,b)
        b = result.state
        assert len(calls) == (1 if step in (3,4) else 0)
        if calls:
            assert maxwell_guesses[-1] is calls[0]
            assert ohm_guesses[-1] is calls[0].epar
        for x,y in [(b.distribution,a.distribution),
                    *((getattr(b.fields,k),getattr(a.fields,k)) for k in ('phi','apar','bpar','epar'))]:
            np.testing.assert_allclose(x,y,rtol=3e-9,atol=3e-10)
        np.testing.assert_allclose(runner.endpoint_rhs,ref_plan.stepper.endpoint_rhs,rtol=3e-9,atol=3e-10)
        diagnostics = result.stage_diagnostics[-1]
        for name in ('quasineutrality','ampere','ohm'):
            assert float(getattr(diagnostics,name).max_relative_residual) <= 1e-10
