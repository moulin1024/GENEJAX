"""Four-plane local RHS cache versus the validated minimum-memory LSRK path."""
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from phi_distributed_case import write_phi_case
from genejax.workflows import RunRequest,build_static_model_from_request,build_step_context
from genejax.workflows.execution import runtime_context_for_request,solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request


@pytest.mark.parametrize('prefix',[0,4])
def test_bounded_lsrk_matches_minimum(tmp_path,monkeypatch,prefix):
    if jax.device_count()<16:
        pytest.skip('requires sixteen devices')
    for name,value in {'GENEJAX_FIELD_OWNERS':'phi','GENEJAX_BPAR_ONLY':'1',
        'GENEJAX_LSRK_RESIDUAL_STORAGE':'hbm','GENEJAX_LSRK_REUSE_ENDPOINT_RHS':'1',
        'GENEJAX_REUSE_VP_HALOS':'1','GENEJAX_LSRK_REUSE_ENDPOINT_DFDVP':'0',
        'GENEJAX_LSRK_EXTRAPOLATE_ENDPOINT_GUESS':'1','GENEJAX_MINIMUM_RHS_MU_TILE':'5',
        'GENEJAX_OVERLAP_PLANES':str(prefix),'GENEJAX_OVERLAP_ALLOW_PARTIAL':'0',
        'GENEJAX_LOCAL_PREFIX_UNROLL':'0'}.items():monkeypatch.setenv(name,value)
    params=write_phi_case(tmp_path,n_phi=8,n_vp=8,n_mu=10)
    req=RunRequest.from_paths(params,field_solver='hypre',memory_mode='minimum',
        time_stepping_scheme='fe-lsrk54',sharding='phi_species',distributed_backend='jax',
        phi_partitions=2,vp_partitions=2,mu_partitions=2,species_partitions=2)
    model=build_static_model_from_request(req)
    def prepare(request):
        ctx=runtime_context_for_request(request,model)
        state=allocate_initial_state_from_request(request,model)
        state=solve_initial_fields_for_runtime_state(request,model,state,runtime_context=ctx)
        return build_step_context(request,static_model=model,initial_state=state,runtime_context=ctx)
    ref=prepare(req); candidate=prepare(replace(req,memory_mode='bounded'))
    assert ref.plan.stepper.minimum_memory
    runner=candidate.plan.stepper
    assert not runner.minimum_memory
    assert runner.tiles.overlap_planes==prefix
    assert runner.tiles._overlap_count(candidate.state.distribution.addressable_shards[0].data)==prefix
    a,b=ref.state,candidate.state
    for i in range(6):
        if i==5:
            a=replace(a,distribution=jnp.copy(a.distribution))
            b=replace(b,distribution=jnp.copy(b.distribution))
        a=ref.step_function(ref.plan,a).state
        result=candidate.step_function(candidate.plan,b);b=result.state
        for x,y in [(b.distribution,a.distribution),*((getattr(b.fields,k),getattr(a.fields,k)) for k in ('phi','apar','bpar','epar'))]:
            np.testing.assert_allclose(x,y,rtol=3e-9,atol=3e-10)
        for name in ('quasineutrality','ampere','ohm'):
            assert float(getattr(result.stage_diagnostics[-1],name).max_relative_residual)<=1e-10
        np.testing.assert_allclose(runner.endpoint_rhs,ref.plan.stepper.endpoint_rhs,rtol=3e-9,atol=3e-10)
