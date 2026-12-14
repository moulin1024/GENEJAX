"""Split diagnostic operators must reproduce the fused distributed kernels."""
from dataclasses import replace
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phi_distributed_case import write_phi_case
from genejax.workflows import RunRequest, build_static_model_from_request
from genejax.workflows.execution import runtime_context_for_request
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.backend.jax.owned_tiles import OwnedTileKernels


def test_owned_component_probe(tmp_path, monkeypatch):
    if jax.device_count() < 16:
        pytest.skip('requires sixteen devices')
    monkeypatch.setenv('GENEJAX_MINIMUM_RHS_MU_TILE','5')
    params = write_phi_case(tmp_path,n_phi=4,n_vp=8,n_mu=10)
    base = RunRequest.from_paths(params,field_solver='hypre',memory_mode='minimum',time_stepping_scheme='fe-lsrk54')
    req = replace(base,sharding='phi_species',distributed_backend='jax',phi_partitions=2,vp_partitions=2,mu_partitions=2,species_partitions=2)
    model = build_static_model_from_request(req)
    state = allocate_initial_state_from_request(req,model)
    rng = np.random.default_rng(12)
    state = replace(state,distribution=jnp.asarray(rng.uniform(.1,1.,state.distribution.shape)),
        fields=replace(state.fields,**{k:jnp.asarray(rng.normal(size=(4,9))*.001) for k in ('phi','apar','bpar','epar')}))
    layout = runtime_context_for_request(req,model).device_sharding
    state = layout.place_state(state)
    tiles = OwnedTileKernels(model,layout=layout,minimum_memory=True)
    path = Path(__file__).resolve().parents[1]/'tools/profile_owned_components.py'
    spec = importlib.util.spec_from_file_location('profile_owned_components',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.profile_owned_components(tiles,state,repeats=2)
