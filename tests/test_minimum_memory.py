"""Minimum-memory mode preserves numerics, ownership and stage donation."""
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.backend.jax.rz_tiles import RZTileKernels
from phi_distributed_case import write_phi_case
from test_owned_tiles import model_state


@pytest.mark.parametrize("phi,rz,vp,mu,sp", [
    (1, 1, 1, 1, 1), (2, 1, 1, 2, 2), (2, 1, 2, 1, 2), (1, 2, 1, 2, 2)])
def test_minimum_kernels(tmp_path, monkeypatch, phi, rz, vp, mu, sp):
    if jax.device_count() < phi * rz * vp * mu * sp:
        pytest.skip("needs up to eight devices")
    # Deliberately hostile tuning settings must not re-enable extra buffers.
    monkeypatch.setenv("GENEJAX_OVERLAP_PLANES", "2")
    monkeypatch.setenv("GENEJAX_OVERLAP_ALLOW_PARTIAL", "1")
    monkeypatch.setenv("GENEJAX_REUSE_VP_HALOS", "1")
    model, state = model_state(tmp_path, n_phi=8, n_mu=4 if mu > 1 else 5)
    params = tmp_path / "params_in.txt"
    base = RunRequest.from_paths(params, memory_mode="bounded")
    req = replace(base, sharding="phi_species", distributed_backend="jax",
                  phi_partitions=phi, rz_partitions=rz, vp_partitions=vp,
                  mu_partitions=mu, species_partitions=sp)
    layout = runtime_context_for_request(req, model).device_sharding
    if rz > 1:
        state = replace(state,
            distribution=layout.rz_plan.pack(np.asarray(state.distribution), 2),
            fields=replace(state.fields, **{k: layout.rz_plan.pack(np.asarray(getattr(state.fields, k)), 1)
                                           for k in ("phi", "apar", "bpar", "epar")}))
    state = layout.place_state(state)
    cls = RZTileKernels if rz > 1 else OwnedTileKernels
    normal = cls(model, layout=layout)
    small = cls(model, layout=layout, minimum_memory=True)
    assert small.overlap_planes == 0 and small.tuple_stencil and not small.reuse_vp_halos
    f, fields = state.distribution, state.fields
    args = (fields.phi, fields.apar, fields.bpar, fields.epar, small.log_for(f))
    expected = normal.rhs(f, *args)
    for a, b in zip(small.maxwell(f), normal.maxwell(f)):
        np.testing.assert_allclose(a, b, rtol=3.e-11, atol=3.e-11)
    np.testing.assert_allclose(small.bpar(f), normal.bpar(f), rtol=3.e-11, atol=3.e-11)
    np.testing.assert_allclose(small.rhs(f, *args), expected, rtol=3.e-11, atol=3.e-11)
    for a, b in zip(small.ohm(f, *args[:3], args[-1]), normal.ohm(f, *args[:3], args[-1])):
        np.testing.assert_allclose(a, b, rtol=3.e-11, atol=3.e-11)
    a, b = small.first(f, *args, .01, .02)
    np.testing.assert_allclose(a, f + .01 * expected, rtol=3.e-11, atol=3.e-11)
    np.testing.assert_allclose(b, f + .02 * expected, rtol=3.e-11, atol=3.e-11)
    compiled = small.advance.lower(f, f, f, *args, .01, .02).compile()
    assert compiled.memory_analysis().alias_size_in_bytes == 2 * f.nbytes // (phi * rz * vp * mu * sp)
    a, b = small.advance(f, .3 * f, jnp.copy(f), *args, .01, .02)
    np.testing.assert_allclose(a, .3 * f + .01 * expected, rtol=3.e-11, atol=3.e-11)
    np.testing.assert_allclose(b, f + .02 * expected, rtol=3.e-11, atol=3.e-11)
    np.testing.assert_allclose(small.final(f, .3 * f, *args, .01),
                               .3 * f + .01 * expected, rtol=3.e-11, atol=3.e-11)


@pytest.mark.parametrize("distributed", [False, True])
def test_minimum_workflow_ferk4(tmp_path, monkeypatch, distributed):
    if distributed and jax.device_count() < 4:
        pytest.skip("needs four devices")
    monkeypatch.setenv("GENEJAX_FIELD_OWNERS", "phi")
    params = write_phi_case(tmp_path, n_phi=4, n_vp=8, n_mu=4)
    base = RunRequest.from_paths(params, memory_mode="bounded", cache_endpoint_rhs=True,
                                time_stepping_scheme="ferk4")
    if distributed:
        base = replace(base, sharding="phi_species", distributed_backend="jax",
                       phi_partitions=2, species_partitions=2)
    minimum = replace(base, memory_mode="minimum", cache_endpoint_rhs=False)
    model = build_static_model_from_request(base)
    def prepare(request):
        ctx = runtime_context_for_request(request, model)
        state = allocate_initial_state_from_request(request, model)
        state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=ctx)
        return build_step_context(request, static_model=model, initial_state=state, runtime_context=ctx)
    normal, small = prepare(base), prepare(minimum)
    assert small.plan.memory_mode == "minimum"
    assert small.plan.stepper.tiles.minimum_memory
    a, b = normal.state, small.state
    for _ in range(5):
        a = normal.step_function(normal.plan, a).state
        b = small.step_function(small.plan, b).state
        assert small.plan.stepper.endpoint_rhs is None
        assert len(small.plan.stepper.history) <= 4
        np.testing.assert_allclose(b.distribution, a.distribution, rtol=3.e-9, atol=3.e-10)
        for key in ("phi", "apar", "bpar", "epar"):
            np.testing.assert_allclose(getattr(b.fields, key), getattr(a.fields, key), rtol=3.e-9, atol=3.e-10)


def test_minimum_rejects_cache(tmp_path):
    params = write_phi_case(tmp_path)
    with pytest.raises(ValueError, match="disable cache_endpoint_rhs"):
        RunRequest.from_paths(params, memory_mode="minimum", cache_endpoint_rhs=True)
