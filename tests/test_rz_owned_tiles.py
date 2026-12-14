"""Real kinetic/field/FERK4 gates for packed spatial ownership."""
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.backend.jax.rz_tiles import RZTileKernels
from phi_distributed_case import write_phi_case


def case(tmp_path, *, rz=2, mu=2, sp=2, phi=1):
    params = write_phi_case(tmp_path, n_phi=4 * phi, n_vp=8, n_mu=4)
    base = RunRequest.from_paths(params, field_solver="hypre", memory_mode="bounded", cache_endpoint_rhs=True,
                                time_stepping_scheme="ferk4")
    req = replace(base, sharding="phi_species", distributed_backend="jax", phi_partitions=phi,
                  rz_partitions=rz, mu_partitions=mu, species_partitions=sp)
    model = build_static_model_from_request(base)
    layout = runtime_context_for_request(req, model).device_sharding
    return base, req, model, layout


@pytest.mark.parametrize("rz,mu,sp", [(2, 1, 1), (2, 2, 2), (4, 2, 2)])
def test_rz_random_rhs_moments_and_stage_donation(tmp_path, rz, mu, sp):
    if jax.device_count() < rz * mu * sp:
        pytest.skip("requires up to sixteen devices")
    base, req, model, layout = case(tmp_path, rz=rz, mu=mu, sp=sp)
    state = allocate_initial_state_from_request(base, model)
    rng = np.random.default_rng(525)
    state = replace(state, distribution=jnp.asarray(rng.uniform(.1, 1., state.distribution.shape)),
                    fields=replace(state.fields, **{key: jnp.asarray(rng.normal(size=(4, 9)) * .001)
                                                   for key in ("phi", "apar", "bpar", "epar")}))
    packed = replace(state, distribution=layout.rz_plan.pack(np.asarray(state.distribution), 2),
                     fields=replace(state.fields, **{key: layout.rz_plan.pack(np.asarray(getattr(state.fields, key)), 1)
                                                    for key in ("phi", "apar", "bpar", "epar")}))
    owned = layout.place_state(packed)
    ref, local = OwnedTileKernels(model), RZTileKernels(model, layout=layout)
    args = lambda kernels, s: (*(getattr(s.fields, key) for key in ("phi", "apar", "bpar", "epar")), kernels.log_for(s.distribution))
    expected = np.asarray(ref.rhs(state.distribution, *args(ref, state)))
    wanted = layout.rz_plan.pack(expected, 2)
    actual = local.rhs(owned.distribution, *args(local, owned))
    np.testing.assert_allclose(actual, wanted, atol=3.e-11, rtol=3.e-11)
    for x, y in zip(local.maxwell(owned.distribution), ref.maxwell(state.distribution)):
        np.testing.assert_allclose(x, layout.rz_plan.pack(np.asarray(y), 1), atol=3.e-11, rtol=3.e-11)
    for x, y in zip(local.first(owned.distribution, *args(local, owned), .01, .02),
                    (packed.distribution + .01 * wanted, packed.distribution + .02 * wanted)):
        np.testing.assert_allclose(x, y, atol=3.e-11, rtol=3.e-11)
    f = owned.distribution
    compiled = local.advance.lower(f, f, f, *args(local, owned), .01, .02).compile()
    assert compiled.memory_analysis().alias_size_in_bytes == 2 * f.nbytes // (rz * mu * sp)
    a, b = local.advance(f, .3 * f, jnp.copy(f), *args(local, owned), .01, .02)
    np.testing.assert_allclose(a, .3 * packed.distribution + .01 * wanted, atol=3.e-11, rtol=3.e-11)
    np.testing.assert_allclose(b, packed.distribution + .02 * wanted, atol=3.e-11, rtol=3.e-11)


@pytest.mark.parametrize("phi", [1, 2])
def test_rz_cached_ferk4_and_initialization(tmp_path, monkeypatch, phi):
    if jax.device_count() < 8 * phi:
        pytest.skip("requires eight devices")
    monkeypatch.setenv("GENEJAX_BATCH_FIELD_DISPATCH", "1")
    base, req, model, layout = case(tmp_path, phi=phi)
    def prepare(request):
        ctx = runtime_context_for_request(request, model)
        state = allocate_initial_state_from_request(request, model)
        state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=ctx)
        return build_step_context(request, static_model=model, initial_state=state, runtime_context=ctx)
    reference, distributed = prepare(base), prepare(req)
    a, b = reference.state, distributed.state
    np.testing.assert_array_equal(b.distribution, layout.rz_plan.pack(np.asarray(a.distribution), 2))
    for _ in range(5):
        a = reference.step_function(reference.plan, a).state
        b = distributed.step_function(distributed.plan, b).state
        np.testing.assert_allclose(b.distribution, layout.rz_plan.pack(np.asarray(a.distribution), 2), rtol=3.e-9, atol=3.e-10)
        for key in ("phi", "apar", "bpar", "epar"):
            np.testing.assert_allclose(getattr(b.fields, key), layout.rz_plan.pack(np.asarray(getattr(a.fields, key)), 1),
                                       rtol=3.e-9, atol=3.e-10)
