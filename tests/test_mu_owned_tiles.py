"""Mu-local distribution ownership, moment reduction and FERK4 gates."""
from dataclasses import replace
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.jax.phi_species import PhiSpeciesSharding
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.kinetic.collision_operator import collision_coulomb_logarithm
from genejax.workflows import RunRequest, build_step_context
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request
from test_owned_tiles import model_state


@pytest.mark.parametrize("phi,sp,mu", [(1, 1, 2), (1, 1, 4), (1, 2, 2), (2, 1, 2), (2, 2, 2)])
def test_mu_rhs_moments_donation_and_collectives(tmp_path, monkeypatch, phi, sp, mu):
    if jax.device_count() < phi * sp * mu:
        pytest.skip("requires up to eight devices")
    monkeypatch.setenv("GENEJAX_OVERLAP_PLANES", "2")
    model, state = model_state(tmp_path, n_mu=8)
    # Exercise Ohm's affine boundary identity across BOTH reduced axes.
    model = replace(model, ohm_arrays={**model.ohm_arrays,
        "not_in_target": jnp.zeros_like(model.ohm_arrays["not_in_target"])})
    layout = PhiSpeciesSharding.build(phi_parts=phi, species_parts=sp, mu_parts=mu,
                                      species_count=2, n_phi=4, n_mu=8)
    owned = layout.place_state(state)
    local = OwnedTileKernels(model, layout=layout)
    reference = OwnedTileKernels(model)
    args = (state.fields.phi, state.fields.apar, state.fields.bpar, state.fields.epar,
            reference.log_for(state.distribution))
    fields = owned.fields
    f = owned.distribution
    owned_args = (fields.phi, fields.apar, fields.bpar, fields.epar, local.log_for(f))
    expected = reference.rhs(state.distribution, *args)
    np.testing.assert_allclose(local.rhs(f, *owned_args), expected, rtol=3.e-11, atol=3.e-11)
    for actual, wanted in zip(local.maxwell(f), reference.maxwell(state.distribution)):
        np.testing.assert_allclose(actual, wanted, rtol=3.e-12, atol=3.e-12)
    actual = local.ohm_cached(f, *owned_args[:3], owned_args[-1])
    wanted = reference.ohm_cached(state.distribution, *args[:3], args[-1])
    for a, b in zip(actual, wanted):
        np.testing.assert_allclose(a, b, rtol=3.e-11, atol=3.e-11)
    np.testing.assert_allclose(local.finish_rhs(actual[2], f, fields.epar), expected,
                               rtol=3.e-11, atol=3.e-11)
    acc, stage = local.first(f, *owned_args, .01, .02)
    np.testing.assert_allclose(acc, state.distribution + .01 * expected, rtol=3.e-11, atol=3.e-11)
    np.testing.assert_allclose(stage, state.distribution + .02 * expected, rtol=3.e-11, atol=3.e-11)
    acc, stage = local.advance(f, .3 * f, jnp.copy(f), *owned_args, .01, .02)
    np.testing.assert_allclose(acc, .3 * state.distribution + .01 * expected, rtol=3.e-11, atol=3.e-11)
    np.testing.assert_allclose(stage, state.distribution + .02 * expected, rtol=3.e-11, atol=3.e-11)
    np.testing.assert_allclose(local.final(f, .3 * f, *owned_args, .01),
                               .3 * state.distribution + .01 * expected, rtol=3.e-11, atol=3.e-11)
    for shard in stage.addressable_shards:
        assert shard.data.shape == (4 // phi, 2 // sp, 9, 8, 8 // mu)
    compiled = local.advance.lower(f, f, f, *owned_args, .01, .02).compile()
    assert compiled.memory_analysis().alias_size_in_bytes == 2 * f.nbytes // (phi * sp * mu)
    for line in compiled.as_text().splitlines():
        if re.search(r"\b(?:all-reduce|all-gather)(?:-start)?\(", line):
            assert "while/body/all_gather" not in line
            for shape in re.findall(r"f64\[([\d,]+)\]", line):
                assert np.prod([int(n) for n in shape.split(",")]) <= 4 * 9 * 2 * 6, line
    collision = model.kinetic_static_arrays["collision"]
    np.testing.assert_allclose(local.coulomb_log(f), collision_coulomb_logarithm(
        state.distribution, collision["collision_arrays"], collision["collision_params"]),
        rtol=3.e-12, atol=3.e-12)


@pytest.mark.parametrize("mu", [2, 4])
def test_mu_initialization_ferk4_cache_and_restart(tmp_path, mu):
    if jax.device_count() < mu:
        pytest.skip("requires four devices")
    model, _ = model_state(tmp_path, n_mu=8)
    base = RunRequest.from_paths(tmp_path / "params_in.txt", field_solver="hypre",
        time_stepping_scheme="ferk4", memory_mode="bounded", cache_endpoint_rhs=True)
    request = replace(base, sharding="phi_species", distributed_backend="jax", mu_partitions=mu)
    def prepare(req):
        ctx = runtime_context_for_request(req, model)
        state = allocate_initial_state_from_request(req, model)
        state = solve_initial_fields_for_runtime_state(req, model, state, runtime_context=ctx)
        return build_step_context(req, static_model=model, initial_state=state, runtime_context=ctx)
    reference, owned = prepare(base), prepare(request)
    state, expected = owned.state, reference.state
    np.testing.assert_array_equal(state.distribution, expected.distribution)
    np.testing.assert_allclose(owned.plan.cached_collision_logarithm,
                               reference.plan.cached_collision_logarithm, rtol=3.e-12, atol=3.e-12)
    for _ in range(5):
        state = owned.step_function(owned.plan, state).state
        expected = reference.step_function(reference.plan, expected).state
        np.testing.assert_allclose(state.distribution, expected.distribution, rtol=3.e-9, atol=3.e-10)
        for key in ("phi", "apar", "bpar", "epar"):
            np.testing.assert_allclose(getattr(state.fields, key), getattr(expected.fields, key),
                                       rtol=3.e-9, atol=3.e-10)
        if owned.plan.stepper.endpoint_rhs is not None:
            np.testing.assert_allclose(owned.plan.stepper.endpoint_rhs, reference.plan.stepper.endpoint_rhs,
                                       rtol=3.e-9, atol=3.e-10)
    restarted = build_step_context(request, static_model=model, initial_state=state)
    assert restarted.plan.stepper.endpoint_rhs is None
    assert len(restarted.plan.stepper.history) == 0


def test_mu_guardrails(tmp_path):
    with pytest.raises(ValueError, match="evenly divide"):
        PhiSpeciesSharding.build(phi_parts=1, species_parts=1, species_count=2,
                                 n_phi=4, mu_parts=3, n_mu=20)
    model_state(tmp_path, n_mu=8)
    base = RunRequest.from_paths(tmp_path / "params_in.txt")
    with pytest.raises(ValueError, match="bounded phi_species"):
        replace(base, mu_partitions=2)
    with pytest.raises(ValueError, match="bounded phi_species"):
        replace(base, mu_partitions=2, sharding="phi_species", distributed_backend="jax", memory_mode="legacy")
