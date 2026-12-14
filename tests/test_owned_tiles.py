"""Numerical and communication gates for the owned-tile memory path."""
from dataclasses import replace
from types import SimpleNamespace
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.jax.phi_species import PhiSpeciesSharding
from genejax.field_solver.inputs.builders import maxwell_field_inputs_kernel
from genejax.field_solver.ohm.builders import ohm_inputs_from_distribution_kernel
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.state import DynamicState, FieldState
from genejax.timestep.bounded_runner import BoundedRkRunner
from genejax.timestep.ferk4_runner import Ferk4Runner
from genejax.timestep.preparation import prepare_solver_resources
from genejax.timestep.sectioned_runner import SectionedRk4Runner
from genejax.workflows import RunRequest, build_static_model_from_request
from phi_distributed_case import write_phi_case


def model_state(tmp_path, n_phi=4, n_mu=3):
    model = build_static_model_from_request(RunRequest.from_paths(
        write_phi_case(tmp_path, n_phi=n_phi, n_mu=n_mu), field_solver="hypre"))
    rng = np.random.default_rng(64)
    f = jnp.asarray(rng.uniform(.1, 1., (n_phi, 2, 9, model.velocity_grid.vp.size, model.velocity_grid.mu.size)))
    fields = FieldState(**{k: jnp.asarray(rng.normal(size=(n_phi, 9)) * .001)
                           for k in ("phi", "apar", "bpar", "epar")})
    return model, DynamicState(distribution=f, fields=fields, time=0., step=0)


@pytest.mark.parametrize("phi_parts,species_parts,n_phi,partial", [
    (1, 1, 4, False), (1, 2, 4, False), (2, 2, 4, False), (4, 1, 4, False),
    (4, 2, 16, True)])
@pytest.mark.parametrize("tuple_stencil", [False, True])
def test_owned_rhs_moments_updates_and_communication(tmp_path, phi_parts, species_parts, n_phi, partial, tuple_stencil, monkeypatch):
    monkeypatch.setenv("GENEJAX_TUPLE_STENCIL", str(int(tuple_stencil)))
    monkeypatch.setenv("GENEJAX_OVERLAP_ALLOW_PARTIAL", str(int(partial)))
    monkeypatch.setenv("GENEJAX_OVERLAP_PLANES", "2")
    if jax.local_device_count() < phi_parts * species_parts:
        pytest.skip("requires four CPU/GPU devices")
    model, state = model_state(tmp_path, n_phi=n_phi)
    model = replace(model, ohm_arrays={**model.ohm_arrays,
        "not_in_target": jnp.zeros_like(model.ohm_arrays["not_in_target"])})
    layout = PhiSpeciesSharding.build(phi_parts=phi_parts, species_parts=species_parts,
                                      species_count=2, n_phi=n_phi)
    owned = layout.place_state(state)
    kernels = OwnedTileKernels(model, layout=layout)
    reference = SectionedRk4Runner(model, resources=prepare_solver_resources(model))
    fields = state.fields
    pre = reference.pre_dynamic_kernel(state.distribution, fields.phi, fields.apar, fields.bpar, 0.)
    expected_ohm = ohm_inputs_from_distribution_kernel(state.distribution, pre, model.ohm_arrays)
    expected_pre = np.asarray(pre).copy()  # reference induction donates pre
    expected_rhs = reference.total_rhs_kernel(pre, state.distribution, fields.epar)
    f, fields = owned.distribution, owned.fields
    log = kernels.log_for(f)
    args = (fields.phi, fields.apar, fields.bpar, fields.epar, log)
    actual = kernels.rhs(f, *args)
    lam, source, retained = kernels.ohm_cached(f, fields.phi, fields.apar, fields.bpar, log)
    for a, b in zip((lam, source), expected_ohm):
        np.testing.assert_allclose(a, b, rtol=2.e-12, atol=2.e-12)
    np.testing.assert_allclose(retained, expected_pre, rtol=2.e-11, atol=2.e-11)
    assert retained.sharding.is_equivalent_to(layout.distribution, 5)
    compiled = kernels.finish_rhs.lower(retained, f, fields.epar).compile()
    stats = compiled.memory_analysis()
    assert stats.alias_size_in_bytes == stats.output_size_in_bytes
    cached_rhs = kernels.finish_rhs(retained, f, fields.epar)
    np.testing.assert_allclose(cached_rhs, expected_rhs, rtol=2.e-11, atol=2.e-11)
    np.testing.assert_allclose(actual, expected_rhs, rtol=2.e-11, atol=2.e-11)
    assert actual.sharding.is_equivalent_to(layout.distribution, 5)
    for a, b in zip(kernels.maxwell(f), maxwell_field_inputs_kernel(state.distribution, model.field_inputs_static)):
        np.testing.assert_allclose(a, b, rtol=2.e-12, atol=2.e-12)
    for a, b in zip(kernels.ohm(f, fields.phi, fields.apar, fields.bpar, log), expected_ohm):
        np.testing.assert_allclose(a, b, rtol=2.e-12, atol=2.e-12)
    first_acc, first_stage = kernels.first(f, *args, .01, .02)
    np.testing.assert_allclose(first_acc, state.distribution + .01 * expected_rhs, rtol=2.e-11, atol=2.e-11)
    np.testing.assert_allclose(first_stage, state.distribution + .02 * expected_rhs, rtol=2.e-11, atol=2.e-11)
    assert first_acc.sharding.is_equivalent_to(layout.distribution, 5)
    assert first_stage.sharding.is_equivalent_to(layout.distribution, 5)
    acc, nxt = kernels.advance(f, .3 * f, jnp.copy(f), *args, .01, .02)
    np.testing.assert_allclose(acc, .3 * state.distribution + .01 * expected_rhs, rtol=2.e-11, atol=2.e-11)
    np.testing.assert_allclose(nxt, state.distribution + .02 * expected_rhs, rtol=2.e-11, atol=2.e-11)
    final = kernels.final(f, .3 * f, *args, .01)
    np.testing.assert_allclose(final, .3 * state.distribution + .01 * expected_rhs,
                               rtol=2.e-11, atol=2.e-11)
    # All-gathers and reductions may contain only moments; full f can cross
    # phi boundaries solely through bounded collective-permute halo buffers.
    executable = kernels.rhs.lower(f, *args).compile()
    for line in executable.as_text().splitlines():
        if re.search(r"\b(?:all-reduce|all-gather)(?:-start)?\(", line):
            # Species moment exchange must be outside the kinetic plane loop.
            assert "while/body/all_gather" not in line, line
            for shape in re.findall(r"f64\[([\d,]+)\]", line):
                assert np.prod([int(n) for n in shape.split(",")]) <= 4 * 9 * 2 * 6, line


@pytest.mark.parametrize("cache", [False, True])
def test_bounded_ferk4_matches_existing_and_restart(tmp_path, cache):
    model, state = model_state(tmp_path)
    resources = prepare_solver_resources(model)
    old = Ferk4Runner(model, resources=resources)
    new = BoundedRkRunner(model, resources=resources, cache_endpoint_rhs=cache)
    plan = SimpleNamespace(dt=1.e-6, execution=SimpleNamespace(axis="single"), time_stepping_scheme="ferk4")
    baseline = state
    for i in range(5):
        baseline = old.step(plan, baseline).state
        state = new.step(plan, state).state
        np.testing.assert_allclose(state.distribution, baseline.distribution, rtol=2.e-10, atol=2.e-11)
        for name in ("phi", "apar", "bpar", "epar"):
            np.testing.assert_allclose(getattr(state.fields, name), getattr(baseline.fields, name),
                                       rtol=2.e-9, atol=2.e-10)
        assert (new.endpoint_rhs is not None) == (cache and i >= 2)
        assert len(new.history) == min(i + 2, 4)
    plan.dt *= .5
    fresh = BoundedRkRunner(model, resources=resources, cache_endpoint_rhs=cache)
    expected = fresh.step(plan, state).state
    actual = new.step(plan, state).state
    np.testing.assert_allclose(actual.distribution, expected.distribution, rtol=2.e-12, atol=2.e-12)
    assert len(new.history) == 2


@pytest.mark.parametrize("cache", [False, True])
def test_combined_workflow_ferk4_preserves_owned_state(tmp_path, cache):
    if jax.local_device_count() < 4:
        pytest.skip("requires four devices")
    from genejax.workflows.execution import (
        build_step_context, runtime_context_for_request,
        solve_initial_fields_for_runtime_state,
    )
    model, initial = model_state(tmp_path)
    request = RunRequest.from_paths(tmp_path / "params_in.txt", field_solver="hypre",
        sharding="phi_species", distributed_backend="jax",
        phi_partitions=2, species_partitions=2,
        time_stepping_scheme="ferk4", memory_mode="bounded", cache_endpoint_rhs=cache)
    context = runtime_context_for_request(request, model)
    initial = solve_initial_fields_for_runtime_state(request, model, initial, runtime_context=context)
    prepared = build_step_context(request, static_model=model, initial_state=initial, runtime_context=context)
    assert prepared.plan.memory_mode == "bounded"
    assert isinstance(prepared.plan.stepper, BoundedRkRunner)
    state = initial
    # Independently prepared single-device reference includes the same fixed
    # initial Coulomb logarithm, field history, and startup.
    reference_request = replace(request, sharding="single", distributed_backend="local",
                                phi_partitions=1, species_partitions=1)
    local_state = replace(initial, distribution=jax.device_put(np.asarray(initial.distribution), jax.devices()[0]),
        fields=replace(initial.fields, **{k: jax.device_put(np.asarray(getattr(initial.fields, k)), jax.devices()[0])
                                         for k in ("phi", "apar", "bpar", "epar")}))
    local = build_step_context(reference_request, static_model=model, initial_state=local_state)
    for _ in range(4):
        state = prepared.step_function(prepared.plan, state).state
        local_state = local.step_function(local.plan, local_state).state
        np.testing.assert_allclose(state.distribution, local_state.distribution, rtol=3.e-10, atol=3.e-11)
        assert state.distribution.sharding.is_equivalent_to(context.device_sharding.distribution, 5)
        assert (prepared.plan.stepper.endpoint_rhs is not None) == (cache and state.step >= 3)
        assert prepared.plan.stepper.owner.device_set == {jax.devices()[0]}


def test_native_initialization_matches_global_noise(tmp_path):
    if jax.local_device_count() < 4:
        pytest.skip("requires four devices")
    from genejax.workflows.initial_state import allocate_initial_state_from_request
    request = RunRequest.from_paths(write_phi_case(tmp_path, n_phi=4))
    model = build_static_model_from_request(request)
    reference = allocate_initial_state_from_request(request, model)
    owned_request = replace(request, sharding="phi_species", distributed_backend="jax",
                            phi_partitions=2, species_partitions=2)
    actual = allocate_initial_state_from_request(owned_request, model)
    np.testing.assert_array_equal(actual.distribution, reference.distribution)
    assert len(actual.distribution.addressable_shards) == 4
    assert all(shard.data.shape[:2] == (2, 1) for shard in actual.distribution.addressable_shards)


@pytest.mark.parametrize("overlap", [1, 2])
def test_overlap_prefix_and_unsplit_tail_match_reference(tmp_path, monkeypatch, overlap):
    if jax.local_device_count() < 4:
        pytest.skip("requires four devices")
    monkeypatch.setenv("GENEJAX_OVERLAP_PLANES", str(overlap))
    monkeypatch.setenv("GENEJAX_OVERLAP_ALLOW_PARTIAL", "1")
    model, state = model_state(tmp_path, n_phi=8)
    layout = PhiSpeciesSharding.build(phi_parts=2, species_parts=2, species_count=2, n_phi=8)
    owned = layout.place_state(state)
    kernels = OwnedTileKernels(model, layout=layout)
    assert kernels.overlap_planes == overlap
    ref = SectionedRk4Runner(model, resources=prepare_solver_resources(model))
    fields = state.fields
    pre = ref.pre_dynamic_kernel(state.distribution, fields.phi, fields.apar, fields.bpar, 0.)
    rhs = ref.total_rhs_kernel(pre, state.distribution, fields.epar)
    f, fields = owned.distribution, owned.fields
    args = (fields.phi, fields.apar, fields.bpar, fields.epar, kernels.log_for(f))
    np.testing.assert_allclose(kernels.rhs(f, *args), rhs, rtol=2.e-11, atol=2.e-11)
    acc, stage = kernels.advance(f, .3 * f, jnp.copy(f), *args, .01, .02)
    np.testing.assert_allclose(acc, .3 * state.distribution + .01 * rhs, rtol=2.e-11, atol=2.e-11)
    np.testing.assert_allclose(stage, state.distribution + .02 * rhs, rtol=2.e-11, atol=2.e-11)


def test_overlap_default_rejects_partial_owned_block(tmp_path, monkeypatch):
    if jax.local_device_count() < 4:
        pytest.skip("requires four devices")
    monkeypatch.setenv("GENEJAX_OVERLAP_PLANES", "2")
    monkeypatch.delenv("GENEJAX_OVERLAP_ALLOW_PARTIAL", raising=False)
    model, state = model_state(tmp_path, n_phi=8)
    layout = PhiSpeciesSharding.build(phi_parts=2, species_parts=2, species_count=2, n_phi=8)
    kernels = OwnedTileKernels(model, layout=layout)
    assert kernels._overlap_count(jnp.zeros((4, 1, 9, 2, 2))) == 0
    assert kernels._overlap_count(jnp.zeros((2, 1, 9, 2, 2))) == 2
