"""Production toroidal ownership must agree with the global operator."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.kinetic.terms.static_vlasov import build_static_vlasov_rhs
from genejax.model import StageContext
from genejax.runtime.materialization import process_local_context
from genejax.state import DynamicState, FieldState
from genejax.timestep import process_local_runner as runner
from genejax.timestep.stage_inputs import build_kinetic_field_stage_inputs
from genejax.workflows import RunRequest
from genejax.workflows.static_model import build_static_model_from_request
from phi_distributed_case import write_phi_case


def test_production_species_batch_stays_local(tmp_path):
    from genejax.backend.jax.phi_species import PhiSpeciesSharding
    from genejax.kinetic.types import KineticTermInputs

    if jax.local_device_count() < 2:
        pytest.skip("requires two JAX devices")
    model = build_static_model_from_request(
        RunRequest.from_paths(write_phi_case(tmp_path), field_solver="direct")
    )
    rng = np.random.default_rng(17)
    shape = (4, 2, 9, model.velocity_grid.vp.size, model.velocity_grid.mu.size)
    f = rng.uniform(.1, 1., size=shape)
    fields = [rng.normal(size=(4, 9)) * .01 for _ in range(3)]

    @jax.jit
    def evaluate(distribution, phi, apar, bpar):
        return build_static_vlasov_rhs(KineticTermInputs(
            distribution, {"phi": phi, "apar": apar, "bpar": bpar},
            model.kinetic_static_arrays["static"],
        )).rhs

    expected = evaluate(jnp.asarray(f), *(jnp.asarray(v) for v in fields))
    layout = PhiSpeciesSharding.build(phi_parts=1, species_parts=2, species_count=2, n_phi=4)
    arguments = (jax.device_put(f, layout.distribution),
                 *(jax.device_put(v, layout.fields) for v in fields))
    compiled = evaluate.lower(*arguments).compile()
    hlo = compiled.as_text()
    assert "all-reduce" not in hlo
    assert "all-gather" not in hlo
    actual = compiled(*arguments)
    np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-12)
    assert actual.sharding.is_equivalent_to(layout.distribution, 5)


def test_production_phi_stencil_and_metadata_match_global(tmp_path, monkeypatch):
    model = build_static_model_from_request(
        RunRequest.from_paths(write_phi_case(tmp_path), field_solver="direct")
    )
    nphi = 9  # Deliberately equals the mesh size: geometry must not be sliced.
    sizes = dict(phi=nphi, species=2, mesh=9, v_parallel=model.velocity_grid.vp.size, mu=3)
    rng = np.random.default_rng(9)
    distribution = jnp.asarray(rng.uniform(0.1, 1.0, size=tuple(sizes.values())))
    fields = FieldState(
        **{
            name: jnp.asarray(rng.normal(size=(nphi, 9)) * 0.01)
            for name in ("phi", "apar", "bpar", "epar")
        }
    )
    state = DynamicState(time=0.0, step=0, distribution=distribution, fields=fields)
    inputs = build_kinetic_field_stage_inputs(
        StageContext(static_model=model, state=state, stage_time=0.0, stage_index=1)
    )
    expected = build_static_vlasov_rhs(inputs.static_inputs).rhs
    assert np.isfinite(expected).all()
    assert np.linalg.norm(expected) > 0
    for parts in (2, 9):
        for rank in range(parts):
            context = process_local_context(
                sizes, axis="phi", process_index=rank, process_count=parts, primary_writer=rank == 0
            )
            start, end = context.process_local_slice
            local_arrays = runner._local_kinetic_static_arrays(model, context=context, axis="phi")
            assert (
                local_arrays["static"]["static_arrays"]
                is model.kinetic_static_arrays["static"]["static_arrays"]
            )
            local_fields = replace(
                fields,
                **{
                    name: getattr(fields, name)[start:end]
                    for name in ("phi", "apar", "bpar", "epar")
                },
            )
            local_state = replace(
                state,
                distribution=distribution[start:end],
                fields=local_fields,
                sharding_layout=context.local_layout,
            )
            local_model = replace(model, kinetic_static_arrays=local_arrays)
            local_inputs = build_kinetic_field_stage_inputs(
                StageContext(
                    static_model=local_model, state=local_state, stage_time=0.0, stage_index=1
                )
            )
            sources = iter(
                (distribution, jnp.stack((fields.phi, fields.apar, fields.bpar), axis=-1))
            )

            def exchange(value, *, sources=sources, start=start, end=end, **kwargs):
                source = next(sources)
                np.testing.assert_array_equal(value, source[start:end])
                return source[jnp.arange(start - 2, end + 2) % nphi]

            monkeypatch.setattr(runner, "jax_process_halo_axis_array", exchange)
            halo_inputs = runner._production_phi_halo_inputs(
                local_inputs, context=context, process_count=parts
            )
            assert halo_inputs.collision_inputs.distribution.shape == distribution[start:end].shape
            actual = build_static_vlasov_rhs(halo_inputs.static_inputs).rhs
            np.testing.assert_allclose(actual, expected[start:end], rtol=1.0e-12, atol=1.0e-12)


def test_phi_hypre_reuses_stage_maxwell_outputs(tmp_path, monkeypatch):
    """The phi schedule uses one Maxwell solve per stage and matches sectioned RK4."""
    from genejax.workflows import build_step_context
    from genejax.workflows.execution import (
        runtime_context_for_request, runtime_layout_for_request,
        solve_initial_fields_for_runtime_state,
    )
    from genejax.workflows.initial_state import allocate_initial_state_from_request

    request = RunRequest.from_paths(write_phi_case(tmp_path), field_solver="hypre", memory_mode="legacy")
    model = build_static_model_from_request(request)
    context = runtime_context_for_request(request, model)
    state = allocate_initial_state_from_request(
        request, model, layout_builder=runtime_layout_for_request,
        process_context=context.process_context,
    )
    state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=context)
    prepared = build_step_context(request, static_model=model, initial_state=state, runtime_context=context)
    expected = prepared.step_function(prepared.plan, state).state
    resources = prepared.plan.resources
    assert prepared.plan.stepper.field_inputs_kernel is resources.maxwell_input_kernel
    assert prepared.plan.stepper.total_rhs_kernel is resources.induction_rhs_kernel
    calls = {"maxwell": 0, "ohm": 0, "maxwell_source": 0, "ohm_source": 0, "induction": 0}

    def maxwell(*args, **kwargs):
        calls["maxwell"] += 1
        assert kwargs.get("ohm_inputs") is None
        return resources.field_solver(*args, **kwargs)

    def ohm(*args, **kwargs):
        calls["ohm"] += 1
        return resources.ohm_solver(*args, **kwargs)

    def maxwell_source(*args):
        calls["maxwell_source"] += 1
        return resources.maxwell_input_kernel(*args)

    def ohm_source(*args):
        calls["ohm_source"] += 1
        return resources.ohm_input_runner(*args)

    def induction(*args):
        calls["induction"] += 1
        return resources.induction_rhs_kernel(*args)

    def unfused(*args, **kwargs):
        raise AssertionError("prepared phi execution must use shared compiled kernels")

    monkeypatch.setattr(runner, "compute_local_maxwell_source", unfused)
    monkeypatch.setattr(runner, "compute_local_ohm_source", unfused)
    monkeypatch.setattr(runner, "_total_rhs_with_production_dynamic_kernel", unfused)
    plan = replace(prepared.plan, resources=replace(
        resources, field_solver=maxwell, ohm_solver=ohm,
        maxwell_input_kernel=maxwell_source, ohm_input_runner=ohm_source,
        induction_rhs_kernel=induction,
    ))
    actual = runner.step_process_local_source_reduce_case(plan, state, axis="phi", process_count=1).state
    assert calls == {"maxwell": 5, "ohm": 4, "maxwell_source": 5, "ohm_source": 4, "induction": 4}
    np.testing.assert_allclose(actual.distribution, expected.distribution, rtol=1.e-10, atol=1.e-12)
    for name in ("phi", "apar", "bpar", "epar"):
        np.testing.assert_allclose(getattr(actual.fields, name), getattr(expected.fields, name), rtol=1.e-8, atol=1.e-10)
