"""QN and Ampere occupy separate species groups only when requested."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from genejax.backend.jax.phi_species import PhiSpeciesSharding
from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.inputs.builders import maxwell_field_inputs_kernel
from genejax.field_solver.stage import build_jitted_gmg_field_stage_runner
from genejax.field_solver.stage.solve import solve_maxwell_fields
from genejax.field_solver.stage.types import FieldInitialGuess
from genejax.runtime.resources import SolverResources
from genejax.workflows import RunRequest, build_static_model_from_request
from phi_distributed_case import write_phi_case


@pytest.mark.parametrize("phi_parts", [1, 2])
def test_equation_sharding_matches_existing_solver(tmp_path, phi_parts):
    if jax.local_device_count() < 2 * phi_parts:
        pytest.skip("requires multiple JAX devices")
    model = build_static_model_from_request(RunRequest.from_paths(write_phi_case(tmp_path, n_phi=4)))
    layout = PhiSpeciesSharding.build(phi_parts=phi_parts, species_parts=2, species_count=2, n_phi=4)
    rng = np.random.default_rng(42)
    f = jnp.asarray(rng.uniform(.5, 1., (4, 2, 9, model.velocity_grid.vp.size, model.velocity_grid.mu.size)))
    inputs = maxwell_field_inputs_kernel(f, model.field_inputs_static)

    def solve(*values, sharding=None):
        phi, apar, bpar, diagnostics = solve_maxwell_fields(
            MaxwellFieldInputs(*values), model.field_static, model.field_caches,
            policy=model.policies["field"]["policy"], equation_sharding=sharding,
        )
        return phi, apar, bpar, diagnostics.quasineutrality.max_relative_residual

    expected = jax.jit(solve)(*inputs)
    placed = tuple(jax.device_put(v, layout.fields) for v in inputs)
    kernel = jax.jit(lambda *values: solve(*values, sharding=NamedSharding(layout.mesh, P("species", "phi"))))
    actual = kernel(*placed)
    for a, b in zip(actual[:3], expected[:3], strict=True):
        np.testing.assert_allclose(a, b, rtol=1.e-9, atol=1.e-11)
    assert float(actual[3]) < 1.e-8

    # Exercise the public runner's warm-start and optional Ohm branch too.
    policy = model.policies["field"]["policy"]
    serial = build_jitted_gmg_field_stage_runner(model.field_static, model.field_caches, policy)
    concurrent = build_jitted_gmg_field_stage_runner(
        model.field_static, model.field_caches, policy, equation_mesh=layout.mesh,
    )
    guess = FieldInitialGuess(phi=actual[0] * .5, apar=actual[1] * .5)
    ohm = OhmInputs(lambda_ohm=jnp.ones_like(placed[0]), b_ohm=placed[1] * .01)
    kwargs = dict(initial_guess=guess, ohm_inputs=ohm)
    reference = serial(MaxwellFieldInputs(*placed), model.field_static, model.field_caches, **kwargs)
    result = concurrent(MaxwellFieldInputs(*placed), model.field_static, model.field_caches, **kwargs)
    for name in ("phi", "apar", "bpar", "epar"):
        np.testing.assert_allclose(getattr(result, name), getattr(reference, name), rtol=1.e-9, atol=1.e-11)


def test_equation_mesh_rejects_one_species_partition():
    layout = PhiSpeciesSharding.build(phi_parts=1, species_parts=1, species_count=2, n_phi=4)
    with pytest.raises(ValueError, match="exactly two species partitions"):
        build_jitted_gmg_field_stage_runner(None, None, None, equation_mesh=layout.mesh)


@pytest.mark.parametrize("phi_parts,species_parts", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_runtime_enables_equation_mesh_only_for_two_species(tmp_path, monkeypatch, phi_parts, species_parts):
    if jax.local_device_count() < phi_parts * species_parts:
        pytest.skip("requires multiple JAX devices")
    import genejax.field_solver.stage as stage
    import genejax.workflows.execution as execution

    request = RunRequest.from_paths(
        write_phi_case(tmp_path, n_phi=4), sharding="phi_species", distributed_backend="jax",
        phi_partitions=phi_parts, species_partitions=species_parts,
    )
    model = build_static_model_from_request(request)
    original, concurrent = object(), object()
    calls = []
    monkeypatch.setattr(execution, "prepare_solver_resources", lambda _: SolverResources(field_solver=original))

    def build(*args, equation_mesh):
        calls.append(equation_mesh)
        return concurrent

    monkeypatch.setattr(stage, "build_jitted_gmg_field_stage_runner", build)
    context = execution.runtime_context_for_request(request, model)
    assert context.resources.field_solver is (concurrent if species_parts == 2 else original)
    assert len(calls) == int(species_parts == 2)
    if calls:
        assert calls[0] is context.device_sharding.mesh
