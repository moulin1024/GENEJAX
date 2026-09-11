"""Plane-local production RHS preserves the full toroidal operator."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.kinetic import KineticTermInputs, build_pre_dynamic_kinetic_rhs
from genejax.timestep.preparation import prepare_solver_resources
from genejax.timestep.sectioned_runner import SectionedRk4Runner
from genejax.workflows import RunRequest, build_static_model_from_request
from phi_distributed_case import write_phi_case


@pytest.mark.parametrize("cached", [False, True])
def test_plane_local_pre_dynamic_matches_full_operator(tmp_path, cached):
    model = build_static_model_from_request(RunRequest.from_paths(write_phi_case(tmp_path)))
    rng = np.random.default_rng(19)
    f = jnp.asarray(rng.uniform(0.1, 1, (5, 2, 9, model.velocity_grid.vp.size, 3)))
    fields = [jnp.asarray(rng.normal(size=(5, 9))*0.01) for _ in range(3)]
    collision = dict(model.kinetic_static_arrays["collision"])
    log = None
    if cached:
        from genejax.kinetic.collision_operator import collision_coulomb_logarithm
        log = collision_coulomb_logarithm(f, collision["collision_arrays"], collision["collision_params"])
        collision["collision_collog"] = log
    runner = SectionedRk4Runner(model, cached_collog=log, resources=prepare_solver_resources(model))

    @jax.jit
    def reference(x, phi, apar, bpar):
        values = dict(phi=phi, apar=apar, bpar=bpar)
        return build_pre_dynamic_kinetic_rhs(
            KineticTermInputs(distribution=x, fields=values, static_arrays=model.kinetic_static_arrays["static"]),
            KineticTermInputs(distribution=x, fields=values, static_arrays=collision),
            static_plan=model.plans["static_vlasov"], collision_plan=model.plans["collision"],
        ).pre_dynamic

    actual = runner.pre_dynamic_kernel(f, *fields, jnp.asarray(0.0))
    expected = reference(f, *fields)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def test_large_padded_map_matches_dense_gather_with_remainder():
    from genejax.kinetic._stencils import padded_map_apply
    rng = np.random.default_rng(8)
    values = jnp.asarray(rng.normal(size=(259, 40, 20)))
    mapping = {"indices": jnp.asarray(rng.integers(0, 259, (259, 16))),
               "data": jnp.asarray(rng.normal(size=(259, 16)))}
    expected = jnp.sum(values[mapping["indices"]] * mapping["data"][:, :, None, None], axis=1)
    actual = jax.jit(padded_map_apply)(values, mapping)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
