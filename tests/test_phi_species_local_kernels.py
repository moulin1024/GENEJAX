"""Native mesh kernels exchange halos/moments, not entire distributions."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.jax.phi_species import PhiSpeciesSharding
from genejax.backend.jax.phi_species_kernels import mesh_local_static_kernel
from genejax.kinetic.terms.collision import build_collision_rhs
from genejax.kinetic.types import KineticTermInputs
from genejax.workflows import RunRequest, build_static_model_from_request
from phi_distributed_case import write_phi_case


@pytest.mark.parametrize("phi_parts,species_parts", [(1, 2), (2, 2), (4, 1)])
def test_mesh_local_static_matches_global(tmp_path, phi_parts, species_parts):
    if jax.local_device_count() < phi_parts * species_parts:
        pytest.skip("requires multiple JAX devices")
    model = build_static_model_from_request(
        RunRequest.from_paths(write_phi_case(tmp_path, n_phi=4), field_solver="direct")
    )
    arrays = model.kinetic_static_arrays["static"]
    layout = PhiSpeciesSharding.build(
        phi_parts=phi_parts, species_parts=species_parts, species_count=2, n_phi=4,
    )
    rng = np.random.default_rng(31)
    f = rng.uniform(.1, 1., (4, 2, 9, model.velocity_grid.vp.size, model.velocity_grid.mu.size))
    fields = [rng.normal(size=(4, 9)) * .01 for _ in range(3)]
    tail = (arrays["static_species_params"], arrays["static_arrays"], arrays["static_psolvers"])
    expected = arrays["static_toroidal_kernel"](jnp.asarray(f), *map(jnp.asarray, fields), *tail)
    args = (jax.device_put(f, layout.distribution),
            *(jax.device_put(v, layout.fields) for v in fields), *tail)
    executable = jax.jit(mesh_local_static_kernel(arrays, layout)).lower(*args).compile()
    actual = executable(*args)
    np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-12)
    assert actual.sharding.is_equivalent_to(layout.distribution, 5)
    hlo = executable.as_text()
    assert "all-reduce(" not in hlo
    assert "all-gather(" not in hlo


@pytest.mark.parametrize("phi_parts", [1, 2])
def test_collision_exchanges_only_moments(tmp_path, phi_parts):
    if jax.local_device_count() < 2 * phi_parts:
        pytest.skip("requires multiple JAX devices")
    model = build_static_model_from_request(
        RunRequest.from_paths(write_phi_case(tmp_path, n_phi=4), field_solver="direct")
    )
    arrays = model.kinetic_static_arrays["collision"]
    layout = PhiSpeciesSharding.build(phi_parts=phi_parts, species_parts=2, species_count=2, n_phi=4)
    rng = np.random.default_rng(29)
    f = jnp.asarray(rng.uniform(.1, 1., (4, 2, 9, model.velocity_grid.vp.size, model.velocity_grid.mu.size)))
    kernel = jax.jit(lambda f: build_collision_rhs(KineticTermInputs(f, {}, arrays)).rhs)
    expected = kernel(f)
    arg = jax.device_put(f, layout.distribution)
    executable = kernel.lower(arg).compile()
    actual = executable(arg)
    np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-12)
    assert actual.sharding.is_equivalent_to(layout.distribution, 5)
    # A complete six-moment buffer is much smaller than one species' f.
    limit = 4 * 9 * 2 * 6
    for line in executable.as_text().splitlines():
        if re.search(r"\b(?:all-reduce|all-gather)(?:-start)?\(", line):
            for shape in re.findall(r"f64\[([\d,]+)\]", line):
                assert np.prod([int(n) for n in shape.split(",")]) <= limit, line
