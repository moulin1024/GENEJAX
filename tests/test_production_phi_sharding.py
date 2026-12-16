"""Production species-batch locality test."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.jax.phi_species import PhiSpeciesSharding
from genejax.kinetic.terms.static_vlasov import build_static_vlasov_rhs
from genejax.kinetic.types import KineticTermInputs
from genejax.workflows import RunRequest
from genejax.workflows.static_model import build_static_model_from_request
from phi_distributed_case import write_phi_case


def test_production_species_batch_stays_local(tmp_path):
    if jax.local_device_count() < 2:
        pytest.skip("requires two JAX devices")
    model = build_static_model_from_request(
        RunRequest.from_paths(write_phi_case(tmp_path), field_solver="direct")
    )
    rng = np.random.default_rng(17)
    shape = (4, 2, 9, model.velocity_grid.vp.size, model.velocity_grid.mu.size)
    f = rng.uniform(0.1, 1.0, size=shape)
    fields = [rng.normal(size=(4, 9)) * 0.01 for _ in range(3)]

    @jax.jit
    def evaluate(distribution, phi, apar, bpar):
        return build_static_vlasov_rhs(
            KineticTermInputs(
                distribution,
                {"phi": phi, "apar": apar, "bpar": bpar},
                model.kinetic_static_arrays["static"],
            )
        ).rhs

    expected = evaluate(jnp.asarray(f), *(jnp.asarray(v) for v in fields))
    layout = PhiSpeciesSharding.build(phi_parts=1, species_parts=2, species_count=2, n_phi=4)
    arguments = (
        jax.device_put(f, layout.distribution),
        *(jax.device_put(v, layout.fields) for v in fields),
    )
    compiled = evaluate.lower(*arguments).compile()
    hlo = compiled.as_text()
    assert "all-reduce" not in hlo
    assert "all-gather" not in hlo
    actual = compiled(*arguments)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-12)
    assert actual.sharding.is_equivalent_to(layout.distribution, 5)
