from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.jax.phi_species import PhiSpeciesSharding
from genejax.sharding import AxisShardingSpec
from genejax.workflows import RunRequest


@pytest.mark.parametrize("species_count,species_parts", [(3, 1), (2, 3)])
def test_reject_more_than_two_species(species_count, species_parts):
    with pytest.raises(ValueError, match="at most 2"):
        PhiSpeciesSharding.build(phi_parts=1, species_parts=species_parts, species_count=species_count, n_phi=4)


def test_species_spec_limit():
    with pytest.raises(ValueError, match="at most 2"):
        AxisShardingSpec("species", parts=3)


def test_request_rejects_third_species(tmp_path):
    from phi_distributed_case import write_phi_case
    request = RunRequest.from_paths(write_phi_case(tmp_path, n_phi=4))
    with pytest.raises(ValueError, match="at most 2"):
        replace(
            request,
            sharding="phi_species",
            distributed_backend="jax",
            run=replace(request.run, species=(*request.run.species, request.run.species[0])),
        )


@pytest.mark.parametrize("order", ["phi_mu_species", "mu_phi_species", "species_mu_phi"])
@pytest.mark.parametrize("phi_parts,species_parts", [(1, 1), (1, 2), (2, 2)])
def test_sharded_phi_stencil_and_species_source(phi_parts, species_parts, order, monkeypatch):
    monkeypatch.setenv("GENEJAX_MU_MESH_ORDER", order)
    if jax.local_device_count() < phi_parts * species_parts:
        pytest.skip("requires four devices; use XLA_FLAGS=--xla_force_host_platform_device_count=4")
    layout = PhiSpeciesSharding.build(phi_parts=phi_parts, species_parts=species_parts, species_count=2, n_phi=8)
    host = np.arange(8 * 2 * 3 * 4 * 2, dtype=np.float64).reshape(8, 2, 3, 4, 2)
    distribution = jax.device_put(host, layout.distribution)

    @jax.jit
    def stencil_and_source(f):
        derivative = (jnp.roll(f, -1, axis=0) - jnp.roll(f, 1, axis=0)) / 2
        return derivative, jnp.sum(derivative * jnp.array([1., -1.])[None, :, None, None, None], axis=(1, 3, 4))

    actual, source = stencil_and_source(distribution)
    expected = (np.roll(host, -1, axis=0) - np.roll(host, 1, axis=0)) / 2
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(source, np.sum(expected * np.array([1., -1.])[None, :, None, None, None], axis=(1, 3, 4)))
    assert actual.sharding.is_equivalent_to(layout.distribution, 5)
    assert all(s.data.shape == (8 // phi_parts, 2 // species_parts, 3, 4, 2) for s in actual.addressable_shards)


@pytest.mark.parametrize("mu", [1, 2])
@pytest.mark.parametrize("order", ["phi_mu_species", "mu_phi_species", "species_mu_phi"])
def test_physical_mesh_order(mu, order, monkeypatch):
    count = 4 * mu
    if jax.device_count() < count:
        pytest.skip("requires eight host devices")
    monkeypatch.setenv("GENEJAX_MU_MESH_ORDER", order)
    layout = PhiSpeciesSharding.build(phi_parts=2, species_parts=2, species_count=2,
                                      n_phi=4, mu_parts=mu, n_mu=4)
    devices = np.asarray(sorted(jax.devices(), key=lambda d: (d.process_index, d.id))[:count])
    if order == "phi_mu_species":
        expected = devices.reshape(2, mu, 2)
    elif order == "mu_phi_species":
        expected = devices.reshape(mu, 2, 2).transpose(1, 0, 2)
    else:
        expected = devices.reshape(2, mu, 2).transpose(2, 1, 0)
    np.testing.assert_array_equal(layout.mesh.devices, expected[:, 0, :] if mu == 1 else expected)
    assert layout.mesh.axis_names == (("phi", "species") if mu == 1 else ("phi", "mu", "species"))
