import numpy as np

from genejax.io.state import ProfileConfig, SineProfileConfig
from genejax.workflows.build_restart.jax_sharded import _profile_row, _profile_values
from genejax.workflows.initial_conditions import profile_values


def test_jax_sharded_profile_values_match_host_uniform_and_sine():
    profile = ProfileConfig(
        density_type="sine",
        temperature_type="uniform",
        density=9.0,
        temperature=2.5,
        density_sine=SineProfileConfig(rho_min=0.2, rho_max=0.8, amp_min=0.3, amp_max=1.7),
        temperature_sine=SineProfileConfig(rho_min=0.1, rho_max=0.9, amp_min=0.4, amp_max=1.2),
    )
    rho = np.linspace(0.0, 1.0, 9)
    row = np.asarray([_profile_row(profile)], dtype=np.float64)

    density = np.asarray(_profile_values(row[:, 0:6], rho[None, :]))[0]
    temperature = np.asarray(_profile_values(row[:, 6:12], rho[None, :]))[0]

    np.testing.assert_allclose(density, profile_values(profile, rho, kind="density"))
    np.testing.assert_allclose(temperature, profile_values(profile, rho, kind="temperature"))


def test_jax_sharded_profile_none_means_unit_uniform():
    rho = np.linspace(0.0, 1.0, 5)
    row = np.asarray([_profile_row(None)], dtype=np.float64)

    density = np.asarray(_profile_values(row[:, 0:6], rho[None, :]))[0]
    temperature = np.asarray(_profile_values(row[:, 6:12], rho[None, :]))[0]

    np.testing.assert_allclose(density, np.ones_like(rho))
    np.testing.assert_allclose(temperature, np.ones_like(rho))
