from __future__ import annotations

import numpy as np

from genejax_refactor.math_ops.interpolation import gather_by_indices, weighted_gather_sum
from genejax_refactor.math_ops.quadrature import (
    field_moment_weights,
    field_velocity_moments,
    velocity_area_weights,
)
from genejax_refactor.math_ops.reductions import reduce_species_velocity
from genejax_refactor.math_ops.stencils import (
    centered_periodic_derivative_4th,
    centered_vp_derivative_4th,
)


def test_centered_vp_derivative_4th_zero_ghosts() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    vp = jnp.asarray([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=jnp.float64)
    values = jnp.arange(2 * 1 * 3 * 5 * 2, dtype=jnp.float64).reshape((2, 1, 3, 5, 2))
    actual = centered_vp_derivative_4th(values, vp)

    raw = np.asarray(values)
    zero1 = np.zeros_like(raw[..., :1, :])
    zero2 = np.zeros_like(raw[..., :2, :])
    right1 = np.concatenate((raw[..., 1:, :], zero1), axis=-2)
    right2 = np.concatenate((raw[..., 2:, :], zero2), axis=-2)
    left1 = np.concatenate((zero1, raw[..., :-1, :]), axis=-2)
    left2 = np.concatenate((zero2, raw[..., :-2, :]), axis=-2)
    expected = -right2 / 12.0 + 2.0 * right1 / 3.0 - 2.0 * left1 / 3.0 + left2 / 12.0

    np.testing.assert_allclose(np.asarray(actual), expected)


def test_centered_periodic_derivative_4th() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    spacing = 0.25
    values = jnp.arange(6 * 2, dtype=jnp.float64).reshape((6, 2))

    actual = centered_periodic_derivative_4th(values, spacing, axis=0)

    raw = np.asarray(values)
    expected = (
        -np.roll(raw, shift=-2, axis=0) / 12.0
        + 2.0 * np.roll(raw, shift=-1, axis=0) / 3.0
        - 2.0 * np.roll(raw, shift=1, axis=0) / 3.0
        + np.roll(raw, shift=2, axis=0) / 12.0
    ) / spacing
    np.testing.assert_allclose(np.asarray(actual), expected)


def test_weighted_gather_sum_interpolates_last_axis() -> None:
    import jax.numpy as jnp

    values = jnp.asarray(
        [
            [1.0, 2.0, 4.0, 8.0],
            [10.0, 20.0, 40.0, 80.0],
        ]
    )
    indices = jnp.asarray([[0, 2], [1, 3]])
    weights = jnp.asarray([[0.25, 0.75], [0.5, 0.5]])

    gathered = gather_by_indices(values, indices, axis=-1)
    interpolated = weighted_gather_sum(values, indices, weights, axis=-1)

    expected_gathered = np.asarray(
        [
            [[1.0, 4.0], [2.0, 8.0]],
            [[10.0, 40.0], [20.0, 80.0]],
        ]
    )
    expected_interpolated = np.sum(expected_gathered * np.asarray(weights)[None, :, :], axis=-1)
    np.testing.assert_allclose(np.asarray(gathered), expected_gathered)
    np.testing.assert_allclose(np.asarray(interpolated), expected_interpolated)


def test_velocity_quadrature_and_reduction_primitives() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    vp = jnp.asarray([-1.0, 0.0, 1.0], dtype=jnp.float64)
    mu = jnp.asarray([0.25, 0.75], dtype=jnp.float64)
    vp_weights = jnp.asarray([0.2, 0.3, 0.4], dtype=jnp.float64)
    mu_weights = jnp.asarray([0.5, 0.6], dtype=jnp.float64)
    values = jnp.arange(2 * 2 * 4 * 3 * 2, dtype=jnp.float64).reshape((2, 2, 4, 3, 2))
    species_weights = jnp.asarray([0.7, -0.2], dtype=jnp.float64)
    species_factor = jnp.asarray([1.5, 0.5], dtype=jnp.float64)

    area = velocity_area_weights(vp_weights, mu_weights)
    expected_area = np.pi * np.asarray(vp_weights)[:, None] * np.asarray(mu_weights)[None, :]
    np.testing.assert_allclose(np.asarray(area), expected_area)

    weights = field_moment_weights(vp, mu, vp_weights, mu_weights)
    assert weights.shape == (5, 3, 2)
    moments = field_velocity_moments(values, vp, mu, vp_weights, mu_weights)
    expected_moments = np.einsum("psmvl,kvl->psmk", np.asarray(values), np.asarray(weights), optimize=True)
    np.testing.assert_allclose(np.asarray(moments), expected_moments)

    reduced = reduce_species_velocity(values, species_weights, area, species_factor=species_factor)
    expected_reduced = np.einsum(
        "s,s,vl,psmvl->pm",
        np.asarray(species_weights),
        np.asarray(species_factor),
        np.asarray(area),
        np.asarray(values),
        optimize=True,
    )
    np.testing.assert_allclose(np.asarray(reduced), expected_reduced)
