from __future__ import annotations

import numpy as np
import pytest

from genejax_refactor.kinetic import KineticTermInputs
from genejax_refactor.kinetic.terms.collision import (
    CollisionDiagnostics,
    CollisionPlan,
    build_collision_rhs,
    collision_relaxation_rhs,
    collision_velocity_moments,
)
from genejax_refactor.math_ops.quadrature import field_velocity_moments


def test_collision_relaxation_rhs() -> None:
    import jax.numpy as jnp

    distribution = jnp.asarray([1.0, 2.0, 3.0])
    target = jnp.asarray([0.5, 3.0, 2.0])
    frequency = jnp.asarray(0.25)

    rhs = collision_relaxation_rhs(distribution, target, frequency)

    np.testing.assert_allclose(np.asarray(rhs), np.asarray(frequency * (target - distribution)))


def test_build_collision_rhs_uses_default_relaxation_plan() -> None:
    import jax.numpy as jnp

    distribution = jnp.arange(2 * 1 * 3 * 4 * 1, dtype=jnp.float32).reshape((2, 1, 3, 4, 1))
    target = jnp.ones_like(distribution) * 2.0
    frequency = jnp.ones_like(distribution) * 0.5
    inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "collision_target": target,
            "collision_frequency": frequency,
        },
    )

    result = build_collision_rhs(inputs)

    np.testing.assert_allclose(np.asarray(result.rhs), np.asarray(0.5 * (target - distribution)))
    assert isinstance(result.diagnostics, CollisionDiagnostics)
    assert result.diagnostics.subterms.names == ("relaxation",)
    assert result.diagnostics.target_name == "collision_target"
    assert result.diagnostics.frequency_name == "collision_frequency"


def test_build_collision_rhs_uses_custom_plan_input_names() -> None:
    import jax.numpy as jnp

    distribution = jnp.asarray([1.0, 2.0])
    inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "target": jnp.asarray([3.0, 4.0]),
            "nu": jnp.asarray([0.5, 0.25]),
        },
    )

    result = build_collision_rhs(
        inputs,
        plan=CollisionPlan(target_name="target", frequency_name="nu"),
    )

    np.testing.assert_allclose(np.asarray(result.rhs), np.asarray([1.0, 0.5]))
    assert result.diagnostics.target_name == "target"
    assert result.diagnostics.frequency_name == "nu"


def test_build_collision_rhs_rejects_empty_plan() -> None:
    import jax.numpy as jnp

    inputs = KineticTermInputs(distribution=jnp.ones((2,)))

    with pytest.raises(ValueError, match="at least one subterm"):
        build_collision_rhs(inputs, plan=CollisionPlan(include_relaxation=False))


def test_collision_velocity_moments_delegate_to_math_ops() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    distribution = jnp.arange(2 * 1 * 3 * 4 * 2, dtype=jnp.float64).reshape((2, 1, 3, 4, 2))
    vp = jnp.linspace(-1.0, 1.0, 4, dtype=jnp.float64)
    mu = jnp.asarray([0.25, 0.75], dtype=jnp.float64)
    vp_weights = jnp.ones((4,), dtype=jnp.float64) * 0.2
    mu_weights = jnp.ones((2,), dtype=jnp.float64) * 0.3

    moments = collision_velocity_moments(distribution, vp, mu, vp_weights, mu_weights)
    expected = field_velocity_moments(distribution, vp, mu, vp_weights, mu_weights)

    np.testing.assert_allclose(np.asarray(moments), np.asarray(expected))
