from __future__ import annotations

import numpy as np
import pytest

from genejax.kinetic import KineticTermInputs
from genejax.kinetic.terms.collision import (
    CollisionDiagnostics,
    CollisionPlan,
    build_collision_rhs,
)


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
