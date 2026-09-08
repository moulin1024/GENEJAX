from __future__ import annotations

import numpy as np
import pytest

from genejax.kinetic import KineticTermInputs
from genejax.kinetic.terms.induction import (
    InductionDiagnostics,
    InductionPlan,
    build_induction_rhs,
    expand_epar_for_distribution,
)


def test_build_induction_rhs_uses_default_epar_plan() -> None:
    import jax.numpy as jnp

    distribution = jnp.ones((2, 3, 4, 5, 1))
    epar = jnp.arange(2 * 4, dtype=jnp.float32).reshape((2, 4))
    coefficient = jnp.ones_like(distribution) * 0.25
    inputs = KineticTermInputs(
        distribution=distribution,
        fields={"epar": epar},
        static_arrays={"epar_coefficient": coefficient},
    )

    result = build_induction_rhs(inputs)

    expected = coefficient * epar[:, None, :, None, None]
    np.testing.assert_allclose(np.asarray(result.rhs), np.asarray(expected))
    assert isinstance(result.diagnostics, InductionDiagnostics)
    assert result.diagnostics.subterms.names == ("epar",)
    assert result.diagnostics.field_name == "epar"
    assert result.diagnostics.coefficient_name == "epar_coefficient"


def test_build_induction_rhs_uses_custom_plan_names() -> None:
    import jax.numpy as jnp

    distribution = jnp.ones((1, 1, 2, 3, 1))
    inputs = KineticTermInputs(
        distribution=distribution,
        fields={"parallel_e": jnp.asarray([[2.0, 4.0]])},
        static_arrays={"coef": jnp.ones_like(distribution) * -0.5},
    )

    result = build_induction_rhs(
        inputs,
        plan=InductionPlan(field_name="parallel_e", coefficient_name="coef"),
    )

    expected = jnp.asarray([[[[[-1.0], [-1.0], [-1.0]], [[-2.0], [-2.0], [-2.0]]]]])
    np.testing.assert_allclose(np.asarray(result.rhs), np.asarray(expected))
    assert result.diagnostics.field_name == "parallel_e"
    assert result.diagnostics.coefficient_name == "coef"


def test_build_induction_rhs_rejects_empty_plan() -> None:
    import jax.numpy as jnp

    inputs = KineticTermInputs(distribution=jnp.ones((1, 1, 1, 2, 1)))

    with pytest.raises(ValueError, match="at least one subterm"):
        build_induction_rhs(inputs, plan=InductionPlan(include_epar=False))


def test_expand_epar_for_distribution_rejects_bad_rank() -> None:
    import jax.numpy as jnp

    with pytest.raises(ValueError, match="broadcastable"):
        expand_epar_for_distribution(jnp.ones((2,)), jnp.ones((1, 1, 1, 2, 1)))


def test_accumulated_production_induction_matches_explicit_stencil():
    import jax
    import jax.numpy as jnp

    from genejax.kinetic.terms.induction.epar import accumulate_dynamic_induction

    previous_x64 = jax.config.read("jax_enable_x64")
    try:
        jax.config.update("jax_enable_x64", True)
        distribution = np.arange(14., dtype=np.float64).reshape(1, 1, 2, 7, 1) ** 2
        base = np.full_like(distribution, 3.)
        epar = np.array([[.5, -1.]])
        arrays = dict(charge=jnp.array([2.]), mass=jnp.array([2.]),
                      temp_scaling=jnp.array([1.]), is_compute=jnp.array([1., 0.]), vp=jnp.arange(7.))
        expected = base.copy()
        for v in range(7):
            for offset, coefficient in [(2, -1/12), (1, 2/3), (-1, -2/3), (-2, 1/12)]:
                if 0 <= v + offset < 7:
                    expected[0, 0, 0, v, 0] += coefficient * .5 * distribution[0, 0, 0, v + offset, 0]
        result = accumulate_dynamic_induction(jnp.asarray(base), jnp.asarray(distribution), jnp.asarray(epar), arrays)
        np.testing.assert_allclose(result, expected, atol=1e-12)
        np.testing.assert_array_equal(base, 3.)
    finally:
        jax.config.update("jax_enable_x64", previous_x64)
