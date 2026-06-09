from __future__ import annotations

import numpy as np
import pytest

from genejax_refactor.kinetic import KineticTermInputs
from genejax_refactor.kinetic.terms.induction import (
    InductionDiagnostics,
    InductionPlan,
    build_induction_rhs,
    expand_epar_for_distribution,
    induction_epar_rhs,
)


def test_induction_epar_rhs() -> None:
    import jax.numpy as jnp

    epar = jnp.asarray([1.0, -2.0, 3.0])
    coefficient = jnp.asarray([0.5, 0.25, -1.0])

    rhs = induction_epar_rhs(epar, coefficient)

    np.testing.assert_allclose(np.asarray(rhs), np.asarray(coefficient * epar))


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
