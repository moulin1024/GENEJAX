from __future__ import annotations

import numpy as np

from genejax_refactor.kinetic import (
    KineticDynamicDiagnostics,
    KineticFullDiagnostics,
    KineticPreDynamicDiagnostics,
    KineticTermInputs,
    KineticTermResult,
    build_dynamic_kinetic_rhs,
    build_full_kinetic_rhs,
    build_pre_dynamic_kinetic_rhs,
    combine_dynamic_terms,
    combine_full_kinetic_terms,
    combine_pre_dynamic_rhs,
    combine_pre_dynamic_terms,
    finish_rhs_with_dynamic,
)
from genejax_refactor.kinetic.terms.collision import (
    COLLISION_TERM,
    CollisionPlan,
    build_collision_rhs,
)
from genejax_refactor.kinetic.terms.induction import (
    INDUCTION_TERM,
    InductionPlan,
    build_induction_rhs,
)
from genejax_refactor.kinetic.terms.static_vlasov import (
    STATIC_VLASOV_TERM,
    StaticVlasovPlan,
    build_static_vlasov_rhs,
)


def test_kinetic_rhs_composition_contract() -> None:
    static = np.asarray([1.0, 2.0, 3.0])
    collision = np.asarray([-0.5, 0.25, 0.5])
    pre = combine_pre_dynamic_rhs(static, collision)

    np.testing.assert_allclose(pre.pre_dynamic, static + collision)
    assert pre.static is static
    assert pre.collision is collision

    dynamic = np.asarray([0.1, 0.2, 0.3])
    total = finish_rhs_with_dynamic(pre.pre_dynamic, dynamic)
    np.testing.assert_allclose(total.total, static + collision + dynamic)
    assert total.dynamic is dynamic


def test_typed_pre_dynamic_composition_preserves_diagnostics() -> None:
    static = np.asarray([1.0, 2.0, 3.0])
    collision = np.asarray([-0.5, 0.25, 0.5])
    static_diagnostics = object()
    collision_diagnostics = object()
    static_result = KineticTermResult(rhs=static, diagnostics=static_diagnostics)
    collision_result = KineticTermResult(rhs=collision, diagnostics=collision_diagnostics)

    pre = combine_pre_dynamic_terms(static_result, collision_result)

    np.testing.assert_allclose(pre.pre_dynamic, static + collision)
    assert pre.static is static
    assert pre.collision is collision
    assert isinstance(pre.diagnostics, KineticPreDynamicDiagnostics)
    assert pre.diagnostics.static is static_diagnostics
    assert pre.diagnostics.collision is collision_diagnostics


def test_typed_dynamic_composition_preserves_diagnostics() -> None:
    induction = np.asarray([0.1, 0.2, 0.3])
    induction_diagnostics = object()
    induction_result = KineticTermResult(rhs=induction, diagnostics=induction_diagnostics)

    dynamic = combine_dynamic_terms(induction_result)

    np.testing.assert_allclose(dynamic.dynamic, induction)
    assert isinstance(dynamic.diagnostics, KineticDynamicDiagnostics)
    assert dynamic.diagnostics.induction is induction_diagnostics


def test_typed_full_composition_preserves_diagnostics() -> None:
    static = np.asarray([1.0, 2.0, 3.0])
    collision = np.asarray([-0.5, 0.25, 0.5])
    induction = np.asarray([0.1, 0.2, 0.3])
    pre = combine_pre_dynamic_terms(
        KineticTermResult(rhs=static, diagnostics="static"),
        KineticTermResult(rhs=collision, diagnostics="collision"),
    )
    dynamic = combine_dynamic_terms(KineticTermResult(rhs=induction, diagnostics="induction"))

    full = combine_full_kinetic_terms(pre, dynamic)

    np.testing.assert_allclose(full.total, static + collision + induction)
    assert full.static is static
    assert full.collision is collision
    assert full.pre_dynamic is pre.pre_dynamic
    assert full.dynamic is induction
    assert isinstance(full.diagnostics, KineticFullDiagnostics)
    assert isinstance(full.diagnostics.pre_dynamic, KineticPreDynamicDiagnostics)
    assert isinstance(full.diagnostics.dynamic, KineticDynamicDiagnostics)
    assert full.diagnostics.pre_dynamic.static == "static"
    assert full.diagnostics.pre_dynamic.collision == "collision"
    assert full.diagnostics.dynamic.induction == "induction"


def test_build_pre_dynamic_kinetic_rhs_matches_manual_composition() -> None:
    import jax.numpy as jnp

    distribution = jnp.arange(2 * 1 * 2 * 4 * 1, dtype=jnp.float32).reshape((2, 1, 2, 4, 1))
    static_inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "vp": jnp.linspace(-1.0, 1.0, 4),
            "vp_advection": 0.25,
        },
    )
    collision_inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "target": jnp.ones_like(distribution) * 2.0,
            "nu": jnp.ones_like(distribution) * 0.5,
        },
    )
    static_plan = StaticVlasovPlan(include_vp_advection=True)
    collision_plan = CollisionPlan(target_name="target", frequency_name="nu")

    built = build_pre_dynamic_kinetic_rhs(
        static_inputs,
        collision_inputs,
        static_plan=static_plan,
        collision_plan=collision_plan,
    )
    manual = combine_pre_dynamic_terms(
        build_static_vlasov_rhs(static_inputs, plan=static_plan),
        build_collision_rhs(collision_inputs, plan=collision_plan),
    )

    np.testing.assert_allclose(np.asarray(built.pre_dynamic), np.asarray(manual.pre_dynamic))
    assert isinstance(built.diagnostics, KineticPreDynamicDiagnostics)
    assert built.diagnostics.static.subterms.names == ("vp_advection",)
    assert built.diagnostics.collision.subterms.names == ("relaxation",)


def test_build_dynamic_kinetic_rhs_matches_manual_composition() -> None:
    import jax.numpy as jnp

    distribution = jnp.ones((2, 1, 3, 4, 1))
    inputs = KineticTermInputs(
        distribution=distribution,
        fields={"parallel_e": jnp.arange(2 * 3, dtype=jnp.float32).reshape((2, 3))},
        static_arrays={"coef": jnp.ones_like(distribution) * 0.25},
    )
    plan = InductionPlan(field_name="parallel_e", coefficient_name="coef")

    built = build_dynamic_kinetic_rhs(inputs, induction_plan=plan)
    manual = combine_dynamic_terms(build_induction_rhs(inputs, plan=plan))

    np.testing.assert_allclose(np.asarray(built.dynamic), np.asarray(manual.dynamic))
    assert isinstance(built.diagnostics, KineticDynamicDiagnostics)
    assert built.diagnostics.induction.subterms.names == ("epar",)
    assert built.diagnostics.induction.field_name == "parallel_e"


def test_build_full_kinetic_rhs_matches_manual_composition() -> None:
    import jax.numpy as jnp

    distribution = jnp.arange(2 * 1 * 2 * 4 * 1, dtype=jnp.float32).reshape((2, 1, 2, 4, 1))
    static_inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "vp": jnp.linspace(-1.0, 1.0, 4),
            "vp_advection": 0.25,
        },
    )
    collision_inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "target": jnp.ones_like(distribution) * 2.0,
            "nu": jnp.ones_like(distribution) * 0.5,
        },
    )
    induction_inputs = KineticTermInputs(
        distribution=distribution,
        fields={"epar": jnp.ones((2, 2)) * 0.75},
        static_arrays={"epar_coefficient": jnp.ones_like(distribution) * -0.25},
    )
    static_plan = StaticVlasovPlan(include_vp_advection=True)
    collision_plan = CollisionPlan(target_name="target", frequency_name="nu")
    induction_plan = InductionPlan()

    built = build_full_kinetic_rhs(
        static_inputs,
        collision_inputs,
        induction_inputs,
        static_plan=static_plan,
        collision_plan=collision_plan,
        induction_plan=induction_plan,
    )
    manual = combine_full_kinetic_terms(
        build_pre_dynamic_kinetic_rhs(
            static_inputs,
            collision_inputs,
            static_plan=static_plan,
            collision_plan=collision_plan,
        ),
        build_dynamic_kinetic_rhs(induction_inputs, induction_plan=induction_plan),
    )

    np.testing.assert_allclose(np.asarray(built.total), np.asarray(manual.total))
    assert isinstance(built.diagnostics, KineticFullDiagnostics)
    assert built.diagnostics.pre_dynamic.static.subterms.names == ("vp_advection",)
    assert built.diagnostics.pre_dynamic.collision.subterms.names == ("relaxation",)
    assert built.diagnostics.dynamic.induction.subterms.names == ("epar",)


def test_kinetic_term_placeholders_declare_boundaries() -> None:
    assert STATIC_VLASOV_TERM.required_fields == ("phi", "apar", "bpar")
    assert "stencils" in STATIC_VLASOV_TERM.math_ops
    assert COLLISION_TERM.required_fields == ()
    assert "quadrature" in COLLISION_TERM.math_ops
    assert INDUCTION_TERM.required_fields == ("epar",)
    assert INDUCTION_TERM.math_ops == ("stencils",)
