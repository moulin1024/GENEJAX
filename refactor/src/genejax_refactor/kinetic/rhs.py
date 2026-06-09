"""Kinetic RHS composition helpers.

These helpers compose already-built terms.  They do not implement static
Vlasov, collision, dynamic induction, sharding, or RK scheduling.
"""

from __future__ import annotations

from genejax_refactor.kinetic.types import (
    KineticDynamicDiagnostics,
    KineticFullDiagnostics,
    KineticPreDynamicDiagnostics,
    KineticRHSComponents,
    KineticTermResult,
)


def combine_pre_dynamic_rhs(static_rhs, collision_rhs) -> KineticRHSComponents:
    """Combine static and collision terms into the pre-dynamic RHS."""

    pre_dynamic = static_rhs + collision_rhs
    return KineticRHSComponents(
        static=static_rhs,
        collision=collision_rhs,
        pre_dynamic=pre_dynamic,
    )


def combine_pre_dynamic_terms(
    static_result: KineticTermResult,
    collision_result: KineticTermResult,
) -> KineticRHSComponents:
    """Combine typed static and collision term results into pre-dynamic RHS."""

    pre_dynamic = static_result.rhs + collision_result.rhs
    return KineticRHSComponents(
        static=static_result.rhs,
        collision=collision_result.rhs,
        pre_dynamic=pre_dynamic,
        diagnostics=KineticPreDynamicDiagnostics(
            static=static_result.diagnostics,
            collision=collision_result.diagnostics,
        ),
    )


def finish_rhs_with_dynamic(pre_dynamic_rhs, dynamic_rhs) -> KineticRHSComponents:
    """Combine pre-dynamic and dynamic terms into the total RHS."""

    return KineticRHSComponents(
        pre_dynamic=pre_dynamic_rhs,
        dynamic=dynamic_rhs,
        total=pre_dynamic_rhs + dynamic_rhs,
    )


def combine_dynamic_terms(induction_result: KineticTermResult) -> KineticRHSComponents:
    """Combine typed dynamic term results into dynamic RHS."""

    return KineticRHSComponents(
        dynamic=induction_result.rhs,
        diagnostics=KineticDynamicDiagnostics(induction=induction_result.diagnostics),
    )


def combine_full_kinetic_terms(
    pre_dynamic: KineticRHSComponents,
    dynamic: KineticRHSComponents,
) -> KineticRHSComponents:
    """Combine typed pre-dynamic and dynamic components into total RHS."""

    return KineticRHSComponents(
        static=pre_dynamic.static,
        collision=pre_dynamic.collision,
        pre_dynamic=pre_dynamic.pre_dynamic,
        dynamic=dynamic.dynamic,
        total=pre_dynamic.pre_dynamic + dynamic.dynamic,
        diagnostics=KineticFullDiagnostics(
            pre_dynamic=pre_dynamic.diagnostics,
            dynamic=dynamic.diagnostics,
        ),
    )
