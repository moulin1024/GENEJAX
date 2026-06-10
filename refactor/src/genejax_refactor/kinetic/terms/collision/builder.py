"""Collision RHS builder."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from genejax_refactor.kinetic.terms.collision.contract import (
    CollisionDiagnostics,
    CollisionPlan,
)
from genejax_refactor.kinetic.terms.collision.relaxation import collision_relaxation_rhs
from genejax_refactor.kinetic.types import KineticTermInputs, KineticTermResult


def build_collision_rhs(inputs: KineticTermInputs, *, plan: CollisionPlan | None = None) -> KineticTermResult:
    """Build the currently migrated collision RHS contribution."""

    plan = CollisionPlan.from_inputs(inputs) if plan is None else plan
    rhs = None
    math_ops: list[str] = []

    if inputs.static_arrays.get("production_collision_rhs"):
        kernel = inputs.static_arrays["collision_kernel"]
        distribution = jnp.asarray(inputs.distribution, dtype=jnp.float64)
        collog = inputs.static_arrays.get("collision_collog")
        arrays = inputs.static_arrays["collision_arrays"]
        params = inputs.static_arrays["collision_params"]
        if distribution.ndim == 5:
            if collog is None:
                rhs = jax.vmap(lambda f_plane: kernel(f_plane, None, arrays, params))(distribution)
            else:
                rhs = jax.vmap(lambda f_plane, collog_plane: kernel(f_plane, collog_plane, arrays, params))(
                    distribution,
                    collog,
                )
        else:
            rhs = kernel(distribution, collog, arrays, params)
        math_ops.append("production_bgk_collision_kernel")

    if plan.include_relaxation:
        target = _required_static_array(inputs, plan.target_name)
        frequency = _required_static_array(inputs, plan.frequency_name)
        relaxation_rhs = collision_relaxation_rhs(inputs.distribution, target, frequency)
        rhs = relaxation_rhs if rhs is None else rhs + relaxation_rhs
        math_ops.append("collision_relaxation_rhs")

    if rhs is None:
        raise ValueError("collision plan must enable at least one subterm")

    return KineticTermResult(
        rhs=rhs,
        diagnostics=CollisionDiagnostics(
            subterms=plan.subterms,
            math_ops=tuple(math_ops),
            target_name=plan.target_name,
            frequency_name=plan.frequency_name,
        ),
    )


def _required_static_array(inputs: KineticTermInputs, name: str):
    try:
        return inputs.static_arrays[name]
    except KeyError as exc:
        raise ValueError(f"collision term requires static_arrays[{name!r}]") from exc
