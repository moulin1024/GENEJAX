"""Optional external source injection for timestep runners."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import jax.numpy as jnp

from genejax_refactor.field_solver.inputs import MaxwellFieldInputs, OhmInputs


@dataclass(frozen=True)
class StageSourceContext:
    """Context passed to an external source provider."""

    plan: Any
    base_state: Any
    stage_state: Any
    stage_time: float
    stage_index: int
    is_endpoint: bool = False


@dataclass(frozen=True)
class ExternalStageSources:
    """External source terms for one RK stage or endpoint field refresh."""

    maxwell: MaxwellFieldInputs | None = None
    ohm: OhmInputs | None = None
    kinetic: Any | None = None


StageSourceProvider = Callable[[StageSourceContext], ExternalStageSources | None]


def stage_sources_for_plan(
    plan,
    *,
    base_state,
    stage_state,
    stage_time: float,
    stage_index: int,
    is_endpoint: bool = False,
) -> ExternalStageSources:
    """Return external sources for this stage, if the runtime plan provides any."""

    provider = getattr(plan, "stage_source_provider", None)
    if provider is None:
        return ExternalStageSources()
    sources = provider(
        StageSourceContext(
            plan=plan,
            base_state=base_state,
            stage_state=stage_state,
            stage_time=float(stage_time),
            stage_index=int(stage_index),
            is_endpoint=bool(is_endpoint),
        )
    )
    if sources is None:
        return ExternalStageSources()
    if not isinstance(sources, ExternalStageSources):
        raise TypeError("stage_source_provider must return ExternalStageSources or None")
    return sources


def add_external_maxwell_source(field_inputs: MaxwellFieldInputs, source: MaxwellFieldInputs | None):
    """Add external Maxwell RHS sources to already-built field inputs."""

    if source is None:
        return field_inputs
    return MaxwellFieldInputs(
        co_qn=field_inputs.co_qn,
        b_qn=jnp.asarray(field_inputs.b_qn, dtype=jnp.float64)
        + jnp.asarray(source.b_qn, dtype=jnp.float64),
        b_amps_law=jnp.asarray(field_inputs.b_amps_law, dtype=jnp.float64)
        + jnp.asarray(source.b_amps_law, dtype=jnp.float64),
        b_bpar=jnp.asarray(field_inputs.b_bpar, dtype=jnp.float64)
        + jnp.asarray(source.b_bpar, dtype=jnp.float64),
    )


def add_external_kinetic_source(derivative, source):
    """Add an external kinetic RHS source to a stage derivative."""

    if source is None:
        return derivative
    return jnp.asarray(derivative, dtype=jnp.float64) + jnp.asarray(source, dtype=jnp.float64)


def add_external_ohm_source(ohm_inputs: OhmInputs, source: OhmInputs | None):
    """Add an external Ohm RHS source while preserving the Ohm operator lambda."""

    if source is None:
        return ohm_inputs
    return OhmInputs(
        lambda_ohm=ohm_inputs.lambda_ohm,
        b_ohm=jnp.asarray(ohm_inputs.b_ohm, dtype=jnp.float64)
        + jnp.asarray(source.b_ohm, dtype=jnp.float64),
    )


def add_external_kinetic_source_to_outputs(outputs, source):
    """Return stage outputs with the external kinetic source included in full.total."""

    if source is None:
        return outputs
    return replace(
        outputs,
        full=replace(
            outputs.full,
            total=add_external_kinetic_source(outputs.full.total, source),
        ),
    )


__all__ = [
    "ExternalStageSources",
    "StageSourceContext",
    "StageSourceProvider",
    "add_external_kinetic_source",
    "add_external_kinetic_source_to_outputs",
    "add_external_maxwell_source",
    "add_external_ohm_source",
    "stage_sources_for_plan",
]
