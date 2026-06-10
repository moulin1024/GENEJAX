"""Build timestep stage inputs from model/state context records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from genejax_refactor.kinetic import KineticTermInputs
from genejax_refactor.model import StageContext
from genejax_refactor.sharding import (
    AppliedCommunicationContext,
    CommunicationPlan,
)
from genejax_refactor.timestep.applied_communication import (
    distribution_with_halo,
    fields_with_broadcasts,
    static_arrays_with_reductions,
)
from genejax_refactor.timestep.communication_plan import communication_plan_from_context
from genejax_refactor.timestep.stage import KineticFieldStageInputs


@dataclass(frozen=True)
class StageInputOverlays:
    """Per-stage overrides for state-dependent stage inputs."""

    static_arrays: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    fields: Mapping[str, Any] = field(default_factory=dict)
    communication_plan: CommunicationPlan = CommunicationPlan()
    applied_communication: AppliedCommunicationContext | None = None
    static_vlasov_plan: Any | None = None
    collision_plan: Any | None = None
    induction_plan: Any | None = None


def build_kinetic_field_stage_inputs(
    context: StageContext,
    *,
    overlays: StageInputOverlays | None = None,
) -> KineticFieldStageInputs:
    """Build coupled stage inputs from a static model and dynamic state."""

    overlays = StageInputOverlays() if overlays is None else overlays
    static_model = context.static_model
    state = context.state
    kinetic_arrays = static_model.kinetic_static_arrays
    fields = fields_with_broadcasts(
        _merge_fields(_field_mapping(state.fields), overlays.fields),
        context,
        overlays.applied_communication,
    )
    static_distribution = distribution_with_halo(
        state.distribution,
        context,
        overlays.applied_communication,
    )
    return KineticFieldStageInputs(
        distribution=state.distribution,
        static_inputs=KineticTermInputs(
            distribution=static_distribution,
            fields=fields,
            static_arrays=_static_arrays_for(kinetic_arrays, overlays, "static"),
        ),
        collision_inputs=KineticTermInputs(
            distribution=state.distribution,
            fields=fields,
            static_arrays=_static_arrays_for(kinetic_arrays, overlays, "collision"),
        ),
        induction_inputs=KineticTermInputs(
            distribution=state.distribution,
            fields=fields,
            static_arrays=_static_arrays_for(kinetic_arrays, overlays, "induction"),
        ),
        field_inputs=static_model.field_inputs_static,
        field_static=static_model.field_static,
        field_caches=static_model.field_caches,
        ohm_arrays=static_model.ohm_arrays,
        field_policy=static_model.policies.get("field"),
        field_initial_guess=_field_initial_guess(static_model.policies),
        field_solver_placement=static_model.field_solver_placement,
        sharding_layout=context.sharding_layout,
        shard_context=context.shard_context,
        communication_plan=communication_plan_from_context(
            context,
            overlay_plan=overlays.communication_plan,
            static_vlasov_plan=overlays.static_vlasov_plan,
            collision_plan=overlays.collision_plan,
            induction_plan=overlays.induction_plan,
        ),
        applied_communication=overlays.applied_communication,
    )


def _static_arrays_for(
    kinetic_arrays: Mapping[str, Any],
    overlays: StageInputOverlays,
    key: str,
) -> Mapping[str, Any]:
    overlay = overlays.static_arrays.get(key)
    if overlay is not None:
        if not isinstance(overlay, Mapping):
            raise TypeError(f"overlays.static_arrays[{key!r}] must be a mapping")
        return static_arrays_with_reductions(overlay, overlays.applied_communication)
    value = kinetic_arrays.get(key)
    if value is None:
        return static_arrays_with_reductions(kinetic_arrays, overlays.applied_communication)
    if not isinstance(value, Mapping):
        raise TypeError(f"kinetic_static_arrays[{key!r}] must be a mapping")
    return static_arrays_with_reductions(value, overlays.applied_communication)


def _field_mapping(fields) -> dict[str, Any]:
    return {
        name: value
        for name, value in {
            "phi": fields.phi,
            "apar": fields.apar,
            "bpar": fields.bpar,
            "epar": fields.epar,
        }.items()
        if value is not None
    }


def _merge_fields(fields: dict[str, Any], overlay_fields: Mapping[str, Any]) -> dict[str, Any]:
    if not overlay_fields:
        return fields
    return {**fields, **overlay_fields}


def _field_initial_guess(policies: Mapping[str, Any]):
    return policies.get("field_initial_guess")

