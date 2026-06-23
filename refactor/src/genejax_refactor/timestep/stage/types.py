"""Records for one kinetic-field stage evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from genejax_refactor.kinetic import KineticRHSComponents, KineticTermInputs
from genejax_refactor.sharding import (
    AppliedCommunicationContext,
    CommunicationPlan,
    RuntimeShardContext,
    ShardingLayout,
)


@dataclass(frozen=True)
class KineticFieldStageInputs:
    """Inputs required to evaluate one coupled kinetic-field stage."""

    distribution: Any
    static_inputs: KineticTermInputs
    collision_inputs: KineticTermInputs
    induction_inputs: KineticTermInputs
    field_inputs: Any
    field_static: Any
    field_caches: Any
    ohm_arrays: Mapping[str, Any] = field(default_factory=dict)
    field_policy: Any | None = None
    field_initial_guess: Any | None = None
    field_solver_placement: Any | None = None
    sharding_layout: ShardingLayout | None = None
    shard_context: RuntimeShardContext | None = None
    communication_plan: CommunicationPlan = CommunicationPlan()
    applied_communication: AppliedCommunicationContext | None = None


@dataclass(frozen=True)
class KineticFieldStageDiagnostics:
    """Diagnostics retained across one coupled kinetic-field stage."""

    pre_dynamic: Any | None = None
    field_solve: Any | None = None
    field_tolerance: Any | None = None
    dynamic: Any | None = None
    full: Any | None = None
    communication_plan: CommunicationPlan = CommunicationPlan()


@dataclass(frozen=True)
class KineticFieldStageOutputs:
    """Outputs from one coupled kinetic-field stage evaluation."""

    pre_dynamic: KineticRHSComponents
    ohm_inputs: Any
    fields: Any
    dynamic: KineticRHSComponents
    full: KineticRHSComponents
    diagnostics: KineticFieldStageDiagnostics
