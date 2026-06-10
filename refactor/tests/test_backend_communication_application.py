from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from genejax_refactor.backend import (
    LocalCommunicationError,
    apply_communication_results,
    lower_communication_plan,
)
from genejax_refactor.backend.adapter import CommunicationAdapterResult
from genejax_refactor.backend.types import LoweredArray
from genejax_refactor.model import StageContext, StaticModel
from genejax_refactor.sharding import (
    AppliedCommunicationContext,
    AxisPartition,
    CommunicationPlan,
    ShardingLayout,
    requires_gather,
    requires_halo,
    requires_reduction,
)
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


def test_apply_communication_results_builds_stage_context() -> None:
    halo, reduction, gather = lower_communication_plan(
        CommunicationPlan(
            (
                requires_halo("phi", 1, boundary="none"),
                requires_reduction("phi", operation="sum"),
                requires_gather("phi"),
            )
        )
    )
    halo_output = ((0, _array("distribution", np.arange(5), storage="local")),)
    reduced = _array("distribution", np.asarray(28), axis_names=(), global_shape=())
    gathered = _array("distribution", np.arange(8), storage="global")

    applied = apply_communication_results(
        (
            CommunicationAdapterResult(halo, output=halo_output, output_storage="local"),
            CommunicationAdapterResult(reduction, output=reduced, output_storage="global"),
            CommunicationAdapterResult(gather, output=gathered, output_storage="global"),
        ),
        required_actions=(halo, reduction, gather),
    )

    assert isinstance(applied, AppliedCommunicationContext)
    assert applied.halo_distribution_by_rank == halo_output
    assert applied.reduction("phi:sum") is reduced
    assert applied.field_solver_input is gathered


def test_apply_communication_results_rejects_missing_required_action() -> None:
    (gather,) = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))

    with pytest.raises(LocalCommunicationError, match="missing required"):
        apply_communication_results((), required_actions=(gather,))


def test_stage_inputs_can_carry_applied_communication_without_mutating_state() -> None:
    layout = ShardingLayout((AxisPartition("phi", 8, 0, 4),), process_index=0, process_count=2)
    original_distribution = np.arange(4)
    state = DynamicState(
        time=0.0,
        step=0,
        distribution=original_distribution,
        sharding_layout=layout,
    )
    applied = AppliedCommunicationContext(
        halo_distribution_by_rank=((0, _array("distribution", np.arange(5), storage="local")),),
    )

    inputs = build_kinetic_field_stage_inputs(
        StageContext(StaticModel(), state, stage_time=0.0, stage_index=1),
        overlays=StageInputOverlays(applied_communication=applied),
    )

    assert inputs.applied_communication is applied
    np.testing.assert_array_equal(state.distribution, original_distribution)


def _array(
    name: str,
    payload,
    *,
    storage: str = "global",
    axis_names: tuple[str, ...] = ("phi",),
    global_shape: tuple[int, ...] = (8,),
) -> LoweredArray:
    payload = np.asarray(payload)
    return LoweredArray(
        name=name,
        storage=storage,
        axis_names=axis_names,
        global_shape=global_shape,
        local_shape=tuple(payload.shape),
        payload=payload,
        layout=SimpleNamespace(process_index=0),
    )
