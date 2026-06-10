from __future__ import annotations

from dataclasses import replace as dataclass_replace
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from genejax_refactor.backend import (  # noqa: E402
    BackendCapabilities,
    LocalCommunicationError,
    apply_jax_communication_actions,
    execute_jax_communication_actions,
    execute_local_communication_actions,
    lower_communication_plan,
)
from genejax_refactor.backend.types import (  # noqa: E402
    ExecutableStage,
    LoweredArray,
    LoweredRuntimePlan,
    LoweredState,
)
from genejax_refactor.sharding import (  # noqa: E402
    AxisPartition,
    CommunicationPlan,
    ShardingLayout,
    requires_gather,
    requires_halo,
    requires_reduction,
)


def test_jax_runner_matches_local_runner_for_shared_actions() -> None:
    actions = _actions()
    local = execute_local_communication_actions(_prepared_executions("local", actions))
    jax_run = execute_jax_communication_actions(_prepared_executions("backend", actions))

    np.testing.assert_array_equal(
        np.asarray(jax_run.by_kind("gather")[0].output.payload),
        local.by_kind("gather")[0].output.payload,
    )
    np.testing.assert_array_equal(
        np.asarray(jax_run.by_kind("reduction")[0].output.payload),
        local.by_kind("reduction")[0].output.payload,
    )
    np.testing.assert_array_equal(
        np.asarray(dict(jax_run.by_kind("halo_exchange")[0].output)[1].payload),
        dict(local.by_kind("halo_exchange")[0].output)[1].payload,
    )
    assert jax_run.required_actions == local.required_actions


def test_jax_runner_applies_results_to_stage_context() -> None:
    applied = apply_jax_communication_actions(_prepared_executions("backend", _actions()))

    assert applied.field_solver_input.storage == "backend"
    assert applied.field_solver_input.global_shape == (8,)
    assert dict(applied.halo_distribution_by_rank)[0].storage == "backend"
    assert applied.reduction("phi:sum").storage == "backend"


def test_jax_runner_rejects_missing_rank() -> None:
    with pytest.raises(LocalCommunicationError, match="coverage"):
        execute_jax_communication_actions(_prepared_executions("backend", _actions())[:1])


def test_jax_runner_rejects_mismatched_action_sequences() -> None:
    executions = _prepared_executions("backend", _actions())
    mismatched = SimpleNamespace(
        executable=dataclass_replace(executions[1].executable, communication_actions=()),
    )

    with pytest.raises(LocalCommunicationError, match="share communication actions"):
        execute_jax_communication_actions((executions[0], mismatched))


def _actions():
    return lower_communication_plan(
        CommunicationPlan(
            (
                requires_halo("phi", 1, boundary="none"),
                requires_reduction("phi", operation="sum"),
                requires_gather("phi"),
            )
        )
    )


def _prepared_executions(storage: str, actions):
    return tuple(
        SimpleNamespace(
            executable=ExecutableStage(
                name="stage",
                lowered_plan=LoweredRuntimePlan("jax", BackendCapabilities(kind="jax")),
                lowered_state=LoweredState(
                    distribution=LoweredArray(
                        "distribution",
                        storage,
                        ("phi",),
                        (8,),
                        (4,),
                        _payload(storage, start, end),
                        _layout(rank, start, end),
                    ),
                    layout=_layout(rank, start, end),
                ),
                communication_actions=actions,
                validated=True,
            )
        )
        for rank, start, end in ((0, 0, 4), (1, 4, 8))
    )


def _payload(storage: str, start: int, end: int):
    payload = np.arange(start, end)
    if storage == "backend":
        return jax.numpy.asarray(payload)
    return payload


def _layout(rank: int, start: int, end: int) -> ShardingLayout:
    return ShardingLayout(
        axes=(AxisPartition("phi", 8, start, end),),
        process_index=rank,
        process_count=2,
    )
