from __future__ import annotations

import pytest

from genejax_refactor.backend import (
    BackendCapabilities,
    build_executable_stage,
    jax_backend_capabilities,
    lower_communication_plan,
    lower_dynamic_state,
    lower_runtime_plan,
)
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan, prepare_runtime_plan
from genejax_refactor.sharding import (
    CommunicationPlan,
    requires_gather,
    requires_halo,
    requires_reduction,
    single_process_layout,
)
from genejax_refactor.state import StateAllocationSpec, StateAxes, allocate_dynamic_state


def test_lower_dynamic_state_preserves_view_shapes_and_storage() -> None:
    layout = single_process_layout(
        {
            "phi": 4,
            "species": 1,
            "mesh": 8,
            "v_parallel": 2,
            "mu": 1,
        }
    )
    state = allocate_dynamic_state(layout)

    lowered = lower_dynamic_state(state)

    assert lowered.layout is layout
    assert lowered.distribution.storage == "local"
    assert lowered.distribution.local_shape == (4, 1, 8, 2, 1)
    assert lowered.fields[0][0] == "phi"
    assert lowered.fields[0][1].storage == "global"
    assert lowered.fields[0][1].global_shape == (4, 8)


def test_lower_runtime_plan_carries_backend_and_layout() -> None:
    plan = prepare_runtime_plan(
        RuntimePlan(static_model=StaticModel(), dt=0.25),
        {"phi": 4},
    )

    lowered = lower_runtime_plan(plan)

    assert lowered.backend == "fake"
    assert lowered.capabilities.kind == "fake"
    assert lowered.layout is plan.sharding_layout


def test_lower_communication_plan_maps_requirements_to_actions() -> None:
    actions = lower_communication_plan(
        CommunicationPlan(
            (
                requires_halo("phi", 2, boundary="periodic"),
                requires_reduction("species", operation="sum"),
                requires_gather("phi", target="all"),
            )
        )
    )

    assert [action.kind for action in actions] == ["halo_exchange", "reduction", "gather"]
    assert actions[0].payload == (("width", 2), ("boundary", "periodic"))
    assert actions[1].payload == (("operation", "sum"),)
    assert actions[2].payload == (("target", "all"),)


def test_build_executable_stage_requires_validation_and_can_defer_comm_support() -> None:
    layout = single_process_layout({"phi": 4})
    state = allocate_dynamic_state(
        layout,
        spec=StateAllocationSpec(axes=StateAxes(distribution=("phi",), fields=("phi",))),
    )
    plan = lower_runtime_plan(
        prepare_runtime_plan(RuntimePlan(static_model=StaticModel(), dt=0.25), {"phi": 4})
    )
    lowered_state = lower_dynamic_state(state)
    actions = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))

    with pytest.raises(ValueError, match="validated"):
        build_executable_stage("stage", plan, lowered_state, actions)

    executable = build_executable_stage("stage", plan, lowered_state, actions, validated=True)

    assert executable.validated is True
    assert executable.communication_actions == actions
    assert executable.run() is lowered_state


def test_build_executable_stage_can_enforce_backend_capabilities() -> None:
    layout = single_process_layout({"phi": 4})
    state = allocate_dynamic_state(
        layout,
        spec=StateAllocationSpec(axes=StateAxes(distribution=("phi",), fields=("phi",))),
    )
    plan = lower_runtime_plan(
        prepare_runtime_plan(RuntimePlan(static_model=StaticModel(), dt=0.25), {"phi": 4}),
        capabilities=BackendCapabilities(supports_gather=False),
    )
    actions = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))

    with pytest.raises(ValueError, match="gather"):
        build_executable_stage(
            "stage",
            plan,
            lower_dynamic_state(state),
            actions,
            validated=True,
            allow_pending_communication=False,
        )


def test_jax_backend_prototype_enables_data_movement_actions() -> None:
    capabilities = jax_backend_capabilities()

    assert capabilities.kind == "jax"
    assert capabilities.supports_local_arrays is True
    assert capabilities.supports_backend_arrays is True
    assert capabilities.supports_halo_exchange is True
    assert capabilities.supports_reduction is True
    assert capabilities.supports_gather is True
