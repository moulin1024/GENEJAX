"""Backend lowering boundaries."""

from genejax_refactor.backend.adapter import (
    CommunicationAdapter,
    CommunicationAdapterResult,
    FakeCommunicationAdapter,
)
from genejax_refactor.backend.application import apply_communication_results
from genejax_refactor.backend.capabilities import require_action_support, supports_action
from genejax_refactor.backend.communication import lower_communication_plan
from genejax_refactor.backend.errors import (
    BackendAdapterError,
    LocalCommunicationError,
    UnsupportedCommunicationAction,
)
from genejax_refactor.backend.executable import build_executable_stage
from genejax_refactor.backend.fake_comm import FakeCommunicationExecutor
from genejax_refactor.backend.jax_backend import JaxCommunicationAdapter, jax_backend_capabilities
from genejax_refactor.backend.jax_collectives import (
    jax_broadcast_from_primary,
    jax_process_all_gather_axis_array,
    jax_process_halo_axis_array,
    jax_process_reduce_sum,
)
from genejax_refactor.backend.jax_runner import (
    JaxCommunicationRunResult,
    apply_jax_communication_actions,
    execute_jax_communication_actions,
)
from genejax_refactor.backend.local_adapter import (
    LocalCommunicationAdapter,
    local_backend_capabilities,
)
from genejax_refactor.backend.local_execution import (
    LocalExecutionResult,
    broadcast_to_prepared_ranks,
    gather_prepared_distribution,
    run_local_data_movement,
)
from genejax_refactor.backend.local_harness import (
    broadcast_global_array,
    exchange_halo_rank_arrays,
    gather_rank_arrays,
    reduce_rank_arrays,
)
from genejax_refactor.backend.local_runner import (
    LocalCommunicationRunResult,
    apply_local_communication_actions,
    execute_local_communication_actions,
)
from genejax_refactor.backend.lowering import (
    lower_array_view,
    lower_dynamic_state,
    lower_runtime_plan,
)
from genejax_refactor.backend.placement import BackendPlacement, single_host_backend_placement
from genejax_refactor.backend.scheduler import schedule_communication_actions
from genejax_refactor.backend.types import (
    BackendCapabilities,
    CommunicationSchedule,
    CommunicationScheduleStep,
    CommunicationTrace,
    ExecutableStage,
    LoweredArray,
    LoweredCommunicationAction,
    LoweredRuntimePlan,
    LoweredState,
)

__all__ = [
    "BackendCapabilities",
    "BackendAdapterError",
    "BackendPlacement",
    "CommunicationAdapter",
    "CommunicationAdapterResult",
    "CommunicationSchedule",
    "CommunicationScheduleStep",
    "CommunicationTrace",
    "ExecutableStage",
    "FakeCommunicationAdapter",
    "FakeCommunicationExecutor",
    "JaxCommunicationAdapter",
    "JaxCommunicationRunResult",
    "LocalCommunicationAdapter",
    "LocalCommunicationError",
    "LocalCommunicationRunResult",
    "LocalExecutionResult",
    "LoweredArray",
    "LoweredCommunicationAction",
    "LoweredRuntimePlan",
    "LoweredState",
    "build_executable_stage",
    "apply_communication_results",
    "apply_jax_communication_actions",
    "apply_local_communication_actions",
    "jax_backend_capabilities",
    "jax_broadcast_from_primary",
    "jax_process_all_gather_axis_array",
    "jax_process_halo_axis_array",
    "jax_process_reduce_sum",
    "local_backend_capabilities",
    "broadcast_global_array",
    "exchange_halo_rank_arrays",
    "execute_local_communication_actions",
    "execute_jax_communication_actions",
    "broadcast_to_prepared_ranks",
    "gather_rank_arrays",
    "gather_prepared_distribution",
    "reduce_rank_arrays",
    "lower_array_view",
    "lower_communication_plan",
    "lower_dynamic_state",
    "lower_runtime_plan",
    "require_action_support",
    "run_local_data_movement",
    "schedule_communication_actions",
    "single_host_backend_placement",
    "supports_action",
    "UnsupportedCommunicationAction",
]
