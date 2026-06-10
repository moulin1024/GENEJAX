"""Backend-neutral sharding contracts."""

from genejax_refactor.sharding.applied import AppliedCommunicationContext
from genejax_refactor.sharding.context import RuntimeShardContext
from genejax_refactor.sharding.layout import (
    make_sharded_array_spec,
    single_process_layout,
)
from genejax_refactor.sharding.requirements import (
    CommunicationPlan,
    CommunicationRequirement,
    GatherRequirement,
    HaloRequirement,
    ReductionRequirement,
    combine_requirements,
    requires_gather,
    requires_halo,
    requires_reduction,
)
from genejax_refactor.sharding.resolve import ProcessInfo, resolve_sharding_layout
from genejax_refactor.sharding.spec import AxisShardingSpec, ShardingSpec
from genejax_refactor.sharding.types import (
    AxisPartition,
    ShardedArraySpec,
    ShardingLayout,
)
from genejax_refactor.sharding.views import ArrayStorage, LocalArrayView, make_local_array_view

__all__ = [
    "AxisPartition",
    "AxisShardingSpec",
    "AppliedCommunicationContext",
    "ArrayStorage",
    "CommunicationPlan",
    "CommunicationRequirement",
    "GatherRequirement",
    "HaloRequirement",
    "LocalArrayView",
    "ProcessInfo",
    "ReductionRequirement",
    "RuntimeShardContext",
    "ShardedArraySpec",
    "ShardingSpec",
    "ShardingLayout",
    "combine_requirements",
    "make_local_array_view",
    "make_sharded_array_spec",
    "requires_gather",
    "requires_halo",
    "requires_reduction",
    "resolve_sharding_layout",
    "single_process_layout",
]
