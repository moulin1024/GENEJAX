"""Backend-neutral sharding contracts."""

from genejax.sharding.applied import AppliedCommunicationContext
from genejax.sharding.context import RuntimeShardContext
from genejax.sharding.layout import (
    make_sharded_array_spec,
    single_process_layout,
)
from genejax.sharding.requirements import (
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
from genejax.sharding.resolve import ProcessInfo, resolve_sharding_layout
from genejax.sharding.spec import AxisShardingSpec, ShardingSpec
from genejax.sharding.types import (
    AxisPartition,
    ShardedArraySpec,
    ShardingLayout,
)
from genejax.sharding.views import ArrayStorage, LocalArrayView, make_local_array_view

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
