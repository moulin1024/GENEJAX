"""Static model records for stage input construction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from genejax.model.sources import PrescribedSources
from genejax.sharding import ShardingLayout, ShardingSpec


@dataclass(frozen=True)
class StaticModel:
    """Immutable inputs reused across timestep stages.

    The fields are intentionally opaque at this layer. Concrete packages own
    the records they store here; `model` only names their ownership slots.
    """

    case: Any | None = None
    mesh: Any | None = None
    geometry: Any | None = None
    velocity_grid: Any | None = None
    species: Any | None = None
    sharding_spec: ShardingSpec | None = None
    sharding_layout: ShardingLayout | None = None
    kinetic_static_arrays: Mapping[str, Any] = field(default_factory=dict)
    ohm_arrays: Mapping[str, Any] = field(default_factory=dict)
    field_inputs_static: Any | None = None
    field_static: Any | None = None
    field_caches: Any | None = None
    field_solver_placement: Any | None = None
    prescribed_sources: PrescribedSources | None = None
    plans: Mapping[str, Any] = field(default_factory=dict)
    policies: Mapping[str, Any] = field(default_factory=dict)
    metadata: tuple[tuple[str, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'policies', _freeze_policy(self.policies))


def _freeze_policy(value):
    if callable(value):
        raise TypeError('Model policies cannot contain executable callables')
    if isinstance(value, Mapping):
        from genejax.model.policies import FieldPolicy
        if isinstance(value, FieldPolicy):
            _freeze_policy(value.policy)
            return value
        return MappingProxyType({key: _freeze_policy(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_policy(item) for item in value)
    return value
