"""Semantic views for local or global array payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from genejax_refactor.sharding.layout import make_sharded_array_spec
from genejax_refactor.sharding.types import ShardedArraySpec, ShardingLayout

ArrayStorage = Literal["local", "global", "backend"]


@dataclass(frozen=True)
class LocalArrayView:
    """Describe the sharding semantics of an array payload."""

    name: str
    array: Any
    spec: ShardedArraySpec
    layout: ShardingLayout
    storage: ArrayStorage = "local"

    def __post_init__(self) -> None:
        if self.storage not in ("local", "global", "backend"):
            raise ValueError("storage must be 'local', 'global', or 'backend'")
        _check_shape(self.array, self.expected_shape)

    @property
    def expected_shape(self) -> tuple[int, ...] | None:
        """Expected array shape for the declared storage mode."""

        if self.storage == "local":
            return self.spec.local_shape
        if self.storage == "global":
            return self.spec.global_shape
        return None


def make_local_array_view(
    name: str,
    array: Any,
    axis_names: tuple[str, ...],
    layout: ShardingLayout,
    *,
    storage: ArrayStorage = "local",
) -> LocalArrayView:
    """Build a semantic view for an array payload."""

    return LocalArrayView(
        name=name,
        array=array,
        spec=make_sharded_array_spec(name, axis_names, layout),
        layout=layout,
        storage=storage,
    )


def _check_shape(array: Any, expected_shape: tuple[int, ...] | None) -> None:
    if expected_shape is None or not hasattr(array, "shape"):
        return
    shape = tuple(array.shape)
    if shape != expected_shape:
        raise ValueError(f"array shape {shape} does not match expected {expected_shape}")
