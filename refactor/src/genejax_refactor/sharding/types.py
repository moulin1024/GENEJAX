"""Backend-neutral sharding data records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AxisPartition:
    """Resolved local range for one global logical axis."""

    name: str
    global_size: int
    local_start: int
    local_end: int
    halo_width: int = 0

    def __post_init__(self) -> None:
        if self.global_size < 0:
            raise ValueError("global_size must be non-negative")
        if self.halo_width < 0:
            raise ValueError("halo_width must be non-negative")
        if not 0 <= self.local_start <= self.local_end <= self.global_size:
            raise ValueError("local range must satisfy 0 <= start <= end <= global_size")

    @property
    def local_size(self) -> int:
        """Number of owned entries on this shard."""

        return self.local_end - self.local_start

    @property
    def halo_start(self) -> int:
        """Inclusive start including halo cells clipped to the global range."""

        return max(0, self.local_start - self.halo_width)

    @property
    def halo_end(self) -> int:
        """Exclusive end including halo cells clipped to the global range."""

        return min(self.global_size, self.local_end + self.halo_width)

    @property
    def halo_size(self) -> int:
        """Number of entries visible to local code including halos."""

        return self.halo_end - self.halo_start

    def summary(self) -> tuple[tuple[str, Any], ...]:
        """Return JSON-friendly metadata for this axis."""

        return (
            ("name", self.name),
            ("global_size", self.global_size),
            ("local_start", self.local_start),
            ("local_end", self.local_end),
            ("halo_width", self.halo_width),
        )


@dataclass(frozen=True)
class ShardingLayout:
    """Resolved backend-neutral layout for one local execution context."""

    axes: tuple[AxisPartition, ...] = ()
    process_index: int = 0
    process_count: int = 1
    metadata: tuple[tuple[str, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.process_count <= 0:
            raise ValueError("process_count must be positive")
        if not 0 <= self.process_index < self.process_count:
            raise ValueError("process_index must satisfy 0 <= index < process_count")
        names = [axis.name for axis in self.axes]
        if len(names) != len(set(names)):
            raise ValueError("axis names must be unique")

    def axis(self, name: str) -> AxisPartition:
        """Return a partition by axis name."""

        for axis in self.axes:
            if axis.name == name:
                return axis
        raise KeyError(name)

    def global_shape(self, axis_names: tuple[str, ...]) -> tuple[int, ...]:
        """Return the global shape for selected axes."""

        return tuple(self.axis(name).global_size for name in axis_names)

    def local_shape(self, axis_names: tuple[str, ...]) -> tuple[int, ...]:
        """Return the owned local shape for selected axes."""

        return tuple(self.axis(name).local_size for name in axis_names)

    def summary(self) -> tuple[tuple[str, Any], ...]:
        """Return JSON-friendly layout metadata."""

        return (
            ("process_index", self.process_index),
            ("process_count", self.process_count),
            ("axes", tuple(axis.summary() for axis in self.axes)),
            *self.metadata,
        )


@dataclass(frozen=True)
class ShardedArraySpec:
    """Shape contract for one logical sharded array."""

    name: str
    axis_names: tuple[str, ...]
    global_shape: tuple[int, ...]
    local_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.axis_names) != len(self.global_shape):
            raise ValueError("axis_names and global_shape must have the same length")
        if len(self.axis_names) != len(self.local_shape):
            raise ValueError("axis_names and local_shape must have the same length")
