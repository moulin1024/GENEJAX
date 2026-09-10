"""Requested sharding specifications."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AxisShardingSpec:
    """Requested partitioning for one logical axis."""

    axis: str
    parts: int = 1
    halo_width: int = 0

    def __post_init__(self) -> None:
        if self.parts <= 0:
            raise ValueError("axis sharding parts must be positive")
        if self.axis == "species" and self.parts > 2:
            raise ValueError("at most 2 species partitions are supported (ion and electron)")
        if self.halo_width < 0:
            raise ValueError("axis sharding halo_width must be non-negative")


@dataclass(frozen=True)
class ShardingSpec:
    """Requested global sharding plan."""

    axes: tuple[AxisShardingSpec, ...] = ()

    def __post_init__(self) -> None:
        names = [axis.axis for axis in self.axes]
        if len(names) != len(set(names)):
            raise ValueError("axis sharding names must be unique")

    def axis(self, name: str) -> AxisShardingSpec:
        """Return a requested axis spec or a replicated default."""

        for axis in self.axes:
            if axis.axis == name:
                return axis
        return AxisShardingSpec(axis=name)
