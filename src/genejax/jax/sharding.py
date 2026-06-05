"""Systematic JAX sharding layout descriptions.

This module separates the kinetic distribution layout from the field/operator
layout.  Today the production runtime only supports phi sharding; the remaining
axes are represented explicitly so unsupported layouts fail before compilation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


KINETIC_AXIS_NAMES = ("phi", "sp", "rz", "vp", "mu")
FIELD_AXIS_NAMES = ("phi", "rz")
UNSUPPORTED_RUNTIME_AXES = ("sp", "rz", "vp", "mu")


@dataclass(frozen=True)
class KineticShardingConfig:
    """Logical process grid for ``f(phi, sp, rz, vp, mu)``.

    ``rz`` currently maps to the single flattened mesh axis in GeneJAX arrays.
    It is kept separate from velocity-space axes so future field solves can use
    ``(phi, rz)`` without being tied to ``sp/vp/mu`` partitioning.
    """

    phi: int = 1
    sp: int = 1
    rz: int = 1
    vp: int = 1
    mu: int = 1

    def __post_init__(self) -> None:
        for axis, value in zip(KINETIC_AXIS_NAMES, self.shape, strict=True):
            if int(value) <= 0:
                raise ValueError(f"sharding axis {axis!r} must be positive; got {value}")

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        return (int(self.phi), int(self.sp), int(self.rz), int(self.vp), int(self.mu))

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def active_axes(self) -> tuple[str, ...]:
        return tuple(axis for axis, value in zip(KINETIC_AXIS_NAMES, self.shape, strict=True) if int(value) > 1)

    @property
    def field(self) -> FieldShardingConfig:
        return FieldShardingConfig(phi=int(self.phi), rz=int(self.rz))

    @property
    def unsupported_runtime_axes(self) -> tuple[str, ...]:
        return tuple(axis for axis in UNSUPPORTED_RUNTIME_AXES if int(getattr(self, axis)) != 1)

    @classmethod
    def from_parallelization(cls, parallel: Any) -> "KineticShardingConfig":
        return cls(
            phi=int(getattr(parallel, "n_procs_phi")),
            sp=int(getattr(parallel, "n_procs_sp")),
            rz=int(getattr(parallel, "n_procs_rz", 1)),
            vp=int(getattr(parallel, "n_procs_vp")),
            mu=int(getattr(parallel, "n_procs_mu")),
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "KineticShardingConfig":
        return cls(
            phi=int(value.get("n_procs_phi", value.get("phi", 1))),
            sp=int(value.get("n_procs_sp", value.get("sp", 1))),
            rz=int(value.get("n_procs_rz", value.get("rz", 1))),
            vp=int(value.get("n_procs_vp", value.get("vp", 1))),
            mu=int(value.get("n_procs_mu", value.get("mu", 1))),
        )

    def require_supported_runtime(self, *, context: str = "JAX sharded runtime") -> None:
        unsupported = self.unsupported_runtime_axes
        if unsupported:
            details = ", ".join(f"{axis}={getattr(self, axis)}" for axis in unsupported)
            raise ValueError(
                f"{context} currently supports phi-only kinetic sharding; "
                f"unsupported placeholder axes are active: {details}. "
                "sp/rz/vp/mu decomposition is represented in the layout API but not implemented yet."
            )

    def to_parallelization_dict(self) -> dict[str, int]:
        return {
            "n_procs_phi": int(self.phi),
            "n_procs_sp": int(self.sp),
            "n_procs_rz": int(self.rz),
            "n_procs_vp": int(self.vp),
            "n_procs_mu": int(self.mu),
            "size": int(self.size),
        }


@dataclass(frozen=True)
class FieldShardingConfig:
    """Logical process grid for field/operator arrays ``field(phi, rz)``."""

    phi: int = 1
    rz: int = 1

    def __post_init__(self) -> None:
        for axis, value in zip(FIELD_AXIS_NAMES, self.shape, strict=True):
            if int(value) <= 0:
                raise ValueError(f"field sharding axis {axis!r} must be positive; got {value}")

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.phi), int(self.rz))

    @property
    def active_axes(self) -> tuple[str, ...]:
        return tuple(axis for axis, value in zip(FIELD_AXIS_NAMES, self.shape, strict=True) if int(value) > 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axes": list(FIELD_AXIS_NAMES),
            "shape": list(self.shape),
            "active_axes": list(self.active_axes),
        }


@dataclass(frozen=True)
class RuntimeLayout:
    """Resolved runtime layout with separate kinetic and field sharding."""

    kinetic: KineticShardingConfig
    field: FieldShardingConfig
    mesh: Any
    f_spec: Any
    field_spec: Any

    @property
    def phi_partitions(self) -> int:
        return int(self.kinetic.phi)

    @property
    def kinetic_active_axes(self) -> tuple[str, ...]:
        return self.kinetic.active_axes

    @property
    def field_active_axes(self) -> tuple[str, ...]:
        return self.field.active_axes

    def report(self) -> dict[str, Any]:
        return sharding_report(self.kinetic)


def kinetic_f_partition_spec():
    from jax.sharding import PartitionSpec as P

    return P("phi", "sp", "rz", "vp", "mu")


def field_partition_spec():
    from jax.sharding import PartitionSpec as P

    return P("phi", "rz")


def make_runtime_layout(config: KineticShardingConfig, mesh: Any) -> RuntimeLayout:
    """Build a runtime layout object from a sharding config and JAX mesh."""

    return RuntimeLayout(
        kinetic=config,
        field=config.field,
        mesh=mesh,
        f_spec=kinetic_f_partition_spec(),
        field_spec=field_partition_spec(),
    )


def sharding_report(config: KineticShardingConfig) -> dict[str, Any]:
    field = config.field
    return {
        "schema": "genejax.jax.sharding.runtime_layout.v1",
        "kinetic_axes": list(KINETIC_AXIS_NAMES),
        "kinetic_shape": list(config.shape),
        "kinetic_active_axes": list(config.active_axes),
        "field_axes": list(FIELD_AXIS_NAMES),
        "field_shape": list(field.shape),
        "field_active_axes": list(field.active_axes),
        "supported_runtime_axes": ["phi"],
        "placeholder_axes": list(UNSUPPORTED_RUNTIME_AXES),
        "f_partition_spec": ["phi", "sp", "rz", "vp", "mu"],
        "field_partition_spec": ["phi", "rz"],
    }

