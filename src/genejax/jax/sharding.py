"""Systematic JAX sharding layout descriptions.

The public runtime sharding axes are ``phi``, ``sp``, ``vp``, and ``mu`` for
the kinetic distribution ``f(phi, sp, mesh, vp, mu)``.  The mesh/RZ dimension is
not a public sharding axis in this runtime layer; field arrays remain
``field(phi, mesh)`` with only the phi dimension partitioned today.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

KINETIC_AXIS_NAMES = ("phi", "sp", "vp", "mu")
FIELD_AXIS_NAMES = ("phi", "mesh")
UNSUPPORTED_RUNTIME_AXES: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuntimeShardingConfig:
    """Logical process grid for ``f(phi, sp, mesh, vp, mu)``.

    The flattened mesh/RZ axis is intentionally not part of this public config.
    It stays local for both kinetic and field arrays until a separate mesh
    decomposition design exists.
    """

    phi: int = 1
    sp: int = 1
    vp: int = 1
    mu: int = 1

    def __post_init__(self) -> None:
        for axis, value in zip(KINETIC_AXIS_NAMES, self.shape, strict=True):
            if int(value) <= 0:
                raise ValueError(f"sharding axis {axis!r} must be positive; got {value}")

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (int(self.phi), int(self.sp), int(self.vp), int(self.mu))

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def active_axes(self) -> tuple[str, ...]:
        return tuple(axis for axis, value in zip(KINETIC_AXIS_NAMES, self.shape, strict=True) if int(value) > 1)

    @property
    def field(self) -> FieldShardingConfig:
        return FieldShardingConfig(phi=int(self.phi))

    @property
    def unsupported_runtime_axes(self) -> tuple[str, ...]:
        return tuple(axis for axis in UNSUPPORTED_RUNTIME_AXES if int(getattr(self, axis)) != 1)

    @classmethod
    def from_parallelization(cls, parallel: Any) -> RuntimeShardingConfig:
        return cls(
            phi=int(parallel.n_procs_phi),
            sp=int(parallel.n_procs_sp),
            vp=int(parallel.n_procs_vp),
            mu=int(parallel.n_procs_mu),
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> RuntimeShardingConfig:
        return cls(
            phi=int(value.get("n_procs_phi", value.get("phi", 1))),
            sp=int(value.get("n_procs_sp", value.get("sp", 1))),
            vp=int(value.get("n_procs_vp", value.get("vp", 1))),
            mu=int(value.get("n_procs_mu", value.get("mu", 1))),
        )

    def require_supported_runtime(self, *, context: str = "JAX sharded runtime") -> None:
        unsupported = self.unsupported_runtime_axes
        if unsupported:
            details = ", ".join(f"{axis}={getattr(self, axis)}" for axis in unsupported)
            raise ValueError(
                f"{context} currently supports phi/sp/vp/mu sharding only; "
                f"unsupported axes active: {details}. "
                "All public kinetic axes are represented in the runtime layout API."
            )

    def to_parallelization_dict(self) -> dict[str, int]:
        return {
            "n_procs_phi": int(self.phi),
            "n_procs_sp": int(self.sp),
            "n_procs_vp": int(self.vp),
            "n_procs_mu": int(self.mu),
            "size": int(self.size),
        }


@dataclass(frozen=True)
class FieldShardingConfig:
    """Logical process grid for field/operator arrays ``field(phi, mesh)``."""

    phi: int = 1
    mesh: int = 1

    def __post_init__(self) -> None:
        for axis, value in zip(FIELD_AXIS_NAMES, self.shape, strict=True):
            if int(value) <= 0:
                raise ValueError(f"field sharding axis {axis!r} must be positive; got {value}")

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.phi), int(self.mesh))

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

    kinetic: RuntimeShardingConfig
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

    return P("phi", "sp", None, "vp", "mu")


def field_partition_spec():
    from jax.sharding import PartitionSpec as P

    return P("phi", None)


def make_runtime_layout(config: RuntimeShardingConfig, mesh: Any) -> RuntimeLayout:
    """Build a runtime layout object from a sharding config and JAX mesh."""

    return RuntimeLayout(
        kinetic=config,
        field=config.field,
        mesh=mesh,
        f_spec=kinetic_f_partition_spec(),
        field_spec=field_partition_spec(),
    )


def sharding_report(config: RuntimeShardingConfig) -> dict[str, Any]:
    field = config.field
    return {
        "schema": "genejax.jax.sharding.runtime_layout.v1",
        "kinetic_axes": list(KINETIC_AXIS_NAMES),
        "kinetic_shape": list(config.shape),
        "kinetic_active_axes": list(config.active_axes),
        "field_axes": list(FIELD_AXIS_NAMES),
        "field_shape": list(field.shape),
        "field_active_axes": list(field.active_axes),
        "supported_runtime_axes": ["phi", "sp", "vp", "mu"],
        "placeholder_axes": list(UNSUPPORTED_RUNTIME_AXES),
        "f_partition_spec": ["phi", "sp", None, "vp", "mu"],
        "field_partition_spec": ["phi", None],
    }


# Backwards-compatible name used by older tests/tools.
KineticShardingConfig = RuntimeShardingConfig
