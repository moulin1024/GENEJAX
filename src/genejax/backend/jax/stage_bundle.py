"""Concrete JAX LoweredStageBundle binding operators, tiles, field bridge, and register."""

from __future__ import annotations

from typing import Any

import jax

from genejax.backend.jax.field_bridge import JaxFieldBridge
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.backend.jax.residual_register import build_residual_register
from genejax.model.policies import ExecutionPolicies, resolve_execution_policies
from genejax.operators.gyrokinetic import GyrokineticRhsOperator, build_gyrokinetic_rhs_operator
from genejax.state import FieldState

HALF_STEP_WEIGHTS = (-5 / 16, 21 / 16, -35 / 16, 35 / 16)
ENDPOINT_WEIGHTS = (-1.0, 4.0, -6.0, 4.0)


@jax.jit
def _extrapolate(weights, *values):
    return sum(weight * value for weight, value in zip(weights, values, strict=True))


def predict_fields(history, weights):
    """Cubic extrapolation of the solved electromagnetic endpoint history."""
    return FieldState(
        **{
            name: _extrapolate(weights, *(getattr(fields, name) for fields in history))
            for name in ("phi", "apar", "bpar", "epar")
        }
    )


@jax.jit
def _predict_pair_arrays(history):
    return tuple(
        tuple(_extrapolate(weights, *values) for values in zip(*history, strict=True))
        for weights in (HALF_STEP_WEIGHTS, ENDPOINT_WEIGHTS)
    )


def predict_field_pair(history):
    """Submit both field-only predictions together, without packing copies."""
    names = ("phi", "apar", "bpar", "epar")
    arrays = tuple(tuple(getattr(fields, name) for name in names) for fields in history)
    return tuple(
        FieldState(**dict(zip(names, values, strict=True)))
        for values in _predict_pair_arrays(arrays)
    )


def _cached_rk4_update(original: Any, rhs: Any, weight: float, scale: float):
    return original + weight * rhs, original + scale * rhs


@jax.jit
def _forced_rk4_advance(original: Any, accumulated: Any, rhs: Any, weight: float, scale: float):
    return accumulated + weight * rhs, original + scale * rhs


@jax.jit
def _forced_rk4_final(accumulated: Any, rhs: Any, weight: float):
    return accumulated + weight * rhs


# Cache storage transfers to an output buffer on consumption.
cached_rk4_update = jax.jit(_cached_rk4_update, donate_argnums=(1,))


class JaxLoweredStageBundle:
    """JAX concrete target of ``Pi_Lambda`` for gyrokinetic bounded/minimum-memory stages."""

    def __init__(
        self,
        *,
        operator: GyrokineticRhsOperator,
        static_model: Any,
        tiles: Any,
        field_bridge: JaxFieldBridge,
        policies: ExecutionPolicies,
        residual_register: Any | None = None,
    ) -> None:
        self._operator = operator
        self.static_model = static_model
        self.tiles = tiles
        self._field_bridge = field_bridge
        self.policies = policies
        self._residual_register = residual_register

    @property
    def operator(self) -> GyrokineticRhsOperator:
        return self._operator

    @property
    def field_bridge(self) -> JaxFieldBridge:
        return self._field_bridge

    @property
    def residual_register(self) -> Any | None:
        return self._residual_register

    @property
    def owner(self) -> Any:
        return self._field_bridge.owner

    @property
    def source_bpar_mode(self) -> bool:
        return self.static_model.policies["field"]["policy"].bpar_mode == "source"

    @property
    def has_prescribed_sources(self) -> bool:
        return self.static_model.prescribed_sources is not None

    def set_stage_time(self, stage_time: float) -> None:
        self._field_bridge.set_stage_time(stage_time)

    def log_for(self, distribution: Any) -> Any:
        return self.tiles.log_for(distribution)

    def place_fields(self, fields: FieldState) -> FieldState:
        return self._field_bridge.place_fields(fields)

    def solve_maxwell(self, distribution: Any, fields: FieldState) -> tuple[FieldState, Any]:
        return self._field_bridge.solve_maxwell(distribution, fields)

    def solve_ohm(
        self,
        distribution: Any,
        fields: FieldState,
        log: Any,
        *,
        retain_endpoint_rhs: bool = False,
    ) -> tuple[FieldState, Any, Any | None]:
        return self._field_bridge.solve_ohm(
            distribution,
            fields,
            log,
            retain_endpoint_rhs=retain_endpoint_rhs,
        )

    def source_bpar(self, distribution: Any, fields: FieldState) -> FieldState:
        return self._field_bridge.source_bpar(distribution, fields)

    def rk4_first(
        self,
        original: Any,
        stage_args: tuple[Any, ...],
        weight_dt: float,
        scale_dt: float,
    ) -> tuple[Any, Any]:
        if self.has_prescribed_sources:
            return cached_rk4_update(original, self._field_bridge.pop_forced_rhs(), weight_dt, scale_dt)
        return self.tiles.first(original, *stage_args, weight_dt, scale_dt)

    def rk4_cached_first(
        self,
        original: Any,
        cached_rhs: Any,
        weight_dt: float,
        scale_dt: float,
    ) -> tuple[Any, Any]:
        return cached_rk4_update(original, cached_rhs, weight_dt, scale_dt)

    def rk4_advance(
        self,
        original: Any,
        accumulated: Any,
        stage: Any,
        stage_args: tuple[Any, ...],
        weight_dt: float,
        scale_dt: float,
    ) -> tuple[Any, Any]:
        if self.has_prescribed_sources:
            return _forced_rk4_advance(
                original, accumulated, self._field_bridge.pop_forced_rhs(), weight_dt, scale_dt
            )
        return self.tiles.advance(original, accumulated, stage, *stage_args, weight_dt, scale_dt)

    def rk4_final(
        self,
        stage: Any,
        accumulated: Any,
        stage_args: tuple[Any, ...],
        weight_dt: float,
    ) -> Any:
        if self.has_prescribed_sources:
            return _forced_rk4_final(accumulated, self._field_bridge.pop_forced_rhs(), weight_dt)
        return self.tiles.final(stage, accumulated, *stage_args, weight_dt)

    def synchronize(self, values: Any) -> None:
        jax.block_until_ready(values)


def lower_gyrokinetic_stage_bundle(
    model: Any,
    *,
    resources: Any,
    layout: Any = None,
    cached_collog: Any = None,
    minimum_memory: bool = False,
    policies: ExecutionPolicies | None = None,
    residual_storage: str | None = None,
) -> JaxLoweredStageBundle:
    """Lower the gyrokinetic RHS operator, layout, and policies into a JAX stage bundle."""

    resolved = resolve_execution_policies(policies, model=model)
    operator = build_gyrokinetic_rhs_operator(
        model,
        parallel_stencil=resolved.physics.parallel_stencil,
    )
    rz_sharded = layout is not None and "rz" in layout.mesh.shape
    if rz_sharded:
        from genejax.backend.jax.rz_tiles import RZTileKernels

        tiles = RZTileKernels(
            model,
            layout=layout,
            cached_collog=cached_collog,
            minimum_memory=minimum_memory,
            policies=resolved,
        )
    else:
        tiles = OwnedTileKernels(
            model,
            layout=layout,
            cached_collog=cached_collog,
            minimum_memory=minimum_memory,
            policies=resolved,
        )
    field_bridge = JaxFieldBridge(
        model,
        tiles=tiles,
        resources=resources,
        layout=layout,
        policies=resolved,
        minimum_memory=minimum_memory,
    )
    residual_register = None
    if residual_storage is not None:
        residual_register = build_residual_register(tiles, storage=residual_storage)
    return JaxLoweredStageBundle(
        operator=operator,
        static_model=model,
        tiles=tiles,
        field_bridge=field_bridge,
        policies=resolved,
        residual_register=residual_register,
    )
