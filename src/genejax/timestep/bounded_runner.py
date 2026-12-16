"""Memory-first RK4/FERK4 façade over JaxLoweredStageBundle + RK4/FERK4 integrators."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from genejax.backend.jax.field_bridge import (
    unpack_maxwell_diagnostics as _unpack_maxwell_diagnostics,
)
from genejax.backend.jax.field_bridge import (
    unpack_ohm_diagnostics as _unpack_ohm_diagnostics,
)
from genejax.backend.jax.stage_bundle import (
    cached_rk4_update as _cached_update,
)
from genejax.backend.jax.stage_bundle import (
    lower_gyrokinetic_stage_bundle,
    predict_field_pair,
    predict_fields,
)
from genejax.model.policies import ExecutionPolicies, resolve_execution_policies
from genejax.observers import ProfilingObserver, build_timing_observer
from genejax.timestep.integrators import FERK4Integrator, RK4Integrator


def supports_bounded(model: Any, axis: str, *, profile: bool = False) -> bool:
    """Return True when the unified production HYPRE + Pallas/tile runner applies."""
    del profile
    collision = model.kinetic_static_arrays.get("collision", {})
    has_extra_relaxation = bool(
        getattr(model.plans.get("collision"), "include_relaxation", False)
        and not np.all(np.asarray(collision.get("collision_frequency", 0.0)) == 0.0)
    )
    return bool(
        model.policies.get("field", {}).get("solver") == "hypre"
        and axis in {"single", "phi_species"}
        and model.kinetic_static_arrays.get("induction", {}).get("production_dynamic_rhs")
        and getattr(model.plans.get("induction"), "include_epar", False)
        and not has_extra_relaxation
    )


class BoundedRkRunner:
    """Three distribution buffers at internal stages, backed by ``JaxLoweredStageBundle``.

    History contains fields only. With ``cache_endpoint_rhs=False`` (default),
    no RHS survives a stage or timestep. Ohm stages use a moment pass followed
    by recomputation after the field solve.
    """

    def __init__(
        self,
        model: Any,
        *,
        resources: Any,
        layout: Any = None,
        cached_collog: Any = None,
        cache_endpoint_rhs: bool = False,
        minimum_memory: bool = False,
        policies: ExecutionPolicies | None = None,
        residual_storage: str | None = None,
        profile: bool = False,
        bundle: Any | None = None,
    ) -> None:
        if minimum_memory and cache_endpoint_rhs:
            raise ValueError("minimum memory mode cannot retain endpoint RHS")
        resolved = resolve_execution_policies(policies, model=model)
        self.policies = resolved
        self.minimum_memory = minimum_memory
        self.static_model = model
        self.cached_collog = cached_collog
        self.resources = resources
        self.layout = layout
        self.cache_endpoint_rhs = cache_endpoint_rhs

        if bundle is not None:
            self.bundle = bundle
            if cached_collog is not None:
                self.bundle.tiles.set_cached_collog(cached_collog)
            if residual_storage is not None and self.bundle.residual_register is None:
                from genejax.backend.jax.residual_register import build_residual_register

                self.bundle._residual_register = build_residual_register(
                    self.bundle.tiles, storage=residual_storage
                )
        else:
            self.bundle = lower_gyrokinetic_stage_bundle(
                model,
                resources=resources,
                layout=layout,
                cached_collog=cached_collog,
                minimum_memory=minimum_memory,
                policies=resolved,
                residual_storage=residual_storage,
            )
        self.layout = self.bundle.layout
        self.tiles = self.bundle.tiles
        self.owner = self.bundle.owner
        self.field_owner = self.bundle.field_bridge.field_owner
        self.phi_field_owner = self.bundle.field_bridge.phi_field_owner
        self.batch_field_dispatch = self.bundle.field_bridge.batch_field_dispatch
        self.bpar_only = self.bundle.field_bridge.bpar_only

        self.timing_enabled = resolved.observability.timing_enabled
        self.observer = build_timing_observer(enabled=self.timing_enabled, profile=profile)
        self.profiler = self.observer.profiler if isinstance(self.observer, ProfilingObserver) else None

        self._rk4_integrator = RK4Integrator(self.bundle, observer=self.observer)
        self._ferk4_integrator = FERK4Integrator(
            self.bundle,
            observer=self.observer,
            cache_endpoint_rhs=cache_endpoint_rhs,
            batch_predict=self.batch_field_dispatch or (self.phi_field_owner is not None),
            predict_fields_fn=predict_fields,
            predict_pair_fn=predict_field_pair,
        )
        self._active_history_owner: Any = self._ferk4_integrator

    @property
    def last_timing(self) -> dict[str, float] | None:
        return self.observer.last_timing

    @property
    def history(self) -> list[Any]:
        return self._active_history_owner.history

    @history.setter
    def history(self, value: list[Any]) -> None:
        self._active_history_owner.history = value

    @property
    def endpoint_rhs(self) -> Any:
        return self._active_history_owner.endpoint_rhs

    @endpoint_rhs.setter
    def endpoint_rhs(self, value: Any) -> None:
        self._active_history_owner.endpoint_rhs = value

    @property
    def expected(self) -> tuple[Any, ...] | None:
        return self._active_history_owner.expected

    @expected.setter
    def expected(self, value: tuple[Any, ...] | None) -> None:
        self._active_history_owner.expected = value

    def _owner(self, value: Any) -> Any:
        return self.bundle.field_bridge._to_owner(value)

    def _place_fields(self, fields: Any) -> Any:
        return self.bundle.place_fields(fields)

    def _maxwell(self, f: Any, fields: Any):
        return self.bundle.solve_maxwell(f, fields)

    def _ohm(self, f: Any, fields: Any, log: Any, retain: bool = False):
        fields, diag, retained = self.bundle.solve_ohm(f, fields, log, retain_endpoint_rhs=retain)
        if retain:
            self.endpoint_rhs = retained
        return fields, diag

    def _source_bpar(self, f: Any, fields: Any):
        return self.bundle.source_bpar(f, fields)

    def _ohm_for_integrator(self, f: Any, fields: Any, log: Any, retain: bool = False):
        fields, diag = self._ohm(f, fields, log, retain)
        return fields, diag, self.endpoint_rhs if retain else None

    def solve_endpoint_ohm(self, state: Any) -> Any:
        """Evaluate the forced Ohm equation at an initialized state."""
        self.bundle.set_stage_time(state.time)
        log = self.bundle.log_for(state.distribution)
        fields = self.bundle.place_fields(state.fields)
        fields, _, _ = self.bundle.solve_ohm(state.distribution, fields, log, retain_endpoint_rhs=False)
        self.bundle.field_bridge.pop_forced_rhs()
        return replace(state, fields=fields)

    def step(self, plan: Any, state: Any):
        integrator = (
            self._ferk4_integrator
            if plan.time_stepping_scheme == "ferk4"
            else self._rk4_integrator
        )
        result = integrator.step(
            plan,
            state,
            solve_maxwell=self._maxwell,
            solve_ohm=self._ohm_for_integrator,
        )
        if isinstance(self.observer, ProfilingObserver):
            self.observer.record_step(result.state.step, result.state.time)
        return result


__all__ = [
    "BoundedRkRunner",
    "_cached_update",
    "_unpack_maxwell_diagnostics",
    "_unpack_ohm_diagnostics",
    "supports_bounded",
]
