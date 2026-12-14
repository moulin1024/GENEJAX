"""Field-extrapolated Carpenter--Kennedy RK(5,4), consuming two registers.

The input distribution is donated: callers must not retain/use old states.
Startup also uses CK54, with solved stage fields, never three-register RK4.
Optional endpoint RHS reuse transfers its owned buffer into the next residual;
the default does not retain a distribution-sized endpoint derivative.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any

import jax

from genejax.model.policies import ExecutionPolicies, resolve_execution_policies
from genejax.state import FieldState
from genejax.timestep.bounded_runner import BoundedRkRunner
from genejax.timestep.ferk4_runner import _extrapolate, predict_fields
from genejax.timestep.integrators import (
    CK54_A as A,
)
from genejax.timestep.integrators import (
    CK54_B as B,
)
from genejax.timestep.integrators import (
    CK54_C as C,
)
from genejax.timestep.integrators import (
    FeLsrk54Integrator,
)
from genejax.timestep.integrators import (
    ck54_field_weights as field_weights,
)


@partial(jax.jit, static_argnames=("source_bpar",))
def _predict_stage_arrays(history, *, source_bpar):
    return tuple(
        tuple(
            values[-1] if source_bpar and index == 2 else _extrapolate(field_weights(c), *values)
            for index, values in enumerate(zip(*history, strict=True))
        )
        for c in C[1:]
    )


def predict_stage_fields(history, *, source_bpar=False):
    """Batch four field-only predictions; source Bpar is overwritten per stage."""

    names = ("phi", "apar", "bpar", "epar")
    arrays = tuple(tuple(getattr(fields, name) for name in names) for fields in history)
    return tuple(
        FieldState(**dict(zip(names, values, strict=True)))
        for values in _predict_stage_arrays(arrays, source_bpar=source_bpar)
    )


@jax.jit
def _endpoint_guess_arrays(history):
    return tuple(_extrapolate(field_weights(1.0), *values) for values in zip(*history, strict=True))


def predict_endpoint_guess(history, fields):
    """Predict solver guesses only; B-par still comes from endpoint sources."""

    names = ("phi", "apar", "epar")
    arrays = tuple(tuple(getattr(endpoint, name) for name in names) for endpoint in history)
    return replace(fields, **dict(zip(names, _endpoint_guess_arrays(arrays), strict=True)))


class FeLsrk54Runner(BoundedRkRunner):
    """Run-owned FE-LSRK54 façade delegating stepping to ``FeLsrk54Integrator``."""

    consumes_distribution = True

    def __init__(
        self,
        *args: Any,
        extrapolate_fields: bool = True,
        residual_storage: str | None = None,
        policies: ExecutionPolicies | None = None,
        **kwargs: Any,
    ) -> None:
        model = args[0] if args else kwargs.get("model")
        resolved = resolve_execution_policies(policies, model=model)
        kwargs.setdefault("minimum_memory", True)
        validated_mem = resolved.memory.validate_for_lsrk(
            residual_storage=residual_storage,
            layout=kwargs.get("layout"),
            minimum_memory=bool(kwargs["minimum_memory"]),
            cache_endpoint_rhs=bool(kwargs.get("cache_endpoint_rhs", False)),
        )
        resolved = replace(resolved, memory=validated_mem)
        super().__init__(
            *args,
            policies=resolved,
            residual_storage=validated_mem.residual_storage,
            **kwargs,
        )
        self.tiles.reuse_endpoint_dfdvp = validated_mem.reuse_endpoint_dfdvp
        # LSRK explicitly opts into this bounded endpoint lifetime even though
        # minimum-memory kinetic kernels otherwise disable halo retention.
        self.tiles.reuse_vp_halos = validated_mem.reuse_vp_halos
        self.extrapolate_fields = extrapolate_fields
        # hbm explicitly forbids managed-memory spill; device is the legacy policy.
        self.residual_storage = validated_mem.residual_storage
        self.reuse_endpoint_rhs = validated_mem.reuse_endpoint_rhs
        self.extrapolate_endpoint_guess = resolved.field_dispatch.extrapolate_endpoint_guess
        self.batch_predict = resolved.field_dispatch.batch_predict or (self.phi_field_owner is not None)

        self._lsrk_integrator = FeLsrk54Integrator(
            self.bundle,
            observer=self.observer,
            extrapolate_fields_enabled=extrapolate_fields,
            reuse_endpoint_rhs=validated_mem.reuse_endpoint_rhs,
            extrapolate_endpoint_guess_enabled=self.extrapolate_endpoint_guess,
            batch_predict=self.batch_predict,
            predict_fields_fn=predict_fields,
            predict_stage_fields_fn=predict_stage_fields,
            predict_endpoint_guess_fn=predict_endpoint_guess,
        )
        self._active_history_owner = self._lsrk_integrator

    @property
    def last_host_timing(self) -> dict[str, float]:
        return self.observer.last_host_timing

    def step(self, plan: Any, state: Any):
        self._lsrk_integrator.extrapolate_fields_enabled = self.extrapolate_fields
        self._lsrk_integrator.reuse_endpoint_rhs = self.reuse_endpoint_rhs
        self._lsrk_integrator.extrapolate_endpoint_guess_enabled = self.extrapolate_endpoint_guess
        self._lsrk_integrator.batch_predict = self.batch_predict
        return self._lsrk_integrator.step(
            plan,
            state,
            solve_maxwell=self._maxwell,
            solve_ohm=self._ohm_for_integrator,
            predict_endpoint_guess_fn=predict_endpoint_guess,
        )


__all__ = [
    "A",
    "B",
    "C",
    "FeLsrk54Runner",
    "field_weights",
    "predict_endpoint_guess",
    "predict_stage_fields",
]
