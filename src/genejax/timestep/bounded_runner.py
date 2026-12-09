"""Memory-first RK4/FERK4 with owned tiles and one-device field solves."""
import time
from dataclasses import replace

import jax
import numpy as np
from jax.sharding import SingleDeviceSharding

from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.stage import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
)
from genejax.model.policies import ExecutionPolicies, resolve_execution_policies
from genejax.numerics.time_integration import StepResult
from genejax.state import FieldState
from genejax.timestep.ferk4_runner import (
    ENDPOINT_WEIGHTS,
    HALF_STEP_WEIGHTS,
    predict_field_pair,
    predict_fields,
)


@jax.jit
def _unpack_maxwell_diagnostics(ds):
    return tuple(tuple(ds[row, col] for col in range(3)) for row in range(2))


@jax.jit
def _unpack_ohm_diagnostics(ds):
    return tuple(ds[col] for col in range(3))


def _cached_update(original, rhs, weight, scale):
    return original + weight * rhs, original + scale * rhs


# Cache storage transfers to an output buffer on consumption.
_cached_update = jax.jit(_cached_update, donate_argnums=(1,))


def supports_bounded(model, axis, *, profile=False):
    """Keep automatic selection explicit; other physics retain their runner."""
    return (
        model.policies.get("field", {}).get("solver") == "gmg"
        and axis in {"single", "phi_species"}
        and model.kinetic_static_arrays["static"].get("production_static_rhs")
        and model.kinetic_static_arrays["collision"].get("production_collision_rhs")
        and model.kinetic_static_arrays["induction"].get("production_dynamic_rhs")
        and model.plans["induction"].include_epar
        and not model.plans["collision"].include_relaxation
        and model.prescribed_sources is None
        and not profile
    )


class BoundedRkRunner:
    """Three distribution buffers at internal stages, plus bounded tile scratch.

    History contains fields only. With cache_endpoint_rhs=False (default),
    no RHS survives a stage or timestep. Ohm stages use a moment pass followed
    by recomputation after the field solve.
    """
    def __init__(self, model, *, resources, layout=None, cached_collog=None,
                 cache_endpoint_rhs=False, minimum_memory=False,
                 policies: ExecutionPolicies | None = None):
        if minimum_memory and cache_endpoint_rhs:
            raise ValueError("minimum memory mode cannot retain endpoint RHS")
        resolved = resolve_execution_policies(policies, model=model)
        self.policies = resolved
        self.minimum_memory = minimum_memory
        self.static_model = model
        self.cached_collog = cached_collog
        self.resources = resources
        self.layout = layout
        rz_sharded = layout is not None and "rz" in layout.mesh.shape
        if rz_sharded:
            from genejax.backend.jax.rz_tiles import RZTileKernels
            self.tiles = RZTileKernels(model, layout=layout, cached_collog=cached_collog,
                                      minimum_memory=minimum_memory, policies=resolved)
        else:
            self.tiles = OwnedTileKernels(model, layout=layout, cached_collog=cached_collog,
                                         minimum_memory=minimum_memory, policies=resolved)
        self.cache_endpoint_rhs = cache_endpoint_rhs
        device = layout.mesh.devices.flat[0] if layout is not None else jax.local_devices()[0]
        self.owner = SingleDeviceSharding(device)
        self.field_owner = None
        self.phi_field_owner = None
        field_layout = resolved.field_dispatch.field_owners
        if rz_sharded:
            from genejax.backend.jax.rz_field_owner import RZFieldOwner
            self.phi_field_owner = RZFieldOwner(model, layout)
        elif layout is not None and field_layout == "phi":
            from genejax.backend.jax.phi_field_owner import PhiFieldOwner
            self.phi_field_owner = PhiFieldOwner(
                model, resources, layout, dispatch_policy=resolved.field_dispatch
            )
        elif layout is not None and jax.process_count() > 1:
            from genejax.backend.jax.field_owner import FieldOwner
            self.field_owner = FieldOwner(device, dispatch_policy=resolved.field_dispatch)
        self.history = []
        self.endpoint_rhs = None
        self.expected = None
        self.timing_enabled = resolved.observability.timing_enabled
        self.last_timing = None
        self.batch_field_dispatch = resolved.field_dispatch.batch_field_dispatch
        self.bpar_only = minimum_memory or rz_sharded or resolved.physics.bpar_only

    def _timed(self, name, fn, *args):
        start = time.perf_counter() if self.timing_enabled else None
        result = fn(*args)
        if self.timing_enabled:
            jax.block_until_ready(result)
            self._timing[name] = self._timing.get(name, 0.0) + time.perf_counter() - start
        return result

    def _owner(self, value):
        return None if value is None else jax.device_put(value, self.owner)

    def _place_fields(self, fields):
        if self.layout is None:
            return fields
        return replace(fields, **{key: self.layout.place_array(getattr(fields, key), self.layout.fields)
            for key in ("phi", "apar", "bpar", "epar") if getattr(fields, key) is not None})

    def _maxwell(self, f, fields):
        if self.phi_field_owner is not None:
            phi, apar, bpar, ds = self.phi_field_owner.maxwell(
                *self.tiles.maxwell(f), fields.phi, fields.apar)
            if self.batch_field_dispatch:
                return replace(fields, phi=phi, apar=apar, bpar=bpar), FieldSolveDiagnostics(
                    *[EquationSolveDiagnostics(*row) for row in _unpack_maxwell_diagnostics(ds)])
            return replace(fields, phi=phi, apar=apar, bpar=bpar), FieldSolveDiagnostics(
                *[EquationSolveDiagnostics(row[0], row[1], row[2]) for row in ds])
        if self.field_owner is not None:
            bridge = self.field_owner
            gathered = bridge.gather_many((*self.tiles.maxwell(f),
                *(getattr(fields, k) for k in ("phi", "apar", "epar"))))
            sources, guesses = gathered[:4], gathered[4:]
            def solve():
                result = self.resources.field_solver(
                    MaxwellFieldInputs(*map(self._owner, sources)),
                    self.static_model.field_static, self.static_model.field_caches,
                    initial_guess=FieldInitialGuess(*map(self._owner, guesses)))
                ds = (result.diagnostics.quasineutrality, result.diagnostics.ampere)
                diagnostics = np.asarray([[d.max_residual_norm, d.max_relative_residual, d.iterations]
                                          for d in ds], dtype=np.float64)
                return result.phi, result.apar, result.bpar, diagnostics
            phi, apar, bpar, ds = bridge.call(solve,
                (*[np.zeros_like(sources[0]) for _ in range(3)], np.zeros((2, 3))))
            return self._place_fields(replace(fields, phi=phi, apar=apar, bpar=bpar)), FieldSolveDiagnostics(
                *[EquationSolveDiagnostics(row[0], row[1], int(row[2])) for row in ds])
        source = MaxwellFieldInputs(*map(self._owner, self.tiles.maxwell(f)))
        outputs = self.resources.field_solver(
            source, self.static_model.field_static, self.static_model.field_caches,
            initial_guess=FieldInitialGuess(
                phi=self._owner(fields.phi), apar=self._owner(fields.apar),
                epar=self._owner(fields.epar)))
        result = self._place_fields(FieldState(
            phi=outputs.phi, apar=outputs.apar, bpar=outputs.bpar, epar=fields.epar))
        return result, outputs.diagnostics

    def _ohm(self, f, fields, log, retain=False):
        kernel = self.tiles.ohm_cached if retain else self.tiles.ohm
        reuse_dfdvp = retain and self.tiles.reuse_endpoint_dfdvp
        reuse_halos = retain and self.tiles.reuse_vp_halos and not reuse_dfdvp
        if reuse_halos:
            kernel = self.tiles.ohm_cached_halos
        if reuse_dfdvp:
            kernel = self.tiles.ohm_cached_dfdvp
        values = kernel(f, fields.phi, fields.apar, fields.bpar, log)
        if self.phi_field_owner is not None:
            epar, ds = self.phi_field_owner.ohm(*values[:2], fields.epar)
            diag = (EquationSolveDiagnostics(*_unpack_ohm_diagnostics(ds)) if self.batch_field_dispatch
                    else EquationSolveDiagnostics(ds[0], ds[1], ds[2]))
        elif self.field_owner is None:
            source = OhmInputs(*map(self._owner, values[:2]))
            epar, diag = self.resources.ohm_solver(source, initial_guess=self._owner(fields.epar))
        else:
            bridge = self.field_owner
            gathered = bridge.gather_many((*values[:2], fields.epar))
            sources, guess = gathered[:2], gathered[2]
            def solve():
                e, d = self.resources.ohm_solver(OhmInputs(*map(self._owner, sources)),
                                               initial_guess=self._owner(guess))
                return e, np.asarray([d.max_residual_norm, d.max_relative_residual, d.iterations], dtype=np.float64)
            epar, ds = bridge.call(solve, (np.zeros_like(guess), np.zeros(3)))
            diag = EquationSolveDiagnostics(ds[0], ds[1], int(ds[2]))
        fields = self._place_fields(replace(fields, epar=epar))
        if retain:
            pre = values[2]
            derivative = values[3] if reuse_dfdvp else None
            boundary = values[3:] if reuse_halos else ()
            del values
            if reuse_dfdvp:
                self.endpoint_rhs = self.tiles.finish_rhs_dfdvp(pre, derivative, fields.epar)
                return fields, diag
            self.endpoint_rhs = (self.tiles.finish_rhs_halos(pre, f, fields.epar, *boundary)
                                 if reuse_halos else self.tiles.finish_rhs(pre, f, fields.epar))
        return fields, diag

    def _source_bpar(self, f, fields):
        if self.static_model.policies["field"]["policy"].bpar_mode == "source":
            return replace(fields, bpar=self.tiles.bpar(f) if self.bpar_only else self.tiles.maxwell(f)[3])
        return fields

    def step(self, plan, state):
        step_start = time.perf_counter() if self.timing_enabled else None
        self._timing = {}
        ferk = plan.time_stepping_scheme == "ferk4"
        signature = (state.distribution, state.fields, state.time, state.step, plan.dt)
        valid = (self.expected is not None and signature[0] is self.expected[0]
                 and signature[1] is self.expected[1] and signature[2:] == self.expected[2:])
        self.expected = None
        log = self.tiles.log_for(state.distribution)
        fields = self._place_fields(state.fields)
        if ferk and not valid:
            self.history = []
            self.endpoint_rhs = None
            fields, _ = self._timed("ohm", self._ohm, state.distribution, fields, log)
            self.history.append(fields)
        steady = ferk and len(self.history) == 4
        if steady and self.batch_field_dispatch:
            half, end = predict_field_pair(self.history)
        else:
            half = predict_fields(self.history, HALF_STEP_WEIGHTS) if steady else None
            end = predict_fields(self.history, ENDPOINT_WEIGHTS) if steady else None

        original = state.distribution
        accumulated = None
        stage = original
        diagnostics = []
        cached, self.endpoint_rhs = self.endpoint_rhs, None
        for index, (weight, next_scale) in enumerate(
            ((1/6, .5), (1/3, .5), (1/3, 1.), (1/6, 0.)), start=1
        ):
            if steady:
                stage_fields = fields if index == 1 else self._source_bpar(
                    stage, half if index in (2, 3) else end)
                diag = None
            else:
                solved, diag = self._timed("maxwell", self._maxwell, stage, fields)
                stage_fields = fields if index == 1 else solved
                stage_fields, ohm_diag = self._timed("ohm", self._ohm, stage, stage_fields, log)
                diag = replace(diag, ohm=ohm_diag)
                fields = stage_fields
            args = (stage_fields.phi, stage_fields.apar, stage_fields.bpar,
                    stage_fields.epar, log)
            if index == 4:
                accumulated = self._timed("kinetic_fused", self.tiles.final,
                                          stage, accumulated, *args, weight * plan.dt)
            elif index == 1 and steady and cached is not None:
                stage = None
                accumulated, next_stage = self._timed("kinetic_fused", _cached_update,
                    original, cached, weight * plan.dt, next_scale * plan.dt)
                cached = None
                stage = next_stage
            elif index == 1:
                accumulated, next_stage = self._timed("kinetic_fused", self.tiles.first,
                    original, *args, weight * plan.dt, next_scale * plan.dt)
                stage = next_stage
            else:
                accumulated, next_stage = self._timed("kinetic_fused", self.tiles.advance,
                    original, accumulated, stage, *args,
                    weight * plan.dt, next_scale * plan.dt)
                stage = next_stage
            diagnostics.append(diag)
        stage = cached = next_stage = None
        endpoint_fields, diag = self._timed("maxwell", self._maxwell, accumulated, fields)
        if ferk:
            endpoint_fields, ohm_diag = self._timed("ohm", self._ohm,
                accumulated, endpoint_fields, log,
                self.cache_endpoint_rhs and len(self.history) >= 3)
            diag = replace(diag, ohm=ohm_diag)
            self.history = [*self.history[-3:], endpoint_fields]
        next_state = replace(state, distribution=accumulated, fields=endpoint_fields,
                             time=float(state.time + plan.dt), step=state.step + 1)
        jax.block_until_ready((next_state.distribution, next_state.fields.epar, self.endpoint_rhs))
        if self.timing_enabled:
            self._timing["other"] = max(0.0, time.perf_counter() - step_start
                                         - sum(self._timing.values()))
            self.last_timing = dict(self._timing)
        if ferk:
            self.expected = (next_state.distribution, next_state.fields,
                             next_state.time, next_state.step, plan.dt)
        return StepResult(state=next_state, derivative=None,
                          stage_diagnostics=(*diagnostics, diag))
