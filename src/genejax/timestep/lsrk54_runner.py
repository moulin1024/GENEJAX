"""Field-extrapolated Carpenter--Kennedy RK(5,4), consuming two registers.

The input distribution is donated: callers must not retain/use old states.
Startup also uses CK54, with solved stage fields, never three-register RK4.
"""
from dataclasses import replace
import time
import os
import jax

from genejax.numerics.time_integration import StepResult
from genejax.timestep.bounded_runner import BoundedRkRunner
from genejax.timestep.ferk4_runner import predict_fields

# Carpenter & Kennedy, NASA TM-109112 (1994), standard five-stage 2N scheme.
A = (0., -567301805773/1357537059087, -2404267990393/2016746695238,
     -3550918686646/2091501179385, -1275806237668/842570457699)
B = (1432997174477/9575080441755, 5161836677717/13612068292357,
     1720146321549/2090206949498, 3134564353537/4481467310338,
     2277821191437/14882151754819)
C = (0., 1432997174477/9575080441755, 2526269341429/6820363962896,
     2006345519317/3224310063776, 2802321613138/2924317926251)


def field_weights(c):
    """Cubic endpoint extrapolation, oldest to newest at -3,-2,-1,0."""
    return (-c*(c+1)*(c+2)/6, c*(c+1)*(c+3)/2,
            -c*(c+2)*(c+3)/2, (c+1)*(c+2)*(c+3)/6)


class FeLsrk54Runner(BoundedRkRunner):
    consumes_distribution = True

    def __init__(self, *args, extrapolate_fields=True, residual_storage=None, **kwargs):
        if kwargs.get("cache_endpoint_rhs", False):
            raise ValueError("fe-lsrk54 cannot cache an endpoint RHS")
        kwargs["minimum_memory"] = True
        super().__init__(*args, **kwargs)
        self.extrapolate_fields = extrapolate_fields
        self.residual_storage = residual_storage or os.environ.get("GENEJAX_LSRK_RESIDUAL_STORAGE","device")
        if self.residual_storage not in {"device","pinned_host"}:
            raise ValueError("LSRK residual storage must be device or pinned_host")
        if self.residual_storage == "pinned_host":
            self.tiles.enable_lsrk_host_residual()

    def step(self, plan, state):
        begin = time.perf_counter() if self.timing_enabled else None
        self._timing = {}
        self.last_host_timing = {}
        signature = (state.distribution, state.fields, state.time, state.step, plan.dt)
        valid = (self.expected is not None and signature[0] is self.expected[0]
                 and signature[1] is self.expected[1] and signature[2:] == self.expected[2:])
        self.expected = None
        f = state.distribution
        log = self.tiles.log_for(f)
        fields = self._place_fields(state.fields)
        if not valid:
            self.history = []
            # Re-establish consistent fields for initial/replaced states.
            fields, _ = self._timed("maxwell", self._maxwell, f, fields)
            fields, _ = self._timed("ohm", self._ohm, f, fields, log)
            self.history.append(fields)
        predicted = self.extrapolate_fields and len(self.history) == 4
        diagnostics = []
        residual = None
        for i, (a, b, c) in enumerate(zip(A, B, C)):
            diag = None
            if i == 0:
                stage_fields = fields
            elif predicted:
                stage_fields = self._source_bpar(f, predict_fields(self.history, field_weights(c)))
            else:
                stage_fields, diag = self._timed("maxwell", self._maxwell, f, fields)
                stage_fields, ohm = self._timed("ohm", self._ohm, f, stage_fields, log)
                diag = replace(diag, ohm=ohm)
                fields = stage_fields
            args = (stage_fields.phi, stage_fields.apar, stage_fields.bpar, stage_fields.epar, log)
            if self.residual_storage == "pinned_host":
                f, residual = self._timed("kinetic_fused", self.tiles.host_residual.stage,
                    f, residual, *args, a, b, plan.dt, i == len(A) - 1)
                for key, value in self.tiles.host_residual.last_stage_timing.items():
                    self.last_host_timing[key] = self.last_host_timing.get(key,0.) + value
            elif i == 0:
                residual = self._timed("kinetic_fused", self.tiles.lsrk_first, f, *args, plan.dt)
            else:
                residual = self._timed("kinetic_fused", self.tiles.lsrk_residual,
                                      f, residual, *args, a, plan.dt)
            if self.residual_storage != "pinned_host":
                # The device-register path still uses a separate pointwise pass.
                f = self._timed("kinetic_update", self.tiles.lsrk_update, f, residual, b)
            diagnostics.append(diag)
        residual = None  # free before endpoint moment/Ohm work
        fields, diag = self._timed("maxwell", self._maxwell, f, fields)
        fields, ohm = self._timed("ohm", self._ohm, f, fields, log)
        diag = replace(diag, ohm=ohm)
        self.history = [*self.history[-3:], fields]
        next_state = replace(state, distribution=f, fields=fields,
                             time=float(state.time + plan.dt), step=state.step + 1)
        jax.block_until_ready((f, fields.epar))
        if self.timing_enabled:
            self._timing["other"] = max(0., time.perf_counter() - begin - sum(self._timing.values()))
            self.last_timing = dict(self._timing)
        self.expected = (f, fields, next_state.time, next_state.step, plan.dt)
        return StepResult(state=next_state, derivative=None, stage_diagnostics=(*diagnostics, diag))
