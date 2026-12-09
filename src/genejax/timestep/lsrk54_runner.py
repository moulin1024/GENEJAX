"""Field-extrapolated Carpenter--Kennedy RK(5,4), consuming two registers.

The input distribution is donated: callers must not retain/use old states.
Startup also uses CK54, with solved stage fields, never three-register RK4.
Optional endpoint RHS reuse transfers its owned buffer into the next residual;
the default does not retain a distribution-sized endpoint derivative.
"""
import os
import time
from dataclasses import replace
from functools import partial

import jax

from genejax.numerics.time_integration import StepResult
from genejax.state import FieldState
from genejax.timestep.bounded_runner import BoundedRkRunner
from genejax.timestep.ferk4_runner import _extrapolate, predict_fields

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


@partial(jax.jit, static_argnames=("source_bpar",))
def _predict_stage_arrays(history, *, source_bpar):
    return tuple(tuple(values[-1] if source_bpar and index == 2 else
                       _extrapolate(field_weights(c), *values)
                       for index, values in enumerate(zip(*history, strict=True)))
                 for c in C[1:])


def predict_stage_fields(history, *, source_bpar=False):
    """Batch four field-only predictions; source Bpar is overwritten per stage."""
    names = ("phi", "apar", "bpar", "epar")
    arrays = tuple(tuple(getattr(fields, name) for name in names) for fields in history)
    return tuple(FieldState(**dict(zip(names, values, strict=True))) for values in
                 _predict_stage_arrays(arrays, source_bpar=source_bpar))


@jax.jit
def _endpoint_guess_arrays(history):
    return tuple(_extrapolate(field_weights(1.0), *values) for values in zip(*history, strict=True))


def predict_endpoint_guess(history, fields):
    """Predict solver guesses only; B-par still comes from endpoint sources."""
    names = ("phi", "apar", "epar")
    arrays = tuple(tuple(getattr(endpoint, name) for name in names) for endpoint in history)
    return replace(fields, **dict(zip(names, _endpoint_guess_arrays(arrays), strict=True)))


class FeLsrk54Runner(BoundedRkRunner):
    consumes_distribution = True

    def __init__(self, *args, extrapolate_fields=True, residual_storage=None, **kwargs):
        storage = residual_storage or os.environ.get("GENEJAX_LSRK_RESIDUAL_STORAGE", "device")
        if storage not in {"device", "hbm", "pinned_host"}:
            raise ValueError("LSRK residual storage must be device, hbm or pinned_host")
        if storage == "hbm" and (
            os.environ.get("GENEJAX_MEMORY_ALLOCATOR") == "unified"
            or os.environ.get("TF_FORCE_UNIFIED_MEMORY", "").lower() in {"1", "true"}
        ):
            raise ValueError("hbm residual storage requires a non-unified device allocator")
        if kwargs.get("cache_endpoint_rhs", False):
            raise ValueError("fe-lsrk54 rejects the generic RHS cache; use GENEJAX_LSRK_REUSE_ENDPOINT_RHS")
        reuse_endpoint_rhs = os.environ.get("GENEJAX_LSRK_REUSE_ENDPOINT_RHS", "0") == "1"
        if reuse_endpoint_rhs and storage == "pinned_host":
            raise ValueError("LSRK endpoint reuse requires device/HBM residual storage")
        reuse_dfdvp = os.environ.get("GENEJAX_LSRK_REUSE_ENDPOINT_DFDVP", "0") == "1"
        if reuse_dfdvp and not reuse_endpoint_rhs:
            raise ValueError("endpoint derivative retention requires endpoint RHS reuse")
        layout = kwargs.get("layout")
        if reuse_dfdvp and (layout is None or layout.mesh.shape.get("vp", 1) <= 1):
            raise ValueError("endpoint derivative retention requires VP sharding")
        reuse_vp_halos = os.environ.get("GENEJAX_REUSE_VP_HALOS", "0") == "1"
        if reuse_vp_halos and not reuse_endpoint_rhs:
            raise ValueError("endpoint VP halo retention requires endpoint RHS reuse")
        if reuse_vp_halos and (layout is None or layout.mesh.shape.get("vp", 1) <= 1):
            raise ValueError("endpoint VP halo retention requires VP sharding")
        if reuse_vp_halos and reuse_dfdvp:
            raise ValueError("select endpoint VP halos or derivative retention, not both")
        kwargs.setdefault("minimum_memory", True)
        if storage == "pinned_host" and not kwargs["minimum_memory"]:
            raise ValueError("pinned_host LSRK residuals require minimum memory mode")
        super().__init__(*args, **kwargs)
        self.tiles.reuse_endpoint_dfdvp = reuse_dfdvp
        # LSRK explicitly opts into this bounded endpoint lifetime even though
        # minimum-memory kinetic kernels otherwise disable halo retention.
        self.tiles.reuse_vp_halos = reuse_vp_halos
        self.extrapolate_fields = extrapolate_fields
        # hbm explicitly forbids managed-memory spill; device is the legacy policy.
        self.residual_storage = storage
        self.reuse_endpoint_rhs = reuse_endpoint_rhs
        self.extrapolate_endpoint_guess = os.environ.get("GENEJAX_LSRK_EXTRAPOLATE_ENDPOINT_GUESS", "0") == "1"
        self.batch_predict = os.environ.get("GENEJAX_LSRK_BATCH_PREDICT", "0") == "1"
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
            self.endpoint_rhs = None  # replaced state/dt invalidates derivative ownership
            # Re-establish consistent fields for initial/replaced states.
            fields, _ = self._timed("maxwell", self._maxwell, f, fields)
            fields, _ = self._timed("ohm", self._ohm, f, fields, log, self.reuse_endpoint_rhs)
            self.history.append(fields)
        cached, self.endpoint_rhs = self.endpoint_rhs, None
        predicted = self.extrapolate_fields and len(self.history) == 4
        predictions = (predict_stage_fields(self.history, source_bpar=
            self.static_model.policies["field"]["policy"].bpar_mode == "source")
            if predicted and self.batch_predict else None)
        diagnostics = []
        residual = None
        for i, (a, b, c) in enumerate(zip(A, B, C, strict=True)):
            diag = None
            if i == 0:
                stage_fields = fields
            elif predicted:
                stage_fields = self._source_bpar(f, predictions[i-1] if predictions is not None
                                                else predict_fields(self.history, field_weights(c)))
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
                if cached is not None:
                    # Consume the endpoint derivative as the stage-1 register.
                    residual = self._timed("kinetic_fused", self.tiles.lsrk_cached_first, cached, plan.dt)
                    cached = None
                else:
                    residual = self._timed("kinetic_fused", self.tiles.lsrk_first, f, *args, plan.dt)
            else:
                residual = self._timed("kinetic_fused", self.tiles.lsrk_residual,
                                      f, residual, *args, a, plan.dt)
            if self.residual_storage != "pinned_host":
                # The device-register path still uses a separate pointwise pass.
                f = self._timed("kinetic_update", self.tiles.lsrk_update, f, residual, b)
            diagnostics.append(diag)
        residual = None  # free before endpoint moment/Ohm work
        if self.extrapolate_endpoint_guess and predicted:
            fields = predict_endpoint_guess(self.history, fields)
        fields, diag = self._timed("maxwell", self._maxwell, f, fields)
        fields, ohm = self._timed("ohm", self._ohm, f, fields, log, self.reuse_endpoint_rhs)
        diag = replace(diag, ohm=ohm)
        self.history = [*self.history[-3:], fields]
        next_state = replace(state, distribution=f, fields=fields,
                             time=float(state.time + plan.dt), step=state.step + 1)
        jax.block_until_ready((f, fields.epar, self.endpoint_rhs))
        if self.timing_enabled:
            self._timing["other"] = max(0., time.perf_counter() - begin - sum(self._timing.values()))
            self.last_timing = dict(self._timing)
        self.expected = (f, fields, next_state.time, next_state.step, plan.dt)
        return StepResult(state=next_state, derivative=None, stage_diagnostics=(*diagnostics, diag))
