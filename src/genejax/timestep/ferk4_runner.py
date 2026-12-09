"""GENEX FERK4: cubic endpoint fields and a cached first-stage RHS."""

from dataclasses import replace

import jax
import jax.numpy as jnp

from genejax.field_solver.runtime import field_initial_guess_from_state
from genejax.field_solver.stage import FieldSolveDiagnostics, FieldSolveOutputs
from genejax.state import FieldState
from genejax.timestep.schedule import run_rk4_schedule
from genejax.timestep.sectioned_runner import SectionedRk4Runner

# Oldest to newest endpoints, at nodes -3, -2, -1, 0.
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
    return tuple(tuple(_extrapolate(weights, *values) for values in zip(*history, strict=True))
                 for weights in (HALF_STEP_WEIGHTS, ENDPOINT_WEIGHTS))


def predict_field_pair(history):
    """Submit both field-only predictions together, without packing copies."""
    names = ("phi", "apar", "bpar", "epar")
    arrays = tuple(tuple(getattr(fields, name) for name in names) for fields in history)
    return tuple(FieldState(**dict(zip(names, values, strict=True))) for values in _predict_pair_arrays(arrays))


class Ferk4Runner(SectionedRk4Runner):
    """Run-owned history; a restart or changed input starts three RK4 steps.

    Matches genex/src/timestep/ferk4_s.f90 with the default previous-field
    initial guess. History stores only fields, plus one reusable endpoint RHS.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = []
        self.endpoint_rhs = None
        self.expected = None

    def _evaluate(self, plan, state, *, solve_maxwell=False, solve_ohm=False, index=1):
        """Evaluate either a solved endpoint or a fixed-field internal stage."""
        from genejax.timestep import process_local_runner as local

        distributed = plan.execution.axis == "phi"
        guess = field_initial_guess_from_state(state)
        maxwell = FieldSolveOutputs(
            phi=state.fields.phi,
            apar=state.fields.apar,
            bpar=state.fields.bpar,
            epar=state.fields.epar,
            diagnostics=FieldSolveDiagnostics(quasineutrality=None, ampere=None),
        )
        if distributed:
            context = local._process_local_runtime_context_for_state(
                self.static_model, axis="phi", state=state
            )
        if solve_maxwell:
            if distributed:
                maxwell = local._solve_process_local_maxwell_outputs(
                    plan,
                    state,
                    axis="phi",
                    context=context,
                    process_count=plan.execution.parts,
                    initial_guess=guess,
                )
            else:
                maxwell = self.field_solver(
                    self._field_inputs(state.distribution, state.time),
                    self.static_model.field_static,
                    self.static_model.field_caches,
                    initial_guess=guess,
                )
            state = replace(
                state,
                fields=FieldState(
                    phi=maxwell.phi,
                    apar=maxwell.apar,
                    bpar=maxwell.bpar,
                    epar=state.fields.epar,
                ),
            )
        elif not solve_ohm and self.static_model.policies["field"]["policy"].bpar_mode == "source":
            # GENEX reconstructs B_parallel moments at internal stages rather
            # than extrapolating them with phi, A_parallel and E_parallel.
            inputs = self._field_inputs(state.distribution, state.time)
            state = replace(state, fields=replace(state.fields, bpar=inputs.b_bpar))
        if distributed:
            outputs = local.evaluate_process_local_source_reduce_stage(
                plan,
                state,
                axis="phi",
                context=context,
                process_count=plan.execution.parts,
                stage_time=state.time,
                stage_index=index,
                field_guess=guess,
                maxwell_outputs=maxwell,
                solve_ohm=solve_ohm,
            )
            fields = FieldState(
                **{name: getattr(outputs.fields, name) for name in ("phi", "apar", "bpar", "epar")}
            )
            return replace(state, fields=fields), outputs.derivative, outputs.diagnostics

        pre = self.pre_dynamic_kernel(
            state.distribution,
            state.fields.phi,
            state.fields.apar,
            state.fields.bpar,
            jnp.asarray(state.time, dtype=jnp.float64),
        )
        diagnostic = None
        if solve_ohm:
            inputs = self.ohm_input_runner(state.distribution, pre)
            if self.static_model.prescribed_sources is not None:
                inputs = replace(
                    inputs,
                    b_ohm=inputs.b_ohm
                    + self.static_model.prescribed_sources.ohm(jnp.asarray(state.time)),
                )
            epar, ohm_diagnostic = self.ohm_solver(inputs, initial_guess=guess.epar)
            state = replace(state, fields=replace(state.fields, epar=epar))
            diagnostic = replace(maxwell.diagnostics, ohm=ohm_diagnostic)
        rhs = self.total_rhs_kernel(pre, state.distribution, state.fields.epar)
        return state, rhs, self._stage_diagnostics(diagnostic)

    def step(self, plan, state):
        signature = (state.distribution, state.fields, state.time, state.step, plan.dt)
        if self.expected is None or not (
            signature[0] is self.expected[0]
            and signature[1] is self.expected[1]
            and signature[2:] == self.expected[2:]
        ):
            self.history = []
            self.endpoint_rhs = None
            state, self.endpoint_rhs, _ = self._evaluate(plan, state, solve_ohm=True)
            self.history.append(state.fields)
        self.expected = None

        if len(self.history) < 4:
            # GENEX uses conventional RK4 startup, completing endpoint Ohm
            # and RHS afterwards so all four history entries are solved fields.
            self.endpoint_rhs = None
            if plan.execution.axis == "phi":
                from genejax.timestep.process_local_runner import (
                    step_process_local_source_reduce_case,
                )

                result = step_process_local_source_reduce_case(
                    plan,
                    state,
                    axis="phi",
                    process_count=plan.execution.parts,
                    rk4_startup=True,
                )
            else:
                result = super().step(plan, state)
            endpoint, self.endpoint_rhs, diagnostic = self._evaluate(
                plan, result.state, solve_ohm=True
            )
            result = result._replace(
                state=endpoint, stage_diagnostics=(*result.stage_diagnostics, diagnostic)
            )
        else:
            half = predict_fields(self.history, HALF_STEP_WEIGHTS)
            end = predict_fields(self.history, ENDPOINT_WEIGHTS)
            cached_rhs = self.endpoint_rhs
            self.endpoint_rhs = None

            def evaluate(distribution, time, index, guess):
                nonlocal cached_rhs
                if index == 1:
                    rhs, cached_rhs = cached_rhs, None
                    return rhs, field_initial_guess_from_state(state), None
                fields = half if index in (2, 3) else end
                stage = replace(state, distribution=distribution, time=time, fields=fields)
                stage, rhs, diagnostic = self._evaluate(plan, stage, index=index)
                return rhs, field_initial_guess_from_state(stage), diagnostic

            def update(distribution, derivative, scale, index, kind):
                kernel = (
                    self.stage_update_kernel
                    if kind == "stage"
                    else (
                        self.state_update_kernel if index == 1 else self.accumulated_update_kernel
                    )
                )
                return kernel(distribution, derivative, jnp.asarray(scale, dtype=jnp.float64))

            endpoint_diagnostics = []

            def finish(next_state, guess):
                # Previous solved fields seed endpoint solves (GENEX default).
                endpoint, self.endpoint_rhs, diagnostic = self._evaluate(
                    plan,
                    replace(next_state, fields=state.fields),
                    solve_maxwell=True,
                    solve_ohm=True,
                )
                endpoint_diagnostics.append(diagnostic)
                return endpoint

            result = run_rk4_schedule(
                state,
                plan.dt,
                initial_guess=field_initial_guess_from_state(state),
                evaluate=evaluate,
                update=update,
                finish=finish,
            )
            result = result._replace(
                stage_diagnostics=(*result.stage_diagnostics, *endpoint_diagnostics)
            )
        jax.block_until_ready(self.endpoint_rhs)
        self.history = [*self.history[-3:], result.state.fields]
        self.expected = (
            result.state.distribution,
            result.state.fields,
            result.state.time,
            result.state.step,
            plan.dt,
        )
        return result
