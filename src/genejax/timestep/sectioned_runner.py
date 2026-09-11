"""Sectioned RK runners for production-style timestep execution."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

from genejax.field_solver.inputs import MaxwellFieldInputs
from genejax.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    solve_fields_for_state,
)
from genejax.field_solver.stage import FieldSolveDiagnostics, FieldSolveOutputs
from genejax.kinetic import build_pre_dynamic_kinetic_rhs
from genejax.kinetic.terms.collision.contract import CollisionDiagnostics
from genejax.kinetic.terms.induction.contract import InductionDiagnostics
from genejax.kinetic.terms.static_vlasov.contract import StaticVlasovDiagnostics
from genejax.kinetic.types import (
    KineticDynamicDiagnostics,
    KineticFullDiagnostics,
    KineticPreDynamicDiagnostics,
    KineticTermInputs,
)
from genejax.model import StaticModel
from genejax.numerics.time_integration import StepResult
from genejax.runtime import RuntimePlan
from genejax.state import DynamicState, FieldState
from genejax.timestep.schedule import run_rk4_schedule
from genejax.timestep.shared_kernels import build_induction_rhs_kernel, build_maxwell_input_kernel
from genejax.timestep.stage import KineticFieldStageDiagnostics


class SectionedRk4Runner:
    """Model-bound RK4 runner with GeneJAX-style section JIT kernels."""

    def __init__(self, static_model: StaticModel, *, cached_collog=None, resources):
        self.resources = resources
        self.static_model = static_model
        self.static_plan = static_model.plans["static_vlasov"]
        self.collision_plan = static_model.plans["collision"]
        self.induction_plan = static_model.plans["induction"]
        self.field_solver = resources.field_solver
        self.ohm_solver = resources.ohm_solver
        self.ohm_input_runner = resources.ohm_input_runner
        if self.ohm_solver is None:
            raise ValueError("sectioned GMG RK runner requires an Ohm solve runner")
        if self.ohm_input_runner is None:
            raise ValueError("sectioned GMG RK runner requires prepared Ohm inputs")
        self.cached_collog = cached_collog
        self._make_kernels()

    def _make_kernels(self) -> None:
        static_model = self.static_model
        static_arrays = static_model.kinetic_static_arrays["static"]
        collision_arrays = static_model.kinetic_static_arrays["collision"]
        induction_arrays = static_model.kinetic_static_arrays["induction"]
        static_plan = self.static_plan
        collision_plan = self.collision_plan
        induction_plan = self.induction_plan
        cached_collog = self.cached_collog

        field_inputs_kernel = self.resources.maxwell_input_kernel or build_maxwell_input_kernel(
            static_model.field_inputs_static,
        )

        @jax.jit
        def pre_dynamic_kernel(distribution, phi, apar, bpar, time):
            if (static_arrays.get("production_static_rhs")
                    and collision_arrays.get("production_collision_rhs")
                    and not collision_plan.include_relaxation):
                # Form and combine both contributions within one plane's
                # workspace. Toroidal stencils still read the full input.
                def plane_rhs(index):
                    plane = jax.lax.dynamic_index_in_dim(distribution, index, keepdims=True)
                    local_static = dict(static_arrays, owned_phi_range=(index, 1))
                    local_collision = dict(collision_arrays, collision_target=plane)
                    if cached_collog is not None:
                        local_collision["collision_collog"] = jax.lax.dynamic_index_in_dim(
                            cached_collog, index, keepdims=True,
                        )
                    fields = {"phi": phi, "apar": apar, "bpar": bpar}
                    result = build_pre_dynamic_kinetic_rhs(
                        KineticTermInputs(distribution=distribution, fields=fields, static_arrays=local_static),
                        KineticTermInputs(distribution=plane, fields=fields, static_arrays=local_collision),
                        static_plan=static_plan, collision_plan=collision_plan,
                    )
                    return result.pre_dynamic[0]

                rhs = jax.lax.map(plane_rhs, jnp.arange(distribution.shape[0]))
                if static_model.prescribed_sources is not None:
                    rhs = rhs + static_model.prescribed_sources.kinetic(time)
                return rhs
            collision = dict(collision_arrays)
            collision["collision_target"] = distribution
            if cached_collog is not None:
                collision["collision_collog"] = cached_collog
            static_inputs = KineticTermInputs(
                distribution=distribution,
                fields={"phi": phi, "apar": apar, "bpar": bpar},
                static_arrays=static_arrays,
            )
            collision_inputs = KineticTermInputs(
                distribution=distribution,
                fields={"phi": phi, "apar": apar, "bpar": bpar},
                static_arrays=collision,
            )
            pre_dynamic = build_pre_dynamic_kinetic_rhs(
                static_inputs,
                collision_inputs,
                static_plan=static_plan,
                collision_plan=collision_plan,
            )
            rhs = pre_dynamic.pre_dynamic
            if static_model.prescribed_sources is not None:
                rhs = rhs + static_model.prescribed_sources.kinetic(time)
            return rhs

        total_rhs_kernel = self.resources.induction_rhs_kernel or build_induction_rhs_kernel(
            induction_arrays, induction_plan,
        )

        def _state_update(distribution, derivative, scale):
            return (
                jnp.asarray(distribution, dtype=jnp.float64)
                + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64)
            )

        state_update_kernel = jax.jit(_state_update)
        # The previous RK derivative is only needed to form the next stage
        # distribution; donate it so large timestep buffers can be reused.
        stage_update_kernel = jax.jit(_state_update, donate_argnums=(1,))
        # After the first RK accumulation, the accumulated buffer is no longer
        # needed as an input once the updated accumulated state is produced.
        accumulated_update_kernel = jax.jit(_state_update, donate_argnums=(0,))

        self.field_inputs_kernel = field_inputs_kernel
        self.pre_dynamic_kernel = pre_dynamic_kernel
        self.total_rhs_kernel = total_rhs_kernel
        self.state_update_kernel = state_update_kernel
        self.stage_update_kernel = stage_update_kernel
        self.accumulated_update_kernel = accumulated_update_kernel

    def step(self, plan: RuntimePlan, state: DynamicState) -> StepResult:
        def evaluate(stage_distribution, time, index, guess):
            stage_fields = state.fields if index == 1 else FieldState(epar=guess.epar)
            field_inputs = self._field_inputs(stage_distribution, time)
            maxwell_outputs = self.field_solver(
                field_inputs,
                self.static_model.field_static,
                self.static_model.field_caches,
                initial_guess=guess,
            )
            if index != 1:
                stage_fields = FieldState(
                    phi=maxwell_outputs.phi,
                    apar=maxwell_outputs.apar,
                    bpar=maxwell_outputs.bpar,
                    epar=stage_fields.epar,
                )
            pre_dynamic_rhs = self.pre_dynamic_kernel(
                stage_distribution,
                stage_fields.phi,
                stage_fields.apar,
                stage_fields.bpar,
                jnp.asarray(time, dtype=jnp.float64),
            )
            ohm_inputs = self.ohm_input_runner(stage_distribution, pre_dynamic_rhs)
            if self.static_model.prescribed_sources is not None:
                ohm_inputs = replace(
                    ohm_inputs,
                    b_ohm=ohm_inputs.b_ohm + self.static_model.prescribed_sources.ohm(jnp.asarray(time)),
                )
            epar, ohm_diagnostics = self.ohm_solver(
                ohm_inputs,
                initial_guess=guess.epar,
            )
            ohm_inputs = None
            fields = FieldSolveOutputs(
                phi=maxwell_outputs.phi,
                apar=maxwell_outputs.apar,
                bpar=maxwell_outputs.bpar,
                epar=epar,
                diagnostics=FieldSolveDiagnostics(
                    quasineutrality=maxwell_outputs.diagnostics.quasineutrality,
                    ampere=maxwell_outputs.diagnostics.ampere,
                    ohm=ohm_diagnostics,
                    placement=maxwell_outputs.diagnostics.placement,
                ),
            )
            derivative = self.total_rhs_kernel(pre_dynamic_rhs, stage_distribution, fields.epar)
            return derivative, field_initial_guess_from_outputs(fields), self._stage_diagnostics(fields.diagnostics)

        def update(distribution, derivative, scale, index, kind):
            kernel = self.stage_update_kernel if kind == 'stage' else (
                self.state_update_kernel if index == 1 else self.accumulated_update_kernel
            )
            return kernel(distribution, derivative, jnp.asarray(scale, dtype=jnp.float64))

        def finish(next_state, guess):
            result = self._solve_endpoint_fields(next_state, guess)
            if self.static_model.prescribed_sources is not None:
                result = self.solve_endpoint_ohm(result)
            return result

        return run_rk4_schedule(
            state, plan.dt, initial_guess=field_initial_guess_from_state(state),
            evaluate=evaluate, update=update, finish=finish,
        )

    def _solve_endpoint_fields(self, state, guess):
        return solve_fields_for_state(
            self.static_model, state, initial_guess=guess, materialize=False,
            field_solver=self.field_solver,
        )

    def solve_endpoint_ohm(self, state):
        """Evaluate the forced Ohm equation at an initialized or completed state."""
        time = jnp.asarray(state.time, dtype=jnp.float64)
        pre = self.pre_dynamic_kernel(
            state.distribution, state.fields.phi, state.fields.apar, state.fields.bpar, time,
        )
        inputs = self.ohm_input_runner(state.distribution, pre)
        inputs = replace(inputs, b_ohm=inputs.b_ohm + self.static_model.prescribed_sources.ohm(time))
        epar, _ = self.ohm_solver(inputs, initial_guess=state.fields.epar)
        return replace(state, fields=replace(state.fields, epar=epar))

    def _field_inputs(self, distribution, time) -> MaxwellFieldInputs:
        co_qn, b_qn, b_amps_law, b_bpar = self.field_inputs_kernel(distribution)
        if self.static_model.prescribed_sources is not None:
            qn_source, amp_source, bpar_source = self.static_model.prescribed_sources.maxwell(jnp.asarray(time))
            b_qn = b_qn + qn_source
            b_amps_law = b_amps_law + amp_source
            b_bpar = b_bpar + bpar_source
        return MaxwellFieldInputs(
            co_qn=co_qn,
            b_qn=b_qn,
            b_amps_law=b_amps_law,
            b_bpar=b_bpar,
        )

    def _stage_diagnostics(self, field_diagnostics):
        static_diag = StaticVlasovDiagnostics(
            subterms=self.static_plan.subterms,
            math_ops=("production_static_toroidal_kernel",),
        )
        collision_math_ops = ["production_bgk_collision_kernel"]
        if self.collision_plan.include_relaxation:
            collision_math_ops.append("collision_relaxation_rhs")
        collision_diag = CollisionDiagnostics(
            subterms=self.collision_plan.subterms,
            math_ops=tuple(collision_math_ops),
            target_name=self.collision_plan.target_name,
            frequency_name=self.collision_plan.frequency_name,
        )
        induction_diag = InductionDiagnostics(
            subterms=self.induction_plan.subterms,
            math_ops=("production_dynamic_induction_kernel",),
            field_name=self.induction_plan.field_name,
            coefficient_name=self.induction_plan.coefficient_name,
        )
        pre_diag = KineticPreDynamicDiagnostics(static=static_diag, collision=collision_diag)
        dynamic_diag = KineticDynamicDiagnostics(induction=induction_diag)
        full_diag = KineticFullDiagnostics(pre_dynamic=pre_diag, dynamic=dynamic_diag)
        return KineticFieldStageDiagnostics(
            pre_dynamic=pre_diag,
            field_solve=field_diagnostics,
            dynamic=dynamic_diag,
            full=full_diag,
        )


def sectioned_rk4_runner_for_plan(plan: RuntimePlan) -> SectionedRk4Runner:
    """Return the cached model-bound sectioned RK4 runner for ``plan``."""

    from genejax.timestep.bounded_runner import BoundedRkRunner
    if isinstance(plan.stepper, (SectionedRk4Runner, BoundedRkRunner)):
        if (plan.stepper.static_model is not plan.static_model
                or plan.stepper.cached_collog is not plan.cached_collision_logarithm):
            raise ValueError("Prepared plan inputs changed; prepare the run again")
        return plan.stepper
    if plan.time_stepping_scheme == "ferk4":
        raise ValueError("FERK4 requires prepare_run so endpoint history persists between steps")
    # Standalone callers may step an unprepared plan, without caching on the model.
    from genejax.runtime.prepared_run import prepare_solver_resources
    return SectionedRk4Runner(
        plan.static_model, cached_collog=plan.cached_collision_logarithm,
        resources=plan.resources or prepare_solver_resources(plan.static_model),
    )
