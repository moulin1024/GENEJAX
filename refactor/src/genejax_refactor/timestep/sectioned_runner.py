"""Sectioned RK runners for production-style timestep execution."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

from genejax_refactor.field_solver.inputs import MaxwellFieldInputs
from genejax_refactor.field_solver.inputs.builders import maxwell_field_inputs_kernel
from genejax_refactor.field_solver.ohm import build_jitted_ohm_input_runner
from genejax_refactor.field_solver.predictor import FieldRecyclePredictor
from genejax_refactor.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    field_solver_for_model,
    solve_fields_for_state,
)
from genejax_refactor.field_solver.stage import FieldSolveDiagnostics, FieldSolveOutputs
from genejax_refactor.kinetic import build_dynamic_kinetic_rhs, build_pre_dynamic_kinetic_rhs
from genejax_refactor.kinetic.terms.collision.contract import CollisionDiagnostics
from genejax_refactor.kinetic.terms.induction.contract import InductionDiagnostics
from genejax_refactor.kinetic.terms.static_vlasov.contract import StaticVlasovDiagnostics
from genejax_refactor.kinetic.types import (
    KineticDynamicDiagnostics,
    KineticFullDiagnostics,
    KineticPreDynamicDiagnostics,
    KineticTermInputs,
)
from genejax_refactor.model import StaticModel
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4, StepResult
from genejax_refactor.runtime import RuntimePlan
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.stage import KineticFieldStageDiagnostics


class SectionedRk4Runner:
    """Model-bound RK4 runner with GeneJAX-style section JIT kernels."""

    def __init__(self, static_model: StaticModel, *, cached_collog=None):
        self.static_model = static_model
        self.static_plan = static_model.plans["static_vlasov"]
        self.collision_plan = static_model.plans["collision"]
        self.induction_plan = static_model.plans["induction"]
        self.field_solver = field_solver_for_model(static_model)
        self.ohm_solver = static_model.policies["field"].get("ohm_solver")
        self.ohm_input_runner = static_model.policies["field"].get("ohm_input_runner")
        self.field_predictor = self._field_predictor()
        if self.ohm_solver is None:
            raise ValueError("sectioned GMG RK runner requires an Ohm solve runner")
        if self.ohm_input_runner is None:
            self.ohm_input_runner = build_jitted_ohm_input_runner(static_model.ohm_arrays)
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

        @jax.jit
        def field_inputs_kernel(distribution):
            return maxwell_field_inputs_kernel(distribution, static_model.field_inputs_static)

        @jax.jit
        def pre_dynamic_kernel(distribution, phi, apar, bpar):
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
            return pre_dynamic.pre_dynamic

        def _total_rhs(pre_dynamic_rhs, distribution, epar):
            induction_inputs = KineticTermInputs(
                distribution=distribution,
                fields={"epar": epar},
                static_arrays=induction_arrays,
            )
            dynamic = build_dynamic_kinetic_rhs(induction_inputs, induction_plan=induction_plan)
            return pre_dynamic_rhs + dynamic.dynamic

        total_rhs_kernel = jax.jit(_total_rhs, donate_argnums=(0,))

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
        accumulated_distribution = jnp.asarray(state.distribution, dtype=jnp.float64)
        previous_derivative = None
        previous_field_guess = field_initial_guess_from_state(state)
        stage_diagnostics = []

        for stage_index, (node, weight) in enumerate(
            zip(CLASSICAL_RK4.nodes, CLASSICAL_RK4.weights, strict=True),
            start=1,
        ):
            if stage_index == 1:
                stage_distribution = jnp.asarray(state.distribution, dtype=jnp.float64)
                stage_fields = state.fields
            else:
                if previous_derivative is None:
                    raise RuntimeError("RK previous stage derivative is missing")
                stage_distribution = self.stage_update_kernel(
                    state.distribution,
                    previous_derivative,
                    jnp.asarray(node * plan.dt, dtype=jnp.float64),
                )
                previous_derivative = None
                stage_fields = FieldState(epar=previous_field_guess.epar)

            field_inputs = self._field_inputs(stage_distribution)
            raw_field_guess = previous_field_guess
            solver_field_guess = self._project_maxwell_guess(field_inputs, raw_field_guess)
            maxwell_outputs = self.field_solver(
                field_inputs,
                self.static_model.field_static,
                self.static_model.field_caches,
                initial_guess=solver_field_guess,
            )
            self._update_maxwell_predictor(maxwell_outputs, raw_field_guess)
            if stage_index != 1:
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
            )
            ohm_inputs = self.ohm_input_runner(stage_distribution, pre_dynamic_rhs)
            raw_epar_guess = previous_field_guess.epar
            solver_epar_guess = self._project_ohm_guess(ohm_inputs, raw_epar_guess)
            epar, ohm_diagnostics = self.ohm_solver(
                ohm_inputs,
                initial_guess=solver_epar_guess,
            )
            self._update_ohm_predictor(epar, raw_epar_guess)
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
            stage_diagnostics.append(self._stage_diagnostics(fields.diagnostics))
            derivative = self.total_rhs_kernel(pre_dynamic_rhs, stage_distribution, fields.epar)
            accumulated_update = (
                self.state_update_kernel
                if stage_index == 1
                else self.accumulated_update_kernel
            )
            accumulated_distribution = accumulated_update(
                accumulated_distribution,
                derivative,
                jnp.asarray(weight * plan.dt, dtype=jnp.float64),
            )
            previous_derivative = derivative
            previous_field_guess = field_initial_guess_from_outputs(fields)

        next_state = replace(
            state,
            distribution=accumulated_distribution,
            time=float(state.time + plan.dt),
            step=int(state.step + 1),
            fields=replace(state.fields, epar=previous_field_guess.epar),
        )
        final_state = solve_fields_for_state(
            self.static_model,
            next_state,
            initial_guess=previous_field_guess,
            materialize=False,
        )
        return StepResult(
            state=final_state,
            derivative=None,
            stage_diagnostics=tuple(stage_diagnostics),
        )

    def _field_predictor(self):
        config = self.static_model.policies["field"].get("recycle_predictor")
        if config is None or not config.enabled:
            return None
        return FieldRecyclePredictor(
            self.static_model.field_static,
            self.static_model.field_caches,
            config,
        )

    def _project_maxwell_guess(self, field_inputs: MaxwellFieldInputs, initial_guess):
        if self.field_predictor is None:
            return initial_guess
        return self.field_predictor.project_maxwell(field_inputs, initial_guess)

    def _update_maxwell_predictor(self, maxwell_outputs: FieldSolveOutputs, raw_guess) -> None:
        if self.field_predictor is not None:
            self.field_predictor.update_maxwell(maxwell_outputs, raw_guess)

    def _project_ohm_guess(self, ohm_inputs, initial_guess):
        if self.field_predictor is None:
            return initial_guess
        return self.field_predictor.project_ohm(ohm_inputs, initial_guess)

    def _update_ohm_predictor(self, epar, raw_guess) -> None:
        if self.field_predictor is not None:
            self.field_predictor.update_ohm(epar, raw_guess)

    def _field_inputs(self, distribution) -> MaxwellFieldInputs:
        co_qn, b_qn, b_amps_law, b_bpar = self.field_inputs_kernel(distribution)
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

    field_policy = plan.static_model.policies["field"]
    runner = field_policy.get("sectioned_rk4_runner")
    if runner is None:
        runner = SectionedRk4Runner(plan.static_model, cached_collog=plan.cached_collision_logarithm)
        field_policy["sectioned_rk4_runner"] = runner
    return runner
