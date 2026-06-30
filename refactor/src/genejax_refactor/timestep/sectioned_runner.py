"""Sectioned RK runners for production-style timestep execution."""

from __future__ import annotations

from dataclasses import replace
import os

import jax
import jax.numpy as jnp
import numpy as np

from genejax_refactor.field_solver.equations import (
    assemble_ampere_request,
    assemble_ohm_request,
    assemble_quasineutrality_request,
)
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs
from genejax_refactor.field_solver.inputs.builders import maxwell_field_inputs_kernel
from genejax_refactor.field_solver.operators import field_matvec_batched
from genejax_refactor.field_solver.equations.batching import stack_requests
from genejax_refactor.field_solver.galerkin import (
    field_residual_info,
    galerkin_residual_candidate,
    residual_deflation_candidate,
)
from genejax_refactor.field_solver.ohm import build_jitted_ohm_input_runner
from genejax_refactor.field_solver.predictor import FieldRecyclePredictor
from genejax_refactor.field_solver.stage.solve import (
    _solve_batched_field_system,
)
from genejax_refactor.field_solver.stage.direct import solve_field_requests_direct
from genejax_refactor.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    field_solver_for_model,
    solve_fields_for_state,
)
from genejax_refactor.field_solver.stage import EquationSolveDiagnostics, FieldSolveDiagnostics, FieldSolveOutputs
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
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4, ButcherTableau, StepResult
from genejax_refactor.runtime import RuntimePlan
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.source_injection import (
    add_external_kinetic_source,
    add_external_maxwell_source,
    add_external_ohm_source,
    stage_sources_for_plan,
)
from genejax_refactor.timestep.stage import KineticFieldStageDiagnostics


_GALERKIN_ROUNDOFF_RELATIVE_TOL = 1.0e-12


class SectionedRk4Runner:
    """Model-bound RK4 runner with GeneJAX-style section JIT kernels."""

    def __init__(
        self,
        static_model: StaticModel,
        *,
        tableau: ButcherTableau = CLASSICAL_RK4,
        cached_collog=None,
    ):
        self.static_model = static_model
        self.tableau = tableau
        self.static_plan = static_model.plans["static_vlasov"]
        self.collision_plan = static_model.plans["collision"]
        self.induction_plan = static_model.plans["induction"]
        self.field_solver_kind = str(static_model.policies["field"].get("solver", "gmg"))
        self.field_solver = field_solver_for_model(static_model)
        self.ohm_solver = static_model.policies["field"].get("ohm_solver")
        self.ohm_input_runner = static_model.policies["field"].get("ohm_input_runner")
        self.field_predictor = self._field_predictor()
        if self.ohm_solver is None and self.field_solver_kind != "direct":
            raise ValueError("sectioned GMG RK runner requires an Ohm solve runner")
        if self.ohm_input_runner is None:
            self.ohm_input_runner = build_jitted_ohm_input_runner(static_model.ohm_arrays)
        self.cached_collog = cached_collog
        self.experimental_ampere_cheb = _env_flag("GENEJAX_EXPERIMENTAL_AMPERE_CHEB")
        self.ampere_cheb_mode = os.environ.get("GENEJAX_AMPERE_CHEB_MODE", "replace").strip().lower()
        self.ampere_cheb_rank = _env_int("GENEJAX_AMPERE_CHEB_RANK", 4)
        self.ampere_cheb_steps = _env_int("GENEJAX_AMPERE_CHEB_STEPS", 4)
        self.ampere_cheb_accept_tol = _env_float("GENEJAX_AMPERE_CHEB_ACCEPT_TOL", 1.0e-3)
        self.ampere_cheb_refresh_interval = _env_int("GENEJAX_AMPERE_CHEB_REFRESH_INTERVAL", 0)
        self.ampere_cheb_damping = _env_float("GENEJAX_AMPERE_CHEB_DAMPING", 0.8)
        self.ampere_cheb_lambda_min_fraction = _env_float("GENEJAX_AMPERE_CHEB_LAMBDA_MIN_FRACTION", 0.01)
        self.ampere_cheb_lambda_max = _env_float("GENEJAX_AMPERE_CHEB_LAMBDA_MAX", 2.0)
        self.ampere_galerkin_order = _env_int("GENEJAX_AMPERE_GALERKIN_ORDER", 3)
        self.ampere_gate_trace_file = os.environ.get("GENEJAX_AMPERE_GATE_TRACE_FILE", "").strip()
        self._ampere_endpoint_history = []
        self._ampere_field_defect_history = []
        self._ampere_source_defect_history = []
        self._ampere_endpoint_count = 0
        self.experimental_qn_galerkin = _env_flag("GENEJAX_EXPERIMENTAL_QN_GALERKIN")
        self.qn_galerkin_rank = _env_int("GENEJAX_QN_GALERKIN_RANK", 4)
        self.qn_galerkin_order = _env_int("GENEJAX_QN_GALERKIN_ORDER", 3)
        self.qn_galerkin_accept_tol = _env_float("GENEJAX_QN_GALERKIN_ACCEPT_TOL", 1.0e-2)
        self.qn_galerkin_refresh_interval = _env_int("GENEJAX_QN_GALERKIN_REFRESH_INTERVAL", 0)
        self._qn_endpoint_history = []
        self._qn_field_defect_history = []
        self._qn_source_defect_history = []
        self._qn_endpoint_count = 0
        self.qn_galerkin_stats = {"exact": 0, "approx_accepted": 0, "fallback": 0}
        self.experimental_ohm_galerkin = False
        self.ohm_galerkin_rank = _env_int("GENEJAX_OHM_GALERKIN_RANK", 4)
        self.ohm_galerkin_order = _env_int("GENEJAX_OHM_GALERKIN_ORDER", 3)
        self.ohm_galerkin_accept_tol = _env_float("GENEJAX_OHM_GALERKIN_ACCEPT_TOL", 1.0e-2)
        self.ohm_galerkin_refresh_interval = _env_int("GENEJAX_OHM_GALERKIN_REFRESH_INTERVAL", 0)
        self._ohm_endpoint_history = []
        self._ohm_field_defect_history = []
        self._ohm_source_defect_history = []
        self._ohm_endpoint_count = 0
        self.ohm_galerkin_stats = {"exact": 0, "approx_accepted": 0, "fallback": 0}
        self.ampere_cheb_stats = {
            "exact": 0,
            "approx_accepted": 0,
            "gmg_initial_guess": 0,
            "fallback": 0,
        }
        self.galerkin_events = []
        self.stage_trace_file = os.environ.get("GENEJAX_STAGE_TRACE_FILE", "").strip()
        self._trace_stage_index = None
        self._trace_stage_time = None
        self._make_kernels()

    def _make_kernels(self) -> None:
        static_model = self.static_model
        field_static = static_model.field_static
        field_caches = static_model.field_caches
        field_policy = static_model.policies["field"]["policy"]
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

        def _quasineutrality_batch(co_qn, b_qn):
            n_phi = int(co_qn.shape[0])
            requests = tuple(
                assemble_quasineutrality_request(
                    co_qn[phi_index],
                    b_qn[phi_index],
                    field_static,
                    field_caches,
                )
                for phi_index in range(n_phi)
            )
            return stack_requests(requests)

        def _ampere_batch(b_amps_law):
            n_phi = int(b_amps_law.shape[0])
            requests = tuple(
                assemble_ampere_request(b_amps_law[phi_index], field_static, field_caches)
                for phi_index in range(n_phi)
            )
            return stack_requests(requests)

        def _ohm_batch(lambda_ohm, b_ohm):
            n_phi = int(b_ohm.shape[0])
            requests = tuple(
                assemble_ohm_request(
                    lambda_ohm[phi_index],
                    b_ohm[phi_index],
                    field_static,
                    field_caches,
                )
                for phi_index in range(n_phi)
            )
            return stack_requests(requests)

        def _solve_gmg_batch(batch, x0, n_phi: int):
            solution, info = _solve_batched_field_system(
                batch["coeffs"],
                batch["rhs"],
                batch["diag"],
                field_static,
                policy=field_policy,
                level_operators=batch["level_operators"],
                x0=x0,
                batch_shape=(int(n_phi),),
            )
            return (
                solution,
                info["max_residual_norm"],
                info["max_relative_residual"],
                info["iterations"],
            )

        @jax.jit
        def quasineutrality_solver_kernel(co_qn, b_qn, guess_phi):
            batch = _quasineutrality_batch(co_qn, b_qn)
            return _solve_gmg_batch(batch, guess_phi, int(co_qn.shape[0]))

        @jax.jit
        def ampere_gmg_solver_kernel(b_amps_law, guess_apar):
            batch = _ampere_batch(b_amps_law)
            return _solve_gmg_batch(batch, guess_apar, int(b_amps_law.shape[0]))

        @jax.jit
        def ohm_gmg_solver_kernel(lambda_ohm, b_ohm, guess_epar):
            batch = _ohm_batch(lambda_ohm, b_ohm)
            return _solve_gmg_batch(batch, guess_epar, int(b_ohm.shape[0]))

        @jax.jit
        def ampere_cheb_kernel(b_amps_law, guess_apar, basis):
            batch = _ampere_batch(b_amps_law)
            x = residual_deflation_candidate(batch["coeffs"], batch["rhs"], guess_apar, basis, field_static)
            safe_diag = _safe_diag(batch["diag"])
            high = float(self.ampere_cheb_lambda_max)
            low = max(float(self.ampere_cheb_lambda_min_fraction) * high, 1.0e-12)
            center = 0.5 * (high + low)
            radius = 0.5 * (high - low)
            for k in range(int(self.ampere_cheb_steps)):
                theta = center + radius * jnp.cos(
                    jnp.pi * (float(k) + 0.5) / float(max(int(self.ampere_cheb_steps), 1))
                )
                residual = batch["rhs"] - field_matvec_batched(batch["coeffs"], x, field_static)
                x = x + jnp.asarray(float(self.ampere_cheb_damping), dtype=jnp.float64) * residual / (
                    jnp.asarray(theta, dtype=jnp.float64) * safe_diag
                )
            candidate_residual, candidate_relative, candidate_ax_norm = field_residual_info(
                batch["coeffs"], batch["rhs"], x, field_static
            )
            initial_residual, initial_relative, initial_ax_norm = field_residual_info(
                batch["coeffs"], batch["rhs"], guess_apar, field_static
            )
            return (
                x,
                candidate_residual,
                candidate_relative,
                initial_relative,
                initial_residual,
                initial_ax_norm,
                candidate_ax_norm,
            )

        @jax.jit
        def qn_galerkin_kernel(co_qn, b_qn, guess_phi, basis):
            batch = _quasineutrality_batch(co_qn, b_qn)
            x, candidate_residual, candidate_relative, initial_relative, *_ = galerkin_residual_candidate(
                batch["coeffs"],
                batch["rhs"],
                guess_phi,
                basis,
                field_static,
            )
            return x, candidate_residual, candidate_relative, initial_relative

        @jax.jit
        def ohm_galerkin_kernel(lambda_ohm, b_ohm, guess_epar, basis):
            batch = _ohm_batch(lambda_ohm, b_ohm)
            x, candidate_residual, candidate_relative, initial_relative, *_ = galerkin_residual_candidate(
                batch["coeffs"],
                batch["rhs"],
                guess_epar,
                basis,
                field_static,
            )
            return x, candidate_residual, candidate_relative, initial_relative

        def _state_update(distribution, derivative, scale):
            return (
                jnp.asarray(distribution, dtype=jnp.float64)
                + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64)
            )

        state_update_kernel = jax.jit(_state_update)
        # After the first RK accumulation, the accumulated buffer is no longer
        # needed as an input once the updated accumulated state is produced.
        accumulated_update_kernel = jax.jit(_state_update, donate_argnums=(0,))

        self.field_inputs_kernel = field_inputs_kernel
        self.pre_dynamic_kernel = pre_dynamic_kernel
        self.total_rhs_kernel = total_rhs_kernel
        self.quasineutrality_solver_kernel = quasineutrality_solver_kernel
        self.ampere_gmg_solver_kernel = ampere_gmg_solver_kernel
        self.ampere_cheb_kernel = ampere_cheb_kernel
        self.ohm_gmg_solver_kernel = ohm_gmg_solver_kernel
        self.qn_galerkin_kernel = qn_galerkin_kernel
        self.ohm_galerkin_kernel = ohm_galerkin_kernel
        self.state_update_kernel = state_update_kernel
        self.accumulated_update_kernel = accumulated_update_kernel

    def step(self, plan: RuntimePlan, state: DynamicState) -> StepResult:
        accumulated_distribution = jnp.asarray(state.distribution, dtype=jnp.float64)
        derivatives = []
        previous_field_guess = field_initial_guess_from_state(state)
        stage_diagnostics = []
        tableau = getattr(self, "tableau", CLASSICAL_RK4)

        for stage_index, (node, weight) in enumerate(
            zip(tableau.nodes, tableau.weights, strict=True),
            start=1,
        ):
            if stage_index == 1:
                stage_distribution = jnp.asarray(state.distribution, dtype=jnp.float64)
                stage_fields = state.fields
            else:
                stage_distribution = self._stage_distribution(
                    state.distribution,
                    derivatives,
                    coefficients=tableau.stage_coefficients[stage_index - 1],
                    dt=float(plan.dt),
                )
                stage_fields = FieldState(epar=previous_field_guess.epar)

            field_inputs = self._field_inputs(stage_distribution)
            stage_time = float(state.time + float(node) * plan.dt)
            source_stage = replace(
                state,
                time=stage_time,
                distribution=stage_distribution,
            )
            stage_sources = stage_sources_for_plan(
                plan,
                base_state=state,
                stage_state=source_stage,
                stage_time=stage_time,
                stage_index=stage_index,
            )
            field_inputs = add_external_maxwell_source(field_inputs, stage_sources.maxwell)
            self._trace_stage_index = stage_index
            self._trace_stage_time = stage_time
            if getattr(self, "experimental_ampere_cheb", False) and stage_index == 1:
                self._ensure_ampere_endpoint_history(state.time, state.fields.apar, field_inputs.b_amps_law)
            if getattr(self, "experimental_qn_galerkin", False) and stage_index == 1:
                self._ensure_qn_endpoint_history(state.time, state.fields.phi, field_inputs.b_qn)
            if getattr(self, "experimental_ampere_cheb", False):
                maxwell_outputs = self._solve_maxwell_with_ampere_cheb(
                    field_inputs,
                    previous_field_guess,
                    stage_time=stage_time,
                )
            else:
                maxwell_outputs = self.field_solver(
                    field_inputs,
                    self.static_model.field_static,
                    self.static_model.field_caches,
                    initial_guess=previous_field_guess,
                )
            if stage_index != 1 or stage_sources.maxwell is not None:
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
            ohm_inputs = add_external_ohm_source(ohm_inputs, stage_sources.ohm)
            if getattr(self, "experimental_ohm_galerkin", False) and stage_index == 1:
                self._ensure_ohm_endpoint_history(state.time, state.fields.epar, ohm_inputs.b_ohm)
            raw_epar_guess = previous_field_guess.epar
            solver_epar_guess = self._project_ohm_guess(ohm_inputs, raw_epar_guess)
            if getattr(self, "experimental_ohm_galerkin", False):
                epar, ohm_diagnostics = self._solve_ohm_galerkin_or_gmg(
                    ohm_inputs,
                    solver_epar_guess,
                    stage_time=stage_time,
                )
            else:
                if getattr(self, "field_solver_kind", "gmg") == "direct":
                    epar, ohm_diagnostics = self._solve_ohm_gmg(
                        ohm_inputs,
                        solver_epar_guess,
                    )
                else:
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
            derivative = add_external_kinetic_source(derivative, stage_sources.kinetic)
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
            derivatives.append(derivative)
            previous_field_guess = field_initial_guess_from_outputs(fields)

        next_state = replace(
            state,
            distribution=accumulated_distribution,
            time=float(state.time + plan.dt),
            step=int(state.step + 1),
            fields=replace(state.fields, epar=previous_field_guess.epar),
        )
        endpoint_sources = stage_sources_for_plan(
            plan,
            base_state=state,
            stage_state=next_state,
            stage_time=float(state.time + plan.dt),
            stage_index=0,
            is_endpoint=True,
        )
        final_state = _solve_fields_for_state_with_optional_source(
            self.static_model,
            next_state,
            initial_guess=previous_field_guess,
            maxwell_source=endpoint_sources.maxwell,
            materialize=False,
        )
        if getattr(self, "experimental_ohm_galerkin", False):
            final_state = self._refresh_endpoint_ohm(final_state, previous_field_guess.epar)
        if getattr(self, "experimental_ampere_cheb", False):
            final_field_inputs = self._field_inputs(final_state.distribution)
            self._remember_ampere_endpoint(
                final_state.time,
                final_state.fields.apar,
                final_field_inputs.b_amps_law,
            )
            if getattr(self, "experimental_qn_galerkin", False):
                self._remember_qn_endpoint(
                    final_state.time,
                    final_state.fields.phi,
                    final_field_inputs.b_qn,
                )
        elif getattr(self, "experimental_qn_galerkin", False):
            final_field_inputs = self._field_inputs(final_state.distribution)
            self._remember_qn_endpoint(
                final_state.time,
                final_state.fields.phi,
                final_field_inputs.b_qn,
            )
        return StepResult(
            state=final_state,
            derivative=None,
            stage_diagnostics=tuple(stage_diagnostics),
        )

    def _stage_distribution(
        self,
        distribution,
        derivatives,
        *,
        coefficients: tuple[float, ...],
        dt: float,
    ):
        if len(coefficients) != len(derivatives):
            raise RuntimeError(
                f"RK stage coefficient count {len(coefficients)} does not match derivative count {len(derivatives)}"
            )
        stage_distribution = jnp.asarray(distribution, dtype=jnp.float64)
        for derivative, coefficient in zip(derivatives, coefficients, strict=True):
            if coefficient != 0.0:
                stage_distribution = self.state_update_kernel(
                    stage_distribution,
                    derivative,
                    jnp.asarray(coefficient * dt, dtype=jnp.float64),
                )
        return stage_distribution

    def _solve_maxwell_with_ampere_cheb(self, field_inputs: MaxwellFieldInputs, initial_guess, *, stage_time: float):
        if getattr(self, "experimental_qn_galerkin", False):
            phi, qn_diagnostics = self._solve_quasineutrality_galerkin_or_gmg(
                field_inputs,
                initial_guess,
                stage_time=stage_time,
            )
        else:
            phi, qn_diagnostics = self._solve_quasineutrality_gmg(field_inputs, initial_guess)
        apar, ampere_diagnostics = self._solve_ampere_cheb_or_gmg(
            field_inputs,
            initial_guess,
            stage_time=stage_time,
        )
        bpar_mode = self.static_model.policies["field"]["policy"].bpar_mode
        if bpar_mode == "source":
            bpar = field_inputs.b_bpar
        elif bpar_mode == "zero":
            bpar = jnp.zeros_like(field_inputs.b_bpar)
        else:
            raise ValueError(f"unsupported bpar_mode: {bpar_mode!r}")
        return FieldSolveOutputs(
            phi=phi,
            apar=apar,
            bpar=bpar,
            epar=None,
            diagnostics=FieldSolveDiagnostics(
                quasineutrality=qn_diagnostics,
                ampere=ampere_diagnostics,
            ),
        )

    def _solve_quasineutrality_gmg(self, field_inputs: MaxwellFieldInputs, initial_guess):
        if self.field_solver_kind == "direct":
            return self._solve_quasineutrality_direct(field_inputs)
        guess_phi = (
            jnp.zeros_like(field_inputs.b_qn)
            if initial_guess.phi is None
            else jnp.asarray(initial_guess.phi, dtype=jnp.float64)
        )
        solution, residual, relative, iterations = self.quasineutrality_solver_kernel(
            field_inputs.co_qn,
            field_inputs.b_qn,
            guess_phi,
        )
        return solution, EquationSolveDiagnostics(residual, relative, iterations)

    def _solve_quasineutrality_direct(self, field_inputs: MaxwellFieldInputs):
        n_phi = int(field_inputs.b_qn.shape[0])
        requests = tuple(
            assemble_quasineutrality_request(
                field_inputs.co_qn[phi_index],
                field_inputs.b_qn[phi_index],
                self.static_model.field_static,
                self.static_model.field_caches,
            )
            for phi_index in range(n_phi)
        )
        solution, diagnostics = solve_field_requests_direct(requests, self.static_model.field_static)
        self._trace_direct_requests("qn", requests, solution)
        return jnp.asarray(solution, dtype=jnp.float64), diagnostics

    def _solve_quasineutrality_galerkin_or_gmg(
        self,
        field_inputs: MaxwellFieldInputs,
        initial_guess,
        *,
        stage_time: float,
    ):
        x0 = (
            jnp.zeros_like(field_inputs.b_qn)
            if initial_guess.phi is None
            else jnp.asarray(initial_guess.phi, dtype=jnp.float64)
        )
        predicted = self._predict_qn_field(stage_time, x0)
        rank = int(self.qn_galerkin_rank)
        force_refresh = (
            rank <= 0
            or not _galerkin_history_ready(
                endpoint_count=self._qn_endpoint_count,
                defect_count=len(self._qn_field_defect_history),
                rank=rank,
            )
            or (
                int(self.qn_galerkin_refresh_interval) > 0
                and (self.qn_galerkin_stats["exact"] + self.qn_galerkin_stats["approx_accepted"])
                % int(self.qn_galerkin_refresh_interval)
                == 0
            )
        )
        if force_refresh:
            solution, diagnostics = self._solve_quasineutrality_gmg(field_inputs, replace(initial_guess, phi=predicted))
            self.qn_galerkin_stats["exact"] += 1
            self._record_galerkin_event(
                equation="quasineutrality",
                decision="exact",
                relative=diagnostics.max_relative_residual,
                initial_relative=None,
            )
            return solution, diagnostics

        basis = jnp.stack(self._qn_field_defect_history[-rank:], axis=-1)
        candidate, residual, relative, initial_relative = self.qn_galerkin_kernel(
            field_inputs.co_qn,
            field_inputs.b_qn,
            predicted,
            basis,
        )
        accepted = _as_bool(
            _galerkin_candidate_accepted(
                relative,
                initial_relative,
                self.qn_galerkin_accept_tol,
            )
        )
        if accepted:
            self.qn_galerkin_stats["approx_accepted"] += 1
            self._record_galerkin_event(
                equation="quasineutrality",
                decision="accepted",
                relative=relative,
                initial_relative=initial_relative,
            )
            return candidate, EquationSolveDiagnostics(
                residual,
                relative,
                jnp.asarray(0, dtype=jnp.int32),
            )

        solution, diagnostics = self._solve_quasineutrality_gmg(field_inputs, replace(initial_guess, phi=predicted))
        self.qn_galerkin_stats["fallback"] += 1
        self._record_galerkin_event(
            equation="quasineutrality",
            decision="fallback",
            relative=relative,
            initial_relative=initial_relative,
        )
        return solution, diagnostics

    def _solve_ampere_cheb_or_gmg(self, field_inputs: MaxwellFieldInputs, initial_guess, *, stage_time: float):
        x0 = (
            jnp.zeros_like(field_inputs.b_amps_law)
            if initial_guess.apar is None
            else jnp.asarray(initial_guess.apar, dtype=jnp.float64)
        )
        predicted = self._predict_ampere_field(stage_time, x0)
        self._trace_ampere_predict(predicted)
        rank = int(self.ampere_cheb_rank)
        force_refresh = (
            (
                rank > 0
                and not _galerkin_history_ready(
                    endpoint_count=self._ampere_endpoint_count,
                    defect_count=len(self._ampere_field_defect_history),
                    rank=rank,
                )
            )
            or (
                int(self.ampere_cheb_refresh_interval) > 0
                and (self.ampere_cheb_stats["exact"] + self.ampere_cheb_stats["approx_accepted"]) % int(self.ampere_cheb_refresh_interval) == 0
            )
        )
        if force_refresh:
            solution, diagnostics = self._solve_ampere_gmg(field_inputs.b_amps_law, predicted)
            self._trace_ampere_exact(
                source="exact",
                rhs=field_inputs.b_amps_law,
                guess=predicted,
                solution=solution,
                relative=diagnostics.max_relative_residual,
            )
            self.ampere_cheb_stats["exact"] += 1
            self._record_galerkin_event(
                equation="ampere",
                decision="exact",
                relative=diagnostics.max_relative_residual,
                initial_relative=None,
            )
            return solution, diagnostics

        basis = (
            jnp.zeros(predicted.shape + (0,), dtype=jnp.float64)
            if rank == 0
            else jnp.stack(self._ampere_field_defect_history[-rank:], axis=-1)
        )
        (
            candidate,
            residual,
            relative,
            initial_relative,
            initial_residual,
            initial_ax_norm,
            candidate_ax_norm,
        ) = self.ampere_cheb_kernel(
            field_inputs.b_amps_law,
            predicted,
            basis,
        )
        accepted_for_trace = _as_bool(
            _galerkin_candidate_accepted(
                relative,
                initial_relative,
                self.ampere_cheb_accept_tol,
            )
        )
        self._trace_ampere_gate(
            rhs=field_inputs.b_amps_law,
            guess=predicted,
            candidate=candidate,
            initial_relative=initial_relative,
            candidate_relative=relative,
            initial_residual=initial_residual,
            candidate_residual=residual,
            initial_ax_norm=initial_ax_norm,
            candidate_ax_norm=candidate_ax_norm,
            accepted=accepted_for_trace,
        )
        if self.ampere_cheb_mode in {"initial_guess", "gmg_initial_guess", "guess"}:
            solution, diagnostics = self._solve_ampere_gmg(field_inputs.b_amps_law, candidate)
            self.ampere_cheb_stats["gmg_initial_guess"] += 1
            self._record_galerkin_event(
                equation="ampere",
                decision="gmg_initial_guess",
                relative=relative,
                initial_relative=initial_relative,
            )
            return solution, diagnostics
        if float(self.ampere_cheb_accept_tol) <= 0.0:
            self.ampere_cheb_stats["approx_accepted"] += 1
            self._record_galerkin_event(
                equation="ampere",
                decision="accepted",
                relative=relative,
                initial_relative=initial_relative,
            )
            return candidate, EquationSolveDiagnostics(
                max_residual_norm=residual,
                max_relative_residual=relative,
                iterations=jnp.asarray(self.ampere_cheb_steps, dtype=jnp.int32),
            )
        accepted = accepted_for_trace
        if accepted:
            self.ampere_cheb_stats["approx_accepted"] += 1
            self._record_galerkin_event(
                equation="ampere",
                decision="accepted",
                relative=relative,
                initial_relative=initial_relative,
            )
            return candidate, EquationSolveDiagnostics(
                residual,
                relative,
                jnp.asarray(self.ampere_cheb_steps, dtype=jnp.int32),
            )

        solution, diagnostics = self._solve_ampere_gmg(field_inputs.b_amps_law, predicted)
        self._trace_ampere_exact(
            source="fallback",
            rhs=field_inputs.b_amps_law,
            guess=predicted,
            solution=solution,
            relative=diagnostics.max_relative_residual,
        )
        self.ampere_cheb_stats["fallback"] += 1
        self._record_galerkin_event(
            equation="ampere",
            decision="fallback",
            relative=relative,
            initial_relative=initial_relative,
        )
        return solution, diagnostics

    def _record_galerkin_event(
        self,
        *,
        equation: str,
        decision: str,
        relative,
        initial_relative,
    ) -> None:
        self.galerkin_events.append(
            {
                "time": float(self._trace_stage_time or 0.0),
                "stage": int(self._trace_stage_index or -1),
                "equation": str(equation),
                "decision": str(decision),
                "relative": _max_scalar(relative),
                "initial_relative": None if initial_relative is None else _max_scalar(initial_relative),
            }
        )

    def _trace_ampere_gate(
        self,
        *,
        rhs,
        guess,
        candidate,
        initial_relative,
        candidate_relative,
        initial_residual,
        candidate_residual,
        initial_ax_norm,
        candidate_ax_norm,
        accepted: bool,
    ) -> None:
        if not self.ampere_gate_trace_file:
            return
        rhs_norm = self._max_ampere_norm(rhs)
        guess_norm = self._max_ampere_norm(guess)
        candidate_norm = self._max_ampere_norm(candidate)
        with open(self.ampere_gate_trace_file, "a", encoding="utf-8") as handle:
            handle.write(
                "GENEJAX_AMPERE_GATE "
                f"t={float(self._trace_stage_time or 0.0):.16e} "
                f"stage={int(self._trace_stage_index or -1)} "
                f"initial={float(jax.device_get(initial_relative)):.16e} "
                f"candidate={float(jax.device_get(candidate_relative)):.16e} "
                f"initial_res_norm={float(jax.device_get(initial_residual)):.16e} "
                f"candidate_res_norm={float(jax.device_get(candidate_residual)):.16e} "
                f"rhs_norm={rhs_norm:.16e} "
                f"initial_ax_norm={float(jax.device_get(initial_ax_norm)):.16e} "
                f"candidate_ax_norm={float(jax.device_get(candidate_ax_norm)):.16e} "
                f"guess_norm={guess_norm:.16e} "
                f"candidate_norm={candidate_norm:.16e} "
                f"pass={accepted}\n"
            )

    def _trace_ampere_exact(self, *, source: str, rhs, guess, solution, relative) -> None:
        if not self.ampere_gate_trace_file:
            return
        with open(self.ampere_gate_trace_file, "a", encoding="utf-8") as handle:
            handle.write(
                "GENEJAX_AMPERE_EXACT "
                f"t={float(self._trace_stage_time or 0.0):.16e} "
                f"stage={int(self._trace_stage_index or -1)} "
                f"source={source} "
                f"rel={float(np.max(np.asarray(jax.device_get(relative), dtype=np.float64))):.16e} "
                f"rhs_norm={self._max_ampere_norm(rhs):.16e} "
                f"guess_norm={self._max_ampere_norm(guess):.16e} "
                f"solution_norm={self._max_ampere_norm(solution):.16e}\n"
            )

    def _trace_ampere_predict(self, predicted) -> None:
        if not self.ampere_gate_trace_file:
            return
        order = min(
            max(int(self.ampere_galerkin_order), 0),
            max(len(self._ampere_endpoint_history) - 1, 0),
        )
        points = self._ampere_endpoint_history[-(order + 1) :] if self._ampere_endpoint_history else []
        history = ",".join(
            f"{float(point[0]):.16e}:{self._max_ampere_norm(point[1]):.16e}"
            for point in points
        )
        rank = min(int(self.ampere_cheb_rank), len(self._ampere_field_defect_history))
        defects = ",".join(
            f"{self._max_ampere_norm(defect):.16e}"
            for defect in self._ampere_field_defect_history[-rank:]
        )
        with open(self.ampere_gate_trace_file, "a", encoding="utf-8") as handle:
            handle.write(
                "GENEJAX_AMPERE_PREDICT "
                f"t={float(self._trace_stage_time or 0.0):.16e} "
                f"stage={int(self._trace_stage_index or -1)} "
                f"hist_count={len(self._ampere_endpoint_history)} "
                f"defect_count={len(self._ampere_field_defect_history)} "
                f"predicted_norm={self._max_ampere_norm(predicted):.16e} "
                f"history={history} "
                f"defects={defects}\n"
            )

    def _max_ampere_norm(self, values) -> float:
        arr = np.asarray(jax.device_get(values), dtype=np.float64)
        inner0 = self.static_model.field_static.field_solver_arrays["inner0"]
        packed = arr[:, inner0]
        return float(np.max(np.linalg.norm(packed.reshape((packed.shape[0], -1)), axis=1)))

    def _solve_ampere_gmg(self, b_amps_law, x0):
        if self.field_solver_kind == "direct":
            return self._solve_ampere_direct(b_amps_law)
        solution, residual, relative, iterations = self.ampere_gmg_solver_kernel(b_amps_law, x0)
        return solution, EquationSolveDiagnostics(residual, relative, iterations)

    def _solve_ampere_direct(self, b_amps_law):
        n_phi = int(b_amps_law.shape[0])
        requests = tuple(
            assemble_ampere_request(
                b_amps_law[phi_index],
                self.static_model.field_static,
                self.static_model.field_caches,
            )
            for phi_index in range(n_phi)
        )
        solution, diagnostics = solve_field_requests_direct(requests, self.static_model.field_static)
        self._trace_direct_requests("ampere", requests, solution)
        return jnp.asarray(solution, dtype=jnp.float64), diagnostics

    def _refresh_endpoint_ohm(self, state: DynamicState, initial_guess):
        pre_dynamic_rhs = self.pre_dynamic_kernel(
            state.distribution,
            state.fields.phi,
            state.fields.apar,
            state.fields.bpar,
        )
        ohm_inputs = self.ohm_input_runner(state.distribution, pre_dynamic_rhs)
        guess = (
            jnp.zeros_like(ohm_inputs.b_ohm)
            if initial_guess is None
            else jnp.asarray(initial_guess, dtype=jnp.float64)
        )
        epar, _diagnostics = self._solve_ohm_gmg(ohm_inputs, guess)
        self._remember_ohm_endpoint(state.time, epar, ohm_inputs.b_ohm)
        return replace(state, fields=replace(state.fields, epar=epar))

    def _solve_ohm_galerkin_or_gmg(self, ohm_inputs, initial_guess, *, stage_time: float):
        x0 = (
            jnp.zeros_like(ohm_inputs.b_ohm)
            if initial_guess is None
            else jnp.asarray(initial_guess, dtype=jnp.float64)
        )
        predicted = self._predict_ohm_field(stage_time, x0)
        rank = int(self.ohm_galerkin_rank)
        force_refresh = (
            rank <= 0
            or not _galerkin_history_ready(
                endpoint_count=self._ohm_endpoint_count,
                defect_count=len(self._ohm_field_defect_history),
                rank=rank,
            )
            or (
                int(self.ohm_galerkin_refresh_interval) > 0
                and (self.ohm_galerkin_stats["exact"] + self.ohm_galerkin_stats["approx_accepted"])
                % int(self.ohm_galerkin_refresh_interval)
                == 0
            )
        )
        if force_refresh:
            solution, diagnostics = self._solve_ohm_gmg(ohm_inputs, predicted)
            self._remember_ohm_endpoint(stage_time, solution, ohm_inputs.b_ohm)
            self.ohm_galerkin_stats["exact"] += 1
            return solution, diagnostics

        basis = jnp.stack(self._ohm_field_defect_history[-rank:], axis=-1)
        candidate, residual, relative, initial_relative = self.ohm_galerkin_kernel(
            ohm_inputs.lambda_ohm,
            ohm_inputs.b_ohm,
            predicted,
            basis,
        )
        accepted = _as_bool(
            _galerkin_candidate_accepted(
                relative,
                initial_relative,
                self.ohm_galerkin_accept_tol,
            )
        )
        if accepted:
            self.ohm_galerkin_stats["approx_accepted"] += 1
            return candidate, EquationSolveDiagnostics(
                residual,
                relative,
                jnp.asarray(0, dtype=jnp.int32),
            )

        solution, diagnostics = self._solve_ohm_gmg(ohm_inputs, predicted)
        self._remember_ohm_endpoint(stage_time, solution, ohm_inputs.b_ohm)
        self.ohm_galerkin_stats["fallback"] += 1
        return solution, diagnostics

    def _solve_ohm_gmg(self, ohm_inputs, x0):
        if self.field_solver_kind == "direct":
            return self._solve_ohm_direct(ohm_inputs)
        solution, residual, relative, iterations = self.ohm_gmg_solver_kernel(
            ohm_inputs.lambda_ohm,
            ohm_inputs.b_ohm,
            x0,
        )
        return solution, EquationSolveDiagnostics(residual, relative, iterations)

    def _solve_ohm_direct(self, ohm_inputs):
        n_phi = int(ohm_inputs.b_ohm.shape[0])
        requests = tuple(
            assemble_ohm_request(
                ohm_inputs.lambda_ohm[phi_index],
                ohm_inputs.b_ohm[phi_index],
                self.static_model.field_static,
                self.static_model.field_caches,
            )
            for phi_index in range(n_phi)
        )
        solution, diagnostics = solve_field_requests_direct(requests, self.static_model.field_static)
        self._trace_direct_requests("ohm", requests, solution)
        return jnp.asarray(solution, dtype=jnp.float64), diagnostics

    def _trace_direct_requests(self, equation: str, requests, solution) -> None:
        if not self.stage_trace_file:
            return
        batch = stack_requests(requests)
        rhs = jnp.asarray(batch["rhs"], dtype=jnp.float64)
        x = jnp.asarray(solution, dtype=jnp.float64)
        ax = field_matvec_batched(batch["coeffs"], x, self.static_model.field_static)
        inner0 = self.static_model.field_static.field_solver_arrays["inner0"]

        def max_plane_norm(values) -> float:
            arr = np.asarray(jax.device_get(values[:, inner0]), dtype=np.float64)
            return float(np.max(np.linalg.norm(arr.reshape((arr.shape[0], -1)), axis=1)))

        rhs_norm = max_plane_norm(rhs)
        field_norm = max_plane_norm(x)
        ax_norm = max_plane_norm(ax)
        residual_norm = max_plane_norm(rhs - ax)
        relative = residual_norm / max(rhs_norm, 1.0e-300)
        with open(self.stage_trace_file, "a", encoding="utf-8") as handle:
            handle.write(
                "GENEJAX_STAGE_TRACE "
                f"t={float(self._trace_stage_time or 0.0):.16e} "
                f"stage={int(self._trace_stage_index or -1)} "
                f"eq={equation} source=direct_exact "
                f"rhs_norm={rhs_norm:.16e} ax_norm={ax_norm:.16e} "
                f"field_norm={field_norm:.16e} res_norm={residual_norm:.16e} "
                f"rel={relative:.16e}\n"
            )

    def _predict_ampere_field(self, time: float, fallback):
        return self._predict_ampere_history_value(time, index=1, fallback=fallback)

    def _predict_ampere_source(self, time: float, fallback):
        return self._predict_ampere_history_value(time, index=2, fallback=fallback)

    def _predict_qn_field(self, time: float, fallback):
        return self._predict_history_value(
            self._qn_endpoint_history,
            time,
            index=1,
            fallback=fallback,
            order=int(self.qn_galerkin_order),
        )

    def _predict_qn_source(self, time: float, fallback):
        return self._predict_history_value(
            self._qn_endpoint_history,
            time,
            index=2,
            fallback=fallback,
            order=int(self.qn_galerkin_order),
        )

    def _predict_ohm_field(self, time: float, fallback):
        return self._predict_history_value(
            self._ohm_endpoint_history,
            time,
            index=1,
            fallback=fallback,
            order=int(self.ohm_galerkin_order),
        )

    def _predict_ohm_source(self, time: float, fallback):
        return self._predict_history_value(
            self._ohm_endpoint_history,
            time,
            index=2,
            fallback=fallback,
            order=int(self.ohm_galerkin_order),
        )

    def _predict_ampere_history_value(self, time: float, *, index: int, fallback):
        return self._predict_history_value(
            self._ampere_endpoint_history,
            time,
            index=index,
            fallback=fallback,
            order=int(self.ampere_galerkin_order),
        )

    def _predict_history_value(self, history, time: float, *, index: int, fallback, order: int):
        if not history:
            return jnp.asarray(fallback, dtype=jnp.float64)
        order = min(max(int(order), 0), len(history) - 1)
        points = history[-(order + 1) :]
        result = jnp.zeros_like(jnp.asarray(points[-1][index], dtype=jnp.float64))
        for point_index, (point_time, *values) in enumerate(points):
            weight = 1.0
            for other_index, (other_time, *_other_values) in enumerate(points):
                if other_index == point_index:
                    continue
                denominator = float(point_time) - float(other_time)
                if denominator == 0.0:
                    raise ValueError("duplicate Ampere endpoint history times are not allowed")
                weight *= (float(time) - float(other_time)) / denominator
            result = result + jnp.asarray(weight, dtype=jnp.float64) * jnp.asarray(values[index - 1], dtype=jnp.float64)
        return result

    def _ensure_qn_endpoint_history(self, time: float, phi, source) -> None:
        self._ensure_endpoint_history(
            self._qn_endpoint_history,
            time,
            phi,
            source,
            max_len=max(int(self.qn_galerkin_order) + 1, 1),
        )

    def _ensure_ohm_endpoint_history(self, time: float, epar, source) -> None:
        self._ensure_endpoint_history(
            self._ohm_endpoint_history,
            time,
            epar,
            source,
            max_len=max(int(self.ohm_galerkin_order) + 1, 1),
        )

    def _ensure_endpoint_history(self, history, time: float, field, source, *, max_len: int) -> None:
        if field is None or source is None:
            return
        item = (
            float(time),
            jnp.asarray(field, dtype=jnp.float64),
            jnp.asarray(source, dtype=jnp.float64),
        )
        if history and float(history[-1][0]) == float(time):
            history[-1] = item
            return
        history.append(item)
        if len(history) > max_len:
            del history[: len(history) - max_len]

    def _ensure_ampere_endpoint_history(self, time: float, apar, source) -> None:
        if apar is None or source is None:
            return
        if self._ampere_endpoint_history and float(self._ampere_endpoint_history[-1][0]) == float(time):
            self._ampere_endpoint_history[-1] = (
                float(time),
                jnp.asarray(apar, dtype=jnp.float64),
                jnp.asarray(source, dtype=jnp.float64),
            )
            return
        self._ampere_endpoint_history.append(
            (
                float(time),
                jnp.asarray(apar, dtype=jnp.float64),
                jnp.asarray(source, dtype=jnp.float64),
            )
        )
        self._trim_ampere_endpoint_history()

    def _remember_ampere_endpoint(self, time: float, apar, source) -> None:
        if apar is None or source is None:
            return
        apar = jnp.asarray(apar, dtype=jnp.float64)
        source = jnp.asarray(source, dtype=jnp.float64)
        predicted_apar = self._predict_ampere_field(float(time), apar)
        predicted_source = self._predict_ampere_source(float(time), source)
        if self._ampere_endpoint_history and float(self._ampere_endpoint_history[-1][0]) == float(time):
            self._ampere_endpoint_history[-1] = (float(time), apar, source)
            return
        self._append_ampere_defect(
            apar - predicted_apar,
            source - predicted_source,
        )
        self._ampere_endpoint_history.append((float(time), apar, source))
        self._ampere_endpoint_count += 1
        self._trim_ampere_endpoint_history()

    def _remember_qn_endpoint(self, time: float, phi, source) -> None:
        if phi is None or source is None:
            return
        phi = jnp.asarray(phi, dtype=jnp.float64)
        source = jnp.asarray(source, dtype=jnp.float64)
        predicted_phi = self._predict_qn_field(float(time), phi)
        predicted_source = self._predict_qn_source(float(time), source)
        if self._qn_endpoint_history and float(self._qn_endpoint_history[-1][0]) == float(time):
            self._qn_endpoint_history[-1] = (float(time), phi, source)
            return
        self._append_field_defect(
            self._qn_field_defect_history,
            self._qn_source_defect_history,
            phi - predicted_phi,
            source - predicted_source,
            rank=int(self.qn_galerkin_rank),
        )
        self._qn_endpoint_history.append((float(time), phi, source))
        self._qn_endpoint_count += 1
        self._trim_history(self._qn_endpoint_history, max(int(self.qn_galerkin_order) + 1, 1))

    def _remember_ohm_endpoint(self, time: float, epar, source) -> None:
        if epar is None or source is None:
            return
        epar = jnp.asarray(epar, dtype=jnp.float64)
        source = jnp.asarray(source, dtype=jnp.float64)
        predicted_epar = self._predict_ohm_field(float(time), epar)
        predicted_source = self._predict_ohm_source(float(time), source)
        if self._ohm_endpoint_history and float(self._ohm_endpoint_history[-1][0]) == float(time):
            self._ohm_endpoint_history[-1] = (float(time), epar, source)
            return
        self._append_field_defect(
            self._ohm_field_defect_history,
            self._ohm_source_defect_history,
            epar - predicted_epar,
            source - predicted_source,
            rank=int(self.ohm_galerkin_rank),
        )
        self._ohm_endpoint_history.append((float(time), epar, source))
        self._ohm_endpoint_count += 1
        self._trim_history(self._ohm_endpoint_history, max(int(self.ohm_galerkin_order) + 1, 1))

    def _append_ampere_defect(self, field_defect, source_defect) -> None:
        self._append_field_defect(
            self._ampere_field_defect_history,
            self._ampere_source_defect_history,
            field_defect,
            source_defect,
            rank=int(self.ampere_cheb_rank),
        )

    def _append_field_defect(self, field_history, source_history, field_defect, source_defect, *, rank: int) -> None:
        if int(rank) <= 0:
            return
        field_defect = jnp.asarray(field_defect, dtype=jnp.float64)
        source_defect = jnp.asarray(source_defect, dtype=jnp.float64)
        if _as_bool(jnp.linalg.norm(field_defect) <= jnp.asarray(1.0e-14, dtype=jnp.float64)):
            return
        field_history.append(field_defect)
        source_history.append(source_defect)
        history_limit = max(int(rank), 1)
        if len(field_history) > history_limit:
            overflow = len(field_history) - history_limit
            del field_history[:overflow]
            del source_history[:overflow]

    def _trim_ampere_endpoint_history(self) -> None:
        self._trim_history(self._ampere_endpoint_history, max(int(self.ampere_galerkin_order) + 1, 1))

    def _trim_history(self, history, max_len: int) -> None:
        if len(history) > int(max_len):
            del history[: len(history) - int(max_len)]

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

    def _field_predictor(self):
        config = self.static_model.policies.get("field", {}).get("recycle_predictor")
        if config is None or not getattr(config, "enabled", False):
            return None
        return FieldRecyclePredictor(
            self.static_model.field_static,
            self.static_model.field_caches,
            config,
        )

    def _project_ohm_guess(self, ohm_inputs, initial_guess):
        predictor = getattr(self, "field_predictor", None)
        if predictor is None:
            return initial_guess
        return predictor.project_ohm(ohm_inputs, initial_guess)

    def _update_ohm_predictor(self, solved_epar, raw_guess) -> None:
        predictor = getattr(self, "field_predictor", None)
        if predictor is None:
            return
        predictor.update_ohm(solved_epar, raw_guess)


def sectioned_rk4_runner_for_plan(
    plan: RuntimePlan,
    *,
    tableau: ButcherTableau = CLASSICAL_RK4,
) -> SectionedRk4Runner:
    """Return the cached model-bound sectioned RK4 runner for ``plan``."""

    field_policy = plan.static_model.policies["field"]
    runner_key = "sectioned_rk4_runner"
    if tableau != CLASSICAL_RK4:
        runner_key = "sectioned_rk4_runner_custom"
    runner = field_policy.get(runner_key)
    if runner is None:
        runner = SectionedRk4Runner(
            plan.static_model,
            tableau=tableau,
            cached_collog=plan.cached_collision_logarithm,
        )
        field_policy[runner_key] = runner
    return runner


def _solve_fields_for_state_with_optional_source(
    static_model,
    state,
    *,
    initial_guess,
    maxwell_source,
    materialize: bool,
):
    if maxwell_source is None:
        return solve_fields_for_state(
            static_model,
            state,
            initial_guess=initial_guess,
            materialize=materialize,
        )
    return solve_fields_for_state(
        static_model,
        state,
        initial_guess=initial_guess,
        maxwell_source=maxwell_source,
        materialize=materialize,
    )


def _safe_diag(diag):
    diag = jnp.asarray(diag, dtype=jnp.float64)
    return jnp.where(jnp.abs(diag) > 1.0e-300, diag, 1.0)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return int(default)
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return float(default)
    return float(value)


def _as_bool(value) -> bool:
    return bool(jax.device_get(value))


def _galerkin_history_ready(*, endpoint_count: int, defect_count: int, rank: int) -> bool:
    return int(rank) > 0 and int(defect_count) >= int(rank) and int(endpoint_count) >= 2 * int(rank)


def _galerkin_candidate_accepted(relative, initial_relative, accept_tol: float):
    relative = jnp.asarray(relative, dtype=jnp.float64)
    initial_relative = jnp.asarray(initial_relative, dtype=jnp.float64)
    return (
        jnp.isfinite(relative)
        & (relative <= jnp.asarray(float(accept_tol), dtype=jnp.float64))
        & (
            (relative <= initial_relative)
            | (relative <= jnp.asarray(_GALERKIN_ROUNDOFF_RELATIVE_TOL, dtype=jnp.float64))
        )
    )


def _max_scalar(value) -> float:
    arr = np.asarray(jax.device_get(value), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.max(arr))
