"""Production-alignment run workflow for the refactor package."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from netCDF4 import Dataset

from genejax_refactor.field_solver.equations import build_field_equation_caches
from genejax_refactor.field_solver.hierarchy import (
    jaxify_hierarchy,
    make_host_level,
    make_static_from_levels,
)
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs, build_maxwell_field_inputs
from genejax_refactor.field_solver.inputs.builders import maxwell_field_inputs_kernel
from genejax_refactor.field_solver.ohm import build_jitted_ohm_input_runner
from genejax_refactor.field_solver.stage import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
    FieldSolveOutputs,
    GMGPolicy,
    build_jitted_gmg_field_stage_runner,
    build_jitted_gmg_ohm_solve_runner,
    solve_field_stage,
    solve_field_stage_direct,
)
from genejax_refactor.io import serialize_runtime_events, serialize_runtime_report
from genejax_refactor.io.params import read_run_config
from genejax_refactor.io.state import RunConfig, SpeciesConfig, VelocityGrid
from genejax_refactor.kinetic import build_dynamic_kinetic_rhs, build_pre_dynamic_kinetic_rhs
from genejax_refactor.kinetic.collision_operator import collision_cache, collision_coulomb_logarithm
from genejax_refactor.kinetic.static_operator import static_operator_cache
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.collision.contract import CollisionDiagnostics
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.induction.contract import InductionDiagnostics
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.kinetic.terms.static_vlasov.contract import StaticVlasovDiagnostics
from genejax_refactor.kinetic.types import (
    KineticDynamicDiagnostics,
    KineticFullDiagnostics,
    KineticPreDynamicDiagnostics,
    KineticTermInputs,
)
from genejax_refactor.model import StageContext, StaticModel
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4, StepResult
from genejax_refactor.numerics.velocity_grid import build_velocity_grid
from genejax_refactor.runtime import (
    EventCounter,
    RuntimePlan,
    RuntimeReport,
    RuntimeRunResult,
    build_runtime_report,
    run_steps,
)
from genejax_refactor.sharding import single_process_layout
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.stage import (
    KineticFieldStageDiagnostics,
    evaluate_kinetic_field_stage,
)
from genejax_refactor.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class RunPaths:
    """Resolved filesystem inputs and outputs for one run."""

    params: Path
    mesh: Path
    equilibrium: Path
    output_dir: Path


@dataclass(frozen=True)
class RunRequest:
    """Validated run intent for the current GeneJAX-compatible path."""

    paths: RunPaths
    run: RunConfig
    field_solver: str = "direct"

    @property
    def n_timesteps(self) -> int:
        return int(self.run.time_loop.n_timesteps)

    @property
    def dt(self) -> float:
        return float(self.run.time_loop.dt)

    @classmethod
    def from_paths(
        cls,
        params: Path,
        *,
        mesh: Path | None = None,
        equilibrium: Path | None = None,
        output_dir: Path | None = None,
        field_solver: str = "direct",
    ) -> RunRequest:
        params = Path(params)
        run = read_run_config(params)
        paths = RunPaths(
            params=params,
            mesh=Path(mesh) if mesh is not None else params.parent / "mesh.nc",
            equilibrium=_resolve_equilibrium(equilibrium, params, run),
            output_dir=Path(output_dir) if output_dir is not None else params.parent / "genejax_refactor_run",
        )
        _validate_request(run, field_solver)
        return cls(paths=paths, run=run, field_solver=_normalize_field_solver(field_solver))


@dataclass(frozen=True)
class RunArtifacts:
    """Materialized outputs from one refactor run."""

    run_result: RuntimeRunResult
    report: RuntimeReport
    output_dir: Path


def build_static_model_from_request(request: RunRequest) -> StaticModel:
    """Build the first production-alignment static model from run files."""

    mesh = _read_mesh_summary(request.paths.mesh)
    velocity = build_velocity_grid(request.run.mesh)
    solver_static = _field_solver_static_from_mesh(mesh)
    field_arrays = _field_arrays(request.run, mesh, velocity)
    field_caches = build_field_equation_caches(
        field_arrays["jacobian"],
        field_arrays["not_in_target"],
        solver_static,
        rho_over_l=float(request.run.normalization.rho_ref / request.run.normalization.l_ref),
    )
    kinetic_arrays = _kinetic_static_arrays(request.run, mesh, velocity)
    ohm_arrays = _ohm_arrays(request.run, mesh, velocity)
    field_policy = _field_policy(request)
    if field_policy["solver"] == "gmg":
        field_policy = {
            **field_policy,
            "runner": build_jitted_gmg_field_stage_runner(
                solver_static,
                field_caches,
                field_policy["policy"],
            ),
            "ohm_solver": build_jitted_gmg_ohm_solve_runner(
                solver_static,
                field_caches,
                field_policy["policy"],
            ),
            "ohm_input_runner": build_jitted_ohm_input_runner(ohm_arrays),
        }
    return StaticModel(
        case=request,
        mesh=mesh,
        velocity_grid=velocity,
        species=request.run.species,
        kinetic_static_arrays=kinetic_arrays,
        ohm_arrays=ohm_arrays,
        field_inputs_static=field_arrays,
        field_static=solver_static,
        field_caches=field_caches,
        plans={
            "static_vlasov": StaticVlasovPlan(include_vp_advection=True),
            "collision": CollisionPlan(include_relaxation=True),
            "induction": InductionPlan(include_epar=True),
        },
        policies={"field": field_policy},
        metadata=(
            ("schema", "genejax_refactor.static_model.run.v1"),
            ("params", str(request.paths.params)),
            ("mesh", str(request.paths.mesh)),
        ),
    )


def allocate_initial_state_from_request(
    request: RunRequest,
    static_model: StaticModel,
) -> DynamicState:
    """Allocate a real numeric initial state for the single-process run path."""

    mesh = static_model.mesh
    velocity = static_model.velocity_grid
    distribution = _initial_distribution(request.run.species, mesh, velocity, request.run)
    zero_field = np.zeros((mesh["n_phi"], mesh["n_mesh"]), dtype=np.float64)
    layout = single_process_layout(
        {
            "phi": mesh["n_phi"],
            "species": len(request.run.species),
            "mesh": mesh["n_mesh"],
            "v_parallel": velocity.vp.size,
            "mu": velocity.mu.size,
        }
    )
    return DynamicState(
        time=0.0,
        step=0,
        distribution=distribution,
        fields=FieldState(phi=zero_field, apar=zero_field, bpar=zero_field, epar=zero_field),
        sharding_layout=layout,
    )


def run_case(request: RunRequest) -> RunArtifacts:
    """Run the current single-process direct-solver production alignment path."""

    static_model = build_static_model_from_request(request)
    initial_state = solve_fields_for_state(static_model, allocate_initial_state_from_request(request, static_model))
    plan = RuntimePlan(
        static_model=static_model,
        dt=request.dt,
        cached_collision_logarithm=_cached_collision_logarithm(static_model, initial_state),
        metadata=(("collision_logarithm_policy", "fixed_initial"),),
    )
    counter = EventCounter()
    run_result = run_steps(
        plan,
        initial_state,
        num_steps=request.n_timesteps,
        step_function=_step_case,
        observers=(counter,),
    )
    report = build_runtime_report(
        run_result,
        event_summary=counter.summary(),
        metadata=(
            ("schema", "genejax_refactor.run_report.v1"),
            ("field_solver", request.field_solver),
            ("collision_logarithm_policy", "fixed_initial"),
            ("params", str(request.paths.params)),
        ),
    )
    _write_outputs(request, run_result, report)
    return RunArtifacts(run_result=run_result, report=report, output_dir=request.paths.output_dir)


class _SectionedRk4Runner:
    """Model-bound RK4 runner with GeneJAX-style section JIT kernels."""

    def __init__(self, static_model: StaticModel, *, cached_collog=None):
        self.static_model = static_model
        self.static_plan = static_model.plans["static_vlasov"]
        self.collision_plan = static_model.plans["collision"]
        self.induction_plan = static_model.plans["induction"]
        self.field_solver = _field_solver_for_model(static_model)
        self.ohm_solver = static_model.policies["field"].get("ohm_solver")
        self.ohm_input_runner = static_model.policies["field"].get("ohm_input_runner")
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
            return pre_dynamic.static, pre_dynamic.collision, pre_dynamic.pre_dynamic

        @jax.jit
        def dynamic_kernel(distribution, epar):
            induction_inputs = KineticTermInputs(
                distribution=distribution,
                fields={"epar": epar},
                static_arrays=induction_arrays,
            )
            dynamic = build_dynamic_kinetic_rhs(induction_inputs, induction_plan=induction_plan)
            return dynamic.dynamic

        @jax.jit
        def state_update_kernel(distribution, derivative, scale):
            return (
                jnp.asarray(distribution, dtype=jnp.float64)
                + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64)
            )

        self.field_inputs_kernel = field_inputs_kernel
        self.pre_dynamic_kernel = pre_dynamic_kernel
        self.dynamic_kernel = dynamic_kernel
        self.state_update_kernel = state_update_kernel

    def step(self, plan: RuntimePlan, state: DynamicState) -> StepResult:
        accumulated_distribution = jnp.asarray(state.distribution, dtype=jnp.float64)
        previous_derivative = None
        previous_field_guess = _field_initial_guess_from_state(state)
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
                stage_distribution = self.state_update_kernel(
                    state.distribution,
                    previous_derivative,
                    jnp.asarray(node * plan.dt, dtype=jnp.float64),
                )
                stage_fields = FieldState(epar=previous_field_guess.epar)

            field_inputs = self._field_inputs(stage_distribution)
            maxwell_outputs = self.field_solver(
                field_inputs,
                self.static_model.field_static,
                self.static_model.field_caches,
                initial_guess=previous_field_guess,
            )
            if stage_index != 1:
                stage_fields = FieldState(
                    phi=maxwell_outputs.phi,
                    apar=maxwell_outputs.apar,
                    bpar=maxwell_outputs.bpar,
                    epar=stage_fields.epar,
                )
            static_rhs, collision_rhs, pre_dynamic_rhs = self.pre_dynamic_kernel(
                stage_distribution,
                stage_fields.phi,
                stage_fields.apar,
                stage_fields.bpar,
            )
            ohm_inputs = self.ohm_input_runner(stage_distribution, pre_dynamic_rhs)
            epar, ohm_diagnostics = self.ohm_solver(
                ohm_inputs,
                initial_guess=previous_field_guess.epar,
            )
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
            dynamic_rhs = self.dynamic_kernel(stage_distribution, fields.epar)
            derivative = pre_dynamic_rhs + dynamic_rhs
            accumulated_distribution = self.state_update_kernel(
                accumulated_distribution,
                derivative,
                jnp.asarray(weight * plan.dt, dtype=jnp.float64),
            )
            previous_derivative = derivative
            previous_field_guess = _field_initial_guess_from_outputs(fields)
            stage_diagnostics.append(
                self._stage_diagnostics(
                    static_rhs,
                    collision_rhs,
                    pre_dynamic_rhs,
                    dynamic_rhs,
                    fields.diagnostics,
                )
            )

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
        )
        return StepResult(
            state=final_state,
            derivative=previous_derivative,
            stage_diagnostics=tuple(stage_diagnostics),
        )

    def _field_inputs(self, distribution) -> MaxwellFieldInputs:
        co_qn, b_qn, b_amps_law, b_bpar = self.field_inputs_kernel(distribution)
        return MaxwellFieldInputs(
            co_qn=co_qn,
            b_qn=b_qn,
            b_amps_law=b_amps_law,
            b_bpar=b_bpar,
        )

    def _stage_diagnostics(self, static_rhs, collision_rhs, pre_dynamic_rhs, dynamic_rhs, field_diagnostics):
        static_diag = StaticVlasovDiagnostics(
            subterms=self.static_plan.subterms,
            math_ops=("production_static_toroidal_kernel",),
        )
        collision_diag = CollisionDiagnostics(
            subterms=self.collision_plan.subterms,
            math_ops=("production_bgk_collision_kernel", "collision_relaxation_rhs"),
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


def _sectioned_rk4_runner(plan: RuntimePlan) -> _SectionedRk4Runner:
    field_policy = plan.static_model.policies["field"]
    runner = field_policy.get("sectioned_rk4_runner")
    if runner is None:
        runner = _SectionedRk4Runner(plan.static_model, cached_collog=plan.cached_collision_logarithm)
        field_policy["sectioned_rk4_runner"] = runner
    return runner


def _step_case(plan: RuntimePlan, state: DynamicState):
    static_model = plan.static_model
    if static_model.policies["field"].get("solver") == "gmg":
        return _sectioned_rk4_runner(plan).step(plan, state)

    static_plan = static_model.plans["static_vlasov"]
    collision_plan = static_model.plans["collision"]
    induction_plan = static_model.plans["induction"]
    cached_collog = plan.cached_collision_logarithm
    accumulated = state
    previous_derivative = None
    previous_field_guess = _field_initial_guess_from_state(state)
    stage_diagnostics = []

    for stage_index, (node, weight) in enumerate(
        zip(CLASSICAL_RK4.nodes, CLASSICAL_RK4.weights, strict=True),
        start=1,
    ):
        stage_time = float(state.time + node * plan.dt)
        if stage_index == 1:
            stage_state = state
        else:
            if previous_derivative is None:
                raise RuntimeError("RK previous stage derivative is missing")
            stage_state = _state_update(
                state,
                previous_derivative,
                node * plan.dt,
                stage_time,
            )
            stage_state = solve_fields_for_state(
                static_model,
                stage_state,
                initial_guess=previous_field_guess,
                materialize=False,
            )

        context = StageContext(
            static_model=static_model,
            state=stage_state,
            stage_time=stage_time,
            stage_index=stage_index,
        )
        collision = dict(static_model.kinetic_static_arrays["collision"])
        collision["collision_target"] = jnp.asarray(stage_state.distribution, dtype=jnp.float64)
        if cached_collog is not None:
            collision["collision_collog"] = cached_collog
        inputs = build_kinetic_field_stage_inputs(
            context,
            overlays=StageInputOverlays(static_arrays={"collision": collision}),
        )
        field_inputs = build_maxwell_field_inputs(inputs.distribution, static_model.field_inputs_static)
        outputs = evaluate_kinetic_field_stage(
            replace(
                inputs,
                field_inputs=field_inputs,
                field_initial_guess=previous_field_guess,
            ),
            static_plan=static_plan,
            collision_plan=collision_plan,
            induction_plan=induction_plan,
            field_solver=_field_solver_for_model(static_model),
        )
        derivative = outputs.full.total
        accumulated = _state_update(
            accumulated,
            derivative,
            weight * plan.dt,
            state.time,
        )
        previous_derivative = derivative
        previous_field_guess = _field_initial_guess_from_outputs(outputs.fields)
        stage_diagnostics.append(outputs.diagnostics)

    next_state = replace(
        accumulated,
        time=float(state.time + plan.dt),
        step=int(state.step + 1),
        fields=replace(accumulated.fields, epar=previous_field_guess.epar),
    )
    final_state = solve_fields_for_state(
        static_model,
        next_state,
        initial_guess=previous_field_guess,
    )
    return StepResult(
        state=final_state,
        derivative=previous_derivative,
        stage_diagnostics=tuple(stage_diagnostics),
    )


def _cached_collision_logarithm(static_model: StaticModel, state: DynamicState):
    collision = static_model.kinetic_static_arrays.get("collision", {})
    if not collision.get("production_collision_rhs"):
        return None
    return collision_coulomb_logarithm(
        jnp.asarray(state.distribution, dtype=jnp.float64),
        collision["collision_arrays"],
        collision["collision_params"],
    )


def _state_update(state: DynamicState, derivative, scale: float, time: float) -> DynamicState:
    return replace(
        state,
        time=float(time),
        distribution=jnp.asarray(state.distribution, dtype=jnp.float64)
        + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64),
    )


def _field_solver_for_model(static_model: StaticModel):
    field_policy = static_model.policies["field"]
    runner = field_policy.get("runner")
    if runner is not None:
        return runner
    solver = str(field_policy["solver"])
    if solver == "direct":
        return _direct_field_solver
    if solver == "gmg":
        return _gmg_field_solver_for_policy(static_model.policies["field"]["policy"])
    raise ValueError(f"unsupported field solver policy: {solver!r}")


def _direct_field_solver(field_inputs, field_static, field_caches, **kwargs) -> FieldSolveOutputs:
    return solve_field_stage_direct(field_inputs, field_static, field_caches, **kwargs)


def _gmg_field_solver_for_policy(policy: GMGPolicy):
    def solve(field_inputs, field_static, field_caches, **kwargs) -> FieldSolveOutputs:
        kwargs.pop("policy", None)
        return solve_field_stage(field_inputs, field_static, field_caches, policy=policy, **kwargs)

    return solve


def solve_fields_for_state(
    static_model: StaticModel,
    state: DynamicState,
    *,
    initial_guess: FieldInitialGuess | None = None,
    materialize: bool = True,
) -> DynamicState:
    """Return ``state`` with solved Maxwell fields for its distribution."""

    field_inputs = build_maxwell_field_inputs(state.distribution, static_model.field_inputs_static)
    fields = _field_solver_for_model(static_model)(
        field_inputs,
        static_model.field_static,
        static_model.field_caches,
        initial_guess=initial_guess,
    )
    return replace(
        state,
        fields=FieldState(
            phi=_field_array(fields.phi, materialize=materialize),
            apar=_field_array(fields.apar, materialize=materialize),
            bpar=_field_array(fields.bpar, materialize=materialize),
            epar=_field_array(
                state.fields.epar if fields.epar is None else fields.epar,
                materialize=materialize,
            ),
        ),
    )


def _field_initial_guess_from_state(state: DynamicState) -> FieldInitialGuess:
    return FieldInitialGuess(
        phi=state.fields.phi,
        apar=state.fields.apar,
        epar=state.fields.epar,
    )


def _field_initial_guess_from_outputs(fields: FieldSolveOutputs) -> FieldInitialGuess:
    return FieldInitialGuess(
        phi=fields.phi,
        apar=fields.apar,
        epar=fields.epar,
    )


def _field_array(value, *, materialize: bool):
    if value is None:
        return None
    if materialize:
        return np.asarray(value)
    return jnp.asarray(value, dtype=jnp.float64)


def _equation_diagnostics(n_phi: int) -> EquationSolveDiagnostics:
    return EquationSolveDiagnostics(
        max_residual_norm=np.zeros(n_phi),
        max_relative_residual=np.zeros(n_phi),
        iterations=np.zeros(n_phi, dtype=np.int32),
    )


def _read_mesh_summary(path: Path) -> dict[str, Any]:
    with Dataset(path) as ds:
        n_phi = len(ds.dimensions["dim_phi"])
        n_mesh = len(ds.dimensions["dim_RZ"])
        rz = ds.groups["RZ_grid"]
        magnetic = ds.groups.get("magnetic_field")
        parcon = ds.groups.get("parcon")
        field_hierarchy = _read_field_hierarchy(ds)
        field_level = field_hierarchy[0]
        rho = np.asarray(magnetic.variables["rho"][:]) if magnetic is not None else np.zeros((n_phi, n_mesh))
        not_ghost = np.asarray(rz.variables["not_ghost"][:])
        not_filler = (
            np.asarray(rz.variables["not_filler"][:])
            if "not_filler" in rz.variables
            else np.ones_like(not_ghost, dtype=np.float64)
        )
        not_in_target = (
            np.asarray(parcon.variables["not_in_target"][:])
            if parcon is not None and "not_in_target" in parcon.variables
            else np.ones_like(not_ghost, dtype=np.float64)
        )
        district = np.asarray(field_level.get("district", np.zeros(n_mesh, dtype=np.int32)), dtype=np.int64)
        outside_closed = np.isin(district, [815, 816, 817, 818, 819])
        is_core = np.where((not_filler[0] == 1.0) & ~outside_closed, 1.0, 0.0)
        return {
            "schema": "genejax_refactor.mesh.runtime_summary.v1",
            "path": str(path),
            "n_phi": int(n_phi),
            "n_mesh": int(n_mesh),
            "rho": rho,
            "jacobian": np.asarray(rz.variables["jacobian"][:]),
            "not_ghost": not_ghost,
            "not_filler": not_filler,
            "abs_b": np.asarray(ds.groups["magnetic_field"].variables["absB"][:]),
            "curl_normb_y": np.asarray(ds.groups["magnetic_field"].variables["curl_normb_y"][:]),
            "normb_R": _read_group_variable(ds, "magnetic_field", "normb_R", (n_phi, n_mesh)),
            "normb_Z": _read_group_variable(ds, "magnetic_field", "normb_Z", (n_phi, n_mesh)),
            "normb_tor": _read_group_variable(ds, "magnetic_field", "normb_tor", (n_phi, n_mesh)),
            "inv_g": _read_group_variable(ds, "magnetic_field", "inv_g", (n_phi, n_mesh)),
            "dabsBdx": _read_group_variable(ds, "magnetic_field", "dabsBdx", (n_phi, n_mesh)),
            "dabsBdy": _read_group_variable(ds, "magnetic_field", "dabsBdy", (n_phi, n_mesh)),
            "dabsBdz": _read_group_variable(ds, "magnetic_field", "dabsBdz", (n_phi, n_mesh)),
            "dgyxdy_over_g": _read_group_variable(ds, "magnetic_field", "dgyxdy_over_g", (n_phi, n_mesh)),
            "dgyzdy_over_g": _read_group_variable(ds, "magnetic_field", "dgyzdy_over_g", (n_phi, n_mesh)),
            "dgyxdz_over_g": _read_group_variable(ds, "magnetic_field", "dgyxdz_over_g", (n_phi, n_mesh)),
            "dgyzdx_over_g": _read_group_variable(ds, "magnetic_field", "dgyzdx_over_g", (n_phi, n_mesh)),
            "not_in_target": not_in_target,
            "buf_zone": np.asarray(rz.variables["buf_zone"][:]) if "buf_zone" in rz.variables else np.zeros_like(not_ghost, dtype=np.int32),
            "is_core": is_core,
            "fieldline_lengths": _read_fieldline_lengths(ds, n_phi, n_mesh),
            "map_matrices": _read_map_matrices(ds),
            "field_level": field_level,
            "field_hierarchy": field_hierarchy,
            "variables": tuple(sorted(rz.variables)),
        }


def _read_group_variable(ds, group_name: str, variable_name: str, shape: tuple[int, int]) -> np.ndarray:
    group = ds.groups.get(group_name)
    if group is None or variable_name not in group.variables:
        return np.zeros(shape, dtype=np.float64)
    return np.asarray(group.variables[variable_name][:], dtype=np.float64)


def _read_fieldline_lengths(ds, n_phi: int, n_mesh: int) -> dict[str, np.ndarray]:
    parcon = ds.groups.get("parcon")
    result = {}
    for name in ("fll_negative2", "fll_negative1", "fll_positive1", "fll_positive2"):
        if parcon is not None and name in parcon.variables:
            result[name] = np.asarray(parcon.variables[name][0], dtype=np.float64)
        else:
            result[name] = np.zeros(n_mesh, dtype=np.float64)
    return result


def _read_map_matrices(ds) -> dict[str, dict[str, np.ndarray]]:
    group = ds.groups.get("map_matrices")
    if group is None:
        return {}
    result = {}
    for name in (
        "map_negative2_plane001",
        "map_negative1_plane001",
        "map_positive1_plane001",
        "map_positive2_plane001",
    ):
        if name not in group.groups:
            continue
        item = group.groups[name]
        result[name] = {
            "i": np.asarray(item.variables["i"][:], dtype=np.int32),
            "j": np.asarray(item.variables["j"][:], dtype=np.int32),
            "val": np.asarray(item.variables["val"][:], dtype=np.float64),
        }
    return result


def _read_field_hierarchy(ds) -> tuple[dict[str, Any], ...]:
    plane = ds.groups["multigrid"].groups["multigrid_plane001"]
    level_names = sorted(name for name in plane.groups if name.startswith("mesh_lvl_"))
    levels = tuple(_read_field_level(plane.groups[name]) for name in level_names)
    mutable_levels = [dict(level) for level in levels]
    for fine_index in range(len(mutable_levels) - 1):
        fine_level = fine_index + 1
        coarse_level = fine_level + 1
        transfer_names = {
            "restriction": f"restriction_lvl_{fine_level:03d}_to_{coarse_level:03d}",
            "restriction_inner": f"restriction_inner_lvl_{fine_level:03d}_to_{coarse_level:03d}",
            "prolongation": f"prolongation_lvl_{coarse_level:03d}_to_{fine_level:03d}",
        }
        for key, group_name in transfer_names.items():
            if group_name in plane.groups:
                mutable_levels[fine_index][key] = _read_csr_transfer(plane.groups[group_name])
    return tuple(mutable_levels)


def _read_field_level(level) -> dict[str, np.ndarray | float]:
    item = {
        "cart_i": np.asarray(level.variables["cart_i"][:], dtype=np.int32),
        "cart_j": np.asarray(level.variables["cart_j"][:], dtype=np.int32),
        "pinfo": np.asarray(level.variables["pinfo"][:], dtype=np.int32),
        "spacing": float(level.spacing_f),
    }
    for name in ("inner_indices", "boundary_indices", "ghost_indices", "index_neighbor", "district"):
        if name in level.variables:
            item[name] = np.asarray(level.variables[name][:], dtype=np.int32)
    return item


def _read_csr_transfer(group) -> dict[str, np.ndarray | int]:
    indptr = np.asarray(group.variables["i"][:], dtype=np.int32) - 1
    indices = np.asarray(group.variables["j"][:], dtype=np.int32) - 1
    values = np.asarray(group.variables["val"][:], dtype=np.float64)
    if indptr.ndim != 1 or indices.ndim != 1 or values.ndim != 1:
        raise ValueError(f"CSR transfer {group.path} must be one-dimensional")
    if int(indptr[0]) != 0 or int(indptr[-1]) != int(indices.size) or indices.size != values.size:
        raise ValueError(f"invalid CSR transfer pointers in {group.path}")
    return {
        "indptr": indptr,
        "indices": indices,
        "values": values,
        "row_ids": np.repeat(np.arange(indptr.size - 1, dtype=np.int32), np.diff(indptr)),
        "n_rows": int(indptr.size - 1),
    }


def _field_solver_static_from_mesh(mesh: dict[str, Any]):
    hosts = []
    for level_index, level in enumerate(mesh["field_hierarchy"]):
        host = make_host_level(
            level["cart_i"],
            level["cart_j"],
            level["pinfo"],
            spacing=float(level["spacing"]),
            level_index=level_index,
            index_neighbor=level.get("index_neighbor"),
            inner_indices=level.get("inner_indices"),
            boundary_indices=level.get("boundary_indices"),
            ghost_indices=level.get("ghost_indices"),
        )
        for transfer_name in ("restriction", "restriction_inner", "prolongation"):
            if transfer_name in level:
                host[transfer_name] = level[transfer_name]
        hosts.append(host)
    levels = jaxify_hierarchy(tuple(hosts), jnp)
    return make_static_from_levels(levels, jnp)


def _field_arrays(run: RunConfig, mesh: dict[str, Any], velocity: VelocityGrid) -> dict[str, Any]:
    prefactors = _species_prefactors(run)
    return {
        "jacobian": np.asarray(mesh["jacobian"][0], dtype=np.float64),
        "abs_b": np.asarray(mesh["abs_b"][0], dtype=np.float64),
        "curl_normb_y": np.asarray(mesh["curl_normb_y"][0], dtype=np.float64),
        "not_in_target": np.asarray(mesh["not_in_target"][0], dtype=np.float64),
        "is_compute": np.asarray(
            mesh["not_ghost"][0] * mesh["not_filler"][0] * mesh["not_in_target"][0],
            dtype=np.float64,
        ),
        "charge": prefactors["charge"],
        "prefac_co_qn": prefactors["prefac_co_qn"],
        "prefac_b_amp": prefactors["prefac_b_amp"],
        "prefac_b_bpar": prefactors["prefac_b_bpar"],
        "prefac_bps": prefactors["prefac_bps"],
        "vp": velocity.vp,
        "mu": velocity.mu,
        "vp_weights": velocity.vp_weights,
        "mu_weights": velocity.mu_weights,
    }


def _species_prefactors(run: RunConfig) -> dict[str, np.ndarray]:
    rho_over_l = float(run.normalization.rho_ref / run.normalization.l_ref)
    beta_ref = float(run.normalization.beta_ref)
    values = {"charge": [], "prefac_co_qn": [], "prefac_b_amp": [], "prefac_b_bpar": [], "prefac_bps": []}
    for species in run.species:
        charge = float(species.charge)
        mass = float(species.mass)
        temp = float(species.temp_scaling)
        values["charge"].append(charge)
        values["prefac_co_qn"].append(rho_over_l * rho_over_l * mass)
        values["prefac_b_amp"].append(beta_ref * charge * np.sqrt(temp / (2.0 * mass)))
        values["prefac_b_bpar"].append(-0.5 * beta_ref * temp)
        values["prefac_bps"].append(np.sqrt(2.0 * mass * temp) * rho_over_l / charge)
    return {name: np.asarray(items, dtype=np.float64) for name, items in values.items()}


def _kinetic_static_arrays(run: RunConfig, mesh: dict[str, Any], velocity: VelocityGrid) -> dict[str, Any]:
    fallback = {
        "static": {
            "vp": velocity.vp,
            "vp_advection": np.zeros((mesh["n_phi"], 1, mesh["n_mesh"], 1, 1), dtype=np.float64),
        },
        "collision": {
            "collision_target": 0.0,
            "collision_frequency": 0.0,
        },
        "induction": {
            "epar_coefficient": 0.0,
            "production_dynamic_rhs": True,
            "dynamic_arrays": _dynamic_arrays(run, mesh, velocity),
        },
    }
    if not mesh.get("map_matrices"):
        return fallback

    context = _static_operator_context(run, mesh, velocity)
    static_cache = static_operator_cache(context, int(mesh["n_mesh"]), jnp, None)
    bgk_cache = collision_cache(context, jnp) if run.collisions.coll_type == "bgk" else None
    static_arrays = dict(fallback["static"])
    static_arrays.update(
        {
            "production_static_rhs": True,
            "static_toroidal_kernel": static_cache["toroidal_kernel"],
            "static_arrays": static_cache["arrays"],
            "static_prefactors": static_cache["prefactors"],
            "static_species_params": jnp.stack(
                [static_cache["species_params_by_name"][item.name] for item in run.species],
                axis=0,
            ),
            "with_bpar": bool(run.gyrokinetic_system.with_bpar),
            "with_em_flutter": bool(run.gyrokinetic_system.with_em_flutter),
            "with_nlin_polarization": bool(run.gyrokinetic_system.with_nlin_polarization),
            "with_hyp_y": float(run.numerical_scheme.hyp_y) != 0.0,
            "with_hyp_xz": float(run.numerical_scheme.hyp_xz) != 0.0,
            "with_hyp_vp": float(run.numerical_scheme.hyp_vp) != 0.0,
            "with_buffer_diffusion": bool(np.any(np.asarray(static_cache["arrays"]["prefac_buffer"]) != 0.0)),
        }
    )
    collision_arrays = dict(fallback["collision"])
    if bgk_cache is not None:
        collision_arrays.update(
            {
                "production_collision_rhs": True,
                "collision_kernel": bgk_cache["kernel"],
                "collision_arrays": bgk_cache["arrays"],
                "collision_params": bgk_cache["params"],
                "collision_collog": None,
            }
        )
    return {
        "static": static_arrays,
        "collision": collision_arrays,
        "induction": fallback["induction"],
    }


def _ohm_arrays(run: RunConfig, mesh: dict[str, Any], velocity: VelocityGrid) -> dict[str, Any]:
    beta_ref = float(run.normalization.beta_ref)
    lambda_prefactors = []
    b_prefactors = []
    prefac_bps = []
    for item in run.species:
        charge = float(item.charge)
        mass = float(item.mass)
        temp = float(item.temp_scaling)
        lambda_prefactors.append(-(beta_ref / 2.0) * charge * charge / mass)
        b_prefactors.append((beta_ref / 2.0) * charge * np.sqrt(2.0 * temp / mass))
        prefac_bps.append(
            np.sqrt(2.0 * mass * temp)
            * float(run.normalization.rho_ref / run.normalization.l_ref)
            / charge
        )
    return {
        "lambda_prefactors": jnp.asarray(lambda_prefactors, dtype=jnp.float64),
        "b_prefactors": jnp.asarray(b_prefactors, dtype=jnp.float64),
        "prefac_bps": jnp.asarray(prefac_bps, dtype=jnp.float64),
        "abs_b": jnp.asarray(mesh["abs_b"][0], dtype=jnp.float64),
        "curl_normb_y": jnp.asarray(mesh["curl_normb_y"][0], dtype=jnp.float64),
        "is_compute": jnp.asarray(
            mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0],
            dtype=jnp.float64,
        ),
        "not_in_target": jnp.asarray(mesh["not_in_target"][0], dtype=jnp.float64),
        "vp": jnp.asarray(velocity.vp, dtype=jnp.float64),
        "vp_weights": jnp.asarray(velocity.vp_weights, dtype=jnp.float64),
        "mu_weights": jnp.asarray(velocity.mu_weights, dtype=jnp.float64),
    }


def _dynamic_arrays(run: RunConfig, mesh: dict[str, Any], velocity: VelocityGrid) -> dict[str, Any]:
    mass = []
    charge = []
    temp_scaling = []
    for item in run.species:
        mass.append(float(item.mass))
        charge.append(float(item.charge))
        temp_scaling.append(float(item.temp_scaling))
    return {
        "charge": jnp.asarray(charge, dtype=jnp.float64),
        "mass": jnp.asarray(mass, dtype=jnp.float64),
        "temp_scaling": jnp.asarray(temp_scaling, dtype=jnp.float64),
        "is_compute": jnp.asarray(
            mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0],
            dtype=jnp.float64,
        ),
        "vp": jnp.asarray(velocity.vp, dtype=jnp.float64),
    }


def _static_operator_context(run: RunConfig, mesh: dict[str, Any], velocity: VelocityGrid) -> SimpleNamespace:
    fields = {
        "absB": np.asarray(mesh["abs_b"][0], dtype=np.float64),
        "normb_R": np.asarray(mesh["normb_R"][0], dtype=np.float64),
        "normb_Z": np.asarray(mesh["normb_Z"][0], dtype=np.float64),
    }
    derived_geometry = {
        "curl_normb_y": np.asarray(mesh["curl_normb_y"][0], dtype=np.float64),
        "inv_g": np.asarray(mesh["inv_g"][0], dtype=np.float64),
        "dabsBdx": np.asarray(mesh["dabsBdx"][0], dtype=np.float64),
        "dabsBdy": np.asarray(mesh["dabsBdy"][0], dtype=np.float64),
        "dabsBdz": np.asarray(mesh["dabsBdz"][0], dtype=np.float64),
        "dgyxdy_over_g": np.asarray(mesh["dgyxdy_over_g"][0], dtype=np.float64),
        "dgyzdy_over_g": np.asarray(mesh["dgyzdy_over_g"][0], dtype=np.float64),
        "dgyxdz_over_g": np.asarray(mesh["dgyxdz_over_g"][0], dtype=np.float64),
        "dgyzdx_over_g": np.asarray(mesh["dgyzdx_over_g"][0], dtype=np.float64),
    }
    masks = {
        "is_compute": np.asarray(mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0], dtype=np.float64),
        "buf_zone": np.asarray(mesh["buf_zone"][0], dtype=np.int32),
    }
    metadata = {
        "mesh_masks": masks,
        "field_mesh": {
            "index_neighbor": np.asarray(mesh["field_level"]["index_neighbor"], dtype=np.int32),
        },
    }
    return SimpleNamespace(
        run=run,
        velocity=velocity,
        metadata=metadata,
        equilibrium=SimpleNamespace(
            mesh_plane=SimpleNamespace(r=np.arange(int(mesh["n_mesh"]), dtype=np.float64)),
            fields=fields,
            derived_geometry=derived_geometry,
            fieldline_lengths=mesh["fieldline_lengths"],
            map_matrices=mesh["map_matrices"],
        ),
    )


def _initial_distribution(
    species: tuple[SpeciesConfig, ...],
    mesh: dict[str, Any],
    velocity: VelocityGrid,
    run: RunConfig | None = None,
) -> np.ndarray:
    if run is None:
        raise ValueError("run config is required for current GeneJAX-compatible initialization")
    if run.initial_condition.use_canonical_maxw:
        raise NotImplementedError("canonical Maxwellian initialization is not implemented in genejax_refactor yet")
    profile_rho = jnp.asarray(mesh["rho"][0], dtype=jnp.float64)[:, None, None]
    if int(run.mesh.equilibrium_type) == 3:
        profile_rho = jnp.where(
            jnp.asarray(mesh["is_core"], dtype=jnp.float64)[:, None, None] == 0.0,
            1.0,
            profile_rho,
        )
    abs_b = jnp.asarray(mesh["abs_b"][0], dtype=jnp.float64)
    vp = jnp.asarray(velocity.vp, dtype=jnp.float64)
    mu = jnp.asarray(velocity.mu, dtype=jnp.float64)
    distributions = []
    for item in species:
        if item.dist_initial_type not in {"maxw", "maxwellian"}:
            raise ValueError(f"unsupported initial distribution type: {item.dist_initial_type!r}")
        if not item.is_isotropic:
            raise ValueError("runtime initialization only supports isotropic Maxwellians")
        density = _profile_values_jax(item, profile_rho, kind="density")
        temperature = _profile_values_jax(item, profile_rho, kind="temperature")
        distributions.append(
            _maxwellian_distribution_jax(
                density=density,
                temperature=temperature,
                abs_b=abs_b,
                vp=vp,
                mu=mu,
                temp_scaling=float(item.temp_scaling),
            )
        )
    f_plane = _apply_quasineutrality_correction_jax(distributions, species, mesh, velocity, run)
    f = jnp.broadcast_to(f_plane[None, ...], (int(mesh["n_phi"]),) + f_plane.shape)
    if _uses_deterministic_initial_noise(run):
        f = _apply_full_toroidal_deterministic_noise_jax(f, mesh, run)
    return np.asarray(f, dtype=np.float64)


def _maxwellian_distribution_jax(
    *,
    density,
    temperature,
    abs_b,
    vp,
    mu,
    temp_scaling: float,
):
    temp = jnp.maximum(temperature / jnp.asarray(temp_scaling, dtype=jnp.float64), jnp.asarray(1.0e-300, dtype=jnp.float64))
    kernel = vp[None, :, None] * vp[None, :, None] + abs_b[:, None, None] * mu[None, None, :]
    return density * (jnp.pi * temp) ** -1.5 * jnp.exp(-kernel / temp)


def _profile_values_jax(species: SpeciesConfig, rho, *, kind: str):
    profile = species.profile
    if profile is None:
        return jnp.ones_like(rho, dtype=jnp.float64)
    if kind == "density":
        profile_type = profile.density_type
        uniform = profile.density
        sine = profile.density_sine
    elif kind == "temperature":
        profile_type = profile.temperature_type
        uniform = profile.temperature
        sine = profile.temperature_sine
    else:
        raise ValueError(f"unknown profile kind: {kind!r}")
    if profile_type == "uniform":
        return jnp.full_like(rho, float(uniform))
    if profile_type != "sine":
        raise ValueError(f"unsupported {kind} profile type: {profile_type!r}")
    rho_min = jnp.asarray(float(sine.rho_min), dtype=jnp.float64)
    rho_max = jnp.asarray(float(sine.rho_max), dtype=jnp.float64)
    amp_min = jnp.asarray(float(sine.amp_min), dtype=jnp.float64)
    amp_max = jnp.asarray(float(sine.amp_max), dtype=jnp.float64)
    midpoint = 0.5 * (amp_max + amp_min)
    amplitude = amp_max - midpoint
    phase_scale = jnp.pi / (rho_max - rho_min)
    phase_shift = 0.5 * jnp.pi - phase_scale * rho_min
    transition = amplitude * jnp.sin(phase_scale * rho + phase_shift) + midpoint
    sine_values = jnp.where(rho >= rho_max, amp_min, jnp.where(rho <= rho_min, amp_max, transition))
    uniform_values = jnp.full_like(rho, float(uniform))
    return jnp.where(profile_type == "uniform", uniform_values, sine_values)


def _apply_quasineutrality_correction_jax(
    distributions: list,
    species: tuple[SpeciesConfig, ...],
    mesh: dict[str, Any],
    velocity: VelocityGrid,
    run: RunConfig,
):
    f = jnp.stack(distributions, axis=0)
    charge = jnp.asarray([float(item.charge) for item in species], dtype=jnp.float64)
    abs_b = jnp.asarray(mesh["abs_b"][0], dtype=jnp.float64)
    curl_normb_y = jnp.asarray(mesh["curl_normb_y"][0], dtype=jnp.float64)
    prefac_bps = jnp.asarray(
        [
            np.sqrt(2.0 * float(item.mass) * float(item.temp_scaling))
            * float(run.normalization.rho_ref)
            / (float(item.charge) * float(run.normalization.l_ref))
            for item in species
        ],
        dtype=jnp.float64,
    )
    weights = jnp.asarray(velocity.vp_weights, dtype=jnp.float64)[:, None] * jnp.asarray(
        velocity.mu_weights,
        dtype=jnp.float64,
    )[None, :]
    weights = jnp.pi * weights
    moment_weights = jnp.stack(
        [
            weights,
            weights * jnp.asarray(velocity.vp, dtype=jnp.float64)[:, None],
        ],
        axis=0,
    )
    moments = jnp.einsum("smvl,kvl->smk", f, moment_weights, optimize=True)
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    charge_moment = (
        abs_b[None, :] * moment_0 + prefac_bps[:, None] * curl_normb_y[None, :] * moment_vp
    ) * jnp.abs(charge[:, None])
    electron_mask = charge == -1.0
    ion_charge_density = jnp.sum(jnp.where(electron_mask[:, None], 0.0, charge_moment), axis=0)
    electron_charge_density = jnp.sum(jnp.where(electron_mask[:, None], charge_moment, 0.0), axis=0)
    ratio = jnp.where(
        electron_charge_density > jnp.finfo(jnp.float64).eps,
        ion_charge_density / electron_charge_density,
        1.0,
    )
    return jnp.where(electron_mask[:, None, None, None], f * ratio[None, :, None, None], f)


def _apply_full_toroidal_deterministic_noise_jax(f, mesh: dict[str, Any], run: RunConfig):
    noise_level = float(run.initial_condition.noise_level)
    if noise_level == 0.0:
        return f
    n_phi, n_sp, n_mesh, n_vp, n_mu = f.shape
    seed = jnp.asarray(int(run.initial_condition.noise_seed), dtype=jnp.int64)
    species = jnp.arange(1, n_sp + 1, dtype=jnp.int64)[None, :, None, None, None]
    phi = jnp.arange(1, n_phi + 1, dtype=jnp.int64)[:, None, None, None, None]
    point = jnp.arange(1, n_mesh + 1, dtype=jnp.int64)[None, None, :, None, None]
    vp = jnp.arange(1, n_vp + 1, dtype=jnp.int64)[None, None, None, :, None]
    mu = jnp.arange(1, n_mu + 1, dtype=jnp.int64)[None, None, None, None, :]
    key = seed + species * 1000003 + phi * 10007 + point * 101 + vp * 17 + mu
    random_int = jnp.mod(key * 1103515245 + 12345, 2147483648)
    noise = random_int.astype(jnp.float64) / jnp.asarray(2147483648.0, dtype=jnp.float64)
    mask = jnp.asarray(mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0], dtype=jnp.float64)[
        None, None, :, None, None
    ]
    return f * (1.0 + jnp.asarray(noise_level, dtype=jnp.float64) * noise * mask)


def _uses_deterministic_initial_noise(run: RunConfig) -> bool:
    return str(run.initial_condition.initial_perturbation).strip().lower() in {"deterministic_noise", "noise"}


def _write_outputs(request: RunRequest, run_result: RuntimeRunResult, report: RuntimeReport) -> None:
    output = request.paths.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "events.json").write_text(
        json.dumps(serialize_runtime_events(run_result.events), indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "genejax_refactor_run_summary.json").write_text(
        json.dumps(serialize_runtime_report(report), indent=2) + "\n",
        encoding="utf-8",
    )
    part = output / "part_1"
    part.mkdir(exist_ok=True)
    state = run_result.state
    np.savez_compressed(
        part / f"checkpoint_{state.step}.npz",
        distribution=np.asarray(state.distribution),
        phi=np.asarray(state.fields.phi),
        apar=np.asarray(state.fields.apar),
        bpar=np.asarray(state.fields.bpar),
        epar=np.asarray(state.fields.epar),
        time=np.asarray(state.time),
        step=np.asarray(state.step),
    )
    diagnostics = {
        "schema": "genejax_refactor.run_diagnostics.v1",
        "step": int(state.step),
        "time": float(state.time),
        "all_finite": bool(np.all(np.isfinite(np.asarray(state.distribution)))),
    }
    (part / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    _write_checkpoint_netcdf(part / "checkpoint_1.nc", state)
    _write_em_fields(part / "em_fields.nc", _field_history(run_result))


def _field_history(run_result: RuntimeRunResult) -> tuple[DynamicState, ...]:
    if run_result.step_results:
        return tuple(step.state for step in run_result.step_results)
    return (run_result.state,)


def _write_checkpoint_netcdf(path: Path, state: DynamicState) -> None:
    distribution = np.asarray(state.distribution, dtype=np.float64)
    if distribution.ndim != 5:
        raise ValueError(f"checkpoint distribution must have rank 5; got {distribution.ndim}")
    n_phi, n_species, n_mesh, n_vp, n_mu = distribution.shape
    with Dataset(path, "w") as ds:
        ds.createDimension("dim_time", 1)
        ds.createDimension("dim_RZ", int(n_mesh))
        ds.createDimension("dim_phi", int(n_phi))
        ds.createDimension("dim_vp", int(n_vp))
        ds.createDimension("dim_mu", int(n_mu))
        ds.createDimension("dim_sp", int(n_species))
        ds.createDimension("dim_bound", 5)
        ds.createVariable("lb_stripped", "i4", ("dim_bound",))[:] = np.asarray(
            [1, 1, 1, 1, 1],
            dtype=np.int32,
        )
        ds.createVariable("ub_stripped", "i4", ("dim_bound",))[:] = np.asarray(
            [n_mesh, n_phi, n_vp, n_mu, n_species],
            dtype=np.int32,
        )
        ds.createVariable("time", "f8", ("dim_time",))[:] = np.asarray([state.time], dtype=np.float64)
        ds.createVariable(
            "dist_func",
            "f8",
            ("dim_time", "dim_sp", "dim_mu", "dim_vp", "dim_phi", "dim_RZ"),
        )[0] = distribution.transpose(1, 4, 3, 0, 2)


def _write_em_fields(path: Path, states: tuple[DynamicState, ...]) -> None:
    phi = np.stack([np.asarray(state.fields.phi, dtype=np.float64) for state in states], axis=0)
    apar = np.stack([np.asarray(state.fields.apar, dtype=np.float64) for state in states], axis=0)
    bpar = np.stack([np.asarray(state.fields.bpar, dtype=np.float64) for state in states], axis=0)
    times = np.asarray([state.time for state in states], dtype=np.float64)
    with Dataset(path, "w") as ds:
        ds.createDimension("dim_time", int(phi.shape[0]))
        ds.createDimension("dim_phi", int(phi.shape[1]))
        ds.createDimension("dim_RZ", int(phi.shape[2]))
        ds.createVariable("time", "f8", ("dim_time",))[:] = times
        ds.createVariable("es_pot", "f8", ("dim_time", "dim_phi", "dim_RZ"))[:] = phi
        ds.createVariable("A_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))[:] = apar
        ds.createVariable("B_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))[:] = bpar


def _resolve_equilibrium(equilibrium: Path | None, params: Path, run: RunConfig) -> Path:
    if equilibrium is not None:
        return Path(equilibrium)
    path = Path(run.numerical_equilibrium.path_to_netcdf)
    if not path.is_absolute():
        path = params.parent / path
    if path.is_dir() and run.numerical_equilibrium.equilibrium_case:
        path = path / f"{run.numerical_equilibrium.equilibrium_case}.nc"
    if path.suffix == "" and run.numerical_equilibrium.equilibrium_case and not path.exists():
        path = path.with_suffix(".nc")
    return path


def _validate_request(run: RunConfig, field_solver: str) -> None:
    if str(run.time_loop.time_stepping_scheme).lower() != "rk4":
        raise ValueError("genejax-refactor-run currently supports only rk4")
    if int(run.time_loop.n_timesteps) < 0:
        raise ValueError("n_timesteps must be non-negative")
    if _normalize_field_solver(field_solver) not in {"direct", "gmg"}:
        raise ValueError("genejax-refactor-run currently supports only --field-solver direct|gmg")


def _normalize_field_solver(field_solver: str) -> str:
    value = str(field_solver).strip().lower()
    if value == "multigrid":
        return "gmg"
    return value


def _field_policy(request: RunRequest) -> dict[str, Any]:
    solver = request.field_solver
    policy = GMGPolicy(
        maxiter=int(request.run.field_solve.maxiter),
        atol=float(request.run.field_solve.restol_zero),
    )
    return {
        "solver": solver,
        "policy": policy,
        "levels": int(request.run.mesh.n_levels),
    }
