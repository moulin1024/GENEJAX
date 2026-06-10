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
from genejax_refactor.field_solver.inputs import build_maxwell_field_inputs
from genejax_refactor.field_solver.stage import (
    EquationSolveDiagnostics,
    FieldSolveOutputs,
    solve_field_stage_direct,
)
from genejax_refactor.io import serialize_runtime_events, serialize_runtime_report
from genejax_refactor.io.params import read_run_config
from genejax_refactor.io.state import RunConfig, SpeciesConfig, VelocityGrid
from genejax_refactor.kinetic.collision_operator import collision_cache, collision_coulomb_logarithm
from genejax_refactor.kinetic.static_operator import static_operator_cache
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.model import StageContext, StaticModel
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
from genejax_refactor.timestep.rk import step_kinetic_field_rk
from genejax_refactor.timestep.stage import evaluate_kinetic_field_stage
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
        return cls(paths=paths, run=run, field_solver=str(field_solver))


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
    return StaticModel(
        case=request,
        mesh=mesh,
        velocity_grid=velocity,
        species=request.run.species,
        kinetic_static_arrays=kinetic_arrays,
        ohm_arrays=_ohm_arrays(request.run, mesh, velocity),
        field_inputs_static=field_arrays,
        field_static=solver_static,
        field_caches=field_caches,
        plans={
            "static_vlasov": StaticVlasovPlan(include_vp_advection=True),
            "collision": CollisionPlan(include_relaxation=True),
            "induction": InductionPlan(include_epar=True),
        },
        policies={"field": {"solver": request.field_solver}},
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
    plan = RuntimePlan(static_model=static_model, dt=request.dt)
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
            ("params", str(request.paths.params)),
        ),
    )
    _write_outputs(request, run_result, report)
    return RunArtifacts(run_result=run_result, report=report, output_dir=request.paths.output_dir)


def _step_case(plan: RuntimePlan, state: DynamicState):
    static_model = plan.static_model
    static_plan = static_model.plans["static_vlasov"]
    collision_plan = static_model.plans["collision"]
    induction_plan = static_model.plans["induction"]
    cached_collog = _cached_collision_logarithm(static_model, state)

    def stage_input_builder(t, stage_state, _args, *, stage_index: int):
        if int(stage_index) != 1:
            stage_state = solve_fields_for_state(static_model, stage_state)
        context = StageContext(
            static_model=static_model,
            state=stage_state,
            stage_time=float(t),
            stage_index=stage_index,
        )
        collision = dict(static_model.kinetic_static_arrays["collision"])
        collision["collision_target"] = np.asarray(stage_state.distribution)
        if cached_collog is not None:
            collision["collision_collog"] = cached_collog
        return build_kinetic_field_stage_inputs(
            context,
            overlays=StageInputOverlays(static_arrays={"collision": collision}),
        )

    def stage_evaluator(inputs):
        field_inputs = build_maxwell_field_inputs(inputs.distribution, static_model.field_inputs_static)
        return evaluate_kinetic_field_stage(
            replace(inputs, field_inputs=field_inputs),
            static_plan=static_plan,
            collision_plan=collision_plan,
            induction_plan=induction_plan,
            field_solver=_direct_field_solver,
        )

    step = step_kinetic_field_rk(
        state,
        t0=state.time,
        dt=plan.dt,
        state_update=_state_update,
        stage_input_builder=stage_input_builder,
        stage_evaluator=stage_evaluator,
    )
    next_state = replace(step.state, time=float(state.time + plan.dt), step=int(state.step + 1))
    return step._replace(state=solve_fields_for_state(static_model, next_state))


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


def _direct_field_solver(field_inputs, field_static, field_caches, **kwargs) -> FieldSolveOutputs:
    return solve_field_stage_direct(field_inputs, field_static, field_caches, **kwargs)


def solve_fields_for_state(static_model: StaticModel, state: DynamicState) -> DynamicState:
    """Return ``state`` with direct-solved Maxwell fields for its distribution."""

    field_inputs = build_maxwell_field_inputs(state.distribution, static_model.field_inputs_static)
    fields = solve_field_stage_direct(field_inputs, static_model.field_static, static_model.field_caches)
    return replace(
        state,
        fields=FieldState(
            phi=np.asarray(fields.phi),
            apar=np.asarray(fields.apar),
            bpar=np.asarray(fields.bpar),
            epar=np.asarray(fields.epar),
        ),
    )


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
        field_level = _read_finest_field_level(ds)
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


def _read_finest_field_level(ds) -> dict[str, np.ndarray | float]:
    level = ds.groups["multigrid"].groups["multigrid_plane001"].groups["mesh_lvl_001"]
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


def _field_solver_static_from_mesh(mesh: dict[str, Any]):
    level = mesh["field_level"]
    host = make_host_level(
        level["cart_i"],
        level["cart_j"],
        level["pinfo"],
        spacing=float(level["spacing"]),
        level_index=0,
        index_neighbor=level.get("index_neighbor"),
        inner_indices=level.get("inner_indices"),
        boundary_indices=level.get("boundary_indices"),
        ghost_indices=level.get("ghost_indices"),
    )
    levels = jaxify_hierarchy((host,), jnp)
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


def _maxwellian_distribution(
    *,
    density: np.ndarray,
    temperature: np.ndarray,
    abs_b: np.ndarray,
    vp: np.ndarray,
    mu: np.ndarray,
    temp_scaling: float,
) -> np.ndarray:
    temp = np.maximum(np.asarray(temperature, dtype=np.float64) / float(temp_scaling), 1.0e-300)
    kernel = (
        np.asarray(vp, dtype=np.float64)[None, :, None] * np.asarray(vp, dtype=np.float64)[None, :, None]
        + np.asarray(abs_b, dtype=np.float64)[:, None, None] * np.asarray(mu, dtype=np.float64)[None, None, :]
    )
    return np.asarray(density, dtype=np.float64)[:, None, None] * (np.pi * temp[:, None, None]) ** -1.5 * np.exp(
        -kernel / temp[:, None, None]
    )


def _profile_values(species: SpeciesConfig, rho: np.ndarray, *, kind: str) -> np.ndarray:
    profile = species.profile
    if profile is None:
        return np.ones_like(rho, dtype=np.float64)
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
        return np.full_like(np.asarray(rho, dtype=np.float64), float(uniform))
    if profile_type != "sine":
        raise ValueError(f"unsupported {kind} profile type: {profile_type!r}")
    midpoint = 0.5 * (float(sine.amp_max) + float(sine.amp_min))
    amplitude = float(sine.amp_max) - midpoint
    phase_scale = np.pi / (float(sine.rho_max) - float(sine.rho_min))
    phase_shift = 0.5 * np.pi - phase_scale * float(sine.rho_min)
    transition = amplitude * np.sin(phase_scale * rho + phase_shift) + midpoint
    return np.where(rho >= sine.rho_max, sine.amp_min, np.where(rho <= sine.rho_min, sine.amp_max, transition))


def _apply_quasineutrality_correction(
    distributions: list[np.ndarray],
    species: tuple[SpeciesConfig, ...],
    mesh: dict[str, Any],
    velocity: VelocityGrid,
    run: RunConfig,
) -> list[np.ndarray]:
    n_mesh = int(mesh["n_mesh"])
    ion_charge_density = np.zeros(n_mesh, dtype=np.float64)
    electron_charge_density = np.zeros(n_mesh, dtype=np.float64)
    for dist, item in zip(distributions, species, strict=True):
        area = _velocity_area_weights_for_species(mesh, velocity, run, item)
        charge_moment = np.sum(dist * area, axis=(1, 2)) * abs(float(item.charge))
        if float(item.charge) == -1.0:
            electron_charge_density += charge_moment
        else:
            ion_charge_density += charge_moment
    ratio = np.divide(
        ion_charge_density,
        electron_charge_density,
        out=np.ones_like(ion_charge_density),
        where=electron_charge_density > np.finfo(np.float64).eps,
    )
    return [dist * ratio[:, None, None] if float(item.charge) == -1.0 else dist for dist, item in zip(distributions, species, strict=True)]


def _velocity_area_weights_for_species(
    mesh: dict[str, Any],
    velocity: VelocityGrid,
    run: RunConfig,
    species: SpeciesConfig,
) -> np.ndarray:
    prefac_bps = (
        np.sqrt(2.0 * float(species.mass) * float(species.temp_scaling))
        * float(run.normalization.rho_ref)
        / (float(species.charge) * float(run.normalization.l_ref))
    )
    abs_b = np.asarray(mesh["abs_b"][0], dtype=np.float64)
    curl_normb_y = np.asarray(mesh["curl_normb_y"][0], dtype=np.float64)
    vp = np.asarray(velocity.vp, dtype=np.float64)
    bps = abs_b[:, None, None] + prefac_bps * vp[None, :, None] * curl_normb_y[:, None, None]
    return (
        np.pi
        * np.asarray(velocity.vp_weights, dtype=np.float64)[None, :, None]
        * np.asarray(velocity.mu_weights, dtype=np.float64)[None, None, :]
        * bps
    )


def _uses_deterministic_initial_noise(run: RunConfig) -> bool:
    return str(run.initial_condition.initial_perturbation).strip().lower() in {"deterministic_noise", "noise"}


def _apply_full_toroidal_deterministic_noise_inplace(
    f: np.ndarray,
    mesh: dict[str, Any],
    run: RunConfig,
) -> None:
    noise_level = float(run.initial_condition.noise_level)
    if noise_level == 0.0:
        return
    n_phi, n_sp, n_mesh, n_vp, n_mu = f.shape
    seed = np.int64(run.initial_condition.noise_seed)
    is_compute = np.asarray(mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0], dtype=np.float64)
    point_axis = np.arange(1, n_mesh + 1, dtype=np.int64)[:, None, None]
    vp_axis = np.arange(1, n_vp + 1, dtype=np.int64)[None, :, None]
    mu_axis = np.arange(1, n_mu + 1, dtype=np.int64)[None, None, :]
    compute_mask = is_compute[:, None, None]
    for phi_index in range(n_phi):
        phi = np.int64(phi_index + 1)
        for species_index in range(n_sp):
            species = np.int64(species_index + 1)
            key = (
                seed
                + species * np.int64(1000003)
                + phi * np.int64(10007)
                + point_axis * np.int64(101)
                + vp_axis * np.int64(17)
                + mu_axis
            )
            random_int = np.mod(key * np.int64(1103515245) + np.int64(12345), np.int64(2147483648))
            noise = random_int.astype(np.float64) / 2147483648.0
            f[phi_index, species_index] *= 1.0 + noise_level * noise * compute_mask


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
    if str(field_solver) != "direct":
        raise ValueError("genejax-refactor-run currently supports only --field-solver direct")
