"""Stage-by-stage runtime audit against GENEX raw dumps."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..state.boundary_conditions import apply_boundary_conditions
from ..context import build_static_context_from_ref, initialize_empty_state
from ..state.distribution import with_initial_distribution
from .operators.collisions import (
    compute_bgk_collision_rhs,
    compute_collision_moments,
    compute_coulomb_logarithm,
)
from .fields.inputs import compute_field_equation_inputs
from .fields.solve import solve_fields_direct
from .fields.ohms_law import compute_ohms_law_inputs, solve_ohms_law_direct
from ..grids.toroidal import (
    slice_context_phi,
    slice_state_phi,
    stack_plane_states,
)
from ..types import FieldState, SimulationState, SpeciesState, StateDerivative, StaticContext
from .operators.vlasov_rhs import (
    compute_vlasov_dynamic_rhs,
    compute_vlasov_static_rhs_toroidal,
)


GENEX_STAGE_AUDIT_MAGIC = 1195661889
GENEX_DUMP_ARRAYS = (
    "dist",
    "phi",
    "apar",
    "bpar",
    "epar",
    "co_qn",
    "b_qn",
    "b_amp",
    "b_bpar",
    "b_ohm",
    "lambda_ohm",
    "mom_coll",
)


@dataclass(frozen=True)
class GenexStageDump:
    label: str
    stage: int
    rank: int
    time: float
    arrays: dict[str, np.ndarray]


def load_genex_stage_dump(path: Path) -> GenexStageDump:
    """Read a GENEX stage audit binary dump."""

    stem = path.stem
    if not stem.startswith("stage_audit_"):
        raise ValueError(f"not a GENEX stage audit dump: {path}")
    label_with_stage = stem.removeprefix("stage_audit_").rsplit("_r", 1)[0]
    label, stage_text = label_with_stage.rsplit("_s", 1)
    arrays: dict[str, np.ndarray] = {}
    with path.open("rb") as stream:
        magic = int(np.fromfile(stream, dtype="<i4", count=1)[0])
        if magic != GENEX_STAGE_AUDIT_MAGIC:
            raise ValueError(f"{path} has unexpected magic {magic}")
        stage = int(np.fromfile(stream, dtype="<i4", count=1)[0])
        rank = int(np.fromfile(stream, dtype="<i4", count=1)[0])
        time = float(np.fromfile(stream, dtype="<f8", count=1)[0])
        for name in GENEX_DUMP_ARRAYS:
            ndim = int(np.fromfile(stream, dtype="<i4", count=1)[0])
            shape = tuple(int(item) for item in np.fromfile(stream, dtype="<i8", count=ndim))
            values = np.fromfile(stream, dtype="<f8", count=int(np.prod(shape)))
            arrays[name] = values.reshape(shape, order="F")
    if int(stage_text) != stage:
        raise ValueError(f"{path} file name stage {stage_text} does not match header stage {stage}")
    return GenexStageDump(label=label, stage=stage, rank=rank, time=time, arrays=arrays)


def audit_genex_stage_dumps(
    *,
    dump_dir: Path = Path("run_genex"),
    params_path: Path = Path("run_genex/params_in.txt"),
    mesh_path: Path = Path("run_genex/mesh.nc"),
    equilibrium_path: Path = Path("run_genex/TCV-X21.nc"),
    spline_backend: str = "parallax-numpy",
    rk4_substeps: int = 1,
    initial_perturbation_override: str | None = None,
    atol: float = 1.0e-9,
    rtol: float = 0.0,
) -> dict[str, Any]:
    """Replay one JAX RK4 step and compare each audited GENEX stage dump."""

    context, state = _initialize_toroidal_stage_audit_state(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        spline_backend=spline_backend,
        rk4_substeps=rk4_substeps,
        initial_perturbation_override=initial_perturbation_override,
    )
    dt = float(context.run.time_loop.dt)
    nodes = (0.0, 0.5, 0.5, 1.0)
    weights = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
    initial = state
    accumulated = state
    previous_k: StateDerivative | None = None
    collogs = _collision_logs_by_phi(initial, context)
    stage_reports: dict[str, Any] = {}

    for stage_index, (node, weight) in enumerate(zip(nodes, weights, strict=True), start=1):
        if stage_index == 1:
            stage_state = initial
        else:
            if previous_k is None:
                raise RuntimeError("missing previous RK4 derivative")
            stage_state = _state_plus_derivative(
                initial,
                previous_k,
                scale=node * dt,
                time=float(initial.time + node * dt),
                step_index=int(initial.step_index),
            )
        derivative, artifacts = _evolve_toroidal_stage(
            stage_state,
            context,
            stage_index=stage_index,
            solve_fields_before_rhs=stage_index != 1,
            collogs=collogs,
        )
        stage_reports[str(stage_index)] = _compare_stage_artifacts(
            dump_dir=dump_dir,
            stage_index=stage_index,
            artifacts=artifacts,
            context=context,
            atol=atol,
            rtol=rtol,
        )
        accumulated = _state_plus_derivative(
            accumulated,
            derivative,
            scale=weight * dt,
            time=float(initial.time),
            step_index=int(initial.step_index),
        )
        previous_k = derivative

    finished_input = replace(
        accumulated,
        time=float(initial.time + dt),
        step_index=int(initial.step_index + 1),
    )
    final_planes: list[SimulationState] = []
    for phi_index in range(int(context.equilibrium.phi.size)):
        plane_context = slice_context_phi(context, phi_index)
        plane_state = slice_state_phi(finished_input, phi_index)
        plane_state = apply_boundary_conditions(plane_state, plane_context)
        fields, _ = solve_fields_direct(plane_state, plane_context)
        final_planes.append(replace(plane_state, fields=fields))
    final_state = stack_plane_states(final_planes, context)
    final_artifact = _state_artifact(final_state)
    final_report = _compare_dump(
        dump_dir / "stage_audit_final_state_s4_r0.bin",
        final_artifact,
        context=context,
        atol=atol,
        rtol=rtol,
    )
    return {
        "schema": "genejax.refactor.runtime.stage_audit.v1",
        "initial_perturbation_override": initial_perturbation_override,
        "passed": bool(
            all(_label_report_passed(report) for stage in stage_reports.values() for report in stage.values())
            and _label_report_passed(final_report)
        ),
        "tolerances": {"atol": float(atol), "rtol": 0.0},
        "stages": stage_reports,
        "final_state_s4": final_report,
    }


def _initialize_toroidal_stage_audit_state(
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    spline_backend: str,
    rk4_substeps: int,
    initial_perturbation_override: str | None,
) -> tuple[StaticContext, SimulationState]:
    """Build the exact toroidal initial state used by stage-dump replay.

    Deterministic GENEX perturbations depend on the 1-based toroidal plane
    index ``k``.  Building one plane and broadcasting it is therefore only
    valid for unperturbed references.
    """

    from dataclasses import replace

    context = build_static_context_from_ref(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        spline_backend=spline_backend,
        rk4_substeps=rk4_substeps,
    )
    if initial_perturbation_override is not None:
        initial_condition = replace(
            context.run.initial_condition,
            initial_perturbation=str(initial_perturbation_override),
            noise_level=0.0 if str(initial_perturbation_override) == "none" else context.run.initial_condition.noise_level,
        )
        context = replace(context, run=replace(context.run, initial_condition=initial_condition))

    planes: list[SimulationState] = []
    for phi_index in range(int(context.equilibrium.phi.size)):
        plane_context = slice_context_phi(context, phi_index)
        plane_state = with_initial_distribution(initialize_empty_state(plane_context), plane_context)
        fields, _ = solve_fields_direct(plane_state, plane_context)
        planes.append(replace(plane_state, fields=fields))
    return context, stack_plane_states(planes, context)


def _evolve_toroidal_stage(
    state: SimulationState,
    context: StaticContext,
    *,
    stage_index: int,
    solve_fields_before_rhs: bool,
    collogs: list[np.ndarray | None],
) -> tuple[StateDerivative, dict[str, dict[str, Any]]]:
    stage_planes: list[SimulationState] = []
    field_inputs_by_phi = []
    for phi_index in range(int(context.equilibrium.phi.size)):
        plane_context = slice_context_phi(context, phi_index)
        plane_state = slice_state_phi(state, phi_index)
        stage_plane = apply_boundary_conditions(plane_state, plane_context) if solve_fields_before_rhs else plane_state
        field_inputs = compute_field_equation_inputs(stage_plane, plane_context)
        solved_fields, _ = solve_fields_direct(stage_plane, plane_context, field_inputs)
        if solve_fields_before_rhs:
            stage_plane = replace(stage_plane, fields=solved_fields)
        stage_planes.append(stage_plane)
        field_inputs_by_phi.append(field_inputs)

    exchanged_stage_state = stack_plane_states(stage_planes, context)
    static_full = compute_vlasov_static_rhs_toroidal(exchanged_stage_state, context)

    plane_derivatives: list[StateDerivative] = []
    plane_artifacts: list[dict[str, dict[str, Any]]] = []
    for phi_index in range(int(context.equilibrium.phi.size)):
        derivative, artifacts = _evolve_plane_stage(
            slice_state_phi(exchanged_stage_state, phi_index),
            slice_context_phi(context, phi_index),
            stage_index=stage_index,
            field_inputs=field_inputs_by_phi[phi_index],
            static_species=tuple(
                SpeciesState(name=item.name, distribution=np.asarray(item.distribution[phi_index], dtype=np.float64))
                for item in static_full
            ),
            collog=collogs[phi_index],
        )
        plane_derivatives.append(derivative)
        plane_artifacts.append(artifacts)
    return (
        _stack_derivatives(plane_derivatives, context),
        _stack_artifacts(plane_artifacts, context),
    )


def _evolve_plane_stage(
    state: SimulationState,
    context: StaticContext,
    *,
    stage_index: int,
    field_inputs,
    static_species: tuple[SpeciesState, ...],
    collog: np.ndarray | None,
) -> tuple[StateDerivative, dict[str, dict[str, Any]]]:
    stage_state = state
    collision_species = compute_bgk_collision_rhs(stage_state, context, collog=collog)
    pre_dynamic_species = tuple(
        replace(
            static_item,
            distribution=static_item.distribution + collision_item.distribution,
        )
        for static_item, collision_item in zip(static_species, collision_species, strict=True)
    )
    lambda_ohm, b_ohm = compute_ohms_law_inputs(stage_state, pre_dynamic_species, context)
    e_parallel, _ = solve_ohms_law_direct(stage_state, pre_dynamic_species, context)
    dynamic_species = compute_vlasov_dynamic_rhs(stage_state, context, e_parallel=e_parallel)
    combined_species = tuple(
        replace(
            pre_dynamic_item,
            distribution=pre_dynamic_item.distribution + dynamic_item.distribution,
        )
        for pre_dynamic_item, dynamic_item in zip(pre_dynamic_species, dynamic_species, strict=True)
    )
    derivative = StateDerivative(
        fields=FieldState(
            phi=np.zeros_like(stage_state.fields.phi),
            apar=np.zeros_like(stage_state.fields.apar),
            bpar=np.zeros_like(stage_state.fields.bpar),
        ),
        species=combined_species,
        metadata={"stage": int(stage_index)},
    )
    artifacts = {
        "stage_state": {
            **_state_artifact(stage_state),
            "co_qn": field_inputs.co_qn,
            "b_qn": field_inputs.b_qn,
            "b_amp": field_inputs.b_amps_law,
            "b_bpar": field_inputs.b_bpar,
        },
        "static_rhs": {"species": _species_dict(static_species)},
        "pre_dynamic_rhs": {"species": _species_dict(pre_dynamic_species)},
        "ohms_state": {
            **_state_artifact(replace(stage_state, fields=replace(stage_state.fields))),
            "epar": e_parallel,
            "b_ohm": b_ohm,
            "lambda_ohm": lambda_ohm,
        },
        "combined_rhs": {"species": _species_dict(combined_species)},
    }
    return derivative, artifacts


def _compare_stage_artifacts(
    *,
    dump_dir: Path,
    stage_index: int,
    artifacts: dict[str, dict[str, Any]],
    context: StaticContext,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    return {
        label: _compare_dump(
            dump_dir / f"stage_audit_{label}_s{stage_index}_r0.bin",
            artifact,
            context=context,
            atol=atol,
            rtol=rtol,
        )
        for label, artifact in artifacts.items()
    }


def _compare_dump(
    path: Path,
    artifact: dict[str, Any],
    *,
    context: StaticContext,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    dump = load_genex_stage_dump(path)
    comparisons: dict[str, Any] = {}
    if "species" in artifact:
        ref_species = _dump_species(dump, context)
        for name, values in artifact["species"].items():
            comparisons[f"dist/{name}"] = _comparison_stats(values, ref_species[name], atol=atol, rtol=rtol)
    for field_name in ("phi", "apar", "bpar", "epar", "co_qn", "b_qn", "b_amp", "b_bpar", "b_ohm", "lambda_ohm"):
        if field_name in artifact:
            comparisons[field_name] = _comparison_stats(
                artifact[field_name],
                _dump_plane_field(dump, field_name),
                atol=atol,
                rtol=rtol,
            )
    return {
        "path": str(path),
        "stage": int(dump.stage),
        "rank": int(dump.rank),
        "time": float(dump.time),
        "passed": bool(_comparisons_passed(comparisons)),
        "comparisons": comparisons,
    }


def _comparison_stats(actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> dict[str, Any]:
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if a.shape != e.shape:
        return {
            "shape_match": False,
            "actual_shape": list(a.shape),
            "expected_shape": list(e.shape),
            "allclose": False,
        }
    diff = np.abs(a - e)
    denom = np.maximum(np.abs(e), 1.0e-300)
    return {
        "shape_match": True,
        "shape": list(a.shape),
        "allclose": bool(np.allclose(a, e, atol=atol, rtol=0.0)),
        "atol": float(atol),
        "rtol": 0.0,
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "max_rel": float(np.max(diff / denom)) if diff.size else 0.0,
        "actual_max_abs": float(np.max(np.abs(a))) if a.size else 0.0,
        "expected_max_abs": float(np.max(np.abs(e))) if e.size else 0.0,
    }


def _comparisons_passed(comparisons: dict[str, Any]) -> bool:
    return all(bool(item.get("allclose")) for item in comparisons.values())


def _label_report_passed(report: dict[str, Any]) -> bool:
    return bool(report.get("passed"))


def _dump_species(dump: GenexStageDump, context: StaticContext) -> dict[str, np.ndarray]:
    raw = np.asarray(dump.arrays["dist"], dtype=np.float64)
    return {
        species.name: raw[:, :, :, :, index].transpose(1, 0, 2, 3)
        for index, species in enumerate(context.run.species)
    }


def _dump_plane_field(dump: GenexStageDump, name: str) -> np.ndarray:
    return np.asarray(dump.arrays[name], dtype=np.float64).T


def _state_artifact(state: SimulationState) -> dict[str, Any]:
    return {
        "species": _species_dict(state.species),
        "phi": np.asarray(state.fields.phi, dtype=np.float64),
        "apar": np.asarray(state.fields.apar, dtype=np.float64),
        "bpar": np.asarray(state.fields.bpar, dtype=np.float64),
    }


def _species_dict(species: tuple[SpeciesState, ...]) -> dict[str, np.ndarray]:
    return {
        item.name: np.asarray(item.distribution, dtype=np.float64)
        for item in species
    }


def _stack_artifacts(
    plane_artifacts: list[dict[str, dict[str, Any]]],
    context: StaticContext,
) -> dict[str, dict[str, Any]]:
    labels = tuple(plane_artifacts[0])
    result: dict[str, dict[str, Any]] = {}
    for label in labels:
        keys = tuple(plane_artifacts[0][label])
        result[label] = {}
        for key in keys:
            values = [item[label][key] for item in plane_artifacts]
            if key == "species":
                result[label][key] = {
                    species.name: np.stack(
                        [value[species.name] for value in values],
                        axis=0,
                    )
                    for species in context.run.species
                }
            else:
                result[label][key] = np.stack(values, axis=0)
    return result


def _stack_derivatives(
    derivatives: list[StateDerivative],
    context: StaticContext,
) -> StateDerivative:
    first = derivatives[0]
    return StateDerivative(
        fields=FieldState(
            phi=np.stack([item.fields.phi for item in derivatives], axis=0),
            apar=np.stack([item.fields.apar for item in derivatives], axis=0),
            bpar=np.stack([item.fields.bpar for item in derivatives], axis=0),
        ),
        species=tuple(
            SpeciesState(
                name=species.name,
                distribution=np.stack(
                    [item.species[index].distribution for item in derivatives],
                    axis=0,
                ),
            )
            for index, species in enumerate(context.run.species)
        ),
        metadata=first.metadata,
    )


def _state_plus_derivative(
    state: SimulationState,
    derivative: StateDerivative,
    *,
    scale: float,
    time: float,
    step_index: int,
) -> SimulationState:
    by_name = {item.name: item.distribution for item in derivative.species}
    species = tuple(
        replace(
            item,
            distribution=np.asarray(item.distribution, dtype=np.float64)
            + float(scale) * by_name[item.name],
        )
        for item in state.species
    )
    return replace(
        state,
        time=float(time),
        step_index=int(step_index),
        species=species,
    )


def _collision_logs_by_phi(
    state: SimulationState,
    context: StaticContext,
) -> list[np.ndarray | None]:
    if context.run.collisions.coll_type != "bgk":
        return [None for _ in range(int(context.equilibrium.phi.size))]
    return [
        compute_coulomb_logarithm(
            compute_collision_moments(slice_state_phi(state, phi_index), slice_context_phi(context, phi_index)),
            slice_context_phi(context, phi_index),
        )
        for phi_index in range(int(context.equilibrium.phi.size))
    ]
