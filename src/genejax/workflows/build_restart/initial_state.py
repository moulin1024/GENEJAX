"""Generate initial runtime restart states with host NumPy/SciPy code."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
from typing import Any
import resource
import sys
import time

import numpy as np
from netCDF4 import Dataset

from genejax.genex.audit import compute_field_equation_inputs
from genejax.genex.audit import solve_fields_direct
from genejax.io.layout import slice_context_phi, slice_state_phi
from genejax.io.restart import write_restart_h5
from genejax.workflows.initial_conditions import build_initial_distribution
from genejax.io.state import FieldState, SimulationState, SpeciesState, StaticContext


def build_initial_state_host(
    context: StaticContext,
    *,
    solve_initial_fields: bool = True,
    distribution_backend: str = "numpy",
    initial_field_solver: str = "scipy_direct",
    n_levels: int | None = None,
    iterative_tol: float = 1.0e-10,
    iterative_atol: float = 1.0e-12,
    iterative_maxiter: int = 15,
) -> tuple[SimulationState, dict[str, Any]]:
    """Build a full toroidal initial state and optionally solve initial fields."""

    t0 = time.perf_counter()
    f = build_initial_distribution(context, backend=distribution_backend)
    distribution_elapsed = time.perf_counter() - t0
    distribution_memory = _memory_snapshot()
    n_phi, _n_sp, n_mesh, _n_vp, _n_mu = f.shape
    fields = FieldState(
        phi=np.zeros((n_phi, n_mesh), dtype=np.float64),
        apar=np.zeros((n_phi, n_mesh), dtype=np.float64),
        bpar=np.zeros((n_phi, n_mesh), dtype=np.float64),
    )
    state = SimulationState(
        time=0.0,
        step_index=0,
        fields=fields,
        species=tuple(
            SpeciesState(name=species.name, distribution=f[:, index])
            for index, species in enumerate(context.run.species)
        ),
        metadata={
            "schema": "genejax.workflows.simulation_state.v1",
            "state_kind": "preprocessed_initial",
            "distribution_schema": "genejax.workflows.distribution.v1",
            "use_canonical_maxw": bool(context.run.initial_condition.use_canonical_maxw),
            "quasineutrality_correction": "electron_rescale",
            "distribution_backend": str(distribution_backend),
        },
    )
    if not solve_initial_fields:
        return state, {
            "schema": "genejax.workflows.initial_state.v1",
            "initial_fields": "zero",
            "distribution_backend": str(distribution_backend),
            "timings": {"distribution_s": distribution_elapsed, "field_solve_s": 0.0},
            "memory": {
                "after_distribution": distribution_memory,
                "after_field_solve": _memory_snapshot(),
            },
        }

    field_t0 = time.perf_counter()
    initial_field_solver = str(initial_field_solver)
    if initial_field_solver == "scipy_direct":
        state, field_report = _solve_initial_fields_scipy_direct(state, context)
    elif initial_field_solver in {"jax_direct", "jax_gmg", "jax_gmg_structured"}:
        state, field_report = _solve_initial_fields_jax(
            state,
            context,
            field_solver=initial_field_solver,
            n_levels=n_levels,
            iterative_tol=iterative_tol,
            iterative_atol=iterative_atol,
            iterative_maxiter=iterative_maxiter,
        )
    else:
        raise ValueError(f"unknown initial_field_solver: {initial_field_solver!r}")
    field_elapsed = time.perf_counter() - field_t0
    field_memory = _memory_snapshot()

    state = replace(state, metadata={**state.metadata, "initial_fields": initial_field_solver})
    return state, {
        "schema": "genejax.workflows.initial_state.v1",
        "initial_fields": initial_field_solver,
        "distribution_backend": str(distribution_backend),
        "field_solve": field_report,
        "timings": {
            "distribution_s": distribution_elapsed,
            "field_solve_s": field_elapsed,
        },
        "memory": {
            "after_distribution": distribution_memory,
            "after_field_solve": field_memory,
        },
    }


def generate_initial_restart(
    context: StaticContext,
    output_path: Path,
    *,
    genex_output_dir: Path | None = None,
    solve_initial_fields: bool = True,
    distribution_backend: str = "numpy",
    initial_field_solver: str = "scipy_direct",
    n_levels: int | None = None,
    iterative_tol: float = 1.0e-10,
    iterative_atol: float = 1.0e-12,
    iterative_maxiter: int = 15,
) -> tuple[Path, dict[str, Any]]:
    """Generate and write an initial runtime restart file."""

    t0 = time.perf_counter()
    state, report = build_initial_state_host(
        context,
        solve_initial_fields=solve_initial_fields,
        distribution_backend=distribution_backend,
        initial_field_solver=initial_field_solver,
        n_levels=n_levels,
        iterative_tol=iterative_tol,
        iterative_atol=iterative_atol,
        iterative_maxiter=iterative_maxiter,
    )
    build_elapsed = time.perf_counter() - t0
    write_t0 = time.perf_counter()
    output = write_restart_h5(output_path, state, context, metadata=report)
    write_elapsed = time.perf_counter() - write_t0
    genex_outputs = None
    genex_write_elapsed = 0.0
    if genex_output_dir is not None:
        genex_t0 = time.perf_counter()
        genex_outputs = write_genex_initial_outputs(Path(genex_output_dir), state, context)
        genex_write_elapsed = time.perf_counter() - genex_t0
    write_memory = _memory_snapshot()
    report = {
        **report,
        "timings": {
            **dict(report.get("timings", {})),
            "build_state_s": build_elapsed,
            "write_restart_s": write_elapsed,
            "write_genex_outputs_s": genex_write_elapsed,
            "total_s": build_elapsed + write_elapsed + genex_write_elapsed,
        },
        "memory": {
            **dict(report.get("memory", {})),
            "after_write": write_memory,
        },
    }
    if genex_outputs is not None:
        report["genex_outputs"] = genex_outputs
    return output, report


def write_genex_initial_outputs(
    output_dir: Path,
    state: SimulationState,
    context: StaticContext,
) -> dict[str, str]:
    """Write initial state using the GENEX ``part_1`` NetCDF layout."""

    part_dir = Path(output_dir) / "part_1"
    checkpoint_path = part_dir / "checkpoint_1.nc"
    em_fields_path = part_dir / "em_fields.nc"
    _write_genex_checkpoint(checkpoint_path, state, context)
    _write_genex_em_fields(em_fields_path, state, context)
    return {
        "part_dir": str(part_dir),
        "checkpoint": str(checkpoint_path),
        "em_fields": str(em_fields_path),
    }


def _write_genex_checkpoint(path: Path, state: SimulationState, context: StaticContext) -> None:
    n_mesh = int(np.asarray(state.fields.phi).shape[-1])
    n_phi = int(context.run.mesh.n_points_phi)
    n_vp = int(context.run.mesh.n_points_vp)
    n_mu = int(context.run.mesh.n_points_mu)
    n_sp = len(state.species)
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as dataset:
        dataset.createDimension("dim_time", 1)
        dataset.createDimension("dim_RZ", n_mesh)
        dataset.createDimension("dim_phi", n_phi)
        dataset.createDimension("dim_vp", n_vp)
        dataset.createDimension("dim_mu", n_mu)
        dataset.createDimension("dim_sp", n_sp)
        dataset.createDimension("dim_bound", 5)
        dataset.createVariable("lb_stripped", "i4", ("dim_bound",))[:] = np.asarray(
            [1, 1, 1, 1, 1],
            dtype=np.int32,
        )
        dataset.createVariable("ub_stripped", "i4", ("dim_bound",))[:] = np.asarray(
            [n_mesh, n_phi, n_vp, n_mu, n_sp],
            dtype=np.int32,
        )
        dataset.createVariable("time", "f8", ("dim_time",))[:] = np.asarray([state.time], dtype=np.float64)
        dist = dataset.createVariable(
            "dist_func",
            "f8",
            ("dim_time", "dim_sp", "dim_mu", "dim_vp", "dim_phi", "dim_RZ"),
        )
        stacked = np.stack(
            [
                np.asarray(item.distribution, dtype=np.float64).transpose(3, 2, 0, 1)
                for item in state.species
            ],
            axis=0,
        )
        dist[0, :, :, :, :, :] = stacked


def _write_genex_em_fields(path: Path, state: SimulationState, context: StaticContext) -> None:
    n_mesh = int(np.asarray(state.fields.phi).shape[-1])
    n_phi = int(context.run.mesh.n_points_phi)
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as dataset:
        dataset.createDimension("dim_time", 1)
        dataset.createDimension("dim_RZ", n_mesh)
        dataset.createDimension("dim_phi", n_phi)
        dataset.createVariable("time", "f8", ("dim_time",))[:] = np.asarray([state.time], dtype=np.float64)
        dataset.createVariable("es_pot", "f8", ("dim_time", "dim_phi", "dim_RZ"))[0, :, :] = np.asarray(
            state.fields.phi,
            dtype=np.float64,
        )
        dataset.createVariable("A_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))[0, :, :] = np.asarray(
            state.fields.apar,
            dtype=np.float64,
        )
        if bool(context.run.gyrokinetic_system.with_bpar):
            dataset.createVariable("B_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))[0, :, :] = np.asarray(
                state.fields.bpar,
                dtype=np.float64,
            )


def _solve_initial_fields_scipy_direct(
    state: SimulationState,
    context: StaticContext,
) -> tuple[SimulationState, list[dict[str, Any]]]:
    context.metadata.setdefault("_runtime_field_solver_cache", {})
    n_phi = int(context.run.mesh.n_points_phi)
    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    phi = np.zeros((n_phi, n_mesh), dtype=np.float64)
    apar = np.zeros((n_phi, n_mesh), dtype=np.float64)
    bpar = np.zeros((n_phi, n_mesh), dtype=np.float64)
    field_reports = []
    for phi_index in range(n_phi):
        plane_context = slice_context_phi(context, phi_index)
        plane_state = slice_state_phi(state, phi_index)
        field_inputs = compute_field_equation_inputs(plane_state, plane_context)
        solved, report = solve_fields_direct(plane_state, plane_context, field_inputs)
        phi[phi_index] = solved.phi
        apar[phi_index] = solved.apar
        bpar[phi_index] = solved.bpar
        field_reports.append(report)
    return replace(state, fields=FieldState(phi=phi, apar=apar, bpar=bpar)), field_reports


def _solve_initial_fields_jax(
    state: SimulationState,
    context: StaticContext,
    *,
    field_solver: str,
    n_levels: int | None,
    iterative_tol: float,
    iterative_atol: float,
    iterative_maxiter: int,
) -> tuple[SimulationState, dict[str, Any]]:
    import jax

    from genejax.jax.integrator import _solve_fields, make_solver_state, replace_jax_fields
    from genejax.jax.operators import field_inputs
    from genejax.jax.runtime_adapter import build_jax_static_context, from_jax_state, to_jax_state

    solve_context = _with_n_levels(context, n_levels)
    static = build_jax_static_context(solve_context, n_phi=int(solve_context.run.mesh.n_points_phi))
    jax_state = to_jax_state(state, solve_context)
    solver_state = make_solver_state(
        field_solver=field_solver,
        ohms_law_backend=field_solver,
        iterative_tol=iterative_tol,
        iterative_atol=iterative_atol,
        iterative_maxiter=iterative_maxiter,
    )
    inputs = field_inputs(jax_state.f, static)
    phi, apar, bpar, diagnostics = _solve_fields(jax_state, static, inputs, solver_state)
    jax_state = replace_jax_fields(jax_state, phi=phi, apar=apar, bpar=bpar)
    jax.block_until_ready((jax_state.phi, jax_state.apar, jax_state.bpar))
    solved = from_jax_state(jax_state, solve_context)
    field_report = {
        "schema": "genejax.workflows.initial_state.jax_field_solve.v1",
        "field_solver": field_solver,
        "effective_field_solver": _effective_jax_field_solver(field_solver, static),
        "n_levels": int(static.field_solver_arrays.get("gmg_n_levels", 1)),
        "hierarchy_points": [
            int(level["n_points"]) for level in static.field_solver_arrays.get("gmg_hierarchy", ())
        ],
        "iterative_tol": float(iterative_tol),
        "iterative_atol": float(iterative_atol),
        "iterative_maxiter": int(iterative_maxiter),
        "max_residual_norm": float(np.asarray(diagnostics.max_residual_norm)),
        "max_relative_residual": float(np.asarray(diagnostics.max_relative_residual)),
    }
    return solved, field_report


def _with_n_levels(context: StaticContext, n_levels: int | None) -> StaticContext:
    if n_levels is None:
        return context
    if int(n_levels) < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    return replace(
        context,
        run=replace(context.run, mesh=replace(context.run.mesh, n_levels=int(n_levels))),
    )


def _effective_jax_field_solver(field_solver: str, static) -> str:
    if (
        field_solver in {"jax_gmg", "jax_gmg_structured"}
        and int(static.field_solver_arrays.get("gmg_n_levels", 1)) <= 1
    ):
        return "jax_direct_coarsest"
    return field_solver


def _memory_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "rss_mib": _current_rss_mib(),
        "maxrss_mib": _maxrss_mib(),
    }
    cupy_memory = _cupy_memory_snapshot()
    if cupy_memory is not None:
        snapshot["cupy"] = cupy_memory
    return snapshot


def _current_rss_mib() -> float | None:
    try:
        with open("/proc/self/statm", encoding="utf-8") as file:
            fields = file.read().split()
    except OSError:
        return None
    if len(fields) < 2:
        return None
    try:
        resident_pages = int(fields[1])
    except ValueError:
        return None
    return resident_pages * float(os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)


def _maxrss_mib() -> float | None:
    maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if maxrss <= 0:
        return None
    if sys.platform == "darwin":
        return float(maxrss) / (1024.0 * 1024.0)
    return float(maxrss) / 1024.0


def _cupy_memory_snapshot() -> dict[str, float] | None:
    try:
        import cupy as cp
    except Exception:
        return None
    try:
        pool = cp.get_default_memory_pool()
        pinned = cp.get_default_pinned_memory_pool()
        return {
            "pool_used_mib": float(pool.used_bytes()) / (1024.0 * 1024.0),
            "pool_total_mib": float(pool.total_bytes()) / (1024.0 * 1024.0),
            "pinned_free_blocks": float(pinned.n_free_blocks()),
        }
    except Exception:
        return None
