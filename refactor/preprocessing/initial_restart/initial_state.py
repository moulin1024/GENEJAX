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

from refactor.runtime.audit.fields.inputs import compute_field_equation_inputs
from refactor.runtime.audit.fields.solve import solve_fields_direct
from refactor.runtime.grids.toroidal import slice_context_phi, slice_state_phi
from refactor.runtime.restart import write_restart_h5
from refactor.runtime.state.distribution import build_initial_distribution
from refactor.runtime.types import FieldState, SimulationState, SpeciesState, StaticContext


def build_initial_state_host(
    context: StaticContext,
    *,
    solve_initial_fields: bool = True,
    distribution_backend: str = "numpy",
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
            "schema": "genejax.refactor.runtime.simulation_state.v1",
            "state_kind": "preprocessed_initial",
            "distribution_schema": "genejax.refactor.runtime.distribution.v1",
            "use_canonical_maxw": bool(context.run.initial_condition.use_canonical_maxw),
            "quasineutrality_correction": "electron_rescale",
            "distribution_backend": str(distribution_backend),
        },
    )
    if not solve_initial_fields:
        return state, {
            "schema": "genejax.refactor.preprocessing.initial_state.v1",
            "initial_fields": "zero",
            "distribution_backend": str(distribution_backend),
            "timings": {"distribution_s": distribution_elapsed, "field_solve_s": 0.0},
            "memory": {
                "after_distribution": distribution_memory,
                "after_field_solve": _memory_snapshot(),
            },
        }

    field_t0 = time.perf_counter()
    context.metadata.setdefault("_runtime_field_solver_cache", {})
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
    field_elapsed = time.perf_counter() - field_t0
    field_memory = _memory_snapshot()

    state = replace(
        state,
        fields=FieldState(phi=phi, apar=apar, bpar=bpar),
        metadata={**state.metadata, "initial_fields": "scipy_direct"},
    )
    return state, {
        "schema": "genejax.refactor.preprocessing.initial_state.v1",
        "initial_fields": "scipy_direct",
        "distribution_backend": str(distribution_backend),
        "field_solve": field_reports,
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
    solve_initial_fields: bool = True,
    distribution_backend: str = "numpy",
) -> tuple[Path, dict[str, Any]]:
    """Generate and write an initial runtime restart file."""

    t0 = time.perf_counter()
    state, report = build_initial_state_host(
        context,
        solve_initial_fields=solve_initial_fields,
        distribution_backend=distribution_backend,
    )
    build_elapsed = time.perf_counter() - t0
    write_t0 = time.perf_counter()
    output = write_restart_h5(output_path, state, context, metadata=report)
    write_elapsed = time.perf_counter() - write_t0
    write_memory = _memory_snapshot()
    report = {
        **report,
        "timings": {
            **dict(report.get("timings", {})),
            "build_state_s": build_elapsed,
            "write_restart_s": write_elapsed,
            "total_s": build_elapsed + write_elapsed,
        },
        "memory": {
            **dict(report.get("memory", {})),
            "after_write": write_memory,
        },
    }
    return output, report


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
