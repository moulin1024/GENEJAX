from __future__ import annotations

import sys
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from netCDF4 import Dataset

ROOT = Path(__file__).resolve().parents[1]
for import_root in (ROOT, ROOT / "legacy"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from refactor.geometry.audit import parallax_mesh_audit
from refactor.runtime.audit.fields.solve import solve_fields_direct
from refactor.runtime.context import build_static_context_from_ref
from refactor.runtime.grids.toroidal import (
    load_genex_checkpoint_distribution_toroidal,
    slice_context_phi,
    slice_state_phi,
    stack_plane_states,
)
from refactor.runtime.integrators.pipeline import rk4_step
from refactor.runtime.types import FieldState, SimulationState, SpeciesState


DEFAULT_REF = ROOT / "refactor/audit_ref/default"
CI_AUDIT_OUTPUT = ROOT / "audit/output/genex-public-audit-config"
EXTERNAL_AUDIT_OUTPUT = Path(os.environ["GENEJAX_AUDIT_OUTPUT_DIR"]) if "GENEJAX_AUDIT_OUTPUT_DIR" in os.environ else None


def test_mesh_audit(request: pytest.FixtureRequest) -> None:
    ref = _first_complete_ref(
        *([EXTERNAL_AUDIT_OUTPUT] if EXTERNAL_AUDIT_OUTPUT is not None else []),
        CI_AUDIT_OUTPUT,
        DEFAULT_REF,
        required=("mesh.nc", "TCV-X21.nc", "params_in.txt"),
    )
    _require_files(
        ref / "mesh.nc",
        ref / "TCV-X21.nc",
        ref / "params_in.txt",
    )

    report = parallax_mesh_audit(
        mesh_path=ref / "mesh.nc",
        equilibrium_path=ref / "TCV-X21.nc",
        params_path=ref / "params_in.txt",
        spline_backend="parallax-numpy",
        rk4_substeps=1,
        atol=1.0e-9,
        trace_atol=1.0e-9,
        derived_atol=1.0e-9,
        map_atol=1.0e-9,
    )
    _emit_audit_summary(request, "mesh audit", _mesh_audit_summary(report, ref))

    assert report["passed"], _mesh_failure_summary(report)


def test_initial_checkpoint_audit(request: pytest.FixtureRequest) -> None:
    ref = _first_complete_ref(
        *([EXTERNAL_AUDIT_OUTPUT] if EXTERNAL_AUDIT_OUTPUT is not None else []),
        CI_AUDIT_OUTPUT,
        required=("mesh.nc", "TCV-X21.nc", "params_in.txt", "part_1/checkpoint_1.nc"),
    )
    context, state = _load_genex_checkpoint_state(
        params_path=ref / "params_in.txt",
        mesh_path=ref / "mesh.nc",
        equilibrium_path=ref / "TCV-X21.nc",
        checkpoint_path=ref / "part_1/checkpoint_1.nc",
        spline_backend="parallax-numpy",
        rk4_substeps=1,
    )
    solved_state, field_report = _solve_toroidal_fields_with_diagnostics(state, context)
    _emit_audit_summary(
        request,
        "initial checkpoint audit",
        _initial_checkpoint_summary(ref, context, solved_state, field_report),
    )

    n_phi = int(context.run.mesh.n_points_phi)
    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    n_vp = int(context.run.mesh.n_points_vp)
    n_mu = int(context.run.mesh.n_points_mu)
    assert np.asarray(solved_state.fields.phi).shape == (n_phi, n_mesh)
    assert np.asarray(solved_state.fields.apar).shape == (n_phi, n_mesh)
    assert np.all(np.isfinite(solved_state.fields.phi))
    assert np.all(np.isfinite(solved_state.fields.apar))
    assert field_report["max_relative_residual"] < 1.0e-9, _initial_failure_summary(field_report)
    for item in solved_state.species:
        values = np.asarray(item.distribution)
        assert values.shape == (n_phi, n_mesh, n_vp, n_mu), item.name
        assert np.all(np.isfinite(values)), item.name
        assert np.count_nonzero(values) > 0, item.name


def test_rk4_checkpoint_audit(request: pytest.FixtureRequest) -> None:
    ref = _first_complete_ref(
        *([EXTERNAL_AUDIT_OUTPUT] if EXTERNAL_AUDIT_OUTPUT is not None else []),
        CI_AUDIT_OUTPUT,
        DEFAULT_REF,
        required=(
            "mesh.nc",
            "TCV-X21.nc",
            "params_in.txt",
            "part_1/checkpoint_1.nc",
            "part_2/checkpoint_1.nc",
        ),
    )

    report = _checkpoint_native_rk4_audit(
        params_path=ref / "params_in.txt",
        mesh_path=ref / "mesh.nc",
        equilibrium_path=ref / "TCV-X21.nc",
        checkpoint_path=ref / "part_1/checkpoint_1.nc",
        next_checkpoint_path=ref / "part_2/checkpoint_1.nc",
        spline_backend="parallax-numpy",
        rk4_substeps=1,
        atol=1.0e-9,
    )
    _emit_audit_summary(request, "RK4 checkpoint audit", _checkpoint_audit_summary(report))

    assert report["passed"], _checkpoint_failure_summary(report)


def _emit_audit_summary(request: pytest.FixtureRequest, title: str, lines: list[str]) -> None:
    request.config._genejax_audit_summaries.append((title, lines))


def _mesh_audit_summary(report: dict[str, Any], ref: Path) -> list[str]:
    lines = [
        f"reference={ref}",
        f"passed={report['passed']}",
    ]
    for section in (
        "field_comparisons",
        "derived_comparisons",
        "trace_comparisons",
        "map_comparisons",
        "parcon_comparisons",
    ):
        rows = _flatten_comparison_section(report.get(section, {}))
        if not rows:
            continue
        failed = [name for name, stats in rows if not bool(stats.get("allclose", False))]
        worst_name, worst_stats = max(rows, key=lambda item: float(item[1].get("max_abs", 0.0)))
        lines.append(
            f"{section}: {len(rows)} comparisons, failed={len(failed)}, "
            f"worst={worst_name} max_abs={_fmt(worst_stats.get('max_abs'))} "
            f"max_rel={_fmt(worst_stats.get('max_rel'))} "
            f"mismatch_count={worst_stats.get('mismatch_count', 0)}"
        )
    return lines


def _flatten_comparison_section(section: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    for name, stats in section.items():
        if "all_points" in stats:
            rows.append((f"{name}/all_points", stats["all_points"]))
            rows.append((f"{name}/fortran_nonzero", stats["fortran_nonzero"]))
            if "maps_on_mesh" in stats:
                rows.append((f"{name}/maps_on_mesh", stats["maps_on_mesh"]))
        elif "val" in stats:
            val_stats = dict(stats["val"])
            val_stats["allclose"] = stats.get("allclose", False)
            rows.append((f"{name}/val", val_stats))
        else:
            rows.append((name, stats))
    return rows


def _initial_checkpoint_summary(
    ref: Path,
    context: Any,
    state: SimulationState,
    field_report: dict[str, Any],
) -> list[str]:
    n_phi = int(context.run.mesh.n_points_phi)
    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    n_vp = int(context.run.mesh.n_points_vp)
    n_mu = int(context.run.mesh.n_points_mu)
    lines = [
        f"reference={ref}",
        f"loaded checkpoint and solved fields for shape=(phi={n_phi}, mesh={n_mesh}, vp={n_vp}, mu={n_mu})",
        f"field_solve_planes={field_report['planes']} max_relative_residual={_fmt(field_report['max_relative_residual'])}",
        f"phi magnitude max_abs={_fmt(np.max(np.abs(state.fields.phi)))}",
        f"apar magnitude max_abs={_fmt(np.max(np.abs(state.fields.apar)))}",
        f"bpar magnitude max_abs={_fmt(np.max(np.abs(state.fields.bpar)))}",
    ]
    for item in state.species:
        values = np.asarray(item.distribution)
        lines.append(
            f"{item.name}: shape={values.shape}, max_abs={_fmt(np.max(np.abs(values)))}, "
            f"nonzero={np.count_nonzero(values)}"
        )
    return lines


def _checkpoint_audit_summary(report: dict[str, Any]) -> list[str]:
    lines = [
        f"checkpoint={report['checkpoint_path']}",
        f"next_checkpoint={report['next_checkpoint_path']}",
        f"passed={report['passed']}",
        f"diagnostics={', '.join(report['diagnostics_keys'])}",
    ]
    for name, stats in sorted(report["comparisons"].items()):
        lines.append(
            f"{name}: shape={tuple(stats.get('shape', ()))}, "
            f"allclose={stats.get('allclose')}, max_abs={_fmt(stats.get('max_abs'))}, "
            f"max_rel={_fmt(stats.get('max_rel'))}, atol={_fmt(stats.get('atol'))}"
        )
    return lines


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3e}"


def _require_files(*paths: Path) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        pytest.skip("missing audit fixture(s): " + ", ".join(str(path) for path in missing))


def _first_complete_ref(*roots: Path, required: tuple[str, ...]) -> Path:
    for root in roots:
        if all((root / name).exists() for name in required):
            return root
    pytest.skip(
        "missing complete audit reference; tried: "
        + ", ".join(str(root) for root in roots)
    )


def _mesh_failure_summary(report: dict) -> str:
    sections = (
        "field_comparisons",
        "trace_comparisons",
        "derived_comparisons",
        "map_comparisons",
        "parcon_comparisons",
    )
    failed: list[str] = []
    for section in sections:
        for name, stats in report.get(section, {}).items():
            if section == "trace_comparisons":
                if not stats["all_points"]["allclose"] or not stats["fortran_nonzero"]["allclose"]:
                    failed.append(f"{section}/{name}")
            elif not stats.get("allclose", False):
                failed.append(f"{section}/{name}")
    return "mesh audit failed: " + ", ".join(failed[:20])


def _initial_failure_summary(field_report: dict[str, Any]) -> str:
    return (
        "initial field solve residual too large: "
        f"max_relative_residual={field_report['max_relative_residual']:.3e}, "
        f"worst={field_report['worst_equation']}@phi={field_report['worst_phi_index']}"
    )


def _checkpoint_native_rk4_audit(
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    checkpoint_path: Path,
    next_checkpoint_path: Path,
    spline_backend: str,
    rk4_substeps: int,
    atol: float,
) -> dict:
    context = build_static_context_from_ref(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        spline_backend=spline_backend,
        rk4_substeps=rk4_substeps,
    )
    species_names = tuple(species.name for species in context.run.species)
    context, state = _load_genex_checkpoint_state(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        checkpoint_path=checkpoint_path,
        spline_backend=spline_backend,
        rk4_substeps=rk4_substeps,
    )
    state = _solve_toroidal_fields(state, context)
    next_state, diagnostics = rk4_step(state, context)
    reference = load_genex_checkpoint_distribution_toroidal(
        next_checkpoint_path,
        species_names=species_names,
    )
    comparisons = {
        item.name: _array_comparison(
            np.asarray(item.distribution, dtype=np.float64),
            reference[item.name],
            atol=atol,
        )
        for item in next_state.species
    }
    return {
        "schema": "genejax.tests.checkpoint_native_rk4_audit.v1",
        "passed": all(stats["allclose"] for stats in comparisons.values()),
        "checkpoint_path": str(checkpoint_path),
        "next_checkpoint_path": str(next_checkpoint_path),
        "comparisons": comparisons,
        "diagnostics_keys": sorted(diagnostics.keys()),
    }


def _load_genex_checkpoint_state(
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    checkpoint_path: Path,
    spline_backend: str,
    rk4_substeps: int,
) -> tuple:
    context = build_static_context_from_ref(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        spline_backend=spline_backend,
        rk4_substeps=rk4_substeps,
    )
    species_names = tuple(species.name for species in context.run.species)
    checkpoint_distributions = load_genex_checkpoint_distribution_toroidal(
        checkpoint_path,
        species_names=species_names,
    )
    with Dataset(checkpoint_path) as checkpoint:
        time = float(np.asarray(checkpoint["time"][:], dtype=np.float64)[0])

    n_phi = int(context.run.mesh.n_points_phi)
    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    state = SimulationState(
        time=time,
        step_index=0,
        fields=FieldState(
            phi=np.zeros((n_phi, n_mesh), dtype=np.float64),
            apar=np.zeros((n_phi, n_mesh), dtype=np.float64),
            bpar=np.zeros((n_phi, n_mesh), dtype=np.float64),
        ),
        species=tuple(
            SpeciesState(name=name, distribution=checkpoint_distributions[name])
            for name in species_names
        ),
        metadata={
            "source": "genex_checkpoint",
            "checkpoint_path": str(checkpoint_path),
        },
    )
    return context, state


def _solve_toroidal_fields(state: SimulationState, context) -> SimulationState:
    solved, _ = _solve_toroidal_fields_with_diagnostics(state, context)
    return solved


def _solve_toroidal_fields_with_diagnostics(
    state: SimulationState,
    context,
) -> tuple[SimulationState, dict[str, Any]]:
    planes = []
    residuals: list[tuple[float, int, str]] = []
    for phi_index in range(int(context.run.mesh.n_points_phi)):
        plane_context = slice_context_phi(context, phi_index)
        plane_state = slice_state_phi(state, phi_index)
        fields, diagnostics = solve_fields_direct(plane_state, plane_context)
        planes.append(replace(plane_state, fields=fields))
        for equation in ("quasineutrality", "ampere"):
            residuals.append(
                (
                    float(diagnostics[equation]["relative_residual"]),
                    phi_index,
                    equation,
                )
            )
    worst_residual, worst_phi_index, worst_equation = max(residuals)
    return stack_plane_states(planes, context), {
        "planes": int(context.run.mesh.n_points_phi),
        "max_relative_residual": worst_residual,
        "worst_phi_index": worst_phi_index,
        "worst_equation": worst_equation,
    }


def _array_comparison(actual: np.ndarray, expected: np.ndarray, *, atol: float) -> dict:
    if actual.shape != expected.shape:
        return {
            "shape_match": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "allclose": False,
        }
    diff = np.abs(actual - expected)
    denom = np.maximum(np.abs(expected), 1.0e-300)
    return {
        "shape_match": True,
        "shape": list(actual.shape),
        "allclose": bool(np.allclose(actual, expected, atol=atol, rtol=0.0)),
        "atol": float(atol),
        "rtol": 0.0,
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "max_rel": float(np.max(diff / denom)) if diff.size else 0.0,
    }


def _checkpoint_failure_summary(report: dict) -> str:
    failed = []
    for name, stats in report["comparisons"].items():
        if not stats["allclose"]:
            failed.append(
                f"{name}: max_abs={stats.get('max_abs'):.3e}, "
                f"max_rel={stats.get('max_rel'):.3e}, shape={stats.get('shape')}"
            )
    return "checkpoint-native RK4 audit failed:\n" + "\n".join(failed)
