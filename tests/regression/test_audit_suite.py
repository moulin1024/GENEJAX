from __future__ import annotations

import sys
import os
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from netCDF4 import Dataset

ROOT = Path(__file__).resolve().parents[2]
for import_root in (ROOT, ROOT / "legacy"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from genejax.genex.audit import (
    load_genex_checkpoint_distribution_toroidal,
    parallax_mesh_audit,
    solve_fields_direct,
)
from genejax.workflows.context import build_static_context_from_ref
from genejax.io.layout import (
    slice_context_phi,
    slice_state_phi,
    stack_plane_states,
)
from genejax.workflows.runtime_pipeline import rk4_step
from genejax.io.state import FieldState, SimulationState, SpeciesState


DEFAULT_REF = ROOT / "data/audit_ref/default"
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


def test_initial_checkpoint_audit(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    ref = _first_complete_ref(
        *([EXTERNAL_AUDIT_OUTPUT] if EXTERNAL_AUDIT_OUTPUT is not None else []),
        CI_AUDIT_OUTPUT,
        DEFAULT_REF,
        required=("mesh.nc", "TCV-X21.nc", "params_in.txt"),
    )
    checkpoint_path = _checkpoint_file(ref, 1)
    _require_files(checkpoint_path)
    report = _genejax_initial_checkpoint_audit(
        params_path=ref / "params_in.txt",
        mesh_path=ref / "mesh.nc",
        equilibrium_path=ref / "TCV-X21.nc",
        reference_checkpoint_path=checkpoint_path,
        output_dir=tmp_path / "genejax_initial_products",
        atol=1.0e-10,
    )
    _emit_audit_summary(
        request,
        "initial checkpoint audit",
        _initial_checkpoint_summary(report),
    )
    _write_optional_audit_report("initial_checkpoint_audit.json", report)

    assert report["passed"], _initial_failure_summary(report)


def test_direct_ten_step_genex_genejax_checkpoint_audit(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    ref = _first_complete_ref(
        *([EXTERNAL_AUDIT_OUTPUT] if EXTERNAL_AUDIT_OUTPUT is not None else []),
        CI_AUDIT_OUTPUT,
        DEFAULT_REF,
        required=("mesh.nc", "TCV-X21.nc", "params_in.txt"),
    )
    checkpoint_path = _checkpoint_file(ref, 1)
    final_checkpoint_path = _checkpoint_file(ref, 2)
    _require_files(checkpoint_path, final_checkpoint_path)

    field_solver = _audit_solver_from_env("GENEJAX_AUDIT_FIELD_SOLVER", "jax_direct")
    ohms_law_backend = _audit_solver_from_env("GENEJAX_AUDIT_OHMS_LAW_BACKEND", field_solver)
    initial_field_solver = _audit_solver_from_env("GENEJAX_AUDIT_INITIAL_FIELD_SOLVER", field_solver)
    report = _direct_ten_step_genex_genejax_checkpoint_audit(
        params_path=ref / "params_in.txt",
        mesh_path=ref / "mesh.nc",
        equilibrium_path=ref / "TCV-X21.nc",
        checkpoint_path=checkpoint_path,
        final_checkpoint_path=final_checkpoint_path,
        genejax_output_dir=tmp_path / f"genejax_{field_solver}_10step",
        spline_backend="parallax-numpy",
        rk4_substeps=1,
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
        initial_field_solver=initial_field_solver,
        atol=1.0e-10,
    )
    _emit_audit_summary(
        request,
        "direct 10-step GenEx/GeneJAX checkpoint audit",
        _checkpoint_only_audit_summary(report),
    )
    report_name = (
        "direct_ten_step_genex_genejax_checkpoint_audit.json"
        if report.get("solver") == "jax_direct"
        else f"{report.get('solver')}_ten_step_genex_genejax_checkpoint_audit.json"
    )
    _write_optional_audit_report(report_name, report)

    assert report["passed"], _checkpoint_only_failure_summary(report)


def _emit_audit_summary(request: pytest.FixtureRequest, title: str, lines: list[str]) -> None:
    request.config._genejax_audit_summaries.append((title, lines))


def _write_optional_audit_report(name: str, report: dict[str, Any]) -> None:
    output_dir = os.environ.get("GENEJAX_WORKFLOW_REPORT_DIR")
    if not output_dir:
        return
    path = Path(output_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _audit_solver_from_env(name: str, default: str) -> str:
    value = os.environ.get(name, default)
    if value not in {"jax_direct", "jax_gmg"}:
        raise ValueError(f"{name}={value!r} is not supported; use 'jax_direct' or 'jax_gmg'.")
    return value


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


def _initial_checkpoint_summary(report: dict[str, Any]) -> list[str]:
    initial_condition = report.get("initial_condition", {})
    lines = [
        f"reference_checkpoint={report['reference_checkpoint_path']}",
        f"genejax_checkpoint={report['genejax_checkpoint_path']}",
        f"genejax_restart={report['genejax_restart_path']}",
        f"passed={report['passed']}",
        f"solver={report.get('solver', 'n/a')}",
        "initial_condition="
        f"{initial_condition.get('initial_perturbation', 'n/a')} "
        f"noise_level={_fmt(initial_condition.get('noise_level'))} "
        f"noise_seed={initial_condition.get('noise_seed', 'n/a')}",
        f"tol={_fmt(report.get('tolerance', {}).get('atol'))}",
        f"times reference={_fmt(report.get('reference_time'))} genejax={_fmt(report.get('genejax_time'))}",
    ]
    for name, stats in sorted(report["comparisons"].items()):
        lines.append(
            f"{name}: shape={tuple(stats.get('shape', ()))}, "
            f"allclose={stats.get('allclose')}, max_abs={_fmt(stats.get('max_abs'))}, "
            f"atol={_fmt(stats.get('atol'))}"
        )
    for name, stats in sorted(report.get("noise_diagnostics", {}).items()):
        lines.append(
            f"noise/{name}: ref_vs_base={_fmt(stats.get('reference_vs_base_max_abs'))}, "
            f"genejax_vs_base={_fmt(stats.get('genejax_vs_base_max_abs'))}, "
            f"delta_corr={_fmt(stats.get('delta_corr'))}, "
            f"delta_diff_max={_fmt(stats.get('delta_diff_max_abs'))}, "
            f"ref_delta=[{_fmt(stats.get('reference_delta_min'))}, {_fmt(stats.get('reference_delta_max'))}], "
            f"genejax_delta=[{_fmt(stats.get('genejax_delta_min'))}, {_fmt(stats.get('genejax_delta_max'))}]"
        )
    return lines


def _checkpoint_audit_summary(report: dict[str, Any]) -> list[str]:
    lines = [
        f"checkpoint={report['checkpoint_path']}",
        f"next_checkpoint={report['next_checkpoint_path']}",
        f"passed={report['passed']}",
        f"solver={report.get('solver', 'n/a')}",
        f"tol={_fmt(report.get('tolerance', {}).get('atol'))}",
        f"times initial={_fmt(report.get('initial_time'))} expected_next={_fmt(report.get('expected_next_time'))} "
        f"reference_next={_fmt(report.get('next_reference_time'))} genejax_next={_fmt(report.get('genejax_next_time'))}",
        f"diagnostics={', '.join(report['diagnostics_keys'])}",
    ]
    for name, stats in sorted(report["comparisons"].items()):
        lines.append(
            f"{name}: shape={tuple(stats.get('shape', ()))}, "
            f"allclose={stats.get('allclose')}, max_abs={_fmt(stats.get('max_abs'))}, "
            f"atol={_fmt(stats.get('atol'))}"
        )
    return lines


def _checkpoint_only_audit_summary(report: dict[str, Any]) -> list[str]:
    initial_condition = report.get("initial_condition", {})
    lines = [
        f"checkpoint={report['checkpoint_path']}",
        f"final_checkpoint={report['final_checkpoint_path']}",
        f"passed={report['passed']}",
        f"solver={report.get('solver', 'n/a')}",
        f"n_steps={report.get('n_steps')}",
        "initial_condition="
        f"{initial_condition.get('initial_perturbation', 'n/a')} "
        f"noise_level={_fmt(initial_condition.get('noise_level'))} "
        f"noise_seed={initial_condition.get('noise_seed', 'n/a')}",
        f"tol={_fmt(report.get('tolerance', {}).get('atol'))}",
        f"times initial={_fmt(report.get('initial_time'))} expected_final={_fmt(report.get('expected_final_time'))} "
        f"reference_final={_fmt(report.get('reference_final_time'))} genejax_final={_fmt(report.get('genejax_final_time'))}",
    ]
    for name, stats in sorted(report["comparisons"].items()):
        lines.append(
            f"{name}: shape={tuple(stats.get('shape', ()))}, "
            f"allclose={stats.get('allclose')}, max_abs={_fmt(stats.get('max_abs'))}, "
            f"atol={_fmt(stats.get('atol'))}"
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


def _checkpoint_file(ref: Path, part: int) -> Path:
    candidates = (
        ref / f"part_{part}" / "checkpoint_1.nc",
        ref / "checkpoints" / f"part_{part}" / "checkpoint_1.nc",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _fields_file(ref: Path, part: int) -> Path:
    candidates = (
        ref / f"part_{part}" / "em_fields.nc",
        ref / "checkpoints" / f"part_{part}" / "em_fields.nc",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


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


def _initial_failure_summary(report: dict[str, Any]) -> str:
    failed = []
    if abs(float(report.get("reference_time", 0.0)) - float(report.get("genejax_time", 0.0))) > 1.0e-12:
        failed.append(
            "GeneJAX initial checkpoint time does not match GENEX: "
            f"reference_time={report.get('reference_time')}, genejax_time={report.get('genejax_time')}"
        )
    for name, stats in report["comparisons"].items():
        if not stats["allclose"]:
            failed.append(
                f"{name}: max_abs={stats.get('max_abs'):.3e}, "
                f"shape={stats.get('shape')}"
            )
    return "initial GeneJAX checkpoint audit failed:\n" + "\n".join(failed)


def _direct_one_step_genex_genejax_audit(
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    checkpoint_path: Path,
    next_checkpoint_path: Path,
    next_fields_path: Path,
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
    initial_time = _checkpoint_time(checkpoint_path)
    next_reference_time = _checkpoint_time(next_checkpoint_path)
    expected_next_time = float(initial_time + context.run.time_loop.dt)
    next_state, diagnostics = rk4_step(state, context)
    reference = load_genex_checkpoint_distribution_toroidal(
        next_checkpoint_path,
        species_names=species_names,
    )
    comparisons = {
        f"distribution/{item.name}": _array_comparison(
            np.asarray(item.distribution, dtype=np.float64),
            reference[item.name],
            atol=atol,
        )
        for item in next_state.species
    }
    field_reference = _load_genex_fields_toroidal(next_fields_path)
    comparisons.update(
        {
            "field/phi": _array_comparison(
                np.asarray(next_state.fields.phi, dtype=np.float64),
                field_reference["phi"],
                atol=atol,
            ),
            "field/apar": _array_comparison(
                np.asarray(next_state.fields.apar, dtype=np.float64),
                field_reference["apar"],
                atol=atol,
            ),
        }
    )
    return {
        "schema": "genejax.tests.direct_one_step_genex_genejax_audit.v1",
        "passed": (
            abs(float(next_reference_time) - expected_next_time) <= 1.0e-12
            and all(stats["allclose"] for stats in comparisons.values())
        ),
        "solver": "jax_direct",
        "tolerance": {"atol": float(atol), "rtol": 0.0},
        "checkpoint_path": str(checkpoint_path),
        "next_checkpoint_path": str(next_checkpoint_path),
        "next_fields_path": str(next_fields_path),
        "initial_time": float(initial_time),
        "expected_next_time": float(expected_next_time),
        "next_reference_time": float(next_reference_time),
        "genejax_next_time": float(next_state.time),
        "comparisons": comparisons,
        "diagnostics_keys": sorted(diagnostics.keys()),
    }


def _direct_ten_step_genex_genejax_checkpoint_audit(
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    checkpoint_path: Path,
    final_checkpoint_path: Path,
    genejax_output_dir: Path,
    spline_backend: str,
    rk4_substeps: int,
    field_solver: str,
    ohms_law_backend: str,
    initial_field_solver: str,
    atol: float,
) -> dict:
    context = build_static_context_from_ref(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        spline_backend=spline_backend,
        rk4_substeps=rk4_substeps,
    )
    n_steps = int(context.run.time_loop.n_timesteps)
    if n_steps != 10:
        raise AssertionError(f"direct checkpoint audit requires n_timesteps=10, got {n_steps}")
    species_names = tuple(species.name for species in context.run.species)
    initial_time = _checkpoint_time(checkpoint_path)
    reference_final_time = _checkpoint_time(final_checkpoint_path)
    expected_final_time = float(initial_time + n_steps * context.run.time_loop.dt)
    initial_products = _run_genejax_initial_products(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        output_dir=genejax_output_dir.parent / "genejax_initial_products",
        initial_field_solver=initial_field_solver,
    )
    genejax_checkpoint_path = _run_genejax_checkpoint_audit(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        input_restart_path=initial_products["restart_path"],
        output_dir=genejax_output_dir,
        n_steps=n_steps,
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
    )
    reference = _load_checkpoint_dist_func(final_checkpoint_path)
    genejax = _load_checkpoint_dist_func(genejax_checkpoint_path)
    comparisons = {
        f"distribution/{name}": _array_comparison(
            genejax["dist_func"][index],
            reference["dist_func"][index],
            atol=atol,
        )
        for index, name in enumerate(species_names)
    }
    return {
        "schema": "genejax.tests.direct_ten_step_genex_genejax_checkpoint_audit.v1",
        "passed": (
            abs(float(reference_final_time) - expected_final_time) <= 1.0e-12
            and abs(float(genejax["time"]) - expected_final_time) <= 1.0e-12
            and all(stats["allclose"] for stats in comparisons.values())
        ),
        "solver": field_solver,
        "ohms_law_backend": ohms_law_backend,
        "initial_field_solver": initial_field_solver,
        "n_steps": int(n_steps),
        "initial_condition": _initial_condition_report(context),
        "tolerance": {"atol": float(atol), "rtol": 0.0},
        "checkpoint_path": str(checkpoint_path),
        "final_checkpoint_path": str(final_checkpoint_path),
        "genejax_checkpoint_path": str(genejax_checkpoint_path),
        "genejax_output_dir": str(genejax_output_dir),
        "genejax_input_restart_path": str(initial_products["restart_path"]),
        "genejax_initial_checkpoint_path": str(initial_products["checkpoint_path"]),
        "initial_time": float(initial_time),
        "expected_final_time": float(expected_final_time),
        "reference_final_time": float(reference_final_time),
        "genejax_final_time": float(genejax["time"]),
        "comparisons": comparisons,
    }


def _genejax_initial_checkpoint_audit(
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    reference_checkpoint_path: Path,
    output_dir: Path,
    atol: float,
) -> dict[str, Any]:
    context = build_static_context_from_ref(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        spline_backend="parallax-numpy",
        rk4_substeps=1,
    )
    species_names = tuple(species.name for species in context.run.species)
    initial_products = _run_genejax_initial_products(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        output_dir=output_dir,
    )
    reference = _load_checkpoint_dist_func(reference_checkpoint_path)
    genejax = _load_checkpoint_dist_func(initial_products["checkpoint_path"])
    comparisons = {
        f"distribution/{name}": _array_comparison(
            genejax["dist_func"][index],
            reference["dist_func"][index],
            atol=atol,
        )
        for index, name in enumerate(species_names)
    }
    time_difference = abs(float(reference["time"]) - float(genejax["time"]))
    comparisons_pass = all(stats["allclose"] for stats in comparisons.values())
    noise_diagnostics = {}
    if not comparisons_pass and str(context.run.initial_condition.initial_perturbation).strip() == "deterministic_noise":
        noise_diagnostics = _initial_noise_diagnostics(
            context,
            np.asarray(reference["dist_func"], dtype=np.float64),
            np.asarray(genejax["dist_func"], dtype=np.float64),
            species_names,
        )
    return {
        "schema": "genejax.tests.initial_checkpoint_audit.v1",
        "passed": bool(time_difference <= 1.0e-12 and comparisons_pass),
        "solver": "jax_direct",
        "initial_condition": _initial_condition_report(context),
        "tolerance": {"atol": float(atol), "rtol": 0.0},
        "reference_checkpoint_path": str(reference_checkpoint_path),
        "genejax_checkpoint_path": str(initial_products["checkpoint_path"]),
        "genejax_restart_path": str(initial_products["restart_path"]),
        "reference_time": float(reference["time"]),
        "genejax_time": float(genejax["time"]),
        "time_abs_diff": float(time_difference),
        "comparisons": comparisons,
        "noise_diagnostics": noise_diagnostics,
    }


def _initial_condition_report(context: Any) -> dict[str, Any]:
    initial = context.run.initial_condition
    return {
        "initial_perturbation": str(initial.initial_perturbation),
        "use_canonical_maxw": bool(initial.use_canonical_maxw),
        "noise_level": float(initial.noise_level),
        "noise_seed": int(initial.noise_seed),
    }


def _initial_noise_diagnostics(
    context: Any,
    reference_dist: np.ndarray,
    genejax_dist: np.ndarray,
    species_names: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    from genejax.workflows.initial_conditions import build_initial_distribution_host

    no_noise_initial = replace(
        context.run.initial_condition,
        initial_perturbation="none",
    )
    no_noise_context = replace(
        context,
        run=replace(context.run, initial_condition=no_noise_initial),
    )
    base_dist = _checkpoint_layout_distribution(
        build_initial_distribution_host(no_noise_context)
    )
    diagnostics: dict[str, dict[str, float]] = {}
    for index, name in enumerate(species_names):
        base = np.asarray(base_dist[index], dtype=np.float64)
        reference = np.asarray(reference_dist[index], dtype=np.float64)
        genejax = np.asarray(genejax_dist[index], dtype=np.float64)
        valid = np.abs(base) > 1.0e-300
        ref_delta = reference[valid] / base[valid] - 1.0
        genejax_delta = genejax[valid] / base[valid] - 1.0
        ref_norm = float(np.linalg.norm(ref_delta))
        genejax_norm = float(np.linalg.norm(genejax_delta))
        corr = float(np.dot(ref_delta, genejax_delta) / (ref_norm * genejax_norm)) if ref_norm and genejax_norm else float("nan")
        diagnostics[name] = {
            "reference_vs_base_max_abs": float(np.max(np.abs(reference - base))),
            "genejax_vs_base_max_abs": float(np.max(np.abs(genejax - base))),
            "delta_corr": corr,
            "delta_diff_max_abs": float(np.max(np.abs(ref_delta - genejax_delta))),
            "reference_delta_min": float(np.min(ref_delta)),
            "reference_delta_max": float(np.max(ref_delta)),
            "genejax_delta_min": float(np.min(genejax_delta)),
            "genejax_delta_max": float(np.max(genejax_delta)),
        }
    return diagnostics


def _checkpoint_layout_distribution(f: np.ndarray) -> np.ndarray:
    return np.asarray(f, dtype=np.float64).transpose(1, 4, 3, 0, 2)


def _run_genejax_initial_products(
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    output_dir: Path,
    initial_field_solver: str = "jax_direct",
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    restart_path = output_dir / "restart_initial.h5"
    genex_output_dir = output_dir / "genex_layout"
    env = os.environ.copy()
    pythonpath_entries = [str(ROOT / "src"), str(ROOT / "legacy")]
    if env.get("PYTHONPATH"):
        pythonpath_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    command = [
        sys.executable,
        "-c",
        "from genejax.workflows.build_restart.cli import main; raise SystemExit(main())",
        str(params_path.resolve()),
        "--mesh",
        str(mesh_path.resolve()),
        "--equilibrium",
        str(equilibrium_path.resolve()),
        "--implementation",
        "numpy",
        "--output-restart",
        str(restart_path.resolve()),
        "--output-genex-dir",
        str(genex_output_dir.resolve()),
        "--initial-field-solver",
        initial_field_solver,
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            "genejax.init direct initial checkpoint audit failed with exit code "
            f"{result.returncode}\n{result.stdout[-8000:]}"
        )
    return {
        "restart_path": restart_path,
        "checkpoint_path": _checkpoint_file(genex_output_dir, 1),
    }


def _run_genejax_checkpoint_audit(
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    input_restart_path: Path,
    output_dir: Path,
    n_steps: int,
    field_solver: str,
    ohms_law_backend: str,
) -> Path:
    env = os.environ.copy()
    pythonpath_entries = [str(ROOT / "src"), str(ROOT / "legacy")]
    if env.get("PYTHONPATH"):
        pythonpath_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    command = [
        sys.executable,
        "-c",
        "from genejax.workflows.run_cli import main; raise SystemExit(main())",
        str(params_path.resolve()),
        "--mesh",
        str(mesh_path.resolve()),
        "--equilibrium",
        str(equilibrium_path.resolve()),
        "--input-restart",
        str(input_restart_path.resolve()),
        "--output-dir",
        str(output_dir.resolve()),
        "--n-timesteps",
        str(n_steps),
        "--field-solver",
        field_solver,
        "--ohms-law-backend",
        ohms_law_backend,
        "--jit-mode",
        "stage-fused-lowmem",
        "--overwrite",
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            "genejax.run direct 10-step audit failed with exit code "
            f"{result.returncode}\n{result.stdout[-8000:]}"
        )
    return _checkpoint_file(output_dir, 2)


def _load_checkpoint_dist_func(path: Path) -> dict[str, np.ndarray | float]:
    with Dataset(path) as checkpoint:
        if "dist_func" not in checkpoint.variables:
            raise KeyError(f"dist_func is not present in {path}")
        return {
            "time": float(np.asarray(checkpoint["time"][:], dtype=np.float64).reshape(-1)[-1]),
            "dist_func": np.asarray(checkpoint["dist_func"][-1], dtype=np.float64),
        }


def _load_genex_fields_toroidal(path: Path) -> dict[str, np.ndarray]:
    with Dataset(path) as fields:
        time_index = -1
        return {
            "phi": np.asarray(fields["es_pot"][time_index, :, :], dtype=np.float64),
            "apar": np.asarray(fields["A_par"][time_index, :, :], dtype=np.float64),
        }


def _checkpoint_time(path: Path) -> float:
    with Dataset(path) as checkpoint:
        return float(np.asarray(checkpoint["time"][:], dtype=np.float64)[-1])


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


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        return arr.item() if arr.shape == () else arr.tolist()
    return value


def _checkpoint_failure_summary(report: dict) -> str:
    failed = []
    if abs(float(report.get("next_reference_time", 0.0)) - float(report.get("expected_next_time", 0.0))) > 1.0e-12:
        failed.append(
            "fixture is not a one-step GENEX reference: "
            f"initial_time={report.get('initial_time')}, "
            f"expected_next_time={report.get('expected_next_time')}, "
            f"next_reference_time={report.get('next_reference_time')}"
        )
    for name, stats in report["comparisons"].items():
        if not stats["allclose"]:
            failed.append(
                f"{name}: max_abs={stats.get('max_abs'):.3e}, "
                f"shape={stats.get('shape')}"
            )
    return "direct one-step GenEx/GeneJAX audit failed:\n" + "\n".join(failed)


def _checkpoint_only_failure_summary(report: dict) -> str:
    failed = []
    if abs(float(report.get("reference_final_time", 0.0)) - float(report.get("expected_final_time", 0.0))) > 1.0e-12:
        failed.append(
            "fixture is not a 10-step GENEX reference: "
            f"initial_time={report.get('initial_time')}, "
            f"expected_final_time={report.get('expected_final_time')}, "
            f"reference_final_time={report.get('reference_final_time')}"
        )
    if abs(float(report.get("genejax_final_time", 0.0)) - float(report.get("expected_final_time", 0.0))) > 1.0e-12:
        failed.append(
            "GeneJAX final time does not match expected 10-step time: "
            f"expected_final_time={report.get('expected_final_time')}, "
            f"genejax_final_time={report.get('genejax_final_time')}"
        )
    for name, stats in report["comparisons"].items():
        if not stats["allclose"]:
            failed.append(
                f"{name}: max_abs={stats.get('max_abs'):.3e}, "
                f"shape={stats.get('shape')}"
            )
    return "direct 10-step GenEx/GeneJAX checkpoint audit failed:\n" + "\n".join(failed)
