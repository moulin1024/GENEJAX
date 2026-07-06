"""Output, checkpoint, and diagnostics writers for run workflows."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

from genejax_refactor.io import serialize_runtime_events, serialize_runtime_report
from genejax_refactor.runtime import RuntimeReport, RuntimeRunResult
from genejax_refactor.runtime.materialization import assert_process_local_distribution
from genejax_refactor.state import DynamicState
from genejax_refactor.workflows.request import RunRequest, field_policy_for_request


def write_run_outputs(
    request: RunRequest,
    initial_state: DynamicState,
    run_result: RuntimeRunResult,
    report: RuntimeReport,
    *,
    primary_writer: bool = True,
    process_context=None,
) -> tuple[dict[str, Any], ...]:
    """Write GENEX-style run outputs and return an output manifest."""

    output_mode = resolve_output_distribution(request, process_context=process_context)
    if output_mode == "global" and not primary_writer:
        return ()
    manifest: list[dict[str, Any]] = []
    manifest.extend(
        write_initial_outputs(
            request,
            initial_state,
            primary_writer=primary_writer,
            process_context=process_context,
        )
    )
    for step_result in run_result.step_results:
        manifest.extend(
            write_step_outputs(
                request,
                step_result.state,
                diagnostics=step_result.diagnostics,
                primary_writer=primary_writer,
                process_context=process_context,
            )
        )
    manifest.extend(
        write_final_outputs(
            request,
            initial_state,
            run_result,
            report,
            manifest=tuple(manifest),
            primary_writer=primary_writer,
            process_context=process_context,
        )
    )
    return tuple(manifest)


def resolve_output_distribution(request: RunRequest, *, process_context=None) -> str:
    """Return the effective distribution output mode for this request."""

    value = request.output_distribution
    if value == "auto":
        return "sharded" if process_context is not None else "global"
    if value == "global" and process_context is not None:
        raise ValueError("global distribution output is disabled for process-local distributed runs")
    return value


def write_initial_outputs(
    request: RunRequest,
    state: DynamicState,
    *,
    primary_writer: bool = True,
    process_context=None,
) -> tuple[dict[str, Any], ...]:
    """Write initial checkpoint/diagnostics for one global or process-local state."""

    output_mode = resolve_output_distribution(request, process_context=process_context)
    if output_mode == "global" and not primary_writer:
        return ()
    if process_context is not None:
        assert_process_local_distribution(state, context=process_context)
    part = _state_output_root(request, process_context=process_context) / "part_1"
    part.mkdir(parents=True, exist_ok=True)
    checkpoint = part / "checkpoint_1.nc"
    _write_checkpoint_netcdf(checkpoint, state, process_context=process_context)
    manifest = [_manifest_item("checkpoint", checkpoint, state, process_context=process_context)]
    if int(request.run.time_loop.steps_diagnostics) > 0:
        manifest.extend(_append_diagnostics(part, state, include_fields=True, process_context=process_context))
    return tuple(manifest)


def write_step_outputs(
    request: RunRequest,
    state: DynamicState,
    *,
    diagnostics=None,
    primary_writer: bool = True,
    process_context=None,
) -> tuple[dict[str, Any], ...]:
    """Write cadence-controlled checkpoint/diagnostics for one step state."""

    output_mode = resolve_output_distribution(request, process_context=process_context)
    if output_mode == "global" and not primary_writer:
        return ()
    if process_context is not None:
        assert_process_local_distribution(state, context=process_context)
    write_diagnostics = _writes_diagnostics(request, int(state.step))
    write_checkpoint = _writes_checkpoint(request, int(state.step))
    if not write_diagnostics and not write_checkpoint:
        return ()
    root = _state_output_root(request, process_context=process_context)
    part = _part_dir_for_step(root, int(state.step), int(request.run.time_loop.steps_checkpoint))
    part.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    if write_diagnostics:
        manifest.extend(
            _append_diagnostics(
                part,
                state,
                include_fields=True,
                runtime_diagnostics=diagnostics,
                process_context=process_context,
            )
        )
    if write_checkpoint:
        checkpoint = _checkpoint_path_for_step(root, int(state.step), int(request.run.time_loop.steps_checkpoint))
        _write_checkpoint_netcdf(checkpoint, state, process_context=process_context)
        manifest.append(_manifest_item("checkpoint", checkpoint, state, process_context=process_context))
    return tuple(manifest)


def write_final_outputs(
    request: RunRequest,
    initial_state: DynamicState,
    run_result: RuntimeRunResult,
    report: RuntimeReport,
    *,
    manifest: tuple[dict[str, Any], ...] = (),
    primary_writer: bool = True,
    process_context=None,
) -> tuple[dict[str, Any], ...]:
    """Write primary-process event and summary outputs."""

    final_manifest: list[dict[str, Any]] = []
    if process_context is not None:
        final_manifest.append(
            _write_rank_manifest(
                request,
                initial_state,
                run_result,
                manifest=manifest,
                process_context=process_context,
            )
        )
    if not primary_writer:
        return tuple(final_manifest)
    output = request.paths.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "events.json").write_text(
        json.dumps(serialize_runtime_events(run_result.events), indent=2) + "\n",
        encoding="utf-8",
    )
    final_manifest.append(
        {
            "kind": "events",
            "path": str(output / "events.json"),
            "start_step": int(initial_state.step),
            "end_step": int(run_result.state.step),
        }
    )
    summary = serialize_runtime_report(report)
    report_metadata = dict(report.metadata)
    all_finite = bool(report_metadata.get("all_finite", state_all_finite(run_result.state)))
    summary["output_manifest"] = manifest
    if process_context is not None:
        summary["rank_manifests"] = [
            str(request.paths.output_dir / f"rank_{rank:05d}" / "manifest.json")
            for rank in range(int(process_context.process_count))
        ]
    summary["all_finite"] = all_finite
    summary["audit"] = {
        "case_path": str(request.paths.params.parent),
        "field_solver": request.field_solver,
        "sharding": request.sharding,
        "distributed_backend": request.distributed_backend,
        "step_count": int(run_result.state.step),
        "tolerance": 1.0e-10,
        "all_finite": all_finite,
    }
    summary["solver_policy"] = dict(
        request=repr(field_policy_for_request(request)["policy"]),
        field_solver=request.field_solver,
    )
    (output / "genejax_refactor_run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    final_manifest.append(
        {
            "kind": "summary",
            "path": str(output / "genejax_refactor_run_summary.json"),
            "start_step": int(initial_state.step),
            "end_step": int(run_result.state.step),
        }
    )
    return tuple(final_manifest)


def _write_rank_manifest(
    request: RunRequest,
    initial_state: DynamicState,
    run_result: RuntimeRunResult,
    *,
    manifest: tuple[dict[str, Any], ...],
    process_context,
) -> dict[str, Any]:
    rank_root = _state_output_root(request, process_context=process_context)
    rank_root.mkdir(parents=True, exist_ok=True)
    path = rank_root / "manifest.json"
    payload = {
        "schema": "genejax_refactor.sharded_rank_manifest.v1",
        "rank": int(process_context.process_index),
        "rank_count": int(process_context.process_count),
        "start_step": int(initial_state.step),
        "end_step": int(run_result.state.step),
        "distribution_storage": "process_local",
        "entries": manifest,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "kind": "rank_manifest",
        "path": str(path),
        "start_step": int(initial_state.step),
        "end_step": int(run_result.state.step),
        "rank": int(process_context.process_index),
        "rank_count": int(process_context.process_count),
    }


def state_all_finite(state: DynamicState) -> bool:
    """Return whether all numeric state arrays are finite."""

    arrays = (
        state.distribution,
        state.fields.phi,
        state.fields.apar,
        state.fields.bpar,
        state.fields.epar,
    )
    return bool(all(np.all(np.isfinite(np.asarray(array))) for array in arrays))


def _append_diagnostics(
    part: Path,
    state: DynamicState,
    *,
    include_fields: bool,
    runtime_diagnostics=None,
    process_context=None,
) -> tuple[dict[str, Any], ...]:
    diagnostics = {
        "schema": "genejax_refactor.run_diagnostics.v1",
        "step": int(state.step),
        "time": float(state.time),
        "all_finite": state_all_finite(state),
    }
    field_tol = _field_tolerance_diagnostics(runtime_diagnostics)
    if field_tol is not None:
        diagnostics["field_tol_estimate"] = field_tol
    diagnostics_path = part / "diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    with (part / "diagnostics_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(diagnostics) + "\n")
    manifest = [_manifest_item("diagnostics", diagnostics_path, state, process_context=process_context)]
    _append_time_only(part / "mom_0d.nc", state)
    manifest.append(_manifest_item("mom_0d", part / "mom_0d.nc", state, process_context=process_context))
    _append_time_only(part / "mom_2d.nc", state, n_mesh=state.fields.phi.shape[-1], n_phi=state.fields.phi.shape[0])
    manifest.append(_manifest_item("mom_2d", part / "mom_2d.nc", state, process_context=process_context))
    if include_fields:
        _append_em_fields(part / "em_fields.nc", state)
        manifest.append(_manifest_item("em_fields", part / "em_fields.nc", state, process_context=process_context))
    return tuple(manifest)


def _field_tolerance_diagnostics(runtime_diagnostics) -> dict[str, Any] | None:
    stages = _as_stage_sequence(runtime_diagnostics)
    estimates = []
    for stage in stages:
        estimate = _stage_field_tolerance(stage)
        if estimate is not None:
            estimates.append(_jsonable(estimate))
    if not estimates:
        return None
    available_tols = [
        float(item["estimated_field_tol"])
        for item in estimates
        if isinstance(item, dict) and item.get("estimated_field_tol") is not None
    ]
    return {
        "schema": "genejax_refactor.field_tol_estimates.v1",
        "stage_count": len(estimates),
        "available_stage_count": len(available_tols),
        "min_estimated_field_tol": min(available_tols) if available_tols else None,
        "max_estimated_field_tol": max(available_tols) if available_tols else None,
        "stages": estimates,
    }


def _as_stage_sequence(runtime_diagnostics) -> tuple[Any, ...]:
    if runtime_diagnostics is None:
        return ()
    if isinstance(runtime_diagnostics, tuple | list):
        return tuple(runtime_diagnostics)
    return (runtime_diagnostics,)


def _stage_field_tolerance(stage) -> Any | None:
    if isinstance(stage, dict):
        return stage.get("field_tolerance") or stage.get("field_tol_estimate")
    return getattr(stage, "field_tolerance", None)


def _jsonable(value):
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        array = np.asarray(value)
        return array.tolist() if array.ndim <= 1 and array.size <= 32 else repr(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    return repr(value)


def _manifest_item(kind: str, path: Path, state: DynamicState, *, process_context=None) -> dict[str, Any]:
    item = {
        "kind": kind,
        "path": str(path),
        "start_step": int(state.step),
        "end_step": int(state.step),
        "start_time": float(state.time),
        "end_time": float(state.time),
    }
    if process_context is not None:
        item["rank"] = int(process_context.process_index)
        item["rank_count"] = int(process_context.process_count)
    return item


def _writes_diagnostics(request: RunRequest, step: int) -> bool:
    cadence = int(request.run.time_loop.steps_diagnostics)
    return cadence > 0 and int(step) % cadence == 0


def _writes_checkpoint(request: RunRequest, step: int) -> bool:
    cadence = int(request.run.time_loop.steps_checkpoint)
    return cadence > 0 and int(step) % cadence == 0


def _part_dir_for_step(output_dir: Path, step: int, steps_checkpoint: int) -> Path:
    if steps_checkpoint <= 0:
        return output_dir / "part_2"
    return output_dir / f"part_{((int(step) - 1) // int(steps_checkpoint)) + 2}"


def _checkpoint_path_for_step(output_dir: Path, step: int, steps_checkpoint: int) -> Path:
    if steps_checkpoint <= 0:
        return output_dir / "part_2" / "checkpoint_1.nc"
    return output_dir / f"part_{(int(step) // int(steps_checkpoint)) + 1}" / "checkpoint_1.nc"


def _write_checkpoint_netcdf(path: Path, state: DynamicState, *, process_context=None) -> None:
    if process_context is not None:
        assert_process_local_distribution(state, context=process_context)
    distribution = np.asarray(state.distribution, dtype=np.float64)
    if distribution.ndim != 5:
        raise ValueError(f"checkpoint distribution must have rank 5; got {distribution.ndim}")
    n_phi, n_species, n_mesh, n_vp, n_mu = distribution.shape
    with Dataset(path, "w") as ds:
        ds.setncattr("distribution_storage", "process_local" if process_context is not None else "global")
        if process_context is not None:
            partition = process_context.local_layout.axis(process_context.axis)
            ds.setncattr("process_local_axis", str(process_context.axis))
            ds.setncattr("process_index", int(process_context.process_index))
            ds.setncattr("process_count", int(process_context.process_count))
            ds.setncattr("global_axis_start", int(partition.local_start))
            ds.setncattr("global_axis_end", int(partition.local_end))
            ds.setncattr("global_axis_size", int(partition.global_size))
            if process_context.axis == "phi":
                ds.setncattr("global_phi_start", int(partition.local_start))
                ds.setncattr("global_phi_end", int(partition.local_end))
                ds.setncattr("global_n_phi", int(partition.global_size))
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


def _state_output_root(request: RunRequest, *, process_context=None) -> Path:
    if process_context is None:
        return request.paths.output_dir
    return request.paths.output_dir / f"rank_{int(process_context.process_index):05d}"


def _append_em_fields(path: Path, state: DynamicState) -> None:
    phi = np.asarray(state.fields.phi, dtype=np.float64)
    apar = np.asarray(state.fields.apar, dtype=np.float64)
    bpar = np.asarray(state.fields.bpar, dtype=np.float64)
    create = not _em_fields_timeseries_matches(path, field_shape=phi.shape)
    with Dataset(path, "w" if create else "a") as ds:
        if create:
            ds.createDimension("dim_time", None)
            ds.createDimension("dim_phi", int(phi.shape[0]))
            ds.createDimension("dim_RZ", int(phi.shape[1]))
            ds.createVariable("time", "f8", ("dim_time",))
            ds.createVariable("es_pot", "f8", ("dim_time", "dim_phi", "dim_RZ"))
            ds.createVariable("A_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))
            ds.createVariable("B_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))
        index = len(ds.dimensions["dim_time"])
        ds["time"][index] = float(state.time)
        ds["es_pot"][index, :, :] = phi
        ds["A_par"][index, :, :] = apar
        ds["B_par"][index, :, :] = bpar


def _append_time_only(path: Path, state: DynamicState, *, n_mesh: int | None = None, n_phi: int | None = None) -> None:
    create = not _time_only_timeseries_matches(path, n_mesh=n_mesh, n_phi=n_phi)
    with Dataset(path, "w" if create else "a") as ds:
        if create:
            ds.createDimension("dim_time", None)
            if n_mesh is not None:
                ds.createDimension("dim_RZ", int(n_mesh))
            if n_phi is not None:
                ds.createDimension("dim_phi", int(n_phi))
            ds.createVariable("time", "f8", ("dim_time",))
        index = len(ds.dimensions["dim_time"])
        ds["time"][index] = float(state.time)


def _em_fields_timeseries_matches(path: Path, *, field_shape: tuple[int, ...]) -> bool:
    if not path.exists():
        return False
    if len(field_shape) != 2:
        return False
    try:
        with Dataset(path) as ds:
            return (
                "dim_time" in ds.dimensions
                and "dim_phi" in ds.dimensions
                and "dim_RZ" in ds.dimensions
                and "time" in ds.variables
                and "es_pot" in ds.variables
                and "A_par" in ds.variables
                and "B_par" in ds.variables
                and len(ds.dimensions["dim_phi"]) == int(field_shape[0])
                and len(ds.dimensions["dim_RZ"]) == int(field_shape[1])
            )
    except OSError:
        return False


def _time_only_timeseries_matches(path: Path, *, n_mesh: int | None = None, n_phi: int | None = None) -> bool:
    if not path.exists():
        return False
    try:
        with Dataset(path) as ds:
            if "dim_time" not in ds.dimensions or "time" not in ds.variables:
                return False
            if n_mesh is not None and (
                "dim_RZ" not in ds.dimensions or len(ds.dimensions["dim_RZ"]) != int(n_mesh)
            ):
                return False
            if n_phi is not None and (
                "dim_phi" not in ds.dimensions or len(ds.dimensions["dim_phi"]) != int(n_phi)
            ):
                return False
            return True
    except OSError:
        return False
