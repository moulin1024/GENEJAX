"""Output, checkpoint, and diagnostics writers for run workflows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

from genejax.io import serialize_runtime_events, serialize_runtime_report
from genejax.runtime import RuntimeReport, RuntimeRunResult
from genejax.state import DynamicState
from genejax.workflows.request import RunRequest, field_policy_for_request


def write_run_outputs(
    request: RunRequest,
    initial_state: DynamicState,
    run_result: RuntimeRunResult,
    report: RuntimeReport,
    *,
    primary_writer: bool = True,
) -> tuple[dict[str, Any], ...]:
    """Write GENEX-style run outputs and return an output manifest."""

    output_mode = resolve_output_distribution(request)
    if output_mode == "global" and not primary_writer:
        return ()
    manifest: list[dict[str, Any]] = []
    manifest.extend(
        write_initial_outputs(request, initial_state, primary_writer=primary_writer)
    )
    for step_result in run_result.step_results:
        manifest.extend(
            write_step_outputs(request, step_result.state, primary_writer=primary_writer)
        )
    manifest.extend(
        write_final_outputs(
            request,
            initial_state,
            run_result,
            report,
            manifest=tuple(manifest),
            primary_writer=primary_writer,
        )
    )
    return tuple(manifest)


def resolve_output_distribution(request: RunRequest) -> str:
    """Return the effective distribution output mode for this request."""

    value = request.output_distribution
    return "global" if value == "auto" else value


def write_initial_outputs(
    request: RunRequest,
    state: DynamicState,
    *,
    primary_writer: bool = True,
) -> tuple[dict[str, Any], ...]:
    """Write initial checkpoint and diagnostics for one state."""

    output_mode = resolve_output_distribution(request)
    if output_mode == "global" and not primary_writer:
        return ()
    part = request.paths.output_dir / "part_1"
    part.mkdir(parents=True, exist_ok=True)
    checkpoint = part / "checkpoint_1.nc"
    _write_checkpoint_netcdf(checkpoint, state)
    manifest = [_manifest_item("checkpoint", checkpoint, state)]
    if int(request.run.time_loop.steps_diagnostics) > 0:
        manifest.extend(_append_diagnostics(part, state, include_fields=True))
    return tuple(manifest)


def write_step_outputs(
    request: RunRequest,
    state: DynamicState,
    *,
    primary_writer: bool = True,
) -> tuple[dict[str, Any], ...]:
    """Write cadence-controlled checkpoint and diagnostics for one step state."""

    output_mode = resolve_output_distribution(request)
    if output_mode == "global" and not primary_writer:
        return ()
    write_diagnostics = _writes_diagnostics(request, int(state.step))
    write_checkpoint = _writes_checkpoint(request, int(state.step))
    if not write_diagnostics and not write_checkpoint:
        return ()
    root = request.paths.output_dir
    part = _part_dir_for_step(root, int(state.step), int(request.run.time_loop.steps_checkpoint))
    part.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    if write_diagnostics:
        manifest.extend(_append_diagnostics(part, state, include_fields=True))
    if write_checkpoint:
        checkpoint = _checkpoint_path_for_step(root, int(state.step), int(request.run.time_loop.steps_checkpoint))
        _write_checkpoint_netcdf(checkpoint, state)
        manifest.append(_manifest_item("checkpoint", checkpoint, state))
    return tuple(manifest)


def write_final_outputs(
    request: RunRequest,
    initial_state: DynamicState,
    run_result: RuntimeRunResult,
    report: RuntimeReport,
    *,
    manifest: tuple[dict[str, Any], ...] = (),
    primary_writer: bool = True,
    events_streamed: bool = False,
) -> tuple[dict[str, Any], ...]:
    """Write primary-process event and summary outputs."""

    if not primary_writer:
        return ()
    final_manifest: list[dict[str, Any]] = []
    output = request.paths.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if not events_streamed:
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
    summary_path = output / "genejax_run_summary.json"
    summary_partial = summary_path.with_suffix(".json.partial")
    summary_partial.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary_partial.replace(summary_path)
    final_manifest.append(
        {
            "kind": "summary",
            "path": str(output / "genejax_run_summary.json"),
            "start_step": int(initial_state.step),
            "end_step": int(run_result.state.step),
        }
    )
    return tuple(final_manifest)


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
) -> tuple[dict[str, Any], ...]:
    diagnostics = {
        "schema": "genejax.run_diagnostics.v1",
        "step": int(state.step),
        "time": float(state.time),
        "all_finite": state_all_finite(state),
    }
    diagnostics_path = part / "diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    manifest = [_manifest_item("diagnostics", diagnostics_path, state)]
    _append_time_only(part / "mom_0d.nc", state)
    manifest.append(_manifest_item("mom_0d", part / "mom_0d.nc", state))
    _append_time_only(part / "mom_2d.nc", state, n_mesh=state.fields.phi.shape[-1], n_phi=state.fields.phi.shape[0])
    manifest.append(_manifest_item("mom_2d", part / "mom_2d.nc", state))
    if include_fields:
        _append_em_fields(part / "em_fields.nc", state)
        manifest.append(_manifest_item("em_fields", part / "em_fields.nc", state))
    return tuple(manifest)


def _manifest_item(kind: str, path: Path, state: DynamicState) -> dict[str, Any]:
    return {
        "kind": kind,
        "path": str(path),
        "start_step": int(state.step),
        "end_step": int(state.step),
        "start_time": float(state.time),
        "end_time": float(state.time),
    }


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


def _write_checkpoint_netcdf(path: Path, state: DynamicState) -> None:
    distribution = np.asarray(state.distribution, dtype=np.float64)
    if distribution.ndim != 5:
        raise ValueError(f"checkpoint distribution must have rank 5; got {distribution.ndim}")
    n_phi, n_species, n_mesh, n_vp, n_mu = distribution.shape
    with Dataset(path, "w") as ds:
        ds.setncattr("distribution_storage", "global")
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


def _append_em_fields(path: Path, state: DynamicState) -> None:
    create = not path.exists()
    phi = np.asarray(state.fields.phi, dtype=np.float64)
    apar = np.asarray(state.fields.apar, dtype=np.float64)
    bpar = np.asarray(state.fields.bpar, dtype=np.float64)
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
    create = not path.exists()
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
