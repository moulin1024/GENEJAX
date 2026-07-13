"""Compare full RK4 and RK4-Galerkin on strong nonlinear Landau damping."""

from __future__ import annotations

import argparse
import json
import math
import os
import time as wall_time
from dataclasses import asdict, dataclass

import numpy as onp

from ...array_backend import asnumpy, np, set_backend, to_scalar
from ...galerkin import GalerkinMemory
from .frozen_spectrum import (
    PREDICTOR_ORDER,
    SnapshotData,
    append_endpoint_to_memory,
    apply_hermite_filter,
    full_rk4_step,
    hermite_hypercollision_weights,
    hermite_multiply_v,
    hermite_multiply_v2_moment,
    hermite_sponge_filter_weights,
    initial_distribution,
    make_grid,
    make_streaming_factor,
    one_step_cubic,
    one_step_galerkin,
    poisson_field,
    rhs_with_field,
    two_stream_initial_distribution,
)


@dataclass
class MethodRecord:
    time: float
    electric_l2: float
    mass: float
    momentum: float
    total_energy: float
    min_f: float


@dataclass
class ComparisonRecord:
    time: float
    rel_f: float
    rel_efield: float
    abs_mass_difference: float
    abs_energy_difference: float


@dataclass
class EffectiveKappaRecord:
    time: float
    valid: bool
    denominator: float
    kappa_projection: float | None
    kappa_clipped: float | None
    recovery_fraction: float | None
    cosine: float | None
    prediction_norm: float
    galerkin_error_norm: float


def l2_norm(grid, value) -> float:
    return math.sqrt(max(to_scalar(grid.dx * grid.dv * np.sum(value * value)), 0.0))


def l2_norm_x(grid, value) -> float:
    return math.sqrt(max(to_scalar(grid.dx * np.sum(value * value)), 0.0))


def relative_l2(grid, error, reference) -> float:
    denominator = l2_norm(grid, reference)
    if denominator == 0.0:
        return l2_norm(grid, error)
    return l2_norm(grid, error) / denominator


def relative_l2_x(grid, error, reference) -> float:
    denominator = l2_norm_x(grid, reference)
    if denominator == 0.0:
        return l2_norm_x(grid, error)
    return l2_norm_x(grid, error) / denominator


def checkpoint_steps(total_steps: int, count: int) -> set[int]:
    if count <= 0:
        return set()
    if count == 1:
        return {total_steps}
    return {
        int(round(index * total_steps / (count - 1)))
        for index in range(count)
    }


def write_checkpoint_state(directory: str,
                           frame_index: int,
                           step: int,
                           time: float,
                           grid,
                           f) -> str:
    os.makedirs(directory, exist_ok=True)
    frame_base = f"frame_{frame_index:04d}_step_{step:06d}_t_{time:.6f}"
    npz_path = os.path.join(directory, frame_base + ".npz")
    x = onp.asarray(asnumpy(grid.x))
    v = onp.asarray(asnumpy(grid.v))
    f_host = onp.asarray(asnumpy(f))

    onp.savez_compressed(
        npz_path,
        x=x,
        v=v,
        f=f_host,
        time=float(time),
        step=int(step),
        velocity_space=grid.velocity_space,
    )
    return npz_path


def write_final_state(path: str, payload: dict) -> None:
    final_state = payload["final_state"]
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    arrays = {
        key: onp.asarray(value)
        for key, value in final_state.items()
        if value is not None
    }
    onp.savez_compressed(path, **arrays)


def write_field_snapshots(path: str, payload: dict) -> None:
    field_snapshots = payload.get("field_snapshots")
    if field_snapshots is None:
        return
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    onp.savez_compressed(path, **field_snapshots)


def serializable_payload(payload: dict,
                         *,
                         output_path: str,
                         state_output: str,
                         field_snapshot_output: str | None,
                         embed_final_state: bool) -> dict:
    serial_payload = {
        key: value
        for key, value in payload.items()
        if key not in ("phase_frames", "field_snapshots")
    }
    if not embed_final_state:
        serial_payload.pop("final_state", None)
        output_dir = os.path.dirname(output_path) or "."
        serial_payload["final_state_file"] = os.path.relpath(
            state_output, output_dir)
        serial_payload["final_state_format"] = "npz"
    elif "final_state" in serial_payload:
        serial_payload["final_state"] = {
            key: None if value is None else onp.asarray(value).tolist()
            for key, value in serial_payload["final_state"].items()
        }
    if field_snapshot_output is not None:
        output_dir = os.path.dirname(output_path) or "."
        serial_payload["field_snapshot_file"] = os.path.relpath(
            field_snapshot_output, output_dir)
        serial_payload["field_snapshot_format"] = "npz"
    return serial_payload


def mass(grid, f) -> float:
    if grid.velocity_space == "hermite":
        return to_scalar(grid.dx * np.sum(f[:, 0]))
    return to_scalar(grid.dx * grid.dv * np.sum(f))


def momentum(grid, f) -> float:
    if grid.velocity_space == "hermite":
        moment = hermite_multiply_v(grid, f)[:, 0]
        return to_scalar(grid.dx * np.sum(moment))
    return to_scalar(grid.dx * grid.dv * np.sum(f * grid.v[None, :]))


def total_energy(grid, f, efield) -> float:
    if grid.velocity_space == "hermite":
        kinetic = 0.5 * grid.dx * to_scalar(
            np.sum(hermite_multiply_v2_moment(grid, f)))
    else:
        kinetic = 0.5 * grid.dx * grid.dv * to_scalar(
            np.sum(f * grid.v[None, :] ** 2))
    electric = 0.5 * grid.dx * to_scalar(np.sum(efield * efield))
    return kinetic + electric


def method_record(grid, time: float, f, efield=None) -> MethodRecord:
    if efield is None:
        efield, _charge = poisson_field(grid, f)
    return MethodRecord(
        time=float(time),
        electric_l2=l2_norm_x(grid, efield),
        mass=mass(grid, f),
        momentum=momentum(grid, f),
        total_energy=total_energy(grid, f, efield),
        min_f=to_scalar(np.min(f)),
    )


def comparison_record(grid,
                      time: float,
                      full_f,
                      galerkin_f,
                      full_e=None,
                      galerkin_e=None) -> ComparisonRecord:
    if full_e is None:
        full_e, _ = poisson_field(grid, full_f)
    if galerkin_e is None:
        galerkin_e, _ = poisson_field(grid, galerkin_f)
    return ComparisonRecord(
        time=float(time),
        rel_f=relative_l2(grid, galerkin_f - full_f, full_f),
        rel_efield=relative_l2_x(grid, galerkin_e - full_e, full_e),
        abs_mass_difference=abs(mass(grid, galerkin_f) - mass(grid, full_f)),
        abs_energy_difference=abs(
            total_energy(grid, galerkin_f, galerkin_e)
            - total_energy(grid, full_f, full_e)
        ),
    )


def effective_kappa_record(time: float,
                           full_e,
                           prediction_e,
                           galerkin_e) -> EffectiveKappaRecord:
    full_minus_prediction = full_e - prediction_e
    galerkin_correction = galerkin_e - prediction_e
    galerkin_error = full_e - galerkin_e

    denominator = to_scalar(
        np.sum(full_minus_prediction * full_minus_prediction))
    numerator = to_scalar(
        np.sum(galerkin_correction * full_minus_prediction))
    prediction_norm = math.sqrt(max(denominator, 0.0))
    galerkin_error_norm = math.sqrt(
        max(to_scalar(np.sum(galerkin_error * galerkin_error)), 0.0))
    correction_norm = math.sqrt(
        max(to_scalar(np.sum(galerkin_correction * galerkin_correction)), 0.0))

    valid = denominator > 0.0
    if not valid:
        return EffectiveKappaRecord(
            time=float(time),
            valid=False,
            denominator=float(denominator),
            kappa_projection=None,
            kappa_clipped=None,
            recovery_fraction=None,
            cosine=None,
            prediction_norm=float(prediction_norm),
            galerkin_error_norm=float(galerkin_error_norm),
        )

    kappa_projection = numerator / denominator
    correction_denom = correction_norm * prediction_norm
    cosine = None
    if correction_denom > 0.0:
        cosine = numerator / correction_denom
    recovery_fraction = None
    if prediction_norm > 0.0:
        recovery_fraction = 1.0 - galerkin_error_norm / prediction_norm
    return EffectiveKappaRecord(
        time=float(time),
        valid=True,
        denominator=float(denominator),
        kappa_projection=float(kappa_projection),
        kappa_clipped=float(min(max(kappa_projection, 0.0), 1.0)),
        recovery_fraction=(
            None if recovery_fraction is None else float(recovery_fraction)
        ),
        cosine=None if cosine is None else float(cosine),
        prediction_norm=float(prediction_norm),
        galerkin_error_norm=float(galerkin_error_norm),
    )


def scalar_timeseries(full_records: list[MethodRecord],
                      galerkin_records: list[MethodRecord],
                      galerkin_comparison_records: list[ComparisonRecord]
                      ) -> list[dict]:
    if not galerkin_records:
        return []
    full_by_time = {item.time: item for item in full_records}
    comparison_by_time = {
        item.time: item
        for item in galerkin_comparison_records
    }
    full_initial_energy = full_records[0].total_energy if full_records else None
    galerkin_initial_energy = galerkin_records[0].total_energy
    series = []
    for item in galerkin_records:
        full_item = full_by_time.get(item.time)
        comparison = comparison_by_time.get(item.time)
        series.append({
            "time": item.time,
            "full_electric_l2": (
                None if full_item is None else full_item.electric_l2
            ),
            "galerkin_electric_l2": item.electric_l2,
            "rel_f_vs_full": (
                None if comparison is None else comparison.rel_f
            ),
            "rel_efield_vs_full": (
                None if comparison is None else comparison.rel_efield
            ),
            "full_energy_drift": (
                None if full_item is None or full_initial_energy is None
                else full_item.total_energy - full_initial_energy
            ),
            "galerkin_energy_drift": (
                item.total_energy - galerkin_initial_energy
            ),
            "energy_difference_vs_full": (
                None if comparison is None
                else comparison.abs_energy_difference
            ),
        })
    return series


def append_history(history: list[tuple[float, object]], item: tuple[float, object],
                   order: int) -> None:
    history.append(item)
    del history[:max(len(history) - (order + 1), 0)]


def run_comparison(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax,
                     args.velocity_space)
    streaming = None
    if args.time_integrator == "integrating-factor":
        streaming = make_streaming_factor(
            grid,
            operator_cache_max_bytes=int(
                max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
            ),
        )
    order = PREDICTOR_ORDER[args.predictor]
    steps = round(args.tfinal / args.dt)
    if abs(steps * args.dt - args.tfinal) > 1.0e-12:
        raise ValueError("tfinal must be an integer multiple of dt")
    hermite_filter = None
    if args.hermite_filter_alpha > 0.0:
        hermite_filter = hermite_sponge_filter_weights(
            grid,
            args.hermite_filter_cutoff,
            args.hermite_filter_order,
            args.hermite_filter_alpha,
        )
    if args.hermite_hypercollision_nu > 0.0:
        hypercollision_filter = hermite_hypercollision_weights(
            grid,
            args.hermite_hypercollision_cutoff,
            args.hermite_hypercollision_order,
            args.hermite_hypercollision_nu,
            args.dt,
        )
        if hermite_filter is None:
            hermite_filter = hypercollision_filter
        else:
            hermite_filter = hermite_filter * hypercollision_filter

    initial_condition = getattr(args, "initial_condition", "landau")
    if initial_condition == "landau":
        full_f = initial_distribution(grid, args.alpha)
    elif initial_condition == "two-stream":
        full_f = two_stream_initial_distribution(
            grid,
            args.alpha,
            args.stream_velocity,
            args.thermal_speed,
        )
    else:
        raise ValueError(f"unknown initial condition: {initial_condition!r}")
    cubic_f = np.array(full_f, copy=True)
    galerkin_f = np.array(full_f, copy=True)
    phase_space_only = bool(getattr(args, "phase_space_only", False))
    skip_prediction = bool(getattr(args, "skip_prediction", False)
                           or phase_space_only)
    advance_full_reference = not phase_space_only
    memory = GalerkinMemory()
    cubic_field_history: list[tuple[float, object]] = []
    cubic_charge_history: list[tuple[float, object]] = []
    cubic_rhs_history: list[object] = []
    galerkin_field_history: list[tuple[float, object]] = []
    galerkin_charge_history: list[tuple[float, object]] = []
    galerkin_rhs_history: list[object] = []

    efield, charge = poisson_field(grid, galerkin_f)
    if not skip_prediction:
        cubic_field_history.append((0.0, efield))
        cubic_charge_history.append((0.0, charge))
        cubic_rhs_history.append(rhs_with_field(grid, cubic_f, efield))
    galerkin_field_history.append((0.0, efield))
    galerkin_charge_history.append((0.0, charge))
    galerkin_rhs_history.append(rhs_with_field(grid, galerkin_f, efield))

    full_records: list[MethodRecord] = []
    cubic_records: list[MethodRecord] = []
    galerkin_records: list[MethodRecord] = []
    cubic_comparison_records: list[ComparisonRecord] = []
    galerkin_comparison_records: list[ComparisonRecord] = []
    effective_kappa_records: list[EffectiveKappaRecord] = []
    full_field_solves = 0
    cubic_field_solves = 0 if skip_prediction else 1
    galerkin_field_solves = 1
    field_snapshot_times = []
    field_snapshots = {
        "full_rk4": [],
        "pure_prediction": [],
        "rk4_galerkin": [],
        "pure_prediction_error": [],
        "rk4_galerkin_error": [],
        "galerkin_correction": [],
    }
    store_field_snapshots = bool(getattr(args, "field_snapshot_output", None))
    progress_handle = None
    start_wall_time = wall_time.perf_counter()
    progress_every = max(int(getattr(args, "progress_every", 0) or 0), 0)
    checkpoint_handle = None
    checkpoint_frame_index = 0
    checkpoint_step_set = checkpoint_steps(
        steps, int(getattr(args, "checkpoint_count", 0) or 0))
    if getattr(args, "progress_output", None):
        progress_dir = os.path.dirname(args.progress_output)
        if progress_dir:
            os.makedirs(progress_dir, exist_ok=True)
        progress_handle = open(args.progress_output, "w", encoding="utf-8")
        progress_handle.write("step,time,elapsed_s,step_s,eta_s\n")
        progress_handle.flush()
    if getattr(args, "checkpoint_dir", None) and checkpoint_step_set:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        checkpoint_manifest = os.path.join(args.checkpoint_dir, "frames.csv")
        checkpoint_handle = open(checkpoint_manifest, "w", encoding="utf-8")
        checkpoint_handle.write("frame,step,time,npz\n")
        checkpoint_handle.flush()

    time = 0.0
    for step in range(steps + 1):
        if progress_every and (step % progress_every == 0 or step == steps):
            elapsed = wall_time.perf_counter() - start_wall_time
            step_s = elapsed / max(step, 1)
            eta = step_s * max(steps - step, 0)
            if progress_handle is not None:
                progress_handle.write(
                    f"{step},{time:.16e},{elapsed:.8e},{step_s:.8e},{eta:.8e}\n"
                )
                progress_handle.flush()
            print(
                f"progress step={step}/{steps} time={time:.6g}/{args.tfinal:g} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )
        if step % args.record_every == 0 or step == steps:
            full_e = cubic_e = galerkin_e = None
            if phase_space_only:
                galerkin_e, _ = poisson_field(grid, galerkin_f)
                galerkin_records.append(
                    method_record(grid, time, galerkin_f, galerkin_e))
            else:
                full_e, _ = poisson_field(grid, full_f)
                if not skip_prediction:
                    cubic_e, _ = poisson_field(grid, cubic_f)
                galerkin_e, _ = poisson_field(grid, galerkin_f)
                full_records.append(method_record(grid, time, full_f, full_e))
                if not skip_prediction:
                    cubic_records.append(
                        method_record(grid, time, cubic_f, cubic_e))
                galerkin_records.append(
                    method_record(grid, time, galerkin_f, galerkin_e))
                if not skip_prediction:
                    cubic_comparison_records.append(
                        comparison_record(grid, time, full_f, cubic_f, full_e, cubic_e))
                    effective_kappa_records.append(
                        effective_kappa_record(
                            time,
                            full_e,
                            cubic_e,
                            galerkin_e,
                        ))
                galerkin_comparison_records.append(
                    comparison_record(grid, time, full_f, galerkin_f, full_e, galerkin_e))
            if store_field_snapshots and not phase_space_only:
                full_e_host = onp.asarray(asnumpy(full_e)).copy()
                galerkin_e_host = onp.asarray(asnumpy(galerkin_e)).copy()
                field_snapshot_times.append(float(time))
                field_snapshots["full_rk4"].append(full_e_host)
                field_snapshots["rk4_galerkin"].append(galerkin_e_host)
                field_snapshots["rk4_galerkin_error"].append(
                    galerkin_e_host - full_e_host)
                if not skip_prediction:
                    cubic_e_host = onp.asarray(asnumpy(cubic_e)).copy()
                    field_snapshots["pure_prediction"].append(cubic_e_host)
                    field_snapshots["pure_prediction_error"].append(
                        cubic_e_host - full_e_host)
                    field_snapshots["galerkin_correction"].append(
                        galerkin_e_host - cubic_e_host)
        if step in checkpoint_step_set and getattr(args, "checkpoint_dir", None):
            npz_path = write_checkpoint_state(
                args.checkpoint_dir,
                checkpoint_frame_index,
                step,
                time,
                grid,
                galerkin_f,
            )
            if checkpoint_handle is not None:
                checkpoint_handle.write(
                    f"{checkpoint_frame_index},{step},{time:.16e},{npz_path}\n"
                )
                checkpoint_handle.flush()
            print(
                f"checkpoint frame={checkpoint_frame_index} step={step} "
                f"time={time:.6g} npz={npz_path}",
                flush=True,
            )
            checkpoint_frame_index += 1
        if step == steps:
            break

        if advance_full_reference:
            full_f = full_rk4_step(
                grid,
                time,
                full_f,
                args.dt,
                time_integrator=args.time_integrator,
                streaming=streaming,
            )
            full_f = apply_hermite_filter(grid, full_f, hermite_filter)
            full_field_solves += 4

        if step < order:
            if not skip_prediction:
                cubic_f = full_rk4_step(
                    grid,
                    time,
                    cubic_f,
                    args.dt,
                    time_integrator=args.time_integrator,
                    streaming=streaming,
                )
                cubic_f = apply_hermite_filter(grid, cubic_f, hermite_filter)
                cubic_field_solves += 4
            galerkin_f = full_rk4_step(
                grid,
                time,
                galerkin_f,
                args.dt,
                time_integrator=args.time_integrator,
                streaming=streaming,
            )
            galerkin_f = apply_hermite_filter(grid, galerkin_f, hermite_filter)
            galerkin_field_solves += 4
        else:
            if not skip_prediction:
                cubic_snapshot = SnapshotData(
                    time=time,
                    state=cubic_f,
                    efield=cubic_field_history[-1][1],
                    charge=cubic_charge_history[-1][1],
                    field_history=cubic_field_history,
                    charge_history=cubic_charge_history,
                    rhs_history=cubic_rhs_history[-4:],
                    memory=GalerkinMemory(),
                )
                cubic_f = one_step_cubic(
                    grid,
                    cubic_snapshot,
                    args.dt,
                    cubic_f,
                    args.predictor,
                    time_integrator=args.time_integrator,
                    streaming=streaming,
                )
                cubic_f = apply_hermite_filter(grid, cubic_f, hermite_filter)

            galerkin_snapshot = SnapshotData(
                time=time,
                state=galerkin_f,
                efield=galerkin_field_history[-1][1],
                charge=galerkin_charge_history[-1][1],
                field_history=galerkin_field_history,
                charge_history=galerkin_charge_history,
                rhs_history=galerkin_rhs_history[-4:],
                memory=memory,
            )
            galerkin_f = one_step_galerkin(
                grid,
                galerkin_snapshot,
                args.dt,
                galerkin_f,
                args.predictor,
                args.response_theta,
                args.response_ridge,
                time_integrator=args.time_integrator,
                streaming=streaming,
            )
            galerkin_f = apply_hermite_filter(grid, galerkin_f, hermite_filter)

        next_time = time + args.dt
        if not skip_prediction:
            cubic_efield, cubic_charge = poisson_field(grid, cubic_f)
            cubic_field_solves += 1
            append_history(cubic_field_history, (next_time, cubic_efield), order)
            append_history(cubic_charge_history, (next_time, cubic_charge), order)
            cubic_rhs_history.append(rhs_with_field(grid, cubic_f, cubic_efield))
            cubic_rhs_history = cubic_rhs_history[-4:]

        efield, charge = poisson_field(grid, galerkin_f)
        galerkin_field_solves += 1
        append_endpoint_to_memory(grid,
                                  memory,
                                  galerkin_field_history,
                                  galerkin_charge_history,
                                  next_time,
                                  efield,
                                  charge,
                                  order,
                                  args.subspace_rank,
                                  args.basis_tolerance)
        append_history(galerkin_field_history, (next_time, efield), order)
        append_history(galerkin_charge_history, (next_time, charge), order)
        galerkin_rhs_history.append(rhs_with_field(grid, galerkin_f, efield))
        galerkin_rhs_history = galerkin_rhs_history[-4:]
        time = next_time
    if progress_handle is not None:
        progress_handle.close()
    if checkpoint_handle is not None:
        checkpoint_handle.close()

    payload = {
        "config": {
            "nx": args.nx,
            "nv": args.nv,
            "k_wave": args.k_wave,
            "vmax": args.vmax,
            "velocity_space": args.velocity_space,
            "time_integrator": args.time_integrator,
            "streaming_operator_cache_mb": args.streaming_operator_cache_mb,
            "streaming_operator_cache_used_mb": (
                None if streaming is None
                else streaming.operator_cache_bytes / (1024 * 1024)
            ),
            "hermite_filter_alpha": args.hermite_filter_alpha,
            "hermite_filter_order": args.hermite_filter_order,
            "hermite_filter_cutoff": args.hermite_filter_cutoff,
            "hermite_hypercollision_nu": args.hermite_hypercollision_nu,
            "hermite_hypercollision_order": args.hermite_hypercollision_order,
            "hermite_hypercollision_cutoff": args.hermite_hypercollision_cutoff,
            "alpha": args.alpha,
            "initial_condition": initial_condition,
            "stream_velocity": args.stream_velocity,
            "thermal_speed": args.thermal_speed,
            "dt": args.dt,
            "tfinal": args.tfinal,
            "phase_space_only": phase_space_only,
            "skip_prediction": skip_prediction,
            "dealiasing": "two_thirds",
            "predictor": args.predictor,
            "subspace_rank": args.subspace_rank,
            "actual_memory_rank": len(memory.fields),
            "response_theta": args.response_theta,
            "response_ridge": args.response_ridge,
            "full_field_solves": full_field_solves,
            "cubic_field_solves": cubic_field_solves,
            "galerkin_field_solves": galerkin_field_solves,
        },
        "full_rk4": [asdict(item) for item in full_records],
        "pure_prediction": [asdict(item) for item in cubic_records],
        "rk4_galerkin": [asdict(item) for item in galerkin_records],
        "pure_prediction_comparison": [
            asdict(item) for item in cubic_comparison_records
        ],
        "rk4_galerkin_comparison": [
            asdict(item) for item in galerkin_comparison_records
        ],
        "effective_kappa": [
            asdict(item) for item in effective_kappa_records
        ],
        "scalar_timeseries": scalar_timeseries(
            full_records,
            galerkin_records,
            galerkin_comparison_records,
        ),
        "final_state": {
            "x": onp.asarray(asnumpy(grid.x)),
            "v": onp.asarray(asnumpy(grid.v)),
            "full_rk4": None if phase_space_only else onp.asarray(asnumpy(full_f)),
            "pure_prediction": (
                None if skip_prediction else onp.asarray(asnumpy(cubic_f))
            ),
            "rk4_galerkin": onp.asarray(asnumpy(galerkin_f)),
        },
    }
    if store_field_snapshots:
        payload["field_snapshots"] = {
            "x": onp.asarray(asnumpy(grid.x)),
            "time": onp.asarray(field_snapshot_times, dtype=float),
            **{
                key: onp.asarray(value)
                for key, value in field_snapshots.items()
            },
        }
    return payload



CONFIG_SECTION_PREFIXES = {
    "grid": "",
    "time": "",
    "runtime": "",
    "method": "",
    "diagnostics": "",
    "io": "",
    "paths": "",
    "outputs": "",
    "checkpoint": "",
    "animation": "",
    "hermite_filter": "hermite_filter_",
    "hermite_hypercollision": "hermite_hypercollision_",
}


def flatten_config_mapping(mapping: dict, prefix: str = "") -> dict:
    flattened = {}
    for key, value in mapping.items():
        normalized_key = str(key).replace("-", "_")
        if isinstance(value, dict):
            section_prefix = CONFIG_SECTION_PREFIXES.get(normalized_key)
            if section_prefix is None:
                section_prefix = f"{prefix}{normalized_key}_"
            else:
                section_prefix = f"{prefix}{section_prefix}"
            flattened.update(flatten_config_mapping(value, section_prefix))
        else:
            flattened[f"{prefix}{normalized_key}"] = value
    return flattened


def parser_destinations(parser: argparse.ArgumentParser) -> set[str]:
    return {
        action.dest
        for action in parser._actions
        if action.dest is not argparse.SUPPRESS
    }


def load_config_defaults(path: str, parser: argparse.ArgumentParser) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"JSON config must be an object: {path}")
    defaults = flatten_config_mapping(config)
    valid_keys = parser_destinations(parser)
    unknown_keys = sorted(set(defaults) - valid_keys)
    if unknown_keys:
        joined = ", ".join(unknown_keys)
        raise ValueError(f"Unknown config key(s) in {path}: {joined}")
    return defaults


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Optional JSON config. Keys use argparse destination names "
            "such as dt, phase_space_only, and streaming_operator_cache_mb; "
            "CLI options override JSON values."
        ),
    )
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--nv", type=int, default=256)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--velocity-space",
                        choices=("hermite", "fourier"),
                        default="hermite")
    parser.add_argument("--time-integrator",
                        choices=("explicit", "integrating-factor"),
                        default="explicit")
    parser.add_argument("--streaming-operator-cache-mb",
                        type=float,
                        default=0.0)
    parser.add_argument("--hermite-filter-alpha", type=float, default=0.0)
    parser.add_argument("--hermite-filter-order", type=int, default=8)
    parser.add_argument("--hermite-filter-cutoff", type=float, default=0.75)
    parser.add_argument("--hermite-hypercollision-nu", type=float, default=0.0)
    parser.add_argument("--hermite-hypercollision-order", type=int, default=8)
    parser.add_argument("--hermite-hypercollision-cutoff",
                        type=float,
                        default=0.97)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--initial-condition",
                        choices=("landau", "two-stream"),
                        default="landau")
    parser.add_argument("--stream-velocity", type=float, default=2.4)
    parser.add_argument("--thermal-speed", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--tfinal", type=float, default=10.0)
    parser.add_argument("--record-every", type=int, default=5)
    parser.add_argument("--predictor", choices=list(PREDICTOR_ORDER),
                        default="cubic")
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--basis-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--response-theta", type=float, default=1.0)
    parser.add_argument("--response-ridge", type=float, default=1.0e-10)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None)
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "strong_landau_prediction_galerkin_compare.json",
    )
    parser.add_argument(
        "--plot",
        default=None,
        help=(
            "Deprecated no-op. Use "
            "kinetic_time_schemes.benchmarks.nonlinear_landau.plot_rk4_galerkin "
            "for post-processing."
        ),
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Deprecated no-op. Plotting is handled by post-processing scripts.",
    )
    parser.add_argument(
        "--phase-space-only",
        action="store_true",
        help=(
            "Only advance the RK4-Galerkin trajectory. This is intended for "
            "final phase-space panels and disables full/prediction comparisons."
        ),
    )
    parser.add_argument(
        "--skip-prediction",
        action="store_true",
        help=(
            "Skip the pure-prediction trajectory while still keeping the full "
            "RK4 reference unless --phase-space-only is set."
        ),
    )
    parser.add_argument(
        "--gif",
        default=None,
        help="Deprecated no-op. Animation is handled by post-processing scripts.",
    )
    parser.add_argument("--gif-fps", type=int, default=12, help=argparse.SUPPRESS)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--progress-output", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-count", type=int, default=0)
    parser.add_argument("--checkpoint-cmap", default="cividis",
                        help=argparse.SUPPRESS)
    parser.add_argument(
        "--state-output",
        default=None,
        help="Compressed NPZ path for final phase-space arrays.",
    )
    parser.add_argument(
        "--field-snapshot-output",
        default=None,
        help="Compressed NPZ path for recorded electric-field snapshots.",
    )
    parser.add_argument(
        "--embed-final-state-json",
        action="store_true",
        help="Embed final arrays in JSON instead of storing them in NPZ.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_args, _unknown = config_parser.parse_known_args()
    if config_args.config is not None:
        try:
            parser.set_defaults(
                **load_config_defaults(config_args.config, parser))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            parser.error(str(exc))
    args = parser.parse_args()
    payload = run_comparison(args)
    state_output = args.state_output
    if state_output is None:
        root, _ext = os.path.splitext(args.output)
        state_output = root + "_final_state.npz"
    write_final_state(state_output, payload)
    field_snapshot_output = args.field_snapshot_output
    if field_snapshot_output is not None:
        write_field_snapshots(field_snapshot_output, payload)
    serial_payload = serializable_payload(
        payload,
        output_path=args.output,
        state_output=state_output,
        field_snapshot_output=field_snapshot_output,
        embed_final_state=args.embed_final_state_json,
    )
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(serial_payload, handle, indent=2)
    print(args.output)
    print(state_output)
    if field_snapshot_output is not None:
        print(field_snapshot_output)
    config = payload["config"]
    print(f"actual_memory_rank={config['actual_memory_rank']}")
    print(f"field_solves full={config['full_field_solves']} "
          f"prediction={config['cubic_field_solves']} "
          f"galerkin={config['galerkin_field_solves']}")
    if payload["pure_prediction_comparison"]:
        prediction_last = payload["pure_prediction_comparison"][-1]
        print(f"prediction final rel_f={prediction_last['rel_f']:.6e} "
              f"rel_E={prediction_last['rel_efield']:.6e}")
        print(f"prediction final |dmass|={prediction_last['abs_mass_difference']:.6e} "
              f"|denergy|={prediction_last['abs_energy_difference']:.6e}")
    if payload["rk4_galerkin_comparison"]:
        galerkin_last = payload["rk4_galerkin_comparison"][-1]
        print(f"galerkin   final rel_f={galerkin_last['rel_f']:.6e} "
              f"rel_E={galerkin_last['rel_efield']:.6e}")
        print(f"galerkin   final |dmass|={galerkin_last['abs_mass_difference']:.6e} "
              f"|denergy|={galerkin_last['abs_energy_difference']:.6e}")
    if not payload["pure_prediction_comparison"] and not payload["rk4_galerkin_comparison"]:
        print("comparisons skipped (--phase-space-only)")


if __name__ == "__main__":
    main()
