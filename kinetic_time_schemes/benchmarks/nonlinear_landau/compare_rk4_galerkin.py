"""Compare full RK4 and RK4-Galerkin on strong nonlinear Landau damping."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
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
    reconstruct_hermite_distribution,
    rhs_with_field,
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


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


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


def write_checkpoint_frame(directory: str,
                           frame_index: int,
                           step: int,
                           time: float,
                           grid,
                           f,
                           *,
                           cmap: str = "cividis") -> tuple[str, str]:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    os.makedirs(directory, exist_ok=True)
    frame_base = f"frame_{frame_index:04d}_step_{step:06d}_t_{time:.6f}"
    npz_path = os.path.join(directory, frame_base + ".npz")
    png_path = os.path.join(directory, frame_base + ".png")
    x = onp.asarray(asnumpy(grid.x))
    v, f_plot = reconstruct_hermite_distribution(grid, f)
    v = onp.asarray(asnumpy(v))
    f_host = onp.asarray(asnumpy(f_plot))

    onp.savez_compressed(npz_path, x=x, v=v, f=f_host, time=float(time),
                         step=int(step))

    fig, ax = plt.subplots(figsize=(3.25, 2.35), constrained_layout=True)
    image = ax.pcolormesh(x, v, f_host.T, shading="auto", cmap=cmap,
                          rasterized=True)
    ax.set_xlabel("x")
    ax.set_ylabel("v")
    ax.set_title(r"Phase-space $f(x,v)$", pad=3.0)
    ax.text(
        0.98,
        0.98,
        rf"$t={time:.2f}$",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=8.0,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75,
              "pad": 1.5},
    )
    fig.colorbar(image, ax=ax, fraction=0.048, pad=0.018, label="f")
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    return npz_path, png_path


def write_final_state(path: str, payload: dict) -> None:
    final_state = payload["final_state"]
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    onp.savez_compressed(
        path,
        x=onp.asarray(final_state["x"]),
        v=onp.asarray(final_state["v"]),
        full_rk4=onp.asarray(final_state["full_rk4"]),
        pure_prediction=onp.asarray(final_state["pure_prediction"]),
        rk4_galerkin=onp.asarray(final_state["rk4_galerkin"]),
    )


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
            key: onp.asarray(value).tolist()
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


def method_record(grid, time: float, f) -> MethodRecord:
    efield, _charge = poisson_field(grid, f)
    return MethodRecord(
        time=float(time),
        electric_l2=l2_norm_x(grid, efield),
        mass=mass(grid, f),
        momentum=momentum(grid, f),
        total_energy=total_energy(grid, f, efield),
        min_f=to_scalar(np.min(f)),
    )


def comparison_record(grid, time: float, full_f, galerkin_f) -> ComparisonRecord:
    full_e, _ = poisson_field(grid, full_f)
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

    full_f = initial_distribution(grid, args.alpha)
    cubic_f = np.array(full_f, copy=True)
    galerkin_f = np.array(full_f, copy=True)
    memory = GalerkinMemory()
    cubic_field_history: list[tuple[float, object]] = []
    cubic_charge_history: list[tuple[float, object]] = []
    cubic_rhs_history: list[object] = []
    galerkin_field_history: list[tuple[float, object]] = []
    galerkin_charge_history: list[tuple[float, object]] = []
    galerkin_rhs_history: list[object] = []

    efield, charge = poisson_field(grid, galerkin_f)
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
    full_field_solves = 0
    cubic_field_solves = 1
    galerkin_field_solves = 1
    phase_frames = []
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
    store_phase_frames = bool(getattr(args, "gif", None))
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
        checkpoint_handle.write("frame,step,time,npz,png\n")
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
            full_records.append(method_record(grid, time, full_f))
            cubic_records.append(method_record(grid, time, cubic_f))
            galerkin_records.append(method_record(grid, time, galerkin_f))
            cubic_comparison_records.append(
                comparison_record(grid, time, full_f, cubic_f))
            galerkin_comparison_records.append(
                comparison_record(grid, time, full_f, galerkin_f))
            if store_field_snapshots:
                full_e, _ = poisson_field(grid, full_f)
                cubic_e, _ = poisson_field(grid, cubic_f)
                galerkin_e, _ = poisson_field(grid, galerkin_f)
                full_e_host = onp.asarray(asnumpy(full_e)).copy()
                cubic_e_host = onp.asarray(asnumpy(cubic_e)).copy()
                galerkin_e_host = onp.asarray(asnumpy(galerkin_e)).copy()
                field_snapshot_times.append(float(time))
                field_snapshots["full_rk4"].append(full_e_host)
                field_snapshots["pure_prediction"].append(cubic_e_host)
                field_snapshots["rk4_galerkin"].append(galerkin_e_host)
                field_snapshots["pure_prediction_error"].append(
                    cubic_e_host - full_e_host)
                field_snapshots["rk4_galerkin_error"].append(
                    galerkin_e_host - full_e_host)
                field_snapshots["galerkin_correction"].append(
                    galerkin_e_host - cubic_e_host)
            if store_phase_frames:
                phase_frames.append({
                    "time": float(time),
                    "rk4_galerkin": onp.asarray(galerkin_f).copy(),
                })
        if step in checkpoint_step_set and getattr(args, "checkpoint_dir", None):
            npz_path, png_path = write_checkpoint_frame(
                args.checkpoint_dir,
                checkpoint_frame_index,
                step,
                time,
                grid,
                galerkin_f,
                cmap=getattr(args, "checkpoint_cmap", "cividis"),
            )
            if checkpoint_handle is not None:
                checkpoint_handle.write(
                    f"{checkpoint_frame_index},{step},{time:.16e},{npz_path},{png_path}\n"
                )
                checkpoint_handle.flush()
            print(
                f"checkpoint frame={checkpoint_frame_index} step={step} "
                f"time={time:.6g} png={png_path}",
                flush=True,
            )
            checkpoint_frame_index += 1
        if step == steps:
            break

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
            "dt": args.dt,
            "tfinal": args.tfinal,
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
        "final_state": {
            "x": onp.asarray(asnumpy(grid.x)),
            "v": onp.asarray(asnumpy(grid.v)),
            "full_rk4": onp.asarray(asnumpy(full_f)),
            "pure_prediction": onp.asarray(asnumpy(cubic_f)),
            "rk4_galerkin": onp.asarray(asnumpy(galerkin_f)),
        },
    }
    if store_phase_frames:
        payload["phase_frames"] = {
            "x": onp.asarray(grid.x),
            "v": onp.asarray(grid.v),
            "frames": phase_frames,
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


def write_plot(path: str, payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    full = payload["full_rk4"]
    cubic = payload["pure_prediction"]
    galerkin = payload["rk4_galerkin"]
    cubic_comparison = payload["pure_prediction_comparison"]
    galerkin_comparison = payload["rk4_galerkin_comparison"]
    times = onp.asarray([item["time"] for item in full])
    full_e = onp.asarray([item["electric_l2"] for item in full])
    cubic_e = onp.asarray([item["electric_l2"] for item in cubic])
    galerkin_e = onp.asarray([item["electric_l2"] for item in galerkin])
    cubic_rel_f = onp.asarray([item["rel_f"] for item in cubic_comparison])
    cubic_rel_e = onp.asarray([item["rel_efield"] for item in cubic_comparison])
    galerkin_rel_f = onp.asarray(
        [item["rel_f"] for item in galerkin_comparison])
    galerkin_rel_e = onp.asarray(
        [item["rel_efield"] for item in galerkin_comparison])
    energy0_full = full[0]["total_energy"]
    energy0_cubic = cubic[0]["total_energy"]
    energy0_gal = galerkin[0]["total_energy"]
    full_energy = onp.asarray([
        abs(item["total_energy"] - energy0_full) for item in full
    ])
    cubic_energy = onp.asarray([
        abs(item["total_energy"] - energy0_cubic) for item in cubic
    ])
    gal_energy = onp.asarray([
        abs(item["total_energy"] - energy0_gal) for item in galerkin
    ])

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), constrained_layout=True)
    axes[0, 0].semilogy(times, onp.maximum(full_e, 1.0e-300),
                        label="full RK4")
    axes[0, 0].semilogy(times, onp.maximum(cubic_e, 1.0e-300),
                        ":",
                        label="pure prediction")
    axes[0, 0].semilogy(times, onp.maximum(galerkin_e, 1.0e-300),
                        "--",
                        label="RK4-Galerkin")
    axes[0, 0].set_title("Electric field L2")
    axes[0, 0].set_xlabel("time")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].semilogy(times,
                        onp.maximum(cubic_rel_f, 1.0e-300),
                        ":",
                        label=r"prediction $f$")
    axes[0, 1].semilogy(times,
                        onp.maximum(cubic_rel_e, 1.0e-300),
                        ":",
                        label=r"prediction $E$")
    axes[0, 1].semilogy(times,
                        onp.maximum(galerkin_rel_f, 1.0e-300),
                        "--",
                        label=r"Galerkin $f$")
    axes[0, 1].semilogy(times,
                        onp.maximum(galerkin_rel_e, 1.0e-300),
                        "--",
                        label=r"Galerkin $E$")
    axes[0, 1].set_title("Error vs full RK4")
    axes[0, 1].set_xlabel("time")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].set_ylim(1.0e-12, 1.0e-3)

    final_state = payload["final_state"]
    x = onp.asarray(final_state["x"])
    final_f = onp.asarray(final_state["rk4_galerkin"])
    if payload["config"].get("velocity_space") == "hermite":
        grid = make_grid(
            payload["config"]["nx"],
            payload["config"]["nv"],
            payload["config"]["k_wave"],
            payload["config"]["vmax"],
            "hermite",
        )
        v, final_f = reconstruct_hermite_distribution(grid, final_f)
        v = onp.asarray(asnumpy(v))
        final_f = onp.asarray(asnumpy(final_f))
    else:
        v = onp.asarray(final_state["v"])
    image = axes[1, 0].pcolormesh(x,
                                  v,
                                  final_f.T,
                                  shading="auto",
                                  cmap="viridis")
    axes[1, 0].set_title(r"Final phase-space $f(x,v)$, RK4-Galerkin")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("v")
    fig.colorbar(image, ax=axes[1, 0], label="f")

    axes[1, 1].semilogy(times, onp.maximum(full_energy, 1.0e-300),
                        label="full energy")
    axes[1, 1].semilogy(times, onp.maximum(cubic_energy, 1.0e-300),
                        ":",
                        label="prediction energy")
    axes[1, 1].semilogy(times, onp.maximum(gal_energy, 1.0e-300),
                        "--",
                        label="Galerkin energy")
    axes[1, 1].set_title("Energy drift")
    axes[1, 1].set_xlabel("time")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].set_ylim(1.0e-12, 1.0e-3)

    config = payload["config"]
    fig.suptitle(
        "Strong nonlinear Landau damping: prediction vs Galerkin\n"
        + rf"$\alpha={config['alpha']}$, $k={config['k_wave']}$, "
        + rf"$N_x={config['nx']}$, $N_v={config['nv']}$, "
        + rf"$\Delta t={config['dt']}$",
        fontsize=13,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_animation(path: str, payload: dict, fps: int) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    full = payload["full_rk4"]
    cubic = payload["pure_prediction"]
    galerkin = payload["rk4_galerkin"]
    cubic_comparison = payload["pure_prediction_comparison"]
    galerkin_comparison = payload["rk4_galerkin_comparison"]
    phase_frames = payload.get("phase_frames")
    if not phase_frames:
        raise ValueError("phase-space frames were not recorded")

    times = onp.asarray([item["time"] for item in full])
    full_e = onp.asarray([item["electric_l2"] for item in full])
    cubic_e = onp.asarray([item["electric_l2"] for item in cubic])
    galerkin_e = onp.asarray([item["electric_l2"] for item in galerkin])
    cubic_rel_f = onp.asarray([item["rel_f"] for item in cubic_comparison])
    cubic_rel_e = onp.asarray([item["rel_efield"] for item in cubic_comparison])
    galerkin_rel_f = onp.asarray(
        [item["rel_f"] for item in galerkin_comparison])
    galerkin_rel_e = onp.asarray(
        [item["rel_efield"] for item in galerkin_comparison])
    energy0_full = full[0]["total_energy"]
    energy0_cubic = cubic[0]["total_energy"]
    energy0_gal = galerkin[0]["total_energy"]
    full_energy = onp.asarray([
        abs(item["total_energy"] - energy0_full) for item in full
    ])
    cubic_energy = onp.asarray([
        abs(item["total_energy"] - energy0_cubic) for item in cubic
    ])
    gal_energy = onp.asarray([
        abs(item["total_energy"] - energy0_gal) for item in galerkin
    ])

    x = onp.asarray(phase_frames["x"])
    v = onp.asarray(phase_frames["v"])
    frames = phase_frames["frames"]
    if payload["config"].get("velocity_space") == "hermite":
        grid = make_grid(
            payload["config"]["nx"],
            payload["config"]["nv"],
            payload["config"]["k_wave"],
            payload["config"]["vmax"],
            "hermite",
        )
        frame_values = []
        for item in frames:
            v_plot, f_plot = reconstruct_hermite_distribution(
                grid, onp.asarray(item["rk4_galerkin"]))
            frame_values.append(onp.asarray(asnumpy(f_plot)))
        v = onp.asarray(asnumpy(v_plot))
    else:
        frame_values = [onp.asarray(item["rk4_galerkin"]) for item in frames]
    vmin = min(float(onp.min(value)) for value in frame_values)
    vmax = max(float(onp.max(value)) for value in frame_values)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), constrained_layout=True)
    axes[0, 0].semilogy(times, onp.maximum(full_e, 1.0e-300),
                        label="full RK4")
    axes[0, 0].semilogy(times, onp.maximum(cubic_e, 1.0e-300),
                        ":",
                        label="pure prediction")
    axes[0, 0].semilogy(times, onp.maximum(galerkin_e, 1.0e-300),
                        "--",
                        label="RK4-Galerkin")
    axes[0, 0].set_title("Electric field L2")
    axes[0, 0].set_xlabel("time")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].semilogy(times,
                        onp.maximum(cubic_rel_f, 1.0e-300),
                        ":",
                        label=r"prediction $f$")
    axes[0, 1].semilogy(times,
                        onp.maximum(cubic_rel_e, 1.0e-300),
                        ":",
                        label=r"prediction $E$")
    axes[0, 1].semilogy(times,
                        onp.maximum(galerkin_rel_f, 1.0e-300),
                        "--",
                        label=r"Galerkin $f$")
    axes[0, 1].semilogy(times,
                        onp.maximum(galerkin_rel_e, 1.0e-300),
                        "--",
                        label=r"Galerkin $E$")
    axes[0, 1].set_title("Error vs full RK4")
    axes[0, 1].set_xlabel("time")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].set_ylim(1.0e-12, 1.0e-3)

    image = axes[1, 0].imshow(frame_values[0].T,
                              origin="lower",
                              aspect="auto",
                              extent=(x[0], x[-1], v[0], v[-1]),
                              cmap="viridis",
                              vmin=vmin,
                              vmax=vmax,
                              animated=True)
    axes[1, 0].set_title(r"Phase-space $f(x,v)$, RK4-Galerkin")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("v")
    fig.colorbar(image, ax=axes[1, 0], label="f")

    axes[1, 1].semilogy(times, onp.maximum(full_energy, 1.0e-300),
                        label="full energy")
    axes[1, 1].semilogy(times, onp.maximum(cubic_energy, 1.0e-300),
                        ":",
                        label="prediction energy")
    axes[1, 1].semilogy(times, onp.maximum(gal_energy, 1.0e-300),
                        "--",
                        label="Galerkin energy")
    axes[1, 1].set_title("Energy drift")
    axes[1, 1].set_xlabel("time")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].set_ylim(1.0e-12, 1.0e-3)

    time_lines = [
        axes[0, 0].axvline(times[0], color="red", linestyle="--", linewidth=1.2),
        axes[0, 1].axvline(times[0], color="red", linestyle="--", linewidth=1.2),
        axes[1, 1].axvline(times[0], color="red", linestyle="--", linewidth=1.2),
    ]
    time_text = axes[1, 0].text(0.02,
                                0.96,
                                "",
                                transform=axes[1, 0].transAxes,
                                color="white",
                                ha="left",
                                va="top",
                                bbox={
                                    "facecolor": "black",
                                    "alpha": 0.45,
                                    "edgecolor": "none",
                                    "pad": 2.5,
                                })

    config = payload["config"]
    fig.suptitle(
        "Strong nonlinear Landau damping: prediction vs Galerkin\n"
        + rf"$\alpha={config['alpha']}$, $k={config['k_wave']}$, "
        + rf"$N_x={config['nx']}$, $N_v={config['nv']}$, "
        + rf"$\Delta t={config['dt']}$",
        fontsize=13,
    )

    def update(frame_index: int):
        frame_time = frames[frame_index]["time"]
        image.set_data(frame_values[frame_index].T)
        for line in time_lines:
            line.set_xdata([frame_time, frame_time])
        time_text.set_text(f"t = {frame_time:.3f}")
        return [image, time_text, *time_lines]

    animation = FuncAnimation(fig,
                              update,
                              frames=len(frames),
                              interval=1000 / max(fps, 1),
                              blit=False)
    animation.save(path, writer=PillowWriter(fps=max(fps, 1)), dpi=140)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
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
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "strong_landau_prediction_galerkin_compare.png",
    )
    parser.add_argument(
        "--gif",
        default=None,
        help="Optional animated GIF path. Records phase-space snapshots.",
    )
    parser.add_argument("--gif-fps", type=int, default=12)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--progress-output", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-count", type=int, default=0)
    parser.add_argument("--checkpoint-cmap", default="cividis")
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
    args = build_parser().parse_args()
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
    write_plot(args.plot, payload)
    if args.gif:
        write_animation(args.gif, payload, args.gif_fps)
    print(args.output)
    print(state_output)
    if field_snapshot_output is not None:
        print(field_snapshot_output)
    print(args.plot)
    if args.gif:
        print(args.gif)
    config = payload["config"]
    prediction_last = payload["pure_prediction_comparison"][-1]
    galerkin_last = payload["rk4_galerkin_comparison"][-1]
    print(f"actual_memory_rank={config['actual_memory_rank']}")
    print(f"field_solves full={config['full_field_solves']} "
          f"prediction={config['cubic_field_solves']} "
          f"galerkin={config['galerkin_field_solves']}")
    print(f"prediction final rel_f={prediction_last['rel_f']:.6e} "
          f"rel_E={prediction_last['rel_efield']:.6e}")
    print(f"galerkin   final rel_f={galerkin_last['rel_f']:.6e} "
          f"rel_E={galerkin_last['rel_efield']:.6e}")
    print(f"prediction final |dmass|={prediction_last['abs_mass_difference']:.6e} "
          f"|denergy|={prediction_last['abs_energy_difference']:.6e}")
    print(f"galerkin   final |dmass|={galerkin_last['abs_mass_difference']:.6e} "
          f"|denergy|={galerkin_last['abs_energy_difference']:.6e}")


if __name__ == "__main__":
    main()
