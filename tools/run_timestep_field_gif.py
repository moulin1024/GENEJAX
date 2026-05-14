"""Run Vlasov initialization, timestep, and write sampled field plots."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any


def _ensure_mpl_cache() -> None:
    cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))


_ensure_mpl_cache()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from vlasov.initialization import initialize_runtime_jax, load_config
from vlasov.initialization.output import load_device_restart_h5
from vlasov.timestep.timestep import (
    CpuFieldEquationSolver,
    StepDiagnostics,
    _diagnostics,
    _load_timestep_config,
    _to_jax_state,
    _timestep_dt,
    build_runtime_context,
    rk4_step,
    step_finish,
)


def _inner_mask_grid(mesh: Any) -> np.ndarray:
    mask = np.zeros(mesh.rr.shape, dtype=bool)
    inner_points = np.asarray(mesh.inner_points, dtype=np.int64)
    mask[
        np.asarray(mesh.point_i, dtype=np.int64)[inner_points],
        np.asarray(mesh.point_j, dtype=np.int64)[inner_points],
    ] = True
    return mask


def _field_to_grid(mesh: Any, values: np.ndarray) -> np.ndarray:
    grid = np.full(mesh.rr.shape, np.nan, dtype=np.float64)
    grid[np.asarray(mesh.point_i, dtype=np.int64), np.asarray(mesh.point_j, dtype=np.int64)] = values
    return np.where(_inner_mask_grid(mesh), grid, np.nan)


def _sample_field(mesh: Any, field: Any, *, phi_index: int) -> np.ndarray:
    values = np.asarray(jax.device_get(field))[int(phi_index)]
    return _field_to_grid(mesh, values)


def _write_samples_h5(
    path: Path,
    *,
    samples: list[np.ndarray],
    sample_steps: list[int],
    sample_times: list[float],
    diagnostics: list[StepDiagnostics],
    field_name: str,
    error_metrics: list[dict[str, float]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.vlasov.timestep_field_samples.v1"
        h5.attrs["field_name"] = field_name
        h5.create_dataset("sample_steps", data=np.asarray(sample_steps, dtype=np.int64))
        h5.create_dataset("sample_times", data=np.asarray(sample_times, dtype=np.float64))
        h5.create_dataset("field_samples", data=np.asarray(samples, dtype=np.float64), compression="gzip")
        if error_metrics:
            h5.create_dataset(
                "inner_error_max_abs",
                data=np.asarray([item["max_abs"] for item in error_metrics], dtype=np.float64),
            )
            h5.create_dataset(
                "inner_error_rms",
                data=np.asarray([item["rms"] for item in error_metrics], dtype=np.float64),
            )
            h5.create_dataset(
                "inner_error_rel_l2",
                data=np.asarray([item["rel_l2"] for item in error_metrics], dtype=np.float64),
            )
        h5.create_dataset("diagnostics_json", data=str([asdict(d) for d in diagnostics]))


def _write_gif(path: Path, samples: list[np.ndarray], sample_steps: list[int], *, field_name: str, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stack = np.asarray(samples, dtype=np.float64)
    finite = np.isfinite(stack)
    if not np.any(finite):
        raise ValueError("field samples contain no finite values")
    vmax = float(np.nanmax(np.abs(stack[finite])))
    if vmax == 0.0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(6.0, 5.0), constrained_layout=True)
    image = ax.imshow(
        stack[0].T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
    )
    title = ax.set_title(f"{field_name}, step {sample_steps[0]}")
    ax.set_xlabel("R index")
    ax.set_ylabel("Z index")
    fig.colorbar(image, ax=ax, label=field_name)

    def update(frame: int):
        image.set_data(stack[frame].T)
        title.set_text(f"{field_name}, step {sample_steps[frame]}")
        return image, title

    animation = FuncAnimation(fig, update, frames=len(samples), blit=False)
    animation.save(path, writer=PillowWriter(fps=float(fps)))
    plt.close(fig)


def _write_png(path: Path, sample: np.ndarray, *, step: int, field_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    finite = np.isfinite(sample)
    if not np.any(finite):
        raise ValueError("field sample contains no finite values")
    vmax = float(np.nanmax(np.abs(sample[finite])))
    if vmax == 0.0:
        vmax = 1.0
    fig, ax = plt.subplots(figsize=(6.0, 5.0), constrained_layout=True)
    image = ax.imshow(
        sample.T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_title(f"{field_name}, step {step}")
    ax.set_xlabel("R index")
    ax.set_ylabel("Z index")
    fig.colorbar(image, ax=ax, label=field_name)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _load_exact_metadata(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with h5py.File(path, "r") as h5:
        if "metadata_json" not in h5:
            return {}
        raw = h5["metadata_json"][()]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(str(raw))


def _circular_mms_exact_grid(
    mesh: Any,
    *,
    time_value: float,
    phi_value: float,
    field_name: str,
    metadata: dict[str, Any],
) -> np.ndarray:
    if field_name not in ("phi", "apar", "epar", "bpar"):
        raise ValueError("circular MMS exact output supports phi, apar, bpar, and epar")
    r0 = float(metadata.get("r0", 1.0))
    rho_sep = float(metadata.get("rho_sep", 0.5))
    rhomin = float(metadata.get("rho_min", metadata.get("rho_min_normalized", 0.35))) * rho_sep
    rhomax = float(metadata.get("rho_max", metadata.get("rho_max_normalized", 0.75))) * rho_sep
    nrad = int(metadata.get("nrad", 1))
    npol = int(metadata.get("npol", 1))
    ntor = int(metadata.get("ntor", 1))
    omega = float(metadata.get("omega", 1.0))
    phi_amp = float(metadata.get("phi_amp", 1.0))
    apar_amp = float(metadata.get("apar_amp", 0.35))
    bpar_amp = float(metadata.get("bpar_amp", 0.1))
    apar_phase = float(metadata.get("apar_phase", 0.35))
    phi_phase = float(metadata.get("phi_phase", 0.0))
    bpar_phase = float(metadata.get("bpar_phase", 0.7))
    m_pol = float(metadata.get("m_pol", 2))
    n_tor = float(metadata.get("n_tor", 1))
    ballooning_amp = float(metadata.get("ballooning_amp", 0.45))
    ballooning_theta0 = float(metadata.get("ballooning_theta0", 0.0))
    harmonic_amp = float(metadata.get("harmonic_amp", 0.25))
    harmonic_phase = float(metadata.get("harmonic_phase", 0.6))

    from vlasov.timestep.mms.sympy_circular import circular_mms_callables

    expr = circular_mms_callables()
    args = (
        jnp.asarray(mesh.rr, dtype=jnp.float64),
        jnp.asarray(mesh.zz, dtype=jnp.float64),
        jnp.asarray(float(phi_value), dtype=jnp.float64),
        jnp.asarray(float(time_value), dtype=jnp.float64),
        r0,
        rhomin,
        rhomax,
        float(nrad),
        float(npol),
        float(ntor),
        omega,
        phi_amp,
        apar_amp,
        bpar_amp,
        apar_phase,
        m_pol,
        n_tor,
        ballooning_amp,
        ballooning_theta0,
        harmonic_amp,
        harmonic_phase,
        phi_phase,
        bpar_phase,
    )
    if field_name == "bpar":
        exact = np.asarray(expr["bpar"](*args), dtype=np.float64)
    elif field_name == "epar":
        exact = np.asarray(expr["epar"](*args), dtype=np.float64)
    elif field_name == "apar":
        exact = np.asarray(expr["apar"](*args), dtype=np.float64)
    else:
        exact = np.asarray(expr["phi"](*args), dtype=np.float64)
    return np.where(_inner_mask_grid(mesh), exact, np.nan)


def _write_three_panel_png(
    path: Path,
    numerical: np.ndarray,
    exact: np.ndarray,
    *,
    step: int,
    time_value: float,
    field_name: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    error = numerical - exact
    finite_main = np.isfinite(numerical) | np.isfinite(exact)
    finite_err = np.isfinite(error)
    if not np.any(finite_main):
        raise ValueError("field sample contains no finite values")
    vmax = float(np.nanmax(np.abs(np.stack((np.nan_to_num(numerical), np.nan_to_num(exact))))))
    if vmax == 0.0:
        vmax = 1.0
    err_vmax = float(np.nanmax(np.abs(error[finite_err]))) if np.any(finite_err) else 1.0
    if err_vmax == 0.0:
        err_vmax = np.finfo(np.float64).eps

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    panels = (
        ("Numerical", numerical, -vmax, vmax),
        ("Analytical", exact, -vmax, vmax),
        ("Error", error, -err_vmax, err_vmax),
    )
    for ax, (title, values, vmin, vmax_i) in zip(axes, panels, strict=True):
        image = ax.imshow(
            values.T,
            origin="lower",
            cmap="RdBu_r",
            vmin=vmin,
            vmax=vmax_i,
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("R index")
        ax.set_ylabel("Z index")
        fig.colorbar(image, ax=ax, shrink=0.82)
    metrics = _inner_error_metrics(numerical, exact)
    fig.suptitle(
        f"{field_name}, step {step}, t={time_value:.6e}, "
        f"inner err max={metrics['max_abs']:.3e}, rms={metrics['rms']:.3e}"
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _inner_error_metrics(numerical: np.ndarray, exact: np.ndarray) -> dict[str, float]:
    error = numerical - exact
    finite = np.isfinite(error)
    if not np.any(finite):
        return {"max_abs": float("nan"), "rms": float("nan"), "rel_l2": float("nan")}
    err_values = error[finite]
    exact_values = exact[finite]
    err_norm = float(np.linalg.norm(err_values))
    exact_norm = float(np.linalg.norm(exact_values))
    return {
        "max_abs": float(np.max(np.abs(err_values))),
        "rms": float(np.sqrt(np.mean(err_values * err_values))),
        "rel_l2": err_norm / exact_norm if exact_norm > 0.0 else float("nan"),
    }


def _write_frame_if_requested(
    args: argparse.Namespace,
    sample: np.ndarray,
    *,
    step: int,
    time_value: float,
    init: Any,
    exact_metadata: dict[str, Any],
) -> tuple[Path | None, dict[str, float] | None]:
    if args.exact == "circular-mms":
        phi_value = float(np.asarray(init.phi_grid.phi)[int(args.phi_index)])
        exact = _circular_mms_exact_grid(
            init.mesh,
            time_value=time_value,
            phi_value=phi_value,
            field_name=args.field,
            metadata=exact_metadata,
        )
        metrics = _inner_error_metrics(sample, exact)
        if args.frames_dir is None:
            return None, metrics
        frame = args.frames_dir / f"{args.field}_step_{step:06d}.png"
        _write_three_panel_png(frame, sample, exact, step=step, time_value=time_value, field_name=args.field)
        return frame, metrics
    if args.frames_dir is None:
        return None, None
    frame = args.frames_dir / f"{args.field}_step_{step:06d}.png"
    _write_png(frame, sample, step=step, field_name=args.field)
    return frame, None


def _select_field(state: Any, name: str) -> Any:
    if name == "phi":
        return state.electrostatic_potential
    if name == "apar":
        return state.parallel_vector_potential
    if name == "bpar":
        return state.parallel_magnetic_perturbation
    if name == "epar":
        return state.parallel_electric_field
    raise ValueError("--field must be one of: phi, apar, bpar, epar")


def run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    step_config = _load_timestep_config(
        __import__("json").loads(args.config.read_text(encoding="utf-8")),
        base=args.config.parent,
    )
    step_config = type(step_config)(
        n_steps=int(args.n_steps),
        output_h5=step_config.output_h5,
        field_solve=step_config.field_solve,
        boundary_condition=step_config.boundary_condition,
        mms=step_config.mms,
    )

    t0 = time.perf_counter()
    init = load_device_restart_h5(args.restart, config) if args.restart is not None else initialize_runtime_jax(config)
    exact_metadata = _load_exact_metadata(args.exact_h5)
    state = _to_jax_state(init)
    initial = state
    context = build_runtime_context(init, step_config.boundary_condition)
    solver = CpuFieldEquationSolver(init, step_config.field_solve)
    solver.mms = step_config.mms
    if step_config.mms.enabled:
        from vlasov.timestep.mms import circular_exact_state

        vp_weights = init.vp_weights if getattr(init, "vp_weights", None) is not None else init.velocity_grid.vp_weights
        mu_weights = init.mu_weights if getattr(init, "mu_weights", None) is not None else init.velocity_grid.mu_weights
        state = circular_exact_state(init, type(state), step_config.mms, 0.0, jnp.asarray(vp_weights), jnp.asarray(mu_weights))
        initial = state

    state, field_time = step_finish(state, initial, context, solver, init, t=0.0)
    diagnostics: list[StepDiagnostics] = [_diagnostics(0, 0.0, _timestep_dt(init), state, field_time)]
    samples = [_sample_field(init.mesh, _select_field(state, args.field), phi_index=args.phi_index)]
    sample_steps = [0]
    sample_times = [0.0]
    error_metrics: list[dict[str, float]] = []
    frame_path, metrics = _write_frame_if_requested(
        args,
        samples[-1],
        step=0,
        time_value=0.0,
        init=init,
        exact_metadata=exact_metadata,
    )
    if metrics is not None:
        error_metrics.append(metrics)

    print("End-to-end Vlasov field GIF run")
    print(f"  backend: {jax.default_backend()}")
    print(f"  devices: {', '.join(str(device) for device in jax.devices())}")
    print(f"  steps: {args.n_steps}")
    print(f"  sample interval: {args.sample_interval}")
    print(f"  field: {args.field}")
    if args.restart is not None:
        print(f"  restart: {args.restart}")
    if args.exact != "none":
        print(f"  exact solution: {args.exact}")
    print(f"  dt: {_timestep_dt(init):.6g}")
    print(f"  initial field solve: {field_time:.3f} s")
    if frame_path is not None:
        if metrics is not None:
            print(
                f"  sample step {0:5d}: t={0.0:.6e}, "
                f"inner err max={metrics['max_abs']:.3e}, rms={metrics['rms']:.3e}, "
                f"rel_l2={metrics['rel_l2']:.3e}, frame={frame_path}",
                flush=True,
            )
        else:
            print(f"  sample step {0:5d}: t={0.0:.6e}, frame={frame_path}", flush=True)

    for step in range(1, int(args.n_steps) + 1):
        step_t0 = time.perf_counter()
        state, field_time = rk4_step(state, init, context, solver, t=(step - 1) * _timestep_dt(init))
        elapsed = time.perf_counter() - step_t0
        diagnostics.append(_diagnostics(step, step * _timestep_dt(init), _timestep_dt(init), state, field_time))
        if step % int(args.sample_interval) == 0 or step == int(args.n_steps):
            samples.append(_sample_field(init.mesh, _select_field(state, args.field), phi_index=args.phi_index))
            sample_steps.append(step)
            sample_times.append(step * _timestep_dt(init))
            frame_path, metrics = _write_frame_if_requested(
                args,
                samples[-1],
                step=step,
                time_value=sample_times[-1],
                init=init,
                exact_metadata=exact_metadata,
            )
            if metrics is not None:
                error_metrics.append(metrics)
            if frame_path is not None:
                if metrics is not None:
                    print(
                        f"  sample step {step:5d}: t={sample_times[-1]:.6e}, "
                        f"inner err max={metrics['max_abs']:.3e}, rms={metrics['rms']:.3e}, "
                        f"rel_l2={metrics['rel_l2']:.3e}, frame={frame_path}",
                        flush=True,
                    )
                else:
                    print(
                        f"  sample step {step:5d}: t={sample_times[-1]:.6e}, frame={frame_path}",
                        flush=True,
                    )
        print(f"  step {step:5d}/{args.n_steps}: {elapsed:.3f} s, field solve {field_time:.3f} s", flush=True)

    _write_samples_h5(
        args.samples_h5,
        samples=samples,
        sample_steps=sample_steps,
        sample_times=sample_times,
        diagnostics=diagnostics,
        field_name=args.field,
        error_metrics=error_metrics,
    )
    print(f"  samples: {args.samples_h5}")
    if args.frames_dir is not None:
        print(f"  frames: {args.frames_dir}")
    if not args.no_gif:
        _write_gif(args.gif, samples, sample_steps, field_name=args.field, fps=args.fps)
        print(f"  gif: {args.gif}")
    else:
        print("  gif: disabled")
    print(f"  total time: {time.perf_counter() - t0:.3f} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("case/tcv-21/vlasov_config.json"))
    parser.add_argument("--n-steps", type=int, default=100)
    parser.add_argument("--restart", type=Path, default=None, help="Load a device-runtime restart instead of running initialization.")
    parser.add_argument("--sample-interval", type=int, default=10)
    parser.add_argument("--field", choices=("phi", "apar", "bpar", "epar"), default="phi")
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--gif", type=Path, default=Path("case/tcv-21/field_phi.gif"))
    parser.add_argument("--no-gif", action="store_true", help="Do not write an animated GIF.")
    parser.add_argument("--frames-dir", type=Path, default=None, help="Write one PNG frame per sampled step.")
    parser.add_argument("--samples-h5", type=Path, default=Path("case/tcv-21/field_phi_samples.h5"))
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument(
        "--exact",
        choices=("none", "circular-mms"),
        default="none",
        help="Write sampled PNGs as numerical/exact/error panels for a known manufactured solution.",
    )
    parser.add_argument(
        "--exact-h5",
        type=Path,
        default=None,
        help="Optional exact-solution metadata HDF5, e.g. case/circular-mms/circular_mms_exact.h5.",
    )
    args = parser.parse_args()
    if args.sample_interval <= 0:
        raise ValueError("--sample-interval must be positive")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
