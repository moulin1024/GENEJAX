"""Run Vlasov initialization, timestep, and write a sampled field GIF."""

from __future__ import annotations

import argparse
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
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from vlasov.initialization import initialize_runtime_jax, load_config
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


def _field_to_grid(mesh: Any, values: np.ndarray) -> np.ndarray:
    grid = np.full(mesh.rr.shape, np.nan, dtype=np.float64)
    grid[np.asarray(mesh.point_i, dtype=np.int64), np.asarray(mesh.point_j, dtype=np.int64)] = values
    return grid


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
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.vlasov.timestep_field_samples.v1"
        h5.attrs["field_name"] = field_name
        h5.create_dataset("sample_steps", data=np.asarray(sample_steps, dtype=np.int64))
        h5.create_dataset("sample_times", data=np.asarray(sample_times, dtype=np.float64))
        h5.create_dataset("field_samples", data=np.asarray(samples, dtype=np.float64), compression="gzip")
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
    )

    t0 = time.perf_counter()
    init = initialize_runtime_jax(config)
    state = _to_jax_state(init)
    initial = state
    context = build_runtime_context(init, step_config.boundary_condition)
    solver = CpuFieldEquationSolver(init, step_config.field_solve)

    state, field_time = step_finish(state, initial, context, solver, init)
    diagnostics: list[StepDiagnostics] = [_diagnostics(0, 0.0, _timestep_dt(init), state, field_time)]
    samples = [_sample_field(init.mesh, _select_field(state, args.field), phi_index=args.phi_index)]
    sample_steps = [0]
    sample_times = [0.0]

    print("End-to-end Vlasov field GIF run")
    print(f"  backend: {jax.default_backend()}")
    print(f"  devices: {', '.join(str(device) for device in jax.devices())}")
    print(f"  steps: {args.n_steps}")
    print(f"  sample interval: {args.sample_interval}")
    print(f"  field: {args.field}")
    print(f"  initial field solve: {field_time:.3f} s")

    for step in range(1, int(args.n_steps) + 1):
        step_t0 = time.perf_counter()
        state, field_time = rk4_step(state, init, context, solver)
        elapsed = time.perf_counter() - step_t0
        diagnostics.append(_diagnostics(step, step * _timestep_dt(init), _timestep_dt(init), state, field_time))
        if step % int(args.sample_interval) == 0 or step == int(args.n_steps):
            samples.append(_sample_field(init.mesh, _select_field(state, args.field), phi_index=args.phi_index))
            sample_steps.append(step)
            sample_times.append(step * _timestep_dt(init))
        print(f"  step {step:5d}/{args.n_steps}: {elapsed:.3f} s, field solve {field_time:.3f} s")

    _write_samples_h5(
        args.samples_h5,
        samples=samples,
        sample_steps=sample_steps,
        sample_times=sample_times,
        diagnostics=diagnostics,
        field_name=args.field,
    )
    _write_gif(args.gif, samples, sample_steps, field_name=args.field, fps=args.fps)
    print(f"  samples: {args.samples_h5}")
    print(f"  gif: {args.gif}")
    print(f"  total time: {time.perf_counter() - t0:.3f} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("case/tcv-21/vlasov_config.json"))
    parser.add_argument("--n-steps", type=int, default=100)
    parser.add_argument("--sample-interval", type=int, default=10)
    parser.add_argument("--field", choices=("phi", "apar", "bpar", "epar"), default="phi")
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--gif", type=Path, default=Path("case/tcv-21/field_phi.gif"))
    parser.add_argument("--samples-h5", type=Path, default=Path("case/tcv-21/field_phi_samples.h5"))
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()
    if args.sample_interval <= 0:
        raise ValueError("--sample-interval must be positive")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
