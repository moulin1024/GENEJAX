"""Time-reversal hotspot focusing for 1D1V Vlasov-Poisson.

The experiment prescribes a positive localized Maxwellian hotspot at a focus
time, integrates it backward under the self-consistent Vlasov-Poisson dynamics,
then releases that encoded initial state forward without forcing.  This probes
whether large apparent self-focusing is permitted by the resolved Hamiltonian
dynamics, and reports the Hermite-resolution cost.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as onp

from ...array_backend import asnumpy, np, set_backend, to_scalar
from .direct_bgk_storage import project_physical_to_hermite, trapezoid
from .frozen_spectrum import (
    Array,
    Grid,
    full_rk4_step,
    hermite_multiply_v,
    hermite_multiply_v2_moment,
    make_grid,
    make_streaming_factor,
    poisson_field,
    reconstruct_hermite_distribution,
)
from .storage_mvp import (
    electric_energy,
    mass,
    min_distribution_value,
    storage_tail_fractions,
    total_energy,
)


@dataclass
class FocusSample:
    time: float
    total_electric_energy: float
    max_e2: float
    max_local_energy: float
    max_local_excess_energy: float
    density_contrast: float
    temperature_contrast: float
    hotspot_x: float
    density_at_hotspot: float
    temperature_at_hotspot: float
    total_energy: float
    mass: float
    min_f: float
    high_k_fraction: float
    high_v_fraction: float


@dataclass
class FocusResult:
    focus_time: float
    initial_max_e2: float
    focus_max_e2: float
    max_e2_gain_to_initial: float
    initial_max_local_energy: float
    focus_max_local_energy: float
    max_local_energy_gain_to_initial: float
    initial_max_local_excess_energy: float
    focus_max_local_excess_energy: float
    max_local_excess_energy_gain_to_initial: float
    focus_density_contrast: float
    focus_temperature_contrast: float
    focus_hotspot_x: float
    focus_density: float
    focus_temperature: float
    target_relative_l2_error: float
    encoded_min_f: float
    trajectory_min_f: float
    encoded_high_v_fraction: float
    max_high_v_fraction: float
    max_energy_drift: float
    max_mass_drift: float
    samples: list[FocusSample]


def periodic_gaussian(theta: onp.ndarray, width: float) -> onp.ndarray:
    sigma = max(width, 1.0e-6)
    distance = onp.angle(onp.exp(1j * theta))
    return onp.exp(-0.5 * (distance / sigma) ** 2)


def target_hotspot_physical(x: onp.ndarray,
                            velocity: onp.ndarray,
                            *,
                            k_wave: float,
                            x0: float,
                            density_amp: float,
                            temperature_amp: float,
                            width: float,
                            flow_amp: float,
                            flow_width_factor: float) -> onp.ndarray:
    theta = k_wave * (x - x0)
    profile = periodic_gaussian(theta, width)
    density = 1.0 + max(density_amp, 0.0) * profile
    density /= float(onp.mean(density))
    temperature = 1.0 + max(temperature_amp, 0.0) * profile
    flow_width = max(width * flow_width_factor, 1.0e-6)
    flow_profile = periodic_gaussian(theta, flow_width)
    distance = onp.angle(onp.exp(1j * theta))
    flow = -flow_amp * distance / max(width, 1.0e-6) * flow_profile
    v = velocity[None, :]
    temp = temperature[:, None]
    physical = (
        density[:, None]
        * onp.exp(-0.5 * (v - flow[:, None]) ** 2 / temp)
        / onp.sqrt(2.0 * math.pi * temp)
    )
    physical /= float(onp.mean(trapezoid(physical, velocity, axis=1)))
    return physical


def target_hotspot_state(grid: Grid,
                         *,
                         density_amp: float,
                         temperature_amp: float,
                         width: float,
                         flow_amp: float,
                         flow_width_factor: float,
                         projection_velocity_points: int) -> Array:
    velocity = onp.linspace(
        -grid.vmax,
        grid.vmax,
        max(projection_velocity_points, 4 * grid.nv),
    )
    physical = target_hotspot_physical(
        onp.asarray(asnumpy(grid.x)),
        velocity,
        k_wave=grid.k_wave,
        x0=0.0,
        density_amp=density_amp,
        temperature_amp=temperature_amp,
        width=width,
        flow_amp=flow_amp,
        flow_width_factor=flow_width_factor,
    )
    return project_physical_to_hermite(grid, physical, velocity)


def local_moments(grid: Grid, f: Array) -> tuple[Array, Array, Array, Array, Array]:
    density = f[:, 0]
    current = hermite_multiply_v(grid, f)[:, 0]
    second = hermite_multiply_v2_moment(grid, f)
    safe_density = np.maximum(density, 1.0e-14)
    flow = current / safe_density
    temperature = second / safe_density - flow * flow
    return density, current, second, flow, temperature


def sample_state(grid: Grid, time: float, f: Array) -> FocusSample:
    efield, _charge = poisson_field(grid, f)
    density, _current, second, _flow, temperature = local_moments(grid, f)
    local_energy = 0.5 * efield * efield + 0.5 * second
    local_excess = 0.5 * efield * efield + 0.5 * (second - 1.0)
    hotspot_index = int(to_scalar(np.argmax(local_excess)))
    high_k, high_v = storage_tail_fractions(grid, f)
    density_min = to_scalar(np.min(density))
    density_max = to_scalar(np.max(density))
    temperature_mean = to_scalar(np.mean(temperature))
    temperature_max = to_scalar(np.max(temperature))
    return FocusSample(
        time=float(time),
        total_electric_energy=electric_energy(grid, efield),
        max_e2=float(to_scalar(np.max(efield * efield))),
        max_local_energy=float(to_scalar(np.max(local_energy))),
        max_local_excess_energy=float(to_scalar(np.max(local_excess))),
        density_contrast=float(
            density_max / max(density_min, 1.0e-300)
            if density_min > 0.0 else math.inf
        ),
        temperature_contrast=float(
            temperature_max / max(temperature_mean, 1.0e-300)
            if temperature_mean > 0.0 else math.inf
        ),
        hotspot_x=float(to_scalar(grid.x[hotspot_index])),
        density_at_hotspot=float(to_scalar(density[hotspot_index])),
        temperature_at_hotspot=float(to_scalar(temperature[hotspot_index])),
        total_energy=total_energy(grid, f, efield),
        mass=mass(grid, f),
        min_f=min_distribution_value(grid, f),
        high_k_fraction=float(high_k),
        high_v_fraction=float(high_v),
    )


def integrate(grid: Grid,
              streaming: object,
              f: Array,
              *,
              dt: float,
              steps: int,
              record_every: int,
              start_time: float,
              direction: float,
              record: bool) -> tuple[Array, list[FocusSample]]:
    samples: list[FocusSample] = []
    time = start_time
    signed_dt = direction * dt
    for step in range(steps + 1):
        if record and (step % record_every == 0 or step == steps):
            samples.append(sample_state(grid, time, f))
        if step == steps:
            break
        f = full_rk4_step(
            grid,
            time,
            f,
            signed_dt,
            time_integrator="integrating-factor",
            streaming=streaming,
        )
        time += signed_dt
    return f, samples


def relative_l2(grid: Grid, f: Array, g: Array) -> float:
    diff = f - g
    numerator = grid.dx * to_scalar(np.sum(diff * diff))
    denominator = grid.dx * to_scalar(np.sum(g * g))
    return math.sqrt(max(numerator, 0.0) / max(denominator, 1.0e-300))


def run_experiment(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax, "hermite")
    streaming = make_streaming_factor(
        grid,
        operator_cache_max_bytes=int(
            max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
        ),
    )
    steps = round(args.focus_time / args.dt)
    if abs(steps * args.dt - args.focus_time) > 1.0e-12:
        raise ValueError("focus_time must be an integer multiple of dt")

    target = target_hotspot_state(
        grid,
        density_amp=args.density_amp,
        temperature_amp=args.temperature_amp,
        width=args.width,
        flow_amp=args.flow_amp,
        flow_width_factor=args.flow_width_factor,
        projection_velocity_points=args.projection_velocity_points,
    )
    encoded, _backward_samples = integrate(
        grid,
        streaming,
        target,
        dt=args.dt,
        steps=steps,
        record_every=args.record_every,
        start_time=args.focus_time,
        direction=-1.0,
        record=False,
    )
    recovered, samples = integrate(
        grid,
        streaming,
        encoded,
        dt=args.dt,
        steps=steps,
        record_every=args.record_every,
        start_time=0.0,
        direction=1.0,
        record=True,
    )
    initial = samples[0]
    focus = samples[-1]
    return {
        "config": {
            "nx": args.nx,
            "nv": args.nv,
            "k_wave": args.k_wave,
            "vmax": args.vmax,
            "velocity_space": "hermite",
            "time_integrator": "integrating-factor",
            "streaming_operator_cache_mb": args.streaming_operator_cache_mb,
            "streaming_operator_cache_used_mb": (
                streaming.operator_cache_bytes / (1024 * 1024)
            ),
            "dt": args.dt,
            "focus_time": args.focus_time,
            "density_amp": args.density_amp,
            "temperature_amp": args.temperature_amp,
            "width": args.width,
            "flow_amp": args.flow_amp,
            "flow_width_factor": args.flow_width_factor,
            "projection_velocity_points": args.projection_velocity_points,
            "record_every": args.record_every,
            "local_excess": "0.5 E^2 + 0.5(<v^2 f> - 1)",
        },
        "result": asdict(FocusResult(
            focus_time=float(args.focus_time),
            initial_max_e2=float(initial.max_e2),
            focus_max_e2=float(focus.max_e2),
            max_e2_gain_to_initial=float(
                focus.max_e2 / max(initial.max_e2, 1.0e-300)
            ),
            initial_max_local_energy=float(initial.max_local_energy),
            focus_max_local_energy=float(focus.max_local_energy),
            max_local_energy_gain_to_initial=float(
                focus.max_local_energy / max(initial.max_local_energy, 1.0e-300)
            ),
            initial_max_local_excess_energy=float(initial.max_local_excess_energy),
            focus_max_local_excess_energy=float(focus.max_local_excess_energy),
            max_local_excess_energy_gain_to_initial=float(
                focus.max_local_excess_energy
                / max(abs(initial.max_local_excess_energy), 1.0e-300)
            ),
            focus_density_contrast=float(focus.density_contrast),
            focus_temperature_contrast=float(focus.temperature_contrast),
            focus_hotspot_x=float(focus.hotspot_x),
            focus_density=float(focus.density_at_hotspot),
            focus_temperature=float(focus.temperature_at_hotspot),
            target_relative_l2_error=relative_l2(grid, recovered, target),
            encoded_min_f=float(initial.min_f),
            trajectory_min_f=float(min(item.min_f for item in samples)),
            encoded_high_v_fraction=float(initial.high_v_fraction),
            max_high_v_fraction=float(max(item.high_v_fraction for item in samples)),
            max_energy_drift=float(
                max(abs(item.total_energy - initial.total_energy)
                    for item in samples)
            ),
            max_mass_drift=float(
                max(abs(item.mass - initial.mass) for item in samples)
            ),
            samples=samples,
        )),
    }


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def write_plot(path: str, payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    samples = payload["result"]["samples"]
    times = [sample["time"] for sample in samples]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), constrained_layout=True)
    axes[0].semilogy(
        times,
        onp.maximum([sample["max_local_excess_energy"] for sample in samples], 1e-300),
        label="max local excess",
    )
    axes[0].semilogy(
        times,
        onp.maximum([sample["max_e2"] for sample in samples], 1e-300),
        label="max E^2",
    )
    axes[0].set_title("Focusing trace")
    axes[0].set_xlabel("time")
    axes[0].grid(alpha=0.25, which="both")
    axes[0].legend()

    axes[1].plot(times, [sample["density_contrast"] for sample in samples], label="density")
    axes[1].plot(times, [sample["temperature_contrast"] for sample in samples], label="temperature")
    axes[1].set_title("Contrasts")
    axes[1].set_xlabel("time")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    axes[2].semilogy(
        times,
        onp.maximum([sample["high_v_fraction"] for sample in samples], 1e-300),
        label="Hermite tail",
    )
    axes[2].semilogy(
        times,
        onp.maximum([abs(sample["min_f"]) for sample in samples], 1e-300),
        label="abs(min f)",
    )
    axes[2].set_title("Cleanliness")
    axes[2].set_xlabel("time")
    axes[2].grid(alpha=0.25, which="both")
    axes[2].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def collect_gif_frames(args: argparse.Namespace) -> list[dict]:
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax, "hermite")
    streaming = make_streaming_factor(
        grid,
        operator_cache_max_bytes=int(
            max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
        ),
    )
    steps = round(args.focus_time / args.dt)
    target = target_hotspot_state(
        grid,
        density_amp=args.density_amp,
        temperature_amp=args.temperature_amp,
        width=args.width,
        flow_amp=args.flow_amp,
        flow_width_factor=args.flow_width_factor,
        projection_velocity_points=args.projection_velocity_points,
    )
    encoded, _ = integrate(
        grid,
        streaming,
        target,
        dt=args.dt,
        steps=steps,
        record_every=args.record_every,
        start_time=args.focus_time,
        direction=-1.0,
        record=False,
    )

    velocity_cpu = onp.linspace(-args.vmax, args.vmax, args.gif_velocity_points)
    velocity = np.asarray(velocity_cpu)
    frames: list[dict] = []
    f = encoded
    time = 0.0
    gif_every = max(args.gif_every, 1)
    for step in range(steps + 1):
        if step % gif_every == 0 or step == steps:
            efield, _charge = poisson_field(grid, f)
            density, _current, second, _flow, temperature = local_moments(grid, f)
            local_excess = 0.5 * efield * efield + 0.5 * (second - 1.0)
            _vel, physical = reconstruct_hermite_distribution(
                grid,
                f,
                velocity=velocity,
            )
            high_k, high_v = storage_tail_fractions(grid, f)
            frames.append({
                "time": float(time),
                "x": onp.asarray(asnumpy(grid.x)),
                "velocity": velocity_cpu,
                "physical": onp.asarray(asnumpy(physical)).T,
                "density": onp.asarray(asnumpy(density)),
                "temperature": onp.asarray(asnumpy(temperature)),
                "efield": onp.asarray(asnumpy(efield)),
                "local_excess": onp.asarray(asnumpy(local_excess)),
                "min_f": float(onp.min(onp.asarray(asnumpy(physical)))),
                "high_k_fraction": float(high_k),
                "high_v_fraction": float(high_v),
            })
        if step == steps:
            break
        f = full_rk4_step(
            grid,
            time,
            f,
            args.dt,
            time_integrator="integrating-factor",
            streaming=streaming,
        )
        time += args.dt
    return frames


def write_gif(path: str, args: argparse.Namespace) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    frames = collect_gif_frames(args)
    if not frames:
        raise ValueError("no frames collected for GIF")

    all_f = onp.concatenate([frame["physical"].ravel() for frame in frames])
    finite_f = all_f[onp.isfinite(all_f)]
    f_vmin, f_vmax = onp.percentile(finite_f, [1.0, 99.5])
    if abs(f_vmax - f_vmin) < 1.0e-14:
        f_vmax = f_vmin + 1.0e-14
    density_max = max(float(onp.max(frame["density"])) for frame in frames)
    temperature_max = max(float(onp.max(frame["temperature"])) for frame in frames)
    e_abs_max = max(float(onp.max(onp.abs(frame["efield"]))) for frame in frames)
    excess_min = min(float(onp.min(frame["local_excess"])) for frame in frames)
    excess_max = max(float(onp.max(frame["local_excess"])) for frame in frames)
    x = frames[0]["x"]
    velocity = frames[0]["velocity"]
    extent = [float(x[0]), float(x[-1]), float(velocity[0]), float(velocity[-1])]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), constrained_layout=True)
    image = axes[0, 0].imshow(
        frames[0]["physical"],
        origin="lower",
        aspect="auto",
        extent=extent,
        vmin=f_vmin,
        vmax=f_vmax,
        cmap="viridis",
    )
    axes[0, 0].set_title("phase-space f(x,v)")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("v")
    fig.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.04)

    density_line, = axes[0, 1].plot(x, frames[0]["density"], label="density")
    temp_line, = axes[0, 1].plot(x, frames[0]["temperature"], label="temperature")
    axes[0, 1].set_ylim(0.0, 1.05 * max(density_max, temperature_max, 1.0))
    axes[0, 1].set_title("moments")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(loc="upper right")

    e_line, = axes[1, 0].plot(x, frames[0]["efield"], label="E")
    axes[1, 0].set_ylim(-1.1 * max(e_abs_max, 1.0e-12),
                        1.1 * max(e_abs_max, 1.0e-12))
    axes[1, 0].set_title("electric field")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].grid(alpha=0.25)

    excess_line, = axes[1, 1].plot(x, frames[0]["local_excess"], color="tab:red")
    axes[1, 1].set_ylim(
        excess_min - 0.05 * max(excess_max - excess_min, 1.0e-12),
        excess_max + 0.05 * max(excess_max - excess_min, 1.0e-12),
    )
    axes[1, 1].set_title("local excess energy")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].grid(alpha=0.25)
    title = fig.suptitle("")

    def update(index: int):
        frame = frames[index]
        image.set_data(frame["physical"])
        density_line.set_ydata(frame["density"])
        temp_line.set_ydata(frame["temperature"])
        e_line.set_ydata(frame["efield"])
        excess_line.set_ydata(frame["local_excess"])
        title.set_text(
            f"t={frame['time']:.3f}  "
            f"min f={frame['min_f']:.2e}  "
            f"Hermite tail={frame['high_v_fraction']:.2e}"
        )
        return image, density_line, temp_line, e_line, excess_line, title

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=args.gif_interval_ms,
        blit=False,
    )
    animation.save(path, writer=PillowWriter(fps=args.gif_fps))
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=48)
    parser.add_argument("--nv", type=int, default=128)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--focus-time", type=float, default=2.0)
    parser.add_argument("--density-amp", type=float, default=20.0)
    parser.add_argument("--temperature-amp", type=float, default=5.0)
    parser.add_argument("--width", type=float, default=0.25)
    parser.add_argument("--flow-amp", type=float, default=0.0)
    parser.add_argument("--flow-width-factor", type=float, default=1.5)
    parser.add_argument("--projection-velocity-points", type=int, default=1024)
    parser.add_argument("--record-every", type=int, default=10)
    parser.add_argument("--streaming-operator-cache-mb", type=float, default=64.0)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--gif-every", type=int, default=20)
    parser.add_argument("--gif-fps", type=int, default=8)
    parser.add_argument("--gif-interval-ms", type=int, default=125)
    parser.add_argument("--gif-velocity-points", type=int, default=192)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_experiment(args)
    output = args.output or os.path.join(
        tempfile.gettempdir(),
        "nonlinear_landau_time_reversal_hotspot.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")
    if args.gif:
        write_gif(args.gif, args)
        print(f"Wrote {args.gif}")
    result = payload["result"]
    print(
        f"focus_time={result['focus_time']:.6g} "
        f"E2_gain={result['max_e2_gain_to_initial']:.6e} "
        f"local_energy_gain={result['max_local_energy_gain_to_initial']:.6e} "
        f"local_excess_gain={result['max_local_excess_energy_gain_to_initial']:.6e} "
        f"density_contrast={result['focus_density_contrast']:.6e} "
        f"temperature_contrast={result['focus_temperature_contrast']:.6e} "
        f"target_l2_error={result['target_relative_l2_error']:.6e} "
        f"encoded_min_f={result['encoded_min_f']:.6e} "
        f"trajectory_min_f={result['trajectory_min_f']:.6e} "
        f"encoded_tail={result['encoded_high_v_fraction']:.6e} "
        f"max_tail={result['max_high_v_fraction']:.6e} "
        f"energy_drift={result['max_energy_drift']:.6e}"
    )


if __name__ == "__main__":
    main()
