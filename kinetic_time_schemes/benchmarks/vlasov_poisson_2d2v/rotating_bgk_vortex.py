"""Gentle rotating BGK-vortex prototype for 2D2V Vlasov-Poisson.

This is a deliberately small 2D2V electrostatic benchmark.  It constructs a
positive shifted Maxwellian with a centered density/temperature bump plus a
weak radial lens and azimuthal rotation,

    f(x, y, vx, vy) = n(r) M_T(v - u_r e_r - u_theta e_theta),

then evolves it with a Fourier pseudospectral RK4 discretization of

    f_t + vx f_x + vy f_y - Ex f_vx - Ey f_vy = 0,
    div E = 1 - int f dv,  E = -grad phi.

Velocity space is periodic for the spectral derivatives, so ``vmax`` must be
large enough that the distribution is negligible near the velocity boundary.
The goal is not a production solver; it is a minimal feasibility test for a
rotating self-focused hotspot mechanism unavailable in 1D1V.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from typing import Any

import numpy as onp

from ...array_backend import asnumpy, np, set_backend, to_scalar


Array = Any


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int
    nvx: int
    nvy: int
    length: float
    vmax: float
    x: Array
    y: Array
    vx: Array
    vy: Array
    dx: float
    dy: float
    dvx: float
    dvy: float
    kx: Array
    ky: Array
    kvx: Array
    kvy: Array


@dataclass
class Diagnostic:
    step: int
    time: float
    mass: float
    kinetic_energy: float
    electric_energy: float
    total_energy: float
    total_angular_momentum: float
    central_density: float
    max_density: float
    density_gain_to_initial: float
    central_temperature: float
    max_temperature: float
    max_local_excess_energy: float
    central_radial_flow: float
    central_azimuthal_flow: float
    rms_radius_density: float
    min_f: float
    high_velocity_edge_fraction: float
    energy_drift: float
    mass_drift: float


def make_grid(nx: int,
              ny: int,
              nvx: int,
              nvy: int,
              length: float,
              vmax: float) -> Grid:
    x = length * np.arange(nx) / nx
    y = length * np.arange(ny) / ny
    vx = np.linspace(-vmax, vmax, nvx, endpoint=False)
    vy = np.linspace(-vmax, vmax, nvy, endpoint=False)
    dx = length / nx
    dy = length / ny
    dvx = 2.0 * vmax / nvx
    dvy = 2.0 * vmax / nvy
    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=dy)
    kvx = 2.0 * math.pi * np.fft.fftfreq(nvx, d=dvx)
    kvy = 2.0 * math.pi * np.fft.fftfreq(nvy, d=dvy)
    return Grid(nx, ny, nvx, nvy, length, vmax, x, y, vx, vy,
                dx, dy, dvx, dvy, kx, ky, kvx, kvy)


def mesh_xy(grid: Grid) -> tuple[Array, Array]:
    x = grid.x.reshape(grid.nx, 1)
    y = grid.y.reshape(1, grid.ny)
    return x, y


def centered_coordinates(grid: Grid) -> tuple[Array, Array, Array, Array]:
    x, y = mesh_xy(grid)
    center = 0.5 * grid.length
    xc = ((x - center + 0.5 * grid.length) % grid.length) - 0.5 * grid.length
    yc = ((y - center + 0.5 * grid.length) % grid.length) - 0.5 * grid.length
    r = np.sqrt(xc * xc + yc * yc)
    theta = np.arctan2(yc, xc)
    return xc, yc, r, theta


def velocity_mesh(grid: Grid) -> tuple[Array, Array]:
    vx = grid.vx.reshape(1, 1, grid.nvx, 1)
    vy = grid.vy.reshape(1, 1, 1, grid.nvy)
    return vx, vy


def derivative_axis(value: Array, wave_numbers: Array, axis: int) -> Array:
    transformed = np.fft.fft(value, axis=axis)
    shape = [1] * value.ndim
    shape[axis] = wave_numbers.shape[0]
    derivative = np.fft.ifft(
        1j * wave_numbers.reshape(tuple(shape)) * transformed,
        axis=axis,
    )
    return derivative.real


def integrate_velocity(grid: Grid, value: Array) -> Array:
    return grid.dvx * grid.dvy * np.sum(value, axis=(2, 3))


def poisson_field(grid: Grid, f: Array) -> tuple[Array, Array, Array]:
    density = integrate_velocity(grid, f)
    charge = 1.0 - density
    charge_hat = np.fft.fft2(charge)
    kx = grid.kx.reshape(grid.nx, 1)
    ky = grid.ky.reshape(1, grid.ny)
    k2 = kx * kx + ky * ky
    phi_hat = np.zeros_like(charge_hat, dtype=complex)
    mask = k2 > 1.0e-14
    phi_hat = np.where(mask, charge_hat / np.where(mask, k2, 1.0), phi_hat)
    ex = np.fft.ifft2(-1j * kx * phi_hat).real
    ey = np.fft.ifft2(-1j * ky * phi_hat).real
    return ex, ey, density


def rotating_vortex_initial_state(grid: Grid,
                                  *,
                                  density_amp: float,
                                  temperature_amp: float,
                                  radius: float,
                                  rotation: float,
                                  radial_lens: float,
                                  thermal_temperature: float) -> tuple[Array, dict[str, float]]:
    if thermal_temperature <= 0.0:
        raise ValueError("thermal_temperature must be positive")
    xc, yc, r, _theta = centered_coordinates(grid)
    radius2 = max(radius * radius, 1.0e-14)
    envelope = np.exp(-0.5 * r * r / radius2)
    density = 1.0 + density_amp * envelope
    density = density / np.mean(density)
    temperature = thermal_temperature * (1.0 + temperature_amp * envelope)
    temperature = np.maximum(temperature, 1.0e-8)

    safe_r = np.maximum(r, 1.0e-12)
    ex_r = xc / safe_r
    ey_r = yc / safe_r
    ex_theta = -ey_r
    ey_theta = ex_r
    radial_profile = (r / max(radius, 1.0e-12)) * envelope
    azimuthal_profile = (r / max(radius, 1.0e-12)) * envelope
    u_r = -radial_lens * radial_profile
    u_theta = rotation * azimuthal_profile
    ux = u_r * ex_r + u_theta * ex_theta
    uy = u_r * ey_r + u_theta * ey_theta

    vx, vy = velocity_mesh(grid)
    ux4 = ux[:, :, None, None]
    uy4 = uy[:, :, None, None]
    temp4 = temperature[:, :, None, None]
    density4 = density[:, :, None, None]
    exponent = -0.5 * ((vx - ux4) ** 2 + (vy - uy4) ** 2) / temp4
    f = density4 * np.exp(exponent) / (2.0 * math.pi * temp4)
    density_projected = integrate_velocity(grid, f)
    mean_density = np.mean(density_projected)
    f = f / mean_density
    return f, {
        "max_density_design": to_scalar(np.max(density)),
        "max_temperature_design": to_scalar(np.max(temperature)),
        "max_radial_speed_design": to_scalar(np.max(np.abs(u_r))),
        "max_azimuthal_speed_design": to_scalar(np.max(np.abs(u_theta))),
    }


def rhs(grid: Grid, f: Array) -> Array:
    vx, vy = velocity_mesh(grid)
    ex, ey, _density = poisson_field(grid, f)
    df_dx = derivative_axis(f, grid.kx, axis=0)
    df_dy = derivative_axis(f, grid.ky, axis=1)
    df_dvx = derivative_axis(f, grid.kvx, axis=2)
    df_dvy = derivative_axis(f, grid.kvy, axis=3)
    return -(
        vx * df_dx
        + vy * df_dy
        - ex[:, :, None, None] * df_dvx
        - ey[:, :, None, None] * df_dvy
    )


def rk4_step(grid: Grid, f: Array, dt: float) -> Array:
    k1 = rhs(grid, f)
    k2 = rhs(grid, f + 0.5 * dt * k1)
    k3 = rhs(grid, f + 0.5 * dt * k2)
    k4 = rhs(grid, f + dt * k3)
    return f + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def local_moments(grid: Grid, f: Array) -> tuple[Array, Array, Array, Array, Array]:
    vx, vy = velocity_mesh(grid)
    density = integrate_velocity(grid, f)
    mx = integrate_velocity(grid, vx * f)
    my = integrate_velocity(grid, vy * f)
    second = integrate_velocity(grid, (vx * vx + vy * vy) * f)
    safe_density = np.maximum(density, 1.0e-14)
    ux = mx / safe_density
    uy = my / safe_density
    temperature = 0.5 * second / safe_density - 0.5 * (ux * ux + uy * uy)
    return density, ux, uy, second, temperature


def edge_fraction(grid: Grid, f: Array) -> float:
    vx_abs = np.abs(grid.vx).reshape(1, 1, grid.nvx, 1)
    vy_abs = np.abs(grid.vy).reshape(1, 1, 1, grid.nvy)
    edge = (vx_abs > 0.75 * grid.vmax) | (vy_abs > 0.75 * grid.vmax)
    total = to_scalar(np.sum(np.maximum(f, 0.0)))
    if total <= 0.0:
        return math.inf
    return to_scalar(np.sum(np.where(edge, np.maximum(f, 0.0), 0.0)) / total)


def diagnostic(grid: Grid,
               f: Array,
               *,
               step: int,
               time: float,
               initial_mass: float,
               initial_energy: float,
               initial_max_density: float) -> Diagnostic:
    ex, ey, density = poisson_field(grid, f)
    density, ux, uy, second, temperature = local_moments(grid, f)
    xc, yc, r, _theta = centered_coordinates(grid)
    cell = grid.dx * grid.dy
    kinetic = 0.5 * cell * to_scalar(np.sum(second))
    electric = 0.5 * cell * to_scalar(np.sum(ex * ex + ey * ey))
    total = kinetic + electric
    mass_value = cell * to_scalar(np.sum(density))
    angular = cell * to_scalar(np.sum(density * (xc * uy - yc * ux)))
    center_index = (grid.nx // 2, grid.ny // 2)
    safe_r = np.maximum(r, 1.0e-12)
    e_r_x = xc / safe_r
    e_r_y = yc / safe_r
    e_t_x = -e_r_y
    e_t_y = e_r_x
    u_r = ux * e_r_x + uy * e_r_y
    u_t = ux * e_t_x + uy * e_t_y
    density_max = to_scalar(np.max(density))
    local_excess = 0.5 * (ex * ex + ey * ey) + 0.5 * (second - 2.0)
    rms_radius = math.sqrt(
        max(
            cell * to_scalar(np.sum(density * r * r)) / max(mass_value, 1.0e-300),
            0.0,
        )
    )
    return Diagnostic(
        step=step,
        time=float(time),
        mass=float(mass_value),
        kinetic_energy=float(kinetic),
        electric_energy=float(electric),
        total_energy=float(total),
        total_angular_momentum=float(angular),
        central_density=float(to_scalar(density[center_index])),
        max_density=float(density_max),
        density_gain_to_initial=float(density_max / max(initial_max_density, 1.0e-300)),
        central_temperature=float(to_scalar(temperature[center_index])),
        max_temperature=float(to_scalar(np.max(temperature))),
        max_local_excess_energy=float(to_scalar(np.max(local_excess))),
        central_radial_flow=float(to_scalar(u_r[center_index])),
        central_azimuthal_flow=float(to_scalar(u_t[center_index])),
        rms_radius_density=float(rms_radius),
        min_f=float(to_scalar(np.min(f))),
        high_velocity_edge_fraction=float(edge_fraction(grid, f)),
        energy_drift=float(total - initial_energy),
        mass_drift=float(mass_value - initial_mass),
    )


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

    records = payload["diagnostics"]
    times = onp.asarray([item["time"] for item in records])
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), constrained_layout=True)
    axes[0, 0].plot(times, [item["max_density"] for item in records], label="max density")
    axes[0, 0].plot(times, [item["central_density"] for item in records], label="central density")
    axes[0, 0].set_title("Hotspot density")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend()

    axes[0, 1].plot(times, [item["rms_radius_density"] for item in records], label="density rms radius")
    axes[0, 1].plot(times, [item["total_angular_momentum"] for item in records], label="angular momentum")
    axes[0, 1].set_title("Confinement and rotation")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend()

    axes[1, 0].plot(times, [item["electric_energy"] for item in records], label="electric")
    axes[1, 0].plot(times, [item["energy_drift"] for item in records], label="energy drift")
    axes[1, 0].set_title("Energy")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    axes[1, 1].plot(times, [item["min_f"] for item in records], label="min f")
    axes[1, 1].semilogy(times, [item["high_velocity_edge_fraction"] for item in records], label="velocity edge")
    axes[1, 1].set_title("Numerical cleanliness")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend()
    fig.suptitle("2D2V rotating BGK-vortex prototype")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_snapshot(path: str, grid: Grid, f: Array, time: float) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    ex, ey, _density = poisson_field(grid, f)
    density, ux, uy, second, temperature = local_moments(grid, f)
    density_cpu = onp.asarray(asnumpy(density))
    temperature_cpu = onp.asarray(asnumpy(temperature))
    speed_cpu = onp.sqrt(onp.asarray(asnumpy(ux)) ** 2 + onp.asarray(asnumpy(uy)) ** 2)
    e2_cpu = onp.asarray(asnumpy(ex * ex + ey * ey))
    extent = [0.0, grid.length, 0.0, grid.length]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.4), constrained_layout=True)
    for ax, image, title in [
        (axes[0, 0], density_cpu.T, "density"),
        (axes[0, 1], temperature_cpu.T, "temperature"),
        (axes[1, 0], speed_cpu.T, "flow speed"),
        (axes[1, 1], e2_cpu.T, "E^2"),
    ]:
        im = ax.imshow(image, origin="lower", extent=extent, aspect="equal", cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"2D2V rotating vortex snapshot t={time:.4g}")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def gif_frame(grid: Grid, f: Array, time: float) -> dict[str, Any]:
    ex, ey, _density = poisson_field(grid, f)
    density, ux, uy, _second, temperature = local_moments(grid, f)
    speed = np.sqrt(ux * ux + uy * uy)
    e2 = ex * ex + ey * ey
    return {
        "time": float(time),
        "density": onp.asarray(asnumpy(density)),
        "temperature": onp.asarray(asnumpy(temperature)),
        "speed": onp.asarray(asnumpy(speed)),
        "e2": onp.asarray(asnumpy(e2)),
        "min_f": float(to_scalar(np.min(f))),
        "edge": float(edge_fraction(grid, f)),
    }


def write_gif(path: str, frames: list[dict[str, Any]], grid: Grid, fps: int) -> None:
    if not frames:
        raise ValueError("no frames available for GIF")
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    density_max = max(float(onp.max(frame["density"])) for frame in frames)
    temperature_min = min(float(onp.min(frame["temperature"])) for frame in frames)
    temperature_max = max(float(onp.max(frame["temperature"])) for frame in frames)
    speed_max = max(float(onp.max(frame["speed"])) for frame in frames)
    e2_max = max(float(onp.max(frame["e2"])) for frame in frames)
    extent = [0.0, grid.length, 0.0, grid.length]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.5), constrained_layout=True)
    density_image = axes[0, 0].imshow(
        frames[0]["density"].T,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="viridis",
        vmin=0.95,
        vmax=max(1.05, 1.02 * density_max),
    )
    axes[0, 0].set_title("density")
    fig.colorbar(density_image, ax=axes[0, 0], fraction=0.046, pad=0.04)

    temperature_image = axes[0, 1].imshow(
        frames[0]["temperature"].T,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="magma",
        vmin=temperature_min,
        vmax=temperature_max,
    )
    axes[0, 1].set_title("temperature")
    fig.colorbar(temperature_image, ax=axes[0, 1], fraction=0.046, pad=0.04)

    speed_image = axes[1, 0].imshow(
        frames[0]["speed"].T,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="plasma",
        vmin=0.0,
        vmax=max(speed_max, 1.0e-12),
    )
    axes[1, 0].set_title("flow speed")
    fig.colorbar(speed_image, ax=axes[1, 0], fraction=0.046, pad=0.04)

    e2_image = axes[1, 1].imshow(
        frames[0]["e2"].T,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="cividis",
        vmin=0.0,
        vmax=max(e2_max, 1.0e-12),
    )
    axes[1, 1].set_title("E^2")
    fig.colorbar(e2_image, ax=axes[1, 1], fraction=0.046, pad=0.04)

    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    title = fig.suptitle("")

    def update(index: int):
        frame = frames[index]
        density_image.set_data(frame["density"].T)
        temperature_image.set_data(frame["temperature"].T)
        speed_image.set_data(frame["speed"].T)
        e2_image.set_data(frame["e2"].T)
        title.set_text(
            f"2D2V rotating vortex  t={frame['time']:.3f}  "
            f"max n={onp.max(frame['density']):.3f}  "
            f"min f={frame['min_f']:.2e}  edge={frame['edge']:.1e}"
        )
        return (
            density_image,
            temperature_image,
            speed_image,
            e2_image,
            title,
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=1000.0 / max(fps, 1),
        blit=False,
    )
    animation.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.ny, args.nvx, args.nvy, args.length, args.vmax)
    f, initial_design = rotating_vortex_initial_state(
        grid,
        density_amp=args.density_amp,
        temperature_amp=args.temperature_amp,
        radius=args.radius,
        rotation=args.rotation,
        radial_lens=args.radial_lens,
        thermal_temperature=args.temperature,
    )
    ex0, ey0, density0 = poisson_field(grid, f)
    initial_mass = grid.dx * grid.dy * to_scalar(np.sum(density0))
    _, _ux0, _uy0, second0, _temperature0 = local_moments(grid, f)
    initial_energy = (
        0.5 * grid.dx * grid.dy * to_scalar(np.sum(second0))
        + 0.5 * grid.dx * grid.dy * to_scalar(np.sum(ex0 * ex0 + ey0 * ey0))
    )
    initial_max_density = to_scalar(np.max(density0))
    steps = math.ceil(args.tfinal / args.dt)
    time = 0.0
    records: list[Diagnostic] = []
    frames: list[dict[str, Any]] = []
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            records.append(
                diagnostic(
                    grid,
                    f,
                    step=step,
                    time=time,
                    initial_mass=initial_mass,
                    initial_energy=initial_energy,
                    initial_max_density=initial_max_density,
                )
            )
        if args.gif and (step % args.gif_every == 0 or step == steps):
            frames.append(gif_frame(grid, f, time))
        if step == steps:
            break
        f = rk4_step(grid, f, args.dt)
        time += args.dt

    payload = {
        "config": vars(args),
        "initial_design": initial_design,
        "diagnostics": [asdict(item) for item in records],
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    if args.plot:
        write_plot(args.plot, payload)
    if args.snapshot:
        write_snapshot(args.snapshot, grid, f, time)
    if args.gif:
        write_gif(args.gif, frames, grid, args.gif_fps)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nvx", type=int, default=32)
    parser.add_argument("--nvy", type=int, default=32)
    parser.add_argument("--length", type=float, default=2.0 * math.pi)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--tfinal", type=float, default=0.05)
    parser.add_argument("--record-every", type=int, default=5)
    parser.add_argument("--density-amp", type=float, default=0.15)
    parser.add_argument("--temperature-amp", type=float, default=0.05)
    parser.add_argument("--radius", type=float, default=1.2)
    parser.add_argument("--rotation", type=float, default=0.25)
    parser.add_argument("--radial-lens", type=float, default=0.08)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--array-backend", choices=("numpy", "cupy"), default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    parser.add_argument("--snapshot", default=None)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--gif-every", type=int, default=50)
    parser.add_argument("--gif-fps", type=int, default=10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run(args)
    final = payload["diagnostics"][-1]
    print(
        f"finished t={final['time']:.6g} "
        f"max_density={final['max_density']:.6e} "
        f"density_gain={final['density_gain_to_initial']:.6e} "
        f"central_density={final['central_density']:.6e} "
        f"rms_radius={final['rms_radius_density']:.6e} "
        f"Lz={final['total_angular_momentum']:.6e} "
        f"E={final['electric_energy']:.6e} "
        f"energy_drift={final['energy_drift']:.6e} "
        f"mass_drift={final['mass_drift']:.6e} "
        f"min_f={final['min_f']:.6e} "
        f"edge={final['high_velocity_edge_fraction']:.6e}"
    )
    if payload.get("config", {}).get("output"):
        print(f"Wrote {payload['config']['output']}")
    if payload.get("config", {}).get("plot"):
        print(f"Wrote {payload['config']['plot']}")
    if payload.get("config", {}).get("snapshot"):
        print(f"Wrote {payload['config']['snapshot']}")
    if payload.get("config", {}).get("gif"):
        print(f"Wrote {payload['config']['gif']}")


if __name__ == "__main__":
    main()
