"""1D2V Vlasov-Maxwell Weibel instability with Fourier pseudospectral RK4.

The model is a dimensionless electron Vlasov-Maxwell system with one spatial
coordinate and two velocity coordinates.  The transverse electromagnetic
Weibel mode uses Ey and Bz; Ex is kept in the state so charge/current imbalance
can be monitored instead of silently suppressed.

Velocity space is treated as periodic for the spectral derivatives.  This is a
numerical convenience for a compact demonstration; choose ``vmax`` large enough
that the anisotropic Maxwellian is negligible near the velocity boundary.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class Grid:
    nx: int
    nvx: int
    nvy: int
    length: float
    vmax: float
    x: Array
    vx: Array
    vy: Array
    dx: float
    dvx: float
    dvy: float
    kx: Array
    kvx: Array
    kvy: Array


@dataclass
class State:
    f: Array
    ex: Array
    ey: Array
    bz: Array


@dataclass
class Diagnostic:
    step: int
    time: float
    mass: float
    momentum_x: float
    momentum_y: float
    kinetic_energy: float
    electric_energy: float
    magnetic_energy: float
    total_energy: float
    max_abs_ex: float
    max_abs_ey: float
    max_abs_bz: float
    min_f: float
    gauss_l2: float


def make_grid(nx: int, nvx: int, nvy: int, length: float, vmax: float) -> Grid:
    if nx < 4 or nvx < 4 or nvy < 4:
        raise ValueError("nx, nvx, and nvy must be at least 4")
    x = length * np.arange(nx) / nx
    vx = np.linspace(-vmax, vmax, nvx, endpoint=False)
    vy = np.linspace(-vmax, vmax, nvy, endpoint=False)
    dx = length / nx
    dvx = 2.0 * vmax / nvx
    dvy = 2.0 * vmax / nvy
    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=dx)
    kvx = 2.0 * math.pi * np.fft.fftfreq(nvx, d=dvx)
    kvy = 2.0 * math.pi * np.fft.fftfreq(nvy, d=dvy)
    return Grid(nx, nvx, nvy, length, vmax, x, vx, vy, dx, dvx, dvy,
                kx, kvx, kvy)


def derivative_x(grid: Grid, value: Array) -> Array:
    transformed = np.fft.fft(value, axis=0)
    shape = (grid.nx,) + (1,) * (value.ndim - 1)
    return np.fft.ifft(1j * grid.kx.reshape(shape) * transformed,
                       axis=0).real


def derivative_vx(grid: Grid, value: Array) -> Array:
    transformed = np.fft.fft(value, axis=1)
    return np.fft.ifft(
        1j * grid.kvx.reshape(1, grid.nvx, 1) * transformed,
        axis=1,
    ).real


def derivative_vy(grid: Grid, value: Array) -> Array:
    transformed = np.fft.fft(value, axis=2)
    return np.fft.ifft(
        1j * grid.kvy.reshape(1, 1, grid.nvy) * transformed,
        axis=2,
    ).real


def velocity_mesh(grid: Grid) -> tuple[Array, Array]:
    vx = grid.vx.reshape(1, grid.nvx, 1)
    vy = grid.vy.reshape(1, 1, grid.nvy)
    return vx, vy


def integrate_velocity(grid: Grid, value: Array) -> Array:
    return grid.dvx * grid.dvy * np.sum(value, axis=(1, 2))


def current(grid: Grid, f: Array) -> tuple[Array, Array]:
    """Electron current with q = -1 in normalized units."""
    vx, vy = velocity_mesh(grid)
    jx = -integrate_velocity(grid, vx * f)
    jy = -integrate_velocity(grid, vy * f)
    return jx, jy


def charge_density(grid: Grid, f: Array, ion_density: float = 1.0) -> Array:
    electron_density = integrate_velocity(grid, f)
    return ion_density - electron_density


def anisotropic_maxwellian(grid: Grid, tx: float, ty: float) -> Array:
    vx, vy = velocity_mesh(grid)
    profile = np.exp(-0.5 * (vx * vx / tx + vy * vy / ty))
    profile = np.broadcast_to(profile, (grid.nx, grid.nvx, grid.nvy)).copy()
    density = integrate_velocity(grid, profile)
    return profile / density.reshape(grid.nx, 1, 1)


def initial_state(grid: Grid,
                  tx: float,
                  ty: float,
                  perturbation: float,
                  mode: int) -> State:
    if tx <= 0.0 or ty <= 0.0:
        raise ValueError("temperatures must be positive")
    f = anisotropic_maxwellian(grid, tx, ty)
    wave = 2.0 * math.pi * mode * grid.x / grid.length
    bz = perturbation * np.cos(wave)
    ex = np.zeros(grid.nx, dtype=float)
    ey = np.zeros(grid.nx, dtype=float)
    return State(f=f, ex=ex, ey=ey, bz=bz)


def rhs(grid: Grid, state: State) -> State:
    vx, vy = velocity_mesh(grid)
    df_dx = derivative_x(grid, state.f)
    df_dvx = derivative_vx(grid, state.f)
    df_dvy = derivative_vy(grid, state.f)

    ex = state.ex.reshape(grid.nx, 1, 1)
    ey = state.ey.reshape(grid.nx, 1, 1)
    bz = state.bz.reshape(grid.nx, 1, 1)

    # Electron force: q/m = -1, v x B = (vy Bz, -vx Bz, 0).
    force_x = -(ex + vy * bz)
    force_y = -(ey - vx * bz)
    df = -(vx * df_dx + force_x * df_dvx + force_y * df_dvy)

    jx, jy = current(grid, state.f)
    dex = -jx
    dey = -derivative_x(grid, state.bz) - jy
    dbz = -derivative_x(grid, state.ey)
    return State(f=df, ex=dex, ey=dey, bz=dbz)


def state_add(left: State, right: State, scale: float = 1.0) -> State:
    return State(
        f=left.f + scale * right.f,
        ex=left.ex + scale * right.ex,
        ey=left.ey + scale * right.ey,
        bz=left.bz + scale * right.bz,
    )


def rk4_step(grid: Grid, state: State, dt: float) -> State:
    k1 = rhs(grid, state)
    k2 = rhs(grid, state_add(state, k1, 0.5 * dt))
    k3 = rhs(grid, state_add(state, k2, 0.5 * dt))
    k4 = rhs(grid, state_add(state, k3, dt))
    return State(
        f=state.f + (dt / 6.0) * (k1.f + 2.0 * k2.f + 2.0 * k3.f + k4.f),
        ex=state.ex + (dt / 6.0) * (
            k1.ex + 2.0 * k2.ex + 2.0 * k3.ex + k4.ex),
        ey=state.ey + (dt / 6.0) * (
            k1.ey + 2.0 * k2.ey + 2.0 * k3.ey + k4.ey),
        bz=state.bz + (dt / 6.0) * (
            k1.bz + 2.0 * k2.bz + 2.0 * k3.bz + k4.bz),
    )


def diagnostic(grid: Grid, state: State, step: int, time: float) -> Diagnostic:
    vx, vy = velocity_mesh(grid)
    cell = grid.dx * grid.dvx * grid.dvy
    mass = cell * float(np.sum(state.f))
    momentum_x = cell * float(np.sum(vx * state.f))
    momentum_y = cell * float(np.sum(vy * state.f))
    kinetic = 0.5 * cell * float(np.sum((vx * vx + vy * vy) * state.f))
    electric = 0.5 * grid.dx * float(np.sum(state.ex * state.ex
                                           + state.ey * state.ey))
    magnetic = 0.5 * grid.dx * float(np.sum(state.bz * state.bz))
    rho = charge_density(grid, state.f)
    gauss = derivative_x(grid, state.ex) - rho
    gauss_l2 = math.sqrt(max(grid.dx * float(np.sum(gauss * gauss)), 0.0))
    return Diagnostic(
        step=step,
        time=float(time),
        mass=mass,
        momentum_x=momentum_x,
        momentum_y=momentum_y,
        kinetic_energy=kinetic,
        electric_energy=electric,
        magnetic_energy=magnetic,
        total_energy=kinetic + electric + magnetic,
        max_abs_ex=float(np.max(np.abs(state.ex))),
        max_abs_ey=float(np.max(np.abs(state.ey))),
        max_abs_bz=float(np.max(np.abs(state.bz))),
        min_f=float(np.min(state.f)),
        gauss_l2=gauss_l2,
    )


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required only when --plot is supplied") from exc

    matplotlib.use("Agg")


def plot_diagnostics(records: list[Diagnostic], output: str) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    times = np.asarray([record.time for record in records])
    magnetic = np.asarray([record.magnetic_energy for record in records])
    electric = np.asarray([record.electric_energy for record in records])
    total = np.asarray([record.total_energy for record in records])
    gauss = np.asarray([record.gauss_l2 for record in records])
    min_f = np.asarray([record.min_f for record in records])

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0), constrained_layout=True)
    axes[0, 0].semilogy(times, magnetic, label="magnetic")
    axes[0, 0].semilogy(times, electric, label="electric")
    axes[0, 0].set_xlabel("time")
    axes[0, 0].set_ylabel("field energy")
    axes[0, 0].legend()

    axes[0, 1].plot(times, total - total[0])
    axes[0, 1].set_xlabel("time")
    axes[0, 1].set_ylabel("total energy drift")

    axes[1, 0].semilogy(times, np.maximum(gauss, 1.0e-300))
    axes[1, 0].set_xlabel("time")
    axes[1, 0].set_ylabel("Gauss residual L2")

    axes[1, 1].plot(times, min_f)
    axes[1, 1].set_xlabel("time")
    axes[1, 1].set_ylabel("min f")

    fig.suptitle("1D2V Vlasov-Maxwell Weibel instability")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    grid = make_grid(args.nx, args.nvx, args.nvy, args.length, args.vmax)
    state = initial_state(grid, args.tx, args.ty, args.perturbation, args.mode)
    steps = round(args.tfinal / args.dt)
    if abs(steps * args.dt - args.tfinal) > 1.0e-12:
        raise ValueError("tfinal must be an integer multiple of dt")

    records: list[Diagnostic] = []
    time = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            records.append(diagnostic(grid, state, step, time))
        if step == steps:
            break
        state = rk4_step(grid, state, args.dt)
        time += args.dt

    result = {
        "config": vars(args),
        "diagnostics": [asdict(record) for record in records],
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    if args.plot:
        plot_diagnostics(records, args.plot)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--nvx", type=int, default=32)
    parser.add_argument("--nvy", type=int, default=32)
    parser.add_argument("--length", type=float, default=2.0 * math.pi)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--tfinal", type=float, default=2.0)
    parser.add_argument("--record-every", type=int, default=10)
    parser.add_argument("--tx", type=float, default=0.25,
                        help="Parallel/x temperature.")
    parser.add_argument("--ty", type=float, default=1.0,
                        help="Transverse/y temperature; ty > tx drives Weibel.")
    parser.add_argument("--perturbation", type=float, default=1.0e-3,
                        help="Initial Bz cosine amplitude.")
    parser.add_argument("--mode", type=int, default=1,
                        help="Initial Bz spatial Fourier mode.")
    parser.add_argument("--output", default="/tmp/weibel_rk4_spectral.json")
    parser.add_argument("--plot", default="",
                        help="Optional diagnostic plot path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run(args)
    final = result["diagnostics"][-1]
    print(
        "finished "
        f"t={final['time']:.6g} "
        f"magnetic_energy={final['magnetic_energy']:.6e} "
        f"electric_energy={final['electric_energy']:.6e} "
        f"total_energy_drift="
        f"{final['total_energy'] - result['diagnostics'][0]['total_energy']:.6e} "
        f"min_f={final['min_f']:.6e}"
    )


if __name__ == "__main__":
    main()
