"""Evolve a constrained radial-disk BGK-vortex initial state in 2D2V VP.

The radial constructor builds an axisymmetric BGK-like distribution in
``(r, v_r, v_theta)``.  This driver embeds that state into a periodic
Cartesian 2D2V box,

    v_r     = v . e_r,
    v_theta = v . e_theta,

then evolves it with the Fourier pseudospectral RK4 solver used by the other
2D2V prototypes.  The result is not an exact periodic-box equilibrium; it is a
direct stress test of whether the constrained disk BGK construction survives
self-consistent time evolution.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict

import numpy as onp
from scipy.interpolate import RegularGridInterpolator

from ...array_backend import asnumpy, np, set_backend, to_scalar
from . import radial_disk_bgk_vortex as radial_bgk
from .rotating_bgk_vortex import (
    centered_coordinates,
    diagnostic,
    gif_frame,
    integrate_velocity,
    local_moments,
    make_grid,
    poisson_field,
    rk4_step,
    velocity_mesh,
    write_gif,
    write_plot,
    write_snapshot,
)


def radial_args_from_namespace(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        nr=args.radial_nr,
        nvr=args.radial_nvr,
        nvt=args.radial_nvt,
        radius=args.radial_radius,
        vmax=args.vmax,
        potential_depth=args.potential_depth,
        potential_width=args.potential_width,
        potential_sign=args.potential_sign,
        rotation_frequency=args.rotation_frequency,
        background_temperature=args.background_temperature,
        fixed_background_scale=args.fixed_background_scale,
        fixed_trapped_fraction=0.0,
        fit_model="deficit",
        pass_energy_count=args.pass_energy_count,
        trapped_energy_count=args.trapped_energy_count,
        angular_count=args.angular_count,
        angular_max=args.angular_max,
        energy_width_factor=args.energy_width_factor,
        angular_width_factor=args.angular_width_factor,
        density_floor=args.density_floor,
        positivity_safety=args.positivity_safety,
        positivity_floor=args.positivity_floor,
        lsq_max_iter=args.lsq_max_iter,
        field_fit_weight=args.field_fit_weight,
        deficit_optimizer=args.deficit_optimizer,
        constraint_floor=args.constraint_floor,
        max_positivity_constraints=args.max_positivity_constraints,
        minimize_max_iter=args.minimize_max_iter,
        minimize_ftol=args.minimize_ftol,
        output=None,
        plot=None,
    )


def embed_radial_distribution(grid,
                              radial_grid: radial_bgk.RadialGrid,
                              radial_f: onp.ndarray,
                              *,
                              chunk_size: int) -> np.ndarray:
    interpolator = RegularGridInterpolator(
        (radial_grid.r, radial_grid.vr, radial_grid.vt),
        radial_f,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )
    xc, yc, r, _theta = centered_coordinates(grid)
    vx, vy = velocity_mesh(grid)
    xc_cpu = onp.asarray(asnumpy(xc))
    yc_cpu = onp.asarray(asnumpy(yc))
    r_cpu = onp.asarray(asnumpy(r))
    vx_cpu = onp.asarray(asnumpy(vx)).reshape(1, 1, grid.nvx, 1)
    vy_cpu = onp.asarray(asnumpy(vy)).reshape(1, 1, 1, grid.nvy)

    safe_r = onp.maximum(r_cpu, 1.0e-12)
    erx = xc_cpu / safe_r
    ery = yc_cpu / safe_r
    erx = onp.where(r_cpu > 1.0e-12, erx, 1.0)
    ery = onp.where(r_cpu > 1.0e-12, ery, 0.0)
    etx = -ery
    ety = erx

    vr = erx[:, :, None, None] * vx_cpu + ery[:, :, None, None] * vy_cpu
    vt = etx[:, :, None, None] * vx_cpu + ety[:, :, None, None] * vy_cpu
    rr = onp.broadcast_to(r_cpu[:, :, None, None], vr.shape)
    points = onp.column_stack([
        rr.reshape(-1),
        vr.reshape(-1),
        vt.reshape(-1),
    ])
    values = onp.empty(points.shape[0], dtype=float)
    chunk_size = max(int(chunk_size), 1)
    for start in range(0, points.shape[0], chunk_size):
        stop = min(start + chunk_size, points.shape[0])
        values[start:stop] = interpolator(points[start:stop])
    f_cpu = values.reshape(grid.nx, grid.ny, grid.nvx, grid.nvy)
    return np.asarray(f_cpu)


def construct_initial_state(grid, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    radial_grid = radial_bgk.make_grid(
        args.radial_nr,
        args.radial_nvr,
        args.radial_nvt,
        args.radial_radius,
        args.vmax,
    )
    radial_f, radial_construction = radial_bgk.construct_distribution(
        radial_grid,
        radial_args_from_namespace(args),
    )
    radial_diag = radial_bgk.diagnostic(radial_grid, radial_f, radial_construction)
    f = embed_radial_distribution(
        grid,
        radial_grid,
        radial_f,
        chunk_size=args.interpolation_chunk_size,
    )
    density = integrate_velocity(grid, f)
    mean_density = to_scalar(np.mean(density))
    if mean_density <= 0.0:
        raise ValueError("embedded radial distribution has nonpositive mean density")
    f = f / mean_density
    metadata = {
        "radial_diagnostic": asdict(radial_diag),
        "embedded_mean_density_before_normalization": float(mean_density),
    }
    return f, metadata


def run(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    if args.radial_radius is None:
        args.radial_radius = 0.5 * math.sqrt(2.0) * args.length
    grid = make_grid(args.nx, args.ny, args.nvx, args.nvy, args.length, args.vmax)
    f, initial_metadata = construct_initial_state(grid, args)
    ex0, ey0, density0 = poisson_field(grid, f)
    initial_mass = grid.dx * grid.dy * to_scalar(np.sum(density0))
    _density0, _ux0, _uy0, second0, _temperature0 = local_moments(grid, f)
    initial_energy = (
        0.5 * grid.dx * grid.dy * to_scalar(np.sum(second0))
        + 0.5 * grid.dx * grid.dy * to_scalar(np.sum(ex0 * ex0 + ey0 * ey0))
    )
    initial_max_density = to_scalar(np.max(density0))
    steps = math.ceil(args.tfinal / args.dt)
    time = 0.0
    records = []
    frames = []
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
        "initial_metadata": initial_metadata,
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
    parser.add_argument("--length", type=float, default=10.0)
    parser.add_argument("--vmax", type=float, default=8.0)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--tfinal", type=float, default=0.5)
    parser.add_argument("--record-every", type=int, default=25)
    parser.add_argument("--radial-nr", type=int, default=64)
    parser.add_argument("--radial-nvr", type=int, default=64)
    parser.add_argument("--radial-nvt", type=int, default=64)
    parser.add_argument("--radial-radius", type=float, default=None)
    parser.add_argument("--potential-depth", type=float, default=0.08)
    parser.add_argument("--potential-width", type=float, default=1.5)
    parser.add_argument("--potential-sign", type=float, default=1.0)
    parser.add_argument("--rotation-frequency", type=float, default=0.8)
    parser.add_argument("--background-temperature", type=float, default=0.75)
    parser.add_argument("--fixed-background-scale", type=float, default=0.96)
    parser.add_argument("--pass-energy-count", type=int, default=32)
    parser.add_argument("--trapped-energy-count", type=int, default=8)
    parser.add_argument("--angular-count", type=int, default=6)
    parser.add_argument("--angular-max", type=float, default=0.0)
    parser.add_argument("--energy-width-factor", type=float, default=1.8)
    parser.add_argument("--angular-width-factor", type=float, default=1.4)
    parser.add_argument("--density-floor", type=float, default=0.05)
    parser.add_argument("--positivity-safety", type=float, default=0.85)
    parser.add_argument("--positivity-floor", type=float, default=1.0e-12)
    parser.add_argument("--lsq-max-iter", type=int, default=200)
    parser.add_argument("--field-fit-weight", type=float, default=1.0)
    parser.add_argument("--deficit-optimizer",
                        choices=("lsq-linear", "slsqp", "trust-constr"),
                        default="slsqp")
    parser.add_argument("--constraint-floor", type=float, default=1.0e-12)
    parser.add_argument("--max-positivity-constraints", type=int, default=50000)
    parser.add_argument("--minimize-max-iter", type=int, default=300)
    parser.add_argument("--minimize-ftol", type=float, default=1.0e-9)
    parser.add_argument("--interpolation-chunk-size", type=int, default=250000)
    parser.add_argument("--array-backend", choices=("numpy", "cupy"), default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    parser.add_argument("--snapshot", default=None)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--gif-every", type=int, default=25)
    parser.add_argument("--gif-fps", type=int, default=10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run(args)
    final = payload["diagnostics"][-1]
    radial = payload["initial_metadata"]["radial_diagnostic"]
    print(
        f"radial-evolved BGK vortex "
        f"t={final['time']:.6g} "
        f"radial_fit_n={radial['density_fit_relative_error']:.6e} "
        f"radial_fit_E={radial['field_fit_relative_error']:.6e} "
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
    for key in ("output", "plot", "snapshot", "gif"):
        value = payload.get("config", {}).get(key)
        if value:
            print(f"Wrote {value}")


if __name__ == "__main__":
    main()
