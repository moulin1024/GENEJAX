"""2D2V Vlasov--Poisson nonlinear Landau damping with FERK time integration.

A self-contained pseudo-spectral (Fourier in x, y, vx, vy) solver for the
periodic 2D2V Vlasov--Poisson system, used to test four-history cubic FERK4
against a fine full-stage 3/8-RK4 reference in a genuinely
multidimensional, self-consistent nonlinear regime.

The discretization matches the sibling ``rotating_bgk_vortex`` benchmark:
charge ``1 - int f dv``, spectral Poisson ``phi_hat = charge_hat / k^2``,
``E = -grad phi``, and ``d_t f = -(v . grad_x f - E . grad_v f)``.

Methods (both share the 3/8-RK4 tableau):
* ``full-rk4-38`` -- each stage solves its own Poisson field (4 solves/step);
* ``cubic-ferk4`` -- stage fields use cubic four-endpoint extrapolation,
  with one endpoint solve per production step.

Startup for the history methods uses conforming full-stage steps.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass

import numpy as np

Array = np.ndarray


def _progress(label, done, total, t0):
    frac = done / total
    elapsed = time.perf_counter() - t0
    eta = elapsed / frac * (1.0 - frac) if frac > 0 else 0.0
    filled = int(30 * frac)
    bar = "#" * filled + "-" * (30 - filled)
    sys.stderr.write(
        f"\r  {label:16s} [{bar}] {done:>6d}/{total} "
        f"{100 * frac:5.1f}%  {elapsed:6.1f}s  ETA {eta:6.1f}s")
    sys.stderr.flush()
    if done >= total:
        sys.stderr.write("\n")
        sys.stderr.flush()

# Four-stage 3/8-rule RK4 tableau.
RK_A = np.array([[0.0, 0.0, 0.0, 0.0],
                 [1.0 / 3.0, 0.0, 0.0, 0.0],
                 [-1.0 / 3.0, 1.0, 0.0, 0.0],
                 [1.0, -1.0, 1.0, 0.0]])
RK_B = np.array([1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0])

# Endpoint-history reconstruction matrices Gamma (rows = stages, cols = history
# newest-first E_n, E_{n-1}, E_{n-2}, E_{n-3}).
GAMMA_CUBIC = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [140.0 / 81.0, -35.0 / 27.0, 20.0 / 27.0, -14.0 / 81.0],
    [220.0 / 81.0, -88.0 / 27.0, 55.0 / 27.0, -40.0 / 81.0],
    [4.0, -6.0, 4.0, -1.0],
])

GAMMAS = {"cubic-ferk4": GAMMA_CUBIC}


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


def make_grid(nx, ny, nvx, nvy, length, vmax) -> Grid:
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


def velocity_mesh(grid: Grid):
    vx = grid.vx.reshape(1, 1, grid.nvx, 1)
    vy = grid.vy.reshape(1, 1, 1, grid.nvy)
    return vx, vy


def derivative_axis(value: Array, wave_numbers: Array, axis: int) -> Array:
    transformed = np.fft.fft(value, axis=axis)
    shape = [1] * value.ndim
    shape[axis] = wave_numbers.shape[0]
    derivative = np.fft.ifft(
        1j * wave_numbers.reshape(tuple(shape)) * transformed, axis=axis)
    return derivative.real


def integrate_velocity(grid: Grid, value: Array) -> Array:
    return grid.dvx * grid.dvy * np.sum(value, axis=(2, 3))


def poisson_field(grid: Grid, f: Array):
    density = integrate_velocity(grid, f)
    charge = 1.0 - density
    charge_hat = np.fft.fft2(charge)
    kx = grid.kx.reshape(grid.nx, 1)
    ky = grid.ky.reshape(1, grid.ny)
    k2 = kx * kx + ky * ky
    mask = k2 > 1.0e-14
    phi_hat = np.where(mask, charge_hat / np.where(mask, k2, 1.0), 0.0)
    ex = np.fft.ifft2(-1j * kx * phi_hat).real
    ey = np.fft.ifft2(-1j * ky * phi_hat).real
    return ex, ey


def landau_initial(grid: Grid, alpha: float, kx_mode: float,
                   ky_mode: float) -> Array:
    x = grid.x.reshape(grid.nx, 1, 1, 1)
    y = grid.y.reshape(1, grid.ny, 1, 1)
    vx, vy = velocity_mesh(grid)
    maxwellian = np.exp(-0.5 * (vx * vx + vy * vy)) / (2.0 * math.pi)
    perturbation = 1.0 + alpha * (np.cos(kx_mode * x) + np.cos(ky_mode * y))
    f = perturbation * maxwellian
    density = integrate_velocity(grid, f)
    return f / np.mean(density)


def rhs_with_field(grid: Grid, f: Array, ex: Array, ey: Array) -> Array:
    vx, vy = velocity_mesh(grid)
    df_dx = derivative_axis(f, grid.kx, axis=0)
    df_dy = derivative_axis(f, grid.ky, axis=1)
    df_dvx = derivative_axis(f, grid.kvx, axis=2)
    df_dvy = derivative_axis(f, grid.kvy, axis=3)
    return -(vx * df_dx + vy * df_dy
             - ex[:, :, None, None] * df_dvx
             - ey[:, :, None, None] * df_dvy)


def full_stage_step(grid: Grid, f: Array, dt: float):
    """One 3/8-RK4 step; each stage solves its own Poisson field."""
    ex1, ey1 = poisson_field(grid, f)
    k1 = rhs_with_field(grid, f, ex1, ey1)
    y2 = f + dt * RK_A[1, 0] * k1
    ex2, ey2 = poisson_field(grid, y2)
    k2 = rhs_with_field(grid, y2, ex2, ey2)
    y3 = f + dt * (RK_A[2, 0] * k1 + RK_A[2, 1] * k2)
    ex3, ey3 = poisson_field(grid, y3)
    k3 = rhs_with_field(grid, y3, ex3, ey3)
    y4 = f + dt * (RK_A[3, 0] * k1 + RK_A[3, 1] * k2
                   + RK_A[3, 2] * k3)
    ex4, ey4 = poisson_field(grid, y4)
    k4 = rhs_with_field(grid, y4, ex4, ey4)
    f_new = f + dt * (RK_B[0] * k1 + RK_B[1] * k2
                      + RK_B[2] * k3 + RK_B[3] * k4)
    return f_new, 4


def ferk_step(grid: Grid, f: Array, dt: float, gamma: Array,
              history_ex, history_ey):
    """One 3/8-RK4 step with stage fields reconstructed from the history.

    ``history_ex/ey`` are newest-first four-field lists.  Only the new
    endpoint field is solved.
    """
    ehat_x = [sum(gamma[i, l] * history_ex[l] for l in range(4))
              for i in range(4)]
    ehat_y = [sum(gamma[i, l] * history_ey[l] for l in range(4))
              for i in range(4)]
    k1 = rhs_with_field(grid, f, ehat_x[0], ehat_y[0])
    y2 = f + dt * RK_A[1, 0] * k1
    k2 = rhs_with_field(grid, y2, ehat_x[1], ehat_y[1])
    y3 = f + dt * (RK_A[2, 0] * k1 + RK_A[2, 1] * k2)
    k3 = rhs_with_field(grid, y3, ehat_x[2], ehat_y[2])
    y4 = f + dt * (RK_A[3, 0] * k1 + RK_A[3, 1] * k2
                   + RK_A[3, 2] * k3)
    k4 = rhs_with_field(grid, y4, ehat_x[3], ehat_y[3])
    f_new = f + dt * (RK_B[0] * k1 + RK_B[1] * k2
                      + RK_B[2] * k3 + RK_B[3] * k4)
    ex_new, ey_new = poisson_field(grid, f_new)
    return f_new, ex_new, ey_new, 1


def diagnostics(grid: Grid, f: Array, ex: Array, ey: Array) -> dict:
    vx, vy = velocity_mesh(grid)
    cell_x = grid.dx * grid.dy
    mass = cell_x * grid.dvx * grid.dvy * float(np.sum(f))
    momentum_x = cell_x * grid.dvx * grid.dvy * float(np.sum(vx * f))
    momentum_y = cell_x * grid.dvx * grid.dvy * float(np.sum(vy * f))
    kinetic = 0.5 * cell_x * grid.dvx * grid.dvy * float(
        np.sum((vx * vx + vy * vy) * f))
    field_energy = 0.5 * cell_x * float(np.sum(ex * ex + ey * ey))
    e_l2 = math.sqrt(cell_x * float(np.sum(ex * ex + ey * ey)))
    return {
        "mass": mass,
        "momentum_x": momentum_x,
        "momentum_y": momentum_y,
        "kinetic_energy": kinetic,
        "field_energy": field_energy,
        "total_energy": kinetic + field_energy,
        "electric_l2": e_l2,
    }


def integrate(grid: Grid, f0: Array, dt: float, steps: int, method: str,
              record_every: int, progress: bool = False,
              label: str = "") -> dict:
    f = np.array(f0, copy=True)
    ex, ey = poisson_field(grid, f)
    times = [0.0]
    records = [diagnostics(grid, f, ex, ey)]
    field_solves = 1
    report = max(1, steps // 50)
    t0 = time.perf_counter()

    if method == "full-rk4-38":
        for step in range(1, steps + 1):
            f, solves = full_stage_step(grid, f, dt)
            field_solves += solves
            if step % record_every == 0 or step == steps:
                ex, ey = poisson_field(grid, f)
                field_solves += 1
                times.append(step * dt)
                records.append(diagnostics(grid, f, ex, ey))
            if progress and (step % report == 0 or step == steps):
                _progress(label, step, steps, t0)
        return _pack(times, records, field_solves)

    gamma = GAMMAS[method]
    startup = 3
    history_ex = [ex]
    history_ey = [ey]
    # Conforming full-stage startup builds the three extra endpoint fields.
    for step in range(1, startup + 1):
        f, solves = full_stage_step(grid, f, dt)
        field_solves += solves
        ex, ey = poisson_field(grid, f)
        field_solves += 1
        history_ex.insert(0, ex)
        history_ey.insert(0, ey)
        if step % record_every == 0 or step == steps:
            times.append(step * dt)
            records.append(diagnostics(grid, f, ex, ey))
        if progress and (step % report == 0 or step == steps):
            _progress(label, step, steps, t0)
    # FERK production; the history is kept newest-first at depth four.
    for step in range(startup + 1, steps + 1):
        f, ex, ey, solves = ferk_step(
            grid, f, dt, gamma, history_ex[:4], history_ey[:4])
        field_solves += solves
        history_ex = [ex] + history_ex[:3]
        history_ey = [ey] + history_ey[:3]
        if step % record_every == 0 or step == steps:
            times.append(step * dt)
            records.append(diagnostics(grid, f, ex, ey))
        if progress and (step % report == 0 or step == steps):
            _progress(label, step, steps, t0)
    return _pack(times, records, field_solves)


def _pack(times, records, field_solves) -> dict:
    keys = records[0].keys()
    series = {k: [r[k] for r in records] for k in keys}
    e0 = series["total_energy"][0]
    m0 = series["mass"][0]
    return {
        "time": times,
        **series,
        "field_solves": field_solves,
        "max_rel_mass_drift": max(
            abs(m - m0) / abs(m0) for m in series["mass"]),
        "max_rel_energy_drift": max(
            abs(e - e0) / abs(e0) for e in series["total_energy"]),
    }


def relative_trace_error(reference: dict, candidate: dict) -> float:
    ref = np.array(reference["electric_l2"])
    cand = np.array(candidate["electric_l2"])
    n = min(ref.shape[0], cand.shape[0])
    denom = math.sqrt(float(np.sum(ref[:n] ** 2)))
    return math.sqrt(float(np.sum((cand[:n] - ref[:n]) ** 2))) / denom


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--ny", type=int, default=16)
    parser.add_argument("--nvx", type=int, default=32)
    parser.add_argument("--nvy", type=int, default=32)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--tfinal", type=float, default=20.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--reference-refine", type=int, default=4)
    parser.add_argument("--record-every", type=int, default=2)
    parser.add_argument("--methods", nargs="+",
                        default=["cubic-ferk4"])
    parser.add_argument("--no-progress", dest="progress", action="store_false",
                        help="Disable the progress bar (default: on).")
    parser.set_defaults(progress=True)
    parser.add_argument("--output", default=None)
    return parser


def run(args) -> dict:
    length = 2.0 * math.pi / args.k_wave
    grid = make_grid(args.nx, args.ny, args.nvx, args.nvy, length, args.vmax)
    f0 = landau_initial(grid, args.alpha, args.k_wave, args.k_wave)

    progress = getattr(args, "progress", True)
    dt_ref = args.dt / args.reference_refine
    steps_ref = int(round(args.tfinal / dt_ref))
    reference = integrate(grid, f0, dt_ref, steps_ref, "full-rk4-38",
                          args.record_every * args.reference_refine,
                          progress=progress, label="reference")

    steps = int(round(args.tfinal / args.dt))
    candidates = {"full-rk4-38": integrate(grid, f0, args.dt, steps, "full-rk4-38",
                                        args.record_every, progress=progress,
                                        label="full-rk4-38")}
    for method in args.methods:
        candidates[method] = integrate(grid, f0, args.dt, steps, method,
                                       args.record_every, progress=progress,
                                       label=method)

    comparison = {name: relative_trace_error(reference, rec)
                  for name, rec in candidates.items()}
    return {
        "configuration": {
            "nx": args.nx, "ny": args.ny, "nvx": args.nvx, "nvy": args.nvy,
            "vmax": args.vmax, "k_wave": args.k_wave, "alpha": args.alpha,
            "length": length, "tfinal": args.tfinal,
            "dt_candidate": args.dt, "dt_reference": dt_ref,
        },
        "reference": reference,
        "candidates": candidates,
        "relative_trace_error_vs_reference": comparison,
    }


def main() -> None:
    args = build_parser().parse_args()
    payload = run(args)
    cfg = payload["configuration"]
    print(f"grid {cfg['nx']}x{cfg['ny']}x{cfg['nvx']}x{cfg['nvy']} "
          f"L={cfg['length']:.4f} dt={cfg['dt_candidate']} "
          f"dt_ref={cfg['dt_reference']}")
    print(f"reference: mass drift {payload['reference']['max_rel_mass_drift']:.2e} "
          f"energy drift {payload['reference']['max_rel_energy_drift']:.2e} "
          f"field solves {payload['reference']['field_solves']}")
    for name, rec in payload["candidates"].items():
        print(f"{name:16s} rel_trace={payload['relative_trace_error_vs_reference'][name]:.3e} "
              f"mass={rec['max_rel_mass_drift']:.2e} "
              f"energy={rec['max_rel_energy_drift']:.2e} "
              f"solves={rec['field_solves']}")
    if args.output is not None:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(args.output)


if __name__ == "__main__":
    main()
