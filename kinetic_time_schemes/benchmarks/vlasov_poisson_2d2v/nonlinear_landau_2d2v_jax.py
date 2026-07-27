"""GPU-ready JAX port of the 2D2V Vlasov--Poisson nonlinear Landau solver.

Numerically identical (in float64) to the NumPy reference
``nonlinear_landau_2d2v.py``, but written for ``jax.jit`` + ``lax.scan`` so the
whole trajectory compiles to a single device program and runs on GPU at high
resolution.  JAX dispatches to the available accelerator automatically; select
one explicitly with, e.g., ``JAX_PLATFORMS=cuda``.  Use ``--no-x64`` for
float32 throughput on GPUs where double precision is slow.

Discretization (matches the NumPy solver and the vortex benchmarks): Fourier
collocation in ``x, y, vx, vy``; charge ``1 - int f dv``; diagonal Fourier
Poisson ``phi_hat = charge_hat / k^2``; ``E = -grad phi``;
``d_t f = -(v . grad_x f - E . grad_v f)``.  Methods share the 3/8-RK4
tableau and differ only in the stage field: ``full-rk4-38`` solves each stage
field and ``cubic-ferk4`` reconstructs it from four endpoint fields.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax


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

RK_A = ((0.0, 0.0, 0.0, 0.0),
        (1.0 / 3.0, 0.0, 0.0, 0.0),
        (-1.0 / 3.0, 1.0, 0.0, 0.0),
        (1.0, -1.0, 1.0, 0.0))
RK_B = (1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0)
GAMMA = {
    "cubic-ferk4": (
        (1.0, 0.0, 0.0, 0.0),
        (140.0 / 81.0, -35.0 / 27.0, 20.0 / 27.0, -14.0 / 81.0),
        (220.0 / 81.0, -88.0 / 27.0, 55.0 / 27.0, -40.0 / 81.0),
        (4.0, -6.0, 4.0, -1.0),
    ),
}


class Grid(NamedTuple):
    nx: int
    ny: int
    nvx: int
    nvy: int
    length: float
    vmax: float
    dx: float
    dy: float
    dvx: float
    dvy: float
    kx: jnp.ndarray
    ky: jnp.ndarray
    kvx: jnp.ndarray
    kvy: jnp.ndarray
    vx4: jnp.ndarray
    vy4: jnp.ndarray
    x4: jnp.ndarray
    y4: jnp.ndarray


def make_grid(nx, ny, nvx, nvy, length, vmax) -> Grid:
    x = length * jnp.arange(nx) / nx
    y = length * jnp.arange(ny) / ny
    vx = jnp.linspace(-vmax, vmax, nvx, endpoint=False)
    vy = jnp.linspace(-vmax, vmax, nvy, endpoint=False)
    dx, dy = length / nx, length / ny
    dvx, dvy = 2.0 * vmax / nvx, 2.0 * vmax / nvy
    twopi = 2.0 * math.pi
    return Grid(
        nx, ny, nvx, nvy, length, vmax, dx, dy, dvx, dvy,
        kx=twopi * jnp.fft.fftfreq(nx, d=dx),
        ky=twopi * jnp.fft.fftfreq(ny, d=dy),
        kvx=twopi * jnp.fft.fftfreq(nvx, d=dvx),
        kvy=twopi * jnp.fft.fftfreq(nvy, d=dvy),
        vx4=vx.reshape(1, 1, nvx, 1),
        vy4=vy.reshape(1, 1, 1, nvy),
        x4=x.reshape(nx, 1, 1, 1),
        y4=y.reshape(1, ny, 1, 1),
    )


def _deriv(value, wave_numbers, axis):
    shape = [1] * value.ndim
    shape[axis] = wave_numbers.shape[0]
    k = wave_numbers.reshape(tuple(shape))
    return jnp.fft.ifft(1j * k * jnp.fft.fft(value, axis=axis), axis=axis).real


def integrate_velocity(g: Grid, value):
    return g.dvx * g.dvy * jnp.sum(value, axis=(2, 3))


def poisson_field(g: Grid, f):
    density = integrate_velocity(g, f)
    charge_hat = jnp.fft.fft2(1.0 - density)
    kx = g.kx.reshape(g.nx, 1)
    ky = g.ky.reshape(1, g.ny)
    k2 = kx * kx + ky * ky
    mask = k2 > 1.0e-14
    phi_hat = jnp.where(mask, charge_hat / jnp.where(mask, k2, 1.0), 0.0)
    ex = jnp.fft.ifft2(-1j * kx * phi_hat).real
    ey = jnp.fft.ifft2(-1j * ky * phi_hat).real
    return ex, ey


def landau_initial(g: Grid, alpha, kx_mode, ky_mode):
    maxwellian = jnp.exp(-0.5 * (g.vx4 ** 2 + g.vy4 ** 2)) / (2.0 * math.pi)
    perturbation = 1.0 + alpha * (jnp.cos(kx_mode * g.x4) + jnp.cos(ky_mode * g.y4))
    f = perturbation * maxwellian
    return f / jnp.mean(integrate_velocity(g, f))


def rhs_with_field(g: Grid, f, ex, ey):
    return -(g.vx4 * _deriv(f, g.kx, 0)
             + g.vy4 * _deriv(f, g.ky, 1)
             - ex[:, :, None, None] * _deriv(f, g.kvx, 2)
             - ey[:, :, None, None] * _deriv(f, g.kvy, 3))


def full_stage_step(g: Grid, f, dt):
    ex1, ey1 = poisson_field(g, f)
    k1 = rhs_with_field(g, f, ex1, ey1)
    y2 = f + dt * RK_A[1][0] * k1
    ex2, ey2 = poisson_field(g, y2)
    k2 = rhs_with_field(g, y2, ex2, ey2)
    y3 = f + dt * (RK_A[2][0] * k1 + RK_A[2][1] * k2)
    ex3, ey3 = poisson_field(g, y3)
    k3 = rhs_with_field(g, y3, ex3, ey3)
    y4 = f + dt * (RK_A[3][0] * k1 + RK_A[3][1] * k2 + RK_A[3][2] * k3)
    ex4, ey4 = poisson_field(g, y4)
    k4 = rhs_with_field(g, y4, ex4, ey4)
    return f + dt * (RK_B[0] * k1 + RK_B[1] * k2
                     + RK_B[2] * k3 + RK_B[3] * k4)


def ferk_step(g: Grid, f, dt, gamma, hist_ex, hist_ey):
    # hist_* and ehat_* have four newest-first history/stage entries.
    ehat_x = gamma @ hist_ex.reshape(4, -1)
    ehat_y = gamma @ hist_ey.reshape(4, -1)
    ehat_x = ehat_x.reshape(4, g.nx, g.ny)
    ehat_y = ehat_y.reshape(4, g.nx, g.ny)
    k1 = rhs_with_field(g, f, ehat_x[0], ehat_y[0])
    y2 = f + dt * RK_A[1][0] * k1
    k2 = rhs_with_field(g, y2, ehat_x[1], ehat_y[1])
    y3 = f + dt * (RK_A[2][0] * k1 + RK_A[2][1] * k2)
    k3 = rhs_with_field(g, y3, ehat_x[2], ehat_y[2])
    y4 = f + dt * (RK_A[3][0] * k1 + RK_A[3][1] * k2 + RK_A[3][2] * k3)
    k4 = rhs_with_field(g, y4, ehat_x[3], ehat_y[3])
    f_new = f + dt * (RK_B[0] * k1 + RK_B[1] * k2
                      + RK_B[2] * k3 + RK_B[3] * k4)
    ex_new, ey_new = poisson_field(g, f_new)
    return f_new, ex_new, ey_new


def diagnostics(g: Grid, f, ex, ey):
    cell_x = g.dx * g.dy
    cell_v = g.dvx * g.dvy
    mass = cell_x * cell_v * jnp.sum(f)
    kinetic = 0.5 * cell_x * cell_v * jnp.sum((g.vx4 ** 2 + g.vy4 ** 2) * f)
    field_energy = 0.5 * cell_x * jnp.sum(ex * ex + ey * ey)
    e_l2 = jnp.sqrt(cell_x * jnp.sum(ex * ex + ey * ey))
    return {
        "mass": mass,
        "kinetic_energy": kinetic,
        "field_energy": field_energy,
        "total_energy": kinetic + field_energy,
        "electric_l2": e_l2,
    }


def build_solver(g: Grid):
    """Return chunked integrators for this grid.

    The trajectory is advanced in compiled ``lax.scan`` chunks; progress is
    reported on the host between chunks, so the per-chunk device program still
    runs without host synchronization.
    """

    @functools.partial(jax.jit, static_argnames="n")
    def chunk_full(f, dt, n):
        def body(f, _):
            f = full_stage_step(g, f, dt)
            ex, ey = poisson_field(g, f)
            return f, diagnostics(g, f, ex, ey)
        return lax.scan(body, f, None, length=n)

    @functools.partial(jax.jit, static_argnames="n")
    def chunk_ferk(carry, dt, gamma, n):
        def body(carry, _):
            f, hx, hy = carry
            f_new, exn, eyn = ferk_step(g, f, dt, gamma, hx, hy)
            hx = jnp.concatenate([exn[None], hx[:3]])
            hy = jnp.concatenate([eyn[None], hy[:3]])
            return (f_new, hx, hy), diagnostics(g, f_new, exn, eyn)
        return lax.scan(body, carry, None, length=n)

    def _drive(chunk_fn, carry, steps, head, label, progress):
        parts = list(head)
        done, t0 = 0, time.perf_counter()
        chunk = max(1, steps // 50)
        while done < steps:
            n = min(chunk, steps - done)
            carry, d = chunk_fn(carry, n)
            jax.block_until_ready(d["mass"])
            parts.append(d)
            done += n
            if progress:
                _progress(label, done, steps, t0)
        keys = parts[0].keys()
        traces = {k: jnp.concatenate([p[k] if p[k].ndim else p[k][None]
                                      for p in parts]) for k in keys}
        return carry, traces

    def integrate_full(f0, dt, steps, progress=False, label="full"):
        ex0, ey0 = poisson_field(g, f0)
        d0 = diagnostics(g, f0, ex0, ey0)
        f_final, traces = _drive(
            lambda c, n: chunk_full(c, dt, n), f0, steps, [d0], label, progress)
        return f_final, traces

    def integrate_ferk(f0, dt, gamma, steps, progress=False, label="ferk"):
        ex0, ey0 = poisson_field(g, f0)
        d0 = diagnostics(g, f0, ex0, ey0)
        f1 = full_stage_step(g, f0, dt)
        e1x, e1y = poisson_field(g, f1)
        d1 = diagnostics(g, f1, e1x, e1y)
        f2 = full_stage_step(g, f1, dt)
        e2x, e2y = poisson_field(g, f2)
        d2 = diagnostics(g, f2, e2x, e2y)
        f3 = full_stage_step(g, f2, dt)
        e3x, e3y = poisson_field(g, f3)
        d3 = diagnostics(g, f3, e3x, e3y)
        carry = (f3, jnp.stack([e3x, e2x, e1x, ex0]),
                 jnp.stack([e3y, e2y, e1y, ey0]))
        (f_final, _, _), traces = _drive(
            lambda c, n: chunk_ferk(c, dt, gamma, n), carry, steps - 3,
            [d0, d1, d2, d3], label, progress)
        return f_final, traces

    return integrate_full, integrate_ferk


def _drifts(traces):
    m = traces["mass"]
    e = traces["total_energy"]
    return (float(jnp.max(jnp.abs(m - m[0])) / jnp.abs(m[0])),
            float(jnp.max(jnp.abs(e - e[0])) / jnp.abs(e[0])))


def relative_trace_error(ref_e, cand_e):
    n = min(ref_e.shape[0], cand_e.shape[0])
    return float(jnp.sqrt(jnp.sum((cand_e[:n] - ref_e[:n]) ** 2)
                          / jnp.sum(ref_e[:n] ** 2)))


def run(args) -> dict:
    length = 2.0 * math.pi / args.k_wave
    g = make_grid(args.nx, args.ny, args.nvx, args.nvy, length, args.vmax)
    f0 = landau_initial(g, args.alpha, args.k_wave, args.k_wave)
    integrate_full, integrate_ferk = build_solver(g)

    dt_ref = args.dt / args.reference_refine
    steps_ref = int(round(args.tfinal / dt_ref))
    steps = int(round(args.tfinal / args.dt))

    progress = getattr(args, "progress", True)
    t0 = time.perf_counter()
    _, ref_tr = integrate_full(f0, dt_ref, steps_ref,
                               progress=progress, label="reference")
    ref_tr["electric_l2"].block_until_ready()
    ref_time = time.perf_counter() - t0

    candidates = {}
    timings = {}
    t0 = time.perf_counter()
    _, full_tr = integrate_full(f0, args.dt, steps,
                                progress=progress, label="full-rk4-38")
    full_tr["electric_l2"].block_until_ready()
    timings["full-rk4-38"] = time.perf_counter() - t0
    candidates["full-rk4-38"] = full_tr
    for method in args.methods:
        gamma = jnp.array(GAMMA[method])
        t0 = time.perf_counter()
        _, tr = integrate_ferk(f0, args.dt, gamma, steps,
                               progress=progress, label=method)
        tr["electric_l2"].block_until_ready()
        timings[method] = time.perf_counter() - t0
        candidates[method] = tr

    # Reference is sampled every dt_ref; candidates every dt = refine*dt_ref.
    # Downsample the reference onto the candidate time grid so the traces align
    # for both the comparison metric and the figure.
    ref_e_full = ref_tr["electric_l2"]
    ref_e = ref_e_full[::args.reference_refine]
    ref_mass_drift, ref_energy_drift = _drifts(ref_tr)
    n_cand = steps + 1
    grid_time = [i * args.dt for i in range(n_cand)]

    def field_solves(method):
        # Four same-stage solves per full step; one endpoint solve per FERK
        # production step after three conforming full-stage startup steps.
        if method == "full-rk4-38":
            return 1 + 4 * steps
        return 1 + 4 * 3 + 3 + (steps - 3)

    result = {
        "configuration": {
            "nx": args.nx, "ny": args.ny, "nvx": args.nvx, "nvy": args.nvy,
            "vmax": args.vmax, "k_wave": args.k_wave, "alpha": args.alpha,
            "length": length, "tfinal": args.tfinal,
            "dt_candidate": args.dt, "dt_reference": dt_ref,
            "x64": jax.config.jax_enable_x64, "backend": jax.default_backend(),
        },
        "reference": {
            "time": grid_time,
            "electric_l2": [float(v) for v in ref_e],
            "max_rel_mass_drift": ref_mass_drift,
            "max_rel_energy_drift": ref_energy_drift,
            "field_solves": 1 + 4 * steps_ref,
            "wall_seconds": ref_time,
        },
        "candidates": {},
        "relative_trace_error_vs_reference": {},
    }
    for name, tr in candidates.items():
        mass_drift, energy_drift = _drifts(tr)
        rte = relative_trace_error(ref_e, tr["electric_l2"])
        result["relative_trace_error_vs_reference"][name] = rte
        result["candidates"][name] = {
            "time": grid_time,
            "electric_l2": [float(v) for v in tr["electric_l2"]],
            "relative_trace_error": rte,
            "max_rel_mass_drift": mass_drift,
            "max_rel_energy_drift": energy_drift,
            "field_solves": field_solves(name),
            "wall_seconds": timings[name],
        }
    return result


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nx", type=int, default=16)
    p.add_argument("--ny", type=int, default=16)
    p.add_argument("--nvx", type=int, default=32)
    p.add_argument("--nvy", type=int, default=32)
    p.add_argument("--vmax", type=float, default=6.0)
    p.add_argument("--k-wave", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--tfinal", type=float, default=20.0)
    p.add_argument("--dt", type=float, default=0.025)
    p.add_argument("--reference-refine", type=int, default=4)
    p.add_argument("--methods", nargs="+",
                   default=["cubic-ferk4"])
    p.add_argument("--no-x64", action="store_true",
                   help="Use float32 (faster on many GPUs).")
    p.add_argument("--no-progress", dest="progress", action="store_false",
                   help="Disable the per-chunk progress bar (default: on).")
    p.set_defaults(progress=True)
    p.add_argument("--output", default=None)
    return p


def main():
    args = build_parser().parse_args()
    if not args.no_x64:
        jax.config.update("jax_enable_x64", True)
    payload = run(args)
    cfg = payload["configuration"]
    print(f"backend={cfg['backend']} x64={cfg['x64']} "
          f"grid {cfg['nx']}x{cfg['ny']}x{cfg['nvx']}x{cfg['nvy']} "
          f"dt={cfg['dt_candidate']} dt_ref={cfg['dt_reference']}")
    ref = payload["reference"]
    print(f"reference: mass drift {ref['max_rel_mass_drift']:.2e} "
          f"energy drift {ref['max_rel_energy_drift']:.2e} "
          f"solves {ref['field_solves']} wall {ref['wall_seconds']:.2f}s")
    for name, rec in payload["candidates"].items():
        print(f"{name:16s} rel_trace={rec['relative_trace_error']:.3e} "
              f"mass={rec['max_rel_mass_drift']:.2e} "
              f"energy={rec['max_rel_energy_drift']:.2e} "
              f"solves={rec['field_solves']} wall={rec['wall_seconds']:.2f}s")
    if args.output is not None:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(args.output)


if __name__ == "__main__":
    main()
