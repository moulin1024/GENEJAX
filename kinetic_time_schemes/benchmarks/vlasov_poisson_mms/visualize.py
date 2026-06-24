"""Animate the Vlasov-Poisson MMS exact phase-space dynamics."""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np

from ...mms.vlasov_poisson.problem import (
    ModelParams,
    exact_distribution,
    field_solve,
    make_grid,
)


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--nv", type=int, default=96)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--tfinal", type=float, default=1.2)
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--force-coupling", type=float, default=1.0)
    parser.add_argument("--density-amp", type=float, default=0.32)
    parser.add_argument("--flow-amp", type=float, default=0.42)
    parser.add_argument("--temp-amp", type=float, default=0.28)
    parser.add_argument("--ripple-amp", type=float, default=0.18)
    parser.add_argument("--output", type=str,
                        default="/tmp/vlasov_poisson_mms_exact.gif")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    grid = make_grid(args.nx, args.nv, args.vmax)
    params = ModelParams(force_coupling=args.force_coupling,
                         density_amp=args.density_amp,
                         flow_amp=args.flow_amp,
                         temp_amp=args.temp_amp,
                         ripple_amp=args.ripple_amp)
    times = np.linspace(0.0, args.tfinal, args.frames)

    samples = [exact_distribution(grid, params, time) for time in times]
    fields = [field_solve(grid, params, sample) for sample in samples]
    f_min = min(float(np.min(sample)) for sample in samples)
    f_max = max(float(np.max(sample)) for sample in samples)
    density_min = min(float(np.min(field.density)) for field in fields)
    density_max = max(float(np.max(field.density)) for field in fields)
    phi_abs = max(float(np.max(np.abs(field.phi))) for field in fields)
    e_abs = max(float(np.max(np.abs(field.efield))) for field in fields)

    fig = plt.figure(figsize=(11.0, 5.8), constrained_layout=True)
    grid_spec = fig.add_gridspec(3, 2, width_ratios=(1.35, 1.0))
    ax_phase = fig.add_subplot(grid_spec[:, 0])
    ax_density = fig.add_subplot(grid_spec[0, 1])
    ax_phi = fig.add_subplot(grid_spec[1, 1])
    ax_e = fig.add_subplot(grid_spec[2, 1])

    image = ax_phase.imshow(samples[0].T,
                            origin="lower",
                            aspect="auto",
                            extent=(0.0, 2.0 * np.pi, -args.vmax, args.vmax),
                            vmin=f_min,
                            vmax=f_max,
                            cmap="magma")
    cbar = fig.colorbar(image, ax=ax_phase, pad=0.015)
    cbar.set_label("f(x, v, t)")
    ax_phase.set_xlabel("x")
    ax_phase.set_ylabel("v")

    density_line, = ax_density.plot(grid.x, fields[0].density, color="#1f77b4")
    phi_line, = ax_phi.plot(grid.x, fields[0].phi, color="#2ca02c")
    e_line, = ax_e.plot(grid.x, fields[0].efield, color="#d62728")
    for axis in (ax_density, ax_phi, ax_e):
        axis.set_xlim(0.0, 2.0 * np.pi)
        axis.grid(True, alpha=0.25)
    ax_density.set_ylim(density_min - 0.05, density_max + 0.05)
    ax_phi.set_ylim(-1.08 * phi_abs, 1.08 * phi_abs)
    ax_e.set_ylim(-1.08 * e_abs, 1.08 * e_abs)
    ax_density.set_ylabel("density")
    ax_phi.set_ylabel("phi")
    ax_e.set_ylabel("E")
    ax_e.set_xlabel("x")
    title = fig.suptitle("")

    def update(frame: int):
        field = fields[frame]
        image.set_data(samples[frame].T)
        density_line.set_ydata(field.density)
        phi_line.set_ydata(field.phi)
        e_line.set_ydata(field.efield)
        title.set_text(f"Vlasov-Poisson MMS exact solution, t = {times[frame]:.3f}")
        return image, density_line, phi_line, e_line, title

    animation = FuncAnimation(fig,
                              update,
                              frames=len(times),
                              interval=1000 / args.fps,
                              blit=False)
    animation.save(args.output, writer=PillowWriter(fps=args.fps))
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
