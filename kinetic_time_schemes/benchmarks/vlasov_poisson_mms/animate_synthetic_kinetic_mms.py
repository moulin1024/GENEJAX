"""Animate the synthetic resonant-filament kinetic MMS in phase space."""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np

from ...mms.vlasov_poisson.problem import make_grid
from .plot_synthetic_kinetic_mms import (
    build_parser as build_base_parser,
    fluctuation_g,
    mode_data,
)


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def build_parser() -> argparse.ArgumentParser:
    base = build_base_parser()
    parser = argparse.ArgumentParser(description=__doc__)
    for action in base._actions:
        if not action.option_strings or action.dest == "help":
            continue
        kwargs = {
            "dest": action.dest,
            "default": action.default,
            "type": getattr(action, "type", None),
            "choices": getattr(action, "choices", None),
            "help": argparse.SUPPRESS,
        }
        if isinstance(action, argparse._StoreAction):
            parser.add_argument(*action.option_strings, **kwargs)
    parser.set_defaults(
        nx=256,
        nv=256,
        tfinal=8.0,
        velocity_model="resonant-filaments",
        output=("kinetic_time_schemes/mms/vlasov_poisson/"
                "synthetic_kinetic_mms_resonant_filaments.gif"),
    )
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--fps", type=int, default=16)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    grid = make_grid(args.nx, args.nv, args.vmax)
    modes = mode_data(args)
    x = np.asarray(grid.x)
    v = np.asarray(grid.v)
    times = np.linspace(0.0, args.tfinal, args.frames)

    samples = [
        args.epsilon * fluctuation_g(x, v, float(time), args, modes)
        for time in times
    ]
    abs_max = max(float(np.max(np.abs(sample))) for sample in samples)

    fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    image = ax.imshow(
        samples[0].T,
        origin="lower",
        aspect="auto",
        extent=(0.0, 2.0 * np.pi, -args.vmax, args.vmax),
        vmin=-abs_max,
        vmax=abs_max,
        cmap="RdBu_r",
    )
    cbar = fig.colorbar(image, ax=ax, pad=0.015)
    cbar.set_label("log(f / F0)")
    ax.set_xlabel("x")
    ax.set_ylabel("v")
    title = ax.set_title("")

    def update(frame: int):
        image.set_data(samples[frame].T)
        title.set_text(
            f"Synthetic resonant-filament kinetic MMS, t = {times[frame]:.3f}"
        )
        return image, title

    animation = FuncAnimation(
        fig,
        update,
        frames=len(times),
        interval=1000 / args.fps,
        blit=False,
    )
    animation.save(args.output, writer=PillowWriter(fps=args.fps))
    plt.close(fig)
    print(args.output)
    print(f"frames={args.frames} fps={args.fps} nx={args.nx} nv={args.nv}")
    print(f"log_abs_max={abs_max:.12e}")


if __name__ == "__main__":
    main()
