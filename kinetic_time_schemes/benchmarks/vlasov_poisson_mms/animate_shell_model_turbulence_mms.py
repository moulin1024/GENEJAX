"""Animate the shell-model-driven local-Maxwellian turbulence MMS."""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np

from ...mms.vlasov_poisson.problem import make_grid
from .plot_shell_model_turbulence_mms import (
    build_parser as build_base_parser,
    distribution_from_fields,
    integrate_shell_model,
    mode_metadata,
    shell_modulated_fields,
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
        nx=192,
        nv=128,
        nt=80,
        output=("kinetic_time_schemes/mms/vlasov_poisson/"
                "shell_model_local_maxwellian_turbulence_mms.gif"),
    )
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--fps", type=int, default=16)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.nt = args.frames
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    grid = make_grid(args.nx, args.nv, args.vmax)
    times, _k_shell, shell_history = integrate_shell_model(args)
    meta = mode_metadata(args)
    fields = shell_modulated_fields(args, times, np.asarray(grid.x),
                                    shell_history, meta)
    samples = [
        distribution_from_fields(grid, args, fields, index)[0]
        for index in range(times.size)
    ]
    f_min = min(float(np.min(sample)) for sample in samples)
    f_max = max(float(np.max(sample)) for sample in samples)

    fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    image = ax.imshow(
        samples[0].T,
        origin="lower",
        aspect="auto",
        extent=(0.0, 2.0 * np.pi, -args.vmax, args.vmax),
        vmin=f_min,
        vmax=f_max,
        cmap="magma",
    )
    cbar = fig.colorbar(image, ax=ax, pad=0.015)
    cbar.set_label("f(x,v,t)")
    ax.set_xlabel("x")
    ax.set_ylabel("v")
    title = ax.set_title("")

    def update(frame: int):
        image.set_data(samples[frame].T)
        title.set_text(
            f"Shell-model local-Maxwellian turbulence MMS, t = {times[frame]:.3f}"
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
    print(f"f_min={f_min:.12e}")
    print(f"f_max={f_max:.12e}")


if __name__ == "__main__":
    main()
