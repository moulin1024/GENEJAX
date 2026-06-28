"""Plot only the density spectra for the analytic turbulence MMS."""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np

from ...mms.vlasov_poisson.problem import make_grid
from .analytic_turbulence_mms import (
    build_modes,
    build_parser as build_base_parser,
    moments,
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
        nx=128,
        nv=64,
        kmax=32,
        tfinal=120.0,
        nt=512,
        plot=("kinetic_time_schemes/mms/vlasov_poisson/"
              "analytic_turbulence_density_spectrum_nx128_k32_t120.png"),
        gif="",
    )
    return parser


def density_spectrum(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fluctuation = n - np.mean(n)
    spectrum = np.abs(np.fft.rfft(fluctuation)) ** 2
    k = np.fft.rfftfreq(n.size, d=1.0 / n.size)
    return k, spectrum


def main() -> None:
    args = build_parser().parse_args()
    configure_matplotlib()
    import matplotlib.pyplot as plt

    grid = make_grid(args.nx, args.nv, args.vmax)
    x = np.asarray(grid.x)
    modes = build_modes(args)
    times = np.linspace(0.0, args.tfinal, args.nt)
    n_history = np.empty((args.nt, args.nx), dtype=float)
    for index, time in enumerate(times):
        n, _u, _temp = moments(x, float(time), args, modes)
        n_history[index] = n

    snapshot_indices = [0, args.nt // 4, args.nt // 2, 3 * args.nt // 4, args.nt - 1]
    spectra = []
    k_values = None
    for index in snapshot_indices:
        k_values, spectrum = density_spectrum(n_history[index])
        spectra.append(spectrum)
    average_spectrum = np.mean([
        density_spectrum(n_history[index])[1]
        for index in range(args.nt)
    ], axis=0)

    positive = k_values > 0
    fig, ax = plt.subplots(figsize=(8.4, 5.6), constrained_layout=True)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756"]
    for index, color in zip(snapshot_indices, colors):
        ax.loglog(k_values[positive],
                  spectra[snapshot_indices.index(index)][positive],
                  color=color,
                  linewidth=1.2,
                  alpha=0.75,
                  label=f"t={times[index]:.1f}")
    ax.loglog(k_values[positive],
              average_spectrum[positive],
              color="#111111",
              linewidth=2.2,
              label="time average")
    reference = k_values[positive] ** (-args.spectral_slope)
    reference *= np.max(average_spectrum[positive]) / np.max(reference)
    ax.loglog(k_values[positive],
              reference,
              "--",
              color="#777777",
              linewidth=1.5,
              label=f"k^-{args.spectral_slope:.2f}")
    ax.set_title(
        f"Analytic turbulence MMS density spectrum "
        f"(nx={args.nx}, kmax={args.kmax}, tfinal={args.tfinal:g})"
    )
    ax.set_xlabel("k")
    ax.set_ylabel(r"$|\hat{n}_k|^2$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize="small")
    fig.savefig(args.plot, dpi=180)
    plt.close(fig)
    print(args.plot)


if __name__ == "__main__":
    main()
