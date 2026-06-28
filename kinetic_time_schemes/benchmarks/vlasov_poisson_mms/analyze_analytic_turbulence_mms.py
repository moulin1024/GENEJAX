"""Analyze spectra and temporal statistics of the analytic turbulence MMS."""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np

from ...mms.vlasov_poisson.problem import make_grid, poisson_solve
from .analytic_turbulence_mms import (
    build_modes,
    build_parser as build_base_parser,
    density,
    distribution,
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
              "analytic_turbulence_mms_analysis_nx128_k32_t120.png"),
        gif="",
    )
    return parser


def power_spectrum_x(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = value - np.mean(value)
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    k = np.fft.rfftfreq(value.size, d=1.0 / value.size)
    return k, spectrum


def autocorrelation(signal: np.ndarray) -> np.ndarray:
    centered = signal - np.mean(signal)
    corr = np.correlate(centered, centered, mode="full")[signal.size - 1:]
    if corr[0] != 0.0:
        corr = corr / corr[0]
    return corr


def main() -> None:
    args = build_parser().parse_args()
    configure_matplotlib()
    import matplotlib.pyplot as plt

    grid = make_grid(args.nx, args.nv, args.vmax)
    modes = build_modes(args)
    x = np.asarray(grid.x)
    times = np.linspace(0.0, args.tfinal, args.nt)
    x_index = int(np.argmin(np.abs(x - args.x_value)))
    v_index = int(np.argmin(np.abs(np.asarray(grid.v) - args.v_value)))

    n_history = np.empty((args.nt, args.nx), dtype=float)
    u_history = np.empty_like(n_history)
    t_history = np.empty_like(n_history)
    phi_history = np.empty_like(n_history)
    point_signal = np.empty(args.nt, dtype=float)

    for index, time in enumerate(times):
        n, u, temp = moments(x, float(time), args, modes)
        f = distribution(grid, float(time), args, modes)
        rho = density(grid, f)
        phi = poisson_solve(grid, rho - np.mean(rho))
        n_history[index] = n
        u_history[index] = u
        t_history[index] = temp
        phi_history[index] = phi
        point_signal[index] = f[x_index, v_index]

    snapshot_indices = [0, args.nt // 3, 2 * args.nt // 3, args.nt - 1]
    k_values = None
    spectra = {"n": [], "u": [], "T": [], "phi": []}
    for index in snapshot_indices:
        for name, history in (
            ("n", n_history),
            ("u", u_history),
            ("T", t_history),
            ("phi", phi_history),
        ):
            k, spectrum = power_spectrum_x(history[index])
            k_values = k
            spectra[name].append(spectrum)

    positive = k_values > 0
    average_n_spectrum = np.mean(
        [power_spectrum_x(row)[1] for row in n_history],
        axis=0,
    )
    average_phi_spectrum = np.mean(
        [power_spectrum_x(row)[1] for row in phi_history],
        axis=0,
    )

    temporal = np.abs(np.fft.rfft(point_signal - np.mean(point_signal))) ** 2
    frequency = np.fft.rfftfreq(args.nt, d=times[1] - times[0])
    corr = autocorrelation(point_signal)
    lags = np.arange(corr.size) * (times[1] - times[0])

    fig = plt.figure(figsize=(13.6, 10.0), constrained_layout=True)
    spec = fig.add_gridspec(3, 2)
    ax_spectra = fig.add_subplot(spec[0, 0])
    ax_heat = fig.add_subplot(spec[0, 1])
    ax_avg = fig.add_subplot(spec[1, 0])
    ax_temporal = fig.add_subplot(spec[1, 1])
    ax_corr = fig.add_subplot(spec[2, 0])
    ax_moments = fig.add_subplot(spec[2, 1])

    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    for snapshot, color in zip(snapshot_indices, colors):
        ax_spectra.loglog(k_values[positive],
                          spectra["n"][snapshot_indices.index(snapshot)][positive],
                          color=color,
                          linewidth=1.3,
                          label=f"t={times[snapshot]:.1f}")
    ax_spectra.set_title("Density spectra at selected times")
    ax_spectra.set_xlabel("k")
    ax_spectra.set_ylabel("power")
    ax_spectra.grid(True, which="both", alpha=0.25)
    ax_spectra.legend(fontsize="small")

    n_fluct = n_history - np.mean(n_history, axis=1)[:, None]
    n_fft = np.abs(np.fft.rfft(n_fluct, axis=1)) ** 2
    image = ax_heat.imshow(np.log10(n_fft[:, positive].T + 1.0e-30),
                           origin="lower",
                           aspect="auto",
                           extent=(0.0, args.tfinal,
                                   k_values[positive][0],
                                   k_values[positive][-1]),
                           cmap="viridis")
    fig.colorbar(image, ax=ax_heat, label="log10 density power")
    ax_heat.set_title("Density spectrum evolution")
    ax_heat.set_xlabel("time")
    ax_heat.set_ylabel("k")

    ax_avg.loglog(k_values[positive], average_n_spectrum[positive],
                  color="#111111", linewidth=1.6, label="average n")
    ax_avg.loglog(k_values[positive], average_phi_spectrum[positive],
                  color="#1f77b4", linewidth=1.6, label="average phi")
    target = k_values[positive] ** (-args.spectral_slope)
    target *= np.max(average_n_spectrum[positive]) / np.max(target)
    ax_avg.loglog(k_values[positive], target, "--", color="#f58518",
                  label=f"k^-{args.spectral_slope:.2f}")
    ax_avg.set_title("Time-averaged spectra")
    ax_avg.set_xlabel("k")
    ax_avg.set_ylabel("power")
    ax_avg.grid(True, which="both", alpha=0.25)
    ax_avg.legend(fontsize="small")

    freq_positive = frequency > 0
    ax_temporal.loglog(frequency[freq_positive],
                       temporal[freq_positive],
                       color="#9467bd",
                       linewidth=1.5)
    ax_temporal.set_title(f"Temporal spectrum at x={grid.x[x_index]:.3f}, v={grid.v[v_index]:.3f}")
    ax_temporal.set_xlabel("frequency")
    ax_temporal.set_ylabel("power")
    ax_temporal.grid(True, which="both", alpha=0.25)

    ax_corr.plot(lags, corr, color="#1f77b4", linewidth=1.4)
    ax_corr.axhline(0.0, color="#333333", linewidth=0.8)
    ax_corr.set_xlim(0.0, min(args.tfinal, 40.0))
    ax_corr.set_title("Point-signal autocorrelation")
    ax_corr.set_xlabel("lag")
    ax_corr.set_ylabel("correlation")
    ax_corr.grid(True, alpha=0.25)

    final_index = snapshot_indices[-1]
    ax_moments.plot(x, n_history[final_index], label="n", color="#4c78a8")
    ax_moments.plot(x, u_history[final_index], label="u", color="#f58518")
    ax_moments.plot(x, t_history[final_index], label="T", color="#54a24b")
    ax_moments.plot(x, phi_history[final_index], label="phi", color="#b279a2")
    ax_moments.axvline(grid.x[x_index], color="#777777", linestyle=":",
                       linewidth=1.0)
    ax_moments.set_title(f"Final fields at t={times[final_index]:.1f}")
    ax_moments.set_xlabel("x")
    ax_moments.grid(True, alpha=0.25)
    ax_moments.legend(fontsize="small")

    fig.suptitle(
        f"Analytic turbulence MMS spectra/statistics, nx={args.nx}, "
        f"kmax={args.kmax}, tfinal={args.tfinal}"
    )
    fig.savefig(args.plot, dpi=180)
    plt.close(fig)

    print(args.plot)
    print(f"x_index={x_index} x={float(grid.x[x_index]):.12g}")
    print(f"v_index={v_index} v={float(grid.v[v_index]):.12g}")
    print(f"point_std={float(np.std(point_signal)):.12e}")
    print(f"corr_first_negative_lag={float(lags[np.argmax(corr < 0.0)]) if np.any(corr < 0.0) else float('nan'):.12e}")


if __name__ == "__main__":
    main()
