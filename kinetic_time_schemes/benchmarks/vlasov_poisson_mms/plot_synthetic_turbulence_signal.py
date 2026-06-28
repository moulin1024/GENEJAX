"""Plot a synthetic broadband plasma-turbulence-like signal."""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=256)
    parser.add_argument("--nt", type=int, default=1000)
    parser.add_argument("--tfinal", type=float, default=20.0)
    parser.add_argument("--kmin", type=int, default=1)
    parser.add_argument("--kmax", type=int, default=80)
    parser.add_argument("--spectral-slope", type=float, default=5.0 / 3.0)
    parser.add_argument("--amplitude", type=float, default=0.18)
    parser.add_argument("--zonal-amplitude", type=float, default=0.06)
    parser.add_argument("--intermittency", type=float, default=0.35)
    parser.add_argument("--decorrelation", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--x-value", type=float, default=np.pi)
    parser.add_argument(
        "--output",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "synthetic_broadband_turbulence_signal.png",
    )
    return parser


def build_signal(args: argparse.Namespace):
    rng = np.random.default_rng(args.seed)
    x = np.linspace(0.0, 2.0 * np.pi, args.nx, endpoint=False)
    time = np.linspace(0.0, args.tfinal, args.nt)
    k = np.arange(args.kmin, args.kmax + 1)

    # Energy spectrum E(k) ~ k^-p, so modal amplitude ~ sqrt(E(k)).
    envelope = k.astype(float) ** (-0.5 * args.spectral_slope)
    envelope /= np.sqrt(np.sum(envelope * envelope))
    envelope *= args.amplitude

    phase0 = rng.uniform(0.0, 2.0 * np.pi, size=k.size)
    drift = (
        0.55 * k
        + 0.18 * np.sqrt(k)
        + rng.normal(0.0, 0.05, size=k.size)
    )
    nonlinear_phase = rng.uniform(0.0, 2.0 * np.pi, size=k.size)
    modulation_phase = rng.uniform(0.0, 2.0 * np.pi, size=k.size)
    modulation_rate = args.decorrelation * (0.4 + 0.9 * rng.random(k.size))

    field = np.zeros((args.nt, args.nx), dtype=float)
    for index, mode in enumerate(k):
        phase = (
            mode * x[None, :]
            - drift[index] * time[:, None]
            + phase0[index]
            + args.intermittency
            * np.sin(modulation_rate[index] * time[:, None] + nonlinear_phase[index])
        )
        slow_envelope = (
            1.0
            + args.intermittency
            * 0.55
            * np.sin(0.37 * modulation_rate[index] * time[:, None]
                     + modulation_phase[index])
        )
        field += envelope[index] * slow_envelope * np.cos(phase)

    zonal = args.zonal_amplitude * (
        np.sin(0.35 * time[:, None] + 0.7)
        + 0.45 * np.sin(0.73 * time[:, None] - 0.2)
    )
    field += zonal

    x_index = int(np.argmin(np.abs(x - args.x_value)))
    point_signal = field[:, x_index]
    spectrum = np.abs(np.fft.rfft(field[0] - np.mean(field[0]))) ** 2
    spectrum_k = np.fft.rfftfreq(args.nx, d=1.0 / args.nx)
    return {
        "x": x,
        "time": time,
        "field": field,
        "x_index": x_index,
        "x_value": float(x[x_index]),
        "point_signal": point_signal,
        "k": spectrum_k,
        "spectrum": spectrum,
        "modal_k": k,
        "modal_envelope": envelope,
    }


def write_plot(path: str, args: argparse.Namespace, data: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.4, 8.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.95))
    ax_xt = fig.add_subplot(grid[0, 0])
    ax_signal = fig.add_subplot(grid[0, 1])
    ax_snapshot = fig.add_subplot(grid[1, 0])
    ax_spectrum = fig.add_subplot(grid[1, 1])

    image = ax_xt.imshow(
        data["field"].T,
        origin="lower",
        aspect="auto",
        extent=(0.0, args.tfinal, 0.0, 2.0 * np.pi),
        cmap="RdBu_r",
    )
    fig.colorbar(image, ax=ax_xt, label="synthetic phi fluctuation")
    ax_xt.axhline(data["x_value"], color="#111111", linestyle=":", linewidth=1.0)
    ax_xt.set_title("Broadband x-t fluctuation")
    ax_xt.set_xlabel("time")
    ax_xt.set_ylabel("x")

    ax_signal.plot(data["time"], data["point_signal"], color="#1f77b4",
                   linewidth=1.3)
    ax_signal.set_title(
        f"Reference point signal, x = {data['x_value']:.3f}")
    ax_signal.set_xlabel("time")
    ax_signal.set_ylabel("phi'(x*, t)")
    ax_signal.grid(True, alpha=0.25)

    snapshots = [0, len(data["time"]) // 3, 2 * len(data["time"]) // 3, -1]
    for index in snapshots:
        ax_snapshot.plot(data["x"], data["field"][index],
                         linewidth=1.2,
                         label=f"t={data['time'][index]:.2f}")
    ax_snapshot.axvline(data["x_value"], color="#777777", linestyle=":",
                        linewidth=1.0)
    ax_snapshot.set_title("Spatial snapshots")
    ax_snapshot.set_xlabel("x")
    ax_snapshot.set_ylabel("phi'(x,t)")
    ax_snapshot.grid(True, alpha=0.25)
    ax_snapshot.legend(fontsize="small")

    positive = data["k"] > 0
    ax_spectrum.loglog(data["k"][positive],
                       data["spectrum"][positive],
                       color="#111111",
                       linewidth=1.6,
                       label="snapshot spectrum")
    modal_power = data["modal_envelope"] ** 2
    modal_power *= np.max(data["spectrum"][positive]) / np.max(modal_power)
    ax_spectrum.loglog(data["modal_k"],
                       modal_power,
                       "--",
                       color="#f58518",
                       linewidth=1.5,
                       label=f"k^-{args.spectral_slope:.2f} target")
    ax_spectrum.set_title("Broad wave-number content")
    ax_spectrum.set_xlabel("k")
    ax_spectrum.set_ylabel("power")
    ax_spectrum.grid(True, which="both", alpha=0.25)
    ax_spectrum.legend(fontsize="small")

    fig.suptitle(
        f"Synthetic broadband plasma-turbulence-like signal "
        f"(k={args.kmin}..{args.kmax}, seed={args.seed})"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    data = build_signal(args)
    write_plot(args.output, args, data)
    print(args.output)
    print(f"x_index={data['x_index']} x={data['x_value']:.12g}")
    print(f"signal_std={float(np.std(data['point_signal'])):.12e}")
    print(f"signal_min={float(np.min(data['point_signal'])):.12e}")
    print(f"signal_max={float(np.max(data['point_signal'])):.12e}")


if __name__ == "__main__":
    main()
