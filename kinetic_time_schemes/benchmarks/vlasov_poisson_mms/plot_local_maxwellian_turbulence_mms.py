"""Plot a broadband local-Maxwellian MMS with weak Hermite kinetic ripple."""

from __future__ import annotations

import argparse
import math
import os
import tempfile

import numpy as np

from ...mms.vlasov_poisson.problem import make_grid, poisson_solve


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
    parser.add_argument("--nv", type=int, default=192)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--tfinal", type=float, default=8.0)
    parser.add_argument("--nt", type=int, default=900)
    parser.add_argument("--kmin", type=int, default=1)
    parser.add_argument("--kmax-density", type=int, default=80)
    parser.add_argument("--kmax-flow", type=int, default=60)
    parser.add_argument("--kmax-temp", type=int, default=50)
    parser.add_argument("--spectral-slope", type=float, default=5.0 / 3.0)
    parser.add_argument("--density-amp", type=float, default=0.22)
    parser.add_argument("--flow-amp", type=float, default=0.38)
    parser.add_argument("--temp-amp", type=float, default=0.18)
    parser.add_argument("--ripple-amp", type=float, default=0.035)
    parser.add_argument("--decorrelation", type=float, default=0.14)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--x-value", type=float, default=math.pi)
    parser.add_argument("--v-value", type=float, default=0.0)
    parser.add_argument(
        "--output",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "local_maxwellian_turbulence_mms.png",
    )
    return parser


def mode_pack(rng: np.random.Generator,
              kmin: int,
              kmax: int,
              slope: float,
              decorrelation: float) -> dict[str, np.ndarray]:
    k = np.arange(kmin, kmax + 1)
    amplitude = k.astype(float) ** (-0.5 * slope)
    amplitude /= math.sqrt(float(np.sum(amplitude * amplitude)))
    return {
        "k": k,
        "amplitude": amplitude,
        "phase": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "envelope_phase": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "omega": 0.38 * k + 0.16 * np.sqrt(k) + rng.normal(0.0, 0.025, size=k.size),
        "decorrelation_rate": decorrelation * (0.25 + rng.random(k.size)),
    }


def build_modes(args: argparse.Namespace) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(args.seed)
    return {
        "density": mode_pack(
            rng, args.kmin, args.kmax_density, args.spectral_slope, args.decorrelation),
        "flow": mode_pack(
            rng, args.kmin, args.kmax_flow, args.spectral_slope + 0.35,
            args.decorrelation),
        "temperature": mode_pack(
            rng, args.kmin, args.kmax_temp, args.spectral_slope + 0.55,
            args.decorrelation),
        "ripple3": mode_pack(
            rng, args.kmin, args.kmax_flow, args.spectral_slope + 0.15,
            args.decorrelation),
        "ripple4": mode_pack(
            rng, args.kmin, args.kmax_flow, args.spectral_slope + 0.25,
            args.decorrelation),
    }


def turbulent_field(x: np.ndarray, time: float, pack: dict[str, np.ndarray]) -> np.ndarray:
    x2 = x[:, None]
    k = pack["k"][None, :]
    envelope = 1.0 + 0.35 * np.sin(
        pack["decorrelation_rate"][None, :] * time
        + pack["envelope_phase"][None, :]
    )
    phase = k * x2 - pack["omega"][None, :] * time + pack["phase"][None, :]
    values = envelope * pack["amplitude"][None, :] * np.cos(phase)
    return np.sum(values, axis=1)


def moments(x: np.ndarray,
            time: float,
            args: argparse.Namespace,
            modes: dict[str, dict[str, np.ndarray]]):
    gn = turbulent_field(x, time, modes["density"])
    gu = turbulent_field(x, time, modes["flow"])
    gt = turbulent_field(x, time, modes["temperature"])
    n = 1.0 + args.density_amp * np.tanh(gn)
    u = args.flow_amp * np.tanh(gu)
    temp = 1.0 + args.temp_amp * np.tanh(gt)
    return n, u, temp


def hermite_ripple(x: np.ndarray,
                   xi: np.ndarray,
                   time: float,
                   modes: dict[str, dict[str, np.ndarray]]) -> np.ndarray:
    g3 = turbulent_field(x, time, modes["ripple3"])[:, None]
    g4 = turbulent_field(x, time, modes["ripple4"])[:, None]
    h3 = (xi ** 3 - 3.0 * xi) / math.sqrt(6.0)
    h4 = (xi ** 4 - 6.0 * xi * xi + 3.0) / math.sqrt(24.0)
    velocity_window = np.exp(-((xi / 4.2) ** 8))
    return velocity_window * (g3 * h3 + 0.75 * g4 * h4)


def distribution(grid,
                 time: float,
                 args: argparse.Namespace,
                 modes: dict[str, dict[str, np.ndarray]]) -> np.ndarray:
    x = np.asarray(grid.x)
    v = np.asarray(grid.v)[None, :]
    n, u, temp = moments(x, time, args, modes)
    thermal = np.sqrt(temp)[:, None]
    xi = (v - u[:, None]) / thermal
    maxwellian = (
        n[:, None]
        / np.sqrt(2.0 * math.pi * temp[:, None])
        * np.exp(-0.5 * xi * xi)
    )
    ripple = hermite_ripple(x, xi, time, modes)
    return maxwellian * np.exp(args.ripple_amp * np.tanh(ripple))


def density(grid, f: np.ndarray) -> np.ndarray:
    return grid.dv * np.sum(f, axis=1)


def point_signal(grid,
                 args: argparse.Namespace,
                 modes: dict[str, dict[str, np.ndarray]],
                 x_index: int,
                 v_index: int):
    times = np.linspace(0.0, args.tfinal, args.nt)
    values = np.empty_like(times)
    for index, time in enumerate(times):
        values[index] = distribution(grid, float(time), args, modes)[x_index, v_index]
    return times, values


def write_plot(path: str, args: argparse.Namespace, data: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    grid = data["grid"]
    x = np.asarray(grid.x)
    v = np.asarray(grid.v)
    extent = (0.0, 2.0 * math.pi, -args.vmax, args.vmax)
    snapshots = data["snapshots"]
    f_min = min(float(np.min(item["f"])) for item in snapshots)
    f_max = max(float(np.max(item["f"])) for item in snapshots)

    fig = plt.figure(figsize=(13.4, 9.4), constrained_layout=True)
    spec = fig.add_gridspec(3, 3, height_ratios=(1.0, 0.92, 0.92))
    phase_axes = [fig.add_subplot(spec[0, i]) for i in range(3)]
    ax_signal = fig.add_subplot(spec[1, 0])
    ax_moments = fig.add_subplot(spec[1, 1])
    ax_phi = fig.add_subplot(spec[1, 2])
    ax_k = fig.add_subplot(spec[2, 0])
    ax_vcut = fig.add_subplot(spec[2, 1])
    ax_xcut = fig.add_subplot(spec[2, 2])

    for axis, snapshot in zip(phase_axes, snapshots):
        image = axis.imshow(snapshot["f"].T,
                            origin="lower",
                            aspect="auto",
                            extent=extent,
                            vmin=f_min,
                            vmax=f_max,
                            cmap="magma")
        axis.axvline(data["x_value"], color="#ffffff", linestyle=":",
                     linewidth=0.9)
        axis.axhline(data["v_value"], color="#ffffff", linestyle=":",
                     linewidth=0.9)
        axis.set_title(f"local Maxwellian f, t={snapshot['time']:.2f}")
        axis.set_xlabel("x")
        axis.set_ylabel("v")
    fig.colorbar(image, ax=phase_axes, shrink=0.86, label="f")

    ax_signal.plot(data["times"], data["point_values"], color="#1f77b4",
                   linewidth=1.3)
    ax_signal.set_title(
        f"Point signal f(x*,v*,t), x*={data['x_value']:.3f}, "
        f"v*={data['v_value']:.3f}"
    )
    ax_signal.set_xlabel("time")
    ax_signal.set_ylabel("f")
    ax_signal.grid(True, alpha=0.25)

    final = snapshots[-1]
    ax_moments.plot(x, final["n"], color="#4c78a8", label="n")
    ax_moments.plot(x, final["u"], color="#f58518", label="u")
    ax_moments.plot(x, final["temp"], color="#54a24b", label="T")
    ax_moments.axvline(data["x_value"], color="#777777", linestyle=":",
                       linewidth=1.0)
    ax_moments.set_title(f"Local moments at t={final['time']:.2f}")
    ax_moments.set_xlabel("x")
    ax_moments.grid(True, alpha=0.25)
    ax_moments.legend(fontsize="small")

    for snapshot in snapshots:
        ax_phi.plot(x, snapshot["phi"], linewidth=1.3,
                    label=f"t={snapshot['time']:.2f}")
    ax_phi.axvline(data["x_value"], color="#777777", linestyle=":",
                   linewidth=1.0)
    ax_phi.set_title("Poisson potential from density")
    ax_phi.set_xlabel("x")
    ax_phi.set_ylabel("phi")
    ax_phi.grid(True, alpha=0.25)
    ax_phi.legend(fontsize="small")

    n_fluct = final["density"] - np.mean(final["density"])
    spectrum = np.abs(np.fft.rfft(n_fluct)) ** 2
    k_grid = np.fft.rfftfreq(args.nx, d=1.0 / args.nx)
    positive = k_grid > 0
    ax_k.loglog(k_grid[positive], spectrum[positive], color="#111111",
                linewidth=1.5, label="density spectrum")
    target_pack = data["modes"]["density"]
    modal_power = target_pack["amplitude"] ** 2
    modal_power *= np.max(spectrum[positive]) / max(np.max(modal_power), 1.0e-300)
    ax_k.loglog(target_pack["k"], modal_power, "--", color="#f58518",
                linewidth=1.5, label=f"k^-{args.spectral_slope:.2f} target")
    ax_k.set_title("Broad k content in density")
    ax_k.set_xlabel("k")
    ax_k.set_ylabel("power")
    ax_k.grid(True, which="both", alpha=0.25)
    ax_k.legend(fontsize="small")

    for snapshot in snapshots:
        ax_vcut.plot(v, snapshot["f"][data["x_index"], :], linewidth=1.3,
                     label=f"t={snapshot['time']:.2f}")
        ax_xcut.plot(x, snapshot["f"][:, data["v_index"]], linewidth=1.3,
                     label=f"t={snapshot['time']:.2f}")
    ax_vcut.axvline(data["v_value"], color="#777777", linestyle=":",
                    linewidth=1.0)
    ax_vcut.set_title("Velocity cuts at x*")
    ax_vcut.set_xlabel("v")
    ax_vcut.set_ylabel("f(x*,v,t)")
    ax_vcut.grid(True, alpha=0.25)
    ax_vcut.legend(fontsize="small")
    ax_xcut.axvline(data["x_value"], color="#777777", linestyle=":",
                    linewidth=1.0)
    ax_xcut.set_title("Spatial cuts at v*")
    ax_xcut.set_xlabel("x")
    ax_xcut.set_ylabel("f(x,v*,t)")
    ax_xcut.grid(True, alpha=0.25)
    ax_xcut.legend(fontsize="small")

    fig.suptitle(
        "Broadband local-Maxwellian MMS with weak H3/H4 kinetic ripple "
        f"(k_n={args.kmin}..{args.kmax_density}, ripple={args.ripple_amp})"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    grid = make_grid(args.nx, args.nv, args.vmax)
    modes = build_modes(args)
    x_index = int(np.argmin(np.abs(np.asarray(grid.x) - args.x_value)))
    v_index = int(np.argmin(np.abs(np.asarray(grid.v) - args.v_value)))
    snapshot_times = [0.0, 0.5 * args.tfinal, args.tfinal]
    snapshots = []
    for time in snapshot_times:
        x = np.asarray(grid.x)
        f = distribution(grid, float(time), args, modes)
        rho = density(grid, f)
        phi = poisson_solve(grid, rho - np.mean(rho))
        n, u, temp = moments(x, float(time), args, modes)
        snapshots.append({
            "time": float(time),
            "f": f,
            "density": rho,
            "phi": phi,
            "n": n,
            "u": u,
            "temp": temp,
        })
    times, values = point_signal(grid, args, modes, x_index, v_index)
    data = {
        "grid": grid,
        "modes": modes,
        "x_index": x_index,
        "v_index": v_index,
        "x_value": float(grid.x[x_index]),
        "v_value": float(grid.v[v_index]),
        "snapshots": snapshots,
        "times": times,
        "point_values": values,
    }
    write_plot(args.output, args, data)
    print(args.output)
    print(f"x_index={x_index} x={float(grid.x[x_index]):.12g}")
    print(f"v_index={v_index} v={float(grid.v[v_index]):.12g}")
    print(f"f_min={min(float(np.min(item['f'])) for item in snapshots):.12e}")
    print(f"f_max={max(float(np.max(item['f'])) for item in snapshots):.12e}")
    print(f"point_std={float(np.std(values)):.12e}")
    print(f"n_min={min(float(np.min(item['n'])) for item in snapshots):.12e}")
    print(f"T_min={min(float(np.min(item['temp'])) for item in snapshots):.12e}")


if __name__ == "__main__":
    main()
