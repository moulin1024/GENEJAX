"""Analytic broadband local-Maxwellian MMS with evolving synthetic turbulence."""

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
    parser.add_argument("--tfinal", type=float, default=30.0)
    parser.add_argument("--nt", type=int, default=900)
    parser.add_argument("--kmin", type=int, default=1)
    parser.add_argument("--kmax", type=int, default=64)
    parser.add_argument("--time-modes", type=int, default=5)
    parser.add_argument("--spectral-slope", type=float, default=5.0 / 3.0)
    parser.add_argument("--amp-mod", type=float, default=0.55)
    parser.add_argument("--phase-mod", type=float, default=0.85)
    parser.add_argument("--density-amp", type=float, default=0.22)
    parser.add_argument("--flow-amp", type=float, default=0.34)
    parser.add_argument("--temp-amp", type=float, default=0.16)
    parser.add_argument("--ripple-amp", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--x-value", type=float, default=math.pi)
    parser.add_argument("--v-value", type=float, default=0.0)
    parser.add_argument(
        "--plot",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "analytic_turbulence_local_maxwellian_mms.png",
    )
    parser.add_argument(
        "--gif",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "analytic_turbulence_local_maxwellian_mms.gif",
    )
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--fps", type=int, default=16)
    return parser


def component_modes(args: argparse.Namespace,
                    rng: np.random.Generator,
                    kmax: int,
                    slope_shift: float = 0.0) -> dict[str, np.ndarray]:
    k = np.arange(args.kmin, kmax + 1)
    base = k.astype(float) ** (-0.5 * (args.spectral_slope + slope_shift))
    base /= math.sqrt(float(np.sum(base * base)))
    j = np.arange(1, args.time_modes + 1, dtype=float)
    return {
        "k": k,
        "base": base,
        "phase0": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "omega": 0.18 * k + 0.08 * np.sqrt(k) + rng.normal(0.0, 0.015, size=k.size),
        "amp_coeff": rng.normal(0.0, 1.0, size=(k.size, args.time_modes)) / j,
        "amp_phase": rng.uniform(0.0, 2.0 * math.pi, size=(k.size, args.time_modes)),
        "phase_coeff": rng.normal(0.0, 1.0, size=(k.size, args.time_modes)) / j,
        "phase_phase": rng.uniform(0.0, 2.0 * math.pi, size=(k.size, args.time_modes)),
        "slow_freq": 0.035 * j + 0.011 * j * j,
    }


def build_modes(args: argparse.Namespace) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(args.seed)
    return {
        "density": component_modes(args, rng, args.kmax, 0.0),
        "flow": component_modes(args, rng, max(4, int(0.75 * args.kmax)), 0.35),
        "temperature": component_modes(args, rng, max(4, int(0.65 * args.kmax)), 0.55),
        "ripple3": component_modes(args, rng, max(4, int(0.70 * args.kmax)), 0.2),
        "ripple4": component_modes(args, rng, max(4, int(0.70 * args.kmax)), 0.3),
    }


def analytic_field(x: np.ndarray,
                   time: float,
                   args: argparse.Namespace,
                   modes: dict[str, np.ndarray]) -> np.ndarray:
    k = modes["k"]
    x2 = x[:, None]
    slow = modes["slow_freq"][None, :]
    amp_drive = np.sum(
        modes["amp_coeff"] * np.sin(slow * time + modes["amp_phase"]),
        axis=1,
    )
    phase_drive = np.sum(
        modes["phase_coeff"] * np.sin(slow * time + modes["phase_phase"]),
        axis=1,
    )
    amplitude = modes["base"] * np.exp(args.amp_mod * amp_drive)
    amplitude /= max(math.sqrt(float(np.sum(amplitude * amplitude))), 1.0e-300)
    phase = (
        k[None, :] * x2
        + modes["phase0"][None, :]
        - modes["omega"][None, :] * time
        + args.phase_mod * phase_drive[None, :]
    )
    return np.sum(amplitude[None, :] * np.cos(phase), axis=1)


def moments(x: np.ndarray,
            time: float,
            args: argparse.Namespace,
            modes: dict[str, dict[str, np.ndarray]]):
    gn = analytic_field(x, time, args, modes["density"])
    gu = analytic_field(x, time, args, modes["flow"])
    gt = analytic_field(x, time, args, modes["temperature"])
    n = 1.0 + args.density_amp * np.tanh(gn)
    u = args.flow_amp * np.tanh(gu)
    temp = 1.0 + args.temp_amp * np.tanh(gt)
    return n, u, temp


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
    g3 = analytic_field(x, time, args, modes["ripple3"])[:, None]
    g4 = analytic_field(x, time, args, modes["ripple4"])[:, None]
    h3 = (xi ** 3 - 3.0 * xi) / math.sqrt(6.0)
    h4 = (xi ** 4 - 6.0 * xi * xi + 3.0) / math.sqrt(24.0)
    velocity_window = np.exp(-((xi / 4.2) ** 8))
    ripple = velocity_window * (g3 * h3 + 0.75 * g4 * h4)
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
    snapshots = data["snapshots"]
    extent = (0.0, 2.0 * math.pi, -args.vmax, args.vmax)
    f_min = min(float(np.min(item["f"])) for item in snapshots)
    f_max = max(float(np.max(item["f"])) for item in snapshots)

    fig = plt.figure(figsize=(13.4, 9.4), constrained_layout=True)
    spec = fig.add_gridspec(3, 3, height_ratios=(1.0, 0.92, 0.92))
    phase_axes = [fig.add_subplot(spec[0, i]) for i in range(3)]
    ax_signal = fig.add_subplot(spec[1, 0])
    ax_moments = fig.add_subplot(spec[1, 1])
    ax_phi = fig.add_subplot(spec[1, 2])
    ax_xt = fig.add_subplot(spec[2, 0])
    ax_k = fig.add_subplot(spec[2, 1])
    ax_vcut = fig.add_subplot(spec[2, 2])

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
        axis.set_title(f"f(x,v,t), t={snapshot['time']:.2f}")
        axis.set_xlabel("x")
        axis.set_ylabel("v")
    fig.colorbar(image, ax=phase_axes, shrink=0.86, label="f")

    ax_signal.plot(data["times"], data["point_values"], color="#1f77b4",
                   linewidth=1.2)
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

    xt = data["density_drive"]
    xt_abs = max(float(np.max(np.abs(xt))), 1.0e-12)
    xt_image = ax_xt.imshow(xt.T,
                            origin="lower",
                            aspect="auto",
                            extent=(0.0, args.tfinal, 0.0, 2.0 * math.pi),
                            vmin=-xt_abs,
                            vmax=xt_abs,
                            cmap="RdBu_r")
    fig.colorbar(xt_image, ax=ax_xt, label="g_n(x,t)")
    ax_xt.axhline(data["x_value"], color="#111111", linestyle=":", linewidth=1.0)
    ax_xt.set_title("Analytic evolving density drive")
    ax_xt.set_xlabel("time")
    ax_xt.set_ylabel("x")

    n_fluct = final["density"] - np.mean(final["density"])
    spectrum = np.abs(np.fft.rfft(n_fluct)) ** 2
    k_grid = np.fft.rfftfreq(args.nx, d=1.0 / args.nx)
    positive = k_grid > 0
    ax_k.loglog(k_grid[positive], spectrum[positive], color="#111111",
                linewidth=1.5, label="density spectrum")
    ax_k.set_title("Final density spectrum")
    ax_k.set_xlabel("k")
    ax_k.set_ylabel("power")
    ax_k.grid(True, which="both", alpha=0.25)
    ax_k.legend(fontsize="small")

    for snapshot in snapshots:
        ax_vcut.plot(v, snapshot["f"][data["x_index"], :],
                     linewidth=1.2,
                     label=f"t={snapshot['time']:.2f}")
    ax_vcut.axvline(data["v_value"], color="#777777", linestyle=":",
                    linewidth=1.0)
    ax_vcut.set_title("Velocity cuts at x*")
    ax_vcut.set_xlabel("v")
    ax_vcut.set_ylabel("f(x*,v,t)")
    ax_vcut.grid(True, alpha=0.25)
    ax_vcut.legend(fontsize="small")

    fig.suptitle(
        "Analytic broadband local-Maxwellian MMS with evolving amplitude/phase "
        f"(k={args.kmin}..{args.kmax}, time modes={args.time_modes})"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_gif(path: str, args: argparse.Namespace, data: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    samples = data["gif_samples"]
    times = data["gif_times"]
    f_min = min(float(np.min(sample)) for sample in samples)
    f_max = max(float(np.max(sample)) for sample in samples)
    fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    image = ax.imshow(samples[0].T,
                      origin="lower",
                      aspect="auto",
                      extent=(0.0, 2.0 * math.pi, -args.vmax, args.vmax),
                      vmin=f_min,
                      vmax=f_max,
                      cmap="magma")
    fig.colorbar(image, ax=ax, pad=0.015, label="f(x,v,t)")
    ax.set_xlabel("x")
    ax.set_ylabel("v")
    title = ax.set_title("")

    def update(frame: int):
        image.set_data(samples[frame].T)
        title.set_text(f"Analytic turbulence local-Maxwellian MMS, t={times[frame]:.3f}")
        return image, title

    animation = FuncAnimation(fig,
                              update,
                              frames=len(times),
                              interval=1000 / args.fps,
                              blit=False)
    animation.save(path, writer=PillowWriter(fps=args.fps))
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    grid = make_grid(args.nx, args.nv, args.vmax)
    modes = build_modes(args)
    x = np.asarray(grid.x)
    x_index = int(np.argmin(np.abs(x - args.x_value)))
    v_index = int(np.argmin(np.abs(np.asarray(grid.v) - args.v_value)))
    snapshot_times = [0.0, 0.5 * args.tfinal, args.tfinal]
    snapshots = []
    for time in snapshot_times:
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
    times, point_values = point_signal(grid, args, modes, x_index, v_index)
    drive_times = np.linspace(0.0, args.tfinal, min(args.nt, 400))
    density_drive = np.asarray([
        analytic_field(x, float(time), args, modes["density"])
        for time in drive_times
    ])
    gif_times = np.linspace(0.0, args.tfinal, args.frames)
    gif_samples = [
        distribution(grid, float(time), args, modes)
        for time in gif_times
    ]
    data = {
        "grid": grid,
        "snapshots": snapshots,
        "times": times,
        "point_values": point_values,
        "density_drive": density_drive,
        "x_index": x_index,
        "v_index": v_index,
        "x_value": float(grid.x[x_index]),
        "v_value": float(grid.v[v_index]),
        "gif_times": gif_times,
        "gif_samples": gif_samples,
    }
    write_plot(args.plot, args, data)
    write_gif(args.gif, args, data)
    print(args.plot)
    print(args.gif)
    print(f"x_index={x_index} x={float(grid.x[x_index]):.12g}")
    print(f"v_index={v_index} v={float(grid.v[v_index]):.12g}")
    print(f"point_std={float(np.std(point_values)):.12e}")
    print(f"f_min={min(float(np.min(item['f'])) for item in snapshots):.12e}")
    print(f"f_max={max(float(np.max(item['f'])) for item in snapshots):.12e}")


if __name__ == "__main__":
    main()
