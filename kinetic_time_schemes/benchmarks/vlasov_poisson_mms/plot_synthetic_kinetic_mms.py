"""Plot a synthetic broadband kinetic MMS state in 1D1V phase space."""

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
    parser.add_argument("--nx", type=int, default=384)
    parser.add_argument("--nv", type=int, default=384)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--tfinal", type=float, default=8.0)
    parser.add_argument("--nt", type=int, default=900)
    parser.add_argument("--kmin", type=int, default=1)
    parser.add_argument("--kmax", type=int, default=80)
    parser.add_argument("--spectral-slope", type=float, default=5.0 / 3.0)
    parser.add_argument("--epsilon", type=float, default=0.16)
    parser.add_argument("--flow-fraction", type=float, default=0.55)
    parser.add_argument("--temp-fraction", type=float, default=0.35)
    parser.add_argument("--phase-mix-fraction", type=float, default=0.18)
    parser.add_argument("--phase-mix-scale", type=float, default=0.35)
    parser.add_argument("--velocity-model",
                        choices=("low-moment", "hermite-cascade", "resonant-filaments"),
                        default="resonant-filaments")
    parser.add_argument("--mmax", type=int, default=48)
    parser.add_argument("--hermite-slope", type=float, default=1.15)
    parser.add_argument("--hermite-base-cutoff", type=float, default=5.0)
    parser.add_argument("--hermite-k-cutoff", type=float, default=2.0)
    parser.add_argument("--beam-fraction", type=float, default=0.12)
    parser.add_argument("--beam-v", type=float, default=2.4)
    parser.add_argument("--beam-width", type=float, default=0.32)
    parser.add_argument("--resonant-fraction", type=float, default=0.34)
    parser.add_argument("--hole-fraction", type=float, default=0.18)
    parser.add_argument("--num-holes", type=int, default=10)
    parser.add_argument("--hole-x-width", type=float, default=0.18)
    parser.add_argument("--hole-v-width", type=float, default=0.18)
    parser.add_argument("--decorrelation", type=float, default=0.16)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--x-value", type=float, default=math.pi)
    parser.add_argument("--v-value", type=float, default=0.0)
    parser.add_argument(
        "--output",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "synthetic_kinetic_mms_resonant_filaments.png",
    )
    return parser


def maxwellian(v: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * v * v) / math.sqrt(2.0 * math.pi)


def mode_data(args: argparse.Namespace):
    rng = np.random.default_rng(args.seed)
    k = np.arange(args.kmin, args.kmax + 1)
    amplitude = k.astype(float) ** (-0.5 * args.spectral_slope)
    amplitude /= math.sqrt(float(np.sum(amplitude * amplitude)))

    return {
        "k": k,
        "amplitude": amplitude,
        "phase_density": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "phase_flow": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "phase_temp": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "phase_mix": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "phase_envelope": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "omega": 0.45 * k + 0.20 * np.sqrt(k) + rng.normal(0.0, 0.035, size=k.size),
        "decorrelation_rate": args.decorrelation * (0.35 + rng.random(k.size)),
        "hermite_phase": rng.uniform(0.0,
                                     2.0 * math.pi,
                                     size=(k.size, args.mmax + 1)),
        "hermite_mix": rng.normal(0.0, 1.0, size=(k.size, args.mmax + 1)),
        "beam_phase": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "resonant_phase": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "resonant_v_phase": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "hole_x0": rng.uniform(0.0, 2.0 * math.pi, size=args.num_holes),
        "hole_v0": rng.uniform(-3.2, 3.2, size=args.num_holes),
        "hole_amp": rng.uniform(-1.0, 1.0, size=args.num_holes),
        "hole_phase": rng.uniform(0.0, 2.0 * math.pi, size=args.num_holes),
        "hole_drift": rng.normal(0.25, 0.18, size=args.num_holes),
        "hole_v_wavenumber": rng.uniform(5.0, 14.0, size=args.num_holes),
    }


def orthonormal_hermite_values(v: np.ndarray, mmax: int) -> np.ndarray:
    """Return probabilists' orthonormal Hermite polynomials He_m/sqrt(m!)."""
    values = np.empty((mmax + 1, v.size), dtype=float)
    values[0] = 1.0
    if mmax == 0:
        return values
    values[1] = v
    for order in range(1, mmax):
        values[order + 1] = (
            v * values[order] - math.sqrt(float(order)) * values[order - 1]
        ) / math.sqrt(float(order + 1))
    return values


def fluctuation_g(x: np.ndarray,
                  v: np.ndarray,
                  time: float,
                  args: argparse.Namespace,
                  modes: dict[str, np.ndarray]) -> np.ndarray:
    x2 = x[:, None]
    v2 = v[None, :]
    h0 = np.ones_like(v2)
    h1 = v2
    h2 = (v2 * v2 - 1.0) / math.sqrt(2.0)
    hermite = orthonormal_hermite_values(v, args.mmax)
    velocity_window = np.exp(-((v / 4.7) ** 8))[None, :]
    beam_plus = np.exp(-0.5 * ((v2 - args.beam_v) / args.beam_width) ** 2)
    beam_minus = np.exp(-0.5 * ((v2 + args.beam_v) / args.beam_width) ** 2)
    result = np.zeros((x.size, v.size), dtype=float)

    for index, mode in enumerate(modes["k"]):
        amplitude = modes["amplitude"][index]
        omega = modes["omega"][index]
        envelope = 1.0 + 0.45 * np.sin(
            modes["decorrelation_rate"][index] * time
            + modes["phase_envelope"][index]
        )
        theta = mode * x2 - omega * time
        eta = args.phase_mix_scale * math.sqrt(float(mode))
        density_part = h0 * np.cos(theta + modes["phase_density"][index])
        flow_part = (
            args.flow_fraction
            / math.sqrt(1.0 + mode / 12.0)
            * h1
            * np.sin(theta + modes["phase_flow"][index])
        )
        temp_part = (
            args.temp_fraction
            / math.sqrt(1.0 + mode / 10.0)
            * h2
            * np.cos(theta + modes["phase_temp"][index])
        )
        if args.velocity_model == "low-moment":
            phase_mix_part = (
                args.phase_mix_fraction
                * np.cos(eta * v2 + modes["phase_mix"][index])
                * np.sin(theta + 0.37 * modes["phase_mix"][index])
            )
            velocity_part = density_part + flow_part + temp_part + phase_mix_part
        else:
            m = np.arange(args.mmax + 1, dtype=float)
            cutoff = args.hermite_base_cutoff + args.hermite_k_cutoff * math.sqrt(
                float(mode))
            weights = (m + 1.0) ** (-0.5 * args.hermite_slope) * np.exp(
                -m / cutoff)
            weights[:3] *= np.array([1.0, args.flow_fraction, args.temp_fraction])
            signs = np.sign(modes["hermite_mix"][index])
            signs[signs == 0.0] = 1.0
            hermite_part = np.zeros((x.size, v.size), dtype=float)
            for order in range(args.mmax + 1):
                hermite_part += (
                    weights[order]
                    * signs[order]
                    * hermite[order][None, :]
                    * np.cos(theta + modes["hermite_phase"][index, order])
                )
            phase_mix_part = (
                args.phase_mix_fraction
                * np.cos(eta * v2 + modes["phase_mix"][index])
                * np.sin(theta + 0.37 * modes["phase_mix"][index])
            )
            beam_part = (
                args.beam_fraction
                * (beam_plus - 0.55 * beam_minus)
                * np.cos(theta + modes["beam_phase"][index])
            )
            if args.velocity_model == "resonant-filaments":
                v_res = 0.35 + 0.27 * math.sqrt(float(mode))
                if v_res > 4.8:
                    v_res = 4.8
                sigma_res = max(0.045, 0.42 / math.sqrt(float(mode)))
                eta_res = 0.72 * float(mode) ** 0.72
                resonant_window = (
                    np.exp(-0.5 * ((v2 - v_res) / sigma_res) ** 2)
                    + 0.55 * np.exp(-0.5 * ((v2 + 0.82 * v_res) / sigma_res) ** 2)
                )
                resonant_part = (
                    args.resonant_fraction
                    * resonant_window
                    * np.cos(eta_res * v2 + modes["resonant_v_phase"][index])
                    * np.cos(theta + modes["resonant_phase"][index])
                )
            else:
                resonant_part = 0.0
            velocity_part = (
                velocity_window * (density_part + hermite_part + phase_mix_part)
                + beam_part
                + resonant_part
            )
        result += amplitude * envelope * velocity_part

    if args.velocity_model == "resonant-filaments":
        for index in range(args.num_holes):
            dx = np.angle(np.exp(1j * (x2 - (
                modes["hole_x0"][index] + modes["hole_drift"][index] * time))))
            dv = v2 - modes["hole_v0"][index]
            hole_window = np.exp(
                -0.5 * (dx / args.hole_x_width) ** 2
                -0.5 * (dv / args.hole_v_width) ** 2
            )
            hole_filament = np.cos(
                modes["hole_v_wavenumber"][index] * dv
                + modes["hole_phase"][index]
            )
            result += (
                args.hole_fraction
                * modes["hole_amp"][index]
                * hole_window
                * (1.0 + 0.35 * hole_filament)
            )
    return result


def distribution(grid, time: float, args: argparse.Namespace,
                 modes: dict[str, np.ndarray]) -> np.ndarray:
    f0 = maxwellian(np.asarray(grid.v))[None, :]
    g = fluctuation_g(np.asarray(grid.x), np.asarray(grid.v), time, args, modes)
    return f0 * np.exp(args.epsilon * g)


def density(grid, f: np.ndarray) -> np.ndarray:
    return grid.dv * np.sum(f, axis=1)


def point_signal(grid, args: argparse.Namespace, modes: dict[str, np.ndarray],
                 x_index: int, v_index: int):
    times = np.linspace(0.0, args.tfinal, args.nt)
    values = np.empty_like(times)
    x = np.asarray([grid.x[x_index]])
    v = np.asarray([grid.v[v_index]])
    f0 = float(maxwellian(v)[0])
    for i, time in enumerate(times):
        g = fluctuation_g(x, v, float(time), args, modes)
        values[i] = f0 * math.exp(args.epsilon * float(g[0, 0]))
    return times, values


def write_plot(path: str, args: argparse.Namespace, data: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    grid = data["grid"]
    x = np.asarray(grid.x)
    v = np.asarray(grid.v)
    extent = (0.0, 2.0 * math.pi, -args.vmax, args.vmax)
    snapshots = data["snapshots"]
    log_values = [item["log_f_over_f0"] for item in snapshots]
    log_abs = max(float(np.max(np.abs(value))) for value in log_values)

    fig = plt.figure(figsize=(13.4, 9.4), constrained_layout=True)
    spec = fig.add_gridspec(3, 3, height_ratios=(1.0, 0.92, 0.92))
    phase_axes = [fig.add_subplot(spec[0, i]) for i in range(3)]
    ax_signal = fig.add_subplot(spec[1, 0])
    ax_density = fig.add_subplot(spec[1, 1])
    ax_phi = fig.add_subplot(spec[1, 2])
    ax_k = fig.add_subplot(spec[2, 0])
    ax_vcut = fig.add_subplot(spec[2, 1])
    ax_xcut = fig.add_subplot(spec[2, 2])

    for axis, snapshot in zip(phase_axes, snapshots):
        image = axis.imshow(snapshot["log_f_over_f0"].T,
                            origin="lower",
                            aspect="auto",
                            extent=extent,
                            vmin=-log_abs,
                            vmax=log_abs,
                            cmap="RdBu_r")
        axis.axvline(data["x_value"], color="#ffffff", linestyle=":",
                     linewidth=0.9)
        axis.axhline(data["v_value"], color="#ffffff", linestyle=":",
                     linewidth=0.9)
        axis.set_title(f"f(x,v,t), t={snapshot['time']:.2f}")
        axis.set_xlabel("x")
        axis.set_ylabel("v")
    fig.colorbar(image, ax=phase_axes, shrink=0.86, label="log(f / F0)")

    ax_signal.plot(data["times"], data["point_values"], color="#1f77b4",
                   linewidth=1.3)
    ax_signal.set_title(
        f"Point signal f(x*,v*,t), x*={data['x_value']:.3f}, "
        f"v*={data['v_value']:.3f}"
    )
    ax_signal.set_xlabel("time")
    ax_signal.set_ylabel("f")
    ax_signal.grid(True, alpha=0.25)

    for snapshot in snapshots:
        ax_density.plot(x, snapshot["density"], linewidth=1.3,
                        label=f"t={snapshot['time']:.2f}")
        ax_phi.plot(x, snapshot["phi"], linewidth=1.3,
                    label=f"t={snapshot['time']:.2f}")
    ax_density.axvline(data["x_value"], color="#777777", linestyle=":",
                       linewidth=1.0)
    ax_density.set_title("Density moment")
    ax_density.set_xlabel("x")
    ax_density.set_ylabel("n(x,t)")
    ax_density.grid(True, alpha=0.25)
    ax_density.legend(fontsize="small")
    ax_phi.axvline(data["x_value"], color="#777777", linestyle=":",
                   linewidth=1.0)
    ax_phi.set_title("Poisson potential from synthetic density")
    ax_phi.set_xlabel("x")
    ax_phi.set_ylabel("phi(x,t)")
    ax_phi.grid(True, alpha=0.25)
    ax_phi.legend(fontsize="small")

    final = snapshots[-1]
    n_fluct = final["density"] - np.mean(final["density"])
    spectrum = np.abs(np.fft.rfft(n_fluct)) ** 2
    k_grid = np.fft.rfftfreq(args.nx, d=1.0 / args.nx)
    positive = k_grid > 0
    ax_k.loglog(k_grid[positive], spectrum[positive], color="#111111",
                linewidth=1.5, label="density spectrum")
    modal_power = data["modes"]["amplitude"] ** 2
    modal_power *= np.max(spectrum[positive]) / max(np.max(modal_power), 1.0e-300)
    ax_k.loglog(data["modes"]["k"], modal_power, "--", color="#f58518",
                linewidth=1.5, label=f"k^-{args.spectral_slope:.2f} target")
    ax_k.set_title("Broad k content")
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
    ax_vcut.set_title("Velocity-space cuts at x*")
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
        f"Synthetic kinetic MMS with broadband k and {args.velocity_model} "
        f"velocity structure (epsilon={args.epsilon}, k={args.kmin}..{args.kmax})"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    grid = make_grid(args.nx, args.nv, args.vmax)
    modes = mode_data(args)
    x_index = int(np.argmin(np.abs(np.asarray(grid.x) - args.x_value)))
    v_index = int(np.argmin(np.abs(np.asarray(grid.v) - args.v_value)))
    snapshot_times = [0.0, 0.5 * args.tfinal, args.tfinal]
    snapshots = []
    for time in snapshot_times:
        f = distribution(grid, float(time), args, modes)
        log_f_over_f0 = args.epsilon * fluctuation_g(
            np.asarray(grid.x), np.asarray(grid.v), float(time), args, modes)
        rho = density(grid, f)
        phi = poisson_solve(grid, rho - np.mean(rho))
        snapshots.append({
            "time": float(time),
            "f": f,
            "log_f_over_f0": log_f_over_f0,
            "density": rho,
            "phi": phi,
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


if __name__ == "__main__":
    main()
