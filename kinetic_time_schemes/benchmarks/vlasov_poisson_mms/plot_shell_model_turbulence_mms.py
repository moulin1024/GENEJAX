"""Plot a shell-model-driven local-Maxwellian turbulence MMS."""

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
    parser.add_argument("--nv", type=int, default=160)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--tfinal", type=float, default=20.0)
    parser.add_argument("--nt", type=int, default=700)
    parser.add_argument("--kmax", type=int, default=96)
    parser.add_argument("--num-shells", type=int, default=10)
    parser.add_argument("--shell-dt", type=float, default=0.002)
    parser.add_argument("--shell-nu", type=float, default=2.5e-4)
    parser.add_argument("--shell-hyper-nu", type=float, default=0.0)
    parser.add_argument("--shell-hyper-power", type=float, default=4.0)
    parser.add_argument("--forcing", type=float, default=0.018)
    parser.add_argument("--spectral-slope", type=float, default=5.0 / 3.0)
    parser.add_argument("--density-amp", type=float, default=0.22)
    parser.add_argument("--flow-amp", type=float, default=0.34)
    parser.add_argument("--temp-amp", type=float, default=0.16)
    parser.add_argument("--ripple-amp", type=float, default=0.025)
    parser.add_argument("--phase-mod", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--x-value", type=float, default=math.pi)
    parser.add_argument("--v-value", type=float, default=0.0)
    parser.add_argument(
        "--output",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "shell_model_local_maxwellian_turbulence_mms.png",
    )
    return parser


def shell_rhs(u: np.ndarray,
              k_shell: np.ndarray,
              forcing: complex,
              nu: float,
              hyper_nu: float,
              hyper_power: float) -> np.ndarray:
    """Sabra/GOY-style shell model RHS with low-shell forcing."""
    rhs = np.zeros_like(u)
    a_coeff = 1.0
    b_coeff = -0.5
    c_coeff = -0.5
    for n in range(u.size):
        term = 0.0j
        if n + 2 < u.size:
            term += a_coeff * k_shell[n + 1] * u[n + 2] * np.conj(u[n + 1])
        if n - 1 >= 0 and n + 1 < u.size:
            term += b_coeff * k_shell[n] * u[n + 1] * np.conj(u[n - 1])
        if n - 2 >= 0:
            term += c_coeff * k_shell[n - 1] * u[n - 1] * u[n - 2]
        dissipation = nu * k_shell[n] * k_shell[n]
        if hyper_nu > 0.0:
            dissipation += hyper_nu * k_shell[n] ** hyper_power
        rhs[n] = 1j * term - dissipation * u[n]
    rhs[0] += forcing
    if u.size > 1:
        rhs[1] += 0.6j * forcing
    return rhs


def rk4_shell_step(u: np.ndarray,
                   dt: float,
                   k_shell: np.ndarray,
                   forcing: complex,
                   nu: float,
                   hyper_nu: float,
                   hyper_power: float) -> np.ndarray:
    k1 = shell_rhs(u, k_shell, forcing, nu, hyper_nu, hyper_power)
    k2 = shell_rhs(u + 0.5 * dt * k1, k_shell, forcing, nu, hyper_nu,
                   hyper_power)
    k3 = shell_rhs(u + 0.5 * dt * k2, k_shell, forcing, nu, hyper_nu,
                   hyper_power)
    k4 = shell_rhs(u + dt * k3, k_shell, forcing, nu, hyper_nu, hyper_power)
    return u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_shell_model(args: argparse.Namespace):
    rng = np.random.default_rng(args.seed)
    times = np.linspace(0.0, args.tfinal, args.nt)
    k_shell = 2.0 ** np.arange(args.num_shells, dtype=float)
    u = 1.0e-3 * (
        rng.normal(size=args.num_shells) + 1j * rng.normal(size=args.num_shells))
    u[0] += 0.04 + 0.02j
    forcing = args.forcing * (1.0 + 0.35j)
    history = np.empty((args.nt, args.num_shells), dtype=complex)
    current_time = 0.0
    for out_index, target_time in enumerate(times):
        while current_time + 0.5 * args.shell_dt < target_time:
            u = rk4_shell_step(u,
                               args.shell_dt,
                               k_shell,
                               forcing,
                               args.shell_nu,
                               args.shell_hyper_nu,
                               args.shell_hyper_power)
            current_time += args.shell_dt
            if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 1.0e3:
                raise FloatingPointError("shell model became unstable")
        history[out_index] = u
    return times, k_shell, history


def mode_metadata(args: argparse.Namespace):
    rng = np.random.default_rng(args.seed + 101)
    k = np.arange(1, args.kmax + 1)
    shell_index = np.minimum(
        np.floor(np.log2(k)).astype(int),
        args.num_shells - 1,
    )
    base_amplitude = k.astype(float) ** (-0.5 * args.spectral_slope)
    base_amplitude /= math.sqrt(float(np.sum(base_amplitude * base_amplitude)))
    return {
        "k": k,
        "shell_index": shell_index,
        "base_amplitude": base_amplitude,
        "phase_density": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "phase_flow": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "phase_temp": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "phase_ripple3": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "phase_ripple4": rng.uniform(0.0, 2.0 * math.pi, size=k.size),
        "drift": 0.10 * k + 0.06 * np.sqrt(k),
    }


def shell_modulated_fields(args: argparse.Namespace,
                           times: np.ndarray,
                           x: np.ndarray,
                           shell_history: np.ndarray,
                           meta: dict[str, np.ndarray]):
    shell_abs = np.abs(shell_history)
    shell_mean = np.maximum(np.mean(shell_abs, axis=0), 1.0e-12)
    shell_factor = np.clip(shell_abs / shell_mean[None, :], 0.12, 5.0)
    shell_angle = np.unwrap(np.angle(shell_history), axis=0)
    k = meta["k"]
    kx = x[:, None] * k[None, :]

    fields: dict[str, np.ndarray] = {}
    components = {
        "density": meta["phase_density"],
        "flow": meta["phase_flow"],
        "temperature": meta["phase_temp"],
        "ripple3": meta["phase_ripple3"],
        "ripple4": meta["phase_ripple4"],
    }
    for name, phase0 in components.items():
        field = np.empty((times.size, x.size), dtype=float)
        for t_index, time in enumerate(times):
            shell_ids = meta["shell_index"]
            amplitude = (
                meta["base_amplitude"]
                * shell_factor[t_index, shell_ids]
            )
            phase = (
                kx
                + phase0[None, :]
                + meta["drift"][None, :] * time
                + args.phase_mod * shell_angle[t_index, shell_ids][None, :]
            )
            field[t_index] = np.sum(amplitude[None, :] * np.cos(phase), axis=1)
        std = max(float(np.std(field)), 1.0e-12)
        fields[name] = field / std
    return fields


def distribution_from_fields(grid,
                             args: argparse.Namespace,
                             fields: dict[str, np.ndarray],
                             t_index: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    v = np.asarray(grid.v)[None, :]
    gn = fields["density"][t_index]
    gu = fields["flow"][t_index]
    gt = fields["temperature"][t_index]
    n = 1.0 + args.density_amp * np.tanh(gn)
    u = args.flow_amp * np.tanh(gu)
    temp = 1.0 + args.temp_amp * np.tanh(gt)
    thermal = np.sqrt(temp)[:, None]
    xi = (v - u[:, None]) / thermal
    maxwellian = (
        n[:, None]
        / np.sqrt(2.0 * math.pi * temp[:, None])
        * np.exp(-0.5 * xi * xi)
    )
    h3 = (xi ** 3 - 3.0 * xi) / math.sqrt(6.0)
    h4 = (xi ** 4 - 6.0 * xi * xi + 3.0) / math.sqrt(24.0)
    velocity_window = np.exp(-((xi / 4.2) ** 8))
    ripple = velocity_window * (
        fields["ripple3"][t_index][:, None] * h3
        + 0.75 * fields["ripple4"][t_index][:, None] * h4
    )
    f = maxwellian * np.exp(args.ripple_amp * np.tanh(ripple))
    return f, {"n": n, "u": u, "temp": temp}


def density(grid, f: np.ndarray) -> np.ndarray:
    return grid.dv * np.sum(f, axis=1)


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

    fig = plt.figure(figsize=(13.8, 10.2), constrained_layout=True)
    spec = fig.add_gridspec(3, 3, height_ratios=(1.0, 0.95, 0.95))
    phase_axes = [fig.add_subplot(spec[0, i]) for i in range(3)]
    ax_xt = fig.add_subplot(spec[1, 0])
    ax_shell = fig.add_subplot(spec[1, 1])
    ax_moments = fig.add_subplot(spec[1, 2])
    ax_signal = fig.add_subplot(spec[2, 0])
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

    density_fluct = data["fields"]["density"]
    xt_abs = max(float(np.max(np.abs(density_fluct))), 1.0e-12)
    xt_image = ax_xt.imshow(density_fluct.T,
                            origin="lower",
                            aspect="auto",
                            extent=(0.0, args.tfinal, 0.0, 2.0 * math.pi),
                            vmin=-xt_abs,
                            vmax=xt_abs,
                            cmap="RdBu_r")
    fig.colorbar(xt_image, ax=ax_xt, label="normalized density drive")
    ax_xt.axhline(data["x_value"], color="#111111", linestyle=":", linewidth=1.0)
    ax_xt.set_title("Shell-model-driven x-t density structure")
    ax_xt.set_xlabel("time")
    ax_xt.set_ylabel("x")

    shell_energy = np.abs(data["shell_history"]) ** 2
    shell_image = ax_shell.imshow(np.log10(shell_energy.T + 1.0e-18),
                                  origin="lower",
                                  aspect="auto",
                                  extent=(0.0, args.tfinal, 0,
                                          args.num_shells - 1),
                                  cmap="viridis")
    fig.colorbar(shell_image, ax=ax_shell, label="log10 shell energy")
    ax_shell.set_title("Sabra shell energy evolution")
    ax_shell.set_xlabel("time")
    ax_shell.set_ylabel("shell")

    final = snapshots[-1]
    ax_moments.plot(x, final["moments"]["n"], label="n", color="#4c78a8")
    ax_moments.plot(x, final["moments"]["u"], label="u", color="#f58518")
    ax_moments.plot(x, final["moments"]["temp"], label="T", color="#54a24b")
    ax_moments.axvline(data["x_value"], color="#777777", linestyle=":",
                       linewidth=1.0)
    ax_moments.set_title(f"Local moments at t={final['time']:.2f}")
    ax_moments.set_xlabel("x")
    ax_moments.grid(True, alpha=0.25)
    ax_moments.legend(fontsize="small")

    ax_signal.plot(data["times"], data["point_values"], color="#1f77b4",
                   linewidth=1.2)
    ax_signal.set_title(
        f"Point signal f(x*,v*,t), x*={data['x_value']:.3f}, "
        f"v*={data['v_value']:.3f}"
    )
    ax_signal.set_xlabel("time")
    ax_signal.set_ylabel("f")
    ax_signal.grid(True, alpha=0.25)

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
        "Shell-model-driven local-Maxwellian turbulence MMS "
        f"(dt_shell={args.shell_dt}, shells={args.num_shells}, kmax={args.kmax})"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    grid = make_grid(args.nx, args.nv, args.vmax)
    times, _k_shell, shell_history = integrate_shell_model(args)
    meta = mode_metadata(args)
    fields = shell_modulated_fields(args, times, np.asarray(grid.x),
                                    shell_history, meta)
    x_index = int(np.argmin(np.abs(np.asarray(grid.x) - args.x_value)))
    v_index = int(np.argmin(np.abs(np.asarray(grid.v) - args.v_value)))
    snapshot_indices = [0, len(times) // 2, len(times) - 1]
    snapshots = []
    for index in snapshot_indices:
        f, moment_data = distribution_from_fields(grid, args, fields, index)
        rho = density(grid, f)
        phi = poisson_solve(grid, rho - np.mean(rho))
        snapshots.append({
            "time": float(times[index]),
            "f": f,
            "density": rho,
            "phi": phi,
            "moments": moment_data,
        })
    point_values = np.empty_like(times)
    for index in range(times.size):
        f, _moment_data = distribution_from_fields(grid, args, fields, index)
        point_values[index] = f[x_index, v_index]
    data = {
        "grid": grid,
        "times": times,
        "shell_history": shell_history,
        "fields": fields,
        "snapshots": snapshots,
        "point_values": point_values,
        "x_index": x_index,
        "v_index": v_index,
        "x_value": float(grid.x[x_index]),
        "v_value": float(grid.v[v_index]),
    }
    write_plot(args.output, args, data)
    print(args.output)
    print(f"x_index={x_index} x={float(grid.x[x_index]):.12g}")
    print(f"v_index={v_index} v={float(grid.v[v_index]):.12g}")
    print(f"point_std={float(np.std(point_values)):.12e}")
    print(f"shell_energy_min={float(np.min(np.abs(shell_history) ** 2)):.12e}")
    print(f"shell_energy_max={float(np.max(np.abs(shell_history) ** 2)):.12e}")
    print(f"f_min={min(float(np.min(item['f'])) for item in snapshots):.12e}")
    print(f"f_max={max(float(np.max(item['f'])) for item in snapshots):.12e}")


if __name__ == "__main__":
    main()
