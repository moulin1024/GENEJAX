"""Complex-plane stability regions for multimode Vlasov-Poisson field reuse.

This is a modal surrogate for the linearized Vlasov-Poisson field coupling.
Each modal scalar problem is

    y_k' = lambda y_k + f_k y_k,
    f_k = -coupling / k,

so the Poisson electric-field response decays like |E_k/rho_k| ~ 1/k.  The
low-rank Galerkin model captures the first ``rank`` low-k field responses
exactly and leaves higher modes on cubic endpoint prediction.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np

from ...stability import am4_pece_radius, rk4_radius, scalar_reconstruction_radius


@dataclass(frozen=True)
class Config:
    kmax: int
    rank: int
    coupling: float
    real_min: float
    real_max: float
    imag_min: float
    imag_max: float
    grid: int
    chunk_size: int


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def complex_grid(config: Config):
    real = np.linspace(config.real_min, config.real_max, config.grid)
    imag = np.linspace(config.imag_min, config.imag_max, config.grid)
    x, y = np.meshgrid(real, imag)
    return x, y, x + 1j * y


def feedback_spectrum(config: Config) -> np.ndarray:
    k = np.arange(1, config.kmax + 1, dtype=float)
    return -config.coupling / k


def method_radii(z: np.ndarray, config: Config) -> dict[str, np.ndarray]:
    feedback = feedback_spectrum(config)
    shifted = z[..., None] + feedback[None, None, :]
    print(f"[1/4] full RK4, kmax={config.kmax}", flush=True)
    full = np.max(rk4_radius(shifted), axis=-1)
    print("[2/4] AM4 PECE", flush=True)
    am4 = np.max(am4_pece_radius(shifted, chunk_size=config.chunk_size), axis=-1)

    exact_feedback = feedback.astype(complex)
    zero = np.zeros_like(exact_feedback)
    print("[3/4] cubic field predictor", flush=True)
    cubic = scalar_reconstruction_radius(
        z,
        exact_feedback,
        zero,
        chunk_size=config.chunk_size,
    )
    gal_correction = np.zeros_like(exact_feedback)
    gal_correction[:min(config.rank, config.kmax)] = exact_feedback[:min(
        config.rank, config.kmax)]
    print(f"[4/4] low-rank Galerkin, rank={config.rank}", flush=True)
    galerkin = scalar_reconstruction_radius(
        z,
        exact_feedback,
        gal_correction,
        chunk_size=config.chunk_size,
    )
    return {
        "full": np.asarray(full),
        "am4_pece": np.asarray(am4),
        "cubic": np.asarray(cubic),
        "galerkin": np.asarray(galerkin),
    }


def stable_area(radius: np.ndarray, config: Config) -> float:
    dx = (config.real_max - config.real_min) / max(config.grid - 1, 1)
    dy = (config.imag_max - config.imag_min) / max(config.grid - 1, 1)
    return float(np.count_nonzero(radius <= 1.0) * dx * dy)


def write_json(path: str, config: Config, radii: dict[str, np.ndarray]) -> None:
    summary = {}
    for name, radius in radii.items():
        summary[name] = {
            "stable_area": stable_area(radius, config),
            "min_radius": float(np.min(radius)),
            "max_radius": float(np.max(radius)),
        }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({
            "config": asdict(config),
            "feedback": feedback_spectrum(config).tolist(),
            "summary": summary,
        }, handle, indent=2)


def plot(path: str, config: Config, x: np.ndarray, y: np.ndarray,
         radii: dict[str, np.ndarray]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    order = [
        ("full", "full RK4"),
        ("am4_pece", "AB4 + AM4 PECE"),
        ("cubic", "cubic field predictor"),
        ("galerkin", f"low-rank Galerkin, rank={config.rank}"),
    ]
    stable_cmap = ListedColormap(["#ffffff", "#b7e4b0"])
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 9.0), constrained_layout=True)
    axes = axes.ravel()
    levels = [1.0]
    for axis, (key, title) in zip(axes, order):
        radius = radii[key]
        stable = radius <= 1.0
        image = axis.imshow(
            stable.astype(float),
            origin="lower",
            extent=[config.real_min, config.real_max,
                    config.imag_min, config.imag_max],
            aspect="auto",
            cmap=stable_cmap,
            vmin=0.0,
            vmax=1.0,
            alpha=0.92,
        )
        axis.contour(x, y, radius, levels=levels, colors="#d62728",
                     linewidths=1.2)
        axis.axhline(0.0, color="#777777", linewidth=0.8)
        axis.axvline(0.0, color="#777777", linewidth=0.8)
        axis.set_title(
            f"{title}\n"
            f"stable area={stable_area(radius, config):.2f}, "
            f"max rho={np.max(radius):.2e}"
        )
        axis.set_xlabel(r"$\mathrm{Re}(z)$")
        axis.set_ylabel(r"$\mathrm{Im}(z)$")
        axis.grid(True, alpha=0.25)
        colorbar = fig.colorbar(image, ax=axis, ticks=[0, 1],
                                label="stable mask")
        colorbar.ax.set_yticklabels(["unstable", "stable"])

    if abs(config.coupling - 1.0) < 1.0e-14:
        feedback_label = r"$f_k=-1/k$"
    else:
        feedback_label = rf"$f_k=-g/k$, $g={config.coupling}$"
    fig.suptitle(
        f"Complex-plane stability for {config.kmax}-mode "
        "Vlasov-Poisson field-response surrogate\n"
        + feedback_label + "; "
        + rf"Galerkin captures $k\leq {config.rank}$",
        fontsize=13,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kmax", type=int, default=32)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--coupling", type=float, default=1.0)
    parser.add_argument("--real-min", type=float, default=-5.0)
    parser.add_argument("--real-max", type=float, default=1.0)
    parser.add_argument("--imag-min", type=float, default=-5.0)
    parser.add_argument("--imag-max", type=float, default=5.0)
    parser.add_argument("--grid", type=int, default=260)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "vlasov_poisson_linear_32mode_complex_stability_rank4.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "vlasov_poisson_linear_32mode_complex_stability_rank4.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config(
        kmax=args.kmax,
        rank=args.rank,
        coupling=args.coupling,
        real_min=args.real_min,
        real_max=args.real_max,
        imag_min=args.imag_min,
        imag_max=args.imag_max,
        grid=args.grid,
        chunk_size=args.chunk_size,
    )
    print(
        f"building complex grid: {config.grid}x{config.grid}, "
        f"kmax={config.kmax}, rank={config.rank}",
        flush=True,
    )
    x, y, z = complex_grid(config)
    print("computing spectral radii", flush=True)
    radii = method_radii(z, config)
    write_json(args.output, config, radii)
    plot(args.plot, config, x, y, radii)
    print(args.output)
    print(args.plot)
    for key in ("full", "am4_pece", "cubic", "galerkin"):
        print(f"{key:10s} stable_area={stable_area(radii[key], config):.6g} "
              f"max_rho={np.max(radii[key]):.6e}")


if __name__ == "__main__":
    main()
