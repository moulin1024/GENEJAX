"""CLI for Vlasov-Poisson MMS method comparisons."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict

import numpy as np

from ...array_backend import set_backend
from .schemes import run_case
from .types import PREDICTOR_ORDER, RunDiagnostics


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def write_bar_plot(path: str, results: list[RunDiagnostics]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    labels = [result.method for result in results]
    metrics = ["rel_f", "rel_density", "rel_phi", "rel_efield"]
    values = np.asarray([[getattr(result, metric) for result in results]
                         for metric in metrics])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    x = np.arange(len(labels))
    width = 0.18
    for i, metric in enumerate(metrics):
        axes[0].bar(x + (i - 1.5) * width, values[i], width, label=metric)
    axes[0].set_yscale("log")
    axes[0].set_ylim(bottom=1.0e-8)
    axes[0].set_xticks(x, labels, rotation=15)
    axes[0].set_ylabel("relative error")
    axes[0].grid(True, which="both", axis="y", alpha=0.25)
    axes[0].legend(fontsize="small")
    solves = [result.field_solves for result in results]
    axes[1].bar(labels, solves, color="#4c78a8")
    axes[1].set_ylabel("Poisson solves")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.savefig(path, dpi=180)


def print_results(results: list[RunDiagnostics]) -> None:
    header = (
        "method             rel_f      rel_n      rel_phi    rel_E      "
        "poisson_solves stable"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        print(f"{result.method:16s} "
              f"{result.rel_f:10.3e} "
              f"{result.rel_density:10.3e} "
              f"{result.rel_phi:10.3e} "
              f"{result.rel_efield:10.3e} "
              f"{result.field_solves:14d} "
              f"{str(result.stable):>6s}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--nv", type=int, default=48)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.006)
    parser.add_argument("--tfinal", type=float, default=0.24)
    parser.add_argument("--predictor", choices=list(PREDICTOR_ORDER),
                        default="cubic")
    parser.add_argument("--startup", choices=("exact", "bootstrap"),
                        default="exact")
    parser.add_argument("--methods", type=str, default="galerkin,full,cubic,am4")
    parser.add_argument("--force-coupling", type=float, default=1.0)
    parser.add_argument("--density-amp", type=float, default=0.32)
    parser.add_argument("--flow-amp", type=float, default=0.42)
    parser.add_argument("--temp-amp", type=float, default=0.28)
    parser.add_argument("--ripple-amp", type=float, default=0.18)
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--subspace-ridge", type=float, default=1.0e-10)
    parser.add_argument("--subspace-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--subspace-theta", type=float, default=1.0)
    parser.add_argument("--stable-rel-max", type=float, default=1.0e2)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None,
                        help=("Array backend for numerical kernels. Defaults "
                              "to KINETIC_TIME_SCHEMES_ARRAY_BACKEND or numpy."))
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--plot", type=str, default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.array_backend is not None:
        set_backend(args.array_backend)
    results = run_case(args)
    print_results(results)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump([asdict(result) for result in results], handle, indent=2)
    if args.plot:
        write_bar_plot(args.plot, results)


if __name__ == "__main__":
    main()
