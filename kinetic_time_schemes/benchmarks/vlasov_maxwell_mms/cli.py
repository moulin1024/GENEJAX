#!/usr/bin/env python3
"""CLI for single-endpoint MMS method comparisons."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict

import numpy as np

from ...array_backend import set_backend
from .types import PREDICTOR_ORDER, RunDiagnostics
from .schemes import run_case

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
    metrics = ["rel_f", "rel_phi", "rel_apar", "rel_epar"]
    values = np.asarray([[getattr(result, metric) for result in results]
                         for metric in metrics])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    x = np.arange(len(labels))
    width = 0.18
    for i, metric in enumerate(metrics):
        axes[0].bar(x + (i - 1.5) * width, values[i], width, label=metric)
    axes[0].set_yscale("log")
    axes[0].set_ylim(bottom=1.0e-7)
    axes[0].set_xticks(x, labels, rotation=15)
    axes[0].set_ylabel("relative error")
    axes[0].grid(True, which="both", axis="y", alpha=0.25)
    axes[0].legend(fontsize="small")

    solves = [result.field_solves for result in results]
    axes[1].bar(labels, solves, color="#4c78a8")
    axes[1].set_ylabel("component field solves")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.savefig(path, dpi=180)


def print_results(results: list[RunDiagnostics]) -> None:
    header = (
        "method             rel_f      rel_phi    rel_A      rel_E      "
        "field_solves stable"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        print(f"{result.method:16s} "
              f"{result.rel_f:10.3e} "
              f"{result.rel_phi:10.3e} "
              f"{result.rel_apar:10.3e} "
              f"{result.rel_epar:10.3e} "
              f"{result.field_solves:12d} "
              f"{str(result.stable):>6s}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--nv", type=int, default=36)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.008)
    parser.add_argument("--tfinal", type=float, default=0.24)
    parser.add_argument("--burst-width-window", type=float, default=None,
                        help=("Optional time scale used only for synthetic "
                              "burst widths. Burst centers still use tfinal."))
    parser.add_argument("--burst-amp-scale", type=float, default=1.0,
                        help="Multiplier for synthetic burst amplitudes.")
    parser.add_argument("--predictor", choices=list(PREDICTOR_ORDER),
                        default="cubic")
    parser.add_argument("--startup", choices=("exact", "bootstrap"),
                        default="exact")
    parser.add_argument("--stage-corrector",
                        choices=("none",
                                 "endpoint-anchored",
                                 "endpoint-rhs-defect"),
                        default="none",
                        help=("Redo each RK step once using the single endpoint "
                              "field solve as a time-interpolation anchor."))
    parser.add_argument("--methods", type=str, default="galerkin,full,cubic")
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--kmax", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eps-phi", type=float, default=0.45)
    parser.add_argument("--eps-a", type=float, default=0.40)
    parser.add_argument("--eps-e", type=float, default=0.35)
    parser.add_argument("--chi-phi-amp", type=float, default=0.35)
    parser.add_argument("--chi-a-amp", type=float, default=0.30)
    parser.add_argument("--chi-e-amp", type=float, default=0.40)
    parser.add_argument("--chi-moment-amp", type=float, default=0.20)
    parser.add_argument("--mu-phi", type=float, default=0.0)
    parser.add_argument("--mu-a", type=float, default=0.0)
    parser.add_argument("--qn-coupling", type=float, default=0.45)
    parser.add_argument("--ampere-coupling", type=float, default=0.50)
    parser.add_argument("--ohm-coupling", type=float, default=0.40)
    parser.add_argument("--lambda-floor", type=float, default=1.0)
    parser.add_argument("--lambda-n", type=float, default=0.10)
    parser.add_argument("--lambda-e", type=float, default=0.15)
    parser.add_argument("--density-drive", type=float, default=0.20)
    parser.add_argument("--force-phi", type=float, default=0.70)
    parser.add_argument("--force-a", type=float, default=0.45)
    parser.add_argument("--force-e", type=float, default=0.55)
    parser.add_argument("--local-ohm-alpha", type=float, default=0.6)
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--attention-memory-rank", type=int, default=0,
                        help=("Number of endpoint defect candidates kept for "
                              "attention selection. 0 means subspace-rank."))
    parser.add_argument("--spatial-response-rank", type=int, default=12)
    parser.add_argument("--subspace-ridge", type=float, default=1.0e-12)
    parser.add_argument("--subspace-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--subspace-theta", type=float, default=1.0)
    parser.add_argument("--subspace-update",
                        choices=("increment", "prediction-defect"),
                        default="increment")
    parser.add_argument("--response-mode",
                        choices=("least-squares",
                                 "attention",
                                 "diagonal",
                                 "galerkin",
                                 "recycled-galerkin",
                                 "attention-galerkin",
                                 "attention-prior-galerkin",
                                 "crossfield-attention-galerkin"),
                        default="least-squares")
    parser.add_argument("--ohm-response-mode",
                        choices=("local",
                                 "subspace",
                                 "galerkin",
                                 "recycled-galerkin",
                                 "attention-galerkin",
                                 "attention-prior-galerkin",
                                 "crossfield-attention-galerkin"),
                        default="local")
    parser.add_argument("--attention-temperature", type=float, default=0.01)
    parser.add_argument("--attention-recency", type=float, default=0.20)
    parser.add_argument("--attention-prior-lambda", type=float, default=0.0)
    parser.add_argument("--attention-select",
                        choices=("topk",
                                 "diverse",
                                 "anchor-diverse",
                                 "operator-greedy",
                                 "multihead",
                                 "multihead-pod",
                                 "pod"),
                        default="topk")
    parser.add_argument("--theta-mode",
                        choices=("fixed", "gated"),
                        default="fixed")
    parser.add_argument("--gate-eta-off", type=float, default=2.0e-3)
    parser.add_argument("--gate-eta-on", type=float, default=6.0e-3)
    parser.add_argument("--gate-ohm-eta-off", type=float, default=2.0e-3)
    parser.add_argument("--gate-ohm-eta-on", type=float, default=6.0e-3)
    parser.add_argument("--gate-residual-good", type=float, default=0.50)
    parser.add_argument("--gate-residual-bad", type=float, default=0.95)
    parser.add_argument("--gate-source-floor", type=float, default=1.0e-12)
    parser.add_argument("--fallback-mode",
                        choices=("off", "defect"),
                        default="off",
                        help=("Use stage full field solves when the predictor "
                              "defect indicates unreliable recycled feedback."))
    parser.add_argument("--fallback-action",
                        choices=("stage", "step"),
                        default="stage",
                        help=("Use a full solve only for the flagged stage, "
                              "or restart the whole step with full-RK4."))
    parser.add_argument("--fallback-eta", type=float, default=2.0e-2)
    parser.add_argument("--fallback-ohm-eta", type=float, default=2.0e-2)
    parser.add_argument("--fallback-residual", type=float, default=0.95)
    parser.add_argument("--fallback-hold-steps", type=int, default=0,
                        help=("After a step-level fallback, keep using "
                              "full-RK4 for this many additional steps."))
    parser.add_argument("--recovery-mode",
                        choices=("off",
                                 "temporal",
                                 "defect-attention",
                                 "subspace",
                                 "force",
                                 "projected-rhs"),
                        default="off",
                        help=("Apply a cheap endpoint residual correction at "
                              "later RK substages."))
    parser.add_argument("--recovery-rank", type=int, default=4)
    parser.add_argument("--rhs-projection-rank", type=int, default=4)
    parser.add_argument("--recovery-theta", type=float, default=0.5)
    parser.add_argument("--recovery-temperature", type=float, default=0.02)
    parser.add_argument("--recovery-recency", type=float, default=0.20)
    parser.add_argument("--recovery-eta-off", type=float, default=1.0e-3)
    parser.add_argument("--recovery-eta-on", type=float, default=4.0e-3)
    parser.add_argument("--recovery-limiter", type=float, default=1.0)
    parser.add_argument("--recovery-floor", type=float, default=1.0e-8)
    parser.add_argument("--stable-rel-max", type=float, default=0.5)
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
            handle.write("\n")
    if args.plot:
        write_bar_plot(args.plot, results)


if __name__ == "__main__":
    main()
