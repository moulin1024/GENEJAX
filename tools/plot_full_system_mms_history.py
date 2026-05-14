"""Plot full-system MMS error histories from an audit HDF5 report."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


def plot_history(report: Path, output: Path, *, metric: str, variables: tuple[str, ...]) -> None:
    with h5py.File(report, "r") as h5:
        times = np.asarray(h5["sample_times"], dtype=np.float64)
        available = [name for name in h5.keys() if isinstance(h5[name], h5py.Group) and metric in h5[name]]
        selected = variables or tuple(available)
        missing = [name for name in selected if name not in available]
        if missing:
            raise ValueError(f"variables not present in report for metric {metric!r}: {missing}")
        histories = {name: np.asarray(h5[name][metric], dtype=np.float64) for name in selected}

    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
    for name, values in histories.items():
        ax.plot(times, values, marker="o", linewidth=1.8, markersize=4.0, label=name)
    ax.set_xlabel("time")
    ax.set_ylabel(metric)
    ax.set_title(f"Full-system MMS {metric} history")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("case/circular-mms/full_system_mms_10step.h5"))
    parser.add_argument("--output", type=Path, default=Path("case/circular-mms/full_system_mms_linf_history.png"))
    parser.add_argument("--metric", choices=("max_abs", "rms", "rel_l2"), default="max_abs")
    parser.add_argument(
        "--variables",
        nargs="*",
        default=("distribution", "density", "phi", "apar"),
        help="Variables to plot. Defaults to the primary full-system MMS variables.",
    )
    args = parser.parse_args()
    plot_history(args.report, args.output, metric=args.metric, variables=tuple(args.variables))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
