#!/usr/bin/env python3
"""Plot RK4 vs RK4-Galerkin TCV-X21 comparison trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("audit/output/tcv_x21_rk4_vs_galerkin_100step"),
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root
    output = args.output or root / "rk4_vs_galerkin_trajectory.png"
    data = load_trajectory(root)
    plot_trajectory(data, output)
    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary(data, output), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"figure": str(output), "summary": str(summary_path)}, indent=2), flush=True)
    return 0


def load_trajectory(root: Path) -> dict[str, np.ndarray | int]:
    rk4 = root / "runs" / "rk4"
    galerkin = root / "runs" / "rk4_galerkin"
    part_steps = _part_steps(rk4)
    parts = [part for part, _step in part_steps]
    steps = np.asarray([step for _part, step in part_steps], dtype=np.int64)
    times = []
    rk4_phi_stacks = []
    galerkin_phi_stacks = []
    distribution_rel = []
    distribution_max_abs = []
    phi_rel = []
    phi_max_abs = []

    for part in parts:
        with Dataset(rk4 / f"part_{part}" / "em_fields.nc") as a, Dataset(
            galerkin / f"part_{part}" / "em_fields.nc"
        ) as b:
            rk4_phi = np.asarray(a["es_pot"][-1], dtype=np.float64)
            galerkin_phi = np.asarray(b["es_pot"][-1], dtype=np.float64)
            times.append(float(a["time"][-1]))
            rk4_phi_stacks.append(rk4_phi)
            galerkin_phi_stacks.append(galerkin_phi)
            phi_rel.append(relative_l2(galerkin_phi - rk4_phi, rk4_phi))
            phi_max_abs.append(float(np.max(np.abs(galerkin_phi - rk4_phi))))

        with Dataset(rk4 / f"part_{part}" / "checkpoint_1.nc") as a, Dataset(
            galerkin / f"part_{part}" / "checkpoint_1.nc"
        ) as b:
            rk4_dist = np.asarray(a["dist_func"][0], dtype=np.float64)
            galerkin_dist = np.asarray(b["dist_func"][0], dtype=np.float64)
            distribution_rel.append(relative_l2(galerkin_dist - rk4_dist, rk4_dist))
            distribution_max_abs.append(float(np.max(np.abs(galerkin_dist - rk4_dist))))

    final_phi = np.asarray(rk4_phi_stacks[-1], dtype=np.float64)
    phi_index, mesh_index = np.unravel_index(int(np.argmax(np.abs(final_phi))), final_phi.shape)
    rk4_probe = np.asarray([phi[phi_index, mesh_index] for phi in rk4_phi_stacks], dtype=np.float64)
    galerkin_probe = np.asarray([phi[phi_index, mesh_index] for phi in galerkin_phi_stacks], dtype=np.float64)

    return {
        "steps": steps,
        "times": np.asarray(times, dtype=np.float64),
        "phi_index": int(phi_index),
        "mesh_index": int(mesh_index),
        "rk4_phi_probe": rk4_probe,
        "galerkin_phi_probe": galerkin_probe,
        "phi_relative_l2": np.asarray(phi_rel, dtype=np.float64),
        "phi_max_abs": np.asarray(phi_max_abs, dtype=np.float64),
        "distribution_relative_l2": np.asarray(distribution_rel, dtype=np.float64),
        "distribution_max_abs": np.asarray(distribution_max_abs, dtype=np.float64),
    }


def plot_trajectory(data: dict[str, np.ndarray | int], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    steps = np.asarray(data["steps"], dtype=np.int64)
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 9.5), sharex=True, constrained_layout=True)

    ax = axes[0]
    ax.plot(steps, data["rk4_phi_probe"], marker="o", label="RK4")
    ax.plot(steps, data["galerkin_phi_probe"], marker="s", linestyle="--", label="RK4-Galerkin")
    ax.set_title(
        rf"Representative $\phi$ "
        rf"(phi index {int(data['phi_index'])}, mesh index {int(data['mesh_index'])})"
    )
    ax.set_ylabel(r"$\phi$")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1]
    ax.semilogy(steps, np.maximum(data["phi_relative_l2"], 1.0e-18), marker="o", label=r"$\phi$")
    ax.semilogy(
        steps,
        np.maximum(data["distribution_relative_l2"], 1.0e-18),
        marker="s",
        label="distribution",
    )
    ax.set_title("RK4-Galerkin vs RK4 relative L2")
    ax.set_ylabel("relative L2")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    ax = axes[2]
    ax.semilogy(steps, np.maximum(data["phi_max_abs"], 1.0e-18), marker="o", label=r"$\phi$")
    ax.semilogy(
        steps,
        np.maximum(data["distribution_max_abs"], 1.0e-18),
        marker="s",
        label="distribution",
    )
    ax.set_title("RK4-Galerkin minus RK4 max absolute difference")
    ax.set_xlabel("step")
    ax.set_ylabel("max abs")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    fig.suptitle(
        f"TCV-X21 {int(steps[-1])}-step GPU run: RK4-3/8 vs RK4-3/8 + Galerkin",
        fontsize=13,
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def summary(data: dict[str, np.ndarray | int], output: Path) -> dict[str, object]:
    return {
        "schema": "genejax_refactor.tcv_x21_rk4_galerkin_trajectory_plot.v1",
        "figure": str(output),
        "steps": [int(value) for value in np.asarray(data["steps"], dtype=np.int64)],
        "phi_index": int(data["phi_index"]),
        "mesh_index": int(data["mesh_index"]),
        "final_phi_relative_l2": float(np.asarray(data["phi_relative_l2"])[-1]),
        "final_distribution_relative_l2": float(np.asarray(data["distribution_relative_l2"])[-1]),
        "max_phi_relative_l2": float(np.max(np.asarray(data["phi_relative_l2"]))),
        "max_distribution_relative_l2": float(np.max(np.asarray(data["distribution_relative_l2"]))),
    }


def relative_l2(error: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(error).ravel()) / max(np.linalg.norm(np.asarray(reference).ravel()), 1.0e-300))


def _part_steps(run_dir: Path) -> list[tuple[int, int]]:
    summary_path = run_dir / "streaming_run_summary.json"
    if summary_path.exists():
        with summary_path.open(encoding="utf-8") as f:
            run_summary = json.load(f)
        part_steps = []
        for entry in run_summary.get("output_manifest", ()):
            if entry.get("kind") != "em_fields":
                continue
            path = Path(str(entry["path"]))
            part_name = path.parent.name
            if not part_name.startswith("part_"):
                continue
            part_steps.append((int(part_name.removeprefix("part_")), int(entry["start_step"])))
        if part_steps:
            return sorted(part_steps)
    parts = sorted(int(path.name.removeprefix("part_")) for path in run_dir.glob("part_*") if path.is_dir())
    return [(part, 0 if part == 1 else (part - 1) * 10) for part in parts]


if __name__ == "__main__":
    raise SystemExit(main())
