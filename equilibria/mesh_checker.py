#!/usr/bin/env python3
"""Plot active and ghost nodes from a saved equilibrium-domain mesh."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np

_cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def _read_optional_array(h5: h5py.File, name: str) -> np.ndarray | None:
    if name not in h5:
        return None
    return np.asarray(h5[name])


def _read_metadata(h5: h5py.File) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if "metadata_json" in h5:
        raw = h5["metadata_json"][()]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        metadata.update(json.loads(str(raw)))
    for key, value in h5.attrs.items():
        metadata.setdefault(key, value.item() if hasattr(value, "item") else value)
    return metadata


def read_mesh(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as h5:
        required = ("r", "z", "active_mask", "ghost_mask", "computational_mask")
        missing = [name for name in required if name not in h5]
        if missing:
            raise ValueError(f"{path} is missing required dataset(s): {', '.join(missing)}")

        r = np.asarray(h5["r"], dtype=float)
        z = np.asarray(h5["z"], dtype=float)
        mesh = {
            "path": path,
            "r": r,
            "z": z,
            "active_mask": np.asarray(h5["active_mask"], dtype=bool),
            "ghost_mask": np.asarray(h5["ghost_mask"], dtype=bool),
            "computational_mask": np.asarray(h5["computational_mask"], dtype=bool),
            "district": _read_optional_array(h5, "district"),
            "divertor_polygon": _read_optional_array(h5, "divertor_polygon"),
            "exclusion_polygon": _read_optional_array(h5, "exclusion_polygon"),
            "metadata": _read_metadata(h5),
        }

    expected_shape = (r.size, z.size)
    for name in ("active_mask", "ghost_mask", "computational_mask"):
        if mesh[name].shape != expected_shape:
            raise ValueError(f"{name} has shape {mesh[name].shape}, expected {expected_shape}")
    if mesh["district"] is not None and mesh["district"].shape != expected_shape:
        raise ValueError(f"district has shape {mesh['district'].shape}, expected {expected_shape}")
    return mesh


def _plot_polygons(ax: plt.Axes, mesh: dict[str, Any]) -> None:
    for name, color, label in (
        ("divertor_polygon", "#111111", "divertor polygon"),
        ("exclusion_polygon", "#7b3294", "exclusion polygon"),
    ):
        polygon = mesh[name]
        if polygon is None or len(polygon) == 0:
            continue
        closed = np.vstack((polygon, polygon[0]))
        ax.plot(closed[:, 0], closed[:, 1], color=color, lw=0.8, label=label)


def plot_mesh(mesh: dict[str, Any], output: Path) -> None:
    rr, zz = np.meshgrid(mesh["r"], mesh["z"], indexing="ij")
    active = mesh["active_mask"]
    ghost = mesh["ghost_mask"]

    fig, ax = plt.subplots(figsize=(6.8, 6.0), dpi=220, constrained_layout=True)
    ax.scatter(rr[active], zz[active], s=0.18, color="#1f77b4", linewidths=0)
    ax.scatter(rr[ghost], zz[ghost], s=0.28, color="#ff9f1c", linewidths=0)
    ax.set_title("Equilibrium finite-difference mesh")
    ax.legend(
        handles=[
            Patch(facecolor="#1f77b4", label=f"active nodes: {int(np.count_nonzero(active))}"),
            Patch(facecolor="#ff9f1c", label=f"ghost nodes: {int(np.count_nonzero(ghost))}"),
        ],
        loc="upper right",
        fontsize=7,
        framealpha=0.9,
    )

    _plot_polygons(ax, mesh)
    ax.set_xlabel("R")
    ax.set_ylabel("Z")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.25, alpha=0.35)

    metadata = mesh["metadata"]
    title_parts = [str(mesh["path"])]
    if "spacing" in metadata:
        title_parts.append(f"spacing={metadata['spacing']}")
    if "ghost_layers" in metadata:
        title_parts.append(f"ghost_layers={metadata['ghost_layers']}")
    fig.suptitle(" | ".join(title_parts), fontsize=10)
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("equilibrium_domain.h5"))
    parser.add_argument("--output", type=Path, help="Plot path. Defaults to ./<input-stem>_mesh.png.")
    args = parser.parse_args()

    output = args.output or Path(f"{args.input.stem}_mesh.png")
    mesh = read_mesh(args.input)
    plot_mesh(mesh, output)
    print(
        json.dumps(
            {
                "input": str(args.input),
                "plot": str(output),
                "nr": int(mesh["r"].size),
                "nz": int(mesh["z"].size),
                "active_nodes": int(np.count_nonzero(mesh["active_mask"])),
                "ghost_nodes": int(np.count_nonzero(mesh["ghost_mask"])),
                "computational_nodes": int(np.count_nonzero(mesh["computational_mask"])),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
