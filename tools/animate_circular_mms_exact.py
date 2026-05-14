#!/usr/bin/env python3
"""Animate the analytical circular MMS fields without running Vlasov."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import numpy as np


def _ensure_mpl_cache() -> None:
    cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))


_ensure_mpl_cache()

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlasov.initialization.mesh import load_equilibrium_mesh
from vlasov.timestep.mms.sympy_circular import circular_mms_callables

jax.config.update("jax_enable_x64", True)


def _load_metadata(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as h5:
        raw = h5["metadata_json"][()]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(str(raw))


def circular_mms_field(mesh: Any, *, time_value: float, phi_value: float, field_name: str, metadata: dict[str, Any]) -> np.ndarray:
    r0 = float(metadata.get("r0", 1.0))
    rho_sep = float(metadata.get("rho_sep", 0.5))
    rhomin = float(metadata.get("rho_min", metadata.get("rho_min_normalized", 0.35))) * rho_sep
    rhomax = float(metadata.get("rho_max", metadata.get("rho_max_normalized", 0.75))) * rho_sep
    nrad = int(metadata.get("nrad", 1))
    npol = int(metadata.get("npol", 1))
    ntor = int(metadata.get("ntor", 1))
    omega = float(metadata.get("omega", 1.0))
    phi_amp = float(metadata.get("phi_amp", 1.0))
    apar_amp = float(metadata.get("apar_amp", 0.35))
    bpar_amp = float(metadata.get("bpar_amp", 0.1))
    apar_phase = float(metadata.get("apar_phase", 0.35))
    phi_phase = float(metadata.get("phi_phase", 0.0))
    bpar_phase = float(metadata.get("bpar_phase", 0.7))
    m_pol = float(metadata.get("m_pol", 2))
    n_tor = float(metadata.get("n_tor", 1))
    ballooning_amp = float(metadata.get("ballooning_amp", 0.45))
    ballooning_theta0 = float(metadata.get("ballooning_theta0", 0.0))
    harmonic_amp = float(metadata.get("harmonic_amp", 0.25))
    harmonic_phase = float(metadata.get("harmonic_phase", 0.6))

    if field_name not in ("phi", "apar", "epar", "bpar"):
        raise ValueError("--field must be one of: phi, apar, epar, bpar")
    expr = circular_mms_callables()
    args = (
        jnp.asarray(mesh.rr, dtype=jnp.float64),
        jnp.asarray(mesh.zz, dtype=jnp.float64),
        jnp.asarray(float(phi_value), dtype=jnp.float64),
        jnp.asarray(float(time_value), dtype=jnp.float64),
        r0,
        rhomin,
        rhomax,
        float(nrad),
        float(npol),
        float(ntor),
        omega,
        phi_amp,
        apar_amp,
        bpar_amp,
        apar_phase,
        m_pol,
        n_tor,
        ballooning_amp,
        ballooning_theta0,
        harmonic_amp,
        harmonic_phase,
        phi_phase,
        bpar_phase,
    )
    values = np.asarray(expr[field_name](*args), dtype=np.float64)
    return np.where(np.asarray(mesh.active_mask, dtype=bool), values, np.nan)


def _plot_stack(
    output: Path,
    *,
    fields: tuple[str, ...],
    stacks: dict[str, np.ndarray],
    times: np.ndarray,
    fps: float,
    frames_dir: Path | None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    n_fields = len(fields)
    fig, axes = plt.subplots(1, n_fields, figsize=(5.0 * n_fields, 4.8), constrained_layout=True)
    if n_fields == 1:
        axes = np.asarray([axes])
    images = []
    titles = []
    for ax, field in zip(axes, fields, strict=True):
        stack = stacks[field]
        finite = np.isfinite(stack)
        if not np.any(finite):
            raise ValueError(f"field {field!r} contains no finite values")
        vmax = float(np.nanmax(np.abs(stack[finite])))
        if vmax == 0.0:
            vmax = 1.0
        image = ax.imshow(stack[0].T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
        title = ax.set_title(f"{field}, t={times[0]:.4f}")
        ax.set_xlabel("R index")
        ax.set_ylabel("Z index")
        fig.colorbar(image, ax=ax, label=field, shrink=0.84)
        images.append(image)
        titles.append(title)

    def update(frame: int):
        artists = []
        for field, image, title in zip(fields, images, titles, strict=True):
            image.set_data(stacks[field][frame].T)
            title.set_text(f"{field}, t={times[frame]:.4f}")
            artists.extend((image, title))
        return tuple(artists)

    animation = FuncAnimation(fig, update, frames=times.size, blit=False)
    animation.save(output, writer=PillowWriter(fps=float(fps)))
    plt.close(fig)

    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i in range(times.size):
            fig, axes = plt.subplots(1, n_fields, figsize=(5.0 * n_fields, 4.8), constrained_layout=True)
            if n_fields == 1:
                axes = np.asarray([axes])
            for ax, field in zip(axes, fields, strict=True):
                stack = stacks[field]
                finite = np.isfinite(stack)
                vmax = float(np.nanmax(np.abs(stack[finite]))) if np.any(finite) else 1.0
                if vmax == 0.0:
                    vmax = 1.0
                image = ax.imshow(
                    stack[i].T,
                    origin="lower",
                    cmap="RdBu_r",
                    vmin=-vmax,
                    vmax=vmax,
                    interpolation="nearest",
                )
                ax.set_title(f"{field}, t={times[i]:.4f}")
                ax.set_xlabel("R index")
                ax.set_ylabel("Z index")
                fig.colorbar(image, ax=ax, label=field, shrink=0.84)
            fig.savefig(frames_dir / f"mms_exact_{i:04d}.png", dpi=150)
            plt.close(fig)


def run(args: argparse.Namespace) -> None:
    mesh = load_equilibrium_mesh(args.domain)
    metadata = _load_metadata(args.exact_h5)
    metadata = {**metadata, "omega": float(args.omega if args.omega is not None else metadata.get("omega", 1.0))}
    metadata.update(
        {
            "phi_amp": float(args.phi_amp if args.phi_amp is not None else metadata.get("phi_amp", 1.0)),
            "apar_amp": float(args.apar_amp if args.apar_amp is not None else metadata.get("apar_amp", 0.35)),
            "bpar_amp": float(args.bpar_amp if args.bpar_amp is not None else metadata.get("bpar_amp", 0.1)),
            "apar_phase": float(args.apar_phase if args.apar_phase is not None else metadata.get("apar_phase", 0.35)),
            "phi_phase": float(metadata.get("phi_phase", 0.0)),
            "bpar_phase": float(metadata.get("bpar_phase", 0.7)),
            "m_pol": int(metadata.get("m_pol", 2)),
            "n_tor": int(metadata.get("n_tor", 1)),
            "ballooning_amp": float(metadata.get("ballooning_amp", 0.45)),
            "ballooning_theta0": float(metadata.get("ballooning_theta0", 0.0)),
            "harmonic_amp": float(metadata.get("harmonic_amp", 0.25)),
            "harmonic_phase": float(metadata.get("harmonic_phase", 0.6)),
        }
    )
    times = np.linspace(float(args.t_min), float(args.t_max), int(args.frames))
    fields = tuple(args.fields if args.fields else (args.field,))
    stacks = {
        field: np.asarray(
            [
                circular_mms_field(
                    mesh,
                    time_value=float(t),
                    phi_value=float(args.phi),
                    field_name=field,
                    metadata=metadata,
                )
                for t in times
            ],
            dtype=np.float64,
        )
        for field in fields
    }
    _plot_stack(args.output, fields=fields, stacks=stacks, times=times, fps=float(args.fps), frames_dir=args.frames_dir)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "frames_dir": str(args.frames_dir) if args.frames_dir is not None else None,
                "fields": fields,
                "frames": int(args.frames),
                "t_min": float(args.t_min),
                "t_max": float(args.t_max),
                "omega": float(metadata["omega"]),
                "phi": float(args.phi),
                "phi_amp": float(metadata["phi_amp"]),
                "apar_amp": float(metadata["apar_amp"]),
                "bpar_amp": float(metadata["bpar_amp"]),
                "apar_phase": float(metadata["apar_phase"]),
                "m_pol": int(metadata["m_pol"]),
                "n_tor": int(metadata["n_tor"]),
            },
            indent=2,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=Path, default=Path("case/circular-mms/equilibrium_domain.h5"))
    parser.add_argument("--exact-h5", type=Path, default=Path("case/circular-mms/circular_mms_exact.h5"))
    parser.add_argument("--output", type=Path, default=Path("case/circular-mms/circular_mms_exact_phi.gif"))
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--field", choices=("phi", "apar", "epar", "bpar"), default="phi")
    parser.add_argument("--fields", nargs="*", choices=("phi", "apar", "epar", "bpar"), default=None)
    parser.add_argument("--phi", type=float, default=0.0)
    parser.add_argument("--omega", type=float, default=8.0, help="Override MMS omega for visible animation.")
    parser.add_argument("--phi-amp", type=float, default=None)
    parser.add_argument("--apar-amp", type=float, default=None)
    parser.add_argument("--bpar-amp", type=float, default=None)
    parser.add_argument("--apar-phase", type=float, default=None)
    parser.add_argument("--t-min", type=float, default=0.0)
    parser.add_argument("--t-max", type=float, default=0.8)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--fps", type=float, default=12.0)
    args = parser.parse_args()
    if args.frames <= 1:
        raise ValueError("--frames must be greater than 1")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
