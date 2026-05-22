#!/usr/bin/env python3
"""Standalone audit for the JAX RK4 field-line tracing stage.

This tool isolates the ``trace_rk4_device`` workload used by the Vlasov
initialization path so CPU and GPU backends can be compared without running the
rest of initialization. It can either inherit the current JAX backend or
respawn itself with ``JAX_PLATFORMS=cpu`` or ``cuda``.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("case/tcv-21/vlasov_config.json"))
    parser.add_argument(
        "--platform",
        choices=("cpu", "cuda"),
        default=None,
        help="Respawn the audit with JAX_PLATFORMS set to this backend.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of timed steady-state trace runs after warmup/compile.",
    )
    parser.add_argument(
        "--build-domain",
        action="store_true",
        help="Build the equilibrium domain from equilibrium_source instead of loading equilibrium_domain.h5.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional HDF5 output path for the final traced endpoints.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional JSON file for the summary payload.",
    )
    parser.add_argument(
        "--preallocate",
        action="store_true",
        help="Keep CUDA preallocation enabled. Default disables it for clearer GPU audit numbers.",
    )
    parser.add_argument(
        "--allocator",
        choices=("default", "platform", "cuda_malloc_async"),
        default="default",
        help="Optional GPU allocator override for the respawned child process.",
    )
    parser.add_argument(
        "--child",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def _child_command(args: argparse.Namespace) -> List[str]:
    command = [sys.executable, str(Path(__file__).resolve()), "--child", "--config", str(args.config), "--repeats", str(args.repeats)]
    if args.build_domain:
        command.append("--build-domain")
    if args.output is not None:
        command.extend(["--output", str(args.output)])
    if args.json_output is not None:
        command.extend(["--json-output", str(args.json_output)])
    return command


def _run_child(args: argparse.Namespace) -> int:
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = str(args.platform)
    if args.platform == "cuda" and not args.preallocate:
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if args.platform == "cuda" and args.allocator != "default":
        if args.allocator == "platform":
            env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
        elif args.allocator == "cuda_malloc_async":
            env["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
    proc = subprocess.run(_child_command(args), env=env, check=False)
    return int(proc.returncode)


def _resolve_path(path: Path, *, base: Path) -> Path:
    if path.is_absolute():
        return path
    return base / path


def _domain_grid_from_domain(domain: Dict[str, Any]):
    from equilibria.fieldline_mapping import DomainGrid
    import numpy as np

    return DomainGrid(
        r=np.asarray(domain["r"], dtype=np.float64),
        z=np.asarray(domain["z"], dtype=np.float64),
        active_mask=np.asarray(domain["active_mask"], dtype=bool),
        ghost_mask=np.asarray(domain["ghost_mask"], dtype=bool),
        computational_mask=np.asarray(domain["computational_mask"], dtype=bool),
        metadata=dict(domain.get("metadata", {})),
    )


def _load_domain_and_field(args: argparse.Namespace):
    from equilibria.domain import build_equilibrium_domain
    from equilibria.fieldline_mapping import load_domain, load_equilibrium_field
    from vlasov.initialization.config import load_config

    config = load_config(args.config)
    timings: Dict[str, float] = {}
    source = config.equilibrium_source

    if args.build_domain or source.path is not None:
        if source.path is None:
            raise ValueError("--build-domain requires config.equilibrium_source.path")
        if source.spacing is None:
            raise ValueError("equilibrium_source.spacing is required when building the domain")
        t0 = time.perf_counter()
        domain = build_equilibrium_domain(
            source.path,
            spacing=float(source.spacing),
            ghost_layers=int(source.ghost_layers),
            require_vessel=bool(source.require_vessel),
        )
        timings["build_equilibrium_domain_seconds"] = time.perf_counter() - t0
        domain_grid = _domain_grid_from_domain(domain)
        field_path = source.path
    else:
        t0 = time.perf_counter()
        domain_grid = load_domain(config.equilibrium_domain)
        timings["load_equilibrium_domain_h5_seconds"] = time.perf_counter() - t0
        metadata = dict(domain_grid.metadata)
        source_equilibrium = metadata.get("source_equilibrium")
        if source_equilibrium is None:
            raise ValueError(
                "equilibrium_domain metadata does not contain source_equilibrium; "
                "use --build-domain with a config that has equilibrium_source.path"
            )
        field_path = Path(str(source_equilibrium))
        if not field_path.is_absolute():
            candidate = args.config.parent / field_path.name
            field_path = candidate if candidate.exists() else args.config.parent / field_path

    t0 = time.perf_counter()
    field = load_equilibrium_field(
        field_path,
        poloidal_field_factor=config.fieldline_mapping.poloidal_field_factor,
    )
    timings["load_equilibrium_field_seconds"] = time.perf_counter() - t0
    return config, domain_grid, field, timings


def _trace_summary(
    trace,
    *,
    backend: str,
    devices: List[str],
    config_path: Path,
    config,
    timings: Dict[str, float],
    repeat_seconds: List[float],
) -> Dict[str, Any]:
    import jax
    import numpy as np

    target_r, target_z, arclength = jax.device_get((trace.target_r, trace.target_z, trace.arclength))
    target_r = np.asarray(target_r, dtype=np.float64)
    target_z = np.asarray(target_z, dtype=np.float64)
    arclength = np.asarray(arclength, dtype=np.float64)

    payload = {
        "schema": "genejax.fieldline_trace_rk4_audit.v1",
        "backend": backend,
        "devices": devices,
        "config": str(config_path),
        "dphi": float(config.fieldline_mapping.dphi),
        "n_steps": int(config.fieldline_mapping.steps),
        "field_interpolation_order": int(config.fieldline_mapping.field_interpolation_order),
        "n_active": int(target_r.size),
        "timings": {
            **timings,
            "trace_repeat_count": len(repeat_seconds),
            "trace_repeat_total_seconds": float(sum(repeat_seconds)),
            "trace_repeat_mean_seconds": float(statistics.fmean(repeat_seconds)) if repeat_seconds else 0.0,
            "trace_repeat_min_seconds": float(min(repeat_seconds)) if repeat_seconds else 0.0,
            "trace_repeat_max_seconds": float(max(repeat_seconds)) if repeat_seconds else 0.0,
        },
        "output_summary": {
            "target_r_min": float(np.min(target_r)),
            "target_r_max": float(np.max(target_r)),
            "target_z_min": float(np.min(target_z)),
            "target_z_max": float(np.max(target_z)),
            "arclength_min": float(np.min(arclength)),
            "arclength_max": float(np.max(arclength)),
            "arclength_mean": float(np.mean(arclength)),
            "target_r_norm2": float(np.linalg.norm(target_r)),
            "target_z_norm2": float(np.linalg.norm(target_z)),
            "arclength_norm2": float(np.linalg.norm(arclength)),
        },
    }
    return payload


def _write_h5(path: Path, summary: Dict[str, Any], trace) -> None:
    import h5py
    import jax
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    target_r, target_z, arclength = jax.device_get((trace.target_r, trace.target_z, trace.arclength))
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = summary["schema"]
        h5.attrs["backend"] = summary["backend"]
        h5.attrs["n_active"] = summary["n_active"]
        h5.create_dataset("source_i", data=np.asarray(trace.source_i, dtype=np.int32))
        h5.create_dataset("source_j", data=np.asarray(trace.source_j, dtype=np.int32))
        h5.create_dataset("source_r", data=np.asarray(trace.source_r, dtype=np.float64))
        h5.create_dataset("source_z", data=np.asarray(trace.source_z, dtype=np.float64))
        h5.create_dataset("target_r", data=np.asarray(target_r, dtype=np.float64))
        h5.create_dataset("target_z", data=np.asarray(target_z, dtype=np.float64))
        h5.create_dataset("arclength", data=np.asarray(arclength, dtype=np.float64))
        h5.create_dataset("summary_json", data=json.dumps(summary, indent=2, sort_keys=True))


def _run_audit(args: argparse.Namespace) -> int:
    import jax

    from equilibria.fieldline_mapping import trace_rk4_device

    config, domain_grid, field, timings = _load_domain_and_field(args)
    backend = jax.default_backend()
    devices = [str(device) for device in jax.devices()]

    t0 = time.perf_counter()
    trace = trace_rk4_device(
        domain_grid,
        field,
        dphi=float(config.fieldline_mapping.dphi),
        n_steps=int(config.fieldline_mapping.steps),
        field_interpolation_order=int(config.fieldline_mapping.field_interpolation_order),
    )
    trace.target_r.block_until_ready()
    timings["trace_compile_and_first_run_seconds"] = time.perf_counter() - t0

    repeat_seconds: List[float] = []
    for _ in range(int(args.repeats)):
        t0 = time.perf_counter()
        repeat_trace = trace_rk4_device(
            domain_grid,
            field,
            dphi=float(config.fieldline_mapping.dphi),
            n_steps=int(config.fieldline_mapping.steps),
            field_interpolation_order=int(config.fieldline_mapping.field_interpolation_order),
        )
        repeat_trace.target_r.block_until_ready()
        repeat_seconds.append(time.perf_counter() - t0)
        trace = repeat_trace

    summary = _trace_summary(
        trace,
        backend=backend,
        devices=devices,
        config_path=args.config,
        config=config,
        timings=timings,
        repeat_seconds=repeat_seconds,
    )

    if args.output is not None:
        output_path = _resolve_path(args.output, base=args.config.parent)
        _write_h5(output_path, summary, trace)
        summary["output_h5"] = str(output_path)
    if args.json_output is not None:
        json_path = _resolve_path(args.json_output, base=args.config.parent)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["json_output"] = str(json_path)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main() -> int:
    args = _parse_args()
    if args.repeats < 0:
        raise ValueError("--repeats must be non-negative")
    if args.platform is not None and not args.child:
        return _run_child(args)
    return _run_audit(args)


if __name__ == "__main__":
    raise SystemExit(main())
