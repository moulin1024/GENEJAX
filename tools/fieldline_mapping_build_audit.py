#!/usr/bin/env python3
"""Standalone audit for the field-line mapping build stage."""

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
    parser.add_argument("--platform", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--repeats", type=int, default=5, help="Number of timed mapping builds after warmup.")
    parser.add_argument("--build-domain", action="store_true")
    parser.add_argument(
        "--matrix-build",
        choices=("jax", "cpu", "jax-bcoo"),
        default=None,
        help="Override the mapping build backend. Defaults to config.fieldline_mapping.matrix_build_backend.",
    )
    parser.add_argument(
        "--interpolation-order",
        type=int,
        default=None,
        help="Override the interpolation order. Defaults to the config-derived order.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional HDF5 output path for the final mapping.")
    parser.add_argument("--json-output", type=Path, default=None, help="Optional JSON file for the summary payload.")
    parser.add_argument("--preallocate", action="store_true")
    parser.add_argument(
        "--allocator",
        choices=("default", "platform", "cuda_malloc_async"),
        default="default",
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def _child_command(args: argparse.Namespace) -> List[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--config",
        str(args.config),
        "--repeats",
        str(args.repeats),
    ]
    if args.build_domain:
        command.append("--build-domain")
    if args.matrix_build is not None:
        command.extend(["--matrix-build", str(args.matrix_build)])
    if args.interpolation_order is not None:
        command.extend(["--interpolation-order", str(args.interpolation_order)])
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
    timings = {}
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


def _build_trace(domain_grid, field, config, timings):
    from equilibria.fieldline_mapping import trace_rk4_device

    t0 = time.perf_counter()
    trace = trace_rk4_device(
        domain_grid,
        field,
        dphi=float(config.fieldline_mapping.dphi),
        n_steps=int(config.fieldline_mapping.steps),
        field_interpolation_order=int(config.fieldline_mapping.field_interpolation_order),
    )
    trace.target_r.block_until_ready()
    timings["trace_prep_compile_and_first_run_seconds"] = time.perf_counter() - t0
    return trace


def _mapping_backend(config, args):
    backend = args.matrix_build
    if backend is not None:
        return str(backend)
    raw = str(config.fieldline_mapping.matrix_build_backend)
    return raw if raw in ("jax", "cpu", "jax-bcoo") else "jax"


def _interpolation_order(config, args):
    from equilibria.fieldline_mapping import interpolation_order_from_mapping_order

    if args.interpolation_order is not None:
        return int(args.interpolation_order)
    raw = getattr(config.fieldline_mapping, "interpolation_order", None)
    if raw is not None:
        return int(raw)
    return int(interpolation_order_from_mapping_order(int(config.fieldline_mapping.mapping_order)))


def _build_mapping_once(domain_grid, trace, *, backend, interpolation_order):
    from equilibria.fieldline_mapping import build_lagrange_mapping, build_lagrange_mapping_bcoo_jax

    if backend == "jax-bcoo":
        mapping = build_lagrange_mapping_bcoo_jax(
            domain_grid,
            trace,
            interpolation_order=int(interpolation_order),
        )
        mapping.data.block_until_ready()
        return mapping
    mapping = build_lagrange_mapping(
        domain_grid,
        trace,
        interpolation_order=int(interpolation_order),
        matrix_build_backend=str(backend),
    )
    _ = mapping.nnz
    return mapping


def _mapping_to_csr(mapping):
    from equilibria.fieldline_mapping import bcoo_mapping_to_csr

    if hasattr(mapping, "nse"):
        return bcoo_mapping_to_csr(mapping)
    return mapping


def _mapping_summary(
    mapping,
    *,
    backend,
    runtime_backend,
    devices,
    config_path,
    config,
    interpolation_order,
    timings,
    repeat_seconds
):
    import numpy as np

    csr = _mapping_to_csr(mapping)
    row_sums = np.asarray(csr.sum(axis=1)).ravel()
    row_nnz = np.diff(csr.indptr)
    payload = {
        "schema": "genejax.fieldline_mapping_build_audit.v1",
        "backend": backend,
        "devices": devices,
        "config": str(config_path),
        "matrix_build_backend": runtime_backend,
        "field_interpolation_order": int(config.fieldline_mapping.field_interpolation_order),
        "interpolation_order": int(interpolation_order),
        "mapping_order": int(config.fieldline_mapping.mapping_order),
        "dphi": float(config.fieldline_mapping.dphi),
        "n_steps": int(config.fieldline_mapping.steps),
        "nrow": int(csr.shape[0]),
        "ncol": int(csr.shape[1]),
        "nnz": int(csr.nnz),
        "stored_entries": int(mapping.nse) if hasattr(mapping, "nse") else int(csr.nnz),
        "empty_rows": int(np.count_nonzero(row_nnz == 0)),
        "row_sum_min": float(np.min(row_sums)) if row_sums.size else 0.0,
        "row_sum_max": float(np.max(row_sums)) if row_sums.size else 0.0,
        "timings": {
            **timings,
            "mapping_repeat_count": len(repeat_seconds),
            "mapping_repeat_total_seconds": float(sum(repeat_seconds)),
            "mapping_repeat_mean_seconds": float(statistics.fmean(repeat_seconds)) if repeat_seconds else 0.0,
            "mapping_repeat_min_seconds": float(min(repeat_seconds)) if repeat_seconds else 0.0,
            "mapping_repeat_max_seconds": float(max(repeat_seconds)) if repeat_seconds else 0.0,
        },
    }
    if hasattr(mapping, "data"):
        payload["mapping_runtime"] = "jax-bcoo"
    else:
        payload["mapping_runtime"] = "scipy-csr"
    return payload


def _write_h5(path, summary, mapping):
    import h5py
    import numpy as np

    csr = _mapping_to_csr(mapping)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = summary["schema"]
        h5.attrs["backend"] = summary["backend"]
        h5.attrs["matrix_build_backend"] = summary["matrix_build_backend"]
        h5.create_dataset("csr_indptr", data=np.asarray(csr.indptr, dtype=np.int64))
        h5.create_dataset("csr_indices", data=np.asarray(csr.indices, dtype=np.int64))
        h5.create_dataset("csr_data", data=np.asarray(csr.data, dtype=np.float64))
        h5.create_dataset("summary_json", data=json.dumps(summary, indent=2, sort_keys=True))
        if hasattr(mapping, "data") and hasattr(mapping, "indices"):
            h5.create_dataset("bcoo_data", data=np.asarray(mapping.data))
            h5.create_dataset("bcoo_indices", data=np.asarray(mapping.indices))


def _run_audit(args):
    import jax

    config, domain_grid, field, timings = _load_domain_and_field(args)
    backend = jax.default_backend()
    devices = [str(device) for device in jax.devices()]
    runtime_backend = _mapping_backend(config, args)
    interpolation_order = _interpolation_order(config, args)

    trace = _build_trace(domain_grid, field, config, timings)

    t0 = time.perf_counter()
    mapping = _build_mapping_once(
        domain_grid,
        trace,
        backend=runtime_backend,
        interpolation_order=interpolation_order,
    )
    timings["mapping_compile_and_first_run_seconds"] = time.perf_counter() - t0

    repeat_seconds = []
    for _ in range(int(args.repeats)):
        t0 = time.perf_counter()
        mapping = _build_mapping_once(
            domain_grid,
            trace,
            backend=runtime_backend,
            interpolation_order=interpolation_order,
        )
        repeat_seconds.append(time.perf_counter() - t0)

    summary = _mapping_summary(
        mapping,
        backend=backend,
        runtime_backend=runtime_backend,
        devices=devices,
        config_path=args.config,
        config=config,
        interpolation_order=interpolation_order,
        timings=timings,
        repeat_seconds=repeat_seconds,
    )

    if args.output is not None:
        output_path = _resolve_path(args.output, base=args.config.parent)
        _write_h5(output_path, summary, mapping)
        summary["output_h5"] = str(output_path)
    if args.json_output is not None:
        json_path = _resolve_path(args.json_output, base=args.config.parent)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["json_output"] = str(json_path)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main():
    args = _parse_args()
    if args.repeats < 0:
        raise ValueError("--repeats must be non-negative")
    if args.platform is not None and not args.child:
        return _run_child(args)
    return _run_audit(args)


if __name__ == "__main__":
    raise SystemExit(main())
