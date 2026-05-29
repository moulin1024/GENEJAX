#!/usr/bin/env python
"""Compare final GENEX and GeneJAX checkpoints without per-step diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--genex-run-dir",
        type=Path,
        default=Path("case/genex_tcv_direct_1level"),
        help="GENEX run directory containing part_<part>/checkpoint_1.nc.",
    )
    parser.add_argument(
        "--genejax-run-dir",
        type=Path,
        default=Path("case/genejax_tcv_direct_1level/genejax_run_direct_10step"),
        help="GeneJAX run directory containing part_<part>/checkpoint_1.nc.",
    )
    parser.add_argument("--genex-checkpoint", type=Path, default=None)
    parser.add_argument("--genejax-checkpoint", type=Path, default=None)
    parser.add_argument("--part", type=int, default=2, help="Checkpoint part number to compare.")
    parser.add_argument("--species", nargs="+", default=("ions", "electrons"))
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    genex_checkpoint = args.genex_checkpoint or _checkpoint_path(args.genex_run_dir, int(args.part))
    genejax_checkpoint = args.genejax_checkpoint or _checkpoint_path(args.genejax_run_dir, int(args.part))
    _require_files(genex_checkpoint, genejax_checkpoint)

    genex = _load_checkpoint(genex_checkpoint)
    genejax = _load_checkpoint(genejax_checkpoint)
    comparisons = _compare_distributions(
        genejax["dist_func"],
        genex["dist_func"],
        species_names=tuple(str(item) for item in args.species),
        atol=float(args.atol),
        rtol=float(args.rtol),
    )
    time_difference = abs(float(genejax["time"]) - float(genex["time"]))
    report = {
        "schema": "genejax.tools.compare_genex_genejax_checkpoints.v1",
        "passed": bool(time_difference <= 1.0e-12 and all(item["allclose"] for item in comparisons.values())),
        "genex_checkpoint": str(genex_checkpoint),
        "genejax_checkpoint": str(genejax_checkpoint),
        "genex_time": float(genex["time"]),
        "genejax_time": float(genejax["time"]),
        "time_abs_diff": float(time_difference),
        "tolerance": {"atol": float(args.atol), "rtol": float(args.rtol)},
        "comparisons": comparisons,
    }

    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.output}", flush=True)
    return 0 if report["passed"] else 1


def _checkpoint_path(run_dir: Path, part: int) -> Path:
    return Path(run_dir) / f"part_{part}" / "checkpoint_1.nc"


def _require_files(*paths: Path) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing checkpoint file(s): " + ", ".join(str(path) for path in missing))


def _load_checkpoint(path: Path) -> dict[str, Any]:
    with Dataset(path) as ds:
        if "dist_func" not in ds.variables:
            raise KeyError(f"dist_func is not present in {path}")
        time = float(np.asarray(ds["time"][:], dtype=np.float64).reshape(-1)[-1]) if "time" in ds.variables else float("nan")
        return {
            "time": time,
            "dist_func": np.asarray(ds["dist_func"][-1], dtype=np.float64),
        }


def _compare_distributions(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    species_names: tuple[str, ...],
    atol: float,
    rtol: float,
) -> dict[str, dict[str, Any]]:
    if actual.shape != expected.shape:
        return {
            "dist_func": {
                "shape_match": False,
                "actual_shape": list(actual.shape),
                "expected_shape": list(expected.shape),
                "allclose": False,
                "atol": float(atol),
                "rtol": float(rtol),
            }
        }
    n_species = int(actual.shape[0])
    names = tuple(species_names[index] if index < len(species_names) else f"species_{index}" for index in range(n_species))
    return {
        f"distribution/{name}": _array_comparison(actual[index], expected[index], atol=atol, rtol=rtol)
        for index, name in enumerate(names)
    }


def _array_comparison(actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> dict[str, Any]:
    diff = np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64)
    abs_diff = np.abs(diff)
    return {
        "shape_match": True,
        "shape": list(actual.shape),
        "allclose": bool(np.allclose(actual, expected, atol=atol, rtol=rtol)),
        "atol": float(atol),
        "rtol": float(rtol),
        "max_abs": float(np.max(abs_diff)) if abs_diff.size else 0.0,
        "rms": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "l2_abs": float(np.linalg.norm(diff.ravel())) if diff.size else 0.0,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("[checkpoint audit]")
    print(f"passed={report['passed']}")
    print(f"genex_checkpoint={report['genex_checkpoint']}")
    print(f"genejax_checkpoint={report['genejax_checkpoint']}")
    print(
        f"time genex={report['genex_time']:.12g} "
        f"genejax={report['genejax_time']:.12g} "
        f"abs_diff={report['time_abs_diff']:.3e}"
    )
    tolerance = report["tolerance"]
    print(f"tol atol={tolerance['atol']:.3e} rtol={tolerance['rtol']:.3e}")
    for name, stats in report["comparisons"].items():
        if not stats.get("shape_match", False):
            print(
                f"{name}: shape_match=False actual_shape={stats.get('actual_shape')} "
                f"expected_shape={stats.get('expected_shape')}"
            )
            continue
        print(
            f"{name}: shape={tuple(stats['shape'])} allclose={stats['allclose']} "
            f"max_abs={stats['max_abs']:.3e} rms={stats['rms']:.3e} "
            f"l2_abs={stats['l2_abs']:.3e}"
        )


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())

