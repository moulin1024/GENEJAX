"""Run the standalone GMG field-solver MMS audit."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from genejax_refactor.field_solver.validation.annulus_mms import AnnulusMMSConfig, run_annulus_mms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--inner-radius", type=float, default=0.22)
    parser.add_argument("--outer-radius", type=float, default=0.45)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--weight-amplitude", type=float, default=0.5)
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--atol", type=float, default=1.0e-12)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--presweeps", type=int, default=4)
    parser.add_argument("--postsweeps", type=int, default=4)
    parser.add_argument("--coarse-sweeps", type=int, default=20)
    parser.add_argument("--legacy-oracle", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = AnnulusMMSConfig(
        n=args.n,
        levels=args.levels,
        batch_size=args.batch_size,
        inner_radius=args.inner_radius,
        outer_radius=args.outer_radius,
        alpha=args.alpha,
        weight_amplitude=args.weight_amplitude,
        rtol=args.rtol,
        atol=args.atol,
        maxiter=args.maxiter,
        presweeps=args.presweeps,
        postsweeps=args.postsweeps,
        coarse_sweeps=args.coarse_sweeps,
    )
    refactor = run_annulus_mms(config)
    report: dict[str, Any] = {
        "schema": "genejax_refactor.field_solver.gmg_audit.v1",
        "ok": bool(refactor["ok"]),
        "refactor": refactor,
    }
    if args.legacy_oracle:
        legacy = run_legacy_oracle(config)
        report["legacy"] = legacy
        report["comparison"] = compare_legacy_summary(refactor, legacy)
        report["ok"] = bool(report["ok"] and report["comparison"]["ok"])

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if report["ok"] else 1


def run_legacy_oracle(config: AnnulusMMSConfig) -> dict[str, Any]:
    """Run the legacy prototype in a subprocess as an optional oracle."""

    root = Path(__file__).resolve().parents[4]
    command = [
        sys.executable,
        str(root / "tools" / "annulus_weighted_poisson_compare.py"),
        "--n",
        str(config.n),
        "--levels",
        str(config.levels),
        "--inner-radius",
        str(config.inner_radius),
        "--outer-radius",
        str(config.outer_radius),
        "--alpha",
        str(config.alpha),
        "--weight-amplitude",
        str(config.weight_amplitude),
        "--rtol",
        str(config.rtol),
        "--atol",
        str(config.atol),
        "--maxiter",
        str(config.maxiter),
        "--presweeps",
        str(config.presweeps),
        "--postsweeps",
        str(config.postsweeps),
        "--coarse-sweeps",
        str(config.coarse_sweeps),
        "--warmup",
        "0",
        "--repeats",
        "1",
        "--skip-pyamg",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(command, cwd=root, env=env, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"legacy GMG oracle failed with exit code {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    start = result.stdout.find("{")
    end = result.stdout.rfind("}")
    if start < 0 or end < start:
        raise RuntimeError(f"legacy GMG oracle did not emit JSON\n{result.stdout}")
    return json.loads(result.stdout[start : end + 1])


def compare_legacy_summary(refactor: dict[str, Any], legacy: dict[str, Any]) -> dict[str, Any]:
    """Compare stable summary fields between refactor and legacy audit outputs."""

    legacy_repeat = legacy["results"]["jax_compressed"]["repeats"][0]
    differences = []
    if refactor["level_active_points"] != legacy["level_active_points"]:
        differences.append(
            {
                "field": "level_active_points",
                "refactor": refactor["level_active_points"],
                "legacy": legacy["level_active_points"],
            }
        )
    if refactor["level_inner_points"] != legacy["level_inner_points"]:
        differences.append(
            {
                "field": "level_inner_points",
                "refactor": refactor["level_inner_points"],
                "legacy": legacy["level_inner_points"],
            }
        )
    if abs(float(refactor["solution_relative_error"]) - float(legacy_repeat["relative_l2_error"])) > 1.0e-8:
        differences.append(
            {
                "field": "solution_relative_error",
                "refactor": refactor["solution_relative_error"],
                "legacy": legacy_repeat["relative_l2_error"],
            }
        )
    return {
        "ok": not differences,
        "difference_count": len(differences),
        "differences": differences,
    }


if __name__ == "__main__":
    raise SystemExit(main())
