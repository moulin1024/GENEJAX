#!/usr/bin/env python
"""Benchmark genejax_refactor on CPU vs GPU and compare checkpoint outputs.

Performance is measured in-process using jax.block_until_ready() after a
warmup phase that triggers JIT compilation. The checkpoint comparison uses a
separate full CLI run to validate numerical agreement.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset


ROOT = Path(__file__).resolve().parents[1]
JAXCUDA_PYTHON = Path(os.environ.get("JAXCUDA_PYTHON", "/home/moulin/anaconda3/envs/jaxcuda/bin/python"))
TIMING_SCRIPT = Path(__file__).resolve().parent / "benchmark_refactor_step_timing.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=ROOT / "data" / "audit_ref" / "default",
        help="Directory with params_in.txt and TCV-X21.nc",
    )
    parser.add_argument(
        "--mesh",
        type=Path,
        default=None,
        help="Pre-existing mesh.nc to use (skips mesh generation)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "audit" / "output" / "refactor-cpu-gpu-benchmark",
    )
    parser.add_argument("--n-timesteps", type=int, default=10,
                        help="Timesteps for the checkpoint-comparison run")
    parser.add_argument("--warmup-steps", type=int, default=2,
                        help="Steps before timing starts (triggers JIT compilation)")
    parser.add_argument("--benchmark-steps", type=int, default=5,
                        help="Steps timed for per-step performance")
    parser.add_argument("--mesh-levels", type=int, default=3)
    parser.add_argument(
        "--field-solver",
        choices=("direct", "gmg"),
        default="gmg",
    )
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Only compare existing outputs in --work-dir.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Return success even when comparison fails.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reference_dir = _resolve(args.reference_dir)
    work_dir = _resolve(args.work_dir)
    cpu_dir = work_dir / "cpu"
    gpu_dir = work_dir / "gpu"
    report_path = work_dir / "benchmark.json"

    _require_files(reference_dir / "params_in.txt", reference_dir / "TCV-X21.nc")

    if work_dir.exists() and args.overwrite and not args.skip_run:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "schema": "genejax_refactor.tools.cpu_gpu_benchmark.v2",
        "reference_dir": str(reference_dir),
        "work_dir": str(work_dir),
        "n_timesteps": int(args.n_timesteps),
        "warmup_steps": int(args.warmup_steps),
        "benchmark_steps": int(args.benchmark_steps),
        "mesh_levels": int(args.mesh_levels),
        "field_solver": str(args.field_solver),
        "tolerance": {"atol": float(args.atol), "rtol": 0.0},
        "per_step_timings": {},
        "wall_timings": {},
        "commands": [],
        "comparisons": {},
    }

    if not args.skip_run:
        mesh_nc = _resolve(args.mesh) if args.mesh else None

        for case_dir in (cpu_dir, gpu_dir):
            _prepare_case(
                reference_dir,
                case_dir,
                n_timesteps=int(args.n_timesteps),
                mesh_levels=int(args.mesh_levels),
            )

        if mesh_nc is None:
            print("[mesh] generating mesh ...", flush=True)
            mesh_nc = _generate_mesh(cpu_dir, summary)
        else:
            print(f"[mesh] using pre-existing mesh: {mesh_nc}", flush=True)

        shutil.copy2(mesh_nc, gpu_dir / "mesh.nc")
        if mesh_nc != cpu_dir / "mesh.nc":
            shutil.copy2(mesh_nc, cpu_dir / "mesh.nc")

        # --- Per-step timing (warmup + benchmark, in-process) ---
        for name in ("cpu", "gpu"):
            case_dir = cpu_dir if name == "cpu" else gpu_dir
            _run_timing_lane(args, name=name, case_dir=case_dir, summary=summary)

        # --- Full CLI run for checkpoint comparison ---
        for name in ("cpu", "gpu"):
            case_dir = cpu_dir if name == "cpu" else gpu_dir
            _run_checkpoint_lane(args, name=name, case_dir=case_dir, summary=summary)

    # Locate final checkpoints and compare.
    cpu_checkpoint = _find_final_checkpoint(cpu_dir / "run")
    gpu_checkpoint = _find_final_checkpoint(gpu_dir / "run")
    _require_files(cpu_checkpoint, gpu_checkpoint)
    summary["comparisons"]["final"] = _compare_checkpoints(
        cpu_checkpoint, gpu_checkpoint, atol=float(args.atol)
    )

    # Speedup from per-step means.
    cpu_mean = summary["per_step_timings"].get("cpu", {}).get("mean_s")
    gpu_mean = summary["per_step_timings"].get("gpu", {}).get("mean_s")
    if cpu_mean and gpu_mean:
        summary["per_step_timings"]["speedup"] = round(cpu_mean / gpu_mean, 3)

    summary["passed"] = bool(summary["comparisons"]["final"]["passed"])
    report_path.write_text(
        json.dumps(_json_value(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _print_summary(summary, report_path)
    return 0 if summary["passed"] or args.keep_going else 1


# ---------------------------------------------------------------------------
# Lane runners
# ---------------------------------------------------------------------------

def _run_timing_lane(
    args: argparse.Namespace,
    *,
    name: str,
    case_dir: Path,
    summary: dict[str, Any],
) -> None:
    jax_platform = "cuda" if name == "gpu" else "cpu"
    env_updates: dict[str, str] = {"JAX_PLATFORMS": jax_platform, "JAX_ENABLE_X64": "1"}
    if name == "gpu":
        env_updates["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env_updates["XLA_PYTHON_CLIENT_MEM_FRACTION"] = os.environ.get(
            "XLA_PYTHON_CLIENT_MEM_FRACTION", ".55"
        )
    env = _subprocess_env(env_updates)
    print(
        f"[{name}] timing {args.warmup_steps} warmup + {args.benchmark_steps} benchmark steps "
        f"on {jax_platform}",
        flush=True,
    )
    record: dict[str, Any] = {
        "command": [],
        "lane": name,
        "stage": "timing",
        "env": {k: env[k] for k in sorted(env_updates)},
    }
    summary["commands"].append(record)
    t0 = time.perf_counter()
    result = subprocess.run(
        [
            str(JAXCUDA_PYTHON),
            str(TIMING_SCRIPT),
            "--params", str(case_dir / "params_in.txt"),
            "--mesh", str(case_dir / "mesh.nc"),
            "--equilibrium", str(case_dir / "TCV-X21.nc"),
            "--field-solver", str(args.field_solver),
            "--warmup-steps", str(args.warmup_steps),
            "--benchmark-steps", str(args.benchmark_steps),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    wall_s = time.perf_counter() - t0
    record["wall_s"] = round(wall_s, 3)
    record["stderr_tail"] = result.stderr[-4000:]
    record["returncode"] = int(result.returncode)
    # Print stderr (contains per-step progress lines) live-ish.
    print(result.stderr.rstrip(), flush=True)
    if result.returncode != 0:
        print(result.stdout, file=sys.stderr)
        raise RuntimeError(f"[{name}] timing script failed (exit {result.returncode})")
    # stdout is the JSON timing report.
    timing = json.loads(result.stdout.strip())
    summary["per_step_timings"][name] = timing
    print(
        f"[{name}] mean={timing['mean_s']:.4f}s  min={timing['min_s']:.4f}s  "
        f"max={timing['max_s']:.4f}s  (over {timing['benchmark_steps']} steps)",
        flush=True,
    )


def _run_checkpoint_lane(
    args: argparse.Namespace,
    *,
    name: str,
    case_dir: Path,
    summary: dict[str, Any],
) -> None:
    jax_platform = "cuda" if name == "gpu" else "cpu"
    env_updates: dict[str, str] = {"JAX_PLATFORMS": jax_platform, "JAX_ENABLE_X64": "1"}
    if name == "gpu":
        env_updates["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env_updates["XLA_PYTHON_CLIENT_MEM_FRACTION"] = os.environ.get(
            "XLA_PYTHON_CLIENT_MEM_FRACTION", ".55"
        )
    env = _subprocess_env(env_updates)
    run_dir = case_dir / "run"
    print(f"[{name}] checkpoint run ({args.n_timesteps} steps) on {jax_platform}", flush=True)
    _run(
        [
            str(JAXCUDA_PYTHON),
            "-m", "genejax_refactor.cli.run",
            str(case_dir / "params_in.txt"),
            "--mesh", str(case_dir / "mesh.nc"),
            "--equilibrium", str(case_dir / "TCV-X21.nc"),
            "--output-dir", str(run_dir),
            "--field-solver", str(args.field_solver),
        ],
        env=env,
        summary=summary,
        lane=name,
        stage="run",
    )


# ---------------------------------------------------------------------------
# Mesh generation
# ---------------------------------------------------------------------------

def _generate_mesh(case_dir: Path, summary: dict[str, Any]) -> Path:
    mesh_nc = case_dir / "mesh.nc"
    env = _subprocess_env({"JAX_PLATFORMS": "cpu", "JAX_ENABLE_X64": "1"})
    _run(
        [
            str(JAXCUDA_PYTHON),
            "-m", "genejax_refactor.cli.mesh",
            str(case_dir / "params_in.txt"),
            "--equilibrium", str(case_dir / "TCV-X21.nc"),
            "--output-mesh", str(mesh_nc),
            "--spline-backend", "parallax-numpy",
            "--rk4-substeps", "1",
        ],
        env=env,
        summary=summary,
        lane="mesh",
        stage="mesh",
    )
    return mesh_nc


# ---------------------------------------------------------------------------
# Case preparation
# ---------------------------------------------------------------------------

def _prepare_case(
    reference_dir: Path,
    case_dir: Path,
    *,
    n_timesteps: int,
    mesh_levels: int,
) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(reference_dir / "TCV-X21.nc", case_dir / "TCV-X21.nc")
    for species_params in reference_dir.glob("params_*.txt"):
        if species_params.name != "params_in.txt":
            shutil.copy2(species_params, case_dir / species_params.name)
    text = (reference_dir / "params_in.txt").read_text(encoding="utf-8")
    text = _replace_assignment(text, "n_timesteps", str(int(n_timesteps)))
    text = _replace_assignment(text, "steps_diagnostics", str(int(n_timesteps)))
    text = _replace_assignment(text, "steps_checkpoint", str(int(n_timesteps)))
    text = _replace_assignment(text, "n_levels", str(int(mesh_levels)))
    text = _replace_assignment(text, "initial_perturbation", '"deterministic_noise"')
    text = _replace_assignment(text, "path_to_netcdf", '"./"')
    (case_dir / "params_in.txt").write_text(text, encoding="utf-8")


def _replace_assignment(text: str, key: str, value: str) -> str:
    pattern = re.compile(
        rf"^(\s*{re.escape(key)}\s*=\s*)([^!\n]*?)(\s*(?:!.*)?)$",
        re.MULTILINE,
    )

    def repl(match: re.Match[str]) -> str:
        return f"{match.group(1)}{value}{match.group(3)}"

    text, count = pattern.subn(repl, text, count=1)
    if count != 1:
        raise ValueError(f"could not update {key!r} in params_in.txt")
    return text


# ---------------------------------------------------------------------------
# Checkpoint comparison
# ---------------------------------------------------------------------------

def _find_final_checkpoint(run_dir: Path) -> Path:
    parts = sorted(
        run_dir.glob("part_*/checkpoint_1.nc"),
        key=lambda p: int(p.parent.name.split("_")[1]),
    )
    if not parts:
        raise FileNotFoundError(f"no checkpoint found under {run_dir}")
    return parts[-1]


def _compare_checkpoints(cpu_path: Path, gpu_path: Path, *, atol: float) -> dict[str, Any]:
    cpu = _load_checkpoint(cpu_path)
    gpu = _load_checkpoint(gpu_path)
    time_abs = abs(float(cpu["time"]) - float(gpu["time"]))
    dist = _compare_array(cpu["distribution"], gpu["distribution"], atol=atol, rtol=0.0)
    return {
        "passed": bool(time_abs <= 1.0e-12 and dist["allclose"]),
        "cpu_checkpoint": str(cpu_path),
        "gpu_checkpoint": str(gpu_path),
        "cpu_time": float(cpu["time"]),
        "gpu_time": float(gpu["time"]),
        "time_abs_diff": float(time_abs),
        "distribution": dist,
    }


def _load_checkpoint(path: Path) -> dict[str, Any]:
    with Dataset(path) as ds:
        keys = set(ds.variables.keys())
        dist_key = "distribution" if "distribution" in keys else "dist_func"
        distribution = np.asarray(ds[dist_key][:], dtype=np.float64)
        time_val = float(np.asarray(ds["time"][:], dtype=np.float64).reshape(-1)[-1])
    return {"distribution": distribution, "time": time_val}


def _compare_array(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    ref = np.asarray(reference)
    cand = np.asarray(candidate)
    if ref.shape != cand.shape:
        return {
            "allclose": False,
            "shape_cpu": list(ref.shape),
            "shape_gpu": list(cand.shape),
            "max_abs": None,
            "max_rel": None,
            "mismatch_count": None,
            "atol": float(atol),
            "rtol": float(rtol),
        }
    diff = np.asarray(cand - ref, dtype=np.float64)
    abs_diff = np.abs(diff)
    scale = np.maximum(np.abs(np.asarray(ref, dtype=np.float64)), 1.0e-300)
    rel_diff = abs_diff / scale
    close = np.isclose(ref, cand, atol=atol, rtol=rtol)
    return {
        "allclose": bool(np.all(close)),
        "shape": list(ref.shape),
        "max_abs": float(np.max(abs_diff)) if abs_diff.size else 0.0,
        "max_rel": float(np.max(rel_diff)) if rel_diff.size else 0.0,
        "mismatch_count": int(np.size(close) - int(np.count_nonzero(close))),
        "atol": float(atol),
        "rtol": float(rtol),
    }


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------

def _run(
    command: list[str],
    *,
    env: dict[str, str],
    summary: dict[str, Any],
    lane: str,
    stage: str,
) -> None:
    record: dict[str, Any] = {
        "command": command,
        "lane": lane,
        "stage": stage,
        "env": {
            key: env[key]
            for key in sorted(env)
            if key in {"JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_PYTHON_CLIENT_PREALLOCATE",
                       "XLA_PYTHON_CLIENT_MEM_FRACTION"}
        },
    }
    summary["commands"].append(record)
    t0 = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    wall_s = time.perf_counter() - t0
    record["returncode"] = int(result.returncode)
    record["wall_s"] = round(wall_s, 3)
    record["stdout_tail"] = result.stdout[-8000:]
    if result.returncode != 0:
        print(result.stdout[-4000:], file=sys.stderr)
        raise RuntimeError(
            f"command failed (exit {result.returncode}): {' '.join(command)}"
        )


def _subprocess_env(updates: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    refactor_src = str(ROOT / "refactor" / "src")
    pythonpath = [refactor_src]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env.update(updates)
    return env


def _require_files(*paths: Path) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("missing required file(s): " + ", ".join(missing))


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _print_summary(summary: dict[str, Any], report_path: Path) -> None:
    print(f"\n[summary] report: {report_path}", flush=True)
    pt = summary.get("per_step_timings", {})
    cpu_mean = pt.get("cpu", {}).get("mean_s")
    gpu_mean = pt.get("gpu", {}).get("mean_s")
    speedup = pt.get("speedup")
    if cpu_mean is not None:
        cpu_steps = pt.get("cpu", {}).get("benchmark_steps", "?")
        print(f"[summary] cpu mean step : {cpu_mean:.4f}s  (over {cpu_steps} steps)", flush=True)
    if gpu_mean is not None:
        gpu_steps = pt.get("gpu", {}).get("benchmark_steps", "?")
        print(f"[summary] gpu mean step : {gpu_mean:.4f}s  (over {gpu_steps} steps)", flush=True)
    if speedup is not None:
        print(f"[summary] speedup (cpu/gpu) : {speedup:.2f}x", flush=True)
    comp = summary.get("comparisons", {}).get("final", {})
    dist = comp.get("distribution", {})
    print(
        f"[summary] passed={summary['passed']}  "
        f"dist_allclose={dist.get('allclose')}  "
        f"dist_max_abs={dist.get('max_abs', 'n/a'):.3e}",
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
