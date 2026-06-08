#!/usr/bin/env python
"""Run GeneJAX CPU and GPU direct workflows and compare their checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=Path("audit/output/genex-public-audit-config"))
    parser.add_argument("--work-dir", type=Path, default=Path("audit/output/genejax-cpu-gpu-audit"))
    parser.add_argument("--n-timesteps", type=int, default=10)
    parser.add_argument("--mesh-levels", type=int, default=3)
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--cpu-restart-implementation", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--gpu-restart-implementation", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--initial-field-solver", choices=("jax_direct", "jax_gmg"), default="jax_gmg")
    parser.add_argument("--field-solver", choices=("jax_direct", "jax_gmg"), default="jax_gmg")
    parser.add_argument("--ohms-law-backend", choices=("jax_direct", "jax_gmg"), default="jax_gmg")
    parser.add_argument("--jit-mode", choices=("fused", "stage-fused", "stage-fused-lowmem", "sectioned"), default="stage-fused-lowmem")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-run", action="store_true", help="Only compare existing outputs in --work-dir.")
    parser.add_argument("--keep-going", action="store_true", help="Return success even when comparisons fail.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reference_dir = _resolve(args.reference_dir)
    work_dir = _resolve(args.work_dir)
    cpu_dir = work_dir / "cpu"
    gpu_dir = work_dir / "gpu"
    report_path = work_dir / "cpu_gpu_audit.json"

    _require_files(
        reference_dir / "params_in.txt",
        reference_dir / "mesh.nc",
        reference_dir / "TCV-X21.nc",
    )
    if work_dir.exists() and args.overwrite and not args.skip_run:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "schema": "genejax.tools.cpu_gpu_audit.v1",
        "reference_dir": str(reference_dir),
        "work_dir": str(work_dir),
        "n_timesteps": int(args.n_timesteps),
        "mesh_levels": int(args.mesh_levels),
        "tolerance": {"atol": float(args.atol), "rtol": float(args.rtol)},
        "commands": [],
        "comparisons": {},
    }

    if not args.skip_run:
        _prepare_case(
            reference_dir,
            cpu_dir,
            use_gpu_offload=False,
            n_timesteps=int(args.n_timesteps),
            mesh_levels=int(args.mesh_levels),
        )
        _prepare_case(
            reference_dir,
            gpu_dir,
            use_gpu_offload=True,
            n_timesteps=int(args.n_timesteps),
            mesh_levels=int(args.mesh_levels),
        )
        _run_lane(
            args,
            name="cpu",
            case_dir=cpu_dir,
            implementation=str(args.cpu_restart_implementation),
            env_updates={
                "JAX_PLATFORMS": "cpu",
                "JAX_ENABLE_X64": "1",
            },
            summary=summary,
        )
        _run_lane(
            args,
            name="gpu",
            case_dir=gpu_dir,
            implementation=str(args.gpu_restart_implementation),
            env_updates={
                "JAX_PLATFORMS": "cuda",
                "JAX_ENABLE_X64": "1",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                "XLA_PYTHON_CLIENT_MEM_FRACTION": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", ".55"),
            },
            summary=summary,
        )

    for part, label in ((1, "initial"), (2, "final")):
        cpu_checkpoint = _checkpoint(cpu_dir / "run", part)
        gpu_checkpoint = _checkpoint(gpu_dir / "run", part)
        _require_files(cpu_checkpoint, gpu_checkpoint)
        summary["comparisons"][label] = _compare_checkpoints(
            cpu_checkpoint,
            gpu_checkpoint,
            atol=float(args.atol),
            rtol=float(args.rtol),
        )

    summary["passed"] = all(
        bool(comparison["passed"])
        for comparison in summary["comparisons"].values()
    )
    report_path.write_text(json.dumps(_json_value(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_summary(summary, report_path)
    return 0 if summary["passed"] or args.keep_going else 1


def _run_lane(
    args: argparse.Namespace,
    *,
    name: str,
    case_dir: Path,
    implementation: str,
    env_updates: dict[str, str],
    summary: dict[str, Any],
) -> None:
    params = case_dir / "params_in.txt"
    mesh = case_dir / "mesh.nc"
    equilibrium = case_dir / "TCV-X21.nc"
    restart = case_dir / "restart_initial.h5"
    run_dir = case_dir / "run"
    env = _subprocess_env(env_updates)
    print(f"[{name}] generating mesh", flush=True)
    _run(
        [
            sys.executable,
            "-m",
            "genejax.mesh",
            str(params),
            "--output-mesh",
            str(mesh),
            "--equilibrium",
            str(equilibrium),
            "--spline-backend",
            "parallax-numpy",
            "--rk4-substeps",
            "1",
        ],
        env=env,
        summary=summary,
        lane=name,
        stage="mesh",
    )
    print(f"[{name}] building initial restart", flush=True)
    _run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from time import perf_counter; "
                "from genejax.workflows.context import build_static_context_from_ref; "
                "from genejax.workflows.build_restart.initial_state import generate_initial_restart; "
                "t0=perf_counter(); "
                "ctx=build_static_context_from_ref(params_path=Path(sys.argv[1]), mesh_path=Path(sys.argv[2]), "
                "equilibrium_path=Path(sys.argv[3]), spline_backend='parallax-numpy'); "
                "generate_initial_restart(ctx, Path(sys.argv[4]), genex_output_dir=Path(sys.argv[5]), "
                "solve_initial_fields=True, distribution_backend=sys.argv[6], initial_field_solver=sys.argv[7]); "
                "print(f'initial restart generation done in {perf_counter() - t0:.3f}s', flush=True)"
            ),
            str(params),
            str(mesh),
            str(equilibrium),
            str(restart),
            str(run_dir),
            implementation,
            str(args.initial_field_solver),
        ],
        env=env,
        summary=summary,
        lane=name,
        stage="restart",
    )
    print(f"[{name}] running {args.n_timesteps} direct timestep(s)", flush=True)
    _run(
        [
            sys.executable,
            "-c",
            "from genejax.workflows.run_cli import main; raise SystemExit(main())",
            str(params),
            "--mesh",
            str(mesh),
            "--equilibrium",
            str(equilibrium),
            "--input-restart",
            str(restart),
            "--output-dir",
            str(run_dir),
            "--n-timesteps",
            str(args.n_timesteps),
            "--field-solver",
            str(args.field_solver),
            "--ohms-law-backend",
            str(args.ohms_law_backend),
            "--jit-mode",
            str(args.jit_mode),
            "--overwrite",
        ],
        env=env,
        summary=summary,
        lane=name,
        stage="run",
    )


def _prepare_case(
    reference_dir: Path,
    case_dir: Path,
    *,
    use_gpu_offload: bool,
    n_timesteps: int,
    mesh_levels: int,
) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(reference_dir / "TCV-X21.nc", case_dir / "TCV-X21.nc")
    for species_params in reference_dir.glob("params_*.txt"):
        if species_params.name != "params_in.txt":
            shutil.copy2(species_params, case_dir / species_params.name)
    text = (reference_dir / "params_in.txt").read_text(encoding="utf-8")
    text = _replace_assignment(text, "use_gpu_offload", ".true." if use_gpu_offload else ".false.")
    text = _replace_assignment(text, "n_timesteps", str(int(n_timesteps)))
    text = _replace_assignment(text, "steps_diagnostics", str(int(n_timesteps)))
    text = _replace_assignment(text, "steps_checkpoint", str(int(n_timesteps)))
    text = _replace_assignment(text, "n_levels", str(int(mesh_levels)))
    text = _replace_assignment(text, "initial_perturbation", '"deterministic_noise"')
    text = _replace_assignment(text, "path_to_netcdf", '"./"')
    (case_dir / "params_in.txt").write_text(text, encoding="utf-8")


def _replace_assignment(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)([^!\n]*?)(\s*(?:!.*)?)$", re.MULTILINE)

    def repl(match: re.Match[str]) -> str:
        return f"{match.group(1)}{value}{match.group(3)}"

    text, count = pattern.subn(repl, text, count=1)
    if count != 1:
        raise ValueError(f"could not update {key!r} in params_in.txt")
    return text


def _compare_checkpoints(cpu_path: Path, gpu_path: Path, *, atol: float, rtol: float) -> dict[str, Any]:
    cpu = _load_checkpoint(cpu_path)
    gpu = _load_checkpoint(gpu_path)
    time_abs = abs(float(cpu["time"]) - float(gpu["time"]))
    dist = _compare_array(cpu["dist_func"], gpu["dist_func"], atol=atol, rtol=rtol)
    bounds = {
        name: _compare_array(cpu[name], gpu[name], atol=0.0, rtol=0.0)
        for name in ("lb_stripped", "ub_stripped")
    }
    return {
        "passed": bool(time_abs <= 1.0e-12 and dist["allclose"] and all(item["allclose"] for item in bounds.values())),
        "cpu_checkpoint": str(cpu_path),
        "gpu_checkpoint": str(gpu_path),
        "cpu_time": float(cpu["time"]),
        "gpu_time": float(gpu["time"]),
        "time_abs_diff": float(time_abs),
        "dist_func": dist,
        "bounds": bounds,
    }


def _load_checkpoint(path: Path) -> dict[str, np.ndarray | float]:
    with Dataset(path) as dataset:
        return {
            "time": float(np.asarray(dataset["time"][:], dtype=np.float64).reshape(-1)[-1]),
            "dist_func": np.asarray(dataset["dist_func"][-1], dtype=np.float64),
            "lb_stripped": np.asarray(dataset["lb_stripped"][:]),
            "ub_stripped": np.asarray(dataset["ub_stripped"][:]),
        }


def _compare_array(reference: np.ndarray, candidate: np.ndarray, *, atol: float, rtol: float) -> dict[str, Any]:
    ref = np.asarray(reference)
    cand = np.asarray(candidate)
    if ref.shape != cand.shape:
        return {
            "allclose": False,
            "shape": [list(ref.shape), list(cand.shape)],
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


def _checkpoint(run_dir: Path, part: int) -> Path:
    return run_dir / f"part_{part}" / "checkpoint_1.nc"


def _run(
    command: list[str],
    *,
    env: dict[str, str],
    summary: dict[str, Any],
    lane: str,
    stage: str,
) -> None:
    record = {
        "command": command,
        "lane": lane,
        "stage": stage,
        "env": {key: env[key] for key in sorted(("JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION")) if key in env},
    }
    summary["commands"].append(record)
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    record["returncode"] = int(result.returncode)
    record["stdout_tail"] = result.stdout[-8000:]
    record["timings"] = _parse_genejax_timings(result.stdout)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {result.returncode}: {' '.join(command)}\n"
            f"{result.stdout[-8000:]}"
        )


def _parse_genejax_timings(output: str) -> dict[str, float | str]:
    timings: dict[str, float | str] = {}
    patterns = {
        "context_load_s": r"loaded runtime context in ([0-9.eE+-]+)s",
        "initial_generation_s": r"initial restart generation done in ([0-9.eE+-]+)s",
        "compile_s": r"compiled kernels in ([0-9.eE+-]+)s",
        "avg_step_s": r"avg_step=([0-9.eE+-]+)s",
        "avg_advance_s": r"avg_advance=([0-9.eE+-]+)s",
        "advance_total_s": r"advance_total=([0-9.eE+-]+)s",
        "compile_total_s": r"compile_total=([0-9.eE+-]+)s",
        "io_total_s": r"io_total=([0-9.eE+-]+)s",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if match:
            timings[key] = float(match.group(1))
    backend = re.search(r"device backend: ([^\n]+)", output)
    if backend:
        timings["device_backend"] = backend.group(1).strip()
    return timings


def _subprocess_env(updates: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = [str(ROOT / "src"), str(ROOT / "legacy")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env.update(updates)
    return env


def _require_files(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.exists()]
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
    print(f"[summary] wrote {report_path}", flush=True)
    print(f"[summary] passed={summary['passed']}", flush=True)
    for label, comparison in summary["comparisons"].items():
        dist = comparison["dist_func"]
        print(
            f"[{label}] time_abs={comparison['time_abs_diff']:.3e} "
            f"dist_allclose={dist['allclose']} "
            f"dist_max_abs={dist['max_abs']:.3e} "
            f"dist_max_rel={dist['max_rel']:.3e} "
            f"mismatch_count={dist['mismatch_count']}",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
