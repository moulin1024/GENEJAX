#!/usr/bin/env python
"""Run a GENEX GPU-offload case and write a performance report."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("audit/config"))
    parser.add_argument("--work-dir", type=Path, default=Path("audit/output/genex-gpu-performance"))
    parser.add_argument("--genex-bin", type=Path, default=Path("audit/install/genex-gpu/bin/genex"))
    parser.add_argument("--mpiexec", default=os.environ.get("MPIEXEC", "mpiexec"))
    parser.add_argument("--mpi-ranks", type=int, default=1)
    parser.add_argument("--omp-threads", type=int, default=1)
    parser.add_argument("--n-timesteps", type=int, default=10)
    parser.add_argument("--mesh-levels", type=int, default=3)
    parser.add_argument("--gpu-offload-backend", type=int, default=2, help="GENEX GPU backend: 2 is OpenMP offload.")
    parser.add_argument("--parallax-gpu-backend", type=int, default=1, help="PARALLAX backend: 1 is CUDA GPU.")
    parser.add_argument("--no-parallax-explicit-data", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_dir = _resolve(args.config_dir)
    work_dir = _resolve(args.work_dir)
    genex_bin = _resolve(args.genex_bin)
    _require_files(
        config_dir / "params_in.txt",
        config_dir / "params_ions.txt",
        config_dir / "params_electrons.txt",
        config_dir / "TCV-X21.nc",
        genex_bin,
    )

    if work_dir.exists() and args.overwrite:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    _prepare_case(config_dir, work_dir, args)

    command = [
        str(args.mpiexec),
        "-n",
        str(args.mpi_ranks),
        str(genex_bin),
        "-o",
        "./",
        "params_in.txt",
    ]
    env = _run_env(args)
    result = subprocess.run(
        command,
        cwd=work_dir,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_path = work_dir / "genex_gpu_stdout.log"
    log_path.write_text(result.stdout, encoding="utf-8")
    report = {
        "schema": "genejax.tools.genex_gpu_performance.v1",
        "passed": result.returncode == 0,
        "config_dir": str(config_dir),
        "work_dir": str(work_dir),
        "genex_bin": str(genex_bin),
        "command": command,
        "returncode": int(result.returncode),
        "log_path": str(log_path),
        "n_timesteps": int(args.n_timesteps),
        "mesh_levels": int(args.mesh_levels),
        "gpu_offload_backend": int(args.gpu_offload_backend),
        "parallax_gpu_backend": int(args.parallax_gpu_backend),
        "use_parallax_gpu_data_explicit": not bool(args.no_parallax_explicit_data),
        "timings": _parse_genex_timings(result.stdout),
    }
    report_path = work_dir / "genex_gpu_performance.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_summary(report_path, report)
    if result.returncode != 0:
        print(result.stdout[-8000:], flush=True)
    return int(result.returncode)


def _prepare_case(config_dir: Path, work_dir: Path, args: argparse.Namespace) -> None:
    for name in ("params_ions.txt", "params_electrons.txt", "TCV-X21.nc"):
        shutil.copy2(config_dir / name, work_dir / name)
    text = (config_dir / "params_in.txt").read_text(encoding="utf-8")
    replacements = {
        "use_gpu_offload": ".true.",
        "gpu_offload_backend": str(int(args.gpu_offload_backend)),
        "use_parallax_gpu_offload": ".true.",
        "parallax_gpu_offload_backend": str(int(args.parallax_gpu_backend)),
        "use_parallax_gpu_data_explicit": ".false." if args.no_parallax_explicit_data else ".true.",
        "n_levels": str(int(args.mesh_levels)),
        "n_timesteps": str(int(args.n_timesteps)),
        "steps_diagnostics": str(int(args.n_timesteps)),
        "steps_checkpoint": str(int(args.n_timesteps)),
        "initial_perturbation": '"deterministic_noise"',
    }
    for key, value in replacements.items():
        text = _replace_assignment(text, key, value)
    (work_dir / "params_in.txt").write_text(text, encoding="utf-8")


def _replace_assignment(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)([^!\n]*?)(\s*(?:!.*)?)$", re.MULTILINE)

    def repl(match: re.Match[str]) -> str:
        return f"{match.group(1)}{value}{match.group(3)}"

    text, count = pattern.subn(repl, text, count=1)
    if count != 1:
        raise ValueError(f"could not update {key!r} in params_in.txt")
    return text


def _run_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(int(args.omp_threads))
    env.setdefault("OMP_PROC_BIND", "false")
    env.setdefault("OMP_STACKSIZE", "256M")
    env.setdefault("PARALLAX_TRACE_INTEGRATOR", "rk4")
    env.setdefault("PARALLAX_TRACE_RK4_SUBSTEPS", "1")
    lib_dirs = _library_dirs(_resolve(args.genex_bin).parents[1])
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    return env


def _library_dirs(prefix: Path) -> list[str]:
    dirs = []
    for candidate in (prefix / "lib", prefix / "lib64"):
        if candidate.is_dir():
            dirs.append(str(candidate))
    cuda_roots = (
        Path("/opt/nvidia/hpc_sdk/Linux_x86_64/25.11/REDIST/math_libs"),
        Path("/opt/nvidia/hpc_sdk/Linux_x86_64/25.11/math_libs"),
        Path("/opt/nvidia/hpc_sdk/Linux_x86_64/25.11/cuda"),
    )
    for root in cuda_roots:
        if not root.exists():
            continue
        for lib in root.glob("**/targets/x86_64-linux/lib"):
            if lib.is_dir():
                dirs.append(str(lib))
    seen = set()
    unique = []
    for item in dirs:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _parse_genex_timings(output: str) -> dict[str, float | str]:
    timings: dict[str, float | str] = {}
    runtime = re.search(r"Initialize time integrator with\s+(.+?)\s*\n", output)
    if runtime:
        timings["runtime"] = runtime.group(1).strip()
    patterns = {
        "reported_avg_step_s": r"Average execution time per timestep over the last \d+ steps:\s*([0-9.eE+-]+) s",
        "summary_avg_step_s": r"Summary of execution time per timestep\s+Average:\s*([0-9.eE+-]+) s",
        "summary_max_step_s": r"Summary of execution time per timestep\s+Average:\s*[0-9.eE+-]+ s\s+Maximum:\s*([0-9.eE+-]+) s",
        "summary_min_step_s": r"Summary of execution time per timestep\s+Average:\s*[0-9.eE+-]+ s\s+Maximum:\s*[0-9.eE+-]+ s\s+Minimum:\s*([0-9.eE+-]+) s",
        "total_s": r"^\s*genex\s+\|\s+\d+\s+\|\s*([0-9.eE+-]+)",
        "initialize_s": r"^\s*initialize\s+\|\s+\d+\s+\|\s*([0-9.eE+-]+)",
        "timestep_s": r"^\s*timestep\s+\|\s+\d+\s+\|\s*([0-9.eE+-]+)",
        "file_io_s": r"^\s*file_io\s+\|\s+\d+\s+\|\s*([0-9.eE+-]+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, output, flags=re.MULTILINE | re.DOTALL)
        if match:
            timings[key] = float(match.group(1))
    return timings


def _print_summary(report_path: Path, report: dict[str, Any]) -> None:
    timings = report["timings"]
    print(f"[summary] wrote {report_path}", flush=True)
    print(f"[summary] passed={report['passed']}", flush=True)
    print(f"[summary] runtime={timings.get('runtime', 'n/a')}", flush=True)
    for key in ("total_s", "initialize_s", "timestep_s", "reported_avg_step_s", "summary_avg_step_s"):
        if key in timings:
            print(f"[summary] {key}={float(timings[key]):.3f}", flush=True)


def _require_files(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing required file(s): " + ", ".join(missing))


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
