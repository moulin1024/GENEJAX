#!/usr/bin/env python3
"""Run Vlasov initialization and report peak host/GPU memory.

This is an external monitor by design. Host RSS and CUDA process memory are
more reliable when sampled from outside the JAX process being measured.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("case/tcv-21/vlasov_config.json"))
    parser.add_argument("--platform", choices=("cpu", "cuda"), default=None, help="Set JAX_PLATFORMS for the child process.")
    parser.add_argument(
        "--mode",
        choices=("device-runtime", "host"),
        default="device-runtime",
        help="Initialization path to measure.",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=0.05,
        help="Polling interval in seconds for host/GPU memory.",
    )
    parser.add_argument(
        "--preallocate",
        action="store_true",
        help="Keep JAX CUDA preallocation enabled. Default disables it for workload peak measurement.",
    )
    parser.add_argument(
        "--allocator",
        choices=("default", "platform", "cuda_malloc_async"),
        default="default",
        help="Set the JAX/XLA GPU allocator for the child process.",
    )
    parser.add_argument("--json", action="store_true", help="Pass --json to the initialization CLI.")
    parser.add_argument("--write", action="store_true", help="Pass --write to the host initialization path.")
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed after '--' to python -m vlasov.initialization.core.",
    )
    return parser.parse_args()


def _rss_mib(pid: int) -> float | None:
    try:
        result = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    text = result.stdout.strip()
    if not text:
        return None
    try:
        return float(text.splitlines()[-1].strip()) / 1024.0
    except ValueError:
        return None


def _gpu_process_mib(pid: int) -> float | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    total = 0.0
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            sample_pid = int(parts[0])
            used_mib = float(parts[1])
        except ValueError:
            continue
        if sample_pid == pid:
            total += used_mib
    return total if total > 0.0 else None


def _gpu_total_mib() -> float | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    values: list[float] = []
    for line in result.stdout.splitlines():
        try:
            values.append(float(line.strip()))
        except ValueError:
            pass
    return max(values) if values else None


def _format_mib(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.1f} MiB"


def _rusage_maxrss_mib(maxrss: int) -> float | None:
    if maxrss <= 0:
        return None
    if sys.platform == "darwin":
        return float(maxrss) / (1024.0 * 1024.0)
    return float(maxrss) / 1024.0


def main() -> int:
    args = _parse_args()
    if args.sample_interval <= 0.0:
        raise ValueError("--sample-interval must be positive")

    command = [sys.executable, "-m", "vlasov.initialization.core", "--config", str(args.config)]
    if args.mode == "device-runtime":
        command.append("--device-runtime")
    if args.json:
        command.append("--json")
    if args.write:
        if args.mode != "host":
            raise ValueError("--write is only valid with --mode host")
        command.append("--write")
    if args.extra_args:
        extras = args.extra_args[1:] if args.extra_args[0] == "--" else args.extra_args
        command.extend(extras)

    env = os.environ.copy()
    if args.platform is not None:
        env["JAX_PLATFORMS"] = args.platform
    if args.platform == "cuda" and not args.preallocate:
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if args.platform == "cuda" and args.allocator != "default":
        if args.allocator == "platform":
            env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
        elif args.allocator == "cuda_malloc_async":
            env["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

    print("Initialization memory measurement")
    print(f"  command: {' '.join(command)}")
    print(f"  platform: {env.get('JAX_PLATFORMS', '<environment default>')}")
    if args.platform == "cuda":
        preallocate = env.get("XLA_PYTHON_CLIENT_PREALLOCATE", "<jax default>")
        print(f"  XLA_PYTHON_CLIENT_PREALLOCATE: {preallocate}")
        print(f"  XLA_PYTHON_CLIENT_ALLOCATOR: {env.get('XLA_PYTHON_CLIENT_ALLOCATOR', '<jax default>')}")
        print(f"  TF_GPU_ALLOCATOR: {env.get('TF_GPU_ALLOCATOR', '<jax default>')}")
    print()
    sys.stdout.flush()

    start = time.perf_counter()
    proc = subprocess.Popen(command, env=env)

    peak_rss: float | None = None
    peak_gpu_proc: float | None = None
    peak_gpu_total: float | None = None
    samples = 0
    rusage_peak_rss: float | None = None

    while True:
        waited_pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
        if waited_pid == proc.pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
            rusage_peak_rss = _rusage_maxrss_mib(rusage.ru_maxrss)
            break
        rss = _rss_mib(proc.pid)
        if rss is not None:
            peak_rss = rss if peak_rss is None else max(peak_rss, rss)
        gpu_proc = _gpu_process_mib(proc.pid)
        if gpu_proc is not None:
            peak_gpu_proc = gpu_proc if peak_gpu_proc is None else max(peak_gpu_proc, gpu_proc)
        gpu_total = _gpu_total_mib()
        if gpu_total is not None:
            peak_gpu_total = gpu_total if peak_gpu_total is None else max(peak_gpu_total, gpu_total)
        samples += 1
        time.sleep(args.sample_interval)

    return_code = proc.returncode
    elapsed = time.perf_counter() - start

    if rusage_peak_rss is not None:
        peak_rss = rusage_peak_rss if peak_rss is None else max(peak_rss, rusage_peak_rss)
    # One final GPU sample catches memory that is still visible immediately
    # after process exit on some drivers.
    gpu_total = _gpu_total_mib()
    if gpu_total is not None:
        peak_gpu_total = gpu_total if peak_gpu_total is None else max(peak_gpu_total, gpu_total)

    print()
    print("Memory report")
    print(f"  exit code: {return_code}")
    print(f"  elapsed wall time: {elapsed:.3f} s")
    print(f"  peak host RSS: {_format_mib(peak_rss)}")
    print(f"  peak GPU process memory: {_format_mib(peak_gpu_proc)}")
    print(f"  peak GPU total memory: {_format_mib(peak_gpu_total)}")
    print(f"  samples: {samples}")
    if shutil.which("nvidia-smi") is None:
        print("  GPU note: nvidia-smi not found")
    elif peak_gpu_proc is None:
        print("  GPU note: no CUDA compute-process sample was observed for this PID")

    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
