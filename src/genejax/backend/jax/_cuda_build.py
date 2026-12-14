"""Shared native CUDA/C++ compilation and cache utilities for JAX XLA FFI backends."""

from __future__ import annotations

import ctypes as ct
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def c_layout(ndim: int) -> tuple[int, ...]:
    """Return row-major (major-to-minor) axis layout tuple for ``jax.ffi.ffi_call``."""
    return tuple(range(ndim))


def detect_sm_arch() -> str | None:
    """Query CUDA device 0 compute capability (e.g. ``sm_80``) via ``libcudart``."""
    try:
        cudart = ct.CDLL("libcudart.so")
        fn = cudart.cudaDeviceGetAttribute
        fn.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int]
        fn.restype = ct.c_int
        major = ct.c_int(0)
        minor = ct.c_int(0)
        # cudaDevAttrComputeCapabilityMajor = 75, Minor = 76
        if fn(ct.byref(major), 75, 0) != 0 or fn(ct.byref(minor), 76, 0) != 0:
            return None
        return f"sm_{major.value}{minor.value}"
    except Exception:
        return None


def find_nvcc() -> str | None:
    """Locate ``nvcc`` on ``PATH`` or standard CUDA install location."""
    found = shutil.which("nvcc")
    if found:
        return found
    for candidate in ("/usr/local/cuda/bin/nvcc",):
        if Path(candidate).is_file():
            return candidate
    return None


def find_cxx(*, prefer_mpi: bool = True) -> str | None:
    """Locate a C++17 host compiler for CPU-only FFI builds."""
    candidates = ("mpicxx", "g++", "clang++", "c++") if prefer_mpi else ("g++", "clang++", "c++")
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    return None


def cache_dir(subdir: str) -> Path:
    """Return a writable per-user native-build cache directory."""
    try:
        base = Path.home() / ".cache" / subdir
        base.mkdir(parents=True, exist_ok=True)
        return base
    except Exception:
        base = Path(tempfile.gettempdir()) / f"{subdir}_{os.getuid()}"
        base.mkdir(parents=True, exist_ok=True)
        return base


def find_lib_dir(root: Path, lib_prefix: str) -> Path | None:
    """Locate ``lib`` or ``lib64`` under ``root`` containing ``<lib_prefix>.so*``."""
    for sub in ("lib", "lib64"):
        candidate = root / sub
        if candidate.is_dir() and any(candidate.glob(f"{lib_prefix}.so*")):
            return candidate
    return None


def atomic_compile(cmd_without_output: list[str], target: Path, tmp_suffix: str, label: str) -> None:
    """Compile into a PID-scoped temporary path and atomically replace ``target``."""
    tmp = target.with_suffix(f".{os.getpid()}{tmp_suffix}")
    proc = subprocess.run([*cmd_without_output, "-o", str(tmp)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Failed compiling {label}:\n{proc.stderr}")
    os.replace(tmp, target)
