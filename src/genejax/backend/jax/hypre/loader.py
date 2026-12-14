"""HYPRE/MPI library discovery, CUDA + CPU-only compilation, and XLA FFI registration."""

from __future__ import annotations

import ctypes as ct
import hashlib
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.ffi

from genejax.backend.jax._cuda_build import (
    atomic_compile,
    cache_dir,
    detect_sm_arch,
    find_cxx,
    find_lib_dir,
    find_nvcc,
)
from genejax.model.policies import HyprePolicy, resolve_execution_policies

_STANDARD_PREFIXES = (Path("/usr/local"), Path("/usr"))
_CSRC_FILES = (
    "hypre_protocol.hpp",
    "hypre_kernels.cuh",
    "hypre_engine.hpp",
    "hypre_ffi.cu",
    "hypre_worker.cu",
)

_LOAD_LOCK = threading.Lock()
_LOADED_BUNDLE: LoadedHypreLibrary | None = None
_LOAD_KEY: tuple[str | None, str | None, tuple[str, ...], bool] | None = None


@dataclass(frozen=True)
class LoadedHypreLibrary:
    """Loaded native HYPRE XLA FFI library and companion metadata."""

    lib: ct.CDLL
    has_cuda: bool
    worker_bin: Path | None
    mpi_root: Path


def _pkg_config_prefix(package: str) -> Path | None:
    pkg_cfg = shutil.which("pkg-config")
    if not pkg_cfg:
        return None
    proc = subprocess.run(
        [pkg_cfg, "--variable=prefix", package],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        val = proc.stdout.strip()
        if val:
            return Path(val)
    return None


def discover_hypre_and_mpi(policy: HyprePolicy) -> tuple[Path, Path, Path, Path, Path]:
    """Return ``(hypre_inc, hypre_lib, mpi_inc, mpi_lib, mpi_root)``."""
    hypre_roots: list[Path] = []
    if policy.hypre_root:
        hypre_roots.append(Path(policy.hypre_root))
    pkg_prefix = _pkg_config_prefix("hypre")
    if pkg_prefix is not None:
        hypre_roots.append(pkg_prefix)
    hypre_roots.extend(Path(p) for p in policy.search_prefixes)
    hypre_roots.extend(_STANDARD_PREFIXES)

    hypre_inc: Path | None = None
    hypre_lib: Path | None = None
    for root in hypre_roots:
        inc = root / "include"
        lib = find_lib_dir(root, "libHYPRE")
        if (inc / "HYPRE.h").is_file() and lib is not None:
            hypre_inc = inc
            hypre_lib = lib
            break
    if hypre_inc is None or hypre_lib is None:
        raise RuntimeError(
            "HYPRE installation not found. Set GENEJAX_HYPRE_ROOT (or HYPRE_DIR) "
            "to a prefix containing include/HYPRE.h and lib/libHYPRE.so."
        )

    mpi_roots: list[Path] = []
    if policy.mpi_root:
        mpi_roots.append(Path(policy.mpi_root))

    # Match the exact MPI ABI linked into libHYPRE.so when inspectable via ldd.
    hypre_so = next(hypre_lib.glob("libHYPRE.so*"), None)
    if hypre_so is not None:
        ldd = subprocess.run(["ldd", str(hypre_so)], capture_output=True, text=True, check=False)
        if ldd.returncode == 0:
            for line in ldd.stdout.splitlines():
                if "libmpi.so" in line and "=>" in line:
                    rhs = line.split("=>", 1)[1].strip().split()[0]
                    p = Path(rhs)
                    if p.is_file():
                        mpi_roots.append(p.parent.parent)

    mpirun = shutil.which("mpirun")
    if mpirun:
        mpi_roots.append(Path(mpirun).resolve().parent.parent)
    mpi_roots.extend(Path(p) for p in policy.search_prefixes)
    mpi_roots.extend(_STANDARD_PREFIXES)

    for root in mpi_roots:
        inc = root / "include"
        lib = find_lib_dir(root, "libmpi")
        if (inc / "mpi.h").is_file() and lib is not None:
            return hypre_inc, hypre_lib, inc, lib, root
    raise RuntimeError(
        "MPI installation matching HYPRE not found. Set GENEJAX_MPI_ROOT (or MPI_HOME)."
    )


def _configure_c_api(lib: ct.CDLL, *, has_cuda: bool) -> None:
    lib.genejax_hypre_set_trace.argtypes = [ct.c_int]
    lib.genejax_hypre_set_trace.restype = None

    lib.genejax_hypre_has_cuda.argtypes = []
    lib.genejax_hypre_has_cuda.restype = ct.c_int

    lib.genejax_hypre_init_direct.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int]
    lib.genejax_hypre_init_direct.restype = ct.c_int

    lib.genejax_hypre_register_direct_model.argtypes = [
        ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_size_t,
    ]
    lib.genejax_hypre_register_direct_model.restype = ct.c_int

    lib.genejax_hypre_unregister_direct_model.argtypes = [ct.c_int, ct.c_int64]
    lib.genejax_hypre_unregister_direct_model.restype = None

    lib.genejax_hypre_direct_model_count.argtypes = [ct.c_int]
    lib.genejax_hypre_direct_model_count.restype = ct.c_int

    lib.genejax_hypre_shutdown_direct.argtypes = []
    lib.genejax_hypre_shutdown_direct.restype = None

    lib.genejax_hypre_ipc_is_active.argtypes = []
    lib.genejax_hypre_ipc_is_active.restype = ct.c_int

    lib.genejax_hypre_shutdown_ipc.argtypes = []
    lib.genejax_hypre_shutdown_ipc.restype = None

    lib.genejax_hypre_unregister_ipc_model.argtypes = [ct.c_int64]
    lib.genejax_hypre_unregister_ipc_model.restype = None

    if has_cuda:
        lib.genejax_hypre_create_ipc_shm.argtypes = [
            ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.c_char_p, ct.c_size_t,
        ]
        lib.genejax_hypre_create_ipc_shm.restype = ct.c_int

        lib.genejax_hypre_wait_ipc_ready.argtypes = [ct.c_int, ct.c_char_p, ct.c_size_t]
        lib.genejax_hypre_wait_ipc_ready.restype = ct.c_int

        lib.genejax_hypre_register_ipc_model.argtypes = [
            ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t), ct.c_char_p, ct.c_size_t,
        ]
        lib.genejax_hypre_register_ipc_model.restype = ct.c_int


def _source_digest(csrc_dir: Path, tag: str) -> str:
    h = hashlib.sha256()
    for name in _CSRC_FILES:
        p = csrc_dir / name
        if not p.is_file():
            raise RuntimeError(f"Missing HYPRE FFI source file: {p}")
        h.update(p.read_bytes())
    h.update(tag.encode())
    return h.hexdigest()[:16]


def ensure_loaded(
    policy: HyprePolicy | None = None,
    *,
    require_cuda: bool = False,
) -> LoadedHypreLibrary:
    """Compile (if needed), load, and register XLA FFI targets for HYPRE."""
    global _LOADED_BUNDLE, _LOAD_KEY
    resolved = resolve_execution_policies().hypre if policy is None else policy
    nvcc = find_nvcc()
    build_cuda = require_cuda or (nvcc is not None and detect_sm_arch() is not None)
    if require_cuda and nvcc is None:
        raise RuntimeError("nvcc not found; required to compile CUDA HYPRE XLA FFI library")

    key = (resolved.hypre_root, resolved.mpi_root, resolved.search_prefixes, build_cuda)
    if _LOADED_BUNDLE is not None and _LOAD_KEY == key:
        return _LOADED_BUNDLE
    with _LOAD_LOCK:
        if _LOADED_BUNDLE is not None and _LOAD_KEY == key:
            return _LOADED_BUNDLE

        hypre_inc, hypre_lib, mpi_inc, mpi_lib, mpi_root = discover_hypre_and_mpi(resolved)
        csrc_dir = Path(__file__).resolve().parent / "csrc"
        cache = cache_dir("genejax_hypre")
        jax_inc = jax.ffi.include_dir()

        if build_cuda:
            assert nvcc is not None
            arch = detect_sm_arch() or "sm_80"
            digest = _source_digest(csrc_dir, f"|cuda|{arch}|{jax.__version__}|{hypre_lib}|{mpi_lib}")
            so_path = cache / f"libgenejax_hypre_ffi_{arch}_{digest}.so"
            worker_path: Path | None = cache / f"genejax_hypre_worker_{arch}_{digest}"
            if not so_path.is_file():
                atomic_compile(
                    [
                        nvcc, "-O3", "-std=c++17", f"-arch={arch}", "-DGENEJAX_HYPRE_CUDA",
                        "--compiler-options", "-fPIC", "-shared", "-diag-suppress=940,2473",
                        f"-I{csrc_dir}", f"-I{jax_inc}", f"-I{hypre_inc}", f"-I{mpi_inc}",
                        f"-L{hypre_lib}", f"-L{mpi_lib}",
                        "-Xlinker", f"-rpath,{hypre_lib}", "-Xlinker", f"-rpath,{mpi_lib}",
                        str(csrc_dir / "hypre_ffi.cu"), "-lHYPRE", "-lmpi", "-lrt",
                    ],
                    so_path,
                    ".tmp.so",
                    "CUDA HYPRE FFI library",
                )
        else:
            cxx = find_cxx()
            if cxx is None:
                raise RuntimeError("No C++17 compiler (mpicxx/g++/clang++) found for CPU HYPRE FFI build")
            digest = _source_digest(csrc_dir, f"|cpu|{jax.__version__}|{hypre_lib}|{mpi_lib}")
            so_path = cache / f"libgenejax_hypre_ffi_cpu_{digest}.so"
            worker_path = None
            if not so_path.is_file():
                atomic_compile(
                    [
                        cxx, "-O3", "-std=c++17", "-fPIC", "-shared", "-x", "c++",
                        f"-I{csrc_dir}", f"-I{jax_inc}", f"-I{hypre_inc}", f"-I{mpi_inc}",
                        f"-L{hypre_lib}", f"-L{mpi_lib}",
                        f"-Wl,-rpath,{hypre_lib}", f"-Wl,-rpath,{mpi_lib}",
                        str(csrc_dir / "hypre_ffi.cu"), "-lHYPRE", "-lmpi", "-lrt",
                    ],
                    so_path,
                    ".tmp.so",
                    "CPU HYPRE FFI library",
                )

        if build_cuda and worker_path is not None and not worker_path.is_file():
            assert nvcc is not None
            arch = detect_sm_arch() or "sm_80"
            atomic_compile(
                [
                    nvcc, "-O3", "-std=c++17", f"-arch={arch}", "-DGENEJAX_HYPRE_CUDA",
                    f"-I{csrc_dir}", f"-I{hypre_inc}", f"-I{mpi_inc}",
                    f"-L{hypre_lib}", f"-L{mpi_lib}",
                    "-Xlinker", f"-rpath,{hypre_lib}", "-Xlinker", f"-rpath,{mpi_lib}",
                    str(csrc_dir / "hypre_worker.cu"), "-lHYPRE", "-lmpi", "-lrt",
                ],
                worker_path,
                ".tmp",
                "HYPRE IPC worker",
            )

        lib = ct.CDLL(str(so_path))
        has_cuda = bool(build_cuda)
        _configure_c_api(lib, has_cuda=has_cuda)

        if has_cuda:
            for sym in (
                "genejax_hypre_solve_maxwell_cuda",
                "genejax_hypre_solve_ohm_cuda",
                "genejax_hypre_solve_general_cuda",
            ):
                ptr = ct.cast(getattr(lib, sym), ct.c_void_p)
                jax.ffi.register_ffi_target(sym, jax.ffi.pycapsule(ptr.value), platform="CUDA")

        for sym in (
            "genejax_hypre_solve_maxwell_cpu",
            "genejax_hypre_solve_ohm_cpu",
            "genejax_hypre_solve_general_cpu",
        ):
            ptr = ct.cast(getattr(lib, sym), ct.c_void_p)
            jax.ffi.register_ffi_target(sym, jax.ffi.pycapsule(ptr.value), platform="cpu")

        _LOADED_BUNDLE = LoadedHypreLibrary(
            lib=lib, has_cuda=has_cuda, worker_bin=worker_path, mpi_root=mpi_root,
        )
        _LOAD_KEY = key
        return _LOADED_BUNDLE


def hypre_available(hypre_policy: HyprePolicy | None = None) -> bool:
    """Return True if HYPRE headers, library, and MPI are discoverable."""
    resolved = resolve_execution_policies().hypre if hypre_policy is None else hypre_policy
    try:
        discover_hypre_and_mpi(resolved)
        return True
    except Exception:
        return False
