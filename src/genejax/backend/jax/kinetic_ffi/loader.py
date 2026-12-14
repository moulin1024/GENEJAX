"""Native CUDA + pure-C++17 CPU compilation and XLA FFI registration for kinetic kernels."""

from __future__ import annotations

import ctypes as ct
import hashlib
import itertools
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
    find_nvcc,
)

_CSRC_FILES = (
    "kinetic_common.hpp",
    "kinetic_kernels.cuh",
    "kinetic_cpu.hpp",
    "kinetic_ffi.cu",
)

_LOAD_LOCK = threading.Lock()
_LOADED_BUNDLE: LoadedKineticLibrary | None = None
_LOAD_ATTEMPTED_KEY: tuple[bool] | None = None
_HOST_HANDLE_COUNTER = itertools.count(1)


@dataclass(frozen=True)
class LoadedKineticLibrary:
    """Loaded native kinetic XLA FFI library and capability metadata."""

    lib: ct.CDLL
    has_cuda: bool
    max_cuda_smem_bytes: int


def _query_max_optin_smem() -> int:
    """Return device 0 max opt-in shared memory per block, or 48 KiB fallback."""
    try:
        cudart = ct.CDLL("libcudart.so")
        fn = cudart.cudaDeviceGetAttribute
        fn.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int]
        fn.restype = ct.c_int
        val = ct.c_int(0)
        # cudaDevAttrMaxSharedMemoryPerBlockOptin = 97
        if fn(ct.byref(val), 97, 0) == 0 and val.value > 0:
            return int(val.value)
    except Exception:
        pass
    return 49152


def _source_digest(csrc_dir: Path, tag: str) -> str:
    h = hashlib.sha256()
    for name in _CSRC_FILES:
        p = csrc_dir / name
        if not p.is_file():
            raise RuntimeError(f"Missing kinetic FFI source file: {p}")
        h.update(p.read_bytes())
    h.update(tag.encode())
    return h.hexdigest()[:16]


def ensure_loaded() -> LoadedKineticLibrary | None:
    """Compile (if needed), load, and register CUDA/CPU XLA FFI kinetic targets."""
    global _LOADED_BUNDLE, _LOAD_ATTEMPTED_KEY
    try:
        devices = jax.local_devices()
        on_gpu = bool(devices) and all(d.platform == "gpu" for d in devices)
    except Exception:
        on_gpu = False

    key = (on_gpu,)
    if _LOAD_ATTEMPTED_KEY == key:
        return _LOADED_BUNDLE

    with _LOAD_LOCK:
        if _LOAD_ATTEMPTED_KEY == key:
            return _LOADED_BUNDLE
        _LOAD_ATTEMPTED_KEY = key

        csrc_dir = Path(__file__).resolve().parent / "csrc"
        if not (csrc_dir / "kinetic_ffi.cu").is_file():
            return None

        nvcc = find_nvcc() if on_gpu else None
        arch = detect_sm_arch() if (on_gpu and nvcc is not None) else None
        build_cuda = bool(on_gpu and nvcc is not None and arch is not None)

        cache = cache_dir("genejax_kinetic_ffi")
        jax_inc = jax.ffi.include_dir()

        try:
            if build_cuda:
                assert nvcc is not None and arch is not None
                digest = _source_digest(csrc_dir, f"|cuda|{arch}|{jax.__version__}")
                so_path = cache / f"libgenejax_kinetic_ffi_{arch}_{digest}.so"
                if not so_path.is_file():
                    atomic_compile(
                        [
                            nvcc,
                            "-O3",
                            "-std=c++17",
                            f"-arch={arch}",
                            "-DGENEJAX_KINETIC_CUDA",
                            "--compiler-options",
                            "-fPIC",
                            "-shared",
                            "-diag-suppress=940,2473",
                            f"-I{csrc_dir}",
                            f"-I{jax_inc}",
                            str(csrc_dir / "kinetic_ffi.cu"),
                        ],
                        so_path,
                        ".tmp.so",
                        "CUDA kinetic FFI library",
                    )
            else:
                if on_gpu:
                    return None
                cxx = find_cxx(prefer_mpi=False)
                if cxx is None:
                    return None
                digest = _source_digest(csrc_dir, f"|cpu|{jax.__version__}")
                so_path = cache / f"libgenejax_kinetic_ffi_cpu_{digest}.so"
                if not so_path.is_file():
                    atomic_compile(
                        [
                            cxx,
                            "-O3",
                            "-std=c++17",
                            "-fPIC",
                            "-shared",
                            "-x",
                            "c++",
                            f"-I{csrc_dir}",
                            f"-I{jax_inc}",
                            str(csrc_dir / "kinetic_ffi.cu"),
                        ],
                        so_path,
                        ".tmp.so",
                        "CPU kinetic FFI library",
                    )

            lib = ct.CDLL(str(so_path))
            lib.genejax_kinetic_has_cuda.argtypes = []
            lib.genejax_kinetic_has_cuda.restype = ct.c_int
            lib.genejax_free_host_residual.argtypes = [ct.c_int64]
            lib.genejax_free_host_residual.restype = None

            has_cuda = bool(lib.genejax_kinetic_has_cuda())
            for target_name, sym_suffix in (
                ("genejax_kinetic_stage", "kinetic_stage"),
                ("genejax_velocity_moments", "velocity_moments"),
                ("genejax_finish_rhs", "finish_rhs"),
            ):
                cpu_ptr = ct.cast(getattr(lib, f"genejax_{sym_suffix}_cpu"), ct.c_void_p)
                jax.ffi.register_ffi_target(
                    target_name, jax.ffi.pycapsule(cpu_ptr.value), platform="cpu"
                )
                if has_cuda:
                    gpu_ptr = ct.cast(getattr(lib, f"genejax_{sym_suffix}_cuda"), ct.c_void_p)
                    jax.ffi.register_ffi_target(
                        target_name, jax.ffi.pycapsule(gpu_ptr.value), platform="CUDA"
                    )

            max_smem = _query_max_optin_smem() if has_cuda else 0
            _LOADED_BUNDLE = LoadedKineticLibrary(
                lib=lib, has_cuda=has_cuda, max_cuda_smem_bytes=max_smem
            )
            return _LOADED_BUNDLE
        except Exception:
            _LOADED_BUNDLE = None
            return None


def kinetic_ffi_available(*, n_vp_local: int = 2, n_mu_local: int = 1, global_n_sp: int = 2) -> bool:
    """Return True if the compiled kinetic FFI backend supports the current platform and tile size."""
    bundle = ensure_loaded()
    if bundle is None:
        return False
    if n_vp_local < 2 or global_n_sp > 8:
        return False
    if bundle.has_cuda:
        # Reserve ~4 KiB headroom for static shared memory inside fused_kinetic_plane_kernel.
        dyn_bytes = (
            (n_vp_local + 4) * n_mu_local
            + 2 * n_vp_local * n_mu_local
            + global_n_sp * (n_vp_local + n_mu_local)
        ) * 8
        return dyn_bytes + 4096 <= bundle.max_cuda_smem_bytes
    return True


def allocate_host_residual_handle() -> int:
    """Allocate a process-unique handle ID for per-device host residual buffers."""
    return next(_HOST_HANDLE_COUNTER)


def free_host_residual_handle(handle_id: int) -> None:
    """Release host residual allocations owned by ``handle_id``."""
    bundle = _LOADED_BUNDLE
    if bundle is not None and handle_id > 0:
        bundle.lib.genejax_free_host_residual(int(handle_id))
