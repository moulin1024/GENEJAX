"""HYPRE runtime mode lifecycle (direct GPU/CPU + multi-GPU IPC pool) and weakref model cache."""

from __future__ import annotations

import atexit
import ctypes as ct
import hashlib
import itertools
import os
import shutil
import subprocess
import threading
import weakref
from typing import Any

import jax
import numpy as np

from genejax.backend.jax.hypre.loader import LoadedHypreLibrary, ensure_loaded
from genejax.backend.jax.hypre.packing import pack_model_blob
from genejax.field_solver.stage.policies import FieldSolvePolicy
from genejax.model.policies import HyprePolicy, ObservabilityPolicy, resolve_execution_policies

_RUNTIME_LOCK = threading.Lock()
_RUNTIME_MODE: str | None = None  # "gpu_direct", "gpu_ipc", "cpu_direct"
_ACTIVE_BUNDLE: LoadedHypreLibrary | None = None
_WORKER_PROC: subprocess.Popen[Any] | None = None
_NUM_IPC_WORKERS: int = 0
_DIRECT_INIT_DONE: dict[str, bool] = {"gpu": False, "cpu": False}

_MODEL_COUNTER = itertools.count(1)
_TOKEN_COUNTER = itertools.count(1)
_OBJECT_TOKENS: dict[int, tuple[weakref.ReferenceType[Any], int]] = {}
_MODEL_CACHE: weakref.WeakValueDictionary[tuple[Any, ...], RegisteredModel] = (
    weakref.WeakValueDictionary()
)


def _object_token(obj: Any) -> int | None:
    """Return a unique monotonic token tied to ``obj``'s lifetime (immune to id() ABA reuse)."""
    if obj is None:
        return None
    oid = id(obj)
    entry = _OBJECT_TOKENS.get(oid)
    if entry is not None and entry[0]() is obj:
        return entry[1]
    token = next(_TOKEN_COUNTER)

    def _evict(dead_ref: weakref.ReferenceType[Any], key: int = oid) -> None:
        current = _OBJECT_TOKENS.get(key)
        if current is not None and current[0] is dead_ref:
            _OBJECT_TOKENS.pop(key, None)

    _OBJECT_TOKENS[oid] = (weakref.ref(obj, _evict), token)
    return token


class RegisteredModel:
    """Tracks a registered C++/worker HYPRE model and unregisters it cleanly on GC."""

    def __init__(self, model_id: int, mode: str, lib: ct.CDLL) -> None:
        self.model_id = int(model_id)
        self.mode = mode
        self._lib = lib
        self._finalizer = weakref.finalize(self, _unregister_model_cb, lib, mode, int(model_id))


def _unregister_model_cb(lib: ct.CDLL, mode: str, model_id: int) -> None:
    try:
        if mode == "gpu_ipc":
            if lib.genejax_hypre_ipc_is_active():
                lib.genejax_hypre_unregister_ipc_model(int(model_id))
        elif mode == "gpu_direct":
            lib.genejax_hypre_unregister_direct_model(1, int(model_id))
        else:
            lib.genejax_hypre_unregister_direct_model(0, int(model_id))
    except Exception:
        pass


def shutdown_ipc_workers() -> None:
    """Gracefully stop persistent multi-GPU CUDA IPC worker processes."""
    global _WORKER_PROC, _RUNTIME_MODE, _NUM_IPC_WORKERS
    bundle = _ACTIVE_BUNDLE
    if bundle is not None and bundle.lib.genejax_hypre_ipc_is_active():
        try:
            bundle.lib.genejax_hypre_shutdown_ipc()
        except Exception:
            pass
    proc = _WORKER_PROC
    _WORKER_PROC = None
    _NUM_IPC_WORKERS = 0
    if _RUNTIME_MODE == "gpu_ipc":
        _RUNTIME_MODE = None
    if proc is not None:
        try:
            proc.wait(timeout=5.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()


def shutdown_all() -> None:
    """Release IPC workers and finalize direct HYPRE/MPI state at process exit."""
    shutdown_ipc_workers()
    bundle = _ACTIVE_BUNDLE
    if bundle is not None:
        try:
            bundle.lib.genejax_hypre_shutdown_direct()
        except Exception:
            pass
        _DIRECT_INIT_DONE["gpu"] = False
        _DIRECT_INIT_DONE["cpu"] = False


atexit.register(shutdown_all)


def _mpirun_executable(bundle: LoadedHypreLibrary) -> str:
    cand = bundle.mpi_root / "bin" / "mpirun"
    if cand.is_file():
        return str(cand)
    found = shutil.which("mpirun")
    if found:
        return found
    raise RuntimeError("mpirun executable not found for HYPRE multi-GPU IPC workers")


def num_ipc_workers() -> int:
    """Return the active multi-GPU HYPRE CUDA-IPC worker count (0 if direct mode)."""
    return _NUM_IPC_WORKERS


def next_model_id() -> int:
    """Allocate the next monotonic HYPRE C++ model registry identifier."""
    return next(_MODEL_COUNTER)


def ensure_runtime_mode(
    policy: HyprePolicy,
    *,
    observability: ObservabilityPolicy | None = None,
) -> tuple[ct.CDLL, str]:
    """Initialize direct HYPRE (GPU or CPU) or the multi-GPU CUDA IPC worker pool."""
    global _RUNTIME_MODE, _ACTIVE_BUNDLE, _WORKER_PROC, _NUM_IPC_WORKERS
    devices = jax.local_devices()
    on_gpu = bool(devices) and all(d.platform == "gpu" for d in devices)
    n_local = len(devices)
    is_dist = jax.process_count() > 1

    bundle = ensure_loaded(policy, require_cuda=on_gpu)
    lib = bundle.lib
    obs = resolve_execution_policies().observability if observability is None else observability
    lib.genejax_hypre_set_trace(int(obs.hypre_trace))

    if not on_gpu:
        with _RUNTIME_LOCK:
            _ACTIVE_BUNDLE = bundle
            if not _DIRECT_INIT_DONE["cpu"]:
                rc = lib.genejax_hypre_init_direct(
                    0, -1, 0, int(policy.umpire_pool_mb), int(is_dist),
                )
                if rc != 0:
                    raise RuntimeError("HYPRE CPU direct initialization failed")
                _DIRECT_INIT_DONE["cpu"] = True
            return lib, "cpu_direct"

    want_ipc = (
        policy.worker_mode == "ipc"
        or (policy.worker_mode == "auto" and n_local > 1 and not is_dist)
    )

    with _RUNTIME_LOCK:
        _ACTIVE_BUNDLE = bundle
        if want_ipc:
            if _RUNTIME_MODE == "gpu_ipc" and lib.genejax_hypre_ipc_is_active():
                return lib, "gpu_ipc"
            if bundle.worker_bin is None:
                raise RuntimeError("HYPRE IPC worker binary not compiled")
            shm_name = f"/gjx_hipc_{os.getpid()}".encode()
            err_buf = ct.create_string_buffer(256)
            rc = lib.genejax_hypre_create_ipc_shm(
                shm_name,
                n_local,
                int(policy.gpu_aware_mpi),
                int(policy.umpire_pool_mb),
                err_buf,
                len(err_buf),
            )
            if rc != 0:
                raise RuntimeError(f"HYPRE IPC shm init failed: {err_buf.value.decode()}")

            mpirun = _mpirun_executable(bundle)
            cmd = [
                mpirun, "--oversubscribe", "--bind-to", "none", "-n", str(n_local),
                "--mca", "smsc", "^knem",
                str(bundle.worker_bin), shm_name.decode(),
            ]
            _WORKER_PROC = subprocess.Popen(cmd)
            rc = lib.genejax_hypre_wait_ipc_ready(30000, err_buf, len(err_buf))
            if rc != 0:
                shutdown_ipc_workers()
                raise RuntimeError(f"HYPRE IPC worker startup failed: {err_buf.value.decode()}")
            _NUM_IPC_WORKERS = n_local
            _RUNTIME_MODE = "gpu_ipc"
            return lib, "gpu_ipc"

        if not _DIRECT_INIT_DONE["gpu"]:
            dev_id = int(getattr(devices[0], "local_hardware_id", 0) or 0)
            rc = lib.genejax_hypre_init_direct(
                1, dev_id, int(policy.gpu_aware_mpi), int(policy.umpire_pool_mb), int(is_dist),
            )
            if rc != 0:
                raise RuntimeError("HYPRE GPU direct initialization failed")
            _DIRECT_INIT_DONE["gpu"] = True
        _RUNTIME_MODE = "gpu_direct"
        return lib, "gpu_direct"


def register_local_model(
    static: Any,
    caches: Any | None,
    solve_policy: FieldSolvePolicy,
    hypre_policy: HyprePolicy,
    *,
    observability: ObservabilityPolicy | None = None,
    xi_override: np.ndarray | None = None,
) -> tuple[RegisteredModel, str]:
    """Register (or reuse live weakref-cached) static field model in C++/IPC workers."""
    obs = resolve_execution_policies().observability if observability is None else observability
    lib, mode = ensure_runtime_mode(hypre_policy, observability=obs)
    cache_key = (
        "local",
        _object_token(static),
        _object_token(caches),
        mode,
        solve_policy.tol,
        solve_policy.atol,
        solve_policy.maxiter,
        hypre_policy,
        None
        if xi_override is None
        else hashlib.sha256(np.asarray(xi_override, dtype=np.float64).tobytes()).digest(),
    )
    with _RUNTIME_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached, mode

        model_id = next_model_id()
        blob = pack_model_blob(
            model_id,
            static,
            caches,
            solve_policy,
            hypre_policy,
            trace=obs.hypre_trace,
            xi_override=xi_override,
        )
        err_buf = ct.create_string_buffer(256)
        if mode == "gpu_ipc":
            n = _NUM_IPC_WORKERS
            buf = ct.create_string_buffer(blob, len(blob))
            ptrs = (ct.c_void_p * n)(*([ct.addressof(buf)] * n))
            sizes = (ct.c_size_t * n)(*([len(blob)] * n))
            rc = lib.genejax_hypre_register_ipc_model(n, ptrs, sizes, err_buf, len(err_buf))
        else:
            use_gpu = 1 if mode == "gpu_direct" else 0
            buf = ct.create_string_buffer(blob, len(blob))
            rc = lib.genejax_hypre_register_direct_model(
                use_gpu, ct.addressof(buf), len(blob), err_buf, len(err_buf),
            )
        if rc != 0:
            raise RuntimeError(f"HYPRE model registration failed: {err_buf.value.decode()}")

        reg = RegisteredModel(model_id, mode, lib)
        _MODEL_CACHE[cache_key] = reg
        return reg, mode


def ffi_target_name(base: str, mode: str) -> str:
    """Resolve the registered XLA FFI target name for CPU or CUDA execution."""
    return f"{base}_cpu" if mode == "cpu_direct" else f"{base}_cuda"
