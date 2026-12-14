"""Distributed HYPRE XLA FFI field solver backend (CUDA + CPU, local + MPI RZ).

Compiles ``_hypre_field_ffi.cu`` and ``_hypre_worker.cu`` once per GPU
architecture and source hash into a cached shared library / worker binary,
registering XLA FFI targets for Maxwell (quasineutrality + Ampere), Ohm, and
general five-point elliptic solves.

Execution modes:
- Single GPU or multi-process ``jax_mode="distributed"`` (1 GPU per process):
  runs HYPRE directly in-process with zero-copy device pointers
  (``MPI_COMM_SELF`` when ``rz_partitions == 1``, or ``MPI_Comm_split`` when
  ``rz_partitions > 1``).
- Single-process multi-GPU ``jax_mode="single_host"`` (N > 1 GPUs):
  lazily spawns a persistent N-rank MPI worker daemon (1 rank per GPU) with
  same-GPU CUDA IPC staging buffers and shared-memory futex signaling so all
  GPUs run HYPRE in parallel without conflicting with HYPRE's process-global
  ``_hypre_handle`` singleton, while also enabling distributed MPI RZ solves.
- CPU host fallback: runs HYPRE with ``HYPRE_MEMORY_HOST`` / ``HYPRE_EXEC_HOST``.
"""

from __future__ import annotations

import atexit
import ctypes as ct
import hashlib
import itertools
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any

import jax
import jax.ffi
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from genejax.backend.jax.compat import shard_map
from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.placement import FieldSolverPlacement
from genejax.field_solver.stage.policies import FieldSolvePolicy
from genejax.field_solver.stage.solve import register_field_solver_backend
from genejax.field_solver.stage.types import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
    FieldSolveOutputs,
)
from genejax.model.policies import HyprePolicy, resolve_execution_policies

_LOAD_LOCK = threading.Lock()
_LOADED_LIB: ct.CDLL | None = None
_WORKER_BIN: Path | None = None
_MPI_ROOT: Path | None = None
_LOAD_KEY: tuple[str | None, str | None] | None = None

_RUNTIME_LOCK = threading.Lock()
_RUNTIME_MODE: str | None = None  # "gpu_direct", "gpu_ipc", "cpu_direct"
_WORKER_PROC: subprocess.Popen[Any] | None = None
_NUM_IPC_WORKERS: int = 0
_DIRECT_INIT_DONE: dict[str, bool] = {"gpu": False, "cpu": False}

_MODEL_COUNTER = itertools.count(1)
_MODEL_CACHE: dict[tuple[Any, ...], _RegisteredModel] = {}

_DEFAULT_HYPRE_CANDIDATES = (
    Path("/u/limo/genex/build-debug-pipeline-386817/cuda/.ci-runtime/build/upstream"),
    Path("/usr/local"),
    Path("/usr"),
)

_KRYLOV_MAP = {"auto": 0, "pcg": 1, "bicgstab": 2}


def _c_layout(ndim: int) -> tuple[int, ...]:
    return tuple(range(ndim))


def _detect_sm_arch() -> str | None:
    try:
        cudart = ct.CDLL("libcudart.so")
        fn = cudart.cudaDeviceGetAttribute
        fn.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int]
        fn.restype = ct.c_int
        major = ct.c_int(0)
        minor = ct.c_int(0)
        if fn(ct.byref(major), 75, 0) != 0 or fn(ct.byref(minor), 76, 0) != 0:
            return None
        return f"sm_{major.value}{minor.value}"
    except Exception:
        return None


def _find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    for candidate in ("/usr/local/cuda/bin/nvcc",):
        if Path(candidate).is_file():
            return candidate
    return None


def _cache_dir() -> Path:
    try:
        base = Path.home() / ".cache" / "genejax_hypre"
        base.mkdir(parents=True, exist_ok=True)
        return base
    except Exception:
        base = Path(tempfile.gettempdir()) / f"genejax_hypre_{os.getuid()}"
        base.mkdir(parents=True, exist_ok=True)
        return base


def _find_lib_dir(root: Path, lib_prefix: str) -> Path | None:
    for sub in ("lib", "lib64"):
        d = root / sub
        if d.is_dir() and any(d.glob(f"{lib_prefix}.so*")):
            return d
    return None


def _discover_hypre_and_mpi(policy: HyprePolicy) -> tuple[Path, Path, Path, Path]:
    """Return ``(hypre_inc, hypre_lib, mpi_inc, mpi_lib)`` and cache ``_MPI_ROOT``."""
    global _MPI_ROOT
    hypre_roots: list[Path] = []
    if policy.hypre_root:
        hypre_roots.append(Path(policy.hypre_root))
    hypre_roots.extend(_DEFAULT_HYPRE_CANDIDATES)

    hypre_inc: Path | None = None
    hypre_lib: Path | None = None
    for root in hypre_roots:
        inc = root / "include"
        lib = _find_lib_dir(root, "libHYPRE")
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

    # Inspect libHYPRE.so linkage via ldd to match the exact MPI ABI HYPRE uses.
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

    mpi_inc: Path | None = None
    mpi_lib: Path | None = None
    mpi_root_found: Path | None = None
    for root in mpi_roots:
        inc = root / "include"
        lib = _find_lib_dir(root, "libmpi")
        if (inc / "mpi.h").is_file() and lib is not None:
            mpi_inc = inc
            mpi_lib = lib
            mpi_root_found = root
            break
    if mpi_inc is None or mpi_lib is None or mpi_root_found is None:
        raise RuntimeError(
            "MPI installation matching HYPRE not found. Set GENEJAX_MPI_ROOT (or MPI_HOME)."
        )
    _MPI_ROOT = mpi_root_found
    return hypre_inc, hypre_lib, mpi_inc, mpi_lib


def _configure_c_api(lib: ct.CDLL) -> None:
    lib.genejax_hypre_init_direct.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int]
    lib.genejax_hypre_init_direct.restype = ct.c_int

    lib.genejax_hypre_register_direct_model.argtypes = [
        ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_size_t,
    ]
    lib.genejax_hypre_register_direct_model.restype = ct.c_int

    lib.genejax_hypre_unregister_direct_model.argtypes = [ct.c_int, ct.c_int64]
    lib.genejax_hypre_unregister_direct_model.restype = None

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

    lib.genejax_hypre_unregister_ipc_model.argtypes = [ct.c_int64]
    lib.genejax_hypre_unregister_ipc_model.restype = None

    lib.genejax_hypre_shutdown_ipc.argtypes = []
    lib.genejax_hypre_shutdown_ipc.restype = None

    lib.genejax_hypre_ipc_is_active.argtypes = []
    lib.genejax_hypre_ipc_is_active.restype = ct.c_int

    lib.genejax_hypre_shutdown_direct.argtypes = []
    lib.genejax_hypre_shutdown_direct.restype = None


def _ensure_loaded(policy: HyprePolicy | None = None) -> ct.CDLL:
    global _LOADED_LIB, _WORKER_BIN, _LOAD_KEY
    resolved = resolve_execution_policies().hypre if policy is None else policy
    key = (resolved.hypre_root, resolved.mpi_root)
    if _LOADED_LIB is not None and _LOAD_KEY == key:
        return _LOADED_LIB
    with _LOAD_LOCK:
        if _LOADED_LIB is not None and _LOAD_KEY == key:
            return _LOADED_LIB

        hypre_inc, hypre_lib, mpi_inc, mpi_lib = _discover_hypre_and_mpi(resolved)
        src_dir = Path(__file__).resolve().parent
        common_src = src_dir / "_hypre_common.hpp"
        ffi_src = src_dir / "_hypre_field_ffi.cu"
        worker_src = src_dir / "_hypre_worker.cu"
        for p in (common_src, ffi_src, worker_src):
            if not p.is_file():
                raise RuntimeError(f"Missing HYPRE FFI source file: {p}")

        arch = _detect_sm_arch() or "sm_80"
        h = hashlib.sha256()
        for p in (common_src, ffi_src, worker_src):
            h.update(p.read_bytes())
        h.update(f"|{arch}|{jax.__version__}|{hypre_lib}|{mpi_lib}".encode())
        digest = h.hexdigest()[:16]

        cache = _cache_dir()
        so_path = cache / f"libgenejax_hypre_ffi_{arch}_{digest}.so"
        worker_path = cache / f"genejax_hypre_worker_{arch}_{digest}"

        if not so_path.is_file() or not worker_path.is_file():
            nvcc = _find_nvcc()
            if nvcc is None:
                raise RuntimeError("nvcc not found; required to compile HYPRE XLA FFI library")
            jax_inc = jax.ffi.include_dir()

            if not so_path.is_file():
                tmp_so = so_path.with_suffix(f".{os.getpid()}.tmp.so")
                cmd = [
                    nvcc, "-O3", "-std=c++17", f"-arch={arch}",
                    "--compiler-options", "-fPIC", "-shared",
                    "-diag-suppress=940,2473",
                    f"-I{src_dir}", f"-I{jax_inc}", f"-I{hypre_inc}", f"-I{mpi_inc}",
                    f"-L{hypre_lib}", f"-L{mpi_lib}",
                    "-Xlinker", f"-rpath,{hypre_lib}",
                    "-Xlinker", f"-rpath,{mpi_lib}",
                    str(ffi_src), "-lHYPRE", "-lmpi", "-lrt",
                    "-o", str(tmp_so),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    tmp_so.unlink(missing_ok=True)
                    raise RuntimeError(f"Failed compiling HYPRE FFI library:\n{proc.stderr}")
                os.replace(tmp_so, so_path)

            if not worker_path.is_file():
                tmp_w = worker_path.with_suffix(f".{os.getpid()}.tmp")
                cmd = [
                    nvcc, "-O3", "-std=c++17", f"-arch={arch}",
                    f"-I{src_dir}", f"-I{hypre_inc}", f"-I{mpi_inc}",
                    f"-L{hypre_lib}", f"-L{mpi_lib}",
                    "-Xlinker", f"-rpath,{hypre_lib}",
                    "-Xlinker", f"-rpath,{mpi_lib}",
                    str(worker_src), "-lHYPRE", "-lmpi", "-lrt",
                    "-o", str(tmp_w),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    tmp_w.unlink(missing_ok=True)
                    raise RuntimeError(f"Failed compiling HYPRE IPC worker:\n{proc.stderr}")
                os.replace(tmp_w, worker_path)

        lib = ct.CDLL(str(so_path))
        _configure_c_api(lib)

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

        _LOADED_LIB = lib
        _WORKER_BIN = worker_path
        _LOAD_KEY = key
        return lib


def _shutdown_ipc_workers() -> None:
    global _WORKER_PROC, _RUNTIME_MODE, _NUM_IPC_WORKERS
    lib = _LOADED_LIB
    if lib is not None and lib.genejax_hypre_ipc_is_active():
        try:
            lib.genejax_hypre_shutdown_ipc()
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


def _shutdown_all() -> None:
    _shutdown_ipc_workers()
    lib = _LOADED_LIB
    if lib is not None:
        try:
            lib.genejax_hypre_shutdown_direct()
        except Exception:
            pass
        _DIRECT_INIT_DONE["gpu"] = False
        _DIRECT_INIT_DONE["cpu"] = False


atexit.register(_shutdown_all)


def _mpirun_executable() -> str:
    if _MPI_ROOT is not None:
        cand = _MPI_ROOT / "bin" / "mpirun"
        if cand.is_file():
            return str(cand)
    found = shutil.which("mpirun")
    if found:
        return found
    raise RuntimeError("mpirun executable not found for HYPRE multi-GPU IPC workers")


def _ensure_runtime_mode(policy: HyprePolicy) -> tuple[ct.CDLL, str]:
    """Initialize either direct HYPRE or the multi-GPU CUDA IPC worker pool."""
    global _RUNTIME_MODE, _WORKER_PROC, _NUM_IPC_WORKERS
    lib = _ensure_loaded(policy)
    devices = jax.local_devices()
    on_gpu = bool(devices) and all(d.platform == "gpu" for d in devices)
    n_local = len(devices)
    is_dist = jax.process_count() > 1

    if not on_gpu:
        with _RUNTIME_LOCK:
            if not _DIRECT_INIT_DONE["cpu"]:
                lib.genejax_hypre_init_direct(0, -1, 0, int(policy.umpire_pool_mb), int(is_dist))
                _DIRECT_INIT_DONE["cpu"] = True
            return lib, "cpu_direct"

    want_ipc = (
        policy.worker_mode == "ipc"
        or (policy.worker_mode == "auto" and n_local > 1 and not is_dist)
    )

    with _RUNTIME_LOCK:
        if want_ipc:
            if _RUNTIME_MODE == "gpu_ipc" and lib.genejax_hypre_ipc_is_active():
                return lib, "gpu_ipc"
            if _WORKER_BIN is None:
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

            mpirun = _mpirun_executable()
            cmd = [
                mpirun, "--oversubscribe", "--bind-to", "none", "-n", str(n_local),
                "--mca", "smsc", "^knem",
                str(_WORKER_BIN), shm_name.decode(),
            ]
            _WORKER_PROC = subprocess.Popen(cmd)
            rc = lib.genejax_hypre_wait_ipc_ready(30000, err_buf, len(err_buf))
            if rc != 0:
                _shutdown_ipc_workers()
                raise RuntimeError(f"HYPRE IPC worker startup failed: {err_buf.value.decode()}")
            _NUM_IPC_WORKERS = n_local
            _RUNTIME_MODE = "gpu_ipc"
            return lib, "gpu_ipc"

        if not _DIRECT_INIT_DONE["gpu"]:
            dev_id = int(getattr(devices[0], "local_hardware_id", 0) or 0)
            lib.genejax_hypre_init_direct(
                1, dev_id, int(policy.gpu_aware_mpi), int(policy.umpire_pool_mb), int(is_dist),
            )
            _DIRECT_INIT_DONE["gpu"] = True
        _RUNTIME_MODE = "gpu_direct"
        return lib, "gpu_direct"


def _pack_model_blob(
    model_id: int,
    static: Any,
    caches: Any | None,
    solve_policy: FieldSolvePolicy,
    hypre_policy: HyprePolicy,
    *,
    rz_groups: tuple[np.ndarray, ...] | None = None,
    rz_rank: int = 0,
    rz_color: int = -1,
    owned_ids: np.ndarray | None = None,
    owned_valid: np.ndarray | None = None,
    width: int | None = None,
    xi_override: np.ndarray | None = None,
) -> bytes:
    """Serialize static mesh & equation metadata into ``ModelRegHeader`` + arrays."""
    arrays = static.field_solver_arrays
    lvl0 = arrays["levels"][0]
    n_pts = int(arrays["n_points"])
    inner0 = np.asarray(lvl0["inner0"], dtype=np.int32)
    boundary0 = np.asarray(arrays["boundary0"], dtype=np.int32)
    boundary_rhs = np.asarray(arrays["boundary_rhs"], dtype=np.float64)
    fes0 = np.asarray(lvl0["fes"], dtype=np.int32) - 1
    spacing = float(lvl0["spacing"])
    two_h2_inv = 1.0 / (2.0 * spacing * spacing)
    n_inner = int(inner0.shape[0])
    n_bnd = int(boundary0.shape[0])

    if caches is not None:
        qn_xi = np.asarray(caches.quasineutrality["xi_levels"][0], dtype=np.float64)
        qn_lam = np.asarray(caches.quasineutrality["lambda_levels"][0], dtype=np.float64)
        ohm_co = np.asarray(caches.ohm["co_levels"][0], dtype=np.float64)
        ohm_xi = np.asarray(caches.ohm["xi_levels"][0], dtype=np.float64)
        amp_lam = qn_lam
    else:
        qn_xi = (
            np.ones((n_inner,), dtype=np.float64)
            if xi_override is None
            else np.asarray(xi_override, dtype=np.float64)
        )
        qn_lam = np.zeros((n_inner,), dtype=np.float64)
        ohm_co = np.ones((n_pts,), dtype=np.float64)
        ohm_xi = qn_xi
        amp_lam = qn_lam

    # Point classification: 0=ghost, 1=active (inner with xi>0), 2=boundary, 3=target (inner with xi==0)
    pt_to_inner = np.full((n_pts,), -1, dtype=np.int32)
    pt_to_inner[inner0] = np.arange(n_inner, dtype=np.int32)
    pt_kind = np.zeros((n_pts,), dtype=np.int8)
    pt_fixed_val = np.zeros((n_pts,), dtype=np.float64)
    pt_kind[boundary0] = 2
    pt_fixed_val[boundary0] = boundary_rhs

    is_active_inner = qn_xi > 0.0
    act_inner_mask = np.zeros((n_pts,), dtype=bool)
    act_inner_mask[inner0[is_active_inner]] = True
    tgt_inner_idx = np.flatnonzero(~is_active_inner).astype(np.int32)
    tgt_pts = inner0[tgt_inner_idx]
    pt_kind[inner0[is_active_inner]] = 1
    pt_kind[tgt_pts] = 3
    pt_fixed_val[tgt_pts] = qn_lam[tgt_inner_idx]

    rz_size = 1 if rz_groups is None else len(rz_groups)
    pt_to_owner = np.full((n_pts,), -1, dtype=np.int32)
    pt_to_loc_act = np.full((n_pts,), -1, dtype=np.int32)
    prefix_act = np.zeros((rz_size + 1,), dtype=np.int32)

    if rz_groups is None:
        act_pts_all = inner0[is_active_inner]
        pt_to_owner[act_pts_all] = 0
        pt_to_loc_act[act_pts_all] = np.arange(len(act_pts_all), dtype=np.int32)
        prefix_act[1] = len(act_pts_all)

        loc_act_inner = np.flatnonzero(is_active_inner).astype(np.int32)
        loc_act_pt = inner0[loc_act_inner]
        loc_act_packed = loc_act_pt.copy()

        loc_bnd_pt = boundary0
        loc_bnd_packed = boundary0.copy()
        loc_bnd_rhs = boundary_rhs

        loc_tgt_inner = tgt_inner_idx
        loc_tgt_pt = tgt_pts
        loc_tgt_packed = tgt_pts.copy()
        loc_tgt_lam = qn_lam[tgt_inner_idx]
        eff_width = n_pts
    else:
        assert owned_ids is not None and owned_valid is not None and width is not None
        for r, grp in enumerate(rz_groups):
            grp_arr = np.asarray(grp, dtype=np.int32)
            r_act = grp_arr[act_inner_mask[grp_arr]]
            pt_to_owner[r_act] = r
            pt_to_loc_act[r_act] = np.arange(len(r_act), dtype=np.int32)
            prefix_act[r + 1] = prefix_act[r] + len(r_act)

        valid_slots = np.flatnonzero(owned_valid[rz_rank]).astype(np.int32)
        valid_pts = np.asarray(owned_ids[rz_rank, valid_slots], dtype=np.int32)
        pt_to_slot = np.full((n_pts,), -1, dtype=np.int32)
        pt_to_slot[valid_pts] = valid_slots

        r_grp = np.asarray(rz_groups[rz_rank], dtype=np.int32)
        loc_act_pt = r_grp[act_inner_mask[r_grp]]
        loc_act_inner = pt_to_inner[loc_act_pt]
        loc_act_packed = pt_to_slot[loc_act_pt]

        loc_bnd_mask = pt_kind[valid_pts] == 2
        loc_bnd_pt = valid_pts[loc_bnd_mask]
        loc_bnd_packed = valid_slots[loc_bnd_mask]
        loc_bnd_rhs = pt_fixed_val[loc_bnd_pt]

        loc_tgt_mask = pt_kind[valid_pts] == 3
        loc_tgt_pt = valid_pts[loc_tgt_mask]
        loc_tgt_packed = valid_slots[loc_tgt_mask]
        loc_tgt_inner = pt_to_inner[loc_tgt_pt]
        loc_tgt_lam = pt_fixed_val[loc_tgt_pt]
        eff_width = int(width)

    loc_act = int(loc_act_inner.shape[0])
    loc_act_fes = np.ascontiguousarray(fes0[loc_act_inner], dtype=np.int32)
    loc_qn_xi = np.ascontiguousarray(qn_xi[loc_act_inner], dtype=np.float64)
    loc_qn_lam = np.ascontiguousarray(qn_lam[loc_act_inner], dtype=np.float64)
    loc_ohm_xi = np.ascontiguousarray(ohm_xi[loc_act_inner], dtype=np.float64)
    loc_amp_lam = np.ascontiguousarray(amp_lam[loc_act_inner], dtype=np.float64)

    # Precompute static Ohm/Ampere base diagonal sum_d (ohm_co[nb] + ohm_co[ic]) / (2 h^2).
    if loc_act > 0:
        coc = ohm_co[loc_act_fes[:, 4]]
        ohm_base_diag = np.zeros((loc_act,), dtype=np.float64)
        for d in range(4):
            ohm_base_diag += (ohm_co[loc_act_fes[:, d]] + coc) * two_h2_inv
    else:
        ohm_base_diag = np.zeros((0,), dtype=np.float64)

    n_act = int(prefix_act[-1])
    n_tgt = int(tgt_pts.shape[0])
    loc_bnd_cnt = int(loc_bnd_pt.shape[0])
    loc_tgt_cnt = int(loc_tgt_pt.shape[0])

    header = struct.pack(
        "<q12id10i6d",
        int(model_id),
        n_pts,
        n_inner,
        n_bnd,
        n_tgt,
        n_act,
        eff_width,
        rz_size,
        int(rz_rank),
        int(rz_color),
        loc_act,
        loc_bnd_cnt,
        loc_tgt_cnt,
        spacing,
        int(hypre_policy.coarsen_type),
        int(hypre_policy.interp_type),
        int(hypre_policy.relax_type),
        int(hypre_policy.num_sweeps),
        int(hypre_policy.max_coarse_size),
        int(_KRYLOV_MAP[hypre_policy.krylov]),
        int(solve_policy.maxiter),
        int(hypre_policy.amg_reuse_max_steps),
        int(hypre_policy.gpu_aware_mpi),
        int(hypre_policy.umpire_pool_mb),
        float(hypre_policy.relax_weight),
        float(hypre_policy.strong_threshold),
        float(solve_policy.tol),
        float(solve_policy.atol),
        float(hypre_policy.tol_safety_factor),
        float(hypre_policy.amg_refresh_iter_ratio),
    )

    parts = [
        header,
        np.ascontiguousarray(prefix_act, dtype=np.int32).tobytes(),
        np.ascontiguousarray(pt_to_owner, dtype=np.int32).tobytes(),
        np.ascontiguousarray(pt_to_loc_act, dtype=np.int32).tobytes(),
        np.ascontiguousarray(pt_to_inner, dtype=np.int32).tobytes(),
        np.ascontiguousarray(pt_kind, dtype=np.int8).tobytes(),
        np.ascontiguousarray(pt_fixed_val, dtype=np.float64).tobytes(),
        loc_act_fes.tobytes(),
        np.ascontiguousarray(loc_act_inner, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_act_pt, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_act_packed, dtype=np.int32).tobytes(),
        loc_qn_xi.tobytes(),
        loc_qn_lam.tobytes(),
        loc_ohm_xi.tobytes(),
        loc_amp_lam.tobytes(),
        np.ascontiguousarray(ohm_co, dtype=np.float64).tobytes(),
        np.ascontiguousarray(ohm_base_diag, dtype=np.float64).tobytes(),
        np.ascontiguousarray(loc_bnd_packed, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_bnd_pt, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_bnd_rhs, dtype=np.float64).tobytes(),
        np.ascontiguousarray(loc_tgt_packed, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_tgt_pt, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_tgt_inner, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_tgt_lam, dtype=np.float64).tobytes(),
    ]
    return b"".join(parts)


class _RegisteredModel:
    """Tracks a registered C++/worker HYPRE model and unregisters it on GC."""

    def __init__(self, model_id: int, mode: str, lib: ct.CDLL) -> None:
        self.model_id = model_id
        self.mode = mode
        self._lib = lib
        self._finalizer = weakref.finalize(self, _unregister_model_cb, lib, mode, model_id)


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


def _register_local_model(
    static: Any,
    caches: Any | None,
    solve_policy: FieldSolvePolicy,
    hypre_policy: HyprePolicy,
    *,
    xi_override: np.ndarray | None = None,
) -> tuple[_RegisteredModel, str]:
    lib, mode = _ensure_runtime_mode(hypre_policy)
    cache_key = (
        "local",
        id(static),
        id(caches),
        mode,
        solve_policy.tol,
        solve_policy.atol,
        solve_policy.maxiter,
        hypre_policy,
        None if xi_override is None else hash(np.asarray(xi_override, dtype=np.float64).tobytes()),
    )
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached, mode

    model_id = next(_MODEL_COUNTER)
    blob = _pack_model_blob(
        model_id, static, caches, solve_policy, hypre_policy, xi_override=xi_override,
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

    reg = _RegisteredModel(model_id, mode, lib)
    _MODEL_CACHE[cache_key] = reg
    return reg, mode


def _ffi_target_name(base: str, mode: str) -> str:
    return f"{base}_cpu" if mode == "cpu_direct" else f"{base}_cuda"


def _guess_or_zeros(value: Any | None, template: Any) -> jax.Array:
    if value is None:
        return jnp.zeros_like(template, dtype=jnp.float64)
    return jnp.asarray(value, dtype=jnp.float64)


def build_jitted_hypre_field_stage_runner(
    static: Any,
    caches: Any,
    policy: FieldSolvePolicy,
    *,
    hypre_policy: HyprePolicy | None = None,
):
    """Build a model-specialized HYPRE XLA FFI runner for Maxwell (+ optional Ohm) solves."""
    resolved_hypre = resolve_execution_policies().hypre if hypre_policy is None else hypre_policy
    reg, mode = _register_local_model(static, caches, policy, resolved_hypre)
    model_id = int(reg.model_id)
    maxwell_target = _ffi_target_name("genejax_hypre_solve_maxwell", mode)
    ohm_target = _ffi_target_name("genejax_hypre_solve_ohm", mode)

    def _call_maxwell(co_qn, b_qn, b_amp, guess_phi, guess_apar):
        co_qn = jnp.asarray(co_qn, dtype=jnp.float64)
        b_qn = jnp.asarray(b_qn, dtype=jnp.float64)
        b_amp = jnp.asarray(b_amp, dtype=jnp.float64)
        guess_phi = jnp.asarray(guess_phi, dtype=jnp.float64)
        guess_apar = jnp.asarray(guess_apar, dtype=jnp.float64)
        out_types = (
            jax.ShapeDtypeStruct(guess_phi.shape, jnp.float64),
            jax.ShapeDtypeStruct(guess_apar.shape, jnp.float64),
            jax.ShapeDtypeStruct((2, 3), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            maxwell_target,
            out_types,
            input_layouts=(_c_layout(2),) * 5,
            output_layouts=(_c_layout(2), _c_layout(2), _c_layout(2)),
        )
        return call(co_qn, b_qn, b_amp, guess_phi, guess_apar, model_id=np.int64(model_id))

    def _call_ohm(lam_ohm, b_ohm, guess_epar):
        lam_ohm = jnp.asarray(lam_ohm, dtype=jnp.float64)
        b_ohm = jnp.asarray(b_ohm, dtype=jnp.float64)
        guess_epar = jnp.asarray(guess_epar, dtype=jnp.float64)
        out_types = (
            jax.ShapeDtypeStruct(guess_epar.shape, jnp.float64),
            jax.ShapeDtypeStruct((3,), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            ohm_target,
            out_types,
            input_layouts=(_c_layout(2),) * 3,
            output_layouts=(_c_layout(2), _c_layout(1)),
        )
        return call(lam_ohm, b_ohm, guess_epar, model_id=np.int64(model_id))

    def run(
        field_inputs: MaxwellFieldInputs,
        field_static: Any,
        field_caches: Any,
        **kwargs: Any,
    ) -> FieldSolveOutputs:
        if field_static is not static or field_caches is not caches:
            raise ValueError("HYPRE field runner is bound to one static/caches pair")
        kwargs.pop("policy", None)
        placement = kwargs.get("placement") or FieldSolverPlacement()
        initial_guess = kwargs.get("initial_guess") or FieldInitialGuess()
        guess_phi = _guess_or_zeros(initial_guess.phi, field_inputs.b_qn)
        guess_apar = _guess_or_zeros(initial_guess.apar, field_inputs.b_amps_law)
        phi, apar, ds = _call_maxwell(
            field_inputs.co_qn,
            field_inputs.b_qn,
            field_inputs.b_amps_law,
            guess_phi,
            guess_apar,
        )
        if policy.bpar_mode == "source":
            bpar = field_inputs.b_bpar
        elif policy.bpar_mode == "zero":
            bpar = jnp.zeros_like(field_inputs.b_bpar)
        else:
            raise ValueError(f"unsupported bpar_mode: {policy.bpar_mode!r}")

        qn_diag = EquationSolveDiagnostics(ds[0, 0], ds[0, 1], ds[0, 2])
        amp_diag = EquationSolveDiagnostics(ds[1, 0], ds[1, 1], ds[1, 2])
        ohm_inputs = kwargs.get("ohm_inputs")
        if ohm_inputs is None:
            return FieldSolveOutputs(
                phi=phi,
                apar=apar,
                bpar=bpar,
                epar=None,
                diagnostics=FieldSolveDiagnostics(
                    quasineutrality=qn_diag,
                    ampere=amp_diag,
                    placement=placement,
                ),
            )
        guess_epar = _guess_or_zeros(initial_guess.epar, ohm_inputs.b_ohm)
        epar, ods = _call_ohm(ohm_inputs.lambda_ohm, ohm_inputs.b_ohm, guess_epar)
        return FieldSolveOutputs(
            phi=phi,
            apar=apar,
            bpar=bpar,
            epar=epar,
            diagnostics=FieldSolveDiagnostics(
                quasineutrality=qn_diag,
                ampere=amp_diag,
                ohm=EquationSolveDiagnostics(ods[0], ods[1], ods[2]),
                placement=placement,
            ),
        )

    # Keep registration alive as long as runner lives.
    run._hypre_registration = reg  # type: ignore[attr-defined]
    return run


def build_jitted_hypre_ohm_solve_runner(
    static: Any,
    caches: Any,
    policy: FieldSolvePolicy,
    *,
    hypre_policy: HyprePolicy | None = None,
):
    """Build a model-specialized HYPRE XLA FFI runner for Ohm-only solves."""
    resolved_hypre = resolve_execution_policies().hypre if hypre_policy is None else hypre_policy
    reg, mode = _register_local_model(static, caches, policy, resolved_hypre)
    model_id = int(reg.model_id)
    ohm_target = _ffi_target_name("genejax_hypre_solve_ohm", mode)

    def run(ohm_inputs: OhmInputs, initial_guess: Any = None):
        lam_ohm = jnp.asarray(ohm_inputs.lambda_ohm, dtype=jnp.float64)
        b_ohm = jnp.asarray(ohm_inputs.b_ohm, dtype=jnp.float64)
        guess_epar = _guess_or_zeros(initial_guess, b_ohm)
        out_types = (
            jax.ShapeDtypeStruct(guess_epar.shape, jnp.float64),
            jax.ShapeDtypeStruct((3,), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            ohm_target,
            out_types,
            input_layouts=(_c_layout(2),) * 3,
            output_layouts=(_c_layout(2), _c_layout(1)),
        )
        epar, ds = call(lam_ohm, b_ohm, guess_epar, model_id=np.int64(model_id))
        return epar, EquationSolveDiagnostics(ds[0], ds[1], ds[2])

    run._hypre_registration = reg  # type: ignore[attr-defined]
    return run


def solve_field_operator_hypre(
    co: Any,
    xi: Any,
    lam: Any,
    rhs: Any,
    static: Any,
    *,
    x0: Any = None,
    tol: float = 1.0e-10,
    atol: float = 1.0e-22,
    maxiter: int = 100,
    hypre_policy: HyprePolicy | None = None,
):
    """Solve a batched general 5-point elliptic system via HYPRE XLA FFI (e.g. MMS)."""
    resolved_hypre = resolve_execution_policies().hypre if hypre_policy is None else hypre_policy
    solve_policy = FieldSolvePolicy(tol=float(tol), atol=float(atol), maxiter=int(maxiter))

    co_arr = jnp.asarray(co, dtype=jnp.float64)
    xi_arr = jnp.asarray(xi, dtype=jnp.float64)
    lam_arr = jnp.asarray(lam, dtype=jnp.float64)
    rhs_arr = jnp.asarray(rhs, dtype=jnp.float64)
    if co_arr.ndim == 1:
        co_arr = co_arr[None, :]
    if lam_arr.ndim == 1:
        lam_arr = jnp.broadcast_to(lam_arr[None, :], (co_arr.shape[0], lam_arr.shape[0]))
    if rhs_arr.ndim == 1:
        rhs_arr = rhs_arr[None, :]
    guess_arr = _guess_or_zeros(x0, rhs_arr)
    if guess_arr.ndim == 1:
        guess_arr = guess_arr[None, :]

    reg, mode = _register_local_model(
        static, None, solve_policy, resolved_hypre, xi_override=np.asarray(xi_arr, dtype=np.float64),
    )
    target = _ffi_target_name("genejax_hypre_solve_general", mode)
    out_types = (
        jax.ShapeDtypeStruct(guess_arr.shape, jnp.float64),
        jax.ShapeDtypeStruct((3,), jnp.float64),
    )
    call = jax.ffi.ffi_call(
        target,
        out_types,
        input_layouts=(_c_layout(2), _c_layout(1), _c_layout(2), _c_layout(2), _c_layout(2)),
        output_layouts=(_c_layout(2), _c_layout(1)),
    )
    sol, ds = call(co_arr, xi_arr, lam_arr, rhs_arr, guess_arr, model_id=np.int64(reg.model_id))
    return sol, {
        "max_residual_norm": ds[0],
        "max_relative_residual": ds[1],
        "iterations": ds[2],
    }


class HypreRZFieldOwner:
    """Distributed MPI RZ HYPRE field owner matching ``RZFieldOwner``'s exact contract.

    Each ``(phi, mu, species)`` lane forms an independent MPI communicator across
    its ``rz_partitions`` devices via ``MPI_Comm_split``, solving the distributed
    ``HYPRE_ParCSRMatrix`` system directly across GPUs in parallel.
    """

    def __init__(
        self,
        model: Any,
        layout: Any,
        *,
        hypre_policy: HyprePolicy | None = None,
    ) -> None:
        self.model = model
        self.layout = layout
        self.policy = model.policies["field"]["policy"]
        if self.policy.bpar_mode not in {"source", "zero"}:
            raise ValueError(f"unsupported RZ Bpar mode: {self.policy.bpar_mode}")
        resolved_hypre = (
            resolve_execution_policies(model=model).hypre
            if hypre_policy is None
            else hypre_policy
        )
        self.hypre_policy = resolved_hypre
        self.velocity_axes = ("mu", "species")
        self.lanes = int(layout.mesh.shape["mu"]) * int(layout.mesh.shape["species"])

        lib, mode = _ensure_runtime_mode(resolved_hypre)
        self._mode = mode
        self._reg = self._register_rz_model(lib, mode, model, layout, resolved_hypre)
        self._model_id = int(self._reg.model_id)
        self._maxwell_target = _ffi_target_name("genejax_hypre_solve_maxwell", mode)
        self._ohm_target = _ffi_target_name("genejax_hypre_solve_ohm", mode)

        f, u = layout.field_spec, layout.unique_field_spec
        self.maxwell = self._lift(self._maxwell, (u,) * 4 + (f,) * 2, (f, f, f, P()))
        self.ohm = self._lift(self._ohm, (u, u, f), (f, P()))

    def _register_rz_model(
        self, lib: ct.CDLL, mode: str, model: Any, layout: Any, hypre_policy: HyprePolicy,
    ) -> _RegisteredModel:
        model_id = next(_MODEL_COUNTER)
        mesh_devices = layout.mesh.devices  # shape (phi, rz, mu, species)
        phi_p, rz_p, mu_p, sp_p = mesh_devices.shape
        rz_plan = layout.rz_plan
        rz_groups = tuple(np.asarray(g, dtype=np.int32) for g in rz_plan.groups)
        owned_ids = np.asarray(rz_plan.distribution.owned_ids, dtype=np.int32)
        owned_valid = np.asarray(rz_plan.distribution.owned_valid, dtype=bool)
        width = int(rz_plan.distribution.width)

        # Map each JAX device id -> (rz_rank, rz_color).
        dev_coord: dict[int, tuple[int, int]] = {}
        for ip in range(phi_p):
            for ir in range(rz_p):
                for im in range(mu_p):
                    for isp in range(sp_p):
                        dev = mesh_devices[ip, ir, im, isp]
                        color = (ip * mu_p + im) * sp_p + isp
                        dev_coord[int(dev.id)] = (ir, color)

        err_buf = ct.create_string_buffer(256)
        if mode == "gpu_ipc":
            local_devs = jax.local_devices()
            n = _NUM_IPC_WORKERS
            if len(local_devs) != n:
                raise RuntimeError(f"Expected {n} local GPUs for IPC RZ registration, got {len(local_devs)}")
            bufs = []
            for dev in local_devs:
                ir, color = dev_coord.get(int(dev.id), (0, -1))
                blob = _pack_model_blob(
                    model_id,
                    model.field_static,
                    model.field_caches,
                    self.policy,
                    hypre_policy,
                    rz_groups=rz_groups,
                    rz_rank=ir,
                    rz_color=color,
                    owned_ids=owned_ids,
                    owned_valid=owned_valid,
                    width=width,
                )
                bufs.append(ct.create_string_buffer(blob, len(blob)))
            ptrs = (ct.c_void_p * n)(*[ct.addressof(b) for b in bufs])
            sizes = (ct.c_size_t * n)(*[len(b) for b in bufs])
            rc = lib.genejax_hypre_register_ipc_model(n, ptrs, sizes, err_buf, len(err_buf))
        else:
            dev = jax.local_devices()[0]
            ir, color = dev_coord[int(dev.id)]
            blob = _pack_model_blob(
                model_id,
                model.field_static,
                model.field_caches,
                self.policy,
                hypre_policy,
                rz_groups=rz_groups,
                rz_rank=ir,
                rz_color=color,
                owned_ids=owned_ids,
                owned_valid=owned_valid,
                width=width,
            )
            use_gpu = 1 if mode == "gpu_direct" else 0
            buf = ct.create_string_buffer(blob, len(blob))
            rc = lib.genejax_hypre_register_direct_model(
                use_gpu, ct.addressof(buf), len(blob), err_buf, len(err_buf),
            )
        if rc != 0:
            raise RuntimeError(f"HYPRE distributed RZ registration failed: {err_buf.value.decode()}")
        return _RegisteredModel(model_id, mode, lib)

    def _lift(self, fn, inputs, outputs):
        return jax.jit(
            shard_map(fn, mesh=self.layout.mesh, in_specs=inputs, out_specs=outputs, check_rep=False)
        )

    def _guess(self, value):
        count = value.shape[0] // self.lanes
        lane = jax.lax.axis_index("mu") * self.layout.mesh.shape["species"] + jax.lax.axis_index("species")
        return jax.lax.dynamic_slice_in_dim(value, lane * count, count)

    def _assembly_source(self, value):
        packed = jax.lax.all_gather(value, "rz", axis=1, tiled=True)
        return packed[:, jnp.asarray(self.layout.rz_plan.global_to_packed)]

    def _replicate(self, value):
        return jax.lax.all_gather(value, self.velocity_axes, axis=0, tiled=True)

    def _diagnostics(self, value):
        return jax.lax.pmax(jax.lax.optimization_barrier(value), ("phi", *self.velocity_axes))

    def _maxwell(self, co, qn, amp, bpar, guess_phi, guess_apar):
        co_g, qn_g, amp_g = map(self._assembly_source, (co, qn, amp))
        gp = self._guess(guess_phi)
        ga = self._guess(guess_apar)
        out_types = (
            jax.ShapeDtypeStruct(gp.shape, jnp.float64),
            jax.ShapeDtypeStruct(ga.shape, jnp.float64),
            jax.ShapeDtypeStruct((2, 3), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            self._maxwell_target,
            out_types,
            input_layouts=(_c_layout(2),) * 5,
            output_layouts=(_c_layout(2), _c_layout(2), _c_layout(2)),
        )
        phi_loc, apar_loc, diag = call(
            co_g, qn_g, amp_g, gp, ga, model_id=np.int64(self._model_id),
        )
        bpar_out = bpar if self.policy.bpar_mode == "source" else jnp.zeros_like(bpar)
        return (
            self._replicate(phi_loc),
            self._replicate(apar_loc),
            self._replicate(bpar_out),
            self._diagnostics(diag),
        )

    def _ohm(self, lam, source, guess):
        lam_g, src_g = map(self._assembly_source, (lam, source))
        ge = self._guess(guess)
        out_types = (
            jax.ShapeDtypeStruct(ge.shape, jnp.float64),
            jax.ShapeDtypeStruct((3,), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            self._ohm_target,
            out_types,
            input_layouts=(_c_layout(2),) * 3,
            output_layouts=(_c_layout(2), _c_layout(1)),
        )
        epar_loc, diag = call(lam_g, src_g, ge, model_id=np.int64(self._model_id))
        return self._replicate(epar_loc), self._diagnostics(diag)


def hypre_available(hypre_policy: HyprePolicy | None = None) -> bool:
    """Return True if HYPRE headers, library, and MPI are discoverable."""
    resolved = resolve_execution_policies().hypre if hypre_policy is None else hypre_policy
    try:
        _discover_hypre_and_mpi(resolved)
        return True
    except Exception:
        return False


def _model_hypre_field_solver_factory(static_model: Any):
    policy = static_model.policies["field"]["policy"]
    hypre_policy = resolve_execution_policies(model=static_model).hypre
    return build_jitted_hypre_field_stage_runner(
        static_model.field_static,
        static_model.field_caches,
        policy,
        hypre_policy=hypre_policy,
    )


from genejax.field_solver.runtime import register_field_solver_factory  # noqa: E402

register_field_solver_factory("hypre", _model_hypre_field_solver_factory)
register_field_solver_backend(
    solve_maxwell=build_jitted_hypre_field_stage_runner,
    solve_ohm=build_jitted_hypre_ohm_solve_runner,
    solve_operator=solve_field_operator_hypre,
)
