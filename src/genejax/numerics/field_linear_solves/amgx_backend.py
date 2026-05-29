"""Helpers for solving CSR systems with pyamgx on a JAX GPU device."""

from __future__ import annotations

import atexit
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


_PYAMGX: Any | None = None
_AMGX_INITIALIZED = False


def default_amgx_config_path() -> Path | None:
    path = Path(__file__).resolve().parents[2] / "amgx_config.json"
    return path if path.is_file() else None


def default_amgx_config(*, tolerance: float, maxiter: int) -> dict[str, Any]:
    """Return a conservative built-in AMGX configuration."""
    return {
        "config_version": 2,
        "determinism_flag": 1,
        "exception_handling": 1,
        "solver": {
            "monitor_residual": 1,
            "solver": "BICGSTAB",
            "convergence": "RELATIVE_INI_CORE",
            "tolerance": float(tolerance),
            "max_iters": int(maxiter),
            "preconditioner": {
                "solver": "NOSOLVER",
            },
        },
    }


def shutdown_amgx() -> None:
    global _AMGX_INITIALIZED
    if _AMGX_INITIALIZED and _PYAMGX is not None:
        try:
            _PYAMGX.finalize()
        finally:
            _AMGX_INITIALIZED = False


def _require_pyamgx():
    global _PYAMGX, _AMGX_INITIALIZED
    if _PYAMGX is None:
        try:
            import pyamgx  # type: ignore
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("The gpu-amgx backend requires pyamgx to be installed.") from exc
        _PYAMGX = pyamgx
    if not _AMGX_INITIALIZED:
        _PYAMGX.initialize()
        _AMGX_INITIALIZED = True
    return _PYAMGX


atexit.register(shutdown_amgx)


def _jax_ptr(array: Any) -> int:
    """Return the raw device pointer for a single-device JAX array."""
    return int(array.addressable_data(0).unsafe_buffer_pointer())


def _read_solver_attr(solver: Any, name: str) -> Any:
    value = getattr(solver, name, None)
    if callable(value):
        return value()
    return value


def _amgx_value_dtypes(mode: str) -> tuple[type[np.float32] | type[np.float64], str]:
    precision = str(mode)[:1].lower()
    if precision == "d":
        return np.float64, "float64"
    if precision == "f":
        return np.float32, "float32"
    raise ValueError(f"Unsupported AMGX mode {mode!r}: expected leading precision code 'd' or 'f'.")


def _resolve_jax_context(mode: str, device_index: int):
    try:
        import jax
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("The gpu-amgx backend requires JAX with GPU support.") from exc

    np_value_dtype, jnp_dtype_name = _amgx_value_dtypes(mode)
    if jnp_dtype_name == "float64" and not jax.config.x64_enabled:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    gpu_devices = jax.devices("gpu")
    if not gpu_devices:
        raise RuntimeError(f"No JAX GPU device found. Visible JAX devices: {jax.devices()!r}")
    if device_index < 0 or device_index >= len(gpu_devices):
        raise ValueError(f"device_index={device_index} is out of range for {len(gpu_devices)} GPU devices.")
    gpu = gpu_devices[device_index]
    return jax, jnp, np_value_dtype, getattr(jnp, jnp_dtype_name), gpu


class AmgxSession:
    """Reusable AMGX matrix/vector/solver session for one matrix family."""

    def __init__(
        self,
        *,
        tolerance: float = 1.0e-8,
        maxiter: int = 400,
        mode: str = "dDDI",
        device_index: int = 0,
        config_dict: dict[str, Any] | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.mode = str(mode)
        self.device_index = int(device_index)
        self.jax, self.jnp, self.np_value_dtype, self.jnp_value_dtype, self.gpu = _resolve_jax_context(
            self.mode, self.device_index
        )
        self.expected_device_dtype = np.dtype(self.np_value_dtype).name
        self.pyamgx = _require_pyamgx()
        self.config_path = Path(config_path).resolve() if config_path is not None else default_amgx_config_path()
        self.config_source = None
        self.cfg = None
        self.rsc = None
        self.matrix = None
        self.rhs_vec = None
        self.sol_vec = None
        self.solver = None
        self._matrix_signature: tuple[Any, ...] | None = None
        self._matrix_host: sparse.csr_matrix | None = None
        self._n: int | None = None
        self._create_handles(tolerance=tolerance, maxiter=maxiter, config_dict=config_dict)

    def _create_handles(self, *, tolerance: float, maxiter: int, config_dict: dict[str, Any] | None) -> None:
        if self.config_path is not None:
            self.cfg = self.pyamgx.Config().create_from_file(str(self.config_path))
            self.config_source = str(self.config_path)
        else:
            self.cfg = self.pyamgx.Config().create_from_dict(
                default_amgx_config(tolerance=tolerance, maxiter=maxiter)
                if config_dict is None else config_dict
            )
            self.config_source = "builtin-bicgstab-noprec"
        self.rsc = self.pyamgx.Resources().create_simple(self.cfg)
        self.matrix = self.pyamgx.Matrix().create(self.rsc, mode=self.mode)
        self.rhs_vec = self.pyamgx.Vector().create(self.rsc, mode=self.mode)
        self.sol_vec = self.pyamgx.Vector().create(self.rsc, mode=self.mode)
        self.solver = self.pyamgx.Solver().create(self.rsc, self.cfg, mode=self.mode)

    def close(self) -> None:
        if self.solver is not None:
            self.solver.destroy()
            self.solver = None
        if self.sol_vec is not None:
            self.sol_vec.destroy()
            self.sol_vec = None
        if self.rhs_vec is not None:
            self.rhs_vec.destroy()
            self.rhs_vec = None
        if self.matrix is not None:
            self.matrix.destroy()
            self.matrix = None
        if self.rsc is not None:
            self.rsc.destroy()
            self.rsc = None
        if self.cfg is not None:
            self.cfg.destroy()
            self.cfg = None

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def _matrix_sig(self, A: sparse.csr_matrix) -> tuple[Any, ...]:
        return (
            tuple(int(v) for v in A.shape),
            int(A.nnz),
            hash(np.asarray(A.indptr, dtype=np.int32).tobytes()),
            hash(np.asarray(A.indices, dtype=np.int32).tobytes()),
        )

    def _copy_matrix_to_device(self, A_csr: sparse.csr_matrix):
        indptr = np.asarray(A_csr.indptr, dtype=np.int32)
        indices = np.asarray(A_csr.indices, dtype=np.int32)
        data = np.asarray(A_csr.data, dtype=self.np_value_dtype)
        t0 = time.perf_counter()
        with self.jax.default_device(self.gpu):
            indptr_dev = self.jnp.asarray(indptr, dtype=self.jnp.int32)
            indices_dev = self.jnp.asarray(indices, dtype=self.jnp.int32)
            data_dev = self.jnp.asarray(data, dtype=self.jnp_value_dtype)
        for arr in (indptr_dev, indices_dev, data_dev):
            arr.block_until_ready()
        actual_device_dtype = np.dtype(data_dev.dtype).name
        if actual_device_dtype != self.expected_device_dtype:
            raise RuntimeError(
                f"AMGX mode {self.mode!r} requires {self.expected_device_dtype} device buffers, "
                f"but JAX created {actual_device_dtype}."
            )
        return indptr_dev, indices_dev, data_dev, time.perf_counter() - t0

    def _copy_vector_to_device(self, values: np.ndarray):
        arr = np.asarray(values, dtype=self.np_value_dtype)
        t0 = time.perf_counter()
        with self.jax.default_device(self.gpu):
            arr_dev = self.jnp.asarray(arr, dtype=self.jnp_value_dtype)
        arr_dev.block_until_ready()
        actual_device_dtype = np.dtype(arr_dev.dtype).name
        if actual_device_dtype != self.expected_device_dtype:
            raise RuntimeError(
                f"AMGX mode {self.mode!r} requires {self.expected_device_dtype} device buffers, "
                f"but JAX created {actual_device_dtype}."
            )
        return arr, arr_dev, time.perf_counter() - t0

    def bind_matrix(self, A: sparse.csr_matrix, *, reuse_structure: bool = True) -> dict[str, float | int | str]:
        A_csr = sparse.csr_matrix(A, copy=False).tocsr()
        if A_csr.shape[0] != A_csr.shape[1]:
            raise ValueError(f"AMGX requires a square matrix, got shape={A_csr.shape}.")
        signature = self._matrix_sig(A_csr)
        indptr_dev, indices_dev, data_dev, host_to_device_s = self._copy_matrix_to_device(A_csr)
        upload_t0 = time.perf_counter()
        if reuse_structure and self._matrix_signature == signature:
            self.matrix.replace_coefficients_raw(_jax_ptr(data_dev))
        else:
            self.matrix.upload_raw(
                row_ptrs_addr=_jax_ptr(indptr_dev),
                col_indices_addr=_jax_ptr(indices_dev),
                data_addr=_jax_ptr(data_dev),
                nrows=int(A_csr.shape[0]),
                nnz=int(A_csr.nnz),
                block_dims=[1, 1],
                shape=A_csr.shape,
            )
            self._matrix_signature = signature
            self._n = int(A_csr.shape[0])
        upload_s = time.perf_counter() - upload_t0
        setup_t0 = time.perf_counter()
        self.solver.setup(self.matrix)
        setup_s = time.perf_counter() - setup_t0
        self._matrix_host = A_csr
        return {
            "backend": "gpu-amgx",
            "amgx_mode": self.mode,
            "amgx_config": self.config_source or "unknown",
            "device_index": self.device_index,
            "host_to_device_time_s": float(host_to_device_s),
            "amgx_upload_time_s": float(upload_s),
            "amgx_setup_time_s": float(setup_s),
            "value_dtype": self.expected_device_dtype,
        }

    def solve_bound(self, b: np.ndarray, *, x0: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, float | int | str]]:
        if self._matrix_host is None or self._n is None:
            raise RuntimeError("AMGX session has no bound matrix. Call bind_matrix(...) first.")
        rhs = np.asarray(b, dtype=self.np_value_dtype)
        if rhs.shape != (self._n,):
            raise ValueError(f"RHS shape {rhs.shape} does not match matrix dimension {self._n}.")
        guess = np.zeros(self._n, dtype=self.np_value_dtype) if x0 is None else np.asarray(x0, dtype=self.np_value_dtype)
        if guess.shape != (self._n,):
            raise ValueError(f"Initial guess shape {guess.shape} does not match matrix dimension {self._n}.")
        rhs_host, rhs_dev, rhs_copy_s = self._copy_vector_to_device(rhs)
        _, guess_dev, guess_copy_s = self._copy_vector_to_device(guess)
        upload_t0 = time.perf_counter()
        self.rhs_vec.upload_raw(_jax_ptr(rhs_dev), self._n)
        self.sol_vec.upload_raw(_jax_ptr(guess_dev), self._n)
        upload_s = time.perf_counter() - upload_t0
        solve_t0 = time.perf_counter()
        self.solver.solve(self.rhs_vec, self.sol_vec)
        solve_s = time.perf_counter() - solve_t0
        solution = np.empty(self._n, dtype=self.np_value_dtype)
        self.sol_vec.download(solution)
        relres = float(np.linalg.norm(rhs_host - self._matrix_host @ solution) / max(np.linalg.norm(rhs_host), 1.0e-30))
        iterations = _read_solver_attr(self.solver, "iterations_number")
        status = _read_solver_attr(self.solver, "status")
        stats: dict[str, float | int | str] = {
            "backend": "gpu-amgx",
            "amgx_mode": self.mode,
            "amgx_config": self.config_source or "unknown",
            "device_index": self.device_index,
            "host_to_device_time_s": float(rhs_copy_s + guess_copy_s),
            "amgx_upload_time_s": float(upload_s),
            "amgx_setup_time_s": 0.0,
            "solve_time_s": float(solve_s),
            "relative_residual": relres,
            "value_dtype": self.expected_device_dtype,
        }
        if iterations is not None:
            stats["iterations"] = int(iterations)
        if status is not None:
            stats["info"] = int(status) if isinstance(status, (int, np.integer)) else str(status)
        return solution, stats

    def solve_system(
        self,
        A: sparse.csr_matrix,
        b: np.ndarray,
        *,
        x0: np.ndarray | None = None,
        reuse_structure: bool = True,
    ) -> tuple[np.ndarray, dict[str, float | int | str]]:
        bind_stats = self.bind_matrix(A, reuse_structure=reuse_structure)
        solution, solve_stats = self.solve_bound(b, x0=x0)
        merged = dict(bind_stats)
        merged.update({
            "host_to_device_time_s": float(bind_stats["host_to_device_time_s"]) + float(solve_stats["host_to_device_time_s"]),
            "amgx_upload_time_s": float(bind_stats["amgx_upload_time_s"]) + float(solve_stats["amgx_upload_time_s"]),
            "amgx_setup_time_s": float(bind_stats["amgx_setup_time_s"]),
            "solve_time_s": float(solve_stats["solve_time_s"]),
            "relative_residual": float(solve_stats["relative_residual"]),
            "value_dtype": solve_stats["value_dtype"],
        })
        if "iterations" in solve_stats:
            merged["iterations"] = solve_stats["iterations"]
        if "info" in solve_stats:
            merged["info"] = solve_stats["info"]
        return solution, merged


def solve_csr_with_amgx(
    A: sparse.csr_matrix,
    b: np.ndarray,
    *,
    x0: np.ndarray | None = None,
    tolerance: float = 1.0e-8,
    maxiter: int = 400,
    mode: str = "dDDI",
    device_index: int = 0,
    config_dict: dict[str, Any] | None = None,
    config_path: Path | None = None,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Solve one CSR system with a short-lived AMGX session."""
    session = AmgxSession(
        tolerance=tolerance,
        maxiter=maxiter,
        mode=mode,
        device_index=device_index,
        config_dict=config_dict,
        config_path=config_path,
    )
    try:
        return session.solve_system(A, b, x0=x0, reuse_structure=True)
    finally:
        session.close()
