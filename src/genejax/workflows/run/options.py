"""Shared runtime option helpers for GeneJAX workflow entry points."""

from __future__ import annotations

import os
from pathlib import Path

_DEFAULT_SPLINE_BACKEND = "parallax-numpy"
_DEFAULT_RK4_SUBSTEPS = 1
_DEFAULT_GMG_PRECONDITIONER_PRECISION = "fp32"
_DEFAULT_FIELD_SOLVE_DISTRIBUTION = "owner_broadcast"


def configure_jax_platform_env_from_gpu_offload(run) -> str:
    if not bool(run.gpu_offload.use_gpu_offload):
        return "cpu-or-default"
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    return "cuda"


def configure_jax_backend_from_gpu_offload(run) -> str:
    platform_hint = configure_jax_platform_env_from_gpu_offload(run)
    if platform_hint != "cuda":
        return platform_hint
    try:
        import jax
    except Exception as exc:  # pragma: no cover - depends on local installation
        raise SystemExit(
            "params_gpu_offload.use_gpu_offload=.true. requires JAX with CUDA support, "
            f"but importing jax failed: {exc}"
        ) from exc

    try:
        backend = str(jax.default_backend())
        devices = tuple(jax.devices())
    except Exception as exc:  # pragma: no cover - depends on local installation
        raise SystemExit(
            "params_gpu_offload.use_gpu_offload=.true. requested CUDA, but JAX could not initialize "
            f"a GPU backend. Install CUDA JAX, for example: pip install -U 'jax[cuda12]'. Original error: {exc}"
        ) from exc

    platforms = {backend, *(str(getattr(device, "platform", "")) for device in devices)}
    if platforms.isdisjoint({"cuda", "gpu"}):
        raise SystemExit(
            "params_gpu_offload.use_gpu_offload=.true. but no JAX CUDA/GPU device is available. "
            f"Observed backend={backend!r}, devices={[str(device) for device in devices]!r}. "
            "Install CUDA JAX, for example: pip install -U 'jax[cuda12]', or set use_gpu_offload=.false."
        )
    return backend


def resolve_runtime_sharding_from_params(args_or_params_path, params_path: Path | None = None):
    from genejax.jax.sharding import RuntimeShardingConfig
    from genejax.workflows.build_restart.sharded import read_parallelization_config

    if params_path is None:
        params_path = Path(args_or_params_path)
    else:
        params_path = Path(params_path)
    parallel = read_parallelization_config(params_path)
    config = RuntimeShardingConfig.from_parallelization(parallel)
    try:
        config.require_supported_runtime()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if int(config.phi) <= 0:
        raise SystemExit(f"params_parallelization.n_procs_phi must be positive; got {config.phi}")
    return config


def spline_backend(args) -> str:
    return str(getattr(args, "spline_backend", _DEFAULT_SPLINE_BACKEND))


def rk4_substeps(args) -> int:
    return int(getattr(args, "rk4_substeps", _DEFAULT_RK4_SUBSTEPS))


def gmg_preconditioner_precision(args) -> str:
    return str(getattr(args, "gmg_preconditioner_precision", _DEFAULT_GMG_PRECONDITIONER_PRECISION))


def field_solve_distribution(args) -> str:
    return str(getattr(args, "field_solve_distribution", _DEFAULT_FIELD_SOLVE_DISTRIBUTION))


def iterative_atol(run, iterative_tol: float) -> float:
    return float(iterative_tol) * float(run.field_solve.restol_zero)

