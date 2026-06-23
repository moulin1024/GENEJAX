"""Run-request parsing and validation for production workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from genejax_refactor.field_solver.predictor import FieldRecyclePredictorConfig
from genejax_refactor.field_solver.stage import GMGPolicy
from genejax_refactor.io.params import read_run_config
from genejax_refactor.io.state import RunConfig


@dataclass(frozen=True)
class RunPaths:
    """Resolved filesystem inputs and outputs for one run."""

    params: Path
    mesh: Path
    equilibrium: Path
    output_dir: Path


@dataclass(frozen=True)
class RunRequest:
    """Validated run intent for the current GeneJAX-compatible path."""

    paths: RunPaths
    run: RunConfig
    field_solver: str = "gmg"
    iterative_tol: float = 1.0e-8
    iterative_atol: float | None = None
    iterative_maxiter: int | None = None
    gmg_preconditioner_precision: str = "fp32"
    field_recycle_rank: int | None = None
    quasineutrality_recycle_rank: int = 0
    ampere_recycle_rank: int = 0
    ohm_recycle_rank: int = 0
    field_solve_distribution: str = "owner_broadcast"
    sharding: str = "single"
    distributed_backend: str = "local"
    jax_mode: str = "single_host"
    jax_process_count: str | int = "auto"
    jax_coordinator_address: str | None = None
    output_distribution: str = "auto"
    restart_dir: Path | None = None
    time_scheme: str = "rk4"

    @property
    def n_timesteps(self) -> int:
        return int(self.run.time_loop.n_timesteps)

    @property
    def dt(self) -> float:
        return float(self.run.time_loop.dt)

    @classmethod
    def from_paths(
        cls,
        params: Path,
        *,
        mesh: Path | None = None,
        equilibrium: Path | None = None,
        output_dir: Path | None = None,
        field_solver: str = "gmg",
        iterative_tol: float = 1.0e-8,
        iterative_atol: float | None = None,
        iterative_maxiter: int | None = None,
        gmg_preconditioner_precision: str = "fp32",
        field_recycle_rank: int | None = None,
        quasineutrality_recycle_rank: int = 0,
        ampere_recycle_rank: int = 0,
        ohm_recycle_rank: int = 0,
        field_solve_distribution: str = "owner_broadcast",
        sharding: str = "single",
        distributed_backend: str = "local",
        jax_mode: str = "single_host",
        jax_process_count: str | int = "auto",
        jax_coordinator_address: str | None = None,
        output_distribution: str = "auto",
        restart_dir: Path | None = None,
        time_scheme: str = "rk4",
    ) -> RunRequest:
        params = Path(params)
        run = read_run_config(params)
        paths = RunPaths(
            params=params,
            mesh=Path(mesh) if mesh is not None else params.parent / "mesh.nc",
            equilibrium=_resolve_equilibrium(equilibrium, params, run),
            output_dir=Path(output_dir) if output_dir is not None else params.parent / "genejax_refactor_run",
        )
        restart = Path(restart_dir) if restart_dir is not None else None
        qn_rank = int(field_recycle_rank) if field_recycle_rank is not None else int(quasineutrality_recycle_rank)
        ampere_rank = int(field_recycle_rank) if field_recycle_rank is not None else int(ampere_recycle_rank)
        _validate_request(
            run,
            field_solver,
            iterative_tol=iterative_tol,
            iterative_atol=iterative_atol,
            iterative_maxiter=iterative_maxiter,
            gmg_preconditioner_precision=gmg_preconditioner_precision,
            field_recycle_rank=field_recycle_rank,
            quasineutrality_recycle_rank=qn_rank,
            ampere_recycle_rank=ampere_rank,
            ohm_recycle_rank=ohm_recycle_rank,
            field_solve_distribution=field_solve_distribution,
            sharding=sharding,
            distributed_backend=distributed_backend,
            jax_mode=jax_mode,
            jax_process_count=jax_process_count,
            jax_coordinator_address=jax_coordinator_address,
            output_distribution=output_distribution,
            restart_dir=restart,
            time_scheme=time_scheme,
        )
        return cls(
            paths=paths,
            run=run,
            field_solver=_normalize_field_solver(field_solver),
            iterative_tol=float(iterative_tol),
            iterative_atol=None if iterative_atol is None else float(iterative_atol),
            iterative_maxiter=None if iterative_maxiter is None else int(iterative_maxiter),
            gmg_preconditioner_precision=str(gmg_preconditioner_precision),
            field_recycle_rank=None if field_recycle_rank is None else int(field_recycle_rank),
            quasineutrality_recycle_rank=int(qn_rank),
            ampere_recycle_rank=int(ampere_rank),
            ohm_recycle_rank=int(ohm_recycle_rank),
            field_solve_distribution=str(field_solve_distribution),
            sharding=_normalize_sharding(sharding),
            distributed_backend=_normalize_distributed_backend(distributed_backend),
            jax_mode=_normalize_jax_mode(jax_mode),
            jax_process_count=_normalize_jax_process_count(jax_process_count),
            jax_coordinator_address=jax_coordinator_address,
            output_distribution=_normalize_output_distribution(output_distribution),
            restart_dir=restart,
            time_scheme=_normalize_time_scheme(time_scheme),
        )


def is_axis_sharded_request(request: RunRequest) -> bool:
    """Return whether the request uses a distribution-axis layout."""

    return request.sharding in {"phi", "v_parallel", "mu", "species"}


def field_policy_for_request(request: RunRequest) -> dict[str, Any]:
    """Return the field-solver policy dictionary for a run request."""

    solver = request.field_solver
    maxiter = request.iterative_maxiter
    if maxiter is None:
        maxiter = effective_gmg_maxiter(request)
    policy = GMGPolicy(
        tol=float(request.iterative_tol),
        maxiter=int(maxiter),
        atol=float(
            float(request.iterative_tol) * float(request.run.field_solve.restol_zero)
            if request.iterative_atol is None
            else request.iterative_atol
        ),
        bpar_mode="source" if bool(request.run.gyrokinetic_system.with_bpar) else "zero",
        preconditioner_precision=request.gmg_preconditioner_precision,
    )
    return {
        "solver": solver,
        "policy": policy,
        "levels": int(request.run.mesh.n_levels),
        "gmg_preconditioner_precision": request.gmg_preconditioner_precision,
        "recycle_predictor": FieldRecyclePredictorConfig(
            quasineutrality_rank=int(request.quasineutrality_recycle_rank),
            ampere_rank=int(request.ampere_recycle_rank),
            ohm_rank=int(request.ohm_recycle_rank),
        ),
        "field_solve_distribution": request.field_solve_distribution,
    }


def effective_gmg_maxiter(request: RunRequest) -> int:
    """Return the request's effective GMG max iteration count."""

    return int(request.run.field_solve.maxiter)


def _resolve_equilibrium(equilibrium: Path | None, params: Path, run: RunConfig) -> Path:
    if equilibrium is not None:
        return Path(equilibrium)
    path = Path(run.numerical_equilibrium.path_to_netcdf)
    if not path.is_absolute():
        path = params.parent / path
    if path.is_dir() and run.numerical_equilibrium.equilibrium_case:
        path = path / f"{run.numerical_equilibrium.equilibrium_case}.nc"
    if path.suffix == "" and run.numerical_equilibrium.equilibrium_case and not path.exists():
        path = path.with_suffix(".nc")
    return path


def _validate_request(
    run: RunConfig,
    field_solver: str,
    *,
    iterative_tol: float,
    iterative_atol: float | None,
    iterative_maxiter: int | None,
    gmg_preconditioner_precision: str,
    field_recycle_rank: int | None,
    quasineutrality_recycle_rank: int,
    ampere_recycle_rank: int,
    ohm_recycle_rank: int,
    field_solve_distribution: str,
    sharding: str,
    distributed_backend: str,
    jax_mode: str,
    jax_process_count: str | int,
    jax_coordinator_address: str | None,
    output_distribution: str,
    restart_dir: Path | None,
    time_scheme: str,
) -> None:
    if str(run.time_loop.time_stepping_scheme).lower() != "rk4":
        raise ValueError("genejax-refactor-run currently supports only rk4")
    if int(run.time_loop.n_timesteps) < 0:
        raise ValueError("n_timesteps must be non-negative")
    if _normalize_field_solver(field_solver) not in {"direct", "gmg"}:
        raise ValueError("genejax-refactor-run currently supports only --field-solver direct|gmg")
    normalized_time_scheme = _normalize_time_scheme(time_scheme)
    if normalized_time_scheme not in {"rk4", "rk4-3/8", "ab4"}:
        raise ValueError("time_scheme must be 'rk4', 'rk4-3/8', or 'ab4'")
    if normalized_time_scheme == "rk4-3/8" and _normalize_field_solver(field_solver) != "direct":
        raise NotImplementedError("rk4-3/8 currently supports only --field-solver direct")
    if float(iterative_tol) <= 0.0:
        raise ValueError("iterative_tol must be positive")
    if iterative_atol is not None and float(iterative_atol) <= 0.0:
        raise ValueError("iterative_atol must be positive")
    if iterative_maxiter is not None and int(iterative_maxiter) <= 0:
        raise ValueError("iterative_maxiter must be positive")
    if str(gmg_preconditioner_precision) not in {"fp32", "fp64"}:
        raise ValueError("gmg_preconditioner_precision must be 'fp32' or 'fp64'")
    if field_recycle_rank is not None and int(field_recycle_rank) < 0:
        raise ValueError("field_recycle_rank must be non-negative")
    if int(quasineutrality_recycle_rank) < 0:
        raise ValueError("quasineutrality_recycle_rank must be non-negative")
    if int(ampere_recycle_rank) < 0:
        raise ValueError("ampere_recycle_rank must be non-negative")
    if int(ohm_recycle_rank) < 0:
        raise ValueError("ohm_recycle_rank must be non-negative")
    if str(field_solve_distribution) not in {
        "owner_broadcast",
        "equation_split",
        "source_reduce",
        "distributed_solver",
    }:
        raise ValueError(
            "field_solve_distribution must be owner_broadcast, equation_split, source_reduce, "
            "or distributed_solver"
        )
    if str(field_solve_distribution) == "distributed_solver":
        raise NotImplementedError("distributed field solver is planned but not implemented")
    normalized_sharding = _normalize_sharding(sharding)
    if normalized_sharding not in {"single", "phi", "v_parallel", "mu", "species"}:
        raise NotImplementedError(
            "genejax_refactor run_case currently supports sharding='single'|'phi'|'vp'|'mu'|'sp'"
        )
    if normalized_time_scheme in {"ab4", "rk4-3/8"} and normalized_sharding != "single":
        raise NotImplementedError(f"{normalized_time_scheme} time scheme currently supports only sharding='single'")
    if _normalize_distributed_backend(distributed_backend) not in {"local", "jax"}:
        raise ValueError("distributed_backend must be 'local' or 'jax'")
    if _normalize_jax_mode(jax_mode) not in {"single_host", "distributed"}:
        raise ValueError("jax_mode must be 'single_host' or 'distributed'")
    _normalize_jax_process_count(jax_process_count)
    if normalized_sharding == "single" and _normalize_distributed_backend(distributed_backend) == "jax":
        raise ValueError("distributed_backend='jax' requires axis sharding")
    if _normalize_jax_mode(jax_mode) == "distributed" and _normalize_distributed_backend(distributed_backend) != "jax":
        raise ValueError("jax_mode='distributed' requires distributed_backend='jax'")
    if jax_coordinator_address is not None and _normalize_distributed_backend(distributed_backend) != "jax":
        raise ValueError("jax_coordinator_address requires distributed_backend='jax'")
    normalized_output = _normalize_output_distribution(output_distribution)
    if normalized_output not in {"auto", "sharded", "global"}:
        raise ValueError("output_distribution must be auto, sharded, or global")
    if _normalize_distributed_backend(distributed_backend) == "jax" and _normalize_jax_mode(jax_mode) == "distributed":
        if str(field_solve_distribution) != "source_reduce":
            raise ValueError("JAX distributed process-local v1 requires field_solve_distribution='source_reduce'")
        if normalized_output == "global":
            raise ValueError("JAX distributed process-local v1 does not support global distribution output")
    if bool(run.time_loop.start_from_checkpoint) and restart_dir is None:
        raise ValueError("start_from_checkpoint requires restart_dir")


def _normalize_field_solver(field_solver: str) -> str:
    value = str(field_solver).strip().lower()
    if value == "multigrid":
        return "gmg"
    return value


def _normalize_sharding(sharding: str) -> str:
    value = str(sharding).strip().lower()
    if value in {"single_process", "single-process", "none"}:
        return "single"
    if value in {"vp", "vparallel", "v-parallel", "v_parallel"}:
        return "v_parallel"
    if value in {"sp", "species"}:
        return "species"
    return value


def _normalize_distributed_backend(distributed_backend: str) -> str:
    return str(distributed_backend).strip().lower()


def _normalize_jax_mode(jax_mode: str) -> str:
    return str(jax_mode).strip().lower().replace("-", "_")


def _normalize_output_distribution(output_distribution: str) -> str:
    return str(output_distribution).strip().lower().replace("-", "_")


def _normalize_time_scheme(time_scheme: str) -> str:
    value = str(time_scheme).strip().lower().replace("_", "-")
    if value in {"rk4", "classical-rk4"}:
        return "rk4"
    if value in {"rk4-3/8", "rk4-38", "rk438", "three-eighths-rk4", "3/8-rk4"}:
        return "rk4-3/8"
    if value in {"ab4", "adams-bashforth-4", "adams-bashforth4"}:
        return "ab4"
    return value


def _normalize_jax_process_count(jax_process_count: str | int) -> str | int:
    if isinstance(jax_process_count, int):
        if jax_process_count <= 0:
            raise ValueError("jax_process_count must be positive or 'auto'")
        return jax_process_count
    value = str(jax_process_count).strip().lower()
    if value == "auto":
        return value
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("jax_process_count must be positive or 'auto'")
    return parsed
