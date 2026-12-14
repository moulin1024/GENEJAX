"""Run-request parsing and validation for production workflows."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from genejax.field_solver.stage import GMGPolicy
from genejax.io.params import read_run_config
from genejax.io.state import RunConfig
from genejax.model.policies import ExecutionPolicies, FieldPolicy, resolve_execution_policies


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
    iterative_tol: float = 1.0e-10
    iterative_atol: float | None = None
    iterative_maxiter: int | None = None
    gmg_preconditioner_precision: str = "fp32"
    field_solve_distribution: str = "owner_broadcast"
    sharding: str = "single"
    distributed_backend: str = "local"
    jax_mode: str = "single_host"
    jax_process_count: str | int = "auto"
    jax_coordinator_address: str | None = None
    output_distribution: str = "auto"
    restart_dir: Path | None = None
    profile: bool = False
    profile_warmup_steps: int = 3
    phi_partitions: int = 1
    species_partitions: int = 1
    mu_partitions: int = 1
    vp_partitions: int = 1
    rz_partitions: int = 1
    memory_mode: str = "auto"
    cache_endpoint_rhs: bool = False
    policies: ExecutionPolicies | None = None

    def __post_init__(self) -> None:
        if str(self.run.time_loop.time_stepping_scheme).lower() == "fe-lsrk54" and (
            self.memory_mode not in {"minimum", "bounded"} or self.cache_endpoint_rhs or self.profile
            or self.sharding not in {"single", "phi_species"}):
            raise ValueError("fe-lsrk54 requires unprofiled minimum memory or bounded memory, single/phi_species, and no generic RHS cache")
        if self.rz_partitions < 1 or self.rz_partitions & (self.rz_partitions - 1):
            raise ValueError("RZ partition count must be a positive power of two")
        if self.rz_partitions > 1 and (self.sharding != "phi_species" or self.memory_mode == "legacy"):
            raise ValueError("RZ partitions require bounded phi_species execution")
        if self.vp_partitions < 1:
            raise ValueError("vp partition count must be positive")
        if self.vp_partitions > 1 and (self.sharding != "phi_species" or self.memory_mode == "legacy"):
            raise ValueError("vp partitions require bounded phi_species execution")
        if self.memory_mode not in {"auto", "bounded", "minimum", "legacy"}:
            raise ValueError("memory_mode must be auto, bounded, minimum, or legacy")
        if self.memory_mode == "minimum" and self.cache_endpoint_rhs:
            raise ValueError("minimum memory mode recomputes the endpoint RHS; disable cache_endpoint_rhs")
        if self.mu_partitions < 1:
            raise ValueError("mu partition count must be positive")
        if self.mu_partitions > 1 and (self.sharding != "phi_species" or self.memory_mode == "legacy"):
            raise ValueError("mu partitions require bounded phi_species execution")
        if self.phi_partitions < 1 or self.species_partitions < 1:
            raise ValueError("phi and species partition counts must be positive")
        if self.species_partitions > 2:
            raise ValueError("at most 2 species partitions are supported (ion and electron)")
        if self.sharding in {"species", "sp", "phi_species"}:
            if len(self.run.species) > 2:
                raise ValueError("species sharding supports at most 2 species (ion and electron)")
            charges = [float(s.charge) for s in self.run.species]
            if len(charges) != 2 or sum(c > 0 for c in charges) != 1 or sum(c < 0 for c in charges) != 1:
                raise ValueError("species sharding requires one ion and one electron")
        if self.sharding == "phi_species":
            if self.distributed_backend != "jax" or self.jax_mode not in {"single_host", "distributed"}:
                raise ValueError("phi_species requires the JAX backend")
            if self.jax_mode == "distributed" and self.memory_mode == "legacy":
                raise ValueError("distributed phi_species requires bounded execution")
            if self.jax_mode == "distributed" and self.run.time_loop.start_from_checkpoint:
                raise NotImplementedError("multi-host phi_species checkpoint loading is not supported yet")
            if self.field_solver not in {"gmg", "hypre"}:
                raise ValueError("phi_species currently requires GMG or HYPRE")
        elif self.phi_partitions != 1 or self.species_partitions != 1:
            raise ValueError("explicit phi/species partitions require sharding='phi_species'")
        if self.profile_warmup_steps < 0:
            raise ValueError("profile_warmup_steps must be non-negative")
        if self.profile and (
            self.field_solver not in {"gmg", "hypre"}
            or self.sharding != "single"
            or self.distributed_backend != "local"
            or self.jax_mode != "single_host"
        ):
            raise ValueError("profiling currently requires single-layout GMG or HYPRE with a local backend")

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
        iterative_tol: float = 1.0e-10,
        iterative_atol: float | None = None,
        iterative_maxiter: int | None = None,
        gmg_preconditioner_precision: str = "fp32",
        field_solve_distribution: str = "owner_broadcast",
        sharding: str = "single",
        distributed_backend: str = "local",
        jax_mode: str = "single_host",
        jax_process_count: str | int = "auto",
        jax_coordinator_address: str | None = None,
        output_distribution: str = "auto",
        restart_dir: Path | None = None,
        profile: bool = False,
        profile_warmup_steps: int = 3,
        phi_partitions: int = 1,
        species_partitions: int = 1,
        mu_partitions: int = 1,
        vp_partitions: int = 1,
        rz_partitions: int = 1,
        time_stepping_scheme: str | None = None,
        memory_mode: str = "auto",
        cache_endpoint_rhs: bool = False,
        policies: ExecutionPolicies | None = None,
    ) -> RunRequest:
        params = Path(params)
        run = read_run_config(params)
        if time_stepping_scheme is not None:
            run = replace(run, time_loop=replace(
                run.time_loop, time_stepping_scheme=str(time_stepping_scheme).lower(),
            ))
        paths = RunPaths(
            params=params,
            mesh=Path(mesh) if mesh is not None else params.parent / "mesh.nc",
            equilibrium=_resolve_equilibrium(equilibrium, params, run),
            output_dir=Path(output_dir) if output_dir is not None else params.parent / "genejax_run",
        )
        restart = Path(restart_dir) if restart_dir is not None else None
        _validate_request(
            run,
            field_solver,
            iterative_tol=iterative_tol,
            iterative_atol=iterative_atol,
            iterative_maxiter=iterative_maxiter,
            gmg_preconditioner_precision=gmg_preconditioner_precision,
            field_solve_distribution=field_solve_distribution,
            sharding=sharding,
            distributed_backend=distributed_backend,
            jax_mode=jax_mode,
            jax_process_count=jax_process_count,
            jax_coordinator_address=jax_coordinator_address,
            output_distribution=output_distribution,
            restart_dir=restart,
        )
        return cls(
            paths=paths,
            run=run,
            field_solver=_normalize_field_solver(field_solver),
            iterative_tol=float(iterative_tol),
            iterative_atol=None if iterative_atol is None else float(iterative_atol),
            iterative_maxiter=None if iterative_maxiter is None else int(iterative_maxiter),
            gmg_preconditioner_precision=str(gmg_preconditioner_precision),
            field_solve_distribution=str(field_solve_distribution),
            sharding=_normalize_sharding(sharding),
            distributed_backend=_normalize_distributed_backend(distributed_backend),
            jax_mode=_normalize_jax_mode(jax_mode),
            jax_process_count=_normalize_jax_process_count(jax_process_count),
            jax_coordinator_address=jax_coordinator_address,
            output_distribution=_normalize_output_distribution(output_distribution),
            restart_dir=restart,
            profile=bool(profile),
            profile_warmup_steps=profile_warmup_steps,
            phi_partitions=phi_partitions,
            species_partitions=species_partitions,
            mu_partitions=mu_partitions,
            vp_partitions=vp_partitions,
            rz_partitions=rz_partitions,
            memory_mode=memory_mode,
            cache_endpoint_rhs=cache_endpoint_rhs,
            policies=policies,
        )


def is_axis_sharded_request(request: RunRequest) -> bool:
    """Return whether the request uses a distribution-axis layout."""

    return request.sharding in {"phi", "v_parallel", "mu", "species"}


def field_policy_for_request(
    request: RunRequest,
    *,
    smoother_unroll: int | None = None,
) -> FieldPolicy:
    """Return the immutable field-solver policy for a run request."""

    solver = request.field_solver
    maxiter = request.iterative_maxiter
    if maxiter is None:
        maxiter = effective_gmg_maxiter(request)
    resolved_unroll = (
        resolve_execution_policies(request.policies).kernel.gmg_smoother_unroll
        if smoother_unroll is None
        else int(smoother_unroll)
    )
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
        smoother_unroll=resolved_unroll,
    )
    return FieldPolicy(
        solver=solver, policy=policy, levels=int(request.run.mesh.n_levels),
        gmg_preconditioner_precision=request.gmg_preconditioner_precision,
        field_solve_distribution=request.field_solve_distribution,
    )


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
    field_solve_distribution: str,
    sharding: str,
    distributed_backend: str,
    jax_mode: str,
    jax_process_count: str | int,
    jax_coordinator_address: str | None,
    output_distribution: str,
    restart_dir: Path | None,
) -> None:
    scheme = str(run.time_loop.time_stepping_scheme).lower()
    if scheme not in {"rk4", "ferk4", "fe-lsrk54"}:
        raise ValueError("genejax-run supports rk4, ferk4 or fe-lsrk54")
    if scheme in {"ferk4", "fe-lsrk54"} and (
        _normalize_field_solver(field_solver) not in {"gmg", "hypre"}
        or sharding not in {"single", "phi", "phi_species"}
        or (sharding == "phi" and distributed_backend != "jax")
    ):
        raise ValueError("ferk4 requires GMG or HYPRE with single or JAX phi execution")
    if int(run.time_loop.n_timesteps) < 0:
        raise ValueError("n_timesteps must be non-negative")
    if _normalize_field_solver(field_solver) not in {"direct", "gmg", "hypre"}:
        raise ValueError("genejax-run currently supports only --field-solver direct|gmg|hypre")
    if float(iterative_tol) <= 0.0:
        raise ValueError("iterative_tol must be positive")
    if iterative_atol is not None and float(iterative_atol) <= 0.0:
        raise ValueError("iterative_atol must be positive")
    if iterative_maxiter is not None and int(iterative_maxiter) <= 0:
        raise ValueError("iterative_maxiter must be positive")
    if str(gmg_preconditioner_precision) not in {"fp32", "fp64"}:
        raise ValueError("gmg_preconditioner_precision must be 'fp32' or 'fp64'")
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
    if normalized_sharding not in {"single", "phi", "v_parallel", "mu", "species", "phi_species"}:
        raise NotImplementedError(
            "genejax run_case currently supports sharding='single'|'phi'|'vp'|'mu'|'sp'"
        )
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
        if normalized_sharding != "phi_species" and str(field_solve_distribution) != "source_reduce":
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
