"""Immutable policy records and centralized environment resolution.

All ``GENEJAX_*`` execution switches are parsed and validated here rather than
scattered across kinetic, field-solver, timestep, or JAX lowering modules.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, replace
from typing import Any, Literal

_TRUTHY_WORDS = frozenset({"1", "true", "yes", "on"})
_VALID_STATIC_LAX_AXES = frozenset({"phi", "species", "mu"})


def _env_map(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _parse_flag(env: Mapping[str, str], name: str, *, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    return raw == "1"


def _parse_bool_word(env: Mapping[str, str], name: str, *, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY_WORDS


def _parse_static_lax_map_axes(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return ("phi",)
    values = {item.strip().lower() for item in raw.replace(";", ",").split(",") if item.strip()}
    if "all" in values:
        return ("mu", "phi", "species")
    if "none" in values:
        return ()
    unknown = values - _VALID_STATIC_LAX_AXES
    if unknown:
        raise ValueError(
            "GENEJAX_STATIC_LAX_MAP_AXES contains unsupported axes "
            f"{sorted(unknown)!r}; supported axes are phi,species,mu,all,none."
        )
    return tuple(sorted(values))


@dataclass(frozen=True)
class FieldPolicy(Mapping[str, Any]):
    """Field algorithm selection, retaining read-only mapping access."""

    solver: str
    policy: Any
    levels: int = 1
    field_solve_distribution: str = "owner_broadcast"

    def __getitem__(self, key: str) -> Any:
        if key not in {item.name for item in fields(self)}:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(item.name for item in fields(self))

    def __len__(self) -> int:
        return len(fields(self))


@dataclass(frozen=True)
class PhysicsPolicy:
    """Physics discretization choices independent of execution layout."""

    parallel_stencil: Literal["native", "skew"] = "native"
    bpar_only: bool = False

    def __post_init__(self) -> None:
        if self.parallel_stencil not in {"native", "skew"}:
            raise ValueError("GENEJAX_PARALLEL_STENCIL must be native or skew")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> PhysicsPolicy:
        source = _env_map(env)
        stencil = source.get("GENEJAX_PARALLEL_STENCIL", "native")
        return cls(
            parallel_stencil=stencil,  # type: ignore[arg-type]
            bpar_only=_parse_flag(source, "GENEJAX_BPAR_ONLY"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "parallel_stencil": self.parallel_stencil,
            "bpar_only": self.bpar_only,
        }


@dataclass(frozen=True)
class MemoryPolicy:
    """Register storage, endpoint retention, and host-offload policies."""

    residual_storage: Literal["device", "hbm", "pinned_host"] = "device"
    allocator: str | None = None
    unified_memory_forced: bool = False
    reuse_endpoint_rhs: bool = False
    reuse_endpoint_dfdvp: bool = False
    reuse_vp_halos: bool = False
    pinned_reuse: bool = False
    upload_prefetch: bool = False
    download_overlap: bool = False
    pinned_host_limit_gb: int = 256
    minimum_rhs_mu_tile: int = 2

    def __post_init__(self) -> None:
        if self.residual_storage not in {"device", "hbm", "pinned_host"}:
            raise ValueError("LSRK residual storage must be device, hbm or pinned_host")
        if self.minimum_rhs_mu_tile not in (2, 4, 5, 8):
            raise ValueError("GENEJAX_MINIMUM_RHS_MU_TILE must be 2, 4, 5 or 8")
        if self.pinned_host_limit_gb < 1:
            raise ValueError("XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB must be positive")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> MemoryPolicy:
        source = _env_map(env)
        storage = source.get("GENEJAX_LSRK_RESIDUAL_STORAGE", "device")
        allocator = source.get("GENEJAX_MEMORY_ALLOCATOR")
        unified = source.get("TF_FORCE_UNIFIED_MEMORY", "").lower() in {"1", "true"}
        return cls(
            residual_storage=storage,  # type: ignore[arg-type]
            allocator=allocator,
            unified_memory_forced=unified,
            reuse_endpoint_rhs=_parse_flag(source, "GENEJAX_LSRK_REUSE_ENDPOINT_RHS"),
            reuse_endpoint_dfdvp=_parse_flag(source, "GENEJAX_LSRK_REUSE_ENDPOINT_DFDVP"),
            reuse_vp_halos=_parse_flag(source, "GENEJAX_REUSE_VP_HALOS"),
            pinned_reuse=_parse_flag(source, "GENEJAX_LSRK_PINNED_REUSE"),
            upload_prefetch=_parse_flag(source, "GENEJAX_LSRK_UPLOAD_PREFETCH"),
            download_overlap=_parse_flag(source, "GENEJAX_LSRK_DOWNLOAD_OVERLAP"),
            pinned_host_limit_gb=int(source.get("XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB", "256")),
            minimum_rhs_mu_tile=int(source.get("GENEJAX_MINIMUM_RHS_MU_TILE", "2")),
        )

    def validate_for_lsrk(
        self,
        *,
        residual_storage: str | None = None,
        layout: Any | None = None,
        minimum_memory: bool = True,
        cache_endpoint_rhs: bool = False,
    ) -> MemoryPolicy:
        """Validate mutually-exclusive FE-LSRK54 storage and endpoint retention options."""

        resolved = (
            self
            if residual_storage is None
            else replace(self, residual_storage=residual_storage)  # type: ignore[arg-type]
        )
        storage = resolved.residual_storage
        if storage == "hbm" and (resolved.allocator == "unified" or resolved.unified_memory_forced):
            raise ValueError("hbm residual storage requires a non-unified device allocator")
        if cache_endpoint_rhs:
            raise ValueError(
                "fe-lsrk54 rejects the generic RHS cache; use GENEJAX_LSRK_REUSE_ENDPOINT_RHS"
            )
        if resolved.reuse_endpoint_rhs and storage == "pinned_host":
            raise ValueError("LSRK endpoint reuse requires device/HBM residual storage")
        if resolved.reuse_endpoint_dfdvp and not resolved.reuse_endpoint_rhs:
            raise ValueError("endpoint derivative retention requires endpoint RHS reuse")
        vp_parts = 1 if layout is None else int(layout.mesh.shape.get("vp", 1))
        if resolved.reuse_endpoint_dfdvp and vp_parts <= 1:
            raise ValueError("endpoint derivative retention requires VP sharding")
        if resolved.reuse_vp_halos and not resolved.reuse_endpoint_rhs:
            raise ValueError("endpoint VP halo retention requires endpoint RHS reuse")
        if resolved.reuse_vp_halos and vp_parts <= 1:
            raise ValueError("endpoint VP halo retention requires VP sharding")
        if resolved.reuse_vp_halos and resolved.reuse_endpoint_dfdvp:
            raise ValueError("select endpoint VP halos or derivative retention, not both")
        if storage == "pinned_host" and not minimum_memory:
            raise ValueError("pinned_host LSRK residuals require minimum memory mode")
        return resolved

    def to_dict(self) -> dict[str, Any]:
        return {
            "residual_storage": self.residual_storage,
            "allocator": self.allocator,
            "unified_memory_forced": self.unified_memory_forced,
            "reuse_endpoint_rhs": self.reuse_endpoint_rhs,
            "reuse_endpoint_dfdvp": self.reuse_endpoint_dfdvp,
            "reuse_vp_halos": self.reuse_vp_halos,
            "pinned_reuse": self.pinned_reuse,
            "upload_prefetch": self.upload_prefetch,
            "download_overlap": self.download_overlap,
            "pinned_host_limit_gb": self.pinned_host_limit_gb,
            "minimum_rhs_mu_tile": self.minimum_rhs_mu_tile,
        }


@dataclass(frozen=True)
class FieldDispatchPolicy:
    """Field-owner placement, dispatch packing, and extrapolation switches."""

    field_owners: Literal["auto", "global", "phi"] = "auto"
    owner_placement: Literal["mu_zero", "mu_round_robin", "redundant"] = "mu_zero"
    pack_field_bridge: bool = False
    batch_field_dispatch: bool = False
    extrapolate_endpoint_guess: bool = False
    batch_predict: bool = False
    split_field_planes: bool | None = None

    def __post_init__(self) -> None:
        if self.field_owners not in {"auto", "global", "phi"}:
            raise ValueError("GENEJAX_FIELD_OWNERS must be auto, global or phi")
        if self.owner_placement not in {"mu_zero", "mu_round_robin", "redundant"}:
            raise ValueError(
                "GENEJAX_FIELD_OWNER_PLACEMENT must be mu_zero, mu_round_robin or redundant"
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> FieldDispatchPolicy:
        source = _env_map(env)
        raw_split = source.get("GENEJAX_SPLIT_FIELD_PLANES")
        split_planes = None if raw_split is None else (raw_split == "1")
        return cls(
            field_owners=source.get("GENEJAX_FIELD_OWNERS", "auto"),  # type: ignore[arg-type]
            owner_placement=source.get("GENEJAX_FIELD_OWNER_PLACEMENT", "mu_zero"),  # type: ignore[arg-type]
            pack_field_bridge=_parse_flag(source, "GENEJAX_PACK_FIELD_BRIDGE"),
            batch_field_dispatch=_parse_flag(source, "GENEJAX_BATCH_FIELD_DISPATCH"),
            extrapolate_endpoint_guess=_parse_flag(source, "GENEJAX_LSRK_EXTRAPOLATE_ENDPOINT_GUESS"),
            batch_predict=_parse_flag(source, "GENEJAX_LSRK_BATCH_PREDICT"),
            split_field_planes=split_planes,
        )

    def resolve_for_runtime(self, *, on_gpu: bool, field_solver: str | None) -> FieldDispatchPolicy:
        """Resolve 'auto' defaults into concrete, auditable dispatch settings."""
        is_gpu_hypre = on_gpu and field_solver == "hypre"
        owners = ("phi" if is_gpu_hypre else "global") if self.field_owners == "auto" else self.field_owners
        split = (
            bool(is_gpu_hypre and self.owner_placement == "mu_zero")
            if self.split_field_planes is None
            else bool(self.split_field_planes)
        )
        return replace(self, field_owners=owners, split_field_planes=split)

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_owners": self.field_owners,
            "owner_placement": self.owner_placement,
            "pack_field_bridge": self.pack_field_bridge,
            "batch_field_dispatch": self.batch_field_dispatch,
            "extrapolate_endpoint_guess": self.extrapolate_endpoint_guess,
            "batch_predict": self.batch_predict,
            "split_field_planes": self.split_field_planes,
        }


@dataclass(frozen=True)
class ShardingTransportPolicy:
    """Device-mesh axis orderings, halo exchange schedule, and initial broadcast."""

    phi_halo_schedule: Literal["ring", "paired", "striped"] = "ring"
    phi_halo_select: Literal["conditional", "dataflow"] = "conditional"
    mu_mesh_order: str = "phi_mu_species"
    vp_mesh_order: str = "species_mu_vp_phi"
    fused_initial_broadcast: bool = False

    def __post_init__(self) -> None:
        if self.phi_halo_schedule not in {"ring", "paired", "striped"}:
            raise ValueError("GENEJAX_PHI_HALO_SCHEDULE must be ring, paired or striped")
        if self.phi_halo_select not in {"conditional", "dataflow"}:
            raise ValueError("GENEJAX_PHI_HALO_SELECT must be conditional or dataflow")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ShardingTransportPolicy:
        source = _env_map(env)
        return cls(
            phi_halo_schedule=source.get("GENEJAX_PHI_HALO_SCHEDULE", "ring"),  # type: ignore[arg-type]
            phi_halo_select=source.get("GENEJAX_PHI_HALO_SELECT", "conditional"),  # type: ignore[arg-type]
            mu_mesh_order=source.get("GENEJAX_MU_MESH_ORDER", "phi_mu_species"),
            vp_mesh_order=source.get("GENEJAX_VP_MESH_ORDER", "species_mu_vp_phi"),
            fused_initial_broadcast=_parse_flag(source, "GENEJAX_FUSED_INITIAL_BROADCAST"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "phi_halo_schedule": self.phi_halo_schedule,
            "phi_halo_select": self.phi_halo_select,
            "mu_mesh_order": self.mu_mesh_order,
            "vp_mesh_order": self.vp_mesh_order,
            "fused_initial_broadcast": self.fused_initial_broadcast,
        }


@dataclass(frozen=True)
class KernelTuningPolicy:
    """Backend kernel lowering, fusion, tiling, and unrolling parameters."""

    map_backend: Literal["tile", "csr"] = "tile"
    map_batch_rows: int = 128
    fuse_y_maps: bool = False
    static_lax_map_axes: tuple[str, ...] = ("phi",)
    overlap_planes: int = 0
    overlap_allow_partial: bool = False
    local_prefix_unroll: bool = False
    tuple_stencil: bool = False
    bspline_raw_kernel: bool = True
    bspline_profile: bool = False
    fused_cuda_kinetic: bool = True

    def __post_init__(self) -> None:
        if self.map_backend not in {"tile", "csr"}:
            raise ValueError("GENEJAX_MAP_BACKEND must be tile or csr")
        if not 1 <= self.map_batch_rows <= 4096:
            raise ValueError("GENEJAX_MAP_BATCH_ROWS must be between 1 and 4096")
        unknown = set(self.static_lax_map_axes) - _VALID_STATIC_LAX_AXES
        if unknown:
            raise ValueError(
                "GENEJAX_STATIC_LAX_MAP_AXES contains unsupported axes "
                f"{sorted(unknown)!r}; supported axes are phi,species,mu,all,none."
            )
        if not 0 <= self.overlap_planes <= 4:
            raise ValueError("GENEJAX_OVERLAP_PLANES must be between 0 and 4")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> KernelTuningPolicy:
        source = _env_map(env)
        return cls(
            map_backend=source.get("GENEJAX_MAP_BACKEND", "tile"),  # type: ignore[arg-type]
            map_batch_rows=int(source.get("GENEJAX_MAP_BATCH_ROWS", "128")),
            fuse_y_maps=_parse_flag(source, "GENEJAX_FUSE_Y_MAPS"),
            static_lax_map_axes=_parse_static_lax_map_axes(
                source.get("GENEJAX_STATIC_LAX_MAP_AXES", "")
            ),
            overlap_planes=int(source.get("GENEJAX_OVERLAP_PLANES", "0")),
            overlap_allow_partial=_parse_flag(source, "GENEJAX_OVERLAP_ALLOW_PARTIAL"),
            local_prefix_unroll=_parse_flag(source, "GENEJAX_LOCAL_PREFIX_UNROLL"),
            tuple_stencil=_parse_flag(source, "GENEJAX_TUPLE_STENCIL"),
            bspline_raw_kernel=not _parse_bool_word(source, "GENEJAX_BSPLINE_DISABLE_RAW_KERNEL"),
            bspline_profile=_parse_bool_word(source, "GENEJAX_BSPLINE_PROFILE"),
            fused_cuda_kinetic=not _parse_bool_word(source, "GENEJAX_DISABLE_CUDA_KINETIC"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_backend": self.map_backend,
            "map_batch_rows": self.map_batch_rows,
            "fuse_y_maps": self.fuse_y_maps,
            "static_lax_map_axes": list(self.static_lax_map_axes),
            "overlap_planes": self.overlap_planes,
            "overlap_allow_partial": self.overlap_allow_partial,
            "local_prefix_unroll": self.local_prefix_unroll,
            "tuple_stencil": self.tuple_stencil,
            "bspline_raw_kernel": self.bspline_raw_kernel,
            "bspline_profile": self.bspline_profile,
            "fused_cuda_kinetic": self.fused_cuda_kinetic,
        }


@dataclass(frozen=True)
class HyprePolicy:
    """Distributed HYPRE XLA FFI solver configuration and library discovery."""

    hypre_root: str | None = None
    mpi_root: str | None = None
    search_prefixes: tuple[str, ...] = ()
    coarsen_type: int = 8
    interp_type: int = 6
    relax_type: int = 7
    relax_weight: float = 0.80
    num_sweeps: int = 1
    strong_threshold: float = 0.25
    max_coarse_size: int = 256
    krylov: Literal["auto", "pcg", "bicgstab"] = "auto"
    amg_reuse_max_steps: int = 100
    amg_refresh_iter_ratio: float = 1.5
    gpu_aware_mpi: bool = False
    umpire_pool_mb: int = 128
    tol_safety_factor: float = 0.50
    worker_mode: Literal["auto", "direct", "ipc"] = "auto"

    def __post_init__(self) -> None:
        if self.krylov not in {"auto", "pcg", "bicgstab"}:
            raise ValueError("GENEJAX_HYPRE_KRYLOV must be auto, pcg, or bicgstab")
        if self.worker_mode not in {"auto", "direct", "ipc"}:
            raise ValueError("GENEJAX_HYPRE_WORKER_MODE must be auto, direct, or ipc")
        if self.num_sweeps < 1:
            raise ValueError("GENEJAX_HYPRE_NUM_SWEEPS must be positive")
        if not 0.0 < self.relax_weight <= 2.0:
            raise ValueError("GENEJAX_HYPRE_RELAX_WEIGHT must be in (0, 2]")
        if not 0.0 <= self.strong_threshold <= 1.0:
            raise ValueError("GENEJAX_HYPRE_STRONG_THRESHOLD must be in [0, 1]")
        if self.max_coarse_size < 1:
            raise ValueError("GENEJAX_HYPRE_MAX_COARSE_SIZE must be positive")
        if self.amg_reuse_max_steps < 0:
            raise ValueError("GENEJAX_HYPRE_AMG_REUSE_MAX_STEPS must be non-negative")
        if self.amg_refresh_iter_ratio < 1.0:
            raise ValueError("GENEJAX_HYPRE_AMG_REFRESH_ITER_RATIO must be >= 1.0")
        if self.umpire_pool_mb < 16:
            raise ValueError("GENEJAX_HYPRE_UMPIRE_POOL_MB must be at least 16")
        if not 0.0 < self.tol_safety_factor <= 1.0:
            raise ValueError("GENEJAX_HYPRE_TOL_SAFETY_FACTOR must be in (0, 1]")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> HyprePolicy:
        source = _env_map(env)
        hypre_root = (
            source.get("GENEJAX_HYPRE_ROOT")
            or source.get("HYPRE_DIR")
            or source.get("HYPRE_ROOT")
            or None
        )
        mpi_root = (
            source.get("GENEJAX_MPI_ROOT")
            or source.get("MPI_HOME")
            or source.get("MPI_ROOT")
            or None
        )
        prefixes: list[str] = []
        for var in ("CMAKE_PREFIX_PATH", "CONDA_PREFIX", "VIRTUAL_ENV"):
            val = source.get(var)
            if val:
                prefixes.extend(p for p in val.split(os.pathsep) if p)
        ld_path = source.get("LD_LIBRARY_PATH")
        if ld_path:
            for entry in ld_path.split(os.pathsep):
                if entry:
                    parent = os.path.dirname(entry.rstrip("/"))
                    if parent:
                        prefixes.append(parent)
        dedup_prefixes = tuple(dict.fromkeys(prefixes))
        return cls(
            hypre_root=hypre_root,
            mpi_root=mpi_root,
            search_prefixes=dedup_prefixes,
            coarsen_type=int(source.get("GENEJAX_HYPRE_COARSEN_TYPE", "8")),
            interp_type=int(source.get("GENEJAX_HYPRE_INTERP_TYPE", "6")),
            relax_type=int(source.get("GENEJAX_HYPRE_RELAX_TYPE", "7")),
            relax_weight=float(source.get("GENEJAX_HYPRE_RELAX_WEIGHT", "0.80")),
            num_sweeps=int(source.get("GENEJAX_HYPRE_NUM_SWEEPS", "1")),
            strong_threshold=float(source.get("GENEJAX_HYPRE_STRONG_THRESHOLD", "0.25")),
            max_coarse_size=int(source.get("GENEJAX_HYPRE_MAX_COARSE_SIZE", "256")),
            krylov=source.get("GENEJAX_HYPRE_KRYLOV", "auto").strip().lower(),  # type: ignore[arg-type]
            amg_reuse_max_steps=int(source.get("GENEJAX_HYPRE_AMG_REUSE_MAX_STEPS", "100")),
            amg_refresh_iter_ratio=float(source.get("GENEJAX_HYPRE_AMG_REFRESH_ITER_RATIO", "1.5")),
            gpu_aware_mpi=_parse_bool_word(source, "GENEJAX_HYPRE_GPU_AWARE_MPI", default=False),
            umpire_pool_mb=int(source.get("GENEJAX_HYPRE_UMPIRE_POOL_MB", "128")),
            tol_safety_factor=float(source.get("GENEJAX_HYPRE_TOL_SAFETY_FACTOR", "0.50")),
            worker_mode=source.get("GENEJAX_HYPRE_WORKER_MODE", "auto").strip().lower(),  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypre_root": self.hypre_root,
            "mpi_root": self.mpi_root,
            "search_prefixes": list(self.search_prefixes),
            "coarsen_type": self.coarsen_type,
            "interp_type": self.interp_type,
            "relax_type": self.relax_type,
            "relax_weight": self.relax_weight,
            "num_sweeps": self.num_sweeps,
            "strong_threshold": self.strong_threshold,
            "max_coarse_size": self.max_coarse_size,
            "krylov": self.krylov,
            "amg_reuse_max_steps": self.amg_reuse_max_steps,
            "amg_refresh_iter_ratio": self.amg_refresh_iter_ratio,
            "gpu_aware_mpi": self.gpu_aware_mpi,
            "umpire_pool_mb": self.umpire_pool_mb,
            "tol_safety_factor": self.tol_safety_factor,
            "worker_mode": self.worker_mode,
        }


@dataclass(frozen=True)
class ObservabilityPolicy:
    """Timing, profiling, and native solver tracing switches."""

    timing_enabled: bool = False
    hypre_trace: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ObservabilityPolicy:
        source = _env_map(env)
        return cls(
            timing_enabled=_parse_flag(source, "GENEJAX_TIMING"),
            hypre_trace=_parse_flag(source, "GENEJAX_HYPRE_TRACE"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "timing_enabled": self.timing_enabled,
            "hypre_trace": self.hypre_trace,
        }


@dataclass(frozen=True)
class ExecutionPolicies:
    """Unified, frozen, JSON-reportable execution policy bundle."""

    physics: PhysicsPolicy = PhysicsPolicy()
    memory: MemoryPolicy = MemoryPolicy()
    field_dispatch: FieldDispatchPolicy = FieldDispatchPolicy()
    sharding: ShardingTransportPolicy = ShardingTransportPolicy()
    kernel: KernelTuningPolicy = KernelTuningPolicy()
    hypre: HyprePolicy = HyprePolicy()
    observability: ObservabilityPolicy = ObservabilityPolicy()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ExecutionPolicies:
        source = _env_map(env)
        return cls(
            physics=PhysicsPolicy.from_env(source),
            memory=MemoryPolicy.from_env(source),
            field_dispatch=FieldDispatchPolicy.from_env(source),
            sharding=ShardingTransportPolicy.from_env(source),
            kernel=KernelTuningPolicy.from_env(source),
            hypre=HyprePolicy.from_env(source),
            observability=ObservabilityPolicy.from_env(source),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "physics": self.physics.to_dict(),
            "memory": self.memory.to_dict(),
            "field_dispatch": self.field_dispatch.to_dict(),
            "sharding": self.sharding.to_dict(),
            "kernel": self.kernel.to_dict(),
            "hypre": self.hypre.to_dict(),
            "observability": self.observability.to_dict(),
        }


def resolve_execution_policies(
    policies: ExecutionPolicies | None = None,
    *,
    model: Any | None = None,
    env: Mapping[str, str] | None = None,
) -> ExecutionPolicies:
    """Return explicit policies if supplied or pinned on the model, else resolve from env."""

    if policies is not None:
        return policies
    if model is not None:
        model_policies = getattr(model, "policies", None)
        if isinstance(model_policies, Mapping):
            explicit = model_policies.get("execution_explicit")
            if isinstance(explicit, ExecutionPolicies):
                return explicit
    return ExecutionPolicies.from_env(env)
