"""Sharded initial restart generation.

This writer produces one HDF5 file per logical rank.  It intentionally avoids
MPI-enabled HDF5: parallelism comes from launching multiple Python processes,
each of which writes only its local shard file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from genejax.io.params import read_namelist_subset
from genejax.io.state import StaticContext
from genejax.workflows.initial_conditions import (
    _maxwellian_distribution_cupy,
    _profile_values_cupy,
    canonical_rho_for_species,
    maxwellian_distribution,
    profile_values,
    uses_deterministic_initial_noise,
    velocity_area_weights_for_species,
)

SHARDED_INITIAL_RESTART_SCHEMA = "genejax.workflows.build_restart.sharded.v1"


@dataclass(frozen=True)
class ParallelizationConfig:
    n_procs_phi: int
    n_procs_sp: int
    n_procs_vp: int
    n_procs_mu: int

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.n_procs_phi, self.n_procs_sp, self.n_procs_vp, self.n_procs_mu)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))


@dataclass(frozen=True)
class ShardSpec:
    rank: int
    coords: tuple[int, int, int, int]
    phi: slice
    sp: slice
    vp: slice
    mu: slice


@dataclass(frozen=True)
class ProcessWorld:
    rank: int
    size: int
    comm: Any | None = None

    def barrier(self) -> None:
        if self.comm is not None:
            self.comm.Barrier()


def read_parallelization_config(params_path: Path) -> ParallelizationConfig:
    groups = read_namelist_subset(params_path)
    values = groups.get("params_parallelization", {})
    n_procs_rz = int(values.get("n_procs_rz", 1))
    if n_procs_rz != 1:
        raise ValueError(
            "params_parallelization.n_procs_rz is represented as a placeholder axis, "
            "but sharded initial restart generation currently supports n_procs_rz=1 only"
        )
    return ParallelizationConfig(
        n_procs_phi=int(values.get("n_procs_phi", 1)),
        n_procs_sp=int(values.get("n_procs_sp", 1)),
        n_procs_vp=int(values.get("n_procs_vp", 1)),
        n_procs_mu=int(values.get("n_procs_mu", 1)),
    )


def detect_process_world() -> ProcessWorld:
    """Return MPI rank/size if available, otherwise common launcher env vars."""

    try:
        from mpi4py import MPI
    except Exception:
        MPI = None
    if MPI is not None:
        comm = MPI.COMM_WORLD
        return ProcessWorld(rank=int(comm.Get_rank()), size=int(comm.Get_size()), comm=comm)

    rank_keys = ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID")
    size_keys = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "SLURM_NTASKS")
    rank = _first_int_env(rank_keys, default=0)
    size = _first_int_env(size_keys, default=1)
    return ProcessWorld(rank=rank, size=size)


def generate_sharded_initial_restart(
    context: StaticContext,
    output_dir: Path,
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    backend: str = "numpy",
    reduction_backend: str = "host",
    world: ProcessWorld | None = None,
    serial_all_ranks: bool = False,
) -> dict[str, Any]:
    """Generate rank-local initial restart shards.

    ``serial_all_ranks`` is for local smoke tests without an MPI launcher.  In
    production each process writes only its own rank shard.
    """

    selected_backend = str(backend).lower()
    if selected_backend not in {"numpy", "cupy"}:
        raise ValueError("sharded initial restart currently supports backend='numpy' or backend='cupy'")
    selected_reduction = str(reduction_backend).lower()
    if selected_reduction not in {"host", "jax"}:
        raise ValueError(f"unknown sharded reduction backend: {reduction_backend!r}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parallel = read_parallelization_config(params_path)
    world = detect_process_world() if world is None else world
    if selected_reduction != "jax" and world.size not in {1, parallel.size} and not serial_all_ranks:
        raise ValueError(
            f"launcher world size {world.size} does not match params_parallelization product "
            f"{parallel.size}"
        )
    ranks = range(parallel.size) if serial_all_ranks else (world.rank,)
    if not serial_all_ranks and world.rank >= parallel.size:
        raise ValueError(f"rank {world.rank} is outside sharded restart size {parallel.size}")

    global_shape = _global_distribution_shape(context)
    shard_reports = []
    if selected_reduction == "jax":
        from genejax.workflows.build_restart.jax_sharded import (
            build_initial_distribution_addressable_shards_jax_global,
        )

        generated_shards = build_initial_distribution_addressable_shards_jax_global(context, parallel)
    else:
        generated_shards = [
            (
                shard_spec_for_rank(rank, parallel, global_shape),
                build_initial_distribution_shard(
                    context,
                    shard_spec_for_rank(rank, parallel, global_shape),
                    backend=selected_backend,
                ),
            )
            for rank in ranks
        ]
    for spec, distribution in generated_shards:
        shard_path = output_dir / f"rank_{spec.rank:06d}.h5"
        _write_rank_shard(
            shard_path,
            distribution,
            context,
            spec,
            parallel,
            global_shape,
            backend=selected_backend,
            reduction_backend=selected_reduction,
        )
        shard_reports.append(_shard_report(shard_path, spec, distribution))

    world.barrier()
    if serial_all_ranks or world.rank == 0:
        metadata = _metadata(
            output_dir=output_dir,
            context=context,
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
            parallel=parallel,
            global_shape=global_shape,
            backend=selected_backend,
            reduction_backend=selected_reduction,
        )
        _write_json(output_dir / "metadata.json", metadata)
    world.barrier()

    return {
        "schema": SHARDED_INITIAL_RESTART_SCHEMA,
        "output_dir": str(output_dir),
        "parallelization": _parallel_dict(parallel),
        "world_rank": int(world.rank),
        "world_size": int(world.size),
        "serial_all_ranks": bool(serial_all_ranks),
        "reduction_backend": selected_reduction,
        "global_shape": list(global_shape),
        "written_shards": shard_reports,
    }


def shard_spec_for_rank(
    rank: int,
    parallel: ParallelizationConfig,
    global_shape: tuple[int, int, int, int, int],
) -> ShardSpec:
    coords = tuple(int(value) for value in np.unravel_index(rank, parallel.shape))
    phi_coord, sp_coord, vp_coord, mu_coord = coords
    return ShardSpec(
        rank=int(rank),
        coords=coords,
        phi=_partition_slice(global_shape[0], parallel.n_procs_phi, phi_coord),
        sp=_partition_slice(global_shape[1], parallel.n_procs_sp, sp_coord),
        vp=_partition_slice(global_shape[3], parallel.n_procs_vp, vp_coord),
        mu=_partition_slice(global_shape[4], parallel.n_procs_mu, mu_coord),
    )


def build_initial_distribution_shard_host(context: StaticContext, spec: ShardSpec) -> np.ndarray:
    """Build one local distribution shard with shape ``(phi, sp, mesh, vp, mu)``."""

    ratio = _quasineutrality_ratio_host(context)
    species = tuple(context.run.species)
    profile_rho = _profile_rho(context)
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    vp = np.asarray(context.velocity.vp[spec.vp], dtype=np.float64)
    mu = np.asarray(context.velocity.mu[spec.mu], dtype=np.float64)

    local_species = []
    for species_index in range(spec.sp.start, spec.sp.stop):
        item = species[species_index]
        if item.dist_initial_type not in {"maxw", "maxwellian"}:
            raise ValueError(f"unsupported initial distribution type: {item.dist_initial_type!r}")
        if not item.is_isotropic:
            raise ValueError("sharded initialization only supports isotropic Maxwellians")
        if context.run.initial_condition.use_canonical_maxw:
            rho = canonical_rho_for_species(context, item.name)[:, spec.vp, spec.mu]
            density = profile_values(item.profile, rho, kind="density")
            temperature = profile_values(item.profile, rho, kind="temperature")
        else:
            density = profile_values(item.profile, profile_rho, kind="density")
            temperature = profile_values(item.profile, profile_rho, kind="temperature")
        dist = maxwellian_distribution(
            density=density,
            temperature=temperature,
            abs_b=abs_b,
            vp=vp,
            mu=mu,
            temp_scaling=item.temp_scaling,
        )
        if float(item.charge) == -1.0:
            dist = dist * ratio[:, None, None]
        local_species.append(dist)

    f_plane = np.stack(local_species, axis=0)
    n_phi = spec.phi.stop - spec.phi.start
    f = np.broadcast_to(f_plane[None, ...], (n_phi,) + f_plane.shape).copy()
    if uses_deterministic_initial_noise(context):
        _apply_sharded_deterministic_noise_inplace(f, context, spec)
    return f


def build_initial_distribution_shard(
    context: StaticContext,
    spec: ShardSpec,
    *,
    backend: str = "numpy",
) -> np.ndarray:
    selected = str(backend).lower()
    if selected == "numpy":
        return build_initial_distribution_shard_host(context, spec)
    if selected == "cupy":
        return build_initial_distribution_shard_cupy(context, spec)
    raise ValueError(f"unknown sharded initial distribution backend: {backend!r}")


def build_initial_distribution_shard_cupy(context: StaticContext, spec: ShardSpec) -> np.ndarray:
    """Build one local distribution shard on a CuPy device, then copy to host."""

    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("sharded distribution backend 'cupy' requires cupy to be installed") from exc

    try:
        ratio = cp.asarray(_quasineutrality_ratio_host(context), dtype=cp.float64)
        species = tuple(context.run.species)
        profile_rho_host = _profile_rho(context)
        profile_rho = cp.asarray(profile_rho_host, dtype=cp.float64)
        abs_b = cp.asarray(context.equilibrium.fields["absB"], dtype=cp.float64)
        vp = cp.asarray(context.velocity.vp[spec.vp], dtype=cp.float64)
        mu = cp.asarray(context.velocity.mu[spec.mu], dtype=cp.float64)

        local_species = []
        for species_index in range(spec.sp.start, spec.sp.stop):
            item = species[species_index]
            if item.dist_initial_type not in {"maxw", "maxwellian"}:
                raise ValueError(f"unsupported initial distribution type: {item.dist_initial_type!r}")
            if not item.is_isotropic:
                raise ValueError("sharded initialization only supports isotropic Maxwellians")
            if context.run.initial_condition.use_canonical_maxw:
                rho_host = canonical_rho_for_species(context, item.name)[:, spec.vp, spec.mu]
                rho = cp.asarray(rho_host, dtype=cp.float64)
                density = _profile_values_cupy(item.profile, rho, kind="density", cp=cp)
                temperature = _profile_values_cupy(item.profile, rho, kind="temperature", cp=cp)
            else:
                density = _profile_values_cupy(item.profile, profile_rho, kind="density", cp=cp)
                temperature = _profile_values_cupy(item.profile, profile_rho, kind="temperature", cp=cp)
            dist = _maxwellian_distribution_cupy(
                density=density,
                temperature=temperature,
                abs_b=abs_b,
                vp=vp,
                mu=mu,
                temp_scaling=float(item.temp_scaling),
                cp=cp,
            )
            if float(item.charge) == -1.0:
                dist = dist * ratio[:, None, None]
            local_species.append(dist)

        f_plane = cp.stack(local_species, axis=0)
        n_phi = spec.phi.stop - spec.phi.start
        f = cp.broadcast_to(f_plane[None, ...], (n_phi,) + tuple(f_plane.shape)).copy()
        if uses_deterministic_initial_noise(context):
            _apply_sharded_deterministic_noise_cupy(f, context, spec, cp=cp)
        return cp.asnumpy(f)
    finally:
        try:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass


def _quasineutrality_ratio_host(context: StaticContext) -> np.ndarray:
    species = tuple(context.run.species)
    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    ion_charge_density = np.zeros(n_mesh, dtype=np.float64)
    electron_charge_density = np.zeros(n_mesh, dtype=np.float64)
    profile_rho = _profile_rho(context)
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)

    for item in species:
        if context.run.initial_condition.use_canonical_maxw:
            rho = canonical_rho_for_species(context, item.name)
            density = profile_values(item.profile, rho, kind="density")
            temperature = profile_values(item.profile, rho, kind="temperature")
        else:
            density = profile_values(item.profile, profile_rho, kind="density")
            temperature = profile_values(item.profile, profile_rho, kind="temperature")
        dist = maxwellian_distribution(
            density=density,
            temperature=temperature,
            abs_b=abs_b,
            vp=context.velocity.vp,
            mu=context.velocity.mu,
            temp_scaling=item.temp_scaling,
        )
        area = velocity_area_weights_for_species(context, item.name)
        charge_moment = np.sum(dist * area, axis=(1, 2)) * abs(float(item.charge))
        if float(item.charge) == -1.0:
            electron_charge_density += charge_moment
        else:
            ion_charge_density += charge_moment

    return np.divide(
        ion_charge_density,
        electron_charge_density,
        out=np.ones_like(ion_charge_density),
        where=electron_charge_density > np.finfo(np.float64).eps,
    )


def _apply_sharded_deterministic_noise_inplace(
    f: np.ndarray,
    context: StaticContext,
    spec: ShardSpec,
) -> None:
    noise_level = float(context.run.initial_condition.noise_level)
    if noise_level == 0.0:
        return
    seed = np.int64(context.run.initial_condition.noise_seed)
    n_phi, n_sp, n_mesh, n_vp, n_mu = f.shape
    mesh_masks = context.metadata.get("mesh_masks", {})
    is_compute = np.asarray(mesh_masks.get("is_compute", np.ones(n_mesh)), dtype=np.float64)
    species_axis = np.arange(spec.sp.start + 1, spec.sp.stop + 1, dtype=np.int64)[None, :, None, None, None]
    point_axis = np.arange(1, n_mesh + 1, dtype=np.int64)[None, None, :, None, None]
    vp_axis = np.arange(spec.vp.start + 1, spec.vp.stop + 1, dtype=np.int64)[None, None, None, :, None]
    mu_axis = np.arange(spec.mu.start + 1, spec.mu.stop + 1, dtype=np.int64)[None, None, None, None, :]
    phi_axis = np.arange(spec.phi.start + 1, spec.phi.stop + 1, dtype=np.int64)[:, None, None, None, None]
    key = (
        seed
        + species_axis * np.int64(1000003)
        + phi_axis * np.int64(10007)
        + point_axis * np.int64(101)
        + vp_axis * np.int64(17)
        + mu_axis
    )
    random_int = np.mod(key * np.int64(1103515245) + np.int64(12345), np.int64(2147483648))
    noise = random_int.astype(np.float64) / 2147483648.0
    if f.shape != (n_phi, n_sp, n_mesh, n_vp, n_mu):
        raise ValueError("unexpected local distribution shard shape")
    f *= 1.0 + noise_level * noise * is_compute[None, None, :, None, None]


def _apply_sharded_deterministic_noise_cupy(f, context: StaticContext, spec: ShardSpec, *, cp) -> None:
    noise_level = float(context.run.initial_condition.noise_level)
    if noise_level == 0.0:
        return
    seed = np.int64(context.run.initial_condition.noise_seed)
    n_phi, n_sp, n_mesh, n_vp, n_mu = f.shape
    mesh_masks = context.metadata.get("mesh_masks", {})
    is_compute = cp.asarray(mesh_masks.get("is_compute", np.ones(n_mesh)), dtype=cp.float64)
    species_axis = cp.arange(spec.sp.start + 1, spec.sp.stop + 1, dtype=cp.int64)[None, :, None, None, None]
    point_axis = cp.arange(1, n_mesh + 1, dtype=cp.int64)[None, None, :, None, None]
    vp_axis = cp.arange(spec.vp.start + 1, spec.vp.stop + 1, dtype=cp.int64)[None, None, None, :, None]
    mu_axis = cp.arange(spec.mu.start + 1, spec.mu.stop + 1, dtype=cp.int64)[None, None, None, None, :]
    phi_axis = cp.arange(spec.phi.start + 1, spec.phi.stop + 1, dtype=cp.int64)[:, None, None, None, None]
    key = (
        seed
        + species_axis * np.int64(1000003)
        + phi_axis * np.int64(10007)
        + point_axis * np.int64(101)
        + vp_axis * np.int64(17)
        + mu_axis
    )
    random_int = cp.mod(key * np.int64(1103515245) + np.int64(12345), np.int64(2147483648))
    noise = random_int.astype(cp.float64) / 2147483648.0
    if f.shape != (n_phi, n_sp, n_mesh, n_vp, n_mu):
        raise ValueError("unexpected local distribution shard shape")
    f *= 1.0 + noise_level * noise * is_compute[None, None, :, None, None]


def _profile_rho(context: StaticContext) -> np.ndarray:
    profile_rho = np.asarray(context.equilibrium.fields["rho"], dtype=np.float64)
    mesh_masks = context.metadata.get("mesh_masks", {})
    is_core = mesh_masks.get("is_core")
    if is_core is not None and int(context.run.mesh.equilibrium_type) == 3:
        return np.where(np.asarray(is_core, dtype=np.float64) == 0.0, 1.0, profile_rho)
    return profile_rho


def _write_rank_shard(
    path: Path,
    distribution: np.ndarray,
    context: StaticContext,
    spec: ShardSpec,
    parallel: ParallelizationConfig,
    global_shape: tuple[int, int, int, int, int],
    *,
    backend: str,
    reduction_backend: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    species = tuple(context.run.species)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = SHARDED_INITIAL_RESTART_SCHEMA
        h5.attrs["time"] = 0.0
        h5.attrs["step_index"] = 0
        h5.attrs["rank"] = int(spec.rank)
        h5.attrs["rank_coords_json"] = json.dumps(list(spec.coords))
        h5.attrs["global_shape_json"] = json.dumps(list(global_shape))
        h5.attrs["parallelization_json"] = json.dumps(_parallel_dict(parallel), sort_keys=True)
        h5.attrs["slices_json"] = json.dumps(_spec_slices(spec), sort_keys=True)
        h5.attrs["distribution_backend"] = backend
        h5.attrs["reduction_backend"] = reduction_backend
        h5.attrs["distribution_axes_json"] = json.dumps(["phi", "sp", "mesh", "vp", "mu"])
        h5.attrs["species_names_json"] = json.dumps([item.name for item in species[spec.sp]])
        h5.attrs["metadata_json"] = json.dumps(
            {
                "state_kind": "sharded_preprocessed_initial",
                "distribution_schema": "genejax.workflows.distribution.sharded.v1",
                "fields": "zero_recomputed",
                "quasineutrality_correction": "electron_rescale",
                "reduction_backend": reduction_backend,
                "use_canonical_maxw": bool(context.run.initial_condition.use_canonical_maxw),
            },
            sort_keys=True,
        )
        group = h5.create_group("species")
        for local_index, item in enumerate(species[spec.sp]):
            species_group = group.create_group(item.name)
            species_group.create_dataset("distribution", data=distribution[:, local_index], dtype=np.float64)


def _metadata(
    *,
    output_dir: Path,
    context: StaticContext,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    parallel: ParallelizationConfig,
    global_shape: tuple[int, int, int, int, int],
    backend: str,
    reduction_backend: str,
) -> dict[str, Any]:
    return {
        "schema": SHARDED_INITIAL_RESTART_SCHEMA,
        "output_dir": str(output_dir),
        "params": str(params_path),
        "mesh": str(mesh_path),
        "equilibrium": str(equilibrium_path),
        "backend": backend,
        "reduction_backend": reduction_backend,
        "time": 0.0,
        "step_index": 0,
        "global_shape": list(global_shape),
        "distribution_axes": ["phi", "sp", "mesh", "vp", "mu"],
        "parallelization": _parallel_dict(parallel),
        "species_names": [item.name for item in context.run.species],
        "fields": "zero_recomputed",
        "shards": [
            {
                "rank": rank,
                "file": f"rank_{rank:06d}.h5",
                "coords": list(shard_spec_for_rank(rank, parallel, global_shape).coords),
                "slices": _spec_slices(shard_spec_for_rank(rank, parallel, global_shape)),
            }
            for rank in range(parallel.size)
        ],
    }


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _global_distribution_shape(context: StaticContext) -> tuple[int, int, int, int, int]:
    return (
        int(context.run.mesh.n_points_phi),
        int(context.run.mesh.n_points_sp),
        int(context.equilibrium.mesh_plane.r.size),
        int(context.run.mesh.n_points_vp),
        int(context.run.mesh.n_points_mu),
    )


def _partition_slice(size: int, parts: int, coord: int) -> slice:
    if parts <= 0:
        raise ValueError(f"partition count must be positive, got {parts}")
    if not 0 <= coord < parts:
        raise ValueError(f"partition coordinate {coord} is outside 0..{parts - 1}")
    bounds = np.linspace(0, size, parts + 1, dtype=np.int64)
    return slice(int(bounds[coord]), int(bounds[coord + 1]))


def _spec_slices(spec: ShardSpec) -> dict[str, list[int]]:
    return {
        "phi": _slice_pair(spec.phi),
        "sp": _slice_pair(spec.sp),
        "mesh": _slice_pair(slice(None)),
        "vp": _slice_pair(spec.vp),
        "mu": _slice_pair(spec.mu),
    }


def _slice_pair(value: slice) -> list[int | None]:
    return [value.start, value.stop]


def _parallel_dict(parallel: ParallelizationConfig) -> dict[str, int]:
    return {
        "n_procs_phi": int(parallel.n_procs_phi),
        "n_procs_sp": int(parallel.n_procs_sp),
        "n_procs_vp": int(parallel.n_procs_vp),
        "n_procs_mu": int(parallel.n_procs_mu),
        "size": int(parallel.size),
    }


def _shard_report(path: Path, spec: ShardSpec, distribution: np.ndarray) -> dict[str, Any]:
    return {
        "rank": int(spec.rank),
        "path": str(path),
        "shape": list(distribution.shape),
        "size_bytes": int(path.stat().st_size) if path.exists() else None,
        "slices": _spec_slices(spec),
    }


def _first_int_env(keys: tuple[str, ...], *, default: int) -> int:
    for key in keys:
        value = os.environ.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return int(default)
