"""Read runtime-sharded initial restart files for distributed runtime preflight."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import jax.numpy as jnp
import numpy as np

from genejax.io.state import StaticContext
from genejax.jax.distributed import runtime_shardings
from genejax.jax.sharding import RuntimeShardingConfig
from genejax.jax.types import JaxState
from genejax.workflows.build_restart.sharded import (
    SHARDED_INITIAL_RESTART_SCHEMA,
    ParallelizationConfig,
    ShardSpec,
    build_initial_distribution_shard,
)


@dataclass(frozen=True)
class RuntimeShardedInitialShard:
    rank: int
    coords: tuple[int, int, int, int]
    slices: dict[str, tuple[int | None, int | None]]
    global_shape: tuple[int, int, int, int, int]
    parallelization: ParallelizationConfig
    species_names: tuple[str, ...]
    f: np.ndarray
    time: float
    step_index: int
    path: Path

    @property
    def phi_slice(self) -> slice:
        return _slice_from_pair(self.slices["phi"])


def read_runtime_sharded_initial_shard(
    directory: Path,
    context: StaticContext,
    *,
    rank: int,
) -> RuntimeShardedInitialShard:
    """Read one runtime-sharded initial restart rank file."""

    directory = Path(directory)
    metadata = _read_metadata(directory / "metadata.json")
    parallel = _parallelization_from_metadata(metadata.get("parallelization") or {})
    _validate_runtime_restart_parallelization(parallel)
    global_shape = tuple(int(value) for value in metadata["global_shape"])
    expected_global = _global_shape_from_context(context)
    if global_shape != expected_global:
        raise ValueError(f"sharded restart global_shape {global_shape} does not match context {expected_global}")
    if not 0 <= int(rank) < parallel.size:
        raise ValueError(f"rank {rank} is outside sharded restart size {parallel.size}")

    path = directory / f"rank_{int(rank):06d}.h5"
    with h5py.File(path, "r") as h5:
        schema = h5.attrs.get("schema", "")
        if schema != SHARDED_INITIAL_RESTART_SCHEMA:
            raise ValueError(f"unsupported sharded restart schema {schema!r}; expected {SHARDED_INITIAL_RESTART_SCHEMA!r}")
        file_rank = int(h5.attrs["rank"])
        if file_rank != int(rank):
            raise ValueError(f"rank file {path} has rank={file_rank}, expected {rank}")
        slices = _decode_slices(json.loads(h5.attrs["slices_json"]))
        coords = tuple(int(value) for value in json.loads(h5.attrs["rank_coords_json"]))
        file_global_shape = tuple(int(value) for value in json.loads(h5.attrs["global_shape_json"]))
        if file_global_shape != global_shape:
            raise ValueError(f"rank file global_shape {file_global_shape} does not match metadata {global_shape}")
        file_parallel = _parallelization_from_metadata(json.loads(h5.attrs["parallelization_json"]))
        if file_parallel != parallel:
            raise ValueError(f"rank file parallelization {file_parallel} does not match metadata {parallel}")
        species_names = tuple(str(name) for name in json.loads(h5.attrs["species_names_json"]))
        expected_species = tuple(item.name for item in context.run.species)
        if species_names != expected_species:
            raise ValueError(f"runtime-sharded restart species {species_names} do not match context {expected_species}")
        f = np.stack(
            [
                np.asarray(h5["species"][name]["distribution"], dtype=np.float64)
                for name in species_names
            ],
            axis=1,
        )
        expected_shape = _local_shape_from_slices(global_shape, slices)
        if f.shape != expected_shape:
            raise ValueError(f"rank file distribution shape {f.shape} does not match expected {expected_shape}")
        return RuntimeShardedInitialShard(
            rank=int(rank),
            coords=coords,
            slices=slices,
            global_shape=global_shape,
            parallelization=parallel,
            species_names=species_names,
            f=f,
            time=float(h5.attrs["time"]),
            step_index=int(h5.attrs["step_index"]),
            path=path,
        )


def runtime_sharded_initial_shard_to_jax_state(shard: RuntimeShardedInitialShard, context: StaticContext) -> JaxState:
    """Convert one local runtime shard into a local JAX state with zero fields."""

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    n_phi_local = int(shard.f.shape[0])
    zeros = jnp.zeros((n_phi_local, n_mesh), dtype=jnp.float64)
    return JaxState(
        time=jnp.asarray(float(shard.time), dtype=jnp.float64),
        step_index=jnp.asarray(int(shard.step_index), dtype=jnp.int32),
        phi=zeros,
        apar=zeros,
        bpar=zeros,
        f=jnp.asarray(shard.f, dtype=jnp.float64),
    )


def make_runtime_sharded_initial_jax_state(directory: Path, context: StaticContext, mesh) -> JaxState:
    """Construct a global runtime-sharded JAX state from sharded initial restart files."""

    import jax

    directory = Path(directory)
    metadata = _read_metadata(directory / "metadata.json")
    parallel = _parallelization_from_metadata(metadata.get("parallelization") or {})
    _validate_runtime_restart_parallelization(parallel)
    global_shape = tuple(int(value) for value in metadata["global_shape"])
    expected_global = _global_shape_from_context(context)
    if global_shape != expected_global:
        raise ValueError(f"sharded restart global_shape {global_shape} does not match context {expected_global}")
    shard_records = tuple(metadata.get("shards") or ())
    if len(shard_records) != parallel.size:
        raise ValueError(f"metadata contains {len(shard_records)} shards, expected {parallel.size}")

    shard_to_file: dict[tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]], Path] = {}
    for record in shard_records:
        slices = _decode_slices(record["slices"])
        key = _distribution_slice_key(slices, global_shape)
        shard_to_file[key] = directory / str(record["file"])
    if len(shard_to_file) != parallel.size:
        raise ValueError("sharded restart metadata has duplicate distribution slices")

    time_value, step_index = _read_state_scalars(next(iter(shard_to_file.values())))
    shardings = runtime_shardings(mesh, RuntimeShardingConfig.from_parallelization(parallel))
    f = jax.make_array_from_callback(
        global_shape,
        shardings["f"],
        lambda index: _read_distribution_for_callback(index, global_shape, shard_to_file),
    )
    field_shape = (global_shape[0], global_shape[2])

    def zero_field_callback(index):
        return np.zeros(
            tuple(_slice_extent_from_index(index[axis], field_shape[axis]) for axis in range(2)),
            dtype=np.float64,
        )

    return JaxState(
        time=jnp.asarray(time_value, dtype=jnp.float64),
        step_index=jnp.asarray(step_index, dtype=jnp.int32),
        f=f,
        phi=jax.make_array_from_callback(field_shape, shardings["field"], zero_field_callback),
        apar=jax.make_array_from_callback(field_shape, shardings["field"], zero_field_callback),
        bpar=jax.make_array_from_callback(field_shape, shardings["field"], zero_field_callback),
    )


def make_sharded_initial_jax_state_from_context(
    context: StaticContext,
    mesh,
    config: RuntimeShardingConfig,
    *,
    backend: str = "numpy",
) -> JaxState:
    """Construct a sharded initial JAX state directly from the namelist context.

    This is the in-memory sharded initialization path for runs that
    start from analytic/maxwellian initial conditions instead of a checkpoint.
    Each JAX array callback materializes only the requested addressable shard.
    """

    import jax

    parallel = ParallelizationConfig(
        n_procs_phi=int(config.phi),
        n_procs_sp=int(config.sp),
        n_procs_vp=int(config.vp),
        n_procs_mu=int(config.mu),
    )
    global_shape = _global_shape_from_context(context)
    shardings = runtime_shardings(mesh, RuntimeShardingConfig.from_parallelization(parallel))

    def distribution_callback(index):
        spec = _shard_spec_from_distribution_index(index, global_shape)
        return np.asarray(build_initial_distribution_shard(context, spec, backend=backend), dtype=np.float64)

    field_shape = (global_shape[0], global_shape[2])

    def zero_field_callback(index):
        return np.zeros(
            tuple(_slice_extent_from_index(index[axis], field_shape[axis]) for axis in range(2)),
            dtype=np.float64,
        )

    return JaxState(
        time=jnp.asarray(0.0, dtype=jnp.float64),
        step_index=jnp.asarray(0, dtype=jnp.int32),
        f=jax.make_array_from_callback(global_shape, shardings["f"], distribution_callback),
        phi=jax.make_array_from_callback(field_shape, shardings["field"], zero_field_callback),
        apar=jax.make_array_from_callback(field_shape, shardings["field"], zero_field_callback),
        bpar=jax.make_array_from_callback(field_shape, shardings["field"], zero_field_callback),
    )


def runtime_sharded_initial_report(shard: RuntimeShardedInitialShard) -> dict[str, Any]:
    """Return compact serializable metadata for pre-timestep checks."""

    return {
        "rank": int(shard.rank),
        "coords": list(shard.coords),
        "path": str(shard.path),
        "global_shape": list(shard.global_shape),
        "local_shape": list(shard.f.shape),
        "slices": {key: list(value) for key, value in shard.slices.items()},
        "parallelization": {
            "n_procs_phi": int(shard.parallelization.n_procs_phi),
            "n_procs_sp": int(shard.parallelization.n_procs_sp),
            "n_procs_vp": int(shard.parallelization.n_procs_vp),
            "n_procs_mu": int(shard.parallelization.n_procs_mu),
            "size": int(shard.parallelization.size),
        },
        "species_names": list(shard.species_names),
        "time": float(shard.time),
        "step_index": int(shard.step_index),
        "finite": bool(np.all(np.isfinite(shard.f))),
        "min": float(np.min(shard.f)) if shard.f.size else 0.0,
        "max": float(np.max(shard.f)) if shard.f.size else 0.0,
        "sum": float(np.sum(shard.f)),
    }


def _read_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"sharded restart metadata not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _parallelization_from_metadata(value: dict[str, Any]) -> ParallelizationConfig:
    return ParallelizationConfig(
        n_procs_phi=int(value.get("n_procs_phi", 1)),
        n_procs_sp=int(value.get("n_procs_sp", 1)),
        n_procs_vp=int(value.get("n_procs_vp", 1)),
        n_procs_mu=int(value.get("n_procs_mu", 1)),
    )


def _validate_runtime_restart_parallelization(parallel: ParallelizationConfig) -> None:
    return None


def _global_shape_from_context(context: StaticContext) -> tuple[int, int, int, int, int]:
    return (
        int(context.run.mesh.n_points_phi),
        int(context.run.mesh.n_points_sp),
        int(context.equilibrium.mesh_plane.r.size),
        int(context.run.mesh.n_points_vp),
        int(context.run.mesh.n_points_mu),
    )


def _decode_slices(raw: dict[str, list[int | None]]) -> dict[str, tuple[int | None, int | None]]:
    return {str(key): (value[0], value[1]) for key, value in raw.items()}


def _local_shape_from_slices(
    global_shape: tuple[int, int, int, int, int],
    slices: dict[str, tuple[int | None, int | None]],
) -> tuple[int, int, int, int, int]:
    return (
        _slice_extent(slices["phi"], global_shape[0]),
        _slice_extent(slices["sp"], global_shape[1]),
        global_shape[2],
        _slice_extent(slices["vp"], global_shape[3]),
        _slice_extent(slices["mu"], global_shape[4]),
    )


def _slice_extent(pair: tuple[int | None, int | None], size: int) -> int:
    start = 0 if pair[0] is None else int(pair[0])
    stop = size if pair[1] is None else int(pair[1])
    return stop - start


def _slice_from_pair(pair: tuple[int | None, int | None]) -> slice:
    return slice(pair[0], pair[1])


def _normalized_pair(pair: tuple[int | None, int | None], size: int) -> tuple[int, int]:
    start = 0 if pair[0] is None else int(pair[0])
    stop = size if pair[1] is None else int(pair[1])
    return start, stop


def _distribution_slice_key(
    slices: dict[str, tuple[int | None, int | None]],
    global_shape: tuple[int, int, int, int, int],
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    return (
        _normalized_pair(slices["phi"], global_shape[0]),
        _normalized_pair(slices["sp"], global_shape[1]),
        _normalized_pair(slices["vp"], global_shape[3]),
        _normalized_pair(slices["mu"], global_shape[4]),
    )


def _distribution_index_key(
    index,
    global_shape: tuple[int, int, int, int, int],
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    return (
        _index_pair(index[0], global_shape[0]),
        _index_pair(index[1], global_shape[1]),
        _index_pair(index[3], global_shape[3]),
        _index_pair(index[4], global_shape[4]),
    )


def _shard_spec_from_distribution_index(
    index,
    global_shape: tuple[int, int, int, int, int],
) -> ShardSpec:
    phi = _slice_from_index(index[0], global_shape[0])
    sp = _slice_from_index(index[1], global_shape[1])
    vp = _slice_from_index(index[3], global_shape[3])
    mu = _slice_from_index(index[4], global_shape[4])
    return ShardSpec(
        rank=-1,
        coords=(-1, -1, -1, -1),
        phi=phi,
        sp=sp,
        vp=vp,
        mu=mu,
    )


def _slice_from_index(index, size: int) -> slice:
    start, stop = _index_pair(index, size)
    return slice(start, stop)


def _index_pair(index, size: int) -> tuple[int, int]:
    if isinstance(index, slice):
        return _normalized_pair((index.start, index.stop), size)
    value = int(index)
    return value, value + 1


def _slice_extent_from_index(index, size: int) -> int:
    if isinstance(index, slice):
        start, stop = _normalized_pair((index.start, index.stop), size)
        return stop - start
    return 1


def _read_state_scalars(path: Path) -> tuple[float, int]:
    with h5py.File(path, "r") as h5:
        return float(h5.attrs["time"]), int(h5.attrs["step_index"])


def _read_distribution_for_callback(
    index,
    global_shape: tuple[int, int, int, int, int],
    shard_to_file: dict[tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]], Path],
) -> np.ndarray:
    key = _distribution_index_key(index, global_shape)
    path = shard_to_file.get(key)
    if path is None:
        raise ValueError(f"no sharded restart rank file covers callback distribution slice {key}")
    with h5py.File(path, "r") as h5:
        species_names = tuple(str(name) for name in json.loads(h5.attrs["species_names_json"]))
        return np.stack(
            [
                np.asarray(h5["species"][name]["distribution"], dtype=np.float64)
                for name in species_names
            ],
            axis=1,
        )
