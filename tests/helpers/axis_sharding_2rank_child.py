from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import NamedTuple
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils

from genejax.jax.distributed import (
    initialize_jax_distributed_from_environment,
    make_runtime_mesh,
    runtime_shardings,
)
from genejax.jax.operators import centered_vp_terms, static_rhs, static_rhs_sharded_spmd
from genejax.jax.sharding import RuntimeShardingConfig, make_runtime_layout
from genejax.jax.types import JaxState
from genejax.workflows.jax_runtime import from_jax_state
from genejax.workflows.run.materialize import (
    materialize_runtime_state_for_output as _materialize_runtime_state_for_output,
)

jax.config.update("jax_enable_x64", True)


class _StaticForAxisSharding(NamedTuple):
    static_species_params: object
    static_arrays: dict[str, object]
    ohms_arrays: dict[str, object]
    static_prefactors: dict[str, object]
    field_solver_arrays: dict[str, object]

    def static_toroidal_kernel(
        self,
        f,
        phi,
        apar,
        bpar,
        species_params,
        arrays,
        prefactors,
    ):
        return (
            _local_base(f, phi, apar, bpar, species_params, arrays)
            + 0.2 * jnp.roll(f, 1, axis=0)
            - 0.1 * jnp.roll(f, -1, axis=0)
            + 0.07 * jnp.roll(f, 2, axis=0)
            - 0.03 * jnp.roll(f, -2, axis=0)
            + 0.01 * prefactors["rhs_scale"] * f
        )

    def static_toroidal_kernel_with_vp_terms(
        self,
        f,
        phi,
        apar,
        bpar,
        dfdvp,
        hyp_vp,
        species_params,
        arrays,
        prefactors,
    ):
        return (
            self.static_toroidal_kernel(f, phi, apar, bpar, species_params, arrays, prefactors)
            + 0.13 * dfdvp
            - 0.04 * hyp_vp
        )

    def static_toroidal_center_kernel(
        self,
        f_window,
        phi_window,
        apar_window,
        bpar_window,
        species_params,
        arrays,
        prefactors,
        *,
        local_start,
        local_size,
    ):
        start = int(local_start)
        stop = start + int(local_size)
        center = slice(start, stop)
        f_center = f_window[center]
        return (
            _local_base(
                f_center,
                phi_window[center],
                apar_window[center],
                bpar_window[center],
                species_params,
                arrays,
            )
            + 0.2 * f_window[start - 1 : stop - 1]
            - 0.1 * f_window[start + 1 : stop + 1]
            + 0.07 * f_window[start - 2 : stop - 2]
            - 0.03 * f_window[start + 2 : stop + 2]
            + 0.01 * prefactors["rhs_scale"] * f_center
        )

    def static_toroidal_center_kernel_with_vp_terms(
        self,
        f_window,
        phi_window,
        apar_window,
        bpar_window,
        dfdvp_window,
        hyp_vp_window,
        species_params,
        arrays,
        prefactors,
        *,
        local_start,
        local_size,
    ):
        start = int(local_start)
        stop = start + int(local_size)
        return (
            self.static_toroidal_center_kernel(
                f_window,
                phi_window,
                apar_window,
                bpar_window,
                species_params,
                arrays,
                prefactors,
                local_start=local_start,
                local_size=local_size,
            )
            + 0.13 * dfdvp_window[start:stop]
            - 0.04 * hyp_vp_window[start:stop]
        )


def _local_base(f, phi, apar, bpar, species_params, arrays):
    species_term = species_params[:, 0][None, :, None, None, None]
    vp_term = arrays["vp"][None, None, None, :, None]
    mu_term = arrays["mu"][None, None, None, None, :]
    field_term = (0.01 * phi + 0.02 * apar - 0.005 * bpar)[:, None, :, None, None]
    return 0.9 * f + 0.05 * species_term + 0.015 * vp_term - 0.02 * mu_term + field_term


def _make_global_array(host_array, sharding):
    return jax.make_array_from_callback(
        host_array.shape,
        sharding,
        lambda index: np.asarray(host_array[index]),
    )


def _compare(actual, expected):
    actual_np = np.asarray(actual)
    expected_np = np.asarray(expected)
    diff = np.abs(actual_np - expected_np)
    denom = np.maximum(np.abs(expected_np), np.asarray(1.0e-14, dtype=expected_np.dtype))
    max_abs = float(np.max(diff)) if diff.size else 0.0
    max_rel = float(np.max(diff / denom)) if diff.size else 0.0
    allclose = bool(np.allclose(actual_np, expected_np, atol=1.0e-10, rtol=1.0e-10))
    return max_abs, max_rel, allclose


def _config_for_axis(axis_name):
    if axis_name == "phi":
        return RuntimeShardingConfig(phi=2)
    if axis_name == "sp":
        return RuntimeShardingConfig(sp=2)
    if axis_name == "vp":
        return RuntimeShardingConfig(vp=2)
    if axis_name == "mu":
        return RuntimeShardingConfig(mu=2)
    raise ValueError(f"unsupported test axis {axis_name!r}")


def _run(output_dir: Path, expected_rank: int, world_size: int, axis: str) -> int:
    initialize_jax_distributed_from_environment()
    process_index = int(jax.process_index())
    process_count = int(jax.process_count())
    if process_index != expected_rank:
        raise RuntimeError(f"expected rank {expected_rank}, got {process_index}")
    if process_count != world_size:
        raise RuntimeError(f"expected process_count {world_size}, got {process_count}")

    devices = jax.devices()
    local_devices = jax.local_devices()
    if len(devices) != world_size:
        raise RuntimeError(f"expected {world_size} global devices, got {len(devices)}: {devices}")
    if len(local_devices) != 1:
        raise RuntimeError(f"expected one local CPU device, got {len(local_devices)}: {local_devices}")

    config = _config_for_axis(axis)
    mesh = make_runtime_mesh(config)
    layout = make_runtime_layout(config, mesh)
    shardings = runtime_shardings(mesh, config)

    shape = (8, 2, 5, 8, 4)
    f_host = (np.arange(np.prod(shape), dtype=np.float64).reshape(shape) - 21.0) / 37.0
    phi_host = np.linspace(-0.5, 0.7, shape[0] * shape[2], dtype=np.float64).reshape((shape[0], shape[2]))
    apar_host = phi_host + 0.25
    bpar_host = 0.5 * phi_host - 0.125

    static = _StaticForAxisSharding(
        static_species_params=jnp.asarray([[0.75], [1.25]], dtype=jnp.float64),
        static_arrays={
            "vp": jnp.linspace(-1.5, 1.5, shape[3], dtype=jnp.float64),
            "mu": jnp.linspace(0.1, 0.7, shape[4], dtype=jnp.float64),
        },
        ohms_arrays={
            "vp": jnp.linspace(-1.5, 1.5, shape[3], dtype=jnp.float64),
        },
        static_prefactors={
            "rhs_scale": jnp.asarray(1.0, dtype=jnp.float64),
            "prefac_hyp_vp": jnp.asarray(0.025, dtype=jnp.float64),
        },
        field_solver_arrays={},
    )
    f_ref = jnp.asarray(f_host)
    phi_ref = jnp.asarray(phi_host)
    apar_ref = jnp.asarray(apar_host)
    bpar_ref = jnp.asarray(bpar_host)
    if axis == "vp":
        dfdvp, hyp_vp = centered_vp_terms(f_ref, static)
        reference = static_rhs(f_ref, phi_ref, apar_ref, bpar_ref, static, dfdvp=dfdvp, hyp_vp=hyp_vp)
    else:
        reference = static_rhs(f_ref, phi_ref, apar_ref, bpar_ref, static)
    reference.block_until_ready()

    f = _make_global_array(f_host, shardings["f"])
    phi = _make_global_array(phi_host, shardings["field"])
    apar = _make_global_array(apar_host, shardings["field"])
    bpar = _make_global_array(bpar_host, shardings["field"])
    rhs = static_rhs_sharded_spmd(f, phi, apar, bpar, static, layout)
    rhs.block_until_ready()
    materialized = _materialize_runtime_state_for_output(
        JaxState(
            time=jnp.asarray(0.0, dtype=jnp.float64),
            step_index=jnp.asarray(0, dtype=jnp.int32),
            f=f,
            phi=phi,
            apar=apar,
            bpar=bpar,
        ),
        SimpleNamespace(
            run=SimpleNamespace(
                mesh=SimpleNamespace(n_points_phi=shape[0]),
                species=tuple(SimpleNamespace(name=f"species_{index}") for index in range(shape[1])),
            ),
            metadata={},
        ),
        from_jax_state=from_jax_state,
    )
    materialized_allclose = False
    if process_index == 0:
        materialized_allclose = bool(
            materialized is not None
            and np.allclose(materialized.fields.phi, phi_host)
            and np.allclose(materialized.fields.apar, apar_host)
            and np.allclose(materialized.fields.bpar, bpar_host)
            and all(
                np.allclose(materialized.species[index].distribution, f_host[:, index, :, :, :])
                for index in range(shape[1])
            )
        )

    max_abs = 0.0
    max_rel = 0.0
    allclose = True
    shards = []
    for shard in rhs.addressable_shards:
        shard_max_abs, shard_max_rel, shard_allclose = _compare(shard.data, reference[shard.index])
        max_abs = max(max_abs, shard_max_abs)
        max_rel = max(max_rel, shard_max_rel)
        allclose = allclose and shard_allclose
        shards.append(
            {
                "index": str(shard.index),
                "device": str(shard.device),
                "shape": list(shard.data.shape),
                "max_abs": shard_max_abs,
                "max_rel": shard_max_rel,
                "allclose": shard_allclose,
            }
        )

    report = {
        "axis": axis,
        "mesh_shape": dict(mesh.shape),
        "process_index": process_index,
        "process_count": process_count,
        "local_device_count": len(local_devices),
        "global_device_count": len(devices),
        "addressable_shards": len(rhs.addressable_shards),
        "max_abs": max_abs,
        "max_rel": max_rel,
        "allclose": allclose,
        "materialized_allclose": materialized_allclose,
        "shards": shards,
    }
    (output_dir / f"rank_{process_index}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    multihost_utils.sync_global_devices(f"axis_sharding_2rank_cpu_test_{axis}_done")
    jax.distributed.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 5:
        raise ValueError(
            "usage: axis_sharding_2rank_child.py REPO_ROOT OUTPUT_DIR EXPECTED_RANK WORLD_SIZE AXIS"
        )
    _repo_root = Path(args[0])
    output_dir = Path(args[1])
    expected_rank = int(args[2])
    world_size = int(args[3])
    axis = str(args[4])
    del _repo_root

    try:
        return _run(output_dir, expected_rank, world_size, axis)
    except Exception as exc:
        error = {
            "rank": expected_rank,
            "axis": axis,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
        (output_dir / f"rank_{expected_rank}.error.json").write_text(
            json.dumps(error, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            jax.distributed.shutdown()
        except Exception:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
