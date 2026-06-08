from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from genejax.jax.distributed import initialize_jax_distributed_from_environment
from genejax.jax.operators import static_rhs, static_rhs_phi_sharded_spmd

jax.config.update("jax_enable_x64", True)


class _StaticWithTwoHaloPhiStencil:
    field_solver_arrays = {}
    static_species_params = "species"
    static_arrays = "arrays"
    static_prefactors = "prefactors"

    def static_toroidal_kernel(
        self,
        f,
        phi,
        apar,
        bpar,
        _species_params,
        _arrays,
        _prefactors,
    ):
        field_term = _field_term(phi, apar, bpar)
        return (
            1.3 * f
            + 0.2 * jnp.roll(f, 1, axis=0)
            - 0.1 * jnp.roll(f, -1, axis=0)
            + 0.07 * jnp.roll(f, 2, axis=0)
            - 0.03 * jnp.roll(f, -2, axis=0)
            + field_term
        )

    def static_toroidal_center_kernel(
        self,
        f_window,
        phi_window,
        apar_window,
        bpar_window,
        _species_params,
        _arrays,
        _prefactors,
        *,
        local_start,
        local_size,
    ):
        start = int(local_start)
        stop = start + int(local_size)
        center = slice(start, stop)
        return (
            1.3 * f_window[center]
            + 0.2 * f_window[start - 1 : stop - 1]
            - 0.1 * f_window[start + 1 : stop + 1]
            + 0.07 * f_window[start - 2 : stop - 2]
            - 0.03 * f_window[start + 2 : stop + 2]
            + _field_term(phi_window[center], apar_window[center], bpar_window[center])
        )


def _field_term(phi, apar, bpar):
    return (0.01 * phi + 0.02 * apar - 0.005 * bpar)[:, None, :, None, None]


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


def _run(output_dir: Path, expected_rank: int, world_size: int) -> int:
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

    mesh = Mesh(np.asarray(devices, dtype=object).reshape((world_size,)), ("phi",))
    f_sharding = NamedSharding(mesh, P("phi", None, None, None, None))
    field_sharding = NamedSharding(mesh, P("phi", None))

    shape = (16, 2, 5, 3, 2)
    f_host = (np.arange(np.prod(shape), dtype=np.float64).reshape(shape) - 17.0) / 31.0
    phi_host = np.linspace(-0.5, 0.7, shape[0] * shape[2], dtype=np.float64).reshape((shape[0], shape[2]))
    apar_host = phi_host + 0.25
    bpar_host = 0.5 * phi_host - 0.125

    static = _StaticWithTwoHaloPhiStencil()
    reference = static_rhs(
        jnp.asarray(f_host),
        jnp.asarray(phi_host),
        jnp.asarray(apar_host),
        jnp.asarray(bpar_host),
        static,
    )
    reference.block_until_ready()

    f = _make_global_array(f_host, f_sharding)
    phi = _make_global_array(phi_host, field_sharding)
    apar = _make_global_array(apar_host, field_sharding)
    bpar = _make_global_array(bpar_host, field_sharding)
    rhs = static_rhs_phi_sharded_spmd(f, phi, apar, bpar, static, mesh)
    rhs.block_until_ready()

    max_abs = 0.0
    max_rel = 0.0
    allclose = True
    shards = []
    for shard in rhs.addressable_shards:
        phi_slice = shard.index[0]
        shard_max_abs, shard_max_rel, shard_allclose = _compare(shard.data, reference[phi_slice])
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
        "process_index": process_index,
        "process_count": process_count,
        "local_device_count": len(local_devices),
        "global_device_count": len(devices),
        "addressable_shards": len(rhs.addressable_shards),
        "max_abs": max_abs,
        "max_rel": max_rel,
        "allclose": allclose,
        "shards": shards,
    }
    (output_dir / f"rank_{process_index}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    multihost_utils.sync_global_devices("phi_sharding_4rank_cpu_test_done")
    jax.distributed.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 4:
        raise ValueError("usage: phi_sharding_4rank_child.py REPO_ROOT OUTPUT_DIR EXPECTED_RANK WORLD_SIZE")
    _repo_root = Path(args[0])
    output_dir = Path(args[1])
    expected_rank = int(args[2])
    world_size = int(args[3])
    del _repo_root

    try:
        return _run(output_dir, expected_rank, world_size)
    except Exception as exc:
        error = {
            "rank": expected_rank,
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
