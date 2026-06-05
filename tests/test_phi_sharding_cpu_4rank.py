from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORLD_SIZE = 4


@pytest.mark.performance
def test_static_rhs_phi_sharding_matches_reference_on_four_cpu_ranks(tmp_path: Path) -> None:
    if os.environ.get("GENEJAX_RUN_PHI_SHARD_4RANK_CPU_TEST") != "1":
        pytest.skip("set GENEJAX_RUN_PHI_SHARD_4RANK_CPU_TEST=1 to run the 4-rank CPU phi-sharding test")

    output_dir = tmp_path / "phi_4rank"
    output_dir.mkdir()
    try:
        port = _unused_local_port()
    except PermissionError as exc:
        pytest.skip(f"localhost coordinator port binding is unavailable: {exc}")
    timeout_s = float(os.environ.get("GENEJAX_PHI_SHARD_4RANK_TIMEOUT_S", "120"))
    coordinator = f"127.0.0.1:{port}"
    base_env = os.environ.copy()
    base_env.update(
        {
            "GENEJAX_JAX_COORDINATOR_ADDRESS": coordinator,
            "GENEJAX_JAX_COORDINATOR_BIND_ADDRESS": coordinator,
            "GENEJAX_JAX_NUM_PROCESSES": str(WORLD_SIZE),
            "JAX_PLATFORMS": "cpu",
            "JAX_ENABLE_X64": "1",
            "TF_CPP_MIN_LOG_LEVEL": base_env.get("TF_CPP_MIN_LOG_LEVEL", "1"),
            "XLA_FLAGS": "--xla_force_host_platform_device_count=1",
        }
    )

    procs: list[subprocess.Popen[str]] = []
    for rank in range(WORLD_SIZE):
        env = base_env.copy()
        env["GENEJAX_JAX_PROCESS_ID"] = str(rank)
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    _FOUR_RANK_CHILD,
                    str(ROOT),
                    str(output_dir),
                    str(rank),
                    str(WORLD_SIZE),
                ],
                cwd=ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        )

    outputs = _communicate_all(procs, timeout_s=timeout_s)
    failures = [
        (rank, proc.returncode, stdout, stderr)
        for rank, (proc, stdout, stderr) in enumerate(zip(procs, outputs.stdout, outputs.stderr, strict=True))
        if proc.returncode != 0
    ]
    if failures:
        detail = "\n\n".join(
            f"rank {rank} failed with exit code {code}\nstdout:\n{stdout}\nstderr:\n{stderr}"
            for rank, code, stdout, stderr in failures
        )
        raise AssertionError(detail)

    reports = [_read_rank_report(output_dir, rank) for rank in range(WORLD_SIZE)]
    assert {report["process_index"] for report in reports} == set(range(WORLD_SIZE))
    assert {report["process_count"] for report in reports} == {WORLD_SIZE}
    assert {report["global_device_count"] for report in reports} == {WORLD_SIZE}
    assert {report["local_device_count"] for report in reports} == {1}
    assert sum(report["addressable_shards"] for report in reports) == WORLD_SIZE
    assert all(report["allclose"] for report in reports), reports
    assert max(report["max_abs"] for report in reports) <= 1.0e-10
    assert max(report["max_rel"] for report in reports) <= 1.0e-10


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ProcessOutputs:
    def __init__(self, stdout: list[str], stderr: list[str]):
        self.stdout = stdout
        self.stderr = stderr


def _communicate_all(procs: list[subprocess.Popen[str]], *, timeout_s: float) -> _ProcessOutputs:
    deadline = time.monotonic() + timeout_s
    stdout: list[str] = []
    stderr: list[str] = []
    try:
        for proc in procs:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, timeout_s)
            out, err = proc.communicate(timeout=remaining)
            stdout.append(out)
            stderr.append(err)
    except subprocess.TimeoutExpired:
        for proc in procs:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
        time.sleep(1.0)
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
        for proc in procs[len(stdout) :]:
            out, err = proc.communicate()
            stdout.append(out)
            stderr.append(err)
        detail = "\n\n".join(
            f"rank {rank} returncode={proc.returncode}\nstdout:\n{out}\nstderr:\n{err}"
            for rank, (proc, out, err) in enumerate(zip(procs, stdout, stderr, strict=True))
        )
        raise AssertionError(f"4-rank CPU phi-sharding test timed out after {timeout_s:.1f}s\n{detail}")
    return _ProcessOutputs(stdout, stderr)


def _read_rank_report(output_dir: Path, rank: int) -> dict[str, Any]:
    path = output_dir / f"rank_{rank}.json"
    if not path.exists():
        raise AssertionError(f"missing rank report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


_FOUR_RANK_CHILD = textwrap.dedent(
    r"""
    from __future__ import annotations

    import json
    import sys
    import traceback
    from pathlib import Path

    repo_root = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    expected_rank = int(sys.argv[3])
    world_size = int(sys.argv[4])

    sys.path.insert(0, str(repo_root / "src"))

    import jax

    jax.config.update("jax_enable_x64", True)

    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from genejax.jax.distributed import initialize_jax_distributed_from_environment
    from genejax.jax.operators import static_rhs
    from genejax.jax.operators import static_rhs_phi_sharded_spmd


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


    def _run():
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

        from jax.experimental import multihost_utils

        multihost_utils.sync_global_devices("phi_sharding_4rank_cpu_test_done")
        jax.distributed.shutdown()
        return 0


    try:
        _exit_code = _run()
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
    raise SystemExit(_exit_code)
    """
)
