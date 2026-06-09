from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORLD_SIZE = 4
AXIS_2RANK_WORLD_SIZE = 2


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
    timeout_s = float(os.environ.get("GENEJAX_PHI_SHARD_4RANK_TIMEOUT_S", "300"))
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
        env["PYTHONPATH"] = _prepend_pythonpath(str(ROOT / "src"), env.get("PYTHONPATH"))
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "tests" / "helpers" / "phi_sharding_4rank_child.py"),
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


@pytest.mark.performance
@pytest.mark.parametrize("axis", ("phi", "sp", "vp", "mu"))
def test_static_rhs_axis_2rank_sharding_matches_reference_on_cpu_processes(tmp_path: Path, axis: str) -> None:
    if os.environ.get("GENEJAX_RUN_AXIS_SHARD_2RANK_CPU_TEST") != "1":
        pytest.skip("set GENEJAX_RUN_AXIS_SHARD_2RANK_CPU_TEST=1 to run 2-rank CPU axis sharding tests")

    output_dir = tmp_path / f"{axis}_2rank"
    output_dir.mkdir()
    try:
        port = _unused_local_port()
    except PermissionError as exc:
        pytest.skip(f"localhost coordinator port binding is unavailable: {exc}")
    timeout_s = float(os.environ.get("GENEJAX_AXIS_SHARD_2RANK_TIMEOUT_S", "300"))
    coordinator = f"127.0.0.1:{port}"
    base_env = os.environ.copy()
    base_env.update(
        {
            "GENEJAX_JAX_COORDINATOR_ADDRESS": coordinator,
            "GENEJAX_JAX_COORDINATOR_BIND_ADDRESS": coordinator,
            "GENEJAX_JAX_NUM_PROCESSES": str(AXIS_2RANK_WORLD_SIZE),
            "JAX_PLATFORMS": "cpu",
            "JAX_ENABLE_X64": "1",
            "TF_CPP_MIN_LOG_LEVEL": base_env.get("TF_CPP_MIN_LOG_LEVEL", "1"),
            "XLA_FLAGS": "--xla_force_host_platform_device_count=1",
        }
    )

    procs: list[subprocess.Popen[str]] = []
    for rank in range(AXIS_2RANK_WORLD_SIZE):
        env = base_env.copy()
        env["GENEJAX_JAX_PROCESS_ID"] = str(rank)
        env["PYTHONPATH"] = _prepend_pythonpath(str(ROOT / "src"), env.get("PYTHONPATH"))
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "tests" / "helpers" / "axis_sharding_2rank_child.py"),
                    str(ROOT),
                    str(output_dir),
                    str(rank),
                    str(AXIS_2RANK_WORLD_SIZE),
                    axis,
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

    reports = [_read_rank_report(output_dir, rank) for rank in range(AXIS_2RANK_WORLD_SIZE)]
    assert {report["axis"] for report in reports} == {axis}
    assert {report["process_index"] for report in reports} == set(range(AXIS_2RANK_WORLD_SIZE))
    assert {report["process_count"] for report in reports} == {AXIS_2RANK_WORLD_SIZE}
    assert {report["global_device_count"] for report in reports} == {AXIS_2RANK_WORLD_SIZE}
    assert {report["local_device_count"] for report in reports} == {1}
    assert sum(report["addressable_shards"] for report in reports) == AXIS_2RANK_WORLD_SIZE
    assert all(report["allclose"] for report in reports), reports
    assert any(report["materialized_allclose"] for report in reports), reports
    assert max(report["max_abs"] for report in reports) <= 1.0e-10
    assert max(report["max_rel"] for report in reports) <= 1.0e-10


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _prepend_pythonpath(path: str, current: str | None) -> str:
    if current:
        return f"{path}{os.pathsep}{current}"
    return path


class _ProcessOutputs:
    def __init__(self, stdout: list[str], stderr: list[str]):
        self.stdout = stdout
        self.stderr = stderr


def _communicate_all(procs: list[subprocess.Popen[str]], *, timeout_s: float) -> _ProcessOutputs:
    deadline = time.monotonic() + timeout_s
    stdout: list[str | None] = [None] * len(procs)
    stderr: list[str | None] = [None] * len(procs)

    while True:
        for rank, proc in enumerate(procs):
            if stdout[rank] is None and proc.poll() is not None:
                stdout[rank], stderr[rank] = proc.communicate()

        if all(out is not None for out in stdout):
            return _ProcessOutputs(
                [out or "" for out in stdout],
                [err or "" for err in stderr],
            )

        failed = [proc for proc in procs if proc.returncode not in (None, 0)]
        if failed:
            _terminate_unfinished(procs)
            for rank, proc in enumerate(procs):
                if stdout[rank] is None:
                    stdout[rank], stderr[rank] = proc.communicate()
            return _ProcessOutputs(
                [out or "" for out in stdout],
                [err or "" for err in stderr],
            )

        if time.monotonic() >= deadline:
            _terminate_unfinished(procs)
            for rank, proc in enumerate(procs):
                if stdout[rank] is None:
                    stdout[rank], stderr[rank] = proc.communicate()
            detail = "\n\n".join(
                f"rank {rank} returncode={proc.returncode}\nstdout:\n{out or ''}\nstderr:\n{err or ''}"
                for rank, (proc, out, err) in enumerate(zip(procs, stdout, stderr, strict=True))
            )
            raise AssertionError(f"distributed CPU sharding test timed out after {timeout_s:.1f}s\n{detail}") from None

        time.sleep(0.1)


def _terminate_unfinished(procs: list[subprocess.Popen[str]]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
    time.sleep(1.0)
    for proc in procs:
        if proc.poll() is None:
            proc.kill()


def _read_rank_report(output_dir: Path, rank: int) -> dict[str, Any]:
    path = output_dir / f"rank_{rank}.json"
    if not path.exists():
        raise AssertionError(f"missing rank report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
