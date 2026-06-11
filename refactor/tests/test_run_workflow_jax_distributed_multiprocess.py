from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from test_run_workflow import _write_case


@pytest.mark.jax_distributed
@pytest.mark.parametrize("axis", ["phi", "v_parallel", "mu", "species"])
def test_jax_distributed_two_process_axis_gate(tmp_path: Path, axis: str) -> None:
    if os.environ.get("JAX_DISTRIBUTED_MULTIPROCESS") != "1":
        pytest.skip("set JAX_DISTRIBUTED_MULTIPROCESS=1 to run the two-process JAX gate")
    pytest.importorskip("jax")

    del tmp_path
    tmp_root = Path(tempfile.mkdtemp(prefix=f"genejax_refactor_jaxdist_{axis}_", dir="/tmp"))
    case_dir = tmp_root / "case"
    case_dir.mkdir(parents=True, exist_ok=True)
    params = _write_case(case_dir, n_timesteps=1)
    out_dir = tmp_root / f"jax_distributed_{axis}"
    coordinator = f"127.0.0.1:{_free_port()}"
    worker = Path(__file__).with_name("jax_distributed_gate_worker.py")
    env = {
        **os.environ,
        "PYTHONPATH": _pythonpath_with_tests(),
        "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS", "cpu"),
    }

    processes = [
        subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(worker),
                str(process_id),
                coordinator,
                str(params.parent),
                str(out_dir),
                axis,
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for process_id in (0, 1)
    ]
    outputs = []
    try:
        for process in processes:
            stdout, _stderr = process.communicate(timeout=120)
            outputs.append(stdout)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()

    failures = [
        f"process {index} exited {process.returncode}\n{outputs[index]}"
        for index, process in enumerate(processes)
        if process.returncode != 0
    ]
    assert not failures, "\n".join(failures)
    assert all(f"axis={axis}" in output for output in outputs)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _pythonpath_with_tests() -> str:
    root = Path(__file__).resolve().parents[1]
    entries = [str(root / "src"), str(root / "tests")]
    existing = os.environ.get("PYTHONPATH")
    if existing:
        entries.append(existing)
    return os.pathsep.join(entries)
