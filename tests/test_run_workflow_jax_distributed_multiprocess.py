from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from phi_distributed_case import write_phi_case
from test_run_workflow import _write_case


@pytest.mark.jax_distributed
@pytest.mark.parametrize("axis,solver,parts,scheme", [("phi", "direct", 2, "rk4"), ("phi", "hypre", 3, "rk4"), ("phi", "hypre", 3, "ferk4"), ("v_parallel", "direct", 2, "rk4"), ("mu", "direct", 2, "rk4"), ("species", "direct", 2, "rk4")])
def test_jax_distributed_axis_gate(tmp_path: Path, axis: str, solver: str, parts: int, scheme: str) -> None:
    if os.environ.get("JAX_DISTRIBUTED_MULTIPROCESS") != "1":
        pytest.skip("set JAX_DISTRIBUTED_MULTIPROCESS=1 to run the multi-process JAX gates")
    pytest.importorskip("jax")

    del tmp_path
    tmp_root = Path(tempfile.mkdtemp(prefix=f"genejax_jaxdist_{axis}_", dir="/tmp"))
    case_dir = tmp_root / "case"
    case_dir.mkdir(parents=True, exist_ok=True)
    params = write_phi_case(case_dir) if axis == "phi" else _write_case(case_dir, n_timesteps=1)
    if scheme == "ferk4":
        params.write_text(params.read_text().replace("'rk4'", "'ferk4'").replace('n_timesteps = 2', 'n_timesteps = 6'))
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
                solver,
                str(parts),
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for process_id in range(parts)
    ]
    outputs = []
    try:
        for process in processes:
            stdout, _stderr = process.communicate(timeout=300)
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


@pytest.mark.jax_distributed
def test_phi_species_multihost(tmp_path):
    if os.environ.get("JAX_DISTRIBUTED_MULTIPROCESS") != "1":
        pytest.skip("set JAX_DISTRIBUTED_MULTIPROCESS=1")
    if os.environ.get("JAX_PLATFORMS") != "cuda":
        pytest.skip("JAX 0.4.34 global-mesh multiprocess execution requires GPUs")
    params = write_phi_case(tmp_path, n_phi=4)
    coordinator = f"127.0.0.1:{_free_port()}"
    worker = Path(__file__).with_name("phi_species_multihost_worker.py")
    env = {**os.environ, "PYTHONPATH": _pythonpath_with_tests(),
           "JAX_PLATFORMS": "cuda"}
    processes = [subprocess.Popen([sys.executable, "-u", str(worker), str(rank),
                 coordinator, str(params)], env={**env, "CUDA_VISIBLE_DEVICES": f"{2*rank},{2*rank+1}"}, stdout=subprocess.PIPE,
                 stderr=subprocess.STDOUT, text=True) for rank in range(2)]
    try:
        outputs = [p.communicate(timeout=300)[0] for p in processes]
        assert all(p.returncode == 0 for p in processes), "\n".join(outputs)
        assert all("numerical gate passed" in output for output in outputs)
    finally:
        for p in processes:
            if p.poll() is None:
                p.kill()
            p.wait()


def _pythonpath_with_tests() -> str:
    root = Path(__file__).resolve().parents[1]
    entries = [str(root / "src"), str(root / "tests")]
    existing = os.environ.get("PYTHONPATH")
    if existing:
        entries.append(existing)
    return os.pathsep.join(entries)
