from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from phi_distributed_case import write_phi_case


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
