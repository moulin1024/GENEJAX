"""Allocator launch policies must not inherit a previous run's memory mode."""
import os
from pathlib import Path
import subprocess
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/configure_memory_allocator.sh"

def configure(**updates):
    env = dict(os.environ, XLA_CLIENT_MEM_FRACTION="9", TF_FORCE_UNIFIED_MEMORY="true",
               XLA_PYTHON_CLIENT_ALLOCATOR="platform", GENEJAX_MEMORY_MODE="minimum")
    env.pop("GENEJAX_UNIFIED_MEMORY_FRACTION", None)
    env.pop("GENEJAX_HBM_FRACTION", None)
    env.update(updates)
    return subprocess.run(["bash", "-c", 'source "$1" || exit $?; env', "bash", str(SCRIPT)],
                          env=env, capture_output=True, text=True)

@pytest.mark.parametrize("mode,allocator,preallocate,fraction", [
    ("default", "default", "true", "0.90"),
    ("platform", "platform", "false", "0.90"),
    ("unified", "bfc", "false", "2.0")])
def test_policy(mode, allocator, preallocate, fraction):
    result = configure(GENEJAX_MEMORY_ALLOCATOR=mode)
    assert result.returncode == 0, result.stderr
    env = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    assert env["XLA_PYTHON_CLIENT_ALLOCATOR"] == allocator
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == preallocate
    assert env["XLA_PYTHON_CLIENT_MEM_FRACTION"] == fraction
    assert "XLA_CLIENT_MEM_FRACTION" not in env
    assert (env.get("TF_FORCE_UNIFIED_MEMORY") == "true") == (mode == "unified")

@pytest.mark.parametrize("fraction", ["0.9", "1", "2.1", "nan", "inf", "invalid"])
def test_invalid_unified_fraction(fraction):
    assert configure(GENEJAX_MEMORY_ALLOCATOR="unified",
                     GENEJAX_UNIFIED_MEMORY_FRACTION=fraction).returncode != 0

def test_unified_requires_minimum():
    assert configure(GENEJAX_MEMORY_ALLOCATOR="unified", GENEJAX_MEMORY_MODE="bounded").returncode != 0

def test_hbm_residual_rejects_unified():
    result = configure(GENEJAX_MEMORY_ALLOCATOR="unified", GENEJAX_LSRK_RESIDUAL_STORAGE="hbm")
    assert result.returncode != 0
    assert "non-unified" in result.stderr

@pytest.mark.parametrize("mode", ["default", "platform"])
def test_hbm_residual_accepts_device_allocators(mode):
    result = configure(GENEJAX_MEMORY_ALLOCATOR=mode, GENEJAX_LSRK_RESIDUAL_STORAGE="hbm")
    assert result.returncode == 0, result.stderr
    assert "TF_FORCE_UNIFIED_MEMORY=" not in result.stdout

def test_unknown_allocator():
    assert configure(GENEJAX_MEMORY_ALLOCATOR="typo").returncode != 0

def test_explicit_hbm_fraction():
    result = configure(GENEJAX_MEMORY_ALLOCATOR='default',GENEJAX_HBM_FRACTION='0.95')
    assert result.returncode == 0, result.stderr
    assert 'XLA_PYTHON_CLIENT_MEM_FRACTION=0.95\n' in result.stdout
    assert 'XLA_PYTHON_CLIENT_PREALLOCATE=true\n' in result.stdout

@pytest.mark.parametrize('fraction',['0','1','0.98','nan','inf','invalid'])
def test_invalid_hbm_fraction(fraction):
    assert configure(GENEJAX_MEMORY_ALLOCATOR='default',GENEJAX_HBM_FRACTION=fraction).returncode != 0
