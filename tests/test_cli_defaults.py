from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from genejax.workflows import memory_profile_cli, profile_cli, run_cli
from genejax.jax.sharding import RuntimeShardingConfig

ROOT = Path(__file__).resolve().parents[1]


def _load_tool_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_user_facing_runtime_clis_default_to_multigrid(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt"])
    run_args = run_cli.parse_args()
    assert run_args.field_solver == "multigrid"

    monkeypatch.setattr(sys, "argv", ["genejax.profile", "params_in.txt"])
    profile_args = profile_cli.parse_args()
    assert profile_args.field_solver == "multigrid"
    assert not hasattr(profile_args, "ohms_law_backend")

    monkeypatch.setattr(sys, "argv", ["genejax.memory", "params_in.txt"])
    memory_args = memory_profile_cli.parse_args()
    assert memory_args.field_solver == "multigrid"
    assert not hasattr(memory_args, "ohms_law_backend")


def test_run_cli_sharded_fast_jit_defaults(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt"])
    run_cli.parse_args()


def test_run_cli_rejects_precompile_only(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--precompile-only"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


def test_run_cli_rejects_removed_step_diagnostics(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--step-diagnostics"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


def test_run_cli_rejects_removed_section_blocking(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--section-blocking"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


def test_run_cli_rejects_removed_section_mu_chunk_size(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--section-mu-chunk-size", "5"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


def test_run_cli_rejects_removed_skip_initial_field_solve(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--skip-initial-field-solve"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


def test_run_cli_rejects_no_precompile(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--no-precompile"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


def test_run_cli_rejects_removed_overwrite(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--overwrite"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


def test_run_cli_rejects_removed_params_alias(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "--params", "params_in.txt"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


def test_run_cli_rejects_removed_summary_override(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--summary", "summary.json"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


def test_run_cli_rejects_independent_ohms_backend(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--ohms-law-backend", "direct"])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--n-timesteps", "1"),
        ("--dt", "1e-4"),
        ("--initial-perturbation", "none"),
        ("--phi-partitions", "2"),
        ("--iterative-maxiter", "15"),
        ("--iterative-atol", "1e-10"),
        ("--equilibrium", "TCV-X21.nc"),
        ("--mesh", "mesh.nc"),
        ("--input-restart", "restart_initial.h5"),
        ("--spline-backend", "parallax-numpy"),
        ("--rk4-substeps", "1"),
        ("--gmg-preconditioner-precision", "fp32"),
        ("--field-solve-distribution", "owner_broadcast"),
        ("--gmg-presweeps", "2"),
        ("--gmg-postsweeps", "2"),
        ("--gmg-coarsest-sweeps", "10"),
    ],
)
def test_run_cli_rejects_namelist_owned_overrides(monkeypatch, flag: str, value: str) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", flag, value])

    with pytest.raises(SystemExit):
        run_cli.parse_args()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--params", "params_in.txt"),
        ("--initial-perturbation", "none"),
        ("--phi-partitions", "2"),
        ("--input-restart", "restart_initial.h5"),
        ("--spline-backend", "parallax-numpy"),
        ("--rk4-substeps", "1"),
        ("--ohms-law-backend", "direct"),
        ("--iterative-atol", "1e-10"),
        ("--iterative-maxiter", "15"),
        ("--gmg-preconditioner-precision", "fp32"),
        ("--field-solve-distribution", "owner_broadcast"),
        ("--gmg-presweeps", "2"),
        ("--gmg-postsweeps", "2"),
        ("--gmg-coarsest-sweeps", "10"),
    ],
)
def test_profile_cli_rejects_namelist_owned_overrides(monkeypatch, flag: str, value: str) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.profile", "params_in.txt", flag, value])

    with pytest.raises(SystemExit):
        profile_cli.parse_args()


@pytest.mark.parametrize(
    "flag",
    [
        "--full-step-profile",
        "--no-full-step-profile",
        "--gmg-internal-profile",
        "--bicgstab-internal-profile",
    ],
)
def test_profile_cli_rejects_removed_full_step_profile_flags(monkeypatch, flag: str) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.profile", "params_in.txt", flag])

    with pytest.raises(SystemExit):
        profile_cli.parse_args()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--params", "params_in.txt"),
        ("--initial-perturbation", "none"),
        ("--input-restart", "restart_initial.h5"),
        ("--spline-backend", "parallax-numpy"),
        ("--rk4-substeps", "1"),
        ("--ohms-law-backend", "direct"),
        ("--iterative-atol", "1e-10"),
        ("--iterative-maxiter", "15"),
        ("--gmg-preconditioner-precision", "fp32"),
        ("--gmg-presweeps", "2"),
        ("--gmg-postsweeps", "2"),
        ("--gmg-coarsest-sweeps", "10"),
    ],
)
def test_memory_cli_rejects_namelist_owned_overrides(monkeypatch, flag: str, value: str) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.memory", "params_in.txt", flag, value])

    with pytest.raises(SystemExit):
        memory_profile_cli.parse_args()


@pytest.mark.parametrize("mode", ["production", "sections"])
def test_memory_cli_rejects_removed_unsharded_modes(monkeypatch, mode: str) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.memory", "params_in.txt", "--mode", mode])

    with pytest.raises(SystemExit):
        memory_profile_cli.parse_args()


def test_run_cli_default_runtime_sharding_is_single_partition(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt"])
    args = run_cli.parse_args()

    assert args.sharded_restart_dir is None
    assert RuntimeShardingConfig().size == 1


def test_run_cli_sharded_restart_dir_forces_sharded_runtime(monkeypatch, tmp_path) -> None:
    restart_dir = tmp_path / "restart_initial_sharded"
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--sharded-restart-dir", str(restart_dir)])
    args = run_cli.parse_args()

    assert args.sharded_restart_dir == restart_dir


def test_audit_tools_default_to_multigrid(monkeypatch) -> None:
    gmg_audit = _load_tool_module("field_solver_gmg_audit", ROOT / "tools/field_solver_gmg_audit.py")
    monkeypatch.setattr(sys, "argv", ["field_solver_gmg_audit.py"])
    assert gmg_audit.parse_args().solver == "multigrid"

    field_profile = _load_tool_module("profile_gmg_field_solve", ROOT / "tools/profile_gmg_field_solve.py")
    monkeypatch.setattr(sys, "argv", ["profile_gmg_field_solve.py"])
    assert field_profile.parse_args().field_solver == "multigrid"

    runtime_profile = _load_tool_module(
        "profile_jax_backend_runtime",
        ROOT / "tools/profile_jax_backend_runtime.py",
    )
    monkeypatch.setattr(sys, "argv", ["profile_jax_backend_runtime.py", "--restart", "restart_initial.h5"])
    assert runtime_profile.parse_args().field_solver == "multigrid"

    e2e_audit = _load_tool_module("end_to_end_backend_audit", ROOT / "tools/end_to_end_backend_audit.py")
    monkeypatch.setattr(sys, "argv", ["end_to_end_backend_audit.py"])
    e2e_args = e2e_audit.parse_args()
    assert e2e_args.field_solver == "multigrid"
    assert e2e_args.ohms_law_backend == "multigrid"
