from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from genejax.workflows import memory_profile_cli, profile_cli, run_cli
from genejax.workflows.build_restart import cli as init_cli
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


def test_user_facing_runtime_clis_default_to_jax_gmg(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt"])
    run_args = run_cli.parse_args()
    assert run_args.field_solver == "jax_gmg"
    assert run_args.ohms_law_backend is None

    monkeypatch.setattr(sys, "argv", ["genejax.profile", "params_in.txt"])
    profile_args = profile_cli.parse_args()
    assert profile_args.field_solver == "jax_gmg"
    assert profile_args.ohms_law_backend is None

    monkeypatch.setattr(sys, "argv", ["genejax.memory", "params_in.txt"])
    memory_args = memory_profile_cli.parse_args()
    assert memory_args.field_solver == "jax_gmg"
    assert memory_args.ohms_law_backend is None

    assert run_args.jit_mode == "sectioned"


def test_run_cli_sharded_fast_jit_defaults(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt"])
    args = run_cli.parse_args()

    assert args.step_diagnostics is False
    assert args.section_blocking is False
    assert args.section_static_ohm_b_mode == "split"
    assert args.section_mu_chunk_size is None
    assert args.skip_initial_field_solve is False
    assert args.precompile is True
    assert args.precompile_only is False


def test_run_cli_sharded_fast_jit_flags(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genejax.run",
            "params_in.txt",
            "--step-diagnostics",
            "--section-blocking",
            "--section-static-ohm-b-mode",
            "components",
            "--section-mu-chunk-size",
            "5",
            "--skip-initial-field-solve",
            "--no-precompile",
            "--precompile-only",
        ],
    )
    args = run_cli.parse_args()

    assert args.step_diagnostics is True
    assert args.section_blocking is True
    assert args.section_static_ohm_b_mode == "components"
    assert args.section_mu_chunk_size == 5
    assert args.skip_initial_field_solve is True
    assert args.precompile is False
    assert args.precompile_only is True


def test_run_cli_uses_sharded_runtime_for_active_parallelization(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt"])
    args = run_cli.parse_args()

    assert run_cli._should_use_sharded_runtime(args, RuntimeShardingConfig()) is False
    assert run_cli._should_use_sharded_runtime(args, RuntimeShardingConfig(phi=2)) is True
    assert run_cli._should_use_sharded_runtime(args, RuntimeShardingConfig(sp=2)) is True
    assert run_cli._should_use_sharded_runtime(args, RuntimeShardingConfig(vp=2, mu=2)) is True


def test_run_cli_sharded_restart_dir_forces_sharded_runtime(monkeypatch, tmp_path) -> None:
    restart_dir = tmp_path / "restart_initial_sharded"
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt", "--sharded-restart-dir", str(restart_dir)])
    args = run_cli.parse_args()

    assert run_cli._should_use_sharded_runtime(args, RuntimeShardingConfig()) is True


def test_init_defaults_to_jax_gmg_initial_field_solver(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.init", "params_in.txt"])
    args = init_cli.parse_args()
    assert args.initial_field_solver == "jax_gmg"


def test_init_allows_legacy_sharded_cupy_host_reduction(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genejax.init",
            "params_in.txt",
            "--layout",
            "sharded",
            "--backend",
            "cupy",
            "--sharded-reduction",
            "host",
            "--serial-all-ranks",
        ],
    )
    args = init_cli.parse_args()
    implementation = init_cli._resolve_implementation(args)

    assert implementation.name == "sharded-host"
    assert implementation.backend == "cupy"
    assert implementation.layout == "sharded"
    assert implementation.sharded_reduction == "host"
    assert implementation.jax_distributed is False


def test_audit_tools_default_to_jax_gmg(monkeypatch) -> None:
    gmg_audit = _load_tool_module("field_solver_gmg_audit", ROOT / "tools/field_solver_gmg_audit.py")
    monkeypatch.setattr(sys, "argv", ["field_solver_gmg_audit.py"])
    assert gmg_audit.parse_args().solver == "jax_gmg"

    field_profile = _load_tool_module("profile_gmg_field_solve", ROOT / "tools/profile_gmg_field_solve.py")
    monkeypatch.setattr(sys, "argv", ["profile_gmg_field_solve.py"])
    assert field_profile.parse_args().field_solver == "jax_gmg"

    runtime_profile = _load_tool_module(
        "profile_jax_backend_runtime",
        ROOT / "tools/profile_jax_backend_runtime.py",
    )
    monkeypatch.setattr(sys, "argv", ["profile_jax_backend_runtime.py", "--restart", "restart_initial.h5"])
    assert runtime_profile.parse_args().field_solver == "jax_gmg"

    e2e_audit = _load_tool_module("end_to_end_backend_audit", ROOT / "tools/end_to_end_backend_audit.py")
    monkeypatch.setattr(sys, "argv", ["end_to_end_backend_audit.py"])
    e2e_args = e2e_audit.parse_args()
    assert e2e_args.field_solver == "jax_gmg"
    assert e2e_args.ohms_law_backend == "jax_gmg"
