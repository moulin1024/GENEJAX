from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from genejax.workflows import memory_profile_cli, profile_cli, run_cli
from genejax.workflows.build_restart import cli as init_cli


ROOT = Path(__file__).resolve().parents[1]


def _load_tool_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_user_facing_runtime_clis_default_to_structured_solver(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.run", "params_in.txt"])
    run_args = run_cli.parse_args()
    assert run_args.field_solver == "jax_gmg_structured"
    assert run_args.ohms_law_backend is None

    monkeypatch.setattr(sys, "argv", ["genejax.profile", "params_in.txt"])
    profile_args = profile_cli.parse_args()
    assert profile_args.field_solver == "jax_gmg_structured"
    assert profile_args.ohms_law_backend is None

    monkeypatch.setattr(sys, "argv", ["genejax.memory", "params_in.txt"])
    memory_args = memory_profile_cli.parse_args()
    assert memory_args.field_solver == "jax_gmg_structured"
    assert memory_args.ohms_law_backend is None


def test_init_defaults_to_structured_initial_field_solver(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["genejax.init", "params_in.txt"])
    args = init_cli.parse_args()
    assert args.initial_field_solver == "jax_gmg_structured"


def test_audit_tools_default_to_structured_solver(monkeypatch) -> None:
    gmg_audit = _load_tool_module("field_solver_gmg_audit", ROOT / "tools/field_solver_gmg_audit.py")
    monkeypatch.setattr(sys, "argv", ["field_solver_gmg_audit.py"])
    assert gmg_audit.parse_args().solver == "jax_gmg_structured"

    field_profile = _load_tool_module("profile_gmg_field_solve", ROOT / "tools/profile_gmg_field_solve.py")
    monkeypatch.setattr(sys, "argv", ["profile_gmg_field_solve.py"])
    assert field_profile.parse_args().field_solver == "jax_gmg_structured"

    runtime_profile = _load_tool_module(
        "profile_jax_backend_runtime",
        ROOT / "tools/profile_jax_backend_runtime.py",
    )
    monkeypatch.setattr(sys, "argv", ["profile_jax_backend_runtime.py", "--restart", "restart_initial.h5"])
    assert runtime_profile.parse_args().field_solver == "jax_gmg_structured"

    e2e_audit = _load_tool_module("end_to_end_backend_audit", ROOT / "tools/end_to_end_backend_audit.py")
    monkeypatch.setattr(sys, "argv", ["end_to_end_backend_audit.py"])
    e2e_args = e2e_audit.parse_args()
    assert e2e_args.field_solver == "jax_gmg_structured"
    assert e2e_args.ohms_law_backend == "jax_gmg_structured"
