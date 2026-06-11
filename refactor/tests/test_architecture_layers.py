from __future__ import annotations

import ast
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "genejax_refactor"


def test_refactor_source_does_not_import_legacy_genejax() -> None:
    for path in SOURCE_ROOT.rglob("*.py"):
        for module in _imported_modules(path):
            assert module != "genejax" and not module.startswith("genejax."), (
                f"{path} imports legacy module {module}"
            )


def test_math_ops_layer_has_no_domain_imports() -> None:
    forbidden = (
        "genejax_refactor.kinetic",
        "genejax_refactor.field_solver",
        "genejax_refactor.runtime",
        "genejax_refactor.backend",
        "genejax_refactor.timestep",
        "genejax_refactor.mesh",
        "genejax_refactor.equilibrium",
        "genejax_refactor.sharding",
    )
    _assert_no_import_prefixes(SOURCE_ROOT / "math_ops", forbidden)


def test_kinetic_layer_does_not_import_runtime_or_field_solver() -> None:
    forbidden = (
        "genejax_refactor.field_solver",
        "genejax_refactor.runtime",
        "genejax_refactor.backend",
        "genejax_refactor.cli",
        "genejax_refactor.timestep",
    )
    _assert_no_import_prefixes(SOURCE_ROOT / "kinetic", forbidden)


def test_kinetic_rhs_builders_stay_in_kinetic_layer() -> None:
    forbidden = (
        "genejax_refactor.field_solver",
        "genejax_refactor.runtime",
        "genejax_refactor.backend",
        "genejax_refactor.cli",
        "genejax_refactor.timestep",
    )
    for filename in ("pre_dynamic.py", "dynamic.py", "full.py"):
        path = SOURCE_ROOT / "kinetic" / filename
        modules = _imported_modules(path)
        for module in modules:
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_field_solver_layer_does_not_import_timestep_or_runtime() -> None:
    forbidden = (
        "genejax_refactor.timestep",
        "genejax_refactor.runtime",
        "genejax_refactor.backend",
        "genejax_refactor.cli",
    )
    _assert_no_import_prefixes(SOURCE_ROOT / "field_solver", forbidden)


def test_field_solver_placement_file_growth_budget() -> None:
    budgets = {
        "boundary.py": 80,
        "placement.py": 90,
    }
    root = SOURCE_ROOT / "field_solver"
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_case_state_model_contract_boundaries() -> None:
    expectations = {
        "case": {
            "allowed": ("genejax_refactor.case",),
            "forbidden": (
                "genejax_refactor.kinetic",
                "genejax_refactor.field_solver",
                "genejax_refactor.timestep",
                "genejax_refactor.runtime",
                "genejax_refactor.backend",
                "genejax_refactor.cli",
            ),
        },
        "state": {
            "allowed": (
                "genejax_refactor.state",
                "genejax_refactor.sharding",
            ),
            "forbidden": (
                "genejax_refactor.kinetic",
                "genejax_refactor.field_solver",
                "genejax_refactor.timestep",
                "genejax_refactor.runtime",
                "genejax_refactor.backend",
                "genejax_refactor.cli",
            ),
        },
        "model": {
            "allowed": (
                "genejax_refactor.model",
                "genejax_refactor.case",
                "genejax_refactor.state",
                "genejax_refactor.sharding",
            ),
            "forbidden": (
                "genejax_refactor.kinetic",
                "genejax_refactor.field_solver",
                "genejax_refactor.timestep",
                "genejax_refactor.runtime",
                "genejax_refactor.backend",
                "genejax_refactor.cli",
            ),
        },
    }
    for package, rule in expectations.items():
        for path in (SOURCE_ROOT / package).rglob("*.py"):
            for module in _imported_modules(path):
                if not module.startswith("genejax_refactor."):
                    continue
                assert module.startswith(rule["allowed"]), f"{path} imports forbidden module {module}"
                assert not module.startswith(rule["forbidden"]), f"{path} imports forbidden module {module}"


def test_case_state_model_file_growth_budget() -> None:
    budgets = {
        "case/__init__.py": 40,
        "case/types.py": 120,
        "state/__init__.py": 70,
        "state/allocation.py": 120,
        "state/types.py": 120,
        "model/__init__.py": 50,
        "model/static.py": 120,
        "model/stage_context.py": 100,
    }
    for relative_path, max_lines in budgets.items():
        path = SOURCE_ROOT / relative_path
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_timestep_stage_orchestration_boundaries() -> None:
    root = SOURCE_ROOT / "timestep" / "stage"
    allowed = (
        "genejax_refactor.timestep",
        "genejax_refactor.kinetic",
        "genejax_refactor.field_solver",
        "genejax_refactor.sharding",
    )
    forbidden = (
        "genejax_refactor.runtime",
        "genejax_refactor.backend",
        "genejax_refactor.cli",
    )
    for path in root.rglob("*.py"):
        for module in _imported_modules(path):
            if not module.startswith("genejax_refactor."):
                continue
            assert module.startswith(allowed), f"{path} imports forbidden module {module}"
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_timestep_stage_file_growth_budget() -> None:
    root = SOURCE_ROOT / "timestep" / "stage"
    budgets = {
        "__init__.py": 80,
        "communication.py": 80,
        "evaluate.py": 160,
        "types.py": 120,
        "validation.py": 120,
    }
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_timestep_stage_inputs_builder_boundaries() -> None:
    path = SOURCE_ROOT / "timestep" / "stage_inputs.py"
    allowed = (
        "genejax_refactor.model",
        "genejax_refactor.state",
        "genejax_refactor.kinetic",
        "genejax_refactor.sharding",
        "genejax_refactor.timestep",
    )
    forbidden = (
        "genejax_refactor.field_solver",
        "genejax_refactor.runtime",
        "genejax_refactor.backend",
        "genejax_refactor.cli",
    )
    for module in _imported_modules(path):
        if not module.startswith("genejax_refactor."):
            continue
        assert module.startswith(allowed), f"{path} imports forbidden module {module}"
        assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_timestep_stage_inputs_file_growth_budget() -> None:
    path = SOURCE_ROOT / "timestep" / "stage_inputs.py"
    line_count = len(path.read_text(encoding="utf-8").splitlines())
    assert line_count <= 140, f"{path} has {line_count} lines; budget is 140"


def test_timestep_rk_orchestration_boundaries() -> None:
    path = SOURCE_ROOT / "timestep" / "rk.py"
    allowed = (
        "genejax_refactor.numerics.time_integration",
        "genejax_refactor.timestep",
    )
    forbidden = (
        "genejax_refactor.kinetic",
        "genejax_refactor.field_solver",
        "genejax_refactor.runtime",
        "genejax_refactor.backend",
        "genejax_refactor.cli",
    )
    for module in _imported_modules(path):
        if not module.startswith("genejax_refactor."):
            continue
        assert module.startswith(allowed), f"{path} imports forbidden module {module}"
        assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_timestep_rk_file_growth_budget() -> None:
    path = SOURCE_ROOT / "timestep" / "rk.py"
    line_count = len(path.read_text(encoding="utf-8").splitlines())
    assert line_count <= 120, f"{path} has {line_count} lines; budget is 120"


def test_runtime_step_runner_boundaries() -> None:
    root = SOURCE_ROOT / "runtime"
    allowed = {
        "__init__.py": (
            "genejax_refactor.runtime",
        ),
        "communication_report.py": (
            "genejax_refactor.backend",
            "genejax_refactor.runtime",
            "genejax_refactor.sharding",
        ),
        "execution.py": (
            "genejax_refactor.backend",
            "genejax_refactor.model",
            "genejax_refactor.runtime",
            "genejax_refactor.sharding",
            "genejax_refactor.state",
            "genejax_refactor.timestep",
        ),
        "sharded_step.py": (
            "genejax_refactor.backend",
            "genejax_refactor.numerics.time_integration",
            "genejax_refactor.runtime",
        ),
    }
    default_allowed = (
        "genejax_refactor.runtime",
        "genejax_refactor.model",
        "genejax_refactor.state",
        "genejax_refactor.sharding",
        "genejax_refactor.timestep",
    )
    forbidden = (
        "genejax_refactor.kinetic",
        "genejax_refactor.field_solver",
        "genejax_refactor.math_ops",
        "genejax_refactor.mesh",
        "genejax_refactor.io",
        "genejax_refactor.cli",
    )
    for path in root.rglob("*.py"):
        file_allowed = allowed.get(path.name, default_allowed)
        file_forbidden = forbidden
        if path.name not in ("communication_report.py", "execution.py", "sharded_step.py"):
            file_forbidden = (*forbidden, "genejax_refactor.backend")
        for module in _imported_modules(path):
            if not module.startswith("genejax_refactor."):
                continue
            assert module.startswith(file_allowed), f"{path} imports forbidden module {module}"
            assert not module.startswith(file_forbidden), f"{path} imports forbidden module {module}"


def test_runtime_file_growth_budget() -> None:
    budgets = {
        "__init__.py": 60,
        "communication_report.py": 140,
        "events.py": 120,
        "execution.py": 160,
        "loop.py": 120,
        "observers.py": 140,
        "prepare.py": 120,
        "report.py": 100,
        "sharded_step.py": 100,
        "types.py": 100,
        "step.py": 100,
    }
    root = SOURCE_ROOT / "runtime"
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_sharding_layer_has_no_domain_imports() -> None:
    forbidden = (
        "genejax_refactor.kinetic",
        "genejax_refactor.field_solver",
        "genejax_refactor.runtime",
        "genejax_refactor.backend",
        "genejax_refactor.timestep",
        "genejax_refactor.mesh",
        "genejax_refactor.io",
        "genejax_refactor.cli",
    )
    _assert_no_import_prefixes(SOURCE_ROOT / "sharding", forbidden)


def test_sharding_file_growth_budget() -> None:
    budgets = {
        "__init__.py": 60,
        "applied.py": 60,
        "context.py": 80,
        "layout.py": 100,
        "requirements.py": 120,
        "resolve.py": 120,
        "spec.py": 80,
        "types.py": 160,
        "views.py": 100,
    }
    root = SOURCE_ROOT / "sharding"
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_backend_lowering_boundaries() -> None:
    allowed = (
        "genejax_refactor.backend",
        "genejax_refactor.runtime",
        "genejax_refactor.sharding",
        "genejax_refactor.state",
    )
    forbidden = (
        "genejax_refactor.kinetic",
        "genejax_refactor.field_solver",
        "genejax_refactor.timestep",
        "genejax_refactor.mesh",
        "genejax_refactor.io",
        "genejax_refactor.cli",
        "jax",
    )
    root = SOURCE_ROOT / "backend"
    for path in root.rglob("*.py"):
        for module in _imported_modules(path):
            if module.startswith("genejax_refactor."):
                assert module.startswith(allowed), f"{path} imports forbidden module {module}"
            if path.name not in (
                "jax_backend.py",
                "jax_collective_shapes.py",
                "jax_collectives.py",
                "jax_data.py",
                "jax_process.py",
                "jax_sharding.py",
            ):
                assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_backend_file_growth_budget() -> None:
    budgets = {
        "__init__.py": 150,
        "adapter.py": 140,
        "application.py": 100,
        "capabilities.py": 80,
        "communication.py": 100,
        "errors.py": 80,
        "executable.py": 100,
        "fake_comm.py": 100,
        "jax_backend.py": 220,
        "jax_collective_shapes.py": 160,
        "jax_collectives.py": 100,
        "jax_data.py": 220,
        "jax_process.py": 100,
        "jax_sharding.py": 120,
        "jax_runner.py": 120,
        "local_adapter.py": 140,
        "local_execution.py": 140,
        "local_harness.py": 220,
        "local_runner.py": 100,
        "lowering.py": 160,
        "placement.py": 80,
        "scheduler.py": 80,
        "types.py": 140,
    }
    root = SOURCE_ROOT / "backend"
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_runtime_does_not_import_io() -> None:
    _assert_no_import_prefixes(SOURCE_ROOT / "runtime", ("genejax_refactor.io",))


def test_exec_layers_do_not_import_workflows() -> None:
    forbidden = ("genejax_refactor.workflows",)
    for package in ("field_solver", "runtime", "timestep"):
        _assert_no_import_prefixes(SOURCE_ROOT / package, forbidden)


def test_runtime_observers_are_solver_neutral() -> None:
    forbidden = (
        "genejax_refactor.field_solver",
        "genejax_refactor.kinetic",
        "genejax_refactor.timestep",
        "genejax_refactor.workflows",
    )
    _assert_no_import_prefixes(SOURCE_ROOT / "runtime" / "observers.py", forbidden)


def test_io_runtime_output_serializers_depend_only_on_runtime() -> None:
    allowed = (
        "genejax_refactor.io",
        "genejax_refactor.runtime",
    )
    forbidden = (
        "genejax_refactor.kinetic",
        "genejax_refactor.field_solver",
        "genejax_refactor.math_ops",
        "genejax_refactor.mesh",
        "genejax_refactor.timestep",
        "genejax_refactor.backend",
        "genejax_refactor.cli",
    )
    for filename in ("events.py", "reports.py"):
        path = SOURCE_ROOT / "io" / filename
        for module in _imported_modules(path):
            if not module.startswith("genejax_refactor."):
                continue
            assert module.startswith(allowed), f"{path} imports forbidden module {module}"
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_io_runtime_output_serializer_file_growth_budget() -> None:
    budgets = {
        "__init__.py": 60,
        "events.py": 80,
        "reports.py": 100,
    }
    root = SOURCE_ROOT / "io"
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_kinetic_terms_may_depend_on_math_ops_and_kinetic_only() -> None:
    allowed = (
        "genejax_refactor.math_ops",
        "genejax_refactor.kinetic",
        "genejax_refactor.sharding.requirements",
    )
    for path in (SOURCE_ROOT / "kinetic" / "terms").rglob("*.py"):
        for module in _imported_modules(path):
            if module.startswith("genejax_refactor."):
                assert module.startswith(allowed), f"{path} imports forbidden module {module}"


def test_kinetic_terms_root_file_growth_budget() -> None:
    budgets = {
        "__init__.py": 100,
        "communication.py": 100,
    }
    root = SOURCE_ROOT / "kinetic" / "terms"
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_static_vlasov_package_internal_boundaries() -> None:
    root = SOURCE_ROOT / "kinetic" / "terms" / "static_vlasov"
    expectations = {
        "__init__.py": {
            "allowed": ("genejax_refactor.kinetic.terms.static_vlasov",),
        },
        "contract.py": {
            "forbidden": ("genejax_refactor.math_ops",),
        },
        "builder.py": {
            "allowed": (
                "genejax_refactor.kinetic.terms.static_vlasov",
                "genejax_refactor.kinetic.types",
            ),
        },
        "advection.py": {
            "allowed": (
                "genejax_refactor.kinetic.terms.static_vlasov.coefficients",
                "genejax_refactor.kinetic.types",
                "genejax_refactor.math_ops.stencils",
            ),
            "forbidden": ("genejax_refactor.math_ops.interpolation",),
        },
        "coefficients.py": {
            "allowed": (
                "genejax_refactor.kinetic.types",
                "genejax_refactor.math_ops.interpolation",
            ),
            "forbidden": ("genejax_refactor.math_ops.stencils",),
        },
    }
    for filename, rule in expectations.items():
        path = root / filename
        modules = _imported_modules(path)
        for module in modules:
            if not module.startswith("genejax_refactor."):
                continue
            allowed = rule.get("allowed")
            if allowed is not None:
                assert module.startswith(allowed), f"{path} imports forbidden module {module}"
            forbidden = rule.get("forbidden", ())
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_static_vlasov_package_file_growth_budget() -> None:
    root = SOURCE_ROOT / "kinetic" / "terms" / "static_vlasov"
    budgets = {
        "builder.py": 160,
        "advection.py": 180,
        "coefficients.py": 140,
        "contract.py": 160,
    }
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_collision_package_internal_boundaries() -> None:
    root = SOURCE_ROOT / "kinetic" / "terms" / "collision"
    expectations = {
        "__init__.py": {
            "allowed": ("genejax_refactor.kinetic.terms.collision",),
        },
        "contract.py": {
            "forbidden": ("genejax_refactor.math_ops",),
        },
        "builder.py": {
            "allowed": (
                "genejax_refactor.kinetic.terms.collision",
                "genejax_refactor.kinetic.types",
            ),
            "forbidden": ("genejax_refactor.math_ops",),
        },
        "relaxation.py": {
            "forbidden": (
                "genejax_refactor.math_ops",
                "genejax_refactor.field_solver",
                "genejax_refactor.runtime",
            ),
        },
        "moments.py": {
            "allowed": (
                "genejax_refactor.math_ops.quadrature",
                "genejax_refactor.math_ops.reductions",
            ),
        },
    }
    for filename, rule in expectations.items():
        path = root / filename
        modules = _imported_modules(path)
        for module in modules:
            if not module.startswith("genejax_refactor."):
                continue
            allowed = rule.get("allowed")
            if allowed is not None:
                assert module.startswith(allowed), f"{path} imports forbidden module {module}"
            forbidden = rule.get("forbidden", ())
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_collision_package_file_growth_budget() -> None:
    root = SOURCE_ROOT / "kinetic" / "terms" / "collision"
    budgets = {
        "builder.py": 140,
        "relaxation.py": 100,
        "moments.py": 120,
        "contract.py": 140,
    }
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def test_induction_package_internal_boundaries() -> None:
    root = SOURCE_ROOT / "kinetic" / "terms" / "induction"
    expectations = {
        "__init__.py": {
            "allowed": ("genejax_refactor.kinetic.terms.induction",),
        },
        "contract.py": {
            "forbidden": ("genejax_refactor.math_ops",),
        },
        "builder.py": {
            "allowed": (
                "genejax_refactor.kinetic.terms.induction",
                "genejax_refactor.kinetic.types",
            ),
            "forbidden": ("genejax_refactor.math_ops",),
        },
        "epar.py": {
            "forbidden": (
                "genejax_refactor.math_ops",
                "genejax_refactor.field_solver",
                "genejax_refactor.runtime",
            ),
        },
    }
    for filename, rule in expectations.items():
        path = root / filename
        modules = _imported_modules(path)
        for module in modules:
            if not module.startswith("genejax_refactor."):
                continue
            allowed = rule.get("allowed")
            if allowed is not None:
                assert module.startswith(allowed), f"{path} imports forbidden module {module}"
            forbidden = rule.get("forbidden", ())
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_induction_package_file_growth_budget() -> None:
    root = SOURCE_ROOT / "kinetic" / "terms" / "induction"
    budgets = {
        "builder.py": 140,
        "epar.py": 120,
        "contract.py": 140,
    }
    for filename, max_lines in budgets.items():
        path = root / filename
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= max_lines, f"{path} has {line_count} lines; budget is {max_lines}"


def _assert_no_import_prefixes(root: Path, forbidden_prefixes: tuple[str, ...]) -> None:
    for path in root.rglob("*.py"):
        for module in _imported_modules(path):
            assert not module.startswith(forbidden_prefixes), f"{path} imports forbidden module {module}"


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                modules.append(node.module)
    return modules
