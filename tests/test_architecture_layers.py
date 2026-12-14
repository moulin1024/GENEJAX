from __future__ import annotations

import ast
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "genejax"


def test_source_does_not_import_retired_solver_modules() -> None:
    forbidden = (
        "genejax_refactor",
        "genejax.jax", "genejax.gyrokinetics", "genejax.genex",
        "genejax.workflows.context", "genejax.workflows.jax_runtime",
    )
    _assert_no_import_prefixes(SOURCE_ROOT, forbidden)


def test_math_ops_layer_has_no_domain_imports() -> None:
    forbidden = (
        "genejax.kinetic",
        "genejax.field_solver",
        "genejax.runtime",
        "genejax.backend",
        "genejax.timestep",
        "genejax.mesh",
        "genejax.equilibrium",
        "genejax.sharding",
    )
    _assert_no_import_prefixes(SOURCE_ROOT / "math_ops", forbidden)


def test_kinetic_layer_does_not_import_runtime_or_field_solver() -> None:
    forbidden = (
        "genejax.field_solver",
        "genejax.runtime",
        "genejax.backend",
        "genejax.cli",
        "genejax.timestep",
    )
    _assert_no_import_prefixes(SOURCE_ROOT / "kinetic", forbidden)


def test_field_solver_layer_does_not_import_timestep_or_runtime() -> None:
    forbidden = (
        "genejax.timestep",
        "genejax.runtime",
        "genejax.backend",
        "genejax.cli",
    )
    _assert_no_import_prefixes(SOURCE_ROOT / "field_solver", forbidden)


def test_case_state_model_contract_boundaries() -> None:
    expectations = {
        "case": {
            "allowed": ("genejax.case",),
            "forbidden": (
                "genejax.kinetic",
                "genejax.field_solver",
                "genejax.timestep",
                "genejax.runtime",
                "genejax.backend",
                "genejax.cli",
            ),
        },
        "state": {
            "allowed": (
                "genejax.state",
                "genejax.sharding",
            ),
            "forbidden": (
                "genejax.kinetic",
                "genejax.field_solver",
                "genejax.timestep",
                "genejax.runtime",
                "genejax.backend",
                "genejax.cli",
            ),
        },
        "model": {
            "allowed": (
                "genejax.model",
                "genejax.case",
                "genejax.state",
                "genejax.sharding",
            ),
            "forbidden": (
                "genejax.kinetic",
                "genejax.field_solver",
                "genejax.timestep",
                "genejax.runtime",
                "genejax.backend",
                "genejax.cli",
            ),
        },
    }
    for package, rule in expectations.items():
        for path in (SOURCE_ROOT / package).rglob("*.py"):
            for module in _imported_modules(path):
                if not module.startswith("genejax."):
                    continue
                assert module.startswith(rule["allowed"]), f"{path} imports forbidden module {module}"
                assert not module.startswith(rule["forbidden"]), f"{path} imports forbidden module {module}"


def test_runtime_step_runner_boundaries() -> None:
    root = SOURCE_ROOT / "runtime"
    allowed = {
        "__init__.py": (
            "genejax.runtime",
        ),
        "communication_report.py": (
            "genejax.backend",
            "genejax.runtime",
            "genejax.sharding",
        ),
        "execution.py": (
            "genejax.backend",
            "genejax.model",
            "genejax.runtime",
            "genejax.sharding",
            "genejax.state",
            "genejax.timestep",
        ),
        "sharded_step.py": (
            "genejax.backend",
            "genejax.numerics.time_integration",
            "genejax.runtime",
        ),
    }
    default_allowed = (
        "genejax.runtime",
        "genejax.model",
        "genejax.state",
        "genejax.sharding",
        "genejax.timestep",
    )
    forbidden = (
        "genejax.kinetic",
        "genejax.field_solver",
        "genejax.math_ops",
        "genejax.mesh",
        "genejax.io",
        "genejax.cli",
    )
    for path in root.rglob("*.py"):
        file_allowed = allowed.get(path.name, default_allowed)
        file_forbidden = forbidden
        if path.name not in ("communication_report.py", "execution.py", "sharded_step.py"):
            file_forbidden = (*forbidden, "genejax.backend")
        for module in _imported_modules(path):
            if not module.startswith("genejax."):
                continue
            assert module.startswith(file_allowed), f"{path} imports forbidden module {module}"
            assert not module.startswith(file_forbidden), f"{path} imports forbidden module {module}"


def test_sharding_layer_has_no_domain_imports() -> None:
    forbidden = (
        "genejax.kinetic",
        "genejax.field_solver",
        "genejax.runtime",
        "genejax.backend",
        "genejax.timestep",
        "genejax.mesh",
        "genejax.io",
        "genejax.cli",
    )
    _assert_no_import_prefixes(SOURCE_ROOT / "sharding", forbidden)


def test_backend_lowering_boundaries() -> None:
    contract_allowed = (
        "genejax.backend",
        "genejax.runtime",
        "genejax.sharding",
        "genejax.state",
    )
    contract_forbidden = (
        "genejax.kinetic",
        "genejax.field_solver",
        "genejax.timestep",
        "genejax.mesh",
        "genejax.io",
        "genejax.cli",
        "jax",
    )
    jax_lowering_allowed = (
        "genejax.backend",
        "genejax.field_solver",
        "genejax.kinetic",
        "genejax.model",
        "genejax.operators",
        "genejax.runtime",
        "genejax.sharding",
        "genejax.state",
    )
    jax_lowering_forbidden = (
        "genejax.timestep",
        "genejax.mesh",
        "genejax.io",
        "genejax.cli",
        "genejax.workflows",
    )
    root = SOURCE_ROOT / "backend"
    jax_root = root / "jax"
    assert list(jax_root.rglob("*.py")), f"Expected concrete JAX lowering modules under {jax_root}"
    for path in root.rglob("*.py"):
        in_jax_subpkg = jax_root in path.parents
        for module in _imported_modules(path):
            if in_jax_subpkg:
                if module.startswith("genejax."):
                    assert module.startswith(jax_lowering_allowed), (
                        f"{path} imports forbidden module {module}"
                    )
                assert not module.startswith(jax_lowering_forbidden), (
                    f"{path} imports forbidden module {module}"
                )
            else:
                if module.startswith("genejax."):
                    assert module.startswith(contract_allowed), (
                        f"{path} imports forbidden module {module}"
                    )
                if path.name not in (
                    "jax_backend.py",
                    "jax_collective_shapes.py",
                    "jax_collectives.py",
                    "jax_data.py",
                    "jax_process.py",
                    "jax_sharding.py",
                ):
                    assert not module.startswith(contract_forbidden), (
                        f"{path} imports forbidden module {module}"
                    )


def test_exec_layers_do_not_import_workflows() -> None:
    forbidden = ("genejax.workflows",)
    for package in ("field_solver", "runtime", "timestep"):
        _assert_no_import_prefixes(SOURCE_ROOT / package, forbidden)


def test_io_runtime_output_serializers_depend_only_on_runtime() -> None:
    allowed = (
        "genejax.io",
        "genejax.runtime",
    )
    forbidden = (
        "genejax.kinetic",
        "genejax.field_solver",
        "genejax.math_ops",
        "genejax.mesh",
        "genejax.timestep",
        "genejax.backend",
        "genejax.cli",
    )
    for filename in ("events.py", "reports.py"):
        path = SOURCE_ROOT / "io" / filename
        for module in _imported_modules(path):
            if not module.startswith("genejax."):
                continue
            assert module.startswith(allowed), f"{path} imports forbidden module {module}"
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_kinetic_terms_may_depend_on_math_ops_and_kinetic_only() -> None:
    allowed = (
        "genejax.math_ops",
        "genejax.kinetic",
        "genejax.sharding.requirements",
    )
    for path in (SOURCE_ROOT / "kinetic" / "terms").rglob("*.py"):
        for module in _imported_modules(path):
            if module.startswith("genejax."):
                assert module.startswith(allowed), f"{path} imports forbidden module {module}"


def test_operators_layer_boundaries() -> None:
    allowed = (
        "genejax.operators",
        "genejax.kinetic",
        "genejax.model",
        "genejax.sharding",
    )
    forbidden = (
        "jax",
        "genejax.backend",
        "genejax.cli",
        "genejax.field_solver",
        "genejax.io",
        "genejax.mesh",
        "genejax.observers",
        "genejax.runtime",
        "genejax.timestep",
        "genejax.workflows",
    )
    root = SOURCE_ROOT / "operators"
    paths = list(root.rglob("*.py"))
    assert paths, f"Expected operator modules under {root}"
    for path in paths:
        for module in _imported_modules(path):
            if module.startswith("genejax."):
                assert module.startswith(allowed), f"{path} imports forbidden module {module}"
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_operator_public_names_have_no_execution_variants() -> None:
    from genejax.operators.contracts import validate_operator_name

    root = SOURCE_ROOT / "operators"
    paths = list(root.rglob("*.py"))
    assert paths, f"Expected operator modules under {root}"
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                validate_operator_name(node.name)


def test_observers_layer_boundaries() -> None:
    allowed = (
        "genejax.observers",
        "genejax.runtime",
        "genejax.model",
    )
    forbidden = (
        "jax",
        "genejax.backend",
        "genejax.cli",
        "genejax.field_solver",
        "genejax.kinetic",
        "genejax.mesh",
        "genejax.operators",
        "genejax.timestep",
        "genejax.workflows",
    )
    root = SOURCE_ROOT / "observers"
    paths = list(root.rglob("*.py"))
    assert paths, f"Expected observer modules under {root}"
    for path in paths:
        for module in _imported_modules(path):
            if module.startswith("genejax."):
                assert module.startswith(allowed), f"{path} imports forbidden module {module}"
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_integrators_are_backend_neutral() -> None:
    forbidden = (
        "jax",
        "genejax.backend.jax",
        "genejax.field_solver",
        "genejax.kinetic",
        "genejax.cli",
        "genejax.workflows",
        "genejax.mesh",
    )
    for filename in ("extrapolation.py", "integrators.py"):
        path = SOURCE_ROOT / "timestep" / filename
        assert path.exists(), f"Expected backend-neutral module at {path}"
        for module in _imported_modules(path):
            assert not module.startswith(forbidden), f"{path} imports forbidden module {module}"


def test_timestep_does_not_import_hypre_backend() -> None:
    _assert_no_import_prefixes(SOURCE_ROOT / "timestep", ("genejax.backend.jax.hypre",))


def test_no_direct_env_reads_in_physics_or_kernel_layers() -> None:
    allowed_env_files = {
        SOURCE_ROOT / "model" / "policies.py",
        SOURCE_ROOT / "backend" / "jax_process.py",
        SOURCE_ROOT / "cli" / "run.py",
        SOURCE_ROOT / "mesh" / "domain_grid.py",
    }
    for path in SOURCE_ROOT.rglob("*.py"):
        if path in allowed_env_files:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "os" and node.attr in {"environ", "getenv"}:
                    raise AssertionError(
                        f"{path}:{node.lineno} accesses os.{node.attr} directly; "
                        "route switches through genejax.model.policies"
                    )


def _assert_no_import_prefixes(root: Path, forbidden_prefixes: tuple[str, ...]) -> None:
    paths = [root] if root.is_file() else list(root.rglob("*.py"))
    assert paths, f"Architecture check inspected no files: {root}"
    for path in paths:
        for module in _imported_modules(path):
            assert not module.startswith(forbidden_prefixes), f"{path} imports forbidden module {module}"


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = path.relative_to(SOURCE_ROOT.parent).parts[:-1]
                assert node.level <= len(package), f"Invalid relative import in {path}"
                prefix = package[:len(package) - node.level + 1]
                module = ".".join((*prefix, *((node.module or "").split(".") if node.module else ())))
            else:
                module = node.module or ""
            if module:
                modules.append(module)
                modules.extend(f"{module}.{alias.name}" for alias in node.names)
    return modules
