from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_equilibrium_layer_has_no_runtime_geometry_or_backend_imports() -> None:
    disallowed = (
        "genejax.mesh",
        "genejax.workflows",
        "genejax.execution",
        "genejax.jax",
    )

    offenders: list[str] = []
    for path in sorted((ROOT / "src/genejax/equilibrium").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            module = None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module = alias.name
                    if module.startswith(disallowed):
                        offenders.append(f"{path.relative_to(ROOT)} imports {module}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                module = node.module
                if module.startswith(disallowed):
                    offenders.append(f"{path.relative_to(ROOT)} imports {module}")

    assert offenders == []


def test_gyrokinetics_record_modules_have_no_backend_imports() -> None:
    disallowed = ("genejax.execution", "genejax.jax", "genejax.workflows")
    offenders: list[str] = []
    for path in sorted((ROOT / "src/genejax/gyrokinetics").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            module = None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module = alias.name
                    if module.startswith(disallowed):
                        offenders.append(f"{path.relative_to(ROOT)} imports {module}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                module = node.module
                if module.startswith(disallowed):
                    offenders.append(f"{path.relative_to(ROOT)} imports {module}")

    assert offenders == []


def test_mesh_layer_does_not_import_workflows() -> None:
    offenders: list[str] = []
    allowed = {ROOT / "src/genejax/mesh/__main__.py"}
    for path in sorted((ROOT / "src/genejax/mesh").glob("*.py")):
        if path in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("genejax.workflows"):
                        offenders.append(f"{path.relative_to(ROOT)} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("genejax.workflows"):
                    offenders.append(f"{path.relative_to(ROOT)} imports {node.module}")

    assert offenders == []


def test_production_layers_import_jax_through_backend_boundary() -> None:
    checked_roots = (
        ROOT / "src/genejax/gyrokinetics",
        ROOT / "src/genejax/workflows",
    )
    offenders: list[str] = []
    for root in checked_roots:
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("genejax.execution.jax"):
                            offenders.append(f"{path.relative_to(ROOT)} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith("genejax.execution.jax"):
                        offenders.append(f"{path.relative_to(ROOT)} imports {node.module}")

    assert offenders == []


def test_old_execution_backend_package_is_removed() -> None:
    assert not (ROOT / "src/genejax/execution").exists()


def test_old_model_and_physics_packages_are_removed() -> None:
    assert not (ROOT / "src/genejax/model").exists()
    assert not (ROOT / "src/genejax/physics").exists()


def test_old_runtime_preprocessing_host_and_backends_packages_are_removed() -> None:
    assert not (ROOT / "src/genejax/runtime").exists()
    assert not (ROOT / "src/genejax/preprocessing").exists()
    assert not (ROOT / "src/genejax/host").exists()
    assert not (ROOT / "src/genejax/backends").exists()


def test_genejax_top_level_has_no_implementation_modules() -> None:
    allowed = {"__init__.py"}
    top_level_files = {path.name for path in (ROOT / "src/genejax").glob("*.py")}
    assert top_level_files <= allowed


def test_jax_backend_does_not_import_workflows_except_runtime_adapter() -> None:
    offenders: list[str] = []
    allowed = {ROOT / "src/genejax/jax/runtime_adapter.py"}
    for path in sorted((ROOT / "src/genejax/jax").rglob("*.py")):
        if path in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("genejax.workflows"):
                        offenders.append(f"{path.relative_to(ROOT)} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("genejax.workflows"):
                    offenders.append(f"{path.relative_to(ROOT)} imports {node.module}")

    assert offenders == []


def test_workflow_jax_runtime_adapter_is_split_into_focused_modules() -> None:
    adapter_root = ROOT / "src/genejax/workflows/jax_runtime"
    expected = {
        "__init__.py",
        "config.py",
        "context.py",
        "diagnostics.py",
        "field_cache.py",
        "initialization.py",
        "runner.py",
        "state.py",
    }

    assert adapter_root.is_dir()
    assert expected <= {path.name for path in adapter_root.glob("*.py")}
    assert not (ROOT / "src/genejax/workflows/jax_runtime.py").exists()


def test_io_does_not_import_workflows_or_jax() -> None:
    offenders: list[str] = []
    for path in sorted((ROOT / "src/genejax/io").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(("genejax.workflows", "genejax.jax")):
                        offenders.append(f"{path.relative_to(ROOT)} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(("genejax.workflows", "genejax.jax")):
                    offenders.append(f"{path.relative_to(ROOT)} imports {node.module}")

    assert offenders == []


def test_field_solver_implementation_lives_in_numerics() -> None:
    physics_solver = ROOT / "src/genejax/gyrokinetics/solvers/linear_fields.py"
    assert not physics_solver.exists()
    assert (ROOT / "src/genejax/numerics/fields/linear.py").exists()


def test_workflows_do_not_import_genex_audit() -> None:
    offenders: list[str] = []
    allowed = {
        ROOT / "src/genejax/workflows/build_restart/initial_state.py",
        ROOT / "src/genejax/workflows/runtime_cli.py",
    }
    for path in sorted((ROOT / "src/genejax/workflows").rglob("*.py")):
        if path in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "genejax.genex.audit" or alias.name.startswith("genejax.genex.audit."):
                        offenders.append(f"{path.relative_to(ROOT)} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "genejax.genex.audit" or node.module.startswith("genejax.genex.audit."):
                    offenders.append(f"{path.relative_to(ROOT)} imports {node.module}")

    assert offenders == []


def test_genex_audit_is_the_only_runtime_audit_consumer() -> None:
    allowed_prefixes = (
        Path("src/genejax/genex/audit"),
        Path("src/genejax/genex/runtime_audit"),
    )
    offenders: list[str] = []
    for root in (ROOT / "src/genejax", ROOT / "tools", ROOT / "tests"):
        for path in sorted(root.rglob("*.py")):
            relative = path.relative_to(ROOT)
            if any(relative.is_relative_to(prefix) for prefix in allowed_prefixes):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "genejax.genex.runtime_audit" or alias.name.startswith("genejax.genex.runtime_audit."):
                            offenders.append(f"{relative} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "genejax.genex.runtime_audit" or node.module.startswith("genejax.genex.runtime_audit."):
                        offenders.append(f"{relative} imports {node.module}")

    assert offenders == []
