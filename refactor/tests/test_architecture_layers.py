from __future__ import annotations

import ast
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "genejax_refactor"


def test_math_ops_layer_has_no_domain_imports() -> None:
    forbidden = (
        "genejax_refactor.kinetic",
        "genejax_refactor.field_solver",
        "genejax_refactor.runtime",
        "genejax_refactor.backend",
        "genejax_refactor.timestep",
        "genejax_refactor.mesh",
        "genejax_refactor.equilibrium",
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


def test_kinetic_terms_may_depend_on_math_ops_and_kinetic_only() -> None:
    allowed = (
        "genejax_refactor.math_ops",
        "genejax_refactor.kinetic",
    )
    for path in (SOURCE_ROOT / "kinetic" / "terms").rglob("*.py"):
        for module in _imported_modules(path):
            if module.startswith("genejax_refactor."):
                assert module.startswith(allowed), f"{path} imports forbidden module {module}"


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
