from __future__ import annotations

import ast
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "genejax_refactor"


def test_refactor_source_does_not_import_legacy_genejax() -> None:
    for path in SOURCE_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not _is_legacy_genejax(alias.name), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not _is_legacy_genejax(module), f"{path} imports from {module}"


def _is_legacy_genejax(module: str) -> bool:
    return module == "genejax" or module.startswith("genejax.")
