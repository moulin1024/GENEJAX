import pytest

import test_architecture_layers as architecture


def test_checker_handles_single_file_and_rejects_forbidden_import(tmp_path):
    source = tmp_path / "observer.py"
    source.write_text("from genejax import field_solver\n")
    with pytest.raises(AssertionError, match="forbidden module"):
        architecture._assert_no_import_prefixes(source, ("genejax.field_solver",))


def test_checker_resolves_relative_imports(tmp_path, monkeypatch):
    root = tmp_path / "genejax"
    package = root / "runtime"
    package.mkdir(parents=True)
    source = package / "observer.py"
    source.write_text("from .. import field_solver\n")
    monkeypatch.setattr(architecture, "SOURCE_ROOT", root)
    with pytest.raises(AssertionError, match="forbidden module"):
        architecture._assert_no_import_prefixes(package, ("genejax.field_solver",))


def test_checker_rejects_empty_targets(tmp_path):
    with pytest.raises(AssertionError, match="no files"):
        architecture._assert_no_import_prefixes(tmp_path, ("genejax.field_solver",))
