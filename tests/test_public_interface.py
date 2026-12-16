"""The public package must execute the canonical solver without a legacy fallback."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from genejax import __main__ as entrypoint
from genejax.cli import mesh, run


def test_run_dispatch_preserves_options_exit_status_and_argv(monkeypatch):
    argv = ["genejax", "run", "case.txt", "--field-solver", "hypre", "--sharding", "phi_species"]
    monkeypatch.setattr(sys, "argv", argv)
    seen = []

    def run_main():
        seen.append(run.parse_args())
        return 7

    monkeypatch.setattr(run, "main", run_main)
    assert entrypoint.main() == 7
    assert seen[0].namelist == Path("case.txt")
    assert seen[0].field_solver == "hypre"
    assert seen[0].sharding == "phi_species"
    assert sys.argv is argv


def test_mesh_dispatch_uses_canonical_parser(monkeypatch):
    argv = ["genejax", "mesh", "case.txt", "--output-mesh", "custom.nc"]
    monkeypatch.setattr(sys, "argv", argv)
    seen = []

    def mesh_main():
        seen.append(mesh.parse_args())
        return 0

    monkeypatch.setattr(mesh, "main", mesh_main)
    assert entrypoint.main() == 0
    assert seen[0].namelist == Path("case.txt")
    assert seen[0].output_mesh == Path("custom.nc")
    assert sys.argv is argv


@pytest.mark.parametrize("value, status", [(1.0, 0), (2.0, 1)])
def test_mesh_audit_compares_explicit_reference(tmp_path, monkeypatch, value, status):
    import json

    from netCDF4 import Dataset

    from genejax.cli import mesh_audit

    reference = tmp_path / "reference.nc"
    params = tmp_path / "params.txt"
    equilibrium = tmp_path / "equilibrium.nc"
    params.touch()
    equilibrium.touch()

    def write_mesh(path, sample):
        with Dataset(path, "w") as dataset:
            dataset.createDimension("point", 1)
            dataset.createVariable("R", "f8", ("point",))[:] = [sample]

    write_mesh(reference, 1.0)
    original = reference.read_bytes()

    def generate(**kwargs):
        write_mesh(kwargs["output_mesh_path"], value)
        return {}

    monkeypatch.setattr(mesh_audit, "generate_mesh_nc", generate)
    monkeypatch.setattr(sys, "argv", [
        "genejax-mesh-audit", str(params), "--equilibrium", str(equilibrium),
        "--reference-mesh", str(reference), "--work-dir", str(tmp_path / "audit"),
    ])
    assert mesh_audit.main() == status
    assert reference.read_bytes() == original
    report = json.loads((tmp_path / "audit" / "mesh_oracle_audit.json").read_text())
    assert report["schema"] == "genejax.mesh.oracle_audit.v1"
    assert report["ok"] is (status == 0)


def test_alignment_cli_uses_requested_working_directory(tmp_path, monkeypatch):
    from genejax.cli.alignment_status import parse_args

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["genejax-alignment-status"])
    assert parse_args().repo_root == tmp_path
