from __future__ import annotations

import importlib.util
from argparse import Namespace
from pathlib import Path

import numpy as np

from genejax.equilibrium import read_numerical_equilibrium_2d, read_reference_equilibrium
from genejax.io.params import read_run_config

ROOT = Path(__file__).resolve().parents[1]


def _load_case_generator():
    module_path = ROOT / "tools" / "create_canonical_circular_case.py"
    spec = importlib.util.spec_from_file_location("create_canonical_circular_case", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_create_canonical_circular_case_outputs_readable_genejax_inputs(tmp_path):
    generator = _load_case_generator()
    summary = generator.run(
        Namespace(
            output_dir=tmp_path,
            case_name="canonical_circular",
            r0=1.0,
            z0=0.0,
            rho_sep=0.5,
            rho_min=0.35,
            rho_max=1.15,
            btor_axis=1.0,
            spacing=0.05,
            source_spacing=0.0125,
            n_phi=8,
            n_vp=8,
            n_mu=8,
            density=1.0,
            ion_temperature=1.0,
            electron_temperature=1.0,
        )
    )

    params_path = tmp_path / "params_in.txt"
    equilibrium_path = tmp_path / "canonical_circular.nc"
    assert summary["canonical_maxwellian"] is True
    assert params_path.exists()
    assert equilibrium_path.exists()
    assert (tmp_path / "params_ions.txt").exists()
    assert (tmp_path / "params_electrons.txt").exists()

    config = read_run_config(params_path)
    assert config.numerical_equilibrium.equilibrium_case == "canonical_circular"
    assert config.initial_condition.use_canonical_maxw is True
    assert config.initial_condition.initial_perturbation == "none"
    assert config.mesh.n_points_phi == 8

    eq = read_numerical_equilibrium_2d(equilibrium_path)
    assert eq.magnetic_axis_r == 1.0
    assert eq.magnetic_axis_z == 0.0
    assert eq.rho_max == 1.15
    assert eq.vessel_polygon is not None

    reference = read_reference_equilibrium(
        equilibrium_path,
        flip_z=False,
        poloidal_field_factor=1.0,
        spline_degree=3,
        psi_dump_norm_fac=1.0,
        spline_backend="parallax-numpy",
    )
    fields = reference.psi_spline.ev(np.array([1.25]), np.array([0.0]))
    np.testing.assert_allclose(fields, [0.03125], rtol=0.0, atol=1.0e-10)
