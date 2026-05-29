from __future__ import annotations

from pathlib import Path

import numpy as np

from genejax.equilibrium import load_equilibrium, load_numerical_equilibrium


ROOT = Path(__file__).resolve().parents[1]


def test_numerical_equilibrium_interface_evaluates_fields() -> None:
    eq = load_numerical_equilibrium(
        ROOT / "data/audit_ref/default/TCV-X21.nc",
        flip_z=True,
        poloidal_field_factor=1.0,
        spline_degree=3,
        psi_dump_norm_fac=1.0,
        spline_backend="parallax-numpy",
    )
    r = np.array([(eq.reference.spline_r_min + eq.reference.spline_r_max) * 0.5])
    z = np.array([(eq.reference.spline_z_min + eq.reference.spline_z_max) * 0.5])

    fields = eq.evaluate_fields(r, z)

    assert eq.metadata.kind == "numerical"
    assert eq.metadata.source == ROOT / "data/audit_ref/default/TCV-X21.nc"
    assert {"psi", "psi_raw", "rho", "theta", "absB", "normb_R", "normb_Z", "normb_tor", "jacobian"} <= set(fields)
    for value in fields.values():
        assert np.asarray(value).shape == r.shape
        assert np.all(np.isfinite(value))


def test_generic_equilibrium_loader_dispatches_numerical_equilibrium() -> None:
    eq = load_equilibrium(
        kind="numerical",
        path=ROOT / "data/audit_ref/default/TCV-X21.nc",
        flip_z=True,
        poloidal_field_factor=1.0,
        spline_degree=3,
        psi_dump_norm_fac=1.0,
        spline_backend="parallax-numpy",
    )

    components = eq.evaluate_components(np.array([1.0]), np.array([0.0]))

    assert {"psi_raw", "b_r", "b_z", "b_tor", "absB"} <= set(components)
