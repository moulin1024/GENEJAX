#!/usr/bin/env python3
"""Create a small circular manufactured-solution Vlasov case.

The generated NetCDF follows the equilibrium schema consumed by
``equilibria.domain.read_equilibrium``.  The analytic fields follow GENEX's
``src/mms/circular`` convention on the shifted circular coordinates
``x = R - R0`` and ``z = Z``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from equilibria.domain import build_equilibrium_domain, write_domain_h5


def _write_equilibrium_nc(
    path: Path,
    *,
    r0: float,
    z0: float,
    rho_axis: float,
    rho_sep: float,
    rho_min: float,
    rho_max: float,
    btor_axis: float,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
) -> None:
    rr, zz = np.meshgrid(r_grid, z_grid, indexing="xy")
    radius2 = (rr - r0) ** 2 + (zz - z0) ** 2
    psi = 0.5 * radius2

    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("R", r_grid.size)
        ds.createDimension("Z", z_grid.size)

        geom = ds.createGroup("Magnetic_geometry")
        r_var = geom.createVariable("R", "f8", ("R",))
        z_var = geom.createVariable("Z", "f8", ("Z",))
        psi_var = geom.createVariable("psi", "f8", ("Z", "R"))
        r_var[:] = r_grid
        z_var[:] = z_grid
        psi_var[:, :] = psi
        geom.setncattr("magnetic_axis_R", float(r0))
        geom.setncattr("axis_Btor", float(btor_axis))
        geom.setncattr("poloidal_field_factor", 1.0)

        psi_limits = ds.createGroup("Psi_limits")
        psi_limits.setncattr("psi_axis", float(0.5 * rho_axis**2))
        psi_limits.setncattr("psi_separatrix", float(0.5 * rho_sep**2))
        psi_limits.setncattr("rho_min", float(rho_min))
        psi_limits.setncattr("rho_max", float(rho_max))

        limits = ds.createGroup("Grid_limits")
        limits.setncattr("grid_rmin", float(r0 - rho_max))
        limits.setncattr("grid_rmax", float(r0 + rho_max))
        limits.setncattr("grid_zmin", float(z0 - rho_max))
        limits.setncattr("grid_zmax", float(z0 + rho_max))


def _mms_fields(mesh: dict[str, Any], *, r0: float, z0: float, rhomin: float, rhomax: float) -> dict[str, np.ndarray]:
    rr = np.asarray(mesh["rr"], dtype=np.float64)
    zz = np.asarray(mesh["zz"], dtype=np.float64)
    x = rr - float(r0)
    z = zz - float(z0)
    rho = np.sqrt(x * x + z * z)
    theta = np.arctan2(z, x)
    # Same helical-periodic MMS defaults used by the runtime SymPy formulas.
    nrad = 1
    omega = 1.0
    phi_amp = 1.0
    apar_amp = 0.35
    bpar_amp = 0.1
    apar_phase = 0.35
    bpar_phase = 0.7
    m_pol = 2
    n_tor = 1
    ballooning_amp = 0.45
    ballooning_theta0 = 0.0
    harmonic_amp = 0.25
    harmonic_phase = 0.6
    t = 0.0
    phi = 0.0
    s = (rho - float(rhomin)) / (float(rhomax) - float(rhomin))
    envelope = np.sin(np.pi * s) ** 2
    ballooning = 1.0 + ballooning_amp * np.cos(theta - ballooning_theta0)
    alpha = m_pol * theta - n_tor * phi - omega * t
    density = 0.05 + 0.95 * envelope * (1.0 + 0.35 * np.cos(theta - ballooning_theta0)) * (
        1.0 + 0.35 * np.cos(alpha)
    )
    phi_field = phi_amp * envelope * ballooning * (np.cos(alpha) + harmonic_amp * np.cos(2.0 * alpha + harmonic_phase))
    apar = apar_amp * envelope * (
        np.cos(alpha + apar_phase) + 0.5 * harmonic_amp * np.cos(2.0 * alpha + harmonic_phase - 0.4)
    )
    bpar = bpar_amp * envelope * ballooning * np.sin(alpha + bpar_phase)
    epar = (
        apar_amp
        * envelope
        * omega
        * (np.sin(alpha + apar_phase) + harmonic_amp * np.sin(2.0 * alpha + harmonic_phase - 0.4))
    )
    active = np.asarray(mesh["active_mask"], dtype=bool)
    return {
        "rho_circular": rho,
        "theta_circular": theta,
        "density_ions": np.where(active, density, np.nan),
        "density_electrons": np.where(active, density, np.nan),
        "electrostatic_potential": np.where(active, phi_field, np.nan),
        "parallel_vector_potential": np.where(active, apar, np.nan),
        "parallel_electric_field": np.where(active, epar, np.nan),
        "parallel_magnetic_perturbation": np.where(active, bpar, np.nan),
    }


def _write_exact_h5(path: Path, fields: dict[str, np.ndarray], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.circular_mms_exact.v1"
        h5.create_dataset("metadata_json", data=json.dumps(metadata, indent=2, sort_keys=True))
        for name, value in fields.items():
            h5.create_dataset(name, data=np.asarray(value, dtype=np.float64))


def _write_config(path: Path, *, spacing: float, ghost_layers: int) -> None:
    config = {
        "equilibrium_domain": "equilibrium_domain.h5",
        "equilibrium_source": {
            "path": "circular_mms.nc",
            "spacing": float(spacing),
            "ghost_layers": int(ghost_layers),
            "require_vessel": False,
        },
        "fieldline_mapping": {
            "path": "fieldline_mapping.h5",
            "required": True,
            "write": False,
            "steps": 1,
            "poloidal_field_factor": 1.0,
            "field_interpolation_order": 3,
            "mapping_order": 2,
            "matrix_build_backend": "jax",
        },
        "output_h5": "vlasov_initial_state.h5",
        "velocity": {
            "length_vp": 8.0,
            "quad_type_vp": "simpson",
            "n_vp": 8,
            "length_mu": 32.0,
            "grid_type_mu": "gauss-laguerre",
            "n_mu": 8,
        },
        "phi": {"n_phi": 8, "phi_max": 2.0 * np.pi},
        "timestep": {"scheme": "rk4", "dt": 1.0e-4},
        "static_rhs": {
            "int_order": 3,
            "advection_scheme": "centered",
            "hyp_y": 0.0,
            "hyp_xz": 0.0,
            "hyp_vp": 0.0,
            "buf_zone_size": 2,
            "buf_zone_strength": 1.0,
            "buf_zone_size_axis": 0,
            "buf_zone_strength_axis": 1.0,
            "with_rhs": True,
            "with_em_flutter": True,
            "with_nlin_polarization": True,
            "with_bpar": False,
            "flr_model": "lwa",
        },
        "initial_condition": {
            "initial_perturbation": "none",
            "noise_level": 0.0,
            "noise_seed": 1,
            "use_canonical_maxw": True,
        },
        "normalization": {
            "l_ref": 1.0,
            "b_ref": 1.0,
            "t_ref": 0.02,
            "n_ref": 1.0,
            "m_ref": 1.0,
        },
        "time_stepping": {
            "n_steps": 1,
            "output_h5": "vlasov_timestep_state.h5",
            "boundary_condition": {"type": "genex-dirichlet"},
            "mms": {
                "enabled": True,
                "geometry": "circular",
                "r0": 1.0,
                "rhomin": 0.175,
                "rhomax": 0.375,
                "q": 1.0,
                "nrad": 1,
                "npol": 1,
                "ntor": 1,
                "omega": 1.0,
                "phi_amp": 1.0,
                "apar_amp": 0.35,
                "bpar_amp": 0.1,
                "apar_phase": 0.35,
                "phi_phase": 0.0,
                "bpar_phase": 0.7,
                "m_pol": 2,
                "n_tor": 1,
                "ballooning_amp": 0.45,
                "ballooning_theta0": 0.0,
                "harmonic_amp": 0.25,
                "harmonic_phase": 0.6,
                "flow_amp": 0.01,
                "temp_amp": 0.05,
                "force_fields_exact": False,
                "source_distribution": True,
            },
            "field_solve": {
                "enabled": True,
                "coefficient": 1.0,
                "lambda_value": 0.0,
                "boundary": "genex-dirichlet",
                "tol": 1.0e-9,
            },
        },
        "species": [
            {
                "name": "ions",
                "mass": 2.0,
                "charge": 1.0,
                "dist_initial": "maxwellian",
                "profile": {"type": "uniform", "density": 1.0, "temperature": 1.0},
            },
            {
                "name": "electrons",
                "mass": 0.0005486,
                "charge": -1.0,
                "dist_initial": "maxwellian",
                "profile": {"type": "uniform", "density": 1.0, "temperature": 1.0},
            },
        ],
    }
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _write_readme(path: Path) -> None:
    path.write_text(
        """# Circular MMS Case

This case uses an analytic circular equilibrium with flux surfaces
`rho = sqrt((R - R0)^2 + Z^2)`.  The NetCDF file is generated locally and follows
the same schema as the TCV equilibrium reader.

The exact MMS fields use a helical-periodic circular manufactured solution:

```text
alpha = m_pol theta - n_tor phi - omega t
E(s) = sin(pi (rho-rhomin)/(rhomax-rhomin))^2
phi = phi_amp E(s) (1 + ballooning_amp cos(theta-theta0))
      [cos(alpha + phi_phase) + harmonic_amp cos(2 alpha + harmonic_phase)]
```

Current commands:

```bash
python tools/create_circular_mms_case.py --output-dir case/circular-mms
python -m vlasov.initialization.core --config case/circular-mms/vlasov_config.json --device-runtime --write --output case/circular-mms/vlasov_restart.h5
```
""",
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    r0 = float(args.r0)
    z0 = 0.0
    rho_axis = 0.0
    rho_sep = float(args.rho_sep)
    rho_min = float(args.rho_min)
    rho_max = float(args.rho_max)
    padding = 2.0 * float(args.spacing)
    r_grid = np.arange(r0 - rho_max - padding, r0 + rho_max + padding * 1.5, float(args.equilibrium_spacing))
    z_grid = np.arange(z0 - rho_max - padding, z0 + rho_max + padding * 1.5, float(args.equilibrium_spacing))

    eq_path = out / "circular_mms.nc"
    _write_equilibrium_nc(
        eq_path,
        r0=r0,
        z0=z0,
        rho_axis=rho_axis,
        rho_sep=rho_sep,
        rho_min=rho_min,
        rho_max=rho_max,
        btor_axis=float(args.btor_axis),
        r_grid=r_grid,
        z_grid=z_grid,
    )
    domain = build_equilibrium_domain(
        eq_path,
        spacing=float(args.spacing),
        ghost_layers=int(args.ghost_layers),
        require_vessel=False,
    )
    write_domain_h5(out / "equilibrium_domain.h5", domain)
    fields = _mms_fields(domain, r0=r0, z0=z0, rhomin=rho_min * rho_sep, rhomax=rho_max * rho_sep)
    metadata = {
        "source": "circular helical MMS shape",
        "r0": r0,
        "rho_min_normalized": rho_min,
        "rho_max_normalized": rho_max,
        "rho_sep": rho_sep,
        "phi_amp": 1.0,
        "apar_amp": 0.35,
        "bpar_amp": 0.1,
        "apar_phase": 0.35,
        "phi_phase": 0.0,
        "bpar_phase": 0.7,
        "m_pol": 2,
        "n_tor": 1,
        "ballooning_amp": 0.45,
        "ballooning_theta0": 0.0,
        "harmonic_amp": 0.25,
        "harmonic_phase": 0.6,
        "flow_amp": 0.01,
        "temp_amp": 0.05,
        "coordinates": "rho=sqrt((R-R0)^2+Z^2), theta=atan2(Z,R-R0), alpha=m_pol*theta-n_tor*phi-omega*t",
    }
    _write_exact_h5(out / "circular_mms_exact.h5", fields, metadata)
    _write_config(out / "vlasov_config.json", spacing=float(args.spacing), ghost_layers=int(args.ghost_layers))
    _write_readme(out / "README.md")
    return {
        "case": str(out),
        "equilibrium": str(eq_path),
        "domain": str(out / "equilibrium_domain.h5"),
        "config": str(out / "vlasov_config.json"),
        "exact": str(out / "circular_mms_exact.h5"),
        "active_nodes": int(domain["metadata"]["active_nodes"]),
        "ghost_nodes": int(domain["metadata"]["ghost_nodes"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("case/circular-mms"))
    parser.add_argument("--r0", type=float, default=1.0)
    parser.add_argument("--rho-sep", type=float, default=0.5)
    parser.add_argument("--rho-min", type=float, default=0.35)
    parser.add_argument("--rho-max", type=float, default=0.75)
    parser.add_argument("--btor-axis", type=float, default=1.0)
    parser.add_argument("--equilibrium-spacing", type=float, default=0.005)
    parser.add_argument("--spacing", type=float, default=0.025)
    parser.add_argument("--ghost-layers", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
