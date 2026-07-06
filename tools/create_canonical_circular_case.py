#!/usr/bin/env python3
"""Create a canonical circular GeneJAX example case.

The generated case is intentionally not a realistic tokamak equilibrium.  It
uses a circular analytic flux function dumped into the numerical-equilibrium
NetCDF schema consumed by the current GeneJAX preprocessing path:

    psi = 0.5 * ((R - R0)**2 + (Z - Z0)**2)
    rho = sqrt((psi - psi_axis) / (psi_sep - psi_axis))

This makes ``rho=1`` the circular separatrix and keeps the example small,
deterministic, and suitable for canonical-Maxwellian smoke tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import netCDF4
import numpy as np


def _inclusive_axis(start: float, stop: float, spacing: float) -> np.ndarray:
    if spacing <= 0.0:
        raise ValueError("spacing must be positive")
    count = int(np.floor((float(stop) - float(start)) / float(spacing))) + 1
    axis = float(start) + float(spacing) * np.arange(count + 1, dtype=np.float64)
    return axis[axis <= float(stop) + 1.0e-12]


def _write_equilibrium_nc(
    path: Path,
    *,
    r0: float,
    z0: float,
    rho_sep: float,
    rho_max: float,
    btor_axis: float,
    spacing: float,
    source_spacing: float,
) -> dict[str, float]:
    physical_radius = float(rho_sep) * float(rho_max)
    source_padding = max(3.0 * float(spacing), 4.0 * float(source_spacing))
    grid_rmin = float(r0) - physical_radius
    grid_rmax = float(r0) + physical_radius
    grid_zmin = float(z0) - physical_radius
    grid_zmax = float(z0) + physical_radius
    spline_rmin = grid_rmin - source_padding
    spline_rmax = grid_rmax + source_padding
    spline_zmin = grid_zmin - source_padding
    spline_zmax = grid_zmax + source_padding

    r_axis = _inclusive_axis(spline_rmin, spline_rmax, source_spacing)
    z_axis = _inclusive_axis(spline_zmin, spline_zmax, source_spacing)
    rr, zz = np.meshgrid(r_axis, z_axis, indexing="xy")
    psi = 0.5 * ((rr - float(r0)) ** 2 + (zz - float(z0)) ** 2)

    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        ds.setncattr("schema", "genejax.canonical_circular_equilibrium.v1")
        ds.setncattr("description", "Analytic circular canonical example; not a real tokamak equilibrium.")

        ds.createDimension("R", r_axis.size)
        ds.createDimension("Z", z_axis.size)

        geom = ds.createGroup("Magnetic_geometry")
        geom.createVariable("R", "f8", ("R",))[:] = r_axis
        geom.createVariable("Z", "f8", ("Z",))[:] = z_axis
        geom.createVariable("psi", "f8", ("Z", "R"))[:, :] = psi
        geom.setncattr("magnetic_axis_R", float(r0))
        geom.setncattr("magnetic_axis_Z", float(z0))
        geom.setncattr("magnetic_axis_units", "normalized")
        geom.setncattr("x_point_R", float(r0))
        geom.setncattr("x_point_Z", float(z0) - float(rho_sep))
        geom.setncattr("x_point_units", "normalized")
        geom.setncattr("axis_Btor", float(btor_axis))
        geom.setncattr("axis_Btor_units", "normalized")
        geom.setncattr("toroidal_field_invert", 1)
        geom.setncattr("poloidal_field_factor", 1.0)

        psi_limits = ds.createGroup("Psi_limits")
        psi_limits.setncattr("psi_axis", 0.0)
        psi_limits.setncattr("psi_separatrix", 0.5 * float(rho_sep) ** 2)
        psi_limits.setncattr("rho_min", 0.0)
        psi_limits.setncattr("rho_max", float(rho_max))
        psi_limits.setncattr("rho_units", "rho/rho_sep")
        psi_limits.setncattr("psi_units", "normalized")

        grid_limits = ds.createGroup("Grid_limits")
        grid_limits.setncattr("spline_rmin", float(spline_rmin))
        grid_limits.setncattr("spline_rmax", float(spline_rmax))
        grid_limits.setncattr("spline_zmin", float(spline_zmin))
        grid_limits.setncattr("spline_zmax", float(spline_zmax))
        grid_limits.setncattr("grid_rmin", float(grid_rmin))
        grid_limits.setncattr("grid_rmax", float(grid_rmax))
        grid_limits.setncattr("grid_zmin", float(grid_zmin))
        grid_limits.setncattr("grid_zmax", float(grid_zmax))

        # The current numerical-equilibrium reader expects this group.  Place a
        # tiny polygon far from the circular domain so it excludes no target.
        empty_exclusion = ds.createGroup("divertor_polygon")
        empty_exclusion.createDimension("points", 5)
        offset = 4.0 * physical_radius
        poly_r = np.array([r0 + offset, r0 + offset * 1.05, r0 + offset * 1.05, r0 + offset, r0 + offset])
        poly_z = np.array([z0 + offset, z0 + offset, z0 + offset * 1.05, z0 + offset * 1.05, z0 + offset])
        empty_exclusion.createVariable("R_points", "f8", ("points",))[:] = poly_r
        empty_exclusion.createVariable("Z_points", "f8", ("points",))[:] = poly_z
        empty_exclusion.setncattr("invert", 0)

    return {
        "grid_rmin": grid_rmin,
        "grid_rmax": grid_rmax,
        "grid_zmin": grid_zmin,
        "grid_zmax": grid_zmax,
        "spline_rmin": spline_rmin,
        "spline_rmax": spline_rmax,
        "spline_zmin": spline_zmin,
        "spline_zmax": spline_zmax,
    }


def _params_text(*, case_name: str, spacing: float, rhomin: float, n_phi: int, n_vp: int, n_mu: int) -> str:
    return f"""! Canonical circular GeneJAX example.
! This is a synthetic circular equilibrium, not a realistic tokamak case.

&params_gpu_offload
    use_gpu_offload                = .false.
    gpu_offload_backend            = 0
    use_parallax_gpu_offload       = .false.
    parallax_gpu_offload_backend   = 0
    use_parallax_gpu_data_explicit = .false.
/

&params_normalization
    L_ref = 1.0
    B_ref = 1.0
    T_ref = 0.02
    n_ref = 1.0
/

&params_mms
/

&params_mesh
    equilibrium_type = 3
    spacing_RZ       = {spacing:.17g}
    n_points_phi     = {int(n_phi)}
    n_points_vp      = {int(n_vp)}
    n_points_mu      = {int(n_mu)}
    n_points_sp      = 2
    length_vp        = 8.0
    length_mu        = 32.0
    quad_type_vp     = "simpson"
    grid_type_mu     = "gauss-laguerre"
    n_levels         = 1
    int_order        = 3
/

&equi_numerical_params
    equilibrium_case        = "{case_name}"
    path_to_netcdf          = "."
    flip_Z                  = .false.
    set_rhomin              = .false.
    rhomin                  = {rhomin:.17g}
    set_exclusion_polygon   = .false.
/

&params_parallelization
    n_procs_phi = 1
    n_procs_vp  = 1
    n_procs_mu  = 1
    n_procs_sp  = 1
/

&params_species
    masses  = 2.0  0.0005486
    charges = 1.0 -1.0
    names   = "ions" "electrons"
/

&params_gyrokinetic_system
    with_em_flutter        = .true.
    with_nlin_polarization = .true.
    with_bpar              = .false.
/

&params_initial_condition
    initial_perturbation = "none"
    use_canonical_maxw   = .true.
    noise_level          = 0.0
    noise_seed           = 1
/

&params_set_blob
/

&params_set_mode
/

&params_time_loop
    dt                    = 1.0e-4
    n_timesteps           = 1
    steps_diagnostics     = 1
    steps_checkpoint      = 1
    time_stepping_scheme  = "rk4"
    start_from_checkpoint = .false.
/

&params_numerical_scheme
    hyp_y                  = 0.0
    hyp_xz                 = 0.0
    hyp_vp                 = 0.0
    buf_zone_size          = 2
    buf_zone_strength      = 1.0
    buf_zone_size_axis     = 0
    buf_zone_strength_axis = 1.0
/

&params_field_solve
    smoother     = "GSRB"
    maxiter      = 15
    restol_zero  = 1.0e-12
/

&params_collisions
    coll_type  = "none"
    relx_type  = "em"
    dens_floor = 1.0e-12
    temp_floor = 1.0e-12
/

&params_source
    source_type = "none"
/

&params_source_lapd
/
"""


def _species_text(*, density: float, temperature: float) -> str:
    return f"""&params_species_config
    dist_initial_type = "maxw"
    is_isotropic      = .true.
    profile_type_dens = "uniform"
    profile_type_temp = "uniform"
    density           = {float(density):.17g}
    temperature       = {float(temperature):.17g}
/

&params_profile_sine_dens
    rho_min = 0.25
    rho_max = 0.95
    amp_min = 1.0
    amp_max = 1.0
/

&params_profile_sine_temp
    rho_min = 0.25
    rho_max = 0.95
    amp_min = 1.0
    amp_max = 1.0
/
"""


def _readme_text(*, case_name: str) -> str:
    return f"""# Canonical Circular Case

This is a synthetic circular canonical example, not a real tokamak simulation.
The equilibrium is analytic,
`psi = 0.5 * ((R - R0)^2 + (Z - Z0)^2)`, and is written into the
numerical-equilibrium NetCDF schema so the normal GeneJAX preprocessing path can
consume it.

Generated files:

- `{case_name}.nc`: circular equilibrium source
- `params_in.txt`: GeneJAX namelist using `use_canonical_maxw = .true.`
- `params_ions.txt`, `params_electrons.txt`: uniform Maxwellian profiles

Current GeneJAX commands:

```bash
python tools/create_canonical_circular_case.py --output-dir case/canonical-circular
python -m genejax.mesh case/canonical-circular/params_in.txt --output-mesh case/canonical-circular/mesh.nc --no-flip-z
python -m genejax.run case/canonical-circular/params_in.txt --output-dir genejax_run --no-jax-distributed --field-solver direct
```

Refactor commands:

```bash
python tools/create_canonical_circular_case.py --output-dir case/canonical-circular
PYTHONPATH=refactor/src python -m genejax_refactor.cli.mesh case/canonical-circular/params_in.txt --output-mesh case/canonical-circular/mesh.nc --no-flip-z
PYTHONPATH=refactor/src python -m genejax_refactor.cli.run case/canonical-circular/params_in.txt --mesh case/canonical-circular/mesh.nc --output-dir case/canonical-circular/refactor_run --field-solver direct
```

Plot one toroidal slice of the field outputs:

```bash
python tools/plot_refactor_field_slice_gif.py case/canonical-circular/refactor_run --mesh case/canonical-circular/mesh.nc --phi-index 0 --variables phi apar bpar --output case/canonical-circular/field_slice_phi000.gif
```
"""


def run(args: argparse.Namespace) -> dict[str, object]:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    case_name = str(args.case_name)
    equilibrium_path = out / f"{case_name}.nc"
    limits = _write_equilibrium_nc(
        equilibrium_path,
        r0=float(args.r0),
        z0=float(args.z0),
        rho_sep=float(args.rho_sep),
        rho_max=float(args.rho_max),
        btor_axis=float(args.btor_axis),
        spacing=float(args.spacing),
        source_spacing=float(args.source_spacing),
    )
    params_path = out / "params_in.txt"
    params_path.write_text(
        _params_text(
            case_name=case_name,
            spacing=float(args.spacing),
            rhomin=float(args.rho_min),
            n_phi=int(args.n_phi),
            n_vp=int(args.n_vp),
            n_mu=int(args.n_mu),
        ),
        encoding="utf-8",
    )
    (out / "params_ions.txt").write_text(
        _species_text(density=float(args.density), temperature=float(args.ion_temperature)),
        encoding="utf-8",
    )
    (out / "params_electrons.txt").write_text(
        _species_text(density=float(args.density), temperature=float(args.electron_temperature)),
        encoding="utf-8",
    )
    (out / "README.md").write_text(_readme_text(case_name=case_name), encoding="utf-8")
    return {
        "case": str(out),
        "params": str(params_path),
        "equilibrium": str(equilibrium_path),
        "canonical_maxwellian": True,
        "geometry": "canonical circular",
        "not_real_tokamak": True,
        "limits": limits,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("case/canonical-circular"))
    parser.add_argument("--case-name", default="canonical_circular")
    parser.add_argument("--r0", type=float, default=1.0)
    parser.add_argument("--z0", type=float, default=0.0)
    parser.add_argument("--rho-sep", type=float, default=0.5)
    parser.add_argument("--rho-min", type=float, default=0.0)
    parser.add_argument("--rho-max", type=float, default=1.15)
    parser.add_argument("--btor-axis", type=float, default=1.0)
    parser.add_argument("--spacing", type=float, default=0.025)
    parser.add_argument("--source-spacing", type=float, default=0.00625)
    parser.add_argument("--n-phi", type=int, default=8)
    parser.add_argument("--n-vp", type=int, default=8)
    parser.add_argument("--n-mu", type=int, default=8)
    parser.add_argument("--density", type=float, default=1.0)
    parser.add_argument("--ion-temperature", type=float, default=1.0)
    parser.add_argument("--electron-temperature", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
