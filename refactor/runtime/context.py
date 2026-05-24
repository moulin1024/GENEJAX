"""Build functional static context and initial state objects."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from refactor.mesh_variables import read_all_phi_variable, read_phi_variable
from refactor.geometry import (
    EquilibriumMeshProducts,
    build_equilibrium_mesh_products,
    mesh_plane_from_netcdf,
    read_equilibrium_reference_for_mesh,
)

from .config import read_run_config
from .types import FieldState, SimulationState, SpeciesState, StaticContext
from .grids.velocity import build_velocity_grid


def build_static_context_from_ref(
    *,
    params_path: Path = Path("refactor/audit_ref/default/params_in.txt"),
    mesh_path: Path = Path("refactor/audit_ref/default/mesh.nc"),
    equilibrium_path: Path = Path("refactor/audit_ref/default/TCV-X21.nc"),
    phi_index: int = 0,
    spline_backend: str = "parallax-numpy",
    rk4_substeps: int = 1,
    prefer_mesh_products: bool = True,
) -> StaticContext:
    """Build the first functional static context from the audit reference data."""

    run = read_run_config(params_path)
    reference = read_equilibrium_reference_for_mesh(
        equilibrium_path,
        l_ref=run.normalization.l_ref,
        b_ref=run.normalization.b_ref,
        flip_z=run.numerical_equilibrium.flip_z,
        spline_backend=spline_backend,
    )
    with Dataset(mesh_path) as mesh:
        if prefer_mesh_products and _mesh_has_runtime_products(mesh):
            equilibrium = _equilibrium_products_from_mesh(
                mesh=mesh,
                reference=reference,
                phi_index=phi_index,
                intorder=run.mesh.int_order,
                rk4_substeps=rk4_substeps,
            )
        else:
            equilibrium = build_equilibrium_mesh_products(
                mesh=mesh,
                reference=reference,
                phi_index=phi_index,
                intorder=run.mesh.int_order,
                rk4_substeps=rk4_substeps,
                audit_maps=True,
                zero_unmapped_fll=False,
            )
            if "map_matrices" in mesh.groups:
                equilibrium = replace(
                    equilibrium,
                    map_matrices=_read_map_matrices(mesh),
                    metadata={
                        **equilibrium.metadata,
                        "map_matrices_source": "mesh.nc",
                    },
                )
        if not (prefer_mesh_products and _mesh_has_runtime_products(mesh)) and "parcon" in mesh.groups:
            fll_names = (
                "fll_positive1",
                "fll_positive2",
                "fll_negative1",
                "fll_negative2",
            )
            if all(name in mesh["parcon"].variables for name in fll_names):
                equilibrium = replace(
                    equilibrium,
                    fieldline_lengths={
                        name: read_phi_variable(mesh["parcon"][name], phi_index, dtype=np.float64)
                        for name in fll_names
                    },
                    metadata={
                        **equilibrium.metadata,
                        "map_matrices_source": equilibrium.metadata.get("map_matrices_source", "generated"),
                        "fieldline_lengths_source": "mesh.nc",
                    },
                )
        district = np.asarray(
            mesh["multigrid"]["multigrid_plane001"]["mesh_lvl_001"]["district"][:],
            dtype=np.int64,
        )
        mesh_level = mesh["multigrid"]["multigrid_plane001"]["mesh_lvl_001"]
        field_mesh_data = {
            "cart_i": np.asarray(mesh_level["cart_i"][:], dtype=np.int32),
            "cart_j": np.asarray(mesh_level["cart_j"][:], dtype=np.int32),
            "pinfo": np.asarray(mesh_level["pinfo"][:], dtype=np.int32),
            "district": district.astype(np.int32, copy=False),
            "inner_indices": np.asarray(mesh_level["inner_indices"][:], dtype=np.int32),
            "boundary_indices": np.asarray(mesh_level["boundary_indices"][:], dtype=np.int32),
            "ghost_indices": np.asarray(mesh_level["ghost_indices"][:], dtype=np.int32),
            "index_neighbor": np.asarray(mesh_level["index_neighbor"][:], dtype=np.int32),
        }
        n_phi = int(mesh.dimensions["dim_phi"].size)
        not_ghost = read_phi_variable(mesh["RZ_grid"]["not_ghost"], phi_index, dtype=np.float64)
        not_filler = read_phi_variable(mesh["RZ_grid"]["not_filler"], phi_index, dtype=np.float64)
        buf_zone = read_phi_variable(mesh["RZ_grid"]["buf_zone"], phi_index, dtype=np.int32)
        not_in_target = read_phi_variable(mesh["parcon"]["not_in_target"], phi_index, dtype=np.float64)
        not_ghost_all = read_all_phi_variable(mesh["RZ_grid"]["not_ghost"], n_phi, dtype=np.float64)
        not_filler_all = read_all_phi_variable(mesh["RZ_grid"]["not_filler"], n_phi, dtype=np.float64)
        buf_zone_all = read_all_phi_variable(mesh["RZ_grid"]["buf_zone"], n_phi, dtype=np.int32)
        not_in_target_all = read_all_phi_variable(mesh["parcon"]["not_in_target"], n_phi, dtype=np.float64)
    velocity = build_velocity_grid(run.mesh)

    outside_closed = np.isin(district, [815, 816, 817, 818, 819])
    is_core = np.where((not_filler == 1.0) & ~outside_closed, 1.0, 0.0)
    is_compute = not_in_target * not_ghost * not_filler

    return StaticContext(
        run=run,
        equilibrium=equilibrium,
        velocity=velocity,
        metadata={
            "schema": "genejax.refactor.runtime.static_context.v1",
            "params_path": str(Path(params_path)),
            "mesh_path": str(Path(mesh_path)),
            "equilibrium_path": str(Path(equilibrium_path)),
            "phi_index": int(phi_index),
            "spline_backend": spline_backend,
            "rk4_substeps": int(rk4_substeps),
            "prefer_mesh_products": bool(prefer_mesh_products),
            "mesh_masks": {
                "district": district,
                "not_ghost": not_ghost,
                "not_filler": not_filler,
                "not_in_target": not_in_target,
                "buf_zone": buf_zone,
                "is_core": is_core,
                "is_compute": is_compute,
            },
            "mesh_masks_all_phi": {
                "district": np.broadcast_to(district, not_ghost_all.shape),
                "not_ghost": not_ghost_all,
                "not_filler": not_filler_all,
                "not_in_target": not_in_target_all,
                "buf_zone": buf_zone_all,
                "is_core": np.broadcast_to(is_core, not_ghost_all.shape),
                "is_compute": not_in_target_all * not_ghost_all * not_filler_all,
            },
            "field_mesh": field_mesh_data,
        },
    )


def _mesh_has_runtime_products(mesh: Dataset) -> bool:
    if "magnetic_field" not in mesh.groups or "parcon" not in mesh.groups:
        return False
    magnetic = mesh["magnetic_field"]
    parcon = mesh["parcon"]
    return all(
        name in magnetic.variables
        for name in (
            "absB",
            "normb_R",
            "normb_Z",
            "normb_tor",
            "curl_normb_y",
            "dgyxdy_over_g",
            "dgyzdy_over_g",
            "dgyxdz_over_g",
            "dgyzdx_over_g",
            "inv_g",
            "dabsBdx",
            "dabsBdz",
            "dabsBdy",
            "rho",
            "theta",
            "psi",
        )
    ) and all(
        name in parcon.variables
        for name in (
            "not_in_target",
            "maps_on_mesh",
            "fll_positive1",
            "fll_positive2",
            "fll_negative1",
            "fll_negative2",
            "parcon_positive1",
            "parcon_positive2",
            "parcon_negative1",
            "parcon_negative2",
        )
    )


def _equilibrium_products_from_mesh(
    *,
    mesh: Dataset,
    reference,
    phi_index: int,
    intorder: int,
    rk4_substeps: int,
) -> EquilibriumMeshProducts:
    magnetic = mesh["magnetic_field"]
    parcon = mesh["parcon"]
    mesh_plane = mesh_plane_from_netcdf(mesh, phi_index)
    phi = np.asarray(mesh["phi_grid"]["phi"][:], dtype=np.float64)
    phi_spacing = float(phi[1] - phi[0]) if phi.size > 1 else 0.0
    fields = {
        "psi": read_phi_variable(magnetic["psi"], phi_index, dtype=np.float64),
        "rho": read_phi_variable(magnetic["rho"], phi_index, dtype=np.float64),
        "theta": read_phi_variable(magnetic["theta"], phi_index, dtype=np.float64),
        "absB": read_phi_variable(magnetic["absB"], phi_index, dtype=np.float64),
        "normb_R": read_phi_variable(magnetic["normb_R"], phi_index, dtype=np.float64),
        "normb_Z": read_phi_variable(magnetic["normb_Z"], phi_index, dtype=np.float64),
        "normb_tor": read_phi_variable(magnetic["normb_tor"], phi_index, dtype=np.float64),
        "jacobian": read_phi_variable(mesh["RZ_grid"]["jacobian"], phi_index, dtype=np.float64),
    }
    derived_geometry = {
        name: read_phi_variable(magnetic[name], phi_index, dtype=np.float64)
        for name in (
            "curl_normb_y",
            "dgyxdy_over_g",
            "dgyzdy_over_g",
            "dgyxdz_over_g",
            "dgyzdx_over_g",
            "inv_g",
            "dabsBdx",
            "dabsBdz",
            "dabsBdy",
        )
    }
    fieldline_lengths = {
        name: read_phi_variable(parcon[name], phi_index, dtype=np.float64)
        for name in (
            "fll_positive1",
            "fll_positive2",
            "fll_negative1",
            "fll_negative2",
        )
    }
    parcon_arrays = {
        name: read_phi_variable(parcon[name], phi_index, dtype=np.int32)
        for name in (
            "parcon_positive1",
            "parcon_positive2",
            "parcon_negative1",
            "parcon_negative2",
        )
    }
    return EquilibriumMeshProducts(
        reference=reference,
        mesh_plane=mesh_plane,
        phi=phi,
        phi_spacing=phi_spacing,
        fields=fields,
        derived_geometry=derived_geometry,
        fieldline_lengths=fieldline_lengths,
        fieldline_endpoints={},
        map_matrices=_read_map_matrices(mesh),
        not_in_target=read_phi_variable(parcon["not_in_target"], phi_index, dtype=np.float64),
        maps_on_mesh=read_phi_variable(parcon["maps_on_mesh"], phi_index, dtype=np.float64),
        parcon=parcon_arrays,
        metadata={
            "schema": "genejax.refactor.geometry.mesh_products.v1",
            "phi_index": int(phi_index),
            "intorder": int(intorder),
            "rk4_substeps": int(rk4_substeps),
            "audit_maps": True,
            "zero_unmapped_fll": False,
            "source": "mesh.nc",
        },
    )


def _read_map_matrices(mesh: Dataset) -> dict[str, dict[str, np.ndarray]]:
    if "map_matrices" not in mesh.groups:
        return {}
    return {
        name: {
            "i": np.asarray(group["i"][:], dtype=np.int64),
            "j": np.asarray(group["j"][:], dtype=np.int64),
            "val": np.asarray(group["val"][:], dtype=np.float64),
        }
        for name, group in mesh["map_matrices"].groups.items()
    }


def initialize_empty_state(context: StaticContext) -> SimulationState:
    """Create a shape-correct zero state for the functional pipeline skeleton."""

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    fields = FieldState(
        phi=np.zeros(n_mesh, dtype=np.float64),
        apar=np.zeros(n_mesh, dtype=np.float64),
        bpar=np.zeros(n_mesh, dtype=np.float64),
    )
    n_vp = int(context.run.mesh.n_points_vp)
    n_mu = int(context.run.mesh.n_points_mu)
    species = tuple(
        SpeciesState(
            name=species_config.name,
            distribution=np.zeros((n_mesh, n_vp, n_mu), dtype=np.float64),
        )
        for species_config in context.run.species
    )
    return SimulationState(
        time=0.0,
        step_index=0,
        fields=fields,
        species=species,
        metadata={
            "schema": "genejax.refactor.runtime.simulation_state.v1",
            "state_kind": "zero_skeleton",
        },
    )
