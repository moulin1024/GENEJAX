"""Export JAX-generated geometry initialization products to ``mesh.nc``."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from netCDF4 import Dataset

from refactor.geometry.audit import read_int_order_from_params, read_normalization_from_params
from refactor.geometry.mesh_products import MAP_SPECS, EquilibriumMeshProducts, read_equilibrium_reference_for_mesh

from .mesh_products import build_equilibrium_mesh_products


def generate_mesh_nc(
    *,
    template_mesh_path: Path,
    output_mesh_path: Path,
    equilibrium_path: Path,
    params_path: Path,
    phi_indices: Iterable[int] | None = None,
    flip_z: bool = True,
    poloidal_field_factor: float = 1.0,
    l_ref: float | None = None,
    b_ref: float | None = None,
    equilibrium_l_ref_fallback: float = 1.0,
    equilibrium_b_ref_fallback: float = 1.0,
    spline_degree: int = 3,
    rk4_substeps: int = 1,
    audit_maps: bool = True,
    zero_unmapped_fll: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Generate a mesh file with JAX-accelerated equilibrium products.

    ``template_mesh_path`` supplies the topology, dimensions, attributes, and
    non-equilibrium mesh metadata.  The output is a copy with magnetic-field,
    field-line-length, parcon, and map-matrix products overwritten.
    """

    template_mesh_path = Path(template_mesh_path)
    output_mesh_path = Path(output_mesh_path)
    equilibrium_path = Path(equilibrium_path)
    params_path = Path(params_path)
    log = progress if progress is not None else (lambda _message: None)
    if template_mesh_path.resolve() == output_mesh_path.resolve():
        raise ValueError("output_mesh_path must differ from template_mesh_path")

    log(f"reading normalization from {params_path}")
    resolved_l_ref = l_ref
    resolved_b_ref = b_ref
    if resolved_l_ref is None or resolved_b_ref is None:
        l_ref_from_params, b_ref_from_params = read_normalization_from_params(params_path)
        resolved_l_ref = resolved_l_ref if resolved_l_ref is not None else l_ref_from_params
        resolved_b_ref = resolved_b_ref if resolved_b_ref is not None else b_ref_from_params
    if resolved_l_ref is None:
        resolved_l_ref = equilibrium_l_ref_fallback
    if resolved_b_ref is None:
        resolved_b_ref = equilibrium_b_ref_fallback

    log(f"loading equilibrium reference from {equilibrium_path}")
    reference = read_equilibrium_reference_for_mesh(
        equilibrium_path,
        l_ref=float(resolved_l_ref),
        b_ref=float(resolved_b_ref),
        flip_z=flip_z,
        poloidal_field_factor=poloidal_field_factor,
        spline_degree=spline_degree,
        spline_backend="parallax-jax",
    )
    intorder = read_int_order_from_params(params_path)
    log(f"using intorder={intorder}, l_ref={float(resolved_l_ref):.12g}, b_ref={float(resolved_b_ref):.12g}")

    output_mesh_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"copying template mesh {template_mesh_path} -> {output_mesh_path}")
    shutil.copy2(template_mesh_path, output_mesh_path)

    with Dataset(output_mesh_path, "r+") as mesh:
        n_phi = int(mesh.dimensions["dim_phi"].size)
        selected = tuple(range(n_phi)) if phi_indices is None else tuple(int(i) for i in phi_indices)
        log(f"opened output mesh with n_phi={n_phi}; generating {len(selected)} plane(s)")
        products_by_phi: dict[int, EquilibriumMeshProducts] = {}
        for count, phi_index in enumerate(selected, start=1):
            log(f"[{count}/{len(selected)}] building geometry products for phi_index={phi_index}")
            products_by_phi[phi_index] = build_equilibrium_mesh_products(
                mesh=mesh,
                reference=reference,
                phi_index=phi_index,
                intorder=intorder,
                rk4_substeps=rk4_substeps,
                audit_maps=audit_maps,
                zero_unmapped_fll=zero_unmapped_fll,
            )
            log(f"[{count}/{len(selected)}] writing plane products for phi_index={phi_index}")
            _write_plane_products(mesh, products_by_phi[phi_index], phi_index)

        first_phi = selected[0] if selected else 0
        if audit_maps and first_phi in products_by_phi:
            log(f"writing map matrices from phi_index={first_phi}")
            _write_map_matrices(mesh, products_by_phi[first_phi])

        log("writing magnetic-field attributes")
        _write_magnetic_attributes(mesh, reference, float(resolved_l_ref), float(resolved_b_ref))

    log(f"finished writing {output_mesh_path}")
    return {
        "schema": "genejax.refactor.execution.jax.geometry.export.v1",
        "template_mesh": str(template_mesh_path),
        "output_mesh": str(output_mesh_path),
        "equilibrium": str(equilibrium_path),
        "params": str(params_path),
        "phi_indices": list(selected),
        "intorder": int(intorder),
        "rk4_substeps": int(rk4_substeps),
        "audit_maps": bool(audit_maps),
        "zero_unmapped_fll": bool(zero_unmapped_fll),
    }


def _write_plane_products(mesh: Dataset, products: EquilibriumMeshProducts, phi_index: int) -> None:
    magnetic = mesh["magnetic_field"]
    rz_grid = mesh["RZ_grid"]
    parcon = mesh["parcon"]

    for name, values in products.fields.items():
        if name == "jacobian":
            rz_grid["jacobian"][phi_index, :] = np.asarray(values, dtype=np.float64)
        elif name in magnetic.variables:
            magnetic[name][phi_index, :] = np.asarray(values, dtype=np.float64)

    for name, values in products.derived_geometry.items():
        if name in magnetic.variables:
            magnetic[name][phi_index, :] = np.asarray(values, dtype=np.float64)

    for _map_name, fll_name, parcon_name, _multiplier in MAP_SPECS:
        if fll_name in parcon.variables:
            parcon[fll_name][phi_index, :] = np.asarray(products.fieldline_lengths[fll_name], dtype=np.float64)
        if parcon_name in parcon.variables and parcon_name in products.parcon:
            parcon[parcon_name][phi_index, :] = np.asarray(products.parcon[parcon_name], dtype=np.int32)

    if products.not_in_target is not None and "not_in_target" in parcon.variables:
        parcon["not_in_target"][phi_index, :] = np.asarray(products.not_in_target, dtype=np.float64)
    if products.maps_on_mesh is not None and "maps_on_mesh" in parcon.variables:
        parcon["maps_on_mesh"][phi_index, :] = np.asarray(products.maps_on_mesh, dtype=np.float64)


def _write_map_matrices(mesh: Dataset, products: EquilibriumMeshProducts) -> None:
    if "map_matrices" not in mesh.groups:
        return
    group = mesh["map_matrices"]
    for map_name, csr in products.map_matrices.items():
        if map_name not in group.groups:
            continue
        target = group[map_name]
        _assign_same_shape(target["i"], np.asarray(csr["i"], dtype=np.int32), map_name, "i")
        _assign_same_shape(target["j"], np.asarray(csr["j"], dtype=np.int32), map_name, "j")
        _assign_same_shape(target["val"], np.asarray(csr["val"], dtype=np.float64), map_name, "val")


def _assign_same_shape(variable, values: np.ndarray, group_name: str, variable_name: str) -> None:
    if tuple(variable.shape) != tuple(values.shape):
        raise ValueError(
            f"{group_name}/{variable_name} shape mismatch: template={tuple(variable.shape)} generated={values.shape}"
        )
    variable[:] = values


def _write_magnetic_attributes(mesh: Dataset, reference, l_ref: float, b_ref: float) -> None:
    if "magnetic_field" not in mesh.groups:
        return
    magnetic = mesh["magnetic_field"]
    magnetic.setncattr("psi_norm_fac", reference.psi_dump_norm_fac)
    magnetic.setncattr("psi_lo", reference.psi_axis / reference.psi_dump_norm_fac)
    magnetic.setncattr("psi_up", reference.psi_separatrix / reference.psi_dump_norm_fac)
    if "absB" in magnetic.variables:
        magnetic.setncattr("absB_max", float(np.max(magnetic["absB"][:])))
