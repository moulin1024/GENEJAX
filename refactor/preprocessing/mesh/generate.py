"""Orchestrate runtime ``mesh.nc`` generation."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from netCDF4 import Dataset

from refactor.preprocessing.equilibrium import read_int_order_from_params, read_normalization_from_params
from refactor.runtime.config import read_run_config

from .backend import resolve_geometry_backend
from .fieldline import MAP_SPECS, EquilibriumMeshProducts, build_equilibrium_mesh_products, read_equilibrium_reference_for_mesh
from .mapping import (
    build_map_csr,
    build_not_in_target,
    build_parcon_array,
    build_parcon_array_cupy,
    csr_row_has_entries,
    csr_row_has_entries_cupy,
)
from .products import (
    mask_fieldline_lengths,
    write_buffer_zone,
    write_magnetic_attributes,
    write_map_matrix,
    write_maps_on_mesh,
    write_not_in_target,
    write_parcon,
    write_plane_products,
)
from .schema import create_base_mesh_nc


def generate_mesh_nc(
    *,
    template_mesh_path: Path | None = None,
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
    geometry_backend: str = "",
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Generate a GENEX/PARALLAX-compatible runtime mesh file."""

    output_mesh_path = Path(output_mesh_path)
    equilibrium_path = Path(equilibrium_path)
    params_path = Path(params_path)
    run_config = read_run_config(params_path)
    resolved_geometry_backend = resolve_geometry_backend(geometry_backend)
    log = progress if progress is not None else (lambda _message: None)
    if template_mesh_path is not None:
        log(f"ignoring legacy template mesh argument: {Path(template_mesh_path)}")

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
    spline_backend = "parallax-cupy" if resolved_geometry_backend == "cupy" else "scipy"
    reference = read_equilibrium_reference_for_mesh(
        equilibrium_path,
        l_ref=float(resolved_l_ref),
        b_ref=float(resolved_b_ref),
        flip_z=flip_z,
        poloidal_field_factor=poloidal_field_factor,
        spline_degree=spline_degree,
        spline_backend=spline_backend,
    )
    intorder = read_int_order_from_params(params_path)
    log(
        f"using intorder={intorder}, l_ref={float(resolved_l_ref):.12g}, "
        f"b_ref={float(resolved_b_ref):.12g}, geometry_backend={resolved_geometry_backend}, "
        f"spline_backend={spline_backend}"
    )

    output_mesh_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"creating base mesh {output_mesh_path}")
    create_base_mesh_nc(
        output_mesh_path=output_mesh_path,
        equilibrium_path=equilibrium_path,
        params_path=params_path,
        reference=reference,
        flip_z=flip_z,
    )

    with Dataset(output_mesh_path, "r+") as mesh:
        n_phi = int(mesh.dimensions["dim_phi"].size)
        selected = tuple(range(n_phi)) if phi_indices is None else tuple(int(i) for i in phi_indices)
        log(f"opened output mesh with n_phi={n_phi}; generating {len(selected)} plane(s)")
        products_by_phi: dict[int, EquilibriumMeshProducts] = {}
        reuse_axisymmetric_products = int(run_config.mesh.equilibrium_type) == 3
        if selected and reuse_axisymmetric_products:
            first_phi = selected[0]
            log(f"[1/{len(selected)}] building axisymmetric geometry products for phi_index={first_phi}")
            first_products = build_equilibrium_mesh_products(
                mesh=mesh,
                reference=reference,
                phi_index=first_phi,
                intorder=intorder,
                rk4_substeps=rk4_substeps,
                audit_maps=False,
                zero_unmapped_fll=False,
                geometry_backend=resolved_geometry_backend,
            )
            for count, phi_index in enumerate(selected, start=1):
                log(f"[{count}/{len(selected)}] writing plane products for phi_index={phi_index}")
                products_by_phi[phi_index] = first_products
                write_plane_products(mesh, first_products, phi_index)
            if audit_maps:
                _stream_maps_for_products(
                    mesh,
                    first_products,
                    phi_indices=selected,
                    intorder=intorder,
                    rk4_substeps=rk4_substeps,
                    zero_unmapped_fll=zero_unmapped_fll,
                    backend=resolved_geometry_backend,
                    log=log,
                )
            for phi_index in selected:
                write_buffer_zone(mesh, first_products, phi_index, params_path)
        else:
            for count, phi_index in enumerate(selected, start=1):
                log(f"[{count}/{len(selected)}] building geometry products for phi_index={phi_index}")
                products_by_phi[phi_index] = build_equilibrium_mesh_products(
                    mesh=mesh,
                    reference=reference,
                    phi_index=phi_index,
                    intorder=intorder,
                    rk4_substeps=rk4_substeps,
                    audit_maps=False,
                    zero_unmapped_fll=False,
                    geometry_backend=resolved_geometry_backend,
                )
                log(f"[{count}/{len(selected)}] writing plane products for phi_index={phi_index}")
                write_plane_products(mesh, products_by_phi[phi_index], phi_index)
                if audit_maps:
                    _stream_maps_for_products(
                        mesh,
                        products_by_phi[phi_index],
                        phi_indices=(phi_index,),
                        intorder=intorder,
                        rk4_substeps=rk4_substeps,
                        zero_unmapped_fll=zero_unmapped_fll,
                        backend=resolved_geometry_backend,
                        log=log,
                    )
                write_buffer_zone(mesh, products_by_phi[phi_index], phi_index, params_path)

        log("writing magnetic-field attributes")
        write_magnetic_attributes(mesh, reference, float(resolved_l_ref), float(resolved_b_ref))

    log(f"finished writing {output_mesh_path}")
    return {
        "schema": "genejax.refactor.preprocessing.mesh.v1",
        "template_mesh": None,
        "output_mesh": str(output_mesh_path),
        "equilibrium": str(equilibrium_path),
        "params": str(params_path),
        "phi_indices": list(selected),
        "intorder": int(intorder),
        "rk4_substeps": int(rk4_substeps),
        "audit_maps": bool(audit_maps),
        "zero_unmapped_fll": bool(zero_unmapped_fll),
        "geometry_backend": resolved_geometry_backend,
        "spline_backend": spline_backend,
    }


def _stream_maps_for_products(
    mesh: Dataset,
    products: EquilibriumMeshProducts,
    *,
    phi_indices: Iterable[int],
    intorder: int,
    rk4_substeps: int,
    zero_unmapped_fll: bool,
    backend: str,
    log: Callable[[str], None],
) -> None:
    phi_indices = tuple(int(index) for index in phi_indices)
    if not phi_indices:
        return

    district = mesh["multigrid"]["multigrid_plane001"]["mesh_lvl_001"]["district"][:]
    first_phi = phi_indices[0]
    not_filler = mesh["RZ_grid"]["not_filler"][first_phi, :]
    not_in_target = build_not_in_target(
        products.reference,
        products.mesh_plane,
        district,
        not_filler,
    )
    for phi_index in phi_indices:
        write_not_in_target(mesh, phi_index, not_in_target)

    maps_on_mesh_mask = None
    for map_index, (map_name, _fll_name, parcon_name, multiplier) in enumerate(MAP_SPECS, start=1):
        log(f"streaming map {map_index}/{len(MAP_SPECS)}: {map_name}")
        csr = build_map_csr(
            products.reference,
            products.mesh_plane,
            multiplier * products.phi_spacing,
            intorder=intorder,
            rk4_substeps=rk4_substeps,
        )
        write_map_matrix(mesh, map_name, csr)
        if backend == "cupy":
            parcon_values = build_parcon_array_cupy(not_in_target, csr)
        else:
            parcon_values = build_parcon_array(not_in_target, csr)
        for phi_index in phi_indices:
            write_parcon(mesh, phi_index, parcon_name, parcon_values)
        row_has_entries = (
            csr_row_has_entries_cupy(csr)
            if backend == "cupy"
            else csr_row_has_entries(csr)
        )
        maps_on_mesh_mask = row_has_entries if maps_on_mesh_mask is None else (maps_on_mesh_mask & row_has_entries)
        del csr

    maps_on_mesh = maps_on_mesh_mask.astype(float)
    for phi_index in phi_indices:
        write_maps_on_mesh(mesh, phi_index, maps_on_mesh)
        if zero_unmapped_fll:
            mask_fieldline_lengths(mesh, phi_index, maps_on_mesh != 0.0)
