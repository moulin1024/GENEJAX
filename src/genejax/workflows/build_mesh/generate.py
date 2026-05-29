"""Orchestrate runtime ``mesh.nc`` generation."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable

import numpy as np
from netCDF4 import Dataset

from genejax.equilibrium import read_int_order_from_params, read_normalization_from_params
from genejax.io.params import read_run_config

from .backend import resolve_geometry_backend
from genejax.mesh.mesh_products import (
    EquilibriumMeshProducts,
    build_equilibrium_mesh_products,
    read_equilibrium_reference_for_mesh,
)
from genejax.mesh.parallax_mapping import mesh_plane_from_topology
from .products import (
    compute_buffer_zone,
    write_axisymmetric_buffer_zone_values,
    write_axisymmetric_plane_products,
    write_buffer_zone,
    write_magnetic_attributes,
    write_map_matrix,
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
    mesh_layout: str = "legacy",
    spline_backend_override: str | None = None,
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
    default_spline_backend = "parallax-cupy" if resolved_geometry_backend == "cupy" else "parallax-numpy"
    spline_backend = default_spline_backend if spline_backend_override is None else str(spline_backend_override)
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
    layout = str(mesh_layout).lower()
    if layout not in {"legacy", "compressed"}:
        raise ValueError(f"unknown mesh layout: {mesh_layout!r}")
    selected_for_layout = None if phi_indices is None else tuple(int(i) for i in phi_indices)
    compressed_axisymmetric = layout == "compressed"
    if compressed_axisymmetric:
        if int(run_config.mesh.equilibrium_type) != 3:
            raise ValueError("mesh_layout='compressed' requires axisymmetric equilibrium_type=3")
        if selected_for_layout is not None:
            raise ValueError("mesh_layout='compressed' requires generating all phi planes")

    log(f"creating base mesh {output_mesh_path}")
    topology = create_base_mesh_nc(
        output_mesh_path=output_mesh_path,
        equilibrium_path=equilibrium_path,
        params_path=params_path,
        reference=reference,
        flip_z=flip_z,
        initialize_product_arrays=phi_indices is not None,
        compressed_axisymmetric=compressed_axisymmetric,
        progress=log,
    )
    generated_mesh_plane = mesh_plane_from_topology(
        topology,
        build_cart_lookup=resolved_geometry_backend != "cupy",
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
                audit_maps=audit_maps,
                zero_unmapped_fll=zero_unmapped_fll,
                geometry_backend=resolved_geometry_backend,
                mesh_plane=generated_mesh_plane,
            )
            _log_product_timings(first_products, log)
            if audit_maps:
                t_stage = perf_counter()
                log("writing generated map matrices")
                _write_map_matrices(mesh, first_products)
                log(f"  write map matrices: {perf_counter() - t_stage:.3f}s")
            for phi_index in selected:
                products_by_phi[phi_index] = first_products
            plane_t0 = perf_counter()
            log(f"writing axisymmetric plane products for {len(selected)} phi plane(s)")
            write_axisymmetric_plane_products(mesh, first_products, selected)
            log(f"  write plane products: {perf_counter() - plane_t0:.3f}s")
            buffer_compute_t0 = perf_counter()
            buffer_values = compute_buffer_zone(mesh, first_products, first_phi, params_path)
            log(f"  compute buffer zone: {perf_counter() - buffer_compute_t0:.3f}s")
            buffer_write_t0 = perf_counter()
            write_axisymmetric_buffer_zone_values(mesh, selected, buffer_values)
            log(f"  write buffer zones: {perf_counter() - buffer_write_t0:.3f}s")
        else:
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
                    geometry_backend=resolved_geometry_backend,
                    mesh_plane=generated_mesh_plane,
                )
                _log_product_timings(products_by_phi[phi_index], log)
                if audit_maps:
                    t_stage = perf_counter()
                    log(f"[{count}/{len(selected)}] writing generated map matrices for phi_index={phi_index}")
                    _write_map_matrices(mesh, products_by_phi[phi_index])
                    log(f"  write map matrices: {perf_counter() - t_stage:.3f}s")
                log(f"[{count}/{len(selected)}] writing plane products for phi_index={phi_index}")
                t_stage = perf_counter()
                write_plane_products(mesh, products_by_phi[phi_index], phi_index)
                log(f"  write plane products: {perf_counter() - t_stage:.3f}s")
                t_stage = perf_counter()
                write_buffer_zone(mesh, products_by_phi[phi_index], phi_index, params_path)
                log(f"  write buffer zone: {perf_counter() - t_stage:.3f}s")

        attr_t0 = perf_counter()
        log("writing magnetic-field attributes")
        abs_b_max = None
        if products_by_phi:
            first_product = next(iter(products_by_phi.values()))
            abs_b_max = float(np.max(np.asarray(first_product.fields["absB"], dtype=np.float64)))
        write_magnetic_attributes(
            mesh,
            reference,
            float(resolved_l_ref),
            float(resolved_b_ref),
            abs_b_max=abs_b_max,
        )
        log(f"  write magnetic attributes: {perf_counter() - attr_t0:.3f}s")

    log(f"finished writing {output_mesh_path}")
    return {
        "schema": "genejax.workflows.build_mesh.v1",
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
        "mesh_layout": "axisymmetric-compressed" if compressed_axisymmetric else "legacy-2d",
    }


def _write_map_matrices(mesh: Dataset, products: EquilibriumMeshProducts) -> None:
    for map_name, csr in products.map_matrices.items():
        write_map_matrix(mesh, map_name, csr)


def _log_product_timings(products: EquilibriumMeshProducts, log: Callable[[str], None]) -> None:
    timings = products.metadata.get("timings")
    if not isinstance(timings, dict):
        return
    log("  product timings:")
    for name, seconds in timings.items():
        log(f"    {name}: {float(seconds):.3f}s")
