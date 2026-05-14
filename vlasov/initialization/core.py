"""High-level Vlasov initialization pipeline.

This module mirrors the GENEX initialization order without MPI/OpenMP:

1. load or build the equilibrium-domain mesh
2. build phi/velocity grids
3. initialize profiles, distributions, operators, and RK4 state
4. optionally write the initialized state vector

Implementation details live in the neighboring modules; this file is kept as
the orchestration and CLI entry point.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

from equilibria.domain import build_equilibrium_domain
from equilibria.fieldline_mapping import (
    DomainGrid,
    build_lagrange_mapping,
    build_lagrange_mapping_bcoo_jax,
    interpolation_order_from_mapping_order,
    load_equilibrium_field,
    trace_rk4_device,
    trace_result_to_host,
)

from .config import load_config
from .fieldline import FieldlineMapping, load_fieldline_mapping, validate_fieldline_mapping
from .grids import build_phi_grid, build_velocity_grid
from .jax_backend import (
    build_state_vector_device_jit_jax,
    build_state_vector_jax,
    canonical_rho_all_species_jax,
)
from .mesh import BUF_ZONE_PARCON, NOT_BUF_ZONE, load_equilibrium_mesh, mesh_from_domain
from .operators import build_operators
from .output import device_restart_summary, load_device_restart_h5, summary, write_device_restart_h5, write_initialization_h5
from .profiles import build_profile
from .state import initialize_rk4
from .types import DeviceVlasovInitialization, VlasovConfig, VlasovInitialization


def _format_seconds(value: float) -> str:
    return f"{value:.3f} s"


def _target_count(init: VlasovInitialization | DeviceVlasovInitialization) -> int | None:
    if init.mesh.point_not_in_target is None:
        return None
    return int(np.count_nonzero(np.asarray(init.mesh.point_not_in_target) == 0))


def _print_cli_report(init: VlasovInitialization, *, output: Path | None, wrote_output: bool, total_seconds: float) -> None:
    devices = ", ".join(str(device) for device in jax.devices())
    print("Vlasov initialization")
    print(f"  JAX backend: {jax.default_backend()}")
    print(f"  JAX devices: {devices}")
    print(f"  equilibrium: {init.mesh.path}")
    mapping_source = (
        init.fieldline_mapping.path
        if init.fieldline_mapping is not None
        else init.fieldline_mapping_metadata.get("source_domain", "none")
    )
    print(f"  mapping: {mapping_source}")
    print(f"  points: {init.mesh.n_points} total, {init.mesh.active_points.size} active")
    target_count = _target_count(init)
    if target_count is not None:
        print(f"  target points: {target_count}")
    print(f"  state shape: {tuple(init.timestep.state.distribution.shape)}")
    if wrote_output and output is not None:
        print(f"  HDF5 diagnostic: {output}")
    else:
        print("  HDF5 diagnostic: disabled")
    print(f"  total time: {_format_seconds(total_seconds)}")


def _print_runtime_cli_report(
    init: DeviceVlasovInitialization,
    *,
    total_seconds: float,
    output: Path | None = None,
    wrote_output: bool = False,
    loaded_restart: Path | None = None,
) -> None:
    devices = ", ".join(str(device) for device in jax.devices())
    print("Vlasov device-runtime initialization")
    print(f"  JAX backend: {jax.default_backend()}")
    print(f"  JAX devices: {devices}")
    print(f"  equilibrium: {init.mesh.path}")
    print(f"  mapping: {init.fieldline_mapping.path if init.fieldline_mapping is not None else 'none'}")
    print(f"  mapping runtime: {'JAX BCOO' if init.mapping_bcoo is not None else 'none'}")
    print(f"  points: {init.mesh.n_points} total, {init.mesh.active_points.size} active")
    target_count = _target_count(init)
    if target_count is not None:
        print(f"  target points: {target_count}")
    print(f"  state shape: {tuple(init.state.distribution.shape)}")
    if loaded_restart is not None:
        print(f"  restart input: {loaded_restart}")
    if wrote_output and output is not None:
        print(f"  restart output: {output}")
    else:
        print("  restart output: disabled")
    print(f"  total time: {_format_seconds(total_seconds)}")


def _scipy_to_bcoo(matrix) -> jsparse.BCOO:
    coo = matrix.tocoo()
    indices = jnp.column_stack((jnp.asarray(coo.row, dtype=jnp.int32), jnp.asarray(coo.col, dtype=jnp.int32)))
    return jsparse.BCOO((jnp.asarray(coo.data, dtype=jnp.float64), indices), shape=matrix.shape)


def _domain_grid_from_domain(domain: dict) -> DomainGrid:
    return DomainGrid(
        r=np.asarray(domain["r"], dtype=np.float64),
        z=np.asarray(domain["z"], dtype=np.float64),
        active_mask=np.asarray(domain["active_mask"], dtype=bool),
        ghost_mask=np.asarray(domain["ghost_mask"], dtype=bool),
        computational_mask=np.asarray(domain["computational_mask"], dtype=bool),
        metadata=dict(domain.get("metadata", {})),
    )


def _elapsed_since(t0: float) -> float:
    return time.perf_counter() - t0


def _domain_with_static_rhs_metadata(domain: dict, config: VlasovConfig) -> dict:
    metadata = dict(domain.get("metadata", {}))
    metadata.update(
        {
            "buf_zone_size": int(config.static_rhs.buf_zone_size),
            "buf_zone_size_axis": int(config.static_rhs.buf_zone_size_axis),
        }
    )
    return {**domain, "metadata": metadata}


def _trace_complete_rows(domain_grid: DomainGrid, trace, interpolation_order: int) -> np.ndarray:
    active_i, active_j = np.nonzero(domain_grid.active_mask)
    active_to_col = np.full(domain_grid.active_mask.shape, -1, dtype=np.int32)
    active_to_col[active_i, active_j] = np.arange(active_i.size, dtype=np.int32)
    target_r, target_z = jax.device_get((trace.target_r, trace.target_z))
    ns = int(interpolation_order) + 1
    dr = float(domain_grid.r[1] - domain_grid.r[0])
    dz = float(domain_grid.z[1] - domain_grid.z[0])
    ri = (np.asarray(target_r, dtype=np.float64) - domain_grid.r[0]) / dr
    zj = (np.asarray(target_z, dtype=np.float64) - domain_grid.z[0]) / dz
    isw = np.floor(ri).astype(np.int32) - ns // 2 + 1
    jsw = np.floor(zj).astype(np.int32) - ns // 2 + 1
    complete = np.ones(target_r.shape[0], dtype=bool)
    nr, nz = active_to_col.shape
    for di in range(ns):
        for dj in range(ns):
            ci = isw + di
            cj = jsw + dj
            valid = (ci >= 0) & (ci < nr) & (cj >= 0) & (cj < nz)
            safe_i = np.clip(ci, 0, nr - 1)
            safe_j = np.clip(cj, 0, nz - 1)
            complete &= valid & (active_to_col[safe_i, safe_j] >= 0)
    return complete


def _mark_parcon_buffer(mesh, parcon_active_rows: np.ndarray):
    if mesh.buf_zone is None or not np.any(parcon_active_rows):
        return mesh
    buf_zone = np.array(mesh.buf_zone, copy=True)
    parcon_points = np.asarray(mesh.active_points, dtype=np.int64)[parcon_active_rows]
    update = (buf_zone[parcon_points] == NOT_BUF_ZONE)
    buf_zone[parcon_points[update]] = BUF_ZONE_PARCON
    return replace(mesh, buf_zone=buf_zone)


def _build_fieldline_mapping_from_equilibrium(
    config: VlasovConfig,
    domain: dict,
    timings: dict[str, float],
) -> FieldlineMapping | None:
    source = config.equilibrium_source
    if not config.fieldline_mapping.required:
        return None
    if source.path is None:
        t0 = time.perf_counter()
        mapping = load_fieldline_mapping(config.fieldline_mapping.path)
        timings["load_fieldline_mapping_h5_seconds"] = _elapsed_since(t0)
        return mapping
    dphi = config.fieldline_mapping.dphi
    if dphi is None:
        dphi = config.phi.phi_max / max(1, config.phi.n_phi)
    domain_grid = _domain_grid_from_domain(domain)
    t0 = time.perf_counter()
    field = load_equilibrium_field(
        source.path,
        poloidal_field_factor=config.fieldline_mapping.poloidal_field_factor,
    )
    timings["load_equilibrium_field_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    trace = trace_rk4_device(
        domain_grid,
        field,
        dphi=float(dphi),
        n_steps=int(config.fieldline_mapping.steps),
        field_interpolation_order=int(config.fieldline_mapping.field_interpolation_order),
    )
    trace.target_r.block_until_ready()
    timings["fieldline_trace_rk4_seconds"] = _elapsed_since(t0)
    interpolation_order = config.fieldline_mapping.interpolation_order
    if interpolation_order is None:
        interpolation_order = interpolation_order_from_mapping_order(config.fieldline_mapping.mapping_order)
    t0 = time.perf_counter()
    matrix = build_lagrange_mapping(
        domain_grid,
        trace,
        interpolation_order=int(interpolation_order),
        matrix_build_backend=config.fieldline_mapping.matrix_build_backend,
    )
    trace_host = trace_result_to_host(trace)
    timings["fieldline_mapping_matrix_seconds"] = _elapsed_since(t0)
    metadata = {
        "source_equilibrium": str(source.path),
        "source_domain": "in-memory",
        "dphi": float(dphi),
        "steps": int(config.fieldline_mapping.steps),
        "method": "jax-rk4",
        "matrix_build_backend": config.fieldline_mapping.matrix_build_backend,
        "field_interpolation": f"jax-lagrange-order-{int(config.fieldline_mapping.field_interpolation_order)}",
        "field_interpolation_order": int(config.fieldline_mapping.field_interpolation_order),
        "mapping_order": int(config.fieldline_mapping.mapping_order),
        "interpolation": f"lagrange-order-{int(interpolation_order)}-active-with-nearest-fallback",
        "interpolation_order": int(interpolation_order),
        "nrow": int(matrix.shape[0]),
        "ncol": int(matrix.shape[1]),
        "nnz": int(matrix.nnz),
        "empty_rows": int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
        "row_sum_min": float(np.asarray(matrix.sum(axis=1)).min()),
        "row_sum_max": float(np.asarray(matrix.sum(axis=1)).max()),
        "arclength_min": float(np.min(trace_host.arclength)),
        "arclength_max": float(np.max(trace_host.arclength)),
        "displacement_min": float(np.min(np.hypot(trace_host.target_r - trace_host.source_r, trace_host.target_z - trace_host.source_z))),
        "displacement_max": float(np.max(np.hypot(trace_host.target_r - trace_host.source_r, trace_host.target_z - trace_host.source_z))),
    }
    return FieldlineMapping(
        path=Path("<in-memory-fieldline-mapping>"),
        matrix=matrix,
        source_i=trace_host.source_i,
        source_j=trace_host.source_j,
        target_r=trace_host.target_r,
        target_z=trace_host.target_z,
        metadata=metadata,
    )


def _load_mesh_and_mapping(config: VlasovConfig, timings: dict[str, float]) -> tuple:
    source = config.equilibrium_source
    if source.path is None:
        t0 = time.perf_counter()
        mesh = load_equilibrium_mesh(config.equilibrium_domain)
        timings["load_equilibrium_domain_h5_seconds"] = _elapsed_since(t0)
        fieldline_mapping = None
        if config.fieldline_mapping.required or config.fieldline_mapping.path:
            fieldline_mapping = _build_fieldline_mapping_from_equilibrium(config, {}, timings)
        return mesh, fieldline_mapping

    if source.spacing is None:
        raise ValueError("equilibrium_source.spacing is required when equilibrium_source.path is set")
    t0 = time.perf_counter()
    domain = build_equilibrium_domain(
        source.path,
        spacing=float(source.spacing),
        ghost_layers=int(source.ghost_layers),
        require_vessel=bool(source.require_vessel),
    )
    domain = _domain_with_static_rhs_metadata(domain, config)
    timings["build_equilibrium_domain_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    mesh = mesh_from_domain(source.path, domain)
    timings["build_vlasov_mesh_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    fieldline_mapping = _build_fieldline_mapping_from_equilibrium(config, domain, timings)
    timings["build_fieldline_mapping_total_seconds"] = _elapsed_since(t0)
    return mesh, fieldline_mapping


def _load_mesh_and_runtime_mapping(config: VlasovConfig, timings: dict[str, float]) -> tuple:
    source = config.equilibrium_source
    if source.path is None:
        mesh = load_equilibrium_mesh(config.equilibrium_domain)
        mapping = load_fieldline_mapping(config.fieldline_mapping.path) if config.fieldline_mapping.required else None
        mapping_bcoo = _scipy_to_bcoo(mapping.matrix.tocsr()) if mapping is not None else None
        if mapping_bcoo is not None:
            mapping_bcoo.data.block_until_ready()
        metadata = dict(mapping.metadata) if mapping is not None else {}
        static_mappings = {
            "mapping_positive1": mapping_bcoo,
            "mapping_positive2": None,
            "mapping_negative1": None,
            "mapping_negative2": None,
            "fieldline_length_positive1": None,
            "fieldline_length_positive2": None,
            "fieldline_length_negative1": None,
            "fieldline_length_negative2": None,
        }
        return mesh, mapping, metadata, mapping_bcoo, static_mappings

    if source.spacing is None:
        raise ValueError("equilibrium_source.spacing is required when equilibrium_source.path is set")
    t0 = time.perf_counter()
    domain = build_equilibrium_domain(
        source.path,
        spacing=float(source.spacing),
        ghost_layers=int(source.ghost_layers),
        require_vessel=bool(source.require_vessel),
    )
    domain = _domain_with_static_rhs_metadata(domain, config)
    timings["build_equilibrium_domain_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    mesh = mesh_from_domain(source.path, domain)
    timings["build_vlasov_mesh_seconds"] = _elapsed_since(t0)
    if not config.fieldline_mapping.required:
        return mesh, None, {}, None, {}

    dphi = config.fieldline_mapping.dphi
    if dphi is None:
        dphi = config.phi.phi_max / max(1, config.phi.n_phi)
    domain_grid = _domain_grid_from_domain(domain)
    t0 = time.perf_counter()
    field = load_equilibrium_field(
        source.path,
        poloidal_field_factor=config.fieldline_mapping.poloidal_field_factor,
    )
    timings["load_equilibrium_field_seconds"] = _elapsed_since(t0)
    interpolation_order = config.fieldline_mapping.interpolation_order
    if interpolation_order is None:
        interpolation_order = interpolation_order_from_mapping_order(config.fieldline_mapping.mapping_order)

    static_mappings = {}
    parcon_active_rows = np.zeros(mesh.active_points.size, dtype=bool)
    trace_seconds = 0.0
    mapping_seconds = 0.0
    for name, multiplier in (
        ("positive1", 1.0),
        ("positive2", 2.0),
        ("negative1", -1.0),
        ("negative2", -2.0),
    ):
        t0 = time.perf_counter()
        trace = trace_rk4_device(
            domain_grid,
            field,
            dphi=float(multiplier * dphi),
            n_steps=int(config.fieldline_mapping.steps),
            field_interpolation_order=int(config.fieldline_mapping.field_interpolation_order),
        )
        trace.target_r.block_until_ready()
        trace_seconds += _elapsed_since(t0)
        t0 = time.perf_counter()
        mapping = build_lagrange_mapping_bcoo_jax(
            domain_grid,
            trace,
            interpolation_order=int(interpolation_order),
        )
        mapping.data.block_until_ready()
        mapping_seconds += _elapsed_since(t0)
        static_mappings[f"mapping_{name}"] = mapping
        static_mappings[f"fieldline_length_{name}"] = trace.arclength
        parcon_active_rows |= ~_trace_complete_rows(domain_grid, trace, int(interpolation_order))
    mesh = _mark_parcon_buffer(mesh, parcon_active_rows)
    timings["fieldline_trace_rk4_seconds"] = trace_seconds
    timings["fieldline_mapping_bcoo_seconds"] = mapping_seconds
    mapping_bcoo = static_mappings["mapping_positive1"]
    metadata = {
        "source_equilibrium": str(source.path),
        "source_domain": "in-memory",
        "dphi": float(dphi),
        "steps": int(config.fieldline_mapping.steps),
        "method": "jax-rk4",
        "matrix_build_backend": "jax-bcoo",
        "field_interpolation_order": int(config.fieldline_mapping.field_interpolation_order),
        "mapping_order": int(config.fieldline_mapping.mapping_order),
        "interpolation_order": int(interpolation_order),
        "nrow": int(mapping_bcoo.shape[0]),
        "ncol": int(mapping_bcoo.shape[1]),
        "nse": int(mapping_bcoo.nse),
        "static_rhs_mappings": {
            name: int(static_mappings[f"mapping_{name}"].nse)
            for name in ("positive1", "positive2", "negative1", "negative2")
        },
    }
    timings["build_fieldline_mapping_total_seconds"] = (
        timings.get("load_equilibrium_field_seconds", 0.0)
        + timings.get("fieldline_trace_rk4_seconds", 0.0)
        + timings.get("fieldline_mapping_bcoo_seconds", 0.0)
    )
    return mesh, None, metadata, mapping_bcoo, static_mappings


def initialize(config: VlasovConfig) -> VlasovInitialization:
    timings: dict[str, float] = {}
    total_t0 = time.perf_counter()
    mesh, fieldline_mapping = _load_mesh_and_mapping(config, timings)
    if fieldline_mapping is not None:
        t0 = time.perf_counter()
        validate_fieldline_mapping(fieldline_mapping, n_active=mesh.active_points.size)
        timings["validate_fieldline_mapping_seconds"] = _elapsed_since(t0)

    t0 = time.perf_counter()
    velocity_grid = build_velocity_grid(config.velocity)
    timings["build_velocity_grid_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    phi_grid = build_phi_grid(config.phi)
    timings["build_phi_grid_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    profiles = tuple(build_profile(mesh, sp.profile) for sp in config.species)
    timings["build_profiles_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    operators = build_operators(fieldline_mapping)
    timings["build_operators_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    canonical_rho = canonical_rho_all_species_jax(
        mesh,
        velocity_grid,
        config.species,
        config.normalization,
        config.initial_condition.use_canonical_maxw,
    )
    timings["canonical_rho_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    state = build_state_vector_jax(
        mesh,
        phi_grid,
        velocity_grid,
        config.species,
        profiles,
        config.initial_condition,
        config.normalization,
    )
    timings["build_state_vector_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    timestep = initialize_rk4(config.timestep, state)
    timings["initialize_rk4_seconds"] = _elapsed_since(t0)
    timings["initialize_total_seconds"] = _elapsed_since(total_t0)
    return VlasovInitialization(
        config=config,
        mesh=mesh,
        fieldline_mapping=fieldline_mapping,
        velocity_grid=velocity_grid,
        phi_grid=phi_grid,
        profiles=profiles,
        operators=operators,
        timestep=timestep,
        canonical_rho=canonical_rho,
        timings=timings,
    )


def initialize_runtime_jax(config: VlasovConfig) -> DeviceVlasovInitialization:
    """Initialize Vlasov data for direct JAX runtime consumption.

    This path intentionally keeps the expensive state arrays on the active JAX
    device. It is not the audit/export path; HDF5 and NumPy materialization
    should remain explicit diagnostics.
    """
    timings: dict[str, float] = {}
    total_t0 = time.perf_counter()
    mesh, fieldline_mapping, fieldline_mapping_metadata, mapping_bcoo, static_mappings = _load_mesh_and_runtime_mapping(config, timings)
    if mapping_bcoo is not None and mapping_bcoo.shape != (mesh.active_points.size, mesh.active_points.size):
        raise ValueError(
            "runtime field-line mapping shape does not match active mesh points: "
            f"mapping={mapping_bcoo.shape}, active=({mesh.active_points.size}, {mesh.active_points.size})"
        )

    t0 = time.perf_counter()
    velocity_grid = build_velocity_grid(config.velocity)
    timings["build_velocity_grid_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    phi_grid = build_phi_grid(config.phi)
    timings["build_phi_grid_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    profiles = tuple(build_profile(mesh, sp.profile) for sp in config.species)
    timings["build_profiles_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    operators = build_operators(fieldline_mapping, has_parallel_mapping=mapping_bcoo is not None)
    timings["build_operators_seconds"] = _elapsed_since(t0)

    t0 = time.perf_counter()
    state = build_state_vector_device_jit_jax(
        mesh,
        phi_grid,
        velocity_grid,
        config.species,
        profiles,
        config.initial_condition,
        config.normalization,
    )
    state.distribution.block_until_ready()
    timings["build_state_vector_seconds"] = _elapsed_since(t0)

    t0 = time.perf_counter()
    active_points = jnp.asarray(mesh.active_points, dtype=jnp.int32)
    boundary_points = jnp.asarray(mesh.boundary_points, dtype=jnp.int32)
    ghost_points = jnp.asarray(mesh.ghost_points, dtype=jnp.int32)
    inner_points = jnp.asarray(mesh.inner_points, dtype=jnp.int32)
    vp = jnp.asarray(velocity_grid.vp, dtype=jnp.float64)
    vp_weights = jnp.asarray(velocity_grid.vp_weights, dtype=jnp.float64)
    mu = jnp.asarray(velocity_grid.mu, dtype=jnp.float64)
    mu_weights = jnp.asarray(velocity_grid.mu_weights, dtype=jnp.float64)
    phi = jnp.asarray(phi_grid.phi, dtype=jnp.float64)
    jax.block_until_ready((active_points, boundary_points, ghost_points, inner_points, vp, vp_weights, mu, mu_weights, phi))
    timings["runtime_arrays_to_device_seconds"] = _elapsed_since(t0)
    timings["initialize_runtime_total_seconds"] = _elapsed_since(total_t0)

    return DeviceVlasovInitialization(
        config=config,
        mesh=mesh,
        fieldline_mapping=fieldline_mapping,
        fieldline_mapping_metadata=fieldline_mapping_metadata,
        mapping_bcoo=mapping_bcoo,
        velocity_grid=velocity_grid,
        phi_grid=phi_grid,
        profiles=profiles,
        operators=operators,
        state=state,
        canonical_rho=None,
        active_points=active_points,
        boundary_points=boundary_points,
        ghost_points=ghost_points,
        inner_points=inner_points,
        vp=vp,
        vp_weights=vp_weights,
        mu=mu,
        mu_weights=mu_weights,
        phi=phi,
        mapping_positive1=static_mappings.get("mapping_positive1", mapping_bcoo),
        mapping_positive2=static_mappings.get("mapping_positive2"),
        mapping_negative1=static_mappings.get("mapping_negative1"),
        mapping_negative2=static_mappings.get("mapping_negative2"),
        fieldline_length_positive1=static_mappings.get("fieldline_length_positive1"),
        fieldline_length_positive2=static_mappings.get("fieldline_length_positive2"),
        fieldline_length_negative1=static_mappings.get("fieldline_length_negative1"),
        fieldline_length_negative2=static_mappings.get("fieldline_length_negative2"),
        timings=timings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("vlasov/config.example.json"))
    parser.add_argument("--output", type=Path, default=None, help="HDF5 output path; implies --write.")
    parser.add_argument("--write", action="store_true", help="Write HDF5 output: host diagnostic or device-runtime restart.")
    parser.add_argument("--no-write", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help="Print the full machine-readable initialization summary.")
    parser.add_argument("--device-runtime", action="store_true", help="Build device-resident JAX runtime initialization.")
    parser.add_argument("--restart", type=Path, default=None, help="Load a device-runtime restart HDF5 instead of running initialization.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.output is not None:
        config = VlasovConfig(
            equilibrium_domain=config.equilibrium_domain,
            equilibrium_source=config.equilibrium_source,
            fieldline_mapping=config.fieldline_mapping,
            output_h5=args.output,
            velocity=config.velocity,
            phi=config.phi,
            initial_condition=config.initial_condition,
            normalization=config.normalization,
            timestep=config.timestep,
            static_rhs=config.static_rhs,
            species=config.species,
        )

    cli_t0 = time.perf_counter()
    if args.device_runtime:
        runtime = load_device_restart_h5(args.restart, config) if args.restart is not None else initialize_runtime_jax(config)
        result = device_restart_summary(runtime)
        result["fieldline_mapping"] = runtime.fieldline_mapping_metadata
        result["restart_input"] = str(args.restart) if args.restart is not None else None
        result.setdefault("timings", {}).update(runtime.timings)
        wrote_output = False
        write_output = (args.write or args.output is not None) and not args.no_write
        if write_output:
            t0 = time.perf_counter()
            write_device_restart_h5(config.output_h5, runtime)
            wrote_output = True
            result.setdefault("timings", {})["write_device_restart_h5_seconds"] = _elapsed_since(t0)
            result["restart_output"] = str(config.output_h5)
        total_seconds = _elapsed_since(cli_t0)
        result.setdefault("timings", {})["cli_total_seconds"] = total_seconds
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            _print_runtime_cli_report(
                runtime,
                total_seconds=total_seconds,
                output=config.output_h5,
                wrote_output=wrote_output,
                loaded_restart=args.restart,
            )
        return 0

    if args.restart is not None:
        raise ValueError("--restart is only supported with --device-runtime")

    init = initialize(config)
    result = summary(init)
    wrote_output = False
    write_output = (args.write or args.output is not None) and not args.no_write
    if write_output:
        t0 = time.perf_counter()
        write_initialization_h5(config.output_h5, init)
        wrote_output = True
        result.setdefault("timings", {})["write_initialization_h5_seconds"] = _elapsed_since(t0)
    total_seconds = _elapsed_since(cli_t0)
    result.setdefault("timings", {})["cli_total_seconds"] = total_seconds
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        _print_cli_report(init, output=config.output_h5, wrote_output=wrote_output, total_seconds=total_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
