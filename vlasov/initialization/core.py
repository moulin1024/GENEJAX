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
    build_state_vector_device_jax,
    build_state_vector_jax,
    canonical_rho_all_species_device_jax,
    canonical_rho_all_species_jax,
)
from .mesh import load_equilibrium_mesh, mesh_from_domain
from .operators import build_operators
from .output import summary, write_initialization_h5
from .profiles import build_profile
from .state import initialize_rk4
from .types import DeviceVlasovInitialization, VlasovConfig, VlasovInitialization


def _format_seconds(value: float) -> str:
    return f"{value:.3f} s"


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
    print(f"  state shape: {tuple(init.timestep.state.distribution.shape)}")
    if wrote_output and output is not None:
        print(f"  HDF5 diagnostic: {output}")
    else:
        print("  HDF5 diagnostic: disabled")
    print(f"  total time: {_format_seconds(total_seconds)}")


def _print_runtime_cli_report(init: DeviceVlasovInitialization, *, total_seconds: float) -> None:
    devices = ", ".join(str(device) for device in jax.devices())
    print("Vlasov device-runtime initialization")
    print(f"  JAX backend: {jax.default_backend()}")
    print(f"  JAX devices: {devices}")
    print(f"  equilibrium: {init.mesh.path}")
    print(f"  mapping: {init.fieldline_mapping.path if init.fieldline_mapping is not None else 'none'}")
    print(f"  mapping runtime: {'JAX BCOO' if init.mapping_bcoo is not None else 'none'}")
    print(f"  points: {init.mesh.n_points} total, {init.mesh.active_points.size} active")
    print(f"  state shape: {tuple(init.state.distribution.shape)}")
    print("  HDF5 diagnostic: disabled")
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
        return mesh, mapping, metadata, mapping_bcoo

    if source.spacing is None:
        raise ValueError("equilibrium_source.spacing is required when equilibrium_source.path is set")
    t0 = time.perf_counter()
    domain = build_equilibrium_domain(
        source.path,
        spacing=float(source.spacing),
        ghost_layers=int(source.ghost_layers),
        require_vessel=bool(source.require_vessel),
    )
    timings["build_equilibrium_domain_seconds"] = _elapsed_since(t0)
    t0 = time.perf_counter()
    mesh = mesh_from_domain(source.path, domain)
    timings["build_vlasov_mesh_seconds"] = _elapsed_since(t0)
    if not config.fieldline_mapping.required:
        return mesh, None, {}, None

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
    mapping_bcoo = build_lagrange_mapping_bcoo_jax(
        domain_grid,
        trace,
        interpolation_order=int(interpolation_order),
    )
    mapping_bcoo.data.block_until_ready()
    timings["fieldline_mapping_bcoo_seconds"] = _elapsed_since(t0)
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
    }
    timings["build_fieldline_mapping_total_seconds"] = (
        timings.get("load_equilibrium_field_seconds", 0.0)
        + timings.get("fieldline_trace_rk4_seconds", 0.0)
        + timings.get("fieldline_mapping_bcoo_seconds", 0.0)
    )
    return mesh, None, metadata, mapping_bcoo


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
    mesh, fieldline_mapping, fieldline_mapping_metadata, mapping_bcoo = _load_mesh_and_runtime_mapping(config, timings)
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
    canonical_rho = canonical_rho_all_species_device_jax(
        mesh,
        velocity_grid,
        config.species,
        config.normalization,
        config.initial_condition.use_canonical_maxw,
    )
    if canonical_rho is not None:
        canonical_rho.block_until_ready()
    timings["canonical_rho_seconds"] = _elapsed_since(t0)

    t0 = time.perf_counter()
    state = build_state_vector_device_jax(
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
        canonical_rho=canonical_rho,
        active_points=active_points,
        boundary_points=boundary_points,
        ghost_points=ghost_points,
        inner_points=inner_points,
        vp=vp,
        vp_weights=vp_weights,
        mu=mu,
        mu_weights=mu_weights,
        phi=phi,
        timings=timings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("vlasov/config.example.json"))
    parser.add_argument("--output", type=Path, default=None, help="Diagnostic HDF5 path; implies --write.")
    parser.add_argument("--write", action="store_true", help="Write diagnostic initialization HDF5.")
    parser.add_argument("--no-write", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help="Print the full machine-readable initialization summary.")
    parser.add_argument("--device-runtime", action="store_true", help="Build device-resident JAX runtime initialization.")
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
            species=config.species,
        )

    cli_t0 = time.perf_counter()
    if args.device_runtime:
        runtime = initialize_runtime_jax(config)
        total_seconds = _elapsed_since(cli_t0)
        result = {
            "equilibrium_domain": str(runtime.mesh.path),
            "fieldline_mapping": (
                str(runtime.fieldline_mapping.path)
                if runtime.fieldline_mapping is not None
                else runtime.fieldline_mapping_metadata
            ),
            "initialization_backend": "jax-device-runtime",
            "jax_default_backend": jax.default_backend(),
            "jax_devices": [str(device) for device in jax.devices()],
            "mapping_runtime": "jax-bcoo" if runtime.mapping_bcoo is not None else None,
            "n_points": runtime.mesh.n_points,
            "n_active": int(runtime.mesh.active_points.size),
            "state_shape": list(runtime.state.distribution.shape),
            "timings": {**runtime.timings, "cli_total_seconds": total_seconds},
        }
        if args.write or args.output is not None:
            raise ValueError("--device-runtime keeps state on device; use the host path for HDF5 diagnostics")
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            _print_runtime_cli_report(runtime, total_seconds=total_seconds)
        return 0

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
