"""HDF5 output and summary helpers for Vlasov initialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

from .operators import build_operators
from .profiles import build_profile
from .types import (
    DeviceStateVector,
    DeviceVlasovInitialization,
    EquilibriumMesh,
    PhiGrid,
    VelocityGrid,
    VlasovConfig,
    VlasovInitialization,
)

STATIC_RESTART_MESH_FIELDS = (
    "point_dabsBdx",
    "point_dabsBdy",
    "point_dabsBdz",
    "point_normb_R",
    "point_normb_Z",
    "point_inv_g",
    "point_dgyxdy_over_g",
    "point_dgyzdy_over_g",
    "point_dgyxdz_over_g",
    "point_dgyzdx_over_g",
    "point_immersed_alpha",
    "point_immersed_boundary_distance",
    "neighbor_indices",
    "buf_zone",
)


def write_initialization_h5(path: Path, init: VlasovInitialization) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = init.timestep.state
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.vlasov.initialization.v1"
        h5.attrs["equilibrium_domain"] = str(init.mesh.path)
        if init.fieldline_mapping is not None:
            h5.attrs["fieldline_mapping"] = str(init.fieldline_mapping.path)
        h5.attrs["dt"] = init.timestep.dt
        h5.attrs["timestep_scheme"] = "rk4"
        h5.attrs["initial_perturbation"] = init.config.initial_condition.initial_perturbation
        h5.attrs["initialization_backend"] = "jax"
        h5.attrs["jax_default_backend"] = jax.default_backend()
        h5.create_dataset("r_points", data=init.mesh.point_r)
        h5.create_dataset("z_points", data=init.mesh.point_z)
        h5.create_dataset("point_i", data=init.mesh.point_i)
        h5.create_dataset("point_j", data=init.mesh.point_j)
        h5.create_dataset("point_rho", data=init.mesh.point_rho)
        h5.create_dataset("point_profile_rho", data=init.mesh.point_profile_rho)
        h5.create_dataset("point_district", data=init.mesh.point_district)
        h5.create_dataset("point_psi_norm", data=init.mesh.point_psi_norm)
        h5.create_dataset("point_absB", data=init.mesh.point_absB)
        h5.create_dataset("point_normb_tor_times_r", data=init.mesh.point_normb_tor_times_r)
        h5.create_dataset("point_curl_normb_y", data=init.mesh.point_curl_normb_y)
        if init.mesh.point_not_in_target is not None:
            h5.create_dataset("point_not_in_target", data=init.mesh.point_not_in_target)
        h5.create_dataset("active_points", data=init.mesh.active_points)
        h5.create_dataset("ghost_points", data=init.mesh.ghost_points)
        h5.create_dataset("boundary_points", data=init.mesh.boundary_points)
        h5.create_dataset("inner_points", data=init.mesh.inner_points)
        h5.create_dataset("vp", data=init.velocity_grid.vp)
        h5.create_dataset("vp_weights", data=init.velocity_grid.vp_weights)
        h5.create_dataset("mu", data=init.velocity_grid.mu)
        h5.create_dataset("mu_weights", data=init.velocity_grid.mu_weights)
        h5.create_dataset("phi", data=init.phi_grid.phi)
        h5.create_dataset("rk4_nodes", data=init.timestep.nodes)
        h5.create_dataset("rk4_weights", data=init.timestep.weights)
        h5.create_dataset("distribution", data=state.distribution, compression="gzip")
        h5.create_dataset("density", data=state.density, compression="gzip")
        h5.create_dataset("temperature", data=state.temperature, compression="gzip")
        h5.create_dataset("electrostatic_potential", data=state.electrostatic_potential)
        h5.create_dataset("parallel_vector_potential", data=state.parallel_vector_potential)
        h5.create_dataset("parallel_magnetic_perturbation", data=state.parallel_magnetic_perturbation)
        h5.create_dataset("parallel_electric_field", data=state.parallel_electric_field)
        if init.canonical_rho is not None:
            h5.create_dataset("canonical_rho", data=init.canonical_rho, compression="gzip")
        if init.fieldline_mapping is not None:
            group = h5.create_group("fieldline_mapping")
            group.attrs["source"] = str(init.fieldline_mapping.path)
            group.create_dataset("csr_indptr", data=init.fieldline_mapping.matrix.indptr)
            group.create_dataset("csr_indices", data=init.fieldline_mapping.matrix.indices)
            group.create_dataset("csr_data", data=init.fieldline_mapping.matrix.data)
        h5.create_dataset(
            "metadata_json",
            data=json.dumps(summary(init), indent=2, sort_keys=True),
        )


def _write_json_dataset(h5: h5py.File, name: str, value: Any) -> None:
    h5.create_dataset(name, data=json.dumps(value, indent=2, sort_keys=True))


def _read_json_dataset(h5: h5py.File, name: str) -> dict[str, Any]:
    if name not in h5:
        return {}
    raw = h5[name][()]
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(str(raw))


def _write_mesh_restart(group: h5py.Group, mesh: EquilibriumMesh) -> None:
    group.attrs["path"] = str(mesh.path)
    group.attrs["spacing_r"] = mesh.spacing_r
    group.attrs["spacing_z"] = mesh.spacing_z
    for name in (
        "r",
        "z",
        "rr",
        "zz",
        "active_mask",
        "ghost_mask",
        "boundary_mask",
        "included_mask",
        "point_i",
        "point_j",
        "point_r",
        "point_z",
        "point_rho",
        "point_profile_rho",
        "point_district",
        "point_psi_norm",
        "point_absB",
        "point_normb_tor_times_r",
        "point_curl_normb_y",
        "active_points",
        "ghost_points",
        "boundary_points",
        "inner_points",
    ):
        group.create_dataset(name, data=getattr(mesh, name))
    if mesh.point_not_in_target is not None:
        group.create_dataset("point_not_in_target", data=mesh.point_not_in_target)
    for name in STATIC_RESTART_MESH_FIELDS:
        value = getattr(mesh, name, None)
        if value is not None:
            group.create_dataset(name, data=value)
    _write_json_dataset(group, "metadata_json", mesh.metadata)


def _load_mesh_restart(group: h5py.Group) -> EquilibriumMesh:
    return EquilibriumMesh(
        path=Path(str(group.attrs["path"])),
        r=np.asarray(group["r"], dtype=np.float64),
        z=np.asarray(group["z"], dtype=np.float64),
        rr=np.asarray(group["rr"], dtype=np.float64),
        zz=np.asarray(group["zz"], dtype=np.float64),
        active_mask=np.asarray(group["active_mask"], dtype=bool),
        ghost_mask=np.asarray(group["ghost_mask"], dtype=bool),
        boundary_mask=np.asarray(group["boundary_mask"], dtype=bool),
        included_mask=np.asarray(group["included_mask"], dtype=bool),
        point_i=np.asarray(group["point_i"], dtype=np.int32),
        point_j=np.asarray(group["point_j"], dtype=np.int32),
        point_r=np.asarray(group["point_r"], dtype=np.float64),
        point_z=np.asarray(group["point_z"], dtype=np.float64),
        point_rho=np.asarray(group["point_rho"], dtype=np.float64),
        point_profile_rho=np.asarray(group["point_profile_rho"], dtype=np.float64),
        point_district=np.asarray(group["point_district"], dtype=np.int16),
        point_psi_norm=np.asarray(group["point_psi_norm"], dtype=np.float64),
        point_absB=np.asarray(group["point_absB"], dtype=np.float64),
        point_normb_tor_times_r=np.asarray(group["point_normb_tor_times_r"], dtype=np.float64),
        point_curl_normb_y=np.asarray(group["point_curl_normb_y"], dtype=np.float64),
        point_not_in_target=(
            np.asarray(group["point_not_in_target"], dtype=np.int16) if "point_not_in_target" in group else None
        ),
        active_points=np.asarray(group["active_points"], dtype=np.int64),
        ghost_points=np.asarray(group["ghost_points"], dtype=np.int64),
        boundary_points=np.asarray(group["boundary_points"], dtype=np.int64),
        inner_points=np.asarray(group["inner_points"], dtype=np.int64),
        spacing_r=float(group.attrs["spacing_r"]),
        spacing_z=float(group.attrs["spacing_z"]),
        metadata=_read_json_dataset(group, "metadata_json"),
        point_dabsBdx=np.asarray(group["point_dabsBdx"], dtype=np.float64) if "point_dabsBdx" in group else None,
        point_dabsBdy=np.asarray(group["point_dabsBdy"], dtype=np.float64) if "point_dabsBdy" in group else None,
        point_dabsBdz=np.asarray(group["point_dabsBdz"], dtype=np.float64) if "point_dabsBdz" in group else None,
        point_normb_R=np.asarray(group["point_normb_R"], dtype=np.float64) if "point_normb_R" in group else None,
        point_normb_Z=np.asarray(group["point_normb_Z"], dtype=np.float64) if "point_normb_Z" in group else None,
        point_inv_g=np.asarray(group["point_inv_g"], dtype=np.float64) if "point_inv_g" in group else None,
        point_dgyxdy_over_g=(
            np.asarray(group["point_dgyxdy_over_g"], dtype=np.float64) if "point_dgyxdy_over_g" in group else None
        ),
        point_dgyzdy_over_g=(
            np.asarray(group["point_dgyzdy_over_g"], dtype=np.float64) if "point_dgyzdy_over_g" in group else None
        ),
        point_dgyxdz_over_g=(
            np.asarray(group["point_dgyxdz_over_g"], dtype=np.float64) if "point_dgyxdz_over_g" in group else None
        ),
        point_dgyzdx_over_g=(
            np.asarray(group["point_dgyzdx_over_g"], dtype=np.float64) if "point_dgyzdx_over_g" in group else None
        ),
        point_immersed_alpha=(
            np.asarray(group["point_immersed_alpha"], dtype=np.float64) if "point_immersed_alpha" in group else None
        ),
        point_immersed_boundary_distance=(
            np.asarray(group["point_immersed_boundary_distance"], dtype=np.float64)
            if "point_immersed_boundary_distance" in group
            else None
        ),
        neighbor_indices=np.asarray(group["neighbor_indices"], dtype=np.int32) if "neighbor_indices" in group else None,
        buf_zone=np.asarray(group["buf_zone"], dtype=np.int16) if "buf_zone" in group else None,
    )


def _write_bcoo_group(parent: h5py.Group, name: str, mapping: Any) -> None:
    if mapping is None:
        return
    group = parent.create_group(name)
    group.attrs["shape"] = mapping.shape
    data, indices = jax.device_get((mapping.data, mapping.indices))
    group.create_dataset("data", data=np.asarray(data, dtype=np.float64))
    group.create_dataset("indices", data=np.asarray(indices, dtype=np.int32))


def _read_bcoo_group(parent: h5py.Group, name: str) -> jsparse.BCOO | None:
    if name not in parent:
        return None
    group = parent[name]
    shape = tuple(int(x) for x in group.attrs["shape"])
    return jsparse.BCOO(
        (
            jnp.asarray(np.asarray(group["data"], dtype=np.float64)),
            jnp.asarray(np.asarray(group["indices"], dtype=np.int32)),
        ),
        shape=shape,
    )


def write_device_restart_h5(path: Path, init: DeviceVlasovInitialization) -> None:
    """Write a device-runtime restart file.

    This schema is intentionally separate from the host/audit diagnostic HDF5:
    it stores exactly the arrays needed to reconstruct DeviceVlasovInitialization
    without rerunning equilibrium, mapping, or distribution initialization.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = init.state
    distribution, density, temperature, electrostatic_potential, parallel_vector_potential, parallel_magnetic_perturbation, parallel_electric_field = jax.device_get(
        (
            state.distribution,
            state.density,
            state.temperature,
            state.electrostatic_potential,
            state.parallel_vector_potential,
            state.parallel_magnetic_perturbation,
            state.parallel_electric_field,
        )
    )
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.vlasov.device_restart.v1"
        h5.attrs["initialization_backend"] = "jax-device-runtime"
        h5.attrs["jax_default_backend_written"] = jax.default_backend()
        h5.attrs["equilibrium_domain"] = str(init.mesh.path)
        _write_json_dataset(h5, "fieldline_mapping_metadata_json", init.fieldline_mapping_metadata)
        _write_json_dataset(h5, "restart_summary_json", device_restart_summary(init))

        _write_mesh_restart(h5.create_group("mesh"), init.mesh)

        grids = h5.create_group("grids")
        grids.create_dataset("vp", data=init.velocity_grid.vp)
        grids.create_dataset("vp_weights", data=init.velocity_grid.vp_weights)
        grids.create_dataset("mu", data=init.velocity_grid.mu)
        grids.create_dataset("mu_weights", data=init.velocity_grid.mu_weights)
        grids.create_dataset("phi", data=init.phi_grid.phi)
        grids.create_dataset("phi_weights", data=init.phi_grid.weights)

        state_group = h5.create_group("state")
        state_group.create_dataset("distribution", data=np.asarray(distribution, dtype=np.float64))
        state_group.create_dataset("density", data=np.asarray(density, dtype=np.float64))
        state_group.create_dataset("temperature", data=np.asarray(temperature, dtype=np.float64))
        state_group.create_dataset("electrostatic_potential", data=np.asarray(electrostatic_potential, dtype=np.float64))
        state_group.create_dataset("parallel_vector_potential", data=np.asarray(parallel_vector_potential, dtype=np.float64))
        state_group.create_dataset("parallel_magnetic_perturbation", data=np.asarray(parallel_magnetic_perturbation, dtype=np.float64))
        state_group.create_dataset("parallel_electric_field", data=np.asarray(parallel_electric_field, dtype=np.float64))

        _write_bcoo_group(h5, "mapping_bcoo", init.mapping_bcoo)
        _write_bcoo_group(h5, "mapping_positive1", init.mapping_positive1)
        _write_bcoo_group(h5, "mapping_positive2", init.mapping_positive2)
        _write_bcoo_group(h5, "mapping_negative1", init.mapping_negative1)
        _write_bcoo_group(h5, "mapping_negative2", init.mapping_negative2)
        lengths = h5.create_group("fieldline_lengths")
        for name in (
            "fieldline_length_positive1",
            "fieldline_length_positive2",
            "fieldline_length_negative1",
            "fieldline_length_negative2",
        ):
            value = getattr(init, name, None)
            if value is not None:
                lengths.create_dataset(name.removeprefix("fieldline_length_"), data=np.asarray(jax.device_get(value), dtype=np.float64))


def load_device_restart_h5(path: Path, config: VlasovConfig) -> DeviceVlasovInitialization:
    """Load a device-runtime restart file onto the active JAX device."""
    path = Path(path)
    with h5py.File(path, "r") as h5:
        schema = h5.attrs.get("schema", "")
        if schema != "genejax.vlasov.device_restart.v1":
            raise ValueError(f"{path} is not a device restart file: schema={schema!r}")
        mesh = _load_mesh_restart(h5["mesh"])
        grids = h5["grids"]
        velocity_grid = VelocityGrid(
            vp=np.asarray(grids["vp"], dtype=np.float64),
            vp_weights=np.asarray(grids["vp_weights"], dtype=np.float64),
            mu=np.asarray(grids["mu"], dtype=np.float64),
            mu_weights=np.asarray(grids["mu_weights"], dtype=np.float64),
        )
        phi_grid = PhiGrid(
            phi=np.asarray(grids["phi"], dtype=np.float64),
            weights=np.asarray(grids["phi_weights"], dtype=np.float64),
        )
        state_group = h5["state"]
        state = DeviceStateVector(
            distribution=jnp.asarray(np.asarray(state_group["distribution"], dtype=np.float64)),
            density=jnp.asarray(np.asarray(state_group["density"], dtype=np.float64)),
            temperature=jnp.asarray(np.asarray(state_group["temperature"], dtype=np.float64)),
            electrostatic_potential=jnp.asarray(np.asarray(state_group["electrostatic_potential"], dtype=np.float64)),
            parallel_vector_potential=jnp.asarray(np.asarray(state_group["parallel_vector_potential"], dtype=np.float64)),
            parallel_magnetic_perturbation=(
                jnp.asarray(np.asarray(state_group["parallel_magnetic_perturbation"], dtype=np.float64))
                if "parallel_magnetic_perturbation" in state_group
                else jnp.zeros_like(jnp.asarray(np.asarray(state_group["electrostatic_potential"], dtype=np.float64)))
            ),
            parallel_electric_field=(
                jnp.asarray(np.asarray(state_group["parallel_electric_field"], dtype=np.float64))
                if "parallel_electric_field" in state_group
                else jnp.zeros_like(jnp.asarray(np.asarray(state_group["electrostatic_potential"], dtype=np.float64)))
            ),
        )
        mapping_bcoo = _read_bcoo_group(h5, "mapping_bcoo")
        mapping_positive1 = _read_bcoo_group(h5, "mapping_positive1")
        if mapping_positive1 is None:
            mapping_positive1 = mapping_bcoo
        mapping_positive2 = _read_bcoo_group(h5, "mapping_positive2")
        mapping_negative1 = _read_bcoo_group(h5, "mapping_negative1")
        mapping_negative2 = _read_bcoo_group(h5, "mapping_negative2")
        lengths = h5["fieldline_lengths"] if "fieldline_lengths" in h5 else None
        fieldline_length_positive1 = (
            jnp.asarray(np.asarray(lengths["positive1"], dtype=np.float64)) if lengths is not None and "positive1" in lengths else None
        )
        fieldline_length_positive2 = (
            jnp.asarray(np.asarray(lengths["positive2"], dtype=np.float64)) if lengths is not None and "positive2" in lengths else None
        )
        fieldline_length_negative1 = (
            jnp.asarray(np.asarray(lengths["negative1"], dtype=np.float64)) if lengths is not None and "negative1" in lengths else None
        )
        fieldline_length_negative2 = (
            jnp.asarray(np.asarray(lengths["negative2"], dtype=np.float64)) if lengths is not None and "negative2" in lengths else None
        )
        fieldline_mapping_metadata = _read_json_dataset(h5, "fieldline_mapping_metadata_json")

    profiles = tuple(build_profile(mesh, sp.profile) for sp in config.species)
    operators = build_operators(None, has_parallel_mapping=mapping_bcoo is not None)
    active_points = jnp.asarray(mesh.active_points, dtype=jnp.int32)
    boundary_points = jnp.asarray(mesh.boundary_points, dtype=jnp.int32)
    ghost_points = jnp.asarray(mesh.ghost_points, dtype=jnp.int32)
    inner_points = jnp.asarray(mesh.inner_points, dtype=jnp.int32)
    vp = jnp.asarray(velocity_grid.vp, dtype=jnp.float64)
    vp_weights = jnp.asarray(velocity_grid.vp_weights, dtype=jnp.float64)
    mu = jnp.asarray(velocity_grid.mu, dtype=jnp.float64)
    mu_weights = jnp.asarray(velocity_grid.mu_weights, dtype=jnp.float64)
    phi = jnp.asarray(phi_grid.phi, dtype=jnp.float64)
    jax.block_until_ready(
        (
            state.distribution,
            state.density,
            state.temperature,
            state.electrostatic_potential,
            state.parallel_vector_potential,
            state.parallel_magnetic_perturbation,
            state.parallel_electric_field,
            active_points,
            boundary_points,
            ghost_points,
            inner_points,
            vp,
            vp_weights,
            mu,
            mu_weights,
            phi,
        )
    )
    if mapping_bcoo is not None:
        mapping_bcoo.data.block_until_ready()
    for value in (
        mapping_positive1,
        mapping_positive2,
        mapping_negative1,
        mapping_negative2,
        fieldline_length_positive1,
        fieldline_length_positive2,
        fieldline_length_negative1,
        fieldline_length_negative2,
    ):
        if value is None:
            continue
        if hasattr(value, "data"):
            value.data.block_until_ready()
        else:
            value.block_until_ready()

    return DeviceVlasovInitialization(
        config=config,
        mesh=mesh,
        fieldline_mapping=None,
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
        mapping_positive1=mapping_positive1,
        mapping_positive2=mapping_positive2,
        mapping_negative1=mapping_negative1,
        mapping_negative2=mapping_negative2,
        fieldline_length_positive1=fieldline_length_positive1,
        fieldline_length_positive2=fieldline_length_positive2,
        fieldline_length_negative1=fieldline_length_negative1,
        fieldline_length_negative2=fieldline_length_negative2,
        timings={},
    )


def device_restart_summary(init: DeviceVlasovInitialization) -> dict[str, Any]:
    return {
        "equilibrium_domain": str(init.mesh.path),
        "initialization_backend": "jax-device-runtime",
        "jax_default_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "mapping_runtime": "jax-bcoo" if init.mapping_bcoo is not None else None,
        "mapping_shape": list(init.mapping_bcoo.shape) if init.mapping_bcoo is not None else None,
        "mapping_nse": int(init.mapping_bcoo.nse) if init.mapping_bcoo is not None else 0,
        "static_rhs_mappings": {
            name: int(getattr(init, name).nse) if getattr(init, name, None) is not None else 0
            for name in ("mapping_positive1", "mapping_positive2", "mapping_negative1", "mapping_negative2")
        },
        "n_points": init.mesh.n_points,
        "n_active": int(init.mesh.active_points.size),
        "n_inner": int(init.mesh.inner_points.size),
        "n_boundary": int(init.mesh.boundary_points.size),
        "n_ghost": int(init.mesh.ghost_points.size),
        "n_target": (
            int(np.count_nonzero(np.asarray(init.mesh.point_not_in_target) == 0))
            if init.mesh.point_not_in_target is not None
            else None
        ),
        "state_shape": list(init.state.distribution.shape),
        "has_parallel_magnetic_perturbation": True,
        "has_parallel_electric_field": True,
        "static_rhs": {
            "int_order": init.config.static_rhs.int_order,
            "advection_scheme": init.config.static_rhs.advection_scheme,
            "hyp_y": init.config.static_rhs.hyp_y,
            "hyp_xz": init.config.static_rhs.hyp_xz,
            "hyp_vp": init.config.static_rhs.hyp_vp,
            "buf_zone_size": init.config.static_rhs.buf_zone_size,
            "buf_zone_strength": init.config.static_rhs.buf_zone_strength,
            "buf_zone_size_axis": init.config.static_rhs.buf_zone_size_axis,
            "buf_zone_strength_axis": init.config.static_rhs.buf_zone_strength_axis,
            "with_rhs": init.config.static_rhs.with_rhs,
            "with_em_flutter": init.config.static_rhs.with_em_flutter,
            "with_nlin_polarization": init.config.static_rhs.with_nlin_polarization,
            "with_bpar": init.config.static_rhs.with_bpar,
            "flr_model": init.config.static_rhs.flr_model,
        },
        "timings": dict(init.timings),
    }


def summary(init: VlasovInitialization) -> dict[str, Any]:
    state = init.timestep.state
    return {
        "equilibrium_domain": str(init.mesh.path),
        "initialization_backend": "jax",
        "jax_default_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "timings": dict(init.timings),
        "fieldline_mapping": str(init.fieldline_mapping.path) if init.fieldline_mapping is not None else None,
        "n_points": init.mesh.n_points,
        "n_active": int(init.mesh.active_points.size),
        "n_inner": int(init.mesh.inner_points.size),
        "n_boundary": int(init.mesh.boundary_points.size),
        "n_ghost": int(init.mesh.ghost_points.size),
        "n_target": (
            int(np.count_nonzero(np.asarray(init.mesh.point_not_in_target) == 0))
            if init.mesh.point_not_in_target is not None
            else None
        ),
        "spacing_r": init.mesh.spacing_r,
        "spacing_z": init.mesh.spacing_z,
        "n_phi": int(init.phi_grid.phi.size),
        "n_vp": int(init.velocity_grid.vp.size),
        "n_mu": int(init.velocity_grid.mu.size),
        "vp_min": float(np.min(init.velocity_grid.vp)),
        "vp_max": float(np.max(init.velocity_grid.vp)),
        "vp_weight_sum": float(np.sum(init.velocity_grid.vp_weights)),
        "mu_min": float(np.min(init.velocity_grid.mu)),
        "mu_max": float(np.max(init.velocity_grid.mu)),
        "mu_weight_sum": float(np.sum(init.velocity_grid.mu_weights)),
        "n_species": len(init.config.species),
        "profile_rho_policy": (
            "genex-numerical: district SOL/PRIVFLUX/WALL/DOME/OUT evaluates profiles at rho=1"
        ),
        "distribution_initial": "genex-nonspectral maxw: dens*(pi*T)^(-3/2)*exp(-(mu*absB+vp^2)/T)",
        "quasineutrality_correction": "enabled: electron distribution rescaled from velocity-space charge moments",
        "quasineutrality_area": "GENEX non-spectral: vpw*muw*pi*(absB + prefac_bps(species)*vp*curl_normb_y)",
        "canonical_maxwellian": "enabled" if init.canonical_rho is not None else "disabled",
        "canonical_rho_shape": list(init.canonical_rho.shape) if init.canonical_rho is not None else None,
        "normalization": {
            "m_ref": init.config.normalization.m_ref,
            "T_ref": init.config.normalization.t_ref,
            "n_ref": init.config.normalization.n_ref,
            "L_ref": init.config.normalization.l_ref,
            "B_ref": init.config.normalization.b_ref,
            "rho_ref": init.config.normalization.rho_ref,
        },
        "static_rhs": {
            "int_order": init.config.static_rhs.int_order,
            "advection_scheme": init.config.static_rhs.advection_scheme,
            "hyp_y": init.config.static_rhs.hyp_y,
            "hyp_xz": init.config.static_rhs.hyp_xz,
            "hyp_vp": init.config.static_rhs.hyp_vp,
            "buf_zone_size": init.config.static_rhs.buf_zone_size,
            "buf_zone_strength": init.config.static_rhs.buf_zone_strength,
            "buf_zone_size_axis": init.config.static_rhs.buf_zone_size_axis,
            "buf_zone_strength_axis": init.config.static_rhs.buf_zone_strength_axis,
            "with_rhs": init.config.static_rhs.with_rhs,
            "with_em_flutter": init.config.static_rhs.with_em_flutter,
            "with_nlin_polarization": init.config.static_rhs.with_nlin_polarization,
            "with_bpar": init.config.static_rhs.with_bpar,
            "flr_model": init.config.static_rhs.flr_model,
        },
        "initial_condition": {
            "initial_perturbation": init.config.initial_condition.initial_perturbation,
            "noise_level": init.config.initial_condition.noise_level,
            "noise_seed": init.config.initial_condition.noise_seed,
            "use_canonical_maxw": init.config.initial_condition.use_canonical_maxw,
        },
        "state_shape": list(state.distribution.shape),
        "distribution_min": float(np.min(state.distribution)),
        "distribution_max": float(np.max(state.distribution)),
        "density_min": float(np.min(state.density)),
        "density_max": float(np.max(state.density)),
        "temperature_min": float(np.min(state.temperature)),
        "temperature_max": float(np.max(state.temperature)),
        "fieldline_mapping_shape": (
            list(init.fieldline_mapping.matrix.shape) if init.fieldline_mapping is not None else None
        ),
        "fieldline_mapping_nnz": (
            int(init.fieldline_mapping.matrix.nnz) if init.fieldline_mapping is not None else 0
        ),
        "operators": init.operators.__dict__,
        "timestep": {
            "scheme": "rk4",
            "dt": init.timestep.dt,
            "nodes": init.timestep.nodes.tolist(),
            "weights": init.timestep.weights.tolist(),
        },
    }
