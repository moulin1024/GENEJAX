"""Static-model assembly for run workflows."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
from netCDF4 import Dataset

from genejax.field_solver.equations import build_field_equation_caches
from genejax.field_solver.hierarchy import (
    jaxify_hierarchy,
    make_host_level,
    make_static_from_levels,
)
from genejax.io.state import RunConfig, VelocityGrid
from genejax.kinetic.collision_operator import collision_cache
from genejax.kinetic.static_operator import static_operator_cache
from genejax.kinetic.terms.collision import CollisionPlan
from genejax.kinetic.terms.induction import InductionPlan
from genejax.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax.model import ExecutionPolicies, StaticModel, resolve_execution_policies
from genejax.numerics.velocity_grid import build_velocity_grid
from genejax.workflows.request import RunRequest, field_policy_for_request


def build_static_model_from_request(request: RunRequest) -> StaticModel:
    """Build the first production-alignment static model from run files."""

    from genejax.backend.jax_process import initialize_jax_for_request
    initialize_jax_for_request(request)

    mesh = _read_mesh_summary(request.paths.mesh)
    velocity = build_velocity_grid(request.run.mesh)
    solver_static = _field_solver_static_from_mesh(mesh, request.run)
    field_arrays = _field_arrays(request.run, mesh, velocity)
    field_caches = build_field_equation_caches(
        field_arrays["jacobian"],
        field_arrays["not_in_target"],
        solver_static,
        rho_over_l=float(request.run.normalization.rho_ref / request.run.normalization.l_ref),
    )
    exec_policies = resolve_execution_policies(request.policies)
    kinetic_arrays = _kinetic_static_arrays(
        request.run,
        mesh,
        velocity,
        execution_policies=exec_policies,
    )
    collision_has_production_kernel = bool(
        kinetic_arrays.get("collision", {}).get("production_collision_rhs")
    )
    ohm_arrays = _ohm_arrays(request.run, mesh, velocity)
    field_policy = field_policy_for_request(
        request,
        smoother_unroll=exec_policies.kernel.gmg_smoother_unroll,
    )
    model_policies: dict[str, Any] = {
        "field": field_policy,
        "execution": exec_policies,
    }
    if request.policies is not None:
        model_policies["execution_explicit"] = request.policies
    return StaticModel(
        case=request,
        mesh=mesh,
        velocity_grid=velocity,
        species=request.run.species,
        kinetic_static_arrays=kinetic_arrays,
        ohm_arrays=ohm_arrays,
        field_inputs_static=field_arrays,
        field_static=solver_static,
        field_caches=field_caches,
        plans={
            "static_vlasov": StaticVlasovPlan(include_vp_advection=True),
            "collision": CollisionPlan(include_relaxation=not collision_has_production_kernel),
            "induction": InductionPlan(include_epar=True),
        },
        policies=model_policies,
        metadata=(
            ("schema", "genejax.static_model.run.v1"),
            ("params", str(request.paths.params)),
            ("mesh", str(request.paths.mesh)),
            ("parallel_stencil", exec_policies.physics.parallel_stencil),
        ),
    )


def _read_mesh_summary(path: Path) -> dict[str, Any]:
    with Dataset(path) as ds:
        n_phi = len(ds.dimensions["dim_phi"])
        n_mesh = len(ds.dimensions["dim_RZ"])
        rz = ds.groups["RZ_grid"]
        magnetic = ds.groups.get("magnetic_field")
        parcon = ds.groups.get("parcon")
        field_hierarchy = _read_field_hierarchy(ds)
        field_level = field_hierarchy[0]
        rho = np.asarray(magnetic.variables["rho"][:]) if magnetic is not None else np.zeros((n_phi, n_mesh))
        not_ghost = np.asarray(rz.variables["not_ghost"][:])
        not_filler = (
            np.asarray(rz.variables["not_filler"][:])
            if "not_filler" in rz.variables
            else np.ones_like(not_ghost, dtype=np.float64)
        )
        not_in_target = (
            np.asarray(parcon.variables["not_in_target"][:])
            if parcon is not None and "not_in_target" in parcon.variables
            else np.ones_like(not_ghost, dtype=np.float64)
        )
        district = np.asarray(field_level.get("district", np.zeros(n_mesh, dtype=np.int32)), dtype=np.int64)
        outside_closed = np.isin(district, [815, 816, 817, 818, 819])
        is_core = np.where((not_filler[0] == 1.0) & ~outside_closed, 1.0, 0.0)
        jacobian = np.asarray(rz.variables["jacobian"][:])
        r_coord = (
            np.asarray(rz.variables["R"][:], dtype=np.float64)
            if "R" in rz.variables
            else np.asarray(jacobian, dtype=np.float64)
        )
        abs_b = np.asarray(ds.groups["magnetic_field"].variables["absB"][:])
        psi = (
            np.asarray(magnetic.variables["psi"][:], dtype=np.float64)
            if magnetic is not None and "psi" in magnetic.variables
            else None
        )
        magnetic_attrs = set(magnetic.ncattrs()) if magnetic is not None else set()
        if "absB_max" in magnetic_attrs:
            abs_b_max = float(magnetic.getncattr("absB_max"))
        else:
            valid_abs_b = abs_b[not_filler == 1.0]
            abs_b_max = float(np.max(valid_abs_b)) if valid_abs_b.size > 0 else 0.0
        return {
            "schema": "genejax.mesh.runtime_summary.v1",
            "path": str(path),
            "n_phi": int(n_phi),
            "n_mesh": int(n_mesh),
            "R": r_coord,
            "rho": rho,
            "psi": psi,
            "psi_norm_fac": float(magnetic.getncattr("psi_norm_fac")) if "psi_norm_fac" in magnetic_attrs else None,
            "psi_lo": float(magnetic.getncattr("psi_lo")) if "psi_lo" in magnetic_attrs else None,
            "psi_up": float(magnetic.getncattr("psi_up")) if "psi_up" in magnetic_attrs else None,
            "abs_b_max": abs_b_max,
            "jacobian": jacobian,
            "not_ghost": not_ghost,
            "not_filler": not_filler,
            "abs_b": abs_b,
            "curl_normb_y": np.asarray(ds.groups["magnetic_field"].variables["curl_normb_y"][:]),
            "normb_R": _read_group_variable(ds, "magnetic_field", "normb_R", (n_phi, n_mesh)),
            "normb_Z": _read_group_variable(ds, "magnetic_field", "normb_Z", (n_phi, n_mesh)),
            "normb_tor": _read_group_variable(ds, "magnetic_field", "normb_tor", (n_phi, n_mesh)),
            "inv_g": _read_group_variable(ds, "magnetic_field", "inv_g", (n_phi, n_mesh)),
            "dabsBdx": _read_group_variable(ds, "magnetic_field", "dabsBdx", (n_phi, n_mesh)),
            "dabsBdy": _read_group_variable(ds, "magnetic_field", "dabsBdy", (n_phi, n_mesh)),
            "dabsBdz": _read_group_variable(ds, "magnetic_field", "dabsBdz", (n_phi, n_mesh)),
            "dgyxdy_over_g": _read_group_variable(ds, "magnetic_field", "dgyxdy_over_g", (n_phi, n_mesh)),
            "dgyzdy_over_g": _read_group_variable(ds, "magnetic_field", "dgyzdy_over_g", (n_phi, n_mesh)),
            "dgyxdz_over_g": _read_group_variable(ds, "magnetic_field", "dgyxdz_over_g", (n_phi, n_mesh)),
            "dgyzdx_over_g": _read_group_variable(ds, "magnetic_field", "dgyzdx_over_g", (n_phi, n_mesh)),
            "not_in_target": not_in_target,
            "buf_zone": np.asarray(rz.variables["buf_zone"][:]) if "buf_zone" in rz.variables else np.zeros_like(not_ghost, dtype=np.int32),
            "is_core": is_core,
            "fieldline_lengths": _read_fieldline_lengths(ds, n_phi, n_mesh),
            "map_matrices": _read_map_matrices(ds),
            "field_level": field_level,
            "field_hierarchy": field_hierarchy,
            "variables": tuple(sorted(rz.variables)),
        }


def _read_group_variable(ds, group_name: str, variable_name: str, shape: tuple[int, int]) -> np.ndarray:
    group = ds.groups.get(group_name)
    if group is None or variable_name not in group.variables:
        return np.zeros(shape, dtype=np.float64)
    return np.asarray(group.variables[variable_name][:], dtype=np.float64)


def _read_fieldline_lengths(ds, n_phi: int, n_mesh: int) -> dict[str, np.ndarray]:
    parcon = ds.groups.get("parcon")
    result = {}
    for name in ("fll_negative2", "fll_negative1", "fll_positive1", "fll_positive2"):
        if parcon is not None and name in parcon.variables:
            result[name] = np.asarray(parcon.variables[name][0], dtype=np.float64)
        else:
            result[name] = np.zeros(n_mesh, dtype=np.float64)
    return result


def _read_map_matrices(ds) -> dict[str, dict[str, np.ndarray]]:
    group = ds.groups.get("map_matrices")
    if group is None:
        return {}
    result = {}
    for name in (
        "map_negative2_plane001",
        "map_negative1_plane001",
        "map_positive1_plane001",
        "map_positive2_plane001",
    ):
        if name not in group.groups:
            continue
        item = group.groups[name]
        result[name] = {
            "i": np.asarray(item.variables["i"][:], dtype=np.int32),
            "j": np.asarray(item.variables["j"][:], dtype=np.int32),
            "val": np.asarray(item.variables["val"][:], dtype=np.float64),
        }
    return result


def _read_field_hierarchy(ds) -> tuple[dict[str, Any], ...]:
    plane = ds.groups["multigrid"].groups["multigrid_plane001"]
    level_names = sorted(name for name in plane.groups if name.startswith("mesh_lvl_"))
    levels = tuple(_read_field_level(plane.groups[name]) for name in level_names)
    mutable_levels = [dict(level) for level in levels]
    for fine_index in range(len(mutable_levels) - 1):
        fine_level = fine_index + 1
        coarse_level = fine_level + 1
        transfer_names = {
            "restriction": f"restriction_lvl_{fine_level:03d}_to_{coarse_level:03d}",
            "restriction_inner": f"restriction_inner_lvl_{fine_level:03d}_to_{coarse_level:03d}",
            "prolongation": f"prolongation_lvl_{coarse_level:03d}_to_{fine_level:03d}",
        }
        for key, group_name in transfer_names.items():
            if group_name in plane.groups:
                mutable_levels[fine_index][key] = _read_csr_transfer(plane.groups[group_name])
    return tuple(mutable_levels)


def _read_field_level(level) -> dict[str, np.ndarray | float]:
    item: dict[str, Any] = {
        "cart_i": np.asarray(level.variables["cart_i"][:], dtype=np.int32),
        "cart_j": np.asarray(level.variables["cart_j"][:], dtype=np.int32),
        "pinfo": np.asarray(level.variables["pinfo"][:], dtype=np.int32),
    }
    if "spacing" in level.variables:
        item["spacing"] = float(level.variables["spacing"][:])
    elif "spacing_f" in level.ncattrs():
        item["spacing"] = float(level.getncattr("spacing_f"))
    for name in ("inner_indices", "boundary_indices", "ghost_indices", "index_neighbor", "district"):
        if name in level.variables:
            item[name] = np.asarray(level.variables[name][:], dtype=np.int32)
    return item


def _read_csr_transfer(group) -> dict[str, np.ndarray | int]:
    indptr = np.asarray(group.variables["i"][:], dtype=np.int32) - 1
    indices = np.asarray(group.variables["j"][:], dtype=np.int32) - 1
    values = np.asarray(group.variables["val"][:], dtype=np.float64)
    if indptr.ndim != 1 or indices.ndim != 1 or values.ndim != 1:
        raise ValueError(f"CSR transfer {group.path} must be one-dimensional")
    if int(indptr[0]) != 0 or int(indptr[-1]) != int(indices.size) or indices.size != values.size:
        raise ValueError(f"invalid CSR transfer pointers in {group.path}")
    return {
        "indptr": indptr,
        "indices": indices,
        "values": values,
        "row_ids": np.repeat(np.arange(indptr.size - 1, dtype=np.int32), np.diff(indptr)),
        "n_rows": int(indptr.size - 1),
    }


def _field_solver_static_from_mesh(mesh: dict[str, Any], run: RunConfig):
    hosts = []
    base_spacing = float(run.mesh.spacing_rz)
    for level_index, level in enumerate(mesh["field_hierarchy"]):
        is_parallax_level = "index_neighbor" in level
        host = make_host_level(
            level["cart_i"],
            level["cart_j"],
            level["pinfo"],
            spacing=float(level["spacing"]) if "spacing" in level else base_spacing * float(2**level_index),
            level_index=level_index,
            index_neighbor=level.get("index_neighbor"),
            inner_indices=level.get("inner_indices"),
            boundary_indices=level.get("boundary_indices"),
            ghost_indices=level.get("ghost_indices"),
        )
        if is_parallax_level:
            boundary_types = _field_level_boundary_types(level, level_index=level_index, finest_boundary_types=None)
            _attach_field_level_boundary_projection(host, boundary_types=boundary_types)
        for transfer_name in ("restriction", "restriction_inner", "prolongation"):
            if transfer_name in level:
                host[transfer_name] = level[transfer_name]
        hosts.append(host)
    levels = jaxify_hierarchy(tuple(hosts), jnp)
    return make_static_from_levels(levels, jnp)


def _field_level_boundary_types(
    level: dict[str, Any],
    *,
    level_index: int,
    finest_boundary_types: np.ndarray | None,
) -> np.ndarray:
    boundary_indices = np.asarray(level.get("boundary_indices", ()), dtype=np.int32)
    pinfo = np.asarray(level["pinfo"], dtype=np.int32)
    boundary0 = boundary_indices - 1 if boundary_indices.size and int(boundary_indices.min()) >= 1 else boundary_indices
    if boundary0.size == 0:
        boundary0 = np.flatnonzero(pinfo == 2).astype(np.int32)
    if level_index == 0 and finest_boundary_types is not None:
        return np.asarray(finest_boundary_types, dtype=np.int32)
    return np.ones((boundary0.size,), dtype=np.int32)


def _attach_field_level_boundary_projection(host: dict[str, Any], *, boundary_types: np.ndarray) -> None:
    projection = _boundary_projection_data(
        np.asarray(host["cart_i"], dtype=np.int32),
        np.asarray(host["cart_j"], dtype=np.int32),
        np.asarray(host["pinfo"], dtype=np.int32),
        np.asarray(host["boundary0"], dtype=np.int32),
        np.asarray(boundary_types, dtype=np.int32),
    )
    host["boundary_types"] = projection["boundary_types"]
    host["boundary_upstream0"] = projection["upstream0"]
    host["boundary_upstream1"] = projection["upstream1"]
    host["boundary_has_upstream1"] = projection["has_upstream1"]


def _boundary_projection_data(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    pinfo: np.ndarray,
    boundary0: np.ndarray,
    boundary_types: np.ndarray,
) -> dict[str, np.ndarray]:
    upstream0 = np.zeros((boundary0.size,), dtype=np.int32)
    upstream1 = np.zeros((boundary0.size,), dtype=np.int32)
    has_upstream1 = np.zeros((boundary0.size,), dtype=bool)
    index_by_cell = {
        (int(i), int(j)): index + 1
        for index, (i, j) in enumerate(zip(cart_i, cart_j, strict=True))
    }

    def neighbor(point_1b: int, ishift: int, jshift: int) -> int:
        idx = point_1b - 1
        return index_by_cell.get(
            (int(cart_i[idx]) + int(ishift), int(cart_j[idx]) + int(jshift)),
            0,
        )

    def disc_value(point_1b: int) -> int:
        if point_1b == 0:
            return 0
        point_type = int(pinfo[point_1b - 1])
        if point_type == 1:
            return 2
        if point_type == 2:
            return 1
        return 0

    for kb, point0 in enumerate(boundary0):
        point_1b = int(point0) + 1
        nbx = disc_value(neighbor(point_1b, 1, 0)) - disc_value(neighbor(point_1b, -1, 0))
        nby = disc_value(neighbor(point_1b, 0, 1)) - disc_value(neighbor(point_1b, 0, -1))
        b1, b2 = _upstream_boundary_points(neighbor, point_1b, nbx, nby)
        upstream0[kb] = max(b1 - 1, 0)
        upstream1[kb] = max(b2 - 1, 0)
        has_upstream1[kb] = b2 != 0
    return {
        "boundary_types": boundary_types,
        "upstream0": upstream0,
        "upstream1": upstream1,
        "has_upstream1": has_upstream1,
    }


def _upstream_boundary_points(neighbor, point_1b: int, nbx: int, nby: int) -> tuple[int, int]:
    abs_nbx, abs_nby = abs(int(nbx)), abs(int(nby))
    if abs_nbx == 0 and abs_nby == 2:
        return neighbor(point_1b, 0, nby // 2), 0
    if abs_nbx == 1 and abs_nby == 1:
        return neighbor(point_1b, nbx, nby), 0
    if abs_nbx == 1 and abs_nby == 2:
        return neighbor(point_1b, 0, nby // 2), neighbor(point_1b, nbx, nby // 2)
    if abs_nbx == 2 and abs_nby == 0:
        return neighbor(point_1b, nbx // 2, 0), 0
    if abs_nbx == 2 and abs_nby == 1:
        return neighbor(point_1b, nbx // 2, 0), neighbor(point_1b, nbx // 2, nby)
    if abs_nbx == 2 and abs_nby == 2:
        return neighbor(point_1b, nbx // 2, nby // 2), 0
    return 0, 0


def _field_arrays(run: RunConfig, mesh: dict[str, Any], velocity: VelocityGrid) -> dict[str, Any]:
    psolvers = _species_psolvers(run)
    return {
        "jacobian": np.asarray(mesh["jacobian"][0], dtype=np.float64),
        "abs_b": np.asarray(mesh["abs_b"][0], dtype=np.float64),
        "curl_normb_y": np.asarray(mesh["curl_normb_y"][0], dtype=np.float64),
        "not_in_target": np.asarray(mesh["not_in_target"][0], dtype=np.float64),
        "is_compute": np.asarray(
            mesh["not_ghost"][0] * mesh["not_filler"][0] * mesh["not_in_target"][0],
            dtype=np.float64,
        ),
        "charge": psolvers["charge"],
        "prefac_co_qn": psolvers["prefac_co_qn"],
        "prefac_b_amp": psolvers["prefac_b_amp"],
        "prefac_b_bpar": psolvers["prefac_b_bpar"],
        "prefac_bps": psolvers["prefac_bps"],
        "vp": velocity.vp,
        "mu": velocity.mu,
        "vp_weights": velocity.vp_weights,
        "mu_weights": velocity.mu_weights,
    }


def _species_psolvers(run: RunConfig) -> dict[str, np.ndarray]:
    rho_over_l = float(run.normalization.rho_ref / run.normalization.l_ref)
    beta_ref = float(run.normalization.beta_ref)
    values = {"charge": [], "prefac_co_qn": [], "prefac_b_amp": [], "prefac_b_bpar": [], "prefac_bps": []}
    for species in run.species:
        charge = float(species.charge)
        mass = float(species.mass)
        temp = float(species.temp_scaling)
        values["charge"].append(charge)
        values["prefac_co_qn"].append(rho_over_l * rho_over_l * mass)
        values["prefac_b_amp"].append(beta_ref * charge * np.sqrt(temp / (2.0 * mass)))
        values["prefac_b_bpar"].append(-0.5 * beta_ref * temp)
        values["prefac_bps"].append(np.sqrt(2.0 * mass * temp) * rho_over_l / charge)
    return {name: np.asarray(items, dtype=np.float64) for name, items in values.items()}


def _kinetic_static_arrays(
    run: RunConfig,
    mesh: dict[str, Any],
    velocity: VelocityGrid,
    *,
    execution_policies: ExecutionPolicies | None = None,
) -> dict[str, Any]:
    resolved = resolve_execution_policies(execution_policies)
    fallback = {
        "static": {
            "vp": velocity.vp,
            "vp_advection": np.zeros((mesh["n_phi"], 1, mesh["n_mesh"], 1, 1), dtype=np.float64),
        },
        "collision": {
            "collision_target": 0.0,
            "collision_frequency": 0.0,
        },
        "induction": {
            "epar_coefficient": 0.0,
            "production_dynamic_rhs": True,
            "dynamic_arrays": _dynamic_arrays(run, mesh, velocity),
        },
    }
    if not mesh.get("map_matrices"):
        return fallback

    context = _static_operator_context(run, mesh, velocity)
    static_cache = static_operator_cache(
        context,
        int(mesh["n_mesh"]),
        jnp,
        None,
        physics_policy=resolved.physics,
        kernel_policy=resolved.kernel,
    )
    bgk_cache = collision_cache(context, jnp) if run.collisions.coll_type == "bgk" else None
    static_arrays = dict(fallback["static"])
    static_arrays.update(
        {
            "production_static_rhs": True,
            "static_toroidal_kernel": static_cache["toroidal_kernel"],
            "static_toroidal_center_kernel": static_cache["toroidal_center_kernel"],
            "static_arrays": static_cache["arrays"],
            "static_psolvers": static_cache["psolvers"],
            "static_species_params": jnp.stack(
                [static_cache["species_params_by_name"][item.name] for item in run.species],
                axis=0,
            ),
            "with_bpar": bool(run.gyrokinetic_system.with_bpar),
            "with_em_flutter": bool(run.gyrokinetic_system.with_em_flutter),
            "with_nlin_polarization": bool(run.gyrokinetic_system.with_nlin_polarization),
            "with_hyp_y": float(run.numerical_scheme.hyp_y) != 0.0,
            "with_hyp_xz": float(run.numerical_scheme.hyp_xz) != 0.0,
            "with_hyp_vp": float(run.numerical_scheme.hyp_vp) != 0.0,
            "with_buffer_diffusion": bool(np.any(np.asarray(static_cache["arrays"]["prefac_buffer"]) != 0.0)),
        }
    )
    collision_arrays = dict(fallback["collision"])
    if bgk_cache is not None:
        collision_arrays.update(
            {
                "production_collision_rhs": True,
                "collision_kernel": bgk_cache["kernel"],
                "collision_arrays": bgk_cache["arrays"],
                "collision_params": bgk_cache["params"],
                "collision_collog": None,
            }
        )
    return {
        "static": static_arrays,
        "collision": collision_arrays,
        "induction": fallback["induction"],
    }


def _ohm_arrays(run: RunConfig, mesh: dict[str, Any], velocity: VelocityGrid) -> dict[str, Any]:
    beta_ref = float(run.normalization.beta_ref)
    lambda_psolvers = []
    b_psolvers = []
    prefac_bps = []
    for item in run.species:
        charge = float(item.charge)
        mass = float(item.mass)
        temp = float(item.temp_scaling)
        lambda_psolvers.append(-(beta_ref / 2.0) * charge * charge / mass)
        b_psolvers.append((beta_ref / 2.0) * charge * np.sqrt(2.0 * temp / mass))
        prefac_bps.append(
            np.sqrt(2.0 * mass * temp)
            * float(run.normalization.rho_ref / run.normalization.l_ref)
            / charge
        )
    return {
        "lambda_psolvers": jnp.asarray(lambda_psolvers, dtype=jnp.float64),
        "b_psolvers": jnp.asarray(b_psolvers, dtype=jnp.float64),
        "prefac_bps": jnp.asarray(prefac_bps, dtype=jnp.float64),
        "abs_b": jnp.asarray(mesh["abs_b"][0], dtype=jnp.float64),
        "curl_normb_y": jnp.asarray(mesh["curl_normb_y"][0], dtype=jnp.float64),
        "is_compute": jnp.asarray(
            mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0],
            dtype=jnp.float64,
        ),
        "not_in_target": jnp.asarray(mesh["not_in_target"][0], dtype=jnp.float64),
        "vp": jnp.asarray(velocity.vp, dtype=jnp.float64),
        "vp_weights": jnp.asarray(velocity.vp_weights, dtype=jnp.float64),
        "mu_weights": jnp.asarray(velocity.mu_weights, dtype=jnp.float64),
    }


def _dynamic_arrays(run: RunConfig, mesh: dict[str, Any], velocity: VelocityGrid) -> dict[str, Any]:
    mass = []
    charge = []
    temp_scaling = []
    for item in run.species:
        mass.append(float(item.mass))
        charge.append(float(item.charge))
        temp_scaling.append(float(item.temp_scaling))
    return {
        "charge": jnp.asarray(charge, dtype=jnp.float64),
        "mass": jnp.asarray(mass, dtype=jnp.float64),
        "temp_scaling": jnp.asarray(temp_scaling, dtype=jnp.float64),
        "is_compute": jnp.asarray(
            mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0],
            dtype=jnp.float64,
        ),
        "vp": jnp.asarray(velocity.vp, dtype=jnp.float64),
    }


def _static_operator_context(run: RunConfig, mesh: dict[str, Any], velocity: VelocityGrid) -> SimpleNamespace:
    fields = {
        "absB": np.asarray(mesh["abs_b"][0], dtype=np.float64),
        "jacobian": np.asarray(mesh["jacobian"][0], dtype=np.float64),
        "normb_R": np.asarray(mesh["normb_R"][0], dtype=np.float64),
        "normb_Z": np.asarray(mesh["normb_Z"][0], dtype=np.float64),
    }
    derived_geometry = {
        "curl_normb_y": np.asarray(mesh["curl_normb_y"][0], dtype=np.float64),
        "inv_g": np.asarray(mesh["inv_g"][0], dtype=np.float64),
        "dabsBdx": np.asarray(mesh["dabsBdx"][0], dtype=np.float64),
        "dabsBdy": np.asarray(mesh["dabsBdy"][0], dtype=np.float64),
        "dabsBdz": np.asarray(mesh["dabsBdz"][0], dtype=np.float64),
        "dgyxdy_over_g": np.asarray(mesh["dgyxdy_over_g"][0], dtype=np.float64),
        "dgyzdy_over_g": np.asarray(mesh["dgyzdy_over_g"][0], dtype=np.float64),
        "dgyxdz_over_g": np.asarray(mesh["dgyxdz_over_g"][0], dtype=np.float64),
        "dgyzdx_over_g": np.asarray(mesh["dgyzdx_over_g"][0], dtype=np.float64),
    }
    masks = {
        "is_compute": np.asarray(mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0], dtype=np.float64),
        "buf_zone": np.asarray(mesh["buf_zone"][0], dtype=np.int32),
    }
    metadata = {
        "mesh_masks": masks,
        "field_mesh": {
            "index_neighbor": np.asarray(mesh["field_level"]["index_neighbor"], dtype=np.int32),
        },
    }
    return SimpleNamespace(
        run=run,
        velocity=velocity,
        metadata=metadata,
        equilibrium=SimpleNamespace(
            mesh_plane=SimpleNamespace(r=np.arange(int(mesh["n_mesh"]), dtype=np.float64)),
            fields=fields,
            derived_geometry=derived_geometry,
            fieldline_lengths=mesh["fieldline_lengths"],
            map_matrices=mesh["map_matrices"],
        ),
    )
