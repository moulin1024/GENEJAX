"""Field-solver and GMG cache construction for the JAX runtime adapter."""

from __future__ import annotations

import numpy as np
from netCDF4 import Dataset

from genejax.numerics.field_linear_solves.csr_assembly import BND_TYPE_DIRICHLET_ZERO, BND_TYPE_NEUMANN
from genejax.numerics.field_linear_solves.template import assembly_template
from genejax.io.state import StaticContext


def build_host_static_gmg_caches(
    host_context: StaticContext,
    field_solver_arrays: dict[str, object],
    jnp,
) -> dict[str, object]:
    levels = field_solver_arrays.pop("_gmg_hierarchy_host")
    jacobian = np.asarray(host_context.equilibrium.fields["jacobian"], dtype=np.float64)
    masks = host_context.metadata.get("mesh_masks", {})
    not_in_target = np.asarray(masks.get("not_in_target", np.ones(jacobian.shape)), dtype=np.float64)
    rho_over_l = float(host_context.run.normalization.rho_ref) / float(host_context.run.normalization.l_ref)

    qn_xi, qn_lambda = _field_xi_lambda_host(
        jacobian,
        not_in_target,
        levels,
        equation="quasineutrality",
        rho_over_l=rho_over_l,
    )
    amp_xi, amp_lambda = _field_xi_lambda_host(
        jacobian,
        not_in_target,
        levels,
        equation="ampere",
        rho_over_l=rho_over_l,
    )
    ohm_xi = _ohms_xi_host(jacobian, not_in_target, levels, rho_over_l=rho_over_l)

    amp_co_levels = _restrict_field_co_hierarchy_host(jacobian, levels)
    amp_xi_levels = _restrict_field_inner_hierarchy_host(amp_xi, levels)
    amp_lambda_levels = _restrict_field_inner_hierarchy_host(amp_lambda, levels)
    amp_levels = _build_operator_hierarchy_host(amp_co_levels, amp_xi_levels, amp_lambda_levels, levels)
    amp_coeffs = amp_levels[0]["coeffs"]
    amp_diag = amp_levels[0]["diag"]

    return {
        "quasineutrality_static_hierarchy": {
            "xi_levels": _jaxify_array_tuple(_restrict_field_inner_hierarchy_host(qn_xi, levels), jnp),
            "lambda_levels": _jaxify_array_tuple(_restrict_field_inner_hierarchy_host(qn_lambda, levels), jnp),
        },
        "ohm_static_hierarchy": {
            "co_levels": _jaxify_array_tuple(_restrict_field_co_hierarchy_host(jacobian, levels), jnp),
            "xi_levels": _jaxify_array_tuple(_restrict_field_inner_hierarchy_host(ohm_xi, levels), jnp),
        },
        "ampere_operator_hierarchy": {
            "coeffs": jnp.asarray(amp_coeffs, dtype=jnp.float64),
            "diag": jnp.asarray(amp_diag, dtype=jnp.float64),
            "levels": _jaxify_operator_hierarchy(amp_levels, jnp),
        },
    }


def _field_xi_lambda_host(
    jacobian: np.ndarray,
    not_in_target: np.ndarray,
    levels: tuple[dict[str, object], ...],
    *,
    equation: str,
    rho_over_l: float,
) -> tuple[np.ndarray, np.ndarray]:
    inner0 = np.asarray(levels[0]["inner0"], dtype=np.int32)
    jacobian_inner = jacobian[inner0]
    target = not_in_target[inner0] != 1.0
    if equation == "quasineutrality":
        xi_non_target = 1.0 / jacobian_inner
    elif equation == "ampere":
        xi_non_target = float(rho_over_l) ** 2 / jacobian_inner
    else:
        raise ValueError(f"unknown field equation: {equation!r}")
    return np.where(target, 0.0, xi_non_target), np.where(target, 1.0, 0.0)


def _ohms_xi_host(
    jacobian: np.ndarray,
    not_in_target: np.ndarray,
    levels: tuple[dict[str, object], ...],
    *,
    rho_over_l: float,
) -> np.ndarray:
    inner0 = np.asarray(levels[0]["inner0"], dtype=np.int32)
    target = not_in_target[inner0] != 1.0
    return np.where(target, 0.0, float(rho_over_l) ** 2 / jacobian[inner0])


def _restrict_field_co_hierarchy_host(
    values: np.ndarray,
    levels: tuple[dict[str, object], ...],
) -> tuple[np.ndarray, ...]:
    level_values = np.asarray(values, dtype=np.float64)
    out = []
    for level_index, level in enumerate(levels):
        out.append(level_values)
        if level_index == len(levels) - 1:
            break
        next_level = levels[level_index + 1]
        level_values = _restrict_to_coarse_host(level_values, level)
        level_values = _project_boundary_correction_host(
            level_values,
            next_level,
            boundary_types=np.full_like(np.asarray(next_level["boundary_types"]), BND_TYPE_NEUMANN),
        )
    return tuple(out)


def _restrict_field_inner_hierarchy_host(
    values: np.ndarray,
    levels: tuple[dict[str, object], ...],
) -> tuple[np.ndarray, ...]:
    level_values = np.asarray(values, dtype=np.float64)
    out = []
    for level_index, level in enumerate(levels):
        out.append(level_values)
        if level_index == len(levels) - 1:
            break
        next_level = levels[level_index + 1]
        if "restriction_inner" in level:
            level_values = _csr_matvec_host(level["restriction_inner"], level_values)
            continue
        coarse = np.zeros((int(np.asarray(next_level["inner0"]).shape[0]),), dtype=np.float64)
        fine0 = np.asarray(level["inner_restriction_fine0"], dtype=np.int32)
        coarse0 = np.asarray(level["inner_restriction_coarse0"], dtype=np.int32)
        weights = np.asarray(level["inner_restriction_weights"], dtype=np.float64)
        np.add.at(coarse, coarse0, level_values[fine0] * weights)
        level_values = coarse
    return tuple(out)


def _restrict_to_coarse_host(values: np.ndarray, level: dict[str, object]) -> np.ndarray:
    if "restriction" in level:
        return _csr_matvec_host(level["restriction"], values)
    coarse = np.zeros((int(level["coarse_n_points"]),), dtype=np.float64)
    fine_to_coarse = np.asarray(level["fine_to_coarse"], dtype=np.int32)
    weights = np.asarray(level["restriction_weights"], dtype=np.float64)
    np.add.at(coarse, fine_to_coarse, np.asarray(values, dtype=np.float64) * weights)
    return coarse


def _csr_matvec_host(csr: dict[str, object], values: np.ndarray) -> np.ndarray:
    out = np.zeros((int(csr["n_rows"]),), dtype=np.float64)
    indices = np.asarray(csr["indices"], dtype=np.int32)
    weights = np.asarray(csr["values"], dtype=np.float64)
    rows = np.asarray(csr["row_ids"], dtype=np.int32)
    np.add.at(out, rows, weights * np.asarray(values, dtype=np.float64)[indices])
    return out


def _project_boundary_correction_host(
    values: np.ndarray,
    level: dict[str, object],
    *,
    boundary_types: np.ndarray | None = None,
) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    if int(level.get("n_boundary", 0)) == 0:
        return out
    boundary0 = np.asarray(level["boundary0"], dtype=np.int32)
    if boundary_types is None:
        boundary_types = np.asarray(level["boundary_types"], dtype=np.int32)
    upstream0 = np.asarray(level["boundary_upstream0"], dtype=np.int32)
    upstream1 = np.asarray(level["boundary_upstream1"], dtype=np.int32)
    has_upstream1 = np.asarray(level["boundary_has_upstream1"], dtype=bool)
    upstream = np.where(has_upstream1, 0.5 * (out[upstream0] + out[upstream1]), out[upstream0])
    out[boundary0] = np.where(np.asarray(boundary_types, dtype=np.int32) == BND_TYPE_NEUMANN, upstream, 0.0)
    return out


def _build_operator_hierarchy_host(
    co_levels: tuple[np.ndarray, ...],
    xi_levels: tuple[np.ndarray, ...],
    lambda_levels: tuple[np.ndarray, ...],
    levels: tuple[dict[str, object], ...],
) -> tuple[dict[str, np.ndarray], ...]:
    return tuple(
        _assemble_level_operator_coeffs_host(co, xi, lambda_, level)
        for co, xi, lambda_, level in zip(co_levels, xi_levels, lambda_levels, levels, strict=True)
    )


def _assemble_level_operator_coeffs_host(
    co: np.ndarray,
    xi: np.ndarray,
    lambda_: np.ndarray,
    level: dict[str, object],
) -> dict[str, np.ndarray]:
    fes = np.asarray(level["fes"], dtype=np.int32)
    inner0 = np.asarray(level["inner0"], dtype=np.int32)
    co_center = co[fes[:, 4] - 1]
    c0 = co[fes[:, 0] - 1] + co_center
    c1 = co[fes[:, 1] - 1] + co_center
    c2 = co[fes[:, 2] - 1] + co_center
    c3 = co[fes[:, 3] - 1] + co_center
    c4 = -(c0 + c1 + c2 + c3)
    two_h2_inv = 1.0 / (2.0 * float(np.asarray(level["spacing"])) * float(np.asarray(level["spacing"])))
    xiv = xi * two_h2_inv
    coeffs = np.stack(
        [
            -xiv * c0,
            -xiv * c1,
            -xiv * c2,
            -xiv * c3,
            -xiv * c4 + lambda_,
        ],
        axis=1,
    )
    diag = np.ones((int(level["n_points"]),), dtype=np.float64)
    diag[inner0] = coeffs[:, 4]
    return {"coeffs": coeffs.astype(np.float64), "diag": diag}


def _jaxify_array_tuple(values: tuple[np.ndarray, ...], jnp) -> tuple[object, ...]:
    return tuple(jnp.asarray(value, dtype=jnp.float64) for value in values)


def _jaxify_operator_hierarchy(levels: tuple[dict[str, np.ndarray], ...], jnp) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "coeffs": jnp.asarray(level["coeffs"], dtype=jnp.float64),
            "diag": jnp.asarray(level["diag"], dtype=jnp.float64),
        }
        for level in levels
    )


def build_jax_field_solver_arrays(host_context: StaticContext, jnp) -> dict[str, object]:
    template = assembly_template(host_context)
    mesh = template["mesh"]
    indptr = np.asarray(template["indptr"], dtype=np.int32)
    indices = np.asarray(template["indices"], dtype=np.int32)
    row_order = np.asarray(template["row_order"], dtype=np.int32)
    fes = np.asarray(template["fes"], dtype=np.int32)

    inner0 = np.asarray(mesh.inner_indices, dtype=np.int32) - 1
    boundary0 = np.asarray(mesh.boundary_indices, dtype=np.int32) - 1
    ghost0 = np.asarray(mesh.ghost_indices, dtype=np.int32) - 1
    inner_positions = indptr[inner0, None] + np.arange(5, dtype=np.int32)[None, :]
    inner_order = row_order[inner_positions]

    boundary_rows = template["boundary_rows"]
    boundary_nnz = np.asarray(boundary_rows.nnz, dtype=np.int32)
    max_boundary_nnz = int(np.asarray(boundary_rows.cols).shape[1])
    boundary_offsets = np.arange(max_boundary_nnz, dtype=np.int32)[None, :]
    boundary_positions = indptr[boundary0, None] + boundary_offsets
    boundary_mask = boundary_offsets < boundary_nnz[:, None]
    boundary_order = np.zeros_like(boundary_positions, dtype=np.int32)
    boundary_order[boundary_mask] = row_order[boundary_positions[boundary_mask]]
    boundary_values = np.take_along_axis(
        np.asarray(boundary_rows.vals_dirichlet, dtype=np.float64),
        boundary_order,
        axis=1,
    )
    boundary_positions_valid = boundary_positions[boundary_mask]
    boundary_values_valid = boundary_values[boundary_mask]
    ghost_positions = indptr[ghost0]
    row_ids = np.repeat(np.arange(int(mesh.n_points), dtype=np.int32), np.diff(indptr))
    gmg_hierarchy_host = _build_gmg_hierarchy_host(host_context, mesh, template["boundary_types"])

    return {
        "n_points": int(mesh.n_points),
        "nnz": int(indptr[-1]),
        "spacing_f": jnp.asarray(float(mesh.spacing_f), dtype=jnp.float64),
        "gmg_hierarchy": _jaxify_gmg_hierarchy(gmg_hierarchy_host, jnp),
        "_gmg_hierarchy_host": gmg_hierarchy_host,
        "indptr": jnp.asarray(indptr, dtype=jnp.int32),
        "indices": jnp.asarray(indices, dtype=jnp.int32),
        "row_ids": jnp.asarray(row_ids, dtype=jnp.int32),
        "fes": jnp.asarray(fes, dtype=jnp.int32),
        "inner0": jnp.asarray(inner0, dtype=jnp.int32),
        "ghost0": jnp.asarray(ghost0, dtype=jnp.int32),
        "inner_positions": jnp.asarray(inner_positions, dtype=jnp.int32),
        "inner_order": jnp.asarray(inner_order, dtype=jnp.int32),
        "boundary0": jnp.asarray(boundary0, dtype=jnp.int32),
        "boundary_positions": jnp.asarray(boundary_positions_valid, dtype=jnp.int32),
        "boundary_values": jnp.asarray(boundary_values_valid, dtype=jnp.float64),
        "boundary_rhs": jnp.asarray(template["boundary_values"], dtype=jnp.float64),
        "ghost_positions": jnp.asarray(ghost_positions, dtype=jnp.int32),
        "gmg_n_levels": int(host_context.run.mesh.n_levels),
        "gmg_presweeps": 2,
        "gmg_postsweeps": 2,
        "gmg_coarsest_sweeps": 10,
    }


def _build_gmg_hierarchy_host(
    host_context: StaticContext,
    mesh,
    finest_boundary_types: np.ndarray,
) -> tuple[dict[str, object], ...]:
    n_levels = int(host_context.run.mesh.n_levels)
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    if n_levels > 1:
        parallax_levels = _read_parallax_gmg_hierarchy_host(
            host_context,
            finest_boundary_types=finest_boundary_types,
            n_levels=n_levels,
        )
        if parallax_levels is not None:
            return parallax_levels

    levels: list[dict[str, object]] = []
    cart_i = np.asarray(mesh.cart_i, dtype=np.int32)
    cart_j = np.asarray(mesh.cart_j, dtype=np.int32)
    pinfo = np.asarray(mesh.pinfo, dtype=np.int32)
    boundary_types_by_point = np.zeros((cart_i.size,), dtype=np.int32)
    boundary_types_by_point[np.asarray(mesh.boundary_indices, dtype=np.int32) - 1] = np.asarray(
        finest_boundary_types,
        dtype=np.int32,
    )
    spacing = float(mesh.spacing_f)
    for level_index in range(n_levels):
        inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
        boundary0 = np.flatnonzero(pinfo == 2).astype(np.int32)
        ghost0 = np.flatnonzero(pinfo == 3).astype(np.int32)
        projection = _boundary_projection_data(cart_i, cart_j, pinfo, boundary_types_by_point)
        fes = _field_equation_stencil_from_cells(cart_i, cart_j, pinfo)
        level = {
            "level": level_index + 1,
            "n_points": int(cart_i.size),
            "n_boundary": int(boundary0.size),
            "spacing": np.asarray(spacing, dtype=np.float64),
            "cart_i": np.asarray(cart_i, dtype=np.int32),
            "cart_j": np.asarray(cart_j, dtype=np.int32),
            "pinfo": np.asarray(pinfo, dtype=np.int32),
            "inner0": np.asarray(inner0, dtype=np.int32),
            "fes": np.asarray(fes, dtype=np.int32),
            "boundary0": np.asarray(boundary0, dtype=np.int32),
            "ghost0": np.asarray(ghost0, dtype=np.int32),
            "boundary_types": np.asarray(projection["boundary_types"], dtype=np.int32),
            "boundary_upstream0": np.asarray(projection["upstream0"], dtype=np.int32),
            "boundary_upstream1": np.asarray(projection["upstream1"], dtype=np.int32),
            "boundary_has_upstream1": np.asarray(projection["has_upstream1"], dtype=bool),
        }
        levels.append(level)
        if level_index == n_levels - 1:
            break

        transfer = _coarsen_geometry_level(cart_i, cart_j, pinfo, boundary_types_by_point)
        level["fine_to_coarse"] = np.asarray(transfer["fine_to_coarse"], dtype=np.int32)
        level["restriction_weights"] = np.asarray(transfer["restriction_weights"], dtype=np.float64)
        level["inner_restriction_fine0"] = np.asarray(transfer["inner_restriction_fine0"], dtype=np.int32)
        level["inner_restriction_coarse0"] = np.asarray(transfer["inner_restriction_coarse0"], dtype=np.int32)
        level["inner_restriction_weights"] = np.asarray(transfer["inner_restriction_weights"], dtype=np.float64)
        level["coarse_n_points"] = int(transfer["coarse_cart_i"].size)
        cart_i = transfer["coarse_cart_i"]
        cart_j = transfer["coarse_cart_j"]
        pinfo = transfer["coarse_pinfo"]
        boundary_types_by_point = transfer["coarse_boundary_types_by_point"]
        spacing *= 2.0
    _attach_structured_gmg_metadata(levels)
    return tuple(levels)


def _read_parallax_gmg_hierarchy_host(
    host_context: StaticContext,
    *,
    finest_boundary_types: np.ndarray,
    n_levels: int,
) -> tuple[dict[str, object], ...] | None:
    mesh_path = host_context.metadata.get("mesh_path")
    if mesh_path is None:
        return None
    with Dataset(mesh_path) as dataset:
        if "multigrid" not in dataset.groups:
            return None
        root = dataset["multigrid"]
        if "multigrid_plane001" not in root.groups:
            return None
        plane = root["multigrid_plane001"]
        available = [
            int(name.removeprefix("mesh_lvl_"))
            for name in plane.groups
            if name.startswith("mesh_lvl_")
        ]
        if not available:
            return None
        max_level = max(available)
        if max_level < int(n_levels):
            raise ValueError(
                f"params_mesh.n_levels={n_levels} requires PARALLAX multigrid levels in {mesh_path}, "
                f"but the mesh file only contains {max_level}. Regenerate mesh.nc with matching levels."
            )

        levels: list[dict[str, object]] = []
        spacing = float(host_context.run.mesh.spacing_rz)
        for level_index in range(int(n_levels)):
            level_number = level_index + 1
            group = plane[f"mesh_lvl_{level_number:03d}"]
            cart_i = np.asarray(group["cart_i"][:], dtype=np.int32)
            cart_j = np.asarray(group["cart_j"][:], dtype=np.int32)
            pinfo = np.asarray(group["pinfo"][:], dtype=np.int32)
            index_neighbor = np.asarray(group["index_neighbor"][:], dtype=np.int32)
            inner0 = np.asarray(group["inner_indices"][:], dtype=np.int32) - 1
            boundary0 = np.asarray(group["boundary_indices"][:], dtype=np.int32) - 1
            ghost0 = np.asarray(group["ghost_indices"][:], dtype=np.int32) - 1
            boundary_types_by_point = np.zeros((cart_i.size,), dtype=np.int32)
            if level_index == 0:
                boundary_types_by_point[boundary0] = np.asarray(finest_boundary_types, dtype=np.int32)
            else:
                boundary_types_by_point[boundary0] = BND_TYPE_DIRICHLET_ZERO
            projection = _boundary_projection_data(cart_i, cart_j, pinfo, boundary_types_by_point)
            level = {
                "level": level_number,
                "source": "parallax_mesh_nc",
                "n_points": int(group.dimensions["n_points"].size),
                "n_boundary": int(group.dimensions["n_points_boundary"].size),
                "spacing": np.asarray(spacing * (2.0**level_index), dtype=np.float64),
                "cart_i": cart_i,
                "cart_j": cart_j,
                "pinfo": pinfo,
                "inner0": inner0,
                "fes": _field_equation_stencil_from_index_neighbor(index_neighbor, pinfo),
                "boundary0": boundary0,
                "ghost0": ghost0,
                "boundary_types": np.asarray(projection["boundary_types"], dtype=np.int32),
                "boundary_upstream0": np.asarray(projection["upstream0"], dtype=np.int32),
                "boundary_upstream1": np.asarray(projection["upstream1"], dtype=np.int32),
                "boundary_has_upstream1": np.asarray(projection["has_upstream1"], dtype=bool),
            }
            if level_index < int(n_levels) - 1:
                fine = level_number
                coarse = level_number + 1
                restriction = _csr_group_to_arrays(plane[f"restriction_lvl_{fine:03d}_to_{coarse:03d}"])
                restriction_inner = _csr_group_to_arrays(
                    plane[f"restriction_inner_lvl_{fine:03d}_to_{coarse:03d}"]
                )
                prolongation = _csr_group_to_arrays(plane[f"prolongation_lvl_{coarse:03d}_to_{fine:03d}"])
                level["restriction"] = restriction
                level["restriction_inner"] = restriction_inner
                level["prolongation"] = prolongation
                level["coarse_n_points"] = int(restriction["n_rows"])
            levels.append(level)
        _attach_structured_gmg_metadata(levels)
        return tuple(levels)


def _csr_group_to_arrays(group) -> dict[str, np.ndarray | int]:
    indptr = np.asarray(group["i"][:], dtype=np.int32) - 1
    indices = np.asarray(group["j"][:], dtype=np.int32) - 1
    values = np.asarray(group["val"][:], dtype=np.float64)
    n_rows = int(indptr.size - 1)
    if indptr[0] != 0 or indptr[-1] != values.size:
        raise ValueError(f"invalid CSR row pointer in {group.path}")
    return {
        "indptr": indptr,
        "indices": indices,
        "values": values,
        "row_ids": np.repeat(np.arange(n_rows, dtype=np.int32), np.diff(indptr)),
        "n_rows": n_rows,
    }


def _attach_structured_gmg_metadata(levels: list[dict[str, object]]) -> None:
    for level in levels:
        level["structured"] = _structured_level_metadata(
            np.asarray(level["cart_i"], dtype=np.int32),
            np.asarray(level["cart_j"], dtype=np.int32),
            np.asarray(level["pinfo"], dtype=np.int32),
        )
    for level_index in range(len(levels) - 1):
        levels[level_index]["structured_transfer"] = _structured_transfer_metadata(
            np.asarray(levels[level_index]["cart_i"], dtype=np.int32),
            np.asarray(levels[level_index]["cart_j"], dtype=np.int32),
            np.asarray(levels[level_index + 1]["cart_i"], dtype=np.int32),
            np.asarray(levels[level_index + 1]["cart_j"], dtype=np.int32),
        )


def _structured_level_metadata(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    pinfo: np.ndarray,
) -> dict[str, np.ndarray | int]:
    i_min = int(np.min(cart_i))
    j_min = int(np.min(cart_j))
    n_i = int(np.max(cart_i)) - i_min + 1
    n_j = int(np.max(cart_j)) - j_min + 1
    local_i = np.asarray(cart_i, dtype=np.int32) - i_min
    local_j = np.asarray(cart_j, dtype=np.int32) - j_min
    point_index0 = np.full((n_i, n_j), -1, dtype=np.int32)
    point_index0[local_i, local_j] = np.arange(cart_i.size, dtype=np.int32)
    inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
    return {
        "shape_i": n_i,
        "shape_j": n_j,
        "i_min": i_min,
        "j_min": j_min,
        "local_i": local_i.astype(np.int32),
        "local_j": local_j.astype(np.int32),
        "inner_i": local_i[inner0].astype(np.int32),
        "inner_j": local_j[inner0].astype(np.int32),
        "point_index0": point_index0,
    }


def _structured_transfer_metadata(
    fine_i: np.ndarray,
    fine_j: np.ndarray,
    coarse_i: np.ndarray,
    coarse_j: np.ndarray,
) -> dict[str, np.ndarray | int]:
    fine_i_min = int(np.min(fine_i))
    fine_j_min = int(np.min(fine_j))
    fine_shape_i = int(np.max(fine_i)) - fine_i_min + 1
    fine_shape_j = int(np.max(fine_j)) - fine_j_min + 1
    fine_local_i = np.asarray(fine_i, dtype=np.int32) - fine_i_min
    fine_local_j = np.asarray(fine_j, dtype=np.int32) - fine_j_min
    coarse_lookup = {
        (int(i), int(j)): index
        for index, (i, j) in enumerate(zip(coarse_i, coarse_j, strict=True))
    }
    parent = np.empty((fine_i.size,), dtype=np.int32)
    for point_index, (i_value, j_value) in enumerate(zip(fine_i, fine_j, strict=True)):
        key = (
            int(np.floor_divide(int(i_value) - fine_i_min, 2)) + 1,
            int(np.floor_divide(int(j_value) - fine_j_min, 2)) + 1,
        )
        found = coarse_lookup.get(key)
        if found is None:
            raise ValueError(f"structured transfer parent {key} is missing for fine point {point_index}")
        parent[point_index] = int(found)
    counts = np.bincount(parent, minlength=int(coarse_i.size)).astype(np.float64)
    parent_index0 = np.full((fine_shape_i, fine_shape_j), -1, dtype=np.int32)
    parent_local_i = np.zeros((fine_shape_i, fine_shape_j), dtype=np.int32)
    parent_local_j = np.zeros((fine_shape_i, fine_shape_j), dtype=np.int32)
    restriction_weight = np.zeros((fine_shape_i, fine_shape_j), dtype=np.float64)
    coarse_shape_i = int(np.max(coarse_i)) - int(np.min(coarse_i)) + 1
    coarse_shape_j = int(np.max(coarse_j)) - int(np.min(coarse_j)) + 1
    coarse_child_count = np.zeros((coarse_shape_i, coarse_shape_j), dtype=np.int32)
    parent_index0[fine_local_i, fine_local_j] = parent
    coarse_local_i = np.asarray(coarse_i, dtype=np.int32) - int(np.min(coarse_i))
    coarse_local_j = np.asarray(coarse_j, dtype=np.int32) - int(np.min(coarse_j))
    parent_local_i[fine_local_i, fine_local_j] = coarse_local_i[parent]
    parent_local_j[fine_local_i, fine_local_j] = coarse_local_j[parent]
    restriction_weight[fine_local_i, fine_local_j] = 1.0 / counts[parent]
    coarse_child_count[coarse_local_i, coarse_local_j] = counts.astype(np.int32)
    return {
        "parent_index0": parent_index0,
        "parent_local_i": parent_local_i,
        "parent_local_j": parent_local_j,
        "restriction_weight": restriction_weight,
        "coarse_child_count": coarse_child_count,
        "coarse_i_min": int(np.min(coarse_i)),
        "coarse_j_min": int(np.min(coarse_j)),
        "fine_local_i": fine_local_i.astype(np.int32),
        "fine_local_j": fine_local_j.astype(np.int32),
        "coarse_n_points": int(coarse_i.size),
    }


def _jaxify_gmg_hierarchy(levels: tuple[dict[str, object], ...], jnp) -> tuple[dict[str, object], ...]:
    out = []
    for level in levels:
        item = {
            "level": int(level["level"]),
            "n_points": int(level["n_points"]),
            "n_boundary": int(level["n_boundary"]),
            "spacing": jnp.asarray(level["spacing"], dtype=jnp.float64),
            "cart_i": jnp.asarray(level["cart_i"], dtype=jnp.int32),
            "cart_j": jnp.asarray(level["cart_j"], dtype=jnp.int32),
            "pinfo": jnp.asarray(level["pinfo"], dtype=jnp.int32),
            "inner0": jnp.asarray(level["inner0"], dtype=jnp.int32),
            "fes": jnp.asarray(level["fes"], dtype=jnp.int32),
            "boundary0": jnp.asarray(level["boundary0"], dtype=jnp.int32),
            "ghost0": jnp.asarray(level["ghost0"], dtype=jnp.int32),
            "boundary_types": jnp.asarray(level["boundary_types"], dtype=jnp.int32),
            "boundary_upstream0": jnp.asarray(level["boundary_upstream0"], dtype=jnp.int32),
            "boundary_upstream1": jnp.asarray(level["boundary_upstream1"], dtype=jnp.int32),
            "boundary_has_upstream1": jnp.asarray(level["boundary_has_upstream1"], dtype=bool),
        }
        if "fine_to_coarse" in level:
            item["fine_to_coarse"] = jnp.asarray(level["fine_to_coarse"], dtype=jnp.int32)
            item["restriction_weights"] = jnp.asarray(level["restriction_weights"], dtype=jnp.float64)
            item["inner_restriction_fine0"] = jnp.asarray(level["inner_restriction_fine0"], dtype=jnp.int32)
            item["inner_restriction_coarse0"] = jnp.asarray(level["inner_restriction_coarse0"], dtype=jnp.int32)
            item["inner_restriction_weights"] = jnp.asarray(
                level["inner_restriction_weights"],
                dtype=jnp.float64,
            )
            item["coarse_n_points"] = int(level["coarse_n_points"])
        for csr_name in ("restriction", "restriction_inner", "prolongation"):
            if csr_name in level:
                csr = level[csr_name]
                item[csr_name] = {
                    "indptr": jnp.asarray(csr["indptr"], dtype=jnp.int32),
                    "indices": jnp.asarray(csr["indices"], dtype=jnp.int32),
                    "values": jnp.asarray(csr["values"], dtype=jnp.float64),
                    "row_ids": jnp.asarray(csr["row_ids"], dtype=jnp.int32),
                    "n_rows": int(csr["n_rows"]),
                }
        if "structured" in level:
            structured = level["structured"]
            item["structured"] = {
                "shape_i": int(structured["shape_i"]),
                "shape_j": int(structured["shape_j"]),
                "i_min": int(structured["i_min"]),
                "j_min": int(structured["j_min"]),
                "local_i": jnp.asarray(structured["local_i"], dtype=jnp.int32),
                "local_j": jnp.asarray(structured["local_j"], dtype=jnp.int32),
                "inner_i": jnp.asarray(structured["inner_i"], dtype=jnp.int32),
                "inner_j": jnp.asarray(structured["inner_j"], dtype=jnp.int32),
                "point_index0": jnp.asarray(structured["point_index0"], dtype=jnp.int32),
            }
        if "structured_transfer" in level:
            transfer = level["structured_transfer"]
            item["structured_transfer"] = {
                "parent_index0": jnp.asarray(transfer["parent_index0"], dtype=jnp.int32),
                "parent_local_i": jnp.asarray(transfer["parent_local_i"], dtype=jnp.int32),
                "parent_local_j": jnp.asarray(transfer["parent_local_j"], dtype=jnp.int32),
                "restriction_weight": jnp.asarray(transfer["restriction_weight"], dtype=jnp.float64),
                "coarse_child_count": jnp.asarray(transfer["coarse_child_count"], dtype=jnp.int32),
                "coarse_i_min": int(transfer["coarse_i_min"]),
                "coarse_j_min": int(transfer["coarse_j_min"]),
                "fine_local_i": jnp.asarray(transfer["fine_local_i"], dtype=jnp.int32),
                "fine_local_j": jnp.asarray(transfer["fine_local_j"], dtype=jnp.int32),
                "coarse_n_points": int(transfer["coarse_n_points"]),
            }
        out.append(item)
    return tuple(out)


def _coarsen_geometry_level(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    pinfo: np.ndarray,
    boundary_types_by_point: np.ndarray,
) -> dict[str, np.ndarray]:
    coarse_i = np.floor_divide(cart_i - int(cart_i.min()), 2).astype(np.int32)
    coarse_j = np.floor_divide(cart_j - int(cart_j.min()), 2).astype(np.int32)
    cells = np.stack([coarse_i, coarse_j], axis=1)
    unique_cells, fine_to_coarse = np.unique(cells, axis=0, return_inverse=True)
    n_coarse = int(unique_cells.shape[0])

    counts = np.bincount(fine_to_coarse, minlength=n_coarse).astype(np.float64)
    has_inner = np.bincount(fine_to_coarse, weights=(pinfo == 1), minlength=n_coarse) > 0
    has_boundary = np.bincount(fine_to_coarse, weights=(pinfo == 2), minlength=n_coarse) > 0
    has_ghost = np.bincount(fine_to_coarse, weights=(pinfo == 3), minlength=n_coarse) > 0
    coarse_pinfo = np.where(
        has_boundary,
        2,
        np.where(has_inner, 1, np.where(has_ghost, 3, 3)),
    ).astype(np.int32)
    coarse_boundary_types = np.zeros((n_coarse,), dtype=np.int32)
    for coarse_index in range(n_coarse):
        fine_boundary_types = boundary_types_by_point[
            (fine_to_coarse == coarse_index) & (pinfo == 2)
        ]
        if fine_boundary_types.size == 0:
            continue
        if np.any(fine_boundary_types == BND_TYPE_NEUMANN):
            coarse_boundary_types[coarse_index] = BND_TYPE_NEUMANN
        else:
            coarse_boundary_types[coarse_index] = int(fine_boundary_types[0])
    coarse_boundary_types[(coarse_pinfo == 2) & (coarse_boundary_types == 0)] = BND_TYPE_DIRICHLET_ZERO
    fine_inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
    coarse_inner0 = np.flatnonzero(coarse_pinfo == 1).astype(np.int32)
    coarse_inner_rank = np.full((n_coarse,), -1, dtype=np.int32)
    coarse_inner_rank[coarse_inner0] = np.arange(coarse_inner0.size, dtype=np.int32)
    mapped_coarse = fine_to_coarse[fine_inner0]
    keep_inner = coarse_inner_rank[mapped_coarse] >= 0
    inner_counts = np.bincount(
        mapped_coarse[keep_inner],
        minlength=n_coarse,
    ).astype(np.float64)
    inner_weights = np.zeros((keep_inner.size,), dtype=np.float64)
    inner_weights[keep_inner] = 1.0 / inner_counts[mapped_coarse[keep_inner]]

    return {
        "fine_to_coarse": fine_to_coarse.astype(np.int32),
        "restriction_weights": (1.0 / counts[fine_to_coarse]).astype(np.float64),
        "inner_restriction_fine0": np.flatnonzero(keep_inner).astype(np.int32),
        "inner_restriction_coarse0": coarse_inner_rank[mapped_coarse[keep_inner]].astype(np.int32),
        "inner_restriction_weights": inner_weights[keep_inner].astype(np.float64),
        "coarse_cart_i": (unique_cells[:, 0] + 1).astype(np.int32),
        "coarse_cart_j": (unique_cells[:, 1] + 1).astype(np.int32),
        "coarse_pinfo": coarse_pinfo,
        "coarse_boundary_types_by_point": coarse_boundary_types,
    }


def _field_equation_stencil_from_cells(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    pinfo: np.ndarray,
) -> np.ndarray:
    inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
    index_by_cell = {
        (int(i), int(j)): index + 1
        for index, (i, j) in enumerate(zip(cart_i, cart_j, strict=True))
    }
    fes = np.zeros((inner0.size, 5), dtype=np.int32)
    for row_index, point0 in enumerate(inner0):
        i = int(cart_i[point0])
        j = int(cart_j[point0])
        stencil = (
            index_by_cell.get((i - 1, j), 0),
            index_by_cell.get((i + 1, j), 0),
            index_by_cell.get((i, j - 1), 0),
            index_by_cell.get((i, j + 1), 0),
            int(point0) + 1,
        )
        if any(value == 0 for value in stencil):
            raise RuntimeError(f"incomplete coarse field stencil at point {int(point0) + 1}: {stencil}")
        fes[row_index] = np.asarray(stencil, dtype=np.int32)
    return fes


def _field_equation_stencil_from_index_neighbor(
    index_neighbor: np.ndarray,
    pinfo: np.ndarray,
) -> np.ndarray:
    inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
    neighbors = np.asarray(index_neighbor, dtype=np.int32)
    center = neighbors.shape[1] // 2
    fes = np.stack(
        [
            neighbors[inner0, center, center - 1],
            neighbors[inner0, center, center + 1],
            neighbors[inner0, center - 1, center],
            neighbors[inner0, center + 1, center],
            neighbors[inner0, center, center],
        ],
        axis=1,
    ).astype(np.int32)
    if np.any(fes == 0):
        bad = int(np.flatnonzero(np.any(fes == 0, axis=1))[0])
        raise RuntimeError(
            f"incomplete PARALLAX field stencil at inner row {bad}, point {int(inner0[bad]) + 1}: {fes[bad]}"
        )
    return fes


def _boundary_projection_data(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    pinfo: np.ndarray,
    boundary_types_by_point: np.ndarray,
) -> dict[str, np.ndarray]:
    boundary0 = np.flatnonzero(pinfo == 2).astype(np.int32)
    boundary_types = boundary_types_by_point[boundary0].astype(np.int32)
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
        if b1 == 0 and int(boundary_types[kb]) == BND_TYPE_NEUMANN:
            raise RuntimeError(
                f"upstream boundary projection point not found for point {point_1b}: nbx={nbx}, nby={nby}"
            )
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
