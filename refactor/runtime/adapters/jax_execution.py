"""Adapters between host audit objects and JAX-first runtime objects."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

from refactor.execution.jax.integrator import make_solver_state, rk4_step
from refactor.execution.jax.mms import exact_distribution, exact_fields
from refactor.execution.jax.operators import field_inputs_kernel, ohms_inputs_kernel
from refactor.execution.jax.collision_operator import collision_cache
from refactor.execution.jax.static_operator import static_operator_cache
from refactor.execution.jax.types import (
    JaxRuntimeConfig,
    JaxSolveDiagnostics,
    JaxState,
    JaxStaticContext,
    JaxStepDiagnostics,
)
from refactor.numerics.field_linear_solves.csr_assembly import BND_TYPE_DIRICHLET_ZERO, BND_TYPE_NEUMANN
from refactor.numerics.field_linear_solves.template import assembly_template
from refactor.runtime.state.distribution import build_initial_distribution_host
from refactor.runtime.types import FieldState, SimulationState, SpeciesState, StaticContext


GENEX_MMS_SOURCE_ROOT = "audit/genex-public/src/mms"


def configure_jax() -> None:
    """Enable the precision expected by GENEX/PARALLAX audits."""


    if not jax.config.x64_enabled:
        jax.config.update("jax_enable_x64", True)


def build_jax_static_context(host_context: StaticContext, *, n_phi: int | None = None) -> JaxStaticContext:
    """Materialize JAX-side static arrays once from the host context."""

    configure_jax()

    n_mesh = int(host_context.equilibrium.mesh_plane.r.size)
    static_cache = static_operator_cache(host_context, n_mesh, jnp, jsparse)
    coll_cache = collision_cache(host_context, jnp)
    species_names = tuple(item.name for item in host_context.run.species)
    static_species_params = jnp.stack(
        [static_cache["species_params_by_name"][name] for name in species_names],
        axis=0,
    )

    fields = host_context.equilibrium.fields
    geom = host_context.equilibrium.derived_geometry
    masks = host_context.metadata.get("mesh_masks", {})
    velocity = host_context.velocity
    species = host_context.run.species
    mass = np.asarray([float(item.mass) for item in species], dtype=np.float64)
    charge = np.asarray([float(item.charge) for item in species], dtype=np.float64)
    temp_scaling = np.asarray([float(item.temp_scaling) for item in species], dtype=np.float64)
    rho_over_l = float(host_context.run.normalization.rho_ref) / float(
        host_context.run.normalization.l_ref
    )
    beta_ref = float(host_context.run.normalization.beta_ref)
    prefac_bps = np.sqrt(2.0 * mass * temp_scaling) * rho_over_l / charge

    abs_b = np.asarray(fields["absB"], dtype=np.float64)
    curl_normb_y = np.asarray(geom["curl_normb_y"], dtype=np.float64)
    vp = np.asarray(velocity.vp, dtype=np.float64)
    mu = np.asarray(velocity.mu, dtype=np.float64)
    vpw = np.asarray(velocity.vp_weights, dtype=np.float64)
    muw = np.asarray(velocity.mu_weights, dtype=np.float64)
    field_input_arrays = {
        "jacobian": jnp.asarray(fields["jacobian"], dtype=jnp.float64),
        "abs_b": jnp.asarray(abs_b, dtype=jnp.float64),
        "curl_normb_y": jnp.asarray(curl_normb_y, dtype=jnp.float64),
        "is_compute": jnp.asarray(
            masks.get("is_compute", np.ones(n_mesh)),
            dtype=jnp.float64,
        ),
        "vp": jnp.asarray(vp, dtype=jnp.float64),
        "mu": jnp.asarray(mu, dtype=jnp.float64),
        "vp_weights": jnp.asarray(vpw, dtype=jnp.float64),
        "mu_weights": jnp.asarray(muw, dtype=jnp.float64),
        "charge": jnp.asarray(charge, dtype=jnp.float64),
        "mass": jnp.asarray(mass, dtype=jnp.float64),
        "temp_scaling": jnp.asarray(temp_scaling, dtype=jnp.float64),
        "prefac_co_qn": jnp.asarray((rho_over_l**2) * mass, dtype=jnp.float64),
        "prefac_b_amp": jnp.asarray(
            beta_ref * charge * np.sqrt(temp_scaling / (2.0 * mass)),
            dtype=jnp.float64,
        ),
        "prefac_b_bpar": jnp.asarray(-0.5 * beta_ref * temp_scaling, dtype=jnp.float64),
        "prefac_bps": jnp.asarray(prefac_bps, dtype=jnp.float64),
    }

    lambda_prefactors = []
    b_prefactors = []
    for item in species:
        prefac_norm_lambda = beta_ref / 2.0 * float(item.charge) * float(item.charge) / float(item.mass)
        prefac_norm_b = (
            beta_ref
            / 2.0
            * float(item.charge)
            * np.sqrt(2.0 * float(item.temp_scaling) / float(item.mass))
        )
        lambda_prefactors.append(-prefac_norm_lambda)
        b_prefactors.append(prefac_norm_b)
    ohms_arrays = {
        "lambda_prefactors": jnp.asarray(lambda_prefactors, dtype=jnp.float64),
        "b_prefactors": jnp.asarray(b_prefactors, dtype=jnp.float64),
        "prefac_bps": field_input_arrays["prefac_bps"],
        "abs_b": field_input_arrays["abs_b"],
        "curl_normb_y": field_input_arrays["curl_normb_y"],
        "is_compute": field_input_arrays["is_compute"],
        "not_in_target": jnp.asarray(
            masks.get("not_in_target", np.ones(n_mesh)),
            dtype=jnp.float64,
        ),
        "vp": jnp.asarray(vp, dtype=jnp.float64),
        "vp_weights": jnp.asarray(vpw, dtype=jnp.float64),
        "mu_weights": jnp.asarray(muw, dtype=jnp.float64),
    }

    coll_type = str(host_context.run.collisions.coll_type)
    config = JaxRuntimeConfig(
        dt=jnp.asarray(float(host_context.run.time_loop.dt), dtype=jnp.float64),
        with_bpar=bool(host_context.run.gyrokinetic_system.with_bpar),
        coll_type=coll_type,
        coll_type_id=1 if coll_type == "bgk" else 0,
        initial_perturbation=str(host_context.run.initial_condition.initial_perturbation),
        noise_level=float(host_context.run.initial_condition.noise_level),
        noise_seed=int(host_context.run.initial_condition.noise_seed),
        use_canonical_maxw=bool(host_context.run.initial_condition.use_canonical_maxw),
        equilibrium_type=int(host_context.run.mesh.equilibrium_type),
        run_mms=bool(host_context.run.time_loop.run_mms),
    )
    if n_phi is None:
        n_phi = int(host_context.run.mesh.n_points_phi)
    field_solver_arrays = _build_jax_field_solver_arrays(host_context, jnp)
    field_solver_arrays.update(_build_host_static_gmg_caches(host_context, field_solver_arrays, jnp))
    mms_arrays = _build_jax_mms_arrays(host_context, n_phi=int(n_phi), jnp=jnp) if config.run_mms else {}
    static_context = JaxStaticContext(
        n_phi=int(n_phi),
        species_names=species_names,
        arrays={},
        prefactors={},
        static_arrays=static_cache["arrays"],
        static_prefactors=static_cache["prefactors"],
        static_species_params=static_species_params,
        static_toroidal_kernel=static_cache["toroidal_kernel"],
        static_toroidal_kernel_with_vp_terms=static_cache["toroidal_kernel_with_vp_terms"],
        collision_arrays=coll_cache["arrays"],
        collision_params=coll_cache["params"],
        collision_kernel=coll_cache["kernel"],
        field_inputs_kernel=jax.jit(field_inputs_kernel),
        field_input_arrays=field_input_arrays,
        field_solver_arrays=field_solver_arrays,
        initialization_arrays=_build_jax_initialization_arrays(host_context, jnp),
        ohms_arrays=ohms_arrays,
        ohms_kernel=jax.jit(ohms_inputs_kernel),
        mms_arrays=mms_arrays,
        config=config,
    )
    return static_context


def _build_jax_mms_arrays(host_context: StaticContext, *, n_phi: int, jnp) -> dict[str, object]:
    """Build static coordinates and parameters needed by generated MMS formulas."""

    geometry_by_type = {
        2: "circular",
        4: "slab",
        5: "salpha",
        6: "dommaschk",
    }
    mms = host_context.run.mms
    norm = host_context.run.normalization
    geometry = geometry_by_type.get(int(host_context.run.mesh.equilibrium_type), "")
    if not geometry:
        raise ValueError(
            "MMS is enabled, but the current equilibrium type has no GENEX MMS geometry"
        )
    return {
        "geometry": geometry,
        "source_root": GENEX_MMS_SOURCE_ROOT,
        "r": jnp.asarray(host_context.equilibrium.mesh_plane.r, dtype=jnp.float64),
        "z": jnp.asarray(host_context.equilibrium.mesh_plane.z, dtype=jnp.float64),
        "phi": jnp.linspace(
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(2.0 * np.pi, dtype=jnp.float64),
            int(n_phi),
            endpoint=False,
            dtype=jnp.float64,
        ),
        "vp": jnp.asarray(host_context.velocity.vp, dtype=jnp.float64),
        "mu": jnp.asarray(host_context.velocity.mu, dtype=jnp.float64),
        "is_compute": jnp.asarray(
            host_context.metadata.get("mesh_masks", {}).get(
                "is_compute",
                np.ones(host_context.equilibrium.mesh_plane.r.size),
            ),
            dtype=jnp.float64,
        ),
        "not_ghost": jnp.asarray(
            host_context.metadata.get("mesh_masks", {}).get(
                "not_ghost",
                np.ones(host_context.equilibrium.mesh_plane.r.size),
            ),
            dtype=jnp.float64,
        ),
        "not_in_target": jnp.asarray(
            host_context.metadata.get("mesh_masks", {}).get(
                "not_in_target",
                np.ones(host_context.equilibrium.mesh_plane.r.size),
            ),
            dtype=jnp.float64,
        ),
        "params": {
            "omega": float(mms.omega),
            "npol": int(mms.npol),
            "ntor": int(mms.ntor),
            "nrad": int(mms.nrad),
            "q": float(mms.q),
            "minor_r": float(mms.minor_r),
            "shear": float(mms.shear),
            "ell_ax1": float(mms.ell_ax1),
            "ell_ax2": float(mms.ell_ax2),
            "rho_min": float(mms.rho_min),
            "rho_max": float(mms.rho_max),
        },
        "Lref": float(norm.l_ref),
        "rhoref": float(norm.rho_ref),
        "betaref": float(norm.beta_ref),
    }


def _build_host_static_gmg_caches(host_context: StaticContext, field_solver_arrays: dict[str, object], jnp) -> dict[str, object]:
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
        coarse = np.zeros((int(np.asarray(next_level["inner0"]).shape[0]),), dtype=np.float64)
        fine0 = np.asarray(level["inner_restriction_fine0"], dtype=np.int32)
        coarse0 = np.asarray(level["inner_restriction_coarse0"], dtype=np.int32)
        weights = np.asarray(level["inner_restriction_weights"], dtype=np.float64)
        np.add.at(coarse, coarse0, level_values[fine0] * weights)
        level_values = coarse
    return tuple(out)


def _restrict_to_coarse_host(values: np.ndarray, level: dict[str, object]) -> np.ndarray:
    coarse = np.zeros((int(level["coarse_n_points"]),), dtype=np.float64)
    fine_to_coarse = np.asarray(level["fine_to_coarse"], dtype=np.int32)
    weights = np.asarray(level["restriction_weights"], dtype=np.float64)
    np.add.at(coarse, fine_to_coarse, np.asarray(values, dtype=np.float64) * weights)
    return coarse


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


def _build_jax_field_solver_arrays(host_context: StaticContext, jnp) -> dict[str, object]:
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
        "inner_positions": jnp.asarray(inner_positions, dtype=jnp.int32),
        "inner_order": jnp.asarray(inner_order, dtype=jnp.int32),
        "boundary0": jnp.asarray(boundary0, dtype=jnp.int32),
        "boundary_positions": jnp.asarray(boundary_positions_valid, dtype=jnp.int32),
        "boundary_values": jnp.asarray(boundary_values_valid, dtype=jnp.float64),
        "boundary_rhs": jnp.asarray(template["boundary_values"], dtype=jnp.float64),
        "ghost0": jnp.asarray(ghost0, dtype=jnp.int32),
        "ghost_positions": jnp.asarray(ghost_positions, dtype=jnp.int32),
        "gmg_n_levels": int(host_context.run.mesh.n_levels),
        "gmg_presweeps": 5,
        "gmg_postsweeps": 5,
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
    return tuple(levels)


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


def to_jax_state(host_state: SimulationState, host_context: StaticContext) -> JaxState:
    """Stack host species/plane state into a JAX-first state."""

    configure_jax()

    phi = _field_to_planes(host_state.fields.phi, jnp)
    apar = _field_to_planes(host_state.fields.apar, jnp)
    bpar = _field_to_planes(host_state.fields.bpar, jnp)
    expected_n_phi = int(host_context.run.mesh.n_points_phi)
    if int(phi.shape[0]) != expected_n_phi:
        raise ValueError(
            f"JAX runtime requires a full toroidal field state with n_phi={expected_n_phi}; "
            f"got phi shape {tuple(phi.shape)}."
        )
    by_name = {item.name: item.distribution for item in host_state.species}
    f_items = []
    for species in host_context.run.species:
        dist = np.asarray(by_name[species.name], dtype=np.float64)
        if dist.ndim != 4:
            raise ValueError(
                f"JAX runtime requires full toroidal distributions with shape "
                f"(n_phi, n_mesh, n_vp, n_mu); {species.name!r} has shape {dist.shape}."
            )
        if int(dist.shape[0]) != expected_n_phi:
            raise ValueError(
                f"distribution for {species.name!r} has n_phi={dist.shape[0]}, expected {expected_n_phi}."
            )
        f_items.append(jnp.asarray(dist, dtype=jnp.float64))
    f = jnp.stack(f_items, axis=1)
    return JaxState(
        time=jnp.asarray(float(host_state.time), dtype=jnp.float64),
        step_index=jnp.asarray(int(host_state.step_index), dtype=jnp.int32),
        phi=phi,
        apar=apar,
        bpar=bpar,
        f=f,
    )


def initialize_jax_state(host_context: StaticContext, static: JaxStaticContext) -> JaxState:
    """Create an initialized JAX state from a host NumPy distribution."""

    configure_jax()

    n_mesh = int(host_context.equilibrium.mesh_plane.r.size)
    if static.config.run_mms:
        zero_time = jnp.asarray(0.0, dtype=jnp.float64)
        fields = exact_fields(static, zero_time)
        return JaxState(
            time=zero_time,
            step_index=jnp.asarray(0, dtype=jnp.int32),
            phi=fields["phi"],
            apar=fields["apar"],
            bpar=fields["bpar"],
            f=exact_distribution(static, zero_time),
        )
    f = jnp.asarray(build_initial_distribution_host(host_context), dtype=jnp.float64)
    return JaxState(
        time=jnp.asarray(0.0, dtype=jnp.float64),
        step_index=jnp.asarray(0, dtype=jnp.int32),
        phi=jnp.zeros((static.n_phi, n_mesh), dtype=jnp.float64),
        apar=jnp.zeros((static.n_phi, n_mesh), dtype=jnp.float64),
        bpar=jnp.zeros((static.n_phi, n_mesh), dtype=jnp.float64),
        f=f,
    )


def from_jax_state(jax_state: JaxState, host_context: StaticContext) -> SimulationState:
    """Convert a JAX-first state back to the existing host/audit state."""

    f = np.asarray(jax_state.f, dtype=np.float64)
    phi = np.asarray(jax_state.phi, dtype=np.float64)
    apar = np.asarray(jax_state.apar, dtype=np.float64)
    bpar = np.asarray(jax_state.bpar, dtype=np.float64)
    expected_n_phi = int(host_context.run.mesh.n_points_phi)
    if f.ndim != 5 or int(f.shape[0]) != expected_n_phi:
        raise ValueError(
            f"JAX state must be full toroidal with leading n_phi={expected_n_phi}; got f shape {f.shape}."
        )
    if phi.ndim != 2 or int(phi.shape[0]) != expected_n_phi:
        raise ValueError(
            f"field arrays must be full toroidal with leading n_phi={expected_n_phi}; got phi shape {phi.shape}."
        )
    species = []
    for index, item in enumerate(host_context.run.species):
        dist = f[:, index, :, :, :]
        species.append(SpeciesState(name=item.name, distribution=dist))
    return SimulationState(
        time=float(np.asarray(jax_state.time)),
        step_index=int(np.asarray(jax_state.step_index)),
        fields=FieldState(phi=phi, apar=apar, bpar=bpar),
        species=tuple(species),
        metadata={
            "schema": "genejax.refactor.runtime.adapters.jax_execution.state.v1",
            "state_kind": "jax_execution_roundtrip",
            "state_topology": "toroidal",
            "n_phi": expected_n_phi,
            "distribution_axes": ("phi", "mesh", "vp", "mu"),
        },
    )


def replace_jax_fields(state: JaxState, *, phi, apar, bpar) -> JaxState:
    """Return ``state`` with field arrays replaced."""

    return state._replace(phi=phi, apar=apar, bpar=bpar)


def step_jax_first(
    state: SimulationState,
    host_context: StaticContext,
    static: JaxStaticContext,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
) -> tuple[SimulationState, dict[str, object]]:
    """Compatibility boundary: host state in/out, JAX runtime inside."""

    jax_state = to_jax_state(state, host_context)
    solver_state = make_solver_state(
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
    )
    out, typed_diagnostics = rk4_step(jax_state, static, solver_state)
    return from_jax_state(out, host_context), step_diagnostics_to_dict(typed_diagnostics)


def step_diagnostics_to_dict(value: JaxStepDiagnostics) -> dict[str, object]:
    """Convert one-step JAX diagnostics to a host dict for reports/JSON."""

    host = _host_diagnostics(value)
    stages = [
        {
            "stage": index + 1,
            "rhs_max_abs": host["stages"]["rhs_max_abs"][index],
            "field_solve": {
                "max_residual_norm": host["stages"]["field_solve"]["max_residual_norm"][index],
                "max_relative_residual": host["stages"]["field_solve"]["max_relative_residual"][index],
            },
            "ohms_law": {
                "max_residual_norm": host["stages"]["ohms_law"]["max_residual_norm"][index],
                "max_relative_residual": host["stages"]["ohms_law"]["max_relative_residual"][index],
            },
        }
        for index in range(len(host["stages"]["rhs_max_abs"]))
    ]
    return {
        "schema": "genejax.refactor.execution.jax.rk4_step.v3",
        "dt": host["dt"],
        "rhs_max_abs": host["rhs_max_abs"],
        "stages": stages,
        "final_field_solve": host["final_field_solve"],
    }


def scan_diagnostics_to_dict_list(value: JaxStepDiagnostics) -> list[dict[str, object]]:
    """Convert scan-stacked JAX diagnostics into a list of per-step host dicts."""

    host = _host_diagnostics(value)
    n_steps = len(host["rhs_max_abs"])
    out: list[dict[str, object]] = []
    for step_index in range(n_steps):
        stages = [
            {
                "stage": stage_index + 1,
                "rhs_max_abs": host["stages"]["rhs_max_abs"][step_index][stage_index],
                "field_solve": {
                    "max_residual_norm": host["stages"]["field_solve"]["max_residual_norm"][step_index][stage_index],
                    "max_relative_residual": host["stages"]["field_solve"]["max_relative_residual"][step_index][stage_index],
                },
                "ohms_law": {
                    "max_residual_norm": host["stages"]["ohms_law"]["max_residual_norm"][step_index][stage_index],
                    "max_relative_residual": host["stages"]["ohms_law"]["max_relative_residual"][step_index][stage_index],
                },
            }
            for stage_index in range(len(host["stages"]["rhs_max_abs"][step_index]))
        ]
        out.append(
            {
                "schema": "genejax.refactor.execution.jax.rk4_step.v3",
                "dt": host["dt"][step_index],
                "rhs_max_abs": host["rhs_max_abs"][step_index],
                "stages": stages,
                "final_field_solve": {
                    "max_residual_norm": host["final_field_solve"]["max_residual_norm"][step_index],
                    "max_relative_residual": host["final_field_solve"]["max_relative_residual"][step_index],
                },
            }
        )
    return out


def solve_diagnostics_to_dict(value: JaxSolveDiagnostics) -> dict[str, object]:
    """Convert solver diagnostics to a host dict for reports/JSON."""

    host = _host_diagnostics(value)
    return {
        "schema": "genejax.refactor.execution.jax.solve_fields.v2",
        **host,
    }


def _host_diagnostics(value):
    if hasattr(value, "_asdict"):
        return {key: _host_diagnostics(item) for key, item in value._asdict().items()}
    if isinstance(value, dict):
        return {key: _host_diagnostics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_host_diagnostics(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_host_diagnostics(item) for item in value)
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr
    return value


def _field_to_planes(value, jnp):
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"field array must be full toroidal with shape (n_phi, n_mesh); got {arr.shape}"
        )
    return jnp.asarray(arr, dtype=jnp.float64)


def _build_jax_initialization_arrays(host_context: StaticContext, jnp) -> dict[str, object]:
    fields = host_context.equilibrium.fields
    mesh_masks = host_context.metadata.get("mesh_masks", {})
    species = host_context.run.species
    profiles = []
    for item in species:
        if item.dist_initial_type not in {"maxw", "maxwellian"}:
            raise ValueError(f"unsupported initial distribution type: {item.dist_initial_type!r}")
        if not item.is_isotropic:
            raise ValueError("JAX initialization only supports isotropic Maxwellians")
        profiles.append(_profile_row(item.profile))

    abs_b = np.asarray(fields["absB"], dtype=np.float64)
    abs_b_max = float(np.max(abs_b))
    reference = host_context.equilibrium.reference
    normb_tor_times_r = np.asarray(fields["normb_tor"], dtype=np.float64) * np.asarray(
        host_context.equilibrium.mesh_plane.r,
        dtype=np.float64,
    )
    is_core = np.asarray(
        mesh_masks.get("is_core", np.ones(abs_b.shape, dtype=np.float64)),
        dtype=np.float64,
    )
    profile_rho = np.asarray(fields["rho"], dtype=np.float64)
    if int(host_context.run.mesh.equilibrium_type) == 3:
        profile_rho = np.where(is_core == 0.0, 1.0, profile_rho)

    return {
        "profile_params": jnp.asarray(profiles, dtype=jnp.float64),
        "profile_rho": jnp.asarray(profile_rho, dtype=jnp.float64),
        "raw_rho": jnp.asarray(fields["rho"], dtype=jnp.float64),
        "psi": jnp.asarray(fields["psi"], dtype=jnp.float64),
        "psi_lo": jnp.asarray(
            float(reference.psi_axis / reference.psi_dump_norm_fac),
            dtype=jnp.float64,
        ),
        "psi_up": jnp.asarray(
            float(reference.psi_separatrix / reference.psi_dump_norm_fac),
            dtype=jnp.float64,
        ),
        "normb_tor_times_r": jnp.asarray(normb_tor_times_r, dtype=jnp.float64),
        "abs_b_max": jnp.asarray(abs_b_max, dtype=jnp.float64),
        "is_core": jnp.asarray(is_core, dtype=jnp.float64),
        "rho_over_l": jnp.asarray(
            float(host_context.run.normalization.rho_ref) / float(host_context.run.normalization.l_ref),
            dtype=jnp.float64,
        ),
    }


def _profile_row(profile) -> list[float]:
    if profile is None:
        return [
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
        ]
    density_type = 0.0 if profile.density_type == "uniform" else 1.0
    temperature_type = 0.0 if profile.temperature_type == "uniform" else 1.0
    if profile.density_type not in {"uniform", "sine"}:
        raise ValueError(f"unsupported density profile type: {profile.density_type!r}")
    if profile.temperature_type not in {"uniform", "sine"}:
        raise ValueError(f"unsupported temperature profile type: {profile.temperature_type!r}")
    return [
        density_type,
        float(profile.density),
        float(profile.density_sine.rho_min),
        float(profile.density_sine.rho_max),
        float(profile.density_sine.amp_min),
        float(profile.density_sine.amp_max),
        temperature_type,
        float(profile.temperature),
        float(profile.temperature_sine.rho_min),
        float(profile.temperature_sine.rho_max),
        float(profile.temperature_sine.amp_min),
        float(profile.temperature_sine.amp_max),
    ]
