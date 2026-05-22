"""Adapters between host audit objects and JAX-first runtime objects."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from refactor.backend.jax.initialization import build_initial_distribution_jax
from refactor.backend.jax.integrator import make_solver_state, rk4_step_jax
from refactor.backend.jax.operators import _field_inputs_kernel, _ohms_inputs_kernel
from refactor.backend.jax.collision_operator import _jax_collision_cache
from refactor.backend.jax.static_operator import _jax_static_operator_cache
from refactor.backend.jax.types import JaxRuntimeConfig, JaxState, JaxStaticContext
from refactor.numerics.field_linear_solves.template import assembly_template
from refactor.runtime.types import FieldState, SimulationState, SpeciesState, StaticContext


def configure_jax() -> None:
    """Enable the precision expected by GENEX/PARALLAX audits."""

    import jax

    if not jax.config.x64_enabled:
        jax.config.update("jax_enable_x64", True)


def build_jax_static_context(host_context: StaticContext, *, n_phi: int | None = None) -> JaxStaticContext:
    """Materialize JAX-side static arrays once from the host context."""

    configure_jax()
    import jax
    import jax.numpy as jnp
    from jax.experimental import sparse as jsparse

    n_mesh = int(host_context.equilibrium.mesh_plane.r.size)
    static_cache = _jax_static_operator_cache(host_context, n_mesh, jnp, jsparse)
    collision_cache = _jax_collision_cache(host_context, jnp)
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
    velocity_area = np.pi * vpw[:, None] * muw[None, :]
    field_velocity_weights = np.stack(
        (
            velocity_area,
            velocity_area * vp[:, None],
            velocity_area * vp[:, None] * vp[:, None],
            velocity_area * mu[None, :],
            velocity_area * vp[:, None] * mu[None, :],
        ),
        axis=0,
    )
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
        "field_velocity_weights": jnp.asarray(field_velocity_weights, dtype=jnp.float64),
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
        use_canonical_maxw=bool(host_context.run.initial_condition.use_canonical_maxw),
        equilibrium_type=int(host_context.run.mesh.equilibrium_type),
    )
    if n_phi is None:
        n_phi = 1
    return JaxStaticContext(
        n_phi=int(n_phi),
        species_names=species_names,
        arrays={},
        prefactors={},
        static_arrays=static_cache["arrays"],
        static_prefactors=static_cache["prefactors"],
        static_species_params=static_species_params,
        static_kernel=static_cache["stack_kernel"],
        static_kernel_with_vp_terms=static_cache["stack_kernel_with_vp_terms"],
        collision_arrays=collision_cache["arrays"],
        collision_params=collision_cache["params"],
        collision_kernel=collision_cache["kernel"],
        field_inputs_kernel=jax.jit(_field_inputs_kernel),
        field_input_arrays=field_input_arrays,
        field_solver_arrays=_build_jax_field_solver_arrays(host_context, jnp),
        initialization_arrays=_build_jax_initialization_arrays(host_context, jnp),
        ohms_arrays=ohms_arrays,
        ohms_kernel=jax.jit(_ohms_inputs_kernel),
        config=config,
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

    return {
        "n_points": int(mesh.n_points),
        "nnz": int(indptr[-1]),
        "spacing_f": jnp.asarray(float(mesh.spacing_f), dtype=jnp.float64),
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
        "ghost_positions": jnp.asarray(ghost_positions, dtype=jnp.int32),
    }


def to_jax_state(host_state: SimulationState, host_context: StaticContext) -> JaxState:
    """Stack host species/plane state into a JAX-first state."""

    configure_jax()
    import jax.numpy as jnp

    phi = _field_to_planes(host_state.fields.phi, jnp)
    apar = _field_to_planes(host_state.fields.apar, jnp)
    bpar = _field_to_planes(host_state.fields.bpar, jnp)
    by_name = {item.name: item.distribution for item in host_state.species}
    f_items = []
    for species in host_context.run.species:
        dist = np.asarray(by_name[species.name], dtype=np.float64)
        if dist.ndim == 3:
            dist = dist[None, :, :, :]
        elif dist.ndim != 4:
            raise ValueError(f"distribution for {species.name!r} has unsupported shape {dist.shape}")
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
    """Create an initialized JAX state directly on the JAX backend."""

    configure_jax()
    import jax.numpy as jnp

    n_mesh = int(host_context.equilibrium.mesh_plane.r.size)
    f = build_initial_distribution_jax(static)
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
    if f.shape[0] == 1:
        phi_out = phi[0]
        apar_out = apar[0]
        bpar_out = bpar[0]
    else:
        phi_out = phi
        apar_out = apar
        bpar_out = bpar
    species = []
    for index, item in enumerate(host_context.run.species):
        dist = f[:, index, :, :, :]
        if dist.shape[0] == 1:
            dist = dist[0]
        species.append(SpeciesState(name=item.name, distribution=dist))
    return SimulationState(
        time=float(np.asarray(jax_state.time)),
        step_index=int(np.asarray(jax_state.step_index)),
        fields=FieldState(phi=phi_out, apar=apar_out, bpar=bpar_out),
        species=tuple(species),
        metadata={
            "schema": "genejax.refactor.runtime.adapters.jax_backend.state.v1",
            "state_kind": "jax_backend_roundtrip",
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
    out, _, diagnostics = rk4_step_jax(jax_state, static, solver_state)
    return from_jax_state(out, host_context), diagnostics


def _field_to_planes(value, jnp):
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"field array has unsupported shape {arr.shape}")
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
