"""Build JAX static runtime contexts from host runtime contexts."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

from genejax.jax.integrator import make_solver_state, rk4_step
from genejax.jax.operators import field_inputs_kernel, ohms_inputs_kernel
from genejax.jax.collision_operator import collision_cache
from genejax.jax.static_operator import static_operator_cache
from genejax.jax.types import (
    JaxRuntimeConfig,
    JaxSolveDiagnostics,
    JaxState,
    JaxStaticContext,
    JaxStepDiagnostics,
)
from genejax.numerics.field_linear_solves.csr_assembly import BND_TYPE_DIRICHLET_ZERO, BND_TYPE_NEUMANN
from genejax.numerics.field_linear_solves.template import assembly_template
from genejax.io.state import FieldState, SimulationState, SpeciesState, StaticContext
from .config import configure_jax
from .field_cache import build_host_static_gmg_caches, build_jax_field_solver_arrays
from .initialization import build_jax_initialization_arrays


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
    )
    if n_phi is None:
        n_phi = int(host_context.run.mesh.n_points_phi)
    field_solver_arrays = build_jax_field_solver_arrays(host_context, jnp)
    field_solver_arrays.update(build_host_static_gmg_caches(host_context, field_solver_arrays, jnp))
    _attach_structured_metadata_to_mesh_arrays(
        field_solver_arrays,
        field_input_arrays,
        ohms_arrays,
        coll_cache["arrays"],
        static_cache["arrays"],
    )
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
        static_toroidal_center_kernel=static_cache["toroidal_center_kernel"],
        static_toroidal_center_kernel_with_vp_terms=static_cache["toroidal_center_kernel_with_vp_terms"],
        collision_arrays=coll_cache["arrays"],
        collision_params=coll_cache["params"],
        collision_kernel=coll_cache["kernel"],
        field_inputs_kernel=jax.jit(field_inputs_kernel),
        field_input_arrays=field_input_arrays,
        field_solver_arrays=field_solver_arrays,
        initialization_arrays=build_jax_initialization_arrays(host_context, jnp),
        ohms_arrays=ohms_arrays,
        ohms_kernel=jax.jit(ohms_inputs_kernel),
        config=config,
    )
    return static_context


def _attach_structured_metadata_to_mesh_arrays(field_solver_arrays, *array_groups) -> None:
    levels = field_solver_arrays.get("gmg_hierarchy", ())
    if not levels or "structured" not in levels[0]:
        return
    structured = levels[0]["structured"]
    for arrays in array_groups:
        arrays["structured"] = structured
        arrays["structured_packed"] = _structured_packed_metadata(structured)


def _structured_packed_metadata(structured):
    return {
        "shape": jnp.asarray([int(structured["shape_i"]), int(structured["shape_j"])], dtype=jnp.int32),
        "offset": jnp.asarray([int(structured["i_min"]), int(structured["j_min"])], dtype=jnp.int32),
        "row_i": structured["local_i"],
        "row_j": structured["local_j"],
        "point_index0": structured["point_index0"],
    }
