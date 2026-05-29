"""Adapters between backend-neutral model records and JAX backend records."""

from __future__ import annotations

from genejax.jax.types import JaxState, JaxStaticContext
from genejax.jax.types import JaxFieldInputs
from genejax.gyrokinetics.moments import CollisionMoments, MaxwellMoments, OhmLawMoments
from genejax.gyrokinetics.state import KineticDistribution, PlasmaFields, PlasmaState
from genejax.gyrokinetics.system import (
    FieldGeometry,
    Geometry,
    GyrokineticSystem,
    Numerics,
    SpeciesSet,
    VelocitySpace,
)
from genejax.numerics.velocity_space import make_velocity_quadrature


def plasma_from_jax_state(state: JaxState) -> PlasmaState:
    return PlasmaState(
        time=state.time,
        step_index=state.step_index,
        distribution=KineticDistribution(values=state.f),
        fields=PlasmaFields(
            electrostatic_potential=state.phi,
            parallel_vector_potential=state.apar,
            parallel_magnetic_perturbation=state.bpar,
        ),
    )


def plasma_to_jax_state(state: PlasmaState) -> JaxState:
    return JaxState(
        time=state.time,
        step_index=state.step_index,
        phi=state.electrostatic_potential,
        apar=state.parallel_vector_potential,
        bpar=state.parallel_magnetic_perturbation,
        f=state.distribution.values,
    )


def system_from_static(static: JaxStaticContext) -> GyrokineticSystem:
    """Wrap a JAX static context in backend-neutral model names."""

    return GyrokineticSystem(
        geometry=Geometry(
            fields=FieldGeometry(
                jacobian=static.field_input_arrays["jacobian"],
                magnetic_field_strength=static.field_input_arrays["abs_b"],
                curl_unit_b_y=static.field_input_arrays["curl_normb_y"],
                compute_mask=static.field_input_arrays["is_compute"],
            ),
            metrics=static.field_input_arrays | static.static_arrays,
            field_solver=static.field_solver_arrays,
            ohms_law=static.ohms_arrays,
        ),
        velocity_space=VelocitySpace(
            parallel_velocity=static.field_input_arrays["vp"],
            magnetic_moment=static.field_input_arrays["mu"],
            parallel_velocity_weights=static.field_input_arrays["vp_weights"],
            magnetic_moment_weights=static.field_input_arrays["mu_weights"],
            quadrature=make_velocity_quadrature(
                static.field_input_arrays["vp"],
                static.field_input_arrays["mu"],
                static.field_input_arrays["vp_weights"],
                static.field_input_arrays["mu_weights"],
            ),
        ),
        species=SpeciesSet(
            names=static.species_names,
            parameters=static.static_species_params,
        ),
        numerics=Numerics(
            timestep=static.config.dt,
            with_b_parallel=bool(static.config.with_bpar),
            collision_model=str(static.config.coll_type),
            use_canonical_maxwellian=bool(static.config.use_canonical_maxw),
            equilibrium_type=int(static.config.equilibrium_type),
        ),
        execution_static=static,
    )


def execution_static(system: GyrokineticSystem | JaxStaticContext) -> JaxStaticContext:
    """Return the executable JAX static context for a system-like object."""

    if isinstance(system, GyrokineticSystem):
        return system.execution_static
    return system


def maxwell_moments_from_backend(inputs: JaxFieldInputs) -> MaxwellMoments:
    """Translate backend field input buffers to Maxwell moment names."""

    return MaxwellMoments(
        quasineutrality_coefficient=inputs.co_qn,
        quasineutrality_rhs=inputs.b_qn,
        ampere_rhs=inputs.b_amps_law,
        parallel_magnetic_perturbation_rhs=inputs.b_bpar,
    )


def ohm_law_moments_from_backend(lambda_parallel, rhs, dfdvp=None) -> OhmLawMoments:
    """Translate backend Ohm-law buffers to physics moment names."""

    return OhmLawMoments(lambda_parallel=lambda_parallel, rhs=rhs, dfdvp=dfdvp)


def collision_moments_from_backend(values) -> CollisionMoments:
    """Translate backend BGK moment stack to model moment names."""

    return CollisionMoments(
        density=values[:, :, 0, :],
        parallel_flow=values[:, :, 1, :],
        temperature=values[:, :, 2, :],
    )


__all__ = [
    "execution_static",
    "collision_moments_from_backend",
    "maxwell_moments_from_backend",
    "ohm_law_moments_from_backend",
    "plasma_from_jax_state",
    "plasma_to_jax_state",
    "system_from_static",
]
