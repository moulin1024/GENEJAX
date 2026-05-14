"""High-level RK4 stepping for the Python/JAX Vlasov path.

This module starts from a device-runtime restart file produced by
``vlasov.initialization.core --device-runtime --write/--output``. Loading the
restart reconstructs the state and field-line mapping on the active JAX backend,
so CPU/GPU selection is controlled by the normal JAX environment.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

from vlasov.initialization import DeviceVlasovInitialization, VlasovInitialization, load_config, load_device_restart_h5
from vlasov.timestep.boundary import apply_boundary_conditions
from vlasov.timestep.dynamic import compute_dynamic_rhs, compute_ohms_law_moments
from vlasov.timestep.field_eq import (
    CpuFieldEquationSolver,
    build_quasineutrality_system,
    solve_b_parallel,
    stabilize_charge_density_rhie_chow,
)
from vlasov.timestep.moments import compute_ampere_rhs, compute_b_parallel_rhs, compute_density_and_charge
from vlasov.timestep.mms import (
    CircularMmsConfig,
    circular_exact_state,
    circular_field_equation_sources,
    circular_source_corrected_rhs,
)
from vlasov.timestep.static_rhs import compute_full_genex_static_rhs, recompute_moments

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class FieldSolveConfig:
    enabled: bool = True
    coefficient: float = 1.0
    lambda_value: float = 0.0
    boundary: str = "dirichlet-zero"
    immersed_dirichlet_alpha: float = 0.5
    solver: str = "pyamg-fgmres"
    amg: str = "smoothed_aggregation"
    tol: float = 1.0e-10
    maxiter: int = 200
    restart: int = 30
    rhie_chow_enabled: bool = False
    rhie_chow_epsilon: float = 0.02
    rhie_chow_passes: int = 1


@dataclass(frozen=True)
class BoundaryConditionConfig:
    type: str = "genex-dirichlet"


@dataclass(frozen=True)
class TimeSteppingConfig:
    n_steps: int = 1
    output_h5: Path = Path("vlasov_timestep_state.h5")
    field_solve: FieldSolveConfig = field(default_factory=FieldSolveConfig)
    boundary_condition: BoundaryConditionConfig = field(default_factory=BoundaryConditionConfig)
    mms: CircularMmsConfig = field(default_factory=CircularMmsConfig)


@dataclass
class JaxState:
    distribution: jax.Array
    density: jax.Array
    temperature: jax.Array
    electrostatic_potential: jax.Array
    parallel_vector_potential: jax.Array
    parallel_magnetic_perturbation: jax.Array
    parallel_electric_field: jax.Array


@dataclass(frozen=True)
class RuntimeContext:
    mapping: jsparse.BCOO
    mapping_positive1: jsparse.BCOO | None
    mapping_positive2: jsparse.BCOO | None
    mapping_negative1: jsparse.BCOO | None
    mapping_negative2: jsparse.BCOO | None
    mapping_compute_positive1: jsparse.BCOO | None
    mapping_compute_positive2: jsparse.BCOO | None
    mapping_compute_negative1: jsparse.BCOO | None
    mapping_compute_negative2: jsparse.BCOO | None
    fieldline_length_positive1: jax.Array | None
    fieldline_length_positive2: jax.Array | None
    fieldline_length_negative1: jax.Array | None
    fieldline_length_negative2: jax.Array | None
    active_points: jax.Array
    compute_points: jax.Array
    non_compute_points: jax.Array
    boundary_points: jax.Array
    ghost_points: jax.Array
    vp: jax.Array
    mu: jax.Array
    charges: jax.Array
    dphi: float
    boundary_condition_type: str


@dataclass
class StepDiagnostics:
    step: int
    time: float
    dt: float
    distribution_l2: float
    density_min: float
    density_max: float
    field_solve_time_s: float


def _timestep_dt(init: DeviceVlasovInitialization | VlasovInitialization) -> float:
    return float(init.config.timestep.dt if isinstance(init, DeviceVlasovInitialization) else init.timestep.dt)


def _mapping_dphi(init: DeviceVlasovInitialization | VlasovInitialization, n_phi: int) -> float:
    metadata = init.fieldline_mapping_metadata if isinstance(init, DeviceVlasovInitialization) else (
        init.fieldline_mapping.metadata if init.fieldline_mapping is not None else {}
    )
    value = metadata.get("dphi")
    if value is not None:
        return float(value)
    return float(2.0 * np.pi / n_phi)


def _slice_bcoo_rows(mapping: jsparse.BCOO | None, rows: np.ndarray) -> jsparse.BCOO | None:
    """Return mapping[rows, :] as a BCOO with compact row numbering."""

    if mapping is None:
        return None
    indices = np.asarray(jax.device_get(mapping.indices))
    data = np.asarray(jax.device_get(mapping.data))
    row_map = np.full((mapping.shape[0],), -1, dtype=np.int32)
    row_map[np.asarray(rows, dtype=np.int32)] = np.arange(rows.size, dtype=np.int32)
    compact_rows = row_map[indices[:, 0]]
    mask = compact_rows >= 0
    sliced_indices = np.column_stack((compact_rows[mask], indices[mask, 1])).astype(np.int32, copy=False)
    sliced_data = data[mask]
    return jsparse.BCOO(
        (jnp.asarray(sliced_data, dtype=jnp.float64), jnp.asarray(sliced_indices, dtype=jnp.int32)),
        shape=(int(rows.size), int(mapping.shape[1])),
    )


def _to_jax_state(init: DeviceVlasovInitialization | VlasovInitialization) -> JaxState:
    state = init.state if isinstance(init, DeviceVlasovInitialization) else init.timestep.state
    return JaxState(
        distribution=jnp.asarray(state.distribution),
        density=jnp.asarray(state.density),
        temperature=jnp.asarray(state.temperature),
        electrostatic_potential=jnp.asarray(state.electrostatic_potential),
        parallel_vector_potential=jnp.asarray(state.parallel_vector_potential),
        parallel_magnetic_perturbation=jnp.asarray(
            getattr(state, "parallel_magnetic_perturbation", jnp.zeros_like(state.electrostatic_potential))
        ),
        parallel_electric_field=jnp.asarray(
            getattr(state, "parallel_electric_field", jnp.zeros_like(state.electrostatic_potential))
        ),
    )


def _zero_like_state(state: JaxState) -> JaxState:
    return JaxState(
        distribution=jnp.zeros_like(state.distribution),
        density=jnp.zeros_like(state.density),
        temperature=jnp.zeros_like(state.temperature),
        electrostatic_potential=jnp.zeros_like(state.electrostatic_potential),
        parallel_vector_potential=jnp.zeros_like(state.parallel_vector_potential),
        parallel_magnetic_perturbation=jnp.zeros_like(state.parallel_magnetic_perturbation),
        parallel_electric_field=jnp.zeros_like(state.parallel_electric_field),
    )


def _state_add(a: JaxState, scale: float, b: JaxState) -> JaxState:
    return JaxState(
        distribution=a.distribution + scale * b.distribution,
        density=a.density + scale * b.density,
        temperature=a.temperature + scale * b.temperature,
        electrostatic_potential=a.electrostatic_potential + scale * b.electrostatic_potential,
        parallel_vector_potential=a.parallel_vector_potential + scale * b.parallel_vector_potential,
        parallel_magnetic_perturbation=a.parallel_magnetic_perturbation + scale * b.parallel_magnetic_perturbation,
        parallel_electric_field=a.parallel_electric_field + scale * b.parallel_electric_field,
    )


def _state_lin_comb(a_scale: float, a: JaxState, b_scale: float, b: JaxState) -> JaxState:
    return JaxState(
        distribution=a_scale * a.distribution + b_scale * b.distribution,
        density=a_scale * a.density + b_scale * b.density,
        temperature=a_scale * a.temperature + b_scale * b.temperature,
        electrostatic_potential=a_scale * a.electrostatic_potential + b_scale * b.electrostatic_potential,
        parallel_vector_potential=a_scale * a.parallel_vector_potential + b_scale * b.parallel_vector_potential,
        parallel_magnetic_perturbation=(
            a_scale * a.parallel_magnetic_perturbation + b_scale * b.parallel_magnetic_perturbation
        ),
        parallel_electric_field=a_scale * a.parallel_electric_field + b_scale * b.parallel_electric_field,
    )


def build_runtime_context(
    init: DeviceVlasovInitialization | VlasovInitialization,
    boundary_condition: BoundaryConditionConfig | None = None,
) -> RuntimeContext:
    if isinstance(init, DeviceVlasovInitialization):
        if init.mapping_bcoo is None:
            raise ValueError("time stepping requires a device-runtime BCOO field-line mapping")
        mapping = init.mapping_bcoo
        mapping_positive1 = init.mapping_positive1 if init.mapping_positive1 is not None else mapping
        mapping_positive2 = init.mapping_positive2
        mapping_negative1 = init.mapping_negative1
        mapping_negative2 = init.mapping_negative2
        fieldline_length_positive1 = init.fieldline_length_positive1
        fieldline_length_positive2 = init.fieldline_length_positive2
        fieldline_length_negative1 = init.fieldline_length_negative1
        fieldline_length_negative2 = init.fieldline_length_negative2
        active_points = init.active_points if init.active_points is not None else jnp.asarray(init.mesh.active_points, dtype=jnp.int32)
        boundary_points = init.boundary_points if init.boundary_points is not None else jnp.asarray(init.mesh.boundary_points, dtype=jnp.int32)
        ghost_points = init.ghost_points if init.ghost_points is not None else jnp.asarray(init.mesh.ghost_points, dtype=jnp.int32)
        vp = init.vp if init.vp is not None else jnp.asarray(init.velocity_grid.vp, dtype=jnp.float64)
        mu = init.mu if init.mu is not None else jnp.asarray(init.velocity_grid.mu, dtype=jnp.float64)
    else:
        if init.fieldline_mapping is None:
            raise ValueError("time stepping requires a field-line mapping")
        coo = init.fieldline_mapping.matrix.tocoo()
        indices = jnp.column_stack((jnp.asarray(coo.row, dtype=jnp.int32), jnp.asarray(coo.col, dtype=jnp.int32)))
        mapping = jsparse.BCOO((jnp.asarray(coo.data, dtype=jnp.float64), indices), shape=init.fieldline_mapping.matrix.shape)
        mapping_positive1 = mapping
        mapping_positive2 = None
        mapping_negative1 = None
        mapping_negative2 = None
        fieldline_length_positive1 = None
        fieldline_length_positive2 = None
        fieldline_length_negative1 = None
        fieldline_length_negative2 = None
        active_points = jnp.asarray(init.mesh.active_points, dtype=jnp.int32)
        boundary_points = jnp.asarray(init.mesh.boundary_points, dtype=jnp.int32)
        ghost_points = jnp.asarray(init.mesh.ghost_points, dtype=jnp.int32)
        vp = jnp.asarray(init.velocity_grid.vp, dtype=jnp.float64)
        mu = jnp.asarray(init.velocity_grid.mu, dtype=jnp.float64)
    n_phi = int(init.phi_grid.phi.size)
    boundary_type = "genex-dirichlet" if boundary_condition is None else str(boundary_condition.type)
    if boundary_type not in ("genex-dirichlet", "sheath", "ghost-zero"):
        raise ValueError("boundary_condition.type must be 'genex-dirichlet', 'sheath', or 'ghost-zero'")
    compute_points = np.asarray(init.mesh.inner_points, dtype=np.int32)
    active_points_np = np.asarray(init.mesh.active_points, dtype=np.int32)
    active_to_row_np = np.full((init.mesh.n_points,), -1, dtype=np.int32)
    active_to_row_np[active_points_np] = np.arange(active_points_np.size, dtype=np.int32)
    compute_rows_np = active_to_row_np[compute_points]
    if np.any(compute_rows_np < 0):
        raise ValueError("all compute points must be included in active_points")
    non_compute_points = np.concatenate(
        (
            np.asarray(init.mesh.boundary_points, dtype=np.int32),
            np.asarray(init.mesh.ghost_points, dtype=np.int32),
        )
    )
    return RuntimeContext(
        mapping=mapping,
        mapping_positive1=mapping_positive1,
        mapping_positive2=mapping_positive2,
        mapping_negative1=mapping_negative1,
        mapping_negative2=mapping_negative2,
        mapping_compute_positive1=_slice_bcoo_rows(mapping_positive1, compute_rows_np),
        mapping_compute_positive2=_slice_bcoo_rows(mapping_positive2, compute_rows_np),
        mapping_compute_negative1=_slice_bcoo_rows(mapping_negative1, compute_rows_np),
        mapping_compute_negative2=_slice_bcoo_rows(mapping_negative2, compute_rows_np),
        fieldline_length_positive1=fieldline_length_positive1,
        fieldline_length_positive2=fieldline_length_positive2,
        fieldline_length_negative1=fieldline_length_negative1,
        fieldline_length_negative2=fieldline_length_negative2,
        active_points=active_points,
        compute_points=jnp.asarray(compute_points, dtype=jnp.int32),
        non_compute_points=jnp.asarray(non_compute_points, dtype=jnp.int32),
        boundary_points=boundary_points,
        ghost_points=ghost_points,
        vp=vp,
        mu=mu,
        charges=jnp.asarray([species.charge for species in init.config.species], dtype=jnp.float64),
        dphi=_mapping_dphi(init, n_phi),
        boundary_condition_type=boundary_type,
    )


def step_evolve_jax(
    init: DeviceVlasovInitialization | VlasovInitialization,
    state: JaxState,
    context: RuntimeContext,
    solver: CpuFieldEquationSolver,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    t: float = 0.0,
) -> JaxState:
    mms = getattr(solver, "mms", CircularMmsConfig())
    exact_state = None
    exact_static = None
    static_rhs = compute_full_genex_static_rhs(
        init=init,
        state=state,
        context=context,
        state_factory=JaxState,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )
    if init.config.static_rhs.with_em_flutter:
        lambda_ohms, b_ohms = compute_ohms_law_moments(
            distribution=state.distribution,
            static_rhs_distribution=static_rhs.distribution,
            mesh=init.mesh,
            config=init.config,
            context=context,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        )
        if mms.enabled:
            exact_state = circular_exact_state(init, JaxState, mms, t, vp_weights, mu_weights)
            exact_static = compute_full_genex_static_rhs(
                init=init,
                state=exact_state,
                context=context,
                state_factory=JaxState,
                vp_weights=vp_weights,
                mu_weights=mu_weights,
            )
            exact_lambda_ohms, _ = compute_ohms_law_moments(
                distribution=exact_state.distribution,
                static_rhs_distribution=exact_static.distribution,
                mesh=init.mesh,
                config=init.config,
                context=context,
                vp_weights=vp_weights,
                mu_weights=mu_weights,
            )
            sources = circular_field_equation_sources(
                init=init,
                context=context,
                cfg=mms,
                t=t,
                qn_co=jnp.zeros_like(state.electrostatic_potential),
                qn_xi=np.zeros(init.mesh.inner_points.size, dtype=np.float64),
                qn_lambda=np.zeros(init.mesh.inner_points.size, dtype=np.float64),
                ohms_lambda=exact_lambda_ohms,
            )
            ohms = solver.solve_manufactured_ohms_law(
                np.asarray(lambda_ohms),
                np.asarray(exact_state.parallel_electric_field),
                np.asarray(sources.ohms_law),
                init,
            )
        else:
            ohms = solver.solve_ohms_law(np.asarray(lambda_ohms), np.asarray(b_ohms), init)
        dynamic_distribution = compute_dynamic_rhs(
            distribution=state.distribution,
            e_parallel=jnp.asarray(ohms.parallel_electric_field),
            config=init.config,
            context=context,
        )
        rhs_distribution = static_rhs.distribution + dynamic_distribution
        rhs_density, rhs_temperature = recompute_moments(rhs_distribution, mu_weights, vp_weights)
        raw_rhs = JaxState(
            distribution=rhs_distribution,
            density=rhs_density,
            temperature=rhs_temperature,
            electrostatic_potential=static_rhs.electrostatic_potential,
            parallel_vector_potential=static_rhs.parallel_vector_potential,
            parallel_magnetic_perturbation=static_rhs.parallel_magnetic_perturbation,
            parallel_electric_field=jnp.zeros_like(state.parallel_electric_field),
        )
    else:
        raw_rhs = static_rhs

    if not (mms.enabled and mms.source_distribution):
        return raw_rhs
    if exact_state is None:
        exact_state = circular_exact_state(init, JaxState, mms, t, vp_weights, mu_weights)
    if exact_static is None:
        exact_static = compute_full_genex_static_rhs(
            init=init,
            state=exact_state,
            context=context,
            state_factory=JaxState,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        )
    if init.config.static_rhs.with_em_flutter:
        exact_dynamic_distribution = compute_dynamic_rhs(
            distribution=exact_state.distribution,
            e_parallel=exact_state.parallel_electric_field,
            config=init.config,
            context=context,
        )
        exact_distribution_rhs = exact_static.distribution + exact_dynamic_distribution
        exact_rhs_density, exact_rhs_temperature = recompute_moments(exact_distribution_rhs, mu_weights, vp_weights)
        exact_rhs = JaxState(
            distribution=exact_distribution_rhs,
            density=exact_rhs_density,
            temperature=exact_rhs_temperature,
            electrostatic_potential=exact_static.electrostatic_potential,
            parallel_vector_potential=exact_static.parallel_vector_potential,
            parallel_magnetic_perturbation=exact_static.parallel_magnetic_perturbation,
            parallel_electric_field=jnp.zeros_like(exact_state.parallel_electric_field),
        )
    else:
        exact_rhs = exact_static
    return circular_source_corrected_rhs(
        init=init,
        state=state,
        raw_rhs=raw_rhs,
        exact_rhs=exact_rhs,
        state_factory=JaxState,
        cfg=mms,
        t=t,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )


def _velocity_weights(init: DeviceVlasovInitialization | VlasovInitialization) -> tuple[jax.Array, jax.Array]:
    vp_weights = (
        init.vp_weights
        if isinstance(init, DeviceVlasovInitialization) and init.vp_weights is not None
        else jnp.asarray(init.velocity_grid.vp_weights)
    )
    mu_weights = (
        init.mu_weights
        if isinstance(init, DeviceVlasovInitialization) and init.mu_weights is not None
        else jnp.asarray(init.velocity_grid.mu_weights)
    )
    return vp_weights, mu_weights


def solve_fields(
    init: DeviceVlasovInitialization | VlasovInitialization,
    state: JaxState,
    context: RuntimeContext,
    solver: CpuFieldEquationSolver,
) -> tuple[JaxState, float]:
    vp_weights, mu_weights = _velocity_weights(init)
    mms = getattr(solver, "mms", CircularMmsConfig())
    exact_state = None
    if mms.enabled:
        exact_state = circular_exact_state(
            init,
            JaxState,
            mms,
            getattr(solver, "current_time", 0.0),
            vp_weights,
            mu_weights,
        )
    density, charge_density = compute_density_and_charge(
        distribution=state.distribution,
        mesh=init.mesh,
        config=init.config,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )
    if solver.config.rhie_chow_enabled:
        charge_density = stabilize_charge_density_rhie_chow(
            charge_density,
            mesh=init.mesh,
            compute_points=context.compute_points,
            epsilon=solver.config.rhie_chow_epsilon,
            passes=solver.config.rhie_chow_passes,
        )
    qn = build_quasineutrality_system(
        distribution=state.distribution,
        charge_density=charge_density,
        mesh=init.mesh,
        config=init.config,
        paccx_mesh=solver.mesh,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )
    qn_source = qn
    if mms.enabled and not mms.force_fields_exact:
        qn_source = build_quasineutrality_system(
            distribution=exact_state.distribution,
            charge_density=jnp.zeros_like(charge_density),
            mesh=init.mesh,
            config=init.config,
            paccx_mesh=solver.mesh,
            context=context,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        )
    mms_sources = None
    if mms.enabled and not mms.force_fields_exact:
        mms_sources = circular_field_equation_sources(
            init=init,
            context=context,
            cfg=mms,
            t=getattr(solver, "current_time", 0.0),
            qn_co=qn_source.co,
            qn_xi=qn_source.xi,
            qn_lambda=qn_source.lambda_,
        )
        result = solver.solve_manufactured_quasineutrality(
            np.asarray(exact_state.electrostatic_potential),
            source_by_phi=np.asarray(mms_sources.quasineutrality),
            co_by_phi=np.asarray(qn.co),
            xi=qn.xi,
            lambda_=qn.lambda_,
        )
    else:
        result = solver.solve(
            np.asarray(qn.rhs),
            co_by_phi=np.asarray(qn.co),
            xi=qn.xi,
            lambda_=qn.lambda_,
        )
    if init.config.static_rhs.with_em_flutter:
        if mms.enabled and not mms.force_fields_exact:
            if mms_sources is None:
                mms_sources = circular_field_equation_sources(
                    init=init,
                    context=context,
                    cfg=mms,
                    t=getattr(solver, "current_time", 0.0),
                    qn_co=qn_source.co,
                    qn_xi=qn_source.xi,
                    qn_lambda=qn_source.lambda_,
                )
            ampere = solver.solve_manufactured_ampere(
                np.asarray(exact_state.parallel_vector_potential),
                np.asarray(mms_sources.ampere),
            )
        else:
            ampere_rhs = compute_ampere_rhs(
                distribution=state.distribution,
                mesh=init.mesh,
                config=init.config,
                context=context,
                vp_weights=vp_weights,
                mu_weights=mu_weights,
            )
            ampere = solver.solve_ampere(np.asarray(ampere_rhs))
        apar = jnp.asarray(ampere.parallel_vector_potential)
        elapsed = result.elapsed_s + ampere.elapsed_s
    else:
        apar = state.parallel_vector_potential
        elapsed = result.elapsed_s
    if init.config.static_rhs.with_bpar:
        bpar = compute_b_parallel_rhs(
            distribution=state.distribution,
            mesh=init.mesh,
            config=init.config,
            context=context,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        )
        bpar = solve_b_parallel(bpar)
    else:
        bpar = jnp.zeros_like(state.parallel_magnetic_perturbation)
    if mms.enabled and mms.force_fields_exact:
        result_potential = exact_state.electrostatic_potential
        apar = exact_state.parallel_vector_potential
        bpar = exact_state.parallel_magnetic_perturbation
        epar_out = exact_state.parallel_electric_field
    else:
        result_potential = jnp.asarray(result.potential)
        epar_out = state.parallel_electric_field
    return JaxState(
        distribution=state.distribution,
        density=density,
        temperature=state.temperature,
        electrostatic_potential=result_potential,
        parallel_vector_potential=apar,
        parallel_magnetic_perturbation=bpar,
        parallel_electric_field=epar_out,
    ), elapsed


def _apply_mms_boundary_values(state: JaxState, exact: JaxState, context: RuntimeContext) -> JaxState:
    """Inject time-dependent MMS values on Vlasov and field boundaries."""

    state_out = state
    boundary_distribution_points = jnp.concatenate((context.boundary_points, context.ghost_points))
    if int(boundary_distribution_points.size):
        points = boundary_distribution_points
        state_out = JaxState(
            distribution=state_out.distribution.at[:, :, points, :, :].set(exact.distribution[:, :, points, :, :]),
            density=state_out.density.at[:, :, points].set(exact.density[:, :, points]),
            temperature=state_out.temperature.at[:, :, points].set(exact.temperature[:, :, points]),
            electrostatic_potential=state_out.electrostatic_potential,
            parallel_vector_potential=state_out.parallel_vector_potential,
            parallel_magnetic_perturbation=state_out.parallel_magnetic_perturbation,
            parallel_electric_field=state_out.parallel_electric_field,
        )
    if int(context.non_compute_points.size):
        points = context.non_compute_points
        state_out = JaxState(
            distribution=state_out.distribution,
            density=state_out.density,
            temperature=state_out.temperature,
            electrostatic_potential=state_out.electrostatic_potential.at[:, points].set(
                exact.electrostatic_potential[:, points]
            ),
            parallel_vector_potential=state_out.parallel_vector_potential.at[:, points].set(
                exact.parallel_vector_potential[:, points]
            ),
            parallel_magnetic_perturbation=state_out.parallel_magnetic_perturbation.at[:, points].set(
                exact.parallel_magnetic_perturbation[:, points]
            ),
            parallel_electric_field=state_out.parallel_electric_field.at[:, points].set(
                exact.parallel_electric_field[:, points]
            ),
        )
    return state_out


def step_finish(
    state: JaxState,
    initial: JaxState,
    context: RuntimeContext,
    solver: CpuFieldEquationSolver,
    init: DeviceVlasovInitialization | VlasovInitialization,
    t: float = 0.0,
) -> tuple[JaxState, float]:
    setattr(solver, "current_time", float(t))
    mms = getattr(solver, "mms", CircularMmsConfig())
    boundary_reference = initial
    mms_exact = None
    if mms.enabled:
        vp_weights, mu_weights = _velocity_weights(init)
        mms_exact = circular_exact_state(init, JaxState, mms, t, vp_weights, mu_weights)
        boundary_reference = mms_exact
    state = apply_boundary_conditions(state, boundary_reference, context)
    if mms_exact is not None:
        state = _apply_mms_boundary_values(state, mms_exact, context)
    state, elapsed = solve_fields(init, state, context, solver)
    state = apply_boundary_conditions(state, boundary_reference, context)
    if mms_exact is not None:
        state = _apply_mms_boundary_values(state, mms_exact, context)
    return state, elapsed


def rk4_step(
    state: JaxState,
    init: DeviceVlasovInitialization | VlasovInitialization,
    context: RuntimeContext,
    solver: CpuFieldEquationSolver,
    t: float = 0.0,
) -> tuple[JaxState, float]:
    solver.clear_timestep_preconditioners()
    dt = _timestep_dt(init)
    vp_weights, mu_weights = _velocity_weights(init)
    initial = state

    k1 = step_evolve_jax(init, initial, context, solver, vp_weights, mu_weights, t=t)
    state_out = _state_add(initial, dt / 6.0, k1)

    inc = _state_lin_comb(1.0, initial, 0.5 * dt, k1)
    inc, _ = step_finish(inc, initial, context, solver, init, t=t + 0.5 * dt)
    k2 = step_evolve_jax(init, inc, context, solver, vp_weights, mu_weights, t=t + 0.5 * dt)
    state_out = _state_add(state_out, dt / 3.0, k2)

    inc = _state_lin_comb(1.0, initial, 0.5 * dt, k2)
    inc, _ = step_finish(inc, initial, context, solver, init, t=t + 0.5 * dt)
    k3 = step_evolve_jax(init, inc, context, solver, vp_weights, mu_weights, t=t + 0.5 * dt)
    state_out = _state_add(state_out, dt / 3.0, k3)

    inc = _state_lin_comb(1.0, initial, dt, k3)
    inc, _ = step_finish(inc, initial, context, solver, init, t=t + dt)
    k4 = step_evolve_jax(init, inc, context, solver, vp_weights, mu_weights, t=t + dt)
    state_out = _state_add(state_out, dt / 6.0, k4)

    state_out, field_time = step_finish(state_out, initial, context, solver, init, t=t + dt)
    return state_out, field_time


def write_state_h5(path: Path, init: DeviceVlasovInitialization | VlasovInitialization, state: JaxState, diagnostics: list[StepDiagnostics]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.vlasov.timestep_state.v1"
        h5.attrs["backend"] = jax.default_backend()
        h5.attrs["equilibrium_domain"] = str(init.mesh.path)
        h5.attrs["restart_backend"] = "device-runtime" if isinstance(init, DeviceVlasovInitialization) else "host-initialization"
        if isinstance(init, DeviceVlasovInitialization) and init.fieldline_mapping_metadata:
            h5.create_dataset("fieldline_mapping_metadata_json", data=json.dumps(init.fieldline_mapping_metadata, indent=2, sort_keys=True))
        h5.create_dataset("distribution", data=np.asarray(state.distribution), compression="gzip")
        h5.create_dataset("density", data=np.asarray(state.density), compression="gzip")
        h5.create_dataset("temperature", data=np.asarray(state.temperature), compression="gzip")
        h5.create_dataset("electrostatic_potential", data=np.asarray(state.electrostatic_potential), compression="gzip")
        h5.create_dataset("parallel_vector_potential", data=np.asarray(state.parallel_vector_potential), compression="gzip")
        h5.create_dataset("parallel_magnetic_perturbation", data=np.asarray(state.parallel_magnetic_perturbation), compression="gzip")
        h5.create_dataset("parallel_electric_field", data=np.asarray(state.parallel_electric_field), compression="gzip")
        h5.create_dataset("diagnostics_json", data=json.dumps([diag.__dict__ for diag in diagnostics], indent=2))


def run(init: DeviceVlasovInitialization | VlasovInitialization, config: TimeSteppingConfig) -> tuple[JaxState, list[StepDiagnostics]]:
    state = _to_jax_state(init)
    initial = state
    context = build_runtime_context(init, config.boundary_condition)
    solver = CpuFieldEquationSolver(init, config.field_solve)
    solver.mms = config.mms
    if config.mms.enabled:
        vp_weights, mu_weights = _velocity_weights(init)
        state = circular_exact_state(init, JaxState, config.mms, 0.0, vp_weights, mu_weights)
        initial = state
    state, field_time = step_finish(state, initial, context, solver, init, t=0.0)
    diagnostics: list[StepDiagnostics] = [
        _diagnostics(0, 0.0, _timestep_dt(init), state, field_time),
    ]
    for step in range(1, int(config.n_steps) + 1):
        state, field_time = rk4_step(state, init, context, solver, t=(step - 1) * _timestep_dt(init))
        diagnostics.append(_diagnostics(step, step * _timestep_dt(init), _timestep_dt(init), state, field_time))
    return state, diagnostics


def _diagnostics(step: int, t: float, dt: float, state: JaxState, field_solve_time_s: float) -> StepDiagnostics:
    density = np.asarray(state.density)
    distribution = np.asarray(state.distribution)
    return StepDiagnostics(
        step=int(step),
        time=float(t),
        dt=float(dt),
        distribution_l2=float(np.linalg.norm(distribution.ravel())),
        density_min=float(np.min(density)),
        density_max=float(np.max(density)),
        field_solve_time_s=float(field_solve_time_s),
    )


def _load_timestep_config(raw: dict[str, Any], *, base: Path) -> TimeSteppingConfig:
    section = raw.get("time_stepping", {})
    field_section = section.get("field_solve", {})
    rhie_chow_section = field_section.get("rhie_chow", {})
    mms_section = section.get("mms", {})
    boundary_section = section.get("boundary_condition", {})
    output = Path(section.get("output_h5", "vlasov_timestep_state.h5"))
    if not output.is_absolute():
        output = base / output
    return TimeSteppingConfig(
        n_steps=int(section.get("n_steps", 1)),
        output_h5=output,
        field_solve=FieldSolveConfig(
            enabled=bool(field_section.get("enabled", True)),
            coefficient=float(field_section.get("coefficient", 1.0)),
            lambda_value=float(field_section.get("lambda_value", 0.0)),
            boundary=str(field_section.get("boundary", "dirichlet-zero")),
            immersed_dirichlet_alpha=float(field_section.get("immersed_dirichlet_alpha", 0.5)),
            solver=str(field_section.get("solver", "pyamg-fgmres")),
            amg=str(field_section.get("amg", "smoothed_aggregation")),
            tol=float(field_section.get("tol", 1.0e-10)),
            maxiter=int(field_section.get("maxiter", 200)),
            restart=int(field_section.get("restart", 30)),
            rhie_chow_enabled=bool(rhie_chow_section.get("enabled", False)),
            rhie_chow_epsilon=float(rhie_chow_section.get("epsilon", 0.02)),
            rhie_chow_passes=int(rhie_chow_section.get("passes", 1)),
        ),
        boundary_condition=BoundaryConditionConfig(
            type=str(boundary_section.get("type", section.get("boundary", "genex-dirichlet"))),
        ),
        mms=CircularMmsConfig(
            enabled=bool(mms_section.get("enabled", False)),
            geometry=str(mms_section.get("geometry", "circular")),
            r0=float(mms_section.get("r0", 1.0)),
            rhomin=float(mms_section.get("rhomin", 0.175)),
            rhomax=float(mms_section.get("rhomax", 0.375)),
            q=float(mms_section.get("q", 1.0)),
            nrad=int(mms_section.get("nrad", 1)),
            npol=int(mms_section.get("npol", 1)),
            ntor=int(mms_section.get("ntor", 1)),
            omega=float(mms_section.get("omega", 1.0)),
            phi_amp=float(mms_section.get("phi_amp", 1.0)),
            apar_amp=float(mms_section.get("apar_amp", 0.35)),
            bpar_amp=float(mms_section.get("bpar_amp", 0.1)),
            apar_phase=float(mms_section.get("apar_phase", 0.35)),
            phi_phase=float(mms_section.get("phi_phase", 0.0)),
            bpar_phase=float(mms_section.get("bpar_phase", 0.7)),
            m_pol=int(mms_section.get("m_pol", 2)),
            n_tor=int(mms_section.get("n_tor", 1)),
            ballooning_amp=float(mms_section.get("ballooning_amp", 0.45)),
            ballooning_theta0=float(mms_section.get("ballooning_theta0", 0.0)),
            harmonic_amp=float(mms_section.get("harmonic_amp", 0.25)),
            harmonic_phase=float(mms_section.get("harmonic_phase", 0.6)),
            flow_amp=float(mms_section.get("flow_amp", 0.01)),
            temp_amp=float(mms_section.get("temp_amp", 0.05)),
            force_fields_exact=bool(mms_section.get("force_fields_exact", True)),
            source_distribution=bool(mms_section.get("source_distribution", True)),
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("vlasov/config.example.json"))
    parser.add_argument("--restart", type=Path, default=None, help="Device-runtime restart HDF5 to load.")
    parser.add_argument("--output", type=Path, default=None, help="Diagnostic timestep HDF5 path; implies --write-state.")
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--write-state", action="store_true", help="Write diagnostic timestep HDF5.")
    args = parser.parse_args(argv)

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    init_config = load_config(args.config)
    step_config = _load_timestep_config(raw, base=args.config.parent)
    if args.output is not None:
        step_config = TimeSteppingConfig(
            n_steps=step_config.n_steps,
            output_h5=args.output,
            field_solve=step_config.field_solve,
            boundary_condition=step_config.boundary_condition,
            mms=step_config.mms,
        )
    if args.n_steps is not None:
        step_config = TimeSteppingConfig(
            n_steps=args.n_steps,
            output_h5=step_config.output_h5,
            field_solve=step_config.field_solve,
            boundary_condition=step_config.boundary_condition,
            mms=step_config.mms,
        )

    restart_path = args.restart or init_config.output_h5
    if not restart_path.is_absolute() and not restart_path.exists():
        restart_path = args.config.parent / restart_path
    init = load_device_restart_h5(restart_path, init_config)
    state, diagnostics = run(init, step_config)
    write_state = args.write_state or args.output is not None
    if write_state:
        write_state_h5(step_config.output_h5, init, state, diagnostics)
    print(
        json.dumps(
            {
                "backend": jax.default_backend(),
                "devices": [str(device) for device in jax.devices()],
                "restart": str(restart_path),
                "output": str(step_config.output_h5) if write_state else None,
                "n_steps": int(step_config.n_steps),
                "diagnostics": [d.__dict__ for d in diagnostics],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
