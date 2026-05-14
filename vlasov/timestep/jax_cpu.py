"""JAX CPU RK4 stepping for the Python Vlasov path."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse
from scipy import sparse
from scipy.sparse.linalg import spsolve

from paccx_py.equilibrium_adapter import equilibrium_mesh_as_paccx_mesh
from paccx_py.field_eq import BND_TYPE_DIRICHLET_ZERO, build_paccx_system

from vlasov.initialization import VlasovInitialization, initialize, load_config, write_initialization_h5

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class FieldSolveConfig:
    enabled: bool = True
    coefficient: float = 1.0
    lambda_value: float = 0.0
    boundary: str = "dirichlet-zero"


@dataclass(frozen=True)
class BoundaryConditionConfig:
    type: str = "genex-dirichlet"


@dataclass(frozen=True)
class TimeSteppingConfig:
    n_steps: int = 1
    output_h5: Path = Path("vlasov_timestep_state.h5")
    field_solve: FieldSolveConfig = FieldSolveConfig()
    boundary_condition: BoundaryConditionConfig = BoundaryConditionConfig()


@dataclass
class JaxState:
    distribution: jax.Array
    density: jax.Array
    temperature: jax.Array
    electrostatic_potential: jax.Array
    parallel_vector_potential: jax.Array


@dataclass(frozen=True)
class RuntimeContext:
    mapping: jsparse.BCOO
    active_points: jax.Array
    compute_points: jax.Array
    non_compute_points: jax.Array
    boundary_points: jax.Array
    ghost_points: jax.Array
    vp: jax.Array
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


def _mapping_dphi(init: VlasovInitialization, n_phi: int) -> float:
    if init.fieldline_mapping is not None:
        value = init.fieldline_mapping.metadata.get("dphi")
        if value is not None:
            return float(value)
    return float(init.phi_grid.phi_max / n_phi) if hasattr(init.phi_grid, "phi_max") else float(2.0 * np.pi / n_phi)


def _to_jax_state(init: VlasovInitialization) -> JaxState:
    state = init.timestep.state
    return JaxState(
        distribution=jnp.asarray(state.distribution),
        density=jnp.asarray(state.density),
        temperature=jnp.asarray(state.temperature),
        electrostatic_potential=jnp.asarray(state.electrostatic_potential),
        parallel_vector_potential=jnp.asarray(state.parallel_vector_potential),
    )


def _zero_like_state(state: JaxState) -> JaxState:
    return JaxState(
        distribution=jnp.zeros_like(state.distribution),
        density=jnp.zeros_like(state.density),
        temperature=jnp.zeros_like(state.temperature),
        electrostatic_potential=jnp.zeros_like(state.electrostatic_potential),
        parallel_vector_potential=jnp.zeros_like(state.parallel_vector_potential),
    )


def _state_add(a: JaxState, scale: float, b: JaxState) -> JaxState:
    return JaxState(
        distribution=a.distribution + scale * b.distribution,
        density=a.density + scale * b.density,
        temperature=a.temperature + scale * b.temperature,
        electrostatic_potential=a.electrostatic_potential + scale * b.electrostatic_potential,
        parallel_vector_potential=a.parallel_vector_potential + scale * b.parallel_vector_potential,
    )


def _state_lin_comb(a_scale: float, a: JaxState, b_scale: float, b: JaxState) -> JaxState:
    return JaxState(
        distribution=a_scale * a.distribution + b_scale * b.distribution,
        density=a_scale * a.density + b_scale * b.density,
        temperature=a_scale * a.temperature + b_scale * b.temperature,
        electrostatic_potential=a_scale * a.electrostatic_potential + b_scale * b.electrostatic_potential,
        parallel_vector_potential=a_scale * a.parallel_vector_potential + b_scale * b.parallel_vector_potential,
    )


def _scipy_to_bcoo(matrix: sparse.csr_matrix) -> jsparse.BCOO:
    coo = matrix.tocoo()
    indices = jnp.column_stack((jnp.asarray(coo.row, dtype=jnp.int32), jnp.asarray(coo.col, dtype=jnp.int32)))
    return jsparse.BCOO((jnp.asarray(coo.data), indices), shape=matrix.shape)


def build_runtime_context(
    init: VlasovInitialization,
    boundary_condition: BoundaryConditionConfig | None = None,
) -> RuntimeContext:
    if init.fieldline_mapping is None:
        raise ValueError("time stepping requires a field-line mapping")
    n_phi = int(init.phi_grid.phi.size)
    boundary_type = "genex-dirichlet" if boundary_condition is None else str(boundary_condition.type)
    if boundary_type not in ("genex-dirichlet", "sheath", "ghost-zero"):
        raise ValueError("boundary_condition.type must be 'genex-dirichlet', 'sheath', or 'ghost-zero'")
    compute_points = np.asarray(init.mesh.inner_points, dtype=np.int32)
    non_compute_points = np.concatenate(
        (
            np.asarray(init.mesh.boundary_points, dtype=np.int32),
            np.asarray(init.mesh.ghost_points, dtype=np.int32),
        )
    )
    return RuntimeContext(
        mapping=_scipy_to_bcoo(init.fieldline_mapping.matrix.tocsr()),
        active_points=jnp.asarray(init.mesh.active_points, dtype=jnp.int32),
        compute_points=jnp.asarray(compute_points, dtype=jnp.int32),
        non_compute_points=jnp.asarray(non_compute_points, dtype=jnp.int32),
        boundary_points=jnp.asarray(init.mesh.boundary_points, dtype=jnp.int32),
        ghost_points=jnp.asarray(init.mesh.ghost_points, dtype=jnp.int32),
        vp=jnp.asarray(init.velocity_grid.vp, dtype=jnp.float64),
        charges=jnp.asarray([species.charge for species in init.config.species], dtype=jnp.float64),
        dphi=_mapping_dphi(init, n_phi),
        boundary_condition_type=boundary_type,
    )


def _apply_mapping_to_planes(active_distribution: jax.Array, mapping: jsparse.BCOO) -> jax.Array:
    n_species, n_phi, n_active, n_vp, n_mu = active_distribution.shape
    vectors = jnp.transpose(active_distribution, (2, 0, 1, 3, 4)).reshape(n_active, -1)
    mapped = mapping @ vectors
    return jnp.transpose(mapped.reshape(n_active, n_species, n_phi, n_vp, n_mu), (1, 2, 0, 3, 4))


@jax.jit
def recompute_moments(distribution: jax.Array, mu_weights: jax.Array, vp_weights: jax.Array) -> tuple[jax.Array, jax.Array]:
    weights = vp_weights[None, None, None, :, None] * mu_weights[None, None, None, None, :]
    density = jnp.sum(distribution * weights, axis=(3, 4))
    energy = jnp.sum(distribution * weights * (0.5 * distribution * 0.0 + 1.0), axis=(3, 4))
    temperature = jnp.where(density > 0.0, energy / jnp.maximum(density, 1.0e-300), 0.0)
    return density, temperature


def step_evolve_jax(state: JaxState, context: RuntimeContext, vp_weights: jax.Array, mu_weights: jax.Array) -> JaxState:
    active_distribution = jnp.take(state.distribution, context.active_points, axis=2)
    forward = _apply_mapping_to_planes(jnp.roll(active_distribution, shift=-1, axis=1), context.mapping)
    backward = _apply_mapping_to_planes(jnp.roll(active_distribution, shift=1, axis=1), context.mapping)
    parallel_derivative = (forward - backward) / (2.0 * context.dphi)
    rhs_active = -context.vp[None, None, None, :, None] * parallel_derivative
    rhs_distribution = jnp.zeros_like(state.distribution).at[:, :, context.active_points, :, :].set(rhs_active)
    rhs_density, rhs_temperature = recompute_moments(rhs_distribution, mu_weights, vp_weights)
    return JaxState(
        distribution=rhs_distribution,
        density=rhs_density,
        temperature=rhs_temperature,
        electrostatic_potential=jnp.zeros_like(state.electrostatic_potential),
        parallel_vector_potential=jnp.zeros_like(state.parallel_vector_potential),
    )


class PaccxFieldSolver:
    def __init__(self, init: VlasovInitialization, config: FieldSolveConfig) -> None:
        self.enabled = bool(config.enabled)
        self.config = config
        if config.boundary not in ("dirichlet-zero", "genex-dirichlet", "sheath"):
            raise ValueError("field_solve.boundary must be 'dirichlet-zero', 'genex-dirichlet', or 'sheath'")
        self.mesh = equilibrium_mesh_as_paccx_mesh(init.mesh)
        self.inner0 = np.asarray(self.mesh.inner_indices, dtype=np.int64) - 1
        self.boundary_values = np.zeros(self.mesh.n_points_boundary, dtype=np.float64)
        self.boundary_types = np.full(self.mesh.n_points_boundary, BND_TYPE_DIRICHLET_ZERO, dtype=np.int32)
        self.co = np.full(self.mesh.n_points, float(config.coefficient), dtype=np.float64)
        self.xi = np.full(self.mesh.n_points_inner, 1.0, dtype=np.float64)
        self.lambda_ = np.full(self.mesh.n_points_inner, float(config.lambda_value), dtype=np.float64)

    def solve(self, charge_density_by_phi: np.ndarray) -> tuple[np.ndarray, float]:
        if not self.enabled:
            return np.zeros_like(charge_density_by_phi), 0.0
        t0 = time.perf_counter()
        potentials = np.zeros_like(charge_density_by_phi, dtype=np.float64)
        for k in range(charge_density_by_phi.shape[0]):
            source = np.asarray(charge_density_by_phi[k], dtype=np.float64)
            system = build_paccx_system(
                self.mesh,
                co=self.co,
                xi=self.xi,
                lambda_=self.lambda_,
                source=source,
                bnd_type_per_row=self.boundary_types,
                bnd_value_per_row=self.boundary_values,
            )
            potentials[k] = spsolve(system.A.tocsr(), system.b)
        return potentials, time.perf_counter() - t0


def apply_genex_dirichlet_boundary(state: JaxState, initial: JaxState, context: RuntimeContext) -> JaxState:
    """Apply the GENEX Dirichlet/sheath boundary semantics.

    GENEX keeps distribution-function boundary values fixed from the initial
    condition and zeros electromagnetic field quantities outside the compute
    mask. In this Python mesh, compute points are the active non-boundary
    points, while boundary and ghost points form the non-compute mask.
    """
    state_out = state
    if context.boundary_points.size:
        bnd = context.boundary_points
        state_out = JaxState(
            distribution=state_out.distribution.at[:, :, bnd, :, :].set(initial.distribution[:, :, bnd, :, :]),
            density=state_out.density.at[:, :, bnd].set(initial.density[:, :, bnd]),
            temperature=state_out.temperature.at[:, :, bnd].set(initial.temperature[:, :, bnd]),
            electrostatic_potential=state_out.electrostatic_potential,
            parallel_vector_potential=state_out.parallel_vector_potential,
        )
    if context.ghost_points.size:
        ghosts = context.ghost_points
        state_out = JaxState(
            distribution=state_out.distribution.at[:, :, ghosts, :, :].set(0.0),
            density=state_out.density.at[:, :, ghosts].set(0.0),
            temperature=state_out.temperature.at[:, :, ghosts].set(0.0),
            electrostatic_potential=state_out.electrostatic_potential,
            parallel_vector_potential=state_out.parallel_vector_potential,
        )
    if context.non_compute_points.size:
        non_compute = context.non_compute_points
        state_out = JaxState(
            distribution=state_out.distribution,
            density=state_out.density,
            temperature=state_out.temperature,
            electrostatic_potential=state_out.electrostatic_potential.at[:, non_compute].set(0.0),
            parallel_vector_potential=state_out.parallel_vector_potential.at[:, non_compute].set(0.0),
        )
    return state_out


def apply_ghost_zero_boundary(state: JaxState, context: RuntimeContext) -> JaxState:
    if context.ghost_points.size == 0:
        return state
    ghosts = context.ghost_points
    return JaxState(
        distribution=state.distribution.at[:, :, ghosts, :, :].set(0.0),
        density=state.density.at[:, :, ghosts].set(0.0),
        temperature=state.temperature.at[:, :, ghosts].set(0.0),
        electrostatic_potential=state.electrostatic_potential.at[:, ghosts].set(0.0),
        parallel_vector_potential=state.parallel_vector_potential.at[:, ghosts].set(0.0),
    )


def apply_boundary_conditions(state: JaxState, initial: JaxState, context: RuntimeContext) -> JaxState:
    if context.boundary_condition_type in ("genex-dirichlet", "sheath"):
        return apply_genex_dirichlet_boundary(state, initial, context)
    if context.boundary_condition_type == "ghost-zero":
        return apply_ghost_zero_boundary(state, context)
    raise ValueError(f"unsupported boundary condition type: {context.boundary_condition_type!r}")


def solve_fields(state: JaxState, context: RuntimeContext, solver: PaccxFieldSolver) -> tuple[JaxState, float]:
    charge_density = jnp.tensordot(context.charges, state.density, axes=(0, 0))
    potentials, elapsed = solver.solve(np.asarray(charge_density))
    return JaxState(
        distribution=state.distribution,
        density=state.density,
        temperature=state.temperature,
        electrostatic_potential=jnp.asarray(potentials),
        parallel_vector_potential=state.parallel_vector_potential,
    ), elapsed


def step_finish(
    state: JaxState,
    initial: JaxState,
    context: RuntimeContext,
    solver: PaccxFieldSolver,
) -> tuple[JaxState, float]:
    state = apply_boundary_conditions(state, initial, context)
    state, elapsed = solve_fields(state, context, solver)
    state = apply_boundary_conditions(state, initial, context)
    return state, elapsed


def rk4_step(
    state: JaxState,
    init: VlasovInitialization,
    context: RuntimeContext,
    solver: PaccxFieldSolver,
) -> tuple[JaxState, float]:
    dt = float(init.timestep.dt)
    vp_weights = jnp.asarray(init.velocity_grid.vp_weights)
    mu_weights = jnp.asarray(init.velocity_grid.mu_weights)
    initial = state

    k1 = step_evolve_jax(initial, context, vp_weights, mu_weights)
    state_out = _state_add(initial, dt / 6.0, k1)

    inc = _state_lin_comb(1.0, initial, 0.5 * dt, k1)
    inc, _ = step_finish(inc, initial, context, solver)
    k2 = step_evolve_jax(inc, context, vp_weights, mu_weights)
    state_out = _state_add(state_out, dt / 3.0, k2)

    inc = _state_lin_comb(1.0, initial, 0.5 * dt, k2)
    inc, _ = step_finish(inc, initial, context, solver)
    k3 = step_evolve_jax(inc, context, vp_weights, mu_weights)
    state_out = _state_add(state_out, dt / 3.0, k3)

    inc = _state_lin_comb(1.0, initial, dt, k3)
    inc, _ = step_finish(inc, initial, context, solver)
    k4 = step_evolve_jax(inc, context, vp_weights, mu_weights)
    state_out = _state_add(state_out, dt / 6.0, k4)

    state_out, field_time = step_finish(state_out, initial, context, solver)
    return state_out, field_time


def write_state_h5(path: Path, init: VlasovInitialization, state: JaxState, diagnostics: list[StepDiagnostics]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.vlasov.timestep_state.v1"
        h5.attrs["backend"] = jax.default_backend()
        h5.attrs["equilibrium_domain"] = str(init.mesh.path)
        if init.fieldline_mapping is not None:
            h5.attrs["fieldline_mapping"] = str(init.fieldline_mapping.path)
        h5.create_dataset("distribution", data=np.asarray(state.distribution), compression="gzip")
        h5.create_dataset("density", data=np.asarray(state.density), compression="gzip")
        h5.create_dataset("temperature", data=np.asarray(state.temperature), compression="gzip")
        h5.create_dataset("electrostatic_potential", data=np.asarray(state.electrostatic_potential), compression="gzip")
        h5.create_dataset("parallel_vector_potential", data=np.asarray(state.parallel_vector_potential), compression="gzip")
        h5.create_dataset("diagnostics_json", data=json.dumps([diag.__dict__ for diag in diagnostics], indent=2))


def run(init: VlasovInitialization, config: TimeSteppingConfig) -> tuple[JaxState, list[StepDiagnostics]]:
    if jax.default_backend() != "cpu":
        raise RuntimeError(f"expected JAX CPU backend, got {jax.default_backend()!r}")
    state = _to_jax_state(init)
    initial = state
    context = build_runtime_context(init, config.boundary_condition)
    solver = PaccxFieldSolver(init, config.field_solve)
    state, field_time = step_finish(state, initial, context, solver)
    diagnostics: list[StepDiagnostics] = [
        _diagnostics(0, 0.0, init.timestep.dt, state, field_time),
    ]
    for step in range(1, int(config.n_steps) + 1):
        state, field_time = rk4_step(state, init, context, solver)
        diagnostics.append(_diagnostics(step, step * init.timestep.dt, init.timestep.dt, state, field_time))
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
        ),
        boundary_condition=BoundaryConditionConfig(
            type=str(boundary_section.get("type", section.get("boundary", "genex-dirichlet"))),
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("vlasov/config.example.json"))
    parser.add_argument("--output", type=Path, default=None, help="Diagnostic timestep HDF5 path; implies --write-state.")
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--write-initialization", action="store_true", help="Write diagnostic initialization HDF5.")
    parser.add_argument("--write-state", action="store_true", help="Write diagnostic timestep HDF5.")
    parser.add_argument("--no-write-initialization", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    init_config = load_config(args.config)
    step_config = _load_timestep_config(raw, base=args.config.parent)
    if args.output is not None:
        step_config = TimeSteppingConfig(
            n_steps=step_config.n_steps,
            output_h5=args.output,
            field_solve=step_config.field_solve,
        )
    if args.n_steps is not None:
        step_config = TimeSteppingConfig(
            n_steps=args.n_steps,
            output_h5=step_config.output_h5,
            field_solve=step_config.field_solve,
        )

    init = initialize(init_config)
    if args.write_initialization and not args.no_write_initialization:
        write_initialization_h5(init_config.output_h5, init)
    state, diagnostics = run(init, step_config)
    write_state = args.write_state or args.output is not None
    if write_state:
        write_state_h5(step_config.output_h5, init, state, diagnostics)
    print(
        json.dumps(
            {
                "output": str(step_config.output_h5) if write_state else None,
                "diagnostics": [d.__dict__ for d in diagnostics],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
