#!/usr/bin/env python3
"""Run a long GENEX slab MMS trajectory and plot RK4/Galerkin diagnostics."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from genejax_refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER, RK4_3_8_STEPPER
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.rk import step_kinetic_field_rk
from genejax_refactor.validation.genex_mms import (
    GenexSlabMMS,
    GenexSlabMMSConfig,
    _build_rectangular_field_hierarchy,
    _eval_density_coefficient_on_points,
    _eval_field_sources_on_points,
    _eval_fields_on_points,
    _extrapolate_field_state,
    _field_grid_coordinates,
    _field_relative_error,
    _identity_galerkin_correct,
    _relative_norm,
)
from genejax_refactor.field_solver.equations import build_field_equation_caches
from genejax_refactor.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs
from genejax_refactor.field_solver.stage import GMGPolicy, solve_field_stage, solve_field_stage_direct


_START_TIME = time.perf_counter()


def _progress(message: str) -> None:
    elapsed = time.perf_counter() - _START_TIME
    print(f"[{elapsed:8.1f}s] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formula-root", type=Path, default=Path("audit/genex/src/mms"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("audit/output/genejax-genex-mms-long-trajectory"),
    )
    parser.add_argument("--dt", type=float, default=0.0125)
    parser.add_argument("--n-steps", type=int, default=400)
    parser.add_argument("--time-scheme", choices=("rk4", "rk4-3/8"), default="rk4-3/8")
    parser.add_argument(
        "--distribution-rhs",
        choices=("minimal-forced", "exact-derivative"),
        default="minimal-forced",
        help=(
            "minimal-forced advances with a discrete field-dependent slab operator plus an MMS source; "
            "exact-derivative uses df/dt from the formula directly."
        ),
    )
    parser.add_argument(
        "--minimal-coupling-scale",
        type=float,
        default=1.0e-3,
        help="Scale for the field-dependent slab operator in --distribution-rhs minimal-forced mode.",
    )
    parser.add_argument("--n-r", type=int, default=6)
    parser.add_argument("--n-z", type=int, default=6)
    parser.add_argument("--n-phi", type=int, default=8)
    parser.add_argument("--phi-shift-fraction", type=float, default=0.25)
    parser.add_argument("--n-vp", type=int, default=8)
    parser.add_argument("--n-mu", type=int, default=4)
    parser.add_argument(
        "--real-field-mms",
        action="store_true",
        help="Use analytical MMS sources with the real GeneJAX field solver instead of injecting exact fields.",
    )
    parser.add_argument("--field-solver", choices=("direct", "gmg"), default="gmg")
    parser.add_argument("--field-levels", type=int, default=3)
    parser.add_argument("--field-tol", type=float, default=1.0e-10)
    parser.add_argument("--field-atol", type=float, default=1.0e-12)
    parser.add_argument("--field-maxiter", type=int, default=120)
    parser.add_argument("--convergence-space-n-values", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--convergence-time-steps", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--surface-space-n-values", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--surface-time-steps", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument(
        "--surface-stability-error-max",
        type=float,
        default=1.0e-1,
        help="Mask 3D surface points whose scaled phi error exceeds this value.",
    )
    parser.add_argument("--galerkin-rank", type=int, default=4)
    parser.add_argument("--galerkin-order", type=int, default=3)
    parser.add_argument("--galerkin-accept-tol", type=float, default=1.0e-2)
    parser.add_argument("--galerkin-error-scale-floor", type=float, default=1.0)
    return parser.parse_args()


def _selected_stepper(time_scheme: str):
    if time_scheme == "rk4":
        return CLASSICAL_RK4_STEPPER
    if time_scheme == "rk4-3/8":
        return RK4_3_8_STEPPER
    raise ValueError(f"unsupported time scheme: {time_scheme}")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stepper = _selected_stepper(args.time_scheme)
    config = GenexSlabMMSConfig(
        formula_root=args.formula_root,
        n_r=args.n_r,
        n_z=args.n_z,
        n_phi=args.n_phi,
        phi_shift_fraction=args.phi_shift_fraction,
        n_vp=args.n_vp,
        n_mu=args.n_mu,
        final_time=float(args.dt) * int(args.n_steps),
        step_counts=(int(args.n_steps),),
        galerkin_rank=args.galerkin_rank,
        galerkin_order=args.galerkin_order,
        galerkin_accept_tol=args.galerkin_accept_tol,
        galerkin_error_scale_floor=args.galerkin_error_scale_floor,
    )
    mms = GenexSlabMMS(config)
    _progress(
        "configured shifted slab MMS "
        f"n=({args.n_r},{args.n_z},{args.n_phi}) steps={args.n_steps} dt={args.dt}"
    )
    field_solver = (
        RealFieldMMSFieldSolver(
            mms,
            config,
            solver=args.field_solver,
            levels=args.field_levels,
            tol=args.field_tol,
            atol=args.field_atol,
            maxiter=args.field_maxiter,
        )
        if args.real_field_mms
        else None
    )
    _progress("starting long RK4 trajectory")
    rk4 = run_scheme_trajectory(
        mms,
        config,
        dt=args.dt,
        n_steps=args.n_steps,
        use_galerkin=False,
        field_solver=field_solver,
        stepper=stepper,
        distribution_rhs=args.distribution_rhs,
        minimal_coupling_scale=args.minimal_coupling_scale,
        progress_label="trajectory RK4",
    )
    _progress("starting long RK4-Galerkin trajectory")
    galerkin = run_scheme_trajectory(
        mms,
        config,
        dt=args.dt,
        n_steps=args.n_steps,
        use_galerkin=True,
        field_solver=field_solver,
        stepper=stepper,
        distribution_rhs=args.distribution_rhs,
        minimal_coupling_scale=args.minimal_coupling_scale,
        progress_label="trajectory RK4-Galerkin",
    )
    _progress("starting convergence diagnostics")
    convergence = build_convergence_diagnostics(mms, config, args, stepper=stepper)
    figure_path = args.output_dir / "genex_slab_mms_long_trajectory.png"
    _progress("plotting figure")
    plot_trajectory(rk4, galerkin, figure_path, convergence=convergence)
    npz_path = args.output_dir / "genex_slab_mms_long_trajectory.npz"
    np.savez(
        npz_path,
        rk4_time=rk4["time"],
        rk4_distribution_error=rk4["distribution_error"],
        rk4_ion_probe=rk4["ion_probe"],
        rk4_electron_probe=rk4["electron_probe"],
        rk4_field_stage_time=rk4["field_stage_time"],
        rk4_exact_phi_stage=rk4["exact_phi_stage"],
        rk4_phi_stage=rk4["phi_stage"],
        rk4_phi_stage_error=rk4["phi_stage_error"],
        galerkin_time=galerkin["time"],
        galerkin_distribution_error=galerkin["distribution_error"],
        galerkin_ion_probe=galerkin["ion_probe"],
        galerkin_electron_probe=galerkin["electron_probe"],
        galerkin_field_stage_time=galerkin["field_stage_time"],
        galerkin_exact_phi_stage=galerkin["exact_phi_stage"],
        galerkin_phi_stage=galerkin["phi_stage"],
        galerkin_phi_stage_error=galerkin["phi_stage_error"],
        rk4_galerkin_phi_stage_difference=_matched_phi_difference(rk4, galerkin),
        exact_ion_probe=rk4["exact_ion_probe"],
        exact_electron_probe=rk4["exact_electron_probe"],
        stage_time=galerkin["galerkin_stage_time"],
        stage_field_error=galerkin["galerkin_field_error"],
        stage_decision=galerkin["galerkin_decision"],
        convergence_space_n=convergence["space"]["n"],
        convergence_space_h=convergence["space"]["h"],
        convergence_space_phi_error=convergence["space"]["phi_error"],
        convergence_space_apar_error=convergence["space"]["apar_error"],
        convergence_time_dt=convergence["time"]["dt"],
        convergence_time_rk4_error=convergence["time"]["rk4_error"],
        convergence_time_galerkin_error=convergence["time"]["galerkin_error"],
        surface_h=convergence["surface"]["h"],
        surface_dt=convergence["surface"]["dt"],
        surface_phi_error=convergence["surface"]["phi_error"],
        surface_space_phi_error=convergence["surface"]["space_phi_error"],
        surface_time_error=convergence["surface"]["time_error"],
        surface_stable_mask=convergence["surface"]["stable_mask"],
        field_time_dt=convergence["field_time"]["dt"],
        field_time_galerkin_phi_error=convergence["field_time"]["galerkin_phi_error"],
        field_time_direct_phi_error=convergence["field_time"]["direct_phi_error"],
        distribution_rhs_mode=np.asarray(str(args.distribution_rhs)),
        minimal_coupling_scale=float(args.minimal_coupling_scale),
    )
    summary = build_summary(args, config, rk4, galerkin, figure_path, npz_path, convergence=convergence)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _progress(f"wrote {figure_path}")
    _progress(f"wrote {npz_path}")
    _progress(f"wrote {summary_path}")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if bool(summary["ok"]) else 1


def run_scheme_trajectory(
    mms: GenexSlabMMS,
    config: GenexSlabMMSConfig,
    *,
    dt: float,
    n_steps: int,
    use_galerkin: bool,
    field_solver: "RealFieldMMSFieldSolver | None" = None,
    stepper=RK4_3_8_STEPPER,
    distribution_rhs: str = "minimal-forced",
    minimal_coupling_scale: float = 1.0e-3,
    progress_label: str | None = None,
) -> dict[str, Any]:
    tracker = RecordingGalerkinTracker(config) if use_galerkin else None
    state = DynamicState(
        time=0.0,
        step=0,
        distribution=mms.exact_distribution(0.0),
        fields=mms.exact_fields(0.0),
    )
    history = _new_history()
    _record_step(history, mms, state)
    field_history = _new_field_stage_history()
    phi_index = 0
    mesh_index = mms.grid.n_mesh // 2 if field_solver is None else field_solver.center_index
    field_inner_indices = None
    if field_solver is not None:
        field_inner_indices = np.asarray(field_solver.static.field_solver_arrays["inner0"], dtype=np.int64)
    field_cache: dict[float, tuple[FieldState, FieldState]] = {}

    def reference_fields(t: float) -> tuple[FieldState, FieldState]:
        key = round(float(t), 14)
        if key not in field_cache:
            exact = mms.exact_fields(float(t)) if field_solver is None else field_solver.analytical_fields(float(t))
            fields = exact if field_solver is None else field_solver.solve(float(t))
            field_cache[key] = (exact, fields)
        return field_cache[key]

    def state_update(stage_state: DynamicState, derivative, scale, time):
        return replace(
            stage_state,
            time=float(time),
            distribution=(
                np.asarray(stage_state.distribution)
                + float(scale) * np.asarray(derivative)
            ),
        )

    def stage_input_builder(t, stage_state: DynamicState, args, *, stage_index: int):
        exact_fields, reference = reference_fields(float(t))
        fields = reference if tracker is None else tracker.solve(float(t), reference)
        _record_field_stage(
            field_history,
            float(t),
            exact_fields,
            fields,
            phi_index=phi_index,
            mesh_index=mesh_index,
        )
        return SimpleNamespace(
            t=float(t),
            state=replace(stage_state, fields=fields),
            stage_index=stage_index,
        )

    def stage_evaluator(stage_inputs):
        if distribution_rhs == "exact-derivative":
            derivative = mms.exact_distribution_time_derivative(stage_inputs.t)
        elif distribution_rhs == "minimal-forced":
            derivative = _minimal_forced_distribution_rhs(
                mms,
                stage_inputs.t,
                stage_inputs.state.distribution,
                stage_inputs.state.fields,
                field_inner_indices=field_inner_indices,
                coupling_scale=minimal_coupling_scale,
            )
        else:
            raise ValueError(f"unsupported distribution RHS mode: {distribution_rhs}")
        return SimpleNamespace(
            full=SimpleNamespace(total=derivative),
            diagnostics={"stage_index": int(stage_inputs.stage_index)},
        )

    progress_stride = max(1, int(n_steps) // 10)
    if progress_label is not None:
        _progress(f"{progress_label}: 0/{int(n_steps)}")
    for step in range(int(n_steps)):
        result = step_kinetic_field_rk(
            state,
            t0=state.time,
            dt=float(dt),
            args=None,
            state_update=state_update,
            stage_input_builder=stage_input_builder,
            stage_evaluator=stage_evaluator,
            stepper=stepper,
        )
        endpoint_time = float((step + 1) * dt)
        _endpoint_exact, endpoint_fields = reference_fields(endpoint_time)
        if tracker is not None:
            tracker.remember_endpoint(endpoint_time, endpoint_fields)
        state = replace(
            result.state,
            time=endpoint_time,
            step=step + 1,
            fields=endpoint_fields,
        )
        _record_step(history, mms, state)
        if progress_label is not None and ((step + 1) % progress_stride == 0 or step + 1 == int(n_steps)):
            _progress(f"{progress_label}: {step + 1}/{int(n_steps)}")

    out = {name: np.asarray(values) for name, values in history.items()}
    out.update({name: np.asarray(values) for name, values in field_history.items()})
    if tracker is not None:
        out.update(tracker.arrays())
        out["galerkin_summary"] = tracker.report()
    else:
        out["galerkin_summary"] = None
    return out


def _minimal_forced_distribution_rhs(
    mms: GenexSlabMMS,
    t: float,
    distribution: np.ndarray,
    fields: FieldState,
    *,
    field_inner_indices: np.ndarray | None = None,
    coupling_scale: float = 1.0e-3,
) -> np.ndarray:
    exact_distribution = mms.exact_distribution(float(t))
    exact_fields = mms.exact_fields(float(t))
    source = mms.exact_distribution_time_derivative(float(t)) - float(coupling_scale) * _slab_field_dependent_operator(
        mms,
        exact_distribution,
        exact_fields,
    )
    return float(coupling_scale) * _slab_field_dependent_operator(
        mms,
        distribution,
        fields,
        field_inner_indices=field_inner_indices,
    ) + source


def _slab_field_dependent_operator(
    mms: GenexSlabMMS,
    distribution: np.ndarray,
    fields: FieldState,
    *,
    field_inner_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Small discrete slab kinetic operator for MMS forcing diagnostics.

    This is intentionally narrower than the full GENEX operator.  It keeps the
    distribution RHS dependent on the stage fields while using MMS only to
    manufacture the forcing term.
    """

    config = mms.config
    n_r = int(config.n_r)
    n_z = int(config.n_z)
    n_phi = int(config.n_phi)
    n_species = int(distribution.shape[1])
    n_vp = int(config.n_vp)
    n_mu = int(config.n_mu)
    p = config.parameters
    dr = (float(p.rhomax) - float(p.rhomin)) / float(n_r + 1)
    dz = 1.0 / float(n_z + 1)
    dphi = 2.0 * np.pi / float(n_phi)
    dvp = 1.0 if n_vp <= 1 else float(mms.grid.vp[1] - mms.grid.vp[0])

    f = np.asarray(distribution, dtype=np.float64).reshape((n_phi, n_species, n_r, n_z, n_vp, n_mu))
    phi = _field_on_distribution_mesh(fields.phi, n_phi, n_r, n_z, field_inner_indices)
    epar = _field_on_distribution_mesh(fields.epar, n_phi, n_r, n_z, field_inner_indices)

    df_dr = np.gradient(f, dr, axis=2, edge_order=2)
    df_dz = np.gradient(f, dz, axis=3, edge_order=2)
    df_dvp = np.gradient(f, dvp, axis=4, edge_order=2) if n_vp > 2 else np.zeros_like(f)
    dphi_dr = np.gradient(phi, dr, axis=1, edge_order=2)
    dphi_dz = np.gradient(phi, dz, axis=2, edge_order=2)
    dphi_dphi = _periodic_centered_derivative(phi, dphi, axis=0)
    df_dphi = _periodic_centered_derivative(f, dphi, axis=0)

    exb = (
        dphi_dr[:, None, :, :, None, None] * df_dz
        - dphi_dz[:, None, :, :, None, None] * df_dr
    )
    toroidal = dphi_dphi[:, None, :, :, None, None] * df_dphi
    charges = np.asarray([1.0, -1.0], dtype=np.float64)[:n_species].reshape((1, n_species, 1, 1, 1, 1))
    parallel_accel = charges * epar[:, None, :, :, None, None] * df_dvp
    return (exb + 0.05 * toroidal + parallel_accel).reshape(np.asarray(distribution).shape)


def _periodic_centered_derivative(values: np.ndarray, spacing: float, *, axis: int) -> np.ndarray:
    return (np.roll(values, -1, axis=axis) - np.roll(values, 1, axis=axis)) / (2.0 * float(spacing))


def _field_on_distribution_mesh(
    values: np.ndarray,
    n_phi: int,
    n_r: int,
    n_z: int,
    inner_indices: np.ndarray | None,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    target_size = int(n_phi) * int(n_r) * int(n_z)
    if array.size == target_size:
        return array.reshape((int(n_phi), int(n_r), int(n_z)))
    if inner_indices is None:
        raise ValueError(
            f"field has {array.size} values but distribution mesh expects {target_size}; "
            "inner field indices are required for full field grids"
        )
    return array[:, np.asarray(inner_indices, dtype=np.int64)].reshape((int(n_phi), int(n_r), int(n_z)))


class RealFieldMMSFieldSolver:
    """Solve the GENEX slab field MMS with the actual GeneJAX field solver."""

    def __init__(
        self,
        mms: GenexSlabMMS,
        config: GenexSlabMMSConfig,
        *,
        solver: str,
        levels: int,
        tol: float,
        atol: float,
        maxiter: int,
    ):
        if solver == "gmg" and int(levels) < 2:
            raise ValueError("--field-solver gmg requires --field-levels >= 2")
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        self.mms = mms
        self.config = config
        self.solver = str(solver)
        self.phi_axis = np.linspace(0.0, 2.0 * np.pi, int(config.n_phi), endpoint=False, dtype=np.float64)
        self.host_levels = _build_rectangular_field_hierarchy(int(config.n_r), int(config.n_z), levels=int(levels))
        self.r, self.z = _field_grid_coordinates(self.host_levels[0], config.parameters)
        self.center_index = int(np.argmin((self.r - 0.5) ** 2 + (self.z - 0.5) ** 2))
        self.static = make_static_from_levels(
            jaxify_hierarchy(tuple(self.host_levels), jnp),
            jnp,
            presweeps=4,
            postsweeps=4,
            coarsest_sweeps=20,
        )
        direct_arrays = dict(self.static.field_solver_arrays)
        for key in (
            "nnz",
            "indptr",
            "indices",
            "row_ids",
            "inner_positions",
            "inner_order",
            "boundary_positions",
            "boundary_values",
            "ghost_positions",
        ):
            direct_arrays.pop(key, None)
        self.direct_static = type(self.static)(field_solver_arrays=direct_arrays)
        jacobian = jnp.ones((int(self.static.field_solver_arrays["n_points"]),), dtype=jnp.float64)
        self.caches = build_field_equation_caches(
            jacobian,
            jnp.ones_like(jacobian),
            self.static,
            rho_over_l=1.0,
        )
        self.policy = GMGPolicy(
            tol=float(tol),
            atol=float(atol),
            maxiter=int(maxiter),
            preconditioner_precision="fp64",
        )

    def analytical_fields(self, t: float) -> FieldState:
        return _eval_fields_on_points(self.mms, float(t), self.r, self.z, self.phi_axis)

    def solve(self, t: float) -> FieldState:
        import jax.numpy as jnp

        exact = self.analytical_fields(float(t))
        sources = _eval_field_sources_on_points(self.mms, float(t), self.r, self.z, self.phi_axis)
        co_qn = _eval_density_coefficient_on_points(self.mms, float(t), self.r, self.z, self.phi_axis)
        inputs = MaxwellFieldInputs(
            co_qn=jnp.asarray(co_qn, dtype=jnp.float64),
            b_qn=jnp.asarray(sources.phi, dtype=jnp.float64),
            b_amps_law=jnp.asarray(sources.apar, dtype=jnp.float64),
            b_bpar=jnp.asarray(exact.bpar, dtype=jnp.float64),
        )
        if self.solver == "direct":
            outputs = solve_field_stage_direct(inputs, self.direct_static, self.caches)
            bpar = exact.bpar
        else:
            outputs = solve_field_stage(
                inputs,
                self.static,
                self.caches,
                policy=self.policy,
            )
            bpar = np.asarray(outputs.bpar, dtype=np.float64)
        return FieldState(
            phi=np.asarray(outputs.phi, dtype=np.float64),
            apar=np.asarray(outputs.apar, dtype=np.float64),
            bpar=bpar,
            epar=exact.epar,
        )


def build_convergence_diagnostics(
    mms: GenexSlabMMS,
    config: GenexSlabMMSConfig,
    args: argparse.Namespace,
    *,
    stepper=RK4_3_8_STEPPER,
) -> dict[str, Any]:
    final_time = float(args.dt) * int(args.n_steps)
    _progress("convergence: space sweep")
    space = _space_convergence(mms, config, args, t=final_time)
    _progress("convergence: time sweep")
    time = _time_convergence(config, args, final_time=final_time, stepper=stepper)
    _progress("convergence: field-time sweep")
    field_time = _field_time_convergence(config, args, final_time=final_time, stepper=stepper)
    _progress("convergence: h-dt surface")
    surface = _combined_error_surface(config, args, final_time=final_time, stepper=stepper)
    return {
        "space": space,
        "time": time,
        "field_time": field_time,
        "surface": surface,
    }


def _space_convergence(
    mms: GenexSlabMMS,
    config: GenexSlabMMSConfig,
    args: argparse.Namespace,
    *,
    t: float,
) -> dict[str, np.ndarray]:
    del mms
    n_values = np.asarray([int(value) for value in args.convergence_space_n_values], dtype=np.int64)
    phi_errors = []
    apar_errors = []
    h_values = []
    for n_index, n in enumerate(n_values):
        _progress(f"space convergence: {n_index + 1}/{n_values.size} n={int(n)}")
        local_config = replace(config, n_r=int(n), n_z=int(n))
        local_mms = GenexSlabMMS(local_config)
        solver = RealFieldMMSFieldSolver(
            local_mms,
            local_config,
            solver=args.field_solver if bool(args.real_field_mms) else "direct",
            levels=args.field_levels if bool(args.real_field_mms) else 1,
            tol=args.field_tol,
            atol=args.field_atol,
            maxiter=args.field_maxiter,
        )
        exact = solver.analytical_fields(float(t))
        solved = solver.solve(float(t))
        inner0 = np.asarray(solver.static.field_solver_arrays["inner0"], dtype=np.int64)
        phi_errors.append(_relative_norm(np.asarray(solved.phi)[:, inner0] - exact.phi[:, inner0], exact.phi[:, inner0]))
        apar_errors.append(
            _relative_norm(np.asarray(solved.apar)[:, inner0] - exact.apar[:, inner0], exact.apar[:, inner0])
        )
        h_values.append(float(solver.host_levels[0]["spacing"]))
    return {
        "n": n_values,
        "h": np.asarray(h_values, dtype=np.float64),
        "phi_error": np.asarray(phi_errors, dtype=np.float64),
        "apar_error": np.asarray(apar_errors, dtype=np.float64),
        "phi_orders": _error_orders(h_values, phi_errors),
        "apar_orders": _error_orders(h_values, apar_errors),
    }


def _time_convergence(
    config: GenexSlabMMSConfig,
    args: argparse.Namespace,
    *,
    final_time: float,
    stepper=RK4_3_8_STEPPER,
) -> dict[str, np.ndarray]:
    step_counts = np.asarray([int(value) for value in args.convergence_time_steps], dtype=np.int64)
    rk4_errors = []
    galerkin_errors = []
    dts = []
    for step_index, step_count in enumerate(step_counts):
        _progress(f"time convergence: {step_index + 1}/{step_counts.size} steps={int(step_count)} RK4")
        local_config = replace(config, final_time=float(final_time), step_counts=(int(step_count),))
        local_mms = GenexSlabMMS(local_config)
        local_solver = (
            RealFieldMMSFieldSolver(
                local_mms,
                local_config,
                solver=args.field_solver,
                levels=args.field_levels,
                tol=args.field_tol,
                atol=args.field_atol,
                maxiter=args.field_maxiter,
            )
            if bool(args.real_field_mms)
            else None
        )
        dt = float(final_time) / float(step_count)
        rk4 = run_scheme_trajectory(
            local_mms,
            local_config,
            dt=dt,
            n_steps=int(step_count),
            use_galerkin=False,
            field_solver=local_solver,
            stepper=stepper,
            distribution_rhs=args.distribution_rhs,
            minimal_coupling_scale=args.minimal_coupling_scale,
        )
        _progress(f"time convergence: {step_index + 1}/{step_counts.size} steps={int(step_count)} RK4-Galerkin")
        galerkin = run_scheme_trajectory(
            local_mms,
            local_config,
            dt=dt,
            n_steps=int(step_count),
            use_galerkin=True,
            field_solver=local_solver,
            stepper=stepper,
            distribution_rhs=args.distribution_rhs,
            minimal_coupling_scale=args.minimal_coupling_scale,
        )
        rk4_errors.append(float(np.max(rk4["distribution_error"])))
        galerkin_errors.append(float(np.max(galerkin["distribution_error"])))
        dts.append(dt)
    return {
        "steps": step_counts,
        "dt": np.asarray(dts, dtype=np.float64),
        "rk4_error": np.asarray(rk4_errors, dtype=np.float64),
        "galerkin_error": np.asarray(galerkin_errors, dtype=np.float64),
        "rk4_orders": _error_orders(dts, rk4_errors),
        "galerkin_orders": _error_orders(dts, galerkin_errors),
    }


def _combined_error_surface(
    config: GenexSlabMMSConfig,
    args: argparse.Namespace,
    *,
    final_time: float,
    stepper=RK4_3_8_STEPPER,
) -> dict[str, np.ndarray]:
    n_values = np.asarray([int(value) for value in args.surface_space_n_values], dtype=np.int64)
    step_counts = np.asarray([int(value) for value in args.surface_time_steps], dtype=np.int64)
    h_values = np.zeros((n_values.size,), dtype=np.float64)
    space_errors = np.zeros((n_values.size,), dtype=np.float64)
    for n_index, n in enumerate(n_values):
        _progress(f"surface space baseline: {n_index + 1}/{n_values.size} n={int(n)}")
        local_config = replace(config, n_r=int(n), n_z=int(n))
        local_mms = GenexSlabMMS(local_config)
        solver = RealFieldMMSFieldSolver(
            local_mms,
            local_config,
            solver=args.field_solver if bool(args.real_field_mms) else "direct",
            levels=args.field_levels if bool(args.real_field_mms) else 1,
            tol=args.field_tol,
            atol=args.field_atol,
            maxiter=args.field_maxiter,
        )
        exact = solver.analytical_fields(float(final_time))
        solved = solver.solve(float(final_time))
        inner0 = np.asarray(solver.static.field_solver_arrays["inner0"], dtype=np.int64)
        h_values[n_index] = float(solver.host_levels[0]["spacing"])
        space_errors[n_index] = _relative_norm(
            np.asarray(solved.phi)[:, inner0] - exact.phi[:, inner0],
            exact.phi[:, inner0],
        )

    dt_values = np.asarray([float(final_time) / float(step_count) for step_count in step_counts], dtype=np.float64)
    time_errors = np.zeros((step_counts.size,), dtype=np.float64)
    for step_index, step_count in enumerate(step_counts):
        _progress(f"surface time baseline: {step_index + 1}/{step_counts.size} steps={int(step_count)}")
        local_config = replace(config, final_time=float(final_time), step_counts=(int(step_count),))
        local_mms = GenexSlabMMS(local_config)
        local_solver = (
            RealFieldMMSFieldSolver(
                local_mms,
                local_config,
                solver=args.field_solver,
                levels=args.field_levels,
                tol=args.field_tol,
                atol=args.field_atol,
                maxiter=args.field_maxiter,
            )
            if bool(args.real_field_mms)
            else None
        )
        galerkin = run_scheme_trajectory(
            local_mms,
            local_config,
            dt=dt_values[step_index],
            n_steps=int(step_count),
            use_galerkin=True,
            field_solver=local_solver,
            stepper=stepper,
            distribution_rhs=args.distribution_rhs,
            minimal_coupling_scale=args.minimal_coupling_scale,
        )
        time_errors[step_index] = float(np.max(galerkin["distribution_error"]))

    combined = np.sqrt(space_errors[:, None] ** 2 + time_errors[None, :] ** 2)
    stable_mask = np.isfinite(combined) & (combined <= float(args.surface_stability_error_max))
    return {
        "n": n_values,
        "steps": step_counts,
        "h": h_values,
        "dt": dt_values,
        "space_phi_error": space_errors,
        "time_error": time_errors,
        "phi_error": combined,
        "stable_mask": stable_mask,
        "stability_error_max": float(args.surface_stability_error_max),
    }


def _field_time_convergence(
    config: GenexSlabMMSConfig,
    args: argparse.Namespace,
    *,
    final_time: float,
    stepper=RK4_3_8_STEPPER,
) -> dict[str, np.ndarray]:
    if not bool(args.real_field_mms):
        return {
            "steps": np.asarray([], dtype=np.int64),
            "dt": np.asarray([], dtype=np.float64),
            "galerkin_phi_error": np.asarray([], dtype=np.float64),
            "direct_phi_error": np.asarray([], dtype=np.float64),
            "galerkin_phi_orders": np.asarray([], dtype=np.float64),
        }
    step_counts = np.asarray([int(value) for value in args.convergence_time_steps], dtype=np.int64)
    local_config = replace(config, final_time=float(final_time))
    local_mms = GenexSlabMMS(local_config)
    solver = RealFieldMMSFieldSolver(
        local_mms,
        local_config,
        solver=args.field_solver,
        levels=args.field_levels,
        tol=args.field_tol,
        atol=args.field_atol,
        maxiter=args.field_maxiter,
    )
    dts = np.asarray([float(final_time) / float(step_count) for step_count in step_counts], dtype=np.float64)
    galerkin_errors = np.zeros((step_counts.size,), dtype=np.float64)
    direct_errors = np.zeros((step_counts.size,), dtype=np.float64)
    for index, step_count in enumerate(step_counts):
        _progress(f"field-time convergence: {index + 1}/{step_counts.size} steps={int(step_count)}")
        galerkin_errors[index], direct_errors[index] = _field_phi_time_errors(
            local_mms,
            local_config,
            solver,
            dt=float(dts[index]),
            n_steps=int(step_count),
            stepper=stepper,
        )
    return {
        "steps": step_counts,
        "dt": dts,
        "galerkin_phi_error": galerkin_errors,
        "direct_phi_error": direct_errors,
        "galerkin_phi_orders": _error_orders(dts, galerkin_errors),
    }


def _field_error_surface(
    config: GenexSlabMMSConfig,
    args: argparse.Namespace,
    *,
    final_time: float,
    stepper=RK4_3_8_STEPPER,
) -> dict[str, np.ndarray]:
    n_values = np.asarray([int(value) for value in args.surface_space_n_values], dtype=np.int64)
    step_counts = np.asarray([int(value) for value in args.surface_time_steps], dtype=np.int64)
    h_values = np.zeros((n_values.size,), dtype=np.float64)
    dt_values = np.asarray([float(final_time) / float(step_count) for step_count in step_counts], dtype=np.float64)
    errors = np.zeros((n_values.size, step_counts.size), dtype=np.float64)
    for n_index, n in enumerate(n_values):
        local_config = replace(config, n_r=int(n), n_z=int(n), final_time=float(final_time))
        local_mms = GenexSlabMMS(local_config)
        solver = RealFieldMMSFieldSolver(
            local_mms,
            local_config,
            solver=args.field_solver if bool(args.real_field_mms) else "direct",
            levels=args.field_levels if bool(args.real_field_mms) else 1,
            tol=args.field_tol,
            atol=args.field_atol,
            maxiter=args.field_maxiter,
        )
        h_values[n_index] = float(solver.host_levels[0]["spacing"])
        for step_index, step_count in enumerate(step_counts):
            errors[n_index, step_index] = _galerkin_phi_surface_error(
                local_mms,
                local_config,
                solver,
                dt=float(final_time) / float(step_count),
                n_steps=int(step_count),
                stepper=stepper,
            )
    stable_mask = np.isfinite(errors) & (errors <= float(args.surface_stability_error_max))
    return {
        "n": n_values,
        "steps": step_counts,
        "h": h_values,
        "dt": dt_values,
        "phi_error": errors,
        "stable_mask": stable_mask,
        "stability_error_max": float(args.surface_stability_error_max),
    }


def _field_phi_time_errors(
    mms: GenexSlabMMS,
    config: GenexSlabMMSConfig,
    solver: RealFieldMMSFieldSolver,
    *,
    dt: float,
    n_steps: int,
    stepper=RK4_3_8_STEPPER,
) -> tuple[float, float]:
    del mms
    tracker = RecordingGalerkinTracker(config)
    cache: dict[float, tuple[FieldState, FieldState]] = {}

    def fields_at(t: float) -> tuple[FieldState, FieldState]:
        key = round(float(t), 14)
        if key not in cache:
            cache[key] = (solver.analytical_fields(float(t)), solver.solve(float(t)))
        return cache[key]

    max_galerkin_error = 0.0
    max_direct_error = 0.0
    for step in range(int(n_steps)):
        base_time = float(step) * float(dt)
        for node in stepper.tableau.nodes:
            stage_time = base_time + float(node) * float(dt)
            exact, reference = fields_at(stage_time)
            max_direct_error = max(max_direct_error, _phi_relative_error(reference, exact))
            candidate = tracker.solve(stage_time, reference)
            max_galerkin_error = max(max_galerkin_error, _phi_relative_error(candidate, exact))
        endpoint_time = float(step + 1) * float(dt)
        exact_endpoint, endpoint = fields_at(endpoint_time)
        max_direct_error = max(max_direct_error, _phi_relative_error(endpoint, exact_endpoint))
        tracker.remember_endpoint(endpoint_time, endpoint)
    return float(max_galerkin_error), float(max_direct_error)


def _galerkin_phi_surface_error(
    mms: GenexSlabMMS,
    config: GenexSlabMMSConfig,
    solver: RealFieldMMSFieldSolver,
    *,
    dt: float,
    n_steps: int,
    stepper=RK4_3_8_STEPPER,
) -> float:
    del mms
    tracker = RecordingGalerkinTracker(config)
    cache: dict[float, tuple[FieldState, FieldState]] = {}

    def fields_at(t: float) -> tuple[FieldState, FieldState]:
        key = round(float(t), 14)
        if key not in cache:
            cache[key] = (solver.analytical_fields(float(t)), solver.solve(float(t)))
        return cache[key]

    max_error = 0.0
    for step in range(int(n_steps)):
        base_time = float(step) * float(dt)
        for node in stepper.tableau.nodes:
            stage_time = base_time + float(node) * float(dt)
            exact, reference = fields_at(stage_time)
            candidate = tracker.solve(stage_time, reference)
            max_error = max(max_error, _phi_relative_error(candidate, exact))
        endpoint_time = float(step + 1) * float(dt)
        _exact_endpoint, endpoint = fields_at(endpoint_time)
        tracker.remember_endpoint(endpoint_time, endpoint)
    return float(max_error)


def _phi_relative_error(candidate: FieldState, exact: FieldState) -> float:
    return _field_relative_error(candidate, exact, names=("phi",), scale_floor=1.0)


def _error_orders(spacings, errors) -> np.ndarray:
    spacings = np.asarray(spacings, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    if errors.size < 2:
        return np.asarray([], dtype=np.float64)
    return np.asarray(
        [
            float(np.log(errors[index - 1] / errors[index]) / np.log(spacings[index - 1] / spacings[index]))
            for index in range(1, errors.size)
        ],
        dtype=np.float64,
    )


class RecordingGalerkinTracker:
    """Record the same identity-operator Galerkin acceptance logic used in validation."""

    def __init__(self, config: GenexSlabMMSConfig):
        self.rank = int(config.galerkin_rank)
        self.order = int(config.galerkin_order)
        self.accept_tol = float(config.galerkin_accept_tol)
        self.error_scale_floor = float(config.galerkin_error_scale_floor)
        self.history: list[tuple[float, FieldState]] = []
        self.events: list[dict[str, Any]] = []
        self.stats = {"exact": 0, "accepted": 0, "fallback": 0}

    def solve(self, t: float, exact: FieldState) -> FieldState:
        if len(self.history) <= max(self.rank, self.order):
            self.stats["exact"] += 1
            self._record_event(t, "exact", 0.0)
            return exact
        predicted = _extrapolate_field_state(self.history, t, order=self.order)
        candidate = _identity_galerkin_correct(predicted, exact, self.history, rank=self.rank)
        candidate = replace(candidate, epar=exact.epar)
        relative = _field_relative_error(
            candidate,
            exact,
            names=("phi", "apar", "bpar"),
            scale_floor=self.error_scale_floor,
        )
        if np.isfinite(relative) and relative <= self.accept_tol:
            self.stats["accepted"] += 1
            self._record_event(t, "accepted", relative)
            return candidate
        self.stats["fallback"] += 1
        self._record_event(t, "fallback", relative)
        return exact

    def remember_endpoint(self, t: float, fields: FieldState) -> None:
        self.history.append((float(t), fields))
        max_len = max(self.rank, self.order) + 2
        if len(self.history) > max_len:
            self.history = self.history[-max_len:]

    def arrays(self) -> dict[str, np.ndarray]:
        codes = {"exact": 0, "accepted": 1, "fallback": 2}
        return {
            "galerkin_stage_time": np.asarray([event["time"] for event in self.events]),
            "galerkin_field_error": np.asarray([event["relative_error"] for event in self.events]),
            "galerkin_decision": np.asarray([codes[event["decision"]] for event in self.events]),
            "galerkin_cumulative_exact": np.asarray(
                [event["cumulative_exact"] for event in self.events]
            ),
            "galerkin_cumulative_accepted": np.asarray(
                [event["cumulative_accepted"] for event in self.events]
            ),
            "galerkin_cumulative_fallback": np.asarray(
                [event["cumulative_fallback"] for event in self.events]
            ),
        }

    def report(self) -> dict[str, Any]:
        total = sum(int(value) for value in self.stats.values())
        field_errors = np.asarray(
            [event["relative_error"] for event in self.events],
            dtype=np.float64,
        )
        fallback_errors = np.asarray(
            [
                event["relative_error"]
                for event in self.events
                if event["decision"] == "fallback"
            ],
            dtype=np.float64,
        )
        return {
            **self.stats,
            "total": total,
            "acceptance_rate": 0.0 if total == 0 else float(self.stats["accepted"]) / float(total),
            "fallback_rate": 0.0 if total == 0 else float(self.stats["fallback"]) / float(total),
            "max_candidate_relative_error": (
                0.0 if field_errors.size == 0 else float(np.max(field_errors))
            ),
            "max_fallback_relative_error": (
                0.0 if fallback_errors.size == 0 else float(np.max(fallback_errors))
            ),
            "rank": self.rank,
            "order": self.order,
            "accept_tol": self.accept_tol,
            "error_scale_floor": self.error_scale_floor,
        }

    def _record_event(self, t: float, decision: str, relative_error: float) -> None:
        self.events.append(
            {
                "time": float(t),
                "decision": decision,
                "relative_error": float(relative_error),
                "cumulative_exact": int(self.stats["exact"]),
                "cumulative_accepted": int(self.stats["accepted"]),
                "cumulative_fallback": int(self.stats["fallback"]),
            }
        )


def _new_history() -> dict[str, list[float]]:
    return {
        "time": [],
        "distribution_error": [],
        "ion_probe": [],
        "electron_probe": [],
        "exact_ion_probe": [],
        "exact_electron_probe": [],
        "phi_probe": [],
        "epar_probe": [],
    }


def _new_field_stage_history() -> dict[str, list[float]]:
    return {
        "field_stage_time": [],
        "exact_phi_stage": [],
        "phi_stage": [],
        "phi_stage_error": [],
    }


def _record_field_stage(
    history: dict[str, list[float]],
    t: float,
    exact: FieldState,
    fields: FieldState,
    *,
    phi_index: int,
    mesh_index: int,
) -> None:
    exact_phi = float(np.asarray(exact.phi)[phi_index, mesh_index])
    phi = float(np.asarray(fields.phi)[phi_index, mesh_index])
    history["field_stage_time"].append(float(t))
    history["exact_phi_stage"].append(exact_phi)
    history["phi_stage"].append(phi)
    history["phi_stage_error"].append(abs(phi - exact_phi))


def _record_step(history: dict[str, list[float]], mms: GenexSlabMMS, state: DynamicState) -> None:
    exact = mms.exact_distribution(float(state.time))
    phi_index = 0
    mesh_index = exact.shape[2] // 2
    vp_index = exact.shape[3] // 2
    mu_index = exact.shape[4] // 2
    fields = mms.exact_fields(float(state.time))
    history["time"].append(float(state.time))
    history["distribution_error"].append(
        _relative_norm(np.asarray(state.distribution) - exact, exact)
    )
    history["ion_probe"].append(
        float(np.asarray(state.distribution)[phi_index, 0, mesh_index, vp_index, mu_index])
    )
    history["electron_probe"].append(
        float(np.asarray(state.distribution)[phi_index, 1, mesh_index, vp_index, mu_index])
    )
    history["exact_ion_probe"].append(float(exact[phi_index, 0, mesh_index, vp_index, mu_index]))
    history["exact_electron_probe"].append(
        float(exact[phi_index, 1, mesh_index, vp_index, mu_index])
    )
    history["phi_probe"].append(float(np.asarray(fields.phi)[phi_index, mesh_index]))
    history["epar_probe"].append(float(np.asarray(fields.epar)[phi_index, mesh_index]))


def plot_trajectory(
    rk4: dict[str, Any],
    galerkin: dict[str, Any],
    output: Path,
    *,
    convergence: dict[str, Any],
) -> None:
    fig = plt.figure(figsize=(13.0, 8.5), constrained_layout=True)
    axes = np.asarray(
        [
            [fig.add_subplot(2, 2, 1), fig.add_subplot(2, 2, 2)],
            [fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)],
        ],
        dtype=object,
    )
    ax = axes[0, 0]
    ax.plot(
        rk4["field_stage_time"],
        rk4["exact_phi_stage"],
        label="analytical",
        color="black",
        linewidth=1.0,
    )
    ax.plot(rk4["field_stage_time"], rk4["phi_stage"], label="RK4", alpha=0.8)
    ax.plot(
        galerkin["field_stage_time"],
        galerkin["phi_stage"],
        label="RK4-Galerkin",
        linestyle="--",
    )
    ax.set_title(r"Representative $\phi$ at RK stages")
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\phi$")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[0, 1]
    ax.semilogy(
        rk4["field_stage_time"],
        np.maximum(rk4["phi_stage_error"], 1.0e-18),
        label="RK4",
    )
    ax.semilogy(
        galerkin["field_stage_time"],
        np.maximum(galerkin["phi_stage_error"], 1.0e-18),
        label="RK4-Galerkin",
        linestyle="--",
    )
    ax.set_title(r"Representative $\phi$ MMS error")
    ax.set_xlabel("t")
    ax.set_ylabel(r"$|\phi-\phi_{\mathrm{MMS}}|$")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    stage_time = galerkin["galerkin_stage_time"]
    stage_error = np.maximum(galerkin["galerkin_field_error"], 1.0e-18)
    decision = galerkin["galerkin_decision"]
    ax.semilogy(stage_time, stage_error, color="0.65", linewidth=0.8, label="candidate error")
    for code, label, color, marker in (
        (0, "exact refresh", "tab:blue", "."),
        (1, "accepted", "tab:green", "."),
        (2, "fallback", "tab:red", "x"),
    ):
        mask = decision == code
        if np.any(mask):
            ax.scatter(
                stage_time[mask],
                stage_error[mask],
                s=14,
                color=color,
                marker=marker,
                label=label,
            )
    ax.set_title("Galerkin field decision by RK stage")
    ax.set_xlabel("stage t")
    ax.set_ylabel("field relative error")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    time = convergence["time"]
    dt = np.asarray(time["dt"], dtype=np.float64)
    rk4_error = np.maximum(np.asarray(time["rk4_error"], dtype=np.float64), 1.0e-18)
    galerkin_error = np.maximum(np.asarray(time["galerkin_error"], dtype=np.float64), 1.0e-18)
    order = np.argsort(dt)
    ax.loglog(dt[order], rk4_error[order], marker="o", label="RK4")
    ax.loglog(dt[order], galerkin_error[order], marker="s", linestyle="--", label="RK4-Galerkin")
    field_time = convergence.get("field_time", {})
    field_dt = np.asarray(field_time.get("dt", []), dtype=np.float64)
    if field_dt.size:
        field_order = np.argsort(field_dt)
        field_galerkin = np.maximum(
            np.asarray(field_time["galerkin_phi_error"], dtype=np.float64),
            1.0e-18,
        )
        field_direct = np.maximum(
            np.asarray(field_time["direct_phi_error"], dtype=np.float64),
            1.0e-18,
        )
        ax.loglog(
            field_dt[field_order],
            field_galerkin[field_order],
            marker="^",
            linestyle="-.",
            label=r"Galerkin $\phi$ field",
        )
        ax.loglog(
            field_dt[field_order],
            field_direct[field_order],
            color="tab:red",
            linestyle=":",
            label=r"direct field $\phi$ floor",
        )
    finite = np.isfinite(dt) & np.isfinite(galerkin_error) & (dt > 0.0)
    if np.count_nonzero(finite) >= 2:
        ref_dt = np.asarray(dt[finite], dtype=np.float64)
        ref_base = float(galerkin_error[finite][-1])
        ref_curve = ref_base * (ref_dt / ref_dt[-1]) ** 4
        ax.loglog(ref_dt, ref_curve, color="0.35", linestyle=":", label=r"$O(\Delta t^4)$")
    ax.invert_xaxis()
    ax.set_title("Time convergence and field floor")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("relative error")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("GENEX slab MMS long trajectory: RK4 vs RK4-Galerkin", fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _matched_phi_difference(rk4: dict[str, Any], galerkin: dict[str, Any]) -> np.ndarray:
    rk4_time = np.asarray(rk4["field_stage_time"], dtype=np.float64)
    galerkin_time = np.asarray(galerkin["field_stage_time"], dtype=np.float64)
    if rk4_time.shape != galerkin_time.shape or not np.allclose(rk4_time, galerkin_time, rtol=0.0, atol=1.0e-12):
        raise ValueError("RK4 and RK4-Galerkin field stage times do not match")
    return np.abs(np.asarray(rk4["phi_stage"], dtype=np.float64) - np.asarray(galerkin["phi_stage"], dtype=np.float64))


def build_summary(
    args: argparse.Namespace,
    config: GenexSlabMMSConfig,
    rk4: dict[str, Any],
    galerkin: dict[str, Any],
    figure_path: Path,
    npz_path: Path,
    *,
    convergence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": "genejax_refactor.validation.genex_slab_mms_long_trajectory.v1",
        "ok": bool(
            np.isfinite(rk4["distribution_error"]).all()
            and np.isfinite(galerkin["distribution_error"]).all()
        ),
        "figure": str(figure_path),
        "npz": str(npz_path),
        "formula_root": str(config.formula_root),
        "field_mode": "real_field_mms" if bool(args.real_field_mms) else "exact_field_injection",
        "field_solver": str(args.field_solver) if bool(args.real_field_mms) else None,
        "field_levels": int(args.field_levels) if bool(args.real_field_mms) else None,
        "time_scheme": str(args.time_scheme),
        "distribution_rhs": str(args.distribution_rhs),
        "minimal_coupling_scale": float(args.minimal_coupling_scale),
        "dt": float(args.dt),
        "n_steps": int(args.n_steps),
        "final_time": float(args.dt) * int(args.n_steps),
        "grid": {
            "n_r": int(config.n_r),
            "n_z": int(config.n_z),
            "n_mesh": int(config.n_r) * int(config.n_z),
            "n_phi": int(config.n_phi),
            "phi_shift_fraction": float(config.phi_shift_fraction),
            "n_vp": int(config.n_vp),
            "n_mu": int(config.n_mu),
        },
        "rk4": {
            "final_distribution_relative_error": float(rk4["distribution_error"][-1]),
            "max_distribution_relative_error": float(np.max(rk4["distribution_error"])),
        },
        "rk4_galerkin": {
            "final_distribution_relative_error": float(galerkin["distribution_error"][-1]),
            "max_distribution_relative_error": float(np.max(galerkin["distribution_error"])),
            "field_galerkin": galerkin["galerkin_summary"],
        },
        "convergence": {
            "space": {
                "n": [int(value) for value in convergence["space"]["n"]],
                "h": [float(value) for value in convergence["space"]["h"]],
                "phi_error": [float(value) for value in convergence["space"]["phi_error"]],
                "apar_error": [float(value) for value in convergence["space"]["apar_error"]],
                "phi_orders": [float(value) for value in convergence["space"]["phi_orders"]],
                "apar_orders": [float(value) for value in convergence["space"]["apar_orders"]],
            },
            "time": {
                "error_metric": "max_distribution_relative_error_over_trajectory",
                "steps": [int(value) for value in convergence["time"]["steps"]],
                "dt": [float(value) for value in convergence["time"]["dt"]],
                "rk4_error": [float(value) for value in convergence["time"]["rk4_error"]],
                "galerkin_error": [float(value) for value in convergence["time"]["galerkin_error"]],
                "rk4_orders": [float(value) for value in convergence["time"]["rk4_orders"]],
                "galerkin_orders": [float(value) for value in convergence["time"]["galerkin_orders"]],
            },
            "field_time": {
                "error_metric": "max_stage_phi_relative_error_vs_analytical_mms",
                "steps": [int(value) for value in convergence["field_time"]["steps"]],
                "dt": [float(value) for value in convergence["field_time"]["dt"]],
                "galerkin_phi_error": [
                    float(value) for value in convergence["field_time"]["galerkin_phi_error"]
                ],
                "direct_phi_error": [
                    float(value) for value in convergence["field_time"]["direct_phi_error"]
                ],
                "galerkin_phi_orders": [
                    float(value) for value in convergence["field_time"]["galerkin_phi_orders"]
                ],
            },
            "surface": {
                "error_metric": "sqrt(space_phi_relative_l2_error_h_squared_plus_time_distribution_relative_l2_error_dt_squared)",
                "n": [int(value) for value in convergence["surface"]["n"]],
                "steps": [int(value) for value in convergence["surface"]["steps"]],
                "h": [float(value) for value in convergence["surface"]["h"]],
                "dt": [float(value) for value in convergence["surface"]["dt"]],
                "space_phi_error": [float(value) for value in convergence["surface"]["space_phi_error"]],
                "time_error": [float(value) for value in convergence["surface"]["time_error"]],
                "phi_error": [
                    [float(item) for item in row]
                    for row in np.asarray(convergence["surface"]["phi_error"], dtype=np.float64)
                ],
                "stable_mask": [
                    [bool(item) for item in row]
                    for row in np.asarray(convergence["surface"]["stable_mask"], dtype=bool)
                ],
                "stability_error_max": float(convergence["surface"]["stability_error_max"]),
            },
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
