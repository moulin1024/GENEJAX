"""GENEX manufactured-solution validation helpers.

This module evaluates the generated GENEX MMS formula files directly.  The
slab case is the first physics port because it is self-contained and is the
case used for the RK4/Galerkin audit runs under ``audit/genex``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import numpy as np

from genejax_refactor.field_solver.equations import (
    assemble_ampere_request,
    assemble_ohm_request,
    assemble_quasineutrality_request,
    build_field_equation_caches,
)
from genejax_refactor.field_solver.hierarchy import (
    attach_inner_restriction,
    coarsen_cut_cell_geometry,
    jaxify_hierarchy,
    make_host_level,
    make_static_from_levels,
)
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs, OhmInputs, build_maxwell_field_inputs
from genejax_refactor.field_solver.ohm import build_ohm_inputs_from_distribution
from genejax_refactor.field_solver.operators import field_matvec_batched
from genejax_refactor.field_solver.stage import GMGPolicy, solve_field_stage, solve_field_stage_direct
from genejax_refactor.field_solver.validation.annulus_mms import complete_inner_stencils
from genejax_refactor.kinetic import KineticTermInputs, build_dynamic_kinetic_rhs, build_pre_dynamic_kinetic_rhs
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.model import StaticModel
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER, RK4_3_8_STEPPER
from genejax_refactor.numerics.time_integration import RK4_3_8
from genejax_refactor.runtime import RuntimePlan
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep import ExternalStageSources
from genejax_refactor.timestep.direct_runner import step_direct_case
from genejax_refactor.timestep.rk import step_kinetic_field_rk
from genejax_refactor.timestep.sectioned_runner import SectionedRk4Runner


DEFAULT_FORMULA_ROOT = Path("audit/genex/src/mms")


@dataclass(frozen=True)
class GenexMMSParameters:
    """Subset of GENEX MMS and normalization parameters used by the slab formulas."""

    npol: int = 1
    ntor: int = 1
    nrad: int = 1
    omega: float = 2.0 * np.pi
    q: float = 0.854
    shear: float = 0.0
    minor_r: float = 0.365
    ellax1: float = 1.397e-1
    ellax2: float = 7.208e-2
    rhomin: float = 0.0
    rhomax: float = 1.0
    Lref: float = 1.0
    rhoref: float = 1.0
    betaref: float = 1.0


@dataclass(frozen=True)
class GenexSlabMMSConfig:
    """Configuration for the GENEX slab MMS RK sanity check."""

    formula_root: Path = DEFAULT_FORMULA_ROOT
    n_r: int = 6
    n_z: int = 6
    n_phi: int = 8
    phi_shift_fraction: float = 0.25
    n_vp: int = 8
    n_mu: int = 4
    length_vp: float = 3.5
    length_mu: float = 16.0
    final_time: float = 0.625
    step_counts: tuple[int, ...] = (10, 20, 40)
    parameters: GenexMMSParameters = field(default_factory=GenexMMSParameters)
    galerkin_rank: int = 4
    galerkin_order: int = 3
    galerkin_accept_tol: float = 1.0e-2
    galerkin_error_scale_floor: float = 1.0
    min_observed_order: float = 3.65
    final_error_tol: float = 5.0e-7


@dataclass(frozen=True)
class GenexSlabFieldMMSConfig:
    """Configuration for a real field-solver GENEX slab MMS check."""

    formula_root: Path = DEFAULT_FORMULA_ROOT
    n_values: tuple[int, ...] = (12, 24, 48)
    n_phi: int = 4
    phi_shift_fraction: float = 0.25
    levels: int = 1
    t: float = 0.1375
    parameters: GenexMMSParameters = field(default_factory=GenexMMSParameters)
    solver: str = "direct"
    tol: float = 1.0e-10
    atol: float = 1.0e-12
    maxiter: int = 120
    solution_error_tol: float = 2.5e-2
    min_observed_order: float = 1.5


@dataclass(frozen=True)
class GenexSlabFullWorkflowMMSConfig:
    """Configuration for a discrete full-workflow GENEX slab MMS check.

    This check uses GENEX slab exact distributions, but manufactures the source
    terms against the discrete GeneJAX stage workflow: distribution moments,
    Maxwell field solve, migrated static Vlasov RHS, and RK4 update.
    """

    formula_root: Path = DEFAULT_FORMULA_ROOT
    n_r: int = 6
    n_z: int = 6
    n_phi: int = 4
    phi_shift_fraction: float = 0.25
    n_vp: int = 6
    n_mu: int = 3
    length_vp: float = 3.5
    length_mu: float = 16.0
    final_time: float = 0.625
    step_counts: tuple[int, ...] = (8, 16, 32)
    parameters: GenexMMSParameters = field(default_factory=GenexMMSParameters)
    field_solver: str = "direct"
    field_levels: int = 1
    field_tol: float = 1.0e-10
    field_atol: float = 1.0e-12
    field_maxiter: int = 120
    time_schemes: tuple[str, ...] = ("rk4",)
    galerkin_rank: int = 4
    galerkin_order: int = 3
    galerkin_accept_tol: float = 1.0e-2
    galerkin_error_scale_floor: float = 1.0
    min_observed_order: float = 3.5
    final_error_tol: float = 1.0e-5


@dataclass(frozen=True)
class GenexSlabGrid:
    """Tensor-product slab grid used to evaluate GENEX MMS formulas."""

    R: np.ndarray
    Z: np.ndarray
    phi: np.ndarray
    vp: np.ndarray
    mu: np.ndarray

    @property
    def n_mesh(self) -> int:
        return int(self.R.size)


class GenexFormula:
    """Small evaluator for generated GENEX Fortran expression files."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.statements = tuple(_read_fortran_assignments(self.path))

    def evaluate(self, variables: dict[str, Any]) -> dict[str, Any]:
        env = _safe_eval_environment()
        env.update(variables)
        for name, expression in self.statements:
            env[name] = eval(_translate_fortran_expression(expression), {"__builtins__": {}}, env)
        return env


class GenexSlabMMS:
    """Evaluate GENEX slab MMS exact solutions and source terms."""

    def __init__(self, config: GenexSlabMMSConfig | None = None):
        self.config = GenexSlabMMSConfig() if config is None else config
        self.grid = build_slab_grid(self.config)
        root = Path(self.config.formula_root) / "slab"
        self.formulas = {
            name: GenexFormula(root / f"{name}.txt")
            for name in (
                "mms_solution_f_ions",
                "mms_solution_f_electrons",
                "mms_source_ions",
                "mms_source_electrons",
                "mms_solution_es_pot",
                "mms_solution_a_par",
                "mms_solution_b_par",
                "mms_solution_e_par",
                "mms_source_es_pot",
                "mms_source_a_par",
                "mms_source_b_par",
                "mms_source_e_par",
                "mms_density_ions",
                "mms_density_electrons",
            )
        }

    def exact_distribution(self, t: float) -> np.ndarray:
        ions = self._eval_distribution_formula("mms_solution_f_ions", "mms_solution_f_ions", t)
        electrons = self._eval_distribution_formula(
            "mms_solution_f_electrons",
            "mms_solution_f_electrons",
            t,
        )
        return np.stack((ions, electrons), axis=1)

    def exact_distribution_time_derivative(self, t: float) -> np.ndarray:
        ions = self._eval_distribution_formula("mms_source_ions", "dfdt", t)
        electrons = self._eval_distribution_formula("mms_source_electrons", "dfdt", t)
        return np.stack((ions, electrons), axis=1)

    def kinetic_sources(self, t: float) -> np.ndarray:
        ions = self._eval_distribution_formula("mms_source_ions", "mms_source_ions", t)
        electrons = self._eval_distribution_formula(
            "mms_source_electrons",
            "mms_source_electrons",
            t,
        )
        return np.stack((ions, electrons), axis=1)

    def exact_fields(self, t: float) -> FieldState:
        return FieldState(
            phi=self._eval_field_formula("mms_solution_es_pot", "mms_solution_es_pot", t),
            apar=self._eval_field_formula("mms_solution_a_par", "mms_solution_a_par", t),
            bpar=self._eval_field_formula("mms_solution_b_par", "mms_solution_b_par", t),
            epar=self._eval_field_formula("mms_solution_e_par", "mms_solution_e_par", t),
        )

    def field_sources(self, t: float) -> FieldState:
        return FieldState(
            phi=self._eval_field_formula("mms_source_es_pot", "mms_source_es_pot", t),
            apar=self._eval_field_formula("mms_source_a_par", "mms_source_a_par", t),
            bpar=self._eval_field_formula("mms_source_b_par", "mms_source_b_par", t),
            epar=self._eval_field_formula("mms_source_e_par", "mms_source_e_par", t),
        )

    def densities(self, t: float) -> dict[str, np.ndarray]:
        return {
            "ions": self._eval_field_formula("mms_density_ions", "mms_density_ions", t),
            "electrons": self._eval_field_formula(
                "mms_density_electrons",
                "mms_density_electrons",
                t,
            ),
        }

    def _eval_field_formula(self, formula_name: str, result_name: str, t: float) -> np.ndarray:
        grid = self.grid
        variables = self._base_variables(t)
        variables.update(
            {
                "R": grid.R[None, :],
                "Z": grid.Z[None, :],
                "phi": grid.phi[:, None],
            }
        )
        value = self.formulas[formula_name].evaluate(variables)[result_name]
        return np.asarray(value, dtype=np.float64)

    def _eval_distribution_formula(
        self,
        formula_name: str,
        result_name: str,
        t: float,
    ) -> np.ndarray:
        grid = self.grid
        variables = self._base_variables(t)
        variables.update(
            {
                "R": grid.R[None, :, None, None],
                "Z": grid.Z[None, :, None, None],
                "phi": grid.phi[:, None, None, None],
                "vp": grid.vp[None, None, :, None],
                "mu": grid.mu[None, None, None, :],
            }
        )
        value = self.formulas[formula_name].evaluate(variables)[result_name]
        return np.asarray(value, dtype=np.float64)

    def _base_variables(self, t: float) -> dict[str, Any]:
        p = self.config.parameters
        return {
            "t": float(t),
            "npol": int(p.npol),
            "ntor": int(p.ntor),
            "nrad": int(p.nrad),
            "omega": float(p.omega),
            "q": float(p.q),
            "shear": float(p.shear),
            "minorr": float(p.minor_r),
            "ellax1": float(p.ellax1),
            "ellax2": float(p.ellax2),
            "rhomin": float(p.rhomin),
            "rhomax": float(p.rhomax),
            "Lref": float(p.Lref),
            "rhoref": float(p.rhoref),
            "betaref": float(p.betaref),
        }


def run_genex_slab_mms(config: GenexSlabMMSConfig | None = None) -> dict[str, Any]:
    """Run the GENEX slab MMS RK4 and RK4-Galerkin sanity checks."""

    resolved_config = GenexSlabMMSConfig() if config is None else config
    _validate_config(resolved_config)
    mms = GenexSlabMMS(resolved_config)
    formula_check = _formula_consistency_report(mms)
    scheme_reports = [
        _run_rk_scheme(mms, resolved_config, scheme="rk4"),
        _run_rk_scheme(mms, resolved_config, scheme="rk4_galerkin"),
    ]
    return {
        "schema": "genejax_refactor.validation.genex_slab_mms.v1",
        "formula_root": str(resolved_config.formula_root),
        "grid": {
            "n_phi": int(resolved_config.n_phi),
            "phi_shift_fraction": float(resolved_config.phi_shift_fraction),
            "n_mesh": int(mms.grid.n_mesh),
            "n_vp": int(resolved_config.n_vp),
            "n_mu": int(resolved_config.n_mu),
        },
        "final_time": float(resolved_config.final_time),
        "step_counts": [int(n) for n in resolved_config.step_counts],
        "formula_consistency": formula_check,
        "schemes": scheme_reports,
        "ok": bool(formula_check["ok"] and all(report["ok"] for report in scheme_reports)),
    }


def run_genex_slab_field_mms(config: GenexSlabFieldMMSConfig | None = None) -> dict[str, Any]:
    """Run GENEX slab MMS sources through the real GeneJAX field solver."""

    resolved_config = GenexSlabFieldMMSConfig() if config is None else config
    if len(resolved_config.n_values) < 2:
        raise ValueError("at least two grid sizes are required")
    if any(int(value) < 4 for value in resolved_config.n_values):
        raise ValueError("grid sizes must be >= 4")
    if tuple(sorted(resolved_config.n_values)) != tuple(resolved_config.n_values):
        raise ValueError("grid sizes must be sorted from coarse to fine")
    if resolved_config.solver not in {"direct", "gmg"}:
        raise ValueError("solver must be 'direct' or 'gmg'")
    if resolved_config.solver == "gmg" and int(resolved_config.levels) < 2:
        raise ValueError("GMG field MMS requires levels >= 2")
    _slab_phi_axis(int(resolved_config.n_phi), shift_fraction=float(resolved_config.phi_shift_fraction))

    reports = [_run_genex_slab_field_grid(resolved_config, int(n)) for n in resolved_config.n_values]
    phi_errors = [item["phi"]["relative_l2_inner"] for item in reports]
    apar_errors = [item["apar"]["relative_l2_inner"] for item in reports]
    orders = {
        "phi": _observed_orders(resolved_config.n_values, phi_errors),
        "apar": _observed_orders(resolved_config.n_values, apar_errors),
    }
    min_order = min(orders["phi"] + orders["apar"]) if orders["phi"] and orders["apar"] else float("nan")
    final_error = max(float(phi_errors[-1]), float(apar_errors[-1]))
    return {
        "schema": "genejax_refactor.validation.genex_slab_field_mms.v1",
        "formula_root": str(resolved_config.formula_root),
        "solver": resolved_config.solver,
        "t": float(resolved_config.t),
        "n_values": [int(value) for value in resolved_config.n_values],
        "levels": int(resolved_config.levels),
        "planes": int(resolved_config.n_phi),
        "phi_shift_fraction": float(resolved_config.phi_shift_fraction),
        "reports": reports,
        "observed_orders": orders,
        "observed_order": float(min_order),
        "final_error": float(final_error),
        "ok": bool(
            final_error <= float(resolved_config.solution_error_tol)
            and np.isfinite(min_order)
            and min_order >= float(resolved_config.min_observed_order)
        ),
    }


def run_genex_slab_full_workflow_mms(
    config: GenexSlabFullWorkflowMMSConfig | None = None,
) -> dict[str, Any]:
    """Run a discrete full-workflow GENEX slab MMS check with classical RK4.

    Unlike :func:`run_genex_slab_mms`, this does not replace the distribution
    RHS by the formula ``df/dt``.  Each stage builds Maxwell inputs from the
    current distribution, adds a manufactured field source, solves the fields,
    evaluates the migrated static Vlasov RHS, and then adds the manufactured
    kinetic source.
    """

    resolved_config = GenexSlabFullWorkflowMMSConfig() if config is None else config
    _validate_full_workflow_config(resolved_config)
    driver = _GenexSlabFullWorkflowMMSDriver(resolved_config)
    scheme_reports = [
        driver.run_scheme(scheme=str(scheme), step_counts=resolved_config.step_counts)
        for scheme in resolved_config.time_schemes
    ]
    primary = scheme_reports[0]
    report = {
        "schema": "genejax_refactor.validation.genex_slab_full_workflow_mms.v1",
        "formula_root": str(resolved_config.formula_root),
        "workflow": "runner_stage_source_injection_full_maxwell_ohm_induction_static_vlasov_discrete_mms_sources",
        "time_scheme": str(primary["scheme"]),
        "time_schemes": [str(item["scheme"]) for item in scheme_reports],
        "ohm_enabled": True,
        "induction_enabled": True,
        "field_solver": str(resolved_config.field_solver),
        "field_levels": int(resolved_config.field_levels),
        "grid": {
            "n_r": int(resolved_config.n_r),
            "n_z": int(resolved_config.n_z),
            "n_phi": int(resolved_config.n_phi),
            "phi_shift_fraction": float(resolved_config.phi_shift_fraction),
            "n_vp": int(resolved_config.n_vp),
            "n_mu": int(resolved_config.n_mu),
        },
        "final_time": float(resolved_config.final_time),
        "step_counts": [int(value) for value in resolved_config.step_counts],
        "schemes": scheme_reports,
        "reports": primary["reports"],
        "errors": primary["errors"],
        "dts": primary["dts"],
        "observed_orders": primary["observed_orders"],
        "observed_order": float(primary["observed_order"]),
        "final_error": float(primary["final_error"]),
        "ok": bool(all(item["ok"] for item in scheme_reports)),
    }
    return report


def build_slab_grid(config: GenexSlabMMSConfig) -> GenexSlabGrid:
    """Build a compact slab grid in the domain used by the GENEX MMS formulas."""

    p = config.parameters
    r_axis = np.linspace(
        float(p.rhomin),
        float(p.rhomax),
        int(config.n_r) + 2,
        dtype=np.float64,
    )[1:-1]
    z_axis = np.linspace(0.0, 1.0, int(config.n_z) + 2, dtype=np.float64)[1:-1]
    r_grid, z_grid = np.meshgrid(r_axis, z_axis, indexing="ij")
    phi = _slab_phi_axis(int(config.n_phi), shift_fraction=float(config.phi_shift_fraction))
    vp = np.linspace(
        -float(config.length_vp),
        float(config.length_vp),
        int(config.n_vp),
        dtype=np.float64,
    )
    mu = np.linspace(0.0, float(config.length_mu), int(config.n_mu) + 1, dtype=np.float64)[1:]
    return GenexSlabGrid(
        R=r_grid.ravel(),
        Z=z_grid.ravel(),
        phi=phi,
        vp=vp,
        mu=mu,
    )


def _slab_phi_axis(n_phi: int, *, shift_fraction: float = 0.25) -> np.ndarray:
    """Return the periodic toroidal MMS grid shifted off symmetry-zero planes."""

    if int(n_phi) <= 0:
        raise ValueError("n_phi must be positive")
    if not np.isfinite(float(shift_fraction)):
        raise ValueError("phi_shift_fraction must be finite")
    dphi = 2.0 * np.pi / float(n_phi)
    axis = np.linspace(0.0, 2.0 * np.pi, int(n_phi), endpoint=False, dtype=np.float64)
    return np.mod(axis + float(shift_fraction) * dphi, 2.0 * np.pi)


def _run_genex_slab_field_grid(config: GenexSlabFieldMMSConfig, n: int) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    host_levels = _build_rectangular_field_hierarchy(n, n, levels=int(config.levels))
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    static = make_static_from_levels(levels, jnp, presweeps=4, postsweeps=4, coarsest_sweeps=20)
    mms = GenexSlabMMS(
        GenexSlabMMSConfig(
            formula_root=config.formula_root,
            n_r=n,
            n_z=n,
            n_phi=config.n_phi,
            phi_shift_fraction=config.phi_shift_fraction,
            parameters=config.parameters,
        )
    )
    r, z = _field_grid_coordinates(host_levels[0], config.parameters)
    phi_axis = _slab_phi_axis(int(config.n_phi), shift_fraction=float(config.phi_shift_fraction))
    exact_fields = _eval_fields_on_points(mms, float(config.t), r, z, phi_axis)
    sources = _eval_field_sources_on_points(mms, float(config.t), r, z, phi_axis)
    co_qn = _eval_density_coefficient_on_points(mms, float(config.t), r, z, phi_axis)

    jacobian = jnp.ones((int(static.field_solver_arrays["n_points"]),), dtype=jnp.float64)
    not_in_target = jnp.ones_like(jacobian)
    caches = build_field_equation_caches(jacobian, not_in_target, static, rho_over_l=1.0)
    inputs = MaxwellFieldInputs(
        co_qn=jnp.asarray(co_qn, dtype=jnp.float64),
        b_qn=jnp.asarray(sources.phi, dtype=jnp.float64),
        b_amps_law=jnp.asarray(sources.apar, dtype=jnp.float64),
        b_bpar=jnp.asarray(exact_fields.bpar, dtype=jnp.float64),
    )
    if config.solver == "direct":
        outputs = solve_field_stage_direct(inputs, static, caches)
    else:
        outputs = solve_field_stage(
            inputs,
            static,
            caches,
            policy=GMGPolicy(
                tol=float(config.tol),
                atol=float(config.atol),
                maxiter=int(config.maxiter),
                preconditioner_precision="fp64",
            ),
        )

    inner0 = np.asarray(static.field_solver_arrays["inner0"], dtype=np.int64)
    bpar_metric = (
        None
        if config.solver == "direct"
        else _field_metric(np.asarray(outputs.bpar)[:, inner0], exact_fields.bpar[:, inner0])
    )
    return {
        "n": int(n),
        "n_points": int(static.field_solver_arrays["n_points"]),
        "n_inner": int(inner0.size),
        "spacing": float(host_levels[0]["spacing"]),
        "phi": _field_metric(np.asarray(outputs.phi)[:, inner0], exact_fields.phi[:, inner0]),
        "apar": _field_metric(np.asarray(outputs.apar)[:, inner0], exact_fields.apar[:, inner0]),
        "bpar": bpar_metric,
        "bpar_note": (
            "direct field stage does not solve bpar; use solver='gmg' to check bpar source pass-through"
            if config.solver == "direct"
            else "bpar is source pass-through in the GMG Maxwell stage"
        ),
        "solver_diagnostics": {
            "quasineutrality_max_relative_residual": _max_float(
                outputs.diagnostics.quasineutrality.max_relative_residual
            ),
            "ampere_max_relative_residual": _max_float(outputs.diagnostics.ampere.max_relative_residual),
            "quasineutrality_iterations": _max_int(outputs.diagnostics.quasineutrality.iterations),
            "ampere_iterations": _max_int(outputs.diagnostics.ampere.iterations),
        },
    }


class _GenexSlabFullWorkflowMMSDriver:
    """Discrete GeneJAX full-workflow MMS driver for the GENEX slab formulas."""

    def __init__(self, config: GenexSlabFullWorkflowMMSConfig):
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        self.jnp = jnp
        self.config = config
        self.mms = GenexSlabMMS(
            GenexSlabMMSConfig(
                formula_root=config.formula_root,
                n_r=config.n_r,
                n_z=config.n_z,
                n_phi=config.n_phi,
                phi_shift_fraction=config.phi_shift_fraction,
                n_vp=config.n_vp,
                n_mu=config.n_mu,
                length_vp=config.length_vp,
                length_mu=config.length_mu,
                final_time=config.final_time,
                step_counts=config.step_counts,
                parameters=config.parameters,
            )
        )
        self.host_levels = _build_rectangular_field_hierarchy(
            int(config.n_r),
            int(config.n_z),
            levels=int(config.field_levels),
        )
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
            tol=float(config.field_tol),
            atol=float(config.field_atol),
            maxiter=int(config.field_maxiter),
            preconditioner_precision="fp64",
            bpar_mode="source",
        )
        self.inner0 = np.asarray(self.static.field_solver_arrays["inner0"], dtype=np.int64)
        self.r, self.z = _field_grid_coordinates(self.host_levels[0], config.parameters)
        self.phi_axis = _slab_phi_axis(int(config.n_phi), shift_fraction=float(config.phi_shift_fraction))
        self.field_arrays = self._field_input_arrays()
        self.static_arrays = self._static_vlasov_arrays()
        self.static_plan = StaticVlasovPlan(
            include_vp_advection=True,
            include_phi_advection=True,
            field_vp_advection_field="phi",
        )
        self.collision_plan = CollisionPlan()
        self.induction_plan = InductionPlan(include_epar=True)
        self.induction_arrays = self._induction_arrays()
        self.ohm_arrays = self._ohm_arrays()
        self.static_model = self._static_model()
        self._source_cache: dict[float, tuple[MaxwellFieldInputs, OhmInputs, np.ndarray]] = {}

    def run_scheme(self, *, scheme: str, step_counts: tuple[int, ...]) -> dict[str, Any]:
        reports = [self.run_step_count(scheme=scheme, step_count=int(step_count)) for step_count in step_counts]
        errors = [float(report["distribution"]["relative_l2"]) for report in reports]
        dts = [float(report["dt"]) for report in reports]
        orders = _error_orders(dts, errors)
        observed_order = float(min(orders)) if orders else float("nan")
        final_error = float(errors[-1])
        return {
            "scheme": str(scheme),
            "reports": reports,
            "errors": errors,
            "dts": dts,
            "observed_orders": orders,
            "observed_order": observed_order,
            "final_error": final_error,
            "ok": bool(
                final_error <= float(self.config.final_error_tol)
                and np.isfinite(observed_order)
                and observed_order >= float(self.config.min_observed_order)
            ),
        }

    def run_rk4(self, *, step_count: int) -> dict[str, Any]:
        return self.run_step_count(scheme="rk4", step_count=step_count)

    def run_step_count(self, *, scheme: str, step_count: int) -> dict[str, Any]:
        if scheme not in {"rk4", "rk4_galerkin"}:
            raise ValueError("full-workflow MMS scheme must be 'rk4' or 'rk4_galerkin'")
        use_galerkin = scheme == "rk4_galerkin"
        initial_distribution = self.exact_distribution_full(0.0)
        initial_field_source, _initial_ohm_source, _initial_kinetic_source = self.sources(0.0)
        initial_fields = self.solve_fields(0.0, initial_distribution, field_source=initial_field_source)
        initial_fields = replace(initial_fields, epar=self._exact_fields_on_field_mesh(0.0).epar)
        state = DynamicState(
            time=0.0,
            step=0,
            distribution=initial_distribution,
            fields=initial_fields,
        )
        dt = float(self.config.final_time) / float(step_count)
        max_distribution_error = _relative_norm(
            self.compact_distribution(np.asarray(state.distribution)) - self.mms.exact_distribution(0.0),
            self.mms.exact_distribution(0.0),
        )
        max_field_error = 0.0

        def source_provider(context):
            field_source, ohm_source, kinetic_source = self.sources(float(context.stage_time))
            return ExternalStageSources(
                maxwell=field_source,
                ohm=ohm_source,
                kinetic=None if context.is_endpoint else kinetic_source,
            )

        plan = RuntimePlan(
            static_model=self.static_model,
            dt=dt,
            stage_source_provider=source_provider,
        )
        if use_galerkin:
            stepper = SectionedRk4Runner(self.static_model, tableau=RK4_3_8)
            stepper.experimental_qn_galerkin = True
            stepper.experimental_ampere_cheb = True
            stepper.qn_galerkin_rank = int(self.config.galerkin_rank)
            stepper.qn_galerkin_order = int(self.config.galerkin_order)
            stepper.qn_galerkin_accept_tol = float(self.config.galerkin_accept_tol)
            stepper.ampere_cheb_rank = int(self.config.galerkin_rank)
            stepper.ampere_galerkin_order = int(self.config.galerkin_order)
            stepper.ampere_cheb_accept_tol = float(self.config.galerkin_accept_tol)
        else:
            stepper = None

        for step in range(int(step_count)):
            result = step_direct_case(plan, state) if stepper is None else stepper.step(plan, state)
            endpoint_time = float((step + 1) * dt)
            state = replace(
                result.state,
                time=endpoint_time,
                step=step + 1,
            )
            exact = self.mms.exact_distribution(endpoint_time)
            max_distribution_error = max(
                max_distribution_error,
                _relative_norm(self.compact_distribution(np.asarray(state.distribution)) - exact, exact),
            )
            field_source, _ohm_source, _kinetic_source = self.sources(endpoint_time)
            exact_workflow_fields = self.solve_fields(
                endpoint_time,
                self.exact_distribution_full(endpoint_time),
                field_source=field_source,
            )
            max_field_error = max(
                max_field_error,
                _field_relative_error(
                    state.fields,
                    exact_workflow_fields,
                    names=("phi", "apar"),
                    scale_floor=1.0,
                ),
            )

        exact_final = self.mms.exact_distribution(float(self.config.final_time))
        final_error = _relative_norm(
            self.compact_distribution(np.asarray(state.distribution)) - exact_final,
            exact_final,
        )
        return {
            "steps": int(step_count),
            "dt": dt,
            "scheme": str(scheme),
            "distribution": {
                "relative_l2": float(final_error),
                "max_relative_l2": float(max_distribution_error),
            },
            "fields_vs_exact_workflow": {
                "max_phi_apar_relative_l2": float(max_field_error),
            },
            "field_galerkin": None if stepper is None else self._runner_galerkin_report(stepper),
        }

    def sources(self, t: float) -> tuple[MaxwellFieldInputs, OhmInputs, np.ndarray]:
        key = round(float(t), 14)
        if key not in self._source_cache:
            exact_distribution = self.exact_distribution_full(float(t))
            field_source = self._field_source_for_exact_distribution(float(t), exact_distribution)
            exact_fields = self.solve_fields(float(t), exact_distribution, field_source=field_source)
            exact_fields = replace(exact_fields, epar=self._exact_fields_on_field_mesh(float(t)).epar)
            pre_dynamic_rhs = self.pre_dynamic_rhs(exact_distribution, exact_fields)
            base_ohm_inputs = build_ohm_inputs_from_distribution(
                self.jnp.asarray(exact_distribution, dtype=self.jnp.float64),
                self.jnp.asarray(pre_dynamic_rhs, dtype=self.jnp.float64),
                self.ohm_arrays,
            )
            ohm_source = self._ohm_source_for_exact_epar(float(t), base_ohm_inputs)
            kinetic_source = (
                self.exact_distribution_time_derivative_full(float(t))
                - self.kinetic_rhs(exact_distribution, exact_fields)
            )
            self._source_cache[key] = (
                field_source,
                ohm_source,
                np.asarray(kinetic_source, dtype=np.float64),
            )
        return self._source_cache[key]

    def solve_fields(
        self,
        t: float,
        distribution: np.ndarray,
        *,
        field_source: MaxwellFieldInputs | None = None,
    ) -> FieldState:
        fields, _inputs = self.solve_fields_with_inputs(
            t,
            distribution,
            field_source=field_source,
        )
        return fields

    def solve_fields_with_inputs(
        self,
        t: float,
        distribution: np.ndarray,
        *,
        field_source: MaxwellFieldInputs | None = None,
    ) -> tuple[FieldState, MaxwellFieldInputs]:
        inputs = self.field_inputs(t, distribution, field_source=field_source)
        return self.solve_fields_exact_from_inputs(inputs), inputs

    def field_inputs(
        self,
        t: float,
        distribution: np.ndarray,
        *,
        field_source: MaxwellFieldInputs | None = None,
    ) -> MaxwellFieldInputs:
        if field_source is None:
            field_source, _ohm_source, _kinetic_source = self.sources(float(t))
        base = build_maxwell_field_inputs(self._distribution_on_field_mesh(distribution), self.field_arrays)
        return MaxwellFieldInputs(
            co_qn=base.co_qn,
            b_qn=base.b_qn + field_source.b_qn,
            b_amps_law=base.b_amps_law + field_source.b_amps_law,
            b_bpar=base.b_bpar + field_source.b_bpar,
        )

    def solve_fields_exact_from_inputs(self, inputs: MaxwellFieldInputs) -> FieldState:
        if self.config.field_solver == "direct":
            outputs = solve_field_stage_direct(inputs, self.direct_static, self.caches)
        else:
            outputs = solve_field_stage(inputs, self.static, self.caches, policy=self.policy)
        return FieldState(
            phi=np.asarray(outputs.phi, dtype=np.float64),
            apar=np.asarray(outputs.apar, dtype=np.float64),
            bpar=np.asarray(outputs.bpar, dtype=np.float64),
            epar=None if outputs.epar is None else np.asarray(outputs.epar, dtype=np.float64),
        )

    def kinetic_rhs(self, distribution: np.ndarray, fields: FieldState) -> np.ndarray:
        pre_dynamic = self.pre_dynamic_rhs(distribution, fields)
        dynamic = build_dynamic_kinetic_rhs(
            KineticTermInputs(
                distribution=self.jnp.asarray(distribution, dtype=self.jnp.float64),
                fields={"epar": self.jnp.asarray(fields.epar, dtype=self.jnp.float64)},
                static_arrays=self.induction_arrays,
            ),
            induction_plan=self.induction_plan,
        )
        return np.asarray(pre_dynamic + dynamic.dynamic, dtype=np.float64)

    def pre_dynamic_rhs(self, distribution: np.ndarray, fields: FieldState) -> np.ndarray:
        import jax.numpy as jnp

        distribution_jax = jnp.asarray(distribution, dtype=jnp.float64)
        collision = {
            "collision_target": jnp.zeros_like(distribution_jax),
            "collision_frequency": jnp.zeros_like(distribution_jax),
        }
        result = build_pre_dynamic_kinetic_rhs(
            KineticTermInputs(
                distribution=distribution_jax,
                fields={
                    "phi": jnp.asarray(fields.phi, dtype=jnp.float64),
                    "apar": jnp.asarray(fields.apar, dtype=jnp.float64),
                    "bpar": jnp.asarray(fields.bpar, dtype=jnp.float64),
                },
                static_arrays=self.static_arrays,
            ),
            KineticTermInputs(
                distribution=distribution_jax,
                static_arrays=collision,
            ),
            static_plan=self.static_plan,
            collision_plan=self.collision_plan,
        )
        return np.asarray(result.pre_dynamic, dtype=np.float64)

    def exact_distribution_full(self, t: float) -> np.ndarray:
        return np.asarray(self._distribution_on_field_mesh(self.mms.exact_distribution(float(t))), dtype=np.float64)

    def exact_distribution_time_derivative_full(self, t: float) -> np.ndarray:
        return np.asarray(
            self._distribution_on_field_mesh(self.mms.exact_distribution_time_derivative(float(t))),
            dtype=np.float64,
        )

    def compact_distribution(self, distribution: np.ndarray) -> np.ndarray:
        distribution = np.asarray(distribution, dtype=np.float64)
        return distribution[:, :, self.inner0, :, :]

    def _field_source_for_exact_distribution(
        self,
        t: float,
        exact_distribution: np.ndarray,
    ) -> MaxwellFieldInputs:
        import jax.numpy as jnp

        moment_inputs = build_maxwell_field_inputs(
            self._distribution_on_field_mesh(exact_distribution),
            self.field_arrays,
        )
        exact_fields = self._exact_fields_on_field_mesh(float(t))
        zero = jnp.zeros_like(moment_inputs.b_qn)
        target_b_qn = []
        target_b_amp = []
        for phi_index in range(int(self.config.n_phi)):
            qn_request = assemble_quasineutrality_request(
                moment_inputs.co_qn[phi_index],
                zero[phi_index],
                self.static,
                self.caches,
            )
            amp_request = assemble_ampere_request(zero[phi_index], self.static, self.caches)
            target_b_qn.append(
                field_matvec_batched(
                    qn_request.coeffs,
                    jnp.asarray(exact_fields.phi[phi_index : phi_index + 1], dtype=jnp.float64),
                    self.static,
                )[0]
            )
            target_b_amp.append(
                field_matvec_batched(
                    amp_request.coeffs,
                    jnp.asarray(exact_fields.apar[phi_index : phi_index + 1], dtype=jnp.float64),
                    self.static,
                )[0]
            )
        return MaxwellFieldInputs(
            co_qn=jnp.zeros_like(moment_inputs.co_qn),
            b_qn=jnp.stack(target_b_qn, axis=0) - moment_inputs.b_qn,
            b_amps_law=jnp.stack(target_b_amp, axis=0) - moment_inputs.b_amps_law,
            b_bpar=jnp.asarray(exact_fields.bpar, dtype=jnp.float64) - moment_inputs.b_bpar,
        )

    def _ohm_source_for_exact_epar(self, t: float, base_ohm_inputs: OhmInputs) -> OhmInputs:
        import jax.numpy as jnp

        exact_fields = self._exact_fields_on_field_mesh(float(t))
        zero = jnp.zeros_like(base_ohm_inputs.b_ohm)
        target_b_ohm = []
        for phi_index in range(int(self.config.n_phi)):
            request = assemble_ohm_request(
                base_ohm_inputs.lambda_ohm[phi_index],
                zero[phi_index],
                self.static,
                self.caches,
            )
            target_b_ohm.append(
                field_matvec_batched(
                    request.coeffs,
                    jnp.asarray(exact_fields.epar[phi_index : phi_index + 1], dtype=jnp.float64),
                    self.static,
                )[0]
            )
        return OhmInputs(
            lambda_ohm=jnp.zeros_like(base_ohm_inputs.lambda_ohm),
            b_ohm=jnp.stack(target_b_ohm, axis=0) - base_ohm_inputs.b_ohm,
        )

    def _exact_fields_on_field_mesh(self, t: float) -> FieldState:
        fields = _eval_fields_on_points(self.mms, float(t), self.r, self.z, self.phi_axis)
        boundary = self.inner0_complement()

        def zero_boundary(value: np.ndarray) -> np.ndarray:
            out = np.asarray(value, dtype=np.float64).copy()
            out[:, boundary] = 0.0
            return out

        return FieldState(
            phi=zero_boundary(fields.phi),
            apar=zero_boundary(fields.apar),
            bpar=zero_boundary(fields.bpar),
            epar=zero_boundary(fields.epar),
        )

    def inner0_complement(self) -> np.ndarray:
        mask = np.ones((int(self.static.field_solver_arrays["n_points"]),), dtype=bool)
        mask[self.inner0] = False
        return np.flatnonzero(mask)

    def _distribution_on_field_mesh(self, distribution: np.ndarray):
        import jax.numpy as jnp

        distribution = np.asarray(distribution, dtype=np.float64)
        if distribution.shape[2] == int(self.static.field_solver_arrays["n_points"]):
            return jnp.asarray(distribution, dtype=jnp.float64)
        full = np.zeros(
            (
                int(self.config.n_phi),
                2,
                int(self.static.field_solver_arrays["n_points"]),
                int(self.config.n_vp),
                int(self.config.n_mu),
            ),
            dtype=np.float64,
        )
        full[:, :, self.inner0, :, :] = distribution
        return jnp.asarray(full, dtype=jnp.float64)

    def _field_input_arrays(self) -> dict[str, Any]:
        import jax.numpy as jnp

        n_points = int(self.static.field_solver_arrays["n_points"])
        vp = np.asarray(self.mms.grid.vp, dtype=np.float64)
        mu = np.asarray(self.mms.grid.mu, dtype=np.float64)
        vp_weights = np.ones((int(self.config.n_vp),), dtype=np.float64)
        mu_weights = np.ones((int(self.config.n_mu),), dtype=np.float64)
        return {
            "vp": jnp.asarray(vp, dtype=jnp.float64),
            "mu": jnp.asarray(mu, dtype=jnp.float64),
            "vp_weights": jnp.asarray(vp_weights, dtype=jnp.float64),
            "mu_weights": jnp.asarray(mu_weights, dtype=jnp.float64),
            "jacobian": jnp.ones((n_points,), dtype=jnp.float64),
            "abs_b": jnp.ones((n_points,), dtype=jnp.float64),
            "curl_normb_y": jnp.zeros((n_points,), dtype=jnp.float64),
            "is_compute": jnp.ones((n_points,), dtype=jnp.float64),
            "prefac_co_qn": jnp.asarray([1.0, 1.0], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "prefac_b_amp": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "prefac_b_bpar": jnp.asarray([0.25, 0.25], dtype=jnp.float64),
        }

    def _static_vlasov_arrays(self) -> dict[str, Any]:
        import jax.numpy as jnp

        vp = np.asarray(self.mms.grid.vp, dtype=np.float64)
        vp_coefficient = 0.02 * vp[None, None, None, :, None]
        n_points = int(self.static.field_solver_arrays["n_points"])
        field_indices = np.arange(n_points, dtype=np.int32)[:, None]
        field_weights = np.ones_like(field_indices, dtype=np.float64)
        return {
            "vp": jnp.asarray(vp, dtype=jnp.float64),
            "vp_advection": jnp.asarray(vp_coefficient, dtype=jnp.float64),
            "dphi": jnp.asarray(2.0 * np.pi / float(self.config.n_phi), dtype=jnp.float64),
            "phi_advection": jnp.asarray(0.05, dtype=jnp.float64),
            "field_vp_advection_field": "phi",
            "field_interp_indices": jnp.asarray(field_indices, dtype=jnp.int32),
            "field_interp_weights": jnp.asarray(field_weights, dtype=jnp.float64),
        }

    def _induction_arrays(self) -> dict[str, Any]:
        import jax.numpy as jnp

        coefficient = np.full(
            (
                1,
                2,
                1,
                int(self.config.n_vp),
                int(self.config.n_mu),
            ),
            0.05,
            dtype=np.float64,
        )
        return {"epar_coefficient": jnp.asarray(coefficient, dtype=jnp.float64)}

    def _ohm_arrays(self) -> dict[str, Any]:
        import jax.numpy as jnp

        n_points = int(self.static.field_solver_arrays["n_points"])
        return {
            "vp": jnp.asarray(self.mms.grid.vp, dtype=jnp.float64),
            "vp_weights": jnp.ones((int(self.config.n_vp),), dtype=jnp.float64),
            "mu_weights": jnp.ones((int(self.config.n_mu),), dtype=jnp.float64),
            "lambda_prefactors": jnp.asarray([1.0, 1.0], dtype=jnp.float64),
            "b_prefactors": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "abs_b": jnp.ones((n_points,), dtype=jnp.float64),
            "curl_normb_y": jnp.zeros((n_points,), dtype=jnp.float64),
            "is_compute": jnp.ones((n_points,), dtype=jnp.float64),
            "not_in_target": jnp.ones((n_points,), dtype=jnp.float64),
        }

    def _static_model(self) -> StaticModel:
        return StaticModel(
            kinetic_static_arrays={
                "static": self.static_arrays,
                "collision": {
                    "collision_target": self.jnp.zeros(
                        (
                            int(self.config.n_phi),
                            2,
                            int(self.static.field_solver_arrays["n_points"]),
                            int(self.config.n_vp),
                            int(self.config.n_mu),
                        ),
                        dtype=self.jnp.float64,
                    ),
                    "collision_frequency": self.jnp.zeros(
                        (
                            int(self.config.n_phi),
                            2,
                            int(self.static.field_solver_arrays["n_points"]),
                            int(self.config.n_vp),
                            int(self.config.n_mu),
                        ),
                        dtype=self.jnp.float64,
                    ),
                },
                "induction": self.induction_arrays,
            },
            ohm_arrays=self.ohm_arrays,
            field_inputs_static=self.field_arrays,
            field_static=self.direct_static if self.config.field_solver == "direct" else self.static,
            field_caches=self.caches,
            plans={
                "static_vlasov": self.static_plan,
                "collision": self.collision_plan,
                "induction": self.induction_plan,
            },
            policies={
                "field": {
                    "solver": self.config.field_solver,
                    "policy": self.policy,
                }
            },
        )

    def _runner_galerkin_report(self, runner: SectionedRk4Runner) -> dict[str, Any]:
        qn_total = sum(int(value) for value in runner.qn_galerkin_stats.values())
        amp_total = sum(int(value) for value in runner.ampere_cheb_stats.values())
        total = qn_total + amp_total
        accepted = int(runner.qn_galerkin_stats["approx_accepted"]) + int(
            runner.ampere_cheb_stats["approx_accepted"]
        )
        return {
            "rank": int(self.config.galerkin_rank),
            "order": int(self.config.galerkin_order),
            "accept_tol": float(self.config.galerkin_accept_tol),
            "quasineutrality": dict(runner.qn_galerkin_stats),
            "ampere": dict(runner.ampere_cheb_stats),
            "total": total,
            "acceptance_rate": 0.0 if total == 0 else float(accepted) / float(total),
        }


def _build_rectangular_field_hierarchy(n_r: int, n_z: int, *, levels: int) -> list[dict[str, Any]]:
    if int(levels) < 1:
        raise ValueError("levels must be positive")
    cart_i, cart_j = np.meshgrid(
        np.arange(0, int(n_r) + 2, dtype=np.int32),
        np.arange(0, int(n_z) + 2, dtype=np.int32),
        indexing="ij",
    )
    cart_i = cart_i.ravel()
    cart_j = cart_j.ravel()
    pinfo = np.where(
        (cart_i > 0) & (cart_i < int(n_r) + 1) & (cart_j > 0) & (cart_j < int(n_z) + 1),
        1,
        2,
    ).astype(np.int32)
    spacing = 1.0 / float(int(n_r) + 1)
    out: list[dict[str, Any]] = []
    for level_index in range(int(levels)):
        pinfo = complete_inner_stencils(cart_i, cart_j, pinfo)
        out.append(
            make_host_level(
                cart_i,
                cart_j,
                pinfo,
                spacing=spacing * float(2**level_index),
                level_index=level_index,
            )
        )
        if level_index == int(levels) - 1:
            break
        transfer = coarsen_cut_cell_geometry(cart_i, cart_j, pinfo)
        fine = out[-1]
        cart_i = transfer["coarse_cart_i"]
        cart_j = transfer["coarse_cart_j"]
        pinfo = complete_inner_stencils(cart_i, cart_j, transfer["coarse_pinfo"])
        fine_to_coarse = transfer["fine_to_coarse"]
        fine["fine_to_coarse"] = fine_to_coarse
        counts = np.bincount(fine_to_coarse, minlength=int(cart_i.size)).astype(np.float64)
        fine["restriction_weights"] = (1.0 / counts[fine_to_coarse]).astype(np.float64)
        fine["coarse_n_points"] = int(cart_i.size)
        attach_inner_restriction(fine, pinfo, fine_to_coarse)
    return out


def _field_grid_coordinates(level: dict[str, Any], parameters: GenexMMSParameters) -> tuple[np.ndarray, np.ndarray]:
    h = float(level["spacing"])
    radial_extent = float(parameters.rhomax) - float(parameters.rhomin)
    r = float(parameters.rhomin) + np.asarray(level["cart_i"], dtype=np.float64) * h * radial_extent
    z = np.asarray(level["cart_j"], dtype=np.float64) * h
    return r, z


def _eval_fields_on_points(mms: GenexSlabMMS, t: float, r: np.ndarray, z: np.ndarray, phi: np.ndarray) -> FieldState:
    return FieldState(
        phi=_eval_formula_on_points(mms, "mms_solution_es_pot", "mms_solution_es_pot", t, r, z, phi),
        apar=_eval_formula_on_points(mms, "mms_solution_a_par", "mms_solution_a_par", t, r, z, phi),
        bpar=_eval_formula_on_points(mms, "mms_solution_b_par", "mms_solution_b_par", t, r, z, phi),
        epar=_eval_formula_on_points(mms, "mms_solution_e_par", "mms_solution_e_par", t, r, z, phi),
    )


def _eval_field_sources_on_points(mms: GenexSlabMMS, t: float, r: np.ndarray, z: np.ndarray, phi: np.ndarray) -> FieldState:
    return FieldState(
        phi=_eval_formula_on_points(mms, "mms_source_es_pot", "mms_source_es_pot", t, r, z, phi),
        apar=_eval_formula_on_points(mms, "mms_source_a_par", "mms_source_a_par", t, r, z, phi),
        bpar=_eval_formula_on_points(mms, "mms_source_b_par", "mms_source_b_par", t, r, z, phi),
        epar=_eval_formula_on_points(mms, "mms_source_e_par", "mms_source_e_par", t, r, z, phi),
    )


def _eval_density_coefficient_on_points(mms: GenexSlabMMS, t: float, r: np.ndarray, z: np.ndarray, phi: np.ndarray) -> np.ndarray:
    ions = _eval_formula_on_points(mms, "mms_density_ions", "mms_density_ions", t, r, z, phi)
    electrons = _eval_formula_on_points(mms, "mms_density_electrons", "mms_density_electrons", t, r, z, phi)
    return ions + electrons


def _eval_formula_on_points(
    mms: GenexSlabMMS,
    formula_name: str,
    result_name: str,
    t: float,
    r: np.ndarray,
    z: np.ndarray,
    phi: np.ndarray,
) -> np.ndarray:
    variables = mms._base_variables(t)
    variables.update(
        {
            "R": np.asarray(r, dtype=np.float64)[None, :],
            "Z": np.asarray(z, dtype=np.float64)[None, :],
            "phi": np.asarray(phi, dtype=np.float64)[:, None],
        }
    )
    return np.asarray(mms.formulas[formula_name].evaluate(variables)[result_name], dtype=np.float64)


def _field_metric(numerical: np.ndarray, exact: np.ndarray) -> dict[str, float]:
    error = np.asarray(numerical, dtype=np.float64) - np.asarray(exact, dtype=np.float64)
    reference = np.asarray(exact, dtype=np.float64)
    return {
        "max_abs_inner": float(np.max(np.abs(error))) if error.size else float("nan"),
        "rms_inner": float(np.sqrt(np.mean(error * error))) if error.size else float("nan"),
        "relative_l2_inner": _relative_norm(error, reference),
    }


def _observed_orders(n_values, errors) -> list[float]:
    return [
        float(np.log(errors[index - 1] / errors[index]) / np.log(float(n_values[index]) / float(n_values[index - 1])))
        for index in range(1, len(errors))
    ]


def _error_orders(spacings, errors) -> list[float]:
    spacings = np.asarray(spacings, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    return [
        float(np.log(errors[index - 1] / errors[index]) / np.log(spacings[index - 1] / spacings[index]))
        for index in range(1, errors.size)
    ]


def _max_float(value) -> float:
    return float(np.max(np.asarray(value, dtype=np.float64)))


def _max_int(value) -> int:
    return int(np.max(np.asarray(value, dtype=np.int32)))


def _run_rk_scheme(mms: GenexSlabMMS, config: GenexSlabMMSConfig, *, scheme: str) -> dict[str, Any]:
    errors = []
    dts = []
    galerkin = _GalerkinFieldTracker(config) if scheme == "rk4_galerkin" else None
    for step_count in config.step_counts:
        state, stats = _integrate_mms(mms, config, step_count=step_count, galerkin=galerkin)
        exact = mms.exact_distribution(config.final_time)
        error = _relative_norm(np.asarray(state.distribution) - exact, exact)
        errors.append(float(error))
        dts.append(float(config.final_time) / float(step_count))
        if galerkin is not None:
            galerkin.reset()

    orders = [
        float(np.log(errors[index - 1] / errors[index]) / np.log(dts[index - 1] / dts[index]))
        for index in range(1, len(errors))
    ]
    return {
        "scheme": scheme,
        "errors": errors,
        "dts": dts,
        "observed_orders": orders,
        "observed_order": float(min(orders)) if orders else float("nan"),
        "final_error": float(errors[-1]),
        "field_galerkin": stats if scheme == "rk4_galerkin" else None,
        "ok": bool(
            errors[-1] <= float(config.final_error_tol)
            and (not orders or min(orders) >= float(config.min_observed_order))
        ),
    }


def _integrate_mms(
    mms: GenexSlabMMS,
    config: GenexSlabMMSConfig,
    *,
    step_count: int,
    galerkin: "_GalerkinFieldTracker | None",
) -> tuple[DynamicState, dict[str, Any] | None]:
    state = DynamicState(
        time=0.0,
        step=0,
        distribution=mms.exact_distribution(0.0),
        fields=mms.exact_fields(0.0),
    )
    dt = float(config.final_time) / float(step_count)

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
        exact_fields = mms.exact_fields(float(t))
        fields = exact_fields if galerkin is None else galerkin.solve(float(t), exact_fields)
        return SimpleNamespace(
            t=float(t),
            state=replace(stage_state, fields=fields),
            stage_index=stage_index,
        )

    def stage_evaluator(stage_inputs):
        derivative = mms.exact_distribution_time_derivative(stage_inputs.t)
        exact_stage = mms.exact_distribution(stage_inputs.t)
        return SimpleNamespace(
            full=SimpleNamespace(total=derivative),
            diagnostics={
                "stage_index": int(stage_inputs.stage_index),
                "stage_time": float(stage_inputs.t),
                "relative_distribution_error": _relative_norm(
                    np.asarray(stage_inputs.state.distribution) - exact_stage,
                    exact_stage,
                ),
            },
        )

    for step in range(int(step_count)):
        result = step_kinetic_field_rk(
            state,
            t0=state.time,
            dt=dt,
            args=None,
            state_update=state_update,
            stage_input_builder=stage_input_builder,
            stage_evaluator=stage_evaluator,
            stepper=RK4_3_8_STEPPER,
        )
        endpoint_time = float((step + 1) * dt)
        endpoint_fields = mms.exact_fields(endpoint_time)
        if galerkin is not None:
            galerkin.remember_endpoint(endpoint_time, endpoint_fields)
        state = replace(
            result.state,
            time=endpoint_time,
            step=step + 1,
            fields=endpoint_fields,
        )
    return state, None if galerkin is None else galerkin.report()


class _GalerkinFieldTracker:
    """Identity-operator Galerkin predictor for the MMS field trajectory."""

    def __init__(self, config: GenexSlabMMSConfig):
        self.rank = int(config.galerkin_rank)
        self.order = int(config.galerkin_order)
        self.accept_tol = float(config.galerkin_accept_tol)
        self.error_scale_floor = float(config.galerkin_error_scale_floor)
        self.history: list[tuple[float, FieldState]] = []
        self.reset_stats()

    def reset(self) -> None:
        self.history = []
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = {
            "exact": 0,
            "accepted": 0,
            "fallback": 0,
            "max_candidate_relative_error": 0.0,
        }

    def solve(self, t: float, exact: FieldState) -> FieldState:
        if len(self.history) <= max(self.rank, self.order):
            self.stats["exact"] += 1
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
        self.stats["max_candidate_relative_error"] = max(
            float(self.stats["max_candidate_relative_error"]),
            float(relative),
        )
        if np.isfinite(relative) and relative <= self.accept_tol:
            self.stats["accepted"] += 1
            return candidate
        self.stats["fallback"] += 1
        return exact

    def remember_endpoint(self, t: float, fields: FieldState) -> None:
        self.history.append((float(t), fields))
        max_len = max(self.rank, self.order) + 2
        if len(self.history) > max_len:
            self.history = self.history[-max_len:]

    def report(self) -> dict[str, Any]:
        total = self.stats["exact"] + self.stats["accepted"] + self.stats["fallback"]
        return {
            **self.stats,
            "total": total,
            "acceptance_rate": 0.0 if total == 0 else float(self.stats["accepted"]) / float(total),
            "rank": self.rank,
            "order": self.order,
            "accept_tol": self.accept_tol,
            "error_scale_floor": self.error_scale_floor,
        }


def _formula_consistency_report(mms: GenexSlabMMS) -> dict[str, Any]:
    t = 0.37 * float(mms.config.final_time)
    fields = mms.exact_fields(t)
    sources = mms.field_sources(t)
    densities = mms.densities(t)
    kinetic_sources = mms.kinetic_sources(t)
    dfdt = mms.exact_distribution_time_derivative(t)
    checks = {
        "field_finite": _all_field_finite(fields) and _all_field_finite(sources),
        "density_finite": all(np.all(np.isfinite(value)) for value in densities.values()),
        "kinetic_source_finite": bool(np.all(np.isfinite(kinetic_sources))),
        "dfdt_finite": bool(np.all(np.isfinite(dfdt))),
        "epar_matches_d_apar_dt": _epar_time_derivative_error(mms, t),
    }
    return {
        **checks,
        "ok": bool(
            checks["field_finite"]
            and checks["density_finite"]
            and checks["kinetic_source_finite"]
            and checks["dfdt_finite"]
            and checks["epar_matches_d_apar_dt"] <= 5.0e-7
        ),
    }


def _extrapolate_field_state(
    history: list[tuple[float, FieldState]],
    t: float,
    *,
    order: int,
) -> FieldState:
    count = min(int(order) + 1, len(history))
    selected = history[-count:]
    times = np.asarray([item[0] for item in selected], dtype=np.float64)
    return FieldState(
        phi=_poly_extrapolate(times, [item[1].phi for item in selected], t),
        apar=_poly_extrapolate(times, [item[1].apar for item in selected], t),
        bpar=_poly_extrapolate(times, [item[1].bpar for item in selected], t),
        epar=_poly_extrapolate(times, [item[1].epar for item in selected], t),
    )


def _identity_galerkin_correct(
    predicted: FieldState,
    exact: FieldState,
    history: list[tuple[float, FieldState]],
    *,
    rank: int,
) -> FieldState:
    if rank <= 0:
        return predicted

    def correct(name: str):
        x0 = np.asarray(getattr(predicted, name), dtype=np.float64)
        target = np.asarray(getattr(exact, name), dtype=np.float64)
        basis_values = [
            np.asarray(getattr(item[1], name), dtype=np.float64)
            for item in history[-rank:]
        ]
        if len(basis_values) < rank:
            return x0
        columns = [
            basis_values[index] - basis_values[index - 1]
            for index in range(1, len(basis_values))
        ]
        columns.append(basis_values[-1] - x0)
        matrix = np.stack([column.ravel() for column in columns], axis=1)
        rhs = (target - x0).ravel()
        coeff, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
        return x0 + (matrix @ coeff).reshape(x0.shape)

    return FieldState(
        phi=correct("phi"),
        apar=correct("apar"),
        bpar=correct("bpar"),
        epar=correct("epar"),
    )


def _poly_extrapolate(times: np.ndarray, values: list[np.ndarray], t: float) -> np.ndarray:
    if len(values) == 1:
        return np.asarray(values[0], dtype=np.float64)
    result = np.zeros_like(np.asarray(values[0], dtype=np.float64))
    for i, time_i in enumerate(times):
        weight = 1.0
        for j, time_j in enumerate(times):
            if i != j:
                weight *= (float(t) - float(time_j)) / (float(time_i) - float(time_j))
        result = result + weight * np.asarray(values[i], dtype=np.float64)
    return result


def _field_relative_error(
    candidate: FieldState,
    exact: FieldState,
    *,
    names: tuple[str, ...] = ("phi", "apar", "bpar", "epar"),
    scale_floor: float = 1.0e-300,
) -> float:
    numerator = 0.0
    denominator = 0.0
    for name in names:
        candidate_value = np.asarray(getattr(candidate, name), dtype=np.float64)
        exact_value = np.asarray(getattr(exact, name), dtype=np.float64)
        numerator += float(np.linalg.norm((candidate_value - exact_value).ravel()) ** 2)
        denominator += float(np.linalg.norm(exact_value.ravel()) ** 2)
    return float(np.sqrt(numerator) / max(np.sqrt(denominator), float(scale_floor), 1.0e-300))


def _epar_time_derivative_error(mms: GenexSlabMMS, t: float) -> float:
    h = 1.0e-6
    apar_plus = np.asarray(mms.exact_fields(t + h).apar, dtype=np.float64)
    apar_minus = np.asarray(mms.exact_fields(t - h).apar, dtype=np.float64)
    d_apar_dt = (apar_plus - apar_minus) / (2.0 * h)
    epar = np.asarray(mms.exact_fields(t).epar, dtype=np.float64)
    return _relative_norm(d_apar_dt - epar, epar)


def _all_field_finite(fields: FieldState) -> bool:
    return all(
        np.all(np.isfinite(np.asarray(value)))
        for value in (fields.phi, fields.apar, fields.bpar, fields.epar)
    )


def _relative_norm(error, reference) -> float:
    error_norm = np.linalg.norm(np.asarray(error).ravel())
    reference_norm = np.linalg.norm(np.asarray(reference).ravel())
    return float(error_norm / max(reference_norm, 1.0e-300))


def _validate_config(config: GenexSlabMMSConfig) -> None:
    _slab_phi_axis(int(config.n_phi), shift_fraction=float(config.phi_shift_fraction))
    if len(config.step_counts) < 2:
        raise ValueError("at least two step counts are required")
    if any(int(count) <= 0 for count in config.step_counts):
        raise ValueError("step counts must be positive")
    if tuple(sorted(config.step_counts)) != tuple(config.step_counts):
        raise ValueError("step counts must be sorted from coarse to fine")
    slab_root = Path(config.formula_root) / "slab"
    if not slab_root.exists():
        raise FileNotFoundError(f"GENEX MMS slab formula directory not found: {slab_root}")


def _validate_full_workflow_config(config: GenexSlabFullWorkflowMMSConfig) -> None:
    _slab_phi_axis(int(config.n_phi), shift_fraction=float(config.phi_shift_fraction))
    if len(config.step_counts) < 2:
        raise ValueError("at least two step counts are required")
    if any(int(count) <= 0 for count in config.step_counts):
        raise ValueError("step counts must be positive")
    if tuple(sorted(config.step_counts)) != tuple(config.step_counts):
        raise ValueError("step counts must be sorted from coarse to fine")
    if int(config.n_vp) < 5:
        raise ValueError("full-workflow MMS requires at least five vp points for the fourth-order stencil")
    if int(config.n_mu) < 1:
        raise ValueError("full-workflow MMS requires at least one mu point")
    if config.field_solver not in {"direct", "gmg"}:
        raise ValueError("field_solver must be 'direct' or 'gmg'")
    if config.field_solver == "gmg" and int(config.field_levels) < 2:
        raise ValueError("GMG full-workflow MMS requires field_levels >= 2")
    if not config.time_schemes:
        raise ValueError("at least one full-workflow time scheme is required")
    unsupported = set(config.time_schemes) - {"rk4", "rk4_galerkin"}
    if unsupported:
        raise ValueError(f"unsupported full-workflow time scheme(s): {sorted(unsupported)}")
    if int(config.galerkin_rank) < 0:
        raise ValueError("galerkin_rank must be non-negative")
    if int(config.galerkin_order) < 0:
        raise ValueError("galerkin_order must be non-negative")
    if float(config.galerkin_accept_tol) < 0.0:
        raise ValueError("galerkin_accept_tol must be non-negative")
    slab_root = Path(config.formula_root) / "slab"
    if not slab_root.exists():
        raise FileNotFoundError(f"GENEX MMS slab formula directory not found: {slab_root}")


def _read_fortran_assignments(path: Path) -> list[tuple[str, str]]:
    statements = []
    current = ""
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        continued = line.endswith("&")
        line = line[:-1].strip() if continued else line
        if line.startswith("&"):
            line = line[1:].strip()
        current = f"{current} {line}".strip()
        if continued:
            continue
        if "=" not in current:
            raise ValueError(f"unsupported GENEX MMS statement in {path}: {current!r}")
        name, expression = current.split("=", 1)
        statements.append((name.strip(), expression.strip()))
        current = ""
    if current:
        raise ValueError(f"unterminated GENEX MMS continuation in {path}: {current!r}")
    return statements


def _translate_fortran_expression(expression: str) -> str:
    translated = expression.replace("_GP", "")
    translated = re.sub(
        r"(?P<num>(?:\d+\.\d*|\d+|\.\d+))[dD](?P<exp>[+-]?\d+)",
        r"\g<num>e\g<exp>",
        translated,
    )
    translated = re.sub(r"\bPi\b", "np.pi", translated)
    replacements = {
        "Cos": "np.cos",
        "Sin": "np.sin",
        "Sqrt": "np.sqrt",
        "exp": "np.exp",
    }
    for source, target in replacements.items():
        translated = re.sub(rf"\b{source}\s*\(", f"{target}(", translated)
    return translated


def _safe_eval_environment() -> dict[str, Any]:
    return {
        "np": np,
        "abs": np.abs,
        "max": np.maximum,
        "min": np.minimum,
    }
