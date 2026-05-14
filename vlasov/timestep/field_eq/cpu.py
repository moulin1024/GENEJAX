"""CPU electrostatic field-equation solve using paccx assembly and PyAMG."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyamg

from paccx_py.equilibrium_adapter import equilibrium_mesh_as_paccx_mesh
from paccx_py.field_eq import (
    BND_TYPE_DIRICHLET_IMMERSED,
    BND_TYPE_DIRICHLET_ZERO,
    BND_TYPE_NEUMANN,
    build_paccx_system,
)


@dataclass(frozen=True)
class FieldSolveResult:
    potential: np.ndarray
    elapsed_s: float
    info: tuple[int, ...]
    residual_norm: tuple[float, ...]
    iterations: tuple[int, ...]


@dataclass(frozen=True)
class AmpereSolveResult:
    parallel_vector_potential: np.ndarray
    elapsed_s: float
    info: tuple[int, ...]
    residual_norm: tuple[float, ...]
    iterations: tuple[int, ...]


@dataclass(frozen=True)
class OhmsLawSolveResult:
    parallel_electric_field: np.ndarray
    elapsed_s: float
    info: tuple[int, ...]
    residual_norm: tuple[float, ...]
    iterations: tuple[int, ...]


@dataclass(frozen=True)
class LinearSolveResult:
    solution: np.ndarray
    elapsed_s: float
    info: int
    residual_norm: float
    relative_residual: float
    iterations: int


def build_amg_preconditioner(matrix: Any, *, amg: str) -> Any:
    """Build a PyAMG preconditioner for a CSR matrix."""

    if amg == "ruge_stuben":
        ml = pyamg.ruge_stuben_solver(matrix)
    elif amg == "smoothed_aggregation":
        ml = pyamg.smoothed_aggregation_solver(matrix)
    else:
        raise ValueError("field_solve.amg must be 'smoothed_aggregation' or 'ruge_stuben'")
    return ml.aspreconditioner()


def solve_csr_pyamg_fgmres(
    matrix: Any,
    rhs: np.ndarray,
    *,
    preconditioner: Any | None = None,
    amg: str = "smoothed_aggregation",
    tol: float = 1.0e-10,
    maxiter: int = 200,
    restart: int = 30,
) -> LinearSolveResult:
    """Solve one CSR system with PyAMG-preconditioned FGMRES."""

    M = preconditioner if preconditioner is not None else build_amg_preconditioner(matrix, amg=amg)
    residuals: list[float] = []
    t0 = time.perf_counter()
    x, info = pyamg.krylov.fgmres(
        matrix,
        np.asarray(rhs, dtype=np.float64),
        tol=float(tol),
        restart=int(restart),
        maxiter=int(maxiter),
        M=M,
        residuals=residuals,
    )
    elapsed = time.perf_counter() - t0
    residual = np.asarray(matrix @ x - rhs, dtype=np.float64)
    residual_norm = float(np.linalg.norm(residual))
    relative = residual_norm / max(float(np.linalg.norm(rhs)), 1.0e-300)
    return LinearSolveResult(
        solution=np.asarray(x, dtype=np.float64),
        elapsed_s=elapsed,
        info=int(info),
        residual_norm=float(residuals[-1]) if residuals else residual_norm,
        relative_residual=relative,
        iterations=int(len(residuals)),
    )


class CpuFieldEquationSolver:
    """CPU-only scalar field-equation solver.

    With fixed coefficients, the matrix is assembled once and reused for each
    toroidal plane. With GENEX nonlinear-polarization coefficients, the matrix
    is assembled per plane because ``co_qn_eq`` depends on the current
    distribution.
    """

    def __init__(self, init: Any, config: Any) -> None:
        self.enabled = bool(config.enabled)
        self.config = config
        if str(getattr(config, "solver", "pyamg-fgmres")) != "pyamg-fgmres":
            raise ValueError("CPU field_eq currently supports only field_solve.solver='pyamg-fgmres'")
        valid_boundaries = (
            "dirichlet-zero",
            "genex-dirichlet",
            "sheath",
            "neumann",
            "immersed-dirichlet",
            "ghost-dirichlet",
        )
        if config.boundary not in valid_boundaries:
            raise ValueError(f"field_solve.boundary must be one of {valid_boundaries}")
        self.mesh = equilibrium_mesh_as_paccx_mesh(init.mesh)
        self.mesh.metadata = dict(getattr(self.mesh, "metadata", {}))
        self.mesh.metadata["immersed_dirichlet_alpha"] = float(
            getattr(config, "immersed_dirichlet_alpha", 0.5)
        )
        if hasattr(self.mesh, "immersed_dirichlet_alpha_by_boundary"):
            alpha = np.asarray(self.mesh.immersed_dirichlet_alpha_by_boundary, dtype=np.float64)
            fallback_alpha = float(getattr(config, "immersed_dirichlet_alpha", 0.5))
            self.mesh.immersed_dirichlet_alpha_by_boundary = np.where(np.isfinite(alpha), alpha, fallback_alpha)
        self.boundary_values = np.zeros(self.mesh.n_points_boundary, dtype=np.float64)
        if config.boundary == "neumann":
            bnd_type = BND_TYPE_NEUMANN
        elif config.boundary in ("immersed-dirichlet", "ghost-dirichlet"):
            bnd_type = BND_TYPE_DIRICHLET_IMMERSED
        else:
            bnd_type = BND_TYPE_DIRICHLET_ZERO
        self.boundary_types = np.full(self.mesh.n_points_boundary, bnd_type, dtype=np.int32)
        self.co = np.full(self.mesh.n_points, float(config.coefficient), dtype=np.float64)
        self.xi = np.full(self.mesh.n_points_inner, 1.0, dtype=np.float64)
        self.lambda_ = np.full(self.mesh.n_points_inner, float(config.lambda_value), dtype=np.float64)

        template_source = np.zeros(self.mesh.n_points, dtype=np.float64)
        system = build_paccx_system(
            self.mesh,
            co=self.co,
            xi=self.xi,
            lambda_=self.lambda_,
            source=template_source,
            bnd_type_per_row=self.boundary_types,
            bnd_value_per_row=self.boundary_values,
        )
        self.A = system.A.tocsr()
        self._rhs_template = np.asarray(system.b, dtype=np.float64)
        self._inner0 = np.asarray(self.mesh.inner_indices, dtype=np.int64) - 1
        self._tol = float(getattr(config, "tol", 1.0e-10))
        self._maxiter = int(getattr(config, "maxiter", 200))
        self._restart = int(getattr(config, "restart", 30))
        self._amg = str(getattr(config, "amg", "smoothed_aggregation"))
        self._preconditioner = build_amg_preconditioner(self.A, amg=self._amg)
        self._ampere_A, self._ampere_rhs_template = self._build_ampere_matrix(init)
        self._ampere_preconditioner = build_amg_preconditioner(self._ampere_A, amg=self._amg)
        self._ohms_co = np.asarray(init.mesh.point_r, dtype=np.float64)
        self._ohms_xi = self._build_ohms_xi(init)
        self._variable_qn_preconditioners: list[Any | None] = []
        self._ohms_preconditioners: list[Any | None] = []
        self.last_quasineutrality_iterations: tuple[int, ...] = ()
        self.last_ampere_iterations: tuple[int, ...] = ()
        self.last_ohms_iterations: tuple[int, ...] = ()

    def _cached_plane_preconditioner(self, cache: list[Any | None], plane: int, matrix: Any) -> Any:
        """Return a plane-local AMG preconditioner, building it on first use."""

        while len(cache) <= int(plane):
            cache.append(None)
        if cache[int(plane)] is None:
            cache[int(plane)] = build_amg_preconditioner(matrix, amg=self._amg)
        return cache[int(plane)]

    def clear_timestep_preconditioners(self) -> None:
        """Drop nonlinear field preconditioners before a new full timestep.

        Quasineutrality and Ohm matrices depend on the evolving state, so their
        AMG preconditioners are reused only within one RK timestep. Ampere's
        preconditioner is not cleared here because its matrix is fixed.
        """

        self._variable_qn_preconditioners.clear()
        self._ohms_preconditioners.clear()

    def _target_aware_inner_coefficients(
        self,
        init: Any,
        *,
        xi_non_target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        point_not_in_target = getattr(init.mesh, "point_not_in_target", None)
        if point_not_in_target is None:
            not_in_target = np.ones(self._inner0.size, dtype=bool)
        else:
            not_in_target = np.asarray(point_not_in_target, dtype=np.int16)[self._inner0] == 1
        xi = np.where(not_in_target, xi_non_target, 0.0)
        lambda_ = np.where(not_in_target, 0.0, 1.0)
        return xi.astype(np.float64, copy=False), lambda_.astype(np.float64, copy=False)

    def _build_ampere_matrix(self, init: Any) -> tuple[Any, np.ndarray]:
        jacobian = np.asarray(init.mesh.point_r, dtype=np.float64)
        prefac = (float(init.config.normalization.rho_ref) / float(init.config.normalization.l_ref)) ** 2
        xi, lambda_ = self._target_aware_inner_coefficients(init, xi_non_target=prefac / jacobian[self._inner0])
        template_source = np.zeros(self.mesh.n_points, dtype=np.float64)
        system = build_paccx_system(
            self.mesh,
            co=jacobian,
            xi=xi,
            lambda_=lambda_,
            source=template_source,
            bnd_type_per_row=self.boundary_types,
            bnd_value_per_row=self.boundary_values,
        )
        return system.A.tocsr(), np.asarray(system.b, dtype=np.float64)

    def _build_ohms_xi(self, init: Any) -> np.ndarray:
        jacobian = np.asarray(init.mesh.point_r, dtype=np.float64)
        prefac = (float(init.config.normalization.rho_ref) / float(init.config.normalization.l_ref)) ** 2
        xi, _ = self._target_aware_inner_coefficients(init, xi_non_target=prefac / jacobian[self._inner0])
        return xi

    def _target_aware_ohms_lambda(self, init: Any, lambda_by_point: np.ndarray) -> np.ndarray:
        values = np.asarray(lambda_by_point, dtype=np.float64)[self._inner0]
        point_not_in_target = getattr(init.mesh, "point_not_in_target", None)
        if point_not_in_target is None:
            return values
        not_in_target = np.asarray(point_not_in_target, dtype=np.int16)[self._inner0] == 1
        return np.where(not_in_target, values, 1.0).astype(np.float64, copy=False)

    def _solve_fixed_matrix(self, source_by_phi: np.ndarray) -> FieldSolveResult:
        t0 = time.perf_counter()
        source = np.asarray(source_by_phi, dtype=np.float64)
        potentials = np.zeros_like(source, dtype=np.float64)
        infos: list[int] = []
        residual_norms: list[float] = []
        iterations: list[int] = []
        for k in range(source.shape[0]):
            rhs = self._rhs_template.copy()
            rhs[self._inner0] = source[k, self._inner0]
            result = solve_csr_pyamg_fgmres(
                self.A,
                rhs,
                preconditioner=self._preconditioner,
                amg=self._amg,
                tol=self._tol,
                maxiter=self._maxiter,
                restart=self._restart,
            )
            if result.info != 0:
                raise RuntimeError(f"PyAMG FGMRES failed for phi plane {k}: info={result.info}")
            potentials[k] = result.solution
            residual_norms.append(result.residual_norm)
            infos.append(result.info)
            iterations.append(result.iterations)
        return FieldSolveResult(
            potential=potentials,
            elapsed_s=time.perf_counter() - t0,
            info=tuple(infos),
            residual_norm=tuple(residual_norms),
            iterations=tuple(iterations),
        )

    def _solve_variable_matrix(
        self,
        source_by_phi: np.ndarray,
        *,
        co_by_phi: np.ndarray,
        xi: np.ndarray,
        lambda_: np.ndarray,
    ) -> FieldSolveResult:
        t0 = time.perf_counter()
        source = np.asarray(source_by_phi, dtype=np.float64)
        co = np.asarray(co_by_phi, dtype=np.float64)
        if co.ndim == 1:
            co = np.broadcast_to(co[None, :], source.shape)
        if co.shape != source.shape:
            raise ValueError(f"co_by_phi shape {co.shape} does not match source shape {source.shape}")
        xi = np.asarray(xi, dtype=np.float64)
        lambda_ = np.asarray(lambda_, dtype=np.float64)
        potentials = np.zeros_like(source, dtype=np.float64)
        infos: list[int] = []
        residual_norms: list[float] = []
        iterations: list[int] = []
        for k in range(source.shape[0]):
            system = build_paccx_system(
                self.mesh,
                co=co[k],
                xi=xi,
                lambda_=lambda_,
                source=source[k],
                bnd_type_per_row=self.boundary_types,
                bnd_value_per_row=self.boundary_values,
            )
            matrix = system.A.tocsr()
            result = solve_csr_pyamg_fgmres(
                matrix,
                np.asarray(system.b, dtype=np.float64),
                preconditioner=self._cached_plane_preconditioner(self._variable_qn_preconditioners, k, matrix),
                amg=self._amg,
                tol=self._tol,
                maxiter=self._maxiter,
                restart=self._restart,
            )
            if result.info != 0:
                raise RuntimeError(f"PyAMG FGMRES failed for phi plane {k}: info={result.info}")
            potentials[k] = result.solution
            residual_norms.append(result.residual_norm)
            infos.append(result.info)
            iterations.append(result.iterations)
        return FieldSolveResult(
            potential=potentials,
            elapsed_s=time.perf_counter() - t0,
            info=tuple(infos),
            residual_norm=tuple(residual_norms),
            iterations=tuple(iterations),
        )

    def _solve_manufactured_variable_matrix(
        self,
        exact_by_phi: np.ndarray,
        *,
        source_by_phi: np.ndarray,
        co_by_phi: np.ndarray,
        xi: np.ndarray,
        lambda_: np.ndarray,
    ) -> FieldSolveResult:
        """Solve variable-coefficient systems with continuous MMS source terms."""

        t0 = time.perf_counter()
        exact = np.asarray(exact_by_phi, dtype=np.float64)
        source = np.asarray(source_by_phi, dtype=np.float64)
        co = np.asarray(co_by_phi, dtype=np.float64)
        if co.ndim == 1:
            co = np.broadcast_to(co[None, :], exact.shape)
        if co.shape != exact.shape:
            raise ValueError(f"co_by_phi shape {co.shape} does not match exact field shape {exact.shape}")
        if source.shape != exact.shape:
            raise ValueError(f"source_by_phi shape {source.shape} does not match exact field shape {exact.shape}")
        xi = np.asarray(xi, dtype=np.float64)
        lambda_ = np.asarray(lambda_, dtype=np.float64)
        potentials = np.zeros_like(exact, dtype=np.float64)
        infos: list[int] = []
        residual_norms: list[float] = []
        iterations: list[int] = []
        for k in range(exact.shape[0]):
            boundary_values = exact[k, self.mesh.boundary_indices - 1]
            system = build_paccx_system(
                self.mesh,
                co=co[k],
                xi=xi,
                lambda_=lambda_,
                source=source[k],
                bnd_type_per_row=self.boundary_types,
                bnd_value_per_row=boundary_values,
            )
            matrix = system.A.tocsr()
            result = solve_csr_pyamg_fgmres(
                matrix,
                np.asarray(system.b, dtype=np.float64),
                preconditioner=self._cached_plane_preconditioner(self._variable_qn_preconditioners, k, matrix),
                amg=self._amg,
                tol=self._tol,
                maxiter=self._maxiter,
                restart=self._restart,
            )
            if result.info != 0:
                raise RuntimeError(f"PyAMG FGMRES failed for MMS phi plane {k}: info={result.info}")
            potentials[k] = result.solution
            residual_norms.append(result.residual_norm)
            infos.append(result.info)
            iterations.append(result.iterations)
        return FieldSolveResult(
            potential=potentials,
            elapsed_s=time.perf_counter() - t0,
            info=tuple(infos),
            residual_norm=tuple(residual_norms),
            iterations=tuple(iterations),
        )

    def solve(
        self,
        charge_density_by_phi: np.ndarray,
        *,
        co_by_phi: np.ndarray | None = None,
        xi: np.ndarray | None = None,
        lambda_: np.ndarray | None = None,
    ) -> FieldSolveResult:
        """Solve one field equation per toroidal plane on CPU."""

        if not self.enabled:
            zeros = np.zeros_like(charge_density_by_phi, dtype=np.float64)
            result = FieldSolveResult(
                zeros,
                0.0,
                tuple(0 for _ in range(zeros.shape[0])),
                tuple(0.0 for _ in range(zeros.shape[0])),
                tuple(0 for _ in range(zeros.shape[0])),
            )
            self.last_quasineutrality_iterations = result.iterations
            return result

        if co_by_phi is None:
            result = self._solve_fixed_matrix(charge_density_by_phi)
            self.last_quasineutrality_iterations = result.iterations
            return result
        if xi is None or lambda_ is None:
            raise ValueError("xi and lambda_ are required when co_by_phi is provided")
        result = self._solve_variable_matrix(
            charge_density_by_phi,
            co_by_phi=co_by_phi,
            xi=xi,
            lambda_=lambda_,
        )
        self.last_quasineutrality_iterations = result.iterations
        return result

    def solve_manufactured_quasineutrality(
        self,
        exact_potential_by_phi: np.ndarray,
        *,
        source_by_phi: np.ndarray,
        co_by_phi: np.ndarray,
        xi: np.ndarray,
        lambda_: np.ndarray,
    ) -> FieldSolveResult:
        """Solve quasineutrality with MMS RHS and exact nonzero boundary values."""

        if not self.enabled:
            zeros = np.zeros_like(exact_potential_by_phi, dtype=np.float64)
            result = FieldSolveResult(
                zeros,
                0.0,
                tuple(0 for _ in range(zeros.shape[0])),
                tuple(0.0 for _ in range(zeros.shape[0])),
                tuple(0 for _ in range(zeros.shape[0])),
            )
            self.last_quasineutrality_iterations = result.iterations
            return result
        result = self._solve_manufactured_variable_matrix(
            exact_potential_by_phi,
            source_by_phi=source_by_phi,
            co_by_phi=co_by_phi,
            xi=xi,
            lambda_=lambda_,
        )
        self.last_quasineutrality_iterations = result.iterations
        return result

    def solve_ampere(self, rhs_by_phi: np.ndarray) -> AmpereSolveResult:
        """Solve GENEX parallel Ampere's law for each toroidal plane."""

        if not self.enabled:
            zeros = np.zeros_like(rhs_by_phi, dtype=np.float64)
            result = AmpereSolveResult(
                zeros,
                0.0,
                tuple(0 for _ in range(zeros.shape[0])),
                tuple(0.0 for _ in range(zeros.shape[0])),
                tuple(0 for _ in range(zeros.shape[0])),
            )
            self.last_ampere_iterations = result.iterations
            return result

        t0 = time.perf_counter()
        rhs_input = np.asarray(rhs_by_phi, dtype=np.float64)
        potentials = np.zeros_like(rhs_input, dtype=np.float64)
        infos: list[int] = []
        residual_norms: list[float] = []
        iterations: list[int] = []
        for k in range(rhs_input.shape[0]):
            rhs = self._ampere_rhs_template.copy()
            rhs[self._inner0] = rhs_input[k, self._inner0]
            result = solve_csr_pyamg_fgmres(
                self._ampere_A,
                rhs,
                preconditioner=self._ampere_preconditioner,
                amg=self._amg,
                tol=self._tol,
                maxiter=self._maxiter,
                restart=self._restart,
            )
            if result.info != 0:
                raise RuntimeError(f"PyAMG FGMRES failed for Ampere phi plane {k}: info={result.info}")
            potentials[k] = result.solution
            residual_norms.append(result.residual_norm)
            infos.append(result.info)
            iterations.append(result.iterations)
        result_out = AmpereSolveResult(
            parallel_vector_potential=potentials,
            elapsed_s=time.perf_counter() - t0,
            info=tuple(infos),
            residual_norm=tuple(residual_norms),
            iterations=tuple(iterations),
        )
        self.last_ampere_iterations = result_out.iterations
        return result_out

    def solve_manufactured_ampere(self, exact_apar_by_phi: np.ndarray, source_by_phi: np.ndarray) -> AmpereSolveResult:
        """Solve Ampere's law with continuous MMS source and exact boundary values."""

        if not self.enabled:
            zeros = np.zeros_like(exact_apar_by_phi, dtype=np.float64)
            result = AmpereSolveResult(
                zeros,
                0.0,
                tuple(0 for _ in range(zeros.shape[0])),
                tuple(0.0 for _ in range(zeros.shape[0])),
                tuple(0 for _ in range(zeros.shape[0])),
            )
            self.last_ampere_iterations = result.iterations
            return result

        t0 = time.perf_counter()
        exact = np.asarray(exact_apar_by_phi, dtype=np.float64)
        source = np.asarray(source_by_phi, dtype=np.float64)
        if source.shape != exact.shape:
            raise ValueError(f"Ampere source shape {source.shape} does not match exact field shape {exact.shape}")
        potentials = np.zeros_like(exact, dtype=np.float64)
        infos: list[int] = []
        residual_norms: list[float] = []
        iterations: list[int] = []
        for k in range(exact.shape[0]):
            rhs = self._ampere_rhs_template.copy()
            rhs[self._inner0] = source[k, self._inner0]
            rhs[self.mesh.boundary_indices - 1] = exact[k, self.mesh.boundary_indices - 1]
            result = solve_csr_pyamg_fgmres(
                self._ampere_A,
                rhs,
                preconditioner=self._ampere_preconditioner,
                amg=self._amg,
                tol=self._tol,
                maxiter=self._maxiter,
                restart=self._restart,
            )
            if result.info != 0:
                raise RuntimeError(f"PyAMG FGMRES failed for MMS Ampere phi plane {k}: info={result.info}")
            potentials[k] = result.solution
            residual_norms.append(result.residual_norm)
            infos.append(result.info)
            iterations.append(result.iterations)
        result_out = AmpereSolveResult(
            parallel_vector_potential=potentials,
            elapsed_s=time.perf_counter() - t0,
            info=tuple(infos),
            residual_norm=tuple(residual_norms),
            iterations=tuple(iterations),
        )
        self.last_ampere_iterations = result_out.iterations
        return result_out

    def solve_ohms_law(self, lambda_by_phi: np.ndarray, rhs_by_phi: np.ndarray, init: Any) -> OhmsLawSolveResult:
        """Solve GENEX Ohm's-law Helmholtz equation for ``E_parallel``.

        The matrix and AMG preconditioner both use the plane-local
        ``lambda_ohms_law``. This is more expensive than sharing a
        preconditioner, but it is the robust path for multi-step runs.
        """

        if not self.enabled:
            zeros = np.zeros_like(rhs_by_phi, dtype=np.float64)
            result = OhmsLawSolveResult(
                zeros,
                0.0,
                tuple(0 for _ in range(zeros.shape[0])),
                tuple(0.0 for _ in range(zeros.shape[0])),
                tuple(0 for _ in range(zeros.shape[0])),
            )
            self.last_ohms_iterations = result.iterations
            return result

        t0 = time.perf_counter()
        lambda_input = np.asarray(lambda_by_phi, dtype=np.float64)
        rhs_input = np.asarray(rhs_by_phi, dtype=np.float64)
        if lambda_input.shape != rhs_input.shape:
            raise ValueError(f"Ohm lambda shape {lambda_input.shape} does not match RHS shape {rhs_input.shape}")
        e_parallel = np.zeros_like(rhs_input, dtype=np.float64)
        infos: list[int] = []
        residual_norms: list[float] = []
        iterations: list[int] = []
        for k in range(rhs_input.shape[0]):
            system = build_paccx_system(
                self.mesh,
                co=self._ohms_co,
                xi=self._ohms_xi,
                lambda_=self._target_aware_ohms_lambda(init, lambda_input[k]),
                source=rhs_input[k],
                bnd_type_per_row=self.boundary_types,
                bnd_value_per_row=self.boundary_values,
            )
            matrix = system.A.tocsr()
            result = solve_csr_pyamg_fgmres(
                matrix,
                np.asarray(system.b, dtype=np.float64),
                preconditioner=self._cached_plane_preconditioner(self._ohms_preconditioners, k, matrix),
                amg=self._amg,
                tol=self._tol,
                maxiter=self._maxiter,
                restart=self._restart,
            )
            if result.info != 0:
                raise RuntimeError(f"PyAMG FGMRES failed for Ohm's-law phi plane {k}: info={result.info}")
            e_parallel[k] = result.solution
            residual_norms.append(result.residual_norm)
            infos.append(result.info)
            iterations.append(result.iterations)
        result_out = OhmsLawSolveResult(
            parallel_electric_field=e_parallel,
            elapsed_s=time.perf_counter() - t0,
            info=tuple(infos),
            residual_norm=tuple(residual_norms),
            iterations=tuple(iterations),
        )
        self.last_ohms_iterations = result_out.iterations
        return result_out

    def solve_manufactured_ohms_law(
        self,
        lambda_by_phi: np.ndarray,
        exact_epar_by_phi: np.ndarray,
        source_by_phi: np.ndarray,
        init: Any,
    ) -> OhmsLawSolveResult:
        """Solve Ohm's law with continuous MMS source and exact boundary values."""

        if not self.enabled:
            zeros = np.zeros_like(exact_epar_by_phi, dtype=np.float64)
            result = OhmsLawSolveResult(
                zeros,
                0.0,
                tuple(0 for _ in range(zeros.shape[0])),
                tuple(0.0 for _ in range(zeros.shape[0])),
                tuple(0 for _ in range(zeros.shape[0])),
            )
            self.last_ohms_iterations = result.iterations
            return result

        t0 = time.perf_counter()
        lambda_input = np.asarray(lambda_by_phi, dtype=np.float64)
        exact = np.asarray(exact_epar_by_phi, dtype=np.float64)
        source = np.asarray(source_by_phi, dtype=np.float64)
        if lambda_input.shape != exact.shape:
            raise ValueError(f"Ohm lambda shape {lambda_input.shape} does not match exact field shape {exact.shape}")
        if source.shape != exact.shape:
            raise ValueError(f"Ohm source shape {source.shape} does not match exact field shape {exact.shape}")
        e_parallel = np.zeros_like(exact, dtype=np.float64)
        infos: list[int] = []
        residual_norms: list[float] = []
        iterations: list[int] = []
        for k in range(exact.shape[0]):
            boundary_values = exact[k, self.mesh.boundary_indices - 1]
            system = build_paccx_system(
                self.mesh,
                co=self._ohms_co,
                xi=self._ohms_xi,
                lambda_=self._target_aware_ohms_lambda(init, lambda_input[k]),
                source=source[k],
                bnd_type_per_row=self.boundary_types,
                bnd_value_per_row=boundary_values,
            )
            matrix = system.A.tocsr()
            result = solve_csr_pyamg_fgmres(
                matrix,
                np.asarray(system.b, dtype=np.float64),
                preconditioner=self._cached_plane_preconditioner(self._ohms_preconditioners, k, matrix),
                amg=self._amg,
                tol=self._tol,
                maxiter=self._maxiter,
                restart=self._restart,
            )
            if result.info != 0:
                raise RuntimeError(f"PyAMG FGMRES failed for MMS Ohm's-law phi plane {k}: info={result.info}")
            e_parallel[k] = result.solution
            residual_norms.append(result.residual_norm)
            infos.append(result.info)
            iterations.append(result.iterations)
        result_out = OhmsLawSolveResult(
            parallel_electric_field=e_parallel,
            elapsed_s=time.perf_counter() - t0,
            info=tuple(infos),
            residual_norm=tuple(residual_norms),
            iterations=tuple(iterations),
        )
        self.last_ohms_iterations = result_out.iterations
        return result_out
