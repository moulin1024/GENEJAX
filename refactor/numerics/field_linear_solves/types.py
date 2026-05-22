"""Shared immutable data types for the functional field-equation refactor."""

from typing import Any, NamedTuple, Optional, Tuple

import numpy as np
from scipy import sparse


class FieldEquationMesh(NamedTuple):
    """Immutable field-equation mesh topology and geometry."""

    lvl: int
    lvst: int
    spacing_f: float
    spacing_c: float
    size_neighbor: int
    size_ghost_layer: int
    xmin: float
    ymin: float
    nx_f: int
    ny_f: int
    cart_i: np.ndarray
    cart_j: np.ndarray
    pinfo: np.ndarray
    district: np.ndarray
    inner_indices: np.ndarray
    boundary_indices: np.ndarray
    ghost_indices: np.ndarray
    index_neighbor: np.ndarray
    n_points: int
    n_points_inner: int
    n_points_boundary: int
    n_points_ghost: int
    metadata: Tuple[Tuple[str, Any], ...]


class BoundaryRowData(NamedTuple):
    """Boundary-row stencil geometry and coefficient templates."""

    cols: np.ndarray
    nnz: np.ndarray
    dist: np.ndarray
    nbx: np.ndarray
    nby: np.ndarray
    vals_neumann: np.ndarray
    vals_dirichlet: np.ndarray
    vals_immersed: np.ndarray


class CsrLinearSystem(NamedTuple):
    """Fully assembled linear system plus reusable assembly metadata."""

    A: sparse.csr_matrix
    b: np.ndarray
    fes: np.ndarray
    boundary_rows: BoundaryRowData
    boundary_types: np.ndarray


class FieldMeshState(NamedTuple):
    """Boundary-condition-ready immutable mesh state."""

    mesh: FieldEquationMesh
    boundary_types: np.ndarray
    boundary_values: np.ndarray
    inner0: np.ndarray
    immersed_dirichlet_alpha: float


class LegacySpeciesSnapshot(NamedTuple):
    """Read-only species parameters needed by field-equation assembly."""

    mass: float
    charge: float
    temp_scaling: float


class LegacyNormalizationSnapshot(NamedTuple):
    """Read-only normalization coefficients needed by field equations."""

    rho_ref: float
    l_ref: float
    beta_ref: float


class LegacyStaticRhsSnapshot(NamedTuple):
    """Read-only subset of static-RHS config needed by field equations."""

    with_nlin_polarization: bool


class LegacyConfigSnapshot(NamedTuple):
    """Read-only field-equation configuration snapshot."""

    species: Tuple[LegacySpeciesSnapshot, ...]
    normalization: LegacyNormalizationSnapshot
    static_rhs: LegacyStaticRhsSnapshot


class LegacyMeshSnapshot(NamedTuple):
    """Read-only subset of equilibrium mesh data needed by the refactor package."""

    r: np.ndarray
    z: np.ndarray
    active_mask: np.ndarray
    ghost_mask: np.ndarray
    point_i: np.ndarray
    point_j: np.ndarray
    point_district: np.ndarray
    metadata: Tuple[Tuple[str, Any], ...]
    point_absB: np.ndarray
    point_curl_normb_y: np.ndarray
    point_r: np.ndarray
    n_points: int
    point_not_in_target: Optional[np.ndarray]


class LegacyContextSnapshot(NamedTuple):
    """Read-only subset of timestep context needed by field equations."""

    vp: Any
    mu: Any
    compute_points: np.ndarray


class LegacyFieldEquationSnapshot(NamedTuple):
    """Read-only snapshot of the legacy objects needed by field equations."""

    mesh: LegacyMeshSnapshot
    config: LegacyConfigSnapshot
    distribution: Optional[Any]
    context: Optional[LegacyContextSnapshot]
    vp_weights: Any
    mu_weights: Any


class FieldEquationInputs(NamedTuple):
    """Prepared non-solver inputs shared by the field-equation package."""

    field_mesh: FieldMeshState
    vp_weights: Any
    mu_weights: Any


class QuasineutralityMoments(NamedTuple):
    """Moments needed to assemble the quasineutrality system."""

    density: Any
    charge_density: Any


class PlaneSystemBatch(NamedTuple):
    """Plane-wise elliptic system inputs.

    ``co``, ``xi``, ``lambda_`` and ``boundary_values`` may be either shared
    arrays or per-plane arrays. The executor expands them plane-by-plane.
    """

    name: str
    co: np.ndarray
    xi: np.ndarray
    lambda_: np.ndarray
    rhs: np.ndarray
    boundary_values: Optional[np.ndarray]


class LinearSolveResult(NamedTuple):
    """One linear solve result."""

    solution: np.ndarray
    elapsed_s: float
    info: int
    residual_norm: float
    relative_residual: float
    iterations: int


class PlaneSolveBatch(NamedTuple):
    """Batch of per-plane linear solve outputs."""

    values: np.ndarray
    elapsed_s: float
    info: Tuple[int, ...]
    residual_norm: Tuple[float, ...]
    iterations: Tuple[int, ...]
