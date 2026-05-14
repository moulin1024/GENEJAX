"""paccx_py — Python prototype mirroring parallax/paccx field-equation assembly.

Replicates the immersed-boundary CSR pattern used by paccx
(``parallax/paccx/src/data_structures/field_eq/build_field_eq_cpu.cxx`` and
``parallax/paccx/src/data_structures/mesh_cart/abstract_mesh_cart.hxx``):

  * inner rows  : 5-point cross stencil
  * boundary rows: 2 or 3 entries from the discrete-normal upstream walk
  * ghost rows  : identity (1 entry)

Mesh classification (PINFO_INNER/BOUNDARY/GHOST + index_neighbor) is reused
from ``schrodinger.mesh`` since it is already paccx-compatible.

Public entry points
-------------------
* :func:`build_paccx_system`   — high-level: mesh + coefficients + BC -> (A, b)
* :func:`compute_field_equation_stencil`
* :func:`compute_bnd_matrix_rows`
* :func:`allocate_eq_matrix`
* :func:`normal_to_boundary`
* :func:`find_points_upstream_normal`
"""

from .field_eq import (
    BND_TYPE_DIRICHLET_IMMERSED,
    BND_TYPE_DIRICHLET_ZERO,
    BND_TYPE_NEUMANN,
    PINFO_BOUNDARY,
    PINFO_GHOST,
    PINFO_INNER,
    PaccxSystem,
    allocate_eq_matrix,
    build_paccx_system,
    compute_bnd_matrix_rows,
    compute_field_equation_stencil,
    find_points_upstream_normal,
    normal_to_boundary,
)
from .equilibrium_adapter import load_equilibrium_domain_as_paccx_mesh

__all__ = [
    "BND_TYPE_DIRICHLET_IMMERSED",
    "BND_TYPE_DIRICHLET_ZERO",
    "BND_TYPE_NEUMANN",
    "PINFO_BOUNDARY",
    "PINFO_GHOST",
    "PINFO_INNER",
    "PaccxSystem",
    "allocate_eq_matrix",
    "build_paccx_system",
    "compute_bnd_matrix_rows",
    "compute_field_equation_stencil",
    "find_points_upstream_normal",
    "load_equilibrium_domain_as_paccx_mesh",
    "normal_to_boundary",
]
