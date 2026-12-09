"""Static Vlasov geometry, map operators, and finite-difference prefactors."""

from __future__ import annotations

from functools import lru_cache
from math import factorial
from typing import Any

import numpy as np
from scipy import sparse

from genejax.model.policies import KernelTuningPolicy, PhysicsPolicy

_PACKED_STATIC_ARRAY_KEYS = (
    "neighbor",
    "maps",
    "y_prefac",
    "is_compute",
    "abs_b",
    "curl_normb_y",
    "inv_g",
    "gyx",
    "gyz",
    "dabs_bdx",
    "dabs_bdy",
    "dabs_bdz",
    "dgyxdy_over_g",
    "dgyzdy_over_g",
    "dgyxdz_over_g",
    "dgyzdx_over_g",
    "vp",
    "mu",
    "prefac_buffer",
)


def resolve_parallel_stencil(parallel_stencil: str | None = None) -> str:
    """Resolve explicit or environment-configured parallel stencil mode."""

    if parallel_stencil is not None:
        return PhysicsPolicy(parallel_stencil=parallel_stencil).parallel_stencil  # type: ignore[arg-type]
    return PhysicsPolicy.from_env().parallel_stencil


def structured_packed_static_arrays(arrays):
    """Return the active-row packed static-kernel view of structured metadata.

    This is the structured compute layout intended for kinetic hot paths:
    values remain packed by active mesh row, while ``arrays`` still carries the
    Cartesian row metadata needed for future RZ block ownership and halo plans.
    Dense tile sidecars are intentionally omitted from the kernel arguments.
    """

    if "structured_packed" not in arrays:
        raise ValueError("structured packed static RHS requires structured_packed metadata")
    missing = [name for name in _PACKED_STATIC_ARRAY_KEYS if name not in arrays]
    if missing:
        raise ValueError(f"structured packed static RHS is missing static arrays: {missing!r}")
    return {name: arrays[name] for name in _PACKED_STATIC_ARRAY_KEYS}


def _neighbor_accessor(context: Any) -> dict[tuple[int, int], np.ndarray]:
    raw = np.asarray(
        context.metadata["field_mesh"]["index_neighbor"],
        dtype=np.int64,
    )
    n_mesh = raw.shape[0]
    identity = np.arange(n_mesh, dtype=np.int64)
    out: dict[tuple[int, int], np.ndarray] = {}
    for oz in range(-2, 3):
        for ox in range(-2, 3):
            values = raw[:, oz + 2, ox + 2]
            out[(ox, oz)] = np.where(values > 0, values - 1, identity)
    return out


def _static_operator_cache(
    context: Any,
    n_mesh: int,
    *,
    parallel_stencil: str | None = None,
) -> dict[str, object]:
    stencil = resolve_parallel_stencil(parallel_stencil)
    by_stencil = context.metadata.setdefault("_vlasov_static_operator_cache", {})
    cache = by_stencil.get(stencil)
    if cache is None:
        cache = {
            "maps": _map_operators(context, n_mesh, parallel_stencil=stencil),
            "y_prefac": _parallel_psolvers(context, parallel_stencil=stencil),
            "neighbor": _neighbor_accessor(context),
        }
        by_stencil[stencil] = cache
    return cache


def _map_operators(
    context: Any,
    n_mesh: int,
    *,
    parallel_stencil: str | None = None,
) -> dict[str, sparse.csr_matrix]:
    maps = {
        "mm": _csr_matrix(context.equilibrium.map_matrices["map_negative2_plane001"], n_mesh),
        "m": _csr_matrix(context.equilibrium.map_matrices["map_negative1_plane001"], n_mesh),
        "p": _csr_matrix(context.equilibrium.map_matrices["map_positive1_plane001"], n_mesh),
        "pp": _csr_matrix(context.equilibrium.map_matrices["map_positive2_plane001"], n_mesh),
    }
    if resolve_parallel_stencil(parallel_stencil) == "skew":
        # Transposed field-line maps for the skew-symmetrized parallel derivative.
        maps.update({name + "T": maps[name].T.tocsr() for name in ("mm", "m", "p", "pp")})
    return maps


def _csr_matrix(csr: dict[str, np.ndarray], n_mesh: int) -> sparse.csr_matrix:
    indptr = np.asarray(csr["i"], dtype=np.int64) - 1
    indices = np.asarray(csr["j"], dtype=np.int64) - 1
    data = np.asarray(csr["val"], dtype=np.float64)
    return sparse.csr_matrix((data, indices, indptr), shape=(n_mesh, n_mesh))


def _jax_padded_maps(
    maps: dict[str, sparse.csr_matrix],
    n_mesh: int,
    jnp: Any,
    *,
    map_backend: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Convert fixed PARALLAX map matrices to padded row gathers for JAX."""

    backend = KernelTuningPolicy.from_env().map_backend if map_backend is None else map_backend
    max_nnz = max(int(np.diff(matrix.indptr).max(initial=0)) for matrix in maps.values())
    result = {}
    for name, matrix in maps.items():
        csr = matrix.tocsr()
        indices = np.zeros((n_mesh, max_nnz), dtype=np.int32)
        data = np.zeros((n_mesh, max_nnz), dtype=np.float64)
        for row in range(n_mesh):
            start = int(csr.indptr[row])
            end = int(csr.indptr[row + 1])
            width = end - start
            if width == 0:
                continue
            indices[row, :width] = csr.indices[start:end]
            data[row, :width] = csr.data[start:end]
        result[name] = {
            "indices": jnp.asarray(indices, dtype=jnp.int32),
            "data": jnp.asarray(data, dtype=jnp.float64),
        }
        if backend == "csr":
            # Keep the original sparse row ordering and coefficients. Fields
            # retain their small padded gathers; distribution maps use SpMM.
            result[name].update(
                csr_data=jnp.asarray(csr.data, dtype=jnp.float64),
                csr_indices=jnp.asarray(csr.indices, dtype=jnp.int32),
                csr_indptr=jnp.asarray(csr.indptr, dtype=jnp.int32),
            )
    return result


def _parallel_psolvers(
    context: Any,
    *,
    parallel_stencil: str | None = None,
) -> dict[str, np.ndarray]:
    fll = context.equilibrium.fieldline_lengths
    y_mm = np.asarray(fll["fll_negative2"], dtype=np.float64)
    y_m = np.asarray(fll["fll_negative1"], dtype=np.float64)
    y_p = np.asarray(fll["fll_positive1"], dtype=np.float64)
    y_pp = np.asarray(fll["fll_positive2"], dtype=np.float64)
    n_mesh = y_mm.size
    coeffs_first = np.zeros((n_mesh, 5), dtype=np.float64)
    coeffs_fourth = np.zeros((n_mesh, 5), dtype=np.float64)
    is_compute = np.asarray(
        context.metadata.get("mesh_masks", {}).get("is_compute", np.ones(n_mesh)),
        dtype=np.float64,
    )
    for i in range(n_mesh):
        if is_compute[i] != 1.0:
            continue
        nodes = (-y_mm[i], -y_m[i], 0.0, y_p[i], y_pp[i])
        coeffs_first[i] = _finite_difference_weights(nodes, 1)
        coeffs_fourth[i] = _finite_difference_weights(nodes, 4)
    hyp_y = float(context.run.numerical_scheme.hyp_y)
    prefac = {
        "cd_mm": coeffs_first[:, 0],
        "cd_m": coeffs_first[:, 1],
        "cd_o": coeffs_first[:, 2],
        "cd_p": coeffs_first[:, 3],
        "cd_pp": coeffs_first[:, 4],
        "hyp_mm": hyp_y * coeffs_fourth[:, 0],
        "hyp_m": hyp_y * coeffs_fourth[:, 1],
        "hyp_o": hyp_y * coeffs_fourth[:, 2],
        "hyp_p": hyp_y * coeffs_fourth[:, 3],
        "hyp_pp": hyp_y * coeffs_fourth[:, 4],
    }
    if resolve_parallel_stencil(parallel_stencil) == "skew":
        # D_s = (D - W^{-1} D^T W)/2 with the phase-space weight W = J |B|, for which the
        # continuous b.grad is skew-adjoint (div B = 0). D^T W f is applied as transposed
        # maps acting on c_k W f; rows outside the computational domain stay zero.
        weight = np.asarray(context.equilibrium.fields["jacobian"], dtype=np.float64) * np.asarray(
            context.equilibrium.fields["absB"], dtype=np.float64
        )
        weight = np.where(is_compute == 1.0, weight, 1.0)
        for k, name in ((0, "mm"), (1, "m"), (3, "p"), (4, "pp")):
            prefac["skw_pre_" + name] = coeffs_first[:, k] * weight
        prefac["skw_post"] = is_compute / weight
    return prefac


@lru_cache(maxsize=4096)
def _finite_difference_weights(nodes: tuple[float, ...], derivative_order: int) -> np.ndarray:
    x = np.asarray(nodes, dtype=np.float64)
    a = np.vstack([x**power for power in range(x.size)])
    b = np.zeros(x.size, dtype=np.float64)
    b[derivative_order] = float(factorial(derivative_order))
    return np.linalg.solve(a, b)
