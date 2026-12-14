"""CSR direct solves using portable JAX banded elimination with row pivoting.

Only the fixed sparsity pattern is processed on the host. Numerical assembly,
elimination, and substitution use JAX arrays on the selected device.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee


def build_banded_solver(indices, indptr):
    """Prepare one reusable, jitted solver for a square CSR sparsity pattern.

    Storage is O(n * (2 * lower_bandwidth + upper_bandwidth + 1)), including
    pivot fill. RCM is used only if it reduces that storage. This is a direct
    fallback for mesh operators, not a multifrontal solver for arbitrary graphs.
    Duplicate CSR entries are summed. Singular/nonfinite solves return NaNs;
    the host-facing field solver converts those to an explicit exception.
    """
    indices = np.array(indices, dtype=np.int32, copy=True)
    indptr = np.array(indptr, dtype=np.int32, copy=True)
    n = len(indptr) - 1
    if (n < 1 or indices.ndim != 1 or indptr.ndim != 1
            or indptr[0] != 0 or indptr[-1] != len(indices)
            or np.any(np.diff(indptr) < 0)
            or np.any(indices < 0) or np.any(indices >= n)):
        raise ValueError("invalid square CSR pattern")
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
    graph = sparse.csr_matrix((np.ones(len(indices)), indices, indptr), shape=(n, n), copy=True)
    order = reverse_cuthill_mckee(graph, symmetric_mode=False).astype(np.int32)

    def layout(permutation):
        inverse = np.argsort(permutation).astype(np.int32)
        r, c = inverse[rows], inverse[indices]
        lower = int(np.max(r - c, initial=0))
        upper = int(np.max(c - r, initial=0))
        return r, c, lower, upper

    r, c, lower, upper = layout(order)
    original = layout(np.arange(n, dtype=np.int32))
    if 2 * original[2] + original[3] <= 2 * lower + upper:
        order = np.arange(n, dtype=np.int32)
        r, c, lower, upper = original
    upper_fill = min(n - 1, lower + upper)
    width = lower + upper_fill + 1
    # Reject pathological bandwidth before allocating device storage. Workspace
    # and compiler temporaries add to this estimate; HYPRE is the scalable path.
    if n * width * np.dtype(np.float64).itemsize > 512 * 1024**2:
        raise ValueError("native direct band storage exceeds 512 MiB; use field_solver='hypre'")
    order, r, slots = map(jnp.asarray, (order, r, c - r + lower))
    below = jnp.arange(1, lower + 1, dtype=jnp.int32)
    trailing = jnp.arange(upper_fill + 1, dtype=jnp.int32)

    @jax.jit
    def solve(data, rhs):
        if data.shape != indices.shape or rhs.shape != (n,):
            raise ValueError("CSR values or right-hand side have the wrong shape")
        band = jnp.zeros((n, width), dtype=data.dtype).at[r, slots].add(data)
        scale = jnp.max(jnp.abs(band), axis=1)
        valid = jnp.all(jnp.isfinite(band)) & jnp.all(jnp.isfinite(rhs)) & jnp.all(scale > 0)
        scale = jnp.where(scale > 0, scale, 1)
        band = band / scale[:, None]
        b = rhs[order] / scale

        def eliminate(k, carry):
            band, b, valid = carry
            offsets = jnp.arange(lower + 1, dtype=jnp.int32)
            candidates = band.at[k + offsets, lower - offsets].get(mode="fill", fill_value=0)
            pivot_offset = jnp.argmax(jnp.abs(candidates))
            pivot_row = k + pivot_offset
            pivot_values = band[pivot_row, lower + trailing - pivot_offset]
            current_values = band[k, lower + trailing]
            band = band.at[k, lower + trailing].set(pivot_values)
            band = band.at[pivot_row, lower + trailing - pivot_offset].set(current_values)
            bk, bp = b[k], b[pivot_row]
            b = b.at[k].set(bp).at[pivot_row].set(bk)
            pivot = band[k, lower]
            pivot_ok = jnp.isfinite(pivot) & (pivot != 0)
            divisor = jnp.where(pivot_ok, pivot, 1)
            row_indices = k + below
            column_slots = lower - below[:, None] + trailing[None, :]
            target = band.at[row_indices[:, None], column_slots].get(mode="fill", fill_value=0)
            multipliers = target[:, 0] / divisor
            updated = target - multipliers[:, None] * band[k, lower + trailing][None, :]
            band = band.at[row_indices[:, None], column_slots].set(updated, mode="drop")
            b = b.at[row_indices].add(-multipliers * b[k], mode="drop")
            return band, b, valid & pivot_ok

        band, b, valid = jax.lax.fori_loop(0, n, eliminate, (band, b, valid))
        upper_offsets = jnp.arange(1, upper_fill + 1, dtype=jnp.int32)

        def substitute(index, x):
            k = n - 1 - index
            known = x.at[k + upper_offsets].get(mode="fill", fill_value=0)
            remainder = jnp.sum(band[k, lower + upper_offsets] * known)
            return x.at[k].set((b[k] - remainder) / band[k, lower])

        x = jax.lax.fori_loop(0, n, substitute, jnp.zeros_like(b))
        x = jnp.zeros_like(x).at[order].set(x)
        return jnp.where(valid, x, jnp.full_like(x, jnp.nan))

    return solve
