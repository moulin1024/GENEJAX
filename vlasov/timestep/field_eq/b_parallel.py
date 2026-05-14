"""GENEX B_parallel field equation."""

from __future__ import annotations

import jax
import jax.numpy as jnp


@jax.jit
def solve_b_parallel(b_bpar_eq: jax.Array) -> jax.Array:
    """Solve the GENEX ``B_parallel`` equation.

    GENEX ``op_solve_bpar_eq`` is explicit: it copies ``b_bpar_eq`` into
    ``B_par`` without a Helmholtz solve.
    """

    return jnp.array(b_bpar_eq, copy=True)
