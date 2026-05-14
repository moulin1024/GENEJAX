"""Small local basis utilities used by mesh generation diagnostics."""

from __future__ import annotations

import numpy as np


def differentiation_matrix(nodes: np.ndarray) -> np.ndarray:
    """Return the nodal Lagrange differentiation matrix for arbitrary nodes."""
    x = np.asarray(nodes, dtype=float)
    if x.ndim != 1:
        raise ValueError("nodes must be a 1D array")
    n = len(x)
    if n < 2:
        raise ValueError("at least two nodes are required")

    weights = np.ones(n, dtype=float)
    for j in range(n):
        diff = x[j] - np.delete(x, j)
        if np.any(diff == 0.0):
            raise ValueError("differentiation nodes must be distinct")
        weights[j] = 1.0 / np.prod(diff)

    d = np.empty((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d[i, j] = weights[j] / (weights[i] * (x[i] - x[j]))
        d[i, i] = -np.sum(d[i, np.arange(n) != i])
    return d
