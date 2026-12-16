"""Backend selection helpers for preprocessing mesh generation."""

from __future__ import annotations


def resolve_geometry_backend(geometry_backend: str) -> str:
    """Validate and normalize the preprocessing geometry backend name (``numpy`` or ``cupy``)."""
    requested = str(geometry_backend).lower()
    if requested not in {"numpy", "cupy"}:
        raise ValueError(f"unknown geometry backend: {geometry_backend!r}")
    return requested
