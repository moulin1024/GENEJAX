"""Runtime-selectable array backend for kinetic time-scheme prototypes."""

from __future__ import annotations

import os
from types import ModuleType
from typing import Any

import numpy as _numpy


_BACKEND: ModuleType | None = None
_BACKEND_NAME: str | None = None


def _normalize_backend_name(name: str | None) -> str:
    if not name:
        return "numpy"
    normalized = name.strip().lower()
    if normalized in {"np", "numpy", "cpu"}:
        return "numpy"
    if normalized in {"cp", "cupy", "cuda", "gpu"}:
        return "cupy"
    raise ValueError(f"unknown array backend: {name!r}")


def _backend_name_from_env() -> str:
    return _normalize_backend_name(
        os.environ.get("KINETIC_TIME_SCHEMES_ARRAY_BACKEND")
        or os.environ.get("KTS_ARRAY_BACKEND"))


def set_backend(name: str | None) -> None:
    """Select the process-wide backend used by newly-created arrays."""
    global _BACKEND, _BACKEND_NAME
    normalized = _normalize_backend_name(name)
    if normalized == "numpy":
        _BACKEND = _numpy
    elif normalized == "cupy":
        try:
            import cupy as cupy_backend
        except ImportError as exc:  # pragma: no cover - depends on CUDA env
            raise RuntimeError(
                "CuPy backend requested but cupy is not installed. Install a "
                "CUDA-matched CuPy package or use --array-backend numpy."
            ) from exc
        _BACKEND = cupy_backend
    else:  # pragma: no cover - _normalize_backend_name validates this.
        raise AssertionError(normalized)
    _BACKEND_NAME = normalized


def get_backend_name() -> str:
    if _BACKEND is None:
        set_backend(_backend_name_from_env())
    assert _BACKEND_NAME is not None
    return _BACKEND_NAME


def get_array_module() -> ModuleType:
    if _BACKEND is None:
        set_backend(_backend_name_from_env())
    assert _BACKEND is not None
    return _BACKEND


def asnumpy(value: Any) -> Any:
    """Move backend arrays to NumPy for plotting, JSON, or Python scalars."""
    if get_backend_name() == "cupy":
        backend = get_array_module()
        if isinstance(value, backend.ndarray):
            return backend.asnumpy(value)
    return value


def to_scalar(value: Any) -> float:
    """Return a Python float from a backend scalar or zero-dimensional array."""
    return float(_numpy.asarray(asnumpy(value)))


def seterr(**kwargs: Any) -> Any:
    """NumPy-compatible seterr wrapper; CuPy does not expose the same API."""
    if get_backend_name() == "numpy":
        return _numpy.seterr(**kwargs)
    return None


class _ArrayBackendProxy:
    """Proxy object so modules can use ``np`` while backend is selected later."""

    def __getattr__(self, name: str) -> Any:
        return getattr(get_array_module(), name)


np = _ArrayBackendProxy()
