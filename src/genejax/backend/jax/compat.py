"""Compatibility helpers across JAX 0.4.34 (GH200) and JAX >= 0.8."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import jax

if hasattr(jax, "shard_map"):
    _RAW_SHARD_MAP = jax.shard_map
else:  # JAX 0.4.34
    from jax.experimental.shard_map import shard_map as _RAW_SHARD_MAP

_SHARD_MAP_PARAMS = inspect.signature(_RAW_SHARD_MAP).parameters
_USES_CHECK_VMA = "check_vma" in _SHARD_MAP_PARAMS


def shard_map(
    f: Callable[..., Any] | None = None,
    *,
    mesh: Any,
    in_specs: Any,
    out_specs: Any,
    check_rep: bool = False,
    **kwargs: Any,
):
    """Dual JAX 0.4.34 / >= 0.8 ``shard_map`` wrapper.

    Maps legacy ``check_rep`` to ``check_vma`` on JAX >= 0.8 (eliminating both
    the ``check_rep`` TypeError and ``jax.experimental.shard_map`` deprecation
    warning) while forwarding ``check_rep`` verbatim on JAX 0.4.34 (GH200).
    Supports both direct ``shard_map(fn, ...)`` and ``partial``/decorator forms.
    """

    if _USES_CHECK_VMA:
        kwargs.setdefault("check_vma", check_rep)
    else:
        kwargs.setdefault("check_rep", check_rep)
    if f is None:
        return lambda fn: _RAW_SHARD_MAP(
            fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **kwargs
        )
    return _RAW_SHARD_MAP(f, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **kwargs)


__all__ = ["shard_map"]
