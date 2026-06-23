"""Adapters between host runtime objects and JAX backend objects."""

from __future__ import annotations

from .config import configure_jax
from .context import build_jax_static_context
from .diagnostics import (
    scan_diagnostics_to_dict_list,
    solve_diagnostics_to_dict,
    step_diagnostics_to_dict,
)
from .field_cache import build_host_static_gmg_caches, build_jax_field_solver_arrays
from .initialization import build_jax_initialization_arrays, initialize_jax_state
from .runner import step_jax_first
from .sharded_restart import (
    RuntimeShardedInitialShard,
    make_runtime_sharded_initial_jax_state,
    make_sharded_initial_jax_state_from_context,
    read_runtime_sharded_initial_shard,
    runtime_sharded_initial_report,
    runtime_sharded_initial_shard_to_jax_state,
)
from .state import from_jax_state, replace_jax_fields, to_jax_state

__all__ = [
    "build_jax_initialization_arrays",
    "build_jax_field_solver_arrays",
    "build_jax_static_context",
    "build_host_static_gmg_caches",
    "configure_jax",
    "from_jax_state",
    "initialize_jax_state",
    "make_runtime_sharded_initial_jax_state",
    "make_sharded_initial_jax_state_from_context",
    "RuntimeShardedInitialShard",
    "read_runtime_sharded_initial_shard",
    "runtime_sharded_initial_report",
    "runtime_sharded_initial_shard_to_jax_state",
    "replace_jax_fields",
    "scan_diagnostics_to_dict_list",
    "solve_diagnostics_to_dict",
    "step_diagnostics_to_dict",
    "step_jax_first",
    "to_jax_state",
]
