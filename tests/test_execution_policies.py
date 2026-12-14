"""Unit and integration tests for centralized immutable ExecutionPolicies."""

from __future__ import annotations

import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse

from genejax.kinetic import _stencils
from genejax.kinetic.static_operator import _jax_padded_maps, _map_operators, _parallel_psolvers
from genejax.model.policies import (
    ExecutionPolicies,
    FieldDispatchPolicy,
    HyprePolicy,
    KernelTuningPolicy,
    MemoryPolicy,
    ObservabilityPolicy,
    PhysicsPolicy,
    ShardingTransportPolicy,
    resolve_execution_policies,
)


def test_execution_policies_defaults_and_json_serialization() -> None:
    policies = ExecutionPolicies.from_env({})
    assert policies.physics == PhysicsPolicy()
    assert policies.memory == MemoryPolicy()
    assert policies.field_dispatch == FieldDispatchPolicy()
    assert policies.sharding == ShardingTransportPolicy()
    assert policies.kernel == KernelTuningPolicy()
    assert policies.hypre == HyprePolicy()
    assert policies.observability == ObservabilityPolicy()
    assert policies.field_dispatch.field_owners == "auto"
    assert policies.field_dispatch.split_field_planes is None
    resolved_gpu = policies.field_dispatch.resolve_for_runtime(on_gpu=True, field_solver="hypre")
    assert resolved_gpu.field_owners == "phi"
    assert resolved_gpu.split_field_planes is True
    resolved_cpu = policies.field_dispatch.resolve_for_runtime(on_gpu=False, field_solver="hypre")
    assert resolved_cpu.field_owners == "global"
    assert resolved_cpu.split_field_planes is False
    explicit_global = FieldDispatchPolicy(field_owners="global").resolve_for_runtime(
        on_gpu=True, field_solver="hypre",
    )
    assert explicit_global.field_owners == "global"
    encoded = json.dumps(policies.to_dict())
    decoded = json.loads(encoded)
    assert decoded["physics"]["parallel_stencil"] == "native"
    assert decoded["kernel"]["map_backend"] == "tile"
    assert decoded["kernel"]["static_lax_map_axes"] == ["phi"]


def test_execution_policies_from_env_parses_all_groups() -> None:
    env = {
        "GENEJAX_PARALLEL_STENCIL": "skew",
        "GENEJAX_BPAR_ONLY": "1",
        "GENEJAX_LSRK_RESIDUAL_STORAGE": "hbm",
        "GENEJAX_LSRK_REUSE_ENDPOINT_RHS": "1",
        "GENEJAX_MINIMUM_RHS_MU_TILE": "5",
        "XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB": "128",
        "GENEJAX_FIELD_OWNERS": "phi",
        "GENEJAX_FIELD_OWNER_PLACEMENT": "mu_round_robin",
        "GENEJAX_PACK_FIELD_BRIDGE": "1",
        "GENEJAX_BATCH_FIELD_DISPATCH": "1",
        "GENEJAX_LSRK_EXTRAPOLATE_ENDPOINT_GUESS": "1",
        "GENEJAX_LSRK_BATCH_PREDICT": "1",
        "GENEJAX_PHI_HALO_SCHEDULE": "paired",
        "GENEJAX_PHI_HALO_SELECT": "dataflow",
        "GENEJAX_MU_MESH_ORDER": "species_mu_phi",
        "GENEJAX_VP_MESH_ORDER": "phi_vp_2x2",
        "GENEJAX_FUSED_INITIAL_BROADCAST": "1",
        "GENEJAX_MAP_BACKEND": "csr",
        "GENEJAX_MAP_BATCH_ROWS": "512",
        "GENEJAX_FUSE_Y_MAPS": "1",
        "GENEJAX_STATIC_LAX_MAP_AXES": "phi,mu",
        "GENEJAX_OVERLAP_PLANES": "2",
        "GENEJAX_OVERLAP_ALLOW_PARTIAL": "1",
        "GENEJAX_LOCAL_PREFIX_UNROLL": "1",
        "GENEJAX_TUPLE_STENCIL": "1",
        "GENEJAX_BSPLINE_DISABLE_RAW_KERNEL": "true",
        "GENEJAX_BSPLINE_PROFILE": "on",
        "GENEJAX_TIMING": "1",
        "GENEJAX_HYPRE_TRACE": "1",
        "GENEJAX_HYPRE_NUM_SWEEPS": "2",
    }
    policies = ExecutionPolicies.from_env(env)
    assert policies.physics.parallel_stencil == "skew"
    assert policies.physics.bpar_only is True
    assert policies.memory.residual_storage == "hbm"
    assert policies.memory.reuse_endpoint_rhs is True
    assert policies.memory.minimum_rhs_mu_tile == 5
    assert policies.memory.pinned_host_limit_gb == 128
    assert policies.field_dispatch.field_owners == "phi"
    assert policies.field_dispatch.owner_placement == "mu_round_robin"
    assert policies.field_dispatch.pack_field_bridge is True
    assert policies.field_dispatch.batch_field_dispatch is True
    assert policies.field_dispatch.extrapolate_endpoint_guess is True
    assert policies.field_dispatch.batch_predict is True
    assert policies.sharding.phi_halo_schedule == "paired"
    assert policies.sharding.phi_halo_select == "dataflow"
    assert policies.sharding.mu_mesh_order == "species_mu_phi"
    assert policies.sharding.vp_mesh_order == "phi_vp_2x2"
    assert policies.sharding.fused_initial_broadcast is True
    assert policies.kernel.map_backend == "csr"
    assert policies.kernel.map_batch_rows == 512
    assert policies.kernel.fuse_y_maps is True
    assert policies.kernel.static_lax_map_axes == ("mu", "phi")
    assert policies.kernel.overlap_planes == 2
    assert policies.kernel.bspline_raw_kernel is False
    assert policies.kernel.bspline_profile is True
    assert policies.observability.timing_enabled is True
    assert policies.observability.hypre_trace is True
    assert policies.hypre.num_sweeps == 2


@pytest.mark.parametrize(
    "bad_env,match",
    [
        ({"GENEJAX_PARALLEL_STENCIL": "bogus"}, "native or skew"),
        ({"GENEJAX_LSRK_RESIDUAL_STORAGE": "disk"}, "device, hbm or pinned_host"),
        ({"GENEJAX_MINIMUM_RHS_MU_TILE": "3"}, "2, 4, 5 or 8"),
        ({"GENEJAX_FIELD_OWNERS": "rz"}, "global or phi"),
        ({"GENEJAX_FIELD_OWNER_PLACEMENT": "bad"}, "mu_zero, mu_round_robin or redundant"),
        ({"GENEJAX_PHI_HALO_SCHEDULE": "star"}, "ring, paired or striped"),
        ({"GENEJAX_PHI_HALO_SELECT": "bad"}, "conditional or dataflow"),
        ({"GENEJAX_MAP_BACKEND": "dense"}, "tile or csr"),
        ({"GENEJAX_MAP_BATCH_ROWS": "0"}, "between 1 and 4096"),
        ({"GENEJAX_OVERLAP_PLANES": "5"}, "between 0 and 4"),
        ({"GENEJAX_STATIC_LAX_MAP_AXES": "vp"}, "unsupported axes"),
    ],
)
def test_execution_policies_reject_invalid_values(bad_env, match) -> None:
    with pytest.raises(ValueError, match=match):
        ExecutionPolicies.from_env(bad_env)


def test_memory_policy_lsrk_mutual_exclusion_rules() -> None:
    with pytest.raises(ValueError, match="non-unified device allocator"):
        MemoryPolicy(residual_storage="hbm", allocator="unified").validate_for_lsrk()
    with pytest.raises(ValueError, match="endpoint RHS reuse"):
        MemoryPolicy(reuse_endpoint_rhs=False, reuse_endpoint_dfdvp=True).validate_for_lsrk()
    with pytest.raises(ValueError, match="device/HBM residual storage"):
        MemoryPolicy(residual_storage="pinned_host", reuse_endpoint_rhs=True).validate_for_lsrk()
    with pytest.raises(ValueError, match="not both"):
        layout = SimpleNamespace(mesh=SimpleNamespace(shape={"vp": 2}))
        MemoryPolicy(
            reuse_endpoint_rhs=True,
            reuse_endpoint_dfdvp=True,
            reuse_vp_halos=True,
        ).validate_for_lsrk(layout=layout)


def test_native_and_skew_parallel_stencil_coexist_in_same_process() -> None:
    """Verify GENEJAX_PARALLEL_STENCIL is no longer frozen at import time."""

    n_mesh, n_phi = 5, 5
    identity = sparse.eye(n_mesh, format="csr")
    csr_dict = {
        "i": identity.indptr + 1,
        "j": identity.indices + 1,
        "val": identity.data,
    }
    ctx = SimpleNamespace(
        run=SimpleNamespace(numerical_scheme=SimpleNamespace(hyp_y=0.0)),
        metadata={"mesh_masks": {"is_compute": np.ones(n_mesh, dtype=np.float64)}},
        equilibrium=SimpleNamespace(
            fields={
                "jacobian": np.linspace(1.0, 2.0, n_mesh),
                "absB": np.linspace(1.5, 2.5, n_mesh),
            },
            fieldline_lengths={
                "fll_negative2": np.full(n_mesh, 2.0),
                "fll_negative1": np.full(n_mesh, 1.0),
                "fll_positive1": np.full(n_mesh, 1.2),
                "fll_positive2": np.full(n_mesh, 2.3),
            },
            map_matrices={
                "map_negative2_plane001": csr_dict,
                "map_negative1_plane001": csr_dict,
                "map_positive1_plane001": csr_dict,
                "map_positive2_plane001": csr_dict,
            },
        ),
    )

    maps_native = _map_operators(ctx, n_mesh, parallel_stencil="native")
    maps_skew = _map_operators(ctx, n_mesh, parallel_stencil="skew")
    assert "pT" not in maps_native
    assert "pT" in maps_skew

    pref_native = _parallel_psolvers(ctx, parallel_stencil="native")
    pref_skew = _parallel_psolvers(ctx, parallel_stencil="skew")
    assert "skw_post" not in pref_native
    assert "skw_post" in pref_skew

    rng = np.random.default_rng(7)
    values = jnp.asarray(rng.standard_normal((n_phi, n_mesh)))
    j_maps_skew = _jax_padded_maps(maps_skew, n_mesh, jnp, map_backend="tile")
    j_pref_skew = {k: jnp.asarray(v) for k, v in pref_skew.items()}

    d_native, _ = _stencils.y_first_hyper_toroidal(
        values[2], values, j_maps_skew, j_pref_skew, 2, with_hyp_y=False, parallel_stencil="native"
    )
    d_skew, _ = _stencils.y_first_hyper_toroidal(
        values[2], values, j_maps_skew, j_pref_skew, 2, with_hyp_y=False, parallel_stencil="skew"
    )
    assert not np.allclose(d_native, d_skew)


def test_resolve_execution_policies_precedence(monkeypatch) -> None:
    monkeypatch.setenv("GENEJAX_PARALLEL_STENCIL", "skew")
    env_resolved = resolve_execution_policies()
    assert env_resolved.physics.parallel_stencil == "skew"

    explicit = ExecutionPolicies(physics=PhysicsPolicy(parallel_stencil="native"))
    pinned_model = SimpleNamespace(policies={"execution_explicit": explicit})
    assert resolve_execution_policies(model=pinned_model).physics.parallel_stencil == "native"
    assert resolve_execution_policies(explicit).physics.parallel_stencil == "native"
