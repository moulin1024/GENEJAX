"""Parity tests for the unified CUDA + pure-C++17 CPU kinetic XLA FFI backend.

Verifies exact agreement (rtol=1e-11, atol=1e-11) between the compiled kinetic
FFI kernels and the pure-JAX reference across:
- native and skew parallel stencils,
- single-device, phi+species, vp+mu, and RZ sharding,
- all stage modes (rhs, ohm, ohm_cached + finish_rhs, FERK4, FE-LSRK54 device
  and host-offloaded residual staging, maxwell, bpar, coulomb_log).
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.backend.jax.rz_tiles import RZTileKernels
from genejax.model.policies import ExecutionPolicies, KernelTuningPolicy, PhysicsPolicy
from genejax.state import DynamicState, FieldState
from genejax.timestep.lsrk54_runner import A, B
from genejax.workflows import RunRequest, build_static_model_from_request
from genejax.workflows.execution import runtime_context_for_request
from phi_distributed_case import write_phi_case


def _random_case(tmp_path, monkeypatch, *, n_phi=4, n_vp=8, n_mu=4, parallel_stencil="native"):
    monkeypatch.setenv("GENEJAX_PARALLEL_STENCIL", parallel_stencil)
    params = write_phi_case(tmp_path, n_phi=n_phi, n_vp=n_vp, n_mu=n_mu)
    req = RunRequest.from_paths(params, field_solver="hypre")
    model = build_static_model_from_request(req)
    rng = np.random.default_rng(1234 if parallel_stencil == "native" else 5678)
    f = jnp.asarray(
        rng.uniform(0.1, 1.0, (n_phi, 2, 9, model.velocity_grid.vp.size, model.velocity_grid.mu.size))
    )
    fields = FieldState(
        **{k: jnp.asarray(rng.normal(size=(n_phi, 9)) * 0.001) for k in ("phi", "apar", "bpar", "epar")}
    )
    return params, model, DynamicState(distribution=f, fields=fields, time=0.0, step=0)


@pytest.mark.parametrize("parallel_stencil", ["native", "skew"])
@pytest.mark.parametrize("phi,rz,vp,mu,sp", [
    (1, 1, 1, 1, 1),
    (2, 1, 1, 1, 2),
    (1, 1, 2, 2, 1),
    (2, 2, 1, 1, 1),
])
def test_kinetic_ffi_matches_pure_jax_reference(tmp_path, monkeypatch, parallel_stencil, phi, rz, vp, mu, sp):
    parts = phi * rz * vp * mu * sp
    if jax.device_count() < parts:
        pytest.skip(f"requires {parts} devices")

    params, model, state = _random_case(
        tmp_path, monkeypatch, n_phi=4, n_vp=8, n_mu=4, parallel_stencil=parallel_stencil
    )
    layout = None
    if parts > 1:
        req = RunRequest.from_paths(
            params,
            field_solver="hypre",
            memory_mode="bounded",
            sharding="phi_species",
            distributed_backend="jax",
            phi_partitions=phi,
            rz_partitions=rz,
            vp_partitions=vp,
            mu_partitions=mu,
            species_partitions=sp,
        )
        layout = runtime_context_for_request(req, model).device_sharding
        if rz > 1:
            state = replace(
                state,
                distribution=layout.rz_plan.pack(np.asarray(state.distribution), 2),
                fields=replace(
                    state.fields,
                    **{k: layout.rz_plan.pack(np.asarray(getattr(state.fields, k)), 1)
                       for k in ("phi", "apar", "bpar", "epar")},
                ),
            )
        state = layout.place_state(state)

    cls = RZTileKernels if rz > 1 else OwnedTileKernels
    ffi_policies = ExecutionPolicies(
        physics=PhysicsPolicy(parallel_stencil=parallel_stencil),
        kernel=KernelTuningPolicy(fused_kinetic_ffi=True),
    )
    jax_policies = ExecutionPolicies(
        physics=PhysicsPolicy(parallel_stencil=parallel_stencil),
        kernel=KernelTuningPolicy(fused_kinetic_ffi=False),
    )
    ffi_tiles = cls(model, layout=layout, policies=ffi_policies)
    ref_tiles = cls(model, layout=layout, policies=jax_policies)
    assert ffi_tiles.use_kinetic_ffi is True
    assert ref_tiles.use_kinetic_ffi is False

    f = state.distribution
    fields = state.fields
    log = ffi_tiles.log_for(f)
    args = (fields.phi, fields.apar, fields.bpar, fields.epar, log)

    # Maxwell, Bpar, Coulomb log
    for actual, expected in zip(ffi_tiles.maxwell(f), ref_tiles.maxwell(f), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ffi_tiles.bpar(f), ref_tiles.bpar(f), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ffi_tiles.coulomb_log(f), ref_tiles.coulomb_log(f), rtol=1e-11, atol=1e-11)

    # RHS
    rhs_ref = ref_tiles.rhs(f, *args)
    rhs_ffi = ffi_tiles.rhs(f, *args)
    np.testing.assert_allclose(rhs_ffi, rhs_ref, rtol=1e-11, atol=1e-11)

    # Ohm + Ohm cached + finish_rhs
    for actual, expected in zip(
        ffi_tiles.ohm(f, fields.phi, fields.apar, fields.bpar, log),
        ref_tiles.ohm(f, fields.phi, fields.apar, fields.bpar, log),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    ohm_ffi = ffi_tiles.ohm_cached(f, fields.phi, fields.apar, fields.bpar, log)
    ohm_ref = ref_tiles.ohm_cached(f, fields.phi, fields.apar, fields.bpar, log)
    for actual, expected in zip(ohm_ffi, ohm_ref, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    fin_ffi = ffi_tiles.finish_rhs(ohm_ffi[2], f, fields.epar)
    fin_ref = ref_tiles.finish_rhs(ohm_ref[2], f, fields.epar)
    np.testing.assert_allclose(fin_ffi, fin_ref, rtol=1e-11, atol=1e-11)

    # FERK4 stages (first, advance, final)
    for actual, expected in zip(
        ffi_tiles.first(f, *args, 0.01, 0.02),
        ref_tiles.first(f, *args, 0.01, 0.02),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    acc_ffi, stg_ffi = ffi_tiles.advance(f, 0.3 * f, jnp.copy(f), *args, 0.01, 0.02)
    acc_ref, stg_ref = ref_tiles.advance(f, 0.3 * f, jnp.copy(f), *args, 0.01, 0.02)
    np.testing.assert_allclose(acc_ffi, acc_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(stg_ffi, stg_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        ffi_tiles.final(f, 0.3 * f, *args, 0.01),
        ref_tiles.final(f, 0.3 * f, *args, 0.01),
        rtol=1e-11,
        atol=1e-11,
    )

    # FE-LSRK54 fused device stages AND host-offloaded residual stages
    cur_dev = jnp.copy(f)
    res_dev = None
    cur_host = jnp.copy(f)
    res_host = None
    cur_ref = jnp.copy(f)
    res_ref = None
    ffi_tiles.enable_lsrk_host_residual()
    host = ffi_tiles.host_residual
    dt = 0.0005
    try:
        for stage_idx, (a_val, b_val) in enumerate(zip(A, B, strict=True)):
            # Reference pure-JAX LSRK stage
            rhs_s = ref_tiles.rhs(cur_ref, *args)
            res_ref = dt * rhs_s if stage_idx == 0 else a_val * res_ref + dt * rhs_s
            cur_ref = cur_ref + b_val * res_ref

            # Fused FFI device LSRK stage
            if stage_idx == 0:
                cur_dev, res_dev = ffi_tiles.lsrk_first_fused(cur_dev, *args, b_val, dt)
            elif stage_idx == 4:
                cur_dev, res_dev = ffi_tiles.lsrk_stage_fused_last(cur_dev, res_dev, *args, a_val, b_val, dt)
            else:
                cur_dev, res_dev = ffi_tiles.lsrk_stage_fused(cur_dev, res_dev, *args, a_val, b_val, dt)

            # Fused FFI host-offloaded LSRK stage
            cur_host, res_host = host.stage(cur_host, res_host, *args, a_val, b_val, dt, stage_idx == 4)

            np.testing.assert_allclose(cur_dev, cur_ref, rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(cur_host, cur_ref, rtol=1e-10, atol=1e-11)
        assert res_host is None
    finally:
        host.close()
