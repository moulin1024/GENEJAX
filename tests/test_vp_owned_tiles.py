"""Velocity boundary, quadrature, donation and end-to-end vp-sharding gates."""
from dataclasses import replace
import re
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P
from genejax.backend.jax.compat import shard_map

from genejax.backend.jax.phi_species import PhiSpeciesSharding, vp_halos
from genejax.kinetic._stencils import vp_terms_all
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from phi_distributed_case import write_phi_case


@pytest.mark.parametrize("vp,nvp", [(1, 80), (2, 80), (4, 80), (8, 80), (16, 80), (3, 6), (4, 8)])
def test_vp_global_edges_and_internal_stencils(vp, nvp):
    if jax.device_count() < vp:
        pytest.skip("requires up to sixteen devices")
    layout = PhiSpeciesSharding.build(phi_parts=1, species_parts=1, species_count=1, n_phi=2,
                                     vp_parts=vp, n_vp=nvp)
    value = jnp.asarray(np.random.default_rng(44).normal(size=(2, 1, 3, nvp, 2)))
    def local(x):
        return vp_terms_all(x, 2.5, .03, with_hyp_vp=True, halos=vp_halos(x, vp))
    fn = jax.jit(shard_map(local, mesh=layout.mesh, in_specs=layout.distribution_spec,
                          out_specs=(layout.distribution_spec,) * 2, check_rep=False))
    actual = fn(jax.device_put(value, layout.distribution))
    expected = vp_terms_all(value, 2.5, .03, with_hyp_vp=True)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-14)


def prepare_case(root, phi=2, vp=2, mu=2, sp=2):
    params = write_phi_case(root, n_phi=4, n_mu=4, n_vp=80)
    base = RunRequest.from_paths(params, field_solver="hypre", memory_mode="bounded",
                                time_stepping_scheme="ferk4", cache_endpoint_rhs=True)
    request = replace(base, sharding="phi_species", distributed_backend="jax",
                      phi_partitions=phi, vp_partitions=vp, mu_partitions=mu, species_partitions=sp)
    model = build_static_model_from_request(base)
    return base, request, model


@pytest.mark.parametrize("phi,vp,mu,sp", [(1, 2, 1, 1), (2, 2, 2, 2), (1, 16, 1, 1)])
def test_vp_rhs_moments_and_donation(tmp_path, monkeypatch, phi, vp, mu, sp):
    if jax.device_count() < phi * vp * mu * sp:
        pytest.skip("requires sixteen devices")
    monkeypatch.setenv("GENEJAX_OVERLAP_PLANES", "2")
    base, req, model = prepare_case(tmp_path, phi, vp, mu, sp)
    # Random values test internal interfaces, endpoint values and cancellation.
    state = allocate_initial_state_from_request(base, model)
    rng = np.random.default_rng(512)
    state = replace(state, distribution=jnp.asarray(rng.uniform(.1, 1., state.distribution.shape)),
                    fields=replace(state.fields, **{k: jnp.asarray(rng.normal(size=(4, 9)) * .001)
                                                  for k in ("phi", "apar", "bpar", "epar")}))
    layout = runtime_context_for_request(req, model).device_sharding
    owned = layout.place_state(state)
    ref, local = OwnedTileKernels(model), OwnedTileKernels(model, layout=layout)
    def args(k, s):
        return (*(getattr(s.fields, name) for name in ("phi", "apar", "bpar", "epar")),
                k.log_for(s.distribution))
    f, a = owned.distribution, args(local, owned)
    expected = ref.rhs(state.distribution, *args(ref, state))
    np.testing.assert_allclose(local.rhs(f, *a), expected, rtol=3e-11, atol=3e-11)
    for x, y in zip(local.maxwell(f), ref.maxwell(state.distribution)):
        np.testing.assert_allclose(x, y, rtol=3e-11, atol=3e-11)
    np.testing.assert_allclose(local.bpar(f), ref.maxwell(state.distribution)[3], rtol=3e-11, atol=3e-11)
    actual = local.ohm_cached(f, *a[:3], a[-1])
    wanted = ref.ohm_cached(state.distribution, *args(ref, state)[:3], args(ref, state)[-1])
    for x, y in zip(actual, wanted):
        np.testing.assert_allclose(x, y, rtol=3e-11, atol=3e-11)
    np.testing.assert_allclose(local.finish_rhs(actual[2], f, a[3]), expected, rtol=3e-11, atol=3e-11)
    cached = local.ohm_cached_halos(f, *a[:3], a[-1])
    finish = local.finish_rhs_halos.lower(cached[2], f, a[3], *cached[3:]).compile()
    assert finish.memory_analysis().alias_size_in_bytes == finish.memory_analysis().output_size_in_bytes
    assert not re.search(r"(?:collective-permute|all-gather|all-reduce)(?:-start)?\(", finish.as_text())
    np.testing.assert_allclose(local.finish_rhs_halos(cached[2], f, a[3], *cached[3:]), expected,
                               rtol=3e-11, atol=3e-11)
    for x, y in zip(local.first(f, *a, .01, .02), (state.distribution + .01 * expected, state.distribution + .02 * expected)):
        np.testing.assert_allclose(x, y, rtol=3e-11, atol=3e-11)
    compiled = local.advance.lower(f, f, f, *a, .01, .02).compile()
    assert compiled.memory_analysis().alias_size_in_bytes == 2 * f.nbytes // (phi * vp * mu * sp)
    acc, stage = local.advance(f, .3 * f, jnp.copy(f), *a, .01, .02)
    np.testing.assert_allclose(acc, .3 * state.distribution + .01 * expected, rtol=3e-11, atol=3e-11)
    np.testing.assert_allclose(stage, state.distribution + .02 * expected, rtol=3e-11, atol=3e-11)
    np.testing.assert_allclose(local.final(f, .3 * f, *a, .01), .3 * state.distribution + .01 * expected,
                               rtol=3e-11, atol=3e-11)
    for line in compiled.as_text().splitlines():
        if re.search(r"\b(?:all-reduce|all-gather)(?:-start)?\(", line):
            for shape in re.findall(r"f64\[([\d,]+)\]", line):
                assert np.prod([int(n) for n in shape.split(',')]) <= 4 * 9 * 2 * 6, line


@pytest.mark.parametrize("phi,vp,mu,sp", [(2, 2, 2, 2), (1, 16, 1, 1)])
def test_vp_initialization_and_cached_ferk4(tmp_path, monkeypatch, phi, vp, mu, sp):
    if jax.device_count() < 16:
        pytest.skip("requires sixteen devices")
    monkeypatch.setenv("GENEJAX_FIELD_OWNERS", "phi")
    monkeypatch.setenv("GENEJAX_BATCH_FIELD_DISPATCH", "1")
    monkeypatch.setenv("GENEJAX_REUSE_VP_HALOS", "1")
    monkeypatch.setenv("GENEJAX_BPAR_ONLY", "1")
    if phi == 2:
        monkeypatch.setenv("GENEJAX_VP_MESH_ORDER", "phi_vp_2x2")
    base, request, model = prepare_case(tmp_path, phi, vp, mu, sp)
    def prepare(req):
        ctx = runtime_context_for_request(req, model)
        state = allocate_initial_state_from_request(req, model)
        state = solve_initial_fields_for_runtime_state(req, model, state, runtime_context=ctx)
        return build_step_context(req, static_model=model, initial_state=state, runtime_context=ctx)
    local, distributed = prepare(base), prepare(request)
    a, b = local.state, distributed.state
    np.testing.assert_array_equal(a.distribution, b.distribution)
    for _ in range(5):
        a = local.step_function(local.plan, a).state
        b = distributed.step_function(distributed.plan, b).state
        for x, y in [(a.distribution, b.distribution), *[(getattr(a.fields, k), getattr(b.fields, k))
                                                        for k in ("phi", "apar", "bpar", "epar")]]:
            np.testing.assert_allclose(x, y, rtol=3e-9, atol=3e-10)
    np.testing.assert_allclose(local.plan.stepper.endpoint_rhs, distributed.plan.stepper.endpoint_rhs,
                               rtol=3e-9, atol=3e-10)


def test_vp_guardrails(tmp_path):
    for parts, size in ((0, 80), (3, 80), (80, 80), (2, None)):
        with pytest.raises(ValueError, match="vp"):
            PhiSpeciesSharding.build(phi_parts=1, species_parts=1, species_count=2,
                                     n_phi=4, vp_parts=parts, n_vp=size)
    params = write_phi_case(tmp_path, n_phi=4, n_mu=4, n_vp=80)
    base = RunRequest.from_paths(params)
    with pytest.raises(ValueError, match="bounded phi_species"):
        replace(base, vp_partitions=2)
    with pytest.raises(ValueError, match="bounded phi_species"):
        replace(base, vp_partitions=2, sharding="phi_species", distributed_backend="jax", memory_mode="legacy")


@pytest.mark.parametrize("order,phi_count,vp_count", [
    ("species_mu_vp_phi", 4, 1), ("species_mu_phi_vp", 1, 4), ("phi_vp_2x2", 2, 2)])
def test_vp_physical_placement(monkeypatch, order, phi_count, vp_count):
    if jax.device_count() < 16:
        pytest.skip("requires sixteen devices")
    monkeypatch.setenv("GENEJAX_VP_MESH_ORDER", order)
    layout = PhiSpeciesSharding.build(phi_parts=4, vp_parts=4, species_parts=1,
                                     species_count=1, n_phi=8, n_vp=80)
    devices = sorted(jax.devices(), key=lambda d: (d.process_index, d.id))[:16]
    grid = layout.mesh.devices[:, :, 0, 0]
    for start in range(0, 16, 4):
        coords = np.argwhere(np.isin(grid, devices[start:start + 4]))
        assert len(set(coords[:, 0])) == phi_count
        assert len(set(coords[:, 1])) == vp_count
