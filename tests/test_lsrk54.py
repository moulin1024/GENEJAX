"""CK54 coefficients, fourth-order extrapolation, donation and coupled stages."""
from dataclasses import replace
from math import log2
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from genejax.timestep.lsrk54_runner import A, B, C, field_weights
from genejax.backend.jax.stage_bundle import predict_fields
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.backend.jax.rz_tiles import RZTileKernels
from phi_distributed_case import write_phi_case
from test_owned_tiles import model_state


@pytest.mark.parametrize("setting", ["GENEJAX_MEMORY_ALLOCATOR", "TF_FORCE_UNIFIED_MEMORY"])
def test_hbm_rejects_managed_memory(monkeypatch, setting):
    from genejax.timestep.lsrk54_runner import FeLsrk54Runner
    monkeypatch.setenv(setting, "unified" if setting == "GENEJAX_MEMORY_ALLOCATOR" else "true")
    with pytest.raises(ValueError, match="non-unified"):
        FeLsrk54Runner(residual_storage="hbm")


def test_endpoint_reuse_rejects_grace_register(monkeypatch):
    from genejax.timestep.lsrk54_runner import FeLsrk54Runner
    monkeypatch.setenv("GENEJAX_LSRK_REUSE_ENDPOINT_RHS", "1")
    with pytest.raises(ValueError, match="device/HBM"):
        FeLsrk54Runner(residual_storage="pinned_host")


@pytest.mark.parametrize("source_bpar", [False, True])
def test_batched_stage_predictions(source_bpar):
    from genejax.state import FieldState
    from genejax.timestep.lsrk54_runner import predict_stage_fields
    names = ('phi','apar','bpar','epar')
    history = [FieldState(**{name: jnp.arange(24,dtype=jnp.float64).reshape(4,6)
               * (i+1) + j for j,name in enumerate(names)}) for i in range(4)]
    actual = predict_stage_fields(history,source_bpar=source_bpar)
    for stage,c in zip(actual,C[1:]):
        expected = predict_fields(history,field_weights(c))
        for name in names:
            target = history[-1].bpar if source_bpar and name == 'bpar' else getattr(expected,name)
            np.testing.assert_allclose(getattr(stage,name),target,rtol=3e-13,atol=3e-13)


def tableau():
    current, residual = np.zeros(5), np.zeros(5)
    rows = []
    for i, (a, b) in enumerate(zip(A, B)):
        rows.append(current.copy())
        residual *= a
        residual[i] += 1
        current += b * residual
    return np.array(rows), current


@pytest.mark.parametrize("bootstrap", [False, True])
def test_order_and_predictor(bootstrap):
    aa, bb = tableau()
    cc = np.array(C)
    np.testing.assert_allclose(aa.sum(axis=1), cc, atol=2e-13)
    for power in range(4):
        assert abs(bb @ cc**power - 1/(power+1)) < 3e-13
    assert abs(bb @ aa @ cc - 1/6) < 3e-13
    assert abs(bb @ aa @ (cc**2) - 1/12) < 3e-13
    assert abs(bb @ (cc * (aa @ cc)) - 1/8) < 3e-13
    assert abs(bb @ aa @ aa @ cc - 1/24) < 3e-13
    # With a field-only RHS, the hybrid has AB4 (not CK54) stability.
    np.testing.assert_allclose(bb @ np.array([field_weights(c) for c in C]),
                               np.array([-9.,37.,-59.,55.])/24, atol=3e-13)
    for c in C:
        for p in range(4):
            assert abs(np.dot(field_weights(c), np.arange(-3, 1, dtype=float)**p)-c**p) < 2e-14
    errors = []
    # Nonlinear coupling: f'=-0.5*f^2-0.5*field, field=f^2, f=1/(1+t).
    for n in (40, 80, 160):
        dt = 1/n
        history = ([1.] if bootstrap else
                   [(1/(1+j*dt))**2 for j in range(-3, 1)])
        f = 1.
        for _ in range(n):
            r = 0.
            for a, b, c in zip(A, B, C):
                field = np.dot(field_weights(c), history) if len(history) == 4 else f*f
                r = a*r + dt*(-.5*f*f-.5*field)
                f += b*r
            history = history[-3:] + [f*f]
        errors.append(abs(f-.5))
    assert min(log2(x/y) for x,y in zip(errors, errors[1:])) > 3.8


@pytest.mark.parametrize("phi,rz,vp,mu,sp", [(2,1,1,1,2),(1,1,2,2,2),(1,2,1,2,2)])
def test_lsrk_kernels(tmp_path, phi, rz, vp, mu, sp):
    parts = phi*rz*vp*mu*sp
    if jax.device_count() < parts:
        pytest.skip("requires up to eight devices")
    model, state = model_state(tmp_path, n_phi=4, n_mu=4)
    req = RunRequest.from_paths(tmp_path/'params_in.txt', memory_mode='minimum',
        time_stepping_scheme='fe-lsrk54', sharding='phi_species', distributed_backend='jax',
        phi_partitions=phi, rz_partitions=rz, vp_partitions=vp, mu_partitions=mu, species_partitions=sp)
    layout = runtime_context_for_request(req, model).device_sharding
    if rz > 1:
        state = replace(state, distribution=layout.rz_plan.pack(np.asarray(state.distribution),2),
            fields=replace(state.fields, **{k:layout.rz_plan.pack(np.asarray(getattr(state.fields,k)),1)
                                           for k in ('phi','apar','bpar','epar')}))
    state = layout.place_state(state)
    cls = RZTileKernels if rz > 1 else OwnedTileKernels
    tiles = cls(model, layout=layout, minimum_memory=True)
    f = state.distribution
    args = tuple(getattr(state.fields,k) for k in ('phi','apar','bpar','epar')) + (tiles.log_for(f),)
    rhs = np.asarray(tiles.rhs(f,*args))
    old = np.asarray(f).copy()
    r = tiles.lsrk_first(f,*args,.01)
    np.testing.assert_allclose(r,.01*rhs,rtol=3e-11,atol=3e-11)
    stats = tiles.lsrk_residual.lower(f,r,*args,-.4,.01).compile().memory_analysis()
    assert stats.alias_size_in_bytes == f.nbytes//parts
    prev = r
    r = tiles.lsrk_residual(f,r,*args,-.4,.01)
    r.block_until_ready()
    assert prev.is_deleted()
    np.testing.assert_allclose(r,.006*rhs,rtol=3e-11,atol=3e-11)
    stats = tiles.lsrk_update.lower(f,r,.2).compile().memory_analysis()
    assert stats.alias_size_in_bytes == f.nbytes//parts
    out = tiles.lsrk_update(f,r,.2)
    out.block_until_ready()
    assert f.is_deleted()
    np.testing.assert_allclose(out,old+.0012*rhs,rtol=3e-11,atol=3e-11)


@pytest.mark.parametrize("storage", ["device", "hbm", "pinned_host"])
@pytest.mark.parametrize("timing", ["0", "1"])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("batch_predict", [False, True])
def test_coupled_runner_against_full_storage(tmp_path, monkeypatch, storage, timing, reuse, batch_predict):
    monkeypatch.setenv("GENEJAX_LSRK_BATCH_PREDICT", "1" if batch_predict else "0")
    if reuse and storage == "pinned_host":
        pytest.skip("endpoint reuse is device-register only")
    monkeypatch.setenv("GENEJAX_LSRK_REUSE_ENDPOINT_RHS", "1" if reuse else "0")
    monkeypatch.setenv("GENEJAX_LSRK_RESIDUAL_STORAGE",storage)
    monkeypatch.setenv("GENEJAX_TIMING",timing)
    if jax.device_count() < 4:
        pytest.skip('requires four devices')
    monkeypatch.setenv('GENEJAX_FIELD_OWNERS','phi')
    params = write_phi_case(tmp_path,n_phi=4,n_vp=8,n_mu=4)
    req = RunRequest.from_paths(params,memory_mode='minimum',time_stepping_scheme='fe-lsrk54',
        sharding='phi_species', distributed_backend='jax', phi_partitions=2,species_partitions=2)
    model = build_static_model_from_request(req)
    def prepare():
        ctx = runtime_context_for_request(req,model)
        state = allocate_initial_state_from_request(req,model)
        state = solve_initial_fields_for_runtime_state(req,model,state,runtime_context=ctx)
        return build_step_context(req,static_model=model,initial_state=state,runtime_context=ctx)
    owned, reference = prepare(), prepare()
    if storage == "hbm":
        assert owned.plan.stepper.residual_storage == "hbm"
        assert getattr(owned.plan.stepper.tiles, "host_residual", None) is None
        names = ("lsrk_first_fused", "lsrk_stage_fused") if owned.plan.stepper.tiles.use_kinetic_pallas else ("lsrk_first", "lsrk_residual")
        for name in names:
            original = getattr(owned.plan.stepper.tiles, name)
            def checked(*args, _original=original):
                result = _original(*args)
                arrays = result if isinstance(result, tuple) else (result,)
                for arr in arrays:
                    assert arr.sharding.memory_kind in {"device", "unpinned_host"}
                    if jax.local_devices()[0].platform == "gpu":
                        assert arr.sharding.memory_kind == "device"
                return result
            setattr(owned.plan.stepper.tiles, name, checked)
    actual, expected = owned.state, reference.state
    rr = reference.plan.stepper
    aa, bb = tableau()
    history = []
    dt = owned.plan.dt
    calls = []
    original_maxwell = owned.plan.stepper._maxwell
    def counted(*args):
        calls.append(1)
        return original_maxwell(*args)
    owned.plan.stepper._maxwell = counted
    if reuse:
        def unexpected_first(*args):
            raise AssertionError("cached first stage recomputed the kinetic RHS")
        owned.plan.stepper.tiles.lsrk_first = unexpected_first
        if hasattr(owned.plan.stepper.tiles, "lsrk_first_fused"):
            owned.plan.stepper.tiles.lsrk_first_fused = unexpected_first
        rhs = actual.distribution
        stats = owned.plan.stepper.tiles.lsrk_cached_first.lower(rhs,dt).compile().memory_analysis()
        assert stats.alias_size_in_bytes == rhs.addressable_shards[0].data.nbytes
    for step in range(6 if reuse else 5):
        if step == 5:
            # A replacement state must discard old history/cache before use.
            actual = replace(actual, distribution=jnp.copy(actual.distribution))
            history = []
        log = rr.tiles.log_for(expected.distribution)
        fields = expected.fields
        if not history:
            fields,_ = rr._maxwell(expected.distribution,fields)
            fields,_ = rr._ohm(expected.distribution,fields,log)
            history.append(fields)
        ks = []
        for i,c in enumerate(C):
            f = expected.distribution + dt * sum((aa[i,j]*ks[j] for j in range(i)),start=0.)
            if i == 0:
                stage_fields = fields
            elif len(history) == 4:
                stage_fields = rr._source_bpar(f,predict_fields(history,field_weights(c)))
            else:
                stage_fields,_ = rr._maxwell(f,fields)
                stage_fields,_ = rr._ohm(f,stage_fields,log)
                fields = stage_fields
            args = tuple(getattr(stage_fields,k) for k in ('phi','apar','bpar','epar'))+(log,)
            ks.append(rr.tiles.rhs(f,*args))
        f = expected.distribution + dt*sum(b*k for b,k in zip(bb,ks))
        fields,_ = rr._maxwell(f,fields)
        fields,_ = rr._ohm(f,fields,log)
        expected = replace(expected,distribution=f,fields=fields)
        history = [*history[-3:],fields]
        previous = actual.distribution
        old_cached = owned.plan.stepper.endpoint_rhs
        calls.clear()
        actual = owned.step_function(owned.plan,actual).state
        assert (owned.plan.stepper.last_timing is not None) == (timing == "1")
        assert previous.is_deleted()
        assert len(calls) == (6 if step in (0,5) else 5 if step < 3 else 1)
        assert (owned.plan.stepper.endpoint_rhs is not None) == reuse
        if old_cached is not None and step != 5:
            assert old_cached.is_deleted()
        assert len(owned.plan.stepper.history) == (2 if step == 5 else min(step+2,4))
        np.testing.assert_allclose(actual.distribution,expected.distribution,rtol=3e-9,atol=3e-10)
        for key in ('phi','apar','bpar','epar'):
            np.testing.assert_allclose(getattr(actual.fields,key),getattr(expected.fields,key),rtol=3e-9,atol=3e-10)


def test_rejects_three_register_configuration(tmp_path):
    params = write_phi_case(tmp_path)
    with pytest.raises(ValueError,match='minimum or bounded memory'):
        RunRequest.from_paths(params,time_stepping_scheme='fe-lsrk54')


def test_retention_rejected_before_consuming_state():
    from types import SimpleNamespace
    from genejax.runtime.loop import run_steps
    from genejax.runtime.types import RunRetention
    with pytest.raises(ValueError,match='cannot retain'):
        run_steps(SimpleNamespace(stepper=SimpleNamespace(consumes_distribution=True)),
                      None, num_steps=1, step_function=None, retention=RunRetention(step_results=True))


@pytest.mark.parametrize("n_phi,phi,rz,vp,mu,sp", [
    (2, 2, 1, 1, 1, 2),
    (8, 2, 1, 1, 1, 2),
    (8, 1, 1, 1, 2, 2),
    (8, 1, 1, 2, 2, 2),
    (8, 2, 2, 1, 1, 2),
    (32, 2, 1, 1, 1, 2),
])
def test_host_stage_ownership_and_numerics(tmp_path, n_phi, phi, rz, vp, mu, sp):
    parts = phi * rz * vp * mu * sp
    if jax.device_count() < parts:
        pytest.skip("requires up to eight devices")
    model, state = model_state(tmp_path, n_phi=n_phi, n_mu=4)
    req = RunRequest.from_paths(
        tmp_path / "params_in.txt",
        memory_mode="minimum",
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
    tiles = cls(model, layout=layout, minimum_memory=True)
    if jax.local_devices()[0].platform == "gpu":
        assert tiles.use_kinetic_pallas
    tiles.enable_lsrk_host_residual()
    host = tiles.host_residual

    current = state.distribution
    args = tuple(getattr(state.fields, k) for k in ("phi", "apar", "bpar", "epar")) + (tiles.log_for(current),)
    reference = jnp.copy(current)
    reference_r = None
    residual = None
    for stage, (a, b) in enumerate(zip(A, B)):
        rhs = tiles.rhs(reference, *args)
        reference_r = 0.0001 * rhs if stage == 0 else a * reference_r + 0.0001 * rhs
        reference = reference + b * reference_r
        old_f = current
        current, residual = host.stage(current, residual, *args, a, b, 0.0001, stage == 4)
        current.block_until_ready()
        assert old_f.is_deleted()
        np.testing.assert_allclose(current, reference, rtol=3e-10, atol=3e-11)
        if stage == 4:
            assert residual is None
        elif jax.local_devices()[0].platform == "gpu":
            assert isinstance(residual, tuple) and len(residual) == n_phi // phi
            assert all(plane.sharding.memory_kind == "pinned_host" for plane in residual)
        else:
            assert residual is not None
    host.close()
    host.close()  # Idempotent close.
