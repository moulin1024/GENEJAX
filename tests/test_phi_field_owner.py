"""One execution per phi owner, field-only broadcasts, and global diagnostics."""
from types import SimpleNamespace
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.phi_field_owner import PhiFieldOwner
from genejax.backend.phi_species import PhiSpeciesSharding
from genejax.field_solver.stage import EquationSolveDiagnostics, FieldSolveDiagnostics, FieldSolveOutputs


@pytest.mark.parametrize("mu", [1, 2])
def test_only_phi_owners_execute_solves(monkeypatch, mu):
    if jax.device_count() < 4 * mu:
        pytest.skip("requires up to eight devices")
    monkeypatch.setenv("GENEJAX_MU_MESH_ORDER", "mu_phi_species")
    layout = PhiSpeciesSharding.build(phi_parts=2, species_parts=2, mu_parts=mu,
                                      species_count=2, n_phi=4, n_mu=8)
    calls = []
    lock = threading.Lock()
    def record(kind, phi, species, mu_index):
        with lock:
            calls.append((int(kind), int(phi), int(species), int(mu_index)))
    def diagnostic():
        return EquationSolveDiagnostics(jax.lax.axis_index("phi") + 1., jnp.asarray(.01), jnp.asarray(3))
    def mark(kind):
        jax.debug.callback(record, kind, jax.lax.axis_index("phi"), jax.lax.axis_index("species"),
                           jax.lax.axis_index("mu") if mu > 1 else 0)
    def maxwell(inputs, static, caches, *, initial_guess):
        mark(0)
        return FieldSolveOutputs(inputs.b_qn + initial_guess.phi,
            inputs.b_amps_law + initial_guess.apar, inputs.b_bpar, None,
            FieldSolveDiagnostics(diagnostic(), diagnostic()))
    def ohm(inputs, *, initial_guess):
        mark(1)
        return inputs.b_ohm + initial_guess, diagnostic()
    model = SimpleNamespace(field_static=None, field_caches=None)
    owner = PhiFieldOwner(model, SimpleNamespace(field_solver=maxwell, ohm_solver=ohm), layout)
    value = jax.device_put(np.arange(12., dtype=np.float64).reshape(4, 3), layout.fields)
    phi, apar, bpar, ds = owner.maxwell(value, value, value, value, value, value)
    epar, ohm_ds = owner.ohm(value, value, value)
    jax.block_until_ready((phi, apar, bpar, epar, ds, ohm_ds))
    jax.effects_barrier()
    assert sorted(calls) == [(kind, p, 0, 0) for kind in (0, 1) for p in (0, 1)]
    for result in (phi, apar, epar):
        np.testing.assert_array_equal(result, 2 * value)
        assert result.sharding.is_equivalent_to(layout.fields, 2)
    np.testing.assert_array_equal(bpar, value)
    np.testing.assert_allclose(ds, [[2., .01, 3.], [2., .01, 3.]])
    np.testing.assert_allclose(ohm_ds, [2., .01, 3.])
    flags = np.asarray(owner.owner_flags())
    expected = np.zeros((2, mu, 2), dtype=np.int32)
    expected[:, 0, 0] = 1
    np.testing.assert_array_equal(flags, expected)
