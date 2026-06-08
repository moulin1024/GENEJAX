from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from genejax.workflows.jax_runtime import initialization as runtime_initialization


def test_initialize_jax_state_uses_jax_distribution_builder(monkeypatch) -> None:
    host_context = SimpleNamespace(
        equilibrium=SimpleNamespace(mesh_plane=SimpleNamespace(r=np.arange(3, dtype=np.float64)))
    )
    static = SimpleNamespace(n_phi=2)
    expected_f = jnp.arange(2 * 1 * 3 * 4 * 5, dtype=jnp.float32).reshape((2, 1, 3, 4, 5))
    calls = []

    def fake_build_initial_distribution(actual_static):
        calls.append(actual_static)
        return expected_f

    monkeypatch.setattr(
        runtime_initialization,
        "build_initial_distribution",
        fake_build_initial_distribution,
    )

    state = runtime_initialization.initialize_jax_state(host_context, static)

    assert calls == [static]
    assert state.time.shape == ()
    assert int(state.step_index) == 0
    assert state.phi.shape == (2, 3)
    assert state.apar.shape == (2, 3)
    assert state.bpar.shape == (2, 3)
    np.testing.assert_array_equal(np.asarray(state.f), np.asarray(expected_f))
