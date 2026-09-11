from __future__ import annotations

import pytest

from genejax.backend.jax_process import current_jax_process_context


def test_jax_process_context_rejects_unknown_mode() -> None:
    pytest.importorskip("jax")

    with pytest.raises(ValueError, match="jax mode"):
        current_jax_process_context(mode="mpi")


def test_distributed_startup_uses_explicit_topology_or_discovery(monkeypatch):
    import jax

    from genejax.backend.jax_process import initialize_jax_distributed

    calls = []
    monkeypatch.setattr(jax.distributed, "is_initialized", lambda: False, raising=False)
    monkeypatch.setattr(jax.distributed, "initialize", lambda **kwargs: calls.append(kwargs))
    initialize_jax_distributed()
    initialize_jax_distributed(coordinator_address="host:1234", num_processes=3, process_id=2, local_device_ids=(0,))
    assert calls == [{}, dict(coordinator_address="host:1234", num_processes=3, process_id=2, local_device_ids=(0,))]
    monkeypatch.setattr(jax.distributed, "is_initialized", lambda: True)
    initialize_jax_distributed()
    assert len(calls) == 2
