from __future__ import annotations

import pytest

from genejax_refactor.backend.jax_process import current_jax_process_context


def test_single_host_jax_process_context_reports_primary_writer() -> None:
    pytest.importorskip("jax")

    context = current_jax_process_context(mode="single_host")
    metadata = dict(context.metadata())

    assert context.mode == "single_host"
    assert context.process_index == 0
    assert context.process_count == 1
    assert context.primary_writer is True
    assert metadata["jax_mode"] == "single_host"
    assert metadata["jax_process_index"] == 0
    assert metadata["jax_process_count"] == 1
    assert metadata["primary_writer"] is True


def test_jax_process_context_rejects_unknown_mode() -> None:
    pytest.importorskip("jax")

    with pytest.raises(ValueError, match="jax mode"):
        current_jax_process_context(mode="mpi")
