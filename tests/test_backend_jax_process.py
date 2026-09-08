from __future__ import annotations

import pytest

from genejax.backend.jax_process import current_jax_process_context


def test_jax_process_context_rejects_unknown_mode() -> None:
    pytest.importorskip("jax")

    with pytest.raises(ValueError, match="jax mode"):
        current_jax_process_context(mode="mpi")
