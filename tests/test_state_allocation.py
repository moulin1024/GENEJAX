from __future__ import annotations

import pytest

from genejax.state import StateAxes


def test_state_axes_rejects_invalid_storage_mode() -> None:
    with pytest.raises(ValueError, match="storage"):
        StateAxes(storage="remote")
