from __future__ import annotations

import json

from genejax.runtime import (
    runtime_event,
    runtime_event_to_jsonable,
)


def test_runtime_event_to_jsonable_handles_nested_payloads() -> None:
    event = runtime_event(
        "step_finished",
        step=3,
        scalar=1.25,
        values=(1, 2),
        opaque=object(),
    )

    payload = runtime_event_to_jsonable(event)

    assert payload["name"] == "step_finished"
    assert payload["step"] == 3
    assert payload["payload"]["scalar"] == 1.25
    assert payload["payload"]["values"] == [1, 2]
    assert isinstance(payload["payload"]["opaque"], str)
    json.dumps(payload)
