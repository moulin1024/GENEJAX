"""Runtime event serialization boundary."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

from genejax_refactor.runtime import RuntimeEvent, runtime_event_to_jsonable


class EventWriter(Protocol):
    """Future sink for serialized runtime events."""

    def write_events(self, events: tuple[dict[str, Any], ...]) -> None:
        """Write serialized event records."""


def serialize_runtime_events(
    events: Iterable[RuntimeEvent],
) -> tuple[dict[str, Any], ...]:
    """Convert runtime events to JSON-friendly dictionaries."""

    return tuple(runtime_event_to_jsonable(event) for event in events)
