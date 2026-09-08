"""Structured runtime events."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RuntimeEvent:
    """One JSON-serializable runtime lifecycle event."""

    name: str
    step: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)


def runtime_event(name: str, *, step: int | None = None, **payload) -> RuntimeEvent:
    """Create a runtime event with a JSON-friendly payload."""

    return RuntimeEvent(name=name, step=step, payload=dict(payload))


def runtime_event_to_jsonable(event: RuntimeEvent) -> dict[str, Any]:
    """Return a JSON-serializable event dictionary."""

    return _jsonable(asdict(event))


def _jsonable(value):
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    return repr(value)
