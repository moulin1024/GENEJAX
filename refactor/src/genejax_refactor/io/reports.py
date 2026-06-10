"""Runtime report serialization boundary."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Protocol

from genejax_refactor.runtime import RuntimeReport


class ReportWriter(Protocol):
    """Future sink for serialized runtime reports."""

    def write_report(self, report: dict[str, Any]) -> None:
        """Write one serialized runtime report."""


def serialize_runtime_report(report: RuntimeReport) -> dict[str, Any]:
    """Convert a runtime report to a JSON-friendly dictionary."""

    return _jsonable(asdict(report))


def _jsonable(value):
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    return repr(value)
