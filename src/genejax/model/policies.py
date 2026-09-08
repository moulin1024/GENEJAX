"""Immutable field configuration; executable resources belong to runtime."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class FieldPolicy(Mapping[str, Any]):
    """Field algorithm selection, retaining read-only mapping access."""

    solver: str
    policy: Any
    levels: int = 1
    gmg_preconditioner_precision: str = "fp32"
    field_solve_distribution: str = "owner_broadcast"

    def __getitem__(self, key: str) -> Any:
        if key not in {item.name for item in fields(self)}:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(item.name for item in fields(self))

    def __len__(self) -> int:
        return len(fields(self))
