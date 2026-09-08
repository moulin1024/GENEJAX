"""Applied communication result records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AppliedCommunicationContext:
    """Typed stage-facing view of backend communication results."""

    halo_distribution_by_rank: tuple[tuple[int, Any], ...] = ()
    reductions: tuple[tuple[str, Any], ...] = ()
    field_solver_input: Any | None = None
    broadcast_fields_by_rank: tuple[tuple[int, Any], ...] = ()

    def reduction(self, name: str) -> Any:
        """Return one named reduction result."""

        for key, value in self.reductions:
            if key == name:
                return value
        raise KeyError(name)
