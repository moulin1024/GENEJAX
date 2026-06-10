"""Backend device placement metadata."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackendPlacement:
    """Map logical process roles to backend device indices."""

    rank_to_device: tuple[tuple[int, int], ...]
    solver_rank: int = 0
    solver_device: int = 0

    def device_for_rank(self, rank: int) -> int:
        """Return the backend device index assigned to one process rank."""

        for process_index, device_index in self.rank_to_device:
            if process_index == rank:
                return device_index
        raise KeyError(rank)


def single_host_backend_placement(process_count: int, *, solver_rank: int = 0) -> BackendPlacement:
    """Build a one-host rank-to-device mapping."""

    if process_count < 1:
        raise ValueError("process_count must be positive")
    if solver_rank < 0 or solver_rank >= process_count:
        raise ValueError("solver_rank must be a valid process index")
    return BackendPlacement(
        rank_to_device=tuple((rank, rank) for rank in range(process_count)),
        solver_rank=solver_rank,
        solver_device=solver_rank,
    )
