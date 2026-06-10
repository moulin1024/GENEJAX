"""Backend adapter errors."""

from __future__ import annotations

from genejax_refactor.backend.types import LoweredCommunicationAction


class BackendAdapterError(RuntimeError):
    """Base error for backend adapter contract failures."""


class UnsupportedCommunicationAction(BackendAdapterError):
    """Raised when an adapter cannot execute an action."""

    def __init__(self, action: LoweredCommunicationAction) -> None:
        self.action = action
        super().__init__(str(self))

    def __str__(self) -> str:
        return f"backend does not support {self.action.kind}"


class LocalCommunicationError(BackendAdapterError):
    """Raised when local in-memory communication inputs are invalid."""
