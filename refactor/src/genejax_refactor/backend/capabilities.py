"""Backend capability checks."""

from __future__ import annotations

from genejax_refactor.backend.errors import UnsupportedCommunicationAction
from genejax_refactor.backend.types import BackendCapabilities, LoweredCommunicationAction


def supports_action(
    capabilities: BackendCapabilities,
    action: LoweredCommunicationAction,
) -> bool:
    """Return whether capabilities support one communication action."""

    if action.kind == "halo_exchange":
        return capabilities.supports_halo_exchange
    if action.kind == "reduction":
        return capabilities.supports_reduction
    if action.kind == "gather":
        return capabilities.supports_gather
    return False


def require_action_support(
    capabilities: BackendCapabilities,
    action: LoweredCommunicationAction,
) -> None:
    """Raise if capabilities do not support an action."""

    if not supports_action(capabilities, action):
        raise UnsupportedCommunicationAction(action)
