"""Backend-neutral RK/FERK4/CK54 tableau constants and cubic field extrapolation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from genejax.state import FieldState

RK4_STAGES: tuple[tuple[float, float], ...] = (
    (1.0 / 6.0, 0.5),
    (1.0 / 3.0, 0.5),
    (1.0 / 3.0, 1.0),
    (1.0 / 6.0, 0.0),
)

# Oldest to newest endpoints, at nodes -3, -2, -1, 0.
FERK4_HALF_STEP_WEIGHTS: tuple[float, ...] = (-5.0 / 16.0, 21.0 / 16.0, -35.0 / 16.0, 35.0 / 16.0)
FERK4_ENDPOINT_WEIGHTS: tuple[float, ...] = (-1.0, 4.0, -6.0, 4.0)

# Carpenter & Kennedy, NASA TM-109112 (1994), standard five-stage 2N scheme.
CK54_A: tuple[float, ...] = (
    0.0,
    -567301805773 / 1357537059087,
    -2404267990393 / 2016746695238,
    -3550918686646 / 2091501179385,
    -1275806237668 / 842570457699,
)
CK54_B: tuple[float, ...] = (
    1432997174477 / 9575080441755,
    5161836677717 / 13612068292357,
    1720146321549 / 2090206949498,
    3134564353537 / 4481467310338,
    2277821191437 / 14882151754819,
)
CK54_C: tuple[float, ...] = (
    0.0,
    1432997174477 / 9575080441755,
    2526269341429 / 6820363962896,
    2006345519317 / 3224310063776,
    2802321613138 / 2924317926251,
)

FIELD_NAMES: tuple[str, ...] = ("phi", "apar", "bpar", "epar")


def ck54_field_weights(c: float) -> tuple[float, float, float, float]:
    """Cubic endpoint extrapolation weights for nodes -3, -2, -1, 0."""

    return (
        -c * (c + 1.0) * (c + 2.0) / 6.0,
        c * (c + 1.0) * (c + 3.0) / 2.0,
        -c * (c + 2.0) * (c + 3.0) / 2.0,
        (c + 1.0) * (c + 2.0) * (c + 3.0) / 6.0,
    )


def extrapolate_fields(history: Sequence[FieldState], weights: Sequence[float]) -> FieldState:
    """Backend-neutral linear combination of electromagnetic field history."""

    return FieldState(
        **{
            name: sum(
                weight * getattr(fields, name)
                for weight, fields in zip(weights, history, strict=True)
            )
            for name in FIELD_NAMES
        }
    )


def extrapolate_endpoint_guess(history: Sequence[FieldState], fields: FieldState) -> FieldState:
    """Extrapolate ``(phi, apar, epar)`` guesses while preserving ``bpar``."""

    weights = ck54_field_weights(1.0)
    return replace(
        fields,
        **{
            name: sum(
                weight * getattr(endpoint, name)
                for weight, endpoint in zip(weights, history, strict=True)
            )
            for name in ("phi", "apar", "epar")
        },
    )
