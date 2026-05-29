"""Backend-neutral magnetic-equilibrium interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from .reference import (
    NumericalEquilibriumReference,
    evaluate_components,
    evaluate_fields,
    read_reference_equilibrium,
)


@dataclass(frozen=True)
class EquilibriumMetadata:
    """Source and convention metadata for an equilibrium object."""

    kind: str
    source: Path | None
    convention: str


class MagneticEquilibrium(Protocol):
    """Minimal interface consumed by geometry and runtime builders."""

    metadata: EquilibriumMetadata

    def evaluate_components(self, r: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
        """Evaluate raw magnetic-field components at normalized R/Z coordinates."""

    def evaluate_fields(self, r: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
        """Evaluate derived equilibrium fields at normalized R/Z coordinates."""


@dataclass(frozen=True)
class NumericalEquilibrium:
    """Axisymmetric numerical equilibrium backed by the TCV-X21 NetCDF reader."""

    reference: NumericalEquilibriumReference
    source: Path | None = None
    convention: str = "parallax"

    @property
    def metadata(self) -> EquilibriumMetadata:
        return EquilibriumMetadata(kind="numerical", source=self.source, convention=self.convention)

    def evaluate_components(self, r: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
        return evaluate_components(self.reference, r, z)

    def evaluate_fields(self, r: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
        return evaluate_fields(self.reference, r, z)


def load_numerical_equilibrium(
    path: Path,
    *,
    flip_z: bool,
    poloidal_field_factor: float,
    spline_degree: int,
    psi_dump_norm_fac: float,
    spline_backend: str,
) -> NumericalEquilibrium:
    """Load the current numerical-equilibrium NetCDF format."""

    source = Path(path)
    reference = read_reference_equilibrium(
        source,
        flip_z=flip_z,
        poloidal_field_factor=poloidal_field_factor,
        spline_degree=spline_degree,
        psi_dump_norm_fac=psi_dump_norm_fac,
        spline_backend=spline_backend,
    )
    return NumericalEquilibrium(reference=reference, source=source)


def load_equilibrium(
    *,
    kind: Literal["numerical"] = "numerical",
    path: Path,
    flip_z: bool,
    poloidal_field_factor: float,
    spline_degree: int,
    psi_dump_norm_fac: float,
    spline_backend: str,
) -> MagneticEquilibrium:
    """Load a magnetic equilibrium through the public interface."""

    if kind != "numerical":
        raise ValueError(f"unsupported equilibrium kind: {kind}")
    return load_numerical_equilibrium(
        path,
        flip_z=flip_z,
        poloidal_field_factor=poloidal_field_factor,
        spline_degree=spline_degree,
        psi_dump_norm_fac=psi_dump_norm_fac,
        spline_backend=spline_backend,
    )
