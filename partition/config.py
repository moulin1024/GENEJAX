"""Configuration helpers for the spectrax partition pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PartitionConfig:
    """End-to-end partition configuration.

    The public pipeline starts from the trimmed five-boundary spline HDF5 file
    and writes only final artifacts.  Intermediate stage files are intentionally
    kept in a temporary directory.
    """

    input_splines: Path
    output_h5: Path
    output_png: Path | None = None
    center_quad: Path | None = None
    ring_quads: int = 23
    divertor_quads: int | None = None
    center_edge_first_layer_fraction: float = 0.25
    ring_curvature_weight: float = 1.0
    ring_curvature_power: float = 1.0
    dpi: int = 240

    def validate(self) -> None:
        if not self.input_splines.exists():
            raise FileNotFoundError(f"input spline file does not exist: {self.input_splines}")
        if self.center_quad is not None and not self.center_quad.exists():
            raise FileNotFoundError(f"center-quad file does not exist: {self.center_quad}")
        if self.ring_quads < 1:
            raise ValueError("ring_quads must be positive")
        if self.divertor_quads is not None and self.divertor_quads < 1:
            raise ValueError("divertor_quads must be positive when supplied")
        if self.center_edge_first_layer_fraction <= 0.0:
            raise ValueError("center_edge_first_layer_fraction must be positive")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _data_dir(case: str) -> Path:
    return repo_root() / "data" / case


def bundled_spline_path(case: str) -> Path:
    if case == "aug":
        divertor_trimmed = _data_dir(case) / "boundary_splines_divertor_trimmed.h5"
        if divertor_trimmed.exists():
            return divertor_trimmed
    return _data_dir(case) / "boundary_splines_trimmed.h5"


def default_output_h5(case: str) -> Path:
    return Path.cwd() / "partition.h5"


def default_output_png(case: str) -> Path:
    return Path.cwd() / "partition.png"


def bundled_center_quad_path(case: str) -> Path:
    if case == "aug":
        divertor_trimmed = _data_dir(case) / "center_quad_edges_divertor_trimmed.h5"
        if divertor_trimmed.exists():
            return divertor_trimmed
    return _data_dir(case) / "center_quad_edges.h5"
