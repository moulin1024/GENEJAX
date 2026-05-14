"""Field-line mapping input for Vlasov initialization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class FieldlineMappingConfig:
    path: Path = Path("fieldline_mapping.h5")
    required: bool = True
    write: bool = False
    dphi: float | None = None
    steps: int = 1
    poloidal_field_factor: float = 1.0
    field_interpolation_order: int = 3
    mapping_order: int = 2
    interpolation_order: int | None = None
    matrix_build_backend: str = "jax"


@dataclass(frozen=True)
class FieldlineMapping:
    path: Path
    matrix: sparse.csr_matrix
    source_i: np.ndarray
    source_j: np.ndarray
    target_r: np.ndarray
    target_z: np.ndarray
    metadata: dict[str, Any]


def _read_metadata(h5: h5py.File) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if "metadata_json" in h5:
        raw = h5["metadata_json"][()]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        metadata.update(json.loads(str(raw)))
    for key, value in h5.attrs.items():
        metadata.setdefault(key, value.item() if hasattr(value, "item") else value)
    return metadata


def load_fieldline_mapping(path: Path) -> FieldlineMapping:
    path = Path(path)
    with h5py.File(path, "r") as h5:
        indptr = np.asarray(h5["csr_indptr"], dtype=np.int64)
        indices = np.asarray(h5["csr_indices"], dtype=np.int64)
        data = np.asarray(h5["csr_data"], dtype=np.float64)
        source_i = np.asarray(h5["source_i"], dtype=np.int32)
        source_j = np.asarray(h5["source_j"], dtype=np.int32)
        target_r = np.asarray(h5["target_r"], dtype=np.float64)
        target_z = np.asarray(h5["target_z"], dtype=np.float64)
        metadata = _read_metadata(h5)

    n_rows = int(indptr.size - 1)
    matrix = sparse.csr_matrix((data, indices, indptr), shape=(n_rows, n_rows))
    return FieldlineMapping(
        path=path,
        matrix=matrix,
        source_i=source_i,
        source_j=source_j,
        target_r=target_r,
        target_z=target_z,
        metadata=metadata,
    )


def validate_fieldline_mapping(mapping: FieldlineMapping, *, n_active: int) -> None:
    if mapping.matrix.shape != (n_active, n_active):
        raise ValueError(
            "field-line mapping shape does not match active mesh points: "
            f"mapping={mapping.matrix.shape}, active=({n_active}, {n_active})"
        )
    if mapping.source_i.size != n_active or mapping.source_j.size != n_active:
        raise ValueError("field-line mapping source coordinate arrays do not match active mesh size")
    row_nnz = np.diff(mapping.matrix.indptr)
    if np.any(row_nnz == 0):
        raise ValueError("field-line mapping contains empty interpolation rows")
