"""Read and write refactor runtime restart files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from genejax.io.state import FieldState, SimulationState, SpeciesState, StaticContext


RESTART_SCHEMA = "genejax.workflows.restart.v1"


def write_restart_h5(path: Path, state: SimulationState, context: StaticContext, *, metadata: dict[str, Any] | None = None) -> Path:
    """Write a full toroidal runtime restart file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = RESTART_SCHEMA
        h5.attrs["time"] = float(state.time)
        h5.attrs["step_index"] = int(state.step_index)
        h5.attrs["n_phi"] = int(context.run.mesh.n_points_phi)
        h5.attrs["species_names_json"] = json.dumps([item.name for item in state.species])
        h5.attrs["metadata_json"] = json.dumps({**state.metadata, **(metadata or {})}, sort_keys=True)

        fields = h5.create_group("fields")
        fields.create_dataset("phi", data=np.asarray(state.fields.phi, dtype=np.float64))
        fields.create_dataset("apar", data=np.asarray(state.fields.apar, dtype=np.float64))
        fields.create_dataset("bpar", data=np.asarray(state.fields.bpar, dtype=np.float64))

        species_group = h5.create_group("species")
        for item in state.species:
            group = species_group.create_group(item.name)
            group.create_dataset("distribution", data=np.asarray(item.distribution, dtype=np.float64))
    return path


def read_restart_h5(path: Path) -> SimulationState:
    """Read a full toroidal runtime restart file."""

    path = Path(path)
    with h5py.File(path, "r") as h5:
        schema = h5.attrs.get("schema", "")
        if schema != RESTART_SCHEMA:
            raise ValueError(f"unsupported restart schema {schema!r}; expected {RESTART_SCHEMA!r}")
        names = json.loads(h5.attrs["species_names_json"])
        metadata = json.loads(h5.attrs.get("metadata_json", "{}"))
        fields = FieldState(
            phi=np.asarray(h5["fields"]["phi"], dtype=np.float64),
            apar=np.asarray(h5["fields"]["apar"], dtype=np.float64),
            bpar=np.asarray(h5["fields"]["bpar"], dtype=np.float64),
        )
        species = tuple(
            SpeciesState(
                name=str(name),
                distribution=np.asarray(h5["species"][str(name)]["distribution"], dtype=np.float64),
            )
            for name in names
        )
        return SimulationState(
            time=float(h5.attrs["time"]),
            step_index=int(h5.attrs["step_index"]),
            fields=fields,
            species=species,
            metadata={**metadata, "restart_path": str(path)},
        )
