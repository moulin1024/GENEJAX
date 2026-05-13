"""Public straight-cut center-quadrilateral partition pipeline."""

from __future__ import annotations

import json
import pickle
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .config import PartitionConfig
from .midpoints import build_midpoint_records, build_midpoint_splines, write_midpoint_bundle
from .subface_topology import build_subface_topology
from .xpoint.self_intersecting import run as run_self_intersecting_midpoints
from .spline_io import write_stage_pickle_from_h5
from .straight.common import as_jsonable
from .straight_geometry import generate_geometry


def _write_final_json(src_json: Path, dst: Path, summary: dict[str, Any]) -> dict[str, Any]:
    source = json.loads(src_json.read_text(encoding="utf-8"))
    data = {
        "schema": "spectrax.partition.self_intersecting_subfaces.v1",
        "summary": summary,
        "center_face": source["center_face"],
        "n_subfaces": source["n_subfaces"],
        "subfaces": source["subfaces"],
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(as_jsonable(data), indent=2), encoding="utf-8")
    return data


def _write_final_h5(data: dict[str, Any], dst: Path, summary: dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dst, "w") as h5:
        h5.attrs["spectrax_schema"] = "spectrax.partition.v1"
        h5.attrs["spectrax_summary_json"] = json.dumps(summary, indent=2)
        h5.attrs["schema"] = data.get("schema", "spectrax.partition.self_intersecting_subfaces.v1")
        h5.create_dataset("metadata_json", data=json.dumps(as_jsonable(data), indent=2), dtype=h5py.string_dtype("utf-8"))
        h5.create_dataset("center_face", data=str(data.get("center_face", "")), dtype=h5py.string_dtype("utf-8"))
        h5.attrs["n_subfaces"] = int(data.get("n_subfaces", len(data.get("subfaces", []))))
        labels = []
        for subface in data.get("subfaces", []):
            name = str(subface["name"])
            labels.append(name)
            group = h5.create_group(f"subfaces/{name}")
            group.attrs["parent_face"] = str(subface.get("parent_face", ""))
            group.attrs["local_index"] = int(subface.get("local_index", -1))
            group.attrs["area"] = float(subface.get("area", 0.0))
            group.create_dataset("centroid", data=np.asarray(subface.get("centroid", []), dtype=float))
            group.create_dataset("polygon", data=np.asarray(subface["polygon"], dtype=float))
        h5.create_dataset("subface_labels", data=np.asarray(labels, dtype=h5py.string_dtype("utf-8")))


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def run_partition(config: PartitionConfig) -> dict[str, Any]:
    """Generate a quadrilateral partition from trimmed boundary splines."""

    config.validate()
    with tempfile.TemporaryDirectory(prefix="spectrax_straight_partition_") as tmp_name:
        tmp = Path(tmp_name)
        stage_splines = write_stage_pickle_from_h5(config.input_splines, tmp / "boundary_splines.pkl")
        stage_dir = tmp / "geometry"
        summary = generate_geometry(
            stage_splines,
            stage_dir,
            input_splines=stage_splines,
            center_quad=config.center_quad,
            make_plots=config.output_png is not None,
            write_step_file=False,
            write_hdf5_file=True,
            inner_open_kind="min_y",
            outer_curvature_kind="positive",
            ring_quads=config.ring_quads,
            divertor_quads=config.divertor_quads,
            center_edge_first_layer_fraction=config.center_edge_first_layer_fraction,
            ring_curvature_weight=config.ring_curvature_weight,
            ring_curvature_power=config.ring_curvature_power,
            keep_intermediates=True,
        )
        source_pkl = stage_dir / "faces_16.pkl"
        midpoint_json = stage_dir / "tunefree_x_splines.json"
        midpoint_h5 = stage_dir / "tunefree_x_splines.h5"
        faces = _load_pickle(source_pkl)
        parameters = faces["metadata"]["parameters"]
        records, groups = build_midpoint_records(
            faces,
            int(parameters["ring_quads"]),
            None if parameters.get("divertor_quads") is None else int(parameters["divertor_quads"]),
        )
        midpoint_splines = build_midpoint_splines(records, groups)
        midpoint_summary = {
            "schema": "spectrax.partition.midpoints.summary.v1",
            "input_splines": str(config.input_splines),
            "center_quad": None if config.center_quad is None else str(config.center_quad),
            "ring_quads": int(parameters["ring_quads"]),
            "left_divertor_quads": int(parameters.get("left_divertor_quads", 0)),
            "right_divertor_quads": int(parameters.get("right_divertor_quads", 0)),
            "center_edge_first_layer_fraction": float(config.center_edge_first_layer_fraction),
            "n_midpoints": len(records),
            "main_order": midpoint_splines["main_order"],
            "ring_labels": midpoint_splines["ring_labels"],
            "divertor_labels": midpoint_splines["divertor_labels"],
        }
        write_midpoint_bundle(
            midpoint_json,
            midpoint_h5,
            records=records,
            groups=groups,
            splines=midpoint_splines,
            summary=midpoint_summary,
        )
        self_intersecting = run_self_intersecting_midpoints(
            tunefree_json=midpoint_json,
            base_geometry_pickle=source_pkl,
            output_dir=stage_dir,
            plot=config.output_png is not None,
        )
        subfaces_json = Path(self_intersecting["subfaces_json"])
        subfaces_png = None if self_intersecting["subfaces_png"] is None else Path(self_intersecting["subfaces_png"])
        output_json = config.output_h5.with_suffix(".json")
        stable_self_intersecting = {
            "n_base_faces": int(self_intersecting["n_base_faces"]),
            "n_segments": int(self_intersecting["n_segments"]),
            "faces_cut": int(self_intersecting["faces_cut"]),
            "center_face": str(self_intersecting["center_face"]),
            "expected_subfaces": int(self_intersecting["expected_subfaces"]),
            "n_subfaces": int(self_intersecting["n_subfaces"]),
        }
        spectrax_summary = {
            "schema": "spectrax.partition.v1",
            "method": "straight+self_intersecting_midpoint_spline",
            "input_splines": str(config.input_splines),
            "center_quad": None if config.center_quad is None else str(config.center_quad),
            "output_h5": str(config.output_h5),
            "output_json": str(output_json),
            "output_png": None if config.output_png is None else str(config.output_png),
            "config": {
                key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()
            },
            "base_n_faces": summary["n_faces"],
            "base_n_interfaces": summary["n_interfaces"],
            "n_faces": int(self_intersecting["n_subfaces"]),
            "self_intersecting": stable_self_intersecting,
            "sstruct_logical_orientation": summary["sstruct_logical_orientation"],
        }
        final_data = _write_final_json(subfaces_json, output_json, spectrax_summary)
        _write_final_h5(final_data, config.output_h5, spectrax_summary)
        base_topology_h5 = stage_dir / "faces_16.h5"
        if base_topology_h5.exists():
            shutil.copy2(base_topology_h5, config.output_h5.with_name(config.output_h5.stem + "_base.h5"))
        subface_base_h5 = config.output_h5.with_name(config.output_h5.stem + "_subface_base.h5")
        try:
            build_subface_topology(
                base_geometry=faces,
                midpoint_records=records,
                output_h5=subface_base_h5,
            )
        except Exception as exc:  # keep the public partition output even if the topology write fails
            print(f"warning: subface spline topology build failed: {exc}")
        if config.output_png is not None:
            config.output_png.parent.mkdir(parents=True, exist_ok=True)
            if subfaces_png is None:
                raise RuntimeError("self-intersecting partition plot was not generated")
            shutil.copy2(subfaces_png, config.output_png)
        return spectrax_summary
