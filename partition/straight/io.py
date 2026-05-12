"""Plotting, STEP export, and HDF5 bundle writing for straight partitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from .common import DISTRICT_TO_SEMANTIC_NAMES, OutputPaths, as_jsonable, curve_domain, natural_face_key
import matplotlib.pyplot as plt
import numpy as np

def plot_geometry_overview(boundary: dict[str, Any], faces: dict[str, Any], out: OutputPaths) -> None:
    """Draw initial boundary splines and final numbered face partition."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=180)

    ax = axes[0]
    boundary_colors = {
        "d813": "#d62728",
        "d817": "#1f77b4",
        "d818": "#2ca02c",
        "d819_left": "#111111",
        "d819_right": "#111111",
    }
    for name, curve in boundary["splines"].items():
        u = np.linspace(0.0, 1.0, 600)
        pts = curve(u)
        label = DISTRICT_TO_SEMANTIC_NAMES.get(name, name)
        ax.plot(pts[:, 0], pts[:, 1], lw=2.0, color=boundary_colors.get(name), label=label)
    ax.set_title("initial boundary B-splines")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.35)
    ax.legend(fontsize=8)

    ax = axes[1]
    for ename, curve in faces["edges"].items():
        u = np.linspace(0.0, 1.0, 260)
        pts = curve(u)
        meta = faces["metadata"]["edges"][ename]
        is_interface = bool(meta.get("interface", False))
        ax.plot(pts[:, 0], pts[:, 1], color="#111111" if is_interface else "#1f77b4", lw=1.1 if is_interface else 1.5)
    for fname, poly in faces["faces"].items():
        center = np.asarray(poly, dtype=float).mean(axis=0)
        area = faces["metadata"]["faces"][fname]["area"]
        ax.text(center[0], center[1], f"{fname}\n{area:.4f}", ha="center", va="center", fontsize=7)
    ax.set_title("numbered quadrilateral faces")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.35)

    fig.tight_layout()
    fig.savefig(out.output_dir / "geometry_overview.png")
    plt.close(fig)


def scipy_bspline_to_occ(curve):
    from OCP.Geom import Geom_BSplineCurve
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.gp import gp_Pnt

    knots = np.asarray(curve.t, dtype=float)
    coeffs = np.asarray(curve.c, dtype=float)
    degree = int(curve.k)
    unique_knots, multiplicities = [], []
    i = 0
    while i < knots.size:
        value = knots[i]
        j = i + 1
        while j < knots.size and np.isclose(knots[j], value, rtol=0.0, atol=1e-14):
            j += 1
        unique_knots.append(float(value))
        multiplicities.append(int(j - i))
        i = j
    poles = TColgp_Array1OfPnt(1, coeffs.shape[0])
    for idx, row in enumerate(coeffs, start=1):
        poles.SetValue(idx, gp_Pnt(float(row[0]), float(row[1]), 0.0))
    occ_knots = TColStd_Array1OfReal(1, len(unique_knots))
    occ_mults = TColStd_Array1OfInteger(1, len(multiplicities))
    for idx, value in enumerate(unique_knots, start=1):
        occ_knots.SetValue(idx, value)
        occ_mults.SetValue(idx, multiplicities[idx - 1])
    return Geom_BSplineCurve(poles, occ_knots, occ_mults, degree, False)


def write_step(edges: dict[str, Any], face_specs: dict[str, Any], path: Path) -> None:
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopoDS import TopoDS, TopoDS_Compound

    occ_edges = {}
    for name, curve in edges.items():
        maker = BRepBuilderAPI_MakeEdge(scipy_bspline_to_occ(curve))
        if not maker.IsDone():
            raise RuntimeError(f"edge build failed: {name}")
        occ_edges[name] = maker.Edge()
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for fname, spec in face_specs.items():
        wire = BRepBuilderAPI_MakeWire()
        for ename, orient in spec:
            edge = occ_edges[ename]
            if orient < 0:
                edge = TopoDS.Edge_s(edge.Reversed())
            wire.Add(edge)
        if not wire.IsDone():
            raise RuntimeError(f"wire build failed: {fname}")
        face = BRepBuilderAPI_MakeFace(wire.Wire())
        if not face.IsDone():
            raise RuntimeError(f"face build failed: {fname}")
        builder.Add(compound, face.Face())
    writer = STEPControl_Writer()
    if writer.Transfer(compound, STEPControl_AsIs) != IFSelect_RetDone:
        raise RuntimeError("STEP transfer failed")
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError("STEP write failed")


HDF5_SCHEMA_DOCUMENTATION = """\
paccx_hypre tokamak geometry HDF5 schema v1

Purpose
-------
This file is the self-contained geometry/topology bundle used between CAD
generation and hypre SStruct-oriented block mesh generation.  STEP remains the
standard CAD exchange representation, but this HDF5 file carries the additional
logical metadata that STEP does not encode reliably: named vertices, edges,
faces, interface uses, and construction parameters.

Coordinate system
-----------------
All coordinates are 2D x-y coordinates in the y-flipped preprocessing coordinate
system used by the generated boundary splines.  CAD export embeds the same
coordinates in z=0.

Top-level groups
----------------
/metadata
    Human-readable schema documentation and run summary JSON.

/cad
    The STEP payload as UTF-8 text when STEP export is enabled.  This group is
    intended for CAD interoperability and visual inspection.

/boundary_splines
    The five input boundary B-splines after semantic-to-internal naming:
    d813(inner), d817(outer), d818(bottom), d819_left(divertor_left),
    d819_right(divertor_right).  Each curve stores knots, control_points,
    degree, domain, and sampled points.

/construction
    Intermediate named q* points and L* curves used to construct the final
    face topology.  These are useful for debugging and for regenerating the
    final edges without re-running feature extraction.

/ring
    L5/L7 subdivision metadata, including selected orientation, final cut
    parameters, and midpoint-rotation/re-intersection diagnostics.

/topology
    Final vertex, edge, face, and interface metadata.  This is the canonical
    source for block adjacency.  Edges include start/end vertex ids, source
    labels, adjacent face uses, and interface flags.  Faces include clockwise
    edge use lists, SStruct logical edge use lists, sampled polygon
    coordinates, and a spline_face group with explicit face-local spline sides.

/sstruct
    Documentation for the future hypre SStruct conversion layer.  This file
    contains geometric blocks and interface topology, but it does not yet store
    generated structured mesh coordinates.  The next conversion stage should
    create per-face logical dimensions and coordinates from /topology/faces.

Mapping to hypre SStruct
-----------------------
Each /topology/faces/F* entry is intended to become one SStruct part after a
structured curvilinear mesh is generated for that face.  The spline_face
group is the preferred mesh input: sstruct_sides stores the four logical sides
[j_min, i_max, j_max, i_min] as oriented BSpline references plus sampled
diagnostics, while clockwise_sides retains the CAD/inspection ordering.
Interface edges are found under /topology/interfaces and provide the two
adjacent face uses needed to build block-to-block coupling.
"""


def create_json_dataset(group, name: str, obj: Any) -> None:
    import h5py

    group.create_dataset(name, data=json.dumps(as_jsonable(obj), indent=2), dtype=h5py.string_dtype("utf-8"))


def write_curve_group(group, name: str, curve, metadata: dict[str, Any] | None = None, sample_count: int = 400) -> None:
    curve_group = group.create_group(name)
    u0, u1 = curve_domain(curve)
    curve_group.attrs["degree"] = int(curve.k)
    curve_group.attrs["domain"] = np.array([u0, u1], dtype=float)
    curve_group.create_dataset("knots", data=np.asarray(curve.t, dtype=float))
    curve_group.create_dataset("control_points", data=np.asarray(curve.c, dtype=float))
    sample_u = np.linspace(u0, u1, sample_count)
    curve_group.create_dataset("sample_u", data=sample_u)
    curve_group.create_dataset("sample_xy", data=np.asarray(curve(sample_u), dtype=float))
    if metadata is not None:
        create_json_dataset(curve_group, "metadata_json", metadata)


def oriented_curve_sample(curve, orientation: int, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
    u0, u1 = curve_domain(curve)
    sample_u = np.linspace(u0, u1, sample_count)
    if orientation < 0:
        sample_u = sample_u[::-1]
    return sample_u, np.asarray(curve(sample_u), dtype=float)


def write_face_spline_sides(
    group,
    side_specs: list[dict[str, Any]],
    edges: dict[str, Any],
    *,
    sample_count: int,
    side_names: tuple[str, ...],
) -> None:
    for index, spec in enumerate(side_specs):
        side_group = group.create_group(f"side_{index}")
        edge_name = str(spec["edge"])
        orientation = int(spec["orientation"])
        sample_u, sample_xy = oriented_curve_sample(edges[edge_name], orientation, sample_count)
        side_group.attrs["side_index"] = index
        side_group.attrs["side_name"] = str(spec.get("side", side_names[index]))
        side_group.attrs["edge"] = edge_name
        side_group.attrs["orientation"] = orientation
        side_group.attrs["edge_path"] = f"/topology/edges/{edge_name}"
        side_group.create_dataset("sample_u", data=sample_u)
        side_group.create_dataset("sample_xy", data=sample_xy)
        create_json_dataset(
            side_group,
            "metadata_json",
            {
                **spec,
                "side_index": index,
                "side_name": str(spec.get("side", side_names[index])),
                "edge_path": f"/topology/edges/{edge_name}",
                "representation": "oriented_bspline_reference",
            },
        )


def write_hdf5_bundle(
    path: Path,
    *,
    boundary: dict[str, Any],
    cad: dict[str, Any],
    quads: dict[str, Any],
    faces: dict[str, Any],
    summary: dict[str, Any],
    step_path: Path | None,
) -> None:
    import h5py

    string_dtype = h5py.string_dtype("utf-8")
    with h5py.File(path, "w") as h5:
        h5.attrs["schema_name"] = "paccx_hypre.tokamak_geometry"
        h5.attrs["schema_version"] = "1.1"
        h5.attrs["coordinate_system"] = "2D x-y, y-flipped preprocessing coordinates, z=0 for CAD"
        h5.attrs["generator"] = "spectrax.partition.straight"

        metadata_group = h5.create_group("metadata")
        metadata_group.create_dataset("schema_documentation", data=HDF5_SCHEMA_DOCUMENTATION, dtype=string_dtype)
        create_json_dataset(metadata_group, "summary_json", summary)

        cad_group = h5.create_group("cad")
        cad_group.attrs["description"] = "CAD exchange payload and construction-stage CAD metadata."
        if step_path is not None and step_path.exists():
            cad_group.create_dataset("faces_16_step_text", data=step_path.read_text(encoding="utf-8", errors="replace"), dtype=string_dtype)
            cad_group.attrs["step_filename"] = step_path.name
        create_json_dataset(cad_group, "cad_geometry_metadata_json", cad["metadata"])

        boundary_group = h5.create_group("boundary_splines")
        boundary_group.attrs["description"] = "Five input semantic boundary B-splines used as the pipeline starting point."
        for name, curve in boundary["splines"].items():
            write_curve_group(boundary_group, name, curve, boundary["metadata"].get("segments", {}).get(name))
        create_json_dataset(boundary_group, "metadata_json", boundary["metadata"])

        construction_group = h5.create_group("construction")
        construction_group.attrs["description"] = "Named q* points and L* construction curves before final face packaging."
        points_group = construction_group.create_group("points")
        for name, xy in cad["points"].items():
            point_group = points_group.create_group(name)
            point_group.create_dataset("xy", data=np.asarray(xy, dtype=float))
            point_group.attrs["description"] = f"Construction point {name}"
        curves_group = construction_group.create_group("curves")
        for name, curve in cad["curves"].items():
            write_curve_group(curves_group, name, curve, cad["metadata"].get("curves", {}).get(name))

        ring_group = h5.create_group("ring")
        ring_group.attrs["description"] = "L5/L7 ring subdivision and midpoint-rotation diagnostics."
        create_json_dataset(ring_group, "metadata_json", quads["metadata"])
        ring_cuts_group = ring_group.create_group("cuts")
        for name, curve in quads["cuts"].items():
            write_curve_group(ring_cuts_group, name, curve, quads["metadata"].get("cuts", {}).get(name), sample_count=80)
        ring_curves_group = ring_group.create_group("curves")
        for name, curve in quads["ring_curves"].items():
            write_curve_group(ring_curves_group, name, curve)

        topology_group = h5.create_group("topology")
        topology_group.attrs["description"] = "Canonical final vertices, edges, faces, and interface topology."
        create_json_dataset(topology_group, "metadata_json", faces["metadata"])
        vertices_group = topology_group.create_group("vertices")
        for name, xy in faces["vertices"].items():
            vertex_group = vertices_group.create_group(name)
            vertex_group.create_dataset("xy", data=np.asarray(xy, dtype=float))
            create_json_dataset(vertex_group, "metadata_json", faces["metadata"]["vertices"].get(name, {}))
        edges_group = topology_group.create_group("edges")
        for name, curve in faces["edges"].items():
            write_curve_group(edges_group, name, curve, faces["metadata"]["edges"].get(name))
        faces_group = topology_group.create_group("faces")
        for name, poly in faces["faces"].items():
            face_group = faces_group.create_group(name)
            face_group.attrs["preferred_mesh_representation"] = "spline_face"
            face_group.create_dataset("boundary_sample_xy", data=np.asarray(poly, dtype=float))
            face_metadata = faces["metadata"]["faces"].get(name, {})
            create_json_dataset(
                face_group,
                "metadata_json",
                {
                    **face_metadata,
                    "preferred_mesh_representation": "spline_face",
                    "spline_face_path": f"/topology/faces/{name}/spline_face",
                },
            )
            spline_face_group = face_group.create_group("spline_face")
            spline_face_group.attrs["schema"] = "spectrax.spline_face.v1"
            spline_face_group.attrs["description"] = (
                "Face-local oriented BSpline side references. Use sstruct_sides "
                "for structured mesh generation and clockwise_sides for CAD "
                "inspection/backward-compatible face orientation."
            )
            create_json_dataset(
                spline_face_group,
                "metadata_json",
                {
                    "schema": "spectrax.spline_face.v1",
                    "face": name,
                    "preferred_side_set": "sstruct_sides",
                    "clockwise_side_order": ["edge0", "edge1", "edge2", "edge3"],
                    "sstruct_side_order": ["j_min", "i_max", "j_max", "i_min"],
                    "notes": [
                        "Each side references the canonical curve in /topology/edges.",
                        "orientation=-1 means the curve is traversed from u=1 to u=0.",
                        "sample_xy is diagnostic; mesh generation should evaluate the referenced BSpline at its own nodes.",
                    ],
                },
            )
            write_face_spline_sides(
                spline_face_group.create_group("clockwise_sides"),
                face_metadata["edges_clockwise"],
                faces["edges"],
                sample_count=160,
                side_names=("edge0", "edge1", "edge2", "edge3"),
            )
            write_face_spline_sides(
                spline_face_group.create_group("sstruct_sides"),
                face_metadata["edges_sstruct"],
                faces["edges"],
                sample_count=160,
                side_names=("j_min", "i_max", "j_max", "i_min"),
            )
        create_json_dataset(topology_group.create_group("interfaces"), "metadata_json", faces["metadata"]["interfaces"])

        sstruct_group = h5.create_group("sstruct")
        sstruct_group.attrs["status"] = "topology_only_no_structured_mesh_coords_yet"
        sstruct_group.create_dataset(
            "documentation",
            data=(
                "This group documents the intended hypre SStruct mapping. "
                "Each topology face F* should become one SStruct part after "
                "a structured curvilinear mesh is generated. The preferred "
                "input is /topology/faces/F*/spline_face/sstruct_sides: these "
                "four oriented BSpline sides define the logical block. "
                "Interface edges define block adjacency. Future converter output should "
                "add /sstruct/parts and /mesh/block_* coordinate datasets."
            ),
            dtype=string_dtype,
        )


def cleanup_end_to_end_outputs(out: OutputPaths, *, keep_intermediates: bool, keep_step: bool, keep_hdf5: bool, keep_overview: bool) -> None:
    """Keep the end-to-end output directory focused on final deliverables."""
    if keep_intermediates:
        return
    keep = set()
    if keep_step:
        keep.add(out.faces_stem.with_suffix(".step").resolve())
    if keep_hdf5:
        keep.add(out.faces_stem.with_suffix(".h5").resolve())
    if keep_overview:
        keep.add((out.output_dir / "geometry_overview.png").resolve())
    for path in out.output_dir.iterdir():
        if path.is_file() and path.resolve() not in keep:
            path.unlink()
