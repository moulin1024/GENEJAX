"""End-to-end straight-cut partition pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .boundary import build_boundary_splines, load_initial_splines
from .cad import apply_center_quad_edges, build_cad_geometry
from .common import OutputPaths, as_jsonable, write_json
from .features import find_feature_points, split_boundary_splines
from .io import cleanup_end_to_end_outputs, plot_geometry_overview, write_hdf5_bundle
from ..ring import subdivide_l5_l7
from .topology import package_faces


def generate_geometry(
    input_path: Path,
    output_dir: Path,
    *,
    input_splines: Path | None = None,
    center_quad: Path | None = None,
    level: int = 1,
    make_plots: bool = True,
    write_step_file: bool = True,
    write_hdf5_file: bool = True,
    inner_open_kind: str = "min_y",
    outer_curvature_kind: str = "positive",
    ring_quads: int = 11,
    divertor_quads: int | None = None,
    center_edge_first_layer_fraction: float = 0.25,
    ring_curvature_weight: float = 0.0,
    ring_curvature_power: float = 1.0,
    outer_peak_speed_floor_quantile: float = 0.05,
    keep_intermediates: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    out = OutputPaths(output_dir)
    if input_splines is None:
        boundary = build_boundary_splines(input_path, level, out, make_plots)
    else:
        boundary = load_initial_splines(input_splines, out, make_plots)
    features = find_feature_points(
        boundary["splines"],
        inner_open_kind=inner_open_kind,
        outer_curvature_kind=outer_curvature_kind,
        outer_peak_speed_floor_quantile=outer_peak_speed_floor_quantile,
    )
    split_obj = split_boundary_splines(boundary["splines"], features, out, make_plots)
    cad = build_cad_geometry(split_obj, features, out, make_plots)
    if center_quad is not None:
        apply_center_quad_edges(cad, center_quad)
    quads = subdivide_l5_l7(
        cad,
        out,
        make_plots,
        n_quads=ring_quads,
        fixed_center_edges=center_quad is not None,
        curvature_weight=ring_curvature_weight,
        curvature_power=ring_curvature_power,
        center_edge_first_layer_fraction=center_edge_first_layer_fraction,
    )
    faces = package_faces(
        cad,
        quads,
        out,
        make_plots,
        write_step_file,
        divertor_quads=divertor_quads,
        center_edge_first_layer_fraction=center_edge_first_layer_fraction,
    )
    if make_plots:
        plot_geometry_overview(boundary, faces, out)
    summary = {
        "input": str(input_path),
        "input_splines": str(input_splines) if input_splines is not None else None,
        "center_quad": str(center_quad) if center_quad is not None else None,
        "output_dir": str(output_dir),
        "inner_open_kind": inner_open_kind,
        "outer_curvature_kind": outer_curvature_kind,
        "ring_quads": ring_quads,
        "divertor_quads_per_side": divertor_quads,
        "actual_left_divertor_quads": faces["metadata"]["parameters"].get("left_divertor_quads"),
        "actual_right_divertor_quads": faces["metadata"]["parameters"].get("right_divertor_quads"),
        "center_edge_first_layer_fraction": float(center_edge_first_layer_fraction),
        "ring_curvature_weight": ring_curvature_weight,
        "ring_curvature_power": ring_curvature_power,
        "outer_peak_speed_floor_quantile": outer_peak_speed_floor_quantile,
        "n_faces": len(faces["metadata"]["faces"]),
        "n_interfaces": len(faces["metadata"]["interfaces"]),
        "sstruct_logical_orientation": {
            "n_cross_dimension_interfaces": faces["metadata"]["sstruct_logical_orientation"]["n_cross_dimension_interfaces"],
            "n_non_opposite_same_dimension_interfaces": faces["metadata"]["sstruct_logical_orientation"][
                "n_non_opposite_same_dimension_interfaces"
            ],
            "cross_dimension_interfaces": faces["metadata"]["sstruct_logical_orientation"]["cross_dimension_interfaces"],
            "non_opposite_same_dimension_interfaces": faces["metadata"]["sstruct_logical_orientation"][
                "non_opposite_same_dimension_interfaces"
            ],
        },
        "face_areas": {k: v["area"] for k, v in faces["metadata"]["faces"].items()},
        "keep_intermediates": keep_intermediates,
        "outputs": {
            "faces_step": str(out.faces_stem.with_suffix(".step")) if write_step_file else None,
            "faces_hdf5": str(out.faces_stem.with_suffix(".h5")) if write_hdf5_file else None,
            "overview_png": str(output_dir / "geometry_overview.png") if make_plots else None,
        },
    }
    if write_hdf5_file:
        write_hdf5_bundle(
            out.faces_stem.with_suffix(".h5"),
            boundary=boundary,
            cad=cad,
            quads=quads,
            faces=faces,
            summary=summary,
            step_path=out.faces_stem.with_suffix(".step") if write_step_file else None,
        )
    if keep_intermediates:
        write_json(output_dir / "summary.json", summary)
    cleanup_end_to_end_outputs(
        out,
        keep_intermediates=keep_intermediates,
        keep_step=write_step_file,
        keep_hdf5=write_hdf5_file,
        keep_overview=make_plots,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tokamak CAD geometry and optimized quadrilateral face topology.")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--input-splines", type=Path, default=None)
    parser.add_argument("--center-quad", type=Path, default=None, help="HDF5 file from center_quad_edge_editor.py with optimized C0-C3 edges.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--inner-open-kind", choices=("min_y", "max_y"), default="min_y")
    parser.add_argument("--outer-curvature-kind", choices=("positive", "negative"), default="positive")
    parser.add_argument("--ring-quads", "--ring", dest="ring_quads", type=int, default=11)
    parser.add_argument(
        "--divertor-quads",
        "--divertor",
        dest="divertor_quads",
        type=int,
        default=None,
        help="Explicit divertor cuts per side. Omit for width-guided automatic endpoint stepping.",
    )
    parser.add_argument(
        "--center-first-layer-fraction",
        type=float,
        default=0.25,
        help="First extrapolated layer size as a fraction of the adjacent center-quadrilateral edge length.",
    )
    parser.add_argument(
        "--ring-curvature-weight",
        type=float,
        default=0.0,
        help="Cluster ring cuts near high outer-boundary curvature; 0 keeps equal-arclength initialization.",
    )
    parser.add_argument("--ring-curvature-power", type=float, default=1.0)
    parser.add_argument("--outer-peak-speed-floor-quantile", type=float, default=0.05)
    parser.add_argument("--plot", action="store_true", help="Write plots, including a 1x2 initial-spline/final-face overview.")
    parser.add_argument("--no-plots", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-step", action="store_true")
    parser.add_argument("--no-hdf5", action="store_true")
    parser.add_argument("--keep-intermediates", action="store_true", help="Keep json/pkl/npz and per-stage plots for debugging.")
    args = parser.parse_args()
    if args.input is None and args.input_splines is None:
        parser.error("one of --input or --input-splines is required")
    summary = generate_geometry(
        args.input or args.input_splines,
        args.output_dir,
        input_splines=args.input_splines,
        center_quad=args.center_quad,
        level=args.level,
        inner_open_kind=args.inner_open_kind,
        outer_curvature_kind=args.outer_curvature_kind,
        ring_quads=args.ring_quads,
        divertor_quads=args.divertor_quads,
        center_edge_first_layer_fraction=args.center_first_layer_fraction,
        ring_curvature_weight=args.ring_curvature_weight,
        ring_curvature_power=args.ring_curvature_power,
        outer_peak_speed_floor_quantile=args.outer_peak_speed_floor_quantile,
        make_plots=args.plot and not args.no_plots,
        write_step_file=not args.no_step,
        write_hdf5_file=not args.no_hdf5,
        keep_intermediates=args.keep_intermediates,
    )
    print(json.dumps(as_jsonable(summary["outputs"]), indent=2))


if __name__ == "__main__":
    main()
