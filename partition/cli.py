"""CLI for the spectrax boundary-spline partitioner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import PartitionConfig, bundled_center_quad_path, bundled_spline_path, default_output_h5, default_output_png
from .pipeline import run_partition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a final quadrilateral partition from trimmed tokamak boundary splines.")
    parser.add_argument("--data", choices=("iter", "aug"), help="Use bundled spectrax/data/<case>/boundary_splines_trimmed.h5.")
    parser.add_argument("--input-splines", type=Path, help="Explicit trimmed boundary spline HDF5 file.")
    parser.add_argument("--output", type=Path, help="Final partition HDF5 path.")
    parser.add_argument("--plot", action="store_true", help="Also write final partition overview PNG.")
    parser.add_argument("--plot-output", type=Path, help="Final overview PNG path; implies --plot.")
    parser.add_argument("--center-quad", type=Path, help="Optional C0-C3 center-quadrilateral edge override HDF5.")
    parser.add_argument("--ring", "--ring-quads", dest="ring_quads", type=int, default=23)
    parser.add_argument(
        "--divertor",
        "--divertor-quads",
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
    parser.add_argument("--ring-curvature-weight", type=float, default=1.0)
    parser.add_argument("--ring-curvature-power", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_splines is None:
        if args.data is None:
            raise SystemExit("pass either --data iter|aug or --input-splines")
        input_splines = bundled_spline_path(args.data)
    else:
        input_splines = args.input_splines

    if args.output is None:
        if args.data is None:
            raise SystemExit("--output is required when --input-splines is used without --data")
        output_h5 = default_output_h5(args.data)
    else:
        output_h5 = args.output

    output_png = None
    if args.plot_output is not None:
        output_png = args.plot_output
    elif args.plot:
        output_png = default_output_png(args.data) if args.data is not None else output_h5.with_suffix(".png")

    center_quad = args.center_quad
    if center_quad is None and args.data is not None:
        bundled_center_quad = bundled_center_quad_path(args.data)
        if bundled_center_quad.exists():
            center_quad = bundled_center_quad

    summary = run_partition(
        PartitionConfig(
            input_splines=input_splines,
            output_h5=output_h5,
            output_png=output_png,
            center_quad=center_quad,
            ring_quads=args.ring_quads,
            divertor_quads=args.divertor_quads,
            center_edge_first_layer_fraction=args.center_first_layer_fraction,
            ring_curvature_weight=args.ring_curvature_weight,
            ring_curvature_power=args.ring_curvature_power,
            dpi=args.dpi,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
