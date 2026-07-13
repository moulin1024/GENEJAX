"""Compare full, pure-predictor, and Galerkin RK4 on two-stream instability."""

from __future__ import annotations

import json
import os

from ..nonlinear_landau.compare_rk4_galerkin import (
    build_parser as build_shared_parser,
    run_comparison,
    serializable_payload,
    write_field_snapshots,
    write_final_state,
)
from ..nonlinear_landau.plot_rk4_galerkin import write_summary_plot


def build_parser():
    parser = build_shared_parser()
    parser.description = __doc__
    parser.set_defaults(
        initial_condition="two-stream",
        velocity_space="fourier",
        nx=64,
        nv=128,
        k_wave=0.2,
        vmax=6.0,
        alpha=1.0e-3,
        stream_velocity=2.4,
        thermal_speed=1.0,
        dt=0.05,
        tfinal=20.0,
        record_every=5,
        predictor="cubic",
        subspace_rank=4,
        output="two_stream_rk4_comparison.json",
        plot="two_stream_rk4_comparison.png",
    )
    for action in parser._actions:
        if action.dest == "plot":
            action.help = "Summary comparison figure output path; omit to disable."
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_comparison(args)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    state_output = args.state_output
    if state_output is None:
        root, _ext = os.path.splitext(args.output)
        state_output = root + "_final_state.npz"
    write_final_state(state_output, payload)
    if args.field_snapshot_output is not None:
        write_field_snapshots(args.field_snapshot_output, payload)

    serial_payload = serializable_payload(
        payload,
        output_path=args.output,
        state_output=state_output,
        field_snapshot_output=args.field_snapshot_output,
        embed_final_state=args.embed_final_state_json,
    )
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(serial_payload, handle, indent=2)

    if args.plot is not None and not args.no_plot:
        write_summary_plot(args.plot, payload)

    print(args.output)
    print(state_output)
    if args.plot is not None and not args.no_plot:
        print(args.plot)
    config = payload["config"]
    print(
        "field_solves "
        f"full={config['full_field_solves']} "
        f"predictor={config['cubic_field_solves']} "
        f"galerkin={config['galerkin_field_solves']}"
    )
    for name, key in (
        ("pure predictor RK4", "pure_prediction_comparison"),
        ("Galerkin RK4", "rk4_galerkin_comparison"),
    ):
        final = payload[key][-1]
        print(
            f"{name}: final rel_f={final['rel_f']:.6e} "
            f"rel_E={final['rel_efield']:.6e}"
        )


if __name__ == "__main__":
    main()
