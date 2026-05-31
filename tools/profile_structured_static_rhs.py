#!/usr/bin/env python
"""Profile compressed vs structured-tile static RHS on one real state."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from genejax.io.restart import read_restart_h5  # noqa: E402
from genejax.jax.operators import static_rhs, static_rhs_structured_packed  # noqa: E402
from genejax.workflows.context import build_static_context_from_ref  # noqa: E402
from genejax.workflows.jax_runtime import build_jax_static_context, initialize_jax_state, to_jax_state  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--equilibrium", type=Path, required=True)
    parser.add_argument("--input-restart", type=Path, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compile-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-cache-dir", type=Path, default=Path(".jax_compile_cache"))
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    if args.compile_cache:
        args.compile_cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(args.compile_cache_dir))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

    setup_t0 = time.perf_counter()
    context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
    )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    if args.input_restart is None:
        state = initialize_jax_state(context, static)
        state_source = "initialized"
    else:
        state = to_jax_state(read_restart_h5(args.input_restart), context)
        state_source = str(args.input_restart)

    compressed_state = (state.f, state.phi, state.apar, state.bpar)

    compressed_fn = jax.jit(lambda f, phi, apar, bpar: static_rhs(f, phi, apar, bpar, static))
    packed_fn = jax.jit(lambda f, phi, apar, bpar: static_rhs_structured_packed(f, phi, apar, bpar, static))

    setup_s = time.perf_counter() - setup_t0
    compressed_report, compressed_out = _time_call(
        compressed_fn,
        compressed_state,
        warmup=int(args.warmup),
        repeats=int(args.repeats),
    )
    packed_report, packed_out = _time_call(
        packed_fn,
        compressed_state,
        warmup=int(args.warmup),
        repeats=int(args.repeats),
    )
    jax.block_until_ready(packed_out)
    packed_diff = packed_out - compressed_out
    packed_max_abs = float(jnp.max(jnp.abs(packed_diff)))
    packed_rel_l2 = float(jnp.linalg.norm(packed_diff) / jnp.maximum(jnp.linalg.norm(compressed_out), jnp.asarray(1e-300)))

    report = {
        "schema": "genejax.profile.structured_static_rhs.v1",
        "params": str(args.params),
        "mesh": str(args.mesh),
        "equilibrium": str(args.equilibrium),
        "state_source": state_source,
        "backend": jax.default_backend(),
        "setup_s": setup_s,
        "compressed_shape": tuple(int(x) for x in state.f.shape),
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "compressed_static_rhs": compressed_report,
        "packed_structured_static_rhs": packed_report,
        "packed_structured_vs_compressed": {
            "max_abs": packed_max_abs,
            "rel_l2": packed_rel_l2,
        },
    }
    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


def _time_call(fn, args: tuple[Any, ...], *, warmup: int, repeats: int):
    import jax

    for _ in range(max(0, warmup)):
        out = fn(*args)
        jax.block_until_ready(out)
    times = []
    out = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        times.append(time.perf_counter() - t0)
    return _timing_report(times), out


def _timing_report(times: list[float]) -> dict[str, Any]:
    values = sorted(float(x) for x in times)
    return {
        "mean_s": sum(values) / len(values),
        "median_s": values[len(values) // 2],
        "min_s": values[0],
        "max_s": values[-1],
        "samples_s": values,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("\nStructured static RHS component profile")
    print(f"backend: {report['backend']}")
    print(f"compressed shape: {report['compressed_shape']}")
    for key in ("compressed_static_rhs", "packed_structured_static_rhs"):
        item = report[key]
        print(
            f"{key:>24}: mean={item['mean_s']:.6f}s "
            f"median={item['median_s']:.6f}s min={item['min_s']:.6f}s"
        )
    packed_diff = report["packed_structured_vs_compressed"]
    print(
        "packed_structured_vs_compressed: "
        f"max_abs={packed_diff['max_abs']:.3e} rel_l2={packed_diff['rel_l2']:.3e}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
