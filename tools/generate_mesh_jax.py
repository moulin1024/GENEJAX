#!/usr/bin/env python3
"""Generate a GENEX/PARALLAX mesh.nc with JAX-accelerated geometry products."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from refactor.execution.jax.geometry.export import generate_mesh_nc  # noqa: E402
from refactor.geometry.audit import parallax_mesh_audit, write_parallax_mesh_audit  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-mesh", type=Path, default=Path("refactor/audit_ref/default/mesh.nc"))
    parser.add_argument("--output-mesh", type=Path, default=Path("refactor/audit_ref/generated/mesh_jax.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--report", type=Path, default=Path("refactor/audit_ref/reports/generated_mesh_jax_audit.json"))
    parser.add_argument("--phi-index", type=int, action="append", default=None)
    parser.add_argument("--flip-z", action="store_true", default=True)
    parser.add_argument("--no-flip-z", dest="flip_z", action="store_false")
    parser.add_argument("--poloidal-field-factor", type=float, default=1.0)
    parser.add_argument("--l-ref", type=float, default=None)
    parser.add_argument("--b-ref", type=float, default=None)
    parser.add_argument("--equilibrium-l-ref-fallback", type=float, default=1.0)
    parser.add_argument("--equilibrium-b-ref-fallback", type=float, default=1.0)
    parser.add_argument("--spline-degree", type=int, default=3)
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--audit-maps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zero-unmapped-fll", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--audit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--atol", type=float, default=1.0e-9)
    parser.add_argument("--trace-atol", type=float, default=1.0e-9)
    parser.add_argument("--derived-atol", type=float, default=1.0e-9)
    parser.add_argument("--map-atol", type=float, default=1.0e-9)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    print("[generate-mesh] starting JAX mesh generation", flush=True)
    print(f"[generate-mesh] params: {args.params}", flush=True)
    print(f"[generate-mesh] template mesh: {args.template_mesh}", flush=True)
    print(f"[generate-mesh] equilibrium: {args.equilibrium}", flush=True)
    print(f"[generate-mesh] output mesh: {args.output_mesh}", flush=True)
    if args.phi_index is not None:
        print(f"[generate-mesh] phi indices: {args.phi_index}", flush=True)
    else:
        print("[generate-mesh] phi indices: all", flush=True)
    summary = generate_mesh_nc(
        template_mesh_path=args.template_mesh,
        output_mesh_path=args.output_mesh,
        equilibrium_path=args.equilibrium,
        params_path=args.params,
        phi_indices=args.phi_index,
        flip_z=args.flip_z,
        poloidal_field_factor=args.poloidal_field_factor,
        l_ref=args.l_ref,
        b_ref=args.b_ref,
        equilibrium_l_ref_fallback=args.equilibrium_l_ref_fallback,
        equilibrium_b_ref_fallback=args.equilibrium_b_ref_fallback,
        spline_degree=args.spline_degree,
        rk4_substeps=args.rk4_substeps,
        audit_maps=args.audit_maps,
        zero_unmapped_fll=args.zero_unmapped_fll,
        progress=lambda message: print(f"[generate-mesh] {message}", flush=True),
    )
    print(f"[generate-mesh] generation done in {time.perf_counter() - t0:.3f}s", flush=True)
    print(json.dumps(_json_value(summary), indent=2, sort_keys=True))

    if not args.audit:
        return 0

    audit_t0 = time.perf_counter()
    print("[generate-mesh] running audit", flush=True)
    audit = parallax_mesh_audit(
        mesh_path=args.output_mesh,
        equilibrium_path=args.equilibrium,
        params_path=args.params,
        phi_index=0 if args.phi_index is None else int(args.phi_index[0]),
        flip_z=args.flip_z,
        poloidal_field_factor=args.poloidal_field_factor,
        l_ref=args.l_ref,
        b_ref=args.b_ref,
        equilibrium_l_ref_fallback=args.equilibrium_l_ref_fallback,
        equilibrium_b_ref_fallback=args.equilibrium_b_ref_fallback,
        spline_degree=args.spline_degree,
        spline_backend="parallax-jax",
        rk4_substeps=args.rk4_substeps,
        atol=args.atol,
        trace_atol=args.trace_atol,
        derived_atol=args.derived_atol,
        map_atol=args.map_atol,
        audit_maps=args.audit_maps,
        zero_unmapped_fll=args.zero_unmapped_fll,
    )
    output = write_parallax_mesh_audit(audit, args.report)
    print(f"[generate-mesh] audit done in {time.perf_counter() - audit_t0:.3f}s", flush=True)
    print(f"wrote {output}")
    print(f"passed={audit['passed']}")
    return 0 if audit["passed"] else 1


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


if __name__ == "__main__":
    raise SystemExit(main())
