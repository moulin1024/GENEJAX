#!/usr/bin/env python3
"""Dump and compare static-RHS audit data.

The Python dump is intentionally schema-first: a Fortran mini-app can write the
same HDF5 dataset names, and ``compare`` will produce an itemized error table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import h5py
import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vlasov.initialization import load_config, load_device_restart_h5
from vlasov.timestep.static.stages import (
    active_runtime_arrays,
    compute_arakawa_streaming_probe,
    compute_fieldline_derivative_weights,
    compute_fieldline_distribution_plane,
    compute_fieldline_scalar_plane,
    compute_rz_distribution_derivative,
    compute_vp_distribution_derivative,
)
from vlasov.timestep.static_rhs import compute_full_genex_static_rhs
from vlasov.timestep.timestep import BoundaryConditionConfig, build_runtime_context, _to_jax_state

jax.config.update("jax_enable_x64", True)


def _resolve(path: Path, *, base: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    return base / path


def _even_samples(size: int, count: int) -> np.ndarray:
    count = max(1, min(int(count), int(size)))
    if count == 1:
        return np.array([0], dtype=np.int64)
    return np.unique(np.linspace(0, size - 1, count, dtype=np.int64))


def _take_5d_samples(values: Any, sample: dict[str, np.ndarray]) -> np.ndarray:
    arr = np.asarray(jax.device_get(values))
    return arr[np.ix_(sample["species"], sample["phi"], sample["compute"], sample["vp"], sample["mu"])]


def _take_scalar_samples(values: Any, sample: dict[str, np.ndarray]) -> np.ndarray:
    arr = np.asarray(jax.device_get(values))
    return arr[np.ix_(sample["phi"], sample["compute"])]


def _write_dataset(group: h5py.Group, name: str, data: Any) -> None:
    array = np.asarray(jax.device_get(data))
    group.create_dataset(name, data=array)


def _write_sample_metadata(h5: h5py.File, sample: dict[str, np.ndarray], context: Any) -> None:
    group = h5.create_group("samples")
    for name, values in sample.items():
        group.create_dataset(name, data=values)
    compute_points = np.asarray(jax.device_get(context.compute_points), dtype=np.int64)
    group.create_dataset("point", data=compute_points[sample["compute"]])


def dump_python(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    restart = _resolve(args.restart or config.output_h5, base=args.config.parent)
    init = load_device_restart_h5(restart, config)
    state = _to_jax_state(init)
    context = build_runtime_context(init, BoundaryConditionConfig())
    inputs = active_runtime_arrays(state, context)

    shape = tuple(int(v) for v in state.distribution.shape)
    sample = {
        "species": _even_samples(shape[0], args.species_samples),
        "phi": _even_samples(shape[1], args.phi_samples),
        "compute": _even_samples(int(context.compute_points.size), args.point_samples),
        "vp": _even_samples(shape[3], args.vp_samples),
        "mu": _even_samples(shape[4], args.mu_samples),
    }

    vp_weights = init.vp_weights if getattr(init, "vp_weights", None) is not None else jnp.asarray(init.velocity_grid.vp_weights)
    mu_weights = init.mu_weights if getattr(init, "mu_weights", None) is not None else jnp.asarray(init.velocity_grid.mu_weights)
    rhs = compute_full_genex_static_rhs(
        init=init,
        state=state,
        context=context,
        state_factory=type(state),
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )
    jax.block_until_ready((rhs.distribution, rhs.density, rhs.temperature))

    output = _resolve(args.output, base=Path.cwd())
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as h5:
        h5.attrs["schema"] = "genejax.static_rhs_audit.v1"
        h5.attrs["producer"] = "python-jax"
        h5.attrs["config"] = str(args.config)
        h5.attrs["restart"] = str(restart)
        h5.attrs["jax_backend"] = jax.default_backend()
        h5.attrs["state_shape_json"] = json.dumps(shape)
        _write_sample_metadata(h5, sample, context)

        rhs_group = h5.create_group("rhs")
        rhs_compute = jnp.take(rhs.distribution, context.compute_points, axis=2)
        rhs_group.create_dataset("distribution_samples", data=_take_5d_samples(rhs_compute, sample))
        rhs_group.create_dataset("density_samples", data=np.asarray(jax.device_get(rhs.density))[np.ix_(sample["species"], sample["phi"], sample["compute"])])
        rhs_group.create_dataset(
            "temperature_samples",
            data=np.asarray(jax.device_get(rhs.temperature))[np.ix_(sample["species"], sample["phi"], sample["compute"])],
        )
        if args.write_full_rhs:
            _write_dataset(rhs_group, "distribution_full", rhs.distribution)

        weights_group = h5.create_group("fieldline_weights")
        w_cd, w_hyp = compute_fieldline_derivative_weights(context, hyp_y=init.config.static_rhs.hyp_y)
        compute_rows = np.asarray(jax.device_get(inputs.compute_rows), dtype=np.int64)
        weights_group.create_dataset("cd_samples", data=np.asarray(jax.device_get(w_cd))[compute_rows[sample["compute"]], :])
        weights_group.create_dataset("hyp_samples", data=np.asarray(jax.device_get(w_hyp))[compute_rows[sample["compute"]], :])

        mapping_group = h5.create_group("fieldline_distribution_mapping")
        for label, shift, mapping_name in (
            ("mm", 2, "mapping_negative2"),
            ("m", 1, "mapping_negative1"),
            ("p", -1, "mapping_positive1"),
            ("pp", -2, "mapping_positive2"),
        ):
            values = compute_fieldline_distribution_plane(inputs, context, shift=shift, mapping_name=mapping_name)
            mapping_group.create_dataset(label + "_samples", data=_take_5d_samples(values, sample))

        scalar_group = h5.create_group("fieldline_scalar_mapping")
        for base_name, values in (("phi", inputs.active_phi), ("apar", inputs.active_apar)):
            for label, shift, mapping_name in (
                ("mm", 2, "mapping_negative2"),
                ("m", 1, "mapping_negative1"),
                ("p", -1, "mapping_positive1"),
                ("pp", -2, "mapping_positive2"),
            ):
                mapped = compute_fieldline_scalar_plane(values, context, shift=shift, mapping_name=mapping_name)
                scalar_group.create_dataset(f"{base_name}_{label}_samples", data=_take_scalar_samples(mapped, sample))

        derivatives_group = h5.create_group("derivatives")
        dfdx = compute_rz_distribution_derivative(inputs, init.mesh, context, direction="r")
        dfdz = compute_rz_distribution_derivative(inputs, init.mesh, context, direction="z")
        dfdvp = compute_vp_distribution_derivative(inputs, context)
        derivatives_group.create_dataset("dfdx_samples", data=_take_5d_samples(dfdx, sample))
        derivatives_group.create_dataset("dfdz_samples", data=_take_5d_samples(dfdz, sample))
        derivatives_group.create_dataset("dfdvp_samples", data=_take_5d_samples(dfdvp, sample))

        bracket_group = h5.create_group("arakawa")
        arakawa_probe = compute_arakawa_streaming_probe(inputs, init.mesh, context)
        bracket_group.create_dataset("phi_f_probe_samples", data=_take_5d_samples(arakawa_probe, sample))

    print(f"Wrote Python static RHS audit: {output}")
    return 0


def _dataset_paths(h5: h5py.File) -> list[str]:
    paths: list[str] = []

    def visit(name: str, obj: h5py.Dataset) -> None:
        if isinstance(obj, h5py.Dataset):
            paths.append(name)

    h5.visititems(visit)
    return sorted(paths)


def _compare_arrays(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(candidate) - np.asarray(reference)
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    denom = max(float(np.max(np.abs(reference))) if reference.size else 0.0, 1.0e-300)
    return max_abs, max_abs / denom


def compare(args: argparse.Namespace) -> int:
    with h5py.File(args.reference, "r") as ref, h5py.File(args.candidate, "r") as cand:
        ref_paths = set(_dataset_paths(ref))
        cand_paths = set(_dataset_paths(cand))
        common = sorted(ref_paths & cand_paths)
        missing = sorted(ref_paths - cand_paths)
        extra = sorted(cand_paths - ref_paths)
        print("Static RHS audit compare")
        print(f"  reference: {args.reference}")
        print(f"  candidate: {args.candidate}")
        if missing:
            print(f"  missing in candidate: {missing}")
        if extra and args.show_extra:
            print(f"  extra in candidate: {extra}")
        print("")
        print(f"{'dataset':56s} {'max_abs':>14s} {'max_rel':>14s} status")
        print("-" * 96)
        failures = 0
        for path in common:
            ref_data = np.asarray(ref[path])
            cand_data = np.asarray(cand[path])
            if ref_data.shape != cand_data.shape:
                print(f"{path:56s} {'shape':>14s} {'mismatch':>14s} FAIL")
                failures += 1
                continue
            max_abs, max_rel = _compare_arrays(ref_data, cand_data)
            ok = max_abs <= args.atol or max_rel <= args.rtol
            failures += 0 if ok else 1
            print(f"{path:56s} {max_abs:14.6e} {max_rel:14.6e} {'OK' if ok else 'FAIL'}")
    return 1 if failures or (missing and not args.allow_missing) else 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    dump_parser = subparsers.add_parser("dump-python", help="Write Python/JAX static RHS audit data.")
    dump_parser.add_argument("--config", type=Path, required=True)
    dump_parser.add_argument("--restart", type=Path, default=None)
    dump_parser.add_argument("--output", type=Path, default=Path("static_rhs_python_audit.h5"))
    dump_parser.add_argument("--species-samples", type=int, default=2)
    dump_parser.add_argument("--phi-samples", type=int, default=4)
    dump_parser.add_argument("--point-samples", type=int, default=8)
    dump_parser.add_argument("--vp-samples", type=int, default=4)
    dump_parser.add_argument("--mu-samples", type=int, default=4)
    dump_parser.add_argument("--write-full-rhs", action="store_true")
    dump_parser.set_defaults(func=dump_python)

    compare_parser = subparsers.add_parser("compare", help="Compare two static RHS audit HDF5 files.")
    compare_parser.add_argument("reference", type=Path)
    compare_parser.add_argument("candidate", type=Path)
    compare_parser.add_argument("--atol", type=float, default=1.0e-12)
    compare_parser.add_argument("--rtol", type=float, default=1.0e-10)
    compare_parser.add_argument("--show-extra", action="store_true")
    compare_parser.add_argument("--allow-missing", action="store_true", help="Do not fail when candidate lacks reference datasets.")
    compare_parser.set_defaults(func=compare)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
