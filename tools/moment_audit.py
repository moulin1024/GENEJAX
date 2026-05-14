#!/usr/bin/env python3
"""Audit GENEX non-spectral density and charge-density moments."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import jax
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.static_rhs_audit import _even_samples, _resolve
from vlasov.initialization import load_config, load_device_restart_h5
from vlasov.timestep.moments import compute_density_and_charge
from vlasov.timestep.timestep import BoundaryConditionConfig, build_runtime_context, _to_jax_state

jax.config.update("jax_enable_x64", True)


def _write_real(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(values, dtype=np.float64).ravel(order="F").tofile(path)


def _write_int(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(values, dtype=np.int32).ravel(order="F").tofile(path)


def _read_real(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float64)
    expected = int(np.prod(shape))
    if data.size != expected:
        raise ValueError(f"{path} contains {data.size} values, expected {expected}")
    return data.reshape(shape, order="F")


def _samples(shape: tuple[int, ...], n_compute: int, args: argparse.Namespace) -> dict[str, np.ndarray]:
    return {
        "species": _even_samples(shape[0], args.species_samples),
        "phi": _even_samples(shape[1], args.phi_samples),
        "compute": _even_samples(n_compute, args.point_samples),
    }


def _load_runtime(args: argparse.Namespace) -> tuple[Any, Any, Any, Any, tuple[int, ...], dict[str, np.ndarray]]:
    config = load_config(args.config)
    restart = _resolve(args.restart or config.output_h5, base=args.config.parent)
    init = load_device_restart_h5(restart, config)
    state = _to_jax_state(init)
    context = build_runtime_context(init, BoundaryConditionConfig())
    shape = tuple(int(v) for v in state.distribution.shape)
    sample = _samples(shape, int(context.compute_points.size), args)
    return config, init, state, context, shape, sample


def dump_python(args: argparse.Namespace) -> int:
    config, init, state, context, shape, sample = _load_runtime(args)
    vp_weights = init.vp_weights if getattr(init, "vp_weights", None) is not None else init.velocity_grid.vp_weights
    mu_weights = init.mu_weights if getattr(init, "mu_weights", None) is not None else init.velocity_grid.mu_weights
    density, charge_density = compute_density_and_charge(
        distribution=state.distribution,
        mesh=init.mesh,
        config=config,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )
    density, charge_density = jax.device_get((density, charge_density))
    compute_points = np.asarray(jax.device_get(context.compute_points), dtype=np.int64)

    output = _resolve(args.output, base=Path.cwd())
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as h5:
        h5.attrs["schema"] = "genejax.moment_audit.v1"
        h5.attrs["producer"] = "python-jax"
        h5.attrs["state_shape_json"] = json.dumps(shape)
        samples = h5.create_group("samples")
        for name, values in sample.items():
            samples.create_dataset(name, data=values)
        samples.create_dataset("point", data=compute_points[sample["compute"]])
        moments = h5.create_group("moments")
        point_sample = compute_points[sample["compute"]]
        moments.create_dataset("density_samples", data=density[np.ix_(sample["species"], sample["phi"], point_sample)])
        moments.create_dataset("charge_density_samples", data=charge_density[np.ix_(sample["phi"], point_sample)])
    print(f"Wrote Python moment audit: {output}")
    return 0


def export_inputs(args: argparse.Namespace, input_dir: Path) -> tuple[dict[str, object], Path]:
    config, init, state, context, shape, sample = _load_runtime(args)
    restart = _resolve(args.restart or config.output_h5, base=args.config.parent)
    input_dir.mkdir(parents=True, exist_ok=True)
    params = [
        "&sizes",
        f"  n_species = {shape[0]},",
        f"  n_phi = {shape[1]},",
        f"  n_points = {shape[2]},",
        f"  n_compute = {int(context.compute_points.size)},",
        f"  n_vp = {shape[3]},",
        f"  n_mu = {shape[4]},",
        f"  ns_samp = {sample['species'].size},",
        f"  nk_samp = {sample['phi'].size},",
        f"  ni_samp = {sample['compute'].size}",
        "/",
        "&params",
        f"  rho_ref = {float(config.normalization.rho_ref):.17e},",
        f"  l_ref = {float(config.normalization.l_ref):.17e}",
        "/",
        "",
    ]
    (input_dir / "params.nml").write_text("\n".join(params), encoding="utf-8")
    for name, values in sample.items():
        _write_int(input_dir / f"{name}_samp.bin", values)
    _write_int(input_dir / "compute_points.bin", np.asarray(jax.device_get(context.compute_points), dtype=np.int32))
    _write_real(input_dir / "distribution.bin", np.asarray(jax.device_get(state.distribution)))
    _write_real(input_dir / "vp.bin", np.asarray(jax.device_get(context.vp)))
    _write_real(input_dir / "vp_weights.bin", np.asarray(jax.device_get(init.vp_weights)))
    _write_real(input_dir / "mu_weights.bin", np.asarray(jax.device_get(init.mu_weights)))
    _write_real(input_dir / "mass.bin", np.asarray([sp.mass for sp in config.species], dtype=np.float64))
    _write_real(input_dir / "charge.bin", np.asarray([sp.charge for sp in config.species], dtype=np.float64))
    _write_real(input_dir / "temp_scaling.bin", np.asarray([sp.temp_scaling for sp in config.species], dtype=np.float64))
    _write_real(input_dir / "absB.bin", np.asarray(init.mesh.point_absB, dtype=np.float64))
    _write_real(input_dir / "curl_normb_y.bin", np.asarray(init.mesh.point_curl_normb_y, dtype=np.float64))
    meta = {
        "shape": shape,
        "sample": sample,
        "sample_points": np.asarray(jax.device_get(context.compute_points), dtype=np.int64)[sample["compute"]],
    }
    return meta, restart


def compile_fortran(source: Path, binary: Path) -> None:
    compiler = shutil.which("gfortran")
    if compiler is None:
        raise RuntimeError("gfortran not found; cannot compile Fortran moment audit mini-app")
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([compiler, "-O2", "-std=f2008", str(source), "-o", str(binary)], check=True)


def pack_fortran_h5(fortran_dir: Path, output: Path, meta: dict[str, object]) -> None:
    sample = meta["sample"]
    ns, nk, ni = sample["species"].size, sample["phi"].size, sample["compute"].size
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as h5:
        h5.attrs["schema"] = "genejax.moment_audit.v1"
        h5.attrs["producer"] = "fortran-miniapp-core"
        h5.attrs["state_shape_json"] = json.dumps(meta["shape"])
        samples = h5.create_group("samples")
        for name, values in sample.items():
            samples.create_dataset(name, data=values)
        samples.create_dataset("point", data=meta["sample_points"])
        moments = h5.create_group("moments")
        moments.create_dataset("density_samples", data=_read_real(fortran_dir / "density_samples.bin", (ns, nk, ni)))
        moments.create_dataset("charge_density_samples", data=_read_real(fortran_dir / "charge_density_samples.bin", (nk, ni)))


def compare(reference: Path, candidate: Path, *, atol: float, rtol: float) -> int:
    failures = 0
    with h5py.File(reference, "r") as ref, h5py.File(candidate, "r") as cand:
        paths: list[str] = []
        ref.visititems(lambda name, obj: paths.append(name) if isinstance(obj, h5py.Dataset) else None)
        print("Moment audit compare")
        print(f"  reference: {reference}")
        print(f"  candidate: {candidate}")
        print("")
        print(f"{'dataset':44s} {'max_abs':>14s} {'max_rel':>14s} status")
        print("-" * 84)
        for path in sorted(paths):
            ref_data = np.asarray(ref[path])
            cand_data = np.asarray(cand[path])
            diff = cand_data - ref_data
            max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
            denom = max(float(np.max(np.abs(ref_data))) if ref_data.size else 0.0, 1.0e-300)
            max_rel = max_abs / denom
            ok = max_abs <= atol or max_rel <= rtol
            failures += 0 if ok else 1
            print(f"{path:44s} {max_abs:14.6e} {max_rel:14.6e} {'OK' if ok else 'FAIL'}")
    return 1 if failures else 0


def run_fortran(args: argparse.Namespace) -> int:
    input_dir = args.work_dir / "input"
    fortran_dir = args.work_dir / "fortran"
    binary = args.work_dir / "fortran_moment_audit"
    input_dir.mkdir(parents=True, exist_ok=True)
    fortran_dir.mkdir(parents=True, exist_ok=True)
    meta, _ = export_inputs(args, input_dir)
    compile_fortran(args.source, binary)
    subprocess.run([str(binary), str(input_dir), str(fortran_dir)], check=True)
    pack_fortran_h5(fortran_dir, args.output, meta)

    py_args = argparse.Namespace(**vars(args))
    py_args.output = args.python_reference
    dump_python(py_args)
    rc = compare(args.python_reference, args.output, atol=args.atol, rtol=args.rtol)
    print(f"Wrote Fortran moment audit: {args.output}")
    return rc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, required=True)
    common.add_argument("--restart", type=Path, default=None)
    common.add_argument("--species-samples", type=int, default=2)
    common.add_argument("--phi-samples", type=int, default=4)
    common.add_argument("--point-samples", type=int, default=8)

    dump = sub.add_parser("dump-python", parents=[common])
    dump.add_argument("--output", type=Path, default=Path("case/tcv-21/moment_python_audit.h5"))
    dump.set_defaults(func=dump_python)

    run = sub.add_parser("run-fortran", parents=[common])
    run.add_argument("--work-dir", type=Path, default=Path("case/tcv-21/moment_audit"))
    run.add_argument("--source", type=Path, default=Path("tools/moment_audit/fortran_moment_audit.f90"))
    run.add_argument("--output", type=Path, default=Path("case/tcv-21/moment_fortran_audit.h5"))
    run.add_argument("--python-reference", type=Path, default=Path("case/tcv-21/moment_python_audit.h5"))
    run.add_argument("--atol", type=float, default=1.0e-12)
    run.add_argument("--rtol", type=float, default=1.0e-10)
    run.set_defaults(func=run_fortran)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
