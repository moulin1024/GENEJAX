#!/usr/bin/env python3
"""Run the standalone Fortran static-RHS audit mini-app and pack HDF5 output."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import jax
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.static_rhs_audit import _even_samples, _resolve, dump_python
from vlasov.initialization import load_config, load_device_restart_h5
from vlasov.timestep.timestep import BoundaryConditionConfig, build_runtime_context, _to_jax_state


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


def _bcoo_arrays(mapping: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.asarray(jax.device_get(mapping.indices), dtype=np.int32)
    data = np.asarray(jax.device_get(mapping.data), dtype=np.float64)
    return indices[:, 0], indices[:, 1], data


def export_inputs(args: argparse.Namespace, input_dir: Path) -> dict[str, object]:
    config = load_config(args.config)
    restart = _resolve(args.restart or config.output_h5, base=args.config.parent)
    init = load_device_restart_h5(restart, config)
    state = _to_jax_state(init)
    context = build_runtime_context(init, BoundaryConditionConfig())
    shape = tuple(int(v) for v in state.distribution.shape)
    sample = {
        "species": _even_samples(shape[0], args.species_samples),
        "phi": _even_samples(shape[1], args.phi_samples),
        "compute": _even_samples(int(context.compute_points.size), args.point_samples),
        "vp": _even_samples(shape[3], args.vp_samples),
        "mu": _even_samples(shape[4], args.mu_samples),
    }
    maps = {
        "p1": context.mapping_compute_positive1,
        "p2": context.mapping_compute_positive2,
        "m1": context.mapping_compute_negative1,
        "m2": context.mapping_compute_negative2,
    }
    nnz = {name: int(mapping.nse) for name, mapping in maps.items()}
    input_dir.mkdir(parents=True, exist_ok=True)
    params = [
        "&sizes",
        f"  n_species = {shape[0]},",
        f"  n_phi = {shape[1]},",
        f"  n_points = {shape[2]},",
        f"  n_active = {int(context.active_points.size)},",
        f"  n_compute = {int(context.compute_points.size)},",
        f"  n_vp = {shape[3]},",
        f"  n_mu = {shape[4]},",
        f"  ns_samp = {sample['species'].size},",
        f"  nk_samp = {sample['phi'].size},",
        f"  ni_samp = {sample['compute'].size},",
        f"  nl_samp = {sample['vp'].size},",
        f"  nm_samp = {sample['mu'].size},",
        f"  nnz_p1 = {nnz['p1']},",
        f"  nnz_p2 = {nnz['p2']},",
        f"  nnz_m1 = {nnz['m1']},",
        f"  nnz_m2 = {nnz['m2']}",
        "/",
        "&params",
        f"  hyp_y = {float(config.static_rhs.hyp_y):.17e},",
        f"  hyp_xz = {float(config.static_rhs.hyp_xz):.17e},",
        f"  hyp_vp = {float(config.static_rhs.hyp_vp):.17e},",
        f"  spacing_r = {float(init.mesh.spacing_r):.17e},",
        f"  rho_ref = {float(config.normalization.rho_ref):.17e},",
        f"  l_ref = {float(config.normalization.l_ref):.17e},",
        f"  buf_zone_strength = {float(config.static_rhs.buf_zone_strength):.17e},",
        f"  buf_zone_strength_axis = {float(config.static_rhs.buf_zone_strength_axis):.17e},",
        f"  with_em_flutter = {1 if config.static_rhs.with_em_flutter else 0},",
        f"  with_bpar = {1 if config.static_rhs.with_bpar else 0},",
        f"  with_nlin_polarization = {1 if config.static_rhs.with_nlin_polarization else 0}",
        "/",
        "",
    ]
    (input_dir / "params.nml").write_text("\n".join(params), encoding="utf-8")
    for name, values in sample.items():
        _write_int(input_dir / f"{name}_samp.bin", values)
    _write_int(input_dir / "compute_points.bin", np.asarray(jax.device_get(context.compute_points), dtype=np.int32))
    _write_int(input_dir / "active_points.bin", np.asarray(jax.device_get(context.active_points), dtype=np.int32))
    active_points_np = np.asarray(jax.device_get(context.active_points), dtype=np.int32)
    compute_points_np = np.asarray(jax.device_get(context.compute_points), dtype=np.int32)
    active_to_row = np.full((shape[2],), -1, dtype=np.int32)
    active_to_row[active_points_np] = np.arange(active_points_np.size, dtype=np.int32)
    _write_int(input_dir / "compute_active_rows.bin", active_to_row[compute_points_np])
    _write_int(input_dir / "neighbor_indices.bin", np.asarray(init.mesh.neighbor_indices).reshape(25, init.mesh.n_points, order="C"))
    _write_real(input_dir / "distribution.bin", np.asarray(jax.device_get(state.distribution)))
    _write_real(input_dir / "phi.bin", np.asarray(jax.device_get(state.electrostatic_potential)))
    _write_real(input_dir / "apar.bin", np.asarray(jax.device_get(state.parallel_vector_potential)))
    _write_real(input_dir / "vp.bin", np.asarray(jax.device_get(context.vp)))
    _write_real(input_dir / "mu.bin", np.asarray(jax.device_get(context.mu)))
    _write_real(input_dir / "mass.bin", np.asarray([sp.mass for sp in config.species], dtype=np.float64))
    _write_real(input_dir / "charge.bin", np.asarray([sp.charge for sp in config.species], dtype=np.float64))
    _write_real(input_dir / "temp_scaling.bin", np.asarray([sp.temp_scaling for sp in config.species], dtype=np.float64))
    _write_real(input_dir / "absB.bin", np.asarray(init.mesh.point_absB, dtype=np.float64))
    _write_real(input_dir / "curl_normb_y.bin", np.asarray(init.mesh.point_curl_normb_y, dtype=np.float64))
    _write_real(input_dir / "dabsBdx.bin", np.asarray(init.mesh.point_dabsBdx, dtype=np.float64))
    _write_real(input_dir / "dabsBdy.bin", np.asarray(init.mesh.point_dabsBdy, dtype=np.float64))
    _write_real(input_dir / "dabsBdz.bin", np.asarray(init.mesh.point_dabsBdz, dtype=np.float64))
    _write_real(input_dir / "gyx.bin", np.asarray(init.mesh.point_normb_R, dtype=np.float64))
    _write_real(input_dir / "gyz.bin", np.asarray(init.mesh.point_normb_Z, dtype=np.float64))
    _write_real(input_dir / "inv_g.bin", np.asarray(init.mesh.point_inv_g, dtype=np.float64))
    _write_real(input_dir / "dgyzdy_over_g.bin", np.asarray(init.mesh.point_dgyzdy_over_g, dtype=np.float64))
    _write_real(input_dir / "dgyxdy_over_g.bin", np.asarray(init.mesh.point_dgyxdy_over_g, dtype=np.float64))
    _write_real(input_dir / "dgyzdx_over_g.bin", np.asarray(init.mesh.point_dgyzdx_over_g, dtype=np.float64))
    _write_real(input_dir / "dgyxdz_over_g.bin", np.asarray(init.mesh.point_dgyxdz_over_g, dtype=np.float64))
    _write_int(input_dir / "buf_zone.bin", np.asarray(init.mesh.buf_zone, dtype=np.int32))
    _write_real(input_dir / "len_p1.bin", np.asarray(jax.device_get(context.fieldline_length_positive1)))
    _write_real(input_dir / "len_p2.bin", np.asarray(jax.device_get(context.fieldline_length_positive2)))
    _write_real(input_dir / "len_m1.bin", np.asarray(jax.device_get(context.fieldline_length_negative1)))
    _write_real(input_dir / "len_m2.bin", np.asarray(jax.device_get(context.fieldline_length_negative2)))
    for name, mapping in maps.items():
        row, col, data = _bcoo_arrays(mapping)
        _write_int(input_dir / f"{name}_row.bin", row)
        _write_int(input_dir / f"{name}_col.bin", col)
        _write_real(input_dir / f"{name}_data.bin", data)
    return {"config": config, "restart": restart, "shape": shape, "sample": sample, "sample_points": compute_points_np[sample["compute"]]}


def compile_fortran(source: Path, binary: Path) -> None:
    if shutil.which("gfortran") is None:
        raise SystemExit("gfortran not found")
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gfortran", "-O2", "-ffree-line-length-none", str(source), "-o", str(binary)], check=True)


def pack_h5(fortran_dir: Path, output: Path, meta: dict[str, object]) -> None:
    sample = meta["sample"]
    ns, nk, ni, nl, nm = (sample["species"].size, sample["phi"].size, sample["compute"].size, sample["vp"].size, sample["mu"].size)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as h5:
        h5.attrs["schema"] = "genejax.static_rhs_audit.v1"
        h5.attrs["producer"] = "fortran-miniapp-core"
        h5.attrs["state_shape_json"] = json.dumps(meta["shape"])
        samples_group = h5.create_group("samples")
        for name, values in sample.items():
            samples_group.create_dataset(name, data=values)
        samples_group.create_dataset("point", data=meta["sample_points"])
        weights = h5.create_group("fieldline_weights")
        weights.create_dataset("cd_samples", data=_read_real(fortran_dir / "fieldline_weights_cd_samples.bin", (ni, 5)))
        weights.create_dataset("hyp_samples", data=_read_real(fortran_dir / "fieldline_weights_hyp_samples.bin", (ni, 5)))
        mapping = h5.create_group("fieldline_distribution_mapping")
        for label in ("mm", "m", "p", "pp"):
            mapping.create_dataset(label + "_samples", data=_read_real(fortran_dir / f"fieldline_distribution_mapping_{label}_samples.bin", (ns, nk, ni, nl, nm)))
        scalar = h5.create_group("fieldline_scalar_mapping")
        for base in ("phi", "apar"):
            for label in ("mm", "m", "p", "pp"):
                scalar.create_dataset(f"{base}_{label}_samples", data=_read_real(fortran_dir / f"fieldline_scalar_mapping_{base}_{label}_samples.bin", (nk, ni)))
        derivatives = h5.create_group("derivatives")
        for name in ("dfdx", "dfdz", "dfdvp"):
            derivatives.create_dataset(name + "_samples", data=_read_real(fortran_dir / f"derivatives_{name}_samples.bin", (ns, nk, ni, nl, nm)))
        arakawa = h5.create_group("arakawa")
        arakawa.create_dataset("phi_f_probe_samples", data=_read_real(fortran_dir / "arakawa_phi_f_probe_samples.bin", (ns, nk, ni, nl, nm)))
        terms = h5.create_group("terms")
        for name in ("pb", "bs_adv", "vp_adv"):
            terms.create_dataset(name + "_samples", data=_read_real(fortran_dir / f"terms_{name}_samples.bin", (ns, nk, ni, nl, nm)))
        rhs = h5.create_group("rhs")
        rhs.create_dataset("distribution_samples", data=_read_real(fortran_dir / "rhs_distribution_samples.bin", (ns, nk, ni, nl, nm)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--restart", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("case/tcv-21/static_rhs_audit"))
    parser.add_argument("--source", type=Path, default=Path("tools/static_rhs_audit/fortran_static_rhs_audit.f90"))
    parser.add_argument("--output", type=Path, default=Path("case/tcv-21/static_rhs_fortran_audit.h5"))
    parser.add_argument("--python-reference", type=Path, default=Path("case/tcv-21/static_rhs_python_audit.h5"))
    parser.add_argument("--species-samples", type=int, default=2)
    parser.add_argument("--phi-samples", type=int, default=4)
    parser.add_argument("--point-samples", type=int, default=8)
    parser.add_argument("--vp-samples", type=int, default=4)
    parser.add_argument("--mu-samples", type=int, default=4)
    parser.add_argument("--skip-python-reference", action="store_true")
    args = parser.parse_args()

    input_dir = args.work_dir / "input"
    fortran_dir = args.work_dir / "fortran"
    binary = args.work_dir / "fortran_static_rhs_audit"
    meta = export_inputs(args, input_dir)
    compile_fortran(args.source, binary)
    fortran_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(binary), str(input_dir), str(fortran_dir)], check=True)
    pack_h5(fortran_dir, args.output, meta)
    print(f"Wrote Fortran static RHS audit: {args.output}")
    if not args.skip_python_reference:
        dump_args = argparse.Namespace(
            config=args.config,
            restart=args.restart,
            output=args.python_reference,
            species_samples=args.species_samples,
            phi_samples=args.phi_samples,
            point_samples=args.point_samples,
            vp_samples=args.vp_samples,
            mu_samples=args.mu_samples,
            write_full_rhs=False,
        )
        dump_python(dump_args)
        subprocess.run(
            [
                sys.executable,
                "tools/static_rhs_audit.py",
                "compare",
                str(args.python_reference),
                str(args.output),
                "--allow-missing",
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
