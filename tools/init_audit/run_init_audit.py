#!/usr/bin/env python3
"""Run a standalone Fortran/Python audit of non-spectral initialization steps."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for import_root in (REPO_ROOT, REPO_ROOT / "legacy"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from vlasov.initialization.config import load_config
from vlasov.initialization.grids import build_phi_grid, build_velocity_grid
from vlasov.initialization.mesh import load_equilibrium_mesh, mesh_from_domain
from vlasov.initialization.profiles import (
    build_canonical_rho,
    build_profile,
    maxwellian_distribution,
    profile_values_at_rho,
)
from vlasov.initialization.state import deterministic_noise_factors, velocity_area_weights
from equilibria.domain import build_equilibrium_domain, read_equilibrium


def write_vec(path: Path, values: np.ndarray) -> None:
    np.asarray(values, dtype=np.float64).ravel(order="C").tofile(path)


def read_array(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float64)
    expected = int(np.prod(shape))
    if data.size != expected:
        raise ValueError(f"{path} has {data.size} values, expected {expected}")
    return data.reshape(shape, order="C")


def sine_params(configs: list[Any], attr: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = [getattr(sp.profile, attr) for sp in configs]
    return (
        np.array([v.rho_min for v in values], dtype=np.float64),
        np.array([v.rho_max for v in values], dtype=np.float64),
        np.array([v.amp_min for v in values], dtype=np.float64),
        np.array([v.amp_max for v in values], dtype=np.float64),
    )


def export_inputs(config_path: Path, input_dir: Path) -> dict[str, Any]:
    config = load_config(config_path)
    if config.equilibrium_source.path is not None:
        if config.equilibrium_source.spacing is None:
            raise ValueError("equilibrium_source.spacing is required when equilibrium_source.path is set")
        domain = build_equilibrium_domain(
            config.equilibrium_source.path,
            spacing=float(config.equilibrium_source.spacing),
            ghost_layers=int(config.equilibrium_source.ghost_layers),
            require_vessel=bool(config.equilibrium_source.require_vessel),
        )
        domain = {
            **domain,
            "metadata": {
                **dict(domain.get("metadata", {})),
                "buf_zone_size": int(config.static_rhs.buf_zone_size),
                "buf_zone_size_axis": int(config.static_rhs.buf_zone_size_axis),
            },
        }
        mesh = mesh_from_domain(config.equilibrium_source.path, domain)
    else:
        mesh = load_equilibrium_mesh(config.equilibrium_domain)
    velocity = build_velocity_grid(config.velocity)
    phi = build_phi_grid(config.phi)
    species = list(config.species)

    input_dir.mkdir(parents=True, exist_ok=True)
    canonical = mesh.metadata["canonical_rho"]
    source_equilibrium = Path(mesh.metadata["source_equilibrium"])
    if not source_equilibrium.is_absolute() and not source_equilibrium.exists():
        source_equilibrium = config.equilibrium_domain.parent / source_equilibrium.name
    equilibrium = read_equilibrium(source_equilibrium)
    length_vp = float(config.velocity.length_vp if config.velocity.length_vp is not None else max(abs(config.velocity.vp_min), abs(config.velocity.vp_max)))
    length_mu = float(config.velocity.length_mu if config.velocity.length_mu is not None else config.velocity.mu_max)
    (input_dir / "params.nml").write_text(
        "\n".join(
            [
                "&sizes",
                f"  n_points = {mesh.n_points},",
                f"  n_r = {mesh.r.size},",
                f"  n_z = {mesh.z.size},",
                f"  n_phi = {phi.phi.size},",
                f"  n_vp = {velocity.vp.size},",
                f"  n_mu = {velocity.mu.size},",
                f"  n_species = {len(species)}",
                "/",
                "&canonical",
                f"  use_canonical_maxw = {1 if config.initial_condition.use_canonical_maxw else 0},",
                f"  psi_lo = {canonical['psi_lo']:.17e},",
                f"  psi_up = {canonical['psi_up']:.17e},",
                f"  absB_max = {canonical['absB_max']:.17e}",
                "/",
                "&normalization",
                f"  rho_ref = {config.normalization.rho_ref:.17e},",
                f"  l_ref = {config.normalization.l_ref:.17e}",
                "/",
                "&grid_params",
                f"  length_vp = {length_vp:.17e},",
                f"  length_mu = {length_mu:.17e}",
                "/",
                "&geometry_params",
                f"  n_eq_r = {equilibrium.r.size},",
                f"  n_eq_z = {equilibrium.z.size},",
                f"  magnetic_axis_r = {equilibrium.magnetic_axis_r:.17e},",
                f"  axis_btor = {equilibrium.axis_btor:.17e},",
                f"  poloidal_field_factor = {equilibrium.poloidal_field_factor:.17e}",
                "/",
                "&static_rhs",
                f"  buf_zone_size = {int(config.static_rhs.buf_zone_size)},",
                f"  buf_zone_size_axis = {int(config.static_rhs.buf_zone_size_axis)}",
                "/",
                "&perturbation",
                f"  use_deterministic_noise = {1 if config.initial_condition.initial_perturbation == 'deterministic_noise' else 0},",
                f"  noise_level = {float(config.initial_condition.noise_level):.17e},",
                f"  noise_seed = {int(config.initial_condition.noise_seed)}",
                "/",
                "",
            ]
        ),
        encoding="utf-8",
    )

    dens_rho_min, dens_rho_max, dens_amp_min, dens_amp_max = sine_params(species, "density_sine")
    temp_rho_min, temp_rho_max, temp_amp_min, temp_amp_max = sine_params(species, "temperature_sine")

    arrays = {
        "mass": np.array([sp.mass for sp in species], dtype=np.float64),
        "charge": np.array([sp.charge for sp in species], dtype=np.float64),
        "temp_scaling": np.array([sp.temp_scaling for sp in species], dtype=np.float64),
        "dens_rho_min": dens_rho_min,
        "dens_rho_max": dens_rho_max,
        "dens_amp_min": dens_amp_min,
        "dens_amp_max": dens_amp_max,
        "temp_rho_min": temp_rho_min,
        "temp_rho_max": temp_rho_max,
        "temp_amp_min": temp_amp_min,
        "temp_amp_max": temp_amp_max,
        "point_profile_rho": mesh.point_profile_rho,
        "point_rho": mesh.point_rho,
        "point_district": mesh.point_district.astype(np.float64),
        "point_i": mesh.point_i.astype(np.float64),
        "point_j": mesh.point_j.astype(np.float64),
        "point_active": np.isin(np.arange(mesh.n_points, dtype=np.int64), mesh.active_points).astype(np.float64),
        "point_is_perturbed": np.isin(np.arange(mesh.n_points, dtype=np.int64), mesh.inner_points).astype(np.float64),
        "point_r": mesh.point_r,
        "point_z": mesh.point_z,
        "point_absB": mesh.point_absB,
        "point_psi_norm": mesh.point_psi_norm,
        "point_normb_tor_times_r": mesh.point_normb_tor_times_r,
        "point_curl_normb_y": mesh.point_curl_normb_y,
        "eq_r": equilibrium.r,
        "eq_z": equilibrium.z,
        "eq_psi": equilibrium.psi,
        "vp": velocity.vp,
        "vp_weights": velocity.vp_weights,
        "mu": velocity.mu,
        "mu_weights": velocity.mu_weights,
    }
    lookup = np.full(mesh.included_mask.shape, -1.0, dtype=np.float64)
    lookup[mesh.point_i, mesh.point_j] = np.arange(mesh.n_points, dtype=np.float64)
    arrays["point_lookup_flat"] = lookup.ravel(order="C")
    for name, values in arrays.items():
        write_vec(input_dir / f"{name}.bin", values)

    return {
        "config": config,
        "mesh": mesh,
        "velocity": velocity,
        "phi": phi,
        "species": species,
        "equilibrium": equilibrium,
    }


def python_checkpoints(context: dict[str, Any]) -> dict[str, np.ndarray]:
    config = context["config"]
    mesh = context["mesh"]
    velocity = context["velocity"]
    phi = context["phi"]
    species = context["species"]

    profiles = [build_profile(mesh, sp.profile) for sp in species]
    density_profile = np.stack([p.density for p in profiles], axis=0)
    temperature_profile = np.stack([p.temperature for p in profiles], axis=0)
    canonical_rho = np.stack([build_canonical_rho(mesh, velocity, sp, config.normalization)[0] for sp in species], axis=0)

    f_before = np.zeros((len(species), phi.phi.size, mesh.n_points, velocity.vp.size, velocity.mu.size), dtype=np.float64)
    for s, sp in enumerate(species):
        dist_profile = profile_values_at_rho(mesh, sp.profile, canonical_rho[s][None, :, :, :])
        f_before[s] = maxwellian_distribution(dist_profile, sp, velocity, phi.phi.size, mesh.point_absB)[0]

    charge_density_before = np.zeros((2, phi.phi.size, mesh.n_points), dtype=np.float64)
    f_after = f_before.copy()
    for s, sp in enumerate(species):
        area = velocity_area_weights(mesh, velocity, sp, config.normalization)
        charge_moment = np.sum(f_before[s] * area, axis=(2, 3)) * abs(float(sp.charge))
        if float(sp.charge) == -1.0:
            charge_density_before[1] += charge_moment
        else:
            charge_density_before[0] += charge_moment

    ratio = np.divide(
        charge_density_before[0],
        charge_density_before[1],
        out=np.ones_like(charge_density_before[0]),
        where=charge_density_before[1] > np.finfo(np.float64).eps,
    )
    for s, sp in enumerate(species):
        if float(sp.charge) == -1.0:
            f_after[s] *= ratio[:, :, None, None]

    density_after = np.zeros((len(species), phi.phi.size, mesh.n_points), dtype=np.float64)
    for s, sp in enumerate(species):
        area = velocity_area_weights(mesh, velocity, sp, config.normalization)
        density_after[s] = np.sum(f_after[s] * area, axis=(2, 3))

    f_after_perturbation = f_after.copy()
    if config.initial_condition.initial_perturbation == "deterministic_noise":
        f_after_perturbation *= deterministic_noise_factors(
            f_after_perturbation.shape,
            mesh.inner_points,
            noise_level=float(config.initial_condition.noise_level),
            seed=int(config.initial_condition.noise_seed),
        )
    density_after_perturbation = np.zeros_like(density_after)
    for s, sp in enumerate(species):
        area = velocity_area_weights(mesh, velocity, sp, config.normalization)
        density_after_perturbation[s] = np.sum(f_after_perturbation[s] * area, axis=(2, 3))

    return {
        "vp_generated": velocity.vp,
        "vp_weights_generated": velocity.vp_weights,
        "mu_generated": velocity.mu,
        "mu_weights_generated": velocity.mu_weights,
        "psi_norm_generated": mesh.point_psi_norm,
        "absB_generated": mesh.point_absB,
        "normb_tor_times_r_generated": mesh.point_normb_tor_times_r,
        "curl_normb_y_generated": mesh.point_curl_normb_y,
        "dabsBdx_generated": mesh.point_dabsBdx,
        "dabsBdy_generated": mesh.point_dabsBdy,
        "dabsBdz_generated": mesh.point_dabsBdz,
        "normb_R_generated": mesh.point_normb_R,
        "normb_Z_generated": mesh.point_normb_Z,
        "inv_g_generated": mesh.point_inv_g,
        "dgyxdy_over_g_generated": mesh.point_dgyxdy_over_g,
        "dgyzdy_over_g_generated": mesh.point_dgyzdy_over_g,
        "dgyxdz_over_g_generated": mesh.point_dgyxdz_over_g,
        "dgyzdx_over_g_generated": mesh.point_dgyzdx_over_g,
        "neighbor_indices_generated": mesh.neighbor_indices.reshape(25, mesh.n_points, order="C").astype(np.float64),
        "buf_zone_generated": mesh.buf_zone.astype(np.float64),
        "density_profile": density_profile,
        "temperature_profile": temperature_profile,
        "canonical_rho": canonical_rho,
        "distribution_before_qn": f_before,
        "charge_density_before_qn": charge_density_before,
        "distribution_after_qn": f_after,
        "density_after_qn": density_after,
        "distribution_after_perturbation": f_after_perturbation,
        "density_after_perturbation": density_after_perturbation,
    }


def compile_fortran(source: Path, binary: Path) -> None:
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gfortran", "-O2", "-ffree-line-length-none", str(source), "-o", str(binary)],
        check=True,
    )


def run_fortran(binary: Path, input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(binary), str(input_dir), str(output_dir)], check=True)


def compare_outputs(py: dict[str, np.ndarray], fortran_dir: Path) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name, expected in py.items():
        got = read_array(fortran_dir / f"{name}.bin", expected.shape)
        diff = got - expected
        worst_flat = int(np.argmax(np.abs(diff))) if diff.size else 0
        worst_index = np.unravel_index(worst_flat, diff.shape) if diff.size else ()
        report[name] = {
            "shape": list(expected.shape),
            "linf_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
            "l2_abs": float(np.linalg.norm(diff.ravel())),
            "l2_rel": float(np.linalg.norm(diff.ravel()) / max(np.linalg.norm(expected.ravel()), 1.0e-300)),
            "worst_index": [int(i) for i in worst_index],
            "python_value": float(expected[worst_index]) if diff.size else 0.0,
            "fortran_value": float(got[worst_index]) if diff.size else 0.0,
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("case/tcv-21/vlasov_config.json"))
    parser.add_argument("--work-dir", type=Path, default=Path("case/tcv-21/init_audit"))
    parser.add_argument("--source", type=Path, default=Path("tools/init_audit/fortran_init_audit.f90"))
    args = parser.parse_args()

    input_dir = args.work_dir / "input"
    fortran_dir = args.work_dir / "fortran"
    binary = args.work_dir / "fortran_init_audit"

    context = export_inputs(args.config, input_dir)
    checkpoints = python_checkpoints(context)
    compile_fortran(args.source, binary)
    run_fortran(binary, input_dir, fortran_dir)
    report = compare_outputs(checkpoints, fortran_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
