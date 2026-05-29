"""Audit adapters for the functional runtime skeleton."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

from genejax.mesh import parallax_mesh_audit

from genejax.workflows.initial_conditions import velocity_area_weights_for_species
from .fields.inputs import compute_field_equation_inputs
from .fields.solve import solve_fields_direct
from genejax.workflows.moments import compute_moments, velocity_weight_2d
from genejax.workflows.context import initialize_empty_state
from genejax.workflows.runtime_pipeline import initialize_simulation, rhs as runtime_rhs, rk4_step
from genejax.io.layout import (
    load_genex_checkpoint_distribution_toroidal,
    slice_context_phi,
    slice_state_phi,
)
from genejax.io.state import SimulationState, SpeciesState, StaticContext


def _comparison_stats(actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> dict[str, Any]:
    a = np.asarray(actual)
    e = np.asarray(expected)
    if a.shape != e.shape:
        return {
            "shape_match": False,
            "actual_shape": list(a.shape),
            "expected_shape": list(e.shape),
            "allclose": False,
        }
    diff = np.abs(a.astype(np.float64) - e.astype(np.float64))
    denom = np.maximum(np.abs(e.astype(np.float64)), 1.0e-300)
    return {
        "shape_match": True,
        "shape": list(a.shape),
        "allclose": bool(np.allclose(a, e, atol=atol, rtol=0.0)),
        "atol": float(atol),
        "rtol": 0.0,
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "max_rel": float(np.max(diff / denom)) if diff.size else 0.0,
    }


def load_genex_checkpoint_distribution(
    checkpoint_path: Path,
    *,
    species_names: tuple[str, ...],
    time_index: int = 0,
    phi_index: int = 0,
) -> dict[str, np.ndarray]:
    """Load a GENEX checkpoint as runtime ``(mesh, vp, mu)`` species arrays."""

    with Dataset(checkpoint_path) as dataset:
        raw = np.asarray(dataset["dist_func"][time_index], dtype=np.float64)
    return {
        name: raw[index, :, :, phi_index, :].transpose(2, 1, 0)
        for index, name in enumerate(species_names)
    }


def load_genex_one_step_derivative(
    checkpoint_start: Path,
    checkpoint_end: Path,
    *,
    species_names: tuple[str, ...],
    phi_index: int = 0,
) -> dict[str, np.ndarray]:
    """Infer a one-step reference derivative from GENEX checkpoint dumps."""

    with Dataset(checkpoint_start) as start, Dataset(checkpoint_end) as end:
        t0 = float(np.asarray(start["time"][:], dtype=np.float64)[0])
        t1 = float(np.asarray(end["time"][:], dtype=np.float64)[0])
    dt = t1 - t0
    if dt <= 0.0:
        raise ValueError(f"checkpoint times are not increasing: {t0} -> {t1}")
    f0 = load_genex_checkpoint_distribution(
        checkpoint_start,
        species_names=species_names,
        phi_index=phi_index,
    )
    f1 = load_genex_checkpoint_distribution(
        checkpoint_end,
        species_names=species_names,
        phi_index=phi_index,
    )
    return {name: (f1[name] - f0[name]) / dt for name in species_names}


def compute_genex_mom_2d(state: SimulationState, context: StaticContext) -> dict[str, dict[str, np.ndarray]]:
    """Compute GENEX ``op_diag_mom_2d`` moments for one runtime state plane."""

    mesh_masks = context.metadata.get("mesh_masks", {})
    is_compute = np.asarray(
        mesh_masks.get(
            "is_compute",
            np.ones(context.equilibrium.mesh_plane.r.size, dtype=np.float64),
        ),
        dtype=np.float64,
    )
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    curl_normb_y = np.asarray(context.equilibrium.derived_geometry["curl_normb_y"], dtype=np.float64)
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    mu = np.asarray(context.velocity.mu, dtype=np.float64)
    vpw = np.asarray(context.velocity.vp_weights, dtype=np.float64)
    muw = np.asarray(context.velocity.mu_weights, dtype=np.float64)
    species_by_name = {species.name: species for species in context.run.species}

    result: dict[str, dict[str, np.ndarray]] = {}
    for item in state.species:
        species = species_by_name[item.name]
        prefac_bps = (
            np.sqrt(2.0 * float(species.mass) * float(species.temp_scaling))
            * float(context.run.normalization.rho_ref)
            / (float(species.charge) * float(context.run.normalization.l_ref))
        )
        prefac_vth = np.sqrt(2.0 * float(species.temp_scaling) / float(species.mass))
        prefac_energy = float(species.temp_scaling)
        prefac_heat_flux = prefac_vth * float(species.temp_scaling) ** 1.5
        prefac_diam = (
            float(context.run.normalization.rho_ref)
            / (float(species.charge) * float(context.run.normalization.l_ref))
            * float(species.temp_scaling) ** 2.0
        )

        f = np.asarray(item.distribution, dtype=np.float64)
        mask = is_compute[:, None, None]
        moments = {
            "n": np.zeros_like(abs_b),
            "u_par": np.zeros_like(abs_b),
            "E_par": np.zeros_like(abs_b),
            "E_perp": np.zeros_like(abs_b),
            "Q_par": np.zeros_like(abs_b),
            "Q_perp": np.zeros_like(abs_b),
            "K_par": np.zeros_like(abs_b),
            "K_perp": np.zeros_like(abs_b),
        }
        compute_mask = mask[:, 0, 0]
        for m, (mu_value, mu_weight) in enumerate(zip(mu, muw, strict=True)):
            b_mu = abs_b * mu_value
            mu2 = mu_value * mu_value
            for l, (vp_value, vp_weight) in enumerate(zip(vp, vpw, strict=True)):
                bps = vp_weight * mu_weight * np.pi * (
                    abs_b + prefac_bps * vp_value * curl_normb_y
                )
                vp2 = vp_value * vp_value
                vp4 = vp2 * vp2
                muvp2 = mu_value * vp2
                weighted_f = bps * f[:, l, m] * compute_mask
                moments["n"] += weighted_f
                moments["u_par"] += prefac_vth * vp_value * weighted_f
                moments["E_par"] += prefac_energy * vp2 * weighted_f
                moments["E_perp"] += prefac_energy * b_mu * weighted_f
                moments["Q_par"] += prefac_heat_flux * vp2 * vp_value * weighted_f
                moments["Q_perp"] += prefac_heat_flux * vp_value * b_mu * weighted_f
                moments["K_par"] += (
                    prefac_diam
                    * 2.0
                    * (vp4 / abs_b + muvp2)
                    * weighted_f
                )
                moments["K_perp"] += (
                    prefac_diam
                    * (muvp2 / abs_b + mu2)
                    * weighted_f
                )
        result[item.name] = moments
    return result


def audit_static_context_against_ref(
    *,
    params_path: Path = Path("data/audit_ref/default/params_in.txt"),
    mesh_path: Path = Path("data/audit_ref/default/mesh.nc"),
    equilibrium_path: Path = Path("data/audit_ref/default/TCV-X21.nc"),
    checkpoint_path: Path = Path("data/audit_ref/default/checkpoints/part_1/checkpoint_1.nc"),
    next_checkpoint_path: Path = Path("data/audit_ref/default/checkpoints/part_2/checkpoint_1.nc"),
    mom_2d_path: Path = Path("data/audit_ref/diagnostic/part_1/mom_2d.nc"),
    em_fields_path: Path = Path("data/audit_ref/diagnostic/part_1/em_fields.nc"),
    phi_index: int = 0,
    spline_backend: str = "parallax-numpy",
    rk4_substeps: int = 1,
    include_diagnostics: bool = False,
) -> dict[str, Any]:
    """Audit the first runtime boundary against the fixed GENEX reference."""

    context, state = initialize_simulation(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        phi_index=phi_index,
        spline_backend=spline_backend,
        rk4_substeps=rk4_substeps,
        field_solver="jax_direct",
    )
    equilibrium_report = parallax_mesh_audit(
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        params_path=params_path,
        phi_index=phi_index,
        flip_z=context.run.numerical_equilibrium.flip_z,
        l_ref=context.run.normalization.l_ref,
        b_ref=context.run.normalization.b_ref,
        spline_backend=spline_backend,
        rk4_substeps=rk4_substeps,
    )
    with Dataset(mesh_path) as mesh:
        velocity_report = {
            "vp": _comparison_stats(
                np.asarray(mesh["vp_grid"]["vp"][:], dtype=np.float64),
                context.velocity.vp,
                atol=1.0e-9,
                rtol=0.0,
            ),
            "mu": _comparison_stats(
                np.asarray(mesh["mu_grid"]["mu"][:], dtype=np.float64),
                context.velocity.mu,
                atol=1.0e-9,
                rtol=0.0,
            ),
        }
    velocity_ok = all(bool(stats["allclose"]) for stats in velocity_report.values())

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    n_phi = int(context.run.mesh.n_points_phi)
    state_shape_checks = {
        "field_phi": list(state.fields.phi.shape),
        "field_apar": list(state.fields.apar.shape),
        "field_bpar": list(state.fields.bpar.shape),
        "species_distribution": {
            item.name: list(item.distribution.shape)
            for item in state.species
        },
    }
    expected_species_shape = [
        n_phi,
        n_mesh,
        int(context.run.mesh.n_points_vp),
        int(context.run.mesh.n_points_mu),
    ]
    shape_ok = (
        state_shape_checks["field_phi"] == [n_phi, n_mesh]
        and state_shape_checks["field_apar"] == [n_phi, n_mesh]
        and state_shape_checks["field_bpar"] == [n_phi, n_mesh]
        and all(shape == expected_species_shape for shape in state_shape_checks["species_distribution"].values())
    )
    zero_state = initialize_empty_state(context)
    zero_moments = compute_moments(zero_state, context)
    zero_moment_ok = (
        all(bool(np.allclose(values, 0.0)) for values in zero_moments.density.values())
        and all(bool(np.allclose(values, 0.0)) for values in zero_moments.parallel_flow.values())
        and all(bool(np.allclose(values, 0.0)) for values in zero_moments.energy.values())
        and bool(np.allclose(zero_moments.charge_density, 0.0))
    )

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    unit_species = tuple(
        SpeciesState(
            name=item.name,
            distribution=np.ones(
                (
                    n_mesh,
                    int(context.run.mesh.n_points_vp),
                    int(context.run.mesh.n_points_mu),
                ),
                dtype=np.float64,
            ),
        )
        for item in state.species
    )
    unit_state = replace(state, species=unit_species)
    unit_moments = compute_moments(unit_state, context)
    weights = velocity_weight_2d(context)
    expected_density = float(np.sum(weights))
    expected_parallel_flow = float(
        np.sum(weights * np.asarray(context.velocity.vp, dtype=np.float64)[:, None])
    )
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    expected_energy = (
        float(
            np.sum(
                weights
                * np.asarray(context.velocity.vp, dtype=np.float64)[:, None]
                * np.asarray(context.velocity.vp, dtype=np.float64)[:, None]
            )
        )
        + abs_b
        * float(np.sum(weights * np.asarray(context.velocity.mu, dtype=np.float64)[None, :]))
    )
    moment_contract = {
        "zero_input": zero_moment_ok,
        "unit_density": {
            name: _comparison_stats(values, np.full(n_mesh, expected_density), atol=1.0e-9, rtol=0.0)
            for name, values in unit_moments.density.items()
        },
        "unit_parallel_flow": {
            name: _comparison_stats(values, np.full(n_mesh, expected_parallel_flow), atol=1.0e-9, rtol=0.0)
            for name, values in unit_moments.parallel_flow.items()
        },
        "unit_energy": {
            name: _comparison_stats(values, expected_energy, atol=1.0e-9, rtol=0.0)
            for name, values in unit_moments.energy.items()
        },
    }
    moment_ok = bool(moment_contract["zero_input"]) and all(
        bool(stats["allclose"])
        for group in ("unit_density", "unit_parallel_flow", "unit_energy")
        for stats in moment_contract[group].values()
    )
    distribution_report = {
        item.name: {
            "shape": list(item.distribution.shape),
            "finite": bool(np.all(np.isfinite(item.distribution))),
            "min": float(np.min(item.distribution)),
            "max": float(np.max(item.distribution)),
            "nonzero_count": int(np.count_nonzero(item.distribution)),
        }
        for item in state.species
    }
    distribution_ok = all(
        item["finite"] and item["nonzero_count"] > 0
        for item in distribution_report.values()
    )
    species_names = tuple(species.name for species in context.run.species)
    checkpoint_reference = load_genex_checkpoint_distribution(
        checkpoint_path,
        species_names=species_names,
        phi_index=phi_index,
    )
    checkpoint_report = {
        item.name: _comparison_stats(
            item.distribution[phi_index],
            checkpoint_reference[item.name],
            atol=1.0e-9,
            rtol=0.0,
        )
        for item in state.species
    }
    checkpoint_ok = all(bool(stats["allclose"]) for stats in checkpoint_report.values())

    moment_reference_report: dict[str, Any] = {"enabled": bool(include_diagnostics)}
    if include_diagnostics:
        computed_genex_moments = compute_genex_mom_2d(state, context)
        with Dataset(mom_2d_path) as moments_file:
            moment_reference_report = {
                species_name: {
                    moment_name: _comparison_stats(
                        values,
                        np.asarray(moments_file[species_name][moment_name][0, phi_index, :], dtype=np.float64),
                        atol=1.0e-9,
                        rtol=0.0,
                    )
                    for moment_name, values in species_moments.items()
                }
                for species_name, species_moments in computed_genex_moments.items()
            }
    genex_moment_ok = (
        True
        if not include_diagnostics
        else all(
            bool(stats["allclose"])
            for species_moments in moment_reference_report.values()
            for stats in species_moments.values()
        )
    )
    ion_charge_density = np.zeros(n_mesh, dtype=np.float64)
    electron_charge_density = np.zeros(n_mesh, dtype=np.float64)
    species_by_name = {item.name: item for item in context.run.species}
    for item in state.species:
        species = species_by_name[item.name]
        area = velocity_area_weights_for_species(context, item.name)
        distribution = np.asarray(item.distribution, dtype=np.float64)
        if distribution.ndim != 4:
            raise ValueError("runtime audit requires full toroidal distributions")
        charge_moment = np.sum(distribution[phi_index] * area, axis=(1, 2)) * abs(float(species.charge))
        if float(species.charge) == -1.0:
            electron_charge_density += charge_moment
        else:
            ion_charge_density += charge_moment
    quasineutrality_stats = _comparison_stats(
        electron_charge_density,
        ion_charge_density,
        atol=1.0e-9,
        rtol=0.0,
    )
    initial_perturbation = str(context.run.initial_condition.initial_perturbation).strip()
    expect_quasineutral_initial_state = initial_perturbation == "none"
    quasineutrality_stats["expected_zero_after_initialization"] = expect_quasineutral_initial_state
    quasineutrality_stats["initial_perturbation"] = initial_perturbation
    quasineutrality_ok = (
        bool(quasineutrality_stats["allclose"])
        if expect_quasineutral_initial_state
        else True
    )
    plane_state = slice_state_phi(state, phi_index)
    plane_context = slice_context_phi(context, phi_index)
    field_inputs = compute_field_equation_inputs(plane_state, plane_context)
    is_compute = np.asarray(
        plane_context.metadata.get("mesh_masks", {}).get("is_compute", np.ones(n_mesh)),
        dtype=np.float64,
    )
    noncompute = is_compute != 1.0
    field_input_report = {
        "co_qn": {
            "shape": list(field_inputs.co_qn.shape),
            "finite": bool(np.all(np.isfinite(field_inputs.co_qn))),
            "min": float(np.min(field_inputs.co_qn)),
            "max": float(np.max(field_inputs.co_qn)),
        },
        "b_qn": {
            "shape": list(field_inputs.b_qn.shape),
            "finite": bool(np.all(np.isfinite(field_inputs.b_qn))),
            "max_abs": float(np.max(np.abs(field_inputs.b_qn))),
            "max_abs_compute": float(np.max(np.abs(field_inputs.b_qn[is_compute == 1.0]))),
            "zero_noncompute": bool(np.all(field_inputs.b_qn[noncompute] == 0.0)),
        },
        "b_amps_law": {
            "shape": list(field_inputs.b_amps_law.shape),
            "finite": bool(np.all(np.isfinite(field_inputs.b_amps_law))),
            "max_abs": float(np.max(np.abs(field_inputs.b_amps_law))),
            "zero_noncompute": bool(np.all(field_inputs.b_amps_law[noncompute] == 0.0)),
        },
        "b_bpar": {
            "shape": list(field_inputs.b_bpar.shape),
            "finite": bool(np.all(np.isfinite(field_inputs.b_bpar))),
            "min": float(np.min(field_inputs.b_bpar)),
            "max": float(np.max(field_inputs.b_bpar)),
        },
    }
    field_input_ok = (
        field_input_report["co_qn"]["finite"]
        and field_input_report["b_qn"]["finite"]
        and field_input_report["b_qn"]["zero_noncompute"]
        and field_input_report["b_amps_law"]["finite"]
        and field_input_report["b_amps_law"]["zero_noncompute"]
        and field_input_report["b_bpar"]["finite"]
        and (
            field_input_report["b_qn"]["max_abs_compute"] < 1.0e-9
            if expect_quasineutral_initial_state
            else True
        )
    )
    solved_fields, field_solve_info = solve_fields_direct(state, context, field_inputs)
    field_solve_report = {
        "diagnostic_reference_enabled": bool(include_diagnostics),
        "bpar": {
            "shape": list(solved_fields.bpar.shape),
            "finite": bool(np.all(np.isfinite(solved_fields.bpar))),
            "max_abs": float(np.max(np.abs(solved_fields.bpar))),
        },
        "direct_solver": field_solve_info,
    }
    if include_diagnostics:
        with Dataset(em_fields_path) as em_fields:
            em_phi = np.asarray(em_fields["es_pot"][0, phi_index, :], dtype=np.float64)
            em_apar = np.asarray(em_fields["A_par"][0, phi_index, :], dtype=np.float64)
            field_solve_report.update(
                {
                    "phi": _comparison_stats(
                        solved_fields.phi,
                        em_phi,
                        atol=1.0e-9,
                        rtol=0.0,
                    ),
                    "apar": _comparison_stats(
                        solved_fields.apar,
                        em_apar,
                        atol=1.0e-9,
                        rtol=0.0,
                    ),
                    "state_phi": _comparison_stats(
                        state.fields.phi,
                        em_phi,
                        atol=1.0e-9,
                        rtol=0.0,
                    ),
                    "state_apar": _comparison_stats(
                        state.fields.apar,
                        em_apar,
                        atol=1.0e-9,
                        rtol=0.0,
                    ),
                }
            )
    field_solve_ok = (
        (not include_diagnostics or bool(field_solve_report["phi"]["allclose"]))
        and (not include_diagnostics or bool(field_solve_report["apar"]["allclose"]))
        and (not include_diagnostics or bool(field_solve_report["state_phi"]["allclose"]))
        and (not include_diagnostics or bool(field_solve_report["state_apar"]["allclose"]))
        and bool(field_solve_report["bpar"]["finite"])
        and field_solve_info["quasineutrality"]["relative_residual"] < 1.0e-9
        and field_solve_info["ampere"]["relative_residual"] < 1.0e-9
    )
    vlasov_derivative = runtime_rhs(state, context)
    vlasov_report = {
        "metadata": vlasov_derivative.metadata,
        "species": {
            item.name: {
                "shape": list(item.distribution.shape),
                "finite": bool(np.all(np.isfinite(item.distribution))),
                "max_abs": float(np.max(np.abs(item.distribution))),
            }
            for item in vlasov_derivative.species
        },
        "fields": {
            "phi_max_abs": float(np.max(np.abs(vlasov_derivative.fields.phi))),
            "apar_max_abs": float(np.max(np.abs(vlasov_derivative.fields.apar))),
            "bpar_max_abs": float(np.max(np.abs(vlasov_derivative.fields.bpar))),
        },
    }
    genex_one_step = load_genex_one_step_derivative(
        checkpoint_path,
        next_checkpoint_path,
        species_names=species_names,
        phi_index=phi_index,
    )
    vlasov_report["genex_one_step_reference"] = {
        name: {
            "shape": list(values.shape),
            "finite": bool(np.all(np.isfinite(values))),
            "max_abs": float(np.max(np.abs(values))),
            "l2_norm": float(np.linalg.norm(values)),
        }
        for name, values in genex_one_step.items()
    }
    rk4_next_state, rk4_diagnostics = rk4_step(
        state,
        context,
        field_solver="jax_direct",
        ohms_law_backend="jax_direct",
    )
    next_checkpoint_reference = load_genex_checkpoint_distribution(
        next_checkpoint_path,
        species_names=species_names,
        phi_index=phi_index,
    )
    rk4_one_step_report = {
        item.name: _comparison_stats(
            (
                item.distribution[phi_index]
                - state.species[index].distribution[phi_index]
            )
            / context.run.time_loop.dt,
            genex_one_step[item.name],
            atol=1.0e-9,
            rtol=0.0,
        )
        for index, item in enumerate(rk4_next_state.species)
    }
    rk4_checkpoint_report = {
        item.name: _comparison_stats(
            item.distribution[phi_index],
            next_checkpoint_reference[item.name],
            atol=1.0e-9,
            rtol=0.0,
        )
        for item in rk4_next_state.species
    }
    vlasov_report["rk4_one_step"] = {
        "diagnostics": rk4_diagnostics,
        "one_step_derivative_vs_genex": rk4_one_step_report,
        "checkpoint_vs_genex": rk4_checkpoint_report,
    }
    toroidal_next_reference = load_genex_checkpoint_distribution_toroidal(
        next_checkpoint_path,
        species_names=species_names,
    )
    toroidal_checkpoint_report = {
        item.name: _comparison_stats(
            item.distribution,
            toroidal_next_reference[item.name],
            atol=1.0e-9,
            rtol=0.0,
        )
        for item in rk4_next_state.species
    }
    vlasov_report["rk4_full_toroidal_one_step"] = {
        "n_phi": int(context.run.mesh.n_points_phi),
        "checkpoint_vs_genex": toroidal_checkpoint_report,
        "phi_variation_max_abs": {
            item.name: float(np.max(np.abs(item.distribution - item.distribution[0:1])))
            for item in rk4_next_state.species
        },
    }
    vlasov_ok = (
        all(item["finite"] for item in vlasov_report["species"].values())
        and all(item["shape"] == expected_species_shape for item in vlasov_report["species"].values())
        and all(item["finite"] for item in vlasov_report["genex_one_step_reference"].values())
        and all(stats["shape_match"] for stats in rk4_one_step_report.values())
        and all(stats["shape_match"] for stats in rk4_checkpoint_report.values())
        and all(stats["shape_match"] for stats in toroidal_checkpoint_report.values())
        and all(stats["allclose"] for stats in rk4_one_step_report.values())
        and all(stats["allclose"] for stats in rk4_checkpoint_report.values())
        and all(stats["allclose"] for stats in toroidal_checkpoint_report.values())
    )

    passed = bool(
        equilibrium_report["passed"]
        and velocity_ok
        and shape_ok
        and moment_ok
        and distribution_ok
        and checkpoint_ok
        and genex_moment_ok
        and quasineutrality_ok
        and field_input_ok
        and field_solve_ok
        and vlasov_ok
    )
    return {
        "schema": "genejax.workflows.static_context_audit.v1",
        "passed": passed,
        "failed_fields": []
        if passed
        else [
            name
            for name, ok in (
                ("equilibrium", bool(equilibrium_report["passed"])),
                ("velocity", velocity_ok),
                ("state_shapes", shape_ok),
                ("distribution", distribution_ok),
                ("checkpoint_initial_state", checkpoint_ok),
                ("genex_mom_2d", genex_moment_ok),
                ("quasineutrality", quasineutrality_ok),
                ("field_inputs", field_input_ok),
                ("field_solve", field_solve_ok),
                ("vlasov_rhs", vlasov_ok),
                ("moments", moment_ok),
            )
            if not ok
        ],
        "context": {
            "n_mesh": n_mesh,
            "n_species": len(context.run.species),
            "species": [species.name for species in context.run.species],
            "dt": context.run.time_loop.dt,
            "n_timesteps": context.run.time_loop.n_timesteps,
            "with_em_flutter": context.run.gyrokinetic_system.with_em_flutter,
        },
        "state_shape_checks": state_shape_checks,
        "distribution": distribution_report,
        "checkpoint_initial_state": checkpoint_report,
        "genex_mom_2d": moment_reference_report,
        "quasineutrality_correction": quasineutrality_stats,
        "field_inputs": field_input_report,
        "field_solve": field_solve_report,
        "vlasov_rhs": vlasov_report,
        "moment_contract": moment_contract,
        "velocity_audit": velocity_report,
        "equilibrium_audit": equilibrium_report,
    }
