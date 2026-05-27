"""Profile the JAX-first runtime and static RHS subsystem."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refactor.runtime.context import build_static_context_from_ref
from refactor.runtime.adapters.jax_execution import build_jax_static_context, to_jax_state
from refactor.runtime.restart import read_restart_h5
from refactor.execution.jax.integrator import compile_production_runner, make_solver_state, rk4_step
from refactor.execution.jax.field_assembly import (
    solve_field_operator_gmg,
    solve_assembled_direct_arrays,
)
from refactor.execution.jax.operators import (
    collision_moments,
    collision_rhs,
    coulomb_logarithm,
    dynamic_rhs,
    field_inputs,
    ohms_inputs,
    static_rhs,
)
from refactor.execution.jax.stage import (
    field_operator_hierarchies_for_stage,
    field_systems_for_stage,
    ohm_operator_hierarchy_for_stage,
    ohm_system_for_stage,
)
from refactor.execution.jax._stencils import (
    arakawa,
    vp_terms_all,
    xz_distribution_stencils,
    xz_distribution_stencils_and_arakawa,
    y_first_hyper,
)
from refactor.execution.jax.static_operator import prepare_field_terms


def _block(value: Any) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if isinstance(value, dict):
        for item in value.values():
            _block(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _block(item)


def _time_call(fn, *, repeats: int) -> dict[str, Any]:
    times = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        value = fn()
        _block(value)
        times.append(time.perf_counter() - t0)
    return {
        "times_s": times,
        "mean_s": float(np.mean(times)),
        "min_s": float(np.min(times)),
        "max_s": float(np.max(times)),
    }


def _configure_jax_runtime(args: argparse.Namespace) -> dict[str, Any]:
    import jax

    jax.config.update("jax_enable_x64", True)
    cache_report: dict[str, Any] = {
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "persistent_cache_enabled": bool(args.compile_cache),
        "cache_dir": None,
    }
    if args.compile_cache:
        cache_dir = Path(args.compile_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_enable_compilation_cache", True)
        jax.config.update("jax_compilation_cache_dir", str(cache_dir))
        jax.config.update(
            "jax_persistent_cache_min_compile_time_secs",
            float(args.persistent_cache_min_compile_time_s),
        )
        jax.config.update(
            "jax_persistent_cache_min_entry_size_bytes",
            int(args.persistent_cache_min_entry_size_bytes),
        )
        cache_report["cache_dir"] = str(cache_dir)
        cache_report["persistent_cache_min_compile_time_s"] = float(args.persistent_cache_min_compile_time_s)
        cache_report["persistent_cache_min_entry_size_bytes"] = int(args.persistent_cache_min_entry_size_bytes)
    return cache_report


def _precompile_production_step(state, static, solver_state, *, n_steps: int, run_once: bool) -> tuple[Any, dict[str, Any]]:
    report: dict[str, Any] = {
        "schema": "genejax.profile.jax_execution_precompile.v1",
        "n_steps": int(n_steps),
        "run_once": bool(run_once),
        "note": (
            "Compilation is specialized to current device/backend, input shapes, dtypes, "
            "and static context values. Persistent cache reuse requires compatible JAX/"
            "jaxlib/device versions and the same compilation cache directory."
        ),
    }

    print(f"[precompile] building jitted production runner for n_steps={int(n_steps)}", flush=True)
    compile_t0 = time.perf_counter()
    compiled = compile_production_runner(
        state,
        static,
        solver_state=solver_state,
        n_steps=int(n_steps),
        donate_state=True,
    )
    report["lower_s"] = None
    report["compile_s"] = time.perf_counter() - compile_t0
    print(f"[precompile] lower+compile done in {report['compile_s']:.6f}s", flush=True)

    if run_once:
        print("[precompile] running compiled executable once...", flush=True)
        run_t0 = time.perf_counter()
        state, diagnostics = compiled(state)
        _block((state, diagnostics))
        report["run_once_s"] = time.perf_counter() - run_t0
        print(f"[precompile] run_once done in {report['run_once_s']:.6f}s", flush=True)
    else:
        report["run_once_s"] = None
    return state, report


def _profile_static_subsystem(state, static, host_context, *, sample_planes: int, repeats: int) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    arrays = static.static_arrays
    prefactors = static.static_prefactors
    f = state.f
    phi = state.phi
    apar = state.apar
    bpar = state.bpar
    n_phi = int(f.shape[0])
    sample_planes = max(1, min(int(sample_planes), n_phi))
    f_sample = f[:sample_planes]
    phi_sample = phi[:sample_planes]
    apar_sample = apar[:sample_planes]
    bpar_sample = bpar[:sample_planes]

    gyro = host_context.run.gyrokinetic_system
    scheme = host_context.run.numerical_scheme
    with_bpar = bool(gyro.with_bpar)
    with_em_flutter = bool(gyro.with_em_flutter)
    with_nlin_polarization = bool(gyro.with_nlin_polarization)
    with_hyp_y = float(scheme.hyp_y) != 0.0
    with_hyp_xz = float(scheme.hyp_xz) != 0.0
    with_hyp_vp = float(scheme.hyp_vp) != 0.0
    with_buffer_diffusion = bool(np.any(np.asarray(arrays["prefac_buffer"])))

    def one_field_terms(phi_plane, apar_plane, bpar_plane):
        return prepare_field_terms(
            phi_plane,
            apar_plane,
            bpar_plane,
            arrays,
            prefactors,
            with_bpar=with_bpar,
            with_nlin_polarization=with_nlin_polarization,
        )

    field_terms_kernel = jax.jit(jax.vmap(one_field_terms, in_axes=(0, 0, 0)))

    def y_one_species(f_species):
        n_mesh, n_vp, n_mu = f_species.shape
        flat = jnp.reshape(f_species, (n_mesh, n_vp * n_mu))
        return y_first_hyper(
            flat,
            arrays["maps"],
            arrays["y_prefac"],
            with_hyp_y=with_hyp_y,
        )

    y_kernel = jax.jit(jax.vmap(jax.vmap(y_one_species, in_axes=0), in_axes=0))

    def vp_one_species(f_species):
        return vp_terms_all(
            f_species,
            prefactors["prefac_cd_vp"],
            prefactors["prefac_hyp_vp"],
            with_hyp_vp=with_hyp_vp,
        )

    vp_kernel = jax.jit(jax.vmap(jax.vmap(vp_one_species, in_axes=0), in_axes=0))

    def xz_one_mu(f_mu):
        return xz_distribution_stencils(
            f_mu,
            arrays["neighbor"],
            prefactors["prefac_cd_xz"],
            prefactors["prefac_hyp_xz"],
            arrays["prefac_buffer"][:, None],
            with_hyp_xz=with_hyp_xz,
            with_buffer_diffusion=with_buffer_diffusion,
        )

    xz_kernel = jax.jit(
        jax.vmap(
            jax.vmap(
                lambda f_species: jax.vmap(xz_one_mu, in_axes=2, out_axes=2)(f_species),
                in_axes=0,
            ),
            in_axes=0,
        )
    )

    def arakawa_one_species(f_species, species_params, phi_plane, apar_plane, bpar_plane, field_terms):
        mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
        if with_em_flutter:
            prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        else:
            prefac_flutter_xyz = jnp.asarray(0.0, dtype=f_species.dtype)
        vp_row = arrays["vp"][None, :]

        def mu_body(m_index):
            mu_value = arrays["mu"][m_index]
            zeta_base = (
                charge * phi_plane[:, None]
                - prefac_flutter_xyz * apar_plane[:, None] * vp_row
                + mass * field_terms["h2"][:, None]
            )
            if with_bpar:
                zeta_base = zeta_base + prefac_bpar * mu_value * bpar_plane[:, None]
            return arakawa(zeta_base, f_species[:, :, m_index], arrays["neighbor"])

        return jax.vmap(mu_body)(jnp.arange(f_species.shape[2]))

    def arakawa_one_plane(f_plane, phi_plane, apar_plane, bpar_plane):
        field_terms = one_field_terms(phi_plane, apar_plane, bpar_plane)
        return jax.vmap(
            lambda f_species, species_params: arakawa_one_species(
                f_species,
                species_params,
                phi_plane,
                apar_plane,
                bpar_plane,
                field_terms,
            ),
            in_axes=(0, 0),
        )(f_plane, static.static_species_params)

    arakawa_kernel = jax.jit(jax.vmap(arakawa_one_plane, in_axes=(0, 0, 0, 0)))

    def fused_xz_arakawa_one_species(f_species, species_params, phi_plane, apar_plane, bpar_plane, field_terms):
        mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
        if with_em_flutter:
            prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        else:
            prefac_flutter_xyz = jnp.asarray(0.0, dtype=f_species.dtype)
        vp_row = arrays["vp"][None, :]

        def mu_body(m_index):
            mu_value = arrays["mu"][m_index]
            zeta_base = (
                charge * phi_plane[:, None]
                - prefac_flutter_xyz * apar_plane[:, None] * vp_row
                + mass * field_terms["h2"][:, None]
            )
            if with_bpar:
                zeta_base = zeta_base + prefac_bpar * mu_value * bpar_plane[:, None]
            return xz_distribution_stencils_and_arakawa(
                zeta_base,
                f_species[:, :, m_index],
                arrays["neighbor"],
                prefactors["prefac_cd_xz"],
                prefactors["prefac_hyp_xz"],
                arrays["prefac_buffer"][:, None],
                with_hyp_xz=with_hyp_xz,
                with_buffer_diffusion=with_buffer_diffusion,
            )

        return jax.vmap(mu_body)(jnp.arange(f_species.shape[2]))

    def fused_xz_arakawa_one_plane(f_plane, phi_plane, apar_plane, bpar_plane):
        field_terms = one_field_terms(phi_plane, apar_plane, bpar_plane)
        return jax.vmap(
            lambda f_species, species_params: fused_xz_arakawa_one_species(
                f_species,
                species_params,
                phi_plane,
                apar_plane,
                bpar_plane,
                field_terms,
            ),
            in_axes=(0, 0),
        )(f_plane, static.static_species_params)

    fused_xz_arakawa_kernel = jax.jit(jax.vmap(fused_xz_arakawa_one_plane, in_axes=(0, 0, 0, 0)))

    report = {
        "schema": "genejax.profile.static_rhs_subsystem.v1",
        "note": (
            "Subsystem entries are diagnostic microprofiles on sampled phi planes. "
            "They materialize selected intermediate outputs and are not additive with full_static_rhs_jax."
        ),
        "n_phi": n_phi,
        "sample_planes": sample_planes,
        "sample_scale_to_full_phi": float(n_phi / sample_planes),
    }

    # Compile once before timed repeats.
    for value in (
        static_rhs(f, phi, apar, bpar, static),
        field_terms_kernel(phi_sample, apar_sample, bpar_sample),
        y_kernel(f_sample),
        vp_kernel(f_sample),
        xz_kernel(f_sample),
        arakawa_kernel(f_sample, phi_sample, apar_sample, bpar_sample),
        fused_xz_arakawa_kernel(f_sample, phi_sample, apar_sample, bpar_sample),
    ):
        _block(value)

    report["full_static_rhs_jax"] = _time_call(
        lambda: static_rhs(f, phi, apar, bpar, static),
        repeats=repeats,
    )
    for label, fn in (
        ("field_terms_sample", lambda: field_terms_kernel(phi_sample, apar_sample, bpar_sample)),
        ("distribution_y_map_sample", lambda: y_kernel(f_sample)),
        ("distribution_vp_terms_sample", lambda: vp_kernel(f_sample)),
        ("distribution_xz_stencils_sample", lambda: xz_kernel(f_sample)),
        ("arakawa_sample", lambda: arakawa_kernel(f_sample, phi_sample, apar_sample, bpar_sample)),
        (
            "fused_xz_stencils_arakawa_sample",
            lambda: fused_xz_arakawa_kernel(f_sample, phi_sample, apar_sample, bpar_sample),
        ),
    ):
        entry = _time_call(fn, repeats=repeats)
        entry["extrapolated_full_phi_mean_s"] = entry["mean_s"] * report["sample_scale_to_full_phi"]
        report[label] = entry
    return report


def _profile_full_step(state, static, solver_state, *, warmup: int) -> tuple[Any, dict[str, Any]]:
    """Profile one complete RK4 step with nested synchronous timings."""

    profiled_state = state
    for _ in range(int(warmup)):
        profiled_state, _ = _profile_full_step_once(profiled_state, static, solver_state, collect=False)
    return _profile_full_step_once(profiled_state, static, solver_state, collect=True)


def _profile_full_step_once(state, static, solver_state, *, collect: bool) -> tuple[Any, dict[str, Any]]:
    import jax.numpy as jnp

    report: dict[str, Any] = {
        "schema": "genejax.profile.full_step_nested.v1",
        "note": (
            "Synchronous diagnostic profile of one RK4 step. Timings are measured by "
            "blocking after each section, so they expose runtime hotspots but are not "
            "identical to fully fused/asynchronous production timing."
        ),
        "warm": bool(collect),
    }
    total_t0 = time.perf_counter()
    dt = static.config.dt
    nodes = (0.0, 0.5, 0.5, 1.0)
    weights = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
    initial = state
    accumulated = state
    previous_df = None
    collog = None

    setup_report: dict[str, Any] = {}
    if static.config.coll_type_id == 1:
        moments = _profile_timed("collision_moments_for_collog_s", lambda: collision_moments(initial.f, static), setup_report)
        collog = _profile_timed("coulomb_logarithm_s", lambda: coulomb_logarithm(moments, static), setup_report)
    report["pre_step"] = setup_report

    stages = []
    for stage_index, (node, weight) in enumerate(zip(nodes, weights, strict=True), start=1):
        stage_t0 = time.perf_counter()
        stage_report: dict[str, Any] = {
            "stage": stage_index,
            "rk_node": float(node),
            "rk_weight": float(weight),
        }
        if stage_index == 1:
            stage_state = initial
            stage_report["state_build_s"] = 0.0
        else:
            if previous_df is None:
                raise RuntimeError("RK4 previous stage derivative is missing")
            stage_state = _profile_timed(
                "state_build_s",
                lambda node=node: _jax_state_plus_df(
                    initial,
                    previous_df,
                    scale=jnp.asarray(node, dtype=jnp.float64) * dt,
                    time=initial.time + jnp.asarray(node, dtype=jnp.float64) * dt,
                    step_index=initial.step_index,
                ),
                stage_report,
            )

        field_in = _profile_timed("field_inputs_s", lambda: field_inputs(stage_state.f, static), stage_report)
        phi, apar, bpar, field_report = _profile_field_solve(stage_state, static, field_in, solver_state)
        stage_report["field_solve"] = field_report
        if stage_index != 1:
            stage_state = _profile_timed(
                "replace_stage_fields_s",
                lambda: stage_state._replace(phi=phi, apar=apar, bpar=bpar),
                stage_report,
            )

        static_df = _profile_timed(
            "static_rhs_s",
            lambda: static_rhs(stage_state.f, stage_state.phi, stage_state.apar, stage_state.bpar, static),
            stage_report,
        )
        collision_df = _profile_timed(
            "collision_rhs_s",
            lambda: collision_rhs(stage_state.f, collog, static),
            stage_report,
        )
        pre_dynamic_df = _profile_timed("pre_dynamic_add_s", lambda: static_df + collision_df, stage_report)
        lambda_ohm, b_ohm = _profile_timed(
            "ohms_inputs_s",
            lambda: ohms_inputs(stage_state.f, pre_dynamic_df, static),
            stage_report,
        )
        e_parallel, ohm_report = _profile_ohm_solve(static, lambda_ohm, b_ohm, solver_state)
        stage_report["ohms_solve"] = ohm_report
        dynamic_df = _profile_timed(
            "dynamic_rhs_s",
            lambda: dynamic_rhs(stage_state.f, e_parallel, static),
            stage_report,
        )
        rhs = _profile_timed("rhs_add_s", lambda: pre_dynamic_df + dynamic_df, stage_report)
        accumulated = _profile_timed(
            "rk_accumulate_s",
            lambda weight=weight: _jax_state_plus_df(
                accumulated,
                rhs,
                scale=jnp.asarray(weight, dtype=jnp.float64) * dt,
                time=initial.time,
                step_index=initial.step_index,
            ),
            stage_report,
        )
        previous_df = rhs
        stage_report["stage_total_s"] = time.perf_counter() - stage_t0
        stages.append(stage_report)

    report["stages"] = stages
    finished_input = _profile_timed(
        "finish_state_metadata_s",
        lambda: accumulated._replace(time=initial.time + dt, step_index=initial.step_index + 1),
        report,
    )
    final_inputs = _profile_timed("final_field_inputs_s", lambda: field_inputs(finished_input.f, static), report)
    final_phi, final_apar, final_bpar, final_report = _profile_field_solve(
        finished_input,
        static,
        final_inputs,
        solver_state,
    )
    report["final_field_solve"] = final_report
    finished = _profile_timed(
        "final_replace_fields_s",
        lambda: finished_input._replace(phi=final_phi, apar=final_apar, bpar=final_bpar),
        report,
    )
    report["total_s"] = time.perf_counter() - total_t0
    report["stage_total_sum_s"] = float(sum(stage["stage_total_s"] for stage in stages))
    report["field_solve_total_s"] = float(
        sum(stage["field_solve"]["total_s"] for stage in stages) + final_report["total_s"]
    )
    report["ohms_solve_total_s"] = float(sum(stage["ohms_solve"]["total_s"] for stage in stages))
    report["rhs_total_s"] = float(
        sum(
            stage["static_rhs_s"]
            + stage["collision_rhs_s"]
            + stage["pre_dynamic_add_s"]
            + stage["ohms_inputs_s"]
            + stage["dynamic_rhs_s"]
            + stage["rhs_add_s"]
            for stage in stages
        )
    )
    return finished, report


def _profile_field_solve(state, static, field_inputs, solver_state) -> tuple[Any, Any, Any, dict[str, Any]]:
    import jax
    import jax.numpy as jnp

    n_phi = int(state.f.shape[0])
    report: dict[str, Any] = {"n_phi": n_phi, "solver": solver_state.field_solver}
    total_t0 = time.perf_counter()
    if _profile_uses_matrix_free_solver(solver_state.field_solver, static):
        def assemble_plane_iterative(phi_index):
            qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels = (
                field_operator_hierarchies_for_stage(field_inputs, static, phi_index)
            )
            if static.config.with_bpar:
                bpar = field_inputs.b_bpar[phi_index]
            else:
                bpar = jnp.zeros_like(field_inputs.b_bpar[phi_index])
            return qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels, bpar

        assembled = _profile_timed(
            "assembly_s",
            lambda: jax.vmap(assemble_plane_iterative)(jnp.arange(n_phi, dtype=jnp.int32)),
            report,
        )
        qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels, bpar_planes = assembled
        phi_planes, qn_diag_report = _profile_timed(
            "quasineutrality_solve_s",
            lambda: _profile_map_matrix_free_solves(
                qn_coeffs,
                qn_rhs,
                qn_diag,
                static,
                solver_state,
                backend=solver_state.field_solver,
                level_operators=qn_levels,
            ),
            report,
        )
        apar_planes, amp_diag_report = _profile_timed(
            "ampere_solve_s",
            lambda: _profile_map_matrix_free_solves(
                amp_coeffs,
                amp_rhs,
                amp_diag,
                static,
                solver_state,
                backend=solver_state.field_solver,
                level_operators=amp_levels,
            ),
            report,
        )
        report["total_s"] = time.perf_counter() - total_t0
        report["quasineutrality_residual_norm"] = qn_diag_report.max_residual_norm
        report["ampere_residual_norm"] = amp_diag_report.max_residual_norm
        return phi_planes, apar_planes, bpar_planes, report

    def assemble_plane(phi_index):
        qn_data, qn_rhs, amp_data, amp_rhs = field_systems_for_stage(field_inputs, static, phi_index)
        if static.config.with_bpar:
            bpar = field_inputs.b_bpar[phi_index]
        else:
            bpar = jnp.zeros_like(field_inputs.b_bpar[phi_index])
        return qn_data, qn_rhs, amp_data, amp_rhs, bpar

    assembled = _profile_timed(
        "assembly_s",
        lambda: jax.vmap(assemble_plane)(jnp.arange(n_phi, dtype=jnp.int32)),
        report,
    )
    qn_data, qn_rhs, amp_data, amp_rhs, bpar_planes = assembled
    phi_planes, qn_diag = _profile_timed(
        "quasineutrality_solve_s",
        lambda: _profile_map_direct_solves(qn_data, qn_rhs, static),
        report,
    )
    apar_planes, amp_diag = _profile_timed(
        "ampere_solve_s",
        lambda: _profile_map_direct_solves(amp_data, amp_rhs, static),
        report,
    )
    report["total_s"] = time.perf_counter() - total_t0
    report["quasineutrality_residual_norm"] = qn_diag.max_residual_norm
    report["ampere_residual_norm"] = amp_diag.max_residual_norm
    return phi_planes, apar_planes, bpar_planes, report


def _profile_ohm_solve(static, lambda_ohm, b_ohm, solver_state) -> tuple[Any, dict[str, Any]]:
    import jax
    import jax.numpy as jnp

    n_phi = int(lambda_ohm.shape[0])
    report: dict[str, Any] = {"n_phi": n_phi, "solver": solver_state.ohms_law_backend}
    total_t0 = time.perf_counter()
    if _profile_uses_matrix_free_solver(solver_state.ohms_law_backend, static):
        coeffs, rhs, diag, levels = _profile_timed(
            "assembly_s",
            lambda: jax.vmap(
                lambda phi_index: ohm_operator_hierarchy_for_stage(lambda_ohm, b_ohm, static, phi_index)
            )(jnp.arange(n_phi, dtype=jnp.int32)),
            report,
        )
        epar, diag_report = _profile_timed(
            "solve_s",
            lambda: _profile_map_matrix_free_solves(
                coeffs,
                rhs,
                diag,
                static,
                solver_state,
                backend=solver_state.ohms_law_backend,
                level_operators=levels,
            ),
            report,
        )
        report["total_s"] = time.perf_counter() - total_t0
        report["residual_norm"] = diag_report.max_residual_norm
        return epar, report

    data, rhs = _profile_timed(
        "assembly_s",
        lambda: jax.vmap(lambda phi_index: ohm_system_for_stage(lambda_ohm, b_ohm, static, phi_index))(
            jnp.arange(n_phi, dtype=jnp.int32)
        ),
        report,
    )
    epar, diag = _profile_timed(
        "solve_s",
        lambda: _profile_map_direct_solves(data, rhs, static),
        report,
    )
    report["total_s"] = time.perf_counter() - total_t0
    report["residual_norm"] = diag.max_residual_norm
    return epar, report


def _profile_map_direct_solves(data, rhs, static):
    import jax

    def solve_one(items):
        plane_data, plane_rhs = items
        return solve_assembled_direct_arrays(plane_data, plane_rhs, static)

    return jax.lax.map(solve_one, (data, rhs))


def _profile_map_matrix_free_solves(coeffs, rhs, diag, static, solver_state, *, backend: str, level_operators=None):
    import jax

    def solve_one(items):
        if level_operators is None:
            plane_coeffs, plane_rhs, plane_diag = items
            plane_levels = None
        else:
            plane_coeffs, plane_rhs, plane_diag, plane_levels = items
        return solve_field_operator_gmg(
            plane_coeffs,
            plane_rhs,
            plane_diag,
            static,
            level_operators=plane_levels,
            tol=solver_state.iterative_tol,
            atol=solver_state.iterative_atol,
            maxiter=solver_state.iterative_maxiter,
        )

    if level_operators is None:
        return jax.lax.map(solve_one, (coeffs, rhs, diag))
    return jax.lax.map(solve_one, (coeffs, rhs, diag, level_operators))


def _profile_uses_matrix_free_solver(backend: str, static) -> bool:
    if backend == "jax_gmg":
        n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
        if n_levels == 1:
            return False
        return True
    return False


def _profile_timed(label: str, fn, report: dict[str, Any]):
    t0 = time.perf_counter()
    value = fn()
    _block(value)
    report[label] = time.perf_counter() - t0
    return value


def _jax_state_plus_df(state, df, *, scale, time, step_index):
    return state._replace(
        time=time,
        step_index=step_index,
        f=state.f + scale * df,
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr.tolist()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def _effective_solver_label(requested: str, static) -> str:
    if requested == "jax_gmg" and int(static.field_solver_arrays.get("gmg_n_levels", 1)) == 1:
        return "jax_direct_coarsest"
    return requested


def _solver_config_report(static) -> dict[str, Any]:
    levels = static.field_solver_arrays.get("gmg_hierarchy", ())
    return {
        "gmg_n_levels": int(static.field_solver_arrays.get("gmg_n_levels", 1)),
        "gmg_level_points": [int(level["n_points"]) for level in levels],
        "gmg_presweeps": int(static.field_solver_arrays.get("gmg_presweeps", 0)),
        "gmg_postsweeps": int(static.field_solver_arrays.get("gmg_postsweeps", 0)),
        "gmg_coarsest_solver": "jacobi",
        "gmg_coarsest_sweeps": int(static.field_solver_arrays.get("gmg_coarsest_sweeps", 0)),
    }


def _print_report(report: dict[str, Any]) -> None:
    print("JAX execution profile")
    print(f"shape: {tuple(report['shape'])}")
    print(
        "solvers: "
        f"field={report['solvers']['field_solver']} "
        f"ohms={report['solvers']['ohms_law_backend']}"
    )
    if "effective_solvers" in report:
        print(
            "effective: "
            f"field={report['effective_solvers']['field_solver']} "
            f"ohms={report['effective_solvers']['ohms_law_backend']}"
        )
    if "solver_config" in report:
        solver_config = report["solver_config"]
        print(
            "GMG config: "
            f"levels={solver_config['gmg_n_levels']} "
            f"points={solver_config['gmg_level_points']} "
            f"sweeps={solver_config['gmg_presweeps']}/{solver_config['gmg_postsweeps']} "
            f"coarsest={solver_config['gmg_coarsest_solver']}:{solver_config['gmg_coarsest_sweeps']}"
        )
    print(f"execution: {report.get('execution_mode', 'eager')}")
    if report.get("compile_s") is not None:
        print(f"compile: {report['compile_s']:.6f}s")
    print(f"setup: {report['setup_s']:.6f}s")
    print(f"warmup: {', '.join(f'{x:.6f}' for x in report['warmup_times_s'])}")
    print(
        "measured step: "
        f"mean={report['step_mean_s']:.6f}s "
        f"min={report['step_min_s']:.6f}s "
        f"max={report['step_max_s']:.6f}s"
    )
    print("\nStatic RHS subsystem")
    static = report["static_subsystem"]
    print(static["note"])
    print(f"sample planes: {static['sample_planes']} / {static['n_phi']}")
    print(f"full_static_rhs_jax mean: {static['full_static_rhs_jax']['mean_s']:.6f}s")
    for key in (
        "field_terms_sample",
        "distribution_y_map_sample",
        "distribution_vp_terms_sample",
        "distribution_xz_stencils_sample",
        "arakawa_sample",
        "fused_xz_stencils_arakawa_sample",
    ):
        item = static[key]
        print(
            f"{key:34s} sample_mean={item['mean_s']:.6f}s "
            f"full_phi_est={item['extrapolated_full_phi_mean_s']:.6f}s"
        )
    if "full_step_profile" in report:
        _print_full_step_profile(report["full_step_profile"])


def _print_full_step_profile(profile: dict[str, Any]) -> None:
    print("\nFull RK4 Step Profile")
    print(profile["note"])
    print(
        f"total={profile['total_s']:.6f}s "
        f"field_total={profile['field_solve_total_s']:.6f}s "
        f"ohms_total={profile['ohms_solve_total_s']:.6f}s "
        f"rhs_total={profile['rhs_total_s']:.6f}s"
    )
    pre = profile.get("pre_step", {})
    if pre:
        print("pre-step:")
        for key, value in pre.items():
            print(f"  {key}: {value:.6f}s")
    for stage in profile["stages"]:
        print(f"stage {stage['stage']} node={stage['rk_node']} weight={stage['rk_weight']}: total={stage['stage_total_s']:.6f}s")
        print(
            "  field: "
            f"total={stage['field_solve']['total_s']:.6f}s "
            f"assembly={stage['field_solve']['assembly_s']:.6f}s "
            f"qn_solve={stage['field_solve']['quasineutrality_solve_s']:.6f}s "
            f"amp_solve={stage['field_solve']['ampere_solve_s']:.6f}s"
        )
        print(
            "  rhs: "
            f"static={stage['static_rhs_s']:.6f}s "
            f"collision={stage['collision_rhs_s']:.6f}s "
            f"ohms_inputs={stage['ohms_inputs_s']:.6f}s "
            f"dynamic={stage['dynamic_rhs_s']:.6f}s"
        )
        print(
            "  ohms: "
            f"total={stage['ohms_solve']['total_s']:.6f}s "
            f"assembly={stage['ohms_solve']['assembly_s']:.6f}s "
            f"solve={stage['ohms_solve']['solve_s']:.6f}s"
        )
    final = profile["final_field_solve"]
    print(
        "final field: "
        f"total={final['total_s']:.6f}s "
        f"assembly={final['assembly_s']:.6f}s "
        f"qn_solve={final['quasineutrality_solve_s']:.6f}s "
        f"amp_solve={final['ampere_solve_s']:.6f}s"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("refactor/audit_ref/default/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument(
        "--restart",
        type=Path,
        required=True,
        help="Initial full restart file. Runtime profiling never constructs an implicit initial state.",
    )
    parser.add_argument("--n-levels", type=int, default=None, help="Override params_mesh.n_levels for GMG profiling.")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--execution-mode",
        choices=("compiled", "eager"),
        default="compiled",
        help="Use precompiled production execution by default. 'eager' is diagnostic-only.",
    )
    parser.add_argument(
        "--field-solver",
        choices=("jax_direct", "jax_gmg"),
        default="jax_direct",
        help="Field solver backend used by the JAX runtime profile.",
    )
    parser.add_argument(
        "--ohms-law-backend",
        choices=("jax_direct", "jax_gmg"),
        default=None,
        help="Ohm-law solver backend. Defaults to --field-solver.",
    )
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-presweeps", type=int, default=None)
    parser.add_argument("--gmg-postsweeps", type=int, default=None)
    parser.add_argument("--gmg-coarsest-sweeps", type=int, default=None)
    parser.add_argument("--static-repeats", type=int, default=3)
    parser.add_argument("--static-sample-planes", type=int, default=2)
    parser.add_argument("--full-profile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--full-profile-warmup", type=int, default=1)
    parser.add_argument("--compile-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-cache-dir", type=Path, default=Path("refactor/.jax_compile_cache"))
    parser.add_argument("--persistent-cache-min-compile-time-s", type=float, default=0.0)
    parser.add_argument("--persistent-cache-min-entry-size-bytes", type=int, default=0)
    parser.add_argument("--precompile-only", action="store_true")
    parser.add_argument("--precompile-steps", type=int, default=1)
    parser.add_argument("--precompile-run-once", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("[setup] configuring JAX...", flush=True)
    jax_report = _configure_jax_runtime(args)
    print(f"[setup] devices: {', '.join(jax_report['devices'])}", flush=True)
    if jax_report["cache_dir"] is not None:
        print(f"[setup] compilation cache: {jax_report['cache_dir']}", flush=True)
    print("[setup] building host and JAX static context...", flush=True)
    t0 = time.perf_counter()
    context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
    )
    if args.n_levels is not None:
        if int(args.n_levels) < 1:
            raise ValueError(f"--n-levels must be >= 1, got {args.n_levels}")
        context = replace(
            context,
            run=replace(context.run, mesh=replace(context.run.mesh, n_levels=int(args.n_levels))),
        )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    _override_gmg_sweeps(static, args)
    print(f"[setup] reading initial state from restart: {args.restart}", flush=True)
    state = to_jax_state(read_restart_h5(args.restart), context)
    ohms_law_backend = args.field_solver if args.ohms_law_backend is None else args.ohms_law_backend
    solver = make_solver_state(
        field_solver=args.field_solver,
        ohms_law_backend=ohms_law_backend,
        iterative_tol=args.iterative_tol,
        iterative_atol=args.iterative_atol,
        iterative_maxiter=args.iterative_maxiter,
    )
    _block(state)
    setup_s = time.perf_counter() - t0
    print(f"[setup] done in {setup_s:.6f}s", flush=True)

    if args.precompile_only:
        state, precompile_report = _precompile_production_step(
            state,
            static,
            solver,
            n_steps=int(args.precompile_steps),
            run_once=bool(args.precompile_run_once),
        )
        report = {
            "schema": "genejax.profile.jax_execution_runtime.precompile_only.v1",
            "params": args.params,
            "mesh": args.mesh,
            "equilibrium": args.equilibrium,
            "restart": args.restart,
            "jax": jax_report,
            "shape": tuple(int(x) for x in state.f.shape),
            "setup_s": setup_s,
            "precompile": precompile_report,
        }
        print("JAX execution precompile")
        print(f"shape: {tuple(report['shape'])}")
        print(f"cache_dir: {jax_report['cache_dir']}")
        print(f"setup: {setup_s:.6f}s")
        if precompile_report["lower_s"] is not None:
            print(f"lower: {precompile_report['lower_s']:.6f}s")
        print(f"compile: {precompile_report['compile_s']:.6f}s")
        if precompile_report["run_once_s"] is not None:
            print(f"run_once: {precompile_report['run_once_s']:.6f}s")
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(_json_value(report), indent=2) + "\n", encoding="utf-8")
            print(f"\nwrote {args.output}")
        return 0

    if args.execution_mode == "compiled":
        print("[compile] compiling one-step production runner...", flush=True)
        compile_t0 = time.perf_counter()
        compiled_step = compile_production_runner(
            state,
            static,
            solver_state=solver,
            n_steps=1,
            donate_state=True,
        )
        compile_s = time.perf_counter() - compile_t0
        print(f"[compile] done in {compile_s:.6f}s", flush=True)
    else:
        print("[warning] using eager rk4_step timing; this is diagnostic-only and includes JAX dispatch noise.", flush=True)
        compiled_step = None
        compile_s = None

    warmup_times = []
    for _ in range(int(args.warmup_steps)):
        print(f"[warmup] step {len(warmup_times) + 1}/{int(args.warmup_steps)}...", flush=True)
        t0 = time.perf_counter()
        if compiled_step is None:
            state, _ = rk4_step(state, static, solver)
        else:
            state, _ = compiled_step(state)
        _block(state)
        warmup_times.append(time.perf_counter() - t0)
        print(f"[warmup] step {len(warmup_times)} done in {warmup_times[-1]:.6f}s", flush=True)

    step_times = []
    for _ in range(int(args.steps)):
        print(f"[measure] step {len(step_times) + 1}/{int(args.steps)}...", flush=True)
        t0 = time.perf_counter()
        if compiled_step is None:
            state, _ = rk4_step(state, static, solver)
        else:
            state, _ = compiled_step(state)
        _block(state)
        step_times.append(time.perf_counter() - t0)
        print(f"[measure] step {len(step_times)} done in {step_times[-1]:.6f}s", flush=True)

    full_step_profile = None
    if args.full_profile:
        print("[full-profile] running synchronous nested one-step profile...", flush=True)
        state, full_step_profile = _profile_full_step(
            state,
            static,
            solver,
            warmup=int(args.full_profile_warmup),
        )
        print(f"[full-profile] done in {full_step_profile['total_s']:.6f}s", flush=True)

    report = {
        "schema": "genejax.profile.jax_execution_runtime.v1",
        "params": args.params,
        "mesh": args.mesh,
        "equilibrium": args.equilibrium,
        "restart": args.restart,
        "n_levels_override": args.n_levels,
        "solvers": {
            "field_solver": args.field_solver,
            "ohms_law_backend": ohms_law_backend,
        },
        "effective_solvers": {
            "field_solver": _effective_solver_label(args.field_solver, static),
            "ohms_law_backend": _effective_solver_label(ohms_law_backend, static),
        },
        "solver_config": _solver_config_report(static),
        "jax": jax_report,
        "shape": tuple(int(x) for x in state.f.shape),
        "setup_s": setup_s,
        "execution_mode": args.execution_mode,
        "compile_s": compile_s,
        "warmup_times_s": warmup_times,
        "step_times_s": step_times,
        "step_mean_s": float(np.mean(step_times)),
        "step_min_s": float(np.min(step_times)),
        "step_max_s": float(np.max(step_times)),
        "static_subsystem": _profile_static_subsystem(
            state,
            static,
            context,
            sample_planes=args.static_sample_planes,
            repeats=args.static_repeats,
        ),
    }
    if full_step_profile is not None:
        report["full_step_profile"] = full_step_profile
    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_value(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


def _override_gmg_sweeps(static, args) -> None:
    if args.gmg_presweeps is not None:
        static.field_solver_arrays["gmg_presweeps"] = int(args.gmg_presweeps)
    if args.gmg_postsweeps is not None:
        static.field_solver_arrays["gmg_postsweeps"] = int(args.gmg_postsweeps)
    if args.gmg_coarsest_sweeps is not None:
        static.field_solver_arrays["gmg_coarsest_sweeps"] = int(args.gmg_coarsest_sweeps)


if __name__ == "__main__":
    raise SystemExit(main())
