"""Unit and GPU integration tests for the distributed HYPRE XLA FFI field solver."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.jax.hypre import (
    build_jitted_hypre_field_stage_runner,
    build_jitted_hypre_ohm_solve_runner,
    hypre_available,
    solve_field_operator_hypre,
)
from genejax.field_solver.equations.coefficients import build_field_equation_caches
from genejax.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.operators import field_matvec_batched
from genejax.field_solver.stage import (
    FieldInitialGuess,
    FieldSolvePolicy,
    solve_field_stage_direct,
)
from genejax.field_solver.validation.annulus_mms import (
    AnnulusMMSConfig,
    build_annulus_hierarchy,
    build_jax_operators,
    coefficient_values,
    manufactured_exact,
    run_annulus_mms,
)
from genejax.model.policies import ExecutionPolicies, HyprePolicy
from genejax.workflows.request import RunRequest

jax.config.update("jax_enable_x64", True)

_HAS_HYPRE = hypre_available()
_HAS_GPU = any(d.platform == "gpu" for d in jax.devices())


def test_hypre_policy_env_parsing_and_validation() -> None:
    defaults = HyprePolicy.from_env({})
    assert defaults == HyprePolicy()
    assert defaults.coarsen_type == 8
    assert defaults.interp_type == 6
    assert defaults.relax_type == 7
    assert defaults.relax_weight == pytest.approx(0.80)
    assert defaults.num_sweeps == 1
    assert defaults.gpu_aware_mpi is False

    custom = HyprePolicy.from_env(
        {
            "GENEJAX_HYPRE_ROOT": "/opt/hypre",
            "GENEJAX_MPI_ROOT": "/opt/mpi",
            "GENEJAX_HYPRE_COARSEN_TYPE": "10",
            "GENEJAX_HYPRE_RELAX_TYPE": "18",
            "GENEJAX_HYPRE_RELAX_WEIGHT": "0.75",
            "GENEJAX_HYPRE_NUM_SWEEPS": "2",
            "GENEJAX_HYPRE_KRYLOV": "bicgstab",
            "GENEJAX_HYPRE_AMG_REUSE_MAX_STEPS": "25",
            "GENEJAX_HYPRE_GPU_AWARE_MPI": "true",
            "GENEJAX_HYPRE_UMPIRE_POOL_MB": "512",
            "GENEJAX_HYPRE_TOL_SAFETY_FACTOR": "0.6",
            "GENEJAX_HYPRE_WORKER_MODE": "direct",
        }
    )
    assert custom.hypre_root == "/opt/hypre"
    assert custom.mpi_root == "/opt/mpi"
    assert custom.coarsen_type == 10
    assert custom.relax_type == 18
    assert custom.num_sweeps == 2
    assert custom.krylov == "bicgstab"
    assert custom.amg_reuse_max_steps == 25
    assert custom.gpu_aware_mpi is True
    assert custom.umpire_pool_mb == 512
    assert custom.worker_mode == "direct"

    with pytest.raises(ValueError, match="auto, pcg, or bicgstab"):
        HyprePolicy.from_env({"GENEJAX_HYPRE_KRYLOV": "gmres"})
    with pytest.raises(ValueError, match="auto, direct, or ipc"):
        HyprePolicy.from_env({"GENEJAX_HYPRE_WORKER_MODE": "invalid"})
    with pytest.raises(ValueError, match="positive"):
        HyprePolicy.from_env({"GENEJAX_HYPRE_NUM_SWEEPS": "0"})
    with pytest.raises(ValueError, match="at least 16"):
        HyprePolicy.from_env({"GENEJAX_HYPRE_UMPIRE_POOL_MB": "8"})

    bundle = ExecutionPolicies.from_env({"GENEJAX_HYPRE_NUM_SWEEPS": "2"})
    assert bundle.hypre.num_sweeps == 2
    assert bundle.to_dict()["hypre"]["num_sweeps"] == 2


def test_run_request_accepts_hypre_for_ferk4_and_lsrk54(tmp_path: Path) -> None:
    from phi_distributed_case import write_phi_case

    params = write_phi_case(tmp_path, n_phi=4, n_vp=4, n_mu=4)
    for scheme, mem, rz_p in (
        ("ferk4", "minimum", 1),
        ("ferk4", "minimum", 2),
        ("fe-lsrk54", "minimum", 1),
    ):
        req = RunRequest.from_paths(
            params,
            field_solver="hypre",
            sharding="phi_species",
            distributed_backend="jax",
            jax_mode="single_host",
            phi_partitions=2,
            species_partitions=2 if rz_p == 1 else 1,
            rz_partitions=rz_p,
            time_stepping_scheme=scheme,
            memory_mode=mem,
        )
        assert req.field_solver == "hypre"
    with pytest.raises(ValueError, match="direct|hypre"):
        RunRequest.from_paths(params, field_solver="gmg")


@pytest.mark.skipif(not _HAS_HYPRE, reason="HYPRE installation not available")
def test_hypre_annulus_mms_report_passes() -> None:
    report = run_annulus_mms(AnnulusMMSConfig(n=32, levels=1, batch_size=2, rtol=1.0e-10, atol=1.0e-14))
    assert report["ok"], report
    assert report["policy"]["solver"] == "hypre"
    assert report["solution_relative_error"] <= 1.0e-8
    assert report["residual_relative_norm"] <= 5.0e-10


@pytest.mark.skipif(not _HAS_HYPRE, reason="HYPRE installation not available")
def test_hypre_annulus_mms_general_solver() -> None:
    cfg = AnnulusMMSConfig(n=32, levels=1, batch_size=2, rtol=1.0e-10, atol=1.0e-14)
    host_levels = build_annulus_hierarchy(cfg)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    static = make_static_from_levels(levels, jnp)
    ops = build_jax_operators(host_levels, static, cfg, jnp)
    base_exact = jnp.asarray(manufactured_exact(host_levels[0], cfg), dtype=jnp.float64)
    x_exact = jnp.stack([(1.0 + 0.125 * i) * base_exact for i in range(cfg.batch_size)], axis=0)
    coeffs = jnp.broadcast_to(ops[0]["coeffs"], (cfg.batch_size,) + ops[0]["coeffs"].shape)
    rhs = field_matvec_batched(coeffs, x_exact, static)

    h0 = host_levels[0]
    co0 = jnp.asarray(coefficient_values(h0, cfg), dtype=jnp.float64)
    co_b = jnp.broadcast_to(co0[None, :], (cfg.batch_size, int(h0["n_points"])))
    xi0 = jnp.ones((len(h0["inner0"]),), dtype=jnp.float64)
    lam_b = jnp.full((cfg.batch_size, len(h0["inner0"])), float(cfg.alpha), dtype=jnp.float64)

    sol, info = solve_field_operator_hypre(co_b, xi0, lam_b, rhs, static, tol=1.0e-10, atol=1.0e-14)
    jax.block_until_ready(sol)

    inner0 = static.field_solver_arrays["inner0"]
    rel_err = float(
        jnp.linalg.norm((sol[:, inner0] - x_exact[:, inner0]).ravel())
        / jnp.linalg.norm(x_exact[:, inner0].ravel())
    )
    res = field_matvec_batched(coeffs, sol, static) - rhs
    rel_res = float(jnp.linalg.norm(res[:, inner0].ravel()) / jnp.linalg.norm(rhs[:, inner0].ravel()))
    assert float(info["max_relative_residual"]) <= 1.0e-10
    assert rel_res <= 1.0e-10
    assert rel_err <= 1.0e-8


@pytest.mark.skipif(not _HAS_HYPRE, reason="HYPRE installation not available")
def test_hypre_maxwell_and_ohm_match_direct_with_target_and_amg_reuse() -> None:
    cfg = AnnulusMMSConfig(n=24, levels=1, batch_size=3, rtol=1.0e-10, atol=1.0e-14)
    host_levels = build_annulus_hierarchy(cfg)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    static = make_static_from_levels(levels, jnp)
    n_pts = int(host_levels[0]["n_points"])
    inner0 = np.asarray(host_levels[0]["inner0"], dtype=np.int32)

    rng = np.random.default_rng(42)
    jacobian = 1.0 + 0.35 * np.asarray(coefficient_values(host_levels[0], cfg), dtype=np.float64)
    not_in_target = np.ones((n_pts,), dtype=np.float64)
    # Mark a subset of inner points as target points (xi == 0, lambda == 1).
    not_in_target[inner0[::25]] = 0.0
    caches = build_field_equation_caches(jacobian, not_in_target, static, rho_over_l=0.02)

    policy = FieldSolvePolicy(tol=1.0e-10, atol=1.0e-15, maxiter=100, bpar_mode="zero")
    hypre_maxwell = build_jitted_hypre_field_stage_runner(static, caches, policy)
    hypre_ohm = build_jitted_hypre_ohm_solve_runner(static, caches, policy)

    # Zero-RHS fast path check.
    zeros = jnp.zeros((3, n_pts), dtype=jnp.float64)
    co_base = jnp.asarray(
        np.broadcast_to(1.2 + 0.2 * jacobian[None, :], (3, n_pts)), dtype=jnp.float64
    )
    z_out = hypre_maxwell(
        MaxwellFieldInputs(co_qn=co_base, b_qn=zeros, b_amps_law=zeros, b_bpar=zeros),
        static,
        caches,
    )
    assert np.all(np.asarray(z_out.phi) == 0.0)
    assert np.all(np.asarray(z_out.apar) == 0.0)
    assert float(z_out.diagnostics.quasineutrality.iterations) == 0.0

    # Three consecutive solves with dynamically perturbed co_qn & lambda_ohm
    # exercising in-place CSR updates and BoomerAMG reuse!
    guess_phi = zeros
    guess_apar = zeros
    guess_epar = zeros
    for step_idx in range(3):
        scale = 1.0 + 0.03 * step_idx
        co_qn = co_base * scale + 0.05 * jnp.asarray(rng.uniform(0.0, 1.0, size=(3, n_pts)))
        b_qn = jnp.asarray(rng.standard_normal((3, n_pts)), dtype=jnp.float64)
        b_amp = jnp.asarray(rng.standard_normal((3, n_pts)), dtype=jnp.float64)
        lam_ohm = jnp.asarray(
            np.where(not_in_target[None, :] == 1.0, 0.5 + 0.4 * scale + 0.1 * rng.uniform(size=(3, n_pts)), 1.0),
            dtype=jnp.float64,
        )
        b_ohm = jnp.asarray(rng.standard_normal((3, n_pts)), dtype=jnp.float64)

        m_in = MaxwellFieldInputs(co_qn=co_qn, b_qn=b_qn, b_amps_law=b_amp, b_bpar=zeros)
        o_in = OhmInputs(lambda_ohm=lam_ohm, b_ohm=b_ohm)
        ig = FieldInitialGuess(phi=guess_phi, apar=guess_apar, epar=guess_epar)

        h_m = hypre_maxwell(m_in, static, caches, initial_guess=ig)
        h_e, h_ed = hypre_ohm(o_in, initial_guess=guess_epar)
        d_out = solve_field_stage_direct(m_in, static, caches, ohm_inputs=o_in, bpar_mode="zero")

        for a, b in ((h_m.phi, d_out.phi), (h_m.apar, d_out.apar), (h_e, d_out.epar)):
            rel = float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))
            assert rel <= 1.0e-9, f"step={step_idx} rel={rel}"
        assert float(h_m.diagnostics.quasineutrality.max_relative_residual) <= 1.0e-10
        assert float(h_m.diagnostics.ampere.max_relative_residual) <= 1.0e-10
        assert float(h_ed.max_relative_residual) <= 1.0e-10

        guess_phi, guess_apar, guess_epar = h_m.phi, h_m.apar, h_e


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_HYPRE and _HAS_GPU), reason="Requires GPU and HYPRE")
def test_hypre_gpu_annulus_mms_large_batch() -> None:
    cfg = AnnulusMMSConfig(n=48, levels=1, batch_size=4, rtol=1.0e-10, atol=1.0e-14)
    host_levels = build_annulus_hierarchy(cfg)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    static = make_static_from_levels(levels, jnp)
    ops = build_jax_operators(host_levels, static, cfg, jnp)
    base_exact = jnp.asarray(manufactured_exact(host_levels[0], cfg), dtype=jnp.float64)
    x_exact = jnp.stack([(1.0 + 0.1 * i) * base_exact for i in range(cfg.batch_size)], axis=0)
    coeffs = jnp.broadcast_to(ops[0]["coeffs"], (cfg.batch_size,) + ops[0]["coeffs"].shape)
    rhs = field_matvec_batched(coeffs, x_exact, static)

    h0 = host_levels[0]
    co0 = jnp.asarray(coefficient_values(h0, cfg), dtype=jnp.float64)
    co_b = jnp.broadcast_to(co0[None, :], (cfg.batch_size, int(h0["n_points"])))
    xi0 = jnp.ones((len(h0["inner0"]),), dtype=jnp.float64)
    lam_b = jnp.full((cfg.batch_size, len(h0["inner0"])), float(cfg.alpha), dtype=jnp.float64)

    sol, info = solve_field_operator_hypre(co_b, xi0, lam_b, rhs, static, tol=1.0e-10, atol=1.0e-14)
    jax.block_until_ready(sol)
    inner0 = static.field_solver_arrays["inner0"]
    rel_err = float(
        jnp.linalg.norm((sol[:, inner0] - x_exact[:, inner0]).ravel())
        / jnp.linalg.norm(x_exact[:, inner0].ravel())
    )
    assert float(info["max_relative_residual"]) <= 1.0e-10
    assert rel_err <= 1.0e-9


def test_field_solver_runtime_registry_resolves_hypre() -> None:
    from genejax.field_solver.runtime import field_solver_for_model

    if not _HAS_HYPRE:
        pytest.skip("HYPRE installation not available")

    cfg = AnnulusMMSConfig(n=20, levels=1, batch_size=1, rtol=1.0e-10, atol=1.0e-14)
    host_levels = build_annulus_hierarchy(cfg)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    static = make_static_from_levels(levels, jnp)
    n_pts = int(host_levels[0]["n_points"])
    caches = build_field_equation_caches(
        np.ones((n_pts,), dtype=np.float64),
        np.ones((n_pts,), dtype=np.float64),
        static,
        rho_over_l=0.02,
    )
    fake_model = SimpleNamespace(
        field_static=static,
        field_caches=caches,
        policies={"field": {"solver": "hypre", "policy": FieldSolvePolicy(tol=1.0e-10, maxiter=50)}},
    )
    solver = field_solver_for_model(fake_model)
    assert callable(solver)


def test_import_genejax_does_not_eagerly_import_hypre_backend() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, genejax; assert 'genejax.backend.jax.hypre' not in sys.modules",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(not _HAS_HYPRE, reason="HYPRE installation not available")
def test_hypre_model_cache_releases_on_gc_without_leak() -> None:
    from genejax.backend.jax.hypre.runtime import _MODEL_CACHE, ensure_runtime_mode

    lib, mode = ensure_runtime_mode(HyprePolicy.from_env())
    use_gpu = 1 if mode == "gpu_direct" else 0
    gc.collect()
    before_cache = len(_MODEL_CACHE)
    before_direct = lib.genejax_hypre_direct_model_count(use_gpu) if mode != "gpu_ipc" else None

    def _make_and_run() -> None:
        cfg = AnnulusMMSConfig(n=20, levels=1, batch_size=1, rtol=1.0e-10, atol=1.0e-14)
        host_levels = build_annulus_hierarchy(cfg)
        static = make_static_from_levels(jaxify_hierarchy(tuple(host_levels), jnp), jnp)
        n_pts = int(host_levels[0]["n_points"])
        caches = build_field_equation_caches(
            np.ones((n_pts,), dtype=np.float64),
            np.ones((n_pts,), dtype=np.float64),
            static,
            rho_over_l=0.02,
        )
        runner = build_jitted_hypre_field_stage_runner(static, caches, FieldSolvePolicy())
        zeros = jnp.zeros((1, n_pts), dtype=jnp.float64)
        ones = jnp.ones((1, n_pts), dtype=jnp.float64)
        out = runner(MaxwellFieldInputs(ones, zeros, zeros, zeros), static, caches)
        jax.block_until_ready(out.phi)

    _make_and_run()
    gc.collect()
    assert len(_MODEL_CACHE) <= before_cache
    if before_direct is not None:
        assert lib.genejax_hypre_direct_model_count(use_gpu) <= before_direct
