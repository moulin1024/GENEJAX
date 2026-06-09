from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
REGRESSION_TESTS_DIR = Path(__file__).resolve().parent
if str(REGRESSION_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(REGRESSION_TESTS_DIR))

from test_audit_suite import (  # noqa: E402
    _emit_audit_summary,
)


@pytest.mark.performance
def test_multigrid_field_solver_mms(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    if os.environ.get("GENEJAX_RUN_FIELD_SOLVER_MMS_AUDIT") != "1":
        pytest.skip("set GENEJAX_RUN_FIELD_SOLVER_MMS_AUDIT=1 to run the iterative field solver MMS audit")

    case_name = "annulus-weighted-poisson"
    platform = os.environ.get("GENEJAX_FIELD_SOLVER_MMS_PLATFORM", "cuda")
    mesh_levels = int(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_MESH_LEVELS", "3"))
    grid_points = int(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_GRID_POINTS", "64"))
    batch_size = int(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_BATCH_SIZE", "2"))
    if mesh_levels <= 1:
        raise ValueError("GENEJAX_FIELD_SOLVER_MMS_MESH_LEVELS must be greater than 1")
    if grid_points <= 0 or grid_points % (2 ** (mesh_levels - 1)) != 0:
        raise ValueError("GENEJAX_FIELD_SOLVER_MMS_GRID_POINTS must be divisible by 2**(mesh_levels - 1)")
    if batch_size <= 0:
        raise ValueError("GENEJAX_FIELD_SOLVER_MMS_BATCH_SIZE must be positive")

    report = _run_mms_backend(platform, tmp_path / "mms", mesh_levels, grid_points, batch_size)
    _emit_audit_summary(
        request,
        "JAX GMG field solver MMS audit",
        _mms_summary(case_name, report),
    )

    assert report["solution_relative_error"] <= report["solution_relative_error_tol"]
    assert report["residual_relative_norm"] <= report["residual_relative_norm_tol"]
    assert report["iterations"] <= report["maxiter"]


def _run_mms_backend(
    platform: str,
    out_dir: Path,
    mesh_levels: int,
    grid_points: int,
    batch_size: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "JAX_PLATFORMS": platform,
            "JAX_ENABLE_X64": os.environ.get("JAX_ENABLE_X64", "1"),
            "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "false"),
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _MMS_RUNNER,
            str(ROOT),
            str(out_dir),
            str(mesh_levels),
            str(grid_points),
            str(batch_size),
            str(platform),
        ],
        cwd=ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"{platform} field solver MMS subprocess failed with exit code {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise AssertionError(f"{platform} field solver MMS subprocess did not emit JSON summary\n{result.stdout}")


def _mms_summary(case_name: str, report: dict[str, Any]) -> list[str]:
    return [
        f"case={case_name}",
        f"backend={report['jax_backend']} device={report['device']}",
        f"mesh_levels={report['mesh_levels']} grid_points={report['grid_points']} batch_size={report['batch_size']}",
        f"level_active_points={report['level_active_points']}",
        f"level_inner_points={report['level_inner_points']}",
        f"iterations={report['iterations']} maxiter={report['maxiter']}",
        f"solution_relative_error={report['solution_relative_error']:.3e} "
        f"tol={report['solution_relative_error_tol']:.3e}",
        f"residual_relative_norm={report['residual_relative_norm']:.3e} "
        f"tol={report['residual_relative_norm_tol']:.3e}",
    ]


_MMS_RUNNER = textwrap.dedent(
    r"""
    from __future__ import annotations

    import json
    import os
    import sys
    from types import SimpleNamespace

    repo_root = sys.argv[1]
    _out_dir = sys.argv[2]
    mesh_levels = int(sys.argv[3])
    grid_points = int(sys.argv[4])
    batch_size = int(sys.argv[5])
    platform = sys.argv[6]

    sys.path.insert(0, repo_root)
    sys.path.insert(0, repo_root + "/src")

    import jax
    import jax.numpy as jnp
    import numpy as np

    from genejax.numerics.gmg_linear_solves.jax import _field_matvec_matrix_free_batched, solve_field_operator_gmg_batched
    from genejax.workflows.jax_runtime.field_cache import _attach_structured_gmg_metadata, _jaxify_gmg_hierarchy
    from tools import annulus_weighted_poisson_compare as annulus

    jax.config.update("jax_enable_x64", True)
    actual_backend = jax.default_backend()
    devices = jax.devices()
    observed = {actual_backend, *(getattr(device, "platform", "") for device in devices)}
    accepted = {platform}
    if platform in {"cuda", "rocm"}:
        accepted.add("gpu")
    if accepted.isdisjoint(observed):
        raise SystemExit(f"expected one of {sorted(accepted)!r}, got {sorted(observed)!r}")

    args = SimpleNamespace(
        n=grid_points,
        levels=mesh_levels,
        inner_radius=float(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_INNER_RADIUS", "0.22")),
        outer_radius=float(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_OUTER_RADIUS", "0.45")),
        alpha=float(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_ALPHA", "0.0")),
        weight_amplitude=float(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_WEIGHT_AMPLITUDE", "0.5")),
        rtol=float(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_RTOL", "1.0e-8")),
        atol=float(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_ATOL", "1.0e-12")),
        maxiter=int(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_MAXITER", "80")),
        presweeps=int(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_PRESWEEPS", "4")),
        postsweeps=int(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_POSTSWEEPS", "4")),
        coarse_sweeps=int(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_COARSE_SWEEPS", "20")),
        warmup=0,
        repeats=1,
    )

    host_levels = annulus.build_annulus_hierarchy(args)
    _attach_structured_gmg_metadata(host_levels)
    levels = _jaxify_gmg_hierarchy(tuple(host_levels), jnp)
    static = annulus.make_static(levels, args, jnp)
    gmg_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
    if gmg_levels != mesh_levels:
        raise SystemExit(f"expected gmg_n_levels={mesh_levels}, got {gmg_levels}")

    operators = annulus.build_jax_operators(host_levels, levels, static, args, jnp)
    batched_level_operators = tuple(
        {
            "coeffs": jnp.broadcast_to(level["coeffs"], (batch_size,) + level["coeffs"].shape),
            "diag": jnp.broadcast_to(level["diag"], (batch_size,) + level["diag"].shape),
        }
        for level in operators
    )

    arrays = static.field_solver_arrays
    base_exact = jnp.asarray(annulus.manufactured_exact(host_levels[0], args), dtype=jnp.float64)
    exact_rows = []
    for batch_index in range(batch_size):
        scale = jnp.asarray(1.0 + 0.125 * batch_index, dtype=jnp.float64)
        exact_rows.append(scale * base_exact)
    x_exact = jnp.stack(exact_rows, axis=0)
    coeffs = batched_level_operators[0]["coeffs"]
    diag = batched_level_operators[0]["diag"]
    rhs = _field_matvec_matrix_free_batched(coeffs, x_exact, static)
    x0 = jnp.zeros_like(x_exact).at[:, levels[0]["boundary0"]].set(
        x_exact[:, levels[0]["boundary0"]],
        unique_indices=True,
    )

    @jax.jit
    def solve():
        return solve_field_operator_gmg_batched(
            coeffs,
            rhs,
            diag,
            static,
            level_operators=batched_level_operators,
            x0=x0,
            tol=float(args.rtol),
            atol=float(args.atol),
            maxiter=int(args.maxiter),
            preconditioner_precision="fp32",
            gmg_presweeps=int(args.presweeps),
            gmg_postsweeps=int(args.postsweeps),
            gmg_coarsest_sweeps=int(args.coarse_sweeps),
        )

    solution, info = solve()
    residual = _field_matvec_matrix_free_batched(coeffs, solution, static) - rhs
    inner0 = arrays["inner0"]
    solution_error = solution[:, inner0] - x_exact[:, inner0]
    solution_relative_error = jnp.linalg.norm(solution_error.ravel()) / jnp.linalg.norm(x_exact[:, inner0].ravel())
    residual_relative_norm = jnp.linalg.norm(residual[:, inner0].ravel()) / jnp.linalg.norm(rhs[:, inner0].ravel())
    jax.block_until_ready((solution_relative_error, residual_relative_norm, info["iterations"]))

    summary = {
        "jax_backend": actual_backend,
        "device": str(devices[0]) if devices else "none",
        "mesh_levels": gmg_levels,
        "grid_points": grid_points,
        "batch_size": batch_size,
        "inner_radius": float(args.inner_radius),
        "outer_radius": float(args.outer_radius),
        "weight_amplitude": float(args.weight_amplitude),
        "level_active_points": [int(level["n_points"]) for level in host_levels],
        "level_inner_points": [int(level["inner0"].shape[0]) for level in host_levels],
        "iterations": int(np.asarray(info["iterations"])),
        "maxiter": int(args.maxiter),
        "solution_relative_error": float(np.asarray(solution_relative_error)),
        "solution_relative_error_tol": 1.0e-6,
        "residual_relative_norm": float(np.asarray(residual_relative_norm)),
        "residual_relative_norm_tol": 5.0 * float(args.rtol),
    }
    print(json.dumps(summary, sort_keys=True))
    """
)
