from __future__ import annotations

import json
import os
import re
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
def test_jax_gmg_field_solver_mms(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    if os.environ.get("GENEJAX_RUN_FIELD_SOLVER_MMS_AUDIT") != "1":
        pytest.skip("set GENEJAX_RUN_FIELD_SOLVER_MMS_AUDIT=1 to run the iterative field solver MMS audit")

    case_name = "synthetic-periodic-field-operator"
    platform = os.environ.get("GENEJAX_FIELD_SOLVER_MMS_PLATFORM", "cuda")
    mesh_levels = int(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_MESH_LEVELS", "3"))
    grid_points = int(os.environ.get("GENEJAX_FIELD_SOLVER_MMS_GRID_POINTS", "32"))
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
    import sys
    from types import SimpleNamespace

    repo_root = sys.argv[1]
    _out_dir = sys.argv[2]
    mesh_levels = int(sys.argv[3])
    grid_points = int(sys.argv[4])
    batch_size = int(sys.argv[5])
    platform = sys.argv[6]

    sys.path.insert(0, repo_root + "/src")

    import jax
    import jax.numpy as jnp
    import numpy as np

    from genejax.numerics.gmg_linear_solves.jax import (
        _field_matvec_matrix_free_batched,
        build_operator_hierarchy_from_components,
        solve_field_operator_gmg_batched,
    )

    jax.config.update("jax_enable_x64", True)
    actual_backend = jax.default_backend()
    devices = jax.devices()
    observed = {actual_backend, *(getattr(device, "platform", "") for device in devices)}
    accepted = {platform}
    if platform in {"cuda", "rocm"}:
        accepted.add("gpu")
    if accepted.isdisjoint(observed):
        raise SystemExit(f"expected one of {sorted(accepted)!r}, got {sorted(observed)!r}")

    def make_periodic_level(n):
        point_ids = np.arange(n * n, dtype=np.int32).reshape(n, n)
        west = np.roll(point_ids, shift=1, axis=1).ravel() + 1
        east = np.roll(point_ids, shift=-1, axis=1).ravel() + 1
        south = np.roll(point_ids, shift=1, axis=0).ravel() + 1
        north = np.roll(point_ids, shift=-1, axis=0).ravel() + 1
        center = point_ids.ravel() + 1
        level = {
            "n_points": int(n * n),
            "fes": jnp.asarray(np.stack([west, east, south, north, center], axis=1), dtype=jnp.int32),
            "inner0": jnp.arange(n * n, dtype=jnp.int32),
            "boundary0": jnp.asarray([], dtype=jnp.int32),
            "ghost0": jnp.asarray([], dtype=jnp.int32),
            "indices": jnp.asarray([], dtype=jnp.int32),
            "ghost_positions": jnp.asarray([], dtype=jnp.int32),
            "n_boundary": 0,
            "boundary_types": jnp.asarray([], dtype=jnp.int32),
            "spacing": float(1.0 / n),
        }
        if n > 1:
            ii, jj = np.indices((n, n))
            fine_to_coarse = ((ii // 2) * (n // 2) + (jj // 2)).astype(np.int32).ravel()
            level.update(
                {
                    "coarse_n_points": int((n // 2) * (n // 2)),
                    "fine_to_coarse": jnp.asarray(fine_to_coarse, dtype=jnp.int32),
                    "restriction_weights": jnp.full((n * n,), 0.25, dtype=jnp.float64),
                }
            )
        return level

    level_sizes = [grid_points // (2 ** level_index) for level_index in range(mesh_levels)]
    if any(size < 2 for size in level_sizes):
        raise SystemExit(f"grid_points={grid_points} is too small for mesh_levels={mesh_levels}")
    levels = tuple(make_periodic_level(size) for size in level_sizes)
    field_solver_arrays = {
        "gmg_hierarchy": levels,
        "gmg_n_levels": int(mesh_levels),
        "gmg_presweeps": 4,
        "gmg_postsweeps": 4,
        "gmg_coarsest_sweeps": 8,
        "n_points": int(levels[0]["n_points"]),
        "fes": levels[0]["fes"],
        "inner0": levels[0]["inner0"],
        "boundary0": levels[0]["boundary0"],
        "ghost0": levels[0]["ghost0"],
        "indices": levels[0]["indices"],
        "ghost_positions": levels[0]["ghost_positions"],
    }
    static = SimpleNamespace(field_solver_arrays=field_solver_arrays)
    gmg_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
    if gmg_levels != mesh_levels:
        raise SystemExit(f"expected gmg_n_levels={mesh_levels}, got {gmg_levels}")

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays["gmg_n_levels"])
    co_levels = tuple(
        jnp.ones((int(levels[level_index]["n_points"]),), dtype=jnp.float64)
        for level_index in range(n_levels)
    )
    xi_levels = tuple(
        jnp.full((int(levels[level_index]["inner0"].shape[0]),), 0.85, dtype=jnp.float64)
        for level_index in range(n_levels)
    )
    lambda_levels = tuple(
        jnp.full((int(levels[level_index]["inner0"].shape[0]),), 0.35, dtype=jnp.float64)
        for level_index in range(n_levels)
    )
    level_operators = build_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static)
    coeffs_one = level_operators[0]["coeffs"]
    diag_one = level_operators[0]["diag"]
    batched_level_operators = tuple(
        {
            "coeffs": jnp.broadcast_to(level["coeffs"], (batch_size,) + level["coeffs"].shape),
            "diag": jnp.broadcast_to(level["diag"], (batch_size,) + level["diag"].shape),
        }
        for level in level_operators
    )

    arrays = static.field_solver_arrays
    n_points = int(arrays["n_points"])
    indices = jnp.arange(n_points, dtype=jnp.float64)
    exact_rows = []
    for batch_index in range(batch_size):
        scale = jnp.asarray(batch_index + 1, dtype=jnp.float64)
        values = (
            jnp.sin((0.011 + 0.001 * scale) * (indices + 1.0))
            + 0.25 * jnp.cos((0.037 + 0.002 * scale) * (indices + 1.0))
            + 0.03 * scale
        )
        if "ghost0" in arrays:
            ghost_targets = arrays["indices"][arrays["ghost_positions"]]
            values = values.at[arrays["ghost0"]].set(values[ghost_targets])
        exact_rows.append(values)
    x_exact = jnp.stack(exact_rows, axis=0)
    coeffs = jnp.broadcast_to(coeffs_one, (batch_size,) + coeffs_one.shape)
    diag = jnp.broadcast_to(diag_one, (batch_size,) + diag_one.shape)
    rhs = _field_matvec_matrix_free_batched(coeffs, x_exact, static)

    @jax.jit
    def solve():
        return solve_field_operator_gmg_batched(
            coeffs,
            rhs,
            diag,
            static,
            level_operators=batched_level_operators,
            x0=jnp.zeros_like(x_exact),
            tol=1.0e-10,
            atol=1.0e-12,
            maxiter=30,
            preconditioner_precision="fp32",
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
        "iterations": int(np.asarray(info["iterations"])),
        "maxiter": 30,
        "solution_relative_error": float(np.asarray(solution_relative_error)),
        "solution_relative_error_tol": 1.0e-6,
        "residual_relative_norm": float(np.asarray(residual_relative_norm)),
        "residual_relative_norm_tol": 1.0e-10,
    }
    print(json.dumps(summary, sort_keys=True))
    """
)
