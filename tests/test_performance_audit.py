from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from test_audit_suite import (  # noqa: E402
    CI_AUDIT_OUTPUT,
    EXTERNAL_AUDIT_OUTPUT,
    _emit_audit_summary,
    _first_complete_ref,
)


def test_jax_gmg_cpu_gpu_performance_audit(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    if os.environ.get("GENEJAX_RUN_PERFORMANCE_AUDIT") != "1":
        pytest.skip("set GENEJAX_RUN_PERFORMANCE_AUDIT=1 to run the performance audit")

    ref = _first_complete_ref(
        *([EXTERNAL_AUDIT_OUTPUT] if EXTERNAL_AUDIT_OUTPUT is not None else []),
        CI_AUDIT_OUTPUT,
        required=("mesh.nc", "TCV-X21.nc", "params_in.txt", "part_1/checkpoint_1.nc"),
    )
    mesh_levels = int(os.environ.get("GENEJAX_PERFORMANCE_AUDIT_MESH_LEVELS", "5"))
    if mesh_levels <= 1:
        raise ValueError("GENEJAX_PERFORMANCE_AUDIT_MESH_LEVELS must be greater than 1 for JAX GMG")

    gpu_platform = os.environ.get("GENEJAX_PERFORMANCE_AUDIT_GPU_PLATFORM", "cuda")
    cpu = _run_backend("cpu", ref, tmp_path / "cpu", mesh_levels)
    gpu = _run_backend(gpu_platform, ref, tmp_path / "gpu", mesh_levels)

    comparisons = _compare_results(cpu["output_path"], gpu["output_path"])
    speedup = float(cpu["run_s"]) / float(gpu["run_s"]) if float(gpu["run_s"]) > 0.0 else float("inf")
    _emit_audit_summary(
        request,
        "JAX GMG performance audit",
        _performance_summary(ref, mesh_levels, gpu_platform, cpu, gpu, speedup, comparisons),
    )

    failures = [name for name, stats in comparisons.items() if not stats["allclose"]]
    assert not failures, _failure_summary(comparisons)
    assert float(cpu["run_s"]) > 0.0
    assert float(gpu["run_s"]) > 0.0


def _run_backend(backend: str, ref: Path, out_dir: Path, mesh_levels: int) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "JAX_PLATFORMS": backend,
            "JAX_ENABLE_X64": os.environ.get("JAX_ENABLE_X64", "1"),
            "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "false"),
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _BACKEND_RUNNER,
            str(ROOT),
            backend,
            str(ref),
            str(out_dir),
            str(mesh_levels),
        ],
        cwd=ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"{backend} performance audit subprocess failed with exit code {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            summary = json.loads(line)
            summary["output_path"] = Path(summary["output_path"])
            return summary
    raise AssertionError(f"{backend} performance audit subprocess did not emit JSON summary\n{result.stdout}")


def _compare_results(cpu_path: Path, gpu_path: Path) -> dict[str, dict[str, Any]]:
    atol = float(os.environ.get("GENEJAX_PERFORMANCE_AUDIT_ATOL", "1e-8"))
    rtol = float(os.environ.get("GENEJAX_PERFORMANCE_AUDIT_RTOL", "1e-8"))
    with np.load(cpu_path) as cpu, np.load(gpu_path) as gpu:
        return {
            name: _array_close_stats(gpu[name], cpu[name], atol=atol, rtol=rtol)
            for name in ("f", "phi", "apar", "bpar")
        }


def _array_close_stats(actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> dict[str, Any]:
    if actual.shape != expected.shape:
        return {
            "shape_match": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "allclose": False,
            "atol": float(atol),
            "rtol": float(rtol),
        }
    diff = np.abs(actual - expected)
    denom = np.maximum(np.abs(expected), 1.0e-300)
    return {
        "shape_match": True,
        "shape": list(actual.shape),
        "allclose": bool(np.allclose(actual, expected, atol=atol, rtol=rtol)),
        "atol": float(atol),
        "rtol": float(rtol),
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "max_rel": float(np.max(diff / denom)) if diff.size else 0.0,
    }


def _performance_summary(
    ref: Path,
    mesh_levels: int,
    gpu_platform: str,
    cpu: dict[str, Any],
    gpu: dict[str, Any],
    speedup: float,
    comparisons: dict[str, dict[str, Any]],
) -> list[str]:
    lines = [
        f"reference={ref}",
        f"solver=jax_gmg mesh_levels={mesh_levels} steps=1 host_setup=parallax-numpy",
        f"requested_gpu_platform={gpu_platform}",
        f"cpu backend={cpu['jax_backend']} device={cpu['device']} compile+warmup_s={cpu['warmup_s']:.3f} run_s={cpu['run_s']:.3f}",
        f"gpu backend={gpu['jax_backend']} device={gpu['device']} compile+warmup_s={gpu['warmup_s']:.3f} run_s={gpu['run_s']:.3f}",
        f"gpu_speedup_vs_cpu={speedup:.3f}",
        f"cpu residuals final={cpu['final_field_max_rel']:.3e} stage={cpu['stage_field_max_rel']:.3e} ohm={cpu['stage_ohm_max_rel']:.3e}",
        f"gpu residuals final={gpu['final_field_max_rel']:.3e} stage={gpu['stage_field_max_rel']:.3e} ohm={gpu['stage_ohm_max_rel']:.3e}",
    ]
    for name, stats in comparisons.items():
        lines.append(
            f"{name}: shape={tuple(stats.get('shape', ()))}, allclose={stats.get('allclose')}, "
            f"max_abs={stats.get('max_abs', float('nan')):.3e}, "
            f"max_rel={stats.get('max_rel', float('nan')):.3e}, "
            f"atol={stats.get('atol'):.1e}, rtol={stats.get('rtol'):.1e}"
        )
    return lines


def _failure_summary(comparisons: dict[str, dict[str, Any]]) -> str:
    rows = []
    for name, stats in comparisons.items():
        if stats["allclose"]:
            continue
        rows.append(
            f"{name}: max_abs={stats.get('max_abs'):.3e}, "
            f"max_rel={stats.get('max_rel'):.3e}, "
            f"shape={stats.get('shape')}, atol={stats.get('atol')}, rtol={stats.get('rtol')}"
        )
    return "JAX GMG CPU/CUDA performance audit agreement failed:\n" + "\n".join(rows)


_BACKEND_RUNNER = textwrap.dedent(
    r"""
    from __future__ import annotations

    import json
    import re
    import sys
    import time
    from pathlib import Path

    repo_root = Path(sys.argv[1])
    backend = sys.argv[2]
    ref = Path(sys.argv[3])
    out_dir = Path(sys.argv[4])
    mesh_levels = int(sys.argv[5])

    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "tests"))

    import jax
    import numpy as np

    from refactor.execution.jax.integrator import compile_production_runner, make_solver_state
    from refactor.runtime.adapters.jax_execution import build_jax_static_context, to_jax_state
    from test_audit_suite import _load_genex_checkpoint_state

    jax.config.update("jax_enable_x64", True)
    actual_backend = jax.default_backend()
    devices = jax.devices()
    observed = {actual_backend, *(getattr(device, "platform", "") for device in devices)}
    accepted = {backend}
    if backend in {"cuda", "rocm"}:
        accepted.add("gpu")
    if accepted.isdisjoint(observed):
        raise SystemExit(f"expected one of {sorted(accepted)!r}, got {sorted(observed)!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    params_override = out_dir / f"params_in_nlevels{mesh_levels}.txt"
    params_text = (ref / "params_in.txt").read_text()
    params_text, replacements = re.subn(
        r"n_levels\s*=\s*\d+",
        f"n_levels            = {mesh_levels}",
        params_text,
        count=1,
    )
    if replacements != 1:
        raise SystemExit("failed to override n_levels in params_in.txt")
    params_override.write_text(params_text)

    context, host_state = _load_genex_checkpoint_state(
        params_path=params_override,
        mesh_path=ref / "mesh.nc",
        equilibrium_path=ref / "TCV-X21.nc",
        checkpoint_path=ref / "part_1/checkpoint_1.nc",
        spline_backend="parallax-numpy",
        rk4_substeps=1,
    )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    gmg_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
    if gmg_levels != mesh_levels:
        raise SystemExit(f"expected gmg_n_levels={mesh_levels}, got {gmg_levels}")

    jax_state = to_jax_state(host_state, context)
    solver_state = make_solver_state(
        field_solver="jax_gmg",
        ohms_law_backend="jax_gmg",
        iterative_tol=1.0e-10,
        iterative_atol=1.0e-12,
        iterative_maxiter=15,
    )
    compiled = compile_production_runner(
        jax_state,
        static,
        solver_state=solver_state,
        n_steps=1,
        donate_state=False,
    )

    t0 = time.perf_counter()
    warm_state, warm_diagnostics = compiled(jax_state)
    jax.block_until_ready((warm_state.f, warm_state.phi, warm_state.apar, warm_state.bpar))
    warmup_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_state, diagnostics = compiled(jax_state)
    jax.block_until_ready((out_state.f, out_state.phi, out_state.apar, out_state.bpar))
    run_s = time.perf_counter() - t0

    output_path = out_dir / "result.npz"
    np.savez(
        output_path,
        f=np.asarray(out_state.f),
        phi=np.asarray(out_state.phi),
        apar=np.asarray(out_state.apar),
        bpar=np.asarray(out_state.bpar),
    )

    device = str(devices[0]) if devices else "none"
    summary = {
        "backend": backend,
        "jax_backend": actual_backend,
        "device": device,
        "mesh_levels": gmg_levels,
        "warmup_s": warmup_s,
        "run_s": run_s,
        "output_path": str(output_path),
        "final_field_max_rel": float(np.max(np.asarray(diagnostics.final_field_solve.max_relative_residual))),
        "stage_field_max_rel": float(np.max(np.asarray(diagnostics.stages.field_solve.max_relative_residual))),
        "stage_ohm_max_rel": float(np.max(np.asarray(diagnostics.stages.ohms_law.max_relative_residual))),
    }
    print(json.dumps(summary, sort_keys=True))
    """
)
