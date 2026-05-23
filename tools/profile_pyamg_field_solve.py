#!/usr/bin/env python
"""Profile field-equation solves with PyAMG on assembled CSR systems."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refactor.execution.jax.operators import field_inputs  # noqa: E402
from refactor.execution.jax.stage import field_systems_for_stage  # noqa: E402
from refactor.runtime.adapters.jax_execution import build_jax_static_context, initialize_jax_state  # noqa: E402
from refactor.runtime.context import build_static_context_from_ref  # noqa: E402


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


def _timed(fn) -> tuple[Any, float]:
    t0 = time.perf_counter()
    value = fn()
    _block(value)
    return value, time.perf_counter() - t0


def _stats(values: list[float]) -> dict[str, Any]:
    return {
        "times_s": values,
        "mean_s": float(np.mean(values)),
        "min_s": float(np.min(values)),
        "max_s": float(np.max(values)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("refactor/audit_ref/default/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--n-levels", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--amg", choices=("smoothed_aggregation", "ruge_stuben"), default="smoothed_aggregation")
    parser.add_argument("--tol", type=float, default=1.0e-10)
    parser.add_argument("--maxiter", type=int, default=15)
    parser.add_argument("--restart", type=int, default=30)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    import jax
    import jax.numpy as jnp

    args = parse_args()
    jax.config.update("jax_enable_x64", True)

    setup_t0 = time.perf_counter()
    context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
    )
    if args.n_levels is not None:
        if int(args.n_levels) < 1:
            raise ValueError("--n-levels must be >= 1")
        context = replace(
            context,
            run=replace(context.run, mesh=replace(context.run.mesh, n_levels=int(args.n_levels))),
        )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    state = initialize_jax_state(context, static)
    _block(state)
    setup_s = time.perf_counter() - setup_t0

    inputs, field_inputs_s = _timed(lambda: field_inputs(state.f, static))
    indices = np.asarray(static.field_solver_arrays["indices"], dtype=np.int32)
    indptr = np.asarray(static.field_solver_arrays["indptr"], dtype=np.int32)
    shape = (int(static.field_solver_arrays["n_points"]), int(static.field_solver_arrays["n_points"]))

    assemble = lambda: _assemble_direct_fields(inputs, static, jnp)
    amp_cache: dict[str, Any] = {}
    for index in range(int(args.warmup)):
        print(f"[warmup] pyamg field solve {index + 1}/{int(args.warmup)}...", flush=True)
        assembled = assemble()
        host = _host_csr_batches(assembled, indices, indptr, shape)
        _solve_pyamg_batch(host["qn_matrices"], host["qn_rhs"], args, cache=None)
        _solve_pyamg_batch(host["amp_matrices"], host["amp_rhs"], args, cache=amp_cache)

    assembly_times: list[float] = []
    host_copy_times: list[float] = []
    qn_setup_times: list[float] = []
    qn_solve_times: list[float] = []
    amp_setup_times: list[float] = []
    amp_solve_times: list[float] = []
    total_times: list[float] = []
    qn_iterations: list[int] = []
    amp_iterations: list[int] = []
    last_qn = None
    last_amp = None

    for index in range(int(args.repeats)):
        print(f"[measure] pyamg field solve {index + 1}/{int(args.repeats)}...", flush=True)
        total_t0 = time.perf_counter()
        assembled, assembly_s = _timed(assemble)
        host, host_copy_s = _timed(lambda: _host_csr_batches(assembled, indices, indptr, shape))
        qn_result = _solve_pyamg_batch(host["qn_matrices"], host["qn_rhs"], args, cache=None)
        amp_result = _solve_pyamg_batch(host["amp_matrices"], host["amp_rhs"], args, cache=amp_cache)
        total_s = time.perf_counter() - total_t0

        assembly_times.append(assembly_s)
        host_copy_times.append(host_copy_s)
        qn_setup_times.append(qn_result["setup_s"])
        qn_solve_times.append(qn_result["solve_s"])
        amp_setup_times.append(amp_result["setup_s"])
        amp_solve_times.append(amp_result["solve_s"])
        total_times.append(total_s)
        qn_iterations.extend(qn_result["iterations"])
        amp_iterations.extend(amp_result["iterations"])
        last_qn = qn_result
        last_amp = amp_result
        print(
            f"[measure] assembly={assembly_s:.6f}s host={host_copy_s:.6f}s "
            f"qn_setup={qn_result['setup_s']:.6f}s qn_solve={qn_result['solve_s']:.6f}s "
            f"amp_setup={amp_result['setup_s']:.6f}s amp_solve={amp_result['solve_s']:.6f}s "
            f"total={total_s:.6f}s",
            flush=True,
        )

    report = {
        "schema": "genejax.profile.pyamg_field_solve.v1",
        "params": args.params,
        "mesh": args.mesh,
        "equilibrium": args.equilibrium,
        "backend": "pyamg",
        "amg": args.amg,
        "tol": float(args.tol),
        "maxiter": int(args.maxiter),
        "restart": int(args.restart),
        "shape": tuple(int(x) for x in state.f.shape),
        "n_phi": int(static.n_phi),
        "matrix_n": shape[0],
        "matrix_nnz": int(indices.size),
        "setup_s": setup_s,
        "field_inputs_s": field_inputs_s,
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "assembly": _stats(assembly_times),
        "host_copy": _stats(host_copy_times),
        "quasineutrality_setup": _stats(qn_setup_times),
        "quasineutrality_solve": _stats(qn_solve_times),
        "ampere_setup": _stats(amp_setup_times),
        "ampere_solve": _stats(amp_solve_times),
        "total": _stats(total_times),
        "quasineutrality_iterations_mean": float(np.mean(qn_iterations)),
        "ampere_iterations_mean": float(np.mean(amp_iterations)),
        "quasineutrality_residual_norm": max(last_qn["residual_norms"]),
        "quasineutrality_relative_residual": max(last_qn["relative_residuals"]),
        "ampere_residual_norm": max(last_amp["residual_norms"]),
        "ampere_relative_residual": max(last_amp["relative_residuals"]),
    }
    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_value(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


def _assemble_direct_fields(inputs, static, jnp):
    import jax

    n_phi = int(static.n_phi)

    def assemble_plane(phi_index):
        return field_systems_for_stage(inputs, static, phi_index)

    return jax.vmap(assemble_plane)(jnp.arange(n_phi, dtype=jnp.int32))


def _host_csr_batches(assembled, indices, indptr, shape):
    qn_data, qn_rhs, amp_data, amp_rhs = assembled
    qn_data = np.asarray(qn_data, dtype=np.float64)
    qn_rhs = np.asarray(qn_rhs, dtype=np.float64)
    amp_data = np.asarray(amp_data, dtype=np.float64)
    amp_rhs = np.asarray(amp_rhs, dtype=np.float64)
    return {
        "qn_matrices": [_csr_from_data(data, indices, indptr, shape) for data in qn_data],
        "qn_rhs": qn_rhs,
        "amp_matrices": [_csr_from_data(data, indices, indptr, shape) for data in amp_data],
        "amp_rhs": amp_rhs,
    }


def _csr_from_data(data, indices, indptr, shape):
    matrix = sparse.csr_matrix((data, indices, indptr), shape=shape, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix


def _solve_pyamg_batch(matrices, rhs_batch, args, *, cache: dict[str, Any] | None):
    import pyamg

    setup_s = 0.0
    solve_s = 0.0
    residual_norms: list[float] = []
    relative_residuals: list[float] = []
    iterations: list[int] = []
    for plane, (matrix, rhs) in enumerate(zip(matrices, rhs_batch, strict=True)):
        key = "shared" if cache is not None else plane
        preconditioner = None if cache is None else cache.get(key)
        if preconditioner is None:
            t0 = time.perf_counter()
            if args.amg == "ruge_stuben":
                ml = pyamg.ruge_stuben_solver(matrix)
            else:
                ml = pyamg.smoothed_aggregation_solver(matrix)
            preconditioner = ml.aspreconditioner()
            setup_s += time.perf_counter() - t0
            if cache is not None:
                cache[key] = preconditioner

        residuals: list[float] = []
        t0 = time.perf_counter()
        solution, info = pyamg.krylov.fgmres(
            matrix,
            np.asarray(rhs, dtype=np.float64),
            tol=float(args.tol),
            restart=int(args.restart),
            maxiter=int(args.maxiter),
            M=preconditioner,
            residuals=residuals,
        )
        solve_s += time.perf_counter() - t0
        if int(info) != 0:
            raise RuntimeError(f"PyAMG FGMRES failed for plane {plane}: info={info}")
        residual = np.asarray(matrix @ solution - rhs, dtype=np.float64)
        residual_norm = float(np.linalg.norm(residual))
        rhs_norm = max(float(np.linalg.norm(rhs)), 1.0e-300)
        residual_norms.append(residual_norm)
        relative_residuals.append(residual_norm / rhs_norm)
        iterations.append(len(residuals))
    return {
        "setup_s": setup_s,
        "solve_s": solve_s,
        "residual_norms": residual_norms,
        "relative_residuals": relative_residuals,
        "iterations": iterations,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("\nPyAMG field solve profile")
    print(f"shape: {tuple(report['shape'])}")
    print(f"amg={report['amg']} tol={report['tol']} maxiter={report['maxiter']}")
    print(f"setup: {report['setup_s']:.6f}s field_inputs: {report['field_inputs_s']:.6f}s")
    print(
        "measured: "
        f"total_mean={report['total']['mean_s']:.6f}s "
        f"assembly_mean={report['assembly']['mean_s']:.6f}s "
        f"host_mean={report['host_copy']['mean_s']:.6f}s "
        f"qn_setup_mean={report['quasineutrality_setup']['mean_s']:.6f}s "
        f"qn_solve_mean={report['quasineutrality_solve']['mean_s']:.6f}s "
        f"amp_setup_mean={report['ampere_setup']['mean_s']:.6f}s "
        f"amp_solve_mean={report['ampere_solve']['mean_s']:.6f}s"
    )
    print(
        "iterations: "
        f"qn={report['quasineutrality_iterations_mean']:.2f} "
        f"amp={report['ampere_iterations_mean']:.2f}"
    )
    print(
        "residuals: "
        f"qn={float(report['quasineutrality_residual_norm']):.6e} "
        f"amp={float(report['ampere_residual_norm']):.6e}"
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


if __name__ == "__main__":
    raise SystemExit(main())
