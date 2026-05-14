"""Run a full-system circular MMS timestep audit.

This audit exercises initialization, RK stepping, Vlasov RHS/source injection,
field solves, and MMS boundary values, then compares sampled state variables
against the SymPy-generated exact MMS state on inner points.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from vlasov.initialization import initialize_runtime_jax, load_config
from vlasov.timestep.moments import compute_density_and_charge
from vlasov.timestep.mms import circular_exact_state
from vlasov.timestep.timestep import (
    CpuFieldEquationSolver,
    JaxState,
    _diagnostics,
    _load_timestep_config,
    _timestep_dt,
    build_runtime_context,
    rk4_step,
    step_finish,
)


def _inner_points(init: Any) -> np.ndarray:
    return np.asarray(init.mesh.inner_points, dtype=np.int64)


def _metric(numerical: np.ndarray, exact: np.ndarray) -> dict[str, float]:
    error = np.asarray(numerical, dtype=np.float64) - np.asarray(exact, dtype=np.float64)
    values = np.asarray(exact, dtype=np.float64)
    err_norm = float(np.linalg.norm(error.ravel()))
    exact_norm = float(np.linalg.norm(values.ravel()))
    return {
        "max_abs": float(np.max(np.abs(error))) if error.size else float("nan"),
        "rms": float(np.sqrt(np.mean(error * error))) if error.size else float("nan"),
        "rel_l2": err_norm / exact_norm if exact_norm > 0.0 else float("nan"),
    }


def _state_metrics(state: JaxState, exact: JaxState, inner: np.ndarray, *, include_disabled_fields: bool) -> dict[str, dict[str, float]]:
    state_np = {
        "distribution": np.asarray(jax.device_get(state.distribution))[:, :, inner, :, :],
        "density": np.asarray(jax.device_get(state.density))[:, :, inner],
        "phi": np.asarray(jax.device_get(state.electrostatic_potential))[:, inner],
        "apar": np.asarray(jax.device_get(state.parallel_vector_potential))[:, inner],
    }
    exact_np = {
        "distribution": np.asarray(jax.device_get(exact.distribution))[:, :, inner, :, :],
        "density": np.asarray(jax.device_get(exact.density))[:, :, inner],
        "phi": np.asarray(jax.device_get(exact.electrostatic_potential))[:, inner],
        "apar": np.asarray(jax.device_get(exact.parallel_vector_potential))[:, inner],
    }
    if include_disabled_fields:
        state_np["bpar"] = np.asarray(jax.device_get(state.parallel_magnetic_perturbation))[:, inner]
        state_np["epar"] = np.asarray(jax.device_get(state.parallel_electric_field))[:, inner]
        exact_np["bpar"] = np.asarray(jax.device_get(exact.parallel_magnetic_perturbation))[:, inner]
        exact_np["epar"] = np.asarray(jax.device_get(exact.parallel_electric_field))[:, inner]
    return {name: _metric(state_np[name], exact_np[name]) for name in state_np}


def _exact_state_with_genex_moments(
    init: Any,
    context: Any,
    cfg: Any,
    time_value: float,
    vp_weights: Any,
    mu_weights: Any,
) -> JaxState:
    exact = circular_exact_state(init, JaxState, cfg, time_value, vp_weights, mu_weights)
    density, _ = compute_density_and_charge(
        distribution=exact.distribution,
        mesh=init.mesh,
        config=init.config,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )
    return JaxState(
        distribution=exact.distribution,
        density=density,
        temperature=exact.temperature,
        electrostatic_potential=exact.electrostatic_potential,
        parallel_vector_potential=exact.parallel_vector_potential,
        parallel_magnetic_perturbation=exact.parallel_magnetic_perturbation,
        parallel_electric_field=exact.parallel_electric_field,
    )


def _write_report(
    path: Path,
    *,
    metadata: dict[str, Any],
    sample_steps: list[int],
    sample_times: list[float],
    metrics: list[dict[str, dict[str, float]]],
    diagnostics: list[Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    variables = tuple(metrics[0].keys()) if metrics else ()
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.vlasov.full_system_mms.v1"
        h5.create_dataset("metadata_json", data=json.dumps(metadata, indent=2, sort_keys=True))
        h5.create_dataset("sample_steps", data=np.asarray(sample_steps, dtype=np.int64))
        h5.create_dataset("sample_times", data=np.asarray(sample_times, dtype=np.float64))
        for var in variables:
            group = h5.create_group(var)
            for key in ("max_abs", "rms", "rel_l2"):
                group.create_dataset(key, data=np.asarray([entry[var][key] for entry in metrics], dtype=np.float64))
        h5.create_dataset("diagnostics_json", data=json.dumps([asdict(diag) for diag in diagnostics], indent=2))
        h5.create_dataset("metrics_json", data=json.dumps(metrics, indent=2))


def _print_sample(step: int, time_value: float, metrics: dict[str, dict[str, float]]) -> None:
    print(f"  sample step {step:5d}: t={time_value:.6e}", flush=True)
    for name, item in metrics.items():
        print(
            f"    {name:12s} max={item['max_abs']:.3e} "
            f"rms={item['rms']:.3e} rel_l2={item['rel_l2']:.3e}",
            flush=True,
        )


def _check_tolerances(metrics: list[dict[str, dict[str, float]]], *, max_abs: float | None, rel_l2: float | None) -> None:
    if max_abs is None and rel_l2 is None:
        return
    failures: list[str] = []
    for sample_index, sample in enumerate(metrics):
        for name, item in sample.items():
            if max_abs is not None and item["max_abs"] > max_abs:
                failures.append(f"sample {sample_index} {name} max_abs={item['max_abs']:.6e} > {max_abs:.6e}")
            if rel_l2 is not None and np.isfinite(item["rel_l2"]) and item["rel_l2"] > rel_l2:
                failures.append(f"sample {sample_index} {name} rel_l2={item['rel_l2']:.6e} > {rel_l2:.6e}")
    if failures:
        raise SystemExit("MMS tolerance check failed:\n" + "\n".join(failures))


def run(args: argparse.Namespace) -> None:
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    init_config = load_config(args.config)
    step_config = _load_timestep_config(raw, base=args.config.parent)
    step_config = type(step_config)(
        n_steps=int(args.n_steps),
        output_h5=step_config.output_h5,
        field_solve=step_config.field_solve,
        boundary_condition=step_config.boundary_condition,
        mms=step_config.mms,
    )
    if not step_config.mms.enabled:
        raise ValueError("full-system MMS audit requires time_stepping.mms.enabled=true")

    t0 = time.perf_counter()
    init = initialize_runtime_jax(init_config)
    context = build_runtime_context(init, step_config.boundary_condition)
    solver = CpuFieldEquationSolver(init, step_config.field_solve)
    solver.mms = step_config.mms
    vp_weights = init.vp_weights if getattr(init, "vp_weights", None) is not None else jnp.asarray(init.velocity_grid.vp_weights)
    mu_weights = init.mu_weights if getattr(init, "mu_weights", None) is not None else jnp.asarray(init.velocity_grid.mu_weights)
    dt = _timestep_dt(init)
    inner = _inner_points(init)

    state = _exact_state_with_genex_moments(init, context, step_config.mms, 0.0, vp_weights, mu_weights)
    initial = state
    state, field_time = step_finish(state, initial, context, solver, init, t=0.0)
    diagnostics = [_diagnostics(0, 0.0, dt, state, field_time)]

    sample_steps = [0]
    sample_times = [0.0]
    exact = _exact_state_with_genex_moments(init, context, step_config.mms, 0.0, vp_weights, mu_weights)
    metrics = [_state_metrics(state, exact, inner, include_disabled_fields=args.include_disabled_fields)]

    print("Full-system circular MMS audit")
    print(f"  backend: {jax.default_backend()}")
    print(f"  devices: {', '.join(str(device) for device in jax.devices())}")
    print(f"  steps: {args.n_steps}")
    print(f"  sample interval: {args.sample_interval}")
    print(f"  dt: {dt:.6g}")
    print(f"  force fields exact: {step_config.mms.force_fields_exact}")
    _print_sample(0, 0.0, metrics[-1])

    for step in range(1, int(args.n_steps) + 1):
        step_t0 = time.perf_counter()
        state, field_time = rk4_step(state, init, context, solver, t=(step - 1) * dt)
        elapsed = time.perf_counter() - step_t0
        diagnostics.append(_diagnostics(step, step * dt, dt, state, field_time))
        print(f"  step {step:5d}/{args.n_steps}: {elapsed:.3f} s, field solve {field_time:.3f} s", flush=True)
        if step % int(args.sample_interval) == 0 or step == int(args.n_steps):
            time_value = step * dt
            exact = _exact_state_with_genex_moments(init, context, step_config.mms, time_value, vp_weights, mu_weights)
            sample_steps.append(step)
            sample_times.append(time_value)
            metrics.append(_state_metrics(state, exact, inner, include_disabled_fields=args.include_disabled_fields))
            _print_sample(step, time_value, metrics[-1])

    metadata = {
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "config": str(args.config),
        "n_steps": int(args.n_steps),
        "sample_interval": int(args.sample_interval),
        "dt": float(dt),
        "inner_points": int(inner.size),
        "mms": step_config.mms.__dict__,
        "elapsed_s": time.perf_counter() - t0,
    }
    _write_report(
        args.output,
        metadata=metadata,
        sample_steps=sample_steps,
        sample_times=sample_times,
        metrics=metrics,
        diagnostics=diagnostics,
    )
    _check_tolerances(metrics, max_abs=args.fail_max_abs, rel_l2=args.fail_rel_l2)
    print(f"  report: {args.output}")
    print(f"  total time: {metadata['elapsed_s']:.3f} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("case/circular-mms/vlasov_config.json"))
    parser.add_argument("--n-steps", type=int, default=10)
    parser.add_argument("--sample-interval", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("case/circular-mms/full_system_mms_report.h5"))
    parser.add_argument("--include-disabled-fields", action="store_true")
    parser.add_argument("--fail-max-abs", type=float, default=None)
    parser.add_argument("--fail-rel-l2", type=float, default=None)
    args = parser.parse_args()
    if args.sample_interval <= 0:
        raise ValueError("--sample-interval must be positive")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
