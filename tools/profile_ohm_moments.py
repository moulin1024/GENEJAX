"""Profile the Ohm's-law moment tensor kernels."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlasov.initialization import load_config, load_device_restart_h5
from vlasov.timestep.dynamic.ohms import (
    compute_ohms_law_moments,
    species_prefac_ohms_b,
    species_prefac_ohms_lambda,
)
from vlasov.timestep.moments import species_prefac_bps
from vlasov.timestep.static_rhs import compute_full_genex_static_rhs
from vlasov.timestep.timestep import (
    CpuFieldEquationSolver,
    JaxState,
    _load_timestep_config,
    _to_jax_state,
    _velocity_weights,
    build_runtime_context,
    step_finish,
)


def _block(value: Any) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if is_dataclass(value):
        for item in fields(value):
            _block(getattr(value, item.name))
        return
    if isinstance(value, dict):
        for item in value.values():
            _block(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _block(item)


def _time(label: str, fn) -> tuple[str, float]:
    t0 = time.perf_counter()
    value = fn()
    _block(value)
    return label, time.perf_counter() - t0


def _fourth_order_vp_derivative(values: jax.Array, vp: jax.Array) -> jax.Array:
    prefac = 1.0 / (vp[1] - vp[0])
    padded = jnp.pad(values, ((0, 0), (0, 0), (0, 0), (2, 2), (0, 0)), mode="edge")
    return prefac * (
        (-1.0 / 12.0) * padded[:, :, :, 4:, :]
        + (2.0 / 3.0) * padded[:, :, :, 3:-1, :]
        - (2.0 / 3.0) * padded[:, :, :, 1:-3, :]
        + (1.0 / 12.0) * padded[:, :, :, :-4, :]
    )


@jax.jit
def dfdvp_kernel(distribution: jax.Array, vp: jax.Array) -> jax.Array:
    return _fourth_order_vp_derivative(distribution, vp)


@jax.jit
def area_kernel(
    absB: jax.Array,
    curl_normb_y: jax.Array,
    vp: jax.Array,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    prefac_bps: jax.Array,
) -> jax.Array:
    s = (slice(None), None, None, None)
    p = (None, slice(None), None, None)
    v = (None, None, slice(None), None)
    m = (None, None, None, slice(None))
    return jnp.pi * vp_weights[v] * mu_weights[m] * (absB[p] + prefac_bps[s] * vp[v] * curl_normb_y[p])


@jax.jit
def lambda_kernel(dfdvp: jax.Array, area: jax.Array, vp: jax.Array, prefac_lambda: jax.Array) -> jax.Array:
    s = (slice(None), None, None, None, None)
    v = (None, None, None, slice(None), None)
    return -jnp.sum(prefac_lambda[s] * vp[v] * dfdvp * area[:, None, :, :, :], axis=(0, 3, 4))


@jax.jit
def b_kernel(static_rhs: jax.Array, area: jax.Array, vp: jax.Array, prefac_b: jax.Array) -> jax.Array:
    s = (slice(None), None, None, None, None)
    v = (None, None, None, slice(None), None)
    return jnp.sum(prefac_b[s] * vp[v] * static_rhs * area[:, None, :, :, :], axis=(0, 3, 4))


def run(args: argparse.Namespace) -> int:
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    config = load_config(args.config)
    step_config = _load_timestep_config(raw, base=args.config.parent)
    restart = args.restart or config.output_h5
    if not restart.is_absolute() and not restart.exists():
        restart = args.config.parent / restart
    init = load_device_restart_h5(restart, config)
    state = _to_jax_state(init)
    context = build_runtime_context(init, step_config.boundary_condition)
    solver = CpuFieldEquationSolver(init, step_config.field_solve)
    state, _ = step_finish(state, state, context, solver, init)
    vp_weights, mu_weights = _velocity_weights(init)
    static_rhs = compute_full_genex_static_rhs(
        init=init,
        state=state,
        context=context,
        state_factory=JaxState,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )
    _block(static_rhs)

    absB = jnp.asarray(init.mesh.point_absB, dtype=jnp.float64)
    curl = jnp.asarray(init.mesh.point_curl_normb_y, dtype=jnp.float64)
    prefac_bps = species_prefac_bps(config.species, config.normalization)
    prefac_lambda = species_prefac_ohms_lambda(config.species, config.normalization)
    prefac_b = species_prefac_ohms_b(config.species, config.normalization)

    t0 = time.perf_counter()
    full_value = compute_ohms_law_moments(
        distribution=state.distribution,
        static_rhs_distribution=static_rhs.distribution,
        mesh=init.mesh,
        config=config,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )
    _block(full_value)
    full_raw = ("full_current_ohm_moments_raw", time.perf_counter() - t0)
    full_cached = _time(
        "full_current_ohm_moments_cached",
        lambda: compute_ohms_law_moments(
            distribution=state.distribution,
            static_rhs_distribution=static_rhs.distribution,
            mesh=init.mesh,
            config=config,
            context=context,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        ),
    )
    dfdvp = dfdvp_kernel(state.distribution, context.vp)
    _block(dfdvp)
    area = area_kernel(absB, curl, context.vp, vp_weights, mu_weights, prefac_bps)
    _block(area)

    timings = [
        full_raw,
        full_cached,
        _time("dfdvp_only", lambda: dfdvp_kernel(state.distribution, context.vp)),
        _time("area_only", lambda: area_kernel(absB, curl, context.vp, vp_weights, mu_weights, prefac_bps)),
        _time("lambda_reduction_from_cached", lambda: lambda_kernel(dfdvp, area, context.vp, prefac_lambda)),
        _time("b_reduction_from_cached", lambda: b_kernel(static_rhs.distribution, area, context.vp, prefac_b)),
        _time("host_transfer_lambda_b", lambda: tuple(np.asarray(x) for x in full_value)),
    ]

    print("Ohm moment deep profile")
    print(f"  backend: {jax.default_backend()}")
    print(f"  restart: {restart}")
    print(f"  distribution shape: {tuple(state.distribution.shape)}")
    print(f"  dfdvp size: {state.distribution.size * 8 / 1024**3:.3f} GiB")
    print(f"  area size: {area.size * 8 / 1024**3:.3f} GiB")
    print("")
    print(f"{'stage':34s} {'seconds':>12s}")
    print("-" * 49)
    for label, elapsed in timings:
        print(f"{label:34s} {elapsed:12.6f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("case/tcv-21/vlasov_config.json"))
    parser.add_argument("--restart", type=Path, default=None)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
