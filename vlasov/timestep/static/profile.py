"""Profiling utilities for the decomposed static RHS stages."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from vlasov.timestep.static_rhs import compute_full_genex_static_rhs

from .stages import (
    active_runtime_arrays,
    compute_arakawa_bracket_probe,
    compute_arakawa_streaming_probe,
    compute_fieldline_derivative_weights,
    compute_fieldline_distribution_plane,
    compute_fieldline_scalar_plane,
    compute_rz_distribution_derivative,
    compute_vp_distribution_derivative,
)


@dataclass(frozen=True)
class StaticRhsMemoryEstimate:
    name: str
    shape: tuple[int, ...]
    bytes: int
    note: str = ""
    include_in_sum: bool = True

    @property
    def mib(self) -> float:
        return self.bytes / 1024.0**2

    @property
    def gib(self) -> float:
        return self.bytes / 1024.0**3


def _array_bytes(shape: tuple[int, ...], dtype: np.dtype = np.dtype(np.float64)) -> int:
    return int(np.prod(shape, dtype=np.int64)) * int(dtype.itemsize)


def estimate_static_rhs_working_set(init: Any, context: Any) -> list[StaticRhsMemoryEstimate]:
    """Estimate the largest full-size tensors in the current direct RHS path."""

    state = init.state if hasattr(init, "state") else init.timestep.state
    n_species, n_phi, n_points, n_vp, n_mu = tuple(int(v) for v in state.distribution.shape)
    n_active = int(context.active_points.size)
    n_compute = int(context.compute_points.size)
    static = init.config.static_rhs
    full = (n_species, n_phi, n_points, n_vp, n_mu)
    active = (n_species, n_phi, n_active, n_vp, n_mu)
    compute = (n_species, n_phi, n_compute, n_vp, n_mu)
    scalar_full = (n_phi, n_points)
    scalar_active = (n_phi, n_active)
    scalar_compute = (n_phi, n_compute)
    estimates = [
        StaticRhsMemoryEstimate("state.distribution", full, _array_bytes(full), "restart input"),
        StaticRhsMemoryEstimate("active_distribution", active, _array_bytes(active), "gather active points"),
        StaticRhsMemoryEstimate("compute_distribution", compute, _array_bytes(compute), "gather compute points"),
        StaticRhsMemoryEstimate(
            "four mapped f planes",
            (4, *active),
            _array_bytes((4, *active)),
            "old simultaneous field-line mm/m/p/pp, avoided by streaming path",
            False,
        ),
        StaticRhsMemoryEstimate("one mapped f plane", compute, _array_bytes(compute), "compute-row streamed field-line plane"),
        StaticRhsMemoryEstimate("dfdx + dfdz", (2, *compute), _array_bytes((2, *compute)), "R/Z derivatives"),
        StaticRhsMemoryEstimate(
            "dfdvp + hyp_vp",
            (2, *compute),
            _array_bytes((2, *compute)),
            "hyp_vp disabled in current config" if float(static.hyp_vp) == 0.0 else "v_parallel derivatives",
            float(static.hyp_vp) != 0.0,
        ),
        StaticRhsMemoryEstimate("dfdvp", compute, _array_bytes(compute), "v_parallel derivative"),
        StaticRhsMemoryEstimate(
            "hyp_xz full temporaries",
            (2, *full),
            _array_bytes((2, *full)),
            "old full-point path, avoided by compute-point gather",
            False,
        ),
        StaticRhsMemoryEstimate(
            "hyp_xz compute temporaries",
            (2, *compute),
            _array_bytes((2, *compute)),
            "hyp_xz disabled in current config" if float(static.hyp_xz) == 0.0 else "compute-point gather",
            float(static.hyp_xz) != 0.0,
        ),
        StaticRhsMemoryEstimate(
            "Arakawa zeta + psi",
            (18, *compute),
            _array_bytes((18, *compute)),
            "old stacked bracket, avoided by streaming path",
            False,
        ),
        StaticRhsMemoryEstimate("Arakawa accumulator", compute, _array_bytes(compute), "streaming bracket output"),
        StaticRhsMemoryEstimate(
            "grad_H xyz",
            (3, *compute),
            _array_bytes((3, *compute)),
            "old explicit x/y/z bindings, avoided by inline expressions",
            False,
        ),
        StaticRhsMemoryEstimate("one grad_H expression", compute, _array_bytes(compute), "live Hamiltonian-gradient expression"),
        StaticRhsMemoryEstimate("rhs_compute", compute, _array_bytes(compute), "output on compute points"),
        StaticRhsMemoryEstimate(
            "scalar mapped planes",
            ((16 if static.with_bpar else 12), *scalar_compute),
            _array_bytes(((16 if static.with_bpar else 12), *scalar_compute)),
            "phi/apar/h2 plus bpar if enabled",
        ),
        StaticRhsMemoryEstimate(
            "scalar derivatives",
            ((12 if static.with_bpar else 9), *scalar_compute),
            _array_bytes(((12 if static.with_bpar else 9), *scalar_compute)),
            "x/y/z for phi/apar/h2 plus bpar if enabled",
        ),
        StaticRhsMemoryEstimate("phi/apar/bpar/h2 full", (4, *scalar_full), _array_bytes((4, *scalar_full)), "field/state scalars"),
    ]
    return estimates


def _block_until_ready(value: Any) -> None:
    if hasattr(value, "distribution"):
        jax.block_until_ready(
            (
                value.distribution,
                value.density,
                value.temperature,
                value.electrostatic_potential,
                value.parallel_vector_potential,
            )
        )
        return
    jax.block_until_ready(value)


def _time_call(callback: Callable[[], Any], *, repeat: int, warmup: int = 0) -> tuple[list[float], list[float], Any]:
    warmup_timings: list[float] = []
    result = None
    for _ in range(warmup):
        t0 = time.perf_counter()
        result = callback()
        _block_until_ready(result)
        warmup_timings.append(time.perf_counter() - t0)
    timings: list[float] = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = callback()
        _block_until_ready(result)
        timings.append(time.perf_counter() - t0)
    return warmup_timings, timings, result


def profile_static_rhs_phase(init: Any, state: Any, context: Any, phase: str, *, repeat: int = 1, warmup: int = 0) -> dict[str, Any]:
    """Run one static-RHS phase and return wall-clock timings.

    This intentionally does not call the full RHS. It isolates stages that are
    suspected to dominate either time or memory.
    """

    inputs = active_runtime_arrays(state, context)
    static_config = init.config.static_rhs
    timings: dict[str, Any] = {"phase": phase, "repeat": int(repeat), "warmup": int(warmup)}

    if phase == "weights":
        warmup_elapsed, elapsed, result = _time_call(
            lambda: compute_fieldline_derivative_weights(context, hyp_y=static_config.hyp_y),
            repeat=repeat,
            warmup=warmup,
        )
        timings["shape"] = [tuple(int(v) for v in result[0].shape), tuple(int(v) for v in result[1].shape)]
    elif phase == "scalar-mapping":
        outputs: dict[str, tuple[int, ...]] = {}
        warmup_elapsed = []
        elapsed = []
        for name, values in (("phi", inputs.active_phi), ("apar", inputs.active_apar), ("bpar", inputs.active_bpar)):
            for label, shift, mapping_name in (
                ("mm", 2, "mapping_negative2"),
                ("m", 1, "mapping_negative1"),
                ("p", -1, "mapping_positive1"),
                ("pp", -2, "mapping_positive2"),
            ):
                sub_warmup_elapsed, sub_elapsed, result = _time_call(
                    lambda values=values, shift=shift, mapping_name=mapping_name: compute_fieldline_scalar_plane(
                        values, context, shift=shift, mapping_name=mapping_name
                    ),
                    repeat=repeat,
                    warmup=warmup,
                )
                warmup_elapsed.extend(sub_warmup_elapsed)
                elapsed.extend(sub_elapsed)
                outputs[f"{name}_{label}"] = tuple(int(v) for v in result.shape)
        timings["outputs"] = outputs
    elif phase == "distribution-mapping":
        outputs = {}
        warmup_elapsed = []
        elapsed = []
        for label, shift, mapping_name in (
            ("mm", 2, "mapping_negative2"),
            ("m", 1, "mapping_negative1"),
            ("p", -1, "mapping_positive1"),
            ("pp", -2, "mapping_positive2"),
        ):
            sub_warmup_elapsed, sub_elapsed, result = _time_call(
                lambda shift=shift, mapping_name=mapping_name: compute_fieldline_distribution_plane(
                    inputs, context, shift=shift, mapping_name=mapping_name
                ),
                repeat=repeat,
                warmup=warmup,
            )
            warmup_elapsed.extend(sub_warmup_elapsed)
            elapsed.extend(sub_elapsed)
            outputs[label] = tuple(int(v) for v in result.shape)
        timings["outputs"] = outputs
    elif phase == "rz-derivatives":
        outputs = {}
        warmup_elapsed = []
        elapsed = []
        for direction in ("r", "z"):
            sub_warmup_elapsed, sub_elapsed, result = _time_call(
                lambda direction=direction: compute_rz_distribution_derivative(
                    inputs, init.mesh, context, direction=direction
                ),
                repeat=repeat,
                warmup=warmup,
            )
            warmup_elapsed.extend(sub_warmup_elapsed)
            elapsed.extend(sub_elapsed)
            outputs[direction] = tuple(int(v) for v in result.shape)
        timings["outputs"] = outputs
    elif phase == "vp-derivatives":
        warmup_elapsed, elapsed, result = _time_call(lambda: compute_vp_distribution_derivative(inputs, context), repeat=repeat, warmup=warmup)
        timings["shape"] = tuple(int(v) for v in result.shape)
    elif phase == "arakawa-bracket":
        warmup_elapsed, elapsed, result = _time_call(
            lambda: compute_arakawa_bracket_probe(inputs, init.mesh, context),
            repeat=repeat,
            warmup=warmup,
        )
        timings["shape"] = tuple(int(v) for v in result.shape)
    elif phase == "arakawa-streaming":
        warmup_elapsed, elapsed, result = _time_call(
            lambda: compute_arakawa_streaming_probe(inputs, init.mesh, context),
            repeat=repeat,
            warmup=warmup,
        )
        timings["shape"] = tuple(int(v) for v in result.shape)
    elif phase == "full-rhs":
        vp_weights = init.vp_weights if getattr(init, "vp_weights", None) is not None else jnp.asarray(init.velocity_grid.vp_weights)
        mu_weights = init.mu_weights if getattr(init, "mu_weights", None) is not None else jnp.asarray(init.velocity_grid.mu_weights)
        warmup_elapsed, elapsed, result = _time_call(
            lambda: compute_full_genex_static_rhs(
                init=init,
                state=state,
                context=context,
                state_factory=type(state),
                vp_weights=vp_weights,
                mu_weights=mu_weights,
            ),
            repeat=repeat,
            warmup=warmup,
        )
        timings["shape"] = tuple(int(v) for v in result.distribution.shape)
    else:
        raise ValueError(
            "phase must be one of: weights, scalar-mapping, distribution-mapping, rz-derivatives, "
            "vp-derivatives, arakawa-bracket, arakawa-streaming, full-rhs"
        )

    timings["warmup_times_seconds"] = warmup_elapsed
    timings["times_seconds"] = elapsed
    timings["mean_seconds"] = float(np.mean(elapsed))
    timings["min_seconds"] = float(np.min(elapsed))
    timings["max_seconds"] = float(np.max(elapsed))
    return timings
