"""Frozen-state spectra for nonlinear Landau damping.

This benchmark uses the pseudospectral 1D1V Vlasov-Poisson system

    f_t + v f_x - E f_v = 0,       E_x = 1 - int f dv

with nonlinear Landau initial data

    f(x,v,0) = M(v) (1 + alpha cos(k x)).

A full-RK4 trajectory supplies a physical nonlinear snapshot and endpoint
histories.  Around that snapshot, we assemble the dense finite-difference
one-step Jacobian for several field reconstruction schemes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as onp

from ...array_backend import asnumpy, get_backend_name, np, set_backend, to_scalar
from ...galerkin import (
    GalerkinMemory,
    append_memory_pair,
    orthonormalize,
    residual_minimizing_correction,
)
from ...history import lagrange_predict
from ...mms.integrators import ab4_predict, am4_correct


Array = Any


PREDICTOR_ORDER = {
    "constant": 0,
    "linear": 1,
    "quadratic": 2,
    "cubic": 3,
}


@dataclass(frozen=True)
class Grid:
    nx: int
    nv: int
    k_wave: float
    vmax: float
    velocity_space: str
    x: Array
    v: Array
    dx: float
    dv: float
    kx: Array
    kv: Array
    dealias_x: Array
    dealias_v: Array


@dataclass
class SnapshotData:
    time: float
    state: Array
    efield: Array
    charge: Array
    field_history: list[tuple[float, Array]]
    charge_history: list[tuple[float, Array]]
    rhs_history: list[Array]
    memory: GalerkinMemory


@dataclass
class SpectrumResult:
    method: str
    snapshot_time: float
    dt: float
    dimension: int
    spectral_radius: float
    unstable_count: int
    max_real_part: float
    max_imag_abs: float
    eigenvalues: list[tuple[float, float]]


@dataclass
class StreamingFactor:
    eigenvalues: Array
    eigenvectors: Array
    eigenvectors_t: Array
    phase_cache: dict[float, Array] = field(default_factory=dict)
    operator_cache: dict[float, Array] = field(default_factory=dict)
    operator_cache_bytes: int = 0
    operator_cache_max_bytes: int = 0


def make_grid(nx: int,
              nv: int,
              k_wave: float,
              vmax: float,
              velocity_space: str = "fourier") -> Grid:
    x_length = 2.0 * math.pi / k_wave
    dx = x_length / nx
    x = dx * np.arange(nx)
    if velocity_space == "fourier":
        dv = 2.0 * vmax / nv
        v = -vmax + dv * np.arange(nv)
    elif velocity_space == "hermite":
        dv = 1.0
        v = np.arange(nv, dtype=float)
    else:
        raise ValueError(f"unknown velocity space: {velocity_space!r}")
    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=dx)
    kv = 2.0 * math.pi * np.fft.fftfreq(nv, d=dv)
    dealias_x = np.abs(kx) <= (2.0 / 3.0) * np.max(np.abs(kx))
    if velocity_space == "fourier":
        dealias_v = np.abs(kv) <= (2.0 / 3.0) * np.max(np.abs(kv))
    else:
        dealias_v = np.ones(nv, dtype=bool)
    return Grid(nx=nx, nv=nv, k_wave=k_wave, vmax=vmax,
                velocity_space=velocity_space, x=x, v=v,
                dx=dx, dv=dv, kx=kx, kv=kv, dealias_x=dealias_x,
                dealias_v=dealias_v)


def _real_if_real_input(value: Array, reference: Array) -> Array:
    return value if np.iscomplexobj(reference) else value.real


def project_dealiased_x(grid: Grid, value: Array) -> Array:
    value_hat = np.fft.fft(value, axis=0)
    filtered = np.fft.ifft(grid.dealias_x * value_hat, axis=0)
    return _real_if_real_input(filtered, value)


def project_dealiased_2d(grid: Grid, value: Array) -> Array:
    if grid.velocity_space == "hermite":
        value_hat = np.fft.fft(value, axis=0)
        filtered = np.fft.ifft(grid.dealias_x[:, None] * value_hat, axis=0)
        return _real_if_real_input(filtered, value)
    value_hat = np.fft.fft(np.fft.fft(value, axis=0), axis=1)
    mask = grid.dealias_x[:, None] * grid.dealias_v[None, :]
    filtered = np.fft.ifft(np.fft.ifft(mask * value_hat, axis=1), axis=0)
    return _real_if_real_input(filtered, value)


def dealiased_value_and_derivatives_2d(grid: Grid,
                                       value: Array) -> tuple[Array, Array, Array]:
    """Return dealiased value, x-derivative and v-derivative from one 2D FFT."""
    if grid.velocity_space == "hermite":
        filtered = project_dealiased_2d(grid, value)
        filtered_hat = np.fft.fft(filtered, axis=0)
        derivative_x = np.fft.ifft(1j * grid.kx[:, None] * filtered_hat, axis=0)
        derivative_v = hermite_velocity_derivative(grid, filtered)
        return (
            _real_if_real_input(filtered, value),
            _real_if_real_input(derivative_x, value),
            _real_if_real_input(derivative_v, value),
        )
    value_hat = np.fft.fft(np.fft.fft(value, axis=0), axis=1)
    mask = grid.dealias_x[:, None] * grid.dealias_v[None, :]
    filtered_hat = mask * value_hat
    filtered = np.fft.ifft(np.fft.ifft(filtered_hat, axis=1), axis=0)
    derivative_x = np.fft.ifft(
        np.fft.ifft(1j * grid.kx[:, None] * filtered_hat, axis=1),
        axis=0,
    )
    derivative_v = np.fft.ifft(
        np.fft.ifft(1j * grid.kv[None, :] * filtered_hat, axis=1),
        axis=0,
    )
    return (
        _real_if_real_input(filtered, value),
        _real_if_real_input(derivative_x, value),
        _real_if_real_input(derivative_v, value),
    )


def hermite_multiply_v(grid: Grid, coeffs: Array) -> Array:
    """Apply multiplication by velocity in normalized Hermite coefficient space."""
    if grid.velocity_space != "hermite":
        raise ValueError("hermite_multiply_v requires velocity_space='hermite'")
    result = np.zeros_like(coeffs)
    modes = np.arange(grid.nv, dtype=float)
    if grid.nv > 1:
        result[:, :-1] += np.sqrt(modes[1:])[None, :] * coeffs[:, 1:]
        result[:, 1:] += np.sqrt(modes[1:])[None, :] * coeffs[:, :-1]
    return result


def hermite_velocity_matrix(grid: Grid) -> Array:
    if grid.velocity_space != "hermite":
        raise ValueError("hermite_velocity_matrix requires velocity_space='hermite'")
    matrix = np.zeros((grid.nv, grid.nv), dtype=float)
    modes = np.arange(grid.nv, dtype=float)
    if grid.nv > 1:
        indices = np.arange(grid.nv - 1)
        coupling = np.sqrt(modes[1:])
        matrix[indices, indices + 1] = coupling
        matrix[indices + 1, indices] = coupling
    return matrix


def make_streaming_factor(grid: Grid,
                          operator_cache_max_bytes: int = 0
                          ) -> StreamingFactor:
    """Precompute the Hermite velocity eigensystem for exact streaming."""
    if grid.velocity_space != "hermite":
        raise ValueError("integrating-factor streaming currently requires Hermite velocity space")
    if get_backend_name() == "cupy":
        matrix = onp.zeros((grid.nv, grid.nv), dtype=float)
        if grid.nv > 1:
            indices = onp.arange(grid.nv - 1)
            coupling = onp.sqrt(onp.arange(1, grid.nv, dtype=float))
            matrix[indices, indices + 1] = coupling
            matrix[indices + 1, indices] = coupling
        eigenvalues_cpu, eigenvectors_cpu = onp.linalg.eigh(matrix)
        eigenvalues = np.asarray(eigenvalues_cpu)
        eigenvectors = np.asarray(eigenvectors_cpu)
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(hermite_velocity_matrix(grid))
    return StreamingFactor(
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        eigenvectors_t=np.ascontiguousarray(eigenvectors.T),
        operator_cache_max_bytes=operator_cache_max_bytes,
    )


def streaming_phase(grid: Grid,
                    streaming: StreamingFactor,
                    tau: float) -> Array:
    key = float(tau)
    phase = streaming.phase_cache.get(key)
    if phase is None:
        phase = np.exp(
            -1j * key * grid.kx[:, None] * streaming.eigenvalues[None, :]
        )
        streaming.phase_cache[key] = phase
    return phase


def streaming_operator(grid: Grid,
                       streaming: StreamingFactor,
                       tau: float) -> Array | None:
    key = abs(float(tau))
    operator = streaming.operator_cache.get(key)
    if operator is not None:
        return operator
    estimated_bytes = grid.nx * grid.nv * grid.nv * 16
    if streaming.operator_cache_bytes + estimated_bytes > streaming.operator_cache_max_bytes:
        return None
    phase = streaming_phase(grid, streaming, key)
    operator = (
        streaming.eigenvectors[None, :, :] * phase[:, None, :]
    ) @ streaming.eigenvectors_t
    streaming.operator_cache[key] = operator
    streaming.operator_cache_bytes += estimated_bytes
    return operator


def apply_streaming_factor(grid: Grid,
                           streaming: StreamingFactor,
                           f: Array,
                           tau: float) -> Array:
    """Apply exp(-tau v d_x) to a Hermite-modal state."""
    if abs(tau) == 0.0:
        return project_dealiased_2d(grid, f)
    f_hat = np.fft.fft(f, axis=0)
    f_hat = grid.dealias_x[:, None] * f_hat
    operator = streaming_operator(grid, streaming, tau)
    if operator is None:
        modal = f_hat @ streaming.eigenvectors
        advanced_hat = (modal * streaming_phase(grid, streaming, tau)) @ streaming.eigenvectors_t
    else:
        if tau < 0.0:
            operator = np.conj(operator)
        advanced_hat = (f_hat[:, None, :] @ operator)[:, 0, :]
    advanced = np.fft.ifft(grid.dealias_x[:, None] * advanced_hat, axis=0)
    return _real_if_real_input(advanced, f)


def hermite_multiply_v2_moment(grid: Grid, coeffs: Array) -> Array:
    """Return the mode-zero moment of v^2 f in Hermite coefficient space."""
    v_coeffs = hermite_multiply_v(grid, coeffs)
    v2_coeffs = hermite_multiply_v(grid, v_coeffs)
    return v2_coeffs[:, 0]


def hermite_velocity_derivative(grid: Grid, coeffs: Array) -> Array:
    """Apply d/dv in the production-style normalized Hermite coefficient space."""
    if grid.velocity_space != "hermite":
        raise ValueError("hermite_velocity_derivative requires velocity_space='hermite'")
    result = np.zeros_like(coeffs)
    modes = np.arange(grid.nv, dtype=float)
    if grid.nv > 1:
        result[:, 1:] = -np.sqrt(modes[1:])[None, :] * coeffs[:, :-1]
    return result


def hermite_basis_values(modes: int, velocity: Array) -> Array:
    """Evaluate normalized probabilists Hermite basis times a Maxwellian."""
    basis = np.zeros((modes, velocity.shape[0]), dtype=float)
    weight = np.exp(-0.5 * velocity * velocity) / math.sqrt(2.0 * math.pi)
    if modes == 0:
        return basis
    basis[0, :] = weight
    if modes == 1:
        return basis
    basis[1, :] = velocity * basis[0, :]
    for mode in range(1, modes - 1):
        basis[mode + 1, :] = (
            velocity * basis[mode, :] / math.sqrt(mode + 1)
            - math.sqrt(mode / (mode + 1)) * basis[mode - 1, :]
        )
    return basis


def reconstruct_hermite_distribution(grid: Grid,
                                      coeffs: Array,
                                      velocity: Array | None = None
                                      ) -> tuple[Array, Array]:
    """Reconstruct modal Hermite coefficients on a physical velocity grid."""
    if grid.velocity_space != "hermite":
        return grid.v, coeffs
    if velocity is None:
        velocity = np.linspace(-grid.vmax, grid.vmax, max(4 * grid.nv, 256))
    basis = hermite_basis_values(grid.nv, velocity)
    return velocity, coeffs @ basis


def hermite_sponge_filter_weights(grid: Grid,
                                  cutoff_fraction: float,
                                  order: int,
                                  alpha: float) -> Array:
    """Return a high-order Hermite tail sponge with untouched low modes."""
    return hermite_tail_sponge_weights(grid, cutoff_fraction, order, alpha)


def hermite_hypercollision_weights(grid: Grid,
                                   cutoff_fraction: float,
                                   order: int,
                                   nu: float,
                                   dt: float) -> Array:
    """Return dt-scaled high-Hermite damping weights."""
    return hermite_tail_sponge_weights(grid,
                                       cutoff_fraction,
                                       order,
                                       max(nu, 0.0) * max(dt, 0.0))


def hermite_tail_sponge_weights(grid: Grid,
                                cutoff_fraction: float,
                                order: int,
                                strength: float) -> Array:
    """Return high-order Hermite tail weights with untouched low modes."""
    if grid.velocity_space != "hermite":
        return np.ones(grid.nv)
    if strength <= 0.0:
        return np.ones(grid.nv)
    cutoff_fraction = min(max(cutoff_fraction, 0.0), 1.0)
    modes = np.arange(grid.nv, dtype=float)
    max_mode = max(grid.nv - 1, 1)
    cutoff = cutoff_fraction * max_mode
    width = max(max_mode - cutoff, 1.0)
    scaled_tail = np.maximum((modes - cutoff) / width, 0.0)
    return np.exp(-strength * scaled_tail ** max(order, 1))


def apply_hermite_filter(grid: Grid, f: Array, weights: Array | None) -> Array:
    if weights is None or grid.velocity_space != "hermite":
        return f
    return project_dealiased_2d(grid, f * weights[None, :])


def initial_distribution(grid: Grid, alpha: float) -> Array:
    if grid.velocity_space == "hermite":
        state = np.zeros((grid.nx, grid.nv), dtype=float)
        state[:, 0] = 1.0 + alpha * np.cos(grid.k_wave * grid.x)
        return project_dealiased_2d(grid, state)
    maxwellian = np.exp(-0.5 * grid.v * grid.v) / math.sqrt(2.0 * math.pi)
    maxwellian = maxwellian / (grid.dv * np.sum(maxwellian))
    state = (
        (1.0 + alpha * np.cos(grid.k_wave * grid.x))[:, None]
        * maxwellian[None, :]
    )
    return project_dealiased_2d(grid, state)


def two_stream_initial_distribution(grid: Grid,
                                    alpha: float,
                                    stream_velocity: float,
                                    thermal_speed: float = 1.0) -> Array:
    """Return a symmetric two-stream equilibrium with a density seed.

    The physical-velocity representation is

        f(x,v,0) = (1 + alpha cos(k x))
                   [M_sigma(v-u) + M_sigma(v+u)] / 2.

    For Hermite velocity space the exact modal expansion implemented here is
    for ``thermal_speed == 1``; shifted unit Maxwellians then have coefficients
    ``u**n / sqrt(n!)`` in this module's normalized Hermite basis.
    """
    if thermal_speed <= 0.0:
        raise ValueError("thermal_speed must be positive")
    modulation = 1.0 + alpha * np.cos(grid.k_wave * grid.x)
    if grid.velocity_space == "hermite":
        if abs(thermal_speed - 1.0) > 1.0e-14:
            raise ValueError(
                "Hermite two-stream data currently requires thermal_speed=1; "
                "use velocity_space='fourier' for other thermal speeds"
            )
        coefficients = np.zeros(grid.nv, dtype=float)
        coefficient = 1.0
        coefficients[0] = coefficient
        for mode in range(1, grid.nv):
            coefficient *= stream_velocity / math.sqrt(mode)
            if mode % 2 == 0:
                coefficients[mode] = coefficient
        state = modulation[:, None] * coefficients[None, :]
        return project_dealiased_2d(grid, state)

    sigma = thermal_speed
    normalization = math.sqrt(2.0 * math.pi) * sigma
    positive = np.exp(-0.5 * ((grid.v - stream_velocity) / sigma) ** 2)
    negative = np.exp(-0.5 * ((grid.v + stream_velocity) / sigma) ** 2)
    equilibrium = 0.5 * (positive + negative) / normalization
    # Restore unit discrete density after truncating the Gaussian tails at vmax.
    equilibrium = equilibrium / (grid.dv * np.sum(equilibrium))
    state = modulation[:, None] * equilibrium[None, :]
    return project_dealiased_2d(grid, state)


def derivative_x(grid: Grid, value: Array) -> Array:
    value = project_dealiased_2d(grid, value)
    value_hat = np.fft.fft(value, axis=0)
    derivative = np.fft.ifft(1j * grid.kx[:, None] * value_hat, axis=0)
    return _real_if_real_input(derivative, value)


def derivative_v(grid: Grid, value: Array) -> Array:
    if grid.velocity_space == "hermite":
        value = project_dealiased_2d(grid, value)
        return hermite_velocity_derivative(grid, value)
    value = project_dealiased_2d(grid, value)
    value_hat = np.fft.fft(value, axis=1)
    derivative = np.fft.ifft(1j * grid.kv[None, :] * value_hat, axis=1)
    return _real_if_real_input(derivative, value)


def derivative_x_vector(grid: Grid, value: Array) -> Array:
    value = project_dealiased_x(grid, value)
    value_hat = np.fft.fft(value)
    derivative = np.fft.ifft(1j * grid.kx * value_hat)
    return _real_if_real_input(derivative, value)


def density(grid: Grid, f: Array, *, assume_dealiased: bool = False) -> Array:
    if not assume_dealiased:
        f = project_dealiased_2d(grid, f)
    if grid.velocity_space == "hermite":
        return f[:, 0]
    return grid.dv * np.sum(f, axis=1)


def charge_source(grid: Grid, f: Array, *, assume_dealiased: bool = False) -> Array:
    charge = 1.0 - density(grid, f, assume_dealiased=assume_dealiased)
    return project_dealiased_x(grid, charge - np.mean(charge))


def poisson_response(grid: Grid,
                     charge: Array,
                     *,
                     assume_dealiased: bool = False) -> Array:
    charge = charge - np.mean(charge)
    if not assume_dealiased:
        charge = project_dealiased_x(grid, charge)
    charge_hat = np.fft.rfft(charge)
    wave_numbers = 2.0 * math.pi * np.fft.rfftfreq(grid.nx, d=grid.dx)
    e_hat = np.zeros_like(charge_hat, dtype=complex)
    e_hat[1:] = charge_hat[1:] / (1j * wave_numbers[1:])
    return np.fft.irfft(e_hat, n=grid.nx)


def poisson_field(grid: Grid, f: Array, *, assume_dealiased: bool = False) -> tuple[Array, Array]:
    charge = charge_source(grid, f, assume_dealiased=assume_dealiased)
    return poisson_response(grid, charge, assume_dealiased=True), charge


def rhs_with_field(grid: Grid, f: Array, efield: Array) -> Array:
    if grid.velocity_space == "hermite":
        f = project_dealiased_2d(grid, f)
        efield = project_dealiased_x(grid, efield)
        vf = hermite_multiply_v(grid, f)
        rhs = -derivative_x(grid, vf) + efield[:, None] * hermite_velocity_derivative(grid, f)
        return project_dealiased_2d(grid, rhs)
    _f, f_x, f_v = dealiased_value_and_derivatives_2d(grid, f)
    efield = project_dealiased_x(grid, efield)
    rhs = (
        -grid.v[None, :] * f_x
        + efield[:, None] * f_v
    )
    return project_dealiased_2d(grid, rhs)


def rhs_field_coupling(grid: Grid, f: Array, efield: Array) -> Array:
    f = project_dealiased_2d(grid, f)
    efield = project_dealiased_x(grid, efield)
    rhs = efield[:, None] * derivative_v(grid, f)
    return project_dealiased_2d(grid, rhs)


def rhs_full(grid: Grid, f: Array) -> Array:
    efield, _charge = poisson_field(grid, f)
    return rhs_with_field(grid, f, efield)


def rk4_step(grid: Grid, time: float, f: Array, dt: float, field_at) -> Array:
    f = project_dealiased_2d(grid, f)
    e1 = field_at(time, f)
    k1 = rhs_with_field(grid, f, e1)
    t2 = time + 0.5 * dt
    f2 = project_dealiased_2d(grid, f + 0.5 * dt * k1)
    e2 = field_at(t2, f2)
    k2 = rhs_with_field(grid, f2, e2)
    f3 = project_dealiased_2d(grid, f + 0.5 * dt * k2)
    e3 = field_at(t2, f3)
    k3 = rhs_with_field(grid, f3, e3)
    t4 = time + dt
    f4 = project_dealiased_2d(grid, f + dt * k3)
    e4 = field_at(t4, f4)
    k4 = rhs_with_field(grid, f4, e4)
    return project_dealiased_2d(
        grid,
        f + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4),
    )


def lawson_rk4_step(grid: Grid,
                    time: float,
                    f: Array,
                    dt: float,
                    field_at,
                    streaming: StreamingFactor | None = None) -> Array:
    if grid.velocity_space != "hermite":
        raise ValueError("lawson_rk4_step currently requires Hermite velocity space")
    streaming = streaming or make_streaming_factor(grid)
    g0 = project_dealiased_2d(grid, f)

    def interaction_rhs(stage_s: float, stage_g: Array) -> Array:
        stage_f = apply_streaming_factor(grid, streaming, stage_g, stage_s)
        efield = field_at(time + stage_s, stage_f)
        rhs = rhs_field_coupling(grid, stage_f, efield)
        return apply_streaming_factor(grid, streaming, rhs, -stage_s)

    half_dt = 0.5 * dt
    k1 = interaction_rhs(0.0, g0)
    k2 = interaction_rhs(half_dt, g0 + half_dt * k1)
    k3 = interaction_rhs(half_dt, g0 + half_dt * k2)
    k4 = interaction_rhs(dt, g0 + dt * k3)
    g_new = g0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return apply_streaming_factor(grid, streaming, g_new, dt)


def time_step_rk4(grid: Grid,
                  time: float,
                  f: Array,
                  dt: float,
                  field_at,
                  *,
                  time_integrator: str = "explicit",
                  streaming: StreamingFactor | None = None) -> Array:
    if time_integrator == "explicit":
        return rk4_step(grid, time, f, dt, field_at)
    if time_integrator == "integrating-factor":
        return lawson_rk4_step(grid, time, f, dt, field_at, streaming)
    raise ValueError(f"unknown time integrator: {time_integrator!r}")


def full_rk4_step(grid: Grid,
                  time: float,
                  f: Array,
                  dt: float,
                  *,
                  time_integrator: str = "explicit",
                  streaming: StreamingFactor | None = None) -> Array:
    def full_field(_stage_time: float, stage_f: Array) -> Array:
        efield, _charge = poisson_field(grid, stage_f, assume_dealiased=True)
        return efield

    return time_step_rk4(
        grid,
        time,
        f,
        dt,
        full_field,
        time_integrator=time_integrator,
        streaming=streaming,
    )


def one_step_full(grid: Grid,
                  snapshot: SnapshotData,
                  dt: float,
                  state: Array,
                  *,
                  time_integrator: str = "explicit",
                  streaming: StreamingFactor | None = None) -> Array:
    return full_rk4_step(
        grid,
        snapshot.time,
        state,
        dt,
        time_integrator=time_integrator,
        streaming=streaming,
    )


def one_step_cubic(grid: Grid, snapshot: SnapshotData, dt: float, state: Array,
                   predictor: str,
                   *,
                   time_integrator: str = "explicit",
                   streaming: StreamingFactor | None = None) -> Array:
    order = PREDICTOR_ORDER[predictor]
    e_current, charge_current = poisson_field(grid, state, assume_dealiased=True)
    field_history = [*snapshot.field_history[:-1], (snapshot.time, e_current)]
    charge_history = [*snapshot.charge_history[:-1], (snapshot.time, charge_current)]
    _ = charge_history

    def predicted_field(stage_time: float, _stage_f: Array) -> Array:
        return lagrange_predict(field_history, stage_time, order)

    return time_step_rk4(
        grid,
        snapshot.time,
        state,
        dt,
        predicted_field,
        time_integrator=time_integrator,
        streaming=streaming,
    )


def one_step_galerkin(grid: Grid,
                      snapshot: SnapshotData,
                      dt: float,
                      state: Array,
                      predictor: str,
                      response_theta: float,
                      response_ridge: float,
                      *,
                      time_integrator: str = "explicit",
                      streaming: StreamingFactor | None = None) -> Array:
    order = PREDICTOR_ORDER[predictor]
    e_current, charge_current = poisson_field(grid, state, assume_dealiased=True)
    field_history = [*snapshot.field_history[:-1], (snapshot.time, e_current)]
    charge_history = [*snapshot.charge_history[:-1], (snapshot.time, charge_current)]

    def corrected_field(stage_time: float, stage_f: Array) -> Array:
        e_pred = lagrange_predict(field_history, stage_time, order)
        charge_stage = charge_source(grid, stage_f, assume_dealiased=True)
        correction = residual_minimizing_field_correction(
            grid,
            snapshot.memory.fields,
            e_pred,
            charge_stage,
            response_ridge,
        )
        return e_pred + response_theta * correction

    return time_step_rk4(
        grid,
        snapshot.time,
        state,
        dt,
        corrected_field,
        time_integrator=time_integrator,
        streaming=streaming,
    )


def one_step_am4(grid: Grid, snapshot: SnapshotData, dt: float, state: Array) -> Array:
    state = project_dealiased_2d(grid, state)
    rhs_history = [*snapshot.rhs_history[:-1], rhs_full(grid, state)]
    predicted = project_dealiased_2d(grid, ab4_predict(state, dt, rhs_history))
    rhs_predicted = rhs_full(grid, predicted)
    return project_dealiased_2d(
        grid,
        am4_correct(state, dt, rhs_predicted, rhs_history),
    )


def append_endpoint_to_memory(grid: Grid,
                              memory: GalerkinMemory,
                              field_history: list[tuple[float, Array]],
                              charge_history: list[tuple[float, Array]],
                              time: float,
                              efield: Array,
                              charge: Array,
                              order: int,
                              rank: int,
                              tolerance: float) -> None:
    if len(field_history) < order + 1:
        return
    e_pred = lagrange_predict(field_history, time, order)
    charge_pred = lagrange_predict(charge_history, time, order)
    append_memory_pair(memory,
                       efield - e_pred,
                       charge - charge_pred,
                       weight=grid.dx,
                       tolerance=tolerance,
                       max_rank=rank)


def l2_norm_x(grid: Grid, value: Array) -> float:
    return math.sqrt(max(grid.dx * to_scalar(np.sum(value * value)), 0.0))


def residual_minimizing_field_correction(grid: Grid,
                                         field_basis: list[Array],
                                         e_pred: Array,
                                         charge_stage: Array,
                                         ridge: float) -> Array:
    """Minimize the current stage field-equation residual in field subspace.

    The Vlasov-Poisson field equation is L E = q with L = d/dx.  Given a
    predicted field E_pred and stage charge q_stage, solve

        min_c || q_stage - L(E_pred + B c) ||_dx.

    This is a Galerkin/Petrov residual minimization.  It uses only operator
    applications L B_j, not a Poisson inverse.
    """
    if not field_basis:
        return np.zeros_like(e_pred)
    basis = orthonormalize(field_basis, weight=grid.dx, tolerance=1.0e-12)
    if basis is None:
        return np.zeros_like(e_pred)
    return residual_minimizing_correction(
        basis,
        e_pred,
        charge_stage,
        lambda vector: derivative_x_vector(grid, vector),
        weight=grid.dx,
        ridge=ridge,
    )


def generate_snapshot(grid: Grid,
                      alpha: float,
                      dt: float,
                      snapshot_time: float,
                      predictor: str,
                      rank: int,
                      basis_tolerance: float) -> SnapshotData:
    steps = round(snapshot_time / dt)
    if steps < 4:
        raise ValueError("snapshot_time must include at least four time steps")
    time = 0.0
    state = initial_distribution(grid, alpha)
    order = PREDICTOR_ORDER[predictor]
    memory = GalerkinMemory()
    field_history: list[tuple[float, Array]] = []
    charge_history: list[tuple[float, Array]] = []
    rhs_history: list[Array] = []

    efield, charge = poisson_field(grid, state)
    field_history.append((time, efield))
    charge_history.append((time, charge))
    rhs_history.append(rhs_with_field(grid, state, efield))

    for _step in range(steps):
        state = full_rk4_step(grid, time, state, dt)
        time += dt
        efield, charge = poisson_field(grid, state)
        append_endpoint_to_memory(grid, memory, field_history, charge_history,
                                  time, efield, charge, order, rank,
                                  basis_tolerance)
        field_history.append((time, efield))
        charge_history.append((time, charge))
        rhs_history.append(rhs_with_field(grid, state, efield))
        field_history = field_history[-(order + 1):]
        charge_history = charge_history[-(order + 1):]
        rhs_history = rhs_history[-4:]

    return SnapshotData(time=time,
                        state=state,
                        efield=efield,
                        charge=charge,
                        field_history=field_history,
                        charge_history=charge_history,
                        rhs_history=rhs_history,
                        memory=memory)


def dense_jacobian(step, base_state: Array, epsilon: float) -> Array:
    flat_base = base_state.reshape(-1)
    base_next = step(base_state).reshape(-1)
    dimension = flat_base.size
    matrix = np.empty((dimension, dimension), dtype=float)
    for column in range(dimension):
        perturb = np.zeros_like(flat_base)
        scale = epsilon * max(abs(to_scalar(flat_base[column])), 1.0)
        perturb[column] = scale
        perturbed_state = (flat_base + perturb).reshape(base_state.shape)
        matrix[:, column] = (step(perturbed_state).reshape(-1) - base_next) / scale
    return matrix


def spectrum_result(method: str,
                    snapshot_time: float,
                    dt: float,
                    matrix: Array) -> SpectrumResult:
    eigenvalues = np.linalg.eigvals(matrix)
    radii = np.abs(eigenvalues)
    eigenvalues_cpu = onp.asarray(asnumpy(eigenvalues))
    radii_cpu = onp.asarray(asnumpy(radii))
    return SpectrumResult(
        method=method,
        snapshot_time=float(snapshot_time),
        dt=float(dt),
        dimension=int(matrix.shape[0]),
        spectral_radius=float(onp.max(radii_cpu)),
        unstable_count=int(onp.count_nonzero(radii_cpu > 1.0 + 1.0e-10)),
        max_real_part=float(onp.max(eigenvalues_cpu.real)),
        max_imag_abs=float(onp.max(onp.abs(eigenvalues_cpu.imag))),
        eigenvalues=[(float(value.real), float(value.imag))
                     for value in eigenvalues_cpu],
    )


def run_spectra(args: argparse.Namespace) -> tuple[dict, str, str]:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax,
                     args.velocity_space)
    snapshot = generate_snapshot(grid,
                                 args.alpha,
                                 args.dt,
                                 args.snapshot_time,
                                 args.predictor,
                                 args.subspace_rank,
                                 args.basis_tolerance)
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    step_by_method = {
        "full": lambda state: one_step_full(grid, snapshot, args.dt, state),
        "cubic": lambda state: one_step_cubic(grid, snapshot, args.dt, state,
                                              args.predictor),
        "galerkin": lambda state: one_step_galerkin(
            grid,
            snapshot,
            args.dt,
            state,
            args.predictor,
            args.response_theta,
            args.response_ridge,
        ),
        "am4": lambda state: one_step_am4(grid, snapshot, args.dt, state),
    }
    results: list[SpectrumResult] = []
    for method in methods:
        matrix = dense_jacobian(step_by_method[method], snapshot.state,
                                args.epsilon)
        results.append(spectrum_result(method, snapshot.time, args.dt, matrix))

    payload = {
        "config": {
            "nx": args.nx,
            "nv": args.nv,
            "k_wave": args.k_wave,
            "vmax": args.vmax,
            "velocity_space": args.velocity_space,
            "alpha": args.alpha,
            "dt": args.dt,
            "snapshot_time": snapshot.time,
            "dealiasing": "two_thirds",
            "predictor": args.predictor,
            "subspace_rank": args.subspace_rank,
            "actual_memory_rank": len(snapshot.memory.fields),
            "response_theta": args.response_theta,
            "response_ridge": args.response_ridge,
        },
        "results": [asdict(result) for result in results],
    }

    output = args.output or os.path.join(
        tempfile.gettempdir(), "nonlinear_landau_frozen_spectrum.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    plot = args.plot or os.path.join(
        tempfile.gettempdir(), "nonlinear_landau_frozen_spectrum.png")
    plot_spectra(results, plot)
    return payload, output, plot


def plot_spectra(results: list[SpectrumResult], path: str) -> None:
    import matplotlib.pyplot as plt

    cols = min(len(results), 4)
    rows = int(math.ceil(len(results) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.6 * rows),
                             squeeze=False, constrained_layout=True)
    theta = onp.linspace(0.0, 2.0 * math.pi, 512)
    unit_x = onp.cos(theta)
    unit_y = onp.sin(theta)
    for axis, result in zip(axes.ravel(), results):
        eig = onp.asarray(result.eigenvalues)
        axis.plot(unit_x, unit_y, color="black", lw=0.9, ls="--")
        axis.scatter(eig[:, 0], eig[:, 1], s=11, alpha=0.72)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(
            f"{result.method}: rho={result.spectral_radius:.4f}, "
            f"unstable={result.unstable_count}")
        axis.set_xlabel(r"$\Re\lambda(G)$")
        axis.set_ylabel(r"$\Im\lambda(G)$")
        axis.grid(alpha=0.25)
    for axis in axes.ravel()[len(results):]:
        axis.axis("off")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dense frozen-state spectra for nonlinear Landau damping.")
    parser.add_argument("--methods", default="full,cubic,galerkin,am4")
    parser.add_argument("--nx", type=int, default=8)
    parser.add_argument("--nv", type=int, default=12)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--velocity-space",
                        choices=("hermite", "fourier"),
                        default="hermite")
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--snapshot-time", type=float, default=1.0)
    parser.add_argument("--predictor", choices=list(PREDICTOR_ORDER),
                        default="cubic")
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--basis-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--response-theta", type=float, default=1.0)
    parser.add_argument("--response-ridge", type=float, default=1.0e-10)
    parser.add_argument("--epsilon", type=float, default=1.0e-7)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None,
                        help=("Array backend for numerical kernels. Defaults "
                              "to KINETIC_TIME_SCHEMES_ARRAY_BACKEND or numpy."))
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload, output, plot = run_spectra(args)
    print(f"Wrote {output}")
    print(f"Wrote {plot}")
    print(f"actual_memory_rank={payload['config']['actual_memory_rank']}")
    for result in payload["results"]:
        print(
            f"{result['method']:8s} rho={result['spectral_radius']:.6e} "
            f"unstable={result['unstable_count']}/{result['dimension']}"
        )


if __name__ == "__main__":
    main()
