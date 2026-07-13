"""BGK capture protocol for a phase-space-lens hotspot.

This benchmark tests a stricter version of "focus and hold":

1. create a positive phase-space-lens initial state,
2. ramp up a centered external trapping potential near the focus time,
3. hold for a configurable interval,
4. ramp the external trap back down,
5. diagnose whether the released state behaves like a self-consistent BGK
   island rather than a transient caustic.

The key output is not only peak density, but retention after release,
central trapped kinetic-energy fraction, a scatter-based BGK invariant fit
error, external work, positivity, and Hermite tail growth.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as onp

from ...array_backend import asnumpy, np, set_backend, to_scalar
from .controlled_storage_mvp import port_power_into_plasma
from .direct_bgk_storage import project_physical_to_hermite, trapezoid
from .frozen_spectrum import (
    Array,
    Grid,
    full_rk4_step,
    hermite_multiply_v,
    hermite_multiply_v2_moment,
    make_grid,
    make_streaming_factor,
    poisson_field,
    reconstruct_hermite_distribution,
    time_step_rk4,
)
from .phase_space_lens_hotspot import (
    integrate_signed_work,
    lens_amplitudes,
    lens_flow,
    lens_physical,
    smoothstep,
)
from .bgk_trap_lens_hotspot import shifted_self_consistent_bgk_physical
from .storage_mvp import (
    electric_energy,
    mass,
    min_distribution_value,
    parse_float_list,
    storage_tail_fractions,
    total_energy,
)


@dataclass
class CaptureSample:
    time: float
    envelope: float
    max_density: float
    density_contrast: float
    density_peak_x: float
    max_local_excess_energy: float
    max_e2: float
    total_electric_energy: float
    total_energy: float
    trap_power_into_plasma: float
    cumulative_trap_work: float
    injected_trap_work: float
    extracted_trap_work: float
    central_trapped_mass_fraction: float
    central_trapped_kinetic_fraction: float
    bgk_invariant_fit_error: float
    mass: float
    min_f: float
    high_v_fraction: float


@dataclass
class CaptureResult:
    initial_family: str
    initial_bgk_depth: float
    density_fit_relative_error: float
    passing_scale: float
    focus_time_design: float
    focus_x: float
    sigma_v: float
    lens_strength: float
    u2_ratio: float
    u1: float
    u2: float
    max_flow: float
    hold_potential_depth: float
    hold_ramp_start: float
    hold_ramp_end: float
    hold_release_start: float
    hold_release_end: float
    estimated_bounce_period: float
    post_release_bounce_periods: float
    initial_max_density: float
    peak_max_density: float
    peak_density_gain_to_initial: float
    peak_time: float
    peak_x: float
    release_max_density: float
    final_max_density: float
    final_density_retention_to_peak: float
    final_density_retention_to_release: float
    min_density_retention_after_release: float
    release_trapped_kinetic_fraction: float
    final_trapped_kinetic_fraction: float
    max_trapped_kinetic_fraction: float
    release_bgk_fit_error: float
    final_bgk_fit_error: float
    min_bgk_fit_error_after_release: float
    cumulative_trap_work: float
    injected_trap_work: float
    extracted_trap_work: float
    max_energy_balance_error: float
    max_energy_drift: float
    max_mass_drift: float
    min_f: float
    max_high_v_fraction: float
    samples: list[CaptureSample]


def parse_optional_float(text: str) -> float | None:
    stripped = text.strip()
    if stripped.lower() in {"", "none", "auto"}:
        return None
    return float(stripped)


def capture_envelope(time: float,
                     *,
                     ramp_start: float,
                     ramp_end: float,
                     release_start: float,
                     release_end: float) -> float:
    if time <= ramp_start:
        return 0.0
    if time < ramp_end:
        return smoothstep((time - ramp_start) / max(ramp_end - ramp_start, 1.0e-15))
    if time <= release_start:
        return 1.0
    if time < release_end:
        return 1.0 - smoothstep(
            (time - release_start) / max(release_end - release_start, 1.0e-15)
        )
    return 0.0


def capture_trap_field(grid: Grid,
                       time: float,
                       *,
                       focus_x: float,
                       depth: float,
                       mode: int,
                       ramp_start: float,
                       ramp_end: float,
                       release_start: float,
                       release_end: float) -> Array:
    envelope = capture_envelope(
        time,
        ramp_start=ramp_start,
        ramp_end=ramp_end,
        release_start=release_start,
        release_end=release_end,
    )
    if depth == 0.0 or envelope == 0.0:
        return np.zeros(grid.nx, dtype=float)
    wave = mode * grid.k_wave
    theta = wave * (grid.x - focus_x)
    return depth * envelope * wave * np.sin(theta)


def lens_initial_state(grid: Grid,
                       *,
                       focus_x: float,
                       sigma_v: float,
                       density_amp: float,
                       density_phase: float,
                       u1: float,
                       u2: float,
                       projection_velocity_points: int) -> tuple[Array, dict[str, float]]:
    velocity = onp.linspace(
        -grid.vmax,
        grid.vmax,
        max(projection_velocity_points, 4 * grid.nv),
    )
    physical, diagnostics = lens_physical(
        onp.asarray(asnumpy(grid.x)),
        velocity,
        k_wave=grid.k_wave,
        focus_x=focus_x,
        sigma_v=sigma_v,
        density_amp=density_amp,
        density_phase=density_phase,
        u1=u1,
        u2=u2,
    )
    return project_physical_to_hermite(grid, physical, velocity), diagnostics


def shifted_bgk_initial_state(grid: Grid,
                              *,
                              focus_x: float,
                              focus_time: float,
                              sigma_v: float,
                              lens_strength: float,
                              u2_ratio: float,
                              potential_depth: float,
                              potential_sign: float,
                              mode: int,
                              trapped_basis_count: int,
                              passing_temperature: float,
                              fixed_passing_scale: float | None,
                              projection_velocity_points: int
                              ) -> tuple[Array, dict[str, float]]:
    u1, u2 = lens_amplitudes(grid.k_wave, focus_time, lens_strength, u2_ratio)
    x = onp.asarray(asnumpy(grid.x))
    flow = lens_flow(x, k_wave=grid.k_wave, focus_x=focus_x, u1=u1, u2=u2)
    velocity = onp.linspace(
        -grid.vmax,
        grid.vmax,
        max(projection_velocity_points, 4 * grid.nv),
    )
    physical, diagnostics = shifted_self_consistent_bgk_physical(
        grid,
        velocity,
        potential_depth=potential_depth,
        potential_sign=potential_sign,
        focus_x=focus_x,
        mode=mode,
        basis_count=trapped_basis_count,
        passing_temperature=max(passing_temperature, sigma_v * sigma_v),
        fixed_passing_scale=fixed_passing_scale,
        flow=flow,
    )
    diagnostics = {
        **diagnostics,
        "u1": float(u1),
        "u2": float(u2),
        "max_flow": float(onp.max(onp.abs(flow))),
    }
    return project_physical_to_hermite(grid, physical, velocity), diagnostics


def local_moments(grid: Grid, f: Array) -> tuple[Array, Array, Array, Array, Array]:
    density = f[:, 0]
    current = hermite_multiply_v(grid, f)[:, 0]
    second = hermite_multiply_v2_moment(grid, f)
    safe_density = np.maximum(density, 1.0e-14)
    flow = current / safe_density
    temperature = second / safe_density - flow * flow
    return density, current, second, flow, temperature


def potential_from_efield(grid: Grid, efield: Array) -> onp.ndarray:
    e_cpu = onp.asarray(asnumpy(efield))
    k_cpu = onp.asarray(asnumpy(grid.kx))
    e_hat = onp.fft.fft(e_cpu)
    phi_hat = onp.zeros_like(e_hat, dtype=complex)
    nonzero = onp.abs(k_cpu) > 1.0e-14
    phi_hat[nonzero] = 1j * e_hat[nonzero] / k_cpu[nonzero]
    return onp.fft.ifft(phi_hat).real


def periodic_distance(x: onp.ndarray, center: float, length: float) -> onp.ndarray:
    return onp.abs(((x - center + 0.5 * length) % length) - 0.5 * length)


def bgk_invariant_fit_error(hamiltonian: onp.ndarray,
                            physical: onp.ndarray,
                            *,
                            bin_count: int) -> float:
    h = hamiltonian.ravel()
    f = physical.ravel()
    finite = onp.isfinite(h) & onp.isfinite(f)
    if int(onp.count_nonzero(finite)) < max(16, bin_count):
        return math.inf
    h = h[finite]
    f = f[finite]
    lo, hi = onp.percentile(h, [0.5, 99.5])
    if not onp.isfinite(lo) or not onp.isfinite(hi) or hi <= lo:
        return math.inf
    bins = onp.linspace(lo, hi, bin_count + 1)
    indices = onp.clip(onp.digitize(h, bins) - 1, 0, bin_count - 1)
    means = onp.zeros(bin_count)
    counts = onp.bincount(indices, minlength=bin_count)
    sums = onp.bincount(indices, weights=f, minlength=bin_count)
    valid = counts > 0
    means[valid] = sums[valid] / counts[valid]
    fitted = means[indices]
    numerator = float(onp.mean((f - fitted) ** 2))
    denominator = float(onp.mean(f ** 2))
    return math.sqrt(numerator / max(denominator, 1.0e-300))


def capture_diagnostics(grid: Grid,
                        f: Array,
                        *,
                        focus_x: float,
                        central_width_fraction: float,
                        velocity_points: int,
                        bgk_fit_bins: int) -> tuple[float, float, float]:
    efield, _charge = poisson_field(grid, f)
    phi = potential_from_efield(grid, efield)
    psi = phi - float(onp.min(phi))
    velocity_cpu = onp.linspace(-grid.vmax, grid.vmax, max(velocity_points, 4 * grid.nv))
    velocity, physical_backend = reconstruct_hermite_distribution(
        grid,
        f,
        velocity=np.asarray(velocity_cpu),
    )
    physical = onp.asarray(asnumpy(physical_backend))
    v = onp.asarray(asnumpy(velocity))
    x = onp.asarray(asnumpy(grid.x))
    domain_length = grid.dx * grid.nx
    central_width = central_width_fraction * domain_length
    central = periodic_distance(x, focus_x, domain_length) <= 0.5 * central_width
    trapped = 0.5 * v[None, :] ** 2 < psi[:, None]
    positive = onp.maximum(physical, 0.0)
    density = trapezoid(positive, v, axis=1)
    kinetic_density = trapezoid(0.5 * v[None, :] ** 2 * positive, v, axis=1)
    trapped_density = trapezoid(onp.where(trapped, positive, 0.0), v, axis=1)
    trapped_kinetic_density = trapezoid(
        onp.where(trapped, 0.5 * v[None, :] ** 2 * positive, 0.0),
        v,
        axis=1,
    )
    total_mass = grid.dx * float(onp.sum(density))
    total_kinetic = grid.dx * float(onp.sum(kinetic_density))
    central_trapped_mass = grid.dx * float(onp.sum(trapped_density[central]))
    central_trapped_kinetic = grid.dx * float(onp.sum(trapped_kinetic_density[central]))
    hamiltonian = 0.5 * v[None, :] ** 2 - psi[:, None]
    return (
        central_trapped_mass / max(total_mass, 1.0e-300),
        central_trapped_kinetic / max(total_kinetic, 1.0e-300),
        bgk_invariant_fit_error(hamiltonian, physical, bin_count=bgk_fit_bins),
    )


def sample_state(grid: Grid,
                 time: float,
                 f: Array,
                 *,
                 focus_x: float,
                 hold_depth: float,
                 hold_mode: int,
                 hold_ramp_start: float,
                 hold_ramp_end: float,
                 hold_release_start: float,
                 hold_release_end: float,
                 central_width_fraction: float,
                 diagnostic_velocity_points: int,
                 bgk_fit_bins: int,
                 do_capture_diagnostics: bool,
                 cumulative_trap_work: float,
                 injected_trap_work: float,
                 extracted_trap_work: float) -> CaptureSample:
    efield, _charge = poisson_field(grid, f)
    trap_field = capture_trap_field(
        grid,
        time,
        focus_x=focus_x,
        depth=hold_depth,
        mode=hold_mode,
        ramp_start=hold_ramp_start,
        ramp_end=hold_ramp_end,
        release_start=hold_release_start,
        release_end=hold_release_end,
    )
    density, _current, second, _flow, _temperature = local_moments(grid, f)
    local_excess = 0.5 * efield * efield + 0.5 * (second - 1.0)
    density_peak_index = int(to_scalar(np.argmax(density)))
    high_k, high_v = storage_tail_fractions(grid, f)
    density_min = to_scalar(np.min(density))
    density_max = to_scalar(np.max(density))
    if do_capture_diagnostics:
        trapped_mass, trapped_kinetic, fit_error = capture_diagnostics(
            grid,
            f,
            focus_x=focus_x,
            central_width_fraction=central_width_fraction,
            velocity_points=diagnostic_velocity_points,
            bgk_fit_bins=bgk_fit_bins,
        )
    else:
        trapped_mass = math.nan
        trapped_kinetic = math.nan
        fit_error = math.nan
    envelope = capture_envelope(
        time,
        ramp_start=hold_ramp_start,
        ramp_end=hold_ramp_end,
        release_start=hold_release_start,
        release_end=hold_release_end,
    )
    return CaptureSample(
        time=float(time),
        envelope=float(envelope),
        max_density=float(density_max),
        density_contrast=float(
            density_max / max(density_min, 1.0e-300)
            if density_min > 0.0 else math.inf
        ),
        density_peak_x=float(to_scalar(grid.x[density_peak_index])),
        max_local_excess_energy=float(to_scalar(np.max(local_excess))),
        max_e2=float(to_scalar(np.max(efield * efield))),
        total_electric_energy=electric_energy(grid, efield),
        total_energy=total_energy(grid, f, efield),
        trap_power_into_plasma=port_power_into_plasma(grid, f, trap_field),
        cumulative_trap_work=float(cumulative_trap_work),
        injected_trap_work=float(injected_trap_work),
        extracted_trap_work=float(extracted_trap_work),
        central_trapped_mass_fraction=float(trapped_mass),
        central_trapped_kinetic_fraction=float(trapped_kinetic),
        bgk_invariant_fit_error=float(fit_error),
        mass=mass(grid, f),
        min_f=min_distribution_value(grid, f),
        high_v_fraction=float(high_v),
    )


def controlled_step(grid: Grid,
                    time: float,
                    f: Array,
                    dt: float,
                    *,
                    focus_x: float,
                    hold_depth: float,
                    hold_mode: int,
                    hold_ramp_start: float,
                    hold_ramp_end: float,
                    hold_release_start: float,
                    hold_release_end: float,
                    streaming: object | None) -> Array:
    def field_at(stage_time: float, stage_f: Array) -> Array:
        self_efield, _charge = poisson_field(grid, stage_f, assume_dealiased=True)
        trap = capture_trap_field(
            grid,
            stage_time,
            focus_x=focus_x,
            depth=hold_depth,
            mode=hold_mode,
            ramp_start=hold_ramp_start,
            ramp_end=hold_ramp_end,
            release_start=hold_release_start,
            release_end=hold_release_end,
        )
        return self_efield + trap

    return time_step_rk4(
        grid,
        time,
        f,
        dt,
        field_at,
        time_integrator="integrating-factor",
        streaming=streaming,
    )


def nearest_sample(samples: list[CaptureSample], time: float) -> CaptureSample:
    return min(samples, key=lambda item: abs(item.time - time))


def run_case(grid: Grid,
             streaming: object,
             *,
             initial_family: str,
             initial_bgk_depth: float,
             focus_time: float,
             focus_x: float,
             sigma_v: float,
             lens_strength: float,
             u2_ratio: float,
             hold_depth: float,
             args: argparse.Namespace) -> CaptureResult:
    u1, u2 = lens_amplitudes(grid.k_wave, focus_time, lens_strength, u2_ratio)
    if initial_family == "lens":
        f, diagnostics = lens_initial_state(
            grid,
            focus_x=focus_x,
            sigma_v=sigma_v,
            density_amp=args.density_amp,
            density_phase=args.density_phase,
            u1=u1,
            u2=u2,
            projection_velocity_points=args.projection_velocity_points,
        )
        diagnostics = {
            **diagnostics,
            "density_fit_relative_error": 0.0,
            "passing_scale": 1.0,
        }
    elif initial_family == "shifted-bgk":
        f, diagnostics = shifted_bgk_initial_state(
            grid,
            focus_x=focus_x,
            focus_time=focus_time,
            sigma_v=sigma_v,
            lens_strength=lens_strength,
            u2_ratio=u2_ratio,
            potential_depth=initial_bgk_depth,
            potential_sign=args.initial_bgk_sign,
            mode=args.initial_bgk_mode,
            trapped_basis_count=args.trapped_basis_count,
            passing_temperature=args.passing_temperature,
            fixed_passing_scale=parse_optional_float(args.fixed_passing_scale),
            projection_velocity_points=args.projection_velocity_points,
        )
    else:
        raise ValueError(f"unknown initial family: {initial_family!r}")
    hold_ramp_start = (
        args.hold_ramp_start
        if args.hold_ramp_start is not None
        else max(0.0, focus_time - args.pre_focus_ramp_window)
    )
    hold_ramp_end = (
        args.hold_ramp_end
        if args.hold_ramp_end is not None
        else focus_time + args.post_focus_ramp_lag
    )
    release_start = (
        args.hold_release_start
        if args.hold_release_start is not None
        else hold_ramp_end + args.hold_duration
    )
    release_end = (
        args.hold_release_end
        if args.hold_release_end is not None
        else release_start + args.release_ramp_window
    )
    tfinal = args.tfinal if args.tfinal is not None else release_end + args.post_release_window
    steps = math.ceil(tfinal / args.dt)
    initial_mass = mass(grid, f)
    samples: list[CaptureSample] = []
    time = 0.0
    cumulative_trap_work = 0.0
    injected_trap_work = 0.0
    extracted_trap_work = 0.0
    key_steps = {
        0,
        steps,
        max(0, min(steps, round(focus_time / args.dt))),
        max(0, min(steps, round(hold_ramp_end / args.dt))),
        max(0, min(steps, round(release_start / args.dt))),
        max(0, min(steps, round(release_end / args.dt))),
    }
    for step in range(steps + 1):
        should_sample = step % args.record_every == 0 or step in key_steps
        if should_sample:
            do_capture_diagnostics = (
                args.capture_diagnostics_mode == "all"
                or step in key_steps
            )
            samples.append(
                sample_state(
                    grid,
                    time,
                    f,
                    focus_x=focus_x,
                    hold_depth=hold_depth,
                    hold_mode=args.hold_mode,
                    hold_ramp_start=hold_ramp_start,
                    hold_ramp_end=hold_ramp_end,
                    hold_release_start=release_start,
                    hold_release_end=release_end,
                    central_width_fraction=args.central_width_fraction,
                    diagnostic_velocity_points=args.diagnostic_velocity_points,
                    bgk_fit_bins=args.bgk_fit_bins,
                    do_capture_diagnostics=do_capture_diagnostics,
                    cumulative_trap_work=cumulative_trap_work,
                    injected_trap_work=injected_trap_work,
                    extracted_trap_work=extracted_trap_work,
                )
            )
        if step == steps:
            break
        trap0 = capture_trap_field(
            grid,
            time,
            focus_x=focus_x,
            depth=hold_depth,
            mode=args.hold_mode,
            ramp_start=hold_ramp_start,
            ramp_end=hold_ramp_end,
            release_start=release_start,
            release_end=release_end,
        )
        p0 = port_power_into_plasma(grid, f, trap0)
        if hold_depth == 0.0:
            next_f = full_rk4_step(
                grid,
                time,
                f,
                args.dt,
                time_integrator="integrating-factor",
                streaming=streaming,
            )
        else:
            next_f = controlled_step(
                grid,
                time,
                f,
                args.dt,
                focus_x=focus_x,
                hold_depth=hold_depth,
                hold_mode=args.hold_mode,
                hold_ramp_start=hold_ramp_start,
                hold_ramp_end=hold_ramp_end,
                hold_release_start=release_start,
                hold_release_end=release_end,
                streaming=streaming,
            )
        next_time = time + args.dt
        trap1 = capture_trap_field(
            grid,
            next_time,
            focus_x=focus_x,
            depth=hold_depth,
            mode=args.hold_mode,
            ramp_start=hold_ramp_start,
            ramp_end=hold_ramp_end,
            release_start=release_start,
            release_end=release_end,
        )
        p1 = port_power_into_plasma(grid, next_f, trap1)
        work, injected, extracted = integrate_signed_work(args.dt, p0, p1)
        cumulative_trap_work += work
        injected_trap_work += injected
        extracted_trap_work += extracted
        f = next_f
        time = next_time

    initial = samples[0]
    peak = max(samples, key=lambda item: item.max_density)
    release = nearest_sample(samples, release_end)
    final = samples[-1]
    after_release = [
        sample for sample in samples
        if sample.time >= release_end - 1.0e-12
    ] or [final]
    trapped_values = [
        sample.central_trapped_kinetic_fraction
        for sample in samples
        if math.isfinite(sample.central_trapped_kinetic_fraction)
    ]
    bgk_fit_after_release = [
        sample.bgk_invariant_fit_error
        for sample in after_release
        if math.isfinite(sample.bgk_invariant_fit_error)
    ]
    peak_density = max(peak.max_density, 1.0e-300)
    release_density = max(release.max_density, 1.0e-300)
    wave = args.hold_mode * grid.k_wave
    estimated_bounce_period = (
        2.0 * math.pi / (wave * math.sqrt(hold_depth))
        if hold_depth > 0.0 and wave > 0.0 else math.inf
    )
    post_release_bounce_periods = (
        max(tfinal - release_end, 0.0) / estimated_bounce_period
        if math.isfinite(estimated_bounce_period) else 0.0
    )
    max_energy_balance_error = max(
        abs((sample.total_energy - initial.total_energy) - sample.cumulative_trap_work)
        for sample in samples
    )
    return CaptureResult(
        initial_family=initial_family,
        initial_bgk_depth=float(initial_bgk_depth),
        density_fit_relative_error=float(diagnostics["density_fit_relative_error"]),
        passing_scale=float(diagnostics["passing_scale"]),
        focus_time_design=float(focus_time),
        focus_x=float(focus_x),
        sigma_v=float(sigma_v),
        lens_strength=float(lens_strength),
        u2_ratio=float(u2_ratio),
        u1=float(u1),
        u2=float(u2),
        max_flow=float(diagnostics["max_flow"]),
        hold_potential_depth=float(hold_depth),
        hold_ramp_start=float(hold_ramp_start),
        hold_ramp_end=float(hold_ramp_end),
        hold_release_start=float(release_start),
        hold_release_end=float(release_end),
        estimated_bounce_period=float(estimated_bounce_period),
        post_release_bounce_periods=float(post_release_bounce_periods),
        initial_max_density=float(initial.max_density),
        peak_max_density=float(peak.max_density),
        peak_density_gain_to_initial=float(
            peak.max_density / max(initial.max_density, 1.0e-300)
        ),
        peak_time=float(peak.time),
        peak_x=float(peak.density_peak_x),
        release_max_density=float(release.max_density),
        final_max_density=float(final.max_density),
        final_density_retention_to_peak=float(final.max_density / peak_density),
        final_density_retention_to_release=float(final.max_density / release_density),
        min_density_retention_after_release=float(
            min(sample.max_density / peak_density for sample in after_release)
        ),
        release_trapped_kinetic_fraction=float(release.central_trapped_kinetic_fraction),
        final_trapped_kinetic_fraction=float(final.central_trapped_kinetic_fraction),
        max_trapped_kinetic_fraction=float(
            max(trapped_values) if trapped_values else math.nan
        ),
        release_bgk_fit_error=float(release.bgk_invariant_fit_error),
        final_bgk_fit_error=float(final.bgk_invariant_fit_error),
        min_bgk_fit_error_after_release=float(
            min(bgk_fit_after_release) if bgk_fit_after_release else math.nan
        ),
        cumulative_trap_work=float(cumulative_trap_work),
        injected_trap_work=float(injected_trap_work),
        extracted_trap_work=float(extracted_trap_work),
        max_energy_balance_error=float(max_energy_balance_error),
        max_energy_drift=float(
            max(abs(sample.total_energy - initial.total_energy) for sample in samples)
        ),
        max_mass_drift=float(max(abs(sample.mass - initial_mass) for sample in samples)),
        min_f=float(min(sample.min_f for sample in samples)),
        max_high_v_fraction=float(max(sample.high_v_fraction for sample in samples)),
        samples=samples,
    )


def clean_metric(item: dict) -> float:
    if item["min_f"] < -1.0e-3:
        return -math.inf
    if item["max_high_v_fraction"] > 2.0e-2:
        return -math.inf
    if item["max_energy_balance_error"] > 2.0e-4:
        return -math.inf
    return (
        item["final_density_retention_to_peak"]
        * (1.0 + item["final_trapped_kinetic_fraction"])
        / (1.0 + item["final_bgk_fit_error"])
    )


def retention_metric(item: dict) -> float:
    return (
        item["final_density_retention_to_peak"]
        * (1.0 + item["final_trapped_kinetic_fraction"])
        / (1.0 + item["final_bgk_fit_error"])
    )


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def write_plot(path: str, payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    results = payload["results"]
    x_values = list(range(1, len(results) + 1))
    labels = [
        (
            f"{item['initial_family']},"
            f"B={item['initial_bgk_depth']:g},"
            f"D={item['hold_potential_depth']:g}"
        )
        for item in results
    ]
    best = max(results, key=retention_metric)
    times = [sample["time"] for sample in best["samples"]]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), constrained_layout=True)
    axes[0, 0].plot(
        x_values,
        [item["peak_density_gain_to_initial"] for item in results],
        "o-",
        label="peak / initial",
    )
    axes[0, 0].plot(
        x_values,
        [item["final_density_retention_to_peak"] for item in results],
        "s-",
        label="final / peak",
    )
    axes[0, 0].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[0, 0].set_title("Focusing and release retention")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend()

    axes[0, 1].plot(
        x_values,
        [item["final_trapped_kinetic_fraction"] for item in results],
        "o-",
        label="final trapped kinetic fraction",
    )
    axes[0, 1].plot(
        x_values,
        [item["final_bgk_fit_error"] for item in results],
        "s-",
        label="final BGK fit error",
    )
    axes[0, 1].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[0, 1].set_title("BGK capture diagnostics")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend()

    axes[1, 0].plot(times, [sample["max_density"] for sample in best["samples"]], label="max density")
    axes[1, 0].plot(times, [sample["density_contrast"] for sample in best["samples"]], label="density contrast")
    axes[1, 0].plot(times, [sample["envelope"] for sample in best["samples"]], "k:", label="trap envelope")
    axes[1, 0].axvline(best["hold_release_end"], color="tab:red", lw=0.8, ls=":")
    axes[1, 0].set_title("Best trace")
    axes[1, 0].set_xlabel("time")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    axes[1, 1].plot(
        times,
        [sample["central_trapped_kinetic_fraction"] for sample in best["samples"]],
        label="trapped kinetic fraction",
    )
    axes[1, 1].plot(
        times,
        [sample["bgk_invariant_fit_error"] for sample in best["samples"]],
        label="BGK fit error",
    )
    axes[1, 1].plot(
        times,
        [sample["high_v_fraction"] for sample in best["samples"]],
        label="Hermite tail",
    )
    axes[1, 1].set_title("Numerical and capture quality")
    axes[1, 1].set_xlabel("time")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def collect_gif_frames(args: argparse.Namespace,
                       case: dict) -> list[dict]:
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax, "hermite")
    streaming = make_streaming_factor(
        grid,
        operator_cache_max_bytes=int(
            max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
        ),
    )
    if case["initial_family"] == "lens":
        f, _diagnostics = lens_initial_state(
            grid,
            focus_x=case["focus_x"],
            sigma_v=case["sigma_v"],
            density_amp=args.density_amp,
            density_phase=args.density_phase,
            u1=case["u1"],
            u2=case["u2"],
            projection_velocity_points=args.projection_velocity_points,
        )
    elif case["initial_family"] == "shifted-bgk":
        f, _diagnostics = shifted_bgk_initial_state(
            grid,
            focus_x=case["focus_x"],
            focus_time=case["focus_time_design"],
            sigma_v=case["sigma_v"],
            lens_strength=case["lens_strength"],
            u2_ratio=case["u2_ratio"],
            potential_depth=case["initial_bgk_depth"],
            potential_sign=args.initial_bgk_sign,
            mode=args.initial_bgk_mode,
            trapped_basis_count=args.trapped_basis_count,
            passing_temperature=args.passing_temperature,
            fixed_passing_scale=parse_optional_float(args.fixed_passing_scale),
            projection_velocity_points=args.projection_velocity_points,
        )
    else:
        raise ValueError(f"unknown initial family: {case['initial_family']!r}")

    tfinal = args.tfinal if args.tfinal is not None else (
        case["hold_release_end"] + args.post_release_window
    )
    steps = math.ceil(tfinal / args.dt)
    velocity_cpu = onp.linspace(-args.vmax, args.vmax, args.gif_velocity_points)
    velocity = np.asarray(velocity_cpu)
    frames: list[dict] = []
    time = 0.0
    gif_every = max(args.gif_every, 1)
    for step in range(steps + 1):
        if step % gif_every == 0 or step == steps:
            efield, _charge = poisson_field(grid, f)
            density, _current, second, flow, temperature = local_moments(grid, f)
            local_excess = 0.5 * efield * efield + 0.5 * (second - 1.0)
            _velocity, physical = reconstruct_hermite_distribution(
                grid,
                f,
                velocity=velocity,
            )
            high_k, high_v = storage_tail_fractions(grid, f)
            envelope = capture_envelope(
                time,
                ramp_start=case["hold_ramp_start"],
                ramp_end=case["hold_ramp_end"],
                release_start=case["hold_release_start"],
                release_end=case["hold_release_end"],
            )
            frames.append({
                "time": float(time),
                "x": onp.asarray(asnumpy(grid.x)),
                "velocity": velocity_cpu,
                "physical": onp.asarray(asnumpy(physical)).T,
                "density": onp.asarray(asnumpy(density)),
                "temperature": onp.asarray(asnumpy(temperature)),
                "flow": onp.asarray(asnumpy(flow)),
                "efield": onp.asarray(asnumpy(efield)),
                "local_excess": onp.asarray(asnumpy(local_excess)),
                "trap_envelope": float(envelope),
                "min_f": float(onp.min(onp.asarray(asnumpy(physical)))),
                "high_k_fraction": float(high_k),
                "high_v_fraction": float(high_v),
            })
        if step == steps:
            break
        if case["hold_potential_depth"] == 0.0:
            f = full_rk4_step(
                grid,
                time,
                f,
                args.dt,
                time_integrator="integrating-factor",
                streaming=streaming,
            )
        else:
            f = controlled_step(
                grid,
                time,
                f,
                args.dt,
                focus_x=case["focus_x"],
                hold_depth=case["hold_potential_depth"],
                hold_mode=args.hold_mode,
                hold_ramp_start=case["hold_ramp_start"],
                hold_ramp_end=case["hold_ramp_end"],
                hold_release_start=case["hold_release_start"],
                hold_release_end=case["hold_release_end"],
                streaming=streaming,
            )
        time += args.dt
    return frames


def write_gif(path: str,
              args: argparse.Namespace,
              payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    case = payload["best_retention"]
    frames = collect_gif_frames(args, case)
    if not frames:
        raise ValueError("no frames collected for GIF")

    all_f = onp.concatenate([frame["physical"].ravel() for frame in frames])
    finite_f = all_f[onp.isfinite(all_f)]
    f_vmin, f_vmax = onp.percentile(finite_f, [1.0, 99.5])
    if abs(f_vmax - f_vmin) < 1.0e-14:
        f_vmax = f_vmin + 1.0e-14
    density_max = max(float(onp.max(frame["density"])) for frame in frames)
    temperature_max = max(float(onp.max(frame["temperature"])) for frame in frames)
    flow_abs_max = max(float(onp.max(onp.abs(frame["flow"]))) for frame in frames)
    e_abs_max = max(float(onp.max(onp.abs(frame["efield"]))) for frame in frames)
    excess_min = min(float(onp.min(frame["local_excess"])) for frame in frames)
    excess_max = max(float(onp.max(frame["local_excess"])) for frame in frames)
    x = frames[0]["x"]
    velocity = frames[0]["velocity"]
    extent = [float(x[0]), float(x[-1]), float(velocity[0]), float(velocity[-1])]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), constrained_layout=True)
    image = axes[0, 0].imshow(
        frames[0]["physical"],
        origin="lower",
        aspect="auto",
        extent=extent,
        vmin=f_vmin,
        vmax=f_vmax,
        cmap="viridis",
    )
    axes[0, 0].set_title("phase-space f(x,v)")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("v")
    fig.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.04)

    density_line, = axes[0, 1].plot(x, frames[0]["density"], label="density")
    temp_line, = axes[0, 1].plot(x, frames[0]["temperature"], label="temperature")
    trap_line, = axes[0, 1].plot(
        x,
        frames[0]["trap_envelope"] * onp.ones_like(x),
        "k:",
        label="trap envelope",
    )
    axes[0, 1].set_ylim(0.0, 1.08 * max(density_max, temperature_max, 1.0))
    axes[0, 1].set_title("moments")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(loc="upper right")

    flow_line, = axes[1, 0].plot(x, frames[0]["flow"], label="flow")
    e_line, = axes[1, 0].plot(x, frames[0]["efield"], label="E")
    axes[1, 0].set_ylim(
        -1.1 * max(flow_abs_max, e_abs_max, 1.0e-12),
        1.1 * max(flow_abs_max, e_abs_max, 1.0e-12),
    )
    axes[1, 0].set_title("flow and electric field")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(loc="upper right")

    excess_line, = axes[1, 1].plot(x, frames[0]["local_excess"], color="tab:red")
    axes[1, 1].set_ylim(
        excess_min - 0.05 * max(excess_max - excess_min, 1.0e-12),
        excess_max + 0.05 * max(excess_max - excess_min, 1.0e-12),
    )
    axes[1, 1].set_title("local excess energy")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].grid(alpha=0.25)
    title = fig.suptitle("")

    def update(index: int):
        frame = frames[index]
        image.set_data(frame["physical"])
        density_line.set_ydata(frame["density"])
        temp_line.set_ydata(frame["temperature"])
        trap_line.set_ydata(frame["trap_envelope"] * onp.ones_like(x))
        flow_line.set_ydata(frame["flow"])
        e_line.set_ydata(frame["efield"])
        excess_line.set_ydata(frame["local_excess"])
        title.set_text(
            f"BGK capture  t={frame['time']:.3f}  "
            f"max n={onp.max(frame['density']):.3f}  "
            f"trap={frame['trap_envelope']:.2f}  "
            f"min f={frame['min_f']:.2e}  "
            f"Hermite tail={frame['high_v_fraction']:.2e}"
        )
        return (
            image,
            density_line,
            temp_line,
            trap_line,
            flow_line,
            e_line,
            excess_line,
            title,
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=args.gif_interval_ms,
        blit=False,
    )
    animation.save(path, writer=PillowWriter(fps=args.gif_fps))
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax, "hermite")
    domain_length = 2.0 * math.pi / args.k_wave
    focus_x = 0.5 * domain_length if args.focus_x is None else args.focus_x
    streaming = make_streaming_factor(
        grid,
        operator_cache_max_bytes=int(
            max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
        ),
    )
    focus_times = parse_float_list(args.focus_time_values)
    sigma_values = parse_float_list(args.sigma_v_values)
    lens_strengths = parse_float_list(args.lens_strength_values)
    u2_ratios = parse_float_list(args.u2_ratio_values)
    hold_depths = parse_float_list(args.hold_potential_depth_values)
    initial_families = [
        item.strip()
        for item in args.initial_families.split(",")
        if item.strip()
    ]
    initial_bgk_depths = parse_float_list(args.initial_bgk_depth_values)
    results = [
        run_case(
            grid,
            streaming,
            initial_family=initial_family,
            initial_bgk_depth=initial_bgk_depth,
            focus_time=focus_time,
            focus_x=focus_x,
            sigma_v=sigma_v,
            lens_strength=lens_strength,
            u2_ratio=u2_ratio,
            hold_depth=hold_depth,
            args=args,
        )
        for focus_time in focus_times
        for sigma_v in sigma_values
        for lens_strength in lens_strengths
        for u2_ratio in u2_ratios
        for initial_family in initial_families
        for initial_bgk_depth in (
            initial_bgk_depths if initial_family == "shifted-bgk" else [0.0]
        )
        for hold_depth in hold_depths
    ]
    serialized_results = [
        {
            **asdict(result),
            "samples": [asdict(sample) for sample in result.samples],
        }
        for result in results
    ]
    best_clean_index = max(
        range(len(serialized_results)),
        key=lambda index: clean_metric(serialized_results[index]),
    )
    best_retention_index = max(
        range(len(serialized_results)),
        key=lambda index: retention_metric(serialized_results[index]),
    )
    return {
        "config": {
            "nx": args.nx,
            "nv": args.nv,
            "k_wave": args.k_wave,
            "vmax": args.vmax,
            "velocity_space": "hermite",
            "time_integrator": "integrating-factor",
            "streaming_operator_cache_mb": args.streaming_operator_cache_mb,
            "streaming_operator_cache_used_mb": (
                streaming.operator_cache_bytes / (1024 * 1024)
            ),
            "dt": args.dt,
            "tfinal": args.tfinal,
            "focus_x": focus_x,
            "density_amp": args.density_amp,
            "density_phase": args.density_phase,
            "focus_time_values": focus_times,
            "sigma_v_values": sigma_values,
            "lens_strength_values": lens_strengths,
            "u2_ratio_values": u2_ratios,
            "initial_families": initial_families,
            "initial_bgk_depth_values": initial_bgk_depths,
            "initial_bgk_sign": args.initial_bgk_sign,
            "initial_bgk_mode": args.initial_bgk_mode,
            "hold_potential_depth_values": hold_depths,
            "pre_focus_ramp_window": args.pre_focus_ramp_window,
            "post_focus_ramp_lag": args.post_focus_ramp_lag,
            "hold_duration": args.hold_duration,
            "release_ramp_window": args.release_ramp_window,
            "post_release_window": args.post_release_window,
            "hold_mode": args.hold_mode,
            "central_width_fraction": args.central_width_fraction,
            "trapped_basis_count": args.trapped_basis_count,
            "passing_temperature": args.passing_temperature,
            "fixed_passing_scale": args.fixed_passing_scale,
            "projection_velocity_points": args.projection_velocity_points,
            "diagnostic_velocity_points": args.diagnostic_velocity_points,
            "bgk_fit_bins": args.bgk_fit_bins,
            "capture_diagnostics_mode": args.capture_diagnostics_mode,
            "record_every": args.record_every,
            "clean_thresholds": {
                "min_f_floor": -1.0e-3,
                "max_high_v_fraction": 2.0e-2,
                "max_energy_balance_error": 2.0e-4,
            },
        },
        "best_clean_index": best_clean_index,
        "best_clean": serialized_results[best_clean_index],
        "best_retention_index": best_retention_index,
        "best_retention": serialized_results[best_retention_index],
        "results": serialized_results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=48)
    parser.add_argument("--nv", type=int, default=160)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=8.0)
    parser.add_argument("--dt", type=float, default=0.0025)
    parser.add_argument("--tfinal", type=float, default=None)
    parser.add_argument("--focus-x", type=float, default=None)
    parser.add_argument("--focus-time-values", default="0.75")
    parser.add_argument("--sigma-v-values", default="0.75")
    parser.add_argument("--lens-strength-values", default="1.0")
    parser.add_argument("--u2-ratio-values", default="0.0")
    parser.add_argument("--density-amp", type=float, default=0.0)
    parser.add_argument("--density-phase", type=float, default=0.0)
    parser.add_argument("--initial-families", default="lens")
    parser.add_argument("--initial-bgk-depth-values", default="0.1")
    parser.add_argument("--initial-bgk-sign", type=float, default=1.0)
    parser.add_argument("--initial-bgk-mode", type=int, default=1)
    parser.add_argument("--hold-potential-depth-values", default="0.0,2.0,4.0,6.0")
    parser.add_argument("--hold-mode", type=int, default=1)
    parser.add_argument("--hold-ramp-start", type=parse_optional_float, default=None)
    parser.add_argument("--hold-ramp-end", type=parse_optional_float, default=None)
    parser.add_argument("--hold-release-start", type=parse_optional_float, default=None)
    parser.add_argument("--hold-release-end", type=parse_optional_float, default=None)
    parser.add_argument("--pre-focus-ramp-window", type=float, default=0.20)
    parser.add_argument("--post-focus-ramp-lag", type=float, default=0.15)
    parser.add_argument("--hold-duration", type=float, default=1.0)
    parser.add_argument("--release-ramp-window", type=float, default=0.8)
    parser.add_argument("--post-release-window", type=float, default=1.5)
    parser.add_argument("--central-width-fraction", type=float, default=0.25)
    parser.add_argument("--trapped-basis-count", type=int, default=32)
    parser.add_argument("--passing-temperature", type=float, default=0.5625)
    parser.add_argument("--fixed-passing-scale", default="none")
    parser.add_argument("--projection-velocity-points", type=int, default=1536)
    parser.add_argument("--diagnostic-velocity-points", type=int, default=512)
    parser.add_argument("--bgk-fit-bins", type=int, default=80)
    parser.add_argument("--capture-diagnostics-mode",
                        choices=("all", "release-final"),
                        default="all")
    parser.add_argument("--record-every", type=int, default=40)
    parser.add_argument("--streaming-operator-cache-mb", type=float, default=64.0)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--gif-every", type=int, default=80)
    parser.add_argument("--gif-fps", type=int, default=10)
    parser.add_argument("--gif-interval-ms", type=int, default=100)
    parser.add_argument("--gif-velocity-points", type=int, default=192)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_experiment(args)
    output = args.output or os.path.join(
        tempfile.gettempdir(),
        "nonlinear_landau_bgk_capture_hotspot.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")
    if args.gif:
        write_gif(args.gif, args, payload)
        print(f"Wrote {args.gif}")

    best = payload["best_retention"]
    print(
        f"best_retention family={best['initial_family']} "
        f"B={best['initial_bgk_depth']:.6g} "
        f"D={best['hold_potential_depth']:.6g} "
        f"T={best['focus_time_design']:.6g} "
        f"L={best['lens_strength']:.6g} "
        f"peak_gain={best['peak_density_gain_to_initial']:.6e} "
        f"final/peak={best['final_density_retention_to_peak']:.6e} "
        f"final/release={best['final_density_retention_to_release']:.6e} "
        f"release_t={best['hold_release_end']:.6g} "
        f"post_bounces={best['post_release_bounce_periods']:.6g} "
        f"fit0={best['density_fit_relative_error']:.6e} "
        f"trapK_final={best['final_trapped_kinetic_fraction']:.6e} "
        f"bgk_fit_final={best['final_bgk_fit_error']:.6e} "
        f"work={best['cumulative_trap_work']:.6e} "
        f"balance={best['max_energy_balance_error']:.6e} "
        f"min_f={best['min_f']:.6e} "
        f"tail={best['max_high_v_fraction']:.6e}"
    )
    for item in payload["results"]:
        print(
            f"family={item['initial_family']} "
            f"B={item['initial_bgk_depth']:.6g} "
            f"D={item['hold_potential_depth']:.6g} "
            f"L={item['lens_strength']:.6g} "
            f"peak_gain={item['peak_density_gain_to_initial']:.6e} "
            f"final/peak={item['final_density_retention_to_peak']:.6e} "
            f"final/release={item['final_density_retention_to_release']:.6e} "
            f"fit0={item['density_fit_relative_error']:.6e} "
            f"trapK_final={item['final_trapped_kinetic_fraction']:.6e} "
            f"bgk_fit_final={item['final_bgk_fit_error']:.6e} "
            f"min_ret_after_release={item['min_density_retention_after_release']:.6e} "
            f"work={item['cumulative_trap_work']:.6e} "
            f"balance={item['max_energy_balance_error']:.6e} "
            f"min_f={item['min_f']:.6e} "
            f"tail={item['max_high_v_fraction']:.6e}"
        )


if __name__ == "__main__":
    main()
