#!/usr/bin/env python3
"""Field-line tracing and grid mapping for equilibrium-domain masks."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
from jax.experimental import sparse as jsparse
from scipy import sparse
from scipy.spatial import cKDTree

jax.config.update("jax_enable_x64", True)

TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class EquilibriumField:
    r_axis: np.ndarray
    z_axis: np.ndarray
    psi: np.ndarray
    dpsi_dr: np.ndarray
    dpsi_dz: np.ndarray
    r_spacing: float
    z_spacing: float
    major_radius: float
    axis_btor: float
    poloidal_field_factor: float


@dataclass(frozen=True)
class DomainGrid:
    r: np.ndarray
    z: np.ndarray
    active_mask: np.ndarray
    ghost_mask: np.ndarray
    computational_mask: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class TraceResult:
    source_i: np.ndarray
    source_j: np.ndarray
    source_r: np.ndarray
    source_z: np.ndarray
    target_r: np.ndarray
    target_z: np.ndarray
    arclength: np.ndarray


@dataclass(frozen=True)
class DeviceTraceResult:
    source_i: np.ndarray
    source_j: np.ndarray
    source_r: np.ndarray
    source_z: np.ndarray
    target_r: jax.Array
    target_z: jax.Array
    arclength: jax.Array


def _read_metadata(h5: h5py.File) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if "metadata_json" in h5:
        raw = h5["metadata_json"][()]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        metadata.update(json.loads(str(raw)))
    for key, value in h5.attrs.items():
        metadata.setdefault(key, value.item() if hasattr(value, "item") else value)
    return metadata


def _attrs(group: netCDF4.Group) -> dict[str, Any]:
    return {name: group.getncattr(name) for name in group.ncattrs()}


def _uniform_spacing(axis: np.ndarray, name: str) -> float:
    axis = np.asarray(axis, dtype=np.float64)
    diffs = np.diff(axis)
    if axis.ndim != 1 or axis.size < 2 or np.any(diffs <= 0.0):
        raise ValueError(f"{name} axis must be a strictly increasing 1D array.")
    spacing = float(np.mean(diffs))
    if not np.allclose(diffs, spacing, rtol=1.0e-10, atol=1.0e-13):
        raise ValueError(f"{name} axis must be uniformly spaced for JAX field-line tracing.")
    return spacing


def _fourth_order_derivative(values: np.ndarray, spacing: float, *, axis: int) -> np.ndarray:
    deriv = np.gradient(values, spacing, axis=axis, edge_order=2)
    if values.shape[axis] < 5:
        return np.asarray(deriv, dtype=np.float64)
    slices = [slice(None)] * values.ndim
    center = [slice(None)] * values.ndim
    plus1 = [slice(None)] * values.ndim
    plus2 = [slice(None)] * values.ndim
    minus1 = [slice(None)] * values.ndim
    minus2 = [slice(None)] * values.ndim
    center[axis] = slice(2, -2)
    plus1[axis] = slice(3, -1)
    plus2[axis] = slice(4, None)
    minus1[axis] = slice(1, -3)
    minus2[axis] = slice(None, -4)
    slices[axis] = slice(2, -2)
    deriv[tuple(center)] = (
        -values[tuple(plus2)]
        + 8.0 * values[tuple(plus1)]
        - 8.0 * values[tuple(minus1)]
        + values[tuple(minus2)]
    ) / (12.0 * spacing)
    return np.asarray(deriv, dtype=np.float64)


def load_domain(path: Path) -> DomainGrid:
    with h5py.File(path, "r") as h5:
        domain = DomainGrid(
            r=np.asarray(h5["r"], dtype=np.float64),
            z=np.asarray(h5["z"], dtype=np.float64),
            active_mask=np.asarray(h5["active_mask"], dtype=bool),
            ghost_mask=np.asarray(h5["ghost_mask"], dtype=bool),
            computational_mask=np.asarray(h5["computational_mask"], dtype=bool),
            metadata=_read_metadata(h5),
        )
    expected = (domain.r.size, domain.z.size)
    for name in ("active_mask", "ghost_mask", "computational_mask"):
        if getattr(domain, name).shape != expected:
            raise ValueError(f"{name} shape {getattr(domain, name).shape} does not match {expected}.")
    return domain


def load_equilibrium_field(path: Path, *, poloidal_field_factor: float = 1.0) -> EquilibriumField:
    with netCDF4.Dataset(path, "r") as ds:
        geom = ds.groups["Magnetic_geometry"]
        r_axis = np.asarray(geom.variables["R"][:], dtype=np.float64)
        z_axis = np.asarray(geom.variables["Z"][:], dtype=np.float64)
        psi = np.asarray(geom.variables["psi"][:], dtype=np.float64)
        attrs = _attrs(geom)
        major_radius = float(attrs["magnetic_axis_R"])
        axis_btor = abs(float(attrs["axis_Btor"]))

    if psi.shape == (r_axis.size, z_axis.size):
        psi = psi.T
    if psi.shape != (z_axis.size, r_axis.size):
        raise ValueError(f"psi shape {psi.shape} is incompatible with R/Z axes {(r_axis.size, z_axis.size)}.")
    r_spacing = _uniform_spacing(r_axis, "R")
    z_spacing = _uniform_spacing(z_axis, "Z")
    dpsi_dz = _fourth_order_derivative(psi, z_spacing, axis=0)
    dpsi_dr = _fourth_order_derivative(psi, r_spacing, axis=1)
    return EquilibriumField(
        r_axis=r_axis,
        z_axis=z_axis,
        psi=psi,
        dpsi_dr=dpsi_dr,
        dpsi_dz=dpsi_dz,
        r_spacing=r_spacing,
        z_spacing=z_spacing,
        major_radius=major_radius,
        axis_btor=axis_btor,
        poloidal_field_factor=float(poloidal_field_factor),
    )


def _lagrange_weights_jax(order: int, x: jax.Array) -> jax.Array:
    if order == 1:
        return jnp.stack((1.0 - x, x), axis=0)
    if order == 3:
        return jnp.stack(
            (
                -x * (x - 1.0) * (x - 2.0) / 6.0,
                (x + 1.0) * (x - 1.0) * (x - 2.0) / 2.0,
                -x * (x + 1.0) * (x - 2.0) / 2.0,
                x * (x + 1.0) * (x - 1.0) / 6.0,
            ),
            axis=0,
        )
    raise ValueError("field interpolation order must be 1 or 3")


@partial(jax.jit, static_argnames=("order",))
def _interp_uniform_grid_jax(
    values_zr: jax.Array,
    r0: float,
    z0: float,
    dr: float,
    dz: float,
    r: jax.Array,
    z: jax.Array,
    *,
    order: int,
) -> jax.Array:
    nr = values_zr.shape[1]
    nz = values_zr.shape[0]
    ns = order + 1
    ri = (jnp.clip(r, r0, r0 + dr * (nr - 1)) - r0) / dr
    zj = (jnp.clip(z, z0, z0 + dz * (nz - 1)) - z0) / dz
    isw = jnp.floor(ri).astype(jnp.int32) - ns // 2 + 1
    jsw = jnp.floor(zj).astype(jnp.int32) - ns // 2 + 1
    isw = jnp.clip(isw, 0, nr - ns)
    jsw = jnp.clip(jsw, 0, nz - ns)
    xrel = ri - isw.astype(jnp.float64)
    yrel = zj - jsw.astype(jnp.float64)
    wx = _lagrange_weights_jax(order, xrel)
    wy = _lagrange_weights_jax(order, yrel)

    out = jnp.zeros_like(r, dtype=jnp.float64)
    for jj in range(ns):
        for ii in range(ns):
            out = out + wx[ii] * wy[jj] * values_zr[jsw + jj, isw + ii]
    return out


@partial(jax.jit, static_argnames=("field_interpolation_order",))
def _fieldline_rhs_jax(
    r: jax.Array,
    z: jax.Array,
    r_axis: jax.Array,
    z_axis: jax.Array,
    dpsi_dr: jax.Array,
    dpsi_dz: jax.Array,
    major_radius: float,
    axis_btor: float,
    poloidal_field_factor: float,
    *,
    field_interpolation_order: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r0 = r_axis[0]
    z0 = z_axis[0]
    dr_grid = r_axis[1] - r_axis[0]
    dz_grid = z_axis[1] - z_axis[0]
    psi_r = _interp_uniform_grid_jax(
        dpsi_dr,
        r0,
        z0,
        dr_grid,
        dz_grid,
        r,
        z,
        order=field_interpolation_order,
    )
    psi_z = _interp_uniform_grid_jax(
        dpsi_dz,
        r0,
        z0,
        dr_grid,
        dz_grid,
        r,
        z,
        order=field_interpolation_order,
    )
    safe_r = jnp.maximum(r, 1.0e-12)
    denom = TWO_PI * safe_r * major_radius * major_radius * axis_btor
    br = -poloidal_field_factor * psi_z / denom
    bz = poloidal_field_factor * psi_r / denom
    btor = 1.0 / safe_r
    jacobian = safe_r
    br_over_btor = br / btor
    bz_over_btor = bz / btor
    d_r = br_over_btor * jacobian
    d_z = bz_over_btor * jacobian
    d_s = jnp.sqrt(br_over_btor * br_over_btor + bz_over_btor * bz_over_btor + 1.0) * jacobian
    return d_r, d_z, d_s


def fieldline_rhs(
    r: np.ndarray,
    z: np.ndarray,
    *,
    field: EquilibriumField,
    field_interpolation_order: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d_r, d_z, d_s = _fieldline_rhs_jax(
        jnp.asarray(r, dtype=jnp.float64),
        jnp.asarray(z, dtype=jnp.float64),
        jnp.asarray(field.r_axis, dtype=jnp.float64),
        jnp.asarray(field.z_axis, dtype=jnp.float64),
        jnp.asarray(field.dpsi_dr, dtype=jnp.float64),
        jnp.asarray(field.dpsi_dz, dtype=jnp.float64),
        float(field.major_radius),
        float(field.axis_btor),
        float(field.poloidal_field_factor),
        field_interpolation_order=int(field_interpolation_order),
    )
    return np.asarray(d_r), np.asarray(d_z), np.asarray(d_s)


@partial(jax.jit, static_argnames=("n_steps", "field_interpolation_order"))
def _trace_rk4_jax(
    r: jax.Array,
    z: jax.Array,
    r_axis: jax.Array,
    z_axis: jax.Array,
    dpsi_dr: jax.Array,
    dpsi_dz: jax.Array,
    major_radius: float,
    axis_btor: float,
    poloidal_field_factor: float,
    dphi: float,
    *,
    n_steps: int,
    field_interpolation_order: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    h = dphi / float(n_steps)
    arclength = jnp.zeros_like(r, dtype=jnp.float64)

    def rhs(rr: jax.Array, zz: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _fieldline_rhs_jax(
            rr,
            zz,
            r_axis,
            z_axis,
            dpsi_dr,
            dpsi_dz,
            major_radius,
            axis_btor,
            poloidal_field_factor,
            field_interpolation_order=field_interpolation_order,
        )

    def step(carry: tuple[jax.Array, jax.Array, jax.Array], _: None) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
        rr, zz, ss = carry
        k1r, k1z, k1s = rhs(rr, zz)
        k2r, k2z, k2s = rhs(rr + 0.5 * h * k1r, zz + 0.5 * h * k1z)
        k3r, k3z, k3s = rhs(rr + 0.5 * h * k2r, zz + 0.5 * h * k2z)
        k4r, k4z, k4s = rhs(rr + h * k3r, zz + h * k3z)
        rr = rr + h * (k1r + 2.0 * k2r + 2.0 * k3r + k4r) / 6.0
        zz = zz + h * (k1z + 2.0 * k2z + 2.0 * k3z + k4z) / 6.0
        ss = ss + h * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) / 6.0
        return (rr, zz, ss), None

    (r_final, z_final, arclength_final), _ = jax.lax.scan(step, (r, z, arclength), None, length=n_steps)
    return r_final, z_final, jnp.abs(arclength_final)


def trace_rk4_device(
    domain: DomainGrid,
    field: EquilibriumField,
    *,
    dphi: float,
    n_steps: int,
    field_interpolation_order: int = 3,
) -> TraceResult:
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if field_interpolation_order not in (1, 3):
        raise ValueError("field_interpolation_order must be 1 or 3")
    source_i, source_j = np.nonzero(domain.active_mask)
    source_r = domain.r[source_i].astype(np.float64, copy=True)
    source_z = domain.z[source_j].astype(np.float64, copy=True)
    r, z, arclength = _trace_rk4_jax(
        jnp.asarray(source_r, dtype=jnp.float64),
        jnp.asarray(source_z, dtype=jnp.float64),
        jnp.asarray(field.r_axis, dtype=jnp.float64),
        jnp.asarray(field.z_axis, dtype=jnp.float64),
        jnp.asarray(field.dpsi_dr, dtype=jnp.float64),
        jnp.asarray(field.dpsi_dz, dtype=jnp.float64),
        float(field.major_radius),
        float(field.axis_btor),
        float(field.poloidal_field_factor),
        float(dphi),
        n_steps=int(n_steps),
        field_interpolation_order=int(field_interpolation_order),
    )

    return DeviceTraceResult(
        source_i=source_i.astype(np.int32),
        source_j=source_j.astype(np.int32),
        source_r=source_r,
        source_z=source_z,
        target_r=r,
        target_z=z,
        arclength=arclength,
    )


def trace_result_to_host(trace: TraceResult | DeviceTraceResult) -> TraceResult:
    if isinstance(trace, TraceResult):
        return trace
    target_r, target_z, arclength = jax.device_get((trace.target_r, trace.target_z, trace.arclength))
    return TraceResult(
        source_i=trace.source_i,
        source_j=trace.source_j,
        source_r=trace.source_r,
        source_z=trace.source_z,
        target_r=np.asarray(target_r, dtype=np.float64),
        target_z=np.asarray(target_z, dtype=np.float64),
        arclength=np.asarray(arclength, dtype=np.float64),
    )


def trace_rk4(
    domain: DomainGrid,
    field: EquilibriumField,
    *,
    dphi: float,
    n_steps: int,
    field_interpolation_order: int = 3,
) -> TraceResult:
    return trace_result_to_host(
        trace_rk4_device(
            domain,
            field,
            dphi=dphi,
            n_steps=n_steps,
            field_interpolation_order=field_interpolation_order,
        )
    )


def lagrange_weights(order: int, x: float) -> np.ndarray:
    weights = np.ones(order + 1, dtype=np.float64)
    for i in range(order + 1):
        for j in range(order + 1):
            if i != j:
                weights[i] *= (x - float(j)) / float(i - j)
    return weights


@partial(jax.jit, static_argnames=("interpolation_order",))
def _lagrange_entries_jax(
    active_to_col: jax.Array,
    r_axis: jax.Array,
    z_axis: jax.Array,
    target_r: jax.Array,
    target_z: jax.Array,
    *,
    interpolation_order: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    ns = interpolation_order + 1
    dr = r_axis[1] - r_axis[0]
    dz = z_axis[1] - z_axis[0]
    ri = (target_r - r_axis[0]) / dr
    zj = (target_z - z_axis[0]) / dz
    isw = jnp.floor(ri).astype(jnp.int32) - ns // 2 + 1
    jsw = jnp.floor(zj).astype(jnp.int32) - ns // 2 + 1
    offset_i = jnp.tile(jnp.arange(ns, dtype=jnp.int32), ns)
    offset_j = jnp.repeat(jnp.arange(ns, dtype=jnp.int32), ns)
    cand_i = isw[:, None] + offset_i[None, :]
    cand_j = jsw[:, None] + offset_j[None, :]
    valid = (
        (cand_i >= 0)
        & (cand_i < active_to_col.shape[0])
        & (cand_j >= 0)
        & (cand_j < active_to_col.shape[1])
    )
    safe_i = jnp.clip(cand_i, 0, active_to_col.shape[0] - 1)
    safe_j = jnp.clip(cand_j, 0, active_to_col.shape[1] - 1)
    cols = active_to_col[safe_i, safe_j]
    complete = jnp.all(valid & (cols >= 0), axis=1)
    xrel = ri - isw.astype(jnp.float64)
    yrel = zj - jsw.astype(jnp.float64)
    wx = _lagrange_weights_jax(interpolation_order, xrel)
    wy = _lagrange_weights_jax(interpolation_order, yrel)
    vals = (wx[offset_i] * wy[offset_j]).T
    return cols.astype(jnp.int64), vals, complete


def _build_lagrange_mapping_jax(domain: DomainGrid, trace: TraceResult | DeviceTraceResult, *, interpolation_order: int) -> sparse.csr_matrix:
    active_i, active_j = np.nonzero(domain.active_mask)
    n = int(active_i.size)
    active_to_col = np.full(domain.active_mask.shape, -1, dtype=np.int64)
    active_to_col[active_i, active_j] = np.arange(n, dtype=np.int64)
    cols_device, vals_device, complete_device = _lagrange_entries_jax(
        jnp.asarray(active_to_col, dtype=jnp.int64),
        jnp.asarray(domain.r, dtype=jnp.float64),
        jnp.asarray(domain.z, dtype=jnp.float64),
        jnp.asarray(trace.target_r, dtype=jnp.float64),
        jnp.asarray(trace.target_z, dtype=jnp.float64),
        interpolation_order=int(interpolation_order),
    )
    cols_all = np.asarray(cols_device, dtype=np.int64)
    vals_all = np.asarray(vals_device, dtype=np.float64)
    complete = np.asarray(complete_device, dtype=bool)

    rows_parts: list[np.ndarray] = []
    cols_parts: list[np.ndarray] = []
    vals_parts: list[np.ndarray] = []
    complete_rows = np.nonzero(complete)[0].astype(np.int64)
    if complete_rows.size:
        stencil_size = (interpolation_order + 1) ** 2
        rows_parts.append(np.repeat(complete_rows, stencil_size))
        cols_parts.append(cols_all[complete].reshape(-1))
        vals_parts.append(vals_all[complete].reshape(-1))

    incomplete_rows = np.nonzero(~complete)[0]
    if incomplete_rows.size:
        active_points = np.column_stack((domain.r[active_i], domain.z[active_j]))
        active_tree = cKDTree(active_points)
        target_r_incomplete, target_z_incomplete = jax.device_get(
            (
                jnp.asarray(trace.target_r, dtype=jnp.float64)[incomplete_rows],
                jnp.asarray(trace.target_z, dtype=jnp.float64)[incomplete_rows],
            )
        )
        endpoints = np.column_stack((target_r_incomplete, target_z_incomplete))
        _, fallback_cols = active_tree.query(endpoints, k=1)
        rows_parts.append(incomplete_rows.astype(np.int64))
        cols_parts.append(np.asarray(fallback_cols, dtype=np.int64))
        vals_parts.append(np.ones(incomplete_rows.size, dtype=np.float64))

    rows = np.concatenate(rows_parts) if rows_parts else np.zeros(0, dtype=np.int64)
    cols = np.concatenate(cols_parts) if cols_parts else np.zeros(0, dtype=np.int64)
    vals = np.concatenate(vals_parts) if vals_parts else np.zeros(0, dtype=np.float64)
    return sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


@partial(jax.jit, static_argnames=("interpolation_order", "nearest_width"))
def _lagrange_bcoo_entries_jax(
    active_to_col: jax.Array,
    r_axis: jax.Array,
    z_axis: jax.Array,
    target_r: jax.Array,
    target_z: jax.Array,
    *,
    interpolation_order: int,
    nearest_width: int,
) -> tuple[jax.Array, jax.Array]:
    cols_all, vals_all, complete = _lagrange_entries_jax(
        active_to_col,
        r_axis,
        z_axis,
        target_r,
        target_z,
        interpolation_order=interpolation_order,
    )
    nrow = target_r.shape[0]
    stencil_size = (interpolation_order + 1) ** 2

    dr = r_axis[1] - r_axis[0]
    dz = z_axis[1] - z_axis[0]
    ri = (target_r - r_axis[0]) / dr
    zj = (target_z - z_axis[0]) / dz
    isw = jnp.floor(ri).astype(jnp.int32) - nearest_width // 2 + 1
    jsw = jnp.floor(zj).astype(jnp.int32) - nearest_width // 2 + 1
    offset_i = jnp.tile(jnp.arange(nearest_width, dtype=jnp.int32), nearest_width)
    offset_j = jnp.repeat(jnp.arange(nearest_width, dtype=jnp.int32), nearest_width)
    cand_i = isw[:, None] + offset_i[None, :]
    cand_j = jsw[:, None] + offset_j[None, :]
    valid = (
        (cand_i >= 0)
        & (cand_i < active_to_col.shape[0])
        & (cand_j >= 0)
        & (cand_j < active_to_col.shape[1])
    )
    safe_i = jnp.clip(cand_i, 0, active_to_col.shape[0] - 1)
    safe_j = jnp.clip(cand_j, 0, active_to_col.shape[1] - 1)
    nearest_candidates = active_to_col[safe_i, safe_j]
    candidate_valid = valid & (nearest_candidates >= 0)
    dr2 = target_r[:, None] - r_axis[safe_i]
    dz2 = target_z[:, None] - z_axis[safe_j]
    dist2 = jnp.where(candidate_valid, dr2 * dr2 + dz2 * dz2, jnp.inf)
    nearest_idx = jnp.argmin(dist2, axis=1)
    nearest_cols = jnp.take_along_axis(nearest_candidates, nearest_idx[:, None], axis=1)[:, 0]
    nearest_cols = jnp.where(jnp.isfinite(jnp.min(dist2, axis=1)), nearest_cols, 0)

    fallback_cols = jnp.broadcast_to(nearest_cols[:, None], (nrow, stencil_size)).astype(jnp.int64)
    fallback_vals = jnp.zeros((nrow, stencil_size), dtype=jnp.float64).at[:, 0].set(1.0)
    cols = jnp.where(complete[:, None], cols_all, fallback_cols)
    vals = jnp.where(complete[:, None], vals_all, fallback_vals)

    rows = jnp.repeat(jnp.arange(nrow, dtype=jnp.int32), stencil_size)
    indices = jnp.stack((rows, cols.reshape(-1).astype(jnp.int32)), axis=1)
    return indices, vals.reshape(-1)


@partial(jax.jit, static_argnames=("stencil_size",))
def _bcoo_entries_from_lagrange_jax(
    cols_all: jax.Array,
    vals_all: jax.Array,
    complete: jax.Array,
    fallback_cols: jax.Array,
    *,
    stencil_size: int,
) -> tuple[jax.Array, jax.Array]:
    nrow = cols_all.shape[0]
    fallback_cols_all = jnp.broadcast_to(fallback_cols[:, None], (nrow, stencil_size)).astype(jnp.int64)
    fallback_vals = jnp.zeros((nrow, stencil_size), dtype=jnp.float64).at[:, 0].set(1.0)
    cols = jnp.where(complete[:, None], cols_all, fallback_cols_all)
    vals = jnp.where(complete[:, None], vals_all, fallback_vals)
    rows = jnp.repeat(jnp.arange(nrow, dtype=jnp.int32), stencil_size)
    indices = jnp.stack((rows, cols.reshape(-1).astype(jnp.int32)), axis=1)
    return indices, vals.reshape(-1)


def build_lagrange_mapping_bcoo_jax(
    domain: DomainGrid,
    trace: TraceResult | DeviceTraceResult,
    *,
    interpolation_order: int = 3,
    nearest_width: int = 6,
) -> jsparse.BCOO:
    if interpolation_order not in (1, 3):
        raise ValueError("interpolation_order must be 1 or 3")
    active_i, active_j = np.nonzero(domain.active_mask)
    n = int(active_i.size)
    active_to_col = np.full(domain.active_mask.shape, -1, dtype=np.int32)
    active_to_col[active_i, active_j] = np.arange(n, dtype=np.int32)
    active_to_col_device = jnp.asarray(active_to_col, dtype=jnp.int32)
    target_r = jnp.asarray(trace.target_r, dtype=jnp.float64)
    target_z = jnp.asarray(trace.target_z, dtype=jnp.float64)
    cols_all, vals_all, complete_device = _lagrange_entries_jax(
        active_to_col_device,
        jnp.asarray(domain.r, dtype=jnp.float64),
        jnp.asarray(domain.z, dtype=jnp.float64),
        target_r,
        target_z,
        interpolation_order=int(interpolation_order),
    )
    complete = np.asarray(complete_device, dtype=bool)
    fallback_cols = np.zeros(n, dtype=np.int32)
    incomplete_rows = np.nonzero(~complete)[0]
    if incomplete_rows.size:
        active_points = np.column_stack((domain.r[active_i], domain.z[active_j]))
        active_tree = cKDTree(active_points)
        target_r_incomplete, target_z_incomplete = jax.device_get((target_r[incomplete_rows], target_z[incomplete_rows]))
        endpoints = np.column_stack((target_r_incomplete, target_z_incomplete))
        _, fallback = active_tree.query(endpoints, k=1)
        fallback_cols[incomplete_rows] = np.asarray(fallback, dtype=np.int32)
    stencil_size = (interpolation_order + 1) ** 2
    indices, data = _bcoo_entries_from_lagrange_jax(
        cols_all,
        vals_all,
        complete_device,
        jnp.asarray(fallback_cols, dtype=jnp.int32),
        stencil_size=stencil_size,
    )
    return jsparse.BCOO((data, indices), shape=(n, n))


def build_lagrange_mapping_bcoo_local_fallback_jax(
    domain: DomainGrid,
    trace: TraceResult | DeviceTraceResult,
    *,
    interpolation_order: int = 3,
    nearest_width: int = 6,
) -> jsparse.BCOO:
    active_i, active_j = np.nonzero(domain.active_mask)
    n = int(active_i.size)
    active_to_col = np.full(domain.active_mask.shape, -1, dtype=np.int32)
    active_to_col[active_i, active_j] = np.arange(n, dtype=np.int32)
    indices, data = _lagrange_bcoo_entries_jax(
        jnp.asarray(active_to_col, dtype=jnp.int32),
        jnp.asarray(domain.r, dtype=jnp.float64),
        jnp.asarray(domain.z, dtype=jnp.float64),
        jnp.asarray(trace.target_r, dtype=jnp.float64),
        jnp.asarray(trace.target_z, dtype=jnp.float64),
        interpolation_order=int(interpolation_order),
        nearest_width=int(nearest_width),
    )
    return jsparse.BCOO((data, indices), shape=(n, n))


def bcoo_mapping_to_csr(mapping: jsparse.BCOO) -> sparse.csr_matrix:
    data, indices = jax.device_get((mapping.data, mapping.indices))
    rows = np.asarray(indices[:, 0], dtype=np.int64)
    cols = np.asarray(indices[:, 1], dtype=np.int64)
    vals = np.asarray(data, dtype=np.float64)
    coo = sparse.coo_matrix((vals, (rows, cols)), shape=mapping.shape)
    coo.eliminate_zeros()
    csr = coo.tocsr()
    csr.sum_duplicates()
    return csr


def _build_lagrange_mapping_cpu(domain: DomainGrid, trace: TraceResult | DeviceTraceResult, *, interpolation_order: int) -> sparse.csr_matrix:
    trace = trace_result_to_host(trace)
    if interpolation_order < 1:
        raise ValueError("interpolation_order must be >= 1")
    active_i, active_j = np.nonzero(domain.active_mask)
    n = int(active_i.size)
    active_to_col = np.full(domain.active_mask.shape, -1, dtype=np.int64)
    active_to_col[active_i, active_j] = np.arange(n, dtype=np.int64)
    active_points = np.column_stack((domain.r[active_i], domain.z[active_j]))
    active_tree = cKDTree(active_points)
    dr = float(domain.r[1] - domain.r[0])
    dz = float(domain.z[1] - domain.z[0])

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    ns = interpolation_order + 1
    for row, (rt, zt) in enumerate(zip(trace.target_r.tolist(), trace.target_z.tolist())):
        ri = (rt - float(domain.r[0])) / dr
        zj = (zt - float(domain.z[0])) / dz
        isw = int(np.floor(ri)) - ns // 2 + 1
        jsw = int(np.floor(zj)) - ns // 2 + 1
        complete = True
        local_cols: list[int] = []
        for j in range(jsw, jsw + ns):
            for i in range(isw, isw + ns):
                if i < 0 or i >= active_to_col.shape[0] or j < 0 or j >= active_to_col.shape[1]:
                    complete = False
                    break
                col = int(active_to_col[i, j])
                if col < 0:
                    complete = False
                    break
                local_cols.append(col)
            if not complete:
                break
        if not complete:
            _, col = active_tree.query((rt, zt), k=1)
            local_cols = [col]
            local_vals = [1.0]
        else:
            xrel = ri - float(isw)
            yrel = zj - float(jsw)
            wx = lagrange_weights(interpolation_order, xrel)
            wy = lagrange_weights(interpolation_order, yrel)
            local_vals = [float(wx[i] * wy[j]) for j in range(ns) for i in range(ns)]
        rows.extend([row] * len(local_cols))
        cols.extend(local_cols)
        vals.extend(local_vals)

    return sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def build_lagrange_mapping(
    domain: DomainGrid,
    trace: TraceResult | DeviceTraceResult,
    *,
    interpolation_order: int = 3,
    matrix_build_backend: str = "jax",
) -> sparse.csr_matrix:
    if interpolation_order not in (1, 3):
        raise ValueError("interpolation_order must be 1 or 3")
    if matrix_build_backend == "jax":
        return _build_lagrange_mapping_jax(domain, trace, interpolation_order=interpolation_order)
    if matrix_build_backend == "cpu":
        return _build_lagrange_mapping_cpu(domain, trace, interpolation_order=interpolation_order)
    raise ValueError("matrix_build_backend must be 'jax' or 'cpu'")


def build_bilinear_mapping(domain: DomainGrid, trace: TraceResult) -> sparse.csr_matrix:
    return build_lagrange_mapping(domain, trace, interpolation_order=1)


def interpolation_order_from_mapping_order(mapping_order: int) -> int:
    if mapping_order == 2:
        return 1
    if mapping_order == 4:
        return 3
    raise ValueError("mapping_order must be 2 or 4")


def mapping_order_from_interpolation_order(interpolation_order: int) -> int:
    if interpolation_order == 1:
        return 2
    if interpolation_order == 3:
        return 4
    raise ValueError("interpolation_order must be 1 or 3")


def write_mapping_h5(path: Path, domain: DomainGrid, trace: TraceResult, matrix: sparse.csr_matrix, metadata: dict[str, Any]) -> None:
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.equilibria.fieldline_mapping.v1"
        h5.create_dataset("r", data=domain.r)
        h5.create_dataset("z", data=domain.z)
        h5.create_dataset("source_i", data=trace.source_i)
        h5.create_dataset("source_j", data=trace.source_j)
        h5.create_dataset("source_r", data=trace.source_r)
        h5.create_dataset("source_z", data=trace.source_z)
        h5.create_dataset("target_r", data=trace.target_r)
        h5.create_dataset("target_z", data=trace.target_z)
        h5.create_dataset("delta_r", data=trace.target_r - trace.source_r)
        h5.create_dataset("delta_z", data=trace.target_z - trace.source_z)
        h5.create_dataset("displacement", data=np.hypot(trace.target_r - trace.source_r, trace.target_z - trace.source_z))
        h5.create_dataset("arclength", data=trace.arclength)
        h5.create_dataset("csr_indptr", data=np.asarray(matrix.indptr, dtype=np.int64))
        h5.create_dataset("csr_indices", data=np.asarray(matrix.indices, dtype=np.int64))
        h5.create_dataset("csr_data", data=np.asarray(matrix.data, dtype=np.float64))
        h5.create_dataset("metadata_json", data=json.dumps(metadata, indent=2), dtype=h5py.string_dtype("utf-8"))


def plot_mapping(path: Path, output: Path, *, deformation_scale: float = 1.0) -> None:
    cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))
    import matplotlib.pyplot as plt

    with h5py.File(path, "r") as h5:
        r_axis = np.asarray(h5["r"])
        z_axis = np.asarray(h5["z"])
        source_i = np.asarray(h5["source_i"], dtype=np.int64)
        source_j = np.asarray(h5["source_j"], dtype=np.int64)
        sr = np.asarray(h5["source_r"])
        sz = np.asarray(h5["source_z"])
        tr = np.asarray(h5["target_r"])
        tz = np.asarray(h5["target_z"])
        plot_tr = sr + deformation_scale * (tr - sr)
        plot_tz = sz + deformation_scale * (tz - sz)
        if "displacement" in h5:
            displacement = np.asarray(h5["displacement"])
        else:
            displacement = np.hypot(tr - sr, tz - sz)

    shape = (r_axis.size, z_axis.size)
    active = np.zeros(shape, dtype=bool)
    target_r = np.full(shape, np.nan, dtype=np.float64)
    target_z = np.full(shape, np.nan, dtype=np.float64)
    active[source_i, source_j] = True
    target_r[source_i, source_j] = plot_tr
    target_z[source_i, source_j] = plot_tz

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), dpi=180, constrained_layout=True)

    def plot_segments(ax, x: np.ndarray, y: np.ndarray, valid: np.ndarray, **kwargs: Any) -> None:
        starts = np.flatnonzero(valid & np.concatenate(([True], ~valid[:-1])))
        ends = np.flatnonzero(valid & np.concatenate((~valid[1:], [True])))
        for start, end in zip(starts, ends):
            if end > start:
                ax.plot(x[start : end + 1], y[start : end + 1], **kwargs)

    line_i = np.arange(r_axis.size)[:: max(r_axis.size // 48, 1)]
    line_j = np.arange(z_axis.size)[:: max(z_axis.size // 48, 1)]
    mapped_line_i = np.unique(source_i)[:: max(np.unique(source_i).size // 48, 1)]
    mapped_line_j = np.unique(source_j)[:: max(np.unique(source_j).size // 48, 1)]
    original_style = {"color": "0.15", "linewidth": 0.32, "alpha": 0.52}
    mapped_style = {"color": "tab:blue", "linewidth": 0.35, "alpha": 0.65}
    for i in line_i:
        axes[0].plot(np.full(z_axis.shape, r_axis[i]), z_axis, **original_style)
    for j in line_j:
        axes[0].plot(r_axis, np.full(r_axis.shape, z_axis[j]), **original_style)
    for i in mapped_line_i:
        valid = active[i, :]
        plot_segments(axes[1], target_r[i, :], target_z[i, :], valid, **mapped_style)
    for j in mapped_line_j:
        valid = active[:, j]
        plot_segments(axes[1], target_r[:, j], target_z[:, j], valid, **mapped_style)

    axes[0].scatter(sr, sz, s=0.08, color="tab:red", alpha=0.28, rasterized=True)
    sc = axes[1].scatter(plot_tr, plot_tz, c=displacement, s=0.08, cmap="magma", rasterized=True)
    axes[0].set_title("Cartesian computational grid")
    axes[1].set_title(f"Mapped plane x{deformation_scale:g}")
    fig.colorbar(sc, ax=axes[1], label="|mapped - original|")
    for ax in axes:
        ax.set_xlabel("R")
        ax.set_ylabel("Z")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(min(float(np.min(sr)), float(np.min(plot_tr))), max(float(np.max(sr)), float(np.max(plot_tr))))
        ax.set_ylim(min(float(np.min(sz)), float(np.min(plot_tz))), max(float(np.max(sz)), float(np.max(plot_tz))))
    fig.savefig(output)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equilibrium", type=Path, default=Path("data/tcv/TCV-X21.nc"))
    parser.add_argument("--domain", type=Path, default=Path("equilibrium_domain.h5"))
    parser.add_argument("--output", type=Path, default=Path("fieldline_mapping.h5"))
    parser.add_argument("--dphi", type=float, default=2.0 * np.pi / 64.0)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--poloidal-field-factor", type=float, default=1.0)
    parser.add_argument(
        "--field-interpolation-order",
        type=int,
        default=3,
        choices=(1, 3),
        help="JAX interpolation order for magnetic-field derivatives: 1 uses bilinear, 3 uses cubic 4-point Lagrange.",
    )
    parser.add_argument(
        "--mapping-order",
        type=int,
        default=2,
        choices=(2, 4),
        help="Grid mapping order: 2 uses bilinear 2x2 rows; 4 uses cubic 4x4 rows.",
    )
    parser.add_argument(
        "--interpolation-order",
        type=int,
        default=None,
        choices=(1, 3),
        help="Low-level Lagrange interpolation order. Overrides --mapping-order when set.",
    )
    parser.add_argument(
        "--matrix-build",
        choices=("jax", "jax-bcoo", "cpu"),
        default="jax",
        help=(
            "Build mapping with host CSR via JAX/CPU, or build device-native JAX BCOO. "
            "The jax-bcoo matrix timing excludes optional CSR/HDF5 diagnostic export."
        ),
    )
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot-output", type=Path, default=Path("fieldline_mapping.png"))
    parser.add_argument("--plot-deformation-scale", type=float, default=1.0)
    parser.add_argument("--json", action="store_true", help="Print the full machine-readable mapping summary.")
    parser.add_argument("--warmup", type=int, default=0, help="Untimed trace/mapping runs to trigger JAX compilation.")
    parser.add_argument("--repeat", type=int, default=1, help="Timed trace/mapping repetitions; report mean timings.")
    args = parser.parse_args()
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if args.repeat <= 0:
        raise ValueError("--repeat must be positive")

    total_t0 = time.perf_counter()
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    domain = load_domain(args.domain)
    timings["load_domain_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    field = load_equilibrium_field(args.equilibrium, poloidal_field_factor=args.poloidal_field_factor)
    timings["load_equilibrium_field_seconds"] = time.perf_counter() - t0
    if args.interpolation_order is None:
        mapping_order = int(args.mapping_order)
        interpolation_order = interpolation_order_from_mapping_order(mapping_order)
    else:
        interpolation_order = int(args.interpolation_order)
        mapping_order = mapping_order_from_interpolation_order(interpolation_order)
    use_bcoo_backend = str(args.matrix_build) == "jax-bcoo"

    warmup_t0 = time.perf_counter()
    for _ in range(int(args.warmup)):
        warmup_trace = trace_rk4_device(
            domain,
            field,
            dphi=float(args.dphi),
            n_steps=int(args.steps),
            field_interpolation_order=int(args.field_interpolation_order),
        )
        warmup_trace.target_r.block_until_ready()
        if use_bcoo_backend:
            warmup_matrix = build_lagrange_mapping_bcoo_jax(
                domain,
                warmup_trace,
                interpolation_order=interpolation_order,
            )
            warmup_matrix.data.block_until_ready()
        else:
            warmup_matrix = build_lagrange_mapping(
                domain,
                warmup_trace,
                interpolation_order=interpolation_order,
                matrix_build_backend=str(args.matrix_build),
            )
            _ = warmup_matrix.nnz
    timings["warmup_seconds"] = time.perf_counter() - warmup_t0

    trace_times: list[float] = []
    matrix_times: list[float] = []
    trace: TraceResult | DeviceTraceResult | None = None
    matrix: sparse.csr_matrix | jsparse.BCOO | None = None
    for _ in range(int(args.repeat)):
        t0 = time.perf_counter()
        trace = trace_rk4_device(
            domain,
            field,
            dphi=float(args.dphi),
            n_steps=int(args.steps),
            field_interpolation_order=int(args.field_interpolation_order),
        )
        trace.target_r.block_until_ready()
        trace_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        if use_bcoo_backend:
            matrix = build_lagrange_mapping_bcoo_jax(
                domain,
                trace,
                interpolation_order=interpolation_order,
            )
            matrix.data.block_until_ready()
        else:
            matrix = build_lagrange_mapping(
                domain,
                trace,
                interpolation_order=interpolation_order,
                matrix_build_backend=str(args.matrix_build),
            )
        matrix_times.append(time.perf_counter() - t0)

    if trace is None or matrix is None:
        raise RuntimeError("internal error: no trace/mapping repetition was executed")
    timings["repeat_count"] = int(args.repeat)
    timings["fieldline_trace_rk4_seconds"] = float(trace_times[-1])
    timings["fieldline_trace_rk4_mean_seconds"] = float(np.mean(trace_times))
    timings["fieldline_trace_rk4_min_seconds"] = float(np.min(trace_times))
    timings["mapping_matrix_seconds"] = float(matrix_times[-1])
    timings["mapping_matrix_mean_seconds"] = float(np.mean(matrix_times))
    timings["mapping_matrix_min_seconds"] = float(np.min(matrix_times))
    matrix_runtime = "jax-bcoo" if isinstance(matrix, jsparse.BCOO) else "scipy-csr"
    stored_entries = int(matrix.nse) if isinstance(matrix, jsparse.BCOO) else int(matrix.nnz)
    t0 = time.perf_counter()
    matrix_csr = bcoo_mapping_to_csr(matrix) if isinstance(matrix, jsparse.BCOO) else matrix
    timings["matrix_to_csr_seconds"] = time.perf_counter() - t0
    row_sums = np.asarray(matrix_csr.sum(axis=1)).ravel()
    row_nnz = np.diff(matrix_csr.indptr)
    metadata = {
        "source_equilibrium": str(args.equilibrium),
        "source_domain": str(args.domain),
        "dphi": float(args.dphi),
        "steps": int(args.steps),
        "method": "jax-rk4",
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "matrix_build_backend": str(args.matrix_build),
        "matrix_runtime": matrix_runtime,
        "field_interpolation": f"jax-lagrange-order-{int(args.field_interpolation_order)}",
        "field_interpolation_order": int(args.field_interpolation_order),
        "mapping_order": mapping_order,
        "interpolation": f"lagrange-order-{interpolation_order}-active-with-nearest-fallback",
        "interpolation_order": interpolation_order,
        "nrow": int(matrix_csr.shape[0]),
        "ncol": int(matrix_csr.shape[1]),
        "nnz": int(matrix_csr.nnz),
        "stored_entries": stored_entries,
        "empty_rows": int(np.count_nonzero(row_nnz == 0)),
        "row_sum_min": float(np.min(row_sums)) if row_sums.size else 0.0,
        "row_sum_max": float(np.max(row_sums)) if row_sums.size else 0.0,
    }
    t0 = time.perf_counter()
    trace_host = trace_result_to_host(trace)
    timings["trace_to_host_seconds"] = time.perf_counter() - t0
    displacement = np.hypot(trace_host.target_r - trace_host.source_r, trace_host.target_z - trace_host.source_z)
    metadata.update(
        {
            "arclength_min": float(np.min(trace_host.arclength)) if trace_host.arclength.size else 0.0,
            "arclength_max": float(np.max(trace_host.arclength)) if trace_host.arclength.size else 0.0,
            "displacement_min": float(np.min(displacement)) if displacement.size else 0.0,
            "displacement_max": float(np.max(displacement)) if displacement.size else 0.0,
        }
    )
    metadata["timings"] = timings
    t0 = time.perf_counter()
    write_mapping_h5(args.output, domain, trace_host, matrix_csr, metadata)
    timings["write_mapping_h5_seconds"] = time.perf_counter() - t0
    if args.plot:
        t0 = time.perf_counter()
        plot_mapping(args.output, args.plot_output, deformation_scale=float(args.plot_deformation_scale))
        timings["plot_mapping_seconds"] = time.perf_counter() - t0
    timings["total_seconds"] = time.perf_counter() - total_t0
    payload = {"output": str(args.output), **metadata}
    if args.plot:
        payload["plot"] = str(args.plot_output)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print("Field-line mapping")
        print(f"  JAX backend: {jax.default_backend()}")
        print(f"  JAX devices: {', '.join(str(device) for device in jax.devices())}")
        print(f"  equilibrium: {args.equilibrium}")
        print(f"  domain: {args.domain}")
        print(f"  output: {args.output}")
        print(f"  active rows: {matrix_csr.shape[0]}")
        print(f"  matrix runtime: {matrix_runtime}")
        print(f"  stored entries: {stored_entries}")
        print(f"  csr nnz: {matrix_csr.nnz}")
        if int(args.warmup):
            print(f"  warmup: {int(args.warmup)} run(s), {timings['warmup_seconds']:.3f} s")
        print(f"  repeats: {int(args.repeat)}")
        print(f"  trace time: {timings['fieldline_trace_rk4_mean_seconds']:.3f} s mean, {timings['fieldline_trace_rk4_min_seconds']:.3f} s min")
        print(f"  matrix time: {timings['mapping_matrix_mean_seconds']:.3f} s mean, {timings['mapping_matrix_min_seconds']:.3f} s min")
        if use_bcoo_backend:
            print(f"  csr export time: {timings['matrix_to_csr_seconds']:.3f} s")
        print(f"  total time: {timings['total_seconds']:.3f} s")


if __name__ == "__main__":
    raise SystemExit(main())
