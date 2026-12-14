"""Fused CUDA FFI kinetic RHS, BGK collision, induction, and stage update kernels.

Compiles ``_cuda_kinetic_kernels.cu`` once per GPU architecture and source hash
into a cached shared library, registering XLA FFI targets on CUDA GPUs. Falls
back cleanly to pure JAX when CUDA/nvcc is unavailable or disabled via policy.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import itertools
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import jax
import jax.ffi
import jax.numpy as jnp
import numpy as np

from genejax.kinetic._stencils import (
    xz_first_derivatives,
    xz_second_order_derivatives,
    y_first,
    y_stencils_toroidal,
)
from genejax.kinetic.collision_operator import (
    _bgk_pair_psolvers,
    _jax_coulomb_logarithm,
)

MODE_RHS = 0
MODE_OHM = 1
MODE_OHM_CACHED = 2
MODE_FERK4_FIRST = 3
MODE_FERK4_ADVANCE = 4
MODE_FERK4_FINAL = 5
MODE_LSRK_FIRST = 6
MODE_LSRK_RESIDUAL = 7
MODE_LSRK_FIRST_FUSED = 8
MODE_LSRK_STAGE_FUSED = 9
MODE_LSRK_HOST_STAGE = 10

_NEIGHBOR_ORDER = (
    (-2, 0),
    (-1, 0),
    (1, 0),
    (2, 0),
    (0, -2),
    (0, -1),
    (0, 1),
    (0, 2),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)

_LOAD_LOCK = threading.Lock()
_LOADED_LIB: ct.CDLL | None = None
_LOAD_ATTEMPTED = False
_HOST_HANDLE_COUNTER = itertools.count(1)


def _c_layout(ndim: int) -> tuple[int, ...]:
    # jax.ffi.ffi_call expects major-to-minor axis order (0, 1, ..., ndim-1) for row-major.
    return tuple(range(ndim))


def _detect_sm_arch() -> str | None:
    try:
        cudart = ct.CDLL("libcudart.so")
        fn = cudart.cudaDeviceGetAttribute
        fn.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int]
        fn.restype = ct.c_int
        major = ct.c_int(0)
        minor = ct.c_int(0)
        # cudaDevAttrComputeCapabilityMajor = 75, Minor = 76
        if fn(ct.byref(major), 75, 0) != 0 or fn(ct.byref(minor), 76, 0) != 0:
            return None
        return f"sm_{major.value}{minor.value}"
    except Exception:
        return None


def _find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    for candidate in ("/usr/local/cuda/bin/nvcc",):
        if Path(candidate).is_file():
            return candidate
    return None


def _cache_dir() -> Path:
    try:
        base = Path.home() / ".cache" / "genejax_cuda"
        base.mkdir(parents=True, exist_ok=True)
        return base
    except Exception:
        base = Path(tempfile.gettempdir()) / f"genejax_cuda_{os.getuid()}"
        base.mkdir(parents=True, exist_ok=True)
        return base


def _ensure_loaded() -> ct.CDLL | None:
    global _LOADED_LIB, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _LOADED_LIB
    with _LOAD_LOCK:
        if _LOAD_ATTEMPTED:
            return _LOADED_LIB
        _LOAD_ATTEMPTED = True
        try:
            devices = jax.local_devices()
            if not devices or any(d.platform != "gpu" for d in devices):
                return None
        except Exception:
            return None

        src_path = Path(__file__).resolve().with_name("_cuda_kinetic_kernels.cu")
        if not src_path.is_file():
            return None
        arch = _detect_sm_arch()
        if arch is None:
            return None
        source_bytes = src_path.read_bytes()
        digest = hashlib.sha256(
            source_bytes + f"|{arch}|{jax.__version__}".encode()
        ).hexdigest()[:16]
        so_path = _cache_dir() / f"libgenejax_kinetic_{arch}_{digest}.so"

        if not so_path.is_file():
            nvcc = _find_nvcc()
            if nvcc is None:
                return None
            inc_dir = jax.ffi.include_dir()
            tmp_path = so_path.with_suffix(f".{os.getpid()}.tmp.so")
            cmd = [
                nvcc,
                "-O3",
                "-std=c++17",
                f"-arch={arch}",
                "--compiler-options",
                "-fPIC",
                "-shared",
                "-diag-suppress=940,2473",
                f"-I{inc_dir}",
                str(src_path),
                "-o",
                str(tmp_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                tmp_path.unlink(missing_ok=True)
                return None
            os.replace(tmp_path, so_path)

        try:
            lib = ct.CDLL(str(so_path))
            for symbol in (
                "genejax_kinetic_stage_cuda",
                "genejax_velocity_moments_cuda",
                "genejax_finish_rhs_cuda",
            ):
                fn = getattr(lib, symbol)
                ptr = ct.cast(fn, ct.c_void_p)
                jax.ffi.register_ffi_target(
                    symbol,
                    jax.ffi.pycapsule(ptr.value),
                    platform="CUDA",
                )
            lib.genejax_free_host_residual.argtypes = [ct.c_int64]
            lib.genejax_free_host_residual.restype = None
            _LOADED_LIB = lib
            return lib
        except Exception:
            return None


def cuda_kinetic_available() -> bool:
    """Return True when the fused CUDA FFI kinetic backend is active."""

    return _ensure_loaded() is not None


def allocate_host_residual_handle() -> int:
    """Allocate a process-unique handle ID for per-device pinned host residual."""

    return next(_HOST_HANDLE_COUNTER)


def free_host_residual_handle(handle_id: int) -> None:
    """Release pinned host residual allocations owned by ``handle_id``."""

    lib = _LOADED_LIB
    if lib is not None and handle_id > 0:
        lib.genejax_free_host_residual(int(handle_id))


def pack_static_cuda_arrays(static_arrays: dict[str, Any]) -> dict[str, jax.Array]:
    """Pack CSR maps, 12 RZ neighbors, and 24 geometry scalars once per model."""

    maps = static_arrays["maps"]
    indptr_rows = []
    indices_parts = []
    data_parts = []
    offset = 0
    for name in ("mm", "m", "p", "pp"):
        m = maps[name]
        if "csr_indptr" in m and "csr_indices" in m and "csr_data" in m:
            indptr = np.asarray(m["csr_indptr"], dtype=np.int32)
            indices = np.asarray(m["csr_indices"], dtype=np.int32)
            data = np.asarray(m["csr_data"], dtype=np.float64)
        else:
            raw_idx = np.asarray(m["indices"], dtype=np.int32)
            raw_data = np.asarray(m["data"], dtype=np.float64)
            mask = raw_data != 0.0
            counts = mask.sum(axis=1, dtype=np.int32)
            indptr = np.empty(raw_idx.shape[0] + 1, dtype=np.int32)
            indptr[0] = 0
            np.cumsum(counts, out=indptr[1:])
            indices = raw_idx[mask].astype(np.int32, copy=False)
            data = raw_data[mask].astype(np.float64, copy=False)
        indptr_rows.append(indptr + offset)
        indices_parts.append(indices)
        data_parts.append(data)
        offset += int(data.size)

    csr_indptr = np.stack(indptr_rows, axis=0)
    csr_indices = (
        np.concatenate(indices_parts) if offset > 0 else np.zeros((1,), dtype=np.int32)
    )
    csr_data = (
        np.concatenate(data_parts) if offset > 0 else np.zeros((1,), dtype=np.float64)
    )

    nb = static_arrays["neighbor"]
    neighbors = np.stack(
        [np.asarray(nb[key], dtype=np.int32) for key in _NEIGHBOR_ORDER],
        axis=1,
    )

    yp = static_arrays["y_prefac"]
    n_mesh = int(neighbors.shape[0])
    geom = np.stack(
        [
            np.asarray(static_arrays["is_compute"], dtype=np.float64),
            np.asarray(static_arrays["abs_b"], dtype=np.float64),
            np.asarray(static_arrays["curl_normb_y"], dtype=np.float64),
            np.asarray(static_arrays["inv_g"], dtype=np.float64),
            np.asarray(static_arrays["gyx"], dtype=np.float64),
            np.asarray(static_arrays["gyz"], dtype=np.float64),
            np.asarray(static_arrays["dabs_bdx"], dtype=np.float64),
            np.asarray(static_arrays["dabs_bdy"], dtype=np.float64),
            np.asarray(static_arrays["dabs_bdz"], dtype=np.float64),
            np.asarray(static_arrays["dgyxdy_over_g"], dtype=np.float64),
            np.asarray(static_arrays["dgyzdy_over_g"], dtype=np.float64),
            np.asarray(static_arrays["dgyzdx_over_g"], dtype=np.float64)
            - np.asarray(static_arrays["dgyxdz_over_g"], dtype=np.float64),
            np.asarray(static_arrays["prefac_buffer"], dtype=np.float64),
            np.asarray(yp["cd_mm"], dtype=np.float64),
            np.asarray(yp["cd_m"], dtype=np.float64),
            np.asarray(yp["cd_o"], dtype=np.float64),
            np.asarray(yp["cd_p"], dtype=np.float64),
            np.asarray(yp["cd_pp"], dtype=np.float64),
            np.asarray(yp["hyp_mm"], dtype=np.float64),
            np.asarray(yp["hyp_m"], dtype=np.float64),
            np.asarray(yp["hyp_o"], dtype=np.float64),
            np.asarray(yp["hyp_p"], dtype=np.float64),
            np.asarray(yp["hyp_pp"], dtype=np.float64),
            np.zeros(n_mesh, dtype=np.float64),
        ],
        axis=1,
    )
    return {
        "csr_indptr": jnp.asarray(csr_indptr, dtype=jnp.int32),
        "csr_indices": jnp.asarray(csr_indices, dtype=jnp.int32),
        "csr_data": jnp.asarray(csr_data, dtype=jnp.float64),
        "neighbors": jnp.asarray(neighbors, dtype=jnp.int32),
        "geom": jnp.asarray(geom, dtype=jnp.float64),
    }


def prepare_fields_packed_toroidal(
    field: jax.Array,
    field_halos: tuple[jax.Array, jax.Array],
    epar: jax.Array | None,
    static_arrays: dict[str, Any],
    psolvers: dict[str, Any],
    *,
    with_bpar: bool,
    with_nlin_polarization: bool,
) -> jax.Array:
    """Compute all 17 2D field terms across all owned phi planes in one batch."""

    lower, upper = field_halos
    field_all = jnp.concatenate((lower, field, upper), axis=0)
    phi_all = field_all[..., 0]
    apar_all = field_all[..., 1]
    bpar_all = field_all[..., 2]
    n_phi = field.shape[0]
    phi_indices = jnp.arange(n_phi, dtype=jnp.int32) + 2

    neighbor = static_arrays["neighbor"]
    maps = static_arrays["maps"]
    y_prefac = static_arrays["y_prefac"]
    prefac_cd_xz = psolvers["prefac_cd_xz"]

    phi_c = field[..., 0]
    apar_c = field[..., 1]
    bpar_c = field[..., 2] if with_bpar else jnp.zeros_like(phi_c)
    epar_c = jnp.zeros_like(phi_c) if epar is None else epar

    dphidx, dphidz = jax.vmap(lambda x: xz_first_derivatives(x, neighbor, prefac_cd_xz))(phi_c)
    dadx, dadz = jax.vmap(lambda x: xz_first_derivatives(x, neighbor, prefac_cd_xz))(apar_c)
    if with_bpar:
        dbpdx, dbpdz = jax.vmap(lambda x: xz_first_derivatives(x, neighbor, prefac_cd_xz))(bpar_c)
    else:
        dbpdx = jnp.zeros_like(phi_c)
        dbpdz = jnp.zeros_like(phi_c)

    if with_nlin_polarization:
        abs_b = static_arrays["abs_b"]
        prefac_h2 = psolvers["prefac_h2"]

        def h2_plane(phi_plane):
            dx, dz = xz_second_order_derivatives(phi_plane, neighbor, prefac_cd_xz)
            return -prefac_h2 * (dx * dx + dz * dz) / (2.0 * abs_b * abs_b)

        h2_all = jax.vmap(h2_plane)(phi_all)
        h2_c = h2_all[2 : 2 + n_phi]
        dh2dx, dh2dz = jax.vmap(lambda x: xz_first_derivatives(x, neighbor, prefac_cd_xz))(h2_c)
    else:
        h2_all = jnp.zeros_like(phi_all)
        h2_c = jnp.zeros_like(phi_c)
        dh2dx = jnp.zeros_like(phi_c)
        dh2dz = jnp.zeros_like(phi_c)

    def y_deriv_all(vals_all):
        def one(pidx):
            st = y_stencils_toroidal(vals_all, maps, pidx, map_backend="tile")
            return y_first(vals_all[pidx], st, y_prefac)

        return jax.vmap(one)(phi_indices)

    dphidy = y_deriv_all(phi_all)
    dady = y_deriv_all(apar_all)
    dbpdy = y_deriv_all(bpar_all) if with_bpar else jnp.zeros_like(phi_c)
    dh2dy = y_deriv_all(h2_all) if with_nlin_polarization else jnp.zeros_like(phi_c)

    return jnp.stack(
        (
            phi_c,
            apar_c,
            bpar_c,
            h2_c,
            epar_c,
            dphidx,
            dphidy,
            dphidz,
            dadx,
            dady,
            dadz,
            dbpdx,
            dbpdy,
            dbpdz,
            dh2dx,
            dh2dy,
            dh2dz,
        ),
        axis=-1,
    )


def prepare_coll_params_2d(
    moments: jax.Array,
    collog_values: jax.Array | None,
    collision_arrays: dict[str, Any],
    collision_params: dict[str, Any],
    *,
    species_offset: Any,
    n_sp_local: int,
) -> jax.Array:
    """Precompute 2D BGK pair parameters ``(nu, u_ab, 1/t_ab, mfac_ab)``."""

    # moments has shape (n_phi, n_mesh, 3, global_n_sp)
    collog = (
        jax.vmap(lambda m: _jax_coulomb_logarithm(m, collision_params))(moments)
        if collog_values is None
        else collog_values
    )
    mass = collision_arrays["mass"]
    temp_scaling = collision_arrays["temp_scaling"]
    pair = _bgk_pair_psolvers(collision_arrays, collision_params)
    global_n_sp = int(mass.shape[0])

    density_beta = moments[:, :, 0, :]  # (n_phi, n_mesh, global_n_sp)
    flow_beta = moments[:, :, 1, :]
    temp_beta = moments[:, :, 2, :]
    mass_beta = mass[None, None, :]
    temp_scaling_beta = temp_scaling[None, None, :]
    vth_beta = jnp.sqrt(temp_scaling / mass)[None, None, :]
    collog_beta = collog[:, :, None]

    def one_species(alpha_global):
        m_a = mass[alpha_global]
        t_a_scale = temp_scaling[alpha_global]
        vth_a = jnp.sqrt(t_a_scale / m_a)
        pf_nu = pair["full_nu"][alpha_global][None, None, :]
        pf_vt = pair["velpart_t"][alpha_global][None, None, :]
        pf_ua = pair["relx_u_a"][alpha_global][None, None, :]
        pf_ub = pair["relx_u_b"][alpha_global][None, None, :]
        pf_ta = pair["relx_t_a"][alpha_global][None, None, :]
        pf_tb = pair["relx_t_b"][alpha_global][None, None, :]

        dens_a = moments[:, :, 0, alpha_global][:, :, None]
        flow_a = moments[:, :, 1, alpha_global][:, :, None]
        temp_a = moments[:, :, 2, alpha_global][:, :, None]

        nu = (
            pf_nu
            * collog_beta
            * density_beta
            * (m_a * temp_beta * temp_scaling_beta + mass_beta * temp_a * t_a_scale) ** (-1.5)
        )
        u_ab = pf_ua * flow_a + pf_ub * flow_beta
        t_ab = (
            pf_ta * temp_a
            + pf_tb * temp_beta
            + pf_vt * (flow_beta * vth_beta - flow_a * vth_a) ** 2
        )
        inv_t_ab = 1.0 / t_ab
        mfac_ab = dens_a * (jnp.pi * t_ab) ** (-1.5)
        return jnp.stack((nu, u_ab, inv_t_ab, mfac_ab), axis=-1)

    # Returns (n_sp_local, n_phi, n_mesh, global_n_sp, 4) -> transpose to (n_phi, n_sp_local, ...)
    stacked = jax.vmap(one_species)(species_offset + jnp.arange(n_sp_local))
    return jnp.swapaxes(stacked, 0, 1).reshape(
        (moments.shape[0], n_sp_local, moments.shape[1], global_n_sp, 4)
    )


def build_scalars(psolvers: dict[str, Any], *, a: Any = 0.0, b: Any = 0.0, dt: Any = 0.0) -> jax.Array:
    return jnp.asarray(
        [
            psolvers["prefac_arakawa"],
            psolvers["prefac_cd_xz"],
            psolvers["prefac_cd_vp"],
            psolvers["prefac_hyp_xz"],
            psolvers["prefac_hyp_vp"],
            psolvers["rho_over_l"],
            a,
            b,
            dt,
            0.0,
        ],
        dtype=jnp.float64,
    )


def call_kinetic_stage_ffi(
    *,
    mode: int,
    f: jax.Array,
    f_halos: tuple[jax.Array, jax.Array],
    vp_halos: tuple[jax.Array, jax.Array] | None,
    packed_static: dict[str, jax.Array],
    fields_packed: jax.Array,
    coll_params: jax.Array,
    species_params: jax.Array,
    vp: jax.Array,
    mu: jax.Array,
    scalars: jax.Array,
    flags: dict[str, bool],
    extra_args: tuple[jax.Array, ...] = (),
    result_types: Any,
    input_output_aliases: dict[int, int] | None = None,
    has_side_effect: bool = False,
    host_handle: int = 0,
    is_first: bool = False,
    is_last: bool = False,
    include_induction: bool = True,
):
    """Invoke the compiled ``genejax_kinetic_stage_cuda`` XLA FFI kernel."""

    dummy_vp = jnp.zeros((1,), dtype=jnp.float64)
    vp_lo, vp_hi = (dummy_vp, dummy_vp) if vp_halos is None else vp_halos
    all_args = (
        f,
        f_halos[0],
        f_halos[1],
        vp_lo,
        vp_hi,
        packed_static["csr_indptr"],
        packed_static["csr_indices"],
        packed_static["csr_data"],
        packed_static["neighbors"],
        packed_static["geom"],
        fields_packed,
        coll_params,
        species_params,
        vp,
        mu,
        scalars,
        *extra_args,
    )
    in_layouts = tuple(_c_layout(a.ndim) for a in all_args)
    if isinstance(result_types, tuple):
        out_layouts = tuple(_c_layout(len(r.shape)) for r in result_types)
    else:
        out_layouts = _c_layout(len(result_types.shape))

    call = jax.ffi.ffi_call(
        "genejax_kinetic_stage_cuda",
        result_types,
        has_side_effect=has_side_effect,
        input_layouts=in_layouts,
        output_layouts=out_layouts,
        input_output_aliases=input_output_aliases,
    )
    return call(
        *all_args,
        mode=np.int64(mode),
        with_bpar=np.int64(int(flags["with_bpar"])),
        with_em_flutter=np.int64(int(flags["with_em_flutter"])),
        with_hyp_y=np.int64(int(flags["with_hyp_y"])),
        with_hyp_xz=np.int64(int(flags["with_hyp_xz"])),
        with_hyp_vp=np.int64(int(flags["with_hyp_vp"])),
        with_buffer_diffusion=np.int64(int(flags["with_buffer_diffusion"])),
        has_vp_halos=np.int64(int(vp_halos is not None)),
        include_induction=np.int64(int(include_induction)),
        is_first=np.int64(int(is_first)),
        is_last=np.int64(int(is_last)),
        host_handle=np.int64(int(host_handle)),
    )


def call_velocity_moments_ffi(f: jax.Array, weights: jax.Array) -> jax.Array:
    """Compute K velocity moments of ``f`` in a single coalesced GPU pass.

    Args:
        f: ``(n_phi, n_sp, n_mesh, n_vp, n_mu)`` float64 array.
        weights: ``(K, n_vp, n_mu)`` float64 array with ``K in {2, 5, 6}``.

    Returns:
        ``(n_phi, n_sp, n_mesh, K)`` float64 array.
    """

    k_moments = int(weights.shape[0])
    out_type = jax.ShapeDtypeStruct((f.shape[0], f.shape[1], f.shape[2], k_moments), f.dtype)
    call = jax.ffi.ffi_call(
        "genejax_velocity_moments_cuda",
        out_type,
        input_layouts=(_c_layout(f.ndim), _c_layout(weights.ndim)),
        output_layouts=_c_layout(4),
    )
    return call(f, weights)


def call_finish_rhs_ffi(
    pre_rhs: jax.Array,
    f: jax.Array,
    epar: jax.Array,
    vp_halos: tuple[jax.Array, jax.Array] | None,
    is_compute: jax.Array,
    species_params: jax.Array,
    inv_dv: float,
) -> jax.Array:
    """In-place dynamic induction accumulation on retained pre-dynamic RHS."""

    dummy_vp = jnp.zeros((1,), dtype=jnp.float64)
    vp_lo, vp_hi = (dummy_vp, dummy_vp) if vp_halos is None else vp_halos
    all_args = (pre_rhs, f, epar, vp_lo, vp_hi, is_compute, species_params)
    in_layouts = tuple(_c_layout(a.ndim) for a in all_args)
    out_type = jax.ShapeDtypeStruct(pre_rhs.shape, pre_rhs.dtype)
    call = jax.ffi.ffi_call(
        "genejax_finish_rhs_cuda",
        out_type,
        input_layouts=in_layouts,
        output_layouts=_c_layout(pre_rhs.ndim),
        input_output_aliases={0: 0},
    )
    return call(
        *all_args,
        has_vp_halos=np.int64(int(vp_halos is not None)),
        inv_dv=np.float64(float(inv_dv)),
    )
