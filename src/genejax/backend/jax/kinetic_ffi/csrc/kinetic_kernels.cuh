#pragma once

// Fused CUDA kinetic RHS + BGK collision + dynamic induction + RK/LSRK +
// velocity moment kernels supporting native & skew parallel stencils and
// optional RZ ghost rows (n_ghost > 0).
//
// Design:
// - 1 thread block (256 threads) per (mesh_row, species, phi_plane).
// - All row-invariant metadata (neighbors, geometry, fields, CSR maps, BGK
//   params) is loaded once into shared memory and broadcast uniformly across
//   warps.
// - Center velocity row + vp halos stay in dynamic shared memory (`s_f`).
// - Three back-to-back per-thread sub-loops (CSR y-maps -> RZ/Arakawa/drifts ->
//   BGK exp + induction + fused output / Ohm reduction) pass per-cell
//   intermediates through shared memory (`s_a`, `s_b`) to keep peak register
//   pressure at <= 80 regs/thread with 0-byte spills and 3-4 blocks/SM occupancy.

#ifdef GENEJAX_KINETIC_CUDA

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "kinetic_common.hpp"

namespace genejax_kinetic {

__device__ __forceinline__ double warp_reduce_sum(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <bool EXTENDED>
__device__ __forceinline__ const double* fetch_row_ptr(
    const double* owned_plane,
    const double* ghost_plane,
    int col,
    int n_mesh,
    int V,
    int n_ghost) {
    if constexpr (!EXTENDED) {
        return owned_plane + (int64_t)col * V;
    } else {
        if (n_ghost == 0 || col < n_mesh) {
            return owned_plane + (int64_t)col * V;
        }
        return ghost_plane + (int64_t)(col - n_mesh) * V;
    }
}

template <int MODE, bool EXTENDED = false>
__global__ __launch_bounds__(kBlockSize, 3) void fused_kinetic_plane_kernel(
    const double* __restrict__ f_mm_all,
    const double* __restrict__ f_m_all,
    const double* __restrict__ f_c_all,
    const double* __restrict__ f_p_all,
    const double* __restrict__ f_pp_all,
    const double* __restrict__ f_base,
    const double* __restrict__ f_lower,
    const double* __restrict__ f_upper,
    const double* __restrict__ f_ghost,
    const double* __restrict__ f_ghost_lower,
    const double* __restrict__ f_ghost_upper,
    const double* __restrict__ vp_lo,
    const double* __restrict__ vp_hi,
    const int32_t* __restrict__ csr_indptr,
    const int32_t* __restrict__ csr_indices,
    const double* __restrict__ csr_data,
    const int32_t* __restrict__ neighbors,
    const double* __restrict__ geom,
    const double* __restrict__ fields_packed,
    const double* __restrict__ coll_params,
    const double* __restrict__ species_params,
    const double* __restrict__ vp_arr,
    const double* __restrict__ mu_arr,
    const double* __restrict__ scalars,
    const double* __restrict__ orig_all,
    const double* __restrict__ ohm_v_weights,
    const double* __restrict__ ohm_sp_params,
    double* __restrict__ out0,
    double* __restrict__ out1,
    double* __restrict__ ohm_lam_out,
    double* __restrict__ ohm_b_out,
    int n_phi,
    int n_sp,
    int global_n_sp,
    int n_mesh,
    int n_mesh_fields,
    int n_ghost,
    int n_vp,
    int n_mu,
    int fixed_k,
    KernelFlags flags) {
    const int i = blockIdx.x;
    const int sp = blockIdx.y;
    const int k = (fixed_k >= 0) ? fixed_k : blockIdx.z;
    if (i >= n_mesh || sp >= n_sp || k >= n_phi) return;

    const int tid = threadIdx.x;
    const int V = n_vp * n_mu;
    const int64_t sp_plane_elems = (int64_t)n_mesh * V;
    const int64_t phi_plane_elems = (int64_t)n_sp * sp_plane_elems;
    const int64_t sp_offset = (int64_t)sp * sp_plane_elems;
    const int64_t row_offset = (int64_t)i * V;
    const int64_t ksp_row = (int64_t)k * phi_plane_elems + sp_offset + row_offset;

    // Fast path for non-compute / padded rows: RHS is identically zero.
    if (geom[(int64_t)i * 24 + 0] == 0.0) {
        const double* f_c_fast = (fixed_k >= 0)
            ? (f_c_all + sp_offset)
            : (f_base + (int64_t)k * phi_plane_elems + sp_offset);
        if constexpr (MODE == MODE_RHS) {
            for (int v = tid; v < V; v += kBlockSize) out0[ksp_row + v] = 0.0;
        } else if constexpr (MODE == MODE_OHM) {
            if (tid == 0) {
                int64_t out_idx = ((int64_t)k * n_sp + sp) * n_mesh + i;
                ohm_lam_out[out_idx] = 0.0;
                ohm_b_out[out_idx] = 0.0;
            }
        } else if constexpr (MODE == MODE_OHM_CACHED) {
            for (int v = tid; v < V; v += kBlockSize) out0[ksp_row + v] = 0.0;
            if (tid == 0) {
                int64_t out_idx = ((int64_t)k * n_sp + sp) * n_mesh + i;
                ohm_lam_out[out_idx] = 0.0;
                ohm_b_out[out_idx] = 0.0;
            }
        } else if constexpr (MODE == MODE_FERK4_FIRST) {
            for (int v = tid; v < V; v += kBlockSize) {
                double f0 = f_c_fast[row_offset + v];
                out0[ksp_row + v] = f0;
                out1[ksp_row + v] = f0;
            }
        } else if constexpr (MODE == MODE_FERK4_ADVANCE) {
            for (int v = tid; v < V; v += kBlockSize) out1[ksp_row + v] = orig_all[ksp_row + v];
        } else if constexpr (MODE == MODE_FERK4_FINAL) {
            // acc unchanged.
        } else if constexpr (MODE == MODE_LSRK_FIRST) {
            for (int v = tid; v < V; v += kBlockSize) out0[ksp_row + v] = 0.0;
        } else if constexpr (MODE == MODE_LSRK_RESIDUAL) {
            const double a = scalars[6];
            for (int v = tid; v < V; v += kBlockSize) out0[ksp_row + v] = a * out0[ksp_row + v];
        } else if constexpr (MODE == MODE_LSRK_FIRST_FUSED) {
            for (int v = tid; v < V; v += kBlockSize) out1[ksp_row + v] = 0.0;
        } else if constexpr (MODE == MODE_LSRK_STAGE_FUSED) {
            const double a = scalars[6];
            const double b = scalars[7];
            for (int v = tid; v < V; v += kBlockSize) {
                double r_new = a * out1[ksp_row + v];
                if (!flags.is_last) out1[ksp_row + v] = r_new;
                out0[ksp_row + v] = f_c_fast[row_offset + v] + b * r_new;
            }
        } else if constexpr (MODE == MODE_LSRK_HOST_STAGE) {
            const double a = scalars[6];
            const double b = scalars[7];
            const int64_t plane_row = sp_offset + row_offset;
            for (int v = tid; v < V; v += kBlockSize) {
                double r_new = flags.is_first ? 0.0 : (a * out1[plane_row + v]);
                if (!flags.is_last) out1[plane_row + v] = r_new;
                out0[ksp_row + v] = f_c_fast[row_offset + v] + b * r_new;
            }
        }
        return;
    }

    // Dynamic shared memory layout:
    // s_f: (n_vp + 4) * n_mu doubles (center row + 2 lower/upper vp halos)
    // s_a: V doubles (dfdy in sub-loop 1 -> static_rhs in sub-loop 2)
    // s_b: V doubles (hyp_y in sub-loop 1 -> dfdvp in sub-loop 2)
    // s_exp_vp: global_n_sp * n_vp doubles (separable BGK exp(-dv^2 * c2))
    // s_exp_mu: global_n_sp * n_mu doubles (separable BGK exp(-B*mu * c2))
    extern __shared__ double smem[];
    const int halo_elems = 2 * n_mu;
    double* s_f = smem;
    double* s_a = s_f + (n_vp + 4) * n_mu;
    double* s_b = s_a + V;
    double* s_exp_vp = s_b + V;
    double* s_exp_mu = s_exp_vp + global_n_sp * n_vp;

    __shared__ const double* s_planes[5];
    __shared__ const double* s_gplanes[5];
    __shared__ int32_t s_nb[12];
    __shared__ double s_geom[24];
    __shared__ double s_fld[17];
    __shared__ double s_zeta0[8];
    __shared__ double s_zeta_mu[8];
    __shared__ double s_zeta_vp[8];
    __shared__ double s_coll[kMaxSpecies * 4];
    __shared__ double s_sp[5];
    __shared__ double s_row[16];
    __shared__ double s_sc[9];
    __shared__ int32_t s_map_start[4];
    __shared__ int32_t s_map_len[4];
    __shared__ int32_t s_map_col[4][kMaxMapCache];
    __shared__ double s_map_w[4][kMaxMapCache];
    __shared__ double s_red[4][kBlockSize / 32];

    if (tid == 0) {
        if (fixed_k >= 0) {
            s_planes[0] = f_mm_all + sp_offset;
            s_planes[1] = f_m_all + sp_offset;
            s_planes[2] = f_c_all + sp_offset;
            s_planes[3] = f_p_all + sp_offset;
            s_planes[4] = f_pp_all + sp_offset;
        } else {
            auto resolve_plane = [&](int tk) -> const double* {
                if (tk < 0) return f_lower + (int64_t)(tk + 2) * phi_plane_elems + sp_offset;
                if (tk >= n_phi) return f_upper + (int64_t)(tk - n_phi) * phi_plane_elems + sp_offset;
                return f_base + (int64_t)tk * phi_plane_elems + sp_offset;
            };
            s_planes[0] = resolve_plane(k - 2);
            s_planes[1] = resolve_plane(k - 1);
            s_planes[2] = f_base + (int64_t)k * phi_plane_elems + sp_offset;
            s_planes[3] = resolve_plane(k + 1);
            s_planes[4] = resolve_plane(k + 2);
        }
        if constexpr (EXTENDED) {
            if (n_ghost > 0) {
                const int64_t g_sp_plane = (int64_t)n_ghost * V;
                const int64_t g_phi_plane = (int64_t)n_sp * g_sp_plane;
                const int64_t g_sp_off = (int64_t)sp * g_sp_plane;
                auto resolve_gplane = [&](int tk) -> const double* {
                    if (tk < 0) return f_ghost_lower + (int64_t)(tk + 2) * g_phi_plane + g_sp_off;
                    if (tk >= n_phi) return f_ghost_upper + (int64_t)(tk - n_phi) * g_phi_plane + g_sp_off;
                    return f_ghost + (int64_t)tk * g_phi_plane + g_sp_off;
                };
                s_gplanes[0] = resolve_gplane(k - 2);
                s_gplanes[1] = resolve_gplane(k - 1);
                s_gplanes[2] = f_ghost + (int64_t)k * g_phi_plane + g_sp_off;
                s_gplanes[3] = resolve_gplane(k + 1);
                s_gplanes[4] = resolve_gplane(k + 2);
            } else {
                for (int p = 0; p < 5; ++p) s_gplanes[p] = nullptr;
            }
        }
    }
    if (tid < 12) s_nb[tid] = neighbors[(int64_t)i * 12 + tid];
    if (tid < 24) s_geom[tid] = geom[(int64_t)i * 24 + tid];
    if (tid < 17) {
        const int f_stride = EXTENDED ? n_mesh_fields : n_mesh;
        s_fld[tid] = fields_packed[((int64_t)k * f_stride + i) * 17 + tid];
    }
    if (tid < 5) s_sp[tid] = species_params[(int64_t)sp * 5 + tid];
    if (tid < 9) s_sc[tid] = scalars[tid];
    if (tid < global_n_sp * 4) {
        int64_t cbase = ((((int64_t)k * n_sp + sp) * n_mesh + i) * global_n_sp) * 4;
        s_coll[tid] = coll_params[cbase + tid];
    }
    if (tid < 4) {
        int64_t ptr_idx = (int64_t)tid * (n_mesh + 1) + i;
        int32_t st = csr_indptr[ptr_idx];
        int32_t en = csr_indptr[ptr_idx + 1];
        s_map_start[tid] = st;
        s_map_len[tid] = en - st;
    }

    __syncthreads();

    const double* f_c_ptr = s_planes[2];
    const double* g_c_ptr = EXTENDED ? s_gplanes[2] : nullptr;
    if (flags.has_vp_halos) {
        int64_t h_base = (((int64_t)k * n_sp + sp) * n_mesh + i) * (2 * n_mu);
        for (int idx = tid; idx < halo_elems; idx += kBlockSize) {
            s_f[idx] = vp_lo[h_base + idx];
            s_f[(n_vp + 2) * n_mu + idx] = vp_hi[h_base + idx];
        }
    } else {
        for (int idx = tid; idx < halo_elems; idx += kBlockSize) {
            s_f[idx] = 0.0;
            s_f[(n_vp + 2) * n_mu + idx] = 0.0;
        }
    }
    for (int v = tid; v < V; v += kBlockSize) {
        s_f[halo_elems + v] = __ldg(f_c_ptr + row_offset + v);
    }

    // Load 4 forward CSR map rows in parallel across 4 warps (threads 0..127).
    if (tid < 128) {
        int d = tid >> 5;
        int q = tid & 31;
        if (q < s_map_len[d]) {
            int idx = s_map_start[d] + q;
            s_map_col[d][q] = csr_indices[idx];
            s_map_w[d][q] = csr_data[idx];
        }
    }

    // Precompute row-invariant derived scalars once in thread 128.
    if (tid == 128) {
        const double mass = s_sp[0];
        const double charge = s_sp[1];
        const double temp_scaling = s_sp[2];
        const double prefac_bpar = s_sp[3];
        const double em_flutter = s_sp[4];
        const double rho_over_l = s_sc[5];
        const double sqrt_2mt = sqrt(2.0 * mass * temp_scaling);
        const double pf_fl_xyz =
            flags.with_em_flutter ? (em_flutter * sqrt(2.0 * temp_scaling / mass) * charge) : 0.0;
        s_row[0] = sqrt_2mt * rho_over_l / charge;
        s_row[1] = rho_over_l / charge;
        s_row[2] = 1.0 / sqrt_2mt;
        s_row[3] = pf_fl_xyz;
        s_row[4] = flags.with_em_flutter ? (em_flutter * rho_over_l / sqrt_2mt) : 0.0;
        s_row[5] = (charge / sqrt_2mt) * s_fld[4] * s_geom[0];
        s_row[6] = charge * s_fld[5] + mass * s_fld[14];
        s_row[7] = charge * s_fld[6] + mass * s_fld[15];
        s_row[8] = charge * s_fld[7] + mass * s_fld[16];
        s_row[9] = temp_scaling * s_geom[6] + (flags.with_bpar ? prefac_bpar * s_fld[11] : 0.0);
        s_row[10] = temp_scaling * s_geom[7] + (flags.with_bpar ? prefac_bpar * s_fld[12] : 0.0);
        s_row[11] = temp_scaling * s_geom[8] + (flags.with_bpar ? prefac_bpar * s_fld[13] : 0.0);
        s_row[12] = s_fld[10] - s_geom[5] * s_fld[9];
        s_row[13] = s_geom[4] * s_fld[9] - s_fld[8];
        s_row[14] = s_geom[5] * s_fld[8] - s_geom[4] * s_fld[10];
        s_row[15] = temp_scaling;
    }

    // Precompute Arakawa zeta coefficients at the 8 RZ neighbors (threads 160..167).
    if (tid >= 160 && tid < 168) {
        constexpr int kArakMap[8] = {1, 2, 5, 6, 8, 9, 10, 11};
        int slot = tid - 160;
        int nb_i = s_nb[kArakMap[slot]];
        const int f_stride = EXTENDED ? n_mesh_fields : n_mesh;
        const double* f_nb = fields_packed + ((int64_t)k * f_stride + nb_i) * 17;
        const double mass = s_sp[0];
        const double charge = s_sp[1];
        const double temp_scaling = s_sp[2];
        const double pf_fl_xyz =
            flags.with_em_flutter ? (s_sp[4] * sqrt(2.0 * temp_scaling / mass) * charge) : 0.0;
        s_zeta0[slot] = charge * f_nb[0] + mass * f_nb[3];
        s_zeta_mu[slot] = flags.with_bpar ? (s_sp[3] * f_nb[2]) : 0.0;
        s_zeta_vp[slot] = -pf_fl_xyz * f_nb[1];
    }

    // Separable BGK Maxwellian exponentials: exp(-(dv^2 + B*mu)*c2) = exp(-dv^2*c2) * exp(-B*mu*c2).
    {
        const int n_exp_vp = global_n_sp * n_vp;
        const int n_exp_mu = global_n_sp * n_mu;
        for (int idx = tid; idx < n_exp_vp; idx += kBlockSize) {
            const int beta = idx / n_vp;
            const int ivp = idx - beta * n_vp;
            const double dv = vp_arr[ivp] - s_coll[beta * 4 + 1];
            s_exp_vp[idx] = exp(-(dv * dv) * s_coll[beta * 4 + 2]);
        }
        for (int idx = tid; idx < n_exp_mu; idx += kBlockSize) {
            const int beta = idx / n_mu;
            const int imu = idx - beta * n_mu;
            s_exp_mu[idx] = exp(-(s_geom[1] * mu_arr[imu]) * s_coll[beta * 4 + 2]);
        }
    }

    __syncthreads();

    // -------------------------------------------------------------------------
    // SUB-LOOP 1: 4 forward parallel CSR maps -> s_a[v] = dfdy, s_b[v] = hyp_y
    // -------------------------------------------------------------------------
    {
        constexpr int kCdIdx[4] = {13, 14, 16, 17};
        constexpr int kHypIdx[4] = {18, 19, 21, 22};
        constexpr int kPlaneIdx[4] = {0, 1, 3, 4};

        if (V <= 2 * kBlockSize) {
            const int v0 = tid;
            const int v1 = tid + kBlockSize;
            const bool has_v0 = (v0 < V);
            const bool has_v1 = (v1 < V);
            double df0 = has_v0 ? (s_geom[15] * s_f[halo_elems + v0]) : 0.0;
            double df1 = has_v1 ? (s_geom[15] * s_f[halo_elems + v1]) : 0.0;
            double hy0 = (flags.with_hyp_y && has_v0) ? (s_geom[20] * s_f[halo_elems + v0]) : 0.0;
            double hy1 = (flags.with_hyp_y && has_v1) ? (s_geom[20] * s_f[halo_elems + v1]) : 0.0;

            for (int d = 0; d < 4; ++d) {
                const double* fp = s_planes[kPlaneIdx[d]];
                const double* gp = EXTENDED ? s_gplanes[kPlaneIdx[d]] : nullptr;
                const int len = s_map_len[d];
                const int lim = (len <= kMaxMapCache) ? len : kMaxMapCache;
                double m0 = 0.0, m1 = 0.0;
                for (int q = 0; q < lim; ++q) {
                    const double w = s_map_w[d][q];
                    const double* row_p = fetch_row_ptr<EXTENDED>(fp, gp, s_map_col[d][q], n_mesh, V, n_ghost);
                    if (has_v0) m0 += w * __ldg(row_p + v0);
                    if (has_v1) m1 += w * __ldg(row_p + v1);
                }
                if (len > kMaxMapCache) {
                    const int st = s_map_start[d];
                    for (int q = kMaxMapCache; q < len; ++q) {
                        const double w = csr_data[st + q];
                        const double* row_p = fetch_row_ptr<EXTENDED>(fp, gp, csr_indices[st + q], n_mesh, V, n_ghost);
                        if (has_v0) m0 += w * __ldg(row_p + v0);
                        if (has_v1) m1 += w * __ldg(row_p + v1);
                    }
                }
                const double cd_d = s_geom[kCdIdx[d]];
                df0 += cd_d * m0;
                df1 += cd_d * m1;
                if (flags.with_hyp_y) {
                    const double hyp_d = s_geom[kHypIdx[d]];
                    hy0 += hyp_d * m0;
                    hy1 += hyp_d * m1;
                }
            }
            if (has_v0) { s_a[v0] = df0; s_b[v0] = hy0; }
            if (has_v1) { s_a[v1] = df1; s_b[v1] = hy1; }
        } else {
            for (int v = tid; v < V; v += kBlockSize) {
                const double f0 = s_f[halo_elems + v];
                s_a[v] = s_geom[15] * f0;
                s_b[v] = flags.with_hyp_y ? (s_geom[20] * f0) : 0.0;
            }
            for (int d = 0; d < 4; ++d) {
                const double* fp = s_planes[kPlaneIdx[d]];
                const double* gp = EXTENDED ? s_gplanes[kPlaneIdx[d]] : nullptr;
                const int len = s_map_len[d];
                const int lim = (len <= kMaxMapCache) ? len : kMaxMapCache;
                const double cd_d = s_geom[kCdIdx[d]];
                const double hyp_d = s_geom[kHypIdx[d]];
                for (int v = tid; v < V; v += kBlockSize) {
                    double m_val = 0.0;
                    for (int q = 0; q < lim; ++q) {
                        const double* row_p = fetch_row_ptr<EXTENDED>(fp, gp, s_map_col[d][q], n_mesh, V, n_ghost);
                        m_val += s_map_w[d][q] * __ldg(row_p + v);
                    }
                    if (len > kMaxMapCache) {
                        const int st = s_map_start[d];
                        for (int q = kMaxMapCache; q < len; ++q) {
                            const double* row_p = fetch_row_ptr<EXTENDED>(fp, gp, csr_indices[st + q], n_mesh, V, n_ghost);
                            m_val += csr_data[st + q] * __ldg(row_p + v);
                        }
                    }
                    s_a[v] += cd_d * m_val;
                    if (flags.with_hyp_y) s_b[v] += hyp_d * m_val;
                }
            }
        }
    }

    // Optional skew-symmetrized parallel derivative:
    // D_s f = 0.5 * (dfdy - cd_o * f0 - skw_post * sum_d (M_{d,T} * diag(skw_pre_d)) @ plane(k - offset_d))
    // Reuses s_map_* shared arrays so native hot path pays zero smem/reg overhead.
    if constexpr (EXTENDED) {
      if (flags.use_skew) {
        __syncthreads();
        if (tid < 4) {
            int64_t ptr_idx = (int64_t)(tid + 4) * (n_mesh + 1) + i;
            int32_t st = csr_indptr[ptr_idx];
            int32_t en = csr_indptr[ptr_idx + 1];
            s_map_start[tid] = st;
            s_map_len[tid] = en - st;
        }
        __syncthreads();
        if (tid < 128) {
            int d = tid >> 5;
            int q = tid & 31;
            if (q < s_map_len[d]) {
                int idx = s_map_start[d] + q;
                s_map_col[d][q] = csr_indices[idx];
                s_map_w[d][q] = csr_data[idx];
            }
        }
        __syncthreads();

        constexpr int kSkewPlaneIdx[4] = {4, 3, 1, 0};
        for (int v = tid; v < V; v += kBlockSize) {
            double tr = 0.0;
            for (int d = 0; d < 4; ++d) {
                const double* fp = s_planes[kSkewPlaneIdx[d]];
                const double* gp = s_gplanes[kSkewPlaneIdx[d]];
                const int len = s_map_len[d];
                const int lim = (len <= kMaxMapCache) ? len : kMaxMapCache;
                for (int q = 0; q < lim; ++q) {
                    const double* row_p = fetch_row_ptr<true>(fp, gp, s_map_col[d][q], n_mesh, V, n_ghost);
                    tr += s_map_w[d][q] * __ldg(row_p + v);
                }
                if (len > kMaxMapCache) {
                    const int st = s_map_start[d];
                    for (int q = kMaxMapCache; q < len; ++q) {
                        const double* row_p = fetch_row_ptr<true>(fp, gp, csr_indices[st + q], n_mesh, V, n_ghost);
                        tr += csr_data[st + q] * __ldg(row_p + v);
                    }
                }
            }
            const double f0 = s_f[halo_elems + v];
            s_a[v] = 0.5 * (s_a[v] - s_geom[15] * f0 - s_geom[23] * tr);
        }
      }
    }

    // -------------------------------------------------------------------------
    // SUB-LOOP 2: RZ stencils + Arakawa + vp + drifts -> s_a[v] = static_rhs,
    //             s_b[v] = dfdvp
    // -------------------------------------------------------------------------
    for (int v = tid; v < V; v += kBlockSize) {
        const int ivp = v / n_mu;
        const int imu = v - ivp * n_mu;
        const double vp_val = vp_arr[ivp];
        const double mu_val = mu_arr[imu];
        const double f0 = s_f[halo_elems + v];

        double dfdvp, hyp_vp;
        {
            const double fm2 = s_f[ivp * n_mu + imu];
            const double fm1 = s_f[(ivp + 1) * n_mu + imu];
            const double fp1 = s_f[(ivp + 3) * n_mu + imu];
            const double fp2 = s_f[(ivp + 4) * n_mu + imu];
            dfdvp = s_sc[2] * (-fp2 * (1.0 / 12.0) + fp1 * (2.0 / 3.0)
                               - fm1 * (2.0 / 3.0) + fm2 * (1.0 / 12.0));
            hyp_vp = flags.with_hyp_vp
                ? (-s_sc[4] * (fm2 - 4.0 * fm1 + 6.0 * f0 - 4.0 * fp1 + fp2))
                : 0.0;
        }

        double dfdx, dfdz, hyp_xz = 0.0, dif_xz = 0.0, arak;
        {
            const double f_xm2 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[0], n_mesh, V, n_ghost) + v);
            const double f_xp2 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[3], n_mesh, V, n_ghost) + v);
            const double f_zm2 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[4], n_mesh, V, n_ghost) + v);
            const double f_zp2 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[7], n_mesh, V, n_ghost) + v);
            dfdx = (-f_xp2 + f_xm2) * (1.0 / 12.0);
            dfdz = (-f_zp2 + f_zm2) * (1.0 / 12.0);
            if (flags.with_hyp_xz) hyp_xz = f_xm2 + f_xp2 + f_zm2 + f_zp2 + 20.0 * f0;
        }
        {
            const double f_xm1 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[1], n_mesh, V, n_ghost) + v);
            const double f_xp1 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[2], n_mesh, V, n_ghost) + v);
            const double f_zm1 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[5], n_mesh, V, n_ghost) + v);
            const double f_zp1 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[6], n_mesh, V, n_ghost) + v);
            const double f_m1m1 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[8], n_mesh, V, n_ghost) + v);
            const double f_m1p1 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[9], n_mesh, V, n_ghost) + v);
            const double f_p1m1 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[10], n_mesh, V, n_ghost) + v);
            const double f_p1p1 = __ldg(fetch_row_ptr<EXTENDED>(f_c_ptr, g_c_ptr, s_nb[11], n_mesh, V, n_ghost) + v);

            dfdx = s_sc[1] * (dfdx + (f_xp1 - f_xm1) * (2.0 / 3.0));
            dfdz = s_sc[1] * (dfdz + (f_zp1 - f_zm1) * (2.0 / 3.0));
            if (flags.with_hyp_xz) {
                hyp_xz = -s_sc[3] * (
                    hyp_xz - 8.0 * (f_xm1 + f_xp1 + f_zm1 + f_zp1)
                    + 2.0 * (f_m1p1 + f_p1m1 + f_m1m1 + f_p1p1));
            }
            if (flags.with_buffer_diffusion) {
                dif_xz = s_geom[12] * (f_xm1 + f_xp1 + f_zm1 + f_zp1 - 4.0 * f0);
            }
            const double z_xm1 = s_zeta0[0] + mu_val * s_zeta_mu[0] + vp_val * s_zeta_vp[0];
            const double z_xp1 = s_zeta0[1] + mu_val * s_zeta_mu[1] + vp_val * s_zeta_vp[1];
            const double z_zm1 = s_zeta0[2] + mu_val * s_zeta_mu[2] + vp_val * s_zeta_vp[2];
            const double z_zp1 = s_zeta0[3] + mu_val * s_zeta_mu[3] + vp_val * s_zeta_vp[3];
            arak = (z_xp1 - z_xm1) * (f_zp1 - f_zm1) - (z_zp1 - z_zm1) * (f_xp1 - f_xm1)
                 + z_xp1 * (f_p1p1 - f_p1m1) - z_xm1 * (f_m1p1 - f_m1m1)
                 - z_zp1 * (f_p1p1 - f_m1p1) + z_zm1 * (f_p1m1 - f_m1m1);
            const double z_m1m1 = s_zeta0[4] + mu_val * s_zeta_mu[4] + vp_val * s_zeta_vp[4];
            const double z_m1p1 = s_zeta0[5] + mu_val * s_zeta_mu[5] + vp_val * s_zeta_vp[5];
            const double z_p1m1 = s_zeta0[6] + mu_val * s_zeta_mu[6] + vp_val * s_zeta_vp[6];
            const double z_p1p1 = s_zeta0[7] + mu_val * s_zeta_mu[7] + vp_val * s_zeta_vp[7];
            arak += z_p1p1 * (f_zp1 - f_xp1) - z_m1m1 * (f_xm1 - f_zm1)
                  - z_m1p1 * (f_zp1 - f_xm1) + z_p1m1 * (f_xp1 - f_zm1);
        }

        const double dfdy = s_a[v];
        const double hyp_y = flags.with_hyp_y ? (-s_b[v]) : 0.0;
        const double grad_h_x = s_row[6] + mu_val * s_row[9];
        const double grad_h_y = s_row[7] + mu_val * s_row[10];
        const double grad_h_z = s_row[8] + mu_val * s_row[11];
        const double grad_h_y_fl = grad_h_y - s_row[3] * s_fld[9] * vp_val;

        double pb = s_sc[0] * arak;
        pb -= dfdz * (-mu_val * s_row[15] * s_geom[6] + s_geom[4] * grad_h_y_fl);
        pb -= dfdx * (mu_val * s_row[15] * s_geom[8] - s_geom[5] * grad_h_y_fl);
        pb -= dfdy * (
            -s_geom[4] * (grad_h_z - s_row[3] * s_fld[10] * vp_val)
            + s_geom[5] * (grad_h_x - s_row[3] * s_fld[8] * vp_val));
        const double bx_adv = pb * s_geom[3] * s_row[1];

        const double bs_adv = (
            -2.0 * s_row[2] * s_geom[1] * dfdy * vp_val
            + 2.0 * s_row[1] * vp_val * vp_val * (
                -s_geom[10] * dfdx + s_geom[11] * dfdy + s_geom[9] * dfdz)
        ) * s_row[15];

        const double curv_grad =
            -s_geom[10] * grad_h_x + s_geom[11] * grad_h_y + s_geom[9] * grad_h_z;
        const double fl_grad =
            grad_h_x * s_row[12] + grad_h_z * s_row[13] + grad_h_y * s_row[14];
        const double vp_adv = (
            s_row[2] * s_geom[1] * grad_h_y
            - s_row[1] * curv_grad * vp_val
            - s_row[4] * s_geom[3] * fl_grad
        ) * dfdvp;

        const double bps = s_geom[1] + s_row[0] * s_geom[2] * vp_val;
        s_a[v] = ((bs_adv + bx_adv + vp_adv) / bps + hyp_xz + hyp_vp + hyp_y + dif_xz) * s_geom[0];
        s_b[v] = dfdvp;
    }

    // -------------------------------------------------------------------------
    // SUB-LOOP 3: BGK (table lookup) + induction + fused output / Ohm reduction
    // -------------------------------------------------------------------------
    double loc_b_base = 0.0;
    double loc_b_curl = 0.0;
    double loc_lam_base = 0.0;
    double loc_lam_curl = 0.0;
    const double ohm_lam_ps =
        (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) ? ohm_sp_params[(int64_t)sp * 3 + 0] : 0.0;
    const double ohm_b_ps =
        (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) ? ohm_sp_params[(int64_t)sp * 3 + 1] : 0.0;
    const double ohm_bps =
        (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) ? ohm_sp_params[(int64_t)sp * 3 + 2] : 0.0;

    for (int v = tid; v < V; v += kBlockSize) {
        const int ivp = v / n_mu;
        const int imu = v - ivp * n_mu;
        const double vp_val = vp_arr[ivp];
        const double f0 = s_f[halo_elems + v];
        const double bps = s_geom[1] + s_row[0] * s_geom[2] * vp_val;
        const double absb_over_bps = s_geom[1] / bps;

        double pre_rhs = s_a[v];
        for (int beta = 0; beta < global_n_sp; ++beta) {
            const double maxw =
                s_coll[beta * 4 + 3] * absb_over_bps
                * s_exp_vp[beta * n_vp + ivp] * s_exp_mu[beta * n_mu + imu];
            pre_rhs += s_coll[beta * 4 + 0] * (maxw - f0) * s_geom[0];
        }

        const double dfdvp = s_b[v];
        const double rhs = flags.include_induction ? (pre_rhs + s_row[5] * dfdvp) : pre_rhs;

        if constexpr (MODE == MODE_RHS) {
            out0[ksp_row + v] = rhs;
        } else if constexpr (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) {
            if constexpr (MODE == MODE_OHM_CACHED) {
                out0[ksp_row + v] = pre_rhs;
            }
            const double vw = __ldg(ohm_v_weights + v);
            const double vw2 = vw * vp_val;
            loc_b_base += ohm_b_ps * vw * pre_rhs;
            loc_b_curl += ohm_b_ps * ohm_bps * vw2 * pre_rhs;
            loc_lam_base += ohm_lam_ps * vw * dfdvp;
            loc_lam_curl += ohm_lam_ps * ohm_bps * vw2 * dfdvp;
        } else if constexpr (MODE == MODE_FERK4_FIRST) {
            out0[ksp_row + v] = f0 + s_sc[6] * rhs;
            out1[ksp_row + v] = f0 + s_sc[7] * rhs;
        } else if constexpr (MODE == MODE_FERK4_ADVANCE) {
            out0[ksp_row + v] = out0[ksp_row + v] + s_sc[6] * rhs;
            out1[ksp_row + v] = orig_all[ksp_row + v] + s_sc[7] * rhs;
        } else if constexpr (MODE == MODE_FERK4_FINAL) {
            out0[ksp_row + v] = out0[ksp_row + v] + s_sc[6] * rhs;
        } else if constexpr (MODE == MODE_LSRK_FIRST) {
            out0[ksp_row + v] = s_sc[8] * rhs;
        } else if constexpr (MODE == MODE_LSRK_RESIDUAL) {
            out0[ksp_row + v] = s_sc[6] * out0[ksp_row + v] + s_sc[8] * rhs;
        } else if constexpr (MODE == MODE_LSRK_FIRST_FUSED) {
            const double r_new = s_sc[8] * rhs;
            out1[ksp_row + v] = r_new;
            out0[ksp_row + v] = f0 + s_sc[7] * r_new;
        } else if constexpr (MODE == MODE_LSRK_STAGE_FUSED) {
            const double r_new = s_sc[6] * out1[ksp_row + v] + s_sc[8] * rhs;
            if (!flags.is_last) out1[ksp_row + v] = r_new;
            out0[ksp_row + v] = f0 + s_sc[7] * r_new;
        } else if constexpr (MODE == MODE_LSRK_HOST_STAGE) {
            const int64_t plane_row = sp_offset + row_offset;
            const double r_old = flags.is_first ? 0.0 : out1[plane_row + v];
            const double r_new = flags.is_first ? (s_sc[8] * rhs) : (s_sc[6] * r_old + s_sc[8] * rhs);
            if (!flags.is_last) out1[plane_row + v] = r_new;
            out0[ksp_row + v] = f0 + s_sc[7] * r_new;
        }
    }

    if constexpr (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        loc_b_base = warp_reduce_sum(loc_b_base);
        loc_b_curl = warp_reduce_sum(loc_b_curl);
        loc_lam_base = warp_reduce_sum(loc_lam_base);
        loc_lam_curl = warp_reduce_sum(loc_lam_curl);
        if (lane == 0) {
            s_red[0][warp] = loc_b_base;
            s_red[1][warp] = loc_b_curl;
            s_red[2][warp] = loc_lam_base;
            s_red[3][warp] = loc_lam_curl;
        }
        __syncthreads();
        if (warp == 0) {
            constexpr int n_warps = kBlockSize / 32;
            double sb = (lane < n_warps) ? s_red[0][lane] : 0.0;
            double sbc = (lane < n_warps) ? s_red[1][lane] : 0.0;
            double sl = (lane < n_warps) ? s_red[2][lane] : 0.0;
            double slc = (lane < n_warps) ? s_red[3][lane] : 0.0;
            sb = warp_reduce_sum(sb);
            sbc = warp_reduce_sum(sbc);
            sl = warp_reduce_sum(sl);
            slc = warp_reduce_sum(slc);
            if (lane == 0) {
                int64_t out_idx = ((int64_t)k * n_sp + sp) * n_mesh + i;
                double mask = (s_geom[0] == 1.0) ? 1.0 : 0.0;
                ohm_lam_out[out_idx] = mask * (s_geom[1] * sl + s_geom[2] * slc);
                ohm_b_out[out_idx] = mask * (s_geom[1] * sb + s_geom[2] * sbc);
            }
        }
    }
}

template <int K>
__global__ __launch_bounds__(kBlockSize, 4) void velocity_moments_kernel(
    const double* __restrict__ f,
    const double* __restrict__ weights,
    double* __restrict__ out,
    int n_phi,
    int n_sp,
    int n_mesh,
    int V) {
    const int i = blockIdx.x;
    const int sp = blockIdx.y;
    const int k = blockIdx.z;
    if (i >= n_mesh || sp >= n_sp || k >= n_phi) return;

    const int tid = threadIdx.x;
    const int64_t row_base = (((int64_t)k * n_sp + sp) * n_mesh + i) * V;
    double acc[K];
    #pragma unroll
    for (int m = 0; m < K; ++m) acc[m] = 0.0;

    for (int v = tid; v < V; v += kBlockSize) {
        const double fv = __ldg(f + row_base + v);
        #pragma unroll
        for (int m = 0; m < K; ++m) {
            acc[m] += fv * __ldg(weights + (int64_t)m * V + v);
        }
    }

    __shared__ double s_red[K][kBlockSize / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int m = 0; m < K; ++m) {
        double val = warp_reduce_sum(acc[m]);
        if (lane == 0) s_red[m][warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        constexpr int n_warps = kBlockSize / 32;
        int64_t out_base = (((int64_t)k * n_sp + sp) * n_mesh + i) * K;
        #pragma unroll
        for (int m = 0; m < K; ++m) {
            double val = (lane < n_warps) ? s_red[m][lane] : 0.0;
            val = warp_reduce_sum(val);
            if (lane == 0) out[out_base + m] = val;
        }
    }
}

__global__ __launch_bounds__(kBlockSize, 4) void finish_rhs_kernel(
    double* __restrict__ pre_rhs,
    const double* __restrict__ f,
    const double* __restrict__ epar,
    const double* __restrict__ vp_lo,
    const double* __restrict__ vp_hi,
    const double* __restrict__ is_compute_arr,
    const double* __restrict__ species_params,
    double inv_dv,
    int n_phi,
    int n_sp,
    int n_mesh,
    int n_vp,
    int n_mu,
    int has_vp_halos) {
    const int i = blockIdx.x;
    const int sp = blockIdx.y;
    const int k = blockIdx.z;
    if (i >= n_mesh || sp >= n_sp || k >= n_phi) return;

    const double is_compute = is_compute_arr[i];
    if (is_compute == 0.0) return;

    const int tid = threadIdx.x;
    const int V = n_vp * n_mu;
    const int halo_elems = 2 * n_mu;
    const int64_t ksp_row = (((int64_t)k * n_sp + sp) * n_mesh + i) * V;

    extern __shared__ double s_f[];
    if (has_vp_halos) {
        int64_t h_base = (((int64_t)k * n_sp + sp) * n_mesh + i) * halo_elems;
        for (int idx = tid; idx < halo_elems; idx += kBlockSize) {
            s_f[idx] = vp_lo[h_base + idx];
            s_f[(n_vp + 2) * n_mu + idx] = vp_hi[h_base + idx];
        }
    } else {
        for (int idx = tid; idx < halo_elems; idx += kBlockSize) {
            s_f[idx] = 0.0;
            s_f[(n_vp + 2) * n_mu + idx] = 0.0;
        }
    }
    for (int v = tid; v < V; v += kBlockSize) {
        s_f[halo_elems + v] = __ldg(f + ksp_row + v);
    }
    __syncthreads();

    const double mass = species_params[(int64_t)sp * 5 + 0];
    const double charge = species_params[(int64_t)sp * 5 + 1];
    const double temp_scaling = species_params[(int64_t)sp * 5 + 2];
    const double psolver =
        (charge / sqrt(2.0 * mass * temp_scaling)) * epar[(int64_t)k * n_mesh + i] * is_compute;

    for (int v = tid; v < V; v += kBlockSize) {
        const int ivp = v / n_mu;
        const int imu = v - ivp * n_mu;
        const double fm2 = s_f[ivp * n_mu + imu];
        const double fm1 = s_f[(ivp + 1) * n_mu + imu];
        const double fp1 = s_f[(ivp + 3) * n_mu + imu];
        const double fp2 = s_f[(ivp + 4) * n_mu + imu];
        const double dfdvp = inv_dv * (
            -fp2 * (1.0 / 12.0) + fp1 * (2.0 / 3.0)
            - fm1 * (2.0 / 3.0) + fm2 * (1.0 / 12.0));
        pre_rhs[ksp_row + v] += psolver * dfdvp;
    }
}

template <typename KernelFn>
inline cudaError_t ensure_dynamic_smem(KernelFn fn, size_t smem_bytes) {
    if (smem_bytes <= 49152) return cudaSuccess;
    return cudaFuncSetAttribute(
        reinterpret_cast<const void*>(fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
}

}  // namespace genejax_kinetic

#endif  // GENEJAX_KINETIC_CUDA
