// Fused CUDA kinetic RHS + BGK collision + dynamic induction + RK/LSRK + velocity
// moment kernels exposed via XLA FFI (JAX 0.10+) for GeneJAX.
//
// Design:
// - 1 thread block (256 threads) per (mesh_row, species, phi_plane).
// - All row-invariant metadata (neighbors, geometry, fields, CSR maps, BGK params)
//   is loaded once into shared memory and broadcast uniformly across warps.
// - Center velocity row + vp halos stay in dynamic shared memory (`s_f`).
// - Three back-to-back per-thread sub-loops (CSR y-maps -> RZ/Arakawa/drifts ->
//   BGK exp + induction + fused output / Ohm reduction) pass per-cell
//   intermediates through shared memory (`s_a`, `s_b`) to keep peak register
//   pressure at <= 80 regs/thread with 0-byte spills and 3-4 blocks/SM occupancy.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kBlockSize = 256;
constexpr int kMaxMapCache = 32;
constexpr int kMaxSpecies = 8;

enum KernelMode : int64_t {
    MODE_RHS = 0,
    MODE_OHM = 1,
    MODE_OHM_CACHED = 2,
    MODE_FERK4_FIRST = 3,
    MODE_FERK4_ADVANCE = 4,
    MODE_FERK4_FINAL = 5,
    MODE_LSRK_FIRST = 6,
    MODE_LSRK_RESIDUAL = 7,
    MODE_LSRK_FIRST_FUSED = 8,
    MODE_LSRK_STAGE_FUSED = 9,
    MODE_LSRK_HOST_STAGE = 10,
};

struct KernelFlags {
    int with_bpar;
    int with_em_flutter;
    int with_hyp_y;
    int with_hyp_xz;
    int with_hyp_vp;
    int with_buffer_diffusion;
    int has_vp_halos;
    int include_induction;
    int is_first;
    int is_last;
};

__device__ __forceinline__ double warp_reduce_sum(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <int MODE>
__global__ __launch_bounds__(kBlockSize, 3) void fused_kinetic_plane_kernel(
    const double* __restrict__ f_mm_all,
    const double* __restrict__ f_m_all,
    const double* __restrict__ f_c_all,
    const double* __restrict__ f_p_all,
    const double* __restrict__ f_pp_all,
    const double* __restrict__ f_base,
    const double* __restrict__ f_lower,
    const double* __restrict__ f_upper,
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

    // Fast path for non-compute rows: RHS is identically zero.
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
    }
    if (tid < 12) s_nb[tid] = neighbors[(int64_t)i * 12 + tid];
    if (tid < 24) s_geom[tid] = geom[(int64_t)i * 24 + tid];
    if (tid < 17) s_fld[tid] = fields_packed[((int64_t)k * n_mesh + i) * 17 + tid];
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

    // Load 4 CSR map rows in parallel across 4 warps (threads 0..127).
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
        const double* f_nb = fields_packed + ((int64_t)k * n_mesh + nb_i) * 17;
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
    // Replaces n_vp * n_mu * global_n_sp exp() evaluations with (n_vp + n_mu) * global_n_sp
    // computed in parallel across the block (8x fewer FP64 exp() calls).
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
    // SUB-LOOP 1: 4 parallel CSR maps -> s_a[v] = dfdy, s_b[v] = hyp_y
    // Fast 2-way ILP path for V <= 512 (e.g. 40x10 = 400): streams each neighbor
    // row in one single pass so CSR index/weight is loaded once per row.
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
                const int len = s_map_len[d];
                const int lim = (len <= kMaxMapCache) ? len : kMaxMapCache;
                double m0 = 0.0, m1 = 0.0;
                for (int q = 0; q < lim; ++q) {
                    const double w = s_map_w[d][q];
                    const double* row_p = fp + (int64_t)s_map_col[d][q] * V;
                    if (has_v0) m0 += w * __ldg(row_p + v0);
                    if (has_v1) m1 += w * __ldg(row_p + v1);
                }
                if (len > kMaxMapCache) {
                    const int st = s_map_start[d];
                    for (int q = kMaxMapCache; q < len; ++q) {
                        const double w = csr_data[st + q];
                        const double* row_p = fp + (int64_t)csr_indices[st + q] * V;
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
                const int len = s_map_len[d];
                const int lim = (len <= kMaxMapCache) ? len : kMaxMapCache;
                const double cd_d = s_geom[kCdIdx[d]];
                const double hyp_d = s_geom[kHypIdx[d]];
                for (int v = tid; v < V; v += kBlockSize) {
                    double m_val = 0.0;
                    for (int q = 0; q < lim; ++q) {
                        m_val += s_map_w[d][q] * __ldg(fp + (int64_t)s_map_col[d][q] * V + v);
                    }
                    if (len > kMaxMapCache) {
                        const int st = s_map_start[d];
                        for (int q = kMaxMapCache; q < len; ++q) {
                            m_val += csr_data[st + q] * __ldg(fp + (int64_t)csr_indices[st + q] * V + v);
                        }
                    }
                    s_a[v] += cd_d * m_val;
                    if (flags.with_hyp_y) s_b[v] += hyp_d * m_val;
                }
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
            const double f_xm2 = __ldg(f_c_ptr + (int64_t)s_nb[0] * V + v);
            const double f_xp2 = __ldg(f_c_ptr + (int64_t)s_nb[3] * V + v);
            const double f_zm2 = __ldg(f_c_ptr + (int64_t)s_nb[4] * V + v);
            const double f_zp2 = __ldg(f_c_ptr + (int64_t)s_nb[7] * V + v);
            dfdx = (-f_xp2 + f_xm2) * (1.0 / 12.0);
            dfdz = (-f_zp2 + f_zm2) * (1.0 / 12.0);
            if (flags.with_hyp_xz) hyp_xz = f_xm2 + f_xp2 + f_zm2 + f_zp2 + 20.0 * f0;
        }
        {
            const double f_xm1 = __ldg(f_c_ptr + (int64_t)s_nb[1] * V + v);
            const double f_xp1 = __ldg(f_c_ptr + (int64_t)s_nb[2] * V + v);
            const double f_zm1 = __ldg(f_c_ptr + (int64_t)s_nb[5] * V + v);
            const double f_zp1 = __ldg(f_c_ptr + (int64_t)s_nb[6] * V + v);
            const double f_m1m1 = __ldg(f_c_ptr + (int64_t)s_nb[8] * V + v);
            const double f_m1p1 = __ldg(f_c_ptr + (int64_t)s_nb[9] * V + v);
            const double f_p1m1 = __ldg(f_c_ptr + (int64_t)s_nb[10] * V + v);
            const double f_p1p1 = __ldg(f_c_ptr + (int64_t)s_nb[11] * V + v);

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

// Fast single-pass velocity-moment reduction kernel:
// Computes out[k, sp, i, m] = sum_{v} f[k, sp, i, v] * weights[m, v]
// reading `f` exactly once at full HBM bandwidth.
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

// Fast in-place finish_rhs kernel: pre_rhs += prefac_ind * epar * is_compute * dfdvp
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

struct DeviceCopyContext {
    cudaStream_t h2d_stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t h2d_done[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t comp_done[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t d2h_done[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t stage_start = nullptr;
    cudaEvent_t stage_end = nullptr;
};

struct HostResidualEntry {
    int device_id = -1;
    void* host_ptr = nullptr;
    size_t total_bytes = 0;
};

std::mutex g_host_mutex;
std::unordered_map<int, DeviceCopyContext> g_device_ctx;
std::unordered_map<int64_t, HostResidualEntry> g_host_buffers;

DeviceCopyContext* get_device_copy_ctx(int device_id) {
    std::lock_guard<std::mutex> lock(g_host_mutex);
    auto it = g_device_ctx.find(device_id);
    if (it != g_device_ctx.end()) return &it->second;
    DeviceCopyContext ctx;
    cudaStreamCreateWithFlags(&ctx.h2d_stream, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&ctx.d2h_stream, cudaStreamNonBlocking);
    for (int i = 0; i < 3; ++i) {
        cudaEventCreateWithFlags(&ctx.h2d_done[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ctx.comp_done[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ctx.d2h_done[i], cudaEventDisableTiming);
    }
    cudaEventCreateWithFlags(&ctx.stage_start, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ctx.stage_end, cudaEventDisableTiming);
    auto res = g_device_ctx.emplace(device_id, ctx);
    return &res.first->second;
}

void* lookup_host_residual(int64_t handle_id, int device_id, size_t needed_bytes) {
    std::lock_guard<std::mutex> lock(g_host_mutex);
    int64_t key = (handle_id << 8) | (int64_t)(device_id & 0xff);
    auto it = g_host_buffers.find(key);
    if (it != g_host_buffers.end() && it->second.total_bytes >= needed_bytes) {
        return it->second.host_ptr;
    }
    if (it != g_host_buffers.end() && it->second.host_ptr != nullptr) {
        cudaFreeHost(it->second.host_ptr);
        g_host_buffers.erase(it);
    }
    void* ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, needed_bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) return nullptr;
    g_host_buffers[key] = HostResidualEntry{device_id, ptr, needed_bytes};
    return ptr;
}

ffi::Error KineticStageImpl(
    cudaStream_t stream,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs) {
    auto get_i64 = [&](const char* name, int64_t fallback = 0) -> int64_t {
        auto v = attrs.get<int64_t>(name);
        return v.has_value() ? *v : fallback;
    };

    const int64_t mode = get_i64("mode", MODE_RHS);
    KernelFlags flags{};
    flags.with_bpar = (int)get_i64("with_bpar", 0);
    flags.with_em_flutter = (int)get_i64("with_em_flutter", 1);
    flags.with_hyp_y = (int)get_i64("with_hyp_y", 1);
    flags.with_hyp_xz = (int)get_i64("with_hyp_xz", 1);
    flags.with_hyp_vp = (int)get_i64("with_hyp_vp", 1);
    flags.with_buffer_diffusion = (int)get_i64("with_buffer_diffusion", 1);
    flags.has_vp_halos = (int)get_i64("has_vp_halos", 0);
    flags.include_induction = (int)get_i64("include_induction", 1);
    flags.is_first = (int)get_i64("is_first", 0);
    flags.is_last = (int)get_i64("is_last", 0);
    const int64_t host_handle = get_i64("host_handle", 0);

    auto f_buf = args.get<ffi::AnyBuffer>(0);
    if (!f_buf) return f_buf.error();
    auto dims = f_buf->dimensions();
    if (dims.size() != 5) return ffi::Error::InvalidArgument("f must have rank 5");
    const int n_phi = (int)dims[0];
    const int n_sp = (int)dims[1];
    const int n_mesh = (int)dims[2];
    const int n_vp = (int)dims[3];
    const int n_mu = (int)dims[4];
    const int V = n_vp * n_mu;

    auto f_lower_buf = args.get<ffi::AnyBuffer>(1);
    auto f_upper_buf = args.get<ffi::AnyBuffer>(2);
    auto vp_lo_buf = args.get<ffi::AnyBuffer>(3);
    auto vp_hi_buf = args.get<ffi::AnyBuffer>(4);
    auto csr_indptr_buf = args.get<ffi::AnyBuffer>(5);
    auto csr_indices_buf = args.get<ffi::AnyBuffer>(6);
    auto csr_data_buf = args.get<ffi::AnyBuffer>(7);
    auto neighbors_buf = args.get<ffi::AnyBuffer>(8);
    auto geom_buf = args.get<ffi::AnyBuffer>(9);
    auto fields_buf = args.get<ffi::AnyBuffer>(10);
    auto coll_buf = args.get<ffi::AnyBuffer>(11);
    auto sp_buf = args.get<ffi::AnyBuffer>(12);
    auto vp_buf = args.get<ffi::AnyBuffer>(13);
    auto mu_buf = args.get<ffi::AnyBuffer>(14);
    auto scalars_buf = args.get<ffi::AnyBuffer>(15);

    const int global_n_sp = (int)coll_buf->dimensions()[3];
    if (global_n_sp > kMaxSpecies) {
        return ffi::Error::InvalidArgument("global_n_sp exceeds kMaxSpecies");
    }
    const size_t smem_bytes = (
        (size_t)(n_vp + 4) * (size_t)n_mu
        + 2 * (size_t)V
        + (size_t)global_n_sp * (size_t)(n_vp + n_mu)
    ) * sizeof(double);

    const double* f_ptr = f_buf->typed_data<double>();
    const double* f_lower = f_lower_buf->typed_data<double>();
    const double* f_upper = f_upper_buf->typed_data<double>();
    const double* vp_lo = vp_lo_buf->typed_data<double>();
    const double* vp_hi = vp_hi_buf->typed_data<double>();
    const int32_t* csr_indptr = csr_indptr_buf->typed_data<int32_t>();
    const int32_t* csr_indices = csr_indices_buf->typed_data<int32_t>();
    const double* csr_data = csr_data_buf->typed_data<double>();
    const int32_t* neighbors = neighbors_buf->typed_data<int32_t>();
    const double* geom = geom_buf->typed_data<double>();
    const double* fields_packed = fields_buf->typed_data<double>();
    const double* coll_params = coll_buf->typed_data<double>();
    const double* species_params = sp_buf->typed_data<double>();
    const double* vp_arr = vp_buf->typed_data<double>();
    const double* mu_arr = mu_buf->typed_data<double>();
    const double* scalars = scalars_buf->typed_data<double>();

    const int64_t phi_plane_elems = (int64_t)n_sp * (int64_t)n_mesh * V;
    const size_t phi_plane_bytes = (size_t)phi_plane_elems * sizeof(double);

    auto launch_all_planes = [&](auto tag_mode, const double* orig_p, const double* ohm_vw,
                                 const double* ohm_sp, double* out0, double* out1,
                                 double* ohm_lam, double* ohm_b) {
        constexpr int M = decltype(tag_mode)::value;
        dim3 grid(n_mesh, n_sp, n_phi);
        fused_kinetic_plane_kernel<M><<<grid, kBlockSize, smem_bytes, stream>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr,
            f_ptr, f_lower, f_upper, vp_lo, vp_hi,
            csr_indptr, csr_indices, csr_data, neighbors, geom,
            fields_packed, coll_params, species_params, vp_arr, mu_arr, scalars,
            orig_p, ohm_vw, ohm_sp, out0, out1, ohm_lam, ohm_b,
            n_phi, n_sp, global_n_sp, n_mesh, n_vp, n_mu, -1, flags);
    };

    if (mode == MODE_RHS) {
        auto r0 = rets.get<ffi::AnyBuffer>(0);
        launch_all_planes(std::integral_constant<int, MODE_RHS>{},
                          nullptr, nullptr, nullptr,
                          (*r0)->typed_data<double>(), nullptr, nullptr, nullptr);
    } else if (mode == MODE_OHM) {
        auto ohm_vw_buf = args.get<ffi::AnyBuffer>(16);
        auto ohm_sp_buf = args.get<ffi::AnyBuffer>(17);
        auto r_lam = rets.get<ffi::AnyBuffer>(0);
        auto r_b = rets.get<ffi::AnyBuffer>(1);
        launch_all_planes(std::integral_constant<int, MODE_OHM>{},
                          nullptr,
                          ohm_vw_buf->typed_data<double>(),
                          ohm_sp_buf->typed_data<double>(),
                          nullptr, nullptr,
                          (*r_lam)->typed_data<double>(),
                          (*r_b)->typed_data<double>());
    } else if (mode == MODE_OHM_CACHED) {
        auto ohm_vw_buf = args.get<ffi::AnyBuffer>(16);
        auto ohm_sp_buf = args.get<ffi::AnyBuffer>(17);
        auto r_lam = rets.get<ffi::AnyBuffer>(0);
        auto r_b = rets.get<ffi::AnyBuffer>(1);
        auto r_pre = rets.get<ffi::AnyBuffer>(2);
        launch_all_planes(std::integral_constant<int, MODE_OHM_CACHED>{},
                          nullptr,
                          ohm_vw_buf->typed_data<double>(),
                          ohm_sp_buf->typed_data<double>(),
                          (*r_pre)->typed_data<double>(), nullptr,
                          (*r_lam)->typed_data<double>(),
                          (*r_b)->typed_data<double>());
    } else if (mode == MODE_FERK4_FIRST) {
        auto r_acc = rets.get<ffi::AnyBuffer>(0);
        auto r_stg = rets.get<ffi::AnyBuffer>(1);
        launch_all_planes(std::integral_constant<int, MODE_FERK4_FIRST>{},
                          nullptr, nullptr, nullptr,
                          (*r_acc)->typed_data<double>(),
                          (*r_stg)->typed_data<double>(),
                          nullptr, nullptr);
    } else if (mode == MODE_FERK4_FINAL) {
        auto r_acc = rets.get<ffi::AnyBuffer>(0);
        launch_all_planes(std::integral_constant<int, MODE_FERK4_FINAL>{},
                          nullptr, nullptr, nullptr,
                          (*r_acc)->typed_data<double>(), nullptr, nullptr, nullptr);
    } else if (mode == MODE_LSRK_FIRST) {
        auto r_res = rets.get<ffi::AnyBuffer>(0);
        launch_all_planes(std::integral_constant<int, MODE_LSRK_FIRST>{},
                          nullptr, nullptr, nullptr,
                          (*r_res)->typed_data<double>(), nullptr, nullptr, nullptr);
    } else if (mode == MODE_LSRK_RESIDUAL) {
        auto r_res = rets.get<ffi::AnyBuffer>(0);
        launch_all_planes(std::integral_constant<int, MODE_LSRK_RESIDUAL>{},
                          nullptr, nullptr, nullptr,
                          (*r_res)->typed_data<double>(), nullptr, nullptr, nullptr);
    } else if (mode == MODE_FERK4_ADVANCE) {
        auto orig_buf = args.get<ffi::AnyBuffer>(16);
        auto r_acc = rets.get<ffi::AnyBuffer>(0);
        auto r_stg = rets.get<ffi::AnyBuffer>(1);
        auto r_ring = rets.get<ffi::AnyBuffer>(2);
        const double* orig_p = orig_buf->typed_data<double>();
        double* acc_p = (*r_acc)->typed_data<double>();
        double* stg_p = (*r_stg)->typed_data<double>();
        double* ring_p = (*r_ring)->typed_data<double>();

        cudaMemcpyAsync(ring_p, f_lower, 2 * phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);
        dim3 grid(n_mesh, n_sp, 1);
        for (int k = 0; k < n_phi; ++k) {
            double* s_mm = ring_p + (int64_t)((k + 0) % 3) * phi_plane_elems;
            double* s_m = ring_p + (int64_t)((k + 1) % 3) * phi_plane_elems;
            double* s_c = ring_p + (int64_t)((k + 2) % 3) * phi_plane_elems;
            cudaMemcpyAsync(s_c, stg_p + (int64_t)k * phi_plane_elems,
                            phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);
            const double* p_p = (k + 1 < n_phi) ? (stg_p + (int64_t)(k + 1) * phi_plane_elems) : f_upper;
            const double* p_pp = (k + 2 < n_phi)
                ? (stg_p + (int64_t)(k + 2) * phi_plane_elems)
                : (f_upper + (int64_t)(k + 2 - n_phi) * phi_plane_elems);
            fused_kinetic_plane_kernel<MODE_FERK4_ADVANCE><<<grid, kBlockSize, smem_bytes, stream>>>(
                s_mm, s_m, s_c, p_p, p_pp,
                nullptr, nullptr, nullptr, vp_lo, vp_hi,
                csr_indptr, csr_indices, csr_data, neighbors, geom,
                fields_packed, coll_params, species_params, vp_arr, mu_arr, scalars,
                orig_p, nullptr, nullptr, acc_p, stg_p, nullptr, nullptr,
                n_phi, n_sp, global_n_sp, n_mesh, n_vp, n_mu, k, flags);
        }
    } else if (mode == MODE_LSRK_FIRST_FUSED || mode == MODE_LSRK_STAGE_FUSED) {
        auto r_f = rets.get<ffi::AnyBuffer>(0);
        auto r_res = rets.get<ffi::AnyBuffer>(1);
        auto r_ring = rets.get<ffi::AnyBuffer>(2);
        double* f_out = (*r_f)->typed_data<double>();
        double* res_out = (*r_res)->typed_data<double>();
        double* ring_p = (*r_ring)->typed_data<double>();

        cudaMemcpyAsync(ring_p, f_lower, 2 * phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);
        dim3 grid(n_mesh, n_sp, 1);
        for (int k = 0; k < n_phi; ++k) {
            double* s_mm = ring_p + (int64_t)((k + 0) % 3) * phi_plane_elems;
            double* s_m = ring_p + (int64_t)((k + 1) % 3) * phi_plane_elems;
            double* s_c = ring_p + (int64_t)((k + 2) % 3) * phi_plane_elems;
            cudaMemcpyAsync(s_c, f_out + (int64_t)k * phi_plane_elems,
                            phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);
            const double* p_p = (k + 1 < n_phi) ? (f_out + (int64_t)(k + 1) * phi_plane_elems) : f_upper;
            const double* p_pp = (k + 2 < n_phi)
                ? (f_out + (int64_t)(k + 2) * phi_plane_elems)
                : (f_upper + (int64_t)(k + 2 - n_phi) * phi_plane_elems);
            if (mode == MODE_LSRK_FIRST_FUSED) {
                fused_kinetic_plane_kernel<MODE_LSRK_FIRST_FUSED><<<grid, kBlockSize, smem_bytes, stream>>>(
                    s_mm, s_m, s_c, p_p, p_pp,
                    nullptr, nullptr, nullptr, vp_lo, vp_hi,
                    csr_indptr, csr_indices, csr_data, neighbors, geom,
                    fields_packed, coll_params, species_params, vp_arr, mu_arr, scalars,
                    nullptr, nullptr, nullptr, f_out, res_out, nullptr, nullptr,
                    n_phi, n_sp, global_n_sp, n_mesh, n_vp, n_mu, k, flags);
            } else {
                fused_kinetic_plane_kernel<MODE_LSRK_STAGE_FUSED><<<grid, kBlockSize, smem_bytes, stream>>>(
                    s_mm, s_m, s_c, p_p, p_pp,
                    nullptr, nullptr, nullptr, vp_lo, vp_hi,
                    csr_indptr, csr_indices, csr_data, neighbors, geom,
                    fields_packed, coll_params, species_params, vp_arr, mu_arr, scalars,
                    nullptr, nullptr, nullptr, f_out, res_out, nullptr, nullptr,
                    n_phi, n_sp, global_n_sp, n_mesh, n_vp, n_mu, k, flags);
            }
        }
    } else if (mode == MODE_LSRK_HOST_STAGE) {
        auto r_f = rets.get<ffi::AnyBuffer>(0);
        auto r_scratch = rets.get<ffi::AnyBuffer>(1);
        double* f_out = (*r_f)->typed_data<double>();
        double* scratch = (*r_scratch)->typed_data<double>();
        double* ring_p = scratch;
        double* stage_buf = scratch + 3 * phi_plane_elems;

        int device_id = 0;
        cudaGetDevice(&device_id);
        const size_t total_bytes = (size_t)n_phi * phi_plane_bytes;
        double* host_r = static_cast<double*>(lookup_host_residual(host_handle, device_id, total_bytes));
        if (!host_r) {
            return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                              "cudaHostAlloc failed for pinned host residual");
        }
        DeviceCopyContext* ctx = get_device_copy_ctx(device_id);

        cudaEventRecord(ctx->stage_start, stream);
        cudaStreamWaitEvent(ctx->h2d_stream, ctx->stage_start, 0);
        cudaStreamWaitEvent(ctx->d2h_stream, ctx->stage_start, 0);

        cudaMemcpyAsync(ring_p, f_lower, 2 * phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);

        if (!flags.is_first && n_phi > 0) {
            cudaMemcpyAsync(stage_buf, host_r, phi_plane_bytes,
                            cudaMemcpyHostToDevice, ctx->h2d_stream);
            cudaEventRecord(ctx->h2d_done[0], ctx->h2d_stream);
        }

        dim3 grid(n_mesh, n_sp, 1);
        for (int k = 0; k < n_phi; ++k) {
            const int cur_slot = k % 3;
            const int nxt_slot = (k + 1) % 3;
            double* buf_cur = stage_buf + (int64_t)cur_slot * phi_plane_elems;

            if (!flags.is_first && (k + 1) < n_phi) {
                if ((k + 1) >= 3) {
                    if (!flags.is_last) {
                        cudaStreamWaitEvent(ctx->h2d_stream, ctx->d2h_done[nxt_slot], 0);
                    } else {
                        cudaStreamWaitEvent(ctx->h2d_stream, ctx->comp_done[nxt_slot], 0);
                    }
                }
                double* buf_nxt = stage_buf + (int64_t)nxt_slot * phi_plane_elems;
                cudaMemcpyAsync(buf_nxt, host_r + (int64_t)(k + 1) * phi_plane_elems,
                                phi_plane_bytes, cudaMemcpyHostToDevice, ctx->h2d_stream);
                cudaEventRecord(ctx->h2d_done[nxt_slot], ctx->h2d_stream);
            }

            double* s_mm = ring_p + (int64_t)((k + 0) % 3) * phi_plane_elems;
            double* s_m = ring_p + (int64_t)((k + 1) % 3) * phi_plane_elems;
            double* s_c = ring_p + (int64_t)((k + 2) % 3) * phi_plane_elems;
            cudaMemcpyAsync(s_c, f_out + (int64_t)k * phi_plane_elems,
                            phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);

            if (!flags.is_first) {
                cudaStreamWaitEvent(stream, ctx->h2d_done[cur_slot], 0);
            } else if (k >= 3 && !flags.is_last) {
                cudaStreamWaitEvent(stream, ctx->d2h_done[cur_slot], 0);
            }

            const double* p_p = (k + 1 < n_phi) ? (f_out + (int64_t)(k + 1) * phi_plane_elems) : f_upper;
            const double* p_pp = (k + 2 < n_phi)
                ? (f_out + (int64_t)(k + 2) * phi_plane_elems)
                : (f_upper + (int64_t)(k + 2 - n_phi) * phi_plane_elems);
            fused_kinetic_plane_kernel<MODE_LSRK_HOST_STAGE><<<grid, kBlockSize, smem_bytes, stream>>>(
                s_mm, s_m, s_c, p_p, p_pp,
                nullptr, nullptr, nullptr, vp_lo, vp_hi,
                csr_indptr, csr_indices, csr_data, neighbors, geom,
                fields_packed, coll_params, species_params, vp_arr, mu_arr, scalars,
                nullptr, nullptr, nullptr, f_out, buf_cur, nullptr, nullptr,
                n_phi, n_sp, global_n_sp, n_mesh, n_vp, n_mu, k, flags);
            cudaEventRecord(ctx->comp_done[cur_slot], stream);

            if (!flags.is_last) {
                cudaStreamWaitEvent(ctx->d2h_stream, ctx->comp_done[cur_slot], 0);
                cudaMemcpyAsync(host_r + (int64_t)k * phi_plane_elems, buf_cur,
                                phi_plane_bytes, cudaMemcpyDeviceToHost, ctx->d2h_stream);
                cudaEventRecord(ctx->d2h_done[cur_slot], ctx->d2h_stream);
            }
        }

        if (!flags.is_last) {
            cudaEventRecord(ctx->stage_end, ctx->d2h_stream);
            cudaStreamWaitEvent(stream, ctx->stage_end, 0);
        }
    } else {
        return ffi::Error::InvalidArgument("Unsupported kinetic kernel mode");
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return ffi::Error::Internal(cudaGetErrorString(err));
    }
    return ffi::Error::Success();
}

ffi::Error VelocityMomentsImpl(
    cudaStream_t stream,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs) {
    (void)attrs;
    auto f_buf = args.get<ffi::AnyBuffer>(0);
    auto w_buf = args.get<ffi::AnyBuffer>(1);
    auto r_out = rets.get<ffi::AnyBuffer>(0);
    if (!f_buf) return f_buf.error();
    if (!w_buf) return w_buf.error();
    if (!r_out) return r_out.error();

    auto fdims = f_buf->dimensions();
    auto wdims = w_buf->dimensions();
    const int n_phi = (int)fdims[0];
    const int n_sp = (int)fdims[1];
    const int n_mesh = (int)fdims[2];
    const int V = (int)(fdims[3] * fdims[4]);
    const int K = (int)wdims[0];

    const double* f_ptr = f_buf->typed_data<double>();
    const double* w_ptr = w_buf->typed_data<double>();
    double* out_ptr = (*r_out)->typed_data<double>();
    dim3 grid(n_mesh, n_sp, n_phi);

    switch (K) {
        case 2:
            velocity_moments_kernel<2><<<grid, kBlockSize, 0, stream>>>(f_ptr, w_ptr, out_ptr, n_phi, n_sp, n_mesh, V);
            break;
        case 5:
            velocity_moments_kernel<5><<<grid, kBlockSize, 0, stream>>>(f_ptr, w_ptr, out_ptr, n_phi, n_sp, n_mesh, V);
            break;
        case 6:
            velocity_moments_kernel<6><<<grid, kBlockSize, 0, stream>>>(f_ptr, w_ptr, out_ptr, n_phi, n_sp, n_mesh, V);
            break;
        default:
            return ffi::Error::InvalidArgument("velocity_moments supports K in {2, 5, 6}");
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return ffi::Error::Internal(cudaGetErrorString(err));
    }
    return ffi::Error::Success();
}

ffi::Error FinishRhsImpl(
    cudaStream_t stream,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs) {
    auto get_i64 = [&](const char* name, int64_t fallback = 0) -> int64_t {
        auto v = attrs.get<int64_t>(name);
        return v.has_value() ? *v : fallback;
    };
    const int has_vp_halos = (int)get_i64("has_vp_halos", 0);

    auto f_buf = args.get<ffi::AnyBuffer>(1);
    auto epar_buf = args.get<ffi::AnyBuffer>(2);
    auto vp_lo_buf = args.get<ffi::AnyBuffer>(3);
    auto vp_hi_buf = args.get<ffi::AnyBuffer>(4);
    auto is_comp_buf = args.get<ffi::AnyBuffer>(5);
    auto sp_buf = args.get<ffi::AnyBuffer>(6);
    auto inv_dv_attr = attrs.get<double>("inv_dv");
    if (!inv_dv_attr) return inv_dv_attr.error();

    auto r_pre = rets.get<ffi::AnyBuffer>(0);
    auto dims = f_buf->dimensions();
    const int n_phi = (int)dims[0];
    const int n_sp = (int)dims[1];
    const int n_mesh = (int)dims[2];
    const int n_vp = (int)dims[3];
    const int n_mu = (int)dims[4];
    const size_t smem_bytes = (size_t)(n_vp + 4) * (size_t)n_mu * sizeof(double);

    dim3 grid(n_mesh, n_sp, n_phi);
    finish_rhs_kernel<<<grid, kBlockSize, smem_bytes, stream>>>(
        (*r_pre)->typed_data<double>(),
        f_buf->typed_data<double>(),
        epar_buf->typed_data<double>(),
        vp_lo_buf->typed_data<double>(),
        vp_hi_buf->typed_data<double>(),
        is_comp_buf->typed_data<double>(),
        sp_buf->typed_data<double>(),
        *inv_dv_attr,
        n_phi, n_sp, n_mesh, n_vp, n_mu, has_vp_halos);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return ffi::Error::Internal(cudaGetErrorString(err));
    }
    return ffi::Error::Success();
}

}  // namespace

extern "C" void genejax_free_host_residual(int64_t handle_id) {
    std::lock_guard<std::mutex> lock(g_host_mutex);
    for (auto it = g_host_buffers.begin(); it != g_host_buffers.end();) {
        if ((it->first >> 8) == handle_id) {
            if (it->second.host_ptr != nullptr) {
                cudaSetDevice(it->second.device_id);
                cudaDeviceSynchronize();
                cudaFreeHost(it->second.host_ptr);
            }
            it = g_host_buffers.erase(it);
        } else {
            ++it;
        }
    }
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_kinetic_stage_cuda,
    KineticStageImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_velocity_moments_cuda,
    VelocityMomentsImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_finish_rhs_cuda,
    FinishRhsImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());
