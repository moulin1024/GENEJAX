#pragma once
// Device CUDA kernels for five-point field-equation CSR assembly, boundary/target
// filling, active-solution scatter, and unscaled per-plane L2 residual norms.

#include "hypre_protocol.hpp"

#ifdef GENEJAX_HYPRE_CUDA

namespace genejax_hypre {

__global__ void k_fill_fixed_outputs(
    int B,
    int width,
    int n_pts,
    int eq_kind,
    int loc_bnd_cnt,
    int loc_tgt_cnt,
    const int32_t* __restrict__ loc_bnd_packed,
    const int32_t* __restrict__ loc_bnd_pt,
    const double* __restrict__ loc_bnd_rhs,
    const int32_t* __restrict__ loc_tgt_packed,
    const int32_t* __restrict__ loc_tgt_pt,
    const double* __restrict__ loc_tgt_lam,
    const double* __restrict__ rhs_global,     // [B * n_pts]
    const double* __restrict__ lam_dynamic,    // [B * n_pts] for OHM or [B * n_inner] for GENERAL, else nullptr
    const int32_t* __restrict__ loc_tgt_inner, // for GENERAL
    int n_inner,
    double* __restrict__ out_packed)           // [B * width]
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_bnd = B * loc_bnd_cnt;
    if (idx < total_bnd) {
        int p = idx / loc_bnd_cnt;
        int j = idx - p * loc_bnd_cnt;
        double val = (eq_kind == kEqGeneral)
            ? rhs_global[(size_t)p * n_pts + loc_bnd_pt[j]]
            : loc_bnd_rhs[j];
        out_packed[(size_t)p * width + loc_bnd_packed[j]] = val;
    }
    int total_tgt = B * loc_tgt_cnt;
    if (idx < total_tgt) {
        int p = idx / loc_tgt_cnt;
        int j = idx - p * loc_tgt_cnt;
        int pt = loc_tgt_pt[j];
        double lam = 1.0;
        if (eq_kind == kEqOhm && lam_dynamic != nullptr) {
            lam = lam_dynamic[(size_t)p * n_pts + pt];
        } else if (eq_kind == kEqGeneral && lam_dynamic != nullptr) {
            lam = lam_dynamic[(size_t)p * n_inner + loc_tgt_inner[j]];
        } else {
            lam = loc_tgt_lam[j];
        }
        double rv = rhs_global[(size_t)p * n_pts + pt];
        out_packed[(size_t)p * width + loc_tgt_packed[j]] = (lam != 0.0) ? (rv / lam) : 0.0;
    }
}

__device__ __forceinline__ double fixed_neighbor_val(
    int nb,
    int p,
    int n_pts,
    int n_inner,
    int eq_kind,
    int8_t kind,
    double fixed_val,
    const int32_t* __restrict__ pt_to_inner,
    const double* __restrict__ rhs_global,
    const double* __restrict__ lam_dynamic)
{
    if (kind == 2) {
        return (eq_kind == kEqGeneral) ? rhs_global[(size_t)p * n_pts + nb] : fixed_val;
    }
    if (kind == 3) {
        double lam = fixed_val;
        if (eq_kind == kEqOhm && lam_dynamic != nullptr) {
            lam = lam_dynamic[(size_t)p * n_pts + nb];
        } else if (eq_kind == kEqGeneral && lam_dynamic != nullptr) {
            int k = pt_to_inner[nb];
            lam = (k >= 0) ? lam_dynamic[(size_t)p * n_inner + k] : 1.0;
        }
        double rv = rhs_global[(size_t)p * n_pts + nb];
        return (lam != 0.0) ? (rv / lam) : 0.0;
    }
    return 0.0;
}

__global__ void k_assemble_qn_or_general(
    int B,
    int loc_act,
    int n_pts,
    int n_inner,
    int width,
    int eq_kind,
    double two_h2_inv,
    int diag_pp,
    int offd_pp,
    const int32_t* __restrict__ loc_act_fes,     // [loc_act * 5]
    const int32_t* __restrict__ loc_act_packed,  // [loc_act]
    const int32_t* __restrict__ loc_act_inner,   // [loc_act]
    const int32_t* __restrict__ diag_pos,        // [loc_act * 5]
    const int32_t* __restrict__ offd_pos,        // [loc_act * 5]
    const int8_t* __restrict__ pt_kind,          // [n_pts]
    const double* __restrict__ pt_fixed_val,     // [n_pts]
    const int32_t* __restrict__ pt_to_inner,     // [n_pts]
    const double* __restrict__ xi_arr,           // [loc_act] (or [n_inner] if general)
    const double* __restrict__ lam_arr,          // [loc_act] for QN, or [B * n_inner] for GENERAL
    const double* __restrict__ co_global,        // [B * n_pts]
    const double* __restrict__ rhs_global,       // [B * n_pts]
    const double* __restrict__ guess_packed,     // [B * width]
    double* __restrict__ diag_data,
    double* __restrict__ offd_data,
    double* __restrict__ rhs_sym,                // [B * loc_act]
    double* __restrict__ x0_act)                 // [B * loc_act]
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * loc_act;
    if (idx >= total) return;
    int p = idx / loc_act;
    int la = idx - p * loc_act;

    const double* co = co_global + (size_t)p * n_pts;
    const double* rhs = rhs_global + (size_t)p * n_pts;
    int ic = loc_act_fes[la * 5 + 4];
    double coc = co[ic];
    double xi = (eq_kind == kEqGeneral) ? xi_arr[loc_act_inner[la]] : xi_arr[la];
    double lam = (eq_kind == kEqGeneral)
        ? lam_arr[(size_t)p * n_inner + loc_act_inner[la]]
        : lam_arr[la];

    double diag_sum = 0.0;
    double b_val = rhs[ic] / xi;

    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int nb = loc_act_fes[la * 5 + d];
        double w = (co[nb] + coc) * two_h2_inv;
        diag_sum += w;
        int dp = diag_pos[la * 5 + d];
        int op = offd_pos[la * 5 + d];
        if (dp >= 0) {
            diag_data[(size_t)p * diag_pp + dp] = -w;
        } else if (op >= 0) {
            offd_data[(size_t)p * offd_pp + op] = -w;
        } else {
            double fv = fixed_neighbor_val(
                nb, p, n_pts, n_inner, eq_kind,
                pt_kind[nb], pt_fixed_val[nb], pt_to_inner,
                rhs_global, (eq_kind == kEqGeneral) ? lam_arr : nullptr);
            b_val += w * fv;
        }
    }
    int dp_c = diag_pos[la * 5 + 4];
    diag_data[(size_t)p * diag_pp + dp_c] = diag_sum + lam / xi;
    rhs_sym[idx] = b_val;
    x0_act[idx] = guess_packed[(size_t)p * width + loc_act_packed[la]];
}

__global__ void k_assemble_amp_rhs(
    int B,
    int loc_act,
    int n_pts,
    int width,
    double two_h2_inv,
    const int32_t* __restrict__ loc_act_fes,
    const int32_t* __restrict__ loc_act_packed,
    const int8_t* __restrict__ pt_kind,
    const double* __restrict__ pt_fixed_val,
    const double* __restrict__ ohm_co,          // [n_pts] static
    const double* __restrict__ loc_ohm_xi,      // [loc_act] static
    const double* __restrict__ rhs_global,      // [B * n_pts]
    const double* __restrict__ guess_packed,    // [B * width]
    double* __restrict__ rhs_sym,               // [B * loc_act]
    double* __restrict__ x0_act)                // [B * loc_act]
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * loc_act;
    if (idx >= total) return;
    int p = idx / loc_act;
    int la = idx - p * loc_act;

    const double* rhs = rhs_global + (size_t)p * n_pts;
    int ic = loc_act_fes[la * 5 + 4];
    double coc = ohm_co[ic];
    double xi = loc_ohm_xi[la];
    double b_val = rhs[ic] / xi;

    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int nb = loc_act_fes[la * 5 + d];
        int8_t knd = pt_kind[nb];
        if (knd != 1) {
            double w = (ohm_co[nb] + coc) * two_h2_inv;
            double fv = fixed_neighbor_val(
                nb, p, n_pts, 0, kEqAmp, knd, pt_fixed_val[nb],
                nullptr, rhs_global, nullptr);
            b_val += w * fv;
        }
    }
    rhs_sym[idx] = b_val;
    x0_act[idx] = guess_packed[(size_t)p * width + loc_act_packed[la]];
}

__global__ void k_assemble_ohm_diag_rhs(
    int B,
    int loc_act,
    int n_pts,
    int width,
    double two_h2_inv,
    int diag_pp,
    const int32_t* __restrict__ loc_act_fes,
    const int32_t* __restrict__ loc_act_packed,
    const int32_t* __restrict__ diag_pos_center, // [loc_act]
    const int8_t* __restrict__ pt_kind,
    const double* __restrict__ pt_fixed_val,
    const double* __restrict__ ohm_co,           // [n_pts] static
    const double* __restrict__ loc_ohm_xi,       // [loc_act] static
    const double* __restrict__ ohm_base_diag,    // [loc_act] static sum_d w_d
    const double* __restrict__ lam_ohm_global,   // [B * n_pts]
    const double* __restrict__ rhs_global,       // [B * n_pts]
    const double* __restrict__ guess_packed,     // [B * width]
    double* __restrict__ diag_data,
    double* __restrict__ rhs_sym,
    double* __restrict__ x0_act)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * loc_act;
    if (idx >= total) return;
    int p = idx / loc_act;
    int la = idx - p * loc_act;

    const double* rhs = rhs_global + (size_t)p * n_pts;
    int ic = loc_act_fes[la * 5 + 4];
    double coc = ohm_co[ic];
    double xi = loc_ohm_xi[la];
    double lam = lam_ohm_global[(size_t)p * n_pts + ic];

    diag_data[(size_t)p * diag_pp + diag_pos_center[la]] = ohm_base_diag[la] + lam / xi;

    double b_val = rhs[ic] / xi;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int nb = loc_act_fes[la * 5 + d];
        int8_t knd = pt_kind[nb];
        if (knd != 1) {
            double w = (ohm_co[nb] + coc) * two_h2_inv;
            double fv = fixed_neighbor_val(
                nb, p, n_pts, 0, kEqOhm, knd, pt_fixed_val[nb],
                nullptr, rhs_global, lam_ohm_global);
            b_val += w * fv;
        }
    }
    rhs_sym[idx] = b_val;
    x0_act[idx] = guess_packed[(size_t)p * width + loc_act_packed[la]];
}

__global__ void k_scatter_act_solution(
    int B,
    int loc_act,
    int width,
    const int32_t* __restrict__ loc_act_packed,
    const double* __restrict__ x_act,
    double* __restrict__ out_packed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * loc_act;
    if (idx >= total) return;
    int p = idx / loc_act;
    int la = idx - p * loc_act;
    out_packed[(size_t)p * width + loc_act_packed[la]] = x_act[idx];
}

__global__ void k_axpy_double(int N, double alpha, const double* __restrict__ src, double* __restrict__ dst) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) dst[idx] += alpha * src[idx];
}

__global__ void k_plane_rhs_norm2(
    int B,
    int loc_act,
    int loc_tgt_cnt,
    int n_pts,
    const int32_t* __restrict__ loc_act_pt,
    const int32_t* __restrict__ loc_tgt_pt,
    const double* __restrict__ rhs_global,
    double* __restrict__ out_rhs2)  // [B]
{
    int p = blockIdx.x;
    if (p >= B) return;
    const double* rhs = rhs_global + (size_t)p * n_pts;
    double sum = 0.0;
    for (int la = threadIdx.x; la < loc_act; la += blockDim.x) {
        double v = rhs[loc_act_pt[la]];
        sum += v * v;
    }
    for (int j = threadIdx.x; j < loc_tgt_cnt; j += blockDim.x) {
        double v = rhs[loc_tgt_pt[j]];
        sum += v * v;
    }
    __shared__ double smem[256];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out_rhs2[p] = smem[0];
}

__global__ void k_plane_unscaled_res2(
    int B,
    int loc_act,
    int eq_kind,
    const int32_t* __restrict__ loc_act_inner,
    const double* __restrict__ xi_arr,
    const double* __restrict__ r_sym,
    double* __restrict__ out_res2)  // [B]
{
    int p = blockIdx.x;
    if (p >= B) return;
    double sum = 0.0;
    const double* rp = r_sym + (size_t)p * loc_act;
    for (int la = threadIdx.x; la < loc_act; la += blockDim.x) {
        double xi = (eq_kind == kEqGeneral) ? xi_arr[loc_act_inner[la]] : xi_arr[la];
        double ru = rp[la] * xi;
        sum += ru * ru;
    }
    __shared__ double smem[256];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out_res2[p] = smem[0];
}

}  // namespace genejax_hypre

#endif  // GENEJAX_HYPRE_CUDA
