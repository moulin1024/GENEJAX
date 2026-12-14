#pragma once

// Pure C++17 CPU implementation of the fused kinetic RHS, BGK collision,
// dynamic induction, RK/LSRK stage updates, velocity moments, and finish_rhs.
// Compiles cleanly with g++/clang++ without nvcc and matches the CUDA kernel
// math across native & skew parallel stencils, RZ ghost rows, and host-staged
// LSRK residuals.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "kinetic_common.hpp"

namespace genejax_kinetic {

inline const double* fetch_row_ptr_cpu(
    const double* owned_plane,
    const double* ghost_plane,
    int col,
    int n_mesh,
    int V,
    int n_ghost) {
    if (n_ghost == 0 || col < n_mesh) {
        return owned_plane + static_cast<int64_t>(col) * V;
    }
    return ghost_plane + static_cast<int64_t>(col - n_mesh) * V;
}

inline const double* resolve_plane_cpu(
    int tk,
    int n_phi,
    const double* base,
    const double* lower,
    const double* upper,
    int64_t phi_plane_elems,
    int64_t sp_offset) {
    if (tk < 0) return lower + static_cast<int64_t>(tk + 2) * phi_plane_elems + sp_offset;
    if (tk >= n_phi) return upper + static_cast<int64_t>(tk - n_phi) * phi_plane_elems + sp_offset;
    return base + static_cast<int64_t>(tk) * phi_plane_elems + sp_offset;
}

template <int MODE>
inline void eval_kinetic_plane_cpu(
    const double* f_mm_all,
    const double* f_m_all,
    const double* f_c_all,
    const double* f_p_all,
    const double* f_pp_all,
    const double* f_base,
    const double* f_lower,
    const double* f_upper,
    const double* f_ghost,
    const double* f_ghost_lower,
    const double* f_ghost_upper,
    const double* vp_lo,
    const double* vp_hi,
    const int32_t* csr_indptr,
    const int32_t* csr_indices,
    const double* csr_data,
    const int32_t* neighbors,
    const double* geom,
    const double* fields_packed,
    const double* coll_params,
    const double* species_params,
    const double* vp_arr,
    const double* mu_arr,
    const double* scalars,
    const double* orig_all,
    const double* ohm_v_weights,
    const double* ohm_sp_params,
    double* out0,
    double* out1,
    double* ohm_lam_out,
    double* ohm_b_out,
    int n_phi,
    int n_sp,
    int global_n_sp,
    int n_mesh,
    int n_mesh_fields,
    int n_ghost,
    int n_vp,
    int n_mu,
    int k,
    bool rolling_planes,
    KernelFlags flags) {
    const int V = n_vp * n_mu;
    const int halo_elems = 2 * n_mu;
    const int64_t sp_plane_elems = static_cast<int64_t>(n_mesh) * V;
    const int64_t phi_plane_elems = static_cast<int64_t>(n_sp) * sp_plane_elems;
    const int64_t g_sp_plane = static_cast<int64_t>(n_ghost) * V;
    const int64_t g_phi_plane = static_cast<int64_t>(n_sp) * g_sp_plane;

    std::vector<double> s_f(static_cast<size_t>(n_vp + 4) * static_cast<size_t>(n_mu));
    std::vector<double> s_a(static_cast<size_t>(V));
    std::vector<double> s_b(static_cast<size_t>(V));
    std::vector<double> s_exp_vp(static_cast<size_t>(global_n_sp) * static_cast<size_t>(n_vp));
    std::vector<double> s_exp_mu(static_cast<size_t>(global_n_sp) * static_cast<size_t>(n_mu));

    constexpr int kCdIdx[4] = {13, 14, 16, 17};
    constexpr int kHypIdx[4] = {18, 19, 21, 22};
    constexpr int kPlaneIdx[4] = {0, 1, 3, 4};
    constexpr int kSkewPlaneIdx[4] = {4, 3, 1, 0};
    constexpr int kArakMap[8] = {1, 2, 5, 6, 8, 9, 10, 11};

    for (int sp = 0; sp < n_sp; ++sp) {
        const int64_t sp_offset = static_cast<int64_t>(sp) * sp_plane_elems;
        const double* s_planes[5];
        if (rolling_planes) {
            s_planes[0] = f_mm_all + sp_offset;
            s_planes[1] = f_m_all + sp_offset;
            s_planes[2] = f_c_all + sp_offset;
            s_planes[3] = f_p_all + sp_offset;
            s_planes[4] = f_pp_all + sp_offset;
        } else {
            s_planes[0] = resolve_plane_cpu(k - 2, n_phi, f_base, f_lower, f_upper, phi_plane_elems, sp_offset);
            s_planes[1] = resolve_plane_cpu(k - 1, n_phi, f_base, f_lower, f_upper, phi_plane_elems, sp_offset);
            s_planes[2] = f_base + static_cast<int64_t>(k) * phi_plane_elems + sp_offset;
            s_planes[3] = resolve_plane_cpu(k + 1, n_phi, f_base, f_lower, f_upper, phi_plane_elems, sp_offset);
            s_planes[4] = resolve_plane_cpu(k + 2, n_phi, f_base, f_lower, f_upper, phi_plane_elems, sp_offset);
        }

        const double* s_gplanes[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
        if (n_ghost > 0) {
            const int64_t g_sp_off = static_cast<int64_t>(sp) * g_sp_plane;
            s_gplanes[0] = resolve_plane_cpu(k - 2, n_phi, f_ghost, f_ghost_lower, f_ghost_upper, g_phi_plane, g_sp_off);
            s_gplanes[1] = resolve_plane_cpu(k - 1, n_phi, f_ghost, f_ghost_lower, f_ghost_upper, g_phi_plane, g_sp_off);
            s_gplanes[2] = f_ghost + static_cast<int64_t>(k) * g_phi_plane + g_sp_off;
            s_gplanes[3] = resolve_plane_cpu(k + 1, n_phi, f_ghost, f_ghost_lower, f_ghost_upper, g_phi_plane, g_sp_off);
            s_gplanes[4] = resolve_plane_cpu(k + 2, n_phi, f_ghost, f_ghost_lower, f_ghost_upper, g_phi_plane, g_sp_off);
        }

        const double* f_c_ptr = s_planes[2];
        const double* g_c_ptr = s_gplanes[2];
        const double* s_sp = species_params + static_cast<int64_t>(sp) * 5;
        const double mass = s_sp[0];
        const double charge = s_sp[1];
        const double temp_scaling = s_sp[2];
        const double prefac_bpar = s_sp[3];
        const double em_flutter = s_sp[4];
        const double rho_over_l = scalars[5];
        const double sqrt_2mt = std::sqrt(2.0 * mass * temp_scaling);
        const double pf_fl_xyz =
            flags.with_em_flutter ? (em_flutter * std::sqrt(2.0 * temp_scaling / mass) * charge) : 0.0;
        const double r0 = sqrt_2mt * rho_over_l / charge;
        const double r1 = rho_over_l / charge;
        const double r2 = 1.0 / sqrt_2mt;
        const double r4 = flags.with_em_flutter ? (em_flutter * rho_over_l / sqrt_2mt) : 0.0;

        const double ohm_lam_ps =
            (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) ? ohm_sp_params[static_cast<int64_t>(sp) * 3 + 0] : 0.0;
        const double ohm_b_ps =
            (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) ? ohm_sp_params[static_cast<int64_t>(sp) * 3 + 1] : 0.0;
        const double ohm_bps =
            (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) ? ohm_sp_params[static_cast<int64_t>(sp) * 3 + 2] : 0.0;

        for (int i = 0; i < n_mesh; ++i) {
            const int64_t row_offset = static_cast<int64_t>(i) * V;
            const int64_t ksp_row = static_cast<int64_t>(k) * phi_plane_elems + sp_offset + row_offset;
            const double* g = geom + static_cast<int64_t>(i) * 24;

            if (g[0] == 0.0) {
                if constexpr (MODE == MODE_RHS) {
                    std::memset(out0 + ksp_row, 0, static_cast<size_t>(V) * sizeof(double));
                } else if constexpr (MODE == MODE_OHM) {
                    const int64_t out_idx = (static_cast<int64_t>(k) * n_sp + sp) * n_mesh + i;
                    ohm_lam_out[out_idx] = 0.0;
                    ohm_b_out[out_idx] = 0.0;
                } else if constexpr (MODE == MODE_OHM_CACHED) {
                    std::memset(out0 + ksp_row, 0, static_cast<size_t>(V) * sizeof(double));
                    const int64_t out_idx = (static_cast<int64_t>(k) * n_sp + sp) * n_mesh + i;
                    ohm_lam_out[out_idx] = 0.0;
                    ohm_b_out[out_idx] = 0.0;
                } else if constexpr (MODE == MODE_FERK4_FIRST) {
                    std::memcpy(out0 + ksp_row, f_c_ptr + row_offset, static_cast<size_t>(V) * sizeof(double));
                    std::memcpy(out1 + ksp_row, f_c_ptr + row_offset, static_cast<size_t>(V) * sizeof(double));
                } else if constexpr (MODE == MODE_FERK4_ADVANCE) {
                    std::memcpy(out1 + ksp_row, orig_all + ksp_row, static_cast<size_t>(V) * sizeof(double));
                } else if constexpr (MODE == MODE_FERK4_FINAL) {
                    // acc unchanged.
                } else if constexpr (MODE == MODE_LSRK_FIRST) {
                    std::memset(out0 + ksp_row, 0, static_cast<size_t>(V) * sizeof(double));
                } else if constexpr (MODE == MODE_LSRK_RESIDUAL) {
                    const double a = scalars[6];
                    for (int v = 0; v < V; ++v) out0[ksp_row + v] = a * out0[ksp_row + v];
                } else if constexpr (MODE == MODE_LSRK_FIRST_FUSED) {
                    std::memset(out1 + ksp_row, 0, static_cast<size_t>(V) * sizeof(double));
                } else if constexpr (MODE == MODE_LSRK_STAGE_FUSED) {
                    const double a = scalars[6];
                    const double b = scalars[7];
                    for (int v = 0; v < V; ++v) {
                        const double r_new = a * out1[ksp_row + v];
                        if (!flags.is_last) out1[ksp_row + v] = r_new;
                        out0[ksp_row + v] = f_c_ptr[row_offset + v] + b * r_new;
                    }
                } else if constexpr (MODE == MODE_LSRK_HOST_STAGE) {
                    const double a = scalars[6];
                    const double b = scalars[7];
                    const int64_t plane_row = sp_offset + row_offset;
                    for (int v = 0; v < V; ++v) {
                        const double r_new = flags.is_first ? 0.0 : (a * out1[plane_row + v]);
                        if (!flags.is_last) out1[plane_row + v] = r_new;
                        out0[ksp_row + v] = f_c_ptr[row_offset + v] + b * r_new;
                    }
                }
                continue;
            }

            const int32_t* nb = neighbors + static_cast<int64_t>(i) * 12;
            const double* fld = fields_packed + (static_cast<int64_t>(k) * n_mesh_fields + i) * 17;
            const double* c_row = coll_params + (((static_cast<int64_t>(k) * n_sp + sp) * n_mesh + i) * global_n_sp) * 4;

            if (flags.has_vp_halos) {
                const int64_t h_base = ((static_cast<int64_t>(k) * n_sp + sp) * n_mesh + i) * halo_elems;
                std::memcpy(s_f.data(), vp_lo + h_base, static_cast<size_t>(halo_elems) * sizeof(double));
                std::memcpy(s_f.data() + (n_vp + 2) * n_mu, vp_hi + h_base, static_cast<size_t>(halo_elems) * sizeof(double));
            } else {
                std::memset(s_f.data(), 0, static_cast<size_t>(halo_elems) * sizeof(double));
                std::memset(s_f.data() + (n_vp + 2) * n_mu, 0, static_cast<size_t>(halo_elems) * sizeof(double));
            }
            std::memcpy(s_f.data() + halo_elems, f_c_ptr + row_offset, static_cast<size_t>(V) * sizeof(double));

            const double r5 = (charge / sqrt_2mt) * fld[4] * g[0];
            const double r6 = charge * fld[5] + mass * fld[14];
            const double r7 = charge * fld[6] + mass * fld[15];
            const double r8 = charge * fld[7] + mass * fld[16];
            const double r9 = temp_scaling * g[6] + (flags.with_bpar ? prefac_bpar * fld[11] : 0.0);
            const double r10 = temp_scaling * g[7] + (flags.with_bpar ? prefac_bpar * fld[12] : 0.0);
            const double r11 = temp_scaling * g[8] + (flags.with_bpar ? prefac_bpar * fld[13] : 0.0);
            const double r12 = fld[10] - g[5] * fld[9];
            const double r13 = g[4] * fld[9] - fld[8];
            const double r14 = g[5] * fld[8] - g[4] * fld[10];

            double zeta0[8], zeta_mu[8], zeta_vp[8];
            for (int slot = 0; slot < 8; ++slot) {
                const int nb_i = nb[kArakMap[slot]];
                const double* f_nb = fields_packed + (static_cast<int64_t>(k) * n_mesh_fields + nb_i) * 17;
                zeta0[slot] = charge * f_nb[0] + mass * f_nb[3];
                zeta_mu[slot] = flags.with_bpar ? (prefac_bpar * f_nb[2]) : 0.0;
                zeta_vp[slot] = -pf_fl_xyz * f_nb[1];
            }

            for (int beta = 0; beta < global_n_sp; ++beta) {
                const double u_ab = c_row[beta * 4 + 1];
                const double inv_t = c_row[beta * 4 + 2];
                for (int ivp = 0; ivp < n_vp; ++ivp) {
                    const double dv = vp_arr[ivp] - u_ab;
                    s_exp_vp[beta * n_vp + ivp] = std::exp(-(dv * dv) * inv_t);
                }
                for (int imu = 0; imu < n_mu; ++imu) {
                    s_exp_mu[beta * n_mu + imu] = std::exp(-(g[1] * mu_arr[imu]) * inv_t);
                }
            }

            // Sub-loop 1: parallel CSR maps
            for (int v = 0; v < V; ++v) {
                const double f0 = s_f[halo_elems + v];
                s_a[v] = g[15] * f0;
                s_b[v] = flags.with_hyp_y ? (g[20] * f0) : 0.0;
            }
            for (int d = 0; d < 4; ++d) {
                const int64_t ptr_idx = static_cast<int64_t>(d) * (n_mesh + 1) + i;
                const int32_t st = csr_indptr[ptr_idx];
                const int32_t en = csr_indptr[ptr_idx + 1];
                const double* fp = s_planes[kPlaneIdx[d]];
                const double* gp = s_gplanes[kPlaneIdx[d]];
                const double cd_d = g[kCdIdx[d]];
                const double hyp_d = g[kHypIdx[d]];
                for (int q = st; q < en; ++q) {
                    const double w = csr_data[q];
                    const double* row_p = fetch_row_ptr_cpu(fp, gp, csr_indices[q], n_mesh, V, n_ghost);
                    const double cw = cd_d * w;
                    if (flags.with_hyp_y) {
                        const double hw = hyp_d * w;
                        for (int v = 0; v < V; ++v) {
                            const double val = row_p[v];
                            s_a[v] += cw * val;
                            s_b[v] += hw * val;
                        }
                    } else {
                        for (int v = 0; v < V; ++v) {
                            s_a[v] += cw * row_p[v];
                        }
                    }
                }
            }

            if (flags.use_skew) {
                std::vector<double> tr(static_cast<size_t>(V), 0.0);
                for (int d = 0; d < 4; ++d) {
                    const int64_t ptr_idx = static_cast<int64_t>(d + 4) * (n_mesh + 1) + i;
                    const int32_t st = csr_indptr[ptr_idx];
                    const int32_t en = csr_indptr[ptr_idx + 1];
                    const double* fp = s_planes[kSkewPlaneIdx[d]];
                    const double* gp = s_gplanes[kSkewPlaneIdx[d]];
                    for (int q = st; q < en; ++q) {
                        const double w = csr_data[q];
                        const double* row_p = fetch_row_ptr_cpu(fp, gp, csr_indices[q], n_mesh, V, n_ghost);
                        for (int v = 0; v < V; ++v) {
                            tr[v] += w * row_p[v];
                        }
                    }
                }
                for (int v = 0; v < V; ++v) {
                    s_a[v] = 0.5 * (s_a[v] - g[15] * s_f[halo_elems + v] - g[23] * tr[v]);
                }
            }

            // Sub-loops 2 + 3
            const double* p_xm2 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[0], n_mesh, V, n_ghost);
            const double* p_xm1 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[1], n_mesh, V, n_ghost);
            const double* p_xp1 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[2], n_mesh, V, n_ghost);
            const double* p_xp2 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[3], n_mesh, V, n_ghost);
            const double* p_zm2 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[4], n_mesh, V, n_ghost);
            const double* p_zm1 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[5], n_mesh, V, n_ghost);
            const double* p_zp1 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[6], n_mesh, V, n_ghost);
            const double* p_zp2 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[7], n_mesh, V, n_ghost);
            const double* p_m1m1 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[8], n_mesh, V, n_ghost);
            const double* p_m1p1 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[9], n_mesh, V, n_ghost);
            const double* p_p1m1 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[10], n_mesh, V, n_ghost);
            const double* p_p1p1 = fetch_row_ptr_cpu(f_c_ptr, g_c_ptr, nb[11], n_mesh, V, n_ghost);

            double loc_b_base = 0.0;
            double loc_b_curl = 0.0;
            double loc_lam_base = 0.0;
            double loc_lam_curl = 0.0;

            for (int ivp = 0; ivp < n_vp; ++ivp) {
                const double vp_val = vp_arr[ivp];
                const double bps = g[1] + r0 * g[2] * vp_val;
                const double absb_over_bps = g[1] / bps;
                for (int imu = 0; imu < n_mu; ++imu) {
                    const int v = ivp * n_mu + imu;
                    const double mu_val = mu_arr[imu];
                    const double f0 = s_f[halo_elems + v];

                    const double fm2 = s_f[ivp * n_mu + imu];
                    const double fm1 = s_f[(ivp + 1) * n_mu + imu];
                    const double fp1 = s_f[(ivp + 3) * n_mu + imu];
                    const double fp2 = s_f[(ivp + 4) * n_mu + imu];
                    const double dfdvp = scalars[2] * (
                        -fp2 * (1.0 / 12.0) + fp1 * (2.0 / 3.0)
                        - fm1 * (2.0 / 3.0) + fm2 * (1.0 / 12.0));
                    const double hyp_vp = flags.with_hyp_vp
                        ? (-scalars[4] * (fm2 - 4.0 * fm1 + 6.0 * f0 - 4.0 * fp1 + fp2))
                        : 0.0;

                    const double f_xm2 = p_xm2[v];
                    const double f_xm1 = p_xm1[v];
                    const double f_xp1 = p_xp1[v];
                    const double f_xp2 = p_xp2[v];
                    const double f_zm2 = p_zm2[v];
                    const double f_zm1 = p_zm1[v];
                    const double f_zp1 = p_zp1[v];
                    const double f_zp2 = p_zp2[v];
                    const double f_m1m1 = p_m1m1[v];
                    const double f_m1p1 = p_m1p1[v];
                    const double f_p1m1 = p_p1m1[v];
                    const double f_p1p1 = p_p1p1[v];

                    const double dfdx = scalars[1] * ((-f_xp2 + f_xm2) * (1.0 / 12.0) + (f_xp1 - f_xm1) * (2.0 / 3.0));
                    const double dfdz = scalars[1] * ((-f_zp2 + f_zm2) * (1.0 / 12.0) + (f_zp1 - f_zm1) * (2.0 / 3.0));
                    const double hyp_xz = flags.with_hyp_xz
                        ? (-scalars[3] * (
                            f_xm2 + f_xp2 + f_zm2 + f_zp2 + 20.0 * f0
                            - 8.0 * (f_xm1 + f_xp1 + f_zm1 + f_zp1)
                            + 2.0 * (f_m1p1 + f_p1m1 + f_m1m1 + f_p1p1)))
                        : 0.0;
                    const double dif_xz = flags.with_buffer_diffusion
                        ? (g[12] * (f_xm1 + f_xp1 + f_zm1 + f_zp1 - 4.0 * f0))
                        : 0.0;

                    const double z_xm1 = zeta0[0] + mu_val * zeta_mu[0] + vp_val * zeta_vp[0];
                    const double z_xp1 = zeta0[1] + mu_val * zeta_mu[1] + vp_val * zeta_vp[1];
                    const double z_zm1 = zeta0[2] + mu_val * zeta_mu[2] + vp_val * zeta_vp[2];
                    const double z_zp1 = zeta0[3] + mu_val * zeta_mu[3] + vp_val * zeta_vp[3];
                    const double z_m1m1 = zeta0[4] + mu_val * zeta_mu[4] + vp_val * zeta_vp[4];
                    const double z_m1p1 = zeta0[5] + mu_val * zeta_mu[5] + vp_val * zeta_vp[5];
                    const double z_p1m1 = zeta0[6] + mu_val * zeta_mu[6] + vp_val * zeta_vp[6];
                    const double z_p1p1 = zeta0[7] + mu_val * zeta_mu[7] + vp_val * zeta_vp[7];
                    double arak = (z_xp1 - z_xm1) * (f_zp1 - f_zm1) - (z_zp1 - z_zm1) * (f_xp1 - f_xm1)
                                + z_xp1 * (f_p1p1 - f_p1m1) - z_xm1 * (f_m1p1 - f_m1m1)
                                - z_zp1 * (f_p1p1 - f_m1p1) + z_zm1 * (f_p1m1 - f_m1m1);
                    arak += z_p1p1 * (f_zp1 - f_xp1) - z_m1m1 * (f_xm1 - f_zm1)
                          - z_m1p1 * (f_zp1 - f_xm1) + z_p1m1 * (f_xp1 - f_zm1);

                    const double dfdy = s_a[v];
                    const double hyp_y = flags.with_hyp_y ? (-s_b[v]) : 0.0;
                    const double grad_h_x = r6 + mu_val * r9;
                    const double grad_h_y = r7 + mu_val * r10;
                    const double grad_h_z = r8 + mu_val * r11;
                    const double grad_h_y_fl = grad_h_y - pf_fl_xyz * fld[9] * vp_val;

                    double pb = scalars[0] * arak;
                    pb -= dfdz * (-mu_val * temp_scaling * g[6] + g[4] * grad_h_y_fl);
                    pb -= dfdx * (mu_val * temp_scaling * g[8] - g[5] * grad_h_y_fl);
                    pb -= dfdy * (
                        -g[4] * (grad_h_z - pf_fl_xyz * fld[10] * vp_val)
                        + g[5] * (grad_h_x - pf_fl_xyz * fld[8] * vp_val));
                    const double bx_adv = pb * g[3] * r1;

                    const double bs_adv = (
                        -2.0 * r2 * g[1] * dfdy * vp_val
                        + 2.0 * r1 * vp_val * vp_val * (-g[10] * dfdx + g[11] * dfdy + g[9] * dfdz)
                    ) * temp_scaling;

                    const double curv_grad = -g[10] * grad_h_x + g[11] * grad_h_y + g[9] * grad_h_z;
                    const double fl_grad = grad_h_x * r12 + grad_h_z * r13 + grad_h_y * r14;
                    const double vp_adv = (
                        r2 * g[1] * grad_h_y - r1 * curv_grad * vp_val - r4 * g[3] * fl_grad
                    ) * dfdvp;

                    double pre_rhs = ((bs_adv + bx_adv + vp_adv) / bps + hyp_xz + hyp_vp + hyp_y + dif_xz) * g[0];
                    for (int beta = 0; beta < global_n_sp; ++beta) {
                        const double maxw =
                            c_row[beta * 4 + 3] * absb_over_bps
                            * s_exp_vp[beta * n_vp + ivp] * s_exp_mu[beta * n_mu + imu];
                        pre_rhs += c_row[beta * 4 + 0] * (maxw - f0) * g[0];
                    }
                    const double rhs = flags.include_induction ? (pre_rhs + r5 * dfdvp) : pre_rhs;

                    if constexpr (MODE == MODE_RHS) {
                        out0[ksp_row + v] = rhs;
                    } else if constexpr (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) {
                        if constexpr (MODE == MODE_OHM_CACHED) {
                            out0[ksp_row + v] = pre_rhs;
                        }
                        const double vw = ohm_v_weights[v];
                        const double vw2 = vw * vp_val;
                        loc_b_base += ohm_b_ps * vw * pre_rhs;
                        loc_b_curl += ohm_b_ps * ohm_bps * vw2 * pre_rhs;
                        loc_lam_base += ohm_lam_ps * vw * dfdvp;
                        loc_lam_curl += ohm_lam_ps * ohm_bps * vw2 * dfdvp;
                    } else if constexpr (MODE == MODE_FERK4_FIRST) {
                        out0[ksp_row + v] = f0 + scalars[6] * rhs;
                        out1[ksp_row + v] = f0 + scalars[7] * rhs;
                    } else if constexpr (MODE == MODE_FERK4_ADVANCE) {
                        out0[ksp_row + v] = out0[ksp_row + v] + scalars[6] * rhs;
                        out1[ksp_row + v] = orig_all[ksp_row + v] + scalars[7] * rhs;
                    } else if constexpr (MODE == MODE_FERK4_FINAL) {
                        out0[ksp_row + v] = out0[ksp_row + v] + scalars[6] * rhs;
                    } else if constexpr (MODE == MODE_LSRK_FIRST) {
                        out0[ksp_row + v] = scalars[8] * rhs;
                    } else if constexpr (MODE == MODE_LSRK_RESIDUAL) {
                        out0[ksp_row + v] = scalars[6] * out0[ksp_row + v] + scalars[8] * rhs;
                    } else if constexpr (MODE == MODE_LSRK_FIRST_FUSED) {
                        const double r_new = scalars[8] * rhs;
                        out1[ksp_row + v] = r_new;
                        out0[ksp_row + v] = f0 + scalars[7] * r_new;
                    } else if constexpr (MODE == MODE_LSRK_STAGE_FUSED) {
                        const double r_new = scalars[6] * out1[ksp_row + v] + scalars[8] * rhs;
                        if (!flags.is_last) out1[ksp_row + v] = r_new;
                        out0[ksp_row + v] = f0 + scalars[7] * r_new;
                    } else if constexpr (MODE == MODE_LSRK_HOST_STAGE) {
                        const int64_t plane_row = sp_offset + row_offset;
                        const double r_old = flags.is_first ? 0.0 : out1[plane_row + v];
                        const double r_new = flags.is_first
                            ? (scalars[8] * rhs)
                            : (scalars[6] * r_old + scalars[8] * rhs);
                        if (!flags.is_last) out1[plane_row + v] = r_new;
                        out0[ksp_row + v] = f0 + scalars[7] * r_new;
                    }
                }
            }

            if constexpr (MODE == MODE_OHM || MODE == MODE_OHM_CACHED) {
                const int64_t out_idx = (static_cast<int64_t>(k) * n_sp + sp) * n_mesh + i;
                const double mask = (g[0] == 1.0) ? 1.0 : 0.0;
                ohm_lam_out[out_idx] = mask * (g[1] * loc_lam_base + g[2] * loc_lam_curl);
                ohm_b_out[out_idx] = mask * (g[1] * loc_b_base + g[2] * loc_b_curl);
            }
        }
    }
}

inline void velocity_moments_cpu(
    const double* f,
    const double* weights,
    double* out,
    int n_phi,
    int n_sp,
    int n_mesh,
    int V,
    int K) {
    for (int k = 0; k < n_phi; ++k) {
        for (int sp = 0; sp < n_sp; ++sp) {
            for (int i = 0; i < n_mesh; ++i) {
                const int64_t row_base = ((static_cast<int64_t>(k) * n_sp + sp) * n_mesh + i) * V;
                const int64_t out_base = ((static_cast<int64_t>(k) * n_sp + sp) * n_mesh + i) * K;
                for (int m = 0; m < K; ++m) {
                    const double* w = weights + static_cast<int64_t>(m) * V;
                    double acc = 0.0;
                    for (int v = 0; v < V; ++v) acc += f[row_base + v] * w[v];
                    out[out_base + m] = acc;
                }
            }
        }
    }
}

inline void finish_rhs_cpu(
    double* pre_rhs,
    const double* f,
    const double* epar,
    const double* vp_lo,
    const double* vp_hi,
    const double* is_compute_arr,
    const double* species_params,
    double inv_dv,
    int n_phi,
    int n_sp,
    int n_mesh,
    int n_vp,
    int n_mu,
    int has_vp_halos) {
    const int V = n_vp * n_mu;
    const int halo_elems = 2 * n_mu;
    std::vector<double> s_f(static_cast<size_t>(n_vp + 4) * static_cast<size_t>(n_mu));

    for (int k = 0; k < n_phi; ++k) {
        for (int sp = 0; sp < n_sp; ++sp) {
            const double mass = species_params[static_cast<int64_t>(sp) * 5 + 0];
            const double charge = species_params[static_cast<int64_t>(sp) * 5 + 1];
            const double temp_scaling = species_params[static_cast<int64_t>(sp) * 5 + 2];
            const double sp_prefac = charge / std::sqrt(2.0 * mass * temp_scaling);
            for (int i = 0; i < n_mesh; ++i) {
                const double is_compute = is_compute_arr[i];
                if (is_compute == 0.0) continue;
                const int64_t ksp_row = ((static_cast<int64_t>(k) * n_sp + sp) * n_mesh + i) * V;
                if (has_vp_halos) {
                    const int64_t h_base = ((static_cast<int64_t>(k) * n_sp + sp) * n_mesh + i) * halo_elems;
                    std::memcpy(s_f.data(), vp_lo + h_base, static_cast<size_t>(halo_elems) * sizeof(double));
                    std::memcpy(s_f.data() + (n_vp + 2) * n_mu, vp_hi + h_base, static_cast<size_t>(halo_elems) * sizeof(double));
                } else {
                    std::memset(s_f.data(), 0, static_cast<size_t>(halo_elems) * sizeof(double));
                    std::memset(s_f.data() + (n_vp + 2) * n_mu, 0, static_cast<size_t>(halo_elems) * sizeof(double));
                }
                std::memcpy(s_f.data() + halo_elems, f + ksp_row, static_cast<size_t>(V) * sizeof(double));

                const double psolver = sp_prefac * epar[static_cast<int64_t>(k) * n_mesh + i] * is_compute;
                for (int ivp = 0; ivp < n_vp; ++ivp) {
                    for (int imu = 0; imu < n_mu; ++imu) {
                        const int v = ivp * n_mu + imu;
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
            }
        }
    }
}

}  // namespace genejax_kinetic
