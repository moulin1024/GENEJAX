// XLA FFI bindings for the unified CUDA + CPU kinetic kernel backend.
// Compiled either with `nvcc -DGENEJAX_KINETIC_CUDA` (registers CUDA + CPU)
// or with a standard C++17 compiler `-x c++` (registers CPU only, no nvcc).

#include <cstdint>
#include <cstring>
#include <type_traits>

#include "xla/ffi/api/ffi.h"

#include "kinetic_common.hpp"
#include "kinetic_cpu.hpp"
#ifdef GENEJAX_KINETIC_CUDA
#include "kinetic_kernels.cuh"
#endif

namespace ffi = xla::ffi;
using namespace genejax_kinetic;

namespace {

inline int64_t get_i64_attr(const ffi::Dictionary& attrs, const char* name, int64_t fallback = 0) {
    auto v = attrs.get<int64_t>(name);
    return v.has_value() ? *v : fallback;
}

inline KernelFlags parse_flags(const ffi::Dictionary& attrs) {
    KernelFlags flags{};
    flags.with_bpar = static_cast<int>(get_i64_attr(attrs, "with_bpar", 0));
    flags.with_em_flutter = static_cast<int>(get_i64_attr(attrs, "with_em_flutter", 1));
    flags.with_hyp_y = static_cast<int>(get_i64_attr(attrs, "with_hyp_y", 1));
    flags.with_hyp_xz = static_cast<int>(get_i64_attr(attrs, "with_hyp_xz", 1));
    flags.with_hyp_vp = static_cast<int>(get_i64_attr(attrs, "with_hyp_vp", 1));
    flags.with_buffer_diffusion = static_cast<int>(get_i64_attr(attrs, "with_buffer_diffusion", 1));
    flags.has_vp_halos = static_cast<int>(get_i64_attr(attrs, "has_vp_halos", 0));
    flags.include_induction = static_cast<int>(get_i64_attr(attrs, "include_induction", 1));
    flags.is_first = static_cast<int>(get_i64_attr(attrs, "is_first", 0));
    flags.is_last = static_cast<int>(get_i64_attr(attrs, "is_last", 0));
    flags.use_skew = static_cast<int>(get_i64_attr(attrs, "use_skew", 0));
    return flags;
}

struct CommonStageInputs {
    const double* f_ptr;
    const double* f_lower;
    const double* f_upper;
    const double* f_ghost;
    const double* f_ghost_lower;
    const double* f_ghost_upper;
    const double* vp_lo;
    const double* vp_hi;
    const int32_t* csr_indptr;
    const int32_t* csr_indices;
    const double* csr_data;
    const int32_t* neighbors;
    const double* geom;
    const double* fields_packed;
    const double* coll_params;
    const double* species_params;
    const double* vp_arr;
    const double* mu_arr;
    const double* scalars;
    int n_phi;
    int n_sp;
    int global_n_sp;
    int n_mesh;
    int n_mesh_fields;
    int n_ghost;
    int n_vp;
    int n_mu;
    int V;
    int64_t phi_plane_elems;
    size_t phi_plane_bytes;
};

inline ffi::Error extract_common_inputs(
    ffi::RemainingArgs& args,
    const ffi::Dictionary& attrs,
    CommonStageInputs& out) {
    auto f_buf = args.get<ffi::AnyBuffer>(0);
    if (!f_buf) return f_buf.error();
    auto dims = f_buf->dimensions();
    if (dims.size() != 5) return ffi::Error::InvalidArgument("f must have rank 5");

    out.n_phi = static_cast<int>(dims[0]);
    out.n_sp = static_cast<int>(dims[1]);
    out.n_mesh = static_cast<int>(dims[2]);
    out.n_vp = static_cast<int>(dims[3]);
    out.n_mu = static_cast<int>(dims[4]);
    out.V = out.n_vp * out.n_mu;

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
    auto f_ghost_buf = args.get<ffi::AnyBuffer>(16);
    auto f_ghost_lo_buf = args.get<ffi::AnyBuffer>(17);
    auto f_ghost_hi_buf = args.get<ffi::AnyBuffer>(18);

    out.global_n_sp = static_cast<int>(coll_buf->dimensions()[3]);
    if (out.global_n_sp > kMaxSpecies) {
        return ffi::Error::InvalidArgument("global_n_sp exceeds kMaxSpecies");
    }
    out.n_mesh_fields = static_cast<int>(fields_buf->dimensions()[1]);

    const int has_ghost = static_cast<int>(get_i64_attr(attrs, "has_ghost", 0));
    out.n_ghost = has_ghost ? static_cast<int>(f_ghost_buf->dimensions()[2]) : 0;

    out.f_ptr = f_buf->typed_data<double>();
    out.f_lower = f_lower_buf->typed_data<double>();
    out.f_upper = f_upper_buf->typed_data<double>();
    out.f_ghost = has_ghost ? f_ghost_buf->typed_data<double>() : nullptr;
    out.f_ghost_lower = has_ghost ? f_ghost_lo_buf->typed_data<double>() : nullptr;
    out.f_ghost_upper = has_ghost ? f_ghost_hi_buf->typed_data<double>() : nullptr;
    out.vp_lo = vp_lo_buf->typed_data<double>();
    out.vp_hi = vp_hi_buf->typed_data<double>();
    out.csr_indptr = csr_indptr_buf->typed_data<int32_t>();
    out.csr_indices = csr_indices_buf->typed_data<int32_t>();
    out.csr_data = csr_data_buf->typed_data<double>();
    out.neighbors = neighbors_buf->typed_data<int32_t>();
    out.geom = geom_buf->typed_data<double>();
    out.fields_packed = fields_buf->typed_data<double>();
    out.coll_params = coll_buf->typed_data<double>();
    out.species_params = sp_buf->typed_data<double>();
    out.vp_arr = vp_buf->typed_data<double>();
    out.mu_arr = mu_buf->typed_data<double>();
    out.scalars = scalars_buf->typed_data<double>();

    out.phi_plane_elems = static_cast<int64_t>(out.n_sp) * static_cast<int64_t>(out.n_mesh) * out.V;
    out.phi_plane_bytes = static_cast<size_t>(out.phi_plane_elems) * sizeof(double);
    return ffi::Error::Success();
}

// =============================================================================
// CPU XLA FFI Handlers
// =============================================================================

ffi::Error KineticStageCpuImpl(
    int32_t device_ordinal,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs) {
    const int64_t mode = get_i64_attr(attrs, "mode", MODE_RHS);
    const KernelFlags flags = parse_flags(attrs);
    const int64_t host_handle = get_i64_attr(attrs, "host_handle", 0);

    CommonStageInputs in{};
    if (ffi::Error err = extract_common_inputs(args, attrs, in); err.failure()) {
        return err;
    }

    auto run_all_planes = [&](auto tag_mode, const double* orig_p, const double* ohm_vw,
                              const double* ohm_sp, double* out0, double* out1,
                              double* ohm_lam, double* ohm_b) {
        constexpr int M = decltype(tag_mode)::value;
        for (int k = 0; k < in.n_phi; ++k) {
            eval_kinetic_plane_cpu<M>(
                nullptr, nullptr, nullptr, nullptr, nullptr,
                in.f_ptr, in.f_lower, in.f_upper,
                in.f_ghost, in.f_ghost_lower, in.f_ghost_upper,
                in.vp_lo, in.vp_hi,
                in.csr_indptr, in.csr_indices, in.csr_data, in.neighbors, in.geom,
                in.fields_packed, in.coll_params, in.species_params, in.vp_arr, in.mu_arr, in.scalars,
                orig_p, ohm_vw, ohm_sp, out0, out1, ohm_lam, ohm_b,
                in.n_phi, in.n_sp, in.global_n_sp, in.n_mesh, in.n_mesh_fields, in.n_ghost,
                in.n_vp, in.n_mu, k, /*rolling_planes=*/false, flags);
        }
    };

    if (mode == MODE_RHS) {
        auto r0 = rets.get<ffi::AnyBuffer>(0);
        run_all_planes(std::integral_constant<int, MODE_RHS>{},
                       nullptr, nullptr, nullptr,
                       (*r0)->typed_data<double>(), nullptr, nullptr, nullptr);
    } else if (mode == MODE_OHM) {
        auto ohm_vw_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 0);
        auto ohm_sp_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 1);
        auto r_lam = rets.get<ffi::AnyBuffer>(0);
        auto r_b = rets.get<ffi::AnyBuffer>(1);
        run_all_planes(std::integral_constant<int, MODE_OHM>{},
                       nullptr, ohm_vw_buf->typed_data<double>(), ohm_sp_buf->typed_data<double>(),
                       nullptr, nullptr, (*r_lam)->typed_data<double>(), (*r_b)->typed_data<double>());
    } else if (mode == MODE_OHM_CACHED) {
        auto ohm_vw_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 0);
        auto ohm_sp_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 1);
        auto r_lam = rets.get<ffi::AnyBuffer>(0);
        auto r_b = rets.get<ffi::AnyBuffer>(1);
        auto r_pre = rets.get<ffi::AnyBuffer>(2);
        run_all_planes(std::integral_constant<int, MODE_OHM_CACHED>{},
                       nullptr, ohm_vw_buf->typed_data<double>(), ohm_sp_buf->typed_data<double>(),
                       (*r_pre)->typed_data<double>(), nullptr,
                       (*r_lam)->typed_data<double>(), (*r_b)->typed_data<double>());
    } else if (mode == MODE_FERK4_FIRST) {
        auto r_acc = rets.get<ffi::AnyBuffer>(0);
        auto r_stg = rets.get<ffi::AnyBuffer>(1);
        run_all_planes(std::integral_constant<int, MODE_FERK4_FIRST>{},
                       nullptr, nullptr, nullptr,
                       (*r_acc)->typed_data<double>(), (*r_stg)->typed_data<double>(), nullptr, nullptr);
    } else if (mode == MODE_FERK4_FINAL) {
        auto r_acc = rets.get<ffi::AnyBuffer>(0);
        run_all_planes(std::integral_constant<int, MODE_FERK4_FINAL>{},
                       nullptr, nullptr, nullptr,
                       (*r_acc)->typed_data<double>(), nullptr, nullptr, nullptr);
    } else if (mode == MODE_LSRK_FIRST) {
        auto r_res = rets.get<ffi::AnyBuffer>(0);
        run_all_planes(std::integral_constant<int, MODE_LSRK_FIRST>{},
                       nullptr, nullptr, nullptr,
                       (*r_res)->typed_data<double>(), nullptr, nullptr, nullptr);
    } else if (mode == MODE_LSRK_RESIDUAL) {
        auto r_res = rets.get<ffi::AnyBuffer>(0);
        run_all_planes(std::integral_constant<int, MODE_LSRK_RESIDUAL>{},
                       nullptr, nullptr, nullptr,
                       (*r_res)->typed_data<double>(), nullptr, nullptr, nullptr);
    } else if (mode == MODE_FERK4_ADVANCE) {
        auto orig_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 0);
        auto r_acc = rets.get<ffi::AnyBuffer>(0);
        auto r_stg = rets.get<ffi::AnyBuffer>(1);
        auto r_ring = rets.get<ffi::AnyBuffer>(2);
        const double* orig_p = orig_buf->typed_data<double>();
        double* acc_p = (*r_acc)->typed_data<double>();
        double* stg_p = (*r_stg)->typed_data<double>();
        double* ring_p = (*r_ring)->typed_data<double>();

        std::memcpy(ring_p, in.f_lower, 2 * in.phi_plane_bytes);
        for (int k = 0; k < in.n_phi; ++k) {
            double* s_mm = ring_p + static_cast<int64_t>((k + 0) % 3) * in.phi_plane_elems;
            double* s_m = ring_p + static_cast<int64_t>((k + 1) % 3) * in.phi_plane_elems;
            double* s_c = ring_p + static_cast<int64_t>((k + 2) % 3) * in.phi_plane_elems;
            std::memcpy(s_c, stg_p + static_cast<int64_t>(k) * in.phi_plane_elems, in.phi_plane_bytes);
            const double* p_p = (k + 1 < in.n_phi) ? (stg_p + static_cast<int64_t>(k + 1) * in.phi_plane_elems) : in.f_upper;
            const double* p_pp = (k + 2 < in.n_phi)
                ? (stg_p + static_cast<int64_t>(k + 2) * in.phi_plane_elems)
                : (in.f_upper + static_cast<int64_t>(k + 2 - in.n_phi) * in.phi_plane_elems);
            eval_kinetic_plane_cpu<MODE_FERK4_ADVANCE>(
                s_mm, s_m, s_c, p_p, p_pp,
                nullptr, nullptr, nullptr,
                in.f_ghost, in.f_ghost_lower, in.f_ghost_upper,
                in.vp_lo, in.vp_hi,
                in.csr_indptr, in.csr_indices, in.csr_data, in.neighbors, in.geom,
                in.fields_packed, in.coll_params, in.species_params, in.vp_arr, in.mu_arr, in.scalars,
                orig_p, nullptr, nullptr, acc_p, stg_p, nullptr, nullptr,
                in.n_phi, in.n_sp, in.global_n_sp, in.n_mesh, in.n_mesh_fields, in.n_ghost,
                in.n_vp, in.n_mu, k, /*rolling_planes=*/true, flags);
        }
    } else if (mode == MODE_LSRK_FIRST_FUSED || mode == MODE_LSRK_STAGE_FUSED) {
        auto r_f = rets.get<ffi::AnyBuffer>(0);
        auto r_res = rets.get<ffi::AnyBuffer>(1);
        auto r_ring = rets.get<ffi::AnyBuffer>(2);
        double* f_out = (*r_f)->typed_data<double>();
        double* res_out = (*r_res)->typed_data<double>();
        double* ring_p = (*r_ring)->typed_data<double>();

        std::memcpy(ring_p, in.f_lower, 2 * in.phi_plane_bytes);
        for (int k = 0; k < in.n_phi; ++k) {
            double* s_mm = ring_p + static_cast<int64_t>((k + 0) % 3) * in.phi_plane_elems;
            double* s_m = ring_p + static_cast<int64_t>((k + 1) % 3) * in.phi_plane_elems;
            double* s_c = ring_p + static_cast<int64_t>((k + 2) % 3) * in.phi_plane_elems;
            std::memcpy(s_c, f_out + static_cast<int64_t>(k) * in.phi_plane_elems, in.phi_plane_bytes);
            const double* p_p = (k + 1 < in.n_phi) ? (f_out + static_cast<int64_t>(k + 1) * in.phi_plane_elems) : in.f_upper;
            const double* p_pp = (k + 2 < in.n_phi)
                ? (f_out + static_cast<int64_t>(k + 2) * in.phi_plane_elems)
                : (in.f_upper + static_cast<int64_t>(k + 2 - in.n_phi) * in.phi_plane_elems);
            if (mode == MODE_LSRK_FIRST_FUSED) {
                eval_kinetic_plane_cpu<MODE_LSRK_FIRST_FUSED>(
                    s_mm, s_m, s_c, p_p, p_pp,
                    nullptr, nullptr, nullptr,
                    in.f_ghost, in.f_ghost_lower, in.f_ghost_upper,
                    in.vp_lo, in.vp_hi,
                    in.csr_indptr, in.csr_indices, in.csr_data, in.neighbors, in.geom,
                    in.fields_packed, in.coll_params, in.species_params, in.vp_arr, in.mu_arr, in.scalars,
                    nullptr, nullptr, nullptr, f_out, res_out, nullptr, nullptr,
                    in.n_phi, in.n_sp, in.global_n_sp, in.n_mesh, in.n_mesh_fields, in.n_ghost,
                    in.n_vp, in.n_mu, k, /*rolling_planes=*/true, flags);
            } else {
                eval_kinetic_plane_cpu<MODE_LSRK_STAGE_FUSED>(
                    s_mm, s_m, s_c, p_p, p_pp,
                    nullptr, nullptr, nullptr,
                    in.f_ghost, in.f_ghost_lower, in.f_ghost_upper,
                    in.vp_lo, in.vp_hi,
                    in.csr_indptr, in.csr_indices, in.csr_data, in.neighbors, in.geom,
                    in.fields_packed, in.coll_params, in.species_params, in.vp_arr, in.mu_arr, in.scalars,
                    nullptr, nullptr, nullptr, f_out, res_out, nullptr, nullptr,
                    in.n_phi, in.n_sp, in.global_n_sp, in.n_mesh, in.n_mesh_fields, in.n_ghost,
                    in.n_vp, in.n_mu, k, /*rolling_planes=*/true, flags);
            }
        }
    } else if (mode == MODE_LSRK_HOST_STAGE) {
        auto r_f = rets.get<ffi::AnyBuffer>(0);
        auto r_scratch = rets.get<ffi::AnyBuffer>(1);
        double* f_out = (*r_f)->typed_data<double>();
        double* ring_p = (*r_scratch)->typed_data<double>();

        const size_t total_elems = static_cast<size_t>(in.n_phi) * static_cast<size_t>(in.phi_plane_elems);
        double* host_r = lookup_cpu_host_residual(host_handle, static_cast<int>(device_ordinal), total_elems);

        std::memcpy(ring_p, in.f_lower, 2 * in.phi_plane_bytes);
        for (int k = 0; k < in.n_phi; ++k) {
            double* s_mm = ring_p + static_cast<int64_t>((k + 0) % 3) * in.phi_plane_elems;
            double* s_m = ring_p + static_cast<int64_t>((k + 1) % 3) * in.phi_plane_elems;
            double* s_c = ring_p + static_cast<int64_t>((k + 2) % 3) * in.phi_plane_elems;
            std::memcpy(s_c, f_out + static_cast<int64_t>(k) * in.phi_plane_elems, in.phi_plane_bytes);
            const double* p_p = (k + 1 < in.n_phi) ? (f_out + static_cast<int64_t>(k + 1) * in.phi_plane_elems) : in.f_upper;
            const double* p_pp = (k + 2 < in.n_phi)
                ? (f_out + static_cast<int64_t>(k + 2) * in.phi_plane_elems)
                : (in.f_upper + static_cast<int64_t>(k + 2 - in.n_phi) * in.phi_plane_elems);
            double* plane_r = host_r + static_cast<int64_t>(k) * in.phi_plane_elems;
            eval_kinetic_plane_cpu<MODE_LSRK_HOST_STAGE>(
                s_mm, s_m, s_c, p_p, p_pp,
                nullptr, nullptr, nullptr,
                in.f_ghost, in.f_ghost_lower, in.f_ghost_upper,
                in.vp_lo, in.vp_hi,
                in.csr_indptr, in.csr_indices, in.csr_data, in.neighbors, in.geom,
                in.fields_packed, in.coll_params, in.species_params, in.vp_arr, in.mu_arr, in.scalars,
                nullptr, nullptr, nullptr, f_out, plane_r, nullptr, nullptr,
                in.n_phi, in.n_sp, in.global_n_sp, in.n_mesh, in.n_mesh_fields, in.n_ghost,
                in.n_vp, in.n_mu, k, /*rolling_planes=*/true, flags);
        }
    } else {
        return ffi::Error::InvalidArgument("Unsupported kinetic kernel mode");
    }
    return ffi::Error::Success();
}

ffi::Error VelocityMomentsCpuImpl(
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
    velocity_moments_cpu(
        f_buf->typed_data<double>(),
        w_buf->typed_data<double>(),
        (*r_out)->typed_data<double>(),
        static_cast<int>(fdims[0]),
        static_cast<int>(fdims[1]),
        static_cast<int>(fdims[2]),
        static_cast<int>(fdims[3] * fdims[4]),
        static_cast<int>(wdims[0]));
    return ffi::Error::Success();
}

ffi::Error FinishRhsCpuImpl(
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs) {
    const int has_vp_halos = static_cast<int>(get_i64_attr(attrs, "has_vp_halos", 0));
    auto inv_dv_attr = attrs.get<double>("inv_dv");
    if (!inv_dv_attr) return inv_dv_attr.error();

    auto f_buf = args.get<ffi::AnyBuffer>(1);
    auto epar_buf = args.get<ffi::AnyBuffer>(2);
    auto vp_lo_buf = args.get<ffi::AnyBuffer>(3);
    auto vp_hi_buf = args.get<ffi::AnyBuffer>(4);
    auto is_comp_buf = args.get<ffi::AnyBuffer>(5);
    auto sp_buf = args.get<ffi::AnyBuffer>(6);
    auto r_pre = rets.get<ffi::AnyBuffer>(0);
    auto dims = f_buf->dimensions();

    finish_rhs_cpu(
        (*r_pre)->typed_data<double>(),
        f_buf->typed_data<double>(),
        epar_buf->typed_data<double>(),
        vp_lo_buf->typed_data<double>(),
        vp_hi_buf->typed_data<double>(),
        is_comp_buf->typed_data<double>(),
        sp_buf->typed_data<double>(),
        *inv_dv_attr,
        static_cast<int>(dims[0]),
        static_cast<int>(dims[1]),
        static_cast<int>(dims[2]),
        static_cast<int>(dims[3]),
        static_cast<int>(dims[4]),
        has_vp_halos);
    return ffi::Error::Success();
}

// =============================================================================
// CUDA XLA FFI Handlers
// =============================================================================

#ifdef GENEJAX_KINETIC_CUDA

ffi::Error KineticStageCudaImpl(
    cudaStream_t stream,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs) {
    const int64_t mode = get_i64_attr(attrs, "mode", MODE_RHS);
    const KernelFlags flags = parse_flags(attrs);
    const int64_t host_handle = get_i64_attr(attrs, "host_handle", 0);

    CommonStageInputs in{};
    if (ffi::Error err = extract_common_inputs(args, attrs, in); err.failure()) {
        return err;
    }

    const size_t smem_bytes = (
        static_cast<size_t>(in.n_vp + 4) * static_cast<size_t>(in.n_mu)
        + 2 * static_cast<size_t>(in.V)
        + static_cast<size_t>(in.global_n_sp) * static_cast<size_t>(in.n_vp + in.n_mu)
    ) * sizeof(double);

    const bool use_extended = (flags.use_skew != 0 || in.n_ghost > 0);

    auto launch_kernel_dispatch = [&](auto tag_mode, dim3 grid,
                                      const double* f_mm, const double* f_m, const double* f_c,
                                      const double* f_p, const double* f_pp,
                                      const double* fb, const double* fl, const double* fu,
                                      const double* orig_p, const double* ohm_vw, const double* ohm_sp,
                                      double* out0, double* out1, double* ohm_lam, double* ohm_b,
                                      int fixed_k) -> ffi::Error {
        constexpr int M = decltype(tag_mode)::value;
        if (!use_extended) {
            if (cudaError_t aerr = ensure_dynamic_smem(fused_kinetic_plane_kernel<M, false>, smem_bytes);
                aerr != cudaSuccess) {
                return ffi::Error::Internal(cudaGetErrorString(aerr));
            }
            fused_kinetic_plane_kernel<M, false><<<grid, kBlockSize, smem_bytes, stream>>>(
                f_mm, f_m, f_c, f_p, f_pp, fb, fl, fu,
                in.f_ghost, in.f_ghost_lower, in.f_ghost_upper,
                in.vp_lo, in.vp_hi,
                in.csr_indptr, in.csr_indices, in.csr_data, in.neighbors, in.geom,
                in.fields_packed, in.coll_params, in.species_params, in.vp_arr, in.mu_arr, in.scalars,
                orig_p, ohm_vw, ohm_sp, out0, out1, ohm_lam, ohm_b,
                in.n_phi, in.n_sp, in.global_n_sp, in.n_mesh, in.n_mesh_fields, in.n_ghost,
                in.n_vp, in.n_mu, fixed_k, flags);
        } else {
            if (cudaError_t aerr = ensure_dynamic_smem(fused_kinetic_plane_kernel<M, true>, smem_bytes);
                aerr != cudaSuccess) {
                return ffi::Error::Internal(cudaGetErrorString(aerr));
            }
            fused_kinetic_plane_kernel<M, true><<<grid, kBlockSize, smem_bytes, stream>>>(
                f_mm, f_m, f_c, f_p, f_pp, fb, fl, fu,
                in.f_ghost, in.f_ghost_lower, in.f_ghost_upper,
                in.vp_lo, in.vp_hi,
                in.csr_indptr, in.csr_indices, in.csr_data, in.neighbors, in.geom,
                in.fields_packed, in.coll_params, in.species_params, in.vp_arr, in.mu_arr, in.scalars,
                orig_p, ohm_vw, ohm_sp, out0, out1, ohm_lam, ohm_b,
                in.n_phi, in.n_sp, in.global_n_sp, in.n_mesh, in.n_mesh_fields, in.n_ghost,
                in.n_vp, in.n_mu, fixed_k, flags);
        }
        return ffi::Error::Success();
    };

    auto launch_all_planes = [&](auto tag_mode, const double* orig_p, const double* ohm_vw,
                                 const double* ohm_sp, double* out0, double* out1,
                                 double* ohm_lam, double* ohm_b) -> ffi::Error {
        return launch_kernel_dispatch(
            tag_mode, dim3(in.n_mesh, in.n_sp, in.n_phi),
            nullptr, nullptr, nullptr, nullptr, nullptr,
            in.f_ptr, in.f_lower, in.f_upper,
            orig_p, ohm_vw, ohm_sp, out0, out1, ohm_lam, ohm_b, -1);
    };

    if (mode == MODE_RHS) {
        auto r0 = rets.get<ffi::AnyBuffer>(0);
        if (auto e = launch_all_planes(std::integral_constant<int, MODE_RHS>{},
                                       nullptr, nullptr, nullptr,
                                       (*r0)->typed_data<double>(), nullptr, nullptr, nullptr);
            e.failure()) return e;
    } else if (mode == MODE_OHM) {
        auto ohm_vw_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 0);
        auto ohm_sp_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 1);
        auto r_lam = rets.get<ffi::AnyBuffer>(0);
        auto r_b = rets.get<ffi::AnyBuffer>(1);
        if (auto e = launch_all_planes(std::integral_constant<int, MODE_OHM>{},
                                       nullptr, ohm_vw_buf->typed_data<double>(), ohm_sp_buf->typed_data<double>(),
                                       nullptr, nullptr,
                                       (*r_lam)->typed_data<double>(), (*r_b)->typed_data<double>());
            e.failure()) return e;
    } else if (mode == MODE_OHM_CACHED) {
        auto ohm_vw_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 0);
        auto ohm_sp_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 1);
        auto r_lam = rets.get<ffi::AnyBuffer>(0);
        auto r_b = rets.get<ffi::AnyBuffer>(1);
        auto r_pre = rets.get<ffi::AnyBuffer>(2);
        if (auto e = launch_all_planes(std::integral_constant<int, MODE_OHM_CACHED>{},
                                       nullptr, ohm_vw_buf->typed_data<double>(), ohm_sp_buf->typed_data<double>(),
                                       (*r_pre)->typed_data<double>(), nullptr,
                                       (*r_lam)->typed_data<double>(), (*r_b)->typed_data<double>());
            e.failure()) return e;
    } else if (mode == MODE_FERK4_FIRST) {
        auto r_acc = rets.get<ffi::AnyBuffer>(0);
        auto r_stg = rets.get<ffi::AnyBuffer>(1);
        if (auto e = launch_all_planes(std::integral_constant<int, MODE_FERK4_FIRST>{},
                                       nullptr, nullptr, nullptr,
                                       (*r_acc)->typed_data<double>(), (*r_stg)->typed_data<double>(),
                                       nullptr, nullptr);
            e.failure()) return e;
    } else if (mode == MODE_FERK4_FINAL) {
        auto r_acc = rets.get<ffi::AnyBuffer>(0);
        if (auto e = launch_all_planes(std::integral_constant<int, MODE_FERK4_FINAL>{},
                                       nullptr, nullptr, nullptr,
                                       (*r_acc)->typed_data<double>(), nullptr, nullptr, nullptr);
            e.failure()) return e;
    } else if (mode == MODE_LSRK_FIRST) {
        auto r_res = rets.get<ffi::AnyBuffer>(0);
        if (auto e = launch_all_planes(std::integral_constant<int, MODE_LSRK_FIRST>{},
                                       nullptr, nullptr, nullptr,
                                       (*r_res)->typed_data<double>(), nullptr, nullptr, nullptr);
            e.failure()) return e;
    } else if (mode == MODE_LSRK_RESIDUAL) {
        auto r_res = rets.get<ffi::AnyBuffer>(0);
        if (auto e = launch_all_planes(std::integral_constant<int, MODE_LSRK_RESIDUAL>{},
                                       nullptr, nullptr, nullptr,
                                       (*r_res)->typed_data<double>(), nullptr, nullptr, nullptr);
            e.failure()) return e;
    } else if (mode == MODE_FERK4_ADVANCE) {
        auto orig_buf = args.get<ffi::AnyBuffer>(kExtraArgOffset + 0);
        auto r_acc = rets.get<ffi::AnyBuffer>(0);
        auto r_stg = rets.get<ffi::AnyBuffer>(1);
        auto r_ring = rets.get<ffi::AnyBuffer>(2);
        const double* orig_p = orig_buf->typed_data<double>();
        double* acc_p = (*r_acc)->typed_data<double>();
        double* stg_p = (*r_stg)->typed_data<double>();
        double* ring_p = (*r_ring)->typed_data<double>();

        cudaMemcpyAsync(ring_p, in.f_lower, 2 * in.phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);
        dim3 grid(in.n_mesh, in.n_sp, 1);
        for (int k = 0; k < in.n_phi; ++k) {
            double* s_mm = ring_p + static_cast<int64_t>((k + 0) % 3) * in.phi_plane_elems;
            double* s_m = ring_p + static_cast<int64_t>((k + 1) % 3) * in.phi_plane_elems;
            double* s_c = ring_p + static_cast<int64_t>((k + 2) % 3) * in.phi_plane_elems;
            cudaMemcpyAsync(s_c, stg_p + static_cast<int64_t>(k) * in.phi_plane_elems,
                            in.phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);
            const double* p_p = (k + 1 < in.n_phi) ? (stg_p + static_cast<int64_t>(k + 1) * in.phi_plane_elems) : in.f_upper;
            const double* p_pp = (k + 2 < in.n_phi)
                ? (stg_p + static_cast<int64_t>(k + 2) * in.phi_plane_elems)
                : (in.f_upper + static_cast<int64_t>(k + 2 - in.n_phi) * in.phi_plane_elems);
            if (auto e = launch_kernel_dispatch(
                    std::integral_constant<int, MODE_FERK4_ADVANCE>{}, grid,
                    s_mm, s_m, s_c, p_p, p_pp, nullptr, nullptr, nullptr,
                    orig_p, nullptr, nullptr, acc_p, stg_p, nullptr, nullptr, k);
                e.failure()) return e;
        }
    } else if (mode == MODE_LSRK_FIRST_FUSED || mode == MODE_LSRK_STAGE_FUSED) {
        auto r_f = rets.get<ffi::AnyBuffer>(0);
        auto r_res = rets.get<ffi::AnyBuffer>(1);
        auto r_ring = rets.get<ffi::AnyBuffer>(2);
        double* f_out = (*r_f)->typed_data<double>();
        double* res_out = (*r_res)->typed_data<double>();
        double* ring_p = (*r_ring)->typed_data<double>();

        cudaMemcpyAsync(ring_p, in.f_lower, 2 * in.phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);
        dim3 grid(in.n_mesh, in.n_sp, 1);
        for (int k = 0; k < in.n_phi; ++k) {
            double* s_mm = ring_p + static_cast<int64_t>((k + 0) % 3) * in.phi_plane_elems;
            double* s_m = ring_p + static_cast<int64_t>((k + 1) % 3) * in.phi_plane_elems;
            double* s_c = ring_p + static_cast<int64_t>((k + 2) % 3) * in.phi_plane_elems;
            cudaMemcpyAsync(s_c, f_out + static_cast<int64_t>(k) * in.phi_plane_elems,
                            in.phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);
            const double* p_p = (k + 1 < in.n_phi) ? (f_out + static_cast<int64_t>(k + 1) * in.phi_plane_elems) : in.f_upper;
            const double* p_pp = (k + 2 < in.n_phi)
                ? (f_out + static_cast<int64_t>(k + 2) * in.phi_plane_elems)
                : (in.f_upper + static_cast<int64_t>(k + 2 - in.n_phi) * in.phi_plane_elems);
            if (mode == MODE_LSRK_FIRST_FUSED) {
                if (auto e = launch_kernel_dispatch(
                        std::integral_constant<int, MODE_LSRK_FIRST_FUSED>{}, grid,
                        s_mm, s_m, s_c, p_p, p_pp, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, f_out, res_out, nullptr, nullptr, k);
                    e.failure()) return e;
            } else {
                if (auto e = launch_kernel_dispatch(
                        std::integral_constant<int, MODE_LSRK_STAGE_FUSED>{}, grid,
                        s_mm, s_m, s_c, p_p, p_pp, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, f_out, res_out, nullptr, nullptr, k);
                    e.failure()) return e;
            }
        }
    } else if (mode == MODE_LSRK_HOST_STAGE) {
        auto r_f = rets.get<ffi::AnyBuffer>(0);
        auto r_scratch = rets.get<ffi::AnyBuffer>(1);
        double* f_out = (*r_f)->typed_data<double>();
        double* scratch = (*r_scratch)->typed_data<double>();
        double* ring_p = scratch;
        double* stage_buf = scratch + 3 * in.phi_plane_elems;

        int device_id = 0;
        cudaGetDevice(&device_id);
        const size_t total_bytes = static_cast<size_t>(in.n_phi) * in.phi_plane_bytes;
        double* host_r = static_cast<double*>(lookup_cuda_host_residual(host_handle, device_id, total_bytes));
        if (!host_r) {
            return ffi::Error(ffi::ErrorCode::kResourceExhausted,
                              "cudaHostAlloc failed for pinned host residual");
        }
        DeviceCopyContext* ctx = get_device_copy_ctx(device_id);

        cudaEventRecord(ctx->stage_start, stream);
        cudaStreamWaitEvent(ctx->h2d_stream, ctx->stage_start, 0);
        cudaStreamWaitEvent(ctx->d2h_stream, ctx->stage_start, 0);

        cudaMemcpyAsync(ring_p, in.f_lower, 2 * in.phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);

        if (!flags.is_first && in.n_phi > 0) {
            cudaMemcpyAsync(stage_buf, host_r, in.phi_plane_bytes,
                            cudaMemcpyHostToDevice, ctx->h2d_stream);
            cudaEventRecord(ctx->h2d_done[0], ctx->h2d_stream);
        }

        dim3 grid(in.n_mesh, in.n_sp, 1);
        for (int k = 0; k < in.n_phi; ++k) {
            const int cur_slot = k % 3;
            const int nxt_slot = (k + 1) % 3;
            double* buf_cur = stage_buf + static_cast<int64_t>(cur_slot) * in.phi_plane_elems;

            if (!flags.is_first && (k + 1) < in.n_phi) {
                if ((k + 1) >= 3) {
                    if (!flags.is_last) {
                        cudaStreamWaitEvent(ctx->h2d_stream, ctx->d2h_done[nxt_slot], 0);
                    } else {
                        cudaStreamWaitEvent(ctx->h2d_stream, ctx->comp_done[nxt_slot], 0);
                    }
                }
                double* buf_nxt = stage_buf + static_cast<int64_t>(nxt_slot) * in.phi_plane_elems;
                cudaMemcpyAsync(buf_nxt, host_r + static_cast<int64_t>(k + 1) * in.phi_plane_elems,
                                in.phi_plane_bytes, cudaMemcpyHostToDevice, ctx->h2d_stream);
                cudaEventRecord(ctx->h2d_done[nxt_slot], ctx->h2d_stream);
            }

            double* s_mm = ring_p + static_cast<int64_t>((k + 0) % 3) * in.phi_plane_elems;
            double* s_m = ring_p + static_cast<int64_t>((k + 1) % 3) * in.phi_plane_elems;
            double* s_c = ring_p + static_cast<int64_t>((k + 2) % 3) * in.phi_plane_elems;
            cudaMemcpyAsync(s_c, f_out + static_cast<int64_t>(k) * in.phi_plane_elems,
                            in.phi_plane_bytes, cudaMemcpyDeviceToDevice, stream);

            if (!flags.is_first) {
                cudaStreamWaitEvent(stream, ctx->h2d_done[cur_slot], 0);
            } else if (k >= 3 && !flags.is_last) {
                cudaStreamWaitEvent(stream, ctx->d2h_done[cur_slot], 0);
            }

            const double* p_p = (k + 1 < in.n_phi) ? (f_out + static_cast<int64_t>(k + 1) * in.phi_plane_elems) : in.f_upper;
            const double* p_pp = (k + 2 < in.n_phi)
                ? (f_out + static_cast<int64_t>(k + 2) * in.phi_plane_elems)
                : (in.f_upper + static_cast<int64_t>(k + 2 - in.n_phi) * in.phi_plane_elems);
            if (auto e = launch_kernel_dispatch(
                    std::integral_constant<int, MODE_LSRK_HOST_STAGE>{}, grid,
                    s_mm, s_m, s_c, p_p, p_pp, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, f_out, buf_cur, nullptr, nullptr, k);
                e.failure()) return e;
            cudaEventRecord(ctx->comp_done[cur_slot], stream);

            if (!flags.is_last) {
                cudaStreamWaitEvent(ctx->d2h_stream, ctx->comp_done[cur_slot], 0);
                cudaMemcpyAsync(host_r + static_cast<int64_t>(k) * in.phi_plane_elems, buf_cur,
                                in.phi_plane_bytes, cudaMemcpyDeviceToHost, ctx->d2h_stream);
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

ffi::Error VelocityMomentsCudaImpl(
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
    const int n_phi = static_cast<int>(fdims[0]);
    const int n_sp = static_cast<int>(fdims[1]);
    const int n_mesh = static_cast<int>(fdims[2]);
    const int V = static_cast<int>(fdims[3] * fdims[4]);
    const int K = static_cast<int>(wdims[0]);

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

ffi::Error FinishRhsCudaImpl(
    cudaStream_t stream,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs) {
    const int has_vp_halos = static_cast<int>(get_i64_attr(attrs, "has_vp_halos", 0));
    auto inv_dv_attr = attrs.get<double>("inv_dv");
    if (!inv_dv_attr) return inv_dv_attr.error();

    auto f_buf = args.get<ffi::AnyBuffer>(1);
    auto epar_buf = args.get<ffi::AnyBuffer>(2);
    auto vp_lo_buf = args.get<ffi::AnyBuffer>(3);
    auto vp_hi_buf = args.get<ffi::AnyBuffer>(4);
    auto is_comp_buf = args.get<ffi::AnyBuffer>(5);
    auto sp_buf = args.get<ffi::AnyBuffer>(6);
    auto r_pre = rets.get<ffi::AnyBuffer>(0);
    auto dims = f_buf->dimensions();

    const int n_phi = static_cast<int>(dims[0]);
    const int n_sp = static_cast<int>(dims[1]);
    const int n_mesh = static_cast<int>(dims[2]);
    const int n_vp = static_cast<int>(dims[3]);
    const int n_mu = static_cast<int>(dims[4]);
    const size_t smem_bytes = static_cast<size_t>(n_vp + 4) * static_cast<size_t>(n_mu) * sizeof(double);

    if (cudaError_t aerr = ensure_dynamic_smem(finish_rhs_kernel, smem_bytes);
        aerr != cudaSuccess) {
        return ffi::Error::Internal(cudaGetErrorString(aerr));
    }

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

#endif  // GENEJAX_KINETIC_CUDA

}  // namespace

extern "C" int genejax_kinetic_has_cuda() {
#ifdef GENEJAX_KINETIC_CUDA
    return 1;
#else
    return 0;
#endif
}

extern "C" void genejax_free_host_residual(int64_t handle_id) {
    free_host_residual_all(handle_id);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_kinetic_stage_cpu,
    KineticStageCpuImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::DeviceOrdinal>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_velocity_moments_cpu,
    VelocityMomentsCpuImpl,
    ffi::Ffi::Bind()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_finish_rhs_cpu,
    FinishRhsCpuImpl,
    ffi::Ffi::Bind()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

#ifdef GENEJAX_KINETIC_CUDA

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_kinetic_stage_cuda,
    KineticStageCudaImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_velocity_moments_cuda,
    VelocityMomentsCudaImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_finish_rhs_cuda,
    FinishRhsCudaImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

#endif  // GENEJAX_KINETIC_CUDA
