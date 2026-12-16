#pragma once
// HYPRE ParCSR model state, unified GPU/CPU equation plan (shared control flow,
// MPI collectives, AMG reuse/drift refresh, and residual-correction polish),
// and per-process LocalHypreEngine.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <mpi.h>

// Standard C++ headers MUST precede HYPRE headers under nvcc -std=c++17.
#include <HYPRE.h>
#include <HYPRE_IJ_mv.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_parcsr_mv.h>
#include <HYPRE_utilities.h>
#include <_hypre_parcsr_mv.h>

#include "hypre_kernels.cuh"
#include "hypre_protocol.hpp"

namespace genejax_hypre {

static inline bool check_hypre(HYPRE_Int he, const char* ctx, std::string& err) {
    if (he == 0) return true;
    HYPRE_ClearAllErrors();
    err = std::string(ctx) + " failed (hypre_err=" + std::to_string(he) + ")";
    return false;
}

#ifdef GENEJAX_HYPRE_CUDA
static inline bool check_cuda(cudaError_t ce, const char* ctx, std::string& err) {
    if (ce == cudaSuccess) return true;
    err = std::string(ctx) + ": " + cudaGetErrorString(ce);
    return false;
}
#endif

static inline void invalidate_parcsr_numeric_cache(HYPRE_ParCSRMatrix parA) {
    auto* a = reinterpret_cast<hypre_ParCSRMatrix*>(parA);
    auto* d = hypre_ParCSRMatrixDiag(a);
    auto* o = hypre_ParCSRMatrixOffd(a);
    hypre_CSRMatrixDestroy(hypre_ParCSRMatrixDiagT(a));
    hypre_ParCSRMatrixDiagT(a) = nullptr;
    hypre_CSRMatrixDestroy(hypre_ParCSRMatrixOffdT(a));
    hypre_ParCSRMatrixOffdT(a) = nullptr;
#if defined(HYPRE_USING_CUSPARSE)
    for (hypre_CSRMatrix* block : {d, o}) {
        if (!block) continue;
        hypre_TFree(hypre_CSRMatrixSortedJ(block), hypre_CSRMatrixMemoryLocation(block));
        hypre_TFree(hypre_CSRMatrixSortedData(block), hypre_CSRMatrixMemoryLocation(block));
        hypre_CsrsvDataDestroy(hypre_CSRMatrixCsrsvData(block));
        hypre_CSRMatrixCsrsvData(block) = nullptr;
    }
#endif
}

static inline HYPRE_Int hypre_noop_setup(
    HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector, HYPRE_ParVector) {
    return 0;
}

static inline void sync_hypre_stream() {
#if defined(GENEJAX_HYPRE_CUDA) && defined(HYPRE_USING_CUDA)
    hypre_ForceSyncComputeStream();
#endif
}

// Host (+ optional device) representation of one registered static field model.
struct HypreModel {
    ModelRegHeader hdr{};
    MPI_Comm comm = MPI_COMM_SELF;
    bool owns_comm = false;
    bool on_gpu = false;

    std::vector<int32_t> prefix_act;      // [rz_size + 1]
    std::vector<int32_t> pt_to_owner;     // [n_pts]
    std::vector<int32_t> pt_to_loc_act;   // [n_pts]
    std::vector<int32_t> pt_to_inner;     // [n_pts]
    std::vector<int8_t>  pt_kind;         // [n_pts]
    std::vector<double>  pt_fixed_val;    // [n_pts]

    std::vector<int32_t> loc_act_fes;     // [loc_act * 5]
    std::vector<int32_t> loc_act_inner;   // [loc_act]
    std::vector<int32_t> loc_act_pt;      // [loc_act]
    std::vector<int32_t> loc_act_packed;  // [loc_act]
    std::vector<double>  loc_qn_xi;       // [loc_act]
    std::vector<double>  loc_qn_lam;      // [loc_act]
    std::vector<double>  loc_ohm_xi;      // [loc_act]
    std::vector<double>  loc_amp_lam;     // [loc_act]
    std::vector<double>  ohm_co;          // [n_pts]
    std::vector<double>  ohm_base_diag;   // [loc_act]

    std::vector<int32_t> loc_bnd_packed;  // [loc_bnd_cnt]
    std::vector<int32_t> loc_bnd_pt;      // [loc_bnd_cnt]
    std::vector<double>  loc_bnd_rhs;     // [loc_bnd_cnt]
    std::vector<int32_t> loc_tgt_packed;  // [loc_tgt_cnt]
    std::vector<int32_t> loc_tgt_pt;      // [loc_tgt_cnt]
    std::vector<int32_t> loc_tgt_inner;   // [loc_tgt_cnt]
    std::vector<double>  loc_tgt_lam;     // [loc_tgt_cnt]

#ifdef GENEJAX_HYPRE_CUDA
    int32_t* d_pt_to_inner = nullptr;
    int8_t*  d_pt_kind = nullptr;
    double*  d_pt_fixed_val = nullptr;
    int32_t* d_loc_act_fes = nullptr;
    int32_t* d_loc_act_inner = nullptr;
    int32_t* d_loc_act_pt = nullptr;
    int32_t* d_loc_act_packed = nullptr;
    double*  d_loc_qn_xi = nullptr;
    double*  d_loc_qn_lam = nullptr;
    double*  d_loc_ohm_xi = nullptr;
    double*  d_loc_amp_lam = nullptr;
    double*  d_ohm_co = nullptr;
    double*  d_ohm_base_diag = nullptr;
    int32_t* d_loc_bnd_packed = nullptr;
    int32_t* d_loc_bnd_pt = nullptr;
    double*  d_loc_bnd_rhs = nullptr;
    int32_t* d_loc_tgt_packed = nullptr;
    int32_t* d_loc_tgt_pt = nullptr;
    int32_t* d_loc_tgt_inner = nullptr;
    double*  d_loc_tgt_lam = nullptr;
#endif

    ~HypreModel() {
        free_device();
        if (owns_comm && comm != MPI_COMM_NULL && comm != MPI_COMM_SELF && comm != MPI_COMM_WORLD) {
            int finalized = 0;
            MPI_Finalized(&finalized);
            if (!finalized) MPI_Comm_free(&comm);
        }
    }

    void free_device() {
#ifdef GENEJAX_HYPRE_CUDA
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_pt_to_inner); cf(d_pt_kind); cf(d_pt_fixed_val);
        cf(d_loc_act_fes); cf(d_loc_act_inner); cf(d_loc_act_pt); cf(d_loc_act_packed);
        cf(d_loc_qn_xi); cf(d_loc_qn_lam); cf(d_loc_ohm_xi); cf(d_loc_amp_lam);
        cf(d_ohm_co); cf(d_ohm_base_diag);
        cf(d_loc_bnd_packed); cf(d_loc_bnd_pt); cf(d_loc_bnd_rhs);
        cf(d_loc_tgt_packed); cf(d_loc_tgt_pt); cf(d_loc_tgt_inner); cf(d_loc_tgt_lam);
#endif
    }

    HYPRE_BigInt global_row_for(int p, int B, int pt) const {
        int owner = pt_to_owner[pt];
        int la = pt_to_loc_act[pt];
        int owner_loc = prefix_act[owner + 1] - prefix_act[owner];
        return (HYPRE_BigInt)B * prefix_act[owner] + (HYPRE_BigInt)p * owner_loc + la;
    }

    bool upload_to_device(std::string& err) {
        if (!on_gpu) return true;
#ifdef GENEJAX_HYPRE_CUDA
        auto alloc_copy = [&](auto*& dptr, const auto& vec) -> bool {
            using T = typename std::remove_reference<decltype(vec)>::type::value_type;
            size_t n = std::max<size_t>(vec.size(), 1);
            if (!check_cuda(cudaMalloc(&dptr, n * sizeof(T)), "HypreModel::cudaMalloc", err)) return false;
            if (!vec.empty()) {
                if (!check_cuda(cudaMemcpy(dptr, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice),
                                "HypreModel::cudaMemcpy", err)) return false;
            }
            return true;
        };
        bool ok = alloc_copy(d_pt_to_inner, pt_to_inner)
            && alloc_copy(d_pt_kind, pt_kind)
            && alloc_copy(d_pt_fixed_val, pt_fixed_val)
            && alloc_copy(d_loc_act_fes, loc_act_fes)
            && alloc_copy(d_loc_act_inner, loc_act_inner)
            && alloc_copy(d_loc_act_pt, loc_act_pt)
            && alloc_copy(d_loc_act_packed, loc_act_packed)
            && alloc_copy(d_loc_qn_xi, loc_qn_xi)
            && alloc_copy(d_loc_qn_lam, loc_qn_lam)
            && alloc_copy(d_loc_ohm_xi, loc_ohm_xi)
            && alloc_copy(d_loc_amp_lam, loc_amp_lam)
            && alloc_copy(d_ohm_co, ohm_co)
            && alloc_copy(d_ohm_base_diag, ohm_base_diag)
            && alloc_copy(d_loc_bnd_packed, loc_bnd_packed)
            && alloc_copy(d_loc_bnd_pt, loc_bnd_pt)
            && alloc_copy(d_loc_bnd_rhs, loc_bnd_rhs)
            && alloc_copy(d_loc_tgt_packed, loc_tgt_packed)
            && alloc_copy(d_loc_tgt_pt, loc_tgt_pt)
            && alloc_copy(d_loc_tgt_inner, loc_tgt_inner)
            && alloc_copy(d_loc_tgt_lam, loc_tgt_lam);
        if (!ok) free_device();
        return ok;
#else
        err = "GPU model requested in CPU-only HYPRE build";
        return false;
#endif
    }
};

// Persistent HYPRE ParCSR matrix/vector/BoomerAMG/Krylov plan for (model_id, eq_kind, B).
struct HypreEquationPlan {
    int eq_kind = kEqQN;
    int B = 0;
    int loc_act = 0;
    int N_loc = 0;
    bool on_gpu = false;
    bool use_pcg = true;
    bool amg_ready = false;
    int diag_pp = 0;
    int offd_pp = 0;
    int solve_count_since_setup = 0;
    int baseline_iters = 0;

    HYPRE_IJMatrix ijA = nullptr;
    HYPRE_ParCSRMatrix parA = nullptr;
    HYPRE_IJVector ijB = nullptr;
    HYPRE_ParVector parB = nullptr;
    HYPRE_IJVector ijX = nullptr;
    HYPRE_ParVector parX = nullptr;
    HYPRE_IJVector ijR = nullptr;
    HYPRE_ParVector parR = nullptr;
    HYPRE_IJVector ijD = nullptr;
    HYPRE_ParVector parD = nullptr;

    HYPRE_Solver amg = nullptr;
    HYPRE_Solver krylov = nullptr;

    std::vector<int32_t> h_diag_pos;       // [loc_act * 5]
    std::vector<int32_t> h_offd_pos;       // [loc_act * 5]
    std::vector<int32_t> h_diag_pos_c;     // [loc_act]
#ifdef GENEJAX_HYPRE_CUDA
    int32_t* d_diag_pos = nullptr;
    int32_t* d_offd_pos = nullptr;
    int32_t* d_diag_pos_c = nullptr;
    double*  d_plane_buf = nullptr;        // [2 * B]
#endif

    ~HypreEquationPlan() { destroy(); }

    void destroy() {
        if (krylov) {
            if (use_pcg) HYPRE_ParCSRPCGDestroy(krylov);
            else HYPRE_ParCSRBiCGSTABDestroy(krylov);
            krylov = nullptr;
        }
        if (amg) { HYPRE_BoomerAMGDestroy(amg); amg = nullptr; }
        if (ijD) { HYPRE_IJVectorDestroy(ijD); ijD = nullptr; parD = nullptr; }
        if (ijR) { HYPRE_IJVectorDestroy(ijR); ijR = nullptr; parR = nullptr; }
        if (ijX) { HYPRE_IJVectorDestroy(ijX); ijX = nullptr; parX = nullptr; }
        if (ijB) { HYPRE_IJVectorDestroy(ijB); ijB = nullptr; parB = nullptr; }
        if (ijA) { HYPRE_IJMatrixDestroy(ijA); ijA = nullptr; parA = nullptr; }
#ifdef GENEJAX_HYPRE_CUDA
        if (d_diag_pos) { cudaFree(d_diag_pos); d_diag_pos = nullptr; }
        if (d_offd_pos) { cudaFree(d_offd_pos); d_offd_pos = nullptr; }
        if (d_diag_pos_c) { cudaFree(d_diag_pos_c); d_diag_pos_c = nullptr; }
        if (d_plane_buf) { cudaFree(d_plane_buf); d_plane_buf = nullptr; }
#endif
    }

    bool create_amg(const HypreOptions& opts, std::string& err) {
        if (amg) { HYPRE_BoomerAMGDestroy(amg); amg = nullptr; }
        if (!check_hypre(HYPRE_BoomerAMGCreate(&amg), "HYPRE_BoomerAMGCreate", err)) return false;
        HYPRE_BoomerAMGSetCoarsenType(amg, opts.coarsen_type);
        HYPRE_BoomerAMGSetInterpType(amg, opts.interp_type);
        HYPRE_BoomerAMGSetStrongThreshold(amg, opts.strong_threshold);
        HYPRE_BoomerAMGSetPMaxElmts(amg, 4);
        HYPRE_BoomerAMGSetKeepTranspose(amg, 1);
        HYPRE_BoomerAMGSetMaxCoarseSize(amg, opts.max_coarse_size);
        HYPRE_BoomerAMGSetMaxLevels(amg, 20);
        HYPRE_BoomerAMGSetCycleType(amg, 1);
        HYPRE_BoomerAMGSetTol(amg, 0.0);
        HYPRE_BoomerAMGSetMaxIter(amg, 1);
        HYPRE_BoomerAMGSetRelaxType(amg, opts.relax_type);
        if (opts.relax_type == 7 && opts.relax_weight > 0.0) {
            HYPRE_BoomerAMGSetRelaxWt(amg, opts.relax_weight);
        }
        HYPRE_BoomerAMGSetCycleNumSweeps(amg, opts.num_sweeps, 1);
        HYPRE_BoomerAMGSetCycleNumSweeps(amg, opts.num_sweeps, 2);
        HYPRE_BoomerAMGSetCycleRelaxType(amg, opts.relax_type, 1);
        HYPRE_BoomerAMGSetCycleRelaxType(amg, opts.relax_type, 2);
        HYPRE_BoomerAMGSetCycleRelaxType(amg, 18, 3);
        HYPRE_BoomerAMGSetCycleNumSweeps(amg, 4, 3);
        return true;
    }

    bool create_krylov(const HypreModel& m, const HypreOptions& opts, std::string& err) {
        if (krylov) {
            if (use_pcg) HYPRE_ParCSRPCGDestroy(krylov);
            else HYPRE_ParCSRBiCGSTABDestroy(krylov);
            krylov = nullptr;
        }
        if (use_pcg) {
            if (!check_hypre(HYPRE_ParCSRPCGCreate(m.comm, &krylov), "ParCSRPCGCreate", err)) return false;
            HYPRE_ParCSRPCGSetMaxIter(krylov, opts.maxiter);
            HYPRE_ParCSRPCGSetTol(krylov, opts.tol * opts.tol_safety_factor);
            HYPRE_ParCSRPCGSetAbsoluteTol(krylov, 0.0);
            HYPRE_ParCSRPCGSetTwoNorm(krylov, 1);
            HYPRE_ParCSRPCGSetPrecond(krylov, HYPRE_BoomerAMGSolve, hypre_noop_setup, amg);
        } else {
            if (!check_hypre(HYPRE_ParCSRBiCGSTABCreate(m.comm, &krylov), "ParCSRBiCGSTABCreate", err)) return false;
            HYPRE_ParCSRBiCGSTABSetMaxIter(krylov, opts.maxiter);
            HYPRE_ParCSRBiCGSTABSetTol(krylov, opts.tol * opts.tol_safety_factor);
            HYPRE_ParCSRBiCGSTABSetAbsoluteTol(krylov, 0.0);
            HYPRE_ParCSRBiCGSTABSetPrecond(krylov, HYPRE_BoomerAMGSolve, hypre_noop_setup, amg);
        }
        return true;
    }

    bool init(const HypreModel& m, int eq, int B_in, std::string& err) {
        eq_kind = eq;
        B = B_in;
        loc_act = m.hdr.loc_act;
        N_loc = B * loc_act;
        on_gpu = m.on_gpu;
        const HypreOptions& opts = m.hdr.opts;
        use_pcg = (opts.krylov_mode != kKrylovBiCGSTAB);

        HYPRE_BigInt ilower = (HYPRE_BigInt)B * m.prefix_act[m.hdr.rz_rank];
        HYPRE_BigInt iupper = (HYPRE_BigInt)B * m.prefix_act[m.hdr.rz_rank + 1] - 1;
        double two_h2_inv = 1.0 / (2.0 * m.hdr.spacing * m.hdr.spacing);

        std::vector<HYPRE_Int> ncols(N_loc);
        std::vector<HYPRE_BigInt> rows(N_loc), cols;
        std::vector<double> vals, zeros(N_loc, 0.0);
        cols.reserve((size_t)N_loc * 5);
        vals.reserve((size_t)N_loc * 5);

        for (int p = 0; p < B; ++p) {
            for (int la = 0; la < loc_act; ++la) {
                int row_i = p * loc_act + la;
                HYPRE_BigInt grow = ilower + row_i;
                rows[row_i] = grow;
                int dpos = (int)vals.size();
                cols.push_back(grow);
                vals.push_back(0.0);
                int cnt = 1;
                int ic = m.loc_act_fes[la * 5 + 4];
                double coc = (eq == kEqAmp || eq == kEqOhm) ? m.ohm_co[ic] : 1.0;
                double diag_sum = 0.0;
                for (int d = 0; d < 4; ++d) {
                    int nb = m.loc_act_fes[la * 5 + d];
                    double conb = (eq == kEqAmp || eq == kEqOhm) ? m.ohm_co[nb] : 1.0;
                    double w = (conb + coc) * two_h2_inv;
                    diag_sum += w;
                    if (m.pt_to_owner[nb] >= 0) {
                        cols.push_back(m.global_row_for(p, B, nb));
                        vals.push_back(-w);
                        ++cnt;
                    }
                }
                double xi = (eq == kEqAmp || eq == kEqOhm) ? m.loc_ohm_xi[la] : m.loc_qn_xi[la];
                double lam = (eq == kEqAmp) ? m.loc_amp_lam[la] : ((eq == kEqOhm) ? 0.0 : m.loc_qn_lam[la]);
                vals[dpos] = diag_sum + ((xi > 0.0) ? (lam / xi) : 0.0);
                ncols[row_i] = cnt;
            }
        }

        HYPRE_MemoryLocation mem = on_gpu ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST;
        if (!check_hypre(HYPRE_IJMatrixCreate(m.comm, ilower, iupper, ilower, iupper, &ijA), "IJMatrixCreate", err)) return false;
        if (!check_hypre(HYPRE_IJMatrixSetObjectType(ijA, HYPRE_PARCSR), "IJMatrixSetObjectType", err)) return false;
        if (!check_hypre(HYPRE_IJMatrixInitialize_v2(ijA, mem), "IJMatrixInitialize_v2", err)) return false;

        if (on_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
            HYPRE_Int* d_nc = nullptr;
            HYPRE_BigInt *d_r = nullptr, *d_c = nullptr;
            double *d_v = nullptr, *d_z = nullptr;
            auto cleanup_tmp = [&]() {
                if (d_nc) cudaFree(d_nc);
                if (d_r) cudaFree(d_r);
                if (d_c) cudaFree(d_c);
                if (d_v) cudaFree(d_v);
                if (d_z) cudaFree(d_z);
            };
            size_t nnz = std::max<size_t>(vals.size(), 1);
            size_t n1 = std::max<size_t>(N_loc, 1);
            bool alloc_ok = check_cuda(cudaMalloc(&d_nc, n1 * sizeof(HYPRE_Int)), "plan cudaMalloc d_nc", err)
                && check_cuda(cudaMalloc(&d_r, n1 * sizeof(HYPRE_BigInt)), "plan cudaMalloc d_r", err)
                && check_cuda(cudaMalloc(&d_c, nnz * sizeof(HYPRE_BigInt)), "plan cudaMalloc d_c", err)
                && check_cuda(cudaMalloc(&d_v, nnz * sizeof(double)), "plan cudaMalloc d_v", err)
                && check_cuda(cudaMalloc(&d_z, n1 * sizeof(double)), "plan cudaMalloc d_z", err);
            if (!alloc_ok) { cleanup_tmp(); return false; }
            if (N_loc > 0) {
                bool cp_ok = check_cuda(cudaMemcpy(d_nc, ncols.data(), N_loc * sizeof(HYPRE_Int), cudaMemcpyHostToDevice), "cudaMemcpy d_nc", err)
                    && check_cuda(cudaMemcpy(d_r, rows.data(), N_loc * sizeof(HYPRE_BigInt), cudaMemcpyHostToDevice), "cudaMemcpy d_r", err)
                    && check_cuda(cudaMemset(d_z, 0, N_loc * sizeof(double)), "cudaMemset d_z", err);
                if (!cp_ok) { cleanup_tmp(); return false; }
            }
            if (!vals.empty()) {
                bool cp_ok = check_cuda(cudaMemcpy(d_c, cols.data(), vals.size() * sizeof(HYPRE_BigInt), cudaMemcpyHostToDevice), "cudaMemcpy d_c", err)
                    && check_cuda(cudaMemcpy(d_v, vals.data(), vals.size() * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy d_v", err);
                if (!cp_ok) { cleanup_tmp(); return false; }
            }
            bool mat_ok = check_hypre(HYPRE_IJMatrixSetValues(ijA, N_loc, d_nc, d_r, d_c, d_v), "IJMatrixSetValues", err)
                && check_hypre(HYPRE_IJMatrixAssemble(ijA), "IJMatrixAssemble", err)
                && check_hypre(HYPRE_IJMatrixGetObject(ijA, reinterpret_cast<void**>(&parA)), "IJMatrixGetObject", err);
            auto make_vec = [&](HYPRE_IJVector& ijV, HYPRE_ParVector& parV) -> bool {
                return check_hypre(HYPRE_IJVectorCreate(m.comm, ilower, iupper, &ijV), "IJVectorCreate", err)
                    && check_hypre(HYPRE_IJVectorSetObjectType(ijV, HYPRE_PARCSR), "IJVectorSetObjectType", err)
                    && check_hypre(HYPRE_IJVectorInitialize_v2(ijV, HYPRE_MEMORY_DEVICE), "IJVectorInitialize_v2", err)
                    && check_hypre(HYPRE_IJVectorSetValues(ijV, N_loc, d_r, d_z), "IJVectorSetValues", err)
                    && check_hypre(HYPRE_IJVectorAssemble(ijV), "IJVectorAssemble", err)
                    && check_hypre(HYPRE_IJVectorGetObject(ijV, reinterpret_cast<void**>(&parV)), "IJVectorGetObject", err);
            };
            bool ok = mat_ok && make_vec(ijB, parB) && make_vec(ijX, parX) && make_vec(ijR, parR);
            cleanup_tmp();
            if (!ok) return false;
#else
            err = "GPU plan requested in CPU-only HYPRE build";
            return false;
#endif
        } else {
            if (!check_hypre(HYPRE_IJMatrixSetValues(ijA, N_loc, ncols.data(), rows.data(), cols.data(), vals.data()), "IJMatrixSetValues", err)) return false;
            if (!check_hypre(HYPRE_IJMatrixAssemble(ijA), "IJMatrixAssemble", err)) return false;
            if (!check_hypre(HYPRE_IJMatrixGetObject(ijA, reinterpret_cast<void**>(&parA)), "IJMatrixGetObject", err)) return false;

            auto make_vec = [&](HYPRE_IJVector& ijV, HYPRE_ParVector& parV) -> bool {
                return check_hypre(HYPRE_IJVectorCreate(m.comm, ilower, iupper, &ijV), "IJVectorCreate", err)
                    && check_hypre(HYPRE_IJVectorSetObjectType(ijV, HYPRE_PARCSR), "IJVectorSetObjectType", err)
                    && check_hypre(HYPRE_IJVectorInitialize_v2(ijV, HYPRE_MEMORY_HOST), "IJVectorInitialize_v2", err)
                    && check_hypre(HYPRE_IJVectorSetValues(ijV, N_loc, rows.data(), zeros.data()), "IJVectorSetValues", err)
                    && check_hypre(HYPRE_IJVectorAssemble(ijV), "IJVectorAssemble", err)
                    && check_hypre(HYPRE_IJVectorGetObject(ijV, reinterpret_cast<void**>(&parV)), "IJVectorGetObject", err);
            };
            if (!(make_vec(ijB, parB) && make_vec(ijX, parX) && make_vec(ijR, parR))) return false;
        }

        // Extract per-plane CSR scatter positions from assembled parA->diag and parA->offd.
        auto* a = reinterpret_cast<hypre_ParCSRMatrix*>(parA);
        auto* diag = hypre_ParCSRMatrixDiag(a);
        auto* offd = hypre_ParCSRMatrixOffd(a);
        int diag_nnz = hypre_CSRMatrixNumNonzeros(diag);
        int offd_nnz = hypre_CSRMatrixNumNonzeros(offd);
        int offd_ncols = hypre_CSRMatrixNumCols(offd);

        std::vector<HYPRE_Int> diag_i(N_loc + 1), diag_j(diag_nnz), offd_i(N_loc + 1), offd_j(offd_nnz);
        std::vector<HYPRE_BigInt> col_map_offd(offd_ncols);
        if (on_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
            sync_hypre_stream();
            if (!check_cuda(cudaMemcpy(diag_i.data(), hypre_CSRMatrixI(diag), (N_loc + 1) * sizeof(HYPRE_Int), cudaMemcpyDeviceToHost), "copy diag_i", err)) return false;
            if (diag_nnz > 0 && !check_cuda(cudaMemcpy(diag_j.data(), hypre_CSRMatrixJ(diag), diag_nnz * sizeof(HYPRE_Int), cudaMemcpyDeviceToHost), "copy diag_j", err)) return false;
            if (!check_cuda(cudaMemcpy(offd_i.data(), hypre_CSRMatrixI(offd), (N_loc + 1) * sizeof(HYPRE_Int), cudaMemcpyDeviceToHost), "copy offd_i", err)) return false;
            if (offd_nnz > 0 && !check_cuda(cudaMemcpy(offd_j.data(), hypre_CSRMatrixJ(offd), offd_nnz * sizeof(HYPRE_Int), cudaMemcpyDeviceToHost), "copy offd_j", err)) return false;
#endif
        } else {
            std::memcpy(diag_i.data(), hypre_CSRMatrixI(diag), (N_loc + 1) * sizeof(HYPRE_Int));
            if (diag_nnz > 0) std::memcpy(diag_j.data(), hypre_CSRMatrixJ(diag), diag_nnz * sizeof(HYPRE_Int));
            std::memcpy(offd_i.data(), hypre_CSRMatrixI(offd), (N_loc + 1) * sizeof(HYPRE_Int));
            if (offd_nnz > 0) std::memcpy(offd_j.data(), hypre_CSRMatrixJ(offd), offd_nnz * sizeof(HYPRE_Int));
        }
        if (offd_ncols > 0) {
            std::memcpy(col_map_offd.data(), hypre_ParCSRMatrixColMapOffd(a), offd_ncols * sizeof(HYPRE_BigInt));
        }

        diag_pp = (loc_act > 0) ? (int)diag_i[loc_act] : 0;
        offd_pp = (loc_act > 0) ? (int)offd_i[loc_act] : 0;

        h_diag_pos.assign((size_t)loc_act * 5, -1);
        h_offd_pos.assign((size_t)loc_act * 5, -1);
        h_diag_pos_c.assign(loc_act, -1);

        for (int la = 0; la < loc_act; ++la) {
            auto find_col = [&](HYPRE_BigInt gcol, int& out_d, int& out_o) {
                out_d = -1; out_o = -1;
                if (gcol >= ilower && gcol <= iupper) {
                    HYPRE_Int lcol = (HYPRE_Int)(gcol - ilower);
                    for (int e = diag_i[la]; e < diag_i[la + 1]; ++e) {
                        if (diag_j[e] == lcol) { out_d = e; return; }
                    }
                } else {
                    for (int e = offd_i[la]; e < offd_i[la + 1]; ++e) {
                        if (col_map_offd[offd_j[e]] == gcol) { out_o = e; return; }
                    }
                }
            };
            int od = -1, oo = -1;
            find_col(ilower + la, od, oo);
            h_diag_pos[la * 5 + 4] = od;
            h_offd_pos[la * 5 + 4] = oo;
            h_diag_pos_c[la] = od;
            for (int d = 0; d < 4; ++d) {
                int nb = m.loc_act_fes[la * 5 + d];
                if (m.pt_to_owner[nb] >= 0) {
                    find_col(m.global_row_for(0, B, nb), od, oo);
                    h_diag_pos[la * 5 + d] = od;
                    h_offd_pos[la * 5 + d] = oo;
                }
            }
        }

#ifdef GENEJAX_HYPRE_CUDA
        if (on_gpu) {
            size_t n5 = std::max<size_t>((size_t)loc_act * 5, 1);
            size_t n1 = std::max<size_t>(loc_act, 1);
            if (!check_cuda(cudaMalloc(&d_diag_pos, n5 * sizeof(int32_t)), "cudaMalloc d_diag_pos", err)) return false;
            if (!check_cuda(cudaMalloc(&d_offd_pos, n5 * sizeof(int32_t)), "cudaMalloc d_offd_pos", err)) return false;
            if (!check_cuda(cudaMalloc(&d_diag_pos_c, n1 * sizeof(int32_t)), "cudaMalloc d_diag_pos_c", err)) return false;
            if (!check_cuda(cudaMalloc(&d_plane_buf, (size_t)2 * B * sizeof(double)), "cudaMalloc d_plane_buf", err)) return false;
            if (loc_act > 0) {
                if (!check_cuda(cudaMemcpy(d_diag_pos, h_diag_pos.data(), (size_t)loc_act * 5 * sizeof(int32_t), cudaMemcpyHostToDevice), "copy d_diag_pos", err)) return false;
                if (!check_cuda(cudaMemcpy(d_offd_pos, h_offd_pos.data(), (size_t)loc_act * 5 * sizeof(int32_t), cudaMemcpyHostToDevice), "copy d_offd_pos", err)) return false;
                if (!check_cuda(cudaMemcpy(d_diag_pos_c, h_diag_pos_c.data(), loc_act * sizeof(int32_t), cudaMemcpyHostToDevice), "copy d_diag_pos_c", err)) return false;
            }
        }
#endif

        if (!create_amg(opts, err)) return false;
        if (!create_krylov(m, opts, err)) return false;

        if (eq == kEqAmp) {
            if (!check_hypre(HYPRE_BoomerAMGSetup(amg, parA, parB, parX), "Ampere BoomerAMGSetup", err)) return false;
            HYPRE_Int he = use_pcg
                ? HYPRE_ParCSRPCGSetup(krylov, parA, parB, parX)
                : HYPRE_ParCSRBiCGSTABSetup(krylov, parA, parB, parX);
            if (!check_hypre(he, "Ampere KrylovSetup", err)) return false;
            amg_ready = true;
            solve_count_since_setup = 0;
        }
        return true;
    }

    bool rebuild_amg(const HypreModel& m, std::string& err) {
        const HypreOptions& opts = m.hdr.opts;
        if (!create_amg(opts, err)) return false;
        if (use_pcg) {
            HYPRE_ParCSRPCGSetPrecond(krylov, HYPRE_BoomerAMGSolve, hypre_noop_setup, amg);
        } else {
            HYPRE_ParCSRBiCGSTABSetPrecond(krylov, HYPRE_BoomerAMGSolve, hypre_noop_setup, amg);
        }
        if (!check_hypre(HYPRE_BoomerAMGSetup(amg, parA, parB, parX), "BoomerAMGSetup", err)) return false;
        if (!amg_ready) {
            HYPRE_Int he = use_pcg
                ? HYPRE_ParCSRPCGSetup(krylov, parA, parB, parX)
                : HYPRE_ParCSRBiCGSTABSetup(krylov, parA, parB, parX);
            if (!check_hypre(he, "KrylovSetup", err)) return false;
        }
        amg_ready = true;
        solve_count_since_setup = 0;
        return true;
    }

    bool ensure_delta_vec(const HypreModel& m, std::string& err) {
        if (ijD != nullptr) return true;
        HYPRE_BigInt ilower = (HYPRE_BigInt)B * m.prefix_act[m.hdr.rz_rank];
        HYPRE_BigInt iupper = (HYPRE_BigInt)B * m.prefix_act[m.hdr.rz_rank + 1] - 1;
        return check_hypre(HYPRE_IJVectorCreate(m.comm, ilower, iupper, &ijD), "IJVectorCreate(D)", err)
            && check_hypre(HYPRE_IJVectorSetObjectType(ijD, HYPRE_PARCSR), "IJVectorSetObjectType(D)", err)
            && check_hypre(HYPRE_IJVectorInitialize_v2(ijD, on_gpu ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST), "IJVectorInitialize_v2(D)", err)
            && check_hypre(HYPRE_IJVectorAssemble(ijD), "IJVectorAssemble(D)", err)
            && check_hypre(HYPRE_IJVectorGetObject(ijD, reinterpret_cast<void**>(&parD)), "IJVectorGetObject(D)", err);
    }

    void run_krylov(HYPRE_ParVector rhs_vec, HYPRE_ParVector sol_vec, double rel_tol, int& iters_out) {
        HYPRE_Int it = 0;
        HYPRE_Int he = 0;
        if (use_pcg) {
            HYPRE_ParCSRPCGSetTol(krylov, rel_tol);
            he = HYPRE_ParCSRPCGSolve(krylov, parA, rhs_vec, sol_vec);
            HYPRE_ParCSRPCGGetNumIterations(krylov, &it);
        } else {
            HYPRE_ParCSRBiCGSTABSetTol(krylov, rel_tol);
            he = HYPRE_ParCSRBiCGSTABSolve(krylov, parA, rhs_vec, sol_vec);
            HYPRE_ParCSRBiCGSTABGetNumIterations(krylov, &it);
        }
        if (he == HYPRE_ERROR_CONV) HYPRE_ClearAllErrors();
        iters_out = (int)it;
    }

    // Unified GPU / CPU solve pipeline sharing MPI collectives, zero-RHS detection,
    // AMG reuse & drift refresh, residual-correction polish, and unscaled diagnostics.
    bool solve(
        const HypreModel& m,
        const double* co_or_null,
        const double* xi_or_null,
        const double* lam_or_null,
        const double* rhs_global,
        const double* guess_packed,
        double* out_packed,
        double diag_out[3],
        std::string& err)
    {
        const HypreOptions& opts = m.hdr.opts;
        const int n_pts = m.hdr.n_pts;
        const int width = m.hdr.width;
        const int n_inner = m.hdr.n_inner;
        const double two_h2_inv = 1.0 / (2.0 * m.hdr.spacing * m.hdr.spacing);

        // 1. Zero packed output and fill local boundary & target entries.
        // 2. Compute exact per-plane unscaled RHS norms ||rhs_inner||_2^2.
        std::vector<double> h_rhs2(B, 0.0), g_rhs2(B, 0.0);
        if (on_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
            cudaStream_t hstream = nullptr;
            cudaMemsetAsync(out_packed, 0, (size_t)B * width * sizeof(double), hstream);
            int max_fixed = std::max(B * m.hdr.loc_bnd_cnt, B * m.hdr.loc_tgt_cnt);
            if (max_fixed > 0) {
                int blk = 256, grd = (max_fixed + blk - 1) / blk;
                k_fill_fixed_outputs<<<grd, blk, 0, hstream>>>(
                    B, width, n_pts, eq_kind,
                    m.hdr.loc_bnd_cnt, m.hdr.loc_tgt_cnt,
                    m.d_loc_bnd_packed, m.d_loc_bnd_pt, m.d_loc_bnd_rhs,
                    m.d_loc_tgt_packed, m.d_loc_tgt_pt, m.d_loc_tgt_lam,
                    rhs_global, lam_or_null, m.d_loc_tgt_inner, n_inner, out_packed);
            }
            k_plane_rhs_norm2<<<B, 256, 0, hstream>>>(
                B, loc_act, m.hdr.loc_tgt_cnt, n_pts,
                m.d_loc_act_pt, m.d_loc_tgt_pt, rhs_global, d_plane_buf);
            if (!check_cuda(cudaMemcpyAsync(h_rhs2.data(), d_plane_buf, B * sizeof(double), cudaMemcpyDeviceToHost, hstream),
                            "copy rhs2", err)) return false;
            if (!check_cuda(cudaStreamSynchronize(hstream), "sync rhs2", err)) return false;
#endif
        } else {
            std::memset(out_packed, 0, (size_t)B * width * sizeof(double));
            for (int p = 0; p < B; ++p) {
                for (int j = 0; j < m.hdr.loc_bnd_cnt; ++j) {
                    double bv = (eq_kind == kEqGeneral)
                        ? rhs_global[(size_t)p * n_pts + m.loc_bnd_pt[j]]
                        : m.loc_bnd_rhs[j];
                    out_packed[(size_t)p * width + m.loc_bnd_packed[j]] = bv;
                }
                for (int j = 0; j < m.hdr.loc_tgt_cnt; ++j) {
                    int pt = m.loc_tgt_pt[j];
                    double lam = m.loc_tgt_lam[j];
                    if (eq_kind == kEqOhm && lam_or_null) lam = lam_or_null[(size_t)p * n_pts + pt];
                    else if (eq_kind == kEqGeneral && lam_or_null) lam = lam_or_null[(size_t)p * n_inner + m.loc_tgt_inner[j]];
                    double rv = rhs_global[(size_t)p * n_pts + pt];
                    out_packed[(size_t)p * width + m.loc_tgt_packed[j]] = (lam != 0.0) ? (rv / lam) : 0.0;
                }
                double s = 0.0;
                for (int la = 0; la < loc_act; ++la) {
                    double v = rhs_global[(size_t)p * n_pts + m.loc_act_pt[la]];
                    s += v * v;
                }
                for (int j = 0; j < m.hdr.loc_tgt_cnt; ++j) {
                    double v = rhs_global[(size_t)p * n_pts + m.loc_tgt_pt[j]];
                    s += v * v;
                }
                h_rhs2[p] = s;
            }
        }

        if (m.hdr.rz_size > 1) {
            MPI_Allreduce(h_rhs2.data(), g_rhs2.data(), B, MPI_DOUBLE, MPI_SUM, m.comm);
        } else {
            g_rhs2 = h_rhs2;
        }
        double max_rhs_norm = 0.0;
        for (int p = 0; p < B; ++p) max_rhs_norm = std::max(max_rhs_norm, std::sqrt(g_rhs2[p]));

        // Zero-RHS fast path (must agree identically across all RZ ranks!).
        bool has_nonzero_bnd = (eq_kind == kEqGeneral);
        if (!has_nonzero_bnd) {
            for (double bv : m.loc_bnd_rhs) {
                if (bv != 0.0) { has_nonzero_bnd = true; break; }
            }
            if (m.hdr.rz_size > 1) {
                int lflag = has_nonzero_bnd ? 1 : 0, gflag = 0;
                MPI_Allreduce(&lflag, &gflag, 1, MPI_INT, MPI_MAX, m.comm);
                has_nonzero_bnd = (gflag != 0);
            }
        }
        if (max_rhs_norm <= opts.atol && !has_nonzero_bnd) {
            diag_out[0] = diag_out[1] = diag_out[2] = 0.0;
            return true;
        }

        // 3. Assemble dynamic CSR values + symmetrized RHS + initial guess.
        auto* a = reinterpret_cast<hypre_ParCSRMatrix*>(parA);
        double* diag_data = hypre_CSRMatrixData(hypre_ParCSRMatrixDiag(a));
        double* offd_data = hypre_CSRMatrixData(hypre_ParCSRMatrixOffd(a));
        double* parB_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parB)));
        double* parX_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parX)));
        double* parR_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parR)));

        if (on_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
            cudaStream_t hstream = nullptr;
            if (N_loc > 0) {
                int blk = 256, grd = (N_loc + blk - 1) / blk;
                if (eq_kind == kEqQN) {
                    k_assemble_qn_or_general<<<grd, blk, 0, hstream>>>(
                        B, loc_act, n_pts, n_inner, width, kEqQN, two_h2_inv, diag_pp, offd_pp,
                        m.d_loc_act_fes, m.d_loc_act_packed, m.d_loc_act_inner,
                        d_diag_pos, d_offd_pos, m.d_pt_kind, m.d_pt_fixed_val, m.d_pt_to_inner,
                        m.d_loc_qn_xi, m.d_loc_qn_lam, co_or_null, rhs_global, guess_packed,
                        diag_data, offd_data, parB_data, parX_data);
                } else if (eq_kind == kEqAmp) {
                    k_assemble_amp_rhs<<<grd, blk, 0, hstream>>>(
                        B, loc_act, n_pts, width, two_h2_inv,
                        m.d_loc_act_fes, m.d_loc_act_packed, m.d_pt_kind, m.d_pt_fixed_val,
                        m.d_ohm_co, m.d_loc_ohm_xi, rhs_global, guess_packed, parB_data, parX_data);
                } else if (eq_kind == kEqOhm) {
                    k_assemble_ohm_diag_rhs<<<grd, blk, 0, hstream>>>(
                        B, loc_act, n_pts, width, two_h2_inv, diag_pp,
                        m.d_loc_act_fes, m.d_loc_act_packed, d_diag_pos_c,
                        m.d_pt_kind, m.d_pt_fixed_val, m.d_ohm_co, m.d_loc_ohm_xi, m.d_ohm_base_diag,
                        lam_or_null, rhs_global, guess_packed, diag_data, parB_data, parX_data);
                } else {
                    k_assemble_qn_or_general<<<grd, blk, 0, hstream>>>(
                        B, loc_act, n_pts, n_inner, width, kEqGeneral, two_h2_inv, diag_pp, offd_pp,
                        m.d_loc_act_fes, m.d_loc_act_packed, m.d_loc_act_inner,
                        d_diag_pos, d_offd_pos, m.d_pt_kind, m.d_pt_fixed_val, m.d_pt_to_inner,
                        xi_or_null, lam_or_null, co_or_null, rhs_global, guess_packed,
                        diag_data, offd_data, parB_data, parX_data);
                }
            }
            if (eq_kind != kEqAmp) invalidate_parcsr_numeric_cache(parA);
            if (!check_cuda(cudaStreamSynchronize(hstream), "sync assemble", err)) return false;
#endif
        } else {
            assemble_cpu(m, co_or_null, xi_or_null, lam_or_null, rhs_global, guess_packed,
                         two_h2_inv, diag_data, offd_data, parB_data, parX_data);
            if (eq_kind != kEqAmp) invalidate_parcsr_numeric_cache(parA);
        }

        // 4. Adaptive BoomerAMG setup / reuse.
        bool need_setup = !amg_ready || (
            eq_kind != kEqAmp && (opts.amg_reuse_max_steps == 0 || solve_count_since_setup >= opts.amg_reuse_max_steps));
        if (need_setup && !rebuild_amg(m, err)) return false;

        // 5. Primary Krylov solve.
        int total_iters = 0, iters = 0;
        run_krylov(parB, parX, opts.tol * opts.tol_safety_factor, iters);
        total_iters += iters;
        if (need_setup || baseline_iters == 0) baseline_iters = std::max(iters, 1);
        solve_count_since_setup++;

        // 6. Compute exact unscaled per-plane residual via parR = parB - parA * parX.
        auto compute_unscaled_norms = [&](double& max_abs, double& max_rel, bool& all_ok) -> bool {
            std::vector<double> h_res2(B, 0.0), g_res2(B, 0.0);
            if (on_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
                cudaStream_t hstream = nullptr;
                sync_hypre_stream();
                if (N_loc > 0) {
                    if (!check_cuda(cudaMemcpyAsync(parR_data, parB_data, N_loc * sizeof(double),
                                                    cudaMemcpyDeviceToDevice, hstream), "copy parR", err)) return false;
                }
                if (!check_cuda(cudaStreamSynchronize(hstream), "sync parR", err)) return false;
                HYPRE_ParCSRMatrixMatvec(-1.0, parA, parX, 1.0, parR);
                sync_hypre_stream();
                const double* xi_ptr = (eq_kind == kEqGeneral)
                    ? xi_or_null
                    : ((eq_kind == kEqQN) ? m.d_loc_qn_xi : m.d_loc_ohm_xi);
                k_plane_unscaled_res2<<<B, 256, 0, hstream>>>(
                    B, loc_act, eq_kind, m.d_loc_act_inner, xi_ptr, parR_data, d_plane_buf + B);
                if (!check_cuda(cudaMemcpyAsync(h_res2.data(), d_plane_buf + B, B * sizeof(double),
                                                cudaMemcpyDeviceToHost, hstream), "copy res2", err)) return false;
                if (!check_cuda(cudaStreamSynchronize(hstream), "sync res2", err)) return false;
#endif
            } else {
                if (N_loc > 0) std::memcpy(parR_data, parB_data, N_loc * sizeof(double));
                HYPRE_ParCSRMatrixMatvec(-1.0, parA, parX, 1.0, parR);
                for (int p = 0; p < B; ++p) {
                    double s = 0.0;
                    for (int la = 0; la < loc_act; ++la) {
                        double xi = (eq_kind == kEqGeneral)
                            ? xi_or_null[m.loc_act_inner[la]]
                            : ((eq_kind == kEqQN) ? m.loc_qn_xi[la] : m.loc_ohm_xi[la]);
                        double ru = parR_data[p * loc_act + la] * xi;
                        s += ru * ru;
                    }
                    h_res2[p] = s;
                }
            }
            if (m.hdr.rz_size > 1) {
                MPI_Allreduce(h_res2.data(), g_res2.data(), B, MPI_DOUBLE, MPI_SUM, m.comm);
            } else {
                g_res2 = h_res2;
            }
            max_abs = 0.0;
            max_rel = 0.0;
            all_ok = true;
            for (int p = 0; p < B; ++p) {
                double rn = std::sqrt(g_res2[p]);
                double bn = std::sqrt(g_rhs2[p]);
                double rr = (bn <= opts.atol && rn <= opts.atol) ? 0.0 : (rn / std::max(bn, 1.0e-300));
                max_abs = std::max(max_abs, rn);
                max_rel = std::max(max_rel, rr);
                if (rn > std::max(opts.tol * bn, opts.atol)) all_ok = false;
            }
            return true;
        };

        double max_abs = 0.0, max_rel = 0.0;
        bool all_ok = true;
        if (!compute_unscaled_norms(max_abs, max_rel, all_ok)) return false;

        // 7. Guaranteed-convergence residual-correction polish (up to 2 sweeps).
        for (int polish = 0; !all_ok && polish < 2; ++polish) {
            bool amg_stalled = (iters >= opts.maxiter) || (max_rel > 1.0e-5) || (polish > 0);
            if (eq_kind != kEqAmp && !need_setup && amg_stalled) {
                if (!rebuild_amg(m, err)) return false;
                need_setup = true;
            }
            if (!ensure_delta_vec(m, err)) return false;
            double* parD_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parD)));
            if (on_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
                cudaStream_t hstream = nullptr;
                if (N_loc > 0) cudaMemsetAsync(parD_data, 0, N_loc * sizeof(double), hstream);
                if (!check_cuda(cudaStreamSynchronize(hstream), "sync delta zero", err)) return false;
#endif
            } else if (N_loc > 0) {
                std::memset(parD_data, 0, N_loc * sizeof(double));
            }
            double polish_tol = std::min(0.25, std::max(1.0e-14, (opts.tol * 0.25) / std::max(max_rel, 1.0e-30)));
            int p_it = 0;
            run_krylov(parR, parD, polish_tol, p_it);
            total_iters += p_it;
            if (on_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
                sync_hypre_stream();
                if (N_loc > 0) {
                    int blk = 256, grd = (N_loc + blk - 1) / blk;
                    k_axpy_double<<<grd, blk>>>(N_loc, 1.0, parD_data, parX_data);
                }
#endif
            } else {
                for (int i = 0; i < N_loc; ++i) parX_data[i] += parD_data[i];
            }
            if (!compute_unscaled_norms(max_abs, max_rel, all_ok)) return false;
        }

        // 8. Schedule AMG refresh next step if iteration count drifted upward.
        if (eq_kind != kEqAmp && !need_setup && opts.amg_reuse_max_steps > 0) {
            int thresh = std::max((int)std::ceil(baseline_iters * opts.amg_refresh_iter_ratio), baseline_iters + 6);
            if (iters > thresh) solve_count_since_setup = opts.amg_reuse_max_steps;
        }

        // 9. Scatter solved active rows into packed output array.
        if (on_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
            cudaStream_t hstream = nullptr;
            if (N_loc > 0) {
                int blk = 256, grd = (N_loc + blk - 1) / blk;
                k_scatter_act_solution<<<grd, blk, 0, hstream>>>(
                    B, loc_act, width, m.d_loc_act_packed, parX_data, out_packed);
            }
            if (!check_cuda(cudaStreamSynchronize(hstream), "sync scatter", err)) return false;
#endif
        } else {
            for (int p = 0; p < B; ++p) {
                for (int la = 0; la < loc_act; ++la) {
                    out_packed[(size_t)p * width + m.loc_act_packed[la]] = parX_data[p * loc_act + la];
                }
            }
        }

        diag_out[0] = max_abs;
        diag_out[1] = max_rel;
        diag_out[2] = (double)total_iters;
        return true;
    }

private:
    void assemble_cpu(
        const HypreModel& m,
        const double* co_or_null,
        const double* xi_or_null,
        const double* lam_or_null,
        const double* rhs_global,
        const double* guess_packed,
        double two_h2_inv,
        double* diag_data,
        double* offd_data,
        double* parB_data,
        double* parX_data) const
    {
        const int n_pts = m.hdr.n_pts;
        const int width = m.hdr.width;
        const int n_inner = m.hdr.n_inner;

        auto host_fixed = [&](int nb, int p) -> double {
            int8_t knd = m.pt_kind[nb];
            if (knd == 2) return (eq_kind == kEqGeneral) ? rhs_global[(size_t)p * n_pts + nb] : m.pt_fixed_val[nb];
            if (knd == 3) {
                double lam = m.pt_fixed_val[nb];
                if (eq_kind == kEqOhm && lam_or_null) lam = lam_or_null[(size_t)p * n_pts + nb];
                else if (eq_kind == kEqGeneral && lam_or_null) {
                    int k = m.pt_to_inner[nb];
                    lam = (k >= 0) ? lam_or_null[(size_t)p * n_inner + k] : 1.0;
                }
                double rv = rhs_global[(size_t)p * n_pts + nb];
                return (lam != 0.0) ? (rv / lam) : 0.0;
            }
            return 0.0;
        };

        for (int p = 0; p < B; ++p) {
            const double* co = (eq_kind == kEqQN || eq_kind == kEqGeneral)
                ? (co_or_null + (size_t)p * n_pts)
                : m.ohm_co.data();
            const double* rhs = rhs_global + (size_t)p * n_pts;
            for (int la = 0; la < loc_act; ++la) {
                int ic = m.loc_act_fes[la * 5 + 4];
                double coc = co[ic];
                double xi = (eq_kind == kEqGeneral)
                    ? xi_or_null[m.loc_act_inner[la]]
                    : ((eq_kind == kEqQN) ? m.loc_qn_xi[la] : m.loc_ohm_xi[la]);
                double b_val = rhs[ic] / xi;
                if (eq_kind == kEqQN || eq_kind == kEqGeneral) {
                    double diag_sum = 0.0;
                    for (int d = 0; d < 4; ++d) {
                        int nb = m.loc_act_fes[la * 5 + d];
                        double w = (co[nb] + coc) * two_h2_inv;
                        diag_sum += w;
                        int dp = h_diag_pos[la * 5 + d];
                        int op = h_offd_pos[la * 5 + d];
                        if (dp >= 0) diag_data[(size_t)p * diag_pp + dp] = -w;
                        else if (op >= 0) offd_data[(size_t)p * offd_pp + op] = -w;
                        else b_val += w * host_fixed(nb, p);
                    }
                    double lam = (eq_kind == kEqGeneral)
                        ? lam_or_null[(size_t)p * n_inner + m.loc_act_inner[la]]
                        : m.loc_qn_lam[la];
                    diag_data[(size_t)p * diag_pp + h_diag_pos_c[la]] = diag_sum + lam / xi;
                } else {
                    if (eq_kind == kEqOhm) {
                        double lam = lam_or_null[(size_t)p * n_pts + ic];
                        diag_data[(size_t)p * diag_pp + h_diag_pos_c[la]] = m.ohm_base_diag[la] + lam / xi;
                    }
                    for (int d = 0; d < 4; ++d) {
                        int nb = m.loc_act_fes[la * 5 + d];
                        if (m.pt_kind[nb] != 1) {
                            double w = (co[nb] + coc) * two_h2_inv;
                            b_val += w * host_fixed(nb, p);
                        }
                    }
                }
                parB_data[p * loc_act + la] = b_val;
                parX_data[p * loc_act + la] = guess_packed[(size_t)p * width + m.loc_act_packed[la]];
            }
        }
    }
};

// Deserialization helper for model registration blob (shared by direct & IPC worker paths).
static inline bool unpack_model_blob(
    const uint8_t* blob,
    size_t blob_bytes,
    bool on_gpu,
    MPI_Comm world_comm,
    HypreModel& out,
    std::string& err)
{
    size_t off = 0;
    auto read_bytes = [&](void* dst, size_t nbytes) -> bool {
        if (off + nbytes > blob_bytes) { err = "Truncated model registration blob"; return false; }
        if (nbytes > 0) std::memcpy(dst, blob + off, nbytes);
        off += nbytes;
        return true;
    };
    auto read_vec = [&](auto& v, size_t count) -> bool {
        using T = typename std::remove_reference<decltype(v)>::type::value_type;
        v.resize(count);
        return read_bytes(v.data(), count * sizeof(T));
    };

    if (!read_bytes(&out.hdr, sizeof(ModelRegHeader))) return false;
    if (out.hdr.magic != kModelBlobMagic || out.hdr.version != kModelBlobVersion) {
        err = "HYPRE model blob ABI magic/version mismatch";
        return false;
    }
    out.on_gpu = on_gpu;
    const auto& h = out.hdr;
    if (!read_vec(out.prefix_act, (size_t)h.rz_size + 1)) return false;
    if (!read_vec(out.pt_to_owner, h.n_pts)) return false;
    if (!read_vec(out.pt_to_loc_act, h.n_pts)) return false;
    if (!read_vec(out.pt_to_inner, h.n_pts)) return false;
    if (!read_vec(out.pt_kind, h.n_pts)) return false;
    if (!read_vec(out.pt_fixed_val, h.n_pts)) return false;

    if (!read_vec(out.loc_act_fes, (size_t)h.loc_act * 5)) return false;
    if (!read_vec(out.loc_act_inner, h.loc_act)) return false;
    if (!read_vec(out.loc_act_pt, h.loc_act)) return false;
    if (!read_vec(out.loc_act_packed, h.loc_act)) return false;
    if (!read_vec(out.loc_qn_xi, h.loc_act)) return false;
    if (!read_vec(out.loc_qn_lam, h.loc_act)) return false;
    if (!read_vec(out.loc_ohm_xi, h.loc_act)) return false;
    if (!read_vec(out.loc_amp_lam, h.loc_act)) return false;
    if (!read_vec(out.ohm_co, h.n_pts)) return false;
    if (!read_vec(out.ohm_base_diag, h.loc_act)) return false;

    if (!read_vec(out.loc_bnd_packed, h.loc_bnd_cnt)) return false;
    if (!read_vec(out.loc_bnd_pt, h.loc_bnd_cnt)) return false;
    if (!read_vec(out.loc_bnd_rhs, h.loc_bnd_cnt)) return false;
    if (!read_vec(out.loc_tgt_packed, h.loc_tgt_cnt)) return false;
    if (!read_vec(out.loc_tgt_pt, h.loc_tgt_cnt)) return false;
    if (!read_vec(out.loc_tgt_inner, h.loc_tgt_cnt)) return false;
    if (!read_vec(out.loc_tgt_lam, h.loc_tgt_cnt)) return false;

    if (h.rz_size > 1 && world_comm != MPI_COMM_NULL) {
        int color = (h.rz_color >= 0) ? h.rz_color : MPI_UNDEFINED;
        int rc = MPI_Comm_split(world_comm, color, h.rz_rank, &out.comm);
        if (rc != MPI_SUCCESS) { err = "MPI_Comm_split failed"; return false; }
        out.owns_comm = (out.comm != MPI_COMM_NULL);
    } else {
        out.comm = MPI_COMM_SELF;
        out.owns_comm = false;
    }

    if (on_gpu && !out.upload_to_device(err)) return false;
    return true;
}

// Per-process engine owning registered models and cached equation plans.
class LocalHypreEngine {
public:
    bool initialized = false;
    bool on_gpu = false;
    bool we_inited_mpi = false;
    int bound_device = -1;
    MPI_Comm world_comm = MPI_COMM_SELF;

    std::unordered_map<int64_t, std::unique_ptr<HypreModel>> models;
    // Key: (model_id << 24) | (eq_kind << 16) | B
    std::unordered_map<uint64_t, std::unique_ptr<HypreEquationPlan>> plans;

    static uint64_t plan_key(int64_t model_id, int eq_kind, int B) {
        return ((uint64_t)model_id << 24) | ((uint64_t)(eq_kind & 0xFF) << 16) | (uint64_t)(B & 0xFFFF);
    }

    bool ensure_hypre_init(
        bool use_gpu, int device_id, int gpu_aware_mpi, int umpire_pool_mb, MPI_Comm wcomm, std::string& err)
    {
        if (initialized) return true;
        on_gpu = use_gpu;
        bound_device = device_id;
        world_comm = wcomm;

        int mpi_inited = 0;
        MPI_Initialized(&mpi_inited);
        if (!mpi_inited) {
            int provided = 0;
            MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
            we_inited_mpi = true;
        }
        if (use_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
            if (device_id >= 0 && !check_cuda(cudaSetDevice(device_id), "cudaSetDevice", err)) return false;
            if (!HYPRE_Initialized()) HYPRE_Initialize();
            HYPRE_SetUmpireDevicePoolSize((size_t)umpire_pool_mb * 1024ULL * 1024ULL);
            HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE);
            HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE);
            HYPRE_SetGpuAwareMPI(gpu_aware_mpi);
            HYPRE_DeviceInitialize();
            HYPRE_SetSpMVUseVendor(0);
            HYPRE_SetSpGemmUseVendor(0);
#else
            err = "GPU HYPRE requested in CPU-only build";
            return false;
#endif
        } else {
            if (!HYPRE_Initialized()) HYPRE_Initialize();
            HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST);
            HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST);
        }
        initialized = true;
        return true;
    }

    bool register_model(const uint8_t* blob, size_t blob_bytes, std::string& err) {
        auto m = std::make_unique<HypreModel>();
        if (!unpack_model_blob(blob, blob_bytes, on_gpu, world_comm, *m, err)) return false;
        int64_t mid = m->hdr.model_id;
        unregister_model(mid);
        models[mid] = std::move(m);
        return true;
    }

    void unregister_model(int64_t model_id) {
        for (auto it = plans.begin(); it != plans.end(); ) {
            if ((int64_t)(it->first >> 24) == model_id) it = plans.erase(it);
            else ++it;
        }
        models.erase(model_id);
    }

    size_t model_count() const { return models.size(); }

    HypreEquationPlan* get_or_create_plan(const HypreModel& m, int eq_kind, int B, std::string& err) {
        uint64_t key = plan_key(m.hdr.model_id, eq_kind, B);
        auto it = plans.find(key);
        if (it != plans.end()) return it->second.get();
        auto p = std::make_unique<HypreEquationPlan>();
        if (!p->init(m, eq_kind, B, err)) return nullptr;
        HypreEquationPlan* ptr = p.get();
        plans[key] = std::move(p);
        return ptr;
    }

    bool solve_maxwell(
        int64_t model_id, int B,
        const double* co_qn, const double* b_qn, const double* b_amp,
        const double* guess_phi, const double* guess_apar,
        double* out_phi, double* out_apar, double diag_out[6], std::string& err)
    {
        auto it = models.find(model_id);
        if (it == models.end()) { err = "Unknown HYPRE model_id"; return false; }
        const HypreModel& m = *it->second;
        HypreEquationPlan* p_qn = get_or_create_plan(m, kEqQN, B, err);
        if (!p_qn) return false;
        HypreEquationPlan* p_amp = get_or_create_plan(m, kEqAmp, B, err);
        if (!p_amp) return false;
        if (!p_qn->solve(m, co_qn, nullptr, nullptr, b_qn, guess_phi, out_phi, &diag_out[0], err)) return false;
        if (!p_amp->solve(m, nullptr, nullptr, nullptr, b_amp, guess_apar, out_apar, &diag_out[3], err)) return false;
        return true;
    }

    bool solve_ohm(
        int64_t model_id, int B,
        const double* lam_ohm, const double* b_ohm, const double* guess_epar,
        double* out_epar, double diag_out[3], std::string& err)
    {
        auto it = models.find(model_id);
        if (it == models.end()) { err = "Unknown HYPRE model_id"; return false; }
        const HypreModel& m = *it->second;
        HypreEquationPlan* p_ohm = get_or_create_plan(m, kEqOhm, B, err);
        if (!p_ohm) return false;
        return p_ohm->solve(m, nullptr, nullptr, lam_ohm, b_ohm, guess_epar, out_epar, diag_out, err);
    }

    bool solve_general(
        int64_t model_id, int B,
        const double* co, const double* xi, const double* lam,
        const double* rhs, const double* guess,
        double* out_sol, double diag_out[3], std::string& err)
    {
        auto it = models.find(model_id);
        if (it == models.end()) { err = "Unknown HYPRE model_id"; return false; }
        const HypreModel& m = *it->second;
        HypreEquationPlan* p_gen = get_or_create_plan(m, kEqGeneral, B, err);
        if (!p_gen) return false;
        return p_gen->solve(m, co, xi, lam, rhs, guess, out_sol, diag_out, err);
    }

    void shutdown() {
        plans.clear();
        models.clear();
        if (initialized) {
            if (!HYPRE_Finalized()) HYPRE_Finalize();
            initialized = false;
        }
    }
};

}  // namespace genejax_hypre
