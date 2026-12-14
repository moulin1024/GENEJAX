#pragma once
// Shared geometry, CUDA kernels, HYPRE ParCSR solver engine, and CUDA IPC
// worker protocol for GENEJAX's distributed HYPRE XLA FFI field solver.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cuda_runtime.h>
#include <mpi.h>

// Standard C++ headers MUST precede HYPRE headers under nvcc -std=c++17.
#include <HYPRE.h>
#include <HYPRE_IJ_mv.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_parcsr_mv.h>
#include <HYPRE_utilities.h>
#include <_hypre_parcsr_mv.h>

namespace genejax_hypre {

constexpr int kMaxWorkers = 16;
constexpr int kEqQN = 0;
constexpr int kEqAmp = 1;
constexpr int kEqOhm = 2;
constexpr int kEqGeneral = 3;

constexpr int kKrylovAuto = 0;
constexpr int kKrylovPCG = 1;
constexpr int kKrylovBiCGSTAB = 2;

struct HypreOptions {
    int32_t coarsen_type = 8;        // PMIS
    int32_t interp_type = 6;         // Ext+i
    int32_t relax_type = 7;          // Weighted Jacobi
    int32_t num_sweeps = 1;
    int32_t max_coarse_size = 256;
    int32_t krylov_mode = kKrylovAuto;
    int32_t maxiter = 100;
    int32_t amg_reuse_max_steps = 100;
    int32_t gpu_aware_mpi = 0;
    int32_t umpire_pool_mb = 128;
    double relax_weight = 0.80;
    double strong_threshold = 0.25;
    double tol = 1.0e-10;
    double atol = 1.0e-22;
    double tol_safety_factor = 0.85;
    double amg_refresh_iter_ratio = 1.5;
};

// Serialized header passed when registering a model (directly or over shm).
struct ModelRegHeader {
    int64_t model_id;
    int32_t n_pts;
    int32_t n_inner;
    int32_t n_bnd;
    int32_t n_tgt;
    int32_t n_act;
    int32_t width;      // packed local RZ width (== n_pts when rz_size == 1)
    int32_t rz_size;
    int32_t rz_rank;
    int32_t rz_color;   // >= 0 for MPI_Comm_split color, < 0 for MPI_COMM_SELF
    int32_t loc_act;
    int32_t loc_bnd_cnt;
    int32_t loc_tgt_cnt;
    double spacing;
    HypreOptions opts;
};
static_assert(sizeof(ModelRegHeader) == 152, "ModelRegHeader ABI size mismatch with Python struct.pack");

// Shared-memory control structures for multi-GPU single-process IPC worker pool.
enum IpcCommand : int32_t {
    IPC_CMD_NONE = 0,
    IPC_CMD_REGISTER_MODEL = 1,
    IPC_CMD_UNREGISTER_MODEL = 2,
    IPC_CMD_RESIZE_STAGING = 3,
    IPC_CMD_SOLVE_MAXWELL = 4,
    IPC_CMD_SOLVE_OHM = 5,
    IPC_CMD_SOLVE_GENERAL = 6,
    IPC_CMD_SHUTDOWN = 7,
};

struct alignas(64) WorkerSlot {
    std::atomic<uint32_t> req_seq;
    std::atomic<uint32_t> ack_seq;
    int32_t cmd;
    int32_t status;  // 0 = OK, nonzero = error
    int64_t model_id;
    int32_t B;
    int32_t pad0;
    size_t staging_bytes;
    size_t off_in0;
    size_t off_in1;
    size_t off_in2;
    size_t off_in3;
    size_t off_in4;
    size_t off_out0;
    size_t off_out1;
    double diag[6];  // up to 2x3 diagnostics
    cudaIpcMemHandle_t ipc_handle;
    char reg_shm_name[128];
    size_t reg_shm_bytes;
    char err_msg[256];
};

struct alignas(64) IpcControlBlock {
    int32_t num_workers;
    int32_t gpu_aware_mpi;
    int32_t umpire_pool_mb;
    int32_t pad0;
    std::atomic<int32_t> ready_count;
    WorkerSlot slots[kMaxWorkers];
};

static inline void futex_wait_eq(std::atomic<uint32_t>* addr, uint32_t expected) {
    // Brief spin before sleeping in kernel futex for ~1-2 us wakeup latency.
    for (int spin = 0; spin < 2000; ++spin) {
        if (addr->load(std::memory_order_acquire) != expected) return;
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
    while (addr->load(std::memory_order_acquire) == expected) {
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT, expected, nullptr, nullptr, 0);
    }
}

static inline void futex_wake_one(std::atomic<uint32_t>* addr) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE, 1, nullptr, nullptr, 0);
}

// ---------------------------------------------------------------------------
// CUDA Kernels
// ---------------------------------------------------------------------------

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
    const double* __restrict__ rhs_global,   // [B * n_pts]
    const double* __restrict__ lam_dynamic,  // [B * n_pts] for OHM or [B * n_inner] for GENERAL, else nullptr
    const int32_t* __restrict__ loc_tgt_inner, // for GENERAL
    int n_inner,
    double* __restrict__ out_packed)         // [B * width]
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
        // Boundary point: static bnd_rhs for QN/AMP/OHM, or rhs_global[p, nb] for GENERAL.
        return (eq_kind == kEqGeneral) ? rhs_global[(size_t)p * n_pts + nb] : fixed_val;
    }
    if (kind == 3) {
        // Target point (xi == 0): x = rhs / lam.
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

// Compute per-plane unscaled ||rhs_inner||_2^2 on owned active + owned target rows.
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

// Given r_sym = b_sym - A_sym * x_act on owned active rows, unscaled residual on active
// row la is r_unscaled = xi[la] * r_sym[p * loc_act + la]. Target/boundary/ghost have 0 residual.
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

// ---------------------------------------------------------------------------
// HYPRE Engine Helpers
// ---------------------------------------------------------------------------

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

static inline HYPRE_Int hypre_noop_setup(HYPRE_Solver, HYPRE_ParCSRMatrix, HYPRE_ParVector, HYPRE_ParVector) {
    return 0;
}

static inline cudaStream_t get_hypre_stream() {
    return nullptr;
}

static inline void sync_hypre_stream() {
#if defined(HYPRE_USING_CUDA)
    hypre_ForceSyncComputeStream();
#endif
}

// Host + Device representation of one registered static field model.
struct HypreModel {
    ModelRegHeader hdr{};
    MPI_Comm comm = MPI_COMM_SELF;
    bool owns_comm = false;
    bool on_gpu = true;

    // Host copies (used when building CSR sparsity for any batch size B and CPU mode).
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

    // Device copies (when on_gpu).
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

    ~HypreModel() {
        free_device();
        if (owns_comm && comm != MPI_COMM_NULL && comm != MPI_COMM_SELF && comm != MPI_COMM_WORLD) {
            int finalized = 0;
            MPI_Finalized(&finalized);
            if (!finalized) MPI_Comm_free(&comm);
        }
    }

    void free_device() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_pt_to_inner); cf(d_pt_kind); cf(d_pt_fixed_val);
        cf(d_loc_act_fes); cf(d_loc_act_inner); cf(d_loc_act_pt); cf(d_loc_act_packed);
        cf(d_loc_qn_xi); cf(d_loc_qn_lam); cf(d_loc_ohm_xi); cf(d_loc_amp_lam);
        cf(d_ohm_co); cf(d_ohm_base_diag);
        cf(d_loc_bnd_packed); cf(d_loc_bnd_pt); cf(d_loc_bnd_rhs);
        cf(d_loc_tgt_packed); cf(d_loc_tgt_pt); cf(d_loc_tgt_inner); cf(d_loc_tgt_lam);
    }

    HYPRE_BigInt global_row_for(int p, int B, int pt) const {
        int owner = pt_to_owner[pt];
        int la = pt_to_loc_act[pt];
        int owner_loc = prefix_act[owner + 1] - prefix_act[owner];
        return (HYPRE_BigInt)B * prefix_act[owner] + (HYPRE_BigInt)p * owner_loc + la;
    }

    bool upload_to_device(std::string& err) {
        if (!on_gpu) return true;
        auto alloc_copy = [&](auto*& dptr, const auto& vec) -> bool {
            using T = typename std::remove_reference<decltype(vec)>::type::value_type;
            size_t n = std::max<size_t>(vec.size(), 1);
            cudaError_t ce = cudaMalloc(&dptr, n * sizeof(T));
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
            if (!vec.empty()) {
                ce = cudaMemcpy(dptr, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
            }
            return true;
        };
        return alloc_copy(d_pt_to_inner, pt_to_inner)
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
    }
};

// Persistent HYPRE ParCSR matrix/vector/BoomerAMG/Krylov plan for (model_id, eq_kind, B).
struct HypreEquationPlan {
    int eq_kind = kEqQN;
    int B = 0;
    int loc_act = 0;
    int N_loc = 0;
    bool on_gpu = true;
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

    // Host & Device CSR scatter index tables (for 1 plane; strided by diag_pp / offd_pp).
    std::vector<int32_t> h_diag_pos;       // [loc_act * 5]
    std::vector<int32_t> h_offd_pos;       // [loc_act * 5]
    std::vector<int32_t> h_diag_pos_c;     // [loc_act]
    int32_t* d_diag_pos = nullptr;
    int32_t* d_offd_pos = nullptr;
    int32_t* d_diag_pos_c = nullptr;
    double*  d_plane_buf = nullptr;        // [2 * B]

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
        if (d_diag_pos) { cudaFree(d_diag_pos); d_diag_pos = nullptr; }
        if (d_offd_pos) { cudaFree(d_offd_pos); d_offd_pos = nullptr; }
        if (d_diag_pos_c) { cudaFree(d_diag_pos_c); d_diag_pos_c = nullptr; }
        if (d_plane_buf) { cudaFree(d_plane_buf); d_plane_buf = nullptr; }
    }

    bool create_amg(const HypreOptions& opts, std::string& err) {
        if (amg) { HYPRE_BoomerAMGDestroy(amg); amg = nullptr; }
        HYPRE_Int he = HYPRE_BoomerAMGCreate(&amg);
        if (he) { err = "HYPRE_BoomerAMGCreate failed"; return false; }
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
            if (HYPRE_ParCSRPCGCreate(m.comm, &krylov)) { err = "ParCSRPCGCreate failed"; return false; }
            HYPRE_ParCSRPCGSetMaxIter(krylov, opts.maxiter);
            HYPRE_ParCSRPCGSetTol(krylov, opts.tol * opts.tol_safety_factor);
            HYPRE_ParCSRPCGSetAbsoluteTol(krylov, 0.0);
            HYPRE_ParCSRPCGSetTwoNorm(krylov, 1);
            HYPRE_ParCSRPCGSetPrecond(krylov, HYPRE_BoomerAMGSolve, hypre_noop_setup, amg);
        } else {
            if (HYPRE_ParCSRBiCGSTABCreate(m.comm, &krylov)) { err = "ParCSRBiCGSTABCreate failed"; return false; }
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

        // Assemble initial CSR sparsity pattern & initial values (for AMP/OHM exact static values, for QN unit SPD placeholder).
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
        HYPRE_IJMatrixCreate(m.comm, ilower, iupper, ilower, iupper, &ijA);
        HYPRE_IJMatrixSetObjectType(ijA, HYPRE_PARCSR);
        HYPRE_IJMatrixInitialize_v2(ijA, mem);

        if (on_gpu) {
            HYPRE_Int* d_nc = nullptr;
            HYPRE_BigInt *d_r = nullptr, *d_c = nullptr;
            double *d_v = nullptr, *d_z = nullptr;
            size_t nnz = std::max<size_t>(vals.size(), 1);
            size_t n1 = std::max<size_t>(N_loc, 1);
            cudaMalloc(&d_nc, n1 * sizeof(HYPRE_Int));
            cudaMalloc(&d_r, n1 * sizeof(HYPRE_BigInt));
            cudaMalloc(&d_c, nnz * sizeof(HYPRE_BigInt));
            cudaMalloc(&d_v, nnz * sizeof(double));
            cudaMalloc(&d_z, n1 * sizeof(double));
            if (N_loc > 0) {
                cudaMemcpy(d_nc, ncols.data(), N_loc * sizeof(HYPRE_Int), cudaMemcpyHostToDevice);
                cudaMemcpy(d_r, rows.data(), N_loc * sizeof(HYPRE_BigInt), cudaMemcpyHostToDevice);
                cudaMemset(d_z, 0, N_loc * sizeof(double));
            }
            if (!vals.empty()) {
                cudaMemcpy(d_c, cols.data(), vals.size() * sizeof(HYPRE_BigInt), cudaMemcpyHostToDevice);
                cudaMemcpy(d_v, vals.data(), vals.size() * sizeof(double), cudaMemcpyHostToDevice);
            }
            HYPRE_IJMatrixSetValues(ijA, N_loc, d_nc, d_r, d_c, d_v);
            HYPRE_IJMatrixAssemble(ijA);
            HYPRE_IJMatrixGetObject(ijA, reinterpret_cast<void**>(&parA));

            auto make_vec = [&](HYPRE_IJVector& ijV, HYPRE_ParVector& parV) {
                HYPRE_IJVectorCreate(m.comm, ilower, iupper, &ijV);
                HYPRE_IJVectorSetObjectType(ijV, HYPRE_PARCSR);
                HYPRE_IJVectorInitialize_v2(ijV, HYPRE_MEMORY_DEVICE);
                HYPRE_IJVectorSetValues(ijV, N_loc, d_r, d_z);
                HYPRE_IJVectorAssemble(ijV);
                HYPRE_IJVectorGetObject(ijV, reinterpret_cast<void**>(&parV));
            };
            make_vec(ijB, parB);
            make_vec(ijX, parX);
            make_vec(ijR, parR);
            cudaFree(d_nc); cudaFree(d_r); cudaFree(d_c); cudaFree(d_v); cudaFree(d_z);
        } else {
            HYPRE_IJMatrixSetValues(ijA, N_loc, ncols.data(), rows.data(), cols.data(), vals.data());
            HYPRE_IJMatrixAssemble(ijA);
            HYPRE_IJMatrixGetObject(ijA, reinterpret_cast<void**>(&parA));

            auto make_vec = [&](HYPRE_IJVector& ijV, HYPRE_ParVector& parV) {
                HYPRE_IJVectorCreate(m.comm, ilower, iupper, &ijV);
                HYPRE_IJVectorSetObjectType(ijV, HYPRE_PARCSR);
                HYPRE_IJVectorInitialize_v2(ijV, HYPRE_MEMORY_HOST);
                HYPRE_IJVectorSetValues(ijV, N_loc, rows.data(), zeros.data());
                HYPRE_IJVectorAssemble(ijV);
                HYPRE_IJVectorGetObject(ijV, reinterpret_cast<void**>(&parV));
            };
            make_vec(ijB, parB);
            make_vec(ijX, parX);
            make_vec(ijR, parR);
        }

        // Extract exact per-plane CSR scatter positions from assembled parA->diag and parA->offd.
        auto* a = reinterpret_cast<hypre_ParCSRMatrix*>(parA);
        auto* diag = hypre_ParCSRMatrixDiag(a);
        auto* offd = hypre_ParCSRMatrixOffd(a);
        int diag_nnz = hypre_CSRMatrixNumNonzeros(diag);
        int offd_nnz = hypre_CSRMatrixNumNonzeros(offd);
        int offd_ncols = hypre_CSRMatrixNumCols(offd);

        std::vector<HYPRE_Int> diag_i(N_loc + 1), diag_j(diag_nnz), offd_i(N_loc + 1), offd_j(offd_nnz);
        std::vector<HYPRE_BigInt> col_map_offd(offd_ncols);
        if (on_gpu) {
            sync_hypre_stream();
            cudaMemcpy(diag_i.data(), hypre_CSRMatrixI(diag), (N_loc + 1) * sizeof(HYPRE_Int), cudaMemcpyDeviceToHost);
            if (diag_nnz > 0) cudaMemcpy(diag_j.data(), hypre_CSRMatrixJ(diag), diag_nnz * sizeof(HYPRE_Int), cudaMemcpyDeviceToHost);
            cudaMemcpy(offd_i.data(), hypre_CSRMatrixI(offd), (N_loc + 1) * sizeof(HYPRE_Int), cudaMemcpyDeviceToHost);
            if (offd_nnz > 0) cudaMemcpy(offd_j.data(), hypre_CSRMatrixJ(offd), offd_nnz * sizeof(HYPRE_Int), cudaMemcpyDeviceToHost);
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

        if (on_gpu) {
            size_t n5 = std::max<size_t>((size_t)loc_act * 5, 1);
            size_t n1 = std::max<size_t>(loc_act, 1);
            cudaMalloc(&d_diag_pos, n5 * sizeof(int32_t));
            cudaMalloc(&d_offd_pos, n5 * sizeof(int32_t));
            cudaMalloc(&d_diag_pos_c, n1 * sizeof(int32_t));
            cudaMalloc(&d_plane_buf, (size_t)2 * B * sizeof(double));
            if (loc_act > 0) {
                cudaMemcpy(d_diag_pos, h_diag_pos.data(), (size_t)loc_act * 5 * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_offd_pos, h_offd_pos.data(), (size_t)loc_act * 5 * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_diag_pos_c, h_diag_pos_c.data(), loc_act * sizeof(int32_t), cudaMemcpyHostToDevice);
            }
        }

        if (!create_amg(opts, err)) return false;
        if (!create_krylov(m, opts, err)) return false;

        // Static Ampere: run BoomerAMGSetup & KrylovSetup ONCE right now!
        if (eq == kEqAmp) {
            HYPRE_Int he = HYPRE_BoomerAMGSetup(amg, parA, parB, parX);
            if (he) { HYPRE_ClearAllErrors(); err = "Ampere BoomerAMGSetup failed"; return false; }
            if (use_pcg) he = HYPRE_ParCSRPCGSetup(krylov, parA, parB, parX);
            else he = HYPRE_ParCSRBiCGSTABSetup(krylov, parA, parB, parX);
            if (he) { HYPRE_ClearAllErrors(); err = "Ampere KrylovSetup failed"; return false; }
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
        HYPRE_Int he = HYPRE_BoomerAMGSetup(amg, parA, parB, parX);
        if (he) { HYPRE_ClearAllErrors(); err = "BoomerAMGSetup failed"; return false; }
        if (!amg_ready) {
            if (use_pcg) he = HYPRE_ParCSRPCGSetup(krylov, parA, parB, parX);
            else he = HYPRE_ParCSRBiCGSTABSetup(krylov, parA, parB, parX);
            if (he) { HYPRE_ClearAllErrors(); err = "KrylovSetup failed"; return false; }
        }
        amg_ready = true;
        solve_count_since_setup = 0;
        return true;
    }

    void ensure_delta_vec(const HypreModel& m) {
        if (ijD != nullptr) return;
        HYPRE_BigInt ilower = (HYPRE_BigInt)B * m.prefix_act[m.hdr.rz_rank];
        HYPRE_BigInt iupper = (HYPRE_BigInt)B * m.prefix_act[m.hdr.rz_rank + 1] - 1;
        HYPRE_IJVectorCreate(m.comm, ilower, iupper, &ijD);
        HYPRE_IJVectorSetObjectType(ijD, HYPRE_PARCSR);
        HYPRE_IJVectorInitialize_v2(ijD, on_gpu ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST);
        HYPRE_IJVectorAssemble(ijD);
        HYPRE_IJVectorGetObject(ijD, reinterpret_cast<void**>(&parD));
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

    // Solve on GPU (all data pointers are device pointers on current GPU).
    bool solve_gpu(
        const HypreModel& m,
        const double* d_co_or_null,   // [B * n_pts] for QN / GENERAL
        const double* d_xi_or_null,   // [n_inner] for GENERAL
        const double* d_lam_or_null,  // [B * n_pts] for OHM, [B * n_inner] for GENERAL
        const double* d_rhs_global,   // [B * n_pts]
        const double* d_guess_packed, // [B * width]
        double* d_out_packed,         // [B * width]
        double diag_out[3],
        std::string& err)
    {
        cudaStream_t hstream = get_hypre_stream();
        const HypreOptions& opts = m.hdr.opts;
        const int n_pts = m.hdr.n_pts;
        const int width = m.hdr.width;
        const double two_h2_inv = 1.0 / (2.0 * m.hdr.spacing * m.hdr.spacing);

        // 1. Zero packed output and fill local boundary & target values.
        cudaMemsetAsync(d_out_packed, 0, (size_t)B * width * sizeof(double), hstream);
        int max_fixed = std::max(B * m.hdr.loc_bnd_cnt, B * m.hdr.loc_tgt_cnt);
        if (max_fixed > 0) {
            int blk = 256, grd = (max_fixed + blk - 1) / blk;
            k_fill_fixed_outputs<<<grd, blk, 0, hstream>>>(
                B, width, n_pts, eq_kind,
                m.hdr.loc_bnd_cnt, m.hdr.loc_tgt_cnt,
                m.d_loc_bnd_packed, m.d_loc_bnd_pt, m.d_loc_bnd_rhs,
                m.d_loc_tgt_packed, m.d_loc_tgt_pt, m.d_loc_tgt_lam,
                d_rhs_global, d_lam_or_null, m.d_loc_tgt_inner, m.hdr.n_inner,
                d_out_packed);
        }

        // 2. Compute exact per-plane unscaled RHS norms to detect zero-RHS fast path.
        double* d_rhs2 = d_plane_buf;
        double* d_res2 = d_plane_buf + B;
        k_plane_rhs_norm2<<<B, 256, 0, hstream>>>(
            B, loc_act, m.hdr.loc_tgt_cnt, n_pts,
            m.d_loc_act_pt, m.d_loc_tgt_pt, d_rhs_global, d_rhs2);

        std::vector<double> h_rhs2(B, 0.0), g_rhs2(B, 0.0);
        cudaMemcpyAsync(h_rhs2.data(), d_rhs2, B * sizeof(double), cudaMemcpyDeviceToHost, hstream);
        cudaStreamSynchronize(hstream);
        if (m.hdr.rz_size > 1) {
            MPI_Allreduce(h_rhs2.data(), g_rhs2.data(), B, MPI_DOUBLE, MPI_SUM, m.comm);
        } else {
            g_rhs2 = h_rhs2;
        }
        double max_rhs_norm = 0.0;
        for (int p = 0; p < B; ++p) max_rhs_norm = std::max(max_rhs_norm, std::sqrt(g_rhs2[p]));

        // Also check if boundary RHS is zero; if RHS==0 and bnd_rhs==0 (always true if max_rhs_norm <= atol && no bnd)
        bool has_nonzero_bnd = (eq_kind == kEqGeneral);
        if (!has_nonzero_bnd) {
            for (double bv : m.loc_bnd_rhs) if (bv != 0.0) { has_nonzero_bnd = true; break; }
            if (m.hdr.rz_size > 1) {
                int lflag = has_nonzero_bnd ? 1 : 0, gflag = 0;
                MPI_Allreduce(&lflag, &gflag, 1, MPI_INT, MPI_MAX, m.comm);
                has_nonzero_bnd = (gflag != 0);
            }
        }
        if (max_rhs_norm <= opts.atol && !has_nonzero_bnd) {
            diag_out[0] = 0.0;
            diag_out[1] = 0.0;
            diag_out[2] = 0.0;
            return true;
        }

        // 3. Assemble CSR values (if dynamic) + rhs_sym + initial guess x0_act directly on GPU.
        auto* a = reinterpret_cast<hypre_ParCSRMatrix*>(parA);
        double* diag_data = hypre_CSRMatrixData(hypre_ParCSRMatrixDiag(a));
        double* offd_data = hypre_CSRMatrixData(hypre_ParCSRMatrixOffd(a));
        double* parB_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parB)));
        double* parX_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parX)));
        double* parR_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parR)));

        if (N_loc > 0) {
            int blk = 256, grd = (N_loc + blk - 1) / blk;
            if (eq_kind == kEqQN) {
                k_assemble_qn_or_general<<<grd, blk, 0, hstream>>>(
                    B, loc_act, n_pts, m.hdr.n_inner, width, kEqQN, two_h2_inv,
                    diag_pp, offd_pp,
                    m.d_loc_act_fes, m.d_loc_act_packed, m.d_loc_act_inner,
                    d_diag_pos, d_offd_pos,
                    m.d_pt_kind, m.d_pt_fixed_val, m.d_pt_to_inner,
                    m.d_loc_qn_xi, m.d_loc_qn_lam,
                    d_co_or_null, d_rhs_global, d_guess_packed,
                    diag_data, offd_data, parB_data, parX_data);
            } else if (eq_kind == kEqAmp) {
                k_assemble_amp_rhs<<<grd, blk, 0, hstream>>>(
                    B, loc_act, n_pts, width, two_h2_inv,
                    m.d_loc_act_fes, m.d_loc_act_packed,
                    m.d_pt_kind, m.d_pt_fixed_val,
                    m.d_ohm_co, m.d_loc_ohm_xi,
                    d_rhs_global, d_guess_packed,
                    parB_data, parX_data);
            } else if (eq_kind == kEqOhm) {
                k_assemble_ohm_diag_rhs<<<grd, blk, 0, hstream>>>(
                    B, loc_act, n_pts, width, two_h2_inv, diag_pp,
                    m.d_loc_act_fes, m.d_loc_act_packed, d_diag_pos_c,
                    m.d_pt_kind, m.d_pt_fixed_val,
                    m.d_ohm_co, m.d_loc_ohm_xi, m.d_ohm_base_diag,
                    d_lam_or_null, d_rhs_global, d_guess_packed,
                    diag_data, parB_data, parX_data);
            } else {
                k_assemble_qn_or_general<<<grd, blk, 0, hstream>>>(
                    B, loc_act, n_pts, m.hdr.n_inner, width, kEqGeneral, two_h2_inv,
                    diag_pp, offd_pp,
                    m.d_loc_act_fes, m.d_loc_act_packed, m.d_loc_act_inner,
                    d_diag_pos, d_offd_pos,
                    m.d_pt_kind, m.d_pt_fixed_val, m.d_pt_to_inner,
                    d_xi_or_null, d_lam_or_null,
                    d_co_or_null, d_rhs_global, d_guess_packed,
                    diag_data, offd_data, parB_data, parX_data);
            }
        }

        if (eq_kind != kEqAmp) {
            invalidate_parcsr_numeric_cache(parA);
        }
        cudaStreamSynchronize(hstream);

        // 4. Adaptive BoomerAMG setup / reuse.
        bool need_setup = !amg_ready;
        if (eq_kind != kEqAmp && amg_ready) {
            if (opts.amg_reuse_max_steps == 0) {
                need_setup = true;
            } else if (solve_count_since_setup >= opts.amg_reuse_max_steps) {
                need_setup = true;
            }
        }
        if (need_setup) {
            if (!rebuild_amg(m, err)) return false;
        }

        // 5. Primary Krylov solve.
        int total_iters = 0;
        int iters = 0;
        run_krylov(parB, parX, opts.tol * opts.tol_safety_factor, iters);
        total_iters += iters;
        if (need_setup || baseline_iters == 0) {
            baseline_iters = std::max(iters, 1);
        }
        solve_count_since_setup++;

        // 6. Compute EXACT unscaled per-plane residual via parR = parB - parA * parX.
        auto compute_unscaled_norms = [&](double& max_abs, double& max_rel, bool& all_ok) {
            sync_hypre_stream();
            if (N_loc > 0) {
                cudaMemcpyAsync(parR_data, parB_data, N_loc * sizeof(double), cudaMemcpyDeviceToDevice, hstream);
            }
            cudaStreamSynchronize(hstream);
            HYPRE_ParCSRMatrixMatvec(-1.0, parA, parX, 1.0, parR);
            sync_hypre_stream();
            const double* xi_ptr = (eq_kind == kEqGeneral)
                ? d_xi_or_null
                : ((eq_kind == kEqQN) ? m.d_loc_qn_xi : m.d_loc_ohm_xi);
            k_plane_unscaled_res2<<<B, 256, 0, hstream>>>(
                B, loc_act, eq_kind, m.d_loc_act_inner, xi_ptr, parR_data, d_res2);
            std::vector<double> h_res2(B, 0.0), g_res2(B, 0.0);
            cudaMemcpyAsync(h_res2.data(), d_res2, B * sizeof(double), cudaMemcpyDeviceToHost, hstream);
            cudaStreamSynchronize(hstream);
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
        };

        double max_abs = 0.0, max_rel = 0.0;
        bool all_ok = true;
        compute_unscaled_norms(max_abs, max_rel, all_ok);

        // 7. Guaranteed convergence: if any plane exceeds tol (e.g., skewed plane norms,
        //    warm-start cancellation, or drifted AMG hierarchy), rebuild AMG if needed
        //    and run residual-correction polish A_sym * delta = r_sym from zero guess!
        for (int polish = 0; !all_ok && polish < 2; ++polish) {
            bool amg_stalled = (iters >= opts.maxiter) || (max_rel > 1.0e-5) || (polish > 0);
            if (eq_kind != kEqAmp && !need_setup && amg_stalled) {
                if (!rebuild_amg(m, err)) return false;
                need_setup = true;
            }
            ensure_delta_vec(m);
            double* parD_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parD)));
            if (N_loc > 0) cudaMemsetAsync(parD_data, 0, N_loc * sizeof(double), hstream);
            cudaStreamSynchronize(hstream);
            double polish_tol = std::min(0.25, std::max(1.0e-14, (opts.tol * 0.25) / std::max(max_rel, 1.0e-30)));
            int p_it = 0;
            run_krylov(parR, parD, polish_tol, p_it);
            sync_hypre_stream();
            total_iters += p_it;
            if (N_loc > 0) {
                int blk = 256, grd = (N_loc + blk - 1) / blk;
                k_axpy_double<<<grd, blk, 0, hstream>>>(N_loc, 1.0, parD_data, parX_data);
            }
            compute_unscaled_norms(max_abs, max_rel, all_ok);
        }

        // If AMG reuse caused iteration drift (even though converged), schedule refresh next step!
        if (eq_kind != kEqAmp && !need_setup && opts.amg_reuse_max_steps > 0) {
            int thresh = std::max((int)std::ceil(baseline_iters * opts.amg_refresh_iter_ratio), baseline_iters + 6);
            if (iters > thresh) {
                solve_count_since_setup = opts.amg_reuse_max_steps;
            }
        }

        // 8. Scatter solved active values into packed output array.
        if (N_loc > 0) {
            int blk = 256, grd = (N_loc + blk - 1) / blk;
            k_scatter_act_solution<<<grd, blk, 0, hstream>>>(
                B, loc_act, width, m.d_loc_act_packed, parX_data, d_out_packed);
        }
        cudaStreamSynchronize(hstream);

        diag_out[0] = max_abs;
        diag_out[1] = max_rel;
        diag_out[2] = (double)total_iters;
        return true;
    }

    // Solve on CPU host (for CPU-only tests / host fallback).
    bool solve_cpu(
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
        }

        std::vector<double> g_rhs2(B, 0.0);
        for (int p = 0; p < B; ++p) {
            double s = 0.0;
            for (int la = 0; la < loc_act; ++la) {
                double v = rhs_global[(size_t)p * n_pts + m.loc_act_pt[la]];
                s += v * v;
            }
            for (int j = 0; j < m.hdr.loc_tgt_cnt; ++j) {
                double v = rhs_global[(size_t)p * n_pts + m.loc_tgt_pt[j]];
                s += v * v;
            }
            g_rhs2[p] = s;
        }
        if (m.hdr.rz_size > 1) {
            std::vector<double> tmp = g_rhs2;
            MPI_Allreduce(tmp.data(), g_rhs2.data(), B, MPI_DOUBLE, MPI_SUM, m.comm);
        }
        double max_rhs_norm = 0.0;
        for (double v : g_rhs2) max_rhs_norm = std::max(max_rhs_norm, std::sqrt(v));
        bool has_nonzero_bnd = (eq_kind == kEqGeneral);
        if (!has_nonzero_bnd) {
            for (double bv : m.loc_bnd_rhs) if (bv != 0.0) { has_nonzero_bnd = true; break; }
        }
        if (max_rhs_norm <= opts.atol && !has_nonzero_bnd) {
            diag_out[0] = diag_out[1] = diag_out[2] = 0.0;
            return true;
        }

        auto* a = reinterpret_cast<hypre_ParCSRMatrix*>(parA);
        double* diag_data = hypre_CSRMatrixData(hypre_ParCSRMatrixDiag(a));
        double* offd_data = hypre_CSRMatrixData(hypre_ParCSRMatrixOffd(a));
        double* parB_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parB)));
        double* parX_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parX)));
        double* parR_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parR)));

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
        if (eq_kind != kEqAmp) invalidate_parcsr_numeric_cache(parA);

        bool need_setup = !amg_ready || (eq_kind != kEqAmp && (opts.amg_reuse_max_steps == 0 || solve_count_since_setup >= opts.amg_reuse_max_steps));
        if (need_setup) {
            if (!rebuild_amg(m, err)) return false;
        }
        int total_iters = 0, iters = 0;
        run_krylov(parB, parX, opts.tol * opts.tol_safety_factor, iters);
        total_iters += iters;
        if (need_setup || baseline_iters == 0) baseline_iters = std::max(iters, 1);
        solve_count_since_setup++;

        auto compute_norms = [&](double& max_abs, double& max_rel, bool& all_ok) {
            std::memcpy(parR_data, parB_data, N_loc * sizeof(double));
            HYPRE_ParCSRMatrixMatvec(-1.0, parA, parX, 1.0, parR);
            std::vector<double> g_res2(B, 0.0);
            for (int p = 0; p < B; ++p) {
                double s = 0.0;
                for (int la = 0; la < loc_act; ++la) {
                    double xi = (eq_kind == kEqGeneral)
                        ? xi_or_null[m.loc_act_inner[la]]
                        : ((eq_kind == kEqQN) ? m.loc_qn_xi[la] : m.loc_ohm_xi[la]);
                    double ru = parR_data[p * loc_act + la] * xi;
                    s += ru * ru;
                }
                g_res2[p] = s;
            }
            if (m.hdr.rz_size > 1) {
                std::vector<double> tmp = g_res2;
                MPI_Allreduce(tmp.data(), g_res2.data(), B, MPI_DOUBLE, MPI_SUM, m.comm);
            }
            max_abs = 0.0; max_rel = 0.0; all_ok = true;
            for (int p = 0; p < B; ++p) {
                double rn = std::sqrt(g_res2[p]);
                double bn = std::sqrt(g_rhs2[p]);
                double rr = (bn <= opts.atol && rn <= opts.atol) ? 0.0 : (rn / std::max(bn, 1.0e-300));
                max_abs = std::max(max_abs, rn);
                max_rel = std::max(max_rel, rr);
                if (rn > std::max(opts.tol * bn, opts.atol)) all_ok = false;
            }
        };

        double max_abs = 0.0, max_rel = 0.0;
        bool all_ok = true;
        compute_norms(max_abs, max_rel, all_ok);
        for (int polish = 0; !all_ok && polish < 2; ++polish) {
            bool amg_stalled = (iters >= opts.maxiter) || (max_rel > 1.0e-5) || (polish > 0);
            if (eq_kind != kEqAmp && !need_setup && amg_stalled) {
                if (!rebuild_amg(m, err)) return false;
                need_setup = true;
            }
            ensure_delta_vec(m);
            double* parD_data = hypre_VectorData(hypre_ParVectorLocalVector(reinterpret_cast<hypre_ParVector*>(parD)));
            std::memset(parD_data, 0, N_loc * sizeof(double));
            double polish_tol = std::min(0.25, std::max(1.0e-14, (opts.tol * 0.25) / std::max(max_rel, 1.0e-30)));
            int p_it = 0;
            run_krylov(parR, parD, polish_tol, p_it);
            total_iters += p_it;
            for (int i = 0; i < N_loc; ++i) parX_data[i] += parD_data[i];
            compute_norms(max_abs, max_rel, all_ok);
        }

        for (int p = 0; p < B; ++p) {
            for (int la = 0; la < loc_act; ++la) {
                out_packed[(size_t)p * width + m.loc_act_packed[la]] = parX_data[p * loc_act + la];
            }
        }
        diag_out[0] = max_abs;
        diag_out[1] = max_rel;
        diag_out[2] = (double)total_iters;
        return true;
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

    if (on_gpu) {
        if (!out.upload_to_device(err)) return false;
    }
    return true;
}

// Per-process engine owning models and cached equation plans.
class LocalHypreEngine {
public:
    bool initialized = false;
    bool on_gpu = true;
    bool we_inited_mpi = false;
    int bound_device = -1;
    MPI_Comm world_comm = MPI_COMM_SELF;

    std::unordered_map<int64_t, std::unique_ptr<HypreModel>> models;
    // Key: (model_id << 24) | (eq_kind << 16) | B
    std::unordered_map<uint64_t, std::unique_ptr<HypreEquationPlan>> plans;

    static uint64_t plan_key(int64_t model_id, int eq_kind, int B) {
        return ((uint64_t)model_id << 24) | ((uint64_t)(eq_kind & 0xFF) << 16) | (uint64_t)(B & 0xFFFF);
    }

    void ensure_hypre_init(bool use_gpu, int device_id, int gpu_aware_mpi, int umpire_pool_mb, MPI_Comm wcomm) {
        if (initialized) return;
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
        if (use_gpu && device_id >= 0) {
            cudaSetDevice(device_id);
        }
        HYPRE_Initialize();
        if (use_gpu) {
            HYPRE_SetUmpireDevicePoolSize((size_t)umpire_pool_mb * 1024ULL * 1024ULL);
            HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE);
            HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE);
            HYPRE_SetGpuAwareMPI(gpu_aware_mpi);
            HYPRE_DeviceInitialize();
            HYPRE_SetSpMVUseVendor(0);
            HYPRE_SetSpGemmUseVendor(0);
        } else {
            HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST);
            HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST);
        }
        initialized = true;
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
        if (on_gpu) {
            if (!p_qn->solve_gpu(m, co_qn, nullptr, nullptr, b_qn, guess_phi, out_phi, &diag_out[0], err)) return false;
            if (!p_amp->solve_gpu(m, nullptr, nullptr, nullptr, b_amp, guess_apar, out_apar, &diag_out[3], err)) return false;
        } else {
            if (!p_qn->solve_cpu(m, co_qn, nullptr, nullptr, b_qn, guess_phi, out_phi, &diag_out[0], err)) return false;
            if (!p_amp->solve_cpu(m, nullptr, nullptr, nullptr, b_amp, guess_apar, out_apar, &diag_out[3], err)) return false;
        }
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
        if (on_gpu) {
            return p_ohm->solve_gpu(m, nullptr, nullptr, lam_ohm, b_ohm, guess_epar, out_epar, diag_out, err);
        }
        return p_ohm->solve_cpu(m, nullptr, nullptr, lam_ohm, b_ohm, guess_epar, out_epar, diag_out, err);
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
        if (on_gpu) {
            return p_gen->solve_gpu(m, co, xi, lam, rhs, guess, out_sol, diag_out, err);
        }
        return p_gen->solve_cpu(m, co, xi, lam, rhs, guess, out_sol, diag_out, err);
    }

    void shutdown() {
        plans.clear();
        models.clear();
        if (initialized) {
            HYPRE_Finalize();
            initialized = false;
        }
    }
};

}  // namespace genejax_hypre
