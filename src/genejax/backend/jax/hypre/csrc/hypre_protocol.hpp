#pragma once
// Shared ABI header, HYPRE options, and Linux CUDA-IPC shared-memory protocol
// for GENEJAX's distributed HYPRE XLA FFI backend (CUDA + CPU host fallback).

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifdef GENEJAX_HYPRE_CUDA
#include <cuda_runtime.h>
#endif

namespace genejax_hypre {

constexpr uint32_t kModelBlobMagic = 0x474A4859U;  // "GJHY"
constexpr uint32_t kModelBlobVersion = 1U;

constexpr int kMaxWorkers = 16;
constexpr int kEqQN = 0;
constexpr int kEqAmp = 1;
constexpr int kEqOhm = 2;
constexpr int kEqGeneral = 3;

constexpr int kKrylovAuto = 0;
constexpr int kKrylovPCG = 1;
constexpr int kKrylovBiCGSTAB = 2;

struct HypreOptions {
    int32_t coarsen_type = 8;          // PMIS
    int32_t interp_type = 6;           // Ext+i
    int32_t relax_type = 7;            // Weighted Jacobi
    int32_t num_sweeps = 1;
    int32_t max_coarse_size = 256;
    int32_t krylov_mode = kKrylovAuto;
    int32_t maxiter = 100;
    int32_t amg_reuse_max_steps = 100;
    int32_t gpu_aware_mpi = 0;
    int32_t umpire_pool_mb = 128;
    int32_t trace = 0;
    int32_t pad0 = 0;                  // Explicit 8-byte alignment before doubles
    double relax_weight = 0.80;
    double strong_threshold = 0.25;
    double tol = 1.0e-10;
    double atol = 1.0e-12;
    double tol_safety_factor = 0.50;
    double amg_refresh_iter_ratio = 1.5;
};
static_assert(sizeof(HypreOptions) == 96, "HypreOptions ABI size mismatch");
static_assert(offsetof(HypreOptions, relax_weight) == 48, "HypreOptions double offset mismatch");

// Serialized header passed when registering a model (directly or over shm).
// Matches Python struct.pack("<2Iq12id12i6d", ...) with zero implicit padding.
struct ModelRegHeader {
    uint32_t magic;
    uint32_t version;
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
static_assert(sizeof(ModelRegHeader) == 168, "ModelRegHeader ABI size mismatch with Python struct.pack");
static_assert(offsetof(ModelRegHeader, spacing) == 64, "ModelRegHeader spacing offset mismatch");
static_assert(offsetof(ModelRegHeader, opts) == 72, "ModelRegHeader opts offset mismatch");

#ifdef GENEJAX_HYPRE_CUDA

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

#endif  // GENEJAX_HYPRE_CUDA

}  // namespace genejax_hypre
