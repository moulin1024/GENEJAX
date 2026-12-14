// XLA FFI CUDA + CPU bindings for GENEJAX's distributed HYPRE field solver.
//
// Supports:
//   1. Direct in-process CUDA execution (single-GPU and multi-process
//      jax_mode="distributed", 1 GPU per process, with MPI_COMM_SELF for
//      rz_partitions==1 or MPI_Comm_split for rz_partitions>1).
//   2. Persistent multi-GPU CUDA IPC worker pool (single-process multi-GPU
//      jax_mode="single_host" with N > 1 GPUs), providing same-GPU D2D
//      transfers (~20 us) and true distributed MPI RZ solves without
//      conflicting with HYPRE's process-global _hypre_handle singleton.
//   3. Direct CPU host execution (HYPRE_MEMORY_HOST / HYPRE_EXEC_HOST).

#include "_hypre_common.hpp"

#include <chrono>
#include <thread>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using namespace genejax_hypre;

namespace {

static inline size_t align256(size_t v) {
    return (v + 255ULL) & ~255ULL;
}

static inline double now_ms() {
    static auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static inline bool trace_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("GENEJAX_HYPRE_TRACE");
        cached = (v && v[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

// ---------------------------------------------------------------------------
// Direct in-process engines (1-GPU / distributed-process / CPU)
// ---------------------------------------------------------------------------

struct DirectState {
    std::mutex mu;
    LocalHypreEngine gpu_engine;
    LocalHypreEngine cpu_engine;
};

static DirectState g_direct;

// ---------------------------------------------------------------------------
// Multi-GPU CUDA IPC worker pool client state (single_host N > 1 GPUs)
// ---------------------------------------------------------------------------

struct IpcClientState {
    std::mutex init_mu;
    bool active = false;
    int num_workers = 0;
    std::string shm_name;
    IpcControlBlock* ctrl = nullptr;
    std::mutex slot_mu[kMaxWorkers];
    void* staging_ptr[kMaxWorkers]{};
    size_t staging_bytes[kMaxWorkers]{};
};

static IpcClientState g_ipc;

static bool ipc_send_wait_one(int w, std::string& err) {
    WorkerSlot& slot = g_ipc.ctrl->slots[w];
    uint32_t next_seq = slot.req_seq.load(std::memory_order_relaxed) + 1;
    slot.req_seq.store(next_seq, std::memory_order_release);
    futex_wake_one(&slot.req_seq);
    futex_wait_eq(&slot.ack_seq, next_seq - 1);
    if (slot.status != 0) {
        err = std::string("[hypre_worker ") + std::to_string(w) + "] " + slot.err_msg;
        return false;
    }
    return true;
}

static bool ipc_ensure_staging(int dev_id, size_t need_bytes, std::string& err) {
    if (g_ipc.staging_bytes[dev_id] >= need_bytes && g_ipc.staging_ptr[dev_id] != nullptr) {
        return true;
    }
    cudaSetDevice(dev_id);
    if (g_ipc.staging_ptr[dev_id] != nullptr) {
        cudaDeviceSynchronize();
        cudaIpcCloseMemHandle(g_ipc.staging_ptr[dev_id]);
        g_ipc.staging_ptr[dev_id] = nullptr;
        g_ipc.staging_bytes[dev_id] = 0;
    }
    size_t alloc_bytes = ((need_bytes + (16ULL << 20) - 1) / (16ULL << 20)) * (16ULL << 20);
    if (alloc_bytes < (16ULL << 20)) alloc_bytes = (16ULL << 20);

    WorkerSlot& slot = g_ipc.ctrl->slots[dev_id];
    slot.cmd = IPC_CMD_RESIZE_STAGING;
    slot.staging_bytes = alloc_bytes;
    if (!ipc_send_wait_one(dev_id, err)) return false;

    cudaError_t ce = cudaIpcOpenMemHandle(
        &g_ipc.staging_ptr[dev_id], slot.ipc_handle, cudaIpcMemLazyEnablePeerAccess);
    if (ce != cudaSuccess) {
        err = std::string("cudaIpcOpenMemHandle failed: ") + cudaGetErrorString(ce);
        return false;
    }
    g_ipc.staging_bytes[dev_id] = alloc_bytes;
    return true;
}

// ---------------------------------------------------------------------------
// CUDA XLA FFI Implementations
// ---------------------------------------------------------------------------

static ffi::Error SolveMaxwellCudaImpl(
    cudaStream_t stream,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs)
{
    if (args.size() != 5 || rets.size() != 3) {
        return ffi::Error::InvalidArgument("genejax_hypre_solve_maxwell_cuda expects 5 args, 3 rets");
    }
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    int64_t model_id = *model_id_attr;

    auto co_buf = args.get<ffi::AnyBuffer>(0);
    auto bqn_buf = args.get<ffi::AnyBuffer>(1);
    auto bamp_buf = args.get<ffi::AnyBuffer>(2);
    auto gphi_buf = args.get<ffi::AnyBuffer>(3);
    auto gapar_buf = args.get<ffi::AnyBuffer>(4);
    auto out_phi = rets.get<ffi::AnyBuffer>(0);
    auto out_apar = rets.get<ffi::AnyBuffer>(1);
    auto out_diag = rets.get<ffi::AnyBuffer>(2);

    int B = (int)co_buf->dimensions()[0];
    int n_pts = (int)co_buf->dimensions()[1];
    int width = (int)gphi_buf->dimensions()[1];

    int dev_id = 0;
    cudaGetDevice(&dev_id);

    double t_enter = trace_enabled() ? now_ms() : 0.0;
    double diag[6] = {0, 0, 0, 0, 0, 0};
    std::string err;

    if (g_ipc.active) {
        if (dev_id < 0 || dev_id >= g_ipc.num_workers) {
            return ffi::Error::Internal("CUDA device ordinal exceeds HYPRE IPC worker count");
        }
        std::lock_guard<std::mutex> lk(g_ipc.slot_mu[dev_id]);
        size_t sz_g = (size_t)B * n_pts * sizeof(double);
        size_t sz_l = (size_t)B * width * sizeof(double);
        size_t off0 = 0;
        size_t off1 = align256(off0 + sz_g);
        size_t off2 = align256(off1 + sz_g);
        size_t off3 = align256(off2 + sz_g);
        size_t off4 = align256(off3 + sz_l);
        size_t off_o0 = align256(off4 + sz_l);
        size_t off_o1 = align256(off_o0 + sz_l);
        size_t total = align256(off_o1 + sz_l);

        if (!ipc_ensure_staging(dev_id, total, err)) {
            return ffi::Error::Internal(err);
        }
        auto* base = reinterpret_cast<uint8_t*>(g_ipc.staging_ptr[dev_id]);
        cudaMemcpyAsync(base + off0, co_buf->typed_data<double>(), sz_g, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off1, bqn_buf->typed_data<double>(), sz_g, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off2, bamp_buf->typed_data<double>(), sz_g, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off3, gphi_buf->typed_data<double>(), sz_l, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off4, gapar_buf->typed_data<double>(), sz_l, cudaMemcpyDeviceToDevice, stream);
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));

        double t_w0 = trace_enabled() ? now_ms() : 0.0;
        WorkerSlot& slot = g_ipc.ctrl->slots[dev_id];
        slot.cmd = IPC_CMD_SOLVE_MAXWELL;
        slot.model_id = model_id;
        slot.B = B;
        slot.off_in0 = off0;
        slot.off_in1 = off1;
        slot.off_in2 = off2;
        slot.off_in3 = off3;
        slot.off_in4 = off4;
        slot.off_out0 = off_o0;
        slot.off_out1 = off_o1;

        if (!ipc_send_wait_one(dev_id, err)) {
            return ffi::Error::Internal(err);
        }
        double t_w1 = trace_enabled() ? now_ms() : 0.0;
        std::memcpy(diag, slot.diag, sizeof(diag));
        cudaMemcpyAsync((*out_phi)->typed_data<double>(), base + off_o0, sz_l, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync((*out_apar)->typed_data<double>(), base + off_o1, sz_l, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync((*out_diag)->typed_data<double>(), diag, sizeof(diag), cudaMemcpyHostToDevice, stream);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
        if (trace_enabled()) {
            fprintf(stderr, "[HYPRE_TRACE MAXWELL dev=%d B=%d] enter=%.2f w0=%.2f w1=%.2f (worker=%.2fms) qn_it=%.0f(%.1e) amp_it=%.0f(%.1e)\n",
                    dev_id, B, t_enter, t_w0, t_w1, t_w1 - t_w0, diag[2], diag[1], diag[5], diag[4]);
        }
        return ffi::Error::Success();
    }

    // Direct in-process GPU path (zero-copy!).
    std::lock_guard<std::mutex> lk(g_direct.mu);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));

    double t_w0 = trace_enabled() ? now_ms() : 0.0;
    bool ok = g_direct.gpu_engine.solve_maxwell(
        model_id, B,
        co_buf->typed_data<double>(),
        bqn_buf->typed_data<double>(),
        bamp_buf->typed_data<double>(),
        gphi_buf->typed_data<double>(),
        gapar_buf->typed_data<double>(),
        (*out_phi)->typed_data<double>(),
        (*out_apar)->typed_data<double>(),
        diag, err);
    if (!ok) return ffi::Error::Internal(err);
    double t_w1 = trace_enabled() ? now_ms() : 0.0;

    cudaMemcpyAsync((*out_diag)->typed_data<double>(), diag, sizeof(diag), cudaMemcpyHostToDevice, stream);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
    if (trace_enabled()) {
        fprintf(stderr, "[HYPRE_TRACE MAXWELL_DIR dev=%d B=%d] enter=%.2f solve=%.2fms qn_it=%.0f(%.1e) amp_it=%.0f(%.1e)\n",
                dev_id, B, t_enter, t_w1 - t_w0, diag[2], diag[1], diag[5], diag[4]);
    }
    return ffi::Error::Success();
}

static ffi::Error SolveOhmCudaImpl(
    cudaStream_t stream,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs)
{
    if (args.size() != 3 || rets.size() != 2) {
        return ffi::Error::InvalidArgument("genejax_hypre_solve_ohm_cuda expects 3 args, 2 rets");
    }
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    int64_t model_id = *model_id_attr;

    auto lam_buf = args.get<ffi::AnyBuffer>(0);
    auto bohm_buf = args.get<ffi::AnyBuffer>(1);
    auto gepar_buf = args.get<ffi::AnyBuffer>(2);
    auto out_epar = rets.get<ffi::AnyBuffer>(0);
    auto out_diag = rets.get<ffi::AnyBuffer>(1);

    int B = (int)lam_buf->dimensions()[0];
    int n_pts = (int)lam_buf->dimensions()[1];
    int width = (int)gepar_buf->dimensions()[1];

    int dev_id = 0;
    cudaGetDevice(&dev_id);

    double t_enter = trace_enabled() ? now_ms() : 0.0;
    double diag[3] = {0, 0, 0};
    std::string err;

    if (g_ipc.active) {
        if (dev_id < 0 || dev_id >= g_ipc.num_workers) {
            return ffi::Error::Internal("CUDA device ordinal exceeds HYPRE IPC worker count");
        }
        std::lock_guard<std::mutex> lk(g_ipc.slot_mu[dev_id]);
        size_t sz_g = (size_t)B * n_pts * sizeof(double);
        size_t sz_l = (size_t)B * width * sizeof(double);
        size_t off0 = 0;
        size_t off1 = align256(off0 + sz_g);
        size_t off2 = align256(off1 + sz_g);
        size_t off_o0 = align256(off2 + sz_l);
        size_t total = align256(off_o0 + sz_l);

        if (!ipc_ensure_staging(dev_id, total, err)) {
            return ffi::Error::Internal(err);
        }
        auto* base = reinterpret_cast<uint8_t*>(g_ipc.staging_ptr[dev_id]);
        cudaMemcpyAsync(base + off0, lam_buf->typed_data<double>(), sz_g, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off1, bohm_buf->typed_data<double>(), sz_g, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off2, gepar_buf->typed_data<double>(), sz_l, cudaMemcpyDeviceToDevice, stream);
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));

        double t_w0 = trace_enabled() ? now_ms() : 0.0;
        WorkerSlot& slot = g_ipc.ctrl->slots[dev_id];
        slot.cmd = IPC_CMD_SOLVE_OHM;
        slot.model_id = model_id;
        slot.B = B;
        slot.off_in0 = off0;
        slot.off_in1 = off1;
        slot.off_in2 = off2;
        slot.off_out0 = off_o0;

        if (!ipc_send_wait_one(dev_id, err)) {
            return ffi::Error::Internal(err);
        }
        double t_w1 = trace_enabled() ? now_ms() : 0.0;
        std::memcpy(diag, slot.diag, sizeof(diag));
        cudaMemcpyAsync((*out_epar)->typed_data<double>(), base + off_o0, sz_l, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync((*out_diag)->typed_data<double>(), diag, sizeof(diag), cudaMemcpyHostToDevice, stream);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
        if (trace_enabled()) {
            fprintf(stderr, "[HYPRE_TRACE OHM     dev=%d B=%d] enter=%.2f w0=%.2f w1=%.2f (worker=%.2fms) ohm_it=%.0f(%.1e)\n",
                    dev_id, B, t_enter, t_w0, t_w1, t_w1 - t_w0, diag[2], diag[1]);
        }
        return ffi::Error::Success();
    }

    std::lock_guard<std::mutex> lk(g_direct.mu);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));

    double t_w0 = trace_enabled() ? now_ms() : 0.0;
    bool ok = g_direct.gpu_engine.solve_ohm(
        model_id, B,
        lam_buf->typed_data<double>(),
        bohm_buf->typed_data<double>(),
        gepar_buf->typed_data<double>(),
        (*out_epar)->typed_data<double>(),
        diag, err);
    if (!ok) return ffi::Error::Internal(err);
    double t_w1 = trace_enabled() ? now_ms() : 0.0;

    cudaMemcpyAsync((*out_diag)->typed_data<double>(), diag, sizeof(diag), cudaMemcpyHostToDevice, stream);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
    if (trace_enabled()) {
        fprintf(stderr, "[HYPRE_TRACE OHM_DIR dev=%d B=%d] enter=%.2f solve=%.2fms ohm_it=%.0f(%.1e)\n",
                dev_id, B, t_enter, t_w1 - t_w0, diag[2], diag[1]);
    }
    return ffi::Error::Success();
}

static ffi::Error SolveGeneralCudaImpl(
    cudaStream_t stream,
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs)
{
    if (args.size() != 5 || rets.size() != 2) {
        return ffi::Error::InvalidArgument("genejax_hypre_solve_general_cuda expects 5 args, 2 rets");
    }
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    int64_t model_id = *model_id_attr;

    auto co_buf = args.get<ffi::AnyBuffer>(0);
    auto xi_buf = args.get<ffi::AnyBuffer>(1);
    auto lam_buf = args.get<ffi::AnyBuffer>(2);
    auto rhs_buf = args.get<ffi::AnyBuffer>(3);
    auto guess_buf = args.get<ffi::AnyBuffer>(4);
    auto out_sol = rets.get<ffi::AnyBuffer>(0);
    auto out_diag = rets.get<ffi::AnyBuffer>(1);

    int B = (int)co_buf->dimensions()[0];
    int n_pts = (int)co_buf->dimensions()[1];
    int n_inner = (int)xi_buf->dimensions()[0];
    int width = (int)guess_buf->dimensions()[1];

    int dev_id = 0;
    cudaGetDevice(&dev_id);

    double diag[3] = {0, 0, 0};
    std::string err;

    if (g_ipc.active) {
        if (dev_id < 0 || dev_id >= g_ipc.num_workers) {
            return ffi::Error::Internal("CUDA device ordinal exceeds HYPRE IPC worker count");
        }
        std::lock_guard<std::mutex> lk(g_ipc.slot_mu[dev_id]);
        size_t sz_co = (size_t)B * n_pts * sizeof(double);
        size_t sz_xi = (size_t)n_inner * sizeof(double);
        size_t sz_lam = (size_t)B * n_inner * sizeof(double);
        size_t sz_l = (size_t)B * width * sizeof(double);
        size_t off0 = 0;
        size_t off1 = align256(off0 + sz_co);
        size_t off2 = align256(off1 + sz_xi);
        size_t off3 = align256(off2 + sz_lam);
        size_t off4 = align256(off3 + sz_co);
        size_t off_o0 = align256(off4 + sz_l);
        size_t total = align256(off_o0 + sz_l);

        if (!ipc_ensure_staging(dev_id, total, err)) {
            return ffi::Error::Internal(err);
        }
        auto* base = reinterpret_cast<uint8_t*>(g_ipc.staging_ptr[dev_id]);
        cudaMemcpyAsync(base + off0, co_buf->typed_data<double>(), sz_co, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off1, xi_buf->typed_data<double>(), sz_xi, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off2, lam_buf->typed_data<double>(), sz_lam, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off3, rhs_buf->typed_data<double>(), sz_co, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base + off4, guess_buf->typed_data<double>(), sz_l, cudaMemcpyDeviceToDevice, stream);
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));

        WorkerSlot& slot = g_ipc.ctrl->slots[dev_id];
        slot.cmd = IPC_CMD_SOLVE_GENERAL;
        slot.model_id = model_id;
        slot.B = B;
        slot.off_in0 = off0;
        slot.off_in1 = off1;
        slot.off_in2 = off2;
        slot.off_in3 = off3;
        slot.off_in4 = off4;
        slot.off_out0 = off_o0;

        if (!ipc_send_wait_one(dev_id, err)) {
            return ffi::Error::Internal(err);
        }
        std::memcpy(diag, slot.diag, sizeof(diag));
        cudaMemcpyAsync((*out_sol)->typed_data<double>(), base + off_o0, sz_l, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync((*out_diag)->typed_data<double>(), diag, sizeof(diag), cudaMemcpyHostToDevice, stream);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
        return ffi::Error::Success();
    }

    std::lock_guard<std::mutex> lk(g_direct.mu);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));

    bool ok = g_direct.gpu_engine.solve_general(
        model_id, B,
        co_buf->typed_data<double>(),
        xi_buf->typed_data<double>(),
        lam_buf->typed_data<double>(),
        rhs_buf->typed_data<double>(),
        guess_buf->typed_data<double>(),
        (*out_sol)->typed_data<double>(),
        diag, err);
    if (!ok) return ffi::Error::Internal(err);

    cudaMemcpyAsync((*out_diag)->typed_data<double>(), diag, sizeof(diag), cudaMemcpyHostToDevice, stream);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
    return ffi::Error::Success();
}

// ---------------------------------------------------------------------------
// CPU Host XLA FFI Implementations
// ---------------------------------------------------------------------------

static ffi::Error SolveMaxwellCpuImpl(
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs)
{
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    int64_t model_id = *model_id_attr;

    auto co_buf = args.get<ffi::AnyBuffer>(0);
    auto bqn_buf = args.get<ffi::AnyBuffer>(1);
    auto bamp_buf = args.get<ffi::AnyBuffer>(2);
    auto gphi_buf = args.get<ffi::AnyBuffer>(3);
    auto gapar_buf = args.get<ffi::AnyBuffer>(4);
    auto out_phi = rets.get<ffi::AnyBuffer>(0);
    auto out_apar = rets.get<ffi::AnyBuffer>(1);
    auto out_diag = rets.get<ffi::AnyBuffer>(2);

    int B = (int)co_buf->dimensions()[0];
    std::string err;
    std::lock_guard<std::mutex> lk(g_direct.mu);
    bool ok = g_direct.cpu_engine.solve_maxwell(
        model_id, B,
        co_buf->typed_data<double>(),
        bqn_buf->typed_data<double>(),
        bamp_buf->typed_data<double>(),
        gphi_buf->typed_data<double>(),
        gapar_buf->typed_data<double>(),
        (*out_phi)->typed_data<double>(),
        (*out_apar)->typed_data<double>(),
        (*out_diag)->typed_data<double>(),
        err);
    return ok ? ffi::Error::Success() : ffi::Error::Internal(err);
}

static ffi::Error SolveOhmCpuImpl(
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs)
{
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    int64_t model_id = *model_id_attr;

    auto lam_buf = args.get<ffi::AnyBuffer>(0);
    auto bohm_buf = args.get<ffi::AnyBuffer>(1);
    auto gepar_buf = args.get<ffi::AnyBuffer>(2);
    auto out_epar = rets.get<ffi::AnyBuffer>(0);
    auto out_diag = rets.get<ffi::AnyBuffer>(1);

    int B = (int)lam_buf->dimensions()[0];
    std::string err;
    std::lock_guard<std::mutex> lk(g_direct.mu);
    bool ok = g_direct.cpu_engine.solve_ohm(
        model_id, B,
        lam_buf->typed_data<double>(),
        bohm_buf->typed_data<double>(),
        gepar_buf->typed_data<double>(),
        (*out_epar)->typed_data<double>(),
        (*out_diag)->typed_data<double>(),
        err);
    return ok ? ffi::Error::Success() : ffi::Error::Internal(err);
}

static ffi::Error SolveGeneralCpuImpl(
    ffi::RemainingArgs args,
    ffi::RemainingRets rets,
    ffi::Dictionary attrs)
{
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    int64_t model_id = *model_id_attr;

    auto co_buf = args.get<ffi::AnyBuffer>(0);
    auto xi_buf = args.get<ffi::AnyBuffer>(1);
    auto lam_buf = args.get<ffi::AnyBuffer>(2);
    auto rhs_buf = args.get<ffi::AnyBuffer>(3);
    auto guess_buf = args.get<ffi::AnyBuffer>(4);
    auto out_sol = rets.get<ffi::AnyBuffer>(0);
    auto out_diag = rets.get<ffi::AnyBuffer>(1);

    int B = (int)co_buf->dimensions()[0];
    std::string err;
    std::lock_guard<std::mutex> lk(g_direct.mu);
    bool ok = g_direct.cpu_engine.solve_general(
        model_id, B,
        co_buf->typed_data<double>(),
        xi_buf->typed_data<double>(),
        lam_buf->typed_data<double>(),
        rhs_buf->typed_data<double>(),
        guess_buf->typed_data<double>(),
        (*out_sol)->typed_data<double>(),
        (*out_diag)->typed_data<double>(),
        err);
    return ok ? ffi::Error::Success() : ffi::Error::Internal(err);
}

}  // namespace

// ---------------------------------------------------------------------------
// C Management API called from Python (hypre_field.py)
// ---------------------------------------------------------------------------

extern "C" {

int genejax_hypre_init_direct(
    int use_gpu, int device_id, int gpu_aware_mpi, int umpire_pool_mb, int use_mpi_world)
{
    std::lock_guard<std::mutex> lk(g_direct.mu);
    MPI_Comm wcomm = use_mpi_world ? MPI_COMM_WORLD : MPI_COMM_SELF;
    if (use_gpu) {
        g_direct.gpu_engine.ensure_hypre_init(true, device_id, gpu_aware_mpi, umpire_pool_mb, wcomm);
    } else {
        g_direct.cpu_engine.ensure_hypre_init(false, -1, 0, umpire_pool_mb, wcomm);
    }
    return 0;
}

int genejax_hypre_register_direct_model(
    int use_gpu, const uint8_t* blob, size_t blob_bytes, char* err_buf, size_t err_cap)
{
    std::lock_guard<std::mutex> lk(g_direct.mu);
    std::string err;
    bool ok = use_gpu
        ? g_direct.gpu_engine.register_model(blob, blob_bytes, err)
        : g_direct.cpu_engine.register_model(blob, blob_bytes, err);
    if (!ok) {
        if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "%s", err.c_str());
        return 1;
    }
    return 0;
}

void genejax_hypre_unregister_direct_model(int use_gpu, int64_t model_id) {
    std::lock_guard<std::mutex> lk(g_direct.mu);
    if (use_gpu) g_direct.gpu_engine.unregister_model(model_id);
    else g_direct.cpu_engine.unregister_model(model_id);
}

int genejax_hypre_create_ipc_shm(
    const char* shm_name, int num_workers, int gpu_aware_mpi, int umpire_pool_mb,
    char* err_buf, size_t err_cap)
{
    std::lock_guard<std::mutex> lk(g_ipc.init_mu);
    if (g_ipc.active) return 0;
    if (num_workers <= 0 || num_workers > kMaxWorkers) {
        if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "Invalid num_workers=%d", num_workers);
        return 1;
    }
    shm_unlink(shm_name);
    int fd = shm_open(shm_name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "shm_open failed: %s", strerror(errno));
        return 1;
    }
    if (ftruncate(fd, sizeof(IpcControlBlock)) != 0) {
        close(fd);
        shm_unlink(shm_name);
        if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "ftruncate failed: %s", strerror(errno));
        return 1;
    }
    void* ptr = mmap(nullptr, sizeof(IpcControlBlock), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        shm_unlink(shm_name);
        if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "mmap failed: %s", strerror(errno));
        return 1;
    }
    std::memset(ptr, 0, sizeof(IpcControlBlock));
    auto* ctrl = reinterpret_cast<IpcControlBlock*>(ptr);
    ctrl->num_workers = num_workers;
    ctrl->gpu_aware_mpi = gpu_aware_mpi;
    ctrl->umpire_pool_mb = umpire_pool_mb;
    ctrl->ready_count.store(0, std::memory_order_relaxed);
    for (int i = 0; i < num_workers; ++i) {
        ctrl->slots[i].req_seq.store(0, std::memory_order_relaxed);
        ctrl->slots[i].ack_seq.store(0, std::memory_order_relaxed);
    }
    g_ipc.shm_name = shm_name;
    g_ipc.num_workers = num_workers;
    g_ipc.ctrl = ctrl;
    return 0;
}

int genejax_hypre_wait_ipc_ready(int timeout_ms, char* err_buf, size_t err_cap) {
    std::lock_guard<std::mutex> lk(g_ipc.init_mu);
    if (!g_ipc.ctrl) {
        if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "IPC shm not created");
        return 1;
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (g_ipc.ctrl->ready_count.load(std::memory_order_acquire) < g_ipc.num_workers) {
        if (std::chrono::steady_clock::now() >= deadline) {
            if (err_buf && err_cap > 0) {
                std::snprintf(err_buf, err_cap, "Timed out waiting for %d HYPRE IPC workers (ready=%d)",
                              g_ipc.num_workers, g_ipc.ctrl->ready_count.load());
            }
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    shm_unlink(g_ipc.shm_name.c_str());

    int saved_dev = 0;
    cudaGetDevice(&saved_dev);
    for (int w = 0; w < g_ipc.num_workers; ++w) {
        cudaSetDevice(w);
        WorkerSlot& slot = g_ipc.ctrl->slots[w];
        cudaError_t ce = cudaIpcOpenMemHandle(
            &g_ipc.staging_ptr[w], slot.ipc_handle, cudaIpcMemLazyEnablePeerAccess);
        if (ce != cudaSuccess) {
            cudaSetDevice(saved_dev);
            if (err_buf && err_cap > 0) {
                std::snprintf(err_buf, err_cap, "cudaIpcOpenMemHandle(dev=%d) failed: %s",
                              w, cudaGetErrorString(ce));
            }
            return 1;
        }
        g_ipc.staging_bytes[w] = slot.staging_bytes;
    }
    cudaSetDevice(saved_dev);
    g_ipc.active = true;
    return 0;
}

int genejax_hypre_register_ipc_model(
    int num_workers,
    const uint8_t* const* blobs,
    const size_t* blob_sizes,
    char* err_buf,
    size_t err_cap)
{
    if (!g_ipc.active || num_workers != g_ipc.num_workers) {
        if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "IPC pool not active or worker count mismatch");
        return 1;
    }
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(num_workers);
    for (int w = 0; w < num_workers; ++w) locks.emplace_back(g_ipc.slot_mu[w]);

    static std::atomic<uint64_t> reg_counter{1};
    uint64_t tag = reg_counter.fetch_add(1, std::memory_order_relaxed);
    pid_t pid = getpid();

    std::vector<std::string> reg_names(num_workers);
    std::vector<uint32_t> target_seqs(num_workers);

    for (int w = 0; w < num_workers; ++w) {
        char rname[128];
        std::snprintf(rname, sizeof(rname), "/gjx_hreg_%d_%llu_%d", (int)pid, (unsigned long long)tag, w);
        reg_names[w] = rname;
        shm_unlink(rname);
        int fd = shm_open(rname, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0 || ftruncate(fd, (off_t)blob_sizes[w]) != 0) {
            if (fd >= 0) close(fd);
            for (int k = 0; k <= w; ++k) shm_unlink(reg_names[k].c_str());
            if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "Failed creating reg shm");
            return 1;
        }
        void* ptr = mmap(nullptr, blob_sizes[w], PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (ptr == MAP_FAILED) {
            for (int k = 0; k <= w; ++k) shm_unlink(reg_names[k].c_str());
            if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "Failed mapping reg shm");
            return 1;
        }
        std::memcpy(ptr, blobs[w], blob_sizes[w]);
        munmap(ptr, blob_sizes[w]);

        WorkerSlot& slot = g_ipc.ctrl->slots[w];
        slot.cmd = IPC_CMD_REGISTER_MODEL;
        std::snprintf(slot.reg_shm_name, sizeof(slot.reg_shm_name), "%s", rname);
        slot.reg_shm_bytes = blob_sizes[w];
        target_seqs[w] = slot.req_seq.load(std::memory_order_relaxed) + 1;
    }

    for (int w = 0; w < num_workers; ++w) {
        WorkerSlot& slot = g_ipc.ctrl->slots[w];
        slot.req_seq.store(target_seqs[w], std::memory_order_release);
        futex_wake_one(&slot.req_seq);
    }

    int rc = 0;
    for (int w = 0; w < num_workers; ++w) {
        WorkerSlot& slot = g_ipc.ctrl->slots[w];
        futex_wait_eq(&slot.ack_seq, target_seqs[w] - 1);
        shm_unlink(reg_names[w].c_str());
        if (slot.status != 0 && rc == 0) {
            rc = 1;
            if (err_buf && err_cap > 0) {
                std::snprintf(err_buf, err_cap, "[hypre_worker %d] %s", w, slot.err_msg);
            }
        }
    }
    return rc;
}

void genejax_hypre_unregister_ipc_model(int64_t model_id) {
    if (!g_ipc.active) return;
    int n = g_ipc.num_workers;
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(n);
    for (int w = 0; w < n; ++w) locks.emplace_back(g_ipc.slot_mu[w]);

    std::vector<uint32_t> target_seqs(n);
    for (int w = 0; w < n; ++w) {
        WorkerSlot& slot = g_ipc.ctrl->slots[w];
        slot.cmd = IPC_CMD_UNREGISTER_MODEL;
        slot.model_id = model_id;
        target_seqs[w] = slot.req_seq.load(std::memory_order_relaxed) + 1;
        slot.req_seq.store(target_seqs[w], std::memory_order_release);
        futex_wake_one(&slot.req_seq);
    }
    for (int w = 0; w < n; ++w) {
        futex_wait_eq(&g_ipc.ctrl->slots[w].ack_seq, target_seqs[w] - 1);
    }
}

void genejax_hypre_shutdown_ipc() {
    std::lock_guard<std::mutex> lk(g_ipc.init_mu);
    if (!g_ipc.ctrl) return;
    int saved_dev = 0;
    cudaGetDevice(&saved_dev);
    if (g_ipc.active) {
        for (int w = 0; w < g_ipc.num_workers; ++w) {
            if (g_ipc.staging_ptr[w]) {
                cudaSetDevice(w);
                cudaDeviceSynchronize();
                cudaIpcCloseMemHandle(g_ipc.staging_ptr[w]);
                g_ipc.staging_ptr[w] = nullptr;
                g_ipc.staging_bytes[w] = 0;
            }
        }
        std::vector<uint32_t> seqs(g_ipc.num_workers);
        for (int w = 0; w < g_ipc.num_workers; ++w) {
            WorkerSlot& slot = g_ipc.ctrl->slots[w];
            slot.cmd = IPC_CMD_SHUTDOWN;
            seqs[w] = slot.req_seq.load(std::memory_order_relaxed) + 1;
            slot.req_seq.store(seqs[w], std::memory_order_release);
            futex_wake_one(&slot.req_seq);
        }
        for (int w = 0; w < g_ipc.num_workers; ++w) {
            futex_wait_eq(&g_ipc.ctrl->slots[w].ack_seq, seqs[w] - 1);
        }
    }
    cudaSetDevice(saved_dev);
    munmap(g_ipc.ctrl, sizeof(IpcControlBlock));
    g_ipc.ctrl = nullptr;
    g_ipc.active = false;
    g_ipc.num_workers = 0;
}

int genejax_hypre_ipc_is_active() {
    return g_ipc.active ? 1 : 0;
}

void genejax_hypre_shutdown_direct() {
    std::lock_guard<std::mutex> lk(g_direct.mu);
    bool should_finalize_mpi = g_direct.gpu_engine.we_inited_mpi || g_direct.cpu_engine.we_inited_mpi;
    g_direct.gpu_engine.shutdown();
    g_direct.cpu_engine.shutdown();
    if (should_finalize_mpi) {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
            MPI_Finalize();
        }
        g_direct.gpu_engine.we_inited_mpi = false;
        g_direct.cpu_engine.we_inited_mpi = false;
    }
}

}  // extern "C"

// ---------------------------------------------------------------------------
// XLA FFI Handler Symbol Exports
// ---------------------------------------------------------------------------

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_maxwell_cuda,
    SolveMaxwellCudaImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_ohm_cuda,
    SolveOhmCudaImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_general_cuda,
    SolveGeneralCudaImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_maxwell_cpu,
    SolveMaxwellCpuImpl,
    ffi::Ffi::Bind()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_ohm_cpu,
    SolveOhmCpuImpl,
    ffi::Ffi::Bind()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_general_cpu,
    SolveGeneralCpuImpl,
    ffi::Ffi::Bind()
        .RemainingArgs()
        .RemainingRets()
        .Attrs());
