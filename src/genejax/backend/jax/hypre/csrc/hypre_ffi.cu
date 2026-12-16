// XLA FFI CUDA + CPU bindings and C management API for GENEJAX's HYPRE solver.
// Compiles both with nvcc (-DGENEJAX_HYPRE_CUDA) for CUDA+CPU and with a plain
// C++17 compiler (without GENEJAX_HYPRE_CUDA) for CPU-only host fallback.

#include "hypre_engine.hpp"

#include <chrono>
#include <thread>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using namespace genejax_hypre;

namespace {

static std::atomic<int> g_trace_enabled{0};

static inline bool trace_enabled() {
    return g_trace_enabled.load(std::memory_order_relaxed) != 0;
}

static inline double now_ms() {
    static auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct DirectState {
    std::mutex mu;
#ifdef GENEJAX_HYPRE_CUDA
    LocalHypreEngine gpu_engine;
#endif
    LocalHypreEngine cpu_engine;
};

static DirectState g_direct;

#ifdef GENEJAX_HYPRE_CUDA

static inline size_t align256(size_t v) {
    return (v + 255ULL) & ~255ULL;
}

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

struct DeviceSlice {
    void* ptr;
    size_t bytes;
};

// Unified IPC CUDA dispatch shared across Maxwell, Ohm, and General FFI targets.
static ffi::Error dispatch_ipc_cuda(
    cudaStream_t stream,
    int dev_id,
    int32_t cmd,
    int64_t model_id,
    int B,
    const DeviceSlice* ins,
    int n_in,
    const DeviceSlice* outs,
    int n_out,
    double* out_diag_dev,
    int diag_count,
    const char* label)
{
    if (dev_id < 0 || dev_id >= g_ipc.num_workers) {
        return ffi::Error::Internal("CUDA device ordinal exceeds HYPRE IPC worker count");
    }
    double t_enter = trace_enabled() ? now_ms() : 0.0;
    std::lock_guard<std::mutex> lk(g_ipc.slot_mu[dev_id]);

    size_t in_off[5] = {};
    size_t out_off[2] = {};
    size_t cursor = 0;
    for (int i = 0; i < n_in; ++i) {
        in_off[i] = cursor;
        cursor = align256(cursor + ins[i].bytes);
    }
    for (int i = 0; i < n_out; ++i) {
        out_off[i] = cursor;
        cursor = align256(cursor + outs[i].bytes);
    }

    std::string err;
    if (!ipc_ensure_staging(dev_id, cursor, err)) {
        return ffi::Error::Internal(err);
    }
    auto* base = reinterpret_cast<uint8_t*>(g_ipc.staging_ptr[dev_id]);
    for (int i = 0; i < n_in; ++i) {
        cudaMemcpyAsync(base + in_off[i], ins[i].ptr, ins[i].bytes, cudaMemcpyDeviceToDevice, stream);
    }
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));

    double t_w0 = trace_enabled() ? now_ms() : 0.0;
    WorkerSlot& slot = g_ipc.ctrl->slots[dev_id];
    slot.cmd = cmd;
    slot.model_id = model_id;
    slot.B = B;
    slot.off_in0 = in_off[0];
    slot.off_in1 = in_off[1];
    slot.off_in2 = in_off[2];
    slot.off_in3 = in_off[3];
    slot.off_in4 = in_off[4];
    slot.off_out0 = out_off[0];
    slot.off_out1 = out_off[1];

    if (!ipc_send_wait_one(dev_id, err)) {
        return ffi::Error::Internal(err);
    }
    double t_w1 = trace_enabled() ? now_ms() : 0.0;

    double diag[6] = {};
    std::memcpy(diag, slot.diag, (size_t)diag_count * sizeof(double));
    for (int i = 0; i < n_out; ++i) {
        cudaMemcpyAsync(outs[i].ptr, base + out_off[i], outs[i].bytes, cudaMemcpyDeviceToDevice, stream);
    }
    cudaMemcpyAsync(out_diag_dev, diag, (size_t)diag_count * sizeof(double), cudaMemcpyHostToDevice, stream);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));

    if (trace_enabled()) {
        if (diag_count == 6) {
            fprintf(stderr, "[HYPRE_TRACE %s dev=%d B=%d] enter=%.2f worker=%.2fms qn_it=%.0f(%.1e) amp_it=%.0f(%.1e)\n",
                    label, dev_id, B, t_enter, t_w1 - t_w0, diag[2], diag[1], diag[5], diag[4]);
        } else {
            fprintf(stderr, "[HYPRE_TRACE %s dev=%d B=%d] enter=%.2f worker=%.2fms it=%.0f(%.1e)\n",
                    label, dev_id, B, t_enter, t_w1 - t_w0, diag[2], diag[1]);
        }
    }
    return ffi::Error::Success();
}

static ffi::Error SolveMaxwellCudaImpl(
    cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs)
{
    if (args.size() != 5 || rets.size() != 3) {
        return ffi::Error::InvalidArgument("genejax_hypre_solve_maxwell_cuda expects 5 args, 3 rets");
    }
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    int64_t model_id = *model_id_attr;

    auto co = args.get<ffi::AnyBuffer>(0);
    auto bqn = args.get<ffi::AnyBuffer>(1);
    auto bamp = args.get<ffi::AnyBuffer>(2);
    auto gphi = args.get<ffi::AnyBuffer>(3);
    auto gapar = args.get<ffi::AnyBuffer>(4);
    auto ophi = rets.get<ffi::AnyBuffer>(0);
    auto oapar = rets.get<ffi::AnyBuffer>(1);
    auto odiag = rets.get<ffi::AnyBuffer>(2);

    int B = (int)co->dimensions()[0];
    int dev_id = 0;
    cudaGetDevice(&dev_id);

    if (g_ipc.active) {
        size_t sz_g = (size_t)B * co->dimensions()[1] * sizeof(double);
        size_t sz_l = (size_t)B * gphi->dimensions()[1] * sizeof(double);
        DeviceSlice ins[5] = {
            {co->untyped_data(), sz_g}, {bqn->untyped_data(), sz_g}, {bamp->untyped_data(), sz_g},
            {gphi->untyped_data(), sz_l}, {gapar->untyped_data(), sz_l},
        };
        DeviceSlice outs[2] = {{(*ophi)->untyped_data(), sz_l}, {(*oapar)->untyped_data(), sz_l}};
        return dispatch_ipc_cuda(stream, dev_id, IPC_CMD_SOLVE_MAXWELL, model_id, B,
                                 ins, 5, outs, 2, (*odiag)->typed_data<double>(), 6, "MAXWELL");
    }

    std::lock_guard<std::mutex> lk(g_direct.mu);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
    double diag[6] = {};
    std::string err;
    double t0 = trace_enabled() ? now_ms() : 0.0;
    bool ok = g_direct.gpu_engine.solve_maxwell(
        model_id, B, co->typed_data<double>(), bqn->typed_data<double>(), bamp->typed_data<double>(),
        gphi->typed_data<double>(), gapar->typed_data<double>(),
        (*ophi)->typed_data<double>(), (*oapar)->typed_data<double>(), diag, err);
    if (!ok) return ffi::Error::Internal(err);
    cudaMemcpyAsync((*odiag)->typed_data<double>(), diag, sizeof(diag), cudaMemcpyHostToDevice, stream);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
    if (trace_enabled()) {
        fprintf(stderr, "[HYPRE_TRACE MAXWELL_DIR dev=%d B=%d] solve=%.2fms qn_it=%.0f(%.1e) amp_it=%.0f(%.1e)\n",
                dev_id, B, now_ms() - t0, diag[2], diag[1], diag[5], diag[4]);
    }
    return ffi::Error::Success();
}

static ffi::Error SolveOhmCudaImpl(
    cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs)
{
    if (args.size() != 3 || rets.size() != 2) {
        return ffi::Error::InvalidArgument("genejax_hypre_solve_ohm_cuda expects 3 args, 2 rets");
    }
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    int64_t model_id = *model_id_attr;

    auto lam = args.get<ffi::AnyBuffer>(0);
    auto bohm = args.get<ffi::AnyBuffer>(1);
    auto gepar = args.get<ffi::AnyBuffer>(2);
    auto oepar = rets.get<ffi::AnyBuffer>(0);
    auto odiag = rets.get<ffi::AnyBuffer>(1);

    int B = (int)lam->dimensions()[0];
    int dev_id = 0;
    cudaGetDevice(&dev_id);

    if (g_ipc.active) {
        size_t sz_g = (size_t)B * lam->dimensions()[1] * sizeof(double);
        size_t sz_l = (size_t)B * gepar->dimensions()[1] * sizeof(double);
        DeviceSlice ins[3] = {
            {lam->untyped_data(), sz_g}, {bohm->untyped_data(), sz_g}, {gepar->untyped_data(), sz_l},
        };
        DeviceSlice outs[1] = {{(*oepar)->untyped_data(), sz_l}};
        return dispatch_ipc_cuda(stream, dev_id, IPC_CMD_SOLVE_OHM, model_id, B,
                                 ins, 3, outs, 1, (*odiag)->typed_data<double>(), 3, "OHM");
    }

    std::lock_guard<std::mutex> lk(g_direct.mu);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
    double diag[3] = {};
    std::string err;
    double t0 = trace_enabled() ? now_ms() : 0.0;
    bool ok = g_direct.gpu_engine.solve_ohm(
        model_id, B, lam->typed_data<double>(), bohm->typed_data<double>(),
        gepar->typed_data<double>(), (*oepar)->typed_data<double>(), diag, err);
    if (!ok) return ffi::Error::Internal(err);
    cudaMemcpyAsync((*odiag)->typed_data<double>(), diag, sizeof(diag), cudaMemcpyHostToDevice, stream);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
    if (trace_enabled()) {
        fprintf(stderr, "[HYPRE_TRACE OHM_DIR dev=%d B=%d] solve=%.2fms it=%.0f(%.1e)\n",
                dev_id, B, now_ms() - t0, diag[2], diag[1]);
    }
    return ffi::Error::Success();
}

static ffi::Error SolveGeneralCudaImpl(
    cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs)
{
    if (args.size() != 5 || rets.size() != 2) {
        return ffi::Error::InvalidArgument("genejax_hypre_solve_general_cuda expects 5 args, 2 rets");
    }
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    int64_t model_id = *model_id_attr;

    auto co = args.get<ffi::AnyBuffer>(0);
    auto xi = args.get<ffi::AnyBuffer>(1);
    auto lam = args.get<ffi::AnyBuffer>(2);
    auto rhs = args.get<ffi::AnyBuffer>(3);
    auto guess = args.get<ffi::AnyBuffer>(4);
    auto osol = rets.get<ffi::AnyBuffer>(0);
    auto odiag = rets.get<ffi::AnyBuffer>(1);

    int B = (int)co->dimensions()[0];
    int dev_id = 0;
    cudaGetDevice(&dev_id);

    if (g_ipc.active) {
        size_t sz_co = (size_t)B * co->dimensions()[1] * sizeof(double);
        size_t sz_xi = (size_t)xi->dimensions()[0] * sizeof(double);
        size_t sz_lam = (size_t)B * xi->dimensions()[0] * sizeof(double);
        size_t sz_l = (size_t)B * guess->dimensions()[1] * sizeof(double);
        DeviceSlice ins[5] = {
            {co->untyped_data(), sz_co}, {xi->untyped_data(), sz_xi},
            {lam->untyped_data(), sz_lam}, {rhs->untyped_data(), sz_co}, {guess->untyped_data(), sz_l},
        };
        DeviceSlice outs[1] = {{(*osol)->untyped_data(), sz_l}};
        return dispatch_ipc_cuda(stream, dev_id, IPC_CMD_SOLVE_GENERAL, model_id, B,
                                 ins, 5, outs, 1, (*odiag)->typed_data<double>(), 3, "GENERAL");
    }

    std::lock_guard<std::mutex> lk(g_direct.mu);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(ce));
    double diag[3] = {};
    std::string err;
    bool ok = g_direct.gpu_engine.solve_general(
        model_id, B, co->typed_data<double>(), xi->typed_data<double>(),
        lam->typed_data<double>(), rhs->typed_data<double>(), guess->typed_data<double>(),
        (*osol)->typed_data<double>(), diag, err);
    if (!ok) return ffi::Error::Internal(err);
    cudaMemcpyAsync((*odiag)->typed_data<double>(), diag, sizeof(diag), cudaMemcpyHostToDevice, stream);
    ce = cudaGetLastError();
    return (ce == cudaSuccess) ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(ce));
}

#endif  // GENEJAX_HYPRE_CUDA

// ---------------------------------------------------------------------------
// CPU Host XLA FFI Implementations
// ---------------------------------------------------------------------------

static ffi::Error SolveMaxwellCpuImpl(
    ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs)
{
    if (args.size() != 5 || rets.size() != 3) {
        return ffi::Error::InvalidArgument("genejax_hypre_solve_maxwell_cpu expects 5 args, 3 rets");
    }
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    auto co = args.get<ffi::AnyBuffer>(0);
    auto bqn = args.get<ffi::AnyBuffer>(1);
    auto bamp = args.get<ffi::AnyBuffer>(2);
    auto gphi = args.get<ffi::AnyBuffer>(3);
    auto gapar = args.get<ffi::AnyBuffer>(4);
    auto ophi = rets.get<ffi::AnyBuffer>(0);
    auto oapar = rets.get<ffi::AnyBuffer>(1);
    auto odiag = rets.get<ffi::AnyBuffer>(2);

    std::string err;
    std::lock_guard<std::mutex> lk(g_direct.mu);
    bool ok = g_direct.cpu_engine.solve_maxwell(
        *model_id_attr, (int)co->dimensions()[0],
        co->typed_data<double>(), bqn->typed_data<double>(), bamp->typed_data<double>(),
        gphi->typed_data<double>(), gapar->typed_data<double>(),
        (*ophi)->typed_data<double>(), (*oapar)->typed_data<double>(),
        (*odiag)->typed_data<double>(), err);
    return ok ? ffi::Error::Success() : ffi::Error::Internal(err);
}

static ffi::Error SolveOhmCpuImpl(
    ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs)
{
    if (args.size() != 3 || rets.size() != 2) {
        return ffi::Error::InvalidArgument("genejax_hypre_solve_ohm_cpu expects 3 args, 2 rets");
    }
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    auto lam = args.get<ffi::AnyBuffer>(0);
    auto bohm = args.get<ffi::AnyBuffer>(1);
    auto gepar = args.get<ffi::AnyBuffer>(2);
    auto oepar = rets.get<ffi::AnyBuffer>(0);
    auto odiag = rets.get<ffi::AnyBuffer>(1);

    std::string err;
    std::lock_guard<std::mutex> lk(g_direct.mu);
    bool ok = g_direct.cpu_engine.solve_ohm(
        *model_id_attr, (int)lam->dimensions()[0],
        lam->typed_data<double>(), bohm->typed_data<double>(), gepar->typed_data<double>(),
        (*oepar)->typed_data<double>(), (*odiag)->typed_data<double>(), err);
    return ok ? ffi::Error::Success() : ffi::Error::Internal(err);
}

static ffi::Error SolveGeneralCpuImpl(
    ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs)
{
    if (args.size() != 5 || rets.size() != 2) {
        return ffi::Error::InvalidArgument("genejax_hypre_solve_general_cpu expects 5 args, 2 rets");
    }
    auto model_id_attr = attrs.get<int64_t>("model_id");
    if (!model_id_attr) return model_id_attr.error();
    auto co = args.get<ffi::AnyBuffer>(0);
    auto xi = args.get<ffi::AnyBuffer>(1);
    auto lam = args.get<ffi::AnyBuffer>(2);
    auto rhs = args.get<ffi::AnyBuffer>(3);
    auto guess = args.get<ffi::AnyBuffer>(4);
    auto osol = rets.get<ffi::AnyBuffer>(0);
    auto odiag = rets.get<ffi::AnyBuffer>(1);

    std::string err;
    std::lock_guard<std::mutex> lk(g_direct.mu);
    bool ok = g_direct.cpu_engine.solve_general(
        *model_id_attr, (int)co->dimensions()[0],
        co->typed_data<double>(), xi->typed_data<double>(), lam->typed_data<double>(),
        rhs->typed_data<double>(), guess->typed_data<double>(),
        (*osol)->typed_data<double>(), (*odiag)->typed_data<double>(), err);
    return ok ? ffi::Error::Success() : ffi::Error::Internal(err);
}

}  // namespace

// ---------------------------------------------------------------------------
// C Management API called from Python (genejax.backend.jax.hypre)
// ---------------------------------------------------------------------------

extern "C" {

void genejax_hypre_set_trace(int enabled) {
    g_trace_enabled.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

int genejax_hypre_has_cuda() {
#ifdef GENEJAX_HYPRE_CUDA
    return 1;
#else
    return 0;
#endif
}

int genejax_hypre_init_direct(
    int use_gpu, int device_id, int gpu_aware_mpi, int umpire_pool_mb, int use_mpi_world)
{
    std::lock_guard<std::mutex> lk(g_direct.mu);
    MPI_Comm wcomm = use_mpi_world ? MPI_COMM_WORLD : MPI_COMM_SELF;
    std::string err;
    if (use_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
        return g_direct.gpu_engine.ensure_hypre_init(true, device_id, gpu_aware_mpi, umpire_pool_mb, wcomm, err) ? 0 : 1;
#else
        return 1;
#endif
    }
    return g_direct.cpu_engine.ensure_hypre_init(false, -1, 0, umpire_pool_mb, wcomm, err) ? 0 : 1;
}

int genejax_hypre_register_direct_model(
    int use_gpu, const uint8_t* blob, size_t blob_bytes, char* err_buf, size_t err_cap)
{
    std::lock_guard<std::mutex> lk(g_direct.mu);
    std::string err;
    bool ok = false;
    if (use_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
        ok = g_direct.gpu_engine.register_model(blob, blob_bytes, err);
#else
        err = "GPU model registration requested in CPU-only HYPRE build";
#endif
    } else {
        ok = g_direct.cpu_engine.register_model(blob, blob_bytes, err);
    }
    if (!ok) {
        if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "%s", err.c_str());
        return 1;
    }
    return 0;
}

void genejax_hypre_unregister_direct_model(int use_gpu, int64_t model_id) {
    std::lock_guard<std::mutex> lk(g_direct.mu);
    if (use_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
        g_direct.gpu_engine.unregister_model(model_id);
#endif
    } else {
        g_direct.cpu_engine.unregister_model(model_id);
    }
}

int genejax_hypre_direct_model_count(int use_gpu) {
    std::lock_guard<std::mutex> lk(g_direct.mu);
    if (use_gpu) {
#ifdef GENEJAX_HYPRE_CUDA
        return (int)g_direct.gpu_engine.model_count();
#else
        return 0;
#endif
    }
    return (int)g_direct.cpu_engine.model_count();
}

void genejax_hypre_shutdown_direct() {
    std::lock_guard<std::mutex> lk(g_direct.mu);
    bool should_finalize_mpi = g_direct.cpu_engine.we_inited_mpi;
#ifdef GENEJAX_HYPRE_CUDA
    should_finalize_mpi = should_finalize_mpi || g_direct.gpu_engine.we_inited_mpi;
    g_direct.gpu_engine.shutdown();
#endif
    g_direct.cpu_engine.shutdown();
    if (should_finalize_mpi) {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) MPI_Finalize();
#ifdef GENEJAX_HYPRE_CUDA
        g_direct.gpu_engine.we_inited_mpi = false;
#endif
        g_direct.cpu_engine.we_inited_mpi = false;
    }
}

#ifdef GENEJAX_HYPRE_CUDA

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
    int num_workers, const uint8_t* const* blobs, const size_t* blob_sizes, char* err_buf, size_t err_cap)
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
            if (err_buf && err_cap > 0) std::snprintf(err_buf, err_cap, "[hypre_worker %d] %s", w, slot.err_msg);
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

#else  // !GENEJAX_HYPRE_CUDA

int genejax_hypre_ipc_is_active() { return 0; }
void genejax_hypre_shutdown_ipc() {}
void genejax_hypre_unregister_ipc_model(int64_t) {}

#endif  // GENEJAX_HYPRE_CUDA

}  // extern "C"

// ---------------------------------------------------------------------------
// XLA FFI Handler Symbol Exports
// ---------------------------------------------------------------------------

#ifdef GENEJAX_HYPRE_CUDA

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_maxwell_cuda, SolveMaxwellCudaImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().RemainingArgs().RemainingRets().Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_ohm_cuda, SolveOhmCudaImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().RemainingArgs().RemainingRets().Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_general_cuda, SolveGeneralCudaImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().RemainingArgs().RemainingRets().Attrs());

#endif  // GENEJAX_HYPRE_CUDA

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_maxwell_cpu, SolveMaxwellCpuImpl,
    ffi::Ffi::Bind().RemainingArgs().RemainingRets().Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_ohm_cpu, SolveOhmCpuImpl,
    ffi::Ffi::Bind().RemainingArgs().RemainingRets().Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    genejax_hypre_solve_general_cpu, SolveGeneralCpuImpl,
    ffi::Ffi::Bind().RemainingArgs().RemainingRets().Attrs());
