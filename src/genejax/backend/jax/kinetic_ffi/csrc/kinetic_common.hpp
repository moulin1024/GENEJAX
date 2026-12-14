#pragma once

// Shared constants, kernel mode/flag structs, and process-wide host residual
// buffer storage for the unified CUDA + CPU kinetic XLA FFI backend.

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef GENEJAX_KINETIC_CUDA
#include <cuda_runtime.h>
#endif

namespace genejax_kinetic {

constexpr int kBlockSize = 256;
constexpr int kMaxMapCache = 32;
constexpr int kMaxSpecies = 8;

// Fixed positional argument count before per-mode extra arguments:
// 0..15: f, f_lower, f_upper, vp_lo, vp_hi, csr_indptr, csr_indices, csr_data,
//        neighbors, geom, fields_packed, coll_params, species_params, vp, mu, scalars
// 16..18: f_ghost, f_ghost_lower, f_ghost_upper
constexpr int kExtraArgOffset = 19;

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
    int use_skew;
};

inline uint64_t make_host_key(int64_t handle_id, int device_id) {
    return (static_cast<uint64_t>(handle_id) << 16)
         | static_cast<uint64_t>(device_id & 0xffff);
}

inline std::mutex& host_mutex() {
    static std::mutex m;
    return m;
}

inline std::unordered_map<uint64_t, std::vector<double>>& cpu_host_buffers() {
    static std::unordered_map<uint64_t, std::vector<double>> map;
    return map;
}

inline double* lookup_cpu_host_residual(int64_t handle_id, int device_id, size_t needed_elems) {
    std::lock_guard<std::mutex> lock(host_mutex());
    const uint64_t key = make_host_key(handle_id, device_id);
    auto& vec = cpu_host_buffers()[key];
    if (vec.size() < needed_elems) {
        vec.resize(needed_elems, 0.0);
    }
    return vec.data();
}

#ifdef GENEJAX_KINETIC_CUDA

struct DeviceCopyContext {
    cudaStream_t h2d_stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t h2d_done[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t comp_done[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t d2h_done[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t stage_start = nullptr;
    cudaEvent_t stage_end = nullptr;
};

struct CudaHostResidualEntry {
    int device_id = -1;
    void* host_ptr = nullptr;
    size_t total_bytes = 0;
};

inline std::unordered_map<int, DeviceCopyContext>& cuda_device_ctx() {
    static std::unordered_map<int, DeviceCopyContext> map;
    return map;
}

inline std::unordered_map<uint64_t, CudaHostResidualEntry>& cuda_host_buffers() {
    static std::unordered_map<uint64_t, CudaHostResidualEntry> map;
    return map;
}

inline DeviceCopyContext* get_device_copy_ctx(int device_id) {
    std::lock_guard<std::mutex> lock(host_mutex());
    auto& ctx_map = cuda_device_ctx();
    auto it = ctx_map.find(device_id);
    if (it != ctx_map.end()) return &it->second;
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
    auto res = ctx_map.emplace(device_id, ctx);
    return &res.first->second;
}

inline void* lookup_cuda_host_residual(int64_t handle_id, int device_id, size_t needed_bytes) {
    std::lock_guard<std::mutex> lock(host_mutex());
    auto& buffers = cuda_host_buffers();
    const uint64_t key = make_host_key(handle_id, device_id);
    auto it = buffers.find(key);
    if (it != buffers.end() && it->second.total_bytes >= needed_bytes) {
        return it->second.host_ptr;
    }
    if (it != buffers.end() && it->second.host_ptr != nullptr) {
        cudaFreeHost(it->second.host_ptr);
        buffers.erase(it);
    }
    void* ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, needed_bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) return nullptr;
    buffers[key] = CudaHostResidualEntry{device_id, ptr, needed_bytes};
    return ptr;
}

#endif  // GENEJAX_KINETIC_CUDA

inline void free_host_residual_all(int64_t handle_id) {
    std::lock_guard<std::mutex> lock(host_mutex());
    auto& cpu_map = cpu_host_buffers();
    for (auto it = cpu_map.begin(); it != cpu_map.end();) {
        if (static_cast<int64_t>(it->first >> 16) == handle_id) {
            it = cpu_map.erase(it);
        } else {
            ++it;
        }
    }
#ifdef GENEJAX_KINETIC_CUDA
    auto& cuda_map = cuda_host_buffers();
    for (auto it = cuda_map.begin(); it != cuda_map.end();) {
        if (static_cast<int64_t>(it->first >> 16) == handle_id) {
            if (it->second.host_ptr != nullptr) {
                cudaSetDevice(it->second.device_id);
                cudaDeviceSynchronize();
                cudaFreeHost(it->second.host_ptr);
            }
            it = cuda_map.erase(it);
        } else {
            ++it;
        }
    }
#endif
}

}  // namespace genejax_kinetic
