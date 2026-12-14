// Persistent multi-GPU MPI + CUDA IPC worker process for single-host multi-GPU
// GENEJAX HYPRE XLA FFI execution.
//
// Each MPI rank owns one GPU, its own process-global HYPRE _hypre_handle and
// Umpire device pool, and a persistent CUDA IPC staging buffer mapped by the
// parent JAX process for zero-PCIe (~20 us D2D) same-GPU transfers.
// Also enables true distributed MPI RZ solves (MPI_Comm_split) even from a
// single-process JAX run.

#include "_hypre_common.hpp"

#include <csignal>
#include <sched.h>
#include <sys/prctl.h>

using namespace genejax_hypre;

static volatile sig_atomic_t g_stop_requested = 0;

static void handle_signal(int) {
    g_stop_requested = 1;
}

// If an interactive SLURM step masked all spawned workers onto fewer CPUs than
// workers (e.g. SLURM_CPU_BIND=core 0), try widening to available CPUs so all
// per-GPU MPI workers launch CUDA kernels without CPU core contention.
static void relax_worker_cpu_affinity(int rank, int nprocs) {
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return;
    if (CPU_COUNT(&cur) >= nprocs) return;
    long n_onln = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_onln <= 1) return;
    int cap = (int)std::min<long>(n_onln, CPU_SETSIZE);
    cpu_set_t wide;
    CPU_ZERO(&wide);
    for (int c = 0; c < cap; ++c) CPU_SET(c, &wide);
    if (sched_setaffinity(0, sizeof(wide), &wide) == 0) {
        // Pin each worker cleanly to a distinct core stride if plenty of cores exist.
        if (cap >= nprocs * 2) {
            cpu_set_t single;
            CPU_ZERO(&single);
            int stride = std::max(1, (cap / 2) / nprocs);
            int base = (rank * stride) % cap;
            for (int c = base; c < std::min(cap, base + stride); ++c) CPU_SET(c, &single);
            sched_setaffinity(0, sizeof(single), &single);
        }
    }
}

int main(int argc, char** argv) {
    // Automatically exit if parent JAX process dies unexpectedly (no orphans!).
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGINT, handle_signal);

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <shm_name>\n", argv[0]);
        return 1;
    }
    const char* shm_name = argv[1];

    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    relax_worker_cpu_affinity(rank, nprocs);

    int shm_fd = shm_open(shm_name, O_RDWR, 0600);
    if (shm_fd < 0) {
        fprintf(stderr, "[hypre_worker %d] shm_open(%s) failed: %s\n", rank, shm_name, strerror(errno));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    void* shm_ptr = mmap(nullptr, sizeof(IpcControlBlock), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    close(shm_fd);
    if (shm_ptr == MAP_FAILED) {
        fprintf(stderr, "[hypre_worker %d] mmap failed: %s\n", rank, strerror(errno));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    auto* ctrl = reinterpret_cast<IpcControlBlock*>(shm_ptr);
    if (rank >= kMaxWorkers || rank >= ctrl->num_workers) {
        fprintf(stderr, "[hypre_worker %d] rank exceeds num_workers=%d\n", rank, ctrl->num_workers);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int dev_count = 0;
    cudaError_t ce = cudaGetDeviceCount(&dev_count);
    if (ce != cudaSuccess || rank >= dev_count) {
        fprintf(stderr, "[hypre_worker %d] invalid CUDA device (count=%d): %s\n",
                rank, dev_count, cudaGetErrorString(ce));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    LocalHypreEngine engine;
    engine.ensure_hypre_init(true, rank, ctrl->gpu_aware_mpi, ctrl->umpire_pool_mb, MPI_COMM_WORLD);

    // Allocate initial 16 MB CUDA IPC staging buffer on this worker's GPU.
    void* d_staging = nullptr;
    size_t staging_bytes = 16ULL * 1024ULL * 1024ULL;
    ce = cudaMalloc(&d_staging, staging_bytes);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[hypre_worker %d] initial cudaMalloc failed: %s\n", rank, cudaGetErrorString(ce));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    WorkerSlot& slot = ctrl->slots[rank];
    ce = cudaIpcGetMemHandle(&slot.ipc_handle, d_staging);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[hypre_worker %d] cudaIpcGetMemHandle failed: %s\n", rank, cudaGetErrorString(ce));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    slot.staging_bytes = staging_bytes;
    slot.status = 0;
    slot.err_msg[0] = '\0';

    MPI_Barrier(MPI_COMM_WORLD);
    ctrl->ready_count.fetch_add(1, std::memory_order_release);

    uint32_t last_seq = slot.ack_seq.load(std::memory_order_relaxed);
    bool running = true;

    while (running && !g_stop_requested) {
        futex_wait_eq(&slot.req_seq, last_seq);
        if (g_stop_requested) break;
        uint32_t seq = slot.req_seq.load(std::memory_order_acquire);
        if (seq == last_seq) continue;

        int32_t cmd = slot.cmd;
        std::string err;
        bool ok = true;
        slot.status = 0;
        slot.err_msg[0] = '\0';

        if (cmd == IPC_CMD_SHUTDOWN) {
            running = false;
        } else if (cmd == IPC_CMD_RESIZE_STAGING) {
            size_t want_bytes = slot.staging_bytes;
            if (d_staging) {
                cudaDeviceSynchronize();
                cudaFree(d_staging);
                d_staging = nullptr;
            }
            ce = cudaMalloc(&d_staging, want_bytes);
            if (ce != cudaSuccess) {
                ok = false;
                err = std::string("worker cudaMalloc resize failed: ") + cudaGetErrorString(ce);
            } else {
                ce = cudaIpcGetMemHandle(&slot.ipc_handle, d_staging);
                if (ce != cudaSuccess) {
                    ok = false;
                    err = std::string("worker cudaIpcGetMemHandle failed: ") + cudaGetErrorString(ce);
                } else {
                    staging_bytes = want_bytes;
                }
            }
        } else if (cmd == IPC_CMD_REGISTER_MODEL) {
            int rfd = shm_open(slot.reg_shm_name, O_RDONLY, 0600);
            if (rfd < 0) {
                ok = false;
                err = std::string("worker shm_open reg failed: ") + strerror(errno);
            } else {
                void* rptr = mmap(nullptr, slot.reg_shm_bytes, PROT_READ, MAP_SHARED, rfd, 0);
                close(rfd);
                if (rptr == MAP_FAILED) {
                    ok = false;
                    err = std::string("worker mmap reg failed: ") + strerror(errno);
                } else {
                    ok = engine.register_model(
                        reinterpret_cast<const uint8_t*>(rptr), slot.reg_shm_bytes, err);
                    munmap(rptr, slot.reg_shm_bytes);
                }
            }
        } else if (cmd == IPC_CMD_UNREGISTER_MODEL) {
            engine.unregister_model(slot.model_id);
        } else if (cmd == IPC_CMD_SOLVE_MAXWELL) {
            auto* base = reinterpret_cast<uint8_t*>(d_staging);
            ok = engine.solve_maxwell(
                slot.model_id, slot.B,
                reinterpret_cast<const double*>(base + slot.off_in0),
                reinterpret_cast<const double*>(base + slot.off_in1),
                reinterpret_cast<const double*>(base + slot.off_in2),
                reinterpret_cast<const double*>(base + slot.off_in3),
                reinterpret_cast<const double*>(base + slot.off_in4),
                reinterpret_cast<double*>(base + slot.off_out0),
                reinterpret_cast<double*>(base + slot.off_out1),
                slot.diag, err);
        } else if (cmd == IPC_CMD_SOLVE_OHM) {
            auto* base = reinterpret_cast<uint8_t*>(d_staging);
            ok = engine.solve_ohm(
                slot.model_id, slot.B,
                reinterpret_cast<const double*>(base + slot.off_in0),
                reinterpret_cast<const double*>(base + slot.off_in1),
                reinterpret_cast<const double*>(base + slot.off_in2),
                reinterpret_cast<double*>(base + slot.off_out0),
                slot.diag, err);
        } else if (cmd == IPC_CMD_SOLVE_GENERAL) {
            auto* base = reinterpret_cast<uint8_t*>(d_staging);
            ok = engine.solve_general(
                slot.model_id, slot.B,
                reinterpret_cast<const double*>(base + slot.off_in0),
                reinterpret_cast<const double*>(base + slot.off_in1),
                reinterpret_cast<const double*>(base + slot.off_in2),
                reinterpret_cast<const double*>(base + slot.off_in3),
                reinterpret_cast<const double*>(base + slot.off_in4),
                reinterpret_cast<double*>(base + slot.off_out0),
                slot.diag, err);
        } else {
            ok = false;
            err = "Unknown IPC command";
        }

        if (!ok) {
            slot.status = 1;
            std::snprintf(slot.err_msg, sizeof(slot.err_msg), "%s", err.c_str());
        }
        last_seq = seq;
        slot.ack_seq.store(seq, std::memory_order_release);
        futex_wake_one(&slot.ack_seq);
    }

    if (d_staging) {
        cudaDeviceSynchronize();
        cudaFree(d_staging);
        d_staging = nullptr;
    }
    engine.shutdown();
    munmap(shm_ptr, sizeof(IpcControlBlock));
    MPI_Finalize();
    return 0;
}
