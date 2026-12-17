#include "cdt4d_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace cdt4d {

namespace {

constexpr int CDT4D_CUDA_BATCH = 16;
constexpr int CDT4D_BLOCK_THREADS = 256;
constexpr size_t CDT4D_VRAM_RESERVE_BYTES = 96ULL << 20; // Always leave >= 96 MiB free VRAM
static_assert(CDT4D_CUDA_BATCH <= 32, "Seed/accum kernels launch 1 warp (32 threads)");

__global__ void k_seed_origins(
    int n4,
    int batch,
    const int32_t* __restrict__ origins,
    int base,
    double* __restrict__ p0) {
    const int j = threadIdx.x;
    if (j < batch) {
        const int32_t s0 = origins[base + j];
        if (s0 >= 0 && s0 < n4) {
            p0[static_cast<size_t>(j) * n4 + s0] = 1.0;
        }
    }
}

__global__ void k_diffuse_step_fp64(
    int n4,
    int batch,
    const int32_t* __restrict__ nb5,
    const double* __restrict__ p0,
    double* __restrict__ p1) {
    const int u = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (u >= n4) return;

    const size_t n4z = static_cast<size_t>(n4);
    const size_t idx5 = static_cast<size_t>(u) * 5ULL;
    const int32_t nb0 = __ldg(&nb5[idx5 + 0]);
    const int32_t nb1 = __ldg(&nb5[idx5 + 1]);
    const int32_t nb2 = __ldg(&nb5[idx5 + 2]);
    const int32_t nb3 = __ldg(&nb5[idx5 + 3]);
    const int32_t nb4 = __ldg(&nb5[idx5 + 4]);

    for (int j = 0; j < batch; ++j) {
        const double* __restrict__ base0 = p0 + static_cast<size_t>(j) * n4z;
        const double c = base0[u];
        const double nb_sum = base0[nb0] + base0[nb1] + base0[nb2] + base0[nb3] + base0[nb4];
        p1[static_cast<size_t>(j) * n4z + u] = 0.5 * c + 0.1 * nb_sum;
    }
}

__global__ void k_accum_return_fp64(
    int n4,
    int batch,
    const int32_t* __restrict__ origins,
    int base,
    int total_K,
    const double* __restrict__ p0,
    double* __restrict__ d_pret,
    int sig) {
    if (threadIdx.x != 0) return;
    double sum = 0.0;
    const size_t n4z = static_cast<size_t>(n4);
    for (int j = 0; j < batch; ++j) {
        const int32_t s0 = origins[base + j];
        if (s0 >= 0 && s0 < n4) {
            sum += p0[static_cast<size_t>(j) * n4z + s0];
        }
    }
    d_pret[sig] += sum / static_cast<double>(total_K);
}

struct CudaCtxState {
    std::mutex mu;
    bool inited = false;
    bool broken = false;
    std::string dev_name;
    cudaStream_t stream = nullptr;

    int32_t* d_nb5 = nullptr;
    size_t cap_nb5_bytes = 0;

    double* d_p0 = nullptr;
    double* d_p1 = nullptr;
    size_t cap_p_bytes = 0;

    int32_t* d_orig = nullptr;
    size_t cap_orig_bytes = 0;

    double* d_pret = nullptr;
    size_t cap_pret_bytes = 0;

    bool ensure_init_locked() {
        if (broken) return false;
        if (inited) return true;

        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
            broken = true;
            return false;
        }
        if (cudaSetDevice(0) != cudaSuccess) {
            broken = true;
            return false;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major < 6) {
            broken = true;
            return false;
        }
        dev_name = prop.name;

        int low_p = 0, high_p = 0;
        if (cudaDeviceGetStreamPriorityRange(&low_p, &high_p) == cudaSuccess) {
            if (cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, low_p) != cudaSuccess) {
                (void)cudaGetLastError();
                stream = nullptr;
            }
        } else {
            (void)cudaGetLastError();
        }
        if (!stream && cudaStreamCreate(&stream) != cudaSuccess) {
            (void)cudaGetLastError();
            broken = true;
            return false;
        }
        (void)cudaGetLastError();
        inited = true;
        return true;
    }

    template <typename T>
    bool ensure_buf_locked(T*& ptr, size_t& cap_bytes, size_t need_bytes) {
        if (cap_bytes >= need_bytes) return true;
        const size_t new_cap = need_bytes + (need_bytes / 6); // +16% slack to avoid churn

        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        const size_t delta = (new_cap > cap_bytes) ? (new_cap - cap_bytes) : 0;
        if (free_b < delta + CDT4D_VRAM_RESERVE_BYTES) {
            return false; // Leave VRAM headroom for co-located inference servers
        }
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap_bytes = 0;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), new_cap) != cudaSuccess) {
            (void)cudaGetLastError();
            ptr = nullptr;
            cap_bytes = 0;
            return false;
        }
        cap_bytes = new_cap;
        return true;
    }

    void free_all_locked() {
        if (d_nb5) { cudaFree(d_nb5); d_nb5 = nullptr; cap_nb5_bytes = 0; }
        if (d_p0) { cudaFree(d_p0); d_p0 = nullptr; }
        if (d_p1) { cudaFree(d_p1); d_p1 = nullptr; }
        cap_p_bytes = 0;
        if (d_orig) { cudaFree(d_orig); d_orig = nullptr; cap_orig_bytes = 0; }
        if (d_pret) { cudaFree(d_pret); d_pret = nullptr; cap_pret_bytes = 0; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        inited = false;
    }
};

CudaCtxState& ctx() {
    static CudaCtxState instance;
    return instance;
}

} // namespace

bool cdt4d_cuda_available(std::string* dev_name_out) {
    CudaCtxState& st = ctx();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_init_locked()) return false;
    if (dev_name_out) *dev_name_out = st.dev_name;
    return true;
}

bool cdt4d_cuda_return_prob(
    int n4,
    const int32_t* nb5_compact,
    int sigma_max,
    const int32_t* origins_compact,
    int n_origins,
    double* pret_out) {
    if (n4 <= 0 || sigma_max <= 0 || n_origins <= 0 || !nb5_compact || !origins_compact || !pret_out) {
        return false;
    }

    CudaCtxState& st = ctx();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_init_locked()) return false;
    (void)cudaGetLastError(); // Clear any prior thread-local CUDA error before queuing

    auto fail_sync = [&]() -> bool {
        if (st.stream) (void)cudaStreamSynchronize(st.stream);
        (void)cudaGetLastError();
        return false;
    };

    const size_t need_nb5 = static_cast<size_t>(n4) * 5ULL * sizeof(int32_t);
    const int batch_cap = std::min(CDT4D_CUDA_BATCH, n_origins);
    const size_t need_p = static_cast<size_t>(batch_cap) * static_cast<size_t>(n4) * sizeof(double);
    const size_t need_orig = static_cast<size_t>(n_origins) * sizeof(int32_t);
    const size_t need_pret = static_cast<size_t>(sigma_max + 1) * sizeof(double);

    // Ensure device memory cleanly within VRAM headroom
    if (!st.ensure_buf_locked(st.d_nb5, st.cap_nb5_bytes, need_nb5)) return fail_sync();
    if (st.cap_p_bytes < need_p) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return fail_sync();
        const size_t new_cap = need_p + (need_p / 6);
        const size_t delta = (new_cap > st.cap_p_bytes) ? (2ULL * (new_cap - st.cap_p_bytes)) : 0;
        if (free_b < delta + CDT4D_VRAM_RESERVE_BYTES) return false;
        if (st.d_p0) { cudaFree(st.d_p0); st.d_p0 = nullptr; }
        if (st.d_p1) { cudaFree(st.d_p1); st.d_p1 = nullptr; }
        st.cap_p_bytes = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&st.d_p0), new_cap) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&st.d_p1), new_cap) != cudaSuccess) {
            if (st.d_p0) { cudaFree(st.d_p0); st.d_p0 = nullptr; }
            if (st.d_p1) { cudaFree(st.d_p1); st.d_p1 = nullptr; }
            return fail_sync();
        }
        st.cap_p_bytes = new_cap;
    }
    if (!st.ensure_buf_locked(st.d_orig, st.cap_orig_bytes, need_orig)) return fail_sync();
    if (!st.ensure_buf_locked(st.d_pret, st.cap_pret_bytes, need_pret)) return fail_sync();

    if (cudaMemcpyAsync(st.d_nb5, nb5_compact, need_nb5, cudaMemcpyHostToDevice, st.stream) != cudaSuccess) return fail_sync();
    if (cudaMemcpyAsync(st.d_orig, origins_compact, need_orig, cudaMemcpyHostToDevice, st.stream) != cudaSuccess) return fail_sync();
    if (cudaMemsetAsync(st.d_pret, 0, need_pret, st.stream) != cudaSuccess) return fail_sync();

    const int grid_x = (n4 - 1) / CDT4D_BLOCK_THREADS + 1;
    double* cur_p0 = st.d_p0;
    double* cur_p1 = st.d_p1;

    for (int base = 0; base < n_origins; base += CDT4D_CUDA_BATCH) {
        const int cnt = std::min(CDT4D_CUDA_BATCH, n_origins - base);
        const size_t active_p_bytes = static_cast<size_t>(cnt) * static_cast<size_t>(n4) * sizeof(double);
        if (cudaMemsetAsync(cur_p0, 0, active_p_bytes, st.stream) != cudaSuccess) return fail_sync();
        k_seed_origins<<<1, 32, 0, st.stream>>>(n4, cnt, st.d_orig, base, cur_p0);

        for (int sig = 1; sig <= sigma_max; ++sig) {
            k_diffuse_step_fp64<<<grid_x, CDT4D_BLOCK_THREADS, 0, st.stream>>>(n4, cnt, st.d_nb5, cur_p0, cur_p1);
            std::swap(cur_p0, cur_p1);
            k_accum_return_fp64<<<1, 32, 0, st.stream>>>(n4, cnt, st.d_orig, base, n_origins, cur_p0, st.d_pret, sig);
        }
    }

    if (cudaGetLastError() != cudaSuccess) return fail_sync();
    if (cudaMemcpyAsync(pret_out, st.d_pret, need_pret, cudaMemcpyDeviceToHost, st.stream) != cudaSuccess) return fail_sync();
    if (cudaStreamSynchronize(st.stream) != cudaSuccess) return fail_sync();
    pret_out[0] = 1.0;
    return true;
}

void cdt4d_cuda_shutdown() {
    CudaCtxState& st = ctx();
    std::lock_guard<std::mutex> lk(st.mu);
    st.free_all_locked();
}

} // namespace cdt4d
