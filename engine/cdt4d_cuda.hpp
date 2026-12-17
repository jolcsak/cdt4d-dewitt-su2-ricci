#pragma once

#include <cstdint>
#include <string>

namespace cdt4d {

// Returns true if a CUDA device (>= compute 6.0 for native FP64) is usable.
bool cdt4d_cuda_available(std::string* dev_name_out = nullptr);

// Exact FP64 dual-graph lazy random-walk return probability offload on a
// low-priority CUDA stream, respecting a strict free-VRAM safety floor so
// co-located inference servers (llama.cpp / ComfyUI) are never starved.
// Returns true on success, or false to fall back transparently to CPU.
bool cdt4d_cuda_return_prob(
    int n4,
    const int32_t* nb5_compact,
    int sigma_max,
    const int32_t* origins_compact,
    int n_origins,
    double* pret_out);

// Release persistent CUDA buffers and stream before process exit.
void cdt4d_cuda_shutdown();

} // namespace cdt4d
