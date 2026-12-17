#pragma once

#include <cstdint>
#include <string>

namespace cdt4d {

// Returns true if an Apple Metal GPU device is available and compiles kernels.
bool cdt4d_metal_available(std::string* dev_name_out = nullptr);

// Exact double-float (df64 = hi + lo FP32 pair) dual-graph lazy random-walk
// return probability offload on Apple Silicon Metal with unified shared buffers.
// Returns true on success, or false to fall back transparently to CPU.
bool cdt4d_metal_return_prob(
    int n4,
    const int32_t* nb5_compact,
    int sigma_max,
    const int32_t* origins_compact,
    int n_origins,
    double* pret_out);

// Release persistent Metal buffers, pipelines, and command queue cleanly.
void cdt4d_metal_shutdown();

} // namespace cdt4d
