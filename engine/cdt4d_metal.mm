#include "cdt4d_metal.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>

namespace cdt4d {

namespace {

constexpr int CDT4D_METAL_BATCH = 16;

static const char* kCdt4dMetalSource = R"MTL(
#include <metal_stdlib>
using namespace metal;

inline float2 two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

inline float2 df_add(float2 a, float2 b) {
    float2 s = two_sum(a.x, b.x);
    float2 t = two_sum(a.y, b.y);
    s.y += t.x;
    s = two_sum(s.x, s.y);
    s.y += t.y;
    return two_sum(s.x, s.y);
}

inline float2 two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

inline float2 df_mul(float2 a, float2 b) {
    float2 p = two_prod(a.x, b.x);
    p.y += fma(a.x, b.y, a.y * b.x);
    return two_sum(p.x, p.y);
}

// IEEE-754 double(0.1) split cleanly as high + low float32:
// float(0.1) = 0x1.99999ap-4f, remainder = -0x1.99999ap-30f
constant float K01_HI = 0x1.99999ap-4f;
constant float K01_LO = -0x1.99999ap-30f;

struct DiffuseParams {
    int n4;
    int batch;
    int base;
    int sig;
};

kernel void k_seed_origins_df64(
    constant DiffuseParams& prm [[buffer(0)]],
    device const int* origins [[buffer(1)]],
    device float2* p0 [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    int j = static_cast<int>(tid);
    if (j >= prm.batch) return;
    int s0 = origins[prm.base + j];
    if (s0 >= 0 && s0 < prm.n4) {
        size_t idx = static_cast<size_t>(j) * static_cast<size_t>(prm.n4) + static_cast<size_t>(s0);
        p0[idx] = float2(1.0f, 0.0f);
    }
}

kernel void k_diffuse_step_df64(
    constant DiffuseParams& prm [[buffer(0)]],
    device const int* nb5 [[buffer(1)]],
    device const float2* p0 [[buffer(2)]],
    device float2* p1 [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    int u = static_cast<int>(tid);
    if (u >= prm.n4) return;

    size_t idx5 = static_cast<size_t>(u) * 5UL;
    int nb0 = nb5[idx5 + 0];
    int nb1 = nb5[idx5 + 1];
    int nb2 = nb5[idx5 + 2];
    int nb3 = nb5[idx5 + 3];
    int nb4 = nb5[idx5 + 4];

    size_t n4z = static_cast<size_t>(prm.n4);
    float2 k01 = float2(K01_HI, K01_LO);
    for (int j = 0; j < prm.batch; ++j) {
        device const float2* base0 = p0 + static_cast<size_t>(j) * n4z;
        float2 c = base0[u];
        float2 nb_sum = df_add(df_add(base0[nb0], base0[nb1]), df_add(base0[nb2], base0[nb3]));
        nb_sum = df_add(nb_sum, base0[nb4]);
        float2 term_nb = df_mul(nb_sum, k01);
        float2 term_c = float2(0.5f * c.x, 0.5f * c.y);
        p1[static_cast<size_t>(j) * n4z + static_cast<size_t>(u)] = df_add(term_c, term_nb);
    }
}

kernel void k_record_return_df64(
    constant DiffuseParams& prm [[buffer(0)]],
    device const int* origins [[buffer(1)]],
    device const float2* p0 [[buffer(2)]],
    device float2* ret_batch [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    int j = static_cast<int>(tid);
    if (j >= prm.batch) return;
    int s0 = origins[prm.base + j];
    float2 val = float2(0.0f, 0.0f);
    if (s0 >= 0 && s0 < prm.n4) {
        val = p0[static_cast<size_t>(j) * static_cast<size_t>(prm.n4) + static_cast<size_t>(s0)];
    }
    size_t out_idx = static_cast<size_t>(prm.sig - 1) * static_cast<size_t>(prm.batch) + static_cast<size_t>(j);
    ret_batch[out_idx] = val;
}
)MTL";

struct DiffuseParamsHost {
    int32_t n4;
    int32_t batch;
    int32_t base;
    int32_t sig;
};

struct MetalCtxState {
    std::mutex mu;
    bool inited = false;
    bool broken = false;
    std::string dev_name;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_seed = nil;
    id<MTLComputePipelineState> pso_diff = nil;
    id<MTLComputePipelineState> pso_rec = nil;

    id<MTLBuffer> buf_nb5 = nil;
    size_t cap_nb5_bytes = 0;

    id<MTLBuffer> buf_p0 = nil;
    id<MTLBuffer> buf_p1 = nil;
    size_t cap_p_bytes = 0;

    id<MTLBuffer> buf_orig = nil;
    size_t cap_orig_bytes = 0;

    id<MTLBuffer> buf_ret = nil;
    size_t cap_ret_bytes = 0;

    bool ensure_init_locked() {
        if (broken) return false;
        if (inited) return true;

        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                broken = true;
                return false;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) {
                broken = true;
                return false;
            }

            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }

            NSString* src = [NSString stringWithUTF8String:kCdt4dMetalSource];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                broken = true;
                return false;
            }

            id<MTLFunction> fn_seed = [lib newFunctionWithName:@"k_seed_origins_df64"];
            id<MTLFunction> fn_diff = [lib newFunctionWithName:@"k_diffuse_step_df64"];
            id<MTLFunction> fn_rec = [lib newFunctionWithName:@"k_record_return_df64"];
            if (!fn_seed || !fn_diff || !fn_rec) {
                broken = true;
                return false;
            }

            id<MTLComputePipelineState> p_seed = [dev newComputePipelineStateWithFunction:fn_seed error:&err];
            id<MTLComputePipelineState> p_diff = [dev newComputePipelineStateWithFunction:fn_diff error:&err];
            id<MTLComputePipelineState> p_rec = [dev newComputePipelineStateWithFunction:fn_rec error:&err];
            if (!p_seed || !p_diff || !p_rec) {
                broken = true;
                return false;
            }

            device = dev;
            queue = q;
            pso_seed = p_seed;
            pso_diff = p_diff;
            pso_rec = p_rec;
            dev_name = dev.name ? std::string([dev.name UTF8String]) : "Apple Metal GPU";
            inited = true;
            return true;
        }
    }

    bool ensure_buf_locked(id<MTLBuffer> __strong& buf, size_t& cap_bytes, size_t need_bytes) {
        if (cap_bytes >= need_bytes && buf != nil) return true;
        if (need_bytes == 0 || need_bytes > static_cast<size_t>(std::numeric_limits<NSUInteger>::max() / 2)) {
            return false;
        }
        size_t new_cap = need_bytes + (need_bytes / 6);
        buf = nil;
        cap_bytes = 0;
        id<MTLBuffer> nb = [device newBufferWithLength:static_cast<NSUInteger>(new_cap)
                                              options:MTLResourceStorageModeShared];
        if (!nb) return false;
        buf = nb;
        cap_bytes = new_cap;
        return true;
    }

    void free_all_locked() {
        @autoreleasepool {
            buf_nb5 = nil; cap_nb5_bytes = 0;
            buf_p0 = nil; buf_p1 = nil; cap_p_bytes = 0;
            buf_orig = nil; cap_orig_bytes = 0;
            buf_ret = nil; cap_ret_bytes = 0;
            pso_seed = nil;
            pso_diff = nil;
            pso_rec = nil;
            queue = nil;
            device = nil;
            inited = false;
            broken = false;
        }
    }
};

MetalCtxState& ctx() {
    static MetalCtxState instance;
    return instance;
}

} // namespace

bool cdt4d_metal_available(std::string* dev_name_out) {
    MetalCtxState& st = ctx();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_init_locked()) return false;
    if (dev_name_out) *dev_name_out = st.dev_name;
    return true;
}

bool cdt4d_metal_return_prob(
    int n4,
    const int32_t* nb5_compact,
    int sigma_max,
    const int32_t* origins_compact,
    int n_origins,
    double* pret_out) {
    if (n4 <= 0 || sigma_max <= 0 || n_origins <= 0 || !nb5_compact || !origins_compact || !pret_out) {
        return false;
    }

    MetalCtxState& st = ctx();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_init_locked()) return false;

    const int batch_cap = std::min(CDT4D_METAL_BATCH, n_origins);
    const size_t n4z = static_cast<size_t>(n4);
    if (n4z > std::numeric_limits<size_t>::max() / (5ULL * sizeof(int32_t))) return false;
    if (n4z > std::numeric_limits<size_t>::max() / (static_cast<size_t>(batch_cap) * 8ULL)) return false;
    if (static_cast<size_t>(sigma_max) > std::numeric_limits<size_t>::max() / (static_cast<size_t>(batch_cap) * 8ULL)) {
        return false;
    }

    const size_t need_nb5 = n4z * 5ULL * sizeof(int32_t);
    const size_t need_p = static_cast<size_t>(batch_cap) * n4z * 8ULL; // float2 (8 bytes)
    const size_t need_orig = static_cast<size_t>(n_origins) * sizeof(int32_t);
    const size_t need_ret = static_cast<size_t>(sigma_max) * static_cast<size_t>(batch_cap) * 8ULL;

    @autoreleasepool {
        if (!st.ensure_buf_locked(st.buf_nb5, st.cap_nb5_bytes, need_nb5)) return false;
        if (st.cap_p_bytes < need_p || st.buf_p0 == nil || st.buf_p1 == nil) {
            st.buf_p0 = nil;
            st.buf_p1 = nil;
            st.cap_p_bytes = 0;
            const size_t new_cap = need_p + (need_p / 6);
            id<MTLBuffer> b0 = [st.device newBufferWithLength:static_cast<NSUInteger>(new_cap)
                                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> b1 = [st.device newBufferWithLength:static_cast<NSUInteger>(new_cap)
                                                     options:MTLResourceStorageModeShared];
            if (!b0 || !b1) return false;
            st.buf_p0 = b0;
            st.buf_p1 = b1;
            st.cap_p_bytes = new_cap;
        }
        if (!st.ensure_buf_locked(st.buf_orig, st.cap_orig_bytes, need_orig)) return false;
        if (!st.ensure_buf_locked(st.buf_ret, st.cap_ret_bytes, need_ret)) return false;

        std::memcpy([st.buf_nb5 contents], nb5_compact, need_nb5);
        std::memcpy([st.buf_orig contents], origins_compact, need_orig);
        std::fill_n(pret_out, sigma_max + 1, 0.0);
        pret_out[0] = 1.0;

        const NSUInteger tg_diff = std::min<NSUInteger>(256, st.pso_diff.maxTotalThreadsPerThreadgroup);
        const NSUInteger n_groups_diff = (static_cast<NSUInteger>(n4) + tg_diff - 1) / tg_diff;

        for (int base = 0; base < n_origins; base += CDT4D_METAL_BATCH) {
            const int cnt = std::min(CDT4D_METAL_BATCH, n_origins - base);
            const size_t active_p_bytes = static_cast<size_t>(cnt) * n4z * 8ULL;

            id<MTLCommandBuffer> cmdBuf = [st.queue commandBuffer];
            if (!cmdBuf) {
                st.broken = true;
                return false;
            }

            id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
            if (!blit) {
                st.broken = true;
                return false;
            }
            [blit fillBuffer:st.buf_p0 range:NSMakeRange(0, active_p_bytes) value:0];
            [blit endEncoding];

            id<MTLComputeCommandEncoder> comp = [cmdBuf computeCommandEncoder];
            if (!comp) {
                st.broken = true;
                return false;
            }

            id<MTLBuffer> cur_p0 = st.buf_p0;
            id<MTLBuffer> cur_p1 = st.buf_p1;

            DiffuseParamsHost prm{n4, cnt, base, 0};
            [comp setComputePipelineState:st.pso_seed];
            [comp setBytes:&prm length:sizeof(prm) atIndex:0];
            [comp setBuffer:st.buf_orig offset:0 atIndex:1];
            [comp setBuffer:cur_p0 offset:0 atIndex:2];
            [comp dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(cnt), 1, 1)];

            for (int sig = 1; sig <= sigma_max; ++sig) {
                prm.sig = sig;
                [comp setComputePipelineState:st.pso_diff];
                [comp setBytes:&prm length:sizeof(prm) atIndex:0];
                [comp setBuffer:st.buf_nb5 offset:0 atIndex:1];
                [comp setBuffer:cur_p0 offset:0 atIndex:2];
                [comp setBuffer:cur_p1 offset:0 atIndex:3];
                [comp dispatchThreadgroups:MTLSizeMake(n_groups_diff, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(tg_diff, 1, 1)];

                std::swap(cur_p0, cur_p1);

                [comp setComputePipelineState:st.pso_rec];
                [comp setBytes:&prm length:sizeof(prm) atIndex:0];
                [comp setBuffer:st.buf_orig offset:0 atIndex:1];
                [comp setBuffer:cur_p0 offset:0 atIndex:2];
                [comp setBuffer:st.buf_ret offset:0 atIndex:3];
                [comp dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(cnt), 1, 1)];
            }
            [comp endEncoding];

            [cmdBuf commit];
            [cmdBuf waitUntilCompleted];
            if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
                st.broken = true;
                return false;
            }

            const float* rb = static_cast<const float*>([st.buf_ret contents]);
            for (int sig = 1; sig <= sigma_max; ++sig) {
                double sum = 0.0;
                const size_t row = static_cast<size_t>(sig - 1) * static_cast<size_t>(cnt);
                for (int j = 0; j < cnt; ++j) {
                    const float hi = rb[2 * (row + static_cast<size_t>(j)) + 0];
                    const float lo = rb[2 * (row + static_cast<size_t>(j)) + 1];
                    sum += static_cast<double>(hi) + static_cast<double>(lo);
                }
                pret_out[sig] += sum / static_cast<double>(n_origins);
            }
        }
        return true;
    }
}

void cdt4d_metal_shutdown() {
    MetalCtxState& st = ctx();
    std::lock_guard<std::mutex> lk(st.mu);
    st.free_all_locked();
}

} // namespace cdt4d
