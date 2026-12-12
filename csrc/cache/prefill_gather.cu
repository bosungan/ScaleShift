// cache/prefill_gather.cu: the in-page layout's prefill reader. The trtllm-gen NVFP4 context kernel cannot read the
// in-page V half (V^T, key-major scales), so a step with prefill rows dequantises their pages into an E4M3 workspace in
// the FP8-KV context kernel's layout, [pages, 2, heads, page, head dim]: token-major K, then V.
//
// The workspace is packed by the host's plan: page 0 is one shared zero page (vLLM's null block); row b's pages are
// [page_off[b], page_off[b + 1]), with page_off[0] == 1 and page_off[rows] == the workspace's pages; max_live is the
// most pages a row has (the grid's x). Every workspace page is written -- a live page dequantised, a planned page past
// the row's seq_len and the zero page zeroed -- so a context tile reads dequantised keys or zeros, never stale bytes.
// A seq_len past the planned pages traps: its keys would sit on the zero page.
//
// Values: E2M1 code x the block's E4M3 scale is exact in fp32 and rounded once to E4M3 (RN, satfinite), the single
// rounding of the trtllm-gen NVFP4 context kernel's own dequant. The layer's k / v scale stays in bmm1 / bmm2.
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp8.h>

#include "kv_writer.h"

namespace {

constexpr uint32_t kThreads = 256;

// E2M1 code -> value: magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} for codes 0..7 (kTwiceMagnitude: twice each, a nibble
// each, code 0 lowest), the sign in bit 3 (code 8 is -0)
__device__ __forceinline__ float e2m1_value(uint32_t code) {
    constexpr uint32_t kTwiceMagnitude = 0xC8643210u;
    const float mag = 0.5f * float((kTwiceMagnitude >> (4 * (code & 7u))) & 0xFu);
    return (code & 8u) ? -mag : mag;
}

// a block's 16 codes x its E4M3 scale -> 16 E4M3 bytes (RN, satfinite), byte e = element e
__device__ __forceinline__ uint4 dequant_block(const uint32_t (&code)[16], float sf) {
    uint32_t w[4];
    #pragma unroll
    for (uint32_t q = 0; q < 4; ++q)
        w[q] = __nv_fp8x4_e4m3(make_float4(e2m1_value(code[4 * q]) * sf, e2m1_value(code[4 * q + 1]) * sf,
                                           e2m1_value(code[4 * q + 2]) * sf, e2m1_value(code[4 * q + 3]) * sf)).__x;
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void zero_rows(uint4* dst, uint32_t rows) {
    for (uint32_t r = threadIdx.x; r < rows; r += blockDim.x) dst[r] = make_uint4(0, 0, 0, 0);
}

// One CTA per (planned page i, row b), a thread per 16-B workspace row; the extra row b == rows zeroes page 0.
//   workspace page  [K, V][head h][token t][block g][16 E4M3]     row u = ((kv x heads + h) x page + t) x blocks + g
template <typename L>
__global__ void __launch_bounds__(kThreads) scaleshift_prefill_gather_kernel(const ScaleShiftGatherArgs a) {
    const int i = blockIdx.x, b = blockIdx.y, page = a.page;
    const uint32_t rows16 = 2 * a.heads * page * L::kBlocks, kv_rows16 = rows16 / 2;   // a page's rows; K's (then V's)
    uint4* const ws = reinterpret_cast<uint4*>(a.ws);
    if (b == a.rows) {                                     // the zero page (page 0)
        if (i != 0) return;
        if (threadIdx.x == 0 && (a.page_off[0] != 1 || a.page_off[a.rows] != a.ws_pages)) __trap();
        zero_rows(ws, rows16);
        return;
    }
    const int live = a.page_off[b + 1] - a.page_off[b];
    const int seq = a.seq_lens[b];
    // a seq_len past the planned pages would leave live keys on the zero page: trap (no host read, so capture-safe)
    if (i == 0 && threadIdx.x == 0 && int64_t(seq) > int64_t(live) * page) __trap();
    if (i >= live) return;
    uint4* const dst = ws + int64_t(a.page_off[b] + i) * rows16;
    if (int64_t(i) * page >= seq) {                        // planned, but past the device length: zeros, not stale
        zero_rows(dst, rows16);
        return;
    }
    const int64_t pg = a.block_tables[b * a.bt_stride + i];
    for (uint32_t u = threadIdx.x; u < rows16; u += blockDim.x) {
        const uint32_t kv = u / kv_rows16, r = u % kv_rows16;
        const uint32_t h = r / (page * L::kBlocks), t = r / L::kBlocks % page, g = r % L::kBlocks;
        const uint8_t* const unit = (kv == 0 ? a.cache.k_data : a.cache.v_data) + a.cache.data_unit(pg, h);
        const uint8_t* const sf = (kv == 0 ? a.cache.k_sf : a.cache.v_sf) + a.cache.sf_unit(pg, h) + L::sf_off(t, g);
        uint32_t code[16];
        if (kv == 0) {   // K: the block's 8 code bytes, one load
            const uint64_t c = *reinterpret_cast<const uint64_t*>(unit + L::code_off(t, g));
            #pragma unroll
            for (uint32_t e = 0; e < 16; ++e) code[e] = uint32_t(c >> (4 * e)) & 0xFu;
        } else {         // V^T: dim 16 g + e's byte, key t's nibble
            #pragma unroll
            for (uint32_t e = 0; e < 16; ++e)
                code[e] = uint32_t(unit[L::vt_off(g * L::kBlockSize + e, t)] >> L::vt_shift(t)) & 0xFu;
        }
        dst[u] = dequant_block(code, float(*reinterpret_cast<const __nv_fp8_e4m3*>(sf)));
    }
}

}  // namespace

// head_dim: 128 or 256 (the binding checks)
extern "C" cudaError_t scaleshift_prefill_gather_launch(ScaleShiftGatherArgs a, int head_dim,
                                                         cudaStream_t stream) {
    if (a.rows <= 0) return cudaSuccess;
    const dim3 grid(a.max_live, a.rows + 1);
    if (head_dim == 256)
        scaleshift_prefill_gather_kernel<scaleshift::KvLayout<256>><<<grid, kThreads, 0, stream>>>(a);
    else
        scaleshift_prefill_gather_kernel<scaleshift::KvLayout<128>><<<grid, kThreads, 0, stream>>>(a);
    return cudaGetLastError();
}
