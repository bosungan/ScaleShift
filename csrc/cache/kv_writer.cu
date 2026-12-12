// cache/kv_writer.cu: the KV-cache writer -- the step's new tokens into vLLM's NVFP4 cache (bytes: kv_layout.cuh).
//   standard  byte for byte what vLLM 0.31's reshape_and_cache_nvfp4 writes: token-major K / V codes, K scales
//             key-major, V scales in the 4-token interleave;
//   in-page   K as above; the V half of the page holds the decode's layout: V^T units in the V data slot, key-major V
//             scales in the V-scale slot. The token-major V is not written.
// The quantiser is vLLM's (nvfp4_utils.cuh cvt_warp_fp16_to_fp4), bit for bit: SF = (1 / scale) * (amax * rcp(6))
// rounded to E4M3; out_scale = rcp(SF * rcp(1 / scale)); each input x out_scale rounded to E2M1 by vLLM's own threshold
// chain (e2m1_code), NaN and signed zero included.
//
// The V^T nibble race. A V^T byte holds keys 2j (low nibble) and 2j + 1 (high nibble) of one dim, so two tokens of one
// launch can write the same byte. The rule, decided per token from slot_mapping alone (so block-uniform): an even slot
// whose partner s + 1 is the launch's next token owns the pair -- it quantises the partner's V too and replaces whole
// bytes, and the odd partner skips V^T; every other token replaces its own nibble only. A replace is atomicAnd (clear)
// then atomicOr (set) on the containing 32-bit word, on disjoint bits; a plain byte store beside another token's atomic
// would race. Pages need no zeroing: vLLM recycles blocks unzeroed, and the clear removes the previous owner's nibble.
#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "kv_writer.h"

namespace {

constexpr uint32_t kMinThreads = 256;   // at least 8 warps share a token's V^T atomics (heads x head dim bytes)
constexpr float kE2m1Max = 6.0f;

enum class VtPart { None, Nibble, Pair };   // what a token puts into V^T: nothing, its nibble, the pair's whole byte

// cvt.rn.satfinite.e2m1x2.f32 for one value, as vLLM 0.31's threshold chain (nvfp4_kv_cache_kernels.cu:50-72) does:
// the code is the number of failed tests (the midpoints alternate <= and <, so ties go to the even code), negated so a
// NaN fails all seven and gets 7 as vLLM's else does; the sign in bit 3, kept for a negative value that rounds to zero.
__device__ __forceinline__ uint32_t e2m1_code(float x) {
    const float ax = fabsf(x);
    const uint32_t m = !(ax <= 0.25f) + !(ax < 0.75f) + !(ax <= 1.25f) + !(ax < 1.75f) + !(ax <= 2.5f) + !(ax < 3.5f)
                       + !(ax <= 5.0f);
    return m | (signbit(x) ? 8u : 0u);
}

__device__ __forceinline__ float to_float(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

// A block16's 16 inputs: two 16-B loads when the rows are 16-B aligned (vec), sixteen 2-B loads otherwise.
template <typename T>
__device__ __forceinline__ void load_block(const T* src, bool vec, float (&v)[16]) {
    struct alignas(16) Block { T e[16]; };
    if (vec) {
        const Block b = *reinterpret_cast<const Block*>(src);
        #pragma unroll
        for (uint32_t e = 0; e < 16; ++e) v[e] = to_float(b.e[e]);
        return;
    }
    #pragma unroll
    for (uint32_t e = 0; e < 16; ++e) v[e] = to_float(src[e]);
}

// vLLM's reciprocal (nvfp4_utils.cuh): rcp.approx.ftz.f32. A plain 1.0f / x compiles to the IEEE division here and
// would break the bitwise match.
__device__ __forceinline__ float rcp_approx_ftz(float x) {
    float r;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

// A block16's E4M3 scale and 16 E2M1 codes (code e = element e), vLLM's arithmetic; sf_scale = 1 / the layer's scale
__device__ __forceinline__ __nv_fp8_e4m3 quant_block(const float (&v)[16], float sf_scale, uint32_t (&code)[16]) {
    float vmax = 0.0f;
    #pragma unroll
    for (uint32_t e = 0; e < 16; ++e) vmax = fmaxf(vmax, fabsf(v[e]));   // == vLLM's 16-bit max (exact, monotone cvt)
    const __nv_fp8_e4m3 sf(sf_scale * (vmax * rcp_approx_ftz(kE2m1Max)));   // RN, satfinite
    const float sf_f = float(sf);
    const float out_scale = sf_f != 0.0f ? rcp_approx_ftz(sf_f * rcp_approx_ftz(sf_scale)) : 0.0f;
    #pragma unroll
    for (uint32_t e = 0; e < 16; ++e) code[e] = e2m1_code(v[e] * out_scale);
    return sf;
}

// a block's 8 code bytes: element 2i in byte i's low nibble, 2i + 1 in its high one
__device__ __forceinline__ uint64_t pack_codes(const uint32_t (&code)[16]) {
    uint64_t b = 0;
    #pragma unroll
    for (uint32_t e = 0; e < 16; ++e) b |= uint64_t(code[e]) << (4 * e);
    return b;
}

__device__ __forceinline__ uint4 pack_bytes(const uint32_t (&b)[16]) {
    uint32_t w[4];
    #pragma unroll
    for (uint32_t q = 0; q < 4; ++q) w[q] = b[4 * q] | b[4 * q + 1] << 8 | b[4 * q + 2] << 16 | b[4 * q + 3] << 24;
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// In-page: this token's part of the V^T bytes of a block's 16 dims -- for a pair, its code in the low nibble and the
// partner's (loaded and quantised here) in the high one; otherwise its code in its own nibble.
template <typename L, typename T>
__device__ __forceinline__ uint4 vt_bytes(const uint32_t (&code)[16], const T* partner_src, bool vec, VtPart vt,
                                          uint32_t slot, float sf_scale) {
    uint32_t part[16];
    if (vt == VtPart::Pair) {
        float partner[16];
        load_block(partner_src, vec, partner);
        uint32_t partner_code[16];
        quant_block(partner, sf_scale, partner_code);
        #pragma unroll
        for (uint32_t e = 0; e < 16; ++e) part[e] = code[e] | partner_code[e] << 4;
    } else {
        #pragma unroll
        for (uint32_t e = 0; e < 16; ++e) part[e] = code[e] << L::vt_shift(slot);
    }
    return pack_bytes(part);
}

// Replaces the mask bits of one V^T byte: a clear and a set on the 32-bit word holding it, so the bits another token
// of the launch owns (the byte's other nibble) are never written.
__device__ __forceinline__ void vt_replace(uint8_t* byte, uint32_t bits, uint32_t mask) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(byte);
    unsigned int* const word = reinterpret_cast<unsigned int*>(addr & ~uintptr_t(3));
    const uint32_t shift = addr % 4 * 8;
    atomicAnd(word, ~(mask << shift));
    atomicOr(word, bits << shift);
}

// One CTA per token, a thread per (K / V, head, block16), padded to >= kMinThreads for the V^T atomics. Both early
// returns are block-uniform (they depend on the token alone): a __syncthreads follows them.
template <typename L, typename T>
__global__ void __launch_bounds__(2 * kWriterMaxHeads * L::kBlocks)
scaleshift_kv_write_kernel(const ScaleShiftKvWriteArgs a) {
    __shared__ alignas(16) uint8_t vt_part[kWriterMaxHeads][L::kHeadDim];   // in-page: this token's part, by (h, d)

    const int t = blockIdx.x;
    const uint32_t tid = threadIdx.x, blocks = a.heads * L::kBlocks;
    const bool active = tid < 2 * blocks, is_v = tid >= blocks;
    const uint32_t w = tid % blocks, h = w / L::kBlocks, g = w % L::kBlocks;
    const T* const row = static_cast<const T*>(is_v ? a.value : a.key) + t * (is_v ? a.value_stride : a.key_stride);
    const T* const src = row + h * L::kHeadDim + g * L::kBlockSize;
    const bool vec = (reinterpret_cast<uintptr_t>(a.key) | reinterpret_cast<uintptr_t>(a.value)) % 16 == 0
                     && (a.key_stride | a.value_stride) * sizeof(T) % 16 == 0;

    // every load first (the neighbours' slots, the scale, the block), the slot test after: all in flight before a wait
    const int64_t s = a.slot_mapping[t];
    const int64_t s_next = t + 1 < a.num_tokens ? a.slot_mapping[t + 1] : -1;
    const int64_t s_prev = t >= 1 ? a.slot_mapping[t - 1] : -1;
    const float scale = *(is_v ? a.v_scale : a.k_scale);
    float in[16];
    if (active) load_block(src, vec, in);
    if (s < 0) return;                                       // a padded / skipped token (vLLM's -1)
    const int64_t pg = s >> (31 - __clz(a.page));            // page is a power of two (the binding checks)
    const uint32_t slot = static_cast<uint32_t>(s) & (a.page - 1);

    // the pair rule (header); -1 never matches: s + 1 >= 1, and an odd slot's s - 1 >= 0
    VtPart vt = a.inpage ? VtPart::Nibble : VtPart::None;
    if (a.inpage && slot % 2 == 0 && s_next == s + 1) vt = VtPart::Pair;
    if (a.inpage && slot % 2 == 1 && s_prev == s - 1) vt = VtPart::None;

    if (active) {
        // IEEE reciprocal, as vLLM's writer; the intrinsic is exact under any -prec-div
        const float sf_scale = __frcp_rn(scale);
        uint32_t code[16];
        const __nv_fp8_e4m3 sf = quant_block(in, sf_scale, code);
        __nv_fp8_e4m3* const sf_row = reinterpret_cast<__nv_fp8_e4m3*>((is_v ? a.cache.v_sf : a.cache.k_sf)
                                                                       + a.cache.sf_unit(pg, h));
        if (is_v && a.inpage) {   // the decode's layout: the scale key-major, the codes to the V^T stage
            sf_row[L::sf_off(slot, g)] = sf;
            if (vt != VtPart::None) {
                const uint4 part = vt_bytes<L>(code, src + a.value_stride, vec, vt, slot, sf_scale);
                *reinterpret_cast<uint4*>(&vt_part[h][g * L::kBlockSize]) = part;
            }
        } else {                  // the standard form: token-major codes; K scales key-major, V's interleaved
            uint8_t* const unit = (is_v ? a.cache.v_data : a.cache.k_data) + a.cache.data_unit(pg, h);
            *reinterpret_cast<uint64_t*>(unit + L::code_off(slot, g)) = pack_codes(code);
            sf_row[is_v ? L::sf_off_interleaved(slot, g) : L::sf_off(slot, g)] = sf;
        }
    }

    // the V^T atomics, the whole CTA: consecutive dims on consecutive lanes
    if (vt == VtPart::None) return;
    __syncthreads();
    const uint32_t mask = vt == VtPart::Pair ? 0xFFu : 0xFu << L::vt_shift(slot);
    for (uint32_t i = tid; i < a.heads * L::kHeadDim; i += blockDim.x) {
        const uint32_t hh = i / L::kHeadDim, d = i % L::kHeadDim;
        vt_replace(a.cache.v_data + a.cache.data_unit(pg, hh) + L::vt_off(d, slot), vt_part[hh][d], mask);
    }
}

}  // namespace

// head_dim: 128 or 256 (the binding checks)
extern "C" cudaError_t scaleshift_kv_write_launch(ScaleShiftKvWriteArgs a, int head_dim, bool is_bf16,
                                                   cudaStream_t stream) {
    using L128 = scaleshift::KvLayout<128>;
    using L256 = scaleshift::KvLayout<256>;
    if (a.num_tokens <= 0) return cudaSuccess;
    const uint32_t warps = (2 * a.heads * (head_dim / L128::kBlockSize) + 31) / 32;
    const uint32_t threads = std::max(warps * 32, kMinThreads);
    if (head_dim == 256 && is_bf16)
        scaleshift_kv_write_kernel<L256, __nv_bfloat16><<<a.num_tokens, threads, 0, stream>>>(a);
    else if (head_dim == 256)
        scaleshift_kv_write_kernel<L256, __half><<<a.num_tokens, threads, 0, stream>>>(a);
    else if (is_bf16)
        scaleshift_kv_write_kernel<L128, __nv_bfloat16><<<a.num_tokens, threads, 0, stream>>>(a);
    else
        scaleshift_kv_write_kernel<L128, __half><<<a.num_tokens, threads, 0, stream>>>(a);
    return cudaGetLastError();
}
