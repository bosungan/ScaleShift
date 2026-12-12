// kv_layout.cuh: the bytes of one (page, head) of vLLM's NVFP4 KV cache, as the writer writes them and the prefill
// gather reads them. Token t, block16 g (dims 16 g .. 16 g + 15), dim d:
//
//   K / V codes  [t][g][8 B]              a block's 16 E2M1 codes: element 2i in byte i's low nibble, 2i + 1 high
//   V^T unit     [t / 16][d][t % 16 / 2]  in-page V codes: per 16 keys, dim d's 8 bytes; key t in nibble t % 2
//   scales       [t][g]                   one E4M3 byte a block, key-major: K, and in-page V
//   V scales     [t / 4][g][t % 4]        standard V: trtllm-gen's 4-token interleave
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace scaleshift {

template <uint32_t HeadDim> struct KvLayout {
    static constexpr uint32_t kHeadDim = HeadDim;
    static constexpr uint32_t kBlockSize = 16;                     // elements a block16, one E4M3 scale each
    static constexpr uint32_t kBlocks = HeadDim / kBlockSize;      // blocks a token
    static constexpr uint32_t kBlockBytes = kBlockSize / 2;        // a block's codes, two a byte
    static constexpr uint32_t kTokenBytes = HeadDim / 2;           // a token's codes
    static constexpr uint32_t kVtKeys = 16;                        // V^T: keys a dim row, kVtKeys / 2 bytes
    static constexpr uint32_t kSfGroup = 4;                        // standard V scales: tokens an interleave group

    // token t's block g: its codes, its scale key-major, its scale in the standard V interleave
    __host__ __device__ static constexpr uint32_t code_off(uint32_t t, uint32_t g) {
        return t * kTokenBytes + g * kBlockBytes;
    }
    __host__ __device__ static constexpr uint32_t sf_off(uint32_t t, uint32_t g) { return t * kBlocks + g; }
    __host__ __device__ static constexpr uint32_t sf_off_interleaved(uint32_t t, uint32_t g) {
        return (t / kSfGroup * kBlocks + g) * kSfGroup + t % kSfGroup;
    }

    // V^T: the byte holding dim d of key t, and the key's nibble in it
    __host__ __device__ static constexpr uint32_t vt_off(uint32_t d, uint32_t t) {
        return (t / kVtKeys * HeadDim + d) * (kVtKeys / 2) + t % kVtKeys / 2;
    }
    __host__ __device__ static constexpr uint32_t vt_shift(uint32_t t) { return t % 2 * 4; }
};

}  // namespace scaleshift
