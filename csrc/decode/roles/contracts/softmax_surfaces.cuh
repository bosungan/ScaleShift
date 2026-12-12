// decode/roles/contracts/softmax_surfaces.cuh: the softmax's shared memory the issuer and split read.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cutlass/arch/barrier.h>
#include "../../config.cuh"
#include "../../../utils.cuh"

namespace scaleshift {

template <Config C> struct SoftmaxSurfaces {   // one struct: the raise path keeps one base pointer
    // a warp's r, one byte a row (s_P's UE8M0 byte, 127 + r), packed little-endian into words: one LDS / STS
    //   g8 : w[0] = [row3|row2|row1|row0]   w[1] = [row7|row6|row5|row4]   (row0 the low byte)
    //   g16: w[0..3], rows 0-15 the same way
    // SfBlock::r[warp]: raise_tile reads it, adds d, lane 0 stores it back; any byte past 0x7F at item_end: the warp
    //   raised in this item (r only grows within an item), and item_end resets it to 0x7F
    struct alignas(C.ax.rows) RWords {
        static constexpr uint32_t kWords = C.ax.rows / (uint32_t)sizeof(uint32_t);
        uint32_t w[kWords];
        __device__ uint32_t byte(uint32_t q) const { return (w[q / 4u] >> (8u * (q % 4u))) & 0xffu; }
        static __device__ RWords pack(const uint32_t (&b)[C.ax.rows]) {
            RWords r;
            #pragma unroll
            for (uint32_t i = 0; i < kWords; ++i)
                r.w[i] = b[4u * i] | (b[4u * i + 1u] << 8) | (b[4u * i + 2u] << 16) | (b[4u * i + 3u] << 24);
            return r;
        }
    };
    struct SfBlock {   // 512 B, the r stores at 256 B: the smem immediates stay fixed
        uint8_t image[Shape::kCoreMatrixBytes];   // 0x7F = UE8M0 1.0, the copies' source
        RWords r[Roles::kSoftmaxWarps];
        uint8_t r_pad[256u - Roles::kSoftmaxWarps * sizeof(RWords)];
        cutlass::arch::ClusterBarrier copy_bar[Roles::kSoftmaxWarps];
        uint8_t pad[64];
    };
    static_assert(offsetof(SfBlock, r) == 128u && offsetof(SfBlock, copy_bar) == 384u && sizeof(SfBlock) == 512u,
                  "the SF block's layout");
    // a warp's raise image: the copy fills 32 lanes from four 8-row blocks; lane l takes row l % rows, 16 B a row
    //   g8 : rows 0-7 once, the copy reads it 4 times (SBO 0)        A A A A
    //   g16: rows 0-15 twice, the copy reads it in order (SBO 128)   A B A B
    static constexpr uint32_t kTmemCpRows = 32;
    static constexpr bool kRImageReused = (Shape::kCoreRows % C.ax.rows) == 0u;   // the rows fit one 8-row block
    static constexpr uint32_t kRImageRows = kRImageReused ? Shape::kCoreRows : kTmemCpRows;   // rows the image holds
    static constexpr uint32_t kRImageCopies = kRImageRows / C.ax.rows;   // times rows 0..rows-1 are written in it
    static constexpr uint32_t kRImageSbo = kRImageReused ? 0u : Shape::kCoreMatrixBytes;
    static constexpr uint32_t kRImageBytes = kRImageRows * Shape::kCoreRowBytes;   // a warp's raise image
    static constexpr uint32_t kOutStageBytes = C.ax.rows * C.ax.head_dim;
    static constexpr uint32_t kImgStageBytes = Roles::kSoftmaxWarps * kRImageBytes;
    static constexpr uint32_t kStageBytes = kOutStageBytes > kImgStageBytes ? kOutStageBytes : kImgStageBytes;

    alignas(16) SfBlock sf;
    alignas(16) uint8_t stage[kStageBytes];        // the raise images, then warpgroup 0's output (disjoint in time)
    float max_slot[Roles::kSoftmaxWarpgroups][C.ax.rows];   // the WG0 <-> WG1 max exchange (the cluster push too)
    float l_merge[Roles::kSoftmaxWarpgroups][C.ax.rows];    // right after max_slot: split's tail reads both as one

    static __host__ __device__ constexpr uint64_t sf_desc() {   // the image as a copy source: SBO 0, LBO the next
        return smem_desc(Swz::None, 0u, Shape::kCoreMatrixBytes);
    }
    // a warp's raise image, a row = 16 B = a lane's 4 SFB columns
    __device__ uint4* r_image(uint32_t warp) { return reinterpret_cast<uint4*>(stage + warp * kRImageBytes); }
    static __host__ __device__ constexpr uint64_t r_image_desc() {   // a raise image as a copy source; SBO 0: reused
        return smem_desc(Swz::None, kRImageSbo, Shape::kCoreMatrixBytes);
    }
};

}  // namespace scaleshift
