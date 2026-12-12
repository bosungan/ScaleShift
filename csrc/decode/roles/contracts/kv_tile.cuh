// decode/roles/contracts/kv_tile.cuh: the K chunk, the V^T tile -- the producer's TMA lands them, the MMAs read them.
#pragma once
#include <cstdint>
#include "../../config.cuh"
#include "../../../utils.cuh"

namespace scaleshift {

template <Config C> struct KvTile {   // a block16 lands as one 16-B row: 8 data + 8 gap bytes (16U4_ALIGN16B)
    static constexpr uint32_t kChunkRowBytes = C.s.sf_blocks * Shape::kCoreRowBytes / C.s.dim_chunks;   // K: SW128
    static constexpr uint32_t kKPageBytes = C.ax.page * kChunkRowBytes;          // one page of one dim chunk
    static_assert(kChunkRowBytes == 128u, "a K chunk row is one SW128 row");
    __host__ __device__ static constexpr uint64_t k_desc() {   // SBO 8 swizzled rows (LBO unused when swizzled)
        return smem_desc(Swz::B128, Shape::kCoreRows * kChunkRowBytes, Shape::kCoreRows * kChunkRowBytes);
    }
    static constexpr uint32_t kKMmaStep = desc_units((Shape::kMmaK / Shape::kSfBlockSize) * Shape::kCoreRowBytes);

    static constexpr uint32_t kVtBlockBytes = Shape::kCoreRowBytes * C.ax.head_dim;   // V^T: 16 keys of every dim
    static constexpr uint32_t kVtPageBytes = C.ax.head_dim * C.ax.page;
    static constexpr uint32_t kVtMmaStep = (Shape::kMmaK / Shape::kSfBlockSize) * kVtBlockBytes / kDescUnitBytes;
    static constexpr uint32_t kVtChunkStep = desc_units(Shape::kCoreRowBytes * Shape::kDimChunkSize);
    __host__ __device__ static constexpr uint64_t vt_desc() {   // SBO the next 8 dims, LBO the next block
        return smem_desc(Swz::None, Shape::kCoreMatrixBytes, kVtBlockBytes);
    }
    static constexpr uint32_t kPvMmas = Shape::kTileSize / Shape::kMmaK;
};

}  // namespace scaleshift
