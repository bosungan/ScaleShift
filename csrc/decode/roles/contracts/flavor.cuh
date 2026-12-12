// decode/roles/contracts/flavor.cuh: the flavor slot -- softmax writes it, the issuer's PV reads it.
#pragma once
#include <cstdint>
#include "../../config.cuh"
#include "../../../utils.cuh"

namespace scaleshift {

template <Config C> struct Flavor {   // a tile's E5M2(P-hat x s_V); per dim chunk MN-major [8 keys][16-B MN][key % 8]
    static constexpr uint32_t kTileBytes = C.ax.rows * Shape::kTileSize;                // one flavor of one tile
    static constexpr uint32_t kPerChunk = C.s.flav_per_chunk;                           // flavors a dim chunk
    static constexpr uint32_t kChunkBytes = kPerChunk * kTileBytes;                      // one dim chunk's flavors
    static constexpr uint32_t kChunkUnits = desc_units(kChunkBytes);
    static constexpr uint32_t kKeyGroupBytes = Shape::kCoreRows * C.s.pv_n;              // 8 keys of every MN chunk
    static constexpr uint32_t kKStep = (Shape::kMmaK / Shape::kCoreRows) * kKeyGroupBytes / kDescUnitBytes;
    static_assert(C.s.sf_blocks * kTileBytes == C.s.flav_slot_bytes && C.s.flav_slot_bytes % kDescUnitBytes == 0u,
                  "the ring table's slot is this slot");

    __host__ __device__ static constexpr uint32_t flav_of(uint32_t n) { return n / C.ax.rows; }
    __host__ __device__ static constexpr uint32_t query_of(uint32_t n) { return n % C.ax.rows; }
    __host__ __device__ static constexpr uint32_t flav_byte(uint32_t key, uint32_t h, uint32_t c) {
        return h * kChunkBytes + (key / Shape::kCoreRows) * kKeyGroupBytes + c * Shape::kCoreMatrixBytes
             + (key % Shape::kCoreRows) * Shape::kCoreRowBytes;
    }
    __host__ __device__ static constexpr uint64_t flav_desc() {   // SBO one MN chunk, LBO 8 keys
        return smem_desc(Swz::None, Shape::kCoreMatrixBytes, kKeyGroupBytes);
    }
    __host__ __device__ static constexpr uint32_t pv_idesc() {   // the UE8M0 SF carries P-hat's exponent 127 + r
        return idesc_mxf8f6f4(Fmt::E2M1, Fmt::E5M2, Major::K, Major::MN, C.s.pv_n, Shape::kDimChunkSize, Sf::UE8M0);
    }
};

}  // namespace scaleshift
