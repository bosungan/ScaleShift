// decode/roles/contracts/scale_tile.cuh: the merged scale slot -- the producer's TMA lands it, softmax reads it.
#pragma once
#include <cstdint>
#include "../../config.cuh"

namespace scaleshift {

// hd128 p32, slot 2048 B:  [pg0 K 256B][pg0 V 256B][pg1 K][pg1 V][pg2 K][pg2 V][pg3 K][pg3 V]   (8 B a key)
// hd256 p32, slot 4096 B:  [pg0 K 512B][pg0 V 512B][pg1 K][pg1 V][pg2 K][pg2 V][pg3 K][pg3 V]   (16 B a key)
// one gather4 lands [pg K][pg V][pg+1 K][pg+1 V]
template <Config C> struct ScaleTile {
    static constexpr uint32_t kPlanes = 2;                                  // K, V
    static constexpr uint32_t kGatherPages = 2;                             // pages a gather4 lands
    static constexpr uint32_t kPageBytes = C.ax.page * C.s.sf_blocks;       // one plane of a page: one map row
    static constexpr uint32_t kMapElemBytes = 8;                            // the map's element (host encoder agrees)
    static_assert(kPlanes * Shape::kTileSize * C.s.sf_blocks == C.s.scale_slot_bytes, "the ring table's slot");
    static_assert(C.s.pages_per_tile % kGatherPages == 0 && kPageBytes % 16u == 0
                  && kPageBytes / kMapElemBytes <= 256u, "a gather4 box is one whole row");

    // byte offset of key (wq x kWarpThreads + lane)'s K scales in the slot; V: + kPageBytes
    __device__ static constexpr uint32_t key_offset(uint32_t wq, uint32_t lane) {
        const uint32_t k = wq * Roles::kWarpThreads + lane;
        return (k / C.ax.page) * (kPlanes * kPageBytes) + (k % C.ax.page) * C.s.sf_blocks;
    }
};

}  // namespace scaleshift
