// decode/roles/contracts/work_item.cuh: the work item -- the sequencer posts it, every other role reads it.
#pragma once
#include <cstdint>
#include "../../config.cuh"

namespace scaleshift {

template <Config C> struct SharedStorage;   // kernel.cuh
template <Config C> struct Rings;           // kernel.cuh

struct __align__(16) WorkItem { int kvh; int b; uint32_t tile0; uint32_t pt_slot0; };   // ring bases; b < 0 ends
static_assert(sizeof(WorkItem) == 16u, "the mailbox holds one WorkItem (one LDS.128)");

// What a role walks of an item: the keys it loads, the sequence's, its first walk position. ctx_loop is loaded, not
// computed from the tiles: computed, ptxas turns the tile loops into counted loops (slower).
struct ItemSpan { int ctx_loop; int ctx_tot; int s_lo; };

__host__ __device__ __forceinline__ constexpr int tiles_of(int keys) {
    return (keys + (int)Shape::kTileSize - 1) / (int)Shape::kTileSize;
}

}  // namespace scaleshift
