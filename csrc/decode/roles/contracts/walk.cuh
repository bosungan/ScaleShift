// decode/roles/contracts/walk.cuh: the KV walk -- its tile order (feeder, softmax) and page geometry.
#pragma once
#include <cstdint>
#include "../../config.cuh"

namespace scaleshift {

struct WalkGeom {         // the recent tile: whole pages ending at ctx; the pages before it past 128: one leftover
    int n_pages;          // ceil(ctx / page)
    int recent_page;      // the recent tile's first page
    int leftover_pages;   // the leftover's pages (0 when the tail is page-aligned)
    int n_full;           // 128-aligned tiles, indices 0 .. n_full - 1
    int n_tiles;          // == ceil(ctx / kTileSize)
    int recent_live;      // live keys in the recent tile
    int leftover_live;    // live keys in the leftover (0 without one)
};

// The pages, cut from the end (Q pages a tile; r = n_pages - Q):
//   | full 0 | full 1 | ... | full n_full-1 | leftover: r % Q pages | recent: the last Q pages |
template <Config C> struct Walk {
    static __device__ __forceinline__ int tile(int s, int n_tiles) {   // a bijection on [0, n_tiles)
        constexpr int kInit = (int)Roles::kSoftmaxWarpgroups;
        const int W = (n_tiles < kInit) ? n_tiles : kInit;
        if (s == 0) return 0;                 // the sink
        if (s < W) return n_tiles - s;        // the recent tiles, descending: the short last tile is an init tile
        return s - W + 1;                     // the middle, in order
    }

    static __device__ __forceinline__ WalkGeom geom(int ctx) {
        constexpr int kPage = (int)C.ax.page, Q = (int)C.s.pages_per_tile;
        WalkGeom g;
        g.n_pages = (ctx + kPage - 1) / kPage;
        if (g.n_pages <= Q) {                     // one tile, the recent tile
            g.recent_page = 0; g.leftover_pages = 0; g.n_full = 0; g.n_tiles = 1;
        } else {
            const int r = g.n_pages - Q;            // pages ahead of the recent tile
            g.leftover_pages = r % Q;
            g.n_full         = r / Q;
            g.recent_page    = r;
            g.n_tiles        = g.n_full + (g.leftover_pages > 0 ? 1 : 0) + 1;
        }
        g.recent_live   = ctx - g.recent_page * kPage;
        g.leftover_live = g.leftover_pages * kPage;
        return g;
    }

    static __device__ __forceinline__ int live_keys_of_tile(int t, const WalkGeom& g) {   // only these two are short
        if (t == g.n_tiles - 1) return g.recent_live;
        if (g.leftover_live > 0 && t == g.n_full) return g.leftover_live;
        return (int)Shape::kTileSize;
    }

    static __device__ __forceinline__ int live_keys_of_seq(int s, const WalkGeom& g) {
        return live_keys_of_tile(tile(s, g.n_tiles), g);
    }
};

}  // namespace scaleshift
