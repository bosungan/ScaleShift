// decode/config.cuh: a decode kernel's configuration as one value (Config), built by make_config.
#pragma once
#include <cstddef>
#include <cstdint>
#include "../utils.cuh"

namespace scaleshift {

enum class Sched { Persistent, MultiCtasKv, MultiCtasKvCga };

struct Axes {                         // the problem
    uint32_t rows, head_dim, page;    // the query-group tile's rows, the head dim, the KV page
    Sched sched;
};

struct Tuning {                       // a shape's hand-set numbers
    uint32_t qk_dist, skew;           // issuer: PV(t) then QK(t + qk_dist); producer: K / S lead V by skew
    uint32_t k_slots, v_slots, s_slots, part_slots, flav_slots;   // K: dim chunks; partial: pieces; the rest: tiles
    uint32_t qk_pieces;               // a tile's QK partials, in pieces along the head dim
    uint32_t reg_softmax, reg_other;  // setmaxnreg: each softmax warpgroup, the other four warps
    bool part_shared = false;         // both warpgroups share the part_slots slots (piece x in slot x mod part_slots)
    uint32_t pt_slots = 6, pt_idx_per_slot = 32;   // the page ring: slots, page indices a slot
};

//                          qk_dist skew  k  v  s  part flav  qk_pieces  reg_softmax reg_other  shared
constexpr Tuning kG8H128 {      3,    2,  5, 6, 6,   4,   4,         1,         200,       72};
constexpr Tuning kG8H256 {      2,    0,  5, 3, 2,   2,   2,         1,         208,       88};
constexpr Tuning kG16H128{      3,    2,  4, 5, 4,   2,   4,         1,         200,       72};
constexpr Tuning kG16H256{      2,    1,  4, 2, 4,   3,   2,         4,         184,      128,  true};

constexpr Tuning tuning_for(uint32_t group, uint32_t head_dim) {   // the four shapes with a kernel
    if (group == 8u && head_dim == 128u) return kG8H128;
    if (group == 8u && head_dim == 256u) return kG8H256;
    if (group == 16u && head_dim == 128u) return kG16H128;
    if (group == 16u && head_dim == 256u) return kG16H256;
    throw "no Tuning for this (group, head dim)";
}

struct Roles {                        // two softmax warpgroups (warps 0-7), issuer, feeder, sequencer, producer
    enum class Role { Softmax0, Softmax1, Issuer, Feeder, Sequencer, Producer };
    static constexpr uint32_t kWarpThreads = 32, kWarpsPerWg = 4, kWarpgroupThreads = 128;
    static constexpr uint32_t kSoftmaxWarpgroups = 2, kSoftmaxWarps = kWarpsPerWg * kSoftmaxWarpgroups;
    static constexpr uint32_t kWarpIssuer = kSoftmaxWarps, kWarpFeeder = kSoftmaxWarps + 1u;
    static constexpr uint32_t kWarpSequencer = kSoftmaxWarps + 2u, kWarpProducer = kSoftmaxWarps + 3u;
    static constexpr uint32_t kCtaWarps = kSoftmaxWarps + 4u, kCtaThreads = kWarpThreads * kCtaWarps;
    static_assert(kCtaThreads % kWarpgroupThreads == 0u, "whole warpgroups (setmaxnreg, kRegPool)");
    static constexpr Role of(uint32_t warp) {
        return warp < kWarpsPerWg ? Role::Softmax0 : warp < kSoftmaxWarps ? Role::Softmax1
             : warp == kWarpIssuer ? Role::Issuer : warp == kWarpFeeder ? Role::Feeder
             : warp == kWarpSequencer ? Role::Sequencer : Role::Producer;
    }
    static constexpr uint32_t wg_of(uint32_t warp) { return warp / kWarpsPerWg; }
    static constexpr uint32_t kBarSoftmaxWg0 = 1, kBarSoftmaxWg1 = 2, kBarSoftmax = 3, kBarEpi = 4;   // named barriers
    static constexpr uint32_t kRegGranule = 8, kRegMin = 24, kRegMax = 256;
    static constexpr uint32_t kRegPool = (65536u / kCtaThreads) / kRegGranule * kRegGranule
                                       * (kCtaThreads / kWarpgroupThreads);
};

struct Shape {                        // what a slot is (its bytes), from the axes and the Tuning
    static constexpr uint32_t kTileSize = 128, kSfBlockSize = 16, kDimChunkSize = 128, kMmaK = 32;
    static constexpr uint32_t kCoreRows = 8, kCoreRowBytes = 16;
    static constexpr uint32_t kCoreMatrixBytes = kCoreRows * kCoreRowBytes;
    uint32_t pages_per_tile, tiles_per_pt_slot, dim_chunks, sf_blocks, flav_per_chunk, row_cores, min_grp;
    uint32_t qk_n, pv_n;
    uint32_t k_chunk_bytes, k_chunk_tx, vt_tile_bytes, vt_tile_tx, scale_slot_bytes, flav_slot_bytes;
    bool split;
};

constexpr Shape shape_of(Axes ax, Tuning u) {
    Shape s{};
    s.pages_per_tile = Shape::kTileSize / ax.page;
    s.tiles_per_pt_slot = u.pt_idx_per_slot / s.pages_per_tile;
    s.dim_chunks = ax.head_dim / Shape::kDimChunkSize;
    s.sf_blocks = ax.head_dim / Shape::kSfBlockSize;
    s.flav_per_chunk = s.sf_blocks / s.dim_chunks;
    s.row_cores = ax.rows / Shape::kCoreRows;
    s.min_grp = ax.rows <= Shape::kCoreRows ? 1u : Shape::kCoreRows + 1u;
    s.qk_n = 2u * ax.rows;
    s.pv_n = ax.rows * s.flav_per_chunk;
    s.vt_tile_bytes = Shape::kTileSize * s.sf_blocks * Shape::kCoreRowBytes;
    s.k_chunk_bytes = s.vt_tile_bytes / s.dim_chunks;
    s.vt_tile_tx = Shape::kTileSize * s.sf_blocks * (Shape::kSfBlockSize / 2u);
    s.k_chunk_tx = s.vt_tile_tx / s.dim_chunks;
    s.scale_slot_bytes = 2u * Shape::kTileSize * s.sf_blocks;  // two planes, K and V
    s.flav_slot_bytes = s.sf_blocks * ax.rows * Shape::kTileSize;
    s.split = ax.sched != Sched::Persistent;
    return s;
}

struct Config {
    Axes ax;
    Tuning u;
    Shape s;
};

constexpr void require(const char* why, bool ok) { if (!ok) throw why; }

constexpr Config make_config(uint32_t group, uint32_t head_dim, uint32_t page, Sched sched, Tuning u) {
    const Axes ax{group, head_dim, page, sched};
    const Shape sh = shape_of(ax, u);
    const Config t{ax, u, sh};
    require("a shape or page this kernel does not instantiate",
            (group == 8u || group == 16u) && (head_dim == 128u || head_dim == 256u)
            && (page == 16u || page == 32u || page == 64u));
    require("a page-ring slot holds a power-of-two count of whole tiles (the producer's cursor masks by it)",
            sh.tiles_per_pt_slot * sh.pages_per_tile == u.pt_idx_per_slot
            && (sh.tiles_per_pt_slot & (sh.tiles_per_pt_slot - 1u)) == 0u);
    require("the page ring holds the producer's prologue (warpgroups + skew tiles before V(0)) and its skew-wide "
            "window across a slot boundary",
            u.pt_slots >= ceil_div(Roles::kSoftmaxWarpgroups + u.skew, sh.tiles_per_pt_slot)
            && u.pt_slots >= (u.skew == 0u ? 1u : ceil_div(u.skew, sh.tiles_per_pt_slot) + 1u));
    require("a warpgroup has one or two flavor slots (its SFB regions and stale flag cover two)",
            u.flav_slots == Roles::kSoftmaxWarpgroups || u.flav_slots == 2u * Roles::kSoftmaxWarpgroups);
    require("the partial slots split evenly between the warpgroups unless shared",
            u.part_shared || u.part_slots % Roles::kSoftmaxWarpgroups == 0u);
    require("shared partial slots take qk_dist == warpgroups (sufficient: each warpgroup's barrier ring stays within "
            "one lap)",
            !u.part_shared || u.qk_dist == Roles::kSoftmaxWarpgroups);
    require("the S depth is a multiple of the warpgroups (a warpgroup's scale slots alternate)",
            u.s_slots % Roles::kSoftmaxWarpgroups == 0u);
    require("a QK piece holds whole QK MMAs, a dim chunk whole pieces (or one piece spans all)",
            (u.qk_pieces & (u.qk_pieces - 1u)) == 0u && (head_dim / Shape::kMmaK) % u.qk_pieces == 0u
            && (u.qk_pieces == 1u || u.qk_pieces % sh.dim_chunks == 0u));
    require("qk_dist >= warpgroups (the max exchange needs every warpgroup's init partials before the first PV)",
            u.qk_dist >= Roles::kSoftmaxWarpgroups);
    require("the K / S / V rings hold the producer's prologue, and skew < qk_dist",
            sh.dim_chunks * Roles::kSoftmaxWarpgroups <= u.k_slots && Roles::kSoftmaxWarpgroups <= u.s_slots
            && Roles::kSoftmaxWarpgroups <= u.v_slots && u.skew < u.qk_dist);
    require("a register split: multiples of kRegGranule in [kRegMin, kRegMax], within the CTA's pool",
            u.reg_softmax % Roles::kRegGranule == 0u && u.reg_other % Roles::kRegGranule == 0u
            && u.reg_softmax >= Roles::kRegMin && u.reg_other >= Roles::kRegMin
            && u.reg_softmax <= Roles::kRegMax && u.reg_other <= Roles::kRegMax
            && Roles::kSoftmaxWarpgroups * u.reg_softmax + u.reg_other <= Roles::kRegPool);
    return t;
}

constexpr Config make_config(uint32_t group, uint32_t head_dim, uint32_t page, Sched sched) {
    return make_config(group, head_dim, page, sched, tuning_for(group, head_dim));
}

}  // namespace scaleshift
