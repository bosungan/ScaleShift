// decode/roles/softmax/softmax.cuh: the softmax warpgroups (warps 0-7) -- post-scaling, the fixed max, P, the flavors.
#pragma once
#include <cstdint>
#include <cfloat>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "../../../params.h"
#include "../../config.cuh"
#include "../../../utils.cuh"
#include "../contracts/flavor.cuh"
#include "../contracts/scale_tile.cuh"
#include "../contracts/softmax_surfaces.cuh"
#include "../contracts/tmem.cuh"
#include "../contracts/walk.cuh"
#include "../contracts/work_item.cuh"
#include "epilogue.cuh"
#include "p_range.cuh"
#include "../../split.cuh"

namespace scaleshift {

// Softmax: two warpgroups take alternate 128-key tiles of a work item; a thread = one key, all query rows.
// item: ring cursors to the WG's first tile, dead-key masks -> every tile -> l unscaled and summed over both WGs
//       -> WG0's epilogue
// tile: read_scales   this key's K / V block16 scales (smem)
//       post_scale    acc[row] = sum over b of s_K[b] x QK partial_b (TMEM)
//       first tile    mask dead keys (the leftover tile too); fix_max: the fixed max, exchanged between the WGs
//       exp_tile      P = exp2((acc - max) x scale); a row past E5M2's range raises s_P (p_range.cuh)
//       l += P;  pack_flavors: P x s_V -> E5M2 flavor bytes, PV's B operand (smem)
template <Config C> struct Softmax {
    using R = Rings<C>;
    using Role = Roles::Role;
    using Surfaces = SoftmaxSurfaces<C>;
    using PR = PRange<C>;

    static constexpr uint32_t kRow2s = C.ax.rows / 2u;
    static_assert(kRow2s % 4u == 0u, "the query rows split into whole row cores");
    static constexpr uint32_t kKeyScalePairs = C.s.sf_blocks / 2u;   // a key's E4M3 scales, two blocks a pair
    // the post-scaling TMEM load width in columns, tuned per shape: [rows 8, 16][head dim 128, 256]
    static constexpr uint32_t kLdColsTuned[2][2] = {{64u, 32u}, {32u, 16u}};
    static constexpr uint32_t kTmemLdCols = kLdColsTuned[C.ax.rows / 16u][C.ax.head_dim / 256u];
    static_assert(kTmemLdCols % C.ax.rows == 0u && kTmemLdCols <= Tmem<C>::kPieceCols,
                  "whole block16 groups, within a piece");
    static constexpr uint32_t kPostBlocksPerLoad = kTmemLdCols / C.ax.rows;
    static constexpr uint32_t kPostLoadsPerPiece = C.s.sf_blocks / kPostBlocksPerLoad / C.u.qk_pieces;
    static_assert(C.s.sf_blocks / kPostBlocksPerLoad % C.u.qk_pieces == 0u, "a QK piece: whole post-scaling loads");
    static constexpr uint32_t kRedScratchFloats = Roles::kWarpsPerWg * C.ax.rows;   // a WG's: a row set a warp
    static constexpr float kLog2e = 1.4426950408889634f;

    struct Storage {   // the reducers' scratch; the surfaces other roles read are softmax_surfaces.cuh's
        float scratch[Roles::kSoftmaxWarpgroups * kRedScratchFloats];
    };

    struct Ports {   // the scale and partial rings' consumer, the flavor ring's producer
        typename R::S s;
        typename R::Part part;   // partial<wg>
        typename R::Flav flav;   // committed through the port; no acquire (the ring is full-only)
    };

    struct ItemState {   // one work item's running state
        typename R::S::PipelineState s_st;                     // this warpgroup's next scale slot
        typename R::Part::PipelineState part_st;               // ... partial slot
        cutlass::PipelineState<C.u.part_slots> slot_st;        // part_shared: its next piece's slot
        typename R::Flav::PipelineState flav_st{0u, 1u, 0u};   // ... flavor slot, every slot free
        float l[C.ax.rows] = {};                               // l partials, in P-hat
        float2 bias[kRow2s];                                   // the exp bias, -scale_log2 x the fixed max
        float stale_floor = -INFINITY;                         // +inf while the other SFB region is stale: it votes
        bool first = true;                                     // the warpgroup's first tile of the item is next
        uint32_t lo_t0;                                        // the leftover tile's first key, ~0 without one
        bool dead_init, dead_lo;                               // this key is past the first / leftover's live keys
    };

    const DecodeParams& p;
    SharedStorage<C>& sm;
    Surfaces& surf;   // the surfaces (the SF block, the staging, the exchange slots)
    Ports ports;
    const uint32_t warp, wg, wq, lane0, lane, key, row_lane, bar_wg, tmem;
    const uint32_t grp;
    const float scale_log2;
    cutlass::PipelineState<1> copy_st;   // the copy barrier: one stage, walked per copy

    __device__ Softmax(const DecodeParams& p_, SharedStorage<C>& sm_, uint32_t warp_)
        : p(p_), sm(sm_), surf(sm_.surfaces),
          ports{R::s_pipe(sm_, Role::Softmax0), R::part_pipe(sm_, Roles::wg_of(warp_), Role::Softmax0),
                R::flav_pipe(sm_, Role::Softmax0)},   // Softmax0: either softmax warpgroup
          warp(warp_), wg(Roles::wg_of(warp_)), wq(warp_ % Roles::kWarpsPerWg),
          lane0((warp_ % Roles::kWarpsPerWg) * Roles::kWarpThreads), lane(cutlass::canonical_lane_idx()),
          key(lane0 + lane), row_lane(threadIdx.x % Ld16x256::kLanesPerCore),
          bar_wg(bar_softmax_wg(Roles::wg_of(warp_))),
          tmem(sm_.tmem_base), grp((uint32_t)(p_.num_qo_heads / p_.num_kv_heads)),
          scale_log2(p_.bmm1_scale * kLog2e) {}

    static __device__ uint32_t bar_softmax_wg(uint32_t wg) {   // a select: an add re-lays the registers
        return (wg == 0u) ? Roles::kBarSoftmaxWg0 : Roles::kBarSoftmaxWg1;
    }
    static __device__ void init(SharedStorage<C>& sm) { PR::init(sm); }   // the SF block (prologue)
    template <bool kIsMax, uint32_t kRows>
    __device__ void reduce_rows(float (&v)[kRows]) {   // butterfly, then 4 warps; a rendezvous separates two calls
        float* const scratch = sm.softmax.scratch + wg * kRedScratchFloats;
        #pragma unroll
        for (uint32_t off = 1; off < Roles::kWarpThreads; off <<= 1) {
            #pragma unroll
            for (uint32_t q = 0; q < kRows; ++q) {
                const float o = __shfl_xor_sync(0xffffffffu, v[q], off);
                v[q] = kIsMax ? fmaxf(v[q], o) : v[q] + o;
            }
        }
        constexpr uint32_t kWarps = Roles::kWarpsPerWg;
        if (lane == 0u) {   // one publisher per warp; all 32 agree by now
            #pragma unroll
            for (uint32_t q = 0; q < kRows; ++q) scratch[wq * kRows + q] = v[q];
        }
        __barrier_sync_count(bar_wg, Roles::kWarpgroupThreads);
        #pragma unroll
        for (uint32_t h = 0; h < kRows / 2u; ++h) {
            const float2 t = *reinterpret_cast<const float2*>(scratch + 2u * h);
            v[2u * h] = t.x; v[2u * h + 1u] = t.y;
        }
        #pragma unroll
        for (uint32_t w = 1; w < kWarps; ++w) {
            float o[kRows];
            #pragma unroll
            for (uint32_t h = 0; h < kRows / 2u; ++h) {
                const float2 t = *reinterpret_cast<const float2*>(scratch + w * kRows + 2u * h);
                o[2u * h] = t.x; o[2u * h + 1u] = t.y;
            }
            #pragma unroll
            for (uint32_t q = 0; q < kRows; ++q) v[q] = kIsMax ? fmaxf(v[q], o[q]) : v[q] + o[q];
        }
    }

    static __device__ void rendezvous() {
        __barrier_sync_count(Roles::kBarSoftmax, Roles::kSoftmaxWarpgroups * Roles::kWarpgroupThreads);
    }

    __device__ void publish_rows(float* slot, const float (&v)[C.ax.rows]) {   // lane 0 of the warpgroup's warp 0
        if (wq == 0u && lane == 0u) {
            #pragma unroll
            for (uint32_t q = 0; q < C.ax.rows; q += 4u)
                *reinterpret_cast<float4*>(slot + q) = make_float4(v[q], v[q + 1u], v[q + 2u], v[q + 3u]);
        }
    }

    static __device__ __half v_scale_f16(const __nv_fp8x2_e4m3 (&v)[kKeyScalePairs], uint32_t f) {   // flavor f's, raw
        const __half2 hv = __half2(v[f / 2u]);
        return (f & 1u) ? __high2half(hv) : __low2half(hv);
    }
    static __device__ uint32_t flav4_e5m2(__half2 p0, __half2 p1, __half sv) {
        const __half2 s = __half2half2(sv);
        return __nv_fp8x4_e5m2(__hmul2(p0, s), __hmul2(p1, s)).__x;   // P's only rounding; satfinite never fires
    }

    __device__ void run() {
        cuda::ptx::tcgen05_fence_after_thread_sync();   // the CTA barrier (TMEM alloc, the SF block) -> the copy
        PR::reset_regions(surf, warp, tmem, copy_st.phase());   // by their later writer, before its first flavor commit
        ++copy_st;
        for (typename R::Item::PipelineState item_st;; ++item_st) {
            auto item = R::item_pipe(sm, Role::Softmax0);   // per item: wait and read share one base
            item.consumer_wait(item_st);
            const WorkItem w = sm.item;
            item.consumer_release(item_st);
            if (w.b < 0) break;
            run_item(w, SplitKv<C>::span(p.seq_lens, sm, w), item_st.count() & 1u);   // the per-item barriers' phase
        }
        SplitKv<C>::softmax_tail(p, sm, wg, grp);   // WG0's partial / reduce / emit
    }

    __device__ void finish() {
        namespace ptx = cuda::ptx;
        if (wg == 0u) cudaTriggerProgrammaticLaunchCompletion();   // PDL: WG0 owns the last output store
        if (warp == 0u) ptx::tcgen05_dealloc(ptx::cta_group_1, sm.tmem_base, uint32_t(Tmem<C>::kCols));
    }

    static __device__ void seek_first(ItemState& it, uint32_t first_tile) {
        // the item's cursors at the WG's first tile: shared slots count every tile's pieces, the ring only this WG's
        it.s_st.advance(first_tile);
        it.part_st.advance(C.u.qk_pieces * (first_tile / Roles::kSoftmaxWarpgroups));
        if constexpr (C.u.part_shared) it.slot_st.advance(C.u.qk_pieces * first_tile);
        it.flav_st.advance(first_tile);
    }

    __device__ void run_item(const WorkItem& w, const ItemSpan& span, uint32_t item_phase) {
        const uint32_t ctx = (uint32_t)span.ctx_loop;   // the loop's bound; the masks are the sequence's (ctx_tot)
        rendezvous();   // the top of the item

        ItemState it;

        const uint32_t first_seq = (wg ^ w.tile0) & 1u;   // WG q owns (G + s) & 1 == q; values WG-independent
        seek_first(it, w.tile0 + first_seq);

        const WalkGeom geom = Walk<C>::geom(span.ctx_tot);   // short: the recent tile (a first tile), the leftover
        const int lo_s = geom.n_tiles - 1 - span.s_lo;   // the leftover's local position (another split's when >= span)
        const bool has_lo = geom.leftover_live > 0 && geom.n_full >= 1
                            && (!C.s.split || lo_s * (int)Shape::kTileSize < (int)ctx);
        it.lo_t0 = has_lo ? (uint32_t)(lo_s * (int)Shape::kTileSize) : ~0u;
        it.dead_init = key >= Walk<C>::live_keys_of_seq(span.s_lo + (int)first_seq, geom);
        it.dead_lo = has_lo && key >= geom.leftover_live;

        constexpr uint32_t kStep = Roles::kSoftmaxWarpgroups * Shape::kTileSize;   // a warpgroup's tiles alternate
        for (uint32_t t0 = first_seq * Shape::kTileSize; t0 < ctx; t0 += kStep)
            run_tile(it, w, span, t0);

        if (it.first && span.s_lo == 0) {   // owned no tile: join the exchange with -FLT_MAX
            float lowest[C.ax.rows];
            #pragma unroll
            for (uint32_t q = 0; q < C.ax.rows; ++q) lowest[q] = -FLT_MAX;
            publish_rows(surf.max_slot[wg], lowest);
            rendezvous();
        }

        if (PR::item_end(it.l, surf, sm.o_done, item_phase, warp, tmem, copy_st.phase())) ++copy_st;
        reduce_rows<false>(it.l);   // a plain sum: the max fixed, every warp's l unscaled
        publish_rows(surf.l_merge[wg], it.l);
        rendezvous();   // both warpgroups' l published
        if (wg == 0u && SplitKv<C>::runs_epilogue(span)) epilogue(w, item_phase);
    }

    __device__ void epilogue(const WorkItem& w, uint32_t item_phase) {   // WG0: the staging is free by now
        namespace ptx = cuda::ptx;
        float l_sum[C.s.row_cores][2], row_f[C.s.row_cores][2];
        Epilogue<C>::l_rows(l_sum, &surf.l_merge[0][0], row_lane);
        Epilogue<C>::row_factors(row_f, l_sum, p.bmm2_scale);   // ahead of the o_done wait
        sm.o_done.wait(item_phase);
        ptx::tcgen05_fence_after_thread_sync();
        uint32_t o[Tmem<C>::kOWords];
        Epilogue<C>::o_words(o, tmem, wq, lane0);
        ptx::tcgen05_fence_before_thread_sync();
        Epilogue<C>::emit(static_cast<uint8_t*>(p.out), p.num_qo_heads, surf.stage, o, row_f, w.b, w.kvh, grp, row_lane,
                          lane0);
    }

    __device__ void run_tile(ItemState& it, const WorkItem& w, const ItemSpan& span, uint32_t t0) {
        alignas(8) __nv_fp8x2_e4m3 k_scale[kKeyScalePairs], v_scale[kKeyScalePairs];
        read_scales(it, k_scale, v_scale);
        float2 acc[kRow2s];
        post_scale(it, k_scale, acc);
        if (it.first || t0 == it.lo_t0) {   // one branch keeps the masks off the steady acc -> exp chain
            const bool is_first = it.first;
            it.first = false;
            if (is_first ? it.dead_init : it.dead_lo) {   // a dead key: exp2(-FLT_MAX) is exactly 0
                #pragma unroll
                for (uint32_t q2 = 0; q2 < kRow2s; ++q2) acc[q2] = make_float2(-FLT_MAX, -FLT_MAX);
            }
            if (is_first) fix_max(it, span, acc);
        }
        float2 pexp[kRow2s];
        exp_tile(it, acc, pexp);   // the flavor slot is free: part_full(t) proved PV(previous) done
        __half2 hpk[kRow2s];   // one f16x2 per two rows
        #pragma unroll
        for (uint32_t q2 = 0; q2 < kRow2s; ++q2) {
            hpk[q2] = __floats2half2_rn(pexp[q2].x, pexp[q2].y);
            const float2 lp = __fadd2_rn(make_float2(it.l[2u * q2], it.l[2u * q2 + 1u]), pexp[q2]);
            it.l[2u * q2] = lp.x; it.l[2u * q2 + 1u] = lp.y;   // l over the f32 exponentials the byte carries
        }
        pack_flavors(it, hpk, v_scale);
    }

    __device__ void read_scales(ItemState& it, __nv_fp8x2_e4m3 (&k_scale)[kKeyScalePairs],   // freed at once
                                __nv_fp8x2_e4m3 (&v_scale)[kKeyScalePairs]) {
        ports.s.consumer_wait(it.s_st);
        const uint8_t* const k_row =
            sm.s_ring + it.s_st.index() * C.s.scale_slot_bytes + ScaleTile<C>::key_offset(wq, lane);
        #pragma unroll
        for (uint32_t j = 0; j < kKeyScalePairs / 4u; ++j) {   // 8 B of K scales, 8 B of V
            *reinterpret_cast<uint2*>(&k_scale[4u * j]) = *reinterpret_cast<const uint2*>(k_row + 8u * j);
            *reinterpret_cast<uint2*>(&v_scale[4u * j]) =
                *reinterpret_cast<const uint2*>(k_row + ScaleTile<C>::kPageBytes + 8u * j);
        }
        // The release alone can complete before the two loads return, and the mbarrier does not order a TMA refill
        // (async proxy) after generic loads: without the fence tile s could read tile s+2's scales.
        cutlass::arch::fence_view_async_shared();
        ports.s.consumer_release(it.s_st);
        it.s_st.advance(Roles::kSoftmaxWarpgroups);
    }

    __device__ uint32_t slot_col(const ItemState& it) const {   // shared slots by slot_st, per-WG slots by part_st
        return Tmem<C>::part_col(wg, C.u.part_shared ? it.slot_st.index() : it.part_st.index());
    }
    __device__ void free_slot(ItemState& it, bool last_piece) {
        // the slot read: shared slots arrive part_free, per-WG slots release the ring, deep rings never do; then the
        // next piece (shared slots: past the other warpgroup's pieces after a tile's last)
        if constexpr (C.u.part_shared) sm.part_free[it.slot_st.index()].arrive();
        else if constexpr (R::kPartReleased) ports.part.consumer_release(it.part_st);
        ++it.part_st;
        if constexpr (C.u.part_shared) {
            ++it.slot_st;
            if (last_piece) it.slot_st.advance(C.u.qk_pieces * (Roles::kSoftmaxWarpgroups - 1u));
        }
    }

    __device__ void post_scale(ItemState& it, const __nv_fp8x2_e4m3 (&k_scale)[kKeyScalePairs], float2 (&acc)[kRow2s]) {
        namespace ptx = cuda::ptx;
        float s[C.s.sf_blocks];   // acc = sum over the block16 blocks of K scale x partial
        #pragma unroll
        for (uint32_t i = 0; i < C.s.sf_blocks / 2u; ++i) {
            const float2 pr2 = __half22float2(__half2(k_scale[i]));
            s[2u * i] = pr2.x; s[2u * i + 1u] = pr2.y;
        }
        #pragma unroll
        for (uint32_t q2 = 0; q2 < kRow2s; ++q2) acc[q2] = make_float2(0.0f, 0.0f);
        constexpr uint32_t L = kPostLoadsPerPiece;   // loads of one piece
        #pragma unroll
        for (uint32_t pi = 0; pi < C.u.qk_pieces; ++pi) {
            ports.part.consumer_wait(it.part_st);
            ptx::tcgen05_fence_after_thread_sync();
            const uint32_t addr = lane0 << 16 | (tmem + slot_col(it));
            uint32_t buf[2][kTmemLdCols];
            ptx::tcgen05_ld_32x32b(buf[0], addr);
            #pragma unroll
            for (uint32_t j = 0; j < L; ++j) {
                ptx::tcgen05_wait_ld();   // completes load j
                if (j + 1u < L) ptx::tcgen05_ld_32x32b(buf[(j + 1u) & 1u], addr + kTmemLdCols * (j + 1u));
                #pragma unroll
                for (uint32_t h = 0; h < kPostBlocksPerLoad; ++h) {
                    const uint32_t bb = kPostBlocksPerLoad * (pi * L + j) + h;
                    const uint32_t* const half = buf[j & 1u] + C.ax.rows * h;
                    const float2 sb = make_float2(s[bb], s[bb]);
                    #pragma unroll
                    for (uint32_t q2 = 0; q2 < kRow2s; ++q2)
                        acc[q2] = __ffma2_rn(sb, make_float2(__int_as_float(half[2u * q2]),
                                                             __int_as_float(half[2u * q2 + 1u])), acc[q2]);
                }
            }
            ptx::tcgen05_fence_before_thread_sync();
            free_slot(it, pi + 1u == C.u.qk_pieces);
        }
    }

    __device__ void fix_max(ItemState& it, const ItemSpan& span, const float2 (&acc)[kRow2s]) {   // once an item a WG
        float m[C.ax.rows];   // the fixed max
        if (span.s_lo == 0) {   // split 0's; a reader takes the fixed max below
            float row_max[C.ax.rows];
            #pragma unroll
            for (uint32_t q2 = 0; q2 < kRow2s; ++q2) {
                row_max[2u * q2] = acc[q2].x; row_max[2u * q2 + 1u] = acc[q2].y;
            }
            reduce_rows<true>(row_max);   // the warpgroup's 128 keys
            publish_rows(surf.max_slot[wg], row_max);
            rendezvous();   // the max exchange
            #pragma unroll
            for (uint32_t q = 0; q < C.ax.rows; ++q) m[q] = fmaxf(surf.max_slot[0][q], surf.max_slot[1][q]);
        }
        SplitKv<C>::exchange_fixed_max(p, sm, span, warp, m);   // split 0 publishes it once the exchange folded
        #pragma unroll
        for (uint32_t q2 = 0; q2 < kRow2s; ++q2)
            it.bias[q2] = __fmul2_rn(make_float2(-scale_log2, -scale_log2),   // item invariants
                                     make_float2(m[2u * q2], m[2u * q2 + 1u]));
    }

    __device__ void exp_tile(ItemState& it, const float2 (&acc)[kRow2s], float2 (&pexp)[kRow2s]) {
        float2 x[kRow2s];
        #pragma unroll
        for (uint32_t q2 = 0; q2 < kRow2s; ++q2)
            x[q2] = __ffma2_rn(acc[q2], make_float2(scale_log2, scale_log2), it.bias[q2]);
        float vote_max = it.stale_floor;   // a stale region votes too; an ordered compare: NaN never votes
        #pragma unroll
        for (uint32_t q2 = 0; q2 < kRow2s; ++q2) vote_max = fmaxf(vote_max, fmaxf(x[q2].x, x[q2].y));
        const bool raise_now = __any_sync(0xffffffffu, vote_max > PR::kLog2Sat);   // none: the clamp-only bits
        #pragma unroll
        for (uint32_t q2 = 0; q2 < kRow2s; ++q2) pexp[q2] = make_float2(exp2f(x[q2].x), exp2f(x[q2].y));
        if (raise_now) {   // warp-uniform; everything the tile carries forward comes back under the raised s_P
            const uint32_t raised = PR::raise_tile(x, it.l, it.bias, pexp, surf, warp, tmem, it.flav_st.index(),
                                                   copy_st.phase());
            ++copy_st;   // the raise always copies
            it.stale_floor = (PR::kTwoSlots && raised != 0u) ? INFINITY : -INFINITY;   // the next region: stale
        }
    }

    __device__ void pack_flavors(ItemState& it, const __half2 (&hpk)[kRow2s],
                                 const __nv_fp8x2_e4m3 (&v_scale)[kKeyScalePairs]) {
        uint8_t* const slot = sm.flav_ring + it.flav_st.index() * C.s.flav_slot_bytes;   // this key's row a dim chunk
        #pragma unroll
        for (uint32_t h = 0; h < C.s.dim_chunks; ++h) {
            #pragma unroll
            for (uint32_t c4 = 0; c4 < C.s.pv_n / Shape::kCoreRowBytes; ++c4) {
                uint32_t w4[4];
                #pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) {
                    const uint32_t n = 16u * c4 + 4u * e;
                    const uint32_t f = h * C.s.flav_per_chunk + Flavor<C>::flav_of(n);
                    const uint32_t q2 = Flavor<C>::query_of(n) / 2u;
                    w4[e] = flav4_e5m2(hpk[q2], hpk[q2 + 1u], v_scale_f16(v_scale, f));
                }
                const uint4 v4 = make_uint4(w4[0], w4[1], w4[2], w4[3]);
                *reinterpret_cast<uint4*>(slot + Flavor<C>::flav_byte(key, h, c4)) = v4;
            }
        }
        ports.flav.producer_commit(it.flav_st, [](auto*) { cutlass::arch::fence_view_async_shared(); });
        it.flav_st.advance(Roles::kSoftmaxWarpgroups);
    }
};

}  // namespace scaleshift
