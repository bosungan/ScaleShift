// decode/roles/feeder.cuh: the page feeder (warp 9) -- each item's page indices into the page ring, in walk order.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_pipeline_primitives.h>
#include <cutlass/pipeline/pipeline.hpp>
#include "../../params.h"
#include "../config.cuh"
#include "../../utils.cuh"
#include "contracts/walk.cuh"
#include "contracts/work_item.cuh"
#include "../split.cuh"

namespace scaleshift {

template <Config C> struct Feeder {   // the only place the walk order enters the fetch path
    using R = Rings<C>;
    struct Ports {
        typename R::Pt pt;
    };
    const DecodeParams& p;
    SharedStorage<C>& sm;
    Ports ports;
    static constexpr uint32_t kIdx = C.u.pt_idx_per_slot, kPerLane = ceil_div(kIdx, Roles::kWarpThreads);

    __device__ Feeder(const DecodeParams& p_, SharedStorage<C>& sm_)
        : p(p_), sm(sm_), ports{R::pt_pipe(sm_, Roles::Role::Feeder)} {}

    __device__ void run() {
        for (typename R::Item::PipelineState item_st;; ++item_st) {
            auto item = R::item_pipe(sm, Roles::Role::Feeder);   // per item: wait and read share one base
            item.consumer_wait(item_st);
            const WorkItem w = sm.item;
            item.consumer_release(item_st);
            if (w.b < 0) break;
            run_item(w, SplitKv<C>::span(p.seq_lens, sm, w));
        }
        SplitKv<C>::feeder_tail(sm);   // the cluster form's leader: GO to the peers once its K ring is free
    }

    __device__ void run_item(const WorkItem& w, const ItemSpan& span) {
        const uint32_t lane = cutlass::canonical_lane_idx();
        uint32_t lane_tile[kPerLane], lane_page[kPerLane];   // the lane's page: the slot's tile, the page in that tile
        #pragma unroll
        for (uint32_t j = 0; j < kPerLane; ++j) {
            lane_tile[j] = (lane + Roles::kWarpThreads * j) / C.s.pages_per_tile;
            lane_page[j] = (lane + Roles::kWarpThreads * j) % C.s.pages_per_tile;
        }
        const uint32_t n_tiles = (uint32_t)tiles_of(span.ctx_tot);
        const uint32_t n_span = (uint32_t)tiles_of(span.ctx_loop);
        const uint32_t n_slots = ceil_div(n_span, C.s.tiles_per_pt_slot);
        const WalkGeom geom = Walk<C>::geom(span.ctx_tot);
        const int last_page = geom.n_pages - 1;

        auto pt_st = cutlass::make_producer_start_state<typename R::Pt>();
        pt_st.advance(w.pt_slot0);
        for (uint32_t s = 0; s < n_slots; ++s) {
            ports.pt.producer_acquire(pt_st);
            #pragma unroll
            for (uint32_t j = 0; j < kPerLane; ++j) {
                if (kIdx % Roles::kWarpThreads != 0u && lane + Roles::kWarpThreads * j >= kIdx) break;
                const uint32_t tile_pos = s * C.s.tiles_per_pt_slot + lane_tile[j];
                const uint32_t tile = tile_pos < n_span
                                          ? (uint32_t)Walk<C>::tile((int)tile_pos + span.s_lo, (int)n_tiles)
                                          : n_tiles - 1u;
                const int first_page = tile == n_tiles - 1u ? geom.recent_page : (int)(tile * C.s.pages_per_tile);
                const int page = min(first_page + (int)lane_page[j], last_page);   // past the end: masked
                __pipeline_memcpy_async(sm.pt_ring + pt_st.index() * kIdx + lane + Roles::kWarpThreads * j,
                                        &p.block_tables[static_cast<size_t>(w.b) * p.block_table_stride + page],
                                        sizeof(int32_t));
            }
            ports.pt.producer_commit(pt_st, [](uint64_t* full) { __pipeline_arrive_on(full); });
            ++pt_st;
        }
    }
};

}  // namespace scaleshift
