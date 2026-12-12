// decode/roles/producer.cuh: the TMA producer (warp 11) -- the K chunks, the merged scale slots, the V^T tiles.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cutlass/pipeline/pipeline.hpp>
#include "../../params.h"
#include "../config.cuh"
#include "../../utils.cuh"
#include "contracts/kv_tile.cuh"
#include "contracts/scale_tile.cuh"
#include "contracts/work_item.cuh"
#include "../split.cuh"

namespace scaleshift {

template <Config C> struct Producer {   // K(s + skew) S(s + skew) V(s) a tile; one blocking wait a slot
    struct Storage {   // map / ring bases staged in smem (see run())
        alignas(16) unsigned long long map_stage[3];
        uint32_t ring_stage[2];   // the V and S rings
    };
    using R = Rings<C>;   // every barrier through CUTLASS
    using ST = ScaleTile<C>;
    const DecodeParams& p;
    SharedStorage<C>& sm;
    typename R::K kp;
    typename R::V vp;
    typename R::S sp;
    typename R::Pt pt;

    __device__ Producer(const DecodeParams& p_, SharedStorage<C>& sm_)
        : p(p_), sm(sm_), kp(R::k_pipe(sm_, Roles::Role::Producer)), vp(R::v_pipe(sm_, Roles::Role::Producer)),
          sp(R::s_pipe(sm_, Roles::Role::Producer)), pt(R::pt_pipe(sm_, Roles::Role::Producer)) {}

    __device__ void run() {
        namespace ptx = cuda::ptx;

        // staged through smem: ptxas keeps the re-read addresses, not re-forming them per box
        unsigned long long* const map_stage = sm.producer.map_stage;
        uint32_t* const ring_stage = sm.producer.ring_stage;
        if (cutlass::canonical_lane_idx() == 0) {
            map_stage[0] = reinterpret_cast<unsigned long long>(&p.map_k);
            map_stage[1] = reinterpret_cast<unsigned long long>(&p.map_scales);
            map_stage[2] = reinterpret_cast<unsigned long long>(&p.map_vt);
            ring_stage[0] = cute::cast_smem_ptr_to_uint(sm.v_ring);
            ring_stage[1] = cute::cast_smem_ptr_to_uint(sm.s_ring);
        }
        __syncwarp();
        const auto* const map_k = reinterpret_cast<const uint8_t*>(*(volatile unsigned long long*)&map_stage[0]);
        const auto* const map_scales = reinterpret_cast<const uint8_t*>(*(volatile unsigned long long*)&map_stage[1]);
        const auto* const map_vt = reinterpret_cast<const uint8_t*>(*(volatile unsigned long long*)&map_stage[2]);
        const uint32_t k_ring = cute::cast_smem_ptr_to_uint(sm.k_ring);
        const uint32_t v_ring = *(volatile uint32_t*)&ring_stage[0];
        const uint32_t s_ring = *(volatile uint32_t*)&ring_stage[1];

        for (typename R::Item::PipelineState item_st;; ++item_st) {
            auto item = R::item_pipe(sm, Roles::Role::Producer);   // per item: wait and read share one base
            item.consumer_wait(item_st);
            const WorkItem w = sm.item;
            item.consumer_release(item_st);
            if (w.b < 0) break;
            const int kvh = w.kvh;
            const int s_col = kvh * (int)(ST::kPageBytes / ST::kMapElemBytes);   // the head's piece of a map row
            const uint32_t n_span = (uint32_t)tiles_of(SplitKv<C>::span(p.seq_lens, sm, w).ctx_loop);

            const uint32_t g = w.tile0, pb = w.pt_slot0;
            auto k_st = cutlass::make_producer_start_state<typename R::K>();
            k_st.advance(C.s.dim_chunks * g);
            auto v_st = cutlass::make_producer_start_state<typename R::V>();
            v_st.advance(g);
            auto s_st = cutlass::make_producer_start_state<typename R::S>();
            s_st.advance(g);
            cutlass::PipelineState<C.u.pt_slots * C.s.tiles_per_pt_slot> pt_k_st;   // the page ring in tiles
            pt_k_st.advance(C.s.tiles_per_pt_slot * pb);
            auto pt_v_st = pt_k_st;
            uint32_t nv = g;
            const uint32_t v_last = g + n_span - 1u;   // the item's last V box releases its page-table slot

            int page_idx[C.s.pages_per_tile];

            auto issue_k = [&]() {
                // a tile opening a page-table slot first waits for the feeder to fill it (Pt cursor = pt_k_st's slot)
                if ((pt_k_st.index() & (C.s.tiles_per_pt_slot - 1u)) == 0u) {
                    typename R::Pt::PipelineState pt_st(pt_k_st.index() / C.s.tiles_per_pt_slot, pt_k_st.phase(), 0u);
                    cutlass::ConsumerToken t{cutlass::BarrierStatus::WaitAgain};
                    do { t = pt.consumer_try_wait(pt_st); } while (t == cutlass::BarrierStatus::WaitAgain);
                    pt.consumer_wait(pt_st, t);
                }
                const uint32_t pt_base = pt_k_st.index() * C.s.pages_per_tile;
                #pragma unroll
                for (uint32_t pg = 0; pg < C.s.pages_per_tile; ++pg) {
                    page_idx[pg] = sm.pt_ring[pt_base + pg];
                }
                #pragma unroll
                for (uint32_t c = 0; c < C.s.dim_chunks; ++c) {
                    const uint32_t kbase_a = k_ring + C.s.k_chunk_bytes * k_st.index();
                    cutlass::ProducerToken tok{cutlass::BarrierStatus::WaitAgain};   // the K slot's last lap released
                    do { tok = kp.producer_try_acquire(k_st); } while (tok == cutlass::BarrierStatus::WaitAgain);
                    kp.producer_acquire(k_st, tok);              // the leader arms the chunk's bytes
                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t pg = 0; pg < C.s.pages_per_tile; ++pg)
                            ptx::cp_async_bulk_tensor(ptx::space_cluster, ptx::space_global,
                                                      static_cast<uint8_t*>(__cvta_shared_to_generic(kbase_a))
                                                          + pg * KvTile<C>::kKPageBytes,
                                                      map_k, {(int)(Shape::kDimChunkSize * c), 0, kvh, page_idx[pg]},
                                                      kp.producer_get_barrier(k_st));
                    }
                    ++k_st;
                }
            };
            auto issue_s = [&]() {
                const uint32_t sbase_a = s_ring + C.s.scale_slot_bytes * s_st.index();
                cutlass::ProducerToken tok{cutlass::BarrierStatus::WaitAgain};   // the S slot's previous lap gathered
                do { tok = sp.producer_try_acquire(s_st); } while (tok == cutlass::BarrierStatus::WaitAgain);
                sp.producer_acquire(s_st, tok);
                ++pt_k_st;
                if (cute::elect_one_sync())
                    sp.producer_expect_transaction(s_st);   // the slot's bytes
                #pragma unroll
                for (uint32_t pg = 0; pg < C.s.pages_per_tile; pg += ST::kGatherPages) {
                    const int r0 = (int)ST::kPlanes * page_idx[pg], r1 = (int)ST::kPlanes * page_idx[pg + 1u];
                    const uint32_t dst = sbase_a + pg * ST::kPlanes * ST::kPageBytes;   // K, V rows of two pages
                    if (cute::elect_one_sync())
                        ptx::cp_async_bulk_tensor_tile_gather4(ptx::space_shared, ptx::space_global,
                                                               static_cast<uint8_t*>(__cvta_shared_to_generic(dst)),
                                                               map_scales, {s_col, r0, r0 + 1, r1, r1 + 1},
                                                               sp.producer_get_barrier(s_st));
                }
                if (cute::elect_one_sync())
                    sp.producer_commit(s_st);   // the one arrive
                ++s_st;
            };
            auto issue_v = [&]() {
                const uint32_t s = nv++;
                const uint32_t pt_base = pt_v_st.index() * C.s.pages_per_tile;
                const uint32_t vbase_a = v_ring + C.s.vt_tile_bytes * v_st.index();
                #pragma unroll
                for (uint32_t pg = 0; pg < C.s.pages_per_tile; ++pg) {
                    page_idx[pg] = sm.pt_ring[pt_base + pg];
                }
                cutlass::ProducerToken tok{cutlass::BarrierStatus::WaitAgain};   // the V slot's previous lap released
                do { tok = vp.producer_try_acquire(v_st); } while (tok == cutlass::BarrierStatus::WaitAgain);
                vp.producer_acquire(v_st, tok);              // the leader arms the tile's bytes
                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t pg = 0; pg < C.s.pages_per_tile; ++pg)
                        ptx::cp_async_bulk_tensor(ptx::space_cluster, ptx::space_global,
                                                  static_cast<uint8_t*>(__cvta_shared_to_generic(vbase_a))
                                                      + pg * KvTile<C>::kVtPageBytes,
                                                  map_vt, {0, 0, kvh, page_idx[pg]}, vp.producer_get_barrier(v_st));
                }
                if ((pt_v_st.index() & (C.s.tiles_per_pt_slot - 1u)) == C.s.tiles_per_pt_slot - 1u || s == v_last)
                    R::empty(sm.pipes.pt, pt_v_st.index() / C.s.tiles_per_pt_slot).arrive();
                ++v_st;
                ++pt_v_st;
            };

            cudaGridDependencySynchronize();   // PDL: before the item's first box
            const uint32_t n_init = min(n_span, Roles::kSoftmaxWarpgroups);
            const uint32_t n_kinit = min(n_span, Roles::kSoftmaxWarpgroups + C.u.skew);
            for (uint32_t s = 0; s < n_kinit; ++s) { issue_k(); issue_s(); }
            for (uint32_t s = 0; s < n_init;  ++s) issue_v();
            #pragma unroll 1
            for (uint32_t s = Roles::kSoftmaxWarpgroups; s < n_span; ++s) {
                if (s + C.u.skew < n_span) { issue_k(); issue_s(); }
                issue_v();
            }
        }
    }
};

}  // namespace scaleshift
