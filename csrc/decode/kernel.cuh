// decode/kernel.cuh: the kernel view -- the rings, the CTA's shared memory and budgets, the prologue, the dispatch.
// A work item is one query-group tile (min_grp <= grp <= rows; the host checks it).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cutlass/pipeline/pipeline.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include "../params.h"
#include "config.cuh"
#include "roles/sequencer.cuh"
#include "roles/feeder.cuh"
#include "roles/producer.cuh"
#include "roles/issuer.cuh"
#include "roles/softmax/softmax.cuh"
#include "split.cuh"
#include "../utils.cuh"

namespace scaleshift {

template <Config C> struct Rings {   // each ring: producer -> consumer: what one slot holds
    static constexpr cute::false_type kNoInitBarriers{}, kNoInitMasks{};
    using OneCta = cute::Shape<cute::_1, cute::_1, cute::_1>;   // the SM100 pipelines' cluster shape: no multicast
    using Item = cutlass::PipelineAsync<1>;                            // sequencer -> all warps: the WorkItem
    using Pt   = cutlass::PipelineAsync<C.u.pt_slots>;                 // feeder -> producer: a slot's page indices
    using K    = cutlass::PipelineTmaUmmaAsync<C.u.k_slots, OneCta>;   // producer -> issuer: a K tile's dim chunk
    using V    = cutlass::PipelineTmaUmmaAsync<C.u.v_slots, OneCta>;   // producer -> issuer: a V^T tile
    using S    = cutlass::PipelineTransactionAsync<C.u.s_slots>;       // producer -> softmax WG: a tile's K + V scales
    using Flav = cutlass::PipelineUmmaConsumerAsync<C.u.flav_slots>;   // softmax WG -> issuer: a tile's flavors
    using Part = cutlass::PipelineUmmaAsync<C.u.part_shared ? C.u.qk_pieces  // issuer -> softmax WG: a QK piece in TMEM
                                            : C.u.part_slots / Roles::kSoftmaxWarpgroups>;

    // elided empty sides
    static constexpr bool kPartReleased = C.u.part_slots < C.u.qk_dist * C.u.qk_pieces;
    static_assert(!C.u.part_shared || kPartReleased, "shared partial slots are always released");
    static_assert(C.u.flav_slots >= C.u.qk_dist, "the flavor ring has no empty side: flav_slots >= qk_dist");

    // a slot's barrier, for the sites that bypass the pipe object (sm.pipes.X)
    template <class SS> static __device__ auto& empty(SS& ring, uint32_t slot) { return ring.empty_barrier_[slot]; }

    // each ring's arrival counts, transaction bytes, initializing warp
    using Role = Roles::Role;
    template <class P> static __device__ auto side(Role who, Role producer) {
        return who == producer ? P::ThreadCategory::Producer : P::ThreadCategory::Consumer;
    }
    static __device__ typename Item::Params item_params(Role who) {
        typename Item::Params q;
        q.role = side<Item>(who, Role::Sequencer);
        q.producer_arv_count = Roles::kWarpThreads;
        q.consumer_arv_count = Roles::kCtaThreads - Roles::kWarpThreads;
        q.initializing_warp = (int)Roles::kWarpSequencer;
        return q;
    }
    static __device__ typename Pt::Params pt_params(Role who) {
        typename Pt::Params q;
        q.role = side<Pt>(who, Role::Feeder);
        q.producer_arv_count = Roles::kWarpThreads;
        q.consumer_arv_count = Roles::kWarpThreads;
        q.initializing_warp = (int)Roles::kWarpFeeder;
        return q;
    }
    // K / V: the producer drives its side by barrier address (producer.cuh); these Params only shape the init
    template <class P> static __device__ typename P::Params tma_params(Role who, uint32_t transaction_bytes) {
        typename P::Params q;
        q.transaction_bytes = transaction_bytes;
        q.role = side<P>(who, Role::Producer);
        // lane 0 arms the slot's bytes (the pipeline's leader); the TMA issue elects its own lane
        q.is_leader = who == Role::Producer && cutlass::canonical_lane_idx() == 0;
        q.num_consumers = 1;
        q.initializing_warp = (int)Roles::kWarpProducer;
        return q;
    }
    static __device__ typename S::Params s_params(Role who) {
        typename S::Params q;
        q.role = side<S>(who, Role::Producer);
        q.transaction_bytes = C.s.scale_slot_bytes;
        q.producer_arv_count = 1;
        q.consumer_arv_count = Roles::kWarpgroupThreads;
        q.initializing_warp = (int)Roles::kWarpProducer;
        return q;
    }
    static __device__ typename Part::Params part_params(Role who) {
        typename Part::Params q;
        q.role = side<Part>(who, Role::Issuer);
        q.producer_arv_count = 1;
        q.consumer_arv_count = Roles::kWarpgroupThreads;
        q.initializing_warp = (int)Roles::kWarpIssuer;
        return q;
    }
    static __device__ typename Flav::Params flav_params(Role who) {
        typename Flav::Params q;
        q.role = side<Flav>(who, Role::Softmax0);
        q.producer_arv_count = Roles::kWarpgroupThreads;
        q.consumer_arv_count = 1;
        q.initializing_warp = (int)Roles::kWarpIssuer;
        return q;
    }
    // a role's end of a ring
    static __device__ Item item_pipe(SharedStorage<C>& sm, Role who) {
        return Item(sm.pipes.item, item_params(who), kNoInitBarriers);
    }
    static __device__ Pt pt_pipe(SharedStorage<C>& sm, Role who) {
        return Pt(sm.pipes.pt, pt_params(who), kNoInitBarriers);
    }
    static __device__ K k_pipe(SharedStorage<C>& sm, Role who) {
        return K(sm.pipes.k, tma_params<K>(who, C.s.k_chunk_tx), OneCta{}, kNoInitBarriers, kNoInitMasks);
    }
    static __device__ V v_pipe(SharedStorage<C>& sm, Role who) {
        return V(sm.pipes.v, tma_params<V>(who, C.s.vt_tile_tx), OneCta{}, kNoInitBarriers, kNoInitMasks);
    }
    static __device__ S s_pipe(SharedStorage<C>& sm, Role who) {
        return S(sm.pipes.s, s_params(who), kNoInitBarriers);
    }
    static __device__ Part part_pipe(SharedStorage<C>& sm, uint32_t wg, Role who) {
        return Part(sm.pipes.part[wg], part_params(who), OneCta{}, kNoInitBarriers, kNoInitMasks);
    }
    static __device__ Flav flav_pipe(SharedStorage<C>& sm, Role who) {
        return Flav(sm.pipes.flav, flav_params(who), OneCta{}, kNoInitBarriers, kNoInitMasks);
    }
    static __device__ void init(SharedStorage<C>& sm) {
        Item::init_barriers(sm.pipes.item, item_params(Role::Sequencer));
        Pt::init_barriers(sm.pipes.pt, pt_params(Role::Feeder));
        K::init_barriers(sm.pipes.k, tma_params<K>(Role::Producer, C.s.k_chunk_tx), OneCta{});
        V::init_barriers(sm.pipes.v, tma_params<V>(Role::Producer, C.s.vt_tile_tx), OneCta{});
        S::init_barriers(sm.pipes.s, s_params(Role::Producer));
        for (uint32_t wg = 0; wg < Roles::kSoftmaxWarpgroups; ++wg)
            Part::init_barriers(sm.pipes.part[wg], part_params(Role::Issuer));
        // Flav has no init_barriers of its own (PipelineAsync's storage)
        cutlass::PipelineAsync<C.u.flav_slots>::init_barriers(sm.pipes.flav, flav_params(Role::Issuer));
        if (static_cast<uint32_t>(cutlass::canonical_warp_idx_sync()) == Roles::kWarpIssuer && cute::elect_one_sync()) {
            sm.q_full.init(1);
            sm.o_done.init(1);
            if constexpr (C.u.part_shared)
                for (uint32_t s = 0; s < C.u.part_slots; ++s) sm.part_free[s].init(Roles::kWarpgroupThreads);
        }
        cutlass::arch::fence_barrier_init();
    }
};

// The CTA's shared memory: the ring slots (K at the 1 024-aligned base), each role's storage, the barriers.
template <Config C> struct SharedStorage {
    alignas(128) uint8_t k_ring[C.u.k_slots * C.s.k_chunk_bytes];
    alignas(128) uint8_t v_ring[C.u.v_slots * C.s.vt_tile_bytes];
    alignas(128) uint8_t s_ring[C.u.s_slots * C.s.scale_slot_bytes];
    typename Issuer<C>::Storage issuer;          // the Q image
    alignas(16) uint8_t flav_ring[C.u.flav_slots * C.s.flav_slot_bytes];
    SoftmaxSurfaces<C> surfaces;                 // the SF block, the staging, the exchange slots (a contract)
    typename Softmax<C>::Storage softmax;        // the reducers' scratch
    alignas(16) int32_t pt_ring[C.u.pt_slots * C.u.pt_idx_per_slot];
    WorkItem item;                               // the sequencer's claim, read by every role
    typename Sequencer<C>::Storage sequencer;    // the CLC response + its barrier
    typename Producer<C>::Storage producer;      // the map and ring addresses' smem round trip
    typename SplitKv<C>::Storage split;          // split-KV: the chunk record, the receive / GO barriers
    struct Pipes { // barriers
        typename Rings<C>::K::SharedStorage k;
        typename Rings<C>::V::SharedStorage v;
        typename Rings<C>::S::SharedStorage s;
        typename Rings<C>::Part::SharedStorage part[Roles::kSoftmaxWarpgroups];   // partial0, partial1
        typename Rings<C>::Flav::SharedStorage flav;
        typename Rings<C>::Pt::SharedStorage pt;
        typename Rings<C>::Item::SharedStorage item;
    } pipes;
    cutlass::arch::ClusterTransactionBarrier q_full;   // the Q image landed (the issuer's own TMA)
    cutlass::arch::ClusterBarrier o_done;              // the item's last PV committed: O is readable
    uint32_t tmem_base;
    cutlass::arch::ClusterBarrier part_free[C.u.part_slots];   // part_shared: its reader WG frees a slot; else unused
};

// The CTA's shared memory total, checked against the hardware (TMEM: Tmem<C>'s own rule; registers: make_config's).
template <Config C> struct Budget {
    static constexpr uint32_t smem = sizeof(SharedStorage<C>);
    static_assert(smem <= 227u * 1024u, "the shared memory fits the per-block opt-in and a descriptor's 14-bit start");
    static_assert(offsetof(SharedStorage<C>, s_ring)
                      == offsetof(SharedStorage<C>, k_ring) + sizeof(SharedStorage<C>::k_ring)
                             + sizeof(SharedStorage<C>::v_ring),
                  "the ring pool is [K | V | S], contiguous");
    static_assert(offsetof(SharedStorage<C>, k_ring) == 0u && C.s.k_chunk_bytes % 1024u == 0u,
                  "the K ring's slots sit on 1 024 B (SWIZZLE_128B)");
};

// One CTA: warps 0-3 softmax WG0, 4-7 softmax WG1, 8 issuer, 9 feeder, 10 sequencer, 11 producer.
template <Config C>
__device__ __forceinline__ void decode_body(const DecodeParams& p)
{
    (void)Budget<C>::smem;   // instantiates Budget's checks in this TU
    extern __shared__ __align__(1024) uint8_t raw[];   // the rings' SWIZZLE_128B base
    SharedStorage<C>& sm = *reinterpret_cast<SharedStorage<C>*>(raw);
    const uint32_t warp = static_cast<uint32_t>(cutlass::canonical_warp_idx_sync());

    // the prologue: every thread runs every line; each init picks its own writers
    cuda::ptx::prefetch_tensormap(&p.map_k);       // the TMA descriptors into the cache
    cuda::ptx::prefetch_tensormap(&p.map_scales);
    cuda::ptx::prefetch_tensormap(&p.map_vt);
    cuda::ptx::prefetch_tensormap(&p.map_q);
    Rings<C>::init(sm);                    // every ring's barriers, q_full, o_done (warps 8-11, a lane each)
    Sequencer<C>::init(sm);                // the CLC response barrier (warp 10, a lane)
    if (warp == 0u) {                      // TMEM columns; the base into sm.tmem_base
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &sm.tmem_base, uint32_t(Tmem<C>::kCols));
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    Issuer<C>::init(sm);                   // zero the Q image's ZERO region (threads 0..)
    Softmax<C>::init(sm);                  // the SF block: the 0x7F image, r = 0 (warpgroup 1 writes it)
    SplitKv<C>::init(p, sm);               // split: the chunk record (a sequencer lane)
    __syncthreads();                       // closes every init above
    SplitKv<C>::after_cta_barrier(warp);   // cluster split: the peers' inits (warpgroup 0 waits)

    // the dispatch: the register budget (setmaxnreg is warpgroup-wide: one dealloc above the switch), then the role
    if (Roles::wg_of(warp) >= Roles::kSoftmaxWarpgroups) cutlass::arch::warpgroup_reg_dealloc<(int)C.u.reg_other>();
    switch (Roles::of(warp)) {
        case Roles::Role::Softmax0:
        case Roles::Role::Softmax1: {
            cutlass::arch::warpgroup_reg_alloc<(int)C.u.reg_softmax>();
            Softmax<C> r(p, sm, warp);
            r.run();
            r.finish();
            return;
        }
        case Roles::Role::Issuer:
            Issuer<C>(p, sm).run();
            break;
        case Roles::Role::Feeder:
            Feeder<C>(p, sm).run();
            break;
        case Roles::Role::Sequencer:
            Sequencer<C>(p, sm).run();
            break;
        case Roles::Role::Producer:
            Producer<C>(p, sm).run();
            break;
    }
}

}  // namespace scaleshift
