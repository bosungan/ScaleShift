// decode/roles/issuer.cuh: the MMA issuer (warp 8) -- the Q image, QK^T into the partial rings, PV into O.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cutlass/pipeline/pipeline.hpp>
#include "../../params.h"
#include "../config.cuh"
#include "../../utils.cuh"
#include "contracts/flavor.cuh"
#include "contracts/kv_tile.cuh"
#include "contracts/softmax_surfaces.cuh"
#include "contracts/tmem.cuh"
#include "contracts/work_item.cuh"
#include "../split.cuh"

namespace scaleshift {

// [even | ZERO | odd]: a region holds one box per row core; a box = that core's even (or odd) pair halves
template <Config C> struct QImage {
    static constexpr uint32_t kEvenC0 = 0, kOddC0 = Shape::kSfBlockSize;   // a pair's first / second block
    static constexpr uint32_t kCoreBytes = Shape::kSfBlockSize * Shape::kCoreRows;   // 8 rows of one E4M3 block
    static constexpr uint32_t kMmaStep =   // one MMA's start advance: the next pair's core, in descriptor units
        desc_units(kCoreBytes);
    static constexpr uint32_t kMmas = C.ax.head_dim / Shape::kMmaK;       // QK MMAs a tile (block pairs)
    static constexpr uint32_t kBoxBytes = kCoreBytes * kMmas;
    static constexpr uint32_t kRegBytes = C.s.row_cores * kBoxBytes;
    static constexpr uint32_t kZeroOff = kRegBytes, kOddOff = 2u * kRegBytes, kSpanBytes = 3u * kRegBytes;
    static __host__ __device__ constexpr uint64_t desc() {   // QK's B operand: SBO a box, LBO a region
        return smem_desc(Swz::None, kBoxBytes, kRegBytes);
    }
};

template <Config C> struct Issuer {   // an elected lane issues every MMA; the whole warp commits (it elects inside)
    struct Storage { alignas(128) uint8_t q_image[QImage<C>::kSpanBytes]; };   // the Q image (a TMA destination)
    using R = Rings<C>;
    struct Ports {
        typename R::K k;         // waited and released through the port
        typename R::V v;         // the same
        typename R::Flav flav;   // waited through the port; no release (the ring is full-only)
    };
    struct Cursors {
        typename R::K::PipelineState k_st;
        typename R::V::PipelineState v_st;
        typename R::Flav::PipelineState flav_st;
        cutlass::PipelineState<C.u.part_slots> slot_st{0u, 1u, 0u};   // part_shared: a piece's slot, every slot free
    };

    static constexpr uint32_t kMmasPerChunk = Shape::kDimChunkSize / Shape::kMmaK;
    static constexpr uint32_t kMmasPerPiece = QImage<C>::kMmas / C.u.qk_pieces;

    const DecodeParams& p;
    SharedStorage<C>& sm;
    Ports ports;
    const uint32_t tmem;   // the TMEM base
    const uint64_t qdesc, kdesc0, vdesc0, fdesc0;   // at slot 0; a slot adds its 16-B units (no carry: smem < 2^18)
    static_assert(C.s.k_chunk_bytes % kDescUnitBytes == 0u && C.s.vt_tile_bytes % kDescUnitBytes == 0u
                      && C.s.flav_slot_bytes % kDescUnitBytes == 0u,
                  "a ring slot is whole 16-B descriptor units");

    __device__ Issuer(const DecodeParams& p_, SharedStorage<C>& sm_)
        : p(p_), sm(sm_),
          ports{R::k_pipe(sm_, Roles::Role::Issuer), R::v_pipe(sm_, Roles::Role::Issuer),
                R::flav_pipe(sm_, Roles::Role::Issuer)},
          tmem(sm_.tmem_base),
          qdesc(QImage<C>::desc() | smem_desc_start(cute::cast_smem_ptr_to_uint(sm_.issuer.q_image))),
          kdesc0(KvTile<C>::k_desc() | smem_desc_start(cute::cast_smem_ptr_to_uint(sm_.k_ring))),
          vdesc0(KvTile<C>::vt_desc() | smem_desc_start(cute::cast_smem_ptr_to_uint(sm_.v_ring))),
          fdesc0(Flavor<C>::flav_desc() | smem_desc_start(cute::cast_smem_ptr_to_uint(sm_.flav_ring))) {}

    static __device__ void init(SharedStorage<C>& sm) {   // the ZERO region, once a launch: no box writes it
        constexpr uint32_t kRow = (uint32_t)sizeof(uint4);   // one 16-B store a thread
        using Q = QImage<C>;
        static_assert(Q::kRegBytes / kRow <= Roles::kCtaThreads, "the ZERO region's writers are CTA threads");
        if (threadIdx.x < Q::kRegBytes / kRow) {
            uint8_t* const zero = sm.issuer.q_image + Q::kZeroOff;
            *reinterpret_cast<uint4*>(zero + kRow * threadIdx.x) = make_uint4(0u, 0u, 0u, 0u);
            cutlass::arch::fence_view_async_shared();
        }
    }

    __device__ void load_q_image(int qg) {   // per row core an even and an odd box; rows past grp: zero fill
        namespace ptx = cuda::ptx;
        using Q = QImage<C>;
        uint64_t* const bar = reinterpret_cast<uint64_t*>(&sm.q_full);
        if (cute::elect_one_sync()) sm.q_full.arrive_and_expect_tx(2u * Q::kRegBytes);
        #pragma unroll
        for (uint32_t s = 0; s < C.s.row_cores; ++s)
            if (cute::elect_one_sync())
                ptx::cp_async_bulk_tensor(ptx::space_cluster, ptx::space_global, sm.issuer.q_image + s * Q::kBoxBytes,
                                          &p.map_q, {(int)Q::kEvenC0, (int)(Shape::kCoreRows * s), 0, qg}, bar);
        #pragma unroll
        for (uint32_t s = 0; s < C.s.row_cores; ++s)
            if (cute::elect_one_sync())
                ptx::cp_async_bulk_tensor(ptx::space_cluster, ptx::space_global,
                                          sm.issuer.q_image + Q::kOddOff + s * Q::kBoxBytes, &p.map_q,
                                          {(int)Q::kOddC0, (int)(Shape::kCoreRows * s), 0, qg}, bar);
    }

    __device__ void wait_slot(Cursors& cur, typename R::Part& part, typename R::Part::PipelineState part_st) {
        // a free slot: shared slots wait part_free, per-WG slots the ring's empty side, deep rings never wait
        if constexpr (C.u.part_shared) sm.part_free[cur.slot_st.index()].wait(cur.slot_st.phase());   // its only waiter
        else if constexpr (R::kPartReleased) part.producer_acquire(part_st);
    }
    static __device__ uint32_t slot_col(const Cursors& cur, uint32_t wg, typename R::Part::PipelineState part_st) {
        return Tmem<C>::part_col(wg, C.u.part_shared ? cur.slot_st.index() : part_st.index());
    }

    __device__ void qk(Cursors& cur, uint32_t tile,
                       cutlass::ConsumerToken k_tok = {cutlass::BarrierStatus::WaitAgain}) {
        namespace ptx = cuda::ptx;
        const uint32_t wg = tile % Roles::kSoftmaxWarpgroups;
        auto part = R::part_pipe(sm, wg, Roles::Role::Issuer);   // built here: a held pair makes its barriers per-lane
        typename R::Part::PipelineState part_st = cutlass::make_producer_start_state<typename R::Part>();
        part_st.advance(C.u.qk_pieces * (tile / Roles::kSoftmaxWarpgroups));
        const bool lead = cute::elect_one_sync();
        #pragma unroll
        for (uint32_t m = 0; m < QImage<C>::kMmas; ++m) {   // a tile's QK MMAs in order
            const uint32_t in_piece = m % kMmasPerPiece, in_chunk = m % kMmasPerChunk;
            if (in_piece == 0u) wait_slot(cur, part, part_st);
            if (in_chunk == 0u) {
                if (m == 0u) ports.k.consumer_wait(cur.k_st, k_tok);   // the tile's first K chunk
                else ports.k.consumer_wait(cur.k_st);
            }
            if (in_piece == 0u || in_chunk == 0u) ptx::tcgen05_fence_after_thread_sync();
            const uint64_t kdesc = kdesc0 + uint64_t(cur.k_st.index() * desc_units(C.s.k_chunk_bytes));
            if (lead) {
                ptx::tcgen05_mma(ptx::kind_f8f6f4, ptx::cta_group_1,
                                 tmem + slot_col(cur, wg, part_st) + C.s.qk_n * in_piece,
                                 kdesc + uint64_t(KvTile<C>::kKMmaStep * in_chunk),
                                 qdesc + uint64_t(QImage<C>::kMmaStep * m), Tmem<C>::qk_idesc(), false);
            }
            if (in_chunk + 1u == kMmasPerChunk) {   // the K chunk is read: released before the piece commits
                ports.k.consumer_release(cur.k_st);
                ++cur.k_st;
            }
            if (in_piece + 1u == kMmasPerPiece) {
                part.producer_commit(part_st);
                ++part_st;
                if constexpr (C.u.part_shared) ++cur.slot_st;
            }
        }
    }

    __device__ void pv(Cursors& cur, bool first, cutlass::ConsumerToken v_tok = {cutlass::BarrierStatus::WaitAgain},
                       cutlass::ConsumerToken f_tok = {cutlass::BarrierStatus::WaitAgain}) {
        namespace ptx = cuda::ptx;
        ports.v.consumer_wait(cur.v_st, v_tok);
        ports.flav.consumer_wait(cur.flav_st, f_tok);
        ptx::tcgen05_fence_after_thread_sync();
        const uint64_t vdesc = vdesc0 + uint64_t(cur.v_st.index() * desc_units(C.s.vt_tile_bytes));
        const uint64_t fdesc = fdesc0 + uint64_t(cur.flav_st.index() * desc_units(C.s.flav_slot_bytes));
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t h = 0; h < C.s.dim_chunks; ++h)
                #pragma unroll
                for (uint32_t i = 0; i < KvTile<C>::kPvMmas; ++i)
                    ptx::tcgen05_mma_block_scale_vec_1x(
                        ptx::kind_mxf8f6f4, ptx::cta_group_1, tmem + Tmem<C>::o_col(h, 0u, 0u),
                        vdesc + uint64_t(h * KvTile<C>::kVtChunkStep + KvTile<C>::kVtMmaStep * i),
                        fdesc + uint64_t(h * Flavor<C>::kChunkUnits + Flavor<C>::kKStep * i), Flavor<C>::pv_idesc(),
                        tmem + Tmem<C>::kSfa,
                        tmem + Tmem<C>::sfb_col(cur.flav_st.index(), 0u) + Tmem<C>::kSfRegionCols * i,
                        i != 0u || !first);   // the item's first tile overwrites O
        }
        ports.v.consumer_release(cur.v_st);
        ++cur.v_st;
        ++cur.flav_st;   // no release: the flavor ring has no empty side
    }

    __device__ void run() {
        namespace ptx = cuda::ptx;
        if (cute::elect_one_sync())   // the SFA image, once: the tensor pipe orders it before every PV
            ptx::tcgen05_cp_32x128b_warpx4(
                ptx::cta_group_1, sm.tmem_base + Tmem<C>::kSfa,
                SoftmaxSurfaces<C>::sf_desc() | smem_desc_start(cute::cast_smem_ptr_to_uint(sm.surfaces.sf.image)));

        for (typename R::Item::PipelineState item_st;; ++item_st) {
            auto item = R::item_pipe(sm, Roles::Role::Issuer);   // per item: wait and read share one base
            item.consumer_wait(item_st);
            const WorkItem w = sm.item;
            item.consumer_release(item_st);
            if (w.b < 0) break;
            run_item(w, SplitKv<C>::span(p.seq_lens, sm, w), item_st.count() & 1u);   // count: its parity stays uniform
        }
    }

    __device__ void run_item(const WorkItem& w, const ItemSpan& span, uint32_t item_phase) {
        const uint32_t n_span = (uint32_t)tiles_of(span.ctx_loop);
        Cursors cur;   // at the item's first tile
        cur.k_st.advance(C.s.dim_chunks * w.tile0);
        cur.v_st.advance(w.tile0);
        cur.flav_st.advance(w.tile0);
        cur.slot_st.advance(C.u.qk_pieces * w.tile0);

        sm.o_done.wait(item_phase ^ 1u);   // the previous item's QKs read the Q image
        cudaGridDependencySynchronize();                       // PDL: the query is the upstream kernel's output
        load_q_image(w.b * (int)gridDim.y + w.kvh);
        sm.q_full.wait(item_phase);
        cutlass::arch::fence_view_async_shared();

        constexpr uint32_t d = C.u.qk_dist;
        uint32_t qk_tile = w.tile0;
        for (uint32_t t = 0; t < d && t < n_span; ++t) qk(cur, qk_tile++);
        for (uint32_t t = 0; t < n_span; ++t) {
            const bool more = t + d < n_span;
            const auto v_tok = ports.v.consumer_try_wait(cur.v_st);
            const auto f_tok = ports.flav.consumer_try_wait(cur.flav_st);
            const auto k_tok = ports.k.consumer_try_wait(cur.k_st, !more);
            pv(cur, t == 0u, v_tok, f_tok);
            if (more) qk(cur, qk_tile++, k_tok);
        }
        if (n_span == 0u)   // an empty item: its commit waits every reader's fetch, so it cannot run a lap ahead
            R::empty(sm.pipes.item, 0u).wait(item_phase);
        cutlass::arch::umma_arrive(reinterpret_cast<uint64_t const*>(&sm.o_done));   // O is readable
    }
};

}  // namespace scaleshift
