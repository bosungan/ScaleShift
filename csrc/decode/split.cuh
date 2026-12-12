// decode/split.cuh: split-KV -- one sequence's keys are cut into S chunks, one CTA each (skv_chunk).
//   max:   split 0 holds the first and last tiles, makes the fixed max and hands it to the other splits
//          (cluster: written into their smem; gmem: via the workspace, fetched by their sequencer warp)
//   merge: every split uses that same max, so the partial O and l just add
//          (cluster: split 0 gathers them in its K ring; gmem: the last CTA to finish adds them from the workspace)
// One struct, SplitKv, for all three forms (no split / gmem / cluster): each hook branches on the form at compile time.
#pragma once
#include <cstddef>
#include <type_traits>
#include <cuda/atomic>
#include <cutlass/arch/barrier.h>
#include <cute/arch/cluster_sm90.hpp>
#include "../params.h"
#include "config.cuh"
#include "../utils.cuh"
#include "roles/contracts/softmax_surfaces.cuh"
#include "roles/contracts/tmem.cuh"
#include "roles/contracts/work_item.cuh"
#include "roles/softmax/epilogue.cuh"

namespace scaleshift {

// ---- the contract with the host runner: the chunks and the workspace map

// A chunk is a range of the walk <tile 0, recent, 1, 2, ..., leftover>, not of key order. Split 0 owns the sink and the
// recent tile, so it computes the fixed max with the persistent code; per_split >= 2 keeps both there. A CTA with j >= seff
// runs an empty item; seff == 1 is the persistent kernel (no workspace touched).
struct SkvChunk { int n_tiles, per_split, seff, s_lo, n_span; };   // the walk's length, positions a split, splits used, j's start / count

__host__ __device__ __forceinline__ SkvChunk skv_chunk(int ctx, int splits, int j) {
    SkvChunk c;
    c.n_tiles = (ctx + (int)Shape::kTileSize - 1) / (int)Shape::kTileSize;
    const int per = (c.n_tiles + splits - 1) / splits;
    c.per_split = (per < 2) ? 2 : per;
    c.seff = (c.n_tiles > 0) ? (c.n_tiles + c.per_split - 1) / c.per_split : 1;   // no tile: one split, exact zeros
    c.s_lo = j * c.per_split;
    const int rest = c.n_tiles - c.s_lo;
    c.n_span = (rest <= 0) ? 0 : ((rest < c.per_split) ? rest : c.per_split);
    return c;
}

// The workspace is one fixed map whatever the launch's (batch, heads, S): per group G = b x kv_heads + kvh a 128-B slot (the
// tagged fixed max) and a u32 arrival counter, and per partial G x S + j its l (rows f32) and O (hd x rows f32). A split
// launch has S >= 2 and S x groups <= kSkvMaxParts (else refused), so G < kSkvMaxParts / 2 and every index fits. The offsets are
// constants the kernels fold into immediates.
constexpr int kSkvMaxParts = 256;
constexpr uint32_t kSkvSlotBytes = 128u;   // up to 16 rows x one 8-B {tag, max} word
struct SkvWs { size_t slot, ctr, l, o, bytes; };
__host__ __device__ __forceinline__ constexpr SkvWs skv_ws_map(int rows, int hd) {
    const size_t n = kSkvMaxParts, slots = n / 2 * kSkvSlotBytes, ctrs = 4 * n, ls = 4 * n * rows, os = 4 * n * rows * hd;
    return {0, slots, slots + ctrs, slots + ctrs + ls, slots + ctrs + ls + os};
}

// ---- one CTA's state
struct SkvChunkRec {   // this CTA's chunk: written before the CTA barrier, read as one LDS.128
    uint32_t seff, ctx_loop, s_lo, pad;   // splits used; keys this CTA walks (0: no tile); its first walk position
};
static_assert(sizeof(SkvChunkRec) == 16u, "the chunk record is one LDS.128");

// A split's partial = its O (WG0's threads' O words) then its l, f32, one record each.
//   gmem:    O [part][tid][kOWords] at ws + map.o,  l [part][rows] at ws + map.l   (part = group x S + split)
//   cluster: O [split][tid][kOWords] in the leader's K ring, then l [split][rows] at + kClusterLOff
template <Config C> struct SkvRecord {
    static constexpr uint32_t kOBytes = Roles::kWarpgroupThreads * Tmem<C>::kOWords * (uint32_t)sizeof(float);
    static constexpr uint32_t kLBytes = C.ax.rows * (uint32_t)sizeof(float);
    static constexpr uint32_t kBytes = kOBytes + kLBytes;
    static constexpr uint32_t kKRingBytes = C.u.k_slots * C.s.k_chunk_bytes;
    static constexpr uint32_t kClusterCap = kKRingBytes / kBytes < 16u ? kKRingBytes / kBytes : 16u;   // 16: the largest cluster
    static constexpr uint32_t kClusterLOff = kClusterCap * kOBytes;
    static_assert(kClusterCap >= 2u && kOBytes % 16u == 0u && kClusterLOff % 16u == 0u, "a cluster of two records at least");
    static_assert(kOBytes == 4u * C.ax.rows * C.ax.head_dim, "the workspace map's O record");

    // thread tid's O words / the l rows of record `part`, in a region of bytes / floats (const or not)
    template <class B, class I> static __device__ __forceinline__ B* o_at(B* o_base, I part, uint32_t tid) {
        return o_base + part * kOBytes + tid * Tmem<C>::kOWords * 4u;
    }
    template <class F, class I> static __device__ __forceinline__ F* l_at(F* l_base, I part) { return l_base + part * C.ax.rows; }
};

struct SkvNoStorage {};
template <Config C> struct SkvStorage {
    alignas(16) SkvChunkRec chunk;
    cutlass::arch::ClusterTransactionBarrier recv;   // the fixed max's arrival (cluster: the partials' bytes too)
    cutlass::arch::ClusterBarrier go;                // cluster: the leader's ring is free
    uint32_t reduce_flag;                            // gmem: this CTA is the last arriver
};

__device__ __forceinline__ void skv_wait_cluster(cutlass::arch::ClusterBarrier& bar) {
    while (!mbar_try_wait_acquire_cluster(reinterpret_cast<uint64_t*>(&bar), 0u)) {}   // cluster-scope acquire
}

// The split forms, read as: init (start) -> exchange_fixed_max (max) -> softmax_tail (partial, merge).
//   gmem:    the max is S tagged words per row in the workspace, polled by a reader's sequencer warp; the last CTA to
//            finish adds the partials from the workspace
//   cluster: the max is st.async'd into the peers' smem; the peers st.async their partials into the leader's K ring
template <Config C> struct SplitKv {
    static constexpr bool kSplit = C.s.split;
    static constexpr bool kCga = kSplit && C.ax.sched == Sched::MultiCtasKvCga;
    using Storage = std::conditional_t<kSplit, SkvStorage<C>, SkvNoStorage>;
    using Rec = SkvRecord<C>;
    using R = Rings<C>;
    using Word = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;
    static constexpr SkvWs kMap = skv_ws_map((int)C.ax.rows, (int)C.ax.head_dim);
    static constexpr uint32_t kTag = 0x7FC5F3A1u;   // a valid max word's tag (a cleared word is 0)
    static constexpr uint32_t kPassW = Tmem<C>::kOWords < 16u ? Tmem<C>::kOWords : 16u;   // gmem reduce: O words a pass
    static_assert(Tmem<C>::kOWords % kPassW == 0u && kPassW % 4u == 0u, "a pass is whole 16-B loads of the thread's O");
    static_assert(C.ax.rows <= 16u && 8u * C.ax.rows <= kSkvSlotBytes, "R tagged words fit the group's 128-B line");

    // start: a sequencer lane writes the chunk record and inits the barriers; the CTA barrier then publishes them
    static __device__ void init(const DecodeParams& p, SharedStorage<C>& sm) {
        if constexpr (kSplit) {
            if (!(cutlass::canonical_warp_idx_sync() == Roles::kWarpSequencer && cute::elect_one_sync())) return;
            const SkvChunk ch = skv_chunk(p.seq_lens[blockIdx.z], (int)gridDim.x, (int)blockIdx.x);
            sm.split.chunk = SkvChunkRec{(uint32_t)ch.seff, (uint32_t)(ch.n_span * (int)Shape::kTileSize), (uint32_t)ch.s_lo, 0u};
            sm.split.reduce_flag = 0u;
            sm.split.recv.init(1u);
            sm.split.go.init(1u);
            cutlass::arch::fence_barrier_init();
            if constexpr (kCga) if (blockIdx.x != 0u) sm.split.recv.arrive_and_expect_tx(4u * C.ax.rows);   // the leader's R words
        }
    }
    static __device__ void after_cta_barrier(uint32_t warp) {
        if constexpr (kCga) {
            cute::cluster_arrive_relaxed();   // every thread, once: a peer needs only the inits
            if (blockIdx.x == 0u && Roles::wg_of(warp) == 0u) cute::cluster_wait();   // only the leader's WG0 writes into a peer first
        }
    }

    static __device__ ItemSpan span(const int* seq_lens, SharedStorage<C>& sm, const WorkItem& w) {   // which keys
        if constexpr (!kSplit) { return ItemSpan{seq_lens[w.b], seq_lens[w.b], 0}; }
        else { const SkvChunkRec r = sm.split.chunk; return ItemSpan{(int)r.ctx_loop, seq_lens[w.b], (int)r.s_lo}; }
    }
    static __device__ bool runs_epilogue(const ItemSpan& span) {   // the whole sequence, also an empty one (zeros): emitted by the
        return !kSplit || (span.s_lo == 0 && tiles_of(span.ctx_loop) == tiles_of(span.ctx_tot));   // epilogue; a partial goes out in softmax_tail
    }

    // gmem: the word of group G's row r, one u64 {tag : 32 | max : 32}; a cleared word has no tag
    static __device__ Word word(void* ws, uint32_t r) {
        auto* const s = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(ws) + kMap.slot +
                                                    (blockIdx.z * gridDim.y + blockIdx.y) * kSkvSlotBytes);
        return Word(s[r]);
    }

    // max, a reader's side (gmem): its sequencer warp polls split 0's words and hands the max to the softmax warps
    static __device__ void sequencer_poll_max(const DecodeParams& p, SharedStorage<C>& sm) {
        if constexpr (kSplit && !kCga) {
            const SkvChunkRec ck = sm.split.chunk;
            if (ck.s_lo == 0u || ck.ctx_loop == 0u) return;
            const uint32_t lane = cutlass::canonical_lane_idx();
            cudaGridDependencySynchronize();   // the previous launch's last arriver clears these words at its very end: polling earlier
                                               // could read that launch's still-valid tag and take its max
            const auto wa = word(p.skv_ws, lane % C.ax.rows);   // this lane's word
            uint64_t w = 0ull;
            do {
                if (lane < C.ax.rows) w = wa.load(cuda::std::memory_order_relaxed);
            } while (!__all_sync(0xffffffffu, lane >= C.ax.rows || (uint32_t)(w >> 32) == kTag));
            if (lane < C.ax.rows) sm.surfaces.max_slot[0][lane] = __uint_as_float((uint32_t)w);   // each lane its own row
            __syncwarp();
            if (lane == 0u) sm.split.recv.arrive();   // the warp's stores, then its arrive
        }
    }

    // max: split 0 publishes the frozen max once, a reader waits for it to land and reads it
    static __device__ void exchange_fixed_max(const DecodeParams& p, SharedStorage<C>& sm, const ItemSpan& span, uint32_t warp,
                                              float (&m_fixed)[C.ax.rows]) {
        if constexpr (kSplit) {
            if (span.s_lo != 0) {
                if constexpr (kCga) skv_wait_cluster(sm.split.recv);   // a peer's st.async: cluster scope
                else sm.split.recv.wait(0u);                           // this CTA's own poller warp
                #pragma unroll
                for (uint32_t i = 0; i < C.ax.rows; i += 4u) {
                    const float4 v = *reinterpret_cast<const float4*>(&sm.surfaces.max_slot[0][0] + i);
                    m_fixed[i] = v.x; m_fixed[i + 1u] = v.y; m_fixed[i + 2u] = v.z; m_fixed[i + 3u] = v.w;
                }
                return;
            }
            if (warp != 0u) return;
            const uint32_t lane = cutlass::canonical_lane_idx();
            if constexpr (kCga) {   // lane r pushes to peer r: exactly the non-empty peers
                if (lane < 1u || lane >= sm.split.chunk.seff) return;
                float* const dmx = static_cast<float*>(__cluster_map_shared_rank(&sm.surfaces.max_slot[0][0], lane));
                uint64_t* const dmb = static_cast<uint64_t*>(__cluster_map_shared_rank(&sm.split.recv, lane));
                #pragma unroll
                for (uint32_t i = 0; i < C.ax.rows; i += 4u) {
                    const uint32_t v[4] = {__float_as_uint(m_fixed[i]), __float_as_uint(m_fixed[i + 1u]),
                                           __float_as_uint(m_fixed[i + 2u]), __float_as_uint(m_fixed[i + 3u])};
                    cuda::ptx::st_async(reinterpret_cast<uint32_t*>(dmx + i), v, dmb);
                }
            } else {   // only with a reader: its arrival clears the words
                if (sm.split.chunk.seff <= 1u || lane != 0u) return;
                #pragma unroll
                for (uint32_t r = 0; r < C.ax.rows; ++r)   // one u64 each, single-copy atomic: relaxed, no fence
                    word(p.skv_ws, r).store((uint64_t)kTag << 32 | __float_as_uint(m_fixed[r]), cuda::std::memory_order_relaxed);
            }
        }
    }

    // cluster, the leader's feeder: once its K ring is free (the last QK done) arm the receive and send GO to the peers
    static __device__ void feeder_tail(SharedStorage<C>& sm) {
        if constexpr (kCga) {
            if (cute::block_rank_in_cluster() != 0u) return;
            cute::cluster_wait();   // the prologue cluster phase: this warp's one wait
            const SkvChunkRec ck = sm.split.chunk;
            const uint32_t n_span = ceil_div(ck.ctx_loop, Shape::kTileSize), npeers = ck.seff - 1u;
            if (npeers == 0u || n_span == 0u) return;
            typename R::Pt::PipelineState pt_last;   // the producer's last box releases it
            pt_last.advance(ceil_div(n_span, C.s.tiles_per_pt_slot) - 1u);
            R::empty(sm.pipes.pt, pt_last.index()).wait(pt_last.phase());
            typename R::K::PipelineState k_last;     // QK(last)'s last K chunk: its commit on k_free
            k_last.advance(C.s.dim_chunks * n_span - 1u);
            R::empty(sm.pipes.k, k_last.index()).wait(k_last.phase());
            if (cute::elect_one_sync()) {
                sm.split.recv.arrive_and_expect_tx(npeers * Rec::kBytes);
                cuda::ptx::fence(cuda::ptx::sem_acq_rel, cuda::ptx::scope_cluster);   // the release for the relaxed arrives
                for (uint32_t r = 1u; r <= npeers; ++r) sm.split.go.arrive_relaxed_cluster(r);
            }
        }
    }

    // partial + merge, softmax WG0 after the item loop. A CTA that walked the whole sequence (one split, or an empty one) has
    // emitted in the epilogue; a split past 0 with no tile has nothing; otherwise this CTA's O and l are one partial.
    static __device__ void softmax_tail(const DecodeParams& p, SharedStorage<C>& sm, uint32_t wg, uint32_t grp) {
        if constexpr (kSplit) {
            namespace ptx = cuda::ptx;
            if (wg != 0u) return;
            const SkvChunkRec ck = sm.split.chunk;
            if (ck.ctx_loop == 0u || ck.seff == 1u) return;
            const uint32_t wq = (threadIdx.x / Roles::kWarpThreads) % Roles::kWarpsPerWg, lane0 = Roles::kWarpThreads * wq,
                           lane = cutlass::canonical_lane_idx(), row_lane = threadIdx.x % Ld16x256::kLanesPerCore,
                           tid = threadIdx.x % Roles::kWarpgroupThreads;
            uint32_t o[Tmem<C>::kOWords];
            float l[C.s.row_cores][2];
            Epilogue<C>::l_rows(l, &sm.surfaces.l_merge[0][0], row_lane);
            sm.o_done.wait(0u);
            ptx::tcgen05_fence_after_thread_sync();
            Epilogue<C>::o_words(o, sm.tmem_base, wq, lane0);
            if constexpr (kCga) {
                uint8_t* const kr = reinterpret_cast<uint8_t*>(sm.k_ring);
                if (blockIdx.x != 0u) {   // a peer: after GO (the leader's ring free), its record into the leader's slot
                    const uint32_t j = blockIdx.x;
                    skv_wait_cluster(sm.split.go);
                    uint64_t* const mbl = static_cast<uint64_t*>(__cluster_map_shared_rank(&sm.split.recv, 0u));
                    uint8_t* const ob = static_cast<uint8_t*>(__cluster_map_shared_rank(Rec::o_at(sm.k_ring, j, tid), 0u));
                    #pragma unroll
                    for (uint32_t w = 0; w < Tmem<C>::kOWords; w += 4u) {
                        const uint32_t v[4] = {o[w], o[w + 1u], o[w + 2u], o[w + 3u]};
                        ptx::st_async(reinterpret_cast<uint32_t*>(ob + 4u * w), v, mbl);
                    }
                    if (wq != 0u || lane >= Ld16x256::kLanesPerCore) return;
                    uint8_t* const lb = static_cast<uint8_t*>(__cluster_map_shared_rank(
                        Rec::l_at(reinterpret_cast<float*>(kr + Rec::kClusterLOff), j), 0u));
                    #pragma unroll
                    for (uint32_t jj = 0; jj < C.s.row_cores; ++jj) {
                        const uint32_t v[2] = {__float_as_uint(l[jj][0]), __float_as_uint(l[jj][1])};
                        ptx::st_async(reinterpret_cast<uint32_t*>(lb + 4u * Ld16x256::row(row_lane, jj)), v, mbl);
                    }
                    return;
                }
                skv_wait_cluster(sm.split.recv);   // the leader: every peer's bytes, then the records added in split order
                const uint32_t seff = ck.seff;
                for (uint32_t s = 1u; s < seff; ++s) {
                    uint32_t os[Tmem<C>::kOWords];
                    #pragma unroll
                    for (uint32_t w = 0; w < Tmem<C>::kOWords; w += 4u)
                        *reinterpret_cast<uint4*>(&os[w]) = *reinterpret_cast<const uint4*>(Rec::o_at(kr, s, tid) + 4u * w);
                    #pragma unroll
                    for (uint32_t w = 0; w < Tmem<C>::kOWords; ++w)
                        o[w] = __float_as_uint(__int_as_float(o[w]) + __int_as_float(os[w]));
                    #pragma unroll
                    for (uint32_t jj = 0; jj < C.s.row_cores; ++jj) {
                        const float2 ls = *reinterpret_cast<const float2*>(
                            Rec::l_at(reinterpret_cast<const float*>(kr + Rec::kClusterLOff), s) + Ld16x256::row(row_lane, jj));
                        l[jj][0] += ls.x; l[jj][1] += ls.y;
                    }
                }
            } else {
                uint8_t* const ws = static_cast<uint8_t*>(p.skv_ws);
                const uint32_t seff = ck.seff;
                const size_t part0 = static_cast<size_t>(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x;
                {   // store this split's record into the workspace
                    uint8_t* const ro = Rec::o_at(ws + kMap.o, part0 + blockIdx.x, tid);
                    #pragma unroll
                    for (uint32_t w = 0; w < Tmem<C>::kOWords; w += 4u)
                        *reinterpret_cast<uint4*>(ro + 4u * w) = make_uint4(o[w], o[w + 1u], o[w + 2u], o[w + 3u]);
                    if (wq == 0u && lane < Ld16x256::kLanesPerCore) {
                        float* const rl = Rec::l_at(reinterpret_cast<float*>(ws + kMap.l), part0 + blockIdx.x);
                        #pragma unroll
                        for (uint32_t jj = 0; jj < C.s.row_cores; ++jj)
                            *reinterpret_cast<float2*>(rl + Ld16x256::row(row_lane, jj)) = make_float2(l[jj][0], l[jj][1]);
                    }
                }
                __barrier_sync_count(Roles::kBarEpi, Roles::kWarpgroupThreads);
                if (tid == 0u) {   // fence + relaxed atom.inc + fence: an acq_rel RMW wrapping at seff - 1
                    uint32_t* const ctr = reinterpret_cast<uint32_t*>(ws + kMap.ctr) + blockIdx.z * gridDim.y + blockIdx.y;
                    cuda::atomic_thread_fence(cuda::std::memory_order_release, cuda::thread_scope_device);
                    const uint32_t old = atomicInc(ctr, seff - 1u);
                    cuda::atomic_thread_fence(cuda::std::memory_order_acquire, cuda::thread_scope_device);
                    if (old == seff - 1u) {   // the last arriver: every poll and the publish happen-before (the RMW chain)
                        #pragma unroll
                        for (uint32_t r = 0; r < kSkvSlotBytes / 8u; ++r)
                            word(ws, r).store(0ull, cuda::std::memory_order_relaxed);
                        sm.split.reduce_flag = 1u;
                    }
                }
                __barrier_sync_count(Roles::kBarEpi, Roles::kWarpgroupThreads);
                if (sm.split.reduce_flag == 0u) return;   // not the last: that CTA merges
                reduce(o, l, ws, part0, seff, tid, row_lane);
            }
            float row_f[C.s.row_cores][2];
            Epilogue<C>::row_factors(row_f, l, p.bmm2_scale);
            Epilogue<C>::emit(static_cast<uint8_t*>(p.out), p.num_qo_heads, sm.surfaces.stage, o, row_f, (int)blockIdx.z,
                              (int)blockIdx.y, grp, row_lane, lane0);
        }
    }

    // gmem merge: the splits' records added in split order, a serial loop (bitwise)
    static __device__ __forceinline__ void reduce(uint32_t (&o)[Tmem<C>::kOWords], float (&l)[C.s.row_cores][2],
                                                  const uint8_t* ws, size_t part0, uint32_t nsum, uint32_t tid, uint32_t row_lane) {
        #pragma unroll
        for (uint32_t p0 = 0; p0 < Tmem<C>::kOWords; p0 += kPassW) {   // unrolled: o is indexed statically
            for (uint32_t s = 0u; s < nsum; ++s) {
                uint32_t os[kPassW];
                const uint8_t* const ro = Rec::o_at(ws + kMap.o, part0 + s, tid) + 4u * p0;
                #pragma unroll
                for (uint32_t w = 0; w < kPassW; w += 4u)
                    *reinterpret_cast<uint4*>(&os[w]) = *reinterpret_cast<const uint4*>(ro + 4u * w);
                #pragma unroll
                for (uint32_t w = 0; w < kPassW; ++w)
                    o[p0 + w] = s == 0u ? os[w] : __float_as_uint(__int_as_float(o[p0 + w]) + __int_as_float(os[w]));
                if (p0 == 0u) {
                    const float* const rl = Rec::l_at(reinterpret_cast<const float*>(ws + kMap.l), part0 + s);
                    #pragma unroll
                    for (uint32_t jj = 0; jj < C.s.row_cores; ++jj) {
                        const float2 ls = *reinterpret_cast<const float2*>(rl + Ld16x256::row(row_lane, jj));
                        l[jj][0] = s == 0u ? ls.x : l[jj][0] + ls.x;
                        l[jj][1] = s == 0u ? ls.y : l[jj][1] + ls.y;
                    }
                }
            }
        }
    }
};

}  // namespace scaleshift
