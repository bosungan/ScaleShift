// decode/roles/softmax/p_range.cuh: P-range scaling, the raise path -- the r bytes, their image, the copy.
#pragma once
#include <cstdint>
#include <cfloat>
#include <cuda_runtime.h>
#include <cutlass/arch/barrier.h>
#include "../../config.cuh"
#include "../../../utils.cuh"
#include "../contracts/softmax_surfaces.cuh"
#include "../contracts/tmem.cuh"
#include "../contracts/work_item.cuh"

namespace scaleshift {

template <Config C> struct PRange {   // statics only: the raise path, called from the softmax
    using Surfaces = SoftmaxSurfaces<C>;

    static constexpr uint32_t kRow2s = C.ax.rows / 2u;
    static constexpr bool kTwoSlots = C.u.flav_slots == 2u * Roles::kSoftmaxWarpgroups;   // two SFB regions a warp
    static constexpr int kExpBias = 127;   // UE8M0 and f32 share it: s_P's byte, 127 + r, is 2^r's f32 exponent field
    static constexpr int kRMax = 64;       // r's cap: s_P = 2^r <= 2^64
    static constexpr float kRaiseClamp = 2.0f * kRMax;   // ceilf's bound, int-safe; any past kRMax: the same verdict
    static constexpr uint32_t kByteX4 = 0x01010101u;     // a byte into each of a word's four
    static constexpr uint32_t kRZeroX4 = kExpBias * kByteX4;   // four rows' bytes at r = 0 (s_P = 1)
    static constexpr float kLog2SvMax = 6.2223924f;          // log2(s_V,max), s_V,max = 448 / 6 (E4M3's max / E2M1's)
    static constexpr double kLog2E5M2Max = 15.807354922057604;  // log2(57344)
    static constexpr float kLog2Sat = (float)(kLog2E5M2Max - (double)kLog2SvMax);   // the clamp / raise threshold

    using RWords = typename Surfaces::RWords;

    // pow2i: 2^e as an f32, |e| < 127; sp_of: s_P = 2^r from its UE8M0 byte (the byte is the f32 exponent field)
    static __device__ __forceinline__ float pow2i(int e) { return __int_as_float((kExpBias + e) << 23); }
    static __device__ __forceinline__ float sp_of(uint32_t byte) { return __int_as_float((int)(byte << 23)); }
    static __device__ __forceinline__ uint4 bytes16(uint32_t b) {   // byte b in all 16 bytes
        const uint32_t w = b * kByteX4;
        return make_uint4(w, w, w, w);
    }

    static __device__ void init(SharedStorage<C>& sm) {   // the SF block: scales 1.0, r = 0; the copy barriers
        using Sf = typename Surfaces::SfBlock;
        constexpr uint32_t kOnes = offsetof(Sf, copy_bar) / sizeof(uint32_t);   // the image and the r stores
        constexpr uint32_t kFirst = Roles::kWarpgroupThreads;   // warpgroup 1 writes them: it is idle here
        static_assert(kFirst + kOnes <= Roles::kCtaThreads, "the SF block's writers are CTA threads");
        const uint32_t t = threadIdx.x;
        if (t >= kFirst && t < kFirst + kOnes) {   // warpgroup 1's first kOnes threads, a word each
            reinterpret_cast<uint32_t*>(&sm.surfaces.sf)[t - kFirst] = kRZeroX4;
            cutlass::arch::fence_view_async_shared();   // the copies read it through the async proxy
        }
        const uint32_t w = static_cast<uint32_t>(cutlass::canonical_warp_idx_sync());
        if (w < Roles::kSoftmaxWarps && cute::elect_one_sync()) sm.surfaces.sf.copy_bar[w].init(1u);
        cutlass::arch::fence_barrier_init();
    }

    static __device__ __forceinline__ void copy_done(cutlass::arch::ClusterBarrier& mb, uint32_t phase) {
        cutlass::arch::umma_arrive(reinterpret_cast<uint64_t const*>(&mb));   // the whole warp: it elects inside
        mb.wait(phase);
        cuda::ptx::tcgen05_fence_before_thread_sync();
    }
    static __device__ void reset_regions(Surfaces& surf, uint32_t warp, uint32_t tmem, uint32_t phase) {   // r = 0
        namespace ptx = cuda::ptx;
        cutlass::arch::ClusterBarrier& mb = surf.sf.copy_bar[warp];
        const uint32_t col = tmem + Tmem<C>::sfb_col(Roles::wg_of(warp), warp % Roles::kWarpsPerWg);
        const uint64_t sd = Surfaces::sf_desc() | smem_desc_start(cute::cast_smem_ptr_to_uint(surf.sf.image));
        if (cute::elect_one_sync()) {   // the 0x7F image into this warp's region of each slot
            ptx::tcgen05_cp_32x128b_warpx4(ptx::cta_group_1, col, sd);
            if constexpr (kTwoSlots)
                ptx::tcgen05_cp_32x128b_warpx4(ptx::cta_group_1,
                                               col + Roles::kSoftmaxWarpgroups * Tmem<C>::kSfbSlotCols, sd);
        }
        copy_done(mb, phase);
    }

    // a raise: l and the bias re-framed with the raised rows, v the tile's exponentials; returns the raised rows.
    // All 32 lanes, warp-uniform; lane 0 alone stores
    static __device__ __forceinline__ uint32_t raise_tile(const float2 (&x2)[kRow2s], float (&l)[C.ax.rows],
                                                          float2 (&b2)[kRow2s], float2 (&v2)[kRow2s], Surfaces& surf,
                                                          uint32_t warp, uint32_t tmem, uint32_t slot,
                                                          uint32_t copy_phase) {
        const uint32_t lane = cutlass::canonical_lane_idx();
        const uint32_t wq = warp % Roles::kWarpsPerWg;
        RWords& r_store = surf.sf.r[warp];
        float x[C.ax.rows], b[C.ax.rows];   // x and the bias, a row each
        #pragma unroll
        for (uint32_t q2 = 0; q2 < kRow2s; ++q2) {
            x[2u * q2] = x2[q2].x; x[2u * q2 + 1u] = x2[q2].y;
            b[2u * q2] = b2[q2].x; b[2u * q2 + 1u] = b2[q2].y;
        }

        // per row q: x_max the warp's max of x, d its raise in bits (x_max rounded up), r_byte s_P's UE8M0 byte
        // (1) per row, the warp's max of x: a redux on max(x, 0)'s bits (non-negative floats order as ints)
        float x_max[C.ax.rows];
        #pragma unroll
        for (uint32_t q = 0; q < C.ax.rows; ++q)
            x_max[q] = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(fmaxf(x[q], 0.0f))));
        // (2) per row: is x_max past kLog2Sat, by how many bits d, and would r pass kRMax (then the row caps instead)
        const RWords r_words = r_store;
        uint32_t r_byte[C.ax.rows];
        #pragma unroll
        for (uint32_t q = 0; q < C.ax.rows; ++q) r_byte[q] = r_words.byte(q);
        uint32_t over = 0u, capped = 0u;
        int d[C.ax.rows];
        #pragma unroll
        for (uint32_t q = 0; q < C.ax.rows; ++q) {
            const bool ov = x_max[q] > kLog2Sat;
            d[q] = ov ? (int)ceilf(fminf(x_max[q], kRaiseClamp)) : 0;
            over |= (ov ? 1u : 0u) << q;
            capped |= ((ov && (int)r_byte[q] + d[q] > kExpBias + kRMax) ? 1u : 0u) << q;
        }
        const uint32_t raise = over & ~capped;
        // (3) every row: P = exp2(x - d), l x 2^-d, bias - d; d = 0 leaves a row unchanged (one code path, exact powers
        //     of two); a capped row keeps d = 0 and clamps x at kLog2Sat
        float v[C.ax.rows];
        #pragma unroll
        for (uint32_t q = 0; q < C.ax.rows; ++q) {
            const int dr = ((raise >> q) & 1u) ? d[q] : 0;
            const int dh = dr >> 1;
            v[q] = exp2f(fminf(x[q] - (float)dr, ((capped >> q) & 1u) ? kLog2Sat : FLT_MAX));
            l[q] = l[q] * pow2i(-dh) * pow2i(dh - dr);   // 2^-dr in two halves: alone it may be subnormal (FTZ)
            b[q] -= (float)dr;
            r_byte[q] += (uint32_t)dr;
        }
        #pragma unroll
        for (uint32_t q2 = 0; q2 < kRow2s; ++q2) {
            v2[q2] = make_float2(v[2u * q2], v[2u * q2 + 1u]);
            b2[q2] = make_float2(b[2u * q2], b[2u * q2 + 1u]);
        }
        // (4) lane 0 stores the new r bytes; the image gets row q's s_P byte in all 16 bytes of rows c x rows + q, and
        //     TMEM lane l reads row l % rows (see Surfaces): whole rows, so no stale byte reaches the MMA
        if (lane == 0u) r_store = RWords::pack(r_byte);
        uint4* const img = surf.r_image(warp);
        if (lane < Surfaces::kRImageCopies) {   // lane c writes copy c of rows 0..rows-1
            #pragma unroll
            for (uint32_t q = 0; q < C.ax.rows; ++q) img[lane * C.ax.rows + q] = bytes16(r_byte[q]);
            cutlass::arch::fence_view_async_shared();   // the image -> the copy's async-proxy read
        }
        // (5) the image into this tile's SFB region, waited, before the flavors are committed
        __syncwarp();
        cuda::ptx::tcgen05_fence_after_thread_sync();
        cutlass::arch::ClusterBarrier& mb = surf.sf.copy_bar[warp];
        const uint64_t sd = Surfaces::r_image_desc() | smem_desc_start(cute::cast_smem_ptr_to_uint(img));
        if (cute::elect_one_sync())
            cuda::ptx::tcgen05_cp_32x128b_warpx4(cuda::ptx::cta_group_1, tmem + Tmem<C>::sfb_col(slot, wq), sd);
        copy_done(mb, copy_phase);
        return raise;
    }

    // the item's end: a warp that raised unscales l, then resets its regions; returns whether it copied
    static __device__ __forceinline__ bool item_end(float (&l)[C.ax.rows], Surfaces& surf,
                                                    cutlass::arch::ClusterBarrier& o_done, uint32_t phase,
                                                    uint32_t warp, uint32_t tmem, uint32_t copy_phase) {
        const uint32_t lane = cutlass::canonical_lane_idx();
        RWords& r_store = surf.sf.r[warp];
        const RWords r_words = r_store;   // the same in every lane
        uint32_t raised = 0u;   // a byte past r = 0: this warp raised in this item
        #pragma unroll
        for (uint32_t w = 0; w < RWords::kWords; ++w) raised |= r_words.w[w] ^ kRZeroX4;
        if (raised != 0u) {   // a warp that raised: l unscaled, then the reset after o_done
            #pragma unroll
            for (uint32_t q = 0; q < C.ax.rows; ++q) l[q] *= sp_of(r_words.byte(q));   // l x s_P: back to s_P = 1
            o_done.wait(phase);   // past o_done no region has a reader
            cuda::ptx::tcgen05_fence_after_thread_sync();   // PV's last MMAs on the region -> the reset copy
            RWords zero;   // r = 0 in every row
            #pragma unroll
            for (uint32_t w = 0; w < RWords::kWords; ++w) zero.w[w] = kRZeroX4;
            if (lane == 0u) r_store = zero;
            reset_regions(surf, warp, tmem, copy_phase);
            return true;
        }
        return false;
    }
};

}  // namespace scaleshift
