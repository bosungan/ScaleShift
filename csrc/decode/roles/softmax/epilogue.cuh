// decode/roles/softmax/epilogue.cuh: the output: O x its row factor to E4M3, staged by stmatrix, stored 16 B a thread.
#pragma once
#include <cstdint>
#include <cuda_fp8.h>
#include "../../config.cuh"
#include "../../../utils.cuh"
#include "../contracts/tmem.cuh"

namespace scaleshift {

template <Config C> struct Epilogue {   // the persistent epilogue and split's tail share it
    // an output row's 16-B chunks; the passes 128 threads need over rows x chunks
    static constexpr uint32_t kRowChunks = C.ax.head_dim / (uint32_t)sizeof(uint4);
    static constexpr uint32_t kEpiPasses =
        (C.ax.rows * kRowChunks + Roles::kWarpgroupThreads - 1u) / Roles::kWarpgroupThreads;
    static constexpr uint32_t kEvenBytes = 0x00FF00FFu, kOddBytes = 0xFF00FF00u;   // a pack word's row q = 0 / 1 bytes

    // l of this thread's rows (row core j: rows 8 j + 2 row_lane + 0 / 1), summed over the two warpgroups in order
    static __device__ __forceinline__ void l_rows(float (&l)[C.s.row_cores][2], const float* l_merge,
                                                  uint32_t row_lane) {
        #pragma unroll
        for (uint32_t j = 0; j < C.s.row_cores; ++j) { l[j][0] = 0.0f; l[j][1] = 0.0f; }
        #pragma unroll
        for (uint32_t r = 0; r < Roles::kSoftmaxWarpgroups; ++r)
            #pragma unroll
            for (uint32_t j = 0; j < C.s.row_cores; ++j) {
                const float2 lr =
                    *reinterpret_cast<const float2*>(l_merge + r * C.ax.rows + Ld16x256::row(row_lane, j));
                l[j][0] += lr.x; l[j][1] += lr.y;
            }
    }

    // a row's factor bmm2_scale / l (one rcp); a row with l <= 0 or NaN (the empty item) gets 0
    static __device__ __forceinline__ void row_factors(float (&row_f)[C.s.row_cores][2],
                                                       const float (&l)[C.s.row_cores][2],
                                                       float bmm2_scale) {
        #pragma unroll
        for (uint32_t j = 0; j < C.s.row_cores; ++j)   // l is never subnormal
            #pragma unroll
            for (uint32_t q = 0; q < 2u; ++q) row_f[j][q] = (l[j][q] > 0.0f) ? 1.0f / l[j][q] * bmm2_scale : 0.0f;
    }

    // O from TMEM (lane = dim, column = query row): warp wq reads its lane quarter's 32 dims, the diagonal
    // flavors 2 wq and 2 wq + 1; every load back to back under one wait
    static __device__ __forceinline__ void o_words(uint32_t (&o)[Tmem<C>::kOWords], uint32_t tmem_base, uint32_t wq,
                                                   uint32_t lane0) {
        namespace ptx = cuda::ptx;
        #pragma unroll
        for (uint32_t hh = 0; hh < C.s.dim_chunks; ++hh)
        #pragma unroll
        for (uint32_t m = 0; m < Ld16x256::kHalves; ++m)
        #pragma unroll
        for (uint32_t j = 0; j < C.s.row_cores; ++j)
            ptx::tcgen05_ld_16x256b(*reinterpret_cast<uint32_t(*)[4]>(&o[Tmem<C>::o_word(hh, m, j, 0u)]),
                                    (lane0 + m * Ld16x256::kHalfLanes) << 16
                                        | (tmem_base + Tmem<C>::o_col(hh, Ld16x256::kHalves * wq + m, j)));
        ptx::tcgen05_wait_ld();
    }

    // O x the row factor -> E4M3, 8 B a thread; stmatrix .trans writes it transposed into the stage, which
    // holds the output's shape [row][dim]; rows past grp and zero-factor rows are exact zeros
    // element (h2, q) of half m: byte 2 h2 + q of pack[m], query row 8 j + 2 row_lane + q
    static __device__ __forceinline__ void out_stage(uint8_t* stage, const uint32_t (&o)[Tmem<C>::kOWords],
                                                     const float (&row_f)[C.s.row_cores][2], uint32_t hh,
                                                     uint32_t j, uint32_t grp, uint32_t row_lane, uint32_t lane0) {
        namespace ptx = cuda::ptx;
        uint32_t pack[2] = {0u, 0u};
        #pragma unroll
        for (uint32_t m = 0; m < 2u; ++m)
            #pragma unroll
            for (uint32_t h2 = 0; h2 < 2u; ++h2)
                #pragma unroll
                for (uint32_t q = 0; q < 2u; ++q) {
                    const uint32_t g = Ld16x256::row(row_lane, j, q), e = h2 * 2u + q;   // e: o's register, pack's byte
                    uint8_t code = 0u;
                    if (g < grp)
                        code = __nv_cvt_float_to_fp8(__int_as_float(o[Tmem<C>::o_word(hh, m, j, e)]) * row_f[j][q],
                                                     __NV_SATFINITE, __NV_E4M3);
                    pack[m] |= (uint32_t)code << (e * 8u);
                }
        const uint32_t keep = (row_f[j][0] != 0.0f ? kEvenBytes : 0u) | (row_f[j][1] != 0.0f ? kOddBytes : 0u);
        pack[0] &= keep;   // a zero-factor row (the empty item): exact zeros, not e4m3(stale O x 0)
        pack[1] &= keep;
        const uint32_t l16 = threadIdx.x & 15u;   // stmatrix: lane l16 addresses row l16 % 8 of matrix l16 / 8
        const uint32_t mat = l16 / Shape::kCoreRows, row = l16 % Shape::kCoreRows;
        ptx::stmatrix_m16n8_trans(stage + (Shape::kCoreRows * j + row) * C.ax.head_dim + hh * Shape::kDimChunkSize
                                      + lane0 + mat * Shape::kCoreRowBytes, pack);
    }

    // the stage to gmem, 16 B a thread a pass: out[b][kvh x grp + g][dim]; rows past grp are not stored
    static __device__ __forceinline__ void out_store(uint8_t* out, const uint8_t* stage, int b, int kvh, uint32_t grp,
                                                     int num_qo_heads) {
        #pragma unroll
        for (uint32_t r = 0; r < kEpiPasses; ++r) {
            const uint32_t t = threadIdx.x % Roles::kWarpgroupThreads + r * Roles::kWarpgroupThreads;
            if (t < C.ax.rows * kRowChunks) {
                const uint32_t g = t / kRowChunks, c = t % kRowChunks;
                if (g < grp) {
                    uint4 v;
                    v = *reinterpret_cast<const uint4*>(stage + g * C.ax.head_dim + c * (uint32_t)sizeof(uint4));
                    *reinterpret_cast<uint4*>(
                        &out[(static_cast<size_t>(b) * num_qo_heads + (uint32_t)kvh * grp + g) * C.ax.head_dim
                             + c * (uint32_t)sizeof(uint4)]) = v;
                }
            }
        }
    }

    // stage every (dim chunk, row core), then store; the second barrier frees the stage (the next item's raise images)
    static __device__ __forceinline__ void emit(uint8_t* out, int num_qo_heads, uint8_t* stage,
                                                const uint32_t (&o)[Tmem<C>::kOWords],
                                                const float (&row_f)[C.s.row_cores][2], int b, int kvh, uint32_t grp,
                                                uint32_t row_lane, uint32_t lane0) {
        #pragma unroll
        for (uint32_t hh = 0; hh < C.s.dim_chunks; ++hh)
        #pragma unroll
        for (uint32_t j = 0; j < C.s.row_cores; ++j) out_stage(stage, o, row_f, hh, j, grp, row_lane, lane0);
        __barrier_sync_count(Roles::kBarEpi, Roles::kWarpgroupThreads);
        out_store(out, stage, b, kvh, grp, num_qo_heads);
        __barrier_sync_count(Roles::kBarEpi, Roles::kWarpgroupThreads);
    }
};

}  // namespace scaleshift
