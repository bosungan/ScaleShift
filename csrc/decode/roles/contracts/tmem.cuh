// decode/roles/contracts/tmem.cuh: the TMEM column map [ O | the partial slots | SFA | an SFB slot per flavor slot ].
#pragma once
#include <cstdint>
#include "../../config.cuh"
#include "../../../utils.cuh"

namespace scaleshift {

struct Ld16x256 {   // a 16x256b TMEM load: two lane halves of four registers; thread % 4 picks a core's two rows
    static constexpr uint32_t kLanesPerCore = 4, kHalves = 2, kRegs = 4;
    static constexpr uint32_t kHalfLanes = 16;   // the TMEM lanes of a lane half
    static_assert(2u * kLanesPerCore == Shape::kCoreRows, "a row core is four lanes of two rows");
    // row q (0 / 1) of row core j, for the threads with this row_lane
    __host__ __device__ static constexpr uint32_t row(uint32_t row_lane, uint32_t j, uint32_t q = 0u) {
        return (row_lane + kLanesPerCore * j) * 2u + q;
    }
};

//   O        [kO, kPart)     f32; lane = dim in a dim chunk, column = chunk x pv_n + flavor x rows + row
//   partials [kPart, kSfa)   f32, part_slots x kPieceCols; lane = key, column = (block16, row) of a QK piece
//   SFA      [kSfa, kSfb)    UE8M0 1.0 for PV's A (V^T); dim d: lane d % 32 (x4 lane quarters), column d / 32
//   SFB      [kSfb, kEnd)    16 a flavor slot, 4 a PV step; PV column n: lane n % 32 (x4), column n / 32; 127 + r
template <Config C> struct Tmem {
    static constexpr uint32_t kCols = 512;                                  // the allocation: all of TMEM
    static constexpr uint32_t kOCols = C.s.dim_chunks * C.s.pv_n;           // O: every dim chunk's PV output
    static constexpr uint32_t kPieceCols = C.s.sf_blocks * C.ax.rows / C.u.qk_pieces;   // a QK piece's partials
    static constexpr uint32_t kSfRegionCols = 4;                            // an SF region: one PV MMA step's scales
    static constexpr uint32_t kSfbSlotCols = (Shape::kTileSize / Shape::kMmaK) * kSfRegionCols;   // a tile's PV steps
    static_assert(kSfbSlotCols == Roles::kWarpsPerWg * kSfRegionCols, "an SFB slot: one region a warp of a WG");
    static constexpr uint32_t kO = 0;
    static constexpr uint32_t kPart = kO + kOCols;
    static constexpr uint32_t kSfa = kPart + C.u.part_slots * kPieceCols;
    static constexpr uint32_t kSfb = kSfa + kSfRegionCols;
    static constexpr uint32_t kEnd = kSfb + C.u.flav_slots * kSfbSlotCols;
    static_assert(kEnd <= kCols,
                  "the TMEM map fits 512 columns: O, the part_slots-deep ring of QK pieces, the SF area");

    __host__ __device__ static constexpr uint32_t part_col(uint32_t wg, uint32_t slot) {   // shared: one set of slots
        return kPart + ((C.u.part_shared ? 0u : wg * (C.u.part_slots / Roles::kSoftmaxWarpgroups)) + slot) * kPieceCols;
    }
    __host__ __device__ static constexpr uint32_t sfb_col(uint32_t slot, uint32_t wq) {   // warp quarter wq
        return kSfb + slot * kSfbSlotCols + kSfRegionCols * wq;
    }
    __host__ __device__ static constexpr uint32_t o_col(uint32_t h, uint32_t b, uint32_t j) {   // dim block b, core j
        return kO + h * C.s.pv_n + C.ax.rows * b + Shape::kCoreRows * j;
    }
    static constexpr uint32_t kOWords = C.s.dim_chunks * Ld16x256::kHalves * C.s.row_cores * Ld16x256::kRegs;
    __host__ __device__ static constexpr uint32_t o_word(uint32_t h, uint32_t m, uint32_t j, uint32_t e) {
        return ((h * Ld16x256::kHalves + m) * C.s.row_cores + j) * Ld16x256::kRegs + e;
    }
    __host__ __device__ static constexpr uint32_t qk_idesc() {   // K x the Q image: E2M1 x E4M3 into f32, N = 2 rows
        return idesc_f8f6f4(Acc::F32, Fmt::E2M1, Fmt::E4M3, Major::K, Major::K, C.s.qk_n, Shape::kTileSize);
    }
};

}  // namespace scaleshift
