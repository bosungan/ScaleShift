// utils.cuh: integer helpers, the tcgen05 descriptor encoders, and the cluster-scope mbarrier probe.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda/ptx>

#if CCCL_VERSION < 3004003
#error "artifact/csrc needs CCCL >= 3.4.3 ahead of the toolkit's: third_party/cccl's libcudacxx/include, cub, thrust"
#endif

namespace scaleshift {

// Integer helpers: round up to an alignment, a ceiling division.
__host__ __device__ constexpr uint32_t align_up(uint32_t x, uint32_t a) { return (x + a - 1u) & ~(a - 1u); }

__host__ __device__ __forceinline__ constexpr uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// tcgen05 descriptors, built as constants: the instruction descriptor and the shared-memory operand descriptor.
enum class Fmt : uint32_t { E4M3 = 0, E5M2 = 1, E2M1 = 5 };   // an A / B operand's format
enum class Acc : uint32_t { F32 = 1 };                         // the accumulator's format
enum class Major : uint32_t { K = 0, MN = 1 };
enum class Sf : uint32_t { UE8M0 = 1 };                        // a block-scaled MMA's scale-vector type
enum class Swz : uint32_t { None = 0, B128 = 2 };

// Instruction descriptor: bits 4-5 D format (block-scaled: the B SF id, 0), 7-9 A, 10-12 B, 15 / 16 A / B MN-major,
// 17-22 N >> 3, 23 the SF type (block-scaled), 24-28 M >> 4.
__host__ __device__ constexpr uint32_t idesc_f8f6f4(Acc d, Fmt a, Fmt b, Major ma, Major mb, uint32_t n, uint32_t m) {
    return (uint32_t(d) << 4) | (uint32_t(a) << 7) | (uint32_t(b) << 10) | (uint32_t(ma) << 15) | (uint32_t(mb) << 16)
         | ((n >> 3) << 17) | ((m >> 4) << 24);
}

__host__ __device__ constexpr uint32_t idesc_mxf8f6f4(Fmt a, Fmt b, Major ma, Major mb, uint32_t n, uint32_t m, Sf sf) {
    return (uint32_t(a) << 7) | (uint32_t(b) << 10) | (uint32_t(ma) << 15) | (uint32_t(mb) << 16)
         | ((n >> 3) << 17) | (uint32_t(sf) << 23) | ((m >> 4) << 24);
}

// Shared-memory descriptor: bits 0-13 start >> 4, 16-29 LBO >> 4, 32-45 SBO >> 4, 46-48 fixed 0b001, 61-63 the swizzle.
// smem_desc is everything but the start, which smem_desc_start ORs in.
__host__ __device__ constexpr uint64_t smem_desc(Swz swz, uint32_t sbo, uint32_t lbo) {
    return (uint64_t((sbo >> 4) | (1u << 14) | (uint32_t(swz) << 29)) << 32) | ((lbo >> 4) << 16);
}

// A descriptor's address fields count 16-B units.
constexpr uint32_t kDescUnitBytes = 16;

__host__ __device__ constexpr uint32_t desc_units(uint32_t bytes) { return bytes / kDescUnitBytes; }

__host__ __device__ __forceinline__ constexpr uint64_t smem_desc_start(uint32_t sa) { return (sa >> 4) & 0x3fffu; }

// A non-blocking cluster-scope acquire probe: 1 if the phase of parity `phase` has completed (a peer's st.async or
// remote arrive completes it).
__device__ __forceinline__ uint32_t mbar_try_wait_acquire_cluster(uint64_t* bar, uint32_t phase) {
    uint32_t ok;
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;"
                 " selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"((uint32_t)__cvta_generic_to_shared(bar)), "r"(phase) : "memory");
    return ok;
}

}  // namespace scaleshift
