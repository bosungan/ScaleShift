// decode/runner.cu: the decode host runner -- one entry for every kernel (the C interface is runner.h).
//
//   scaleshift_decode_run(args, stream, &error)
//     1. make_plan: the split count S (args.num_splits if > 0, run verbatim, else the heuristic from (max_seq_len, kv_heads x
//        batch, SM count) trimmed to the longest sequence's seff), the form and the kernel;
//     2. the four TMA maps the kernels take by value, encoded from the cache geometry (encode_maps);
//     3. the smem opt-in, the launch config, cudaLaunchKernelEx over grid (S, kv heads, batch).
//   scaleshift_decode_plan(...) answers 1 without launching; scaleshift_decode_workspace_bytes(...) sizes the split
//   workspace.
// The forms: Persistent for S <= 1, grid (1, kv heads, batch), one CTA per (kv head, request); its item loop claims the CTAs
// not yet launched (clusterlaunchcontrol.try_cancel: every CTA of a plain launch is an implicit one-CTA cluster). Split-KV
// (S >= 2), one item per CTA: MultiCtasKvCga over (S, 1, 1) clusters when S fits its cluster cap and one wave of clusters
// holds the grid (a refused cluster launch falls back), else MultiCtasKv, cooperative. Every form carries PDL. The kernel is
// the table entry for (head_dim, page, form) whose query-group tile is the smallest one admitting the group
// (num_qo_heads / num_kv_heads). Host code only: the kernels are the generated TUs setup.py writes (build/generated).
//
// A host test defines SCALESHIFT_RUNNER_CHOICE_ONLY to get make_plan and encode_maps without the kernels.
#include <cmath>
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
#include "../params.h"
#include "../runner.h"
#include "config.cuh"
#include "kernel.cuh"

namespace scaleshift {

// ---- the choice: no CUDA call, so a host test runs it over a grid
using DecodeKernel = void (*)(DecodeParams);

// One kernel and the facts the launch needs: its Config's dynamic smem, the smallest group it admits, and (the cluster form)
// the record slots of its largest cluster.
struct Entry {
    int group, head_dim, page;
    Sched sched;
    DecodeKernel fn;
    const char* name;
    size_t smem;
    int min_grp;
    uint32_t cluster_cap;
};

enum class SkvForm { Persistent, Gmem, Cluster };   // one CTA a request; split CTAs, cooperative; split CTAs, one cluster

// The choice for one launch. refused = the launch is invalid (no kernel for the shape, a group outside the tile, the
// residency backstop). splits and form are set even then, as far as the choice got.
struct Plan {
    bool refused = true;
    int splits = 1;
    SkvForm form = SkvForm::Persistent;
    const Entry* persistent = nullptr;   // S <= 1
    const Entry* multi = nullptr;        // the cooperative split kernel
    const Entry* cga = nullptr;          // the cluster candidate (null when none applies)
};

template <size_t N>
Plan make_plan(const Entry (&table)[N], int head_dim, int page, int num_qo_heads, int num_kv_heads, int batch, int max_seq_len,
               int num_splits, int sms) {
    Plan pl;
    if (num_kv_heads <= 0 || num_qo_heads % num_kv_heads != 0) return pl;
    const int grp = num_qo_heads / num_kv_heads;
    const long long groups = (long long)num_kv_heads * batch;
    if (num_splits > 0) {
        pl.splits = num_splits;
    } else {   // trtllm-gen's formula S = min(ceil(len / 256), max(1, SMs / groups)), 256 = two tiles a CTA at least,
        const long long by_len = (max_seq_len + 2 * (int)Shape::kTileSize - 1) / (2 * (int)Shape::kTileSize);   // trimmed to the longest sequence's
        const long long by_sms = groups > 0 && sms / groups > 1 ? sms / groups : 1;    // seff, so no CTA of a uniform
        const long long s = by_len < by_sms ? by_len : by_sms;                          // batch launches empty
        const SkvChunk top = skv_chunk(max_seq_len, s < 1 ? 1 : (int)s, 0);
        pl.splits = top.seff < 1 ? 1 : top.seff;
    }
    // the kernel of (head_dim, page, sched) whose tile is the smallest one that admits grp: min_grp <= grp <= group
    auto find = [&](Sched sched) {
        const Entry* best = nullptr;
        for (const Entry& e : table)
            if (e.head_dim == head_dim && e.page == page && e.sched == sched && e.min_grp <= grp && grp <= e.group &&
                (best == nullptr || e.group < best->group))
                best = &e;
        return best;
    };
    if (pl.splits <= 1) {
        pl.persistent = find(Sched::Persistent);
        pl.refused = pl.persistent == nullptr;
        return pl;
    }
    // A reader spins on its group's split 0, so every CTA of a split launch must be resident at once (one CTA per SM) and
    // fit the workspace's records (that bound binds only on a GPU with more than 256 SMs).
    pl.multi = find(Sched::MultiCtasKv);
    if (pl.multi == nullptr || pl.splits * groups > sms || pl.splits * groups > kSkvMaxParts) return pl;
    pl.cga = find(Sched::MultiCtasKvCga);   // the table lists all three forms of every shape
    pl.form = (uint32_t)pl.splits <= pl.cga->cluster_cap ? SkvForm::Cluster : SkvForm::Gmem;
    pl.refused = false;
    return pl;
}

// ---- the TMA maps: the four descriptors the kernels take by value (DecodeParams), encoded from the cache geometry
// (host only, so a host test can encode them without a kernel)

// A CUDA failure as the error string: the call that failed, the code's name and its text (the driver's CUresult codes share the
// runtime's numbering). One buffer a thread; the string is valid until that thread's next failure.
inline const char* cuda_failure(const char* call, int code) {
    static thread_local char msg[256];
    std::snprintf(msg, sizeof msg, "%s failed: %s (%s, code %d)", call, cudaGetErrorString((cudaError_t)code),
                  cudaGetErrorName((cudaError_t)code), code);
    return msg;
}

constexpr const char* kNoKernel = "no kernel serves this shape (head_dim 128 or 256, page 16 / 32 / 64, group <= 16), or the "
                                  "split launch could not be co-resident";

// cuTensorMapEncodeTiled through the runtime's driver entry point, so the module needs no -lcuda.
inline CUresult encode_tiled(CUtensorMap* m, CUtensorMapDataType type, cuuint32_t rank, const void* base,
                             const cuuint64_t* dim, const cuuint64_t* stride, const cuuint32_t* box,
                             CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2) {
    using Fn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                            const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static Fn fn = [] {
        void* sym = nullptr;
        cudaDriverEntryPointQueryResult q;
        return cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &sym, cudaEnableDefault, &q) == cudaSuccess
                   ? reinterpret_cast<Fn>(sym) : nullptr;
    }();
    if (fn == nullptr) return CUDA_ERROR_NOT_SUPPORTED;
    const cuuint32_t es[5] = {1, 1, 1, 1, 1};
    return fn(m, type, rank, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// Fills p's four descriptors; returns null, or the failing cuTensorMapEncodeTiled call (an unavailable driver entry point
// included). Preconditions, checked by
// make_plan and scaleshift_decode_run: a servable shape, a cache geometry the TMA can describe (alignments, strides).
inline const char* encode_maps(DecodeParams& p, const ScaleShiftDecodeArgs& a) {
    const int64_t hd = a.head_dim, page = a.page, heads = a.kv_heads, pages = a.pages;
    const int64_t row = hd / 2;   // a key's code bytes
    const int64_t n = page * (hd / 16);   // one head's row of one plane of one page, in scale bytes
    const int64_t grp = a.qo_heads / heads, groups = heads * a.batch;
    // K data: 16 U4 per element, head_dim U4 a key, boxes of 128 (a head dim 256 key is two)
    const cuuint64_t kdim[4] = {(cuuint64_t)hd, (cuuint64_t)page, (cuuint64_t)heads, (cuuint64_t)pages};
    const cuuint64_t kstr[3] = {(cuuint64_t)row, (cuuint64_t)a.k_head_stride, (cuuint64_t)a.k_page_stride};
    const cuuint32_t kbox[4] = {128, (cuuint32_t)page, 1, 1};
    // V^T: one box lands a whole (page, head) unit, head_dim / 128 groups of page fused rows
    const int64_t fused = hd / 128;
    const cuuint64_t vdim[4] = {128, (cuuint64_t)(page * fused), (cuuint64_t)heads, (cuuint64_t)pages};
    const cuuint64_t vstr[3] = {64, (cuuint64_t)a.v_head_stride, (cuuint64_t)a.v_page_stride};
    const cuuint32_t vbox[4] = {128, (cuuint32_t)(page * fused), 1, 1};
    // scales: a 2D tensor of 8-B elements, row 2p the K plane of page p and 2p + 1 its V plane (half a page stride apart)
    const cuuint64_t sdim[2] = {(cuuint64_t)(n * heads / 8), (cuuint64_t)(2 * pages)};
    const cuuint64_t sstr[1] = {(cuuint64_t)(a.sf_page_stride / 2)};
    const cuuint32_t sbox[2] = {(cuuint32_t)(n / 8), 1};
    // the query as the Q image reads it: dims {32 B of a pair, grp rows, head_dim / 32 pairs, kv heads x batch}, the pair axis
    // inner to the row axis in the box and outer in memory (strides not monotonic by design), 8-row boxes
    const cuuint64_t qdim[4] = {32, (cuuint64_t)grp, (cuuint64_t)(hd / 32), (cuuint64_t)groups};
    const cuuint64_t qstr[3] = {(cuuint64_t)hd, 32, (cuuint64_t)(hd * grp)};
    const cuuint32_t qbox[4] = {16, 8, (cuuint32_t)(hd / 32), 1};
    const char* failed = nullptr;   // the first map the driver refused
    auto enc = [&](const char* what, CUresult r) {
        if (r != CUDA_SUCCESS && failed == nullptr) failed = cuda_failure(what, (int)r);
        return failed == nullptr;
    };
    const bool ok =
        enc("cuTensorMapEncodeTiled (K data)", encode_tiled(&p.map_k, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 4, a.k_data, kdim, kstr,
                                                           kbox, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B))
        && enc("cuTensorMapEncodeTiled (V^T)", encode_tiled(&p.map_vt, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 4, a.v_slot, vdim, vstr,
                                                           vbox, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B))
        && enc("cuTensorMapEncodeTiled (scales)", encode_tiled(&p.map_scales, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, a.k_sf, sdim, sstr,
                                                              sbox, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        && enc("cuTensorMapEncodeTiled (query)", encode_tiled(&p.map_q, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, a.query, qdim, qstr, qbox,
                                                             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B));
    return ok ? nullptr : failed;
}

}  // namespace scaleshift

#ifndef SCALESHIFT_RUNNER_CHOICE_ONLY

// Every kernel: (group tile, head dim, page, schedule) -> function. Adding one means a declaration here, a row in kEntries and a
// line in setup.py's kernel list (a name missing from that list is an undefined symbol at link time).
__global__ void Q8H128P16_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q8H128P32_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q8H128P64_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q8H128P16_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q8H128P32_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q8H128P64_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q8H128P16_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q8H128P32_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q8H128P64_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q8H256P16_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q8H256P32_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q8H256P64_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q8H256P16_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q8H256P32_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q8H256P64_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q8H256P16_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q8H256P32_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q8H256P64_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q16H128P16_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q16H128P32_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q16H128P64_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q16H128P16_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q16H128P32_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q16H128P64_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q16H128P16_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q16H128P32_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q16H128P64_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q16H256P16_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q16H256P32_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q16H256P64_Persistent(const __grid_constant__ DecodeParams);
__global__ void Q16H256P16_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q16H256P32_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q16H256P64_MultiCtasKv(const __grid_constant__ DecodeParams);
__global__ void Q16H256P16_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q16H256P32_MultiCtasKvCga(const __grid_constant__ DecodeParams);
__global__ void Q16H256P64_MultiCtasKvCga(const __grid_constant__ DecodeParams);

namespace scaleshift {
namespace {

template <int Group, int HeadDim, int Page, Sched S>
Entry entry(DecodeKernel fn, const char* name) {
    constexpr Config cfg = make_config(Group, HeadDim, Page, S);
    uint32_t cap = 0;
    if constexpr (S == Sched::MultiCtasKvCga) cap = SkvRecord<cfg>::kClusterCap;
    return {Group, HeadDim, Page, S, fn, name, Budget<cfg>::smem, (int)cfg.s.min_grp, cap};
}

const Entry kEntries[] = {
    entry<8, 128, 16, Sched::Persistent>(Q8H128P16_Persistent, "Q8H128P16_Persistent"),
    entry<8, 128, 32, Sched::Persistent>(Q8H128P32_Persistent, "Q8H128P32_Persistent"),
    entry<8, 128, 64, Sched::Persistent>(Q8H128P64_Persistent, "Q8H128P64_Persistent"),
    entry<8, 128, 16, Sched::MultiCtasKv>(Q8H128P16_MultiCtasKv, "Q8H128P16_MultiCtasKv"),
    entry<8, 128, 32, Sched::MultiCtasKv>(Q8H128P32_MultiCtasKv, "Q8H128P32_MultiCtasKv"),
    entry<8, 128, 64, Sched::MultiCtasKv>(Q8H128P64_MultiCtasKv, "Q8H128P64_MultiCtasKv"),
    entry<8, 128, 16, Sched::MultiCtasKvCga>(Q8H128P16_MultiCtasKvCga, "Q8H128P16_MultiCtasKvCga"),
    entry<8, 128, 32, Sched::MultiCtasKvCga>(Q8H128P32_MultiCtasKvCga, "Q8H128P32_MultiCtasKvCga"),
    entry<8, 128, 64, Sched::MultiCtasKvCga>(Q8H128P64_MultiCtasKvCga, "Q8H128P64_MultiCtasKvCga"),
    entry<8, 256, 16, Sched::Persistent>(Q8H256P16_Persistent, "Q8H256P16_Persistent"),
    entry<8, 256, 32, Sched::Persistent>(Q8H256P32_Persistent, "Q8H256P32_Persistent"),
    entry<8, 256, 64, Sched::Persistent>(Q8H256P64_Persistent, "Q8H256P64_Persistent"),
    entry<8, 256, 16, Sched::MultiCtasKv>(Q8H256P16_MultiCtasKv, "Q8H256P16_MultiCtasKv"),
    entry<8, 256, 32, Sched::MultiCtasKv>(Q8H256P32_MultiCtasKv, "Q8H256P32_MultiCtasKv"),
    entry<8, 256, 64, Sched::MultiCtasKv>(Q8H256P64_MultiCtasKv, "Q8H256P64_MultiCtasKv"),
    entry<8, 256, 16, Sched::MultiCtasKvCga>(Q8H256P16_MultiCtasKvCga, "Q8H256P16_MultiCtasKvCga"),
    entry<8, 256, 32, Sched::MultiCtasKvCga>(Q8H256P32_MultiCtasKvCga, "Q8H256P32_MultiCtasKvCga"),
    entry<8, 256, 64, Sched::MultiCtasKvCga>(Q8H256P64_MultiCtasKvCga, "Q8H256P64_MultiCtasKvCga"),
    entry<16, 128, 16, Sched::Persistent>(Q16H128P16_Persistent, "Q16H128P16_Persistent"),
    entry<16, 128, 32, Sched::Persistent>(Q16H128P32_Persistent, "Q16H128P32_Persistent"),
    entry<16, 128, 64, Sched::Persistent>(Q16H128P64_Persistent, "Q16H128P64_Persistent"),
    entry<16, 128, 16, Sched::MultiCtasKv>(Q16H128P16_MultiCtasKv, "Q16H128P16_MultiCtasKv"),
    entry<16, 128, 32, Sched::MultiCtasKv>(Q16H128P32_MultiCtasKv, "Q16H128P32_MultiCtasKv"),
    entry<16, 128, 64, Sched::MultiCtasKv>(Q16H128P64_MultiCtasKv, "Q16H128P64_MultiCtasKv"),
    entry<16, 128, 16, Sched::MultiCtasKvCga>(Q16H128P16_MultiCtasKvCga, "Q16H128P16_MultiCtasKvCga"),
    entry<16, 128, 32, Sched::MultiCtasKvCga>(Q16H128P32_MultiCtasKvCga, "Q16H128P32_MultiCtasKvCga"),
    entry<16, 128, 64, Sched::MultiCtasKvCga>(Q16H128P64_MultiCtasKvCga, "Q16H128P64_MultiCtasKvCga"),
    entry<16, 256, 16, Sched::Persistent>(Q16H256P16_Persistent, "Q16H256P16_Persistent"),
    entry<16, 256, 32, Sched::Persistent>(Q16H256P32_Persistent, "Q16H256P32_Persistent"),
    entry<16, 256, 64, Sched::Persistent>(Q16H256P64_Persistent, "Q16H256P64_Persistent"),
    entry<16, 256, 16, Sched::MultiCtasKv>(Q16H256P16_MultiCtasKv, "Q16H256P16_MultiCtasKv"),
    entry<16, 256, 32, Sched::MultiCtasKv>(Q16H256P32_MultiCtasKv, "Q16H256P32_MultiCtasKv"),
    entry<16, 256, 64, Sched::MultiCtasKv>(Q16H256P64_MultiCtasKv, "Q16H256P64_MultiCtasKv"),
    entry<16, 256, 16, Sched::MultiCtasKvCga>(Q16H256P16_MultiCtasKvCga, "Q16H256P16_MultiCtasKvCga"),
    entry<16, 256, 32, Sched::MultiCtasKvCga>(Q16H256P32_MultiCtasKvCga, "Q16H256P32_MultiCtasKvCga"),
    entry<16, 256, 64, Sched::MultiCtasKvCga>(Q16H256P64_MultiCtasKvCga, "Q16H256P64_MultiCtasKvCga"),
};
constexpr size_t kNumEntries = sizeof(kEntries) / sizeof(kEntries[0]);

// A kernel's smem opt-in (and, for the cluster form, cluster sizes past the portable 8), once per kernel and device: a function
// attribute applies to the current device's copy of the kernel, so every GPU a process launches on needs its own.
cudaError_t opt_in(const Entry& e) {
    constexpr int kMaxDevices = 16;
    static bool done[kNumEntries][kMaxDevices] = {};
    int dev = 0;
    if (const cudaError_t eg = cudaGetDevice(&dev); eg != cudaSuccess) return eg;
    bool* const d = dev >= 0 && dev < kMaxDevices ? &done[&e - kEntries][dev] : nullptr;   // beyond: set on every launch
    if (d != nullptr && *d) return cudaSuccess;
    cudaError_t err = cudaFuncSetAttribute(e.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)e.smem);
    if (err == cudaSuccess && e.sched == Sched::MultiCtasKvCga)
        err = cudaFuncSetAttribute(e.fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (err == cudaSuccess && d != nullptr) *d = true;
    return err;
}

// The device's SM count, read once.
cudaError_t sm_count(int& sms) {
    static int s_sms = 0;
    if (s_sms <= 0) {
        int dev = 0;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&s_sms, cudaDevAttrMultiProcessorCount, dev);
        if (e != cudaSuccess) { s_sms = 0; return e; }
    }
    sms = s_sms;
    return cudaSuccess;
}

}  // namespace
}  // namespace scaleshift

using namespace scaleshift;

// The choice for a shape, without launching: S, the form (runner.h) and the kernel's name. Returns 0; or a nonzero cudaError_t
// with *error naming it: cudaErrorInvalidValue for a shape no kernel serves (kNoKernel), the CUDA failure otherwise.
// num_splits <= 0: the runner decides; > 0: S as given.
extern "C" int scaleshift_decode_plan(int head_dim, int page, int num_qo_heads, int num_kv_heads, int batch,
                                       int max_seq_len, int num_splits, int* splits, int* form,
                                       const char** kernel_name, const char** error)
{
    *error = nullptr;
    *kernel_name = nullptr;
    int sms = 0;
    if (const cudaError_t e = sm_count(sms); e != cudaSuccess) {
        *error = cuda_failure("cudaGetDevice / cudaDeviceGetAttribute (SM count)", (int)e);
        return (int)e;
    }
    const Plan pl = make_plan(kEntries, head_dim, page, num_qo_heads, num_kv_heads, batch, max_seq_len, num_splits, sms);
    *splits = pl.splits;
    *form = (int)pl.form;
    if (pl.refused) {
        *error = kNoKernel;
        return (int)cudaErrorInvalidValue;
    }
    *kernel_name = (pl.form == SkvForm::Persistent ? pl.persistent : pl.form == SkvForm::Cluster ? pl.cga : pl.multi)->name;
    return 0;
}

// The split workspace for a (group, head dim) shape, in bytes: the record shape of the smallest tile that admits the group;
// 0 when no linked kernel does. The caller passes a buffer of at least this size, zeroed once, as p.skv_ws (its slots and
// counters reset themselves, so it is not cleared again); every shape's launches share it.
extern "C" size_t scaleshift_decode_workspace_bytes(int num_qo_heads, int num_kv_heads, int head_dim)
{
    if (num_kv_heads <= 0 || num_qo_heads % num_kv_heads != 0) return 0;
    const int grp = num_qo_heads / num_kv_heads;
    int rows = 0;
    for (const Entry& e : kEntries)
        if (e.head_dim == head_dim && e.min_grp <= grp && grp <= e.group && (rows == 0 || e.group < rows)) rows = e.group;
    return rows ? skv_ws_map(rows, head_dim).bytes : 0;
}

extern "C" int scaleshift_decode_run(const ScaleShiftDecodeArgs* a, cudaStream_t stream, const char** error)
{
    *error = nullptr;
    auto fail = [&](const char* call, cudaError_t e) { *error = cuda_failure(call, (int)e); return (int)e; };
    auto refuse = [&](const char* why) { *error = why; return (int)cudaErrorInvalidValue; };
    if (const char* why = !a->workspace ? "workspace is null" : !a->block_tables ? "block_tables is null"
                          : !a->seq_lens ? "seq_lens is null" : !a->out ? "out is null"
                          : a->block_table_stride < 1 ? "block_table_stride must be >= 1"
                          : !std::isfinite(a->bmm1_scale) || !std::isfinite(a->bmm2_scale) ? "bmm1_scale and bmm2_scale must be finite"
                          : nullptr)
        return refuse(why);
    int sms = 0;
    if (const cudaError_t es = sm_count(sms); es != cudaSuccess) return fail("cudaGetDevice / cudaDeviceGetAttribute (SM count)", es);
    const Plan pl = make_plan(kEntries, a->head_dim, a->page, a->qo_heads, a->kv_heads, a->batch, a->max_seq_len,
                              a->num_splits, sms);
    if (pl.refused) return refuse(kNoKernel);
    // the cache geometry the TMA maps can describe
    const int64_t unit = (int64_t)a->head_dim / 2 * a->page;   // one (page, head) unit of V^T, in bytes
    auto at = [](const void* q, uintptr_t n) { return reinterpret_cast<uintptr_t>(q) % n == 0; };
    if (const char* why =
            a->pages < 1 || a->batch < 1 ? "the cache and the batch must not be empty"
            : !at(a->query, 16) || !at(a->k_sf, 16) ? "query and the K scales must be 16-B aligned"
            : !at(a->k_data, 32) || !at(a->v_slot, 32) ? "the K data and the V slot must be 32-B aligned"
            : a->k_head_stride % 32 || a->k_page_stride % 32 || a->v_head_stride % 32 || a->v_page_stride % 32 ||
              a->sf_page_stride % 32 ? "the cache strides must be multiples of 32 bytes"
            : a->k_head_stride < unit || a->v_head_stride != unit || a->k_page_stride < unit * a->kv_heads ||
              a->v_page_stride < unit * a->kv_heads
                ? "the V slot's head stride must be one V^T unit (page x head_dim / 2 bytes), the page strides one page of units"
            : reinterpret_cast<const char*>(a->v_sf) - reinterpret_cast<const char*>(a->k_sf) != a->sf_page_stride / 2
                ? "the V scales must sit exactly half a page stride above the K scales"
            : nullptr)
        return refuse(why);
    DecodeParams p{};
    p.block_tables = a->block_tables; p.seq_lens = a->seq_lens; p.out = a->out;
    p.bmm1_scale = a->bmm1_scale; p.bmm2_scale = a->bmm2_scale;
    p.num_qo_heads = a->qo_heads; p.num_kv_heads = a->kv_heads;
    p.block_table_stride = a->block_table_stride; p.skv_ws = a->workspace;
    if (const char* why = encode_maps(p, *a)) return refuse(why);
    const dim3 grid((unsigned)pl.splits, a->kv_heads, a->batch);
    const unsigned S = (unsigned)pl.splits;
    // One launch of `e`: its smem opt-in, then the config (PDL: this launch may start its prologue -- barrier init, TMEM, the
    // tensor-map prefetch, item 0 -- while the kernel before it finishes; the producer's and the issuer's griddepcontrol.wait
    // keep every upstream-written load behind it). `cluster` > 0: (cluster, 1, 1) clusters; `coop`: the cooperative launch.
    // `fit` != null: instead of launching, the clusters of that config (without PDL) one wave holds.
    const char* call = "cudaLaunchKernelEx";   // the CUDA call a failure of `launch` came from
    auto launch = [&](const Entry& e, unsigned cluster, bool coop, int* fit) -> cudaError_t {
        call = "cudaFuncSetAttribute (smem opt-in)";
        if (const cudaError_t eo = opt_in(e); eo != cudaSuccess) return eo;
        call = fit != nullptr ? "cudaOccupancyMaxActiveClusters" : "cudaLaunchKernelEx";
        cudaLaunchAttribute attr[2];
        unsigned na = 0;
        if (cluster) {
            attr[na].id = cudaLaunchAttributeClusterDimension;
            attr[na].val.clusterDim.x = cluster;
            attr[na].val.clusterDim.y = 1;
            attr[na].val.clusterDim.z = 1;
            ++na;
        } else if (coop) {
            attr[na].id = cudaLaunchAttributeCooperative;
            attr[na].val.cooperative = 1;
            ++na;
        }
        if (fit == nullptr) {
            attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[na].val.programmaticStreamSerializationAllowed = 1;
            ++na;
        }
        cudaLaunchConfig_t c = {};
        c.gridDim = grid;
        c.blockDim = dim3(Roles::kCtaThreads, 1, 1);
        c.dynamicSmemBytes = e.smem;
        c.stream = fit == nullptr ? stream : nullptr;
        c.attrs = attr;
        c.numAttrs = na;
        return fit != nullptr ? cudaOccupancyMaxActiveClusters(fit, e.fn, &c) : cudaLaunchKernelEx(&c, e.fn, p);
    };
    if (S > 1 && pl.form == SkvForm::Cluster) {
        // a perf policy, not a correctness need (a second wave of clusters would be correct, just twice as slow; trtllm-gen's
        // launch rule): one wave of (S, 1, 1) clusters must hold the grid. A refused query or launch falls through.
        int fit = 0;
        if (launch(*pl.cga, S, false, &fit) != cudaSuccess) { (void)cudaGetLastError(); fit = 0; }
        if (fit >= a->kv_heads * a->batch) {
            if (launch(*pl.cga, S, false, nullptr) == cudaSuccess) return 0;
            (void)cudaGetLastError();
        }
    }
    const cudaError_t el = S <= 1 ? launch(*pl.persistent, 0u, false, nullptr) : launch(*pl.multi, 0u, true, nullptr);
    return el == cudaSuccess ? 0 : fail(call, el);
}

#endif  // SCALESHIFT_RUNNER_CHOICE_ONLY
