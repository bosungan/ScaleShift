// runner.h: the C interface of the decode runner (decode/runner.cu).
// Torch-free: plain structs and CUDA runtime types only. bindings.cpp fills it for torch; another C++ host (a TRT-LLM
// or vLLM backend) can call it directly.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// The arguments of one decode launch. All strides are in bytes.
// The cache is the in-page layout inside vLLM's page. A unit is page x head_dim / 2 bytes; per (page, kv head):
//   K data    one unit, head_dim / 2 bytes a key
//   K scales  head_dim / 16 bytes a key
//   V^T       one unit, in the decode's layout (write_kv with inpage=True writes it)
//   V scales  head_dim / 16 bytes a key, key-major, exactly sf_page_stride / 2 above the K scales
struct ScaleShiftDecodeArgs {
    const void* query;            // E4M3 [batch, qo_heads, head_dim], dense, 16-B aligned
    void* out;                    // E4M3, the query's shape, dense
    void* k_data;                 // K codes, 32-B aligned
    void* v_slot;                 // V^T units, 32-B aligned
    void* k_sf;                   // K scales, 16-B aligned
    void* v_sf;                   // V scales, k_sf + sf_page_stride / 2
    int64_t k_head_stride, k_page_stride;     // multiples of 32; head >= 1 unit, page >= kv_heads units
    int64_t v_head_stride, v_page_stride;     // multiples of 32; head = 1 unit, page >= kv_heads units
    int64_t sf_page_stride;                   // multiple of 32
    int64_t pages;                // pages in the cache, >= 1
    const int* block_tables;      // int32 [batch, block_table_stride]: page ids
    const int* seq_lens;          // int32 [batch]
    void* workspace;              // scaleshift_decode_workspace_bytes() bytes, zeroed once
    int block_table_stride;       // elements between two block_tables rows, >= 1
    int batch, qo_heads, kv_heads, page, head_dim, max_seq_len;
    // num_splits <= 0: the runner chooses S; > 0: S as given, refused if its CTAs cannot all be resident
    int num_splits;
    float bmm1_scale;             // QK^T scale before the softmax, finite
    float bmm2_scale;             // output scale, finite
};

// Enqueues one decode on `stream`; reads no device memory on the host.
// Returns 0, or a cudaError_t with *error set:
//   a refusal       cudaErrorInvalidValue; *error says which: no kernel serves the shape (or a split launch
//                   could not be co-resident), the TMA maps cannot describe the cache, or a bad argument
//   a CUDA failure  the failed call's code; *error names the call, the error's text and its name
// *error stays valid until this thread's next failure (a refused shape or argument: a static string).
extern "C" int scaleshift_decode_run(const ScaleShiftDecodeArgs* args, cudaStream_t stream, const char** error);

// What scaleshift_decode_run would launch, without launching: the split count S, the form and the kernel's name.
// num_splits as in ScaleShiftDecodeArgs. Form: 0 persistent, 1 gmem, 2 cluster (a candidate: the launch falls back
// to gmem when one wave of clusters cannot hold the grid or the cluster launch fails).
// Returns 0; or cudaErrorInvalidValue when no kernel serves the shape (*kernel_name then null), or a failed CUDA
// call's code; *error as for scaleshift_decode_run.
extern "C" int scaleshift_decode_plan(int head_dim, int page, int num_qo_heads, int num_kv_heads, int batch,
                                       int max_seq_len, int num_splits, int* splits, int* form,
                                       const char** kernel_name, const char** error);

// Bytes of the split workspace for a shape; 0 when no kernel serves it. A table lookup, no CUDA call.
extern "C" size_t scaleshift_decode_workspace_bytes(int num_qo_heads, int num_kv_heads, int head_dim);
