// cache/kv_writer.h: the arguments of the cache writer and the prefill gather (bindings.cpp fills them; kv_layout.cuh
// pictures the bytes).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "../kv_layout.cuh"

constexpr int kWriterMaxHeads = 32;   // a thread a K / V block: 2 x 32 x 16 = 1024 threads at head dim 256 (CTA limit)

// vLLM's four views of one layer (HND), strides in bytes; bindings.cpp checks the shapes. In-page, v_data is the V^T
// slot (its head stride one V^T unit = page x head dim / 2 bytes) and v_sf holds key-major scales.
struct ScaleShiftKvViews {
    uint8_t* k_data;
    uint8_t* v_data;
    uint8_t* k_sf;
    uint8_t* v_sf;
    int64_t  data_page_stride, data_head_stride;
    int64_t  sf_page_stride, sf_head_stride;

    __host__ __device__ int64_t data_unit(int64_t pg, uint32_t h) const {
        return pg * data_page_stride + h * data_head_stride;
    }
    __host__ __device__ int64_t sf_unit(int64_t pg, uint32_t h) const {
        return pg * sf_page_stride + h * sf_head_stride;
    }
};

struct ScaleShiftKvWriteArgs {
    const void*            key;            // the step's keys [tokens, heads, head dim] bf16 / fp16 (rows: key_stride)
    const void*            value;          // its values, the same shape
    int64_t                key_stride;     // in ELEMENTS (vLLM's key may be a padded view)
    int64_t                value_stride;
    const int64_t*         slot_mapping;   // [num_tokens] cache slots; -1 skips the token
    const float*           k_scale;        // the layer's k / v scale, device scalars (vLLM's layer._k_scale)
    const float*           v_scale;
    int                    num_tokens;
    int                    heads;
    int                    page;           // 16, 32 or 64
    bool                   inpage;         // V in the decode's layout (V^T, key-major scales); token-major V unwritten
    ScaleShiftKvViews     cache;
};

extern "C" cudaError_t scaleshift_kv_write_launch(ScaleShiftKvWriteArgs a, int head_dim, bool is_bf16,
                                                   cudaStream_t stream);

// The prefill gather's arguments; prefill_gather.cu describes the plan (page_off, max_live) and the workspace.
// Both launchers take head_dim 128 or 256 (one kernel instantiation each; the binding checks it).
struct ScaleShiftGatherArgs {
    ScaleShiftKvViews          cache;          // one in-page layer, read only
    const int*                  block_tables;   // [rows, >= max_live] int32 page ids, row stride bt_stride
    int64_t                     bt_stride;
    const int*                  seq_lens;       // [rows] int32, the device lengths
    int                         rows;
    int                         max_live;       // the plan's largest row, in pages: the grid's x
    int                         heads;
    int                         page;
    const int*                  page_off;       // [rows + 1]: row b's workspace pages [page_off[b], page_off[b + 1])
    int64_t                     ws_pages;
    uint8_t*                    ws;             // E4M3 [ws_pages, 2, heads, page, head dim]
};

extern "C" cudaError_t scaleshift_prefill_gather_launch(ScaleShiftGatherArgs a, int head_dim, cudaStream_t stream);
