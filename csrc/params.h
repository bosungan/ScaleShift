// params.h: the decode kernels' parameter block, host and device.
//
// The runner (decode/runner.cu) fills it. The kernels take it as a `const __grid_constant__` parameter, so the four TMA maps
// stay in parameter space and every role addresses them there (&p.map_k).
#pragma once
#include <cstdint>
#include <cuda.h>

struct DecodeParams {
    const int*  block_tables;         // [batch][block_table_stride] page ids
    const int*  seq_lens;             // [batch] keys of each request; 0 writes exact zeros
    void*       out;                  // E4M3 [batch][qo_heads][head_dim]; heads past the group unwritten
    float       bmm1_scale;           // QK^T's softmax scale (trtllm-gen's name)
    float       bmm2_scale;           // the output scale, 1 / o_scale (trtllm-gen's name)
    int         num_qo_heads;         // query heads; a kv head's group = qo / kv
    int         num_kv_heads;         // the grid's y
    int         block_table_stride;   // page ids a request's block-table row spans
    void*       skv_ws;               // split-KV workspace: slots, then l and O partials
    alignas(128) CUtensorMap map_k, map_vt, map_scales, map_q;   // K data, V^T, merged K | V scales, the plain query
};
