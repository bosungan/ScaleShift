// bindings.cpp: scaleshift._C, the NVFP4 decode attention as torch ops (the cache writer and gather: cache/bindings.cpp).
//
// The decode reads the in-page cache the writer produces inside vLLM's page (kv_cache = (K data, V^T slot), kv_cache_sf =
// (K scales, key-major V scales): the four views of one layer), shaped as FlashInfer's trtllm_batch_decode_with_kv_cache. This
// file only checks the tensors and unpacks them; the runner (decode/runner.cu) encodes the TMA maps (checking the cache
// geometry, e.g. the V scales' offset), chooses the split and launches. No host read of a device tensor (the scales are
// numbers or CPU tensors), so a CUDA graph may capture the decode.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <climits>
#include <string>
#include <utility>

#include "runner.h"

namespace {

// A scale is a number or a one-element tensor (the trtllm-gen interface takes either); a CUDA tensor would be a host read.
double scale_of(py::object o) {
    return py::isinstance<at::Tensor>(o) ? o.cast<at::Tensor>().item<double>() : o.cast<double>();
}

}  // namespace

int64_t workspace_bytes(int64_t num_qo_heads, int64_t num_kv_heads, int64_t head_dim) {
    return (int64_t)scaleshift_decode_workspace_bytes((int)num_qo_heads, (int)num_kv_heads, (int)head_dim);
}

at::Tensor decode(at::Tensor query, std::pair<at::Tensor, at::Tensor> kv_cache, std::pair<at::Tensor, at::Tensor> kv_cache_sf,
                  at::Tensor workspace, at::Tensor block_tables, at::Tensor seq_lens, int64_t max_seq_len,
                  py::object bmm1_scale, py::object bmm2_scale, at::Tensor out, int64_t num_splits) {
    at::Tensor &k_data = kv_cache.first, &v_slot = kv_cache.second, &k_sf = kv_cache_sf.first, &v_sf = kv_cache_sf.second;
    for (const at::Tensor* t : {&query, &k_data, &v_slot, &k_sf, &v_sf, &workspace, &block_tables, &seq_lens, &out})
        TORCH_CHECK(t->is_cuda() && t->device() == query.device(), "decode: every tensor must be on the query's CUDA device");
    const c10::cuda::CUDAGuard guard(query.device());
    TORCH_CHECK(query.dim() == 3 && query.element_size() == 1 && query.is_contiguous(),
                "decode: query must be a contiguous E4M3 [batch, qo_heads, head_dim] tensor");
    const int64_t batch = query.size(0), qo_heads = query.size(1), hd = query.size(2);
    TORCH_CHECK(hd == 128 || hd == 256, "decode: head_dim must be 128 or 256; got ", hd);
    const int64_t row = hd / 2, blocks = hd / 16;   // a key's code bytes, its scale bytes
    TORCH_CHECK(k_data.dim() == 4, "decode: kv_cache must be (K data, V^T slot), two [pages, heads, page, ", row,
                "]-byte views");
    const int64_t pages = k_data.size(0), heads = k_data.size(1), page = k_data.size(2);
    for (const at::Tensor* t : {&k_data, &v_slot})
        TORCH_CHECK(t->dim() == 4 && t->element_size() == 1 && t->size(0) == pages && t->size(1) == heads
                    && t->size(2) == page && t->size(3) == row && t->stride(3) == 1 && t->stride(2) == row,
                    "decode: kv_cache must be (K data, V^T slot), two [pages, heads, page, ", row, "]-byte views with key "
                    "stride ", row, "; got sizes ", t->sizes(), ", strides ", t->strides());
    for (const at::Tensor* t : {&k_sf, &v_sf})
        TORCH_CHECK(t->dim() == 4 && t->element_size() == 1 && t->size(0) == pages && t->size(1) == heads
                    && t->size(2) == page && t->size(3) == blocks && t->stride(3) == 1 && t->stride(2) == blocks
                    && t->stride(1) == page * blocks,
                    "decode: kv_cache_sf must be (K scales, V scales), two [pages, heads, page, ", blocks, "]-byte views, "
                    "each (page, head) row contiguous; got sizes ", t->sizes(), ", strides ", t->strides());
    TORCH_CHECK(block_tables.scalar_type() == at::kInt && block_tables.dim() == 2 && block_tables.stride(1) == 1
                && block_tables.stride(0) >= block_tables.size(1) && block_tables.size(0) >= batch,
                "decode: block_tables must be an int32 [>= batch, width] tensor with unit column stride");
    TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.is_contiguous() && seq_lens.numel() >= batch,
                "decode: seq_lens must be a contiguous int32 tensor of >= batch entries");
    TORCH_CHECK(out.is_contiguous() && out.element_size() == 1 && out.sizes() == query.sizes(),
                "decode: out must be a contiguous E4M3 tensor of the query's shape");
    TORCH_CHECK(workspace.is_contiguous() && workspace.element_size() == 1,
                "decode: workspace must be a contiguous byte tensor");
    const int64_t need = workspace_bytes(qo_heads, heads, hd);
    TORCH_CHECK(need > 0 && workspace.numel() >= need, "decode: workspace must hold at least workspace_bytes() = ", need,
                " bytes (zeroed once); got ", workspace.numel());
    TORCH_CHECK(num_splits >= 0 && max_seq_len >= 0 && num_splits <= INT_MAX && max_seq_len <= INT_MAX,
                "decode: num_splits and max_seq_len must fit the runner's ints, >= 0");
    ScaleShiftDecodeArgs a{};
    a.query = query.data_ptr(); a.out = out.data_ptr();
    a.k_data = k_data.data_ptr(); a.v_slot = v_slot.data_ptr(); a.k_sf = k_sf.data_ptr(); a.v_sf = v_sf.data_ptr();
    a.k_head_stride = k_data.stride(1); a.k_page_stride = k_data.stride(0);
    a.v_head_stride = v_slot.stride(1); a.v_page_stride = v_slot.stride(0);
    a.sf_page_stride = k_sf.stride(0);
    TORCH_CHECK(v_sf.stride(0) == k_sf.stride(0), "decode: the K and V scale views must share one page stride");
    a.pages = pages; a.block_tables = block_tables.data_ptr<int>(); a.seq_lens = seq_lens.data_ptr<int>();
    a.workspace = workspace.data_ptr(); a.block_table_stride = (int)block_tables.stride(0);
    a.batch = (int)batch; a.qo_heads = (int)qo_heads; a.kv_heads = (int)heads; a.page = (int)page; a.head_dim = (int)hd;
    a.max_seq_len = (int)max_seq_len; a.num_splits = (int)num_splits;
    a.bmm1_scale = (float)scale_of(bmm1_scale); a.bmm2_scale = (float)scale_of(bmm2_scale);
    const char* error = nullptr;
    const int rc = scaleshift_decode_run(&a, at::cuda::getCurrentCUDAStream(), &error);
    TORCH_CHECK(rc == 0, "decode: ", error ? error : "launch failed", " (CUDA error ", rc, ")");
    return out;
}

// What a launch would run: (S, form, kernel name); the form's numbering is runner.h's.
py::tuple plan(int64_t head_dim, int64_t page, int64_t num_qo_heads, int64_t num_kv_heads, int64_t batch,
               int64_t max_seq_len, int64_t num_splits) {
    int splits = 0, form = 0;
    const char *name = nullptr, *error = nullptr;
    const int rc = scaleshift_decode_plan((int)head_dim, (int)page, (int)num_qo_heads, (int)num_kv_heads, (int)batch,
                                           (int)max_seq_len, (int)num_splits, &splits, &form, &name, &error);
    TORCH_CHECK(rc == 0, "plan: ", error ? error : "failed", " (CUDA error ", rc, ")");
    return py::make_tuple(splits, form, std::string(name));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("workspace_bytes", &workspace_bytes, "the split workspace size (bytes) of a shape",
          py::arg("num_qo_heads"), py::arg("num_kv_heads"), py::arg("head_dim") = 128);
    m.def("plan", &plan, "the runner's (S, form, kernel name) for a shape, without a launch",
          py::arg("head_dim"), py::arg("page"), py::arg("num_qo_heads"), py::arg("num_kv_heads"), py::arg("batch"),
          py::arg("max_seq_len"), py::arg("num_splits") = 0);
    m.def("decode", &decode, "the NVFP4 decode attention over the in-page cache; returns out",
          py::arg("query"), py::arg("kv_cache"), py::arg("kv_cache_sf"), py::arg("workspace"), py::arg("block_tables"),
          py::arg("seq_lens"), py::arg("max_seq_len"), py::arg("bmm1_scale"), py::arg("bmm2_scale"), py::arg("out"),
          py::arg("num_splits") = 0);
}
