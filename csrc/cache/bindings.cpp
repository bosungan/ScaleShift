// cache/bindings.cpp: scaleshift._cache -- the cache writer and the prefill gather as torch ops (kv_writer.cu,
// prefill_gather.cu). Its own extension, built without the decode's -ftz / -prec-div=false (setup.py): the writer's
// bytes are a bitwise contract with vLLM's NVFP4 writer.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "kv_writer.h"

namespace {

// vLLM's four views of one layer, checked; vt_slot: v_data is the in-page V^T slot (head stride one V^T unit).
ScaleShiftKvViews views_of(const at::Tensor& k_data, const at::Tensor& v_data, const at::Tensor& k_sf,
                            const at::Tensor& v_sf, int64_t head_dim, bool vt_slot, const char* who) {
    TORCH_CHECK(head_dim == 128 || head_dim == 256, who, ": head dim ", head_dim, " (head dim 128 / 256)");
    const int64_t token_bytes = head_dim / 2, blocks = head_dim / 16;
    for (const at::Tensor* t : {&k_data, &v_data})
        TORCH_CHECK(t->is_cuda() && t->dim() == 4 && t->element_size() == 1 && t->size(3) == token_bytes
                    && t->stride(3) == 1 && t->stride(2) == token_bytes,
                    who, ": codes must be a [pages, heads, page, ", token_bytes, "]-byte device view with key "
                    "stride ", token_bytes, " (HND); got sizes ", t->sizes(), ", strides ", t->strides());
    for (const at::Tensor* t : {&k_sf, &v_sf})
        TORCH_CHECK(t->is_cuda() && t->dim() == 4 && t->element_size() == 1 && t->size(3) == blocks
                    && t->stride(3) == 1 && t->stride(2) == blocks && t->stride(1) == t->size(2) * blocks,
                    who, ": scales must be a [pages, heads, page, ", blocks, "]-byte device view, each "
                    "(page, head) row contiguous; got sizes ", t->sizes(), ", strides ", t->strides());
    const int64_t page = k_data.size(2);
    TORCH_CHECK(page == 16 || page == 32 || page == 64, who, ": page ", page, " (pages 16 / 32 / 64)");
    TORCH_CHECK(k_data.sizes() == v_data.sizes() && k_data.strides() == v_data.strides() && k_sf.sizes() == v_sf.sizes()
                && k_sf.strides() == v_sf.strides() && k_sf.sizes().slice(0, 3) == k_data.sizes().slice(0, 3),
                who, ": K and V views must share one geometry (vLLM's [K_data | K_sf | V_data | V_sf] page)");
    TORCH_CHECK(!vt_slot || v_data.stride(1) == token_bytes * page,
                who, ": the V slot's head stride must be one V^T unit, ", token_bytes * page, " B; got ",
                v_data.stride(1));
    return {static_cast<uint8_t*>(k_data.data_ptr()), static_cast<uint8_t*>(v_data.data_ptr()),
            static_cast<uint8_t*>(k_sf.data_ptr()), static_cast<uint8_t*>(v_sf.data_ptr()),
            k_data.stride(0), k_data.stride(1), k_sf.stride(0), k_sf.stride(1)};
}

}  // namespace

// The step's new tokens into the standard cache, or (inpage) into the decode's layout (kv_writer.cu). On the current
// stream, no host read of a device tensor: CUDA-graph capturable (vLLM captures do_kv_cache_update in its FULL graphs).
void write_kv(at::Tensor key, at::Tensor value, at::Tensor slot_mapping, at::Tensor k_scale, at::Tensor v_scale,
              at::Tensor k_data, at::Tensor v_data, at::Tensor k_sf, at::Tensor v_sf, bool inpage) {
    const char* who = inpage ? "scaleshift.write_kv (in-page)" : "scaleshift.write_kv";
    ScaleShiftKvWriteArgs a{};
    TORCH_CHECK(key.is_cuda() && value.is_cuda() && key.scalar_type() == value.scalar_type()
                && (key.scalar_type() == at::kBFloat16 || key.scalar_type() == at::kHalf),
                who, ": key / value must be bf16 or fp16 device tensors of one dtype");
    TORCH_CHECK(key.dim() == 3, who, ": key must be [tokens, heads, head dim]; got sizes ", key.sizes());
    const int64_t head_dim = key.size(2);
    a.cache = views_of(k_data, v_data, k_sf, v_sf, head_dim, inpage, who);
    TORCH_CHECK(value.dim() == 3 && value.size(2) == head_dim && key.stride(2) == 1 && value.stride(2) == 1
                && key.stride(1) == head_dim && value.stride(1) == head_dim,
                who, ": key / value must be [tokens, heads, ", head_dim, "] with dense heads; got sizes ", key.sizes(),
                " / ", value.sizes());
    TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.scalar_type() == at::kLong && slot_mapping.is_contiguous(),
                who, ": slot_mapping must be a contiguous int64 device tensor");
    TORCH_CHECK(k_scale.is_cuda() && v_scale.is_cuda() && k_scale.scalar_type() == at::kFloat
                && v_scale.scalar_type() == at::kFloat && k_scale.numel() >= 1 && v_scale.numel() >= 1,
                who, ": k_scale / v_scale must be float32 device scalars (the layer's _k_scale / _v_scale)");
    const int64_t heads = k_data.size(1);
    TORCH_CHECK(heads >= 1 && heads <= kWriterMaxHeads && key.size(1) == heads && value.size(1) == heads,
                who, ": ", heads, " kv heads (1..", kWriterMaxHeads, "), key / value heads ", key.size(1), " / ",
                value.size(1));
    TORCH_CHECK(key.size(0) >= slot_mapping.size(0) && value.size(0) >= slot_mapping.size(0),
                who, ": fewer key / value rows than slot_mapping entries");
    a.key = key.data_ptr();
    a.value = value.data_ptr();
    a.key_stride = key.stride(0);
    a.value_stride = value.stride(0);
    a.slot_mapping = slot_mapping.data_ptr<int64_t>();
    a.k_scale = k_scale.data_ptr<float>();
    a.v_scale = v_scale.data_ptr<float>();
    a.num_tokens = static_cast<int>(slot_mapping.size(0));
    a.heads = static_cast<int>(heads);
    a.page = static_cast<int>(k_data.size(2));
    a.inpage = inpage;
    const c10::cuda::CUDAGuard guard(key.device());
    const cudaError_t e = scaleshift_kv_write_launch(a, static_cast<int>(head_dim),
                                                      key.scalar_type() == at::kBFloat16,
                                                      at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(e == cudaSuccess, who, ": launch failed: ", cudaGetErrorString(e));
}

// The in-page prefill gather (prefill_gather.cu describes the plan and the workspace); current stream, no host read.
void gather(at::Tensor k_data, at::Tensor v_slot, at::Tensor k_sf, at::Tensor v_sf, at::Tensor block_tables,
            at::Tensor seq_lens, at::Tensor page_off, int64_t max_live, at::Tensor ws) {
    const char* who = "scaleshift.gather";
    ScaleShiftGatherArgs a{};
    TORCH_CHECK(k_data.dim() == 4, who, ": k_data must be [pages, heads, page, head dim / 2]; got sizes ",
                k_data.sizes());
    const int64_t head_dim = 2 * k_data.size(3);
    a.cache = views_of(k_data, v_slot, k_sf, v_sf, head_dim, true, who);
    const int64_t heads = k_data.size(1), page = k_data.size(2);
    TORCH_CHECK(block_tables.is_cuda() && block_tables.scalar_type() == at::kInt && block_tables.dim() == 2
                && block_tables.stride(1) == 1 && block_tables.size(1) >= max_live && max_live >= 1,
                who, ": block_tables must be an int32 [rows, >= max_live (", max_live, ")] device tensor with unit "
                "column stride; got sizes ", block_tables.sizes());
    const int64_t rows = block_tables.size(0);
    TORCH_CHECK(seq_lens.is_cuda() && seq_lens.scalar_type() == at::kInt && seq_lens.is_contiguous()
                && seq_lens.numel() == rows,
                who, ": seq_lens must be a contiguous int32 [rows] device tensor");
    TORCH_CHECK(page_off.is_cuda() && page_off.scalar_type() == at::kInt && page_off.is_contiguous()
                && page_off.numel() == rows + 1,
                who, ": page_off must be the plan's contiguous int32 [rows + 1] device tensor");
    TORCH_CHECK(ws.is_cuda() && ws.is_contiguous() && ws.element_size() == 1 && ws.dim() == 5 && ws.size(0) >= 1
                && ws.size(1) == 2 && ws.size(2) == heads && ws.size(3) == page && ws.size(4) == head_dim,
                who, ": ws must be the plan's contiguous E4M3 [pages, 2, heads, page, ", head_dim, "] "
                "workspace; got sizes ", ws.sizes());
    a.block_tables = block_tables.data_ptr<int>();
    a.bt_stride = block_tables.stride(0);
    a.seq_lens = seq_lens.data_ptr<int>();
    a.rows = static_cast<int>(rows);
    a.max_live = static_cast<int>(max_live);
    a.heads = static_cast<int>(heads);
    a.page = static_cast<int>(page);
    a.page_off = page_off.data_ptr<int>();
    a.ws_pages = ws.size(0);
    a.ws = static_cast<uint8_t*>(ws.data_ptr());
    const c10::cuda::CUDAGuard guard(k_data.device());
    const cudaError_t e = scaleshift_prefill_gather_launch(a, static_cast<int>(head_dim),
                                                            at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(e == cudaSuccess, who, ": launch failed: ", cudaGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("write_kv", &write_kv, "the writer: vLLM's standard NVFP4 cache, or (inpage) its page in the decode's layout",
          py::arg("key"), py::arg("value"), py::arg("slot_mapping"), py::arg("k_scale"), py::arg("v_scale"),
          py::arg("k_data"), py::arg("v_data"), py::arg("k_sf"), py::arg("v_sf"), py::arg("inpage"));
    m.def("gather", &gather, "the in-page prefill gather: the rows' live pages -> an E4M3 workspace",
          py::arg("k_data"), py::arg("v_slot"), py::arg("k_sf"), py::arg("v_sf"), py::arg("block_tables"),
          py::arg("seq_lens"), py::arg("page_off"), py::arg("max_live"), py::arg("ws"));
}
