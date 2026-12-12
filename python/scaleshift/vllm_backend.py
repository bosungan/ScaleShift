"""scaleshift's attention backend for vLLM 0.31: `--attention-backend SCALESHIFT --kv-cache-dtype nvfp4`.

It is vLLM's FlashInfer backend over the in-page cache: vLLM's own NVFP4 page, its V half in the decode's layout, written
by scaleshift.write_kv(inpage=True). Decode rows run scaleshift.decode (under vLLM's FULL CUDA graphs). Prefill rows,
chunked prefill and prefix hits included, are dequantized by scaleshift.gather into an E4M3 workspace that trtllm-gen's
FP8-KV context kernel reads: its NVFP4 context kernel would read the V half as vLLM's. The cache spec, the metadata, the
FP8 query and the FP8 output buffer are FlashInfer's.

register() is the `vllm.general_plugins` entry point. vLLM's backend enum has one out-of-tree slot, CUSTOM, and SCALESHIFT
is installed as an alias of it. Supported: pages 16 / 32 / 64, query groups up to 16, head dim 128 or 256. Refused at init:
KV dtypes other than nvfp4, other head dims, sliding windows, sinks, ALiBi, soft-capping, KV sharing, speculative decoding
and KV connectors. The prefill workspace is allocated per step, outside vLLM's memory accounting.
"""
import torch

from vllm.utils.torch_utils import PIN_MEMORY, canonicalize_singleton_dim_strides, nvfp4_split_data_scale
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends import flashinfer as fi
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

import scaleshift

NAME = "SCALESHIFT"
AttentionBackendEnum._member_map_.setdefault(NAME, AttentionBackendEnum.CUSTOM)   # vLLM maps get_name() back through it
_WORKSPACES = {}   # (device, qo heads, kv heads, head dim) -> the decode's split workspace, shared by every layer


def register():
    register_backend(AttentionBackendEnum.CUSTOM, __name__ + ".Backend")


def _refuse(what):
    raise NotImplementedError("scaleshift's vLLM backend does not serve " + what)


def gather_plan(seq_lens_cpu, page, device):
    """The prefill rows' gather plan, from their host lengths. Workspace page 0 is one shared zero page (vLLM's null-block
    convention); row b's live_b = ceil(seq_b / page) pages follow at [page_off[b], page_off[b + 1]), page_off[0] = 1. The
    context kernel's table maps row b's column i < live_b to page_off[b] + i and every other column to page 0; its width is
    the longest row rounded up to 512 keys, so a kernel that loads whole KV tiles reads live pages or zeros."""
    seq = [int(s) for s in seq_lens_cpu.tolist()]
    tile = 512 // page
    live = [(s + page - 1) // page for s in seq]
    off = [1]
    for n in live:
        off.append(off[-1] + n)
    table = torch.zeros((len(seq), max(tile, -(-max(live + [1]) // tile) * tile)), dtype=torch.int32)
    for b, n in enumerate(live):
        table[b, :n] = torch.arange(off[b], off[b] + n, dtype=torch.int32)
    pin = PIN_MEMORY and torch.device(device).type == "cuda"   # a pinned host copy goes without a sync
    to_dev = (lambda t: t.pin_memory().to(device, non_blocking=True)) if pin else (lambda t: t.to(device))
    return dict(pages=off[-1], max_live=max(live + [1]), table=to_dev(table),
                page_off=to_dev(torch.tensor(off, dtype=torch.int32)))


def _views(kv_cache, num_kv_heads):
    """vLLM's four views of one layer's NVFP4 cache, as FlashInferImpl.forward builds them: K data, V^T slot, K scales,
    V scales."""
    k_cache, v_cache = kv_cache.split(num_kv_heads, dim=1)
    kd, ks = nvfp4_split_data_scale(canonicalize_singleton_dim_strides(k_cache))
    vd, vs = nvfp4_split_data_scale(canonicalize_singleton_dim_strides(v_cache))
    return kd, vd, ks, vs


class MetadataBuilder(fi.FlashInferMetadataBuilder):
    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE   # FULL graphs for single-token decode batches only

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if vllm_config.speculative_config or vllm_config.kv_transfer_config:
            _refuse("speculative decoding or KV connectors")
        # one eager decode before each capture, so the runner's per-kernel set-up calls run outside the graph
        cc = vllm_config.compilation_config
        cc.cudagraph_num_of_warmups = max(cc.cudagraph_num_of_warmups, 1)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        md = super().build(common_prefix_len, common_attn_metadata, fast_build)
        md.gather_plan = None
        if md.num_prefills > 0:   # the prefill rows follow the decode rows
            n0, n1 = md.num_decodes, md.num_decodes + md.num_prefills
            ub = common_attn_metadata.seq_lens_cpu_upper_bound
            seq = ub[n0:n1] if ub is not None else common_attn_metadata.seq_lens[n0:n1].cpu()
            md.gather_plan = gather_plan(seq, self.page_size, common_attn_metadata.seq_lens.device)
        return md


class Impl(fi.FlashInferImpl):
    supports_dcp = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not (self.cache_dtype == "nvfp4" and self.head_size in (128, 256) and self.num_queries_per_kv <= 16
                and self.window_left == -1 and self._sinks_source is None and self.alibi_slopes is None
                and not self.logits_soft_cap and self.kv_sharing_target_layer_name is None):
            _refuse("this layer (kv %s, head dim %d, query group %d; or a sliding window, sinks, ALiBi, soft-capping, "
                    "KV sharing)" % (self.cache_dtype, self.head_size, self.num_queries_per_kv))
        key = (torch.cuda.current_device(), self.num_heads, self.num_kv_heads, self.head_size)
        if key not in _WORKSPACES:
            _WORKSPACES[key] = scaleshift.workspace(self.num_heads, self.num_kv_heads, self.head_size)
        self._decode_ws = _WORKSPACES[key]

    def fused_output_quant_supported(self, quant_key):
        return False   # the output stays FP8 and is copied into the model dtype

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        kd, vd, ks, vs = _views(kv_cache, self.num_kv_heads)
        scaleshift.write_kv(key, value, slot_mapping, layer._k_scale, layer._v_scale, kd, vd, ks, vs, inpage=True)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None,
                output_block_scale=None):
        if attn_metadata is None:   # the profiling run
            return output.fill_(0)
        if self.bmm1_scale is None:
            self.bmm1_scale = self.scale * layer._q_scale_float * layer._k_scale_float
            self.bmm2_scale = layer._v_scale_float
        n_dec, n_pre = attn_metadata.num_decode_tokens, attn_metadata.num_prefill_tokens
        kd, vd, ks, vs = _views(kv_cache, self.num_kv_heads)

        # prefill rows: their live pages into an E4M3 workspace, then trtllm-gen's FP8-KV context kernel over it
        if n_pre > 0:
            p, plan = attn_metadata.prefill, attn_metadata.gather_plan
            q = self.maybe_quant_query(query[n_dec:n_dec + n_pre], attn_metadata.q_data_type_prefill, layer._q_scale)
            q = canonicalize_singleton_dim_strides(q.contiguous())
            ws = torch.empty((plan["pages"], 2, kd.shape[1], kd.shape[2], self.head_size), dtype=torch.float8_e4m3fn,
                             device=q.device)
            scaleshift.gather(kd, vd, ks, vs, p.block_tables, p.seq_lens, plan["page_off"], plan["max_live"], ws)
            out = self._nvfp4_fp8_out[:n_pre]
            fi.trtllm_batch_context_with_kv_cache(
                query=q, kv_cache=(ws[:, 0], ws[:, 1]), workspace_buffer=fi._get_trtllm_workspace_buffer(),
                block_tables=plan["table"], seq_lens=p.seq_lens, max_q_len=p.max_q_len, max_kv_len=p.max_seq_len,
                bmm1_scale=self.bmm1_scale, bmm2_scale=self.bmm2_scale, batch_size=attn_metadata.num_prefills,
                cum_seq_lens_q=p.cum_seq_lens_q, cum_seq_lens_kv=p.cum_seq_lens_kv, window_left=-1, sinks=None,
                o_sf_scale=None, out=out, kv_cache_sf=None)
            output[n_dec:n_dec + n_pre].copy_(out)

        # decode rows (under a CUDA graph the padded ones too: their seq_len is 0 and they get zeros)
        if n_dec > 0:
            d = attn_metadata.decode
            q = self.maybe_quant_query(query[:n_dec], attn_metadata.q_data_type_decode, layer._q_scale)
            q = canonicalize_singleton_dim_strides(q.contiguous())
            out = self._nvfp4_fp8_out[:n_dec]
            scaleshift.decode(q, (kd, vd), (ks, vs), self._decode_ws, d.block_tables, d.seq_lens, d.max_seq_len,
                               self.bmm1_scale, self.bmm2_scale, out)
            output[:n_dec].copy_(out)
        return output


class Backend(fi.FlashInferBackend):
    supported_kv_cache_dtypes = ["nvfp4"]

    @staticmethod
    def get_name():
        return NAME

    @staticmethod
    def get_impl_cls():
        return Impl

    @staticmethod
    def get_builder_cls():
        return MetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [16, 32, 64]
