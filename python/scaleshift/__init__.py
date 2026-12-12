"""scaleshift: NVFP4 KV-cache decode attention for Blackwell datacenter GPUs, with its cache writer and prefill gather.

    import scaleshift
    ws = scaleshift.workspace(num_qo_heads=32, num_kv_heads=8)
    scaleshift.write_kv(key, value, slot_mapping, k_scale, v_scale, k_data, v_slot, k_sf, v_sf, inpage=True)
    scaleshift.decode(query, (k_data, v_slot), (k_sf, v_sf), ws, block_tables, seq_lens, max_seq_len, bmm1, bmm2, out)

The cache is vLLM's NVFP4 page, [K data | K scales | V | V scales] per page, with the V half in the decode's layout (V^T units and
key-major scales): `write_kv(..., inpage=True)` writes it, `decode` reads it. Supported: sm_100a and sm_103a; query-group size
(qo heads / kv heads) 1..16; head dim 128 or 256; page size 16, 32 or 64. Everything else is refused with an error naming the
violated requirement.
"""
import importlib.metadata

import torch  # noqa: F401  (loads the libraries the extension links against)

from . import _C, _cache

__version__ = importlib.metadata.version("scaleshift")   # setup.py's, the one place it is set
__all__ = ["decode", "plan", "workspace", "workspace_bytes", "write_kv", "gather", "FORMS"]

FORMS = ("persistent", "gmem", "cluster")   # the forms plan() reports


def workspace_bytes(num_qo_heads, num_kv_heads, head_dim=128):
    """Bytes of the split workspace for a shape; 0 if no kernel serves it. Every shape's launches may share one buffer."""
    return _C.workspace_bytes(num_qo_heads, num_kv_heads, head_dim)


def workspace(num_qo_heads, num_kv_heads, head_dim=128, device="cuda"):
    """The split workspace of a shape: a zeroed uint8 tensor of `workspace_bytes`. Zero it ONCE: the kernels leave it zeroed
    after every launch (their slots and counters reset themselves), so it is reused as is, also under CUDA graph replay."""
    return torch.zeros(workspace_bytes(num_qo_heads, num_kv_heads, head_dim), dtype=torch.uint8, device=device)


def plan(head_dim, page, num_qo_heads, num_kv_heads, batch, max_seq_len, num_splits=0):
    """What `decode` would run, without launching: (S, form, kernel name). S = the split count (`num_splits` if > 0, else the
    rule trtllm-gen's runner uses: min(ceil(max_seq_len / 256), SMs / (kv_heads x batch)), trimmed to the longest request);
    form = FORMS[i], 'cluster' being the candidate (the launch falls back to 'gmem' if one wave of clusters cannot hold the
    grid)."""
    s, form, name = _C.plan(head_dim, page, num_qo_heads, num_kv_heads, batch, max_seq_len, num_splits)
    return s, FORMS[form], name


def decode(query, kv_cache, kv_cache_sf, workspace, block_tables, seq_lens, max_seq_len, bmm1_scale, bmm2_scale, out,
           num_splits=0):
    """Decode attention of one layer over the in-page NVFP4 cache; writes and returns `out`.

    query         float8_e4m3fn [batch, qo_heads, head_dim], contiguous, 16-B aligned
    kv_cache      (K data, V^T slot): two uint8-compatible [pages, kv_heads, page, head_dim / 2] views of the page, key stride
                  head_dim / 2; the V slot's head stride is one V^T unit (page x head_dim / 2 bytes)
    kv_cache_sf   (K scales, V scales): two [pages, kv_heads, page, head_dim / 16] byte views, each (page, head) row
                  contiguous, the V scales exactly half a page stride above the K scales
    workspace     `workspace(...)`: zeroed once, self-resetting
    block_tables  int32 [>= batch, width], unit column stride (padded rows allowed): page ids; seq_lens int32 [>= batch]; max_seq_len the longest request
    bmm1_scale    scale of QK^T before the softmax (e.g. head_dim ** -0.5 x the query and K checkpoint scales); bmm2_scale the
                  output scale (V checkpoint scale / output scale)
    out           float8_e4m3fn, the query's shape; requests of length 0 write zeros
    num_splits    0: the runner chooses S (see `plan`); > 0: S verbatim

    Enqueued on the current stream, with no host read of a device tensor. CUDA-graph replay is verified bitwise against eager
    launches at head dims 128 and 256. Rows past a request's length are never read."""
    return _C.decode(query, kv_cache, kv_cache_sf, workspace, block_tables, seq_lens, max_seq_len, bmm1_scale, bmm2_scale,
                     out, num_splits)


def write_kv(key, value, slot_mapping, k_scale, v_scale, k_data, v_data, k_sf, v_sf, inpage=False):
    """Writes the step's tokens into the cache (head dim 128 or 256, pages 16 / 32 / 64, <= 32 kv heads).

    key, value    bfloat16 or float16 [tokens, kv_heads, head_dim], dense heads
    slot_mapping  int64 [tokens]: page id x page size + offset; -1 skips a token
    k_scale, v_scale  float32 device scalars, the layer's checkpoint scales
    k_data, v_data, k_sf, v_sf  the four views of a vLLM page ([pages, kv_heads, page, head_dim / 2] codes and
                  [.., head_dim / 16] scales)
    inpage        False: vLLM's standard NVFP4 cache, byte for byte what vLLM writes (what trtllm-gen reads); True: the K half
                  standard and the V half in the decode's layout (`v_data` is then the V^T slot, `v_sf` the key-major scales)
    CUDA-graph capturable. Built without fast math: the bytes are a contract with vLLM's own writer."""
    return _cache.write_kv(key, value, slot_mapping, k_scale, v_scale, k_data, v_data, k_sf, v_sf, inpage)


def gather(k_data, v_slot, k_sf, v_sf, block_tables, seq_lens, page_off, max_live, ws):
    """The in-page prefill gather (head dim 128 or 256): the prefill rows' live pages, dequantized into an E4M3 workspace `ws`
    that an FP8-KV context kernel reads (trtllm-gen's NVFP4 context kernel cannot read the in-page V half).

    It needs a gather plan, which the caller builds from the rows' host-side lengths (scaleshift does not build it):
    live_b = ceil(seq_len_b / page) pages for row b;
    page_off      int32 [rows + 1] device tensor: page_off[0] = 1, page_off[b + 1] = page_off[b] + live_b; row b's pages go to
                  ws pages [page_off[b], page_off[b + 1]), and ws page 0 is a shared zero page
    max_live      the largest live_b (at least 1)
    block_tables  int32 [rows, >= max_live] device tensor, unit column stride; seq_lens int32 [rows] device tensor
    ws            one byte an element [page_off[rows], 2, kv_heads, page, head_dim], written as E4M3 (K and V token-major)
    The context kernel then takes a block table that maps row b's column i < live_b to page_off[b] + i and every other column
    to page 0. A row whose device seq_len needs more pages than the plan gave it traps the launch."""
    return _cache.gather(k_data, v_slot, k_sf, v_sf, block_tables, seq_lens, page_off, max_live, ws)
