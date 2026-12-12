# Implementation details

## Kernels and launch

<!-- FIG: split_forms -->

ScaleShift is one kernel template, specialized at compile time by the query-group tile (8 / 16), head dim (128 / 256),
page (16 / 32 / 64) and launch form: 36 kernels named `Q{g}H{hd}P{p}_{form}`. The runner picks one per launch.

By default each (kv head, request) gets one CTA: grid (1, kv heads, batch). At small batch this leaves SMs idle, so the
tokens are split across S CTAs on grid.x, with S chosen by trtllm-gen's launcher rule (`TllmGenFmhaKernel` in
TensorRT-LLM and FlashInfer):

```
S = min(⌈max_seq_len / 256⌉, max(1, SMs / (kv heads × batch)))
```

S picks the form:

- `Persistent` (S = 1): one CTA per item; running CTAs take over the items of unlaunched ones (CLC)
- `MultiCtasKv` (S ≥ 2): splits exchange the fixed max and their partials through global memory
- `MultiCtasKvCga` (S ≤ its cluster cap, ≤ 16): the same through DSMEM in a cluster if one wave fits

## Warp roles

<p align="center"><img src="../assets/warp_roles.png" alt="Warp roles of one CTA and what each hands to the next for one KV tile" width="800"></p>

One CTA serves one work item at a time: one KV head of one request, with all of its query heads, over either the whole
sequence or one split's chunk of it. Its 12 warps specialize, and each role hands its tile to the next through mbarrier
rings in shared memory (`Rings` in `kernel.cuh`; some rings are full-only).

- **Softmax** (warps 0–7, WG 0 and WG 1): scores, the fixed max, P, the flavors, and `out`
- **MMA issuer** (warp 8): loads the query; issues QKᵀ a few tiles ahead of PV
- **Page feeder** (warp 9): copies the item's page ids from `block_tables` into a page ring
- **Sequencer** (warp 10): posts work items; claims the items of unlaunched CTAs (persistent form)
- **TMA producer** (warp 11): loads K, Vᵀ and their scales into SMEM rings

## Page layout

The kernel expects each KV-cache page in HBM in this layout: vLLM's NVFP4 page with its V half stored transposed (Vᵀ).
Current Blackwell datacenter GPUs (B200, B300) take E2M1 MMA operands only in K-major form, and PV reduces over tokens,
so V can feed the MMA directly only if it is already stored transposed in HBM.

<p align="center"><img src="../assets/page_layout.png" alt="One NVFP4 page of one layer: K data, K scales, Vᵀ data and V scales, each holding every kv head's unit; head 0's units drawn at head dim 128, page 32, with arrows showing the address order" width="800"></p>

Drawn at head dim 128 and page 32; pages 16 and 64 change the number of 16-token Vᵀ slabs.

One page of one layer, as row-major element shapes (H = kv heads):

```
[ K data: [H][page][hd] | K scales: [H][page][hd/16] | Vᵀ: [H][page/16][hd][16] | V scales: [H][page][hd/16] ]
```

| Region | dtype | Shape per head (row-major) | Bytes per head |
|---|---|---|---|
| K data | E2M1 | `[page][hd]` | page × hd / 2 |
| K scales | E4M3 | `[page][hd/16]` | page × hd / 16 |
| Vᵀ data | E2M1 | `[page/16][hd][16]` (16-token slab, dim, token) | page × hd / 2 |
| V scales | E4M3 | `[page][hd/16]` | page × hd / 16 |

E2M1 codes are packed two per byte.

## Dataflow

One KV tile (128 tokens, i.e. 128 / page pages) through the kernel, from QKᵀ to the output, mapping each step of the
math onto its SMEM / TMEM layout.

<p align="center"><img src="../assets/overview.png" alt="Overview of one KV tile: QKᵀ, QK post-scaling, P range scaling and PV pre-scaling, with the SMEM / TMEM / register stages" width="800"></p>

This is the overview of the chapters below. (a) follows one tile through SMEM, TMEM and registers: ① applies the K
scales to the QKᵀ partials (chapter 2), ② raises s_P (chapter 3) and ③ folds the V scales into P (chapter 4). (b) and
(c) show the MMAs behind the post- and pre-scaling: QKᵀ with its per-block partials (chapter 1) and the block-scaled PV
over the flavors (chapter 5).

Figures and numbers below assume an 8-row query tile (group ≤ 8) and head dim 128 (see Other shapes).

### 1. QKᵀ: operands in SMEM

<p align="center"><img src="../assets/qk_operands.png" alt="QK operands in SMEM: (a) a K row's 64 B of E2M1 codes land as 128 B, each 16-dim block's 8 B followed by an 8-B pad, SW128, one core matrix = 8 tokens x 16 B; (b) the query image Q-hat = even | zero | odd blocks, so MMA 0 reads [Q0 0; 0 Q1] and yields block 0's and block 1's partials separately" width="800"></p>

The MMA issuer computes K·Q̂ᵀ with `kind::f8f6f4`: A = the raw E2M1 K tile, B = Q̂, the E4M3 query image loaded once per
item; M = 128 tokens, N = 2 × rows, K = 32 dims. Q̂ pairs each 16-dim block with zeros, so one MMA writes two blocks'
partials to separate columns. Panel (b) of the overview above draws this MMA.

- **Q̂**: E4M3, K-major, no swizzle; [even | zero | odd] regions of 8-row × 16-dim core matrices; zero region cleared
  once per launch
- **K**: E2M1 via TMA 16U4_ALIGN16B (8-B pad per block, unwritten and ignored by the MMA); SWIZZLE_128B, since a token's
  8 blocks are contiguous

### 2. Post-scaling: from TMEM to scores

<p align="center"><img src="../assets/tmem_partials.png" alt="QK partials in TMEM: 128 lanes = tokens, columns = (16-dim block, query row) written by MMA 0..3; warp w (and w+4 of the other warpgroup) owns lanes 32(w mod 4)..+31; thread t loads its token's row with tcgen05.ld and sums s_K[b] x S_b[row] into 8 scores" width="800"></p>

After QKᵀ, TMEM holds the tile's partials in f32: lane = token, one column per (16-dim block, query row). A warp reaches
only its own quarter of the 128 lanes, so thread t of a softmax warpgroup reads lane t: one token, all rows.

- The two warpgroups take alternate tiles; each starts on the sink or the recent tile
- `tcgen05.ld` (32x32b) reads a few blocks per load
- K scales: each thread loads its token's bytes from the tile's scale slot (K and V planes per page)

### 3. P range scaling

<p align="center"><img src="../assets/p_range.png" alt="P range scaling: (a) moving the max shifts every token down and underflows small ones; (b) moving the scale raises P's representable range by s_P = 2^r instead, so no token moves" width="800"></p>

Softmax usually tracks a running maximum and rescales l and O whenever it grows. ScaleShift fixes the maximum once per
item instead, so a later token can give P > 1 and overflow FP8. Rather than moving the maximum, the kernel moves P's
range by a power-of-two scale s_P = 2ʳ, which the PV MMA multiplies back (Move the Scale, Not the Max).

<p align="center"><img src="../assets/p_check.png" alt="P range check per tile: a warp votes on any x = log2(P / 2^r) > 9.585; no (common): P goes to the E5M2 flavors and PV; yes: rows with x_max > 9.585 raise r by ceil(x_max), P and l scale by 2^-d, s_P = 2^r is copied to TMEM as SFB; r + d > 64 clamps instead; at the item's end l x 2^r and out = O / l" width="800"></p>

- **Fixed max**: once per item, over the sink and recent tiles
- **Check**: each tile, a warp votes on whether any log₂(P / 2ʳ) exceeds 9.585, E5M2's limit once the V scale (≤ 74.67)
  is folded in; usually none does, and P goes straight to the flavors
- **Raise**: each such row gets r += d = ⌈x_max⌉ (r ≤ 64, one r per warp and row), and its P and l shift by 2⁻ᵈ
- **Restore**: PV's block scale s_P = 2ʳ multiplies P back; l is multiplied back at the item's end

### 4. PV pre-scaling: flavors

<p align="center"><img src="../assets/flavors.png" alt="Flavors: token t's P/2^r (8 rows) times its V scales s_V[b] gives an 8 x 8 E5M2 grid, flattened flavor by flavor into 64 bytes and written by thread t as four 16-B rows of the MN-major flavor slot (core matrix = 8 tokens x 16 B); address order: each 8-token × 16-B core matrix is 128 contiguous B, then the next 16-B column block of the same 8 tokens, then the next 8 tokens" width="800"></p>

The PV MMA's scale input holds only powers of two, so the E4M3 V scales cannot ride in it; the softmax folds them into P
instead. For each 16-dim block b, flavor b of a token is P / 2ʳ × s_V[b], rounded to E5M2; the PV MMA multiplies 2ʳ
back, so dims of block b get Σ P × s_V[b] × v.

- Each 128-dim chunk has its own 8 flavors: N = 8 × rows columns
- Column n holds flavor ⌊n / rows⌋ of query row n mod rows

### 5. PV and output

<p align="center"><img src="../assets/pv_output.png" alt="PV: V^T (A, E2M1, K-major) times the flavors (B, E5M2, MN-major) with kind::mxf8f6f4.block_scale, SFB = s_P = 2^r per warp and row; O in TMEM (lane = dim) keeps the block diagonal, dim block b from flavor b; WG 0 writes out = E4M3(O x bmm2_scale / l)" width="800"></p>

The hardware takes E2M1 only K-major, so Vᵀ, stored transposed in HBM, feeds PV directly: TMA (16U4, no swizzle) lands 8
dims × 16 tokens as one 128-B core matrix. The issuer runs `kind::mxf8f6f4.block_scale` per 32 tokens (one softmax warp)
and 128-dim chunk, SFA = 1.0, SFB = s_P = 2ʳ (one UE8M0 byte per warp and row). Panel (c) of the overview above draws
this MMA.

- O accumulates Σ P × s_V × v in f32; the item's first tile overwrites it
- Epilogue: WG 0's 4 warps cover the 128 lanes; the E4M3 conversion saturates
- Splits: the f32 partials of O and l first merge by a plain sum in split order

## Other shapes

Head dim 256 runs as two 128-dim chunks: each chunk is a separate K load per page and four of the tile's eight QK MMAs,
and has its own eight flavors, its own PV MMAs (M = 128 dims) and its own O columns. The 16-row tile (9–16 query heads
per KV head) doubles the rows: two 8-row cores per Q̂ region, QK N = 32, PV N = 128. Everything in TMEM, i.e. O, a ring
of QK-partial slots and the PV scale bytes, must fit its 512 columns.

| Shape | Dim chunks | QK N | PV N | O columns | QK partials per tile | TMEM columns used (of 512) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Q8H128 | 1 | 16 | 64 | 64 | 64 | 388 |
| Q8H256 | 2 | 16 | 64 per chunk | 128 | 128 | 420 |
| Q16H128 | 1 | 32 | 128 | 128 | 128 | 452 |
| Q16H256 | 2 | 32 | 128 per chunk | 256 | 256, in 4 pieces | 484 |

- The map is checked at compile time (`kEnd <= 512` in `tmem.cuh`); Q8H256 and Q16H128 keep one tile of partials per
  warpgroup where Q8H128 keeps two
- Q16H256: O and one tile's partials would take all 512 columns, so each tile's QKᵀ partials pass through TMEM in 4
  pieces of 64 columns

## Numerical contract

- `bmm1_scale` = softmax scale × q scale × k scale; `bmm2_scale` = v scale / output scale; both finite
- Precondition: V block scales ≤ 448 / 6 ≈ 74.67, which P range scaling's threshold assumes (not checked)

## Integration

ScaleShift runs in vLLM 0.31 as an attention backend (`--attention-backend SCALESHIFT --kv-cache-dtype nvfp4`,
[python/scaleshift/vllm_backend.py](../python/scaleshift/vllm_backend.py)). It subclasses vLLM's FlashInfer backend
and keeps its cache spec and metadata; three steps change:

- KV write: `write_kv(inpage=True)` writes vLLM's NVFP4 page, bit for bit, with the V half stored as Vᵀ
- Decode rows: `decode`, under vLLM's full CUDA graphs
- Prefill rows: `gather` dequantizes their pages to E4M3, and trtllm-gen's FP8-KV context kernel reads them

| Function | What it does |
|---|---|
| `write_kv` | Quantizes the step's K / V and writes them into the cache |
| `decode` | Decode attention of one layer over the in-page cache |
| `plan` | The split count S and the kernel `decode` would launch |
| `workspace` | The split workspace of a shape: zero it once, then reuse it across stream-ordered launches |
| `gather` | Dequantizes prefill pages to E4M3 for the context kernel |

- CUDA graphs: supported, with no host reads; padding-safe: a padded row (`seq_len == 0`) writes zeros and returns at once

## Source map

```
csrc/
  runner.h, params.h        C interface (decode_run, plan, workspace_bytes); kernel parameters
  bindings.cpp              scaleshift._C: decode, plan, workspace_bytes
  kv_layout.cuh             byte offsets of one (page, kv head)
  decode/config.cuh         shapes, tuning, warp-role map, compile-time checks
  decode/kernel.cuh         rings, SMEM layout, prologue, role dispatch
  decode/runner.cu          kernel table, S and form, TMA maps, launch
  decode/split.cuh          split chunks, fixed-max hand-off, merge
  decode/roles/             sequencer, feeder, producer (TMA), issuer (MMA)
  decode/roles/softmax/     softmax, p_range (raising r), epilogue
  decode/roles/contracts/   what two roles share: walk order, work item, tiles, flavors, TMEM map
  cache/kv_writer.h, .cu    the cache writer
  cache/prefill_gather.cu   the prefill gather
  cache/bindings.cpp        scaleshift._cache: write_kv, gather
```
