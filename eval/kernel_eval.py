#!/usr/bin/env python3
"""kernel_eval.py: the paper's kernel-level numbers, our decode against trtllm-gen's NVFP4 / FP8 / BF16 kernels.

    python eval/kernel_eval.py                                   # the paper's grid: bs 1..64 x ctx 8K..256K, 3 refs
    python eval/kernel_eval.py --refs nvfp4 --bs 16 --ctx 8192   # one cell
    python eval/kernel_eval.py --refs nvfp4 --bs 32 --ctx 8192,32768,131072 --qo-heads 64 --head-dim 256

A cell draws a seeded problem (E4M3 query, bf16 keys / values, every request ctx tokens long) and writes the SAME values
into every arm's cache: trtllm-gen NVFP4 reads vLLM's standard NVFP4 cache, ours the in-page layout (both written by our
writer), FP8 and BF16 plain caches. trtllm-gen NVFP4 always runs: it is the baseline of the speedup and of the check.

check  an fp32 attention on the dequantized NVFP4 K / V is the truth. PASS iff ours' rel L2 is at most ERR_FACTOR (2)
       times trtllm-gen NVFP4's and ours' cosine at least COS_FLOOR (0.99): the two kernels quantize P differently (E5M2
       against E4M3), so the gate is "as accurate as trtllm-gen", not "equal to trtllm-gen".
time   kernel device time of one decode call under torch.profiler (CUPTI): the union of the device intervals of the
       kernels the call launches (ours: main, plus the merge when split), host time and the gaps between kernels out;
       memsets, memcpys and torch fill kernels are not counted. The stream is drained after each call, so no two calls
       overlap. Every arm's WARMUP untimed calls, then per arm the median of ITERS profiled calls; the SM clock is read
       after each. Not CUDA events: their fixed per-call overhead (~3-5 us on B200) skews the small cells.
       trtllm-gen's call also launches a torch fill kernel (~1.3 us); it is excluded, as in the paper's measurements.
BW     KV logical bytes (payload plus scales) / time / 7.67 TB/s (B200's peak).

The summary is the paper's: the geomean speedup over trtllm-gen NVFP4 over all cells, over the cells where the batch's
NVFP4 KV cache exceeds the BF16 weights of both 8B models (the shaded cells; printed at the paper's shape only, kv 8 /
qo 32 / hd 128 / page 32) and over the rest, the max; and at 256K, the bandwidth utilization per batch.
"""
import argparse
import atexit
import csv
import importlib.metadata as md
import math
import os
import statistics
import subprocess
import sys

# Kineto prints every message at or above KINETO_LOG_LEVEL; torch 2.13 logs profiler_start / profiler_stop at its top
# level, 5, so 6 silences it. Read when Kineto starts: set before torch is imported.
os.environ.setdefault("KINETO_LOG_LEVEL", "6")

import torch  # noqa: E402

F8 = torch.float8_e4m3fn
PEAK_TBS = 7.67
CLOCK_CAP, CLOCK_READ_MIN = 1965, 1800  # a 1965 MHz lock reads back 1830-1845 MHz under load on B200 (its power cap)
WARMUP, ITERS = 10, 10
NON_KERNEL = ("memcpy", "memset", "profilerstep", "cudaevent", "cudastream", "[memory]")   # device events, not kernels
ERR_FACTOR, COS_FLOOR = 2.0, 0.99
CHUNK_TOKENS = 1 << 18
ARMS = ("ours", "nvfp4", "fp8", "bf16")
COLUMN = dict(ours="ours", nvfp4="trtllm", fp8="fp8", bf16="bf16")                  # console names: trtllm = NVFP4
KV_BYTES = {"ours": 0.5 + 1 / 16, "nvfp4": 0.5 + 1 / 16, "fp8": 1.0, "bf16": 2.0}   # per K / V element, with scales
# The paper's shaded cells: the batch's NVFP4 KV cache exceeds the BF16 weights of both 8B models of the paper's shape,
# bs x ctx x layers x 1152 B > 2 B x params (1152 B: K and V, 8 kv heads x 128, E2M1 + E4M3 per 16); bs x ctx >= 512K
PAPER_SHAPE = (8, 32, 128, 32)                                                      # kv heads, qo heads, head dim, page
WEIGHTS = {"Qwen3-8B": (8.19e9, 36), "Llama-3.1-8B": (8.03e9, 32)}                 # (params, layers)


# ----------------------------------------------------------------------------------------------------------- caches
class Layer:
    """One vLLM 0.31 NVFP4 layer: raw [pages, 2H, N, 9 x head_dim / 16], split into the four views the writer and the
    decode take."""

    def __init__(self, pages, heads, page, head_dim=128, dev="cuda"):
        self.raw = torch.zeros((pages, 2 * heads, page, 9 * head_dim // 16), dtype=torch.uint8, device=dev)
        k_side, v_side = self.raw.split(heads, dim=1)
        self.kd, self.ks = self._split(k_side)
        self.vd, self.vs = self._split(v_side)

    @staticmethod
    def _split(side):
        P, H, N, full = side.shape
        dd, sd = full * 8 // 9, full - full * 8 // 9
        # a page is [K data | K sf | V data | V sf], each region dense [heads, page, bytes]
        page_stride = side.stride(0)
        data_strides = (side.stride(1) * dd // full, side.stride(2) * dd // full)
        data = torch.as_strided(side, (P, H, N, dd), (page_stride, *data_strides, 1),
                                storage_offset=side.storage_offset())
        sf_strides = (side.stride(1) * sd // full, side.stride(2) * sd // full)
        scale = torch.as_strided(side, (P, H, N, sd), (page_stride, *sf_strides, 1),
                                 storage_offset=side.storage_offset() + H * N * dd)
        return data, scale


class Problem:
    """A seeded decode problem and the caches of `arms`, all written from the same values. `ragged` and `pages_order`
    serve artifact_dev's regress.py and cache_check.py only: this script runs every request ctx long, pages in order."""

    def __init__(self, sm, bs, ctx, kvh, qoh, hd, page, seed=0, arms=ARMS, ragged=False, pages_order="contiguous"):
        assert hd in (128, 256), "the writer and the decode serve head dim 128 and 256"
        self.sm, self.bs, self.kvh, self.qoh, self.hd, self.page, self.arms = sm, bs, kvh, qoh, hd, page, arms
        g = torch.Generator(device="cuda").manual_seed(seed)
        cg = torch.Generator().manual_seed(seed)
        lens = (torch.randint(max(1, ctx // 2), ctx + 1, (bs,), generator=cg) if ragged
                else torch.full((bs,), ctx)).to(torch.int32)
        pps = (int(lens.max()) + page - 1) // page
        pages = bs * pps + 3
        self.seq, self.max_len, self.live = lens.cuda(), int(lens.max()), int(lens.sum())
        ids = torch.randperm(pages, generator=g, device="cuda")[: bs * pps] if pages_order == "random" else \
            torch.arange(bs * pps, device="cuda")
        self.bt = ids.to(torch.int32).reshape(bs, pps).contiguous()
        self.q = (torch.randn((bs, qoh, hd), generator=g, device="cuda") * 0.1).to(F8)
        self.std = Layer(pages, kvh, page, hd) if "nvfp4" in arms else None
        self.inp = Layer(pages, kvh, page, hd)
        # FP8 / BF16: plain [pages, 2, kv heads, page, head dim], K and V stacked on dim 1 (fi_call's first form)
        self.plain = {}
        for n, t in (("fp8", F8), ("bf16", torch.bfloat16)):
            if n in arms:
                kv = torch.zeros((pages, 2, kvh, page, hd), dtype=t, device="cuda")
                self.plain[n] = (kv, kv[:, 0], kv[:, 1])
        # the flat cache slot of every live token, request-major: page id x page + offset
        slots = (self.bt.long()[:, :, None] * page + torch.arange(page, device="cuda")).reshape(bs, -1)
        self.slots = slots[torch.arange(pps * page, device="cuda")[None, :] < self.seq.long()[:, None]].contiguous()
        for s in range(0, self.slots.numel(), CHUNK_TOKENS):
            sl = self.slots[s:s + CHUNK_TOKENS]
            key = (torch.randn((sl.numel(), kvh, hd), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
            val = (torch.randn((sl.numel(), kvh, hd), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
            self.write(sl, key, val)
        # random values average to ~ 1 / sqrt(context): scale the output (V checkpoint scale / output scale) so the
        # answers sit well above E4M3's subnormal band and the check has something to measure
        self.bmm1, self.bmm2 = hd ** -0.5, max(1.0, math.sqrt(self.max_len))
        self.fi_ws = torch.zeros(256 << 20, dtype=torch.int8, device="cuda")

    def write(self, sl, key, val):
        """The tokens at cache slots `sl` into every arm's cache (the checkpoint convention: k / v scale 1.0)."""
        ks = vs = torch.ones((), dtype=torch.float32, device="cuda")
        if self.std is not None:
            self.sm.write_kv(key, val, sl, ks, vs, self.std.kd, self.std.vd, self.std.ks, self.std.vs)
        self.sm.write_kv(key, val, sl, ks, vs, self.inp.kd, self.inp.vd, self.inp.ks, self.inp.vs, inpage=True)
        pg, off = sl // self.page, sl % self.page
        for _, k, v in self.plain.values():
            k[pg, :, off, :] = key.to(k.dtype)
            v[pg, :, off, :] = val.to(v.dtype)


# ------------------------------------------------------------------------------------------------------------- arms
def ours_call(sm, p, splits=0):
    """(call, out): our decode over the in-page cache, the split workspace allocated once. `splits` > 0 forces S (for
    artifact_dev's tools; this script lets the runner choose)."""
    ws = sm.workspace(p.qoh, p.kvh, p.hd)
    out = torch.zeros((p.bs, p.qoh, p.hd), dtype=F8, device="cuda")
    I = p.inp
    return (lambda: sm.decode(p.q, (I.kd, I.vd), (I.ks, I.vs), ws, p.bt, p.seq, p.max_len, p.bmm1, p.bmm2, out,
                              splits)), out


def fi_call(p, arm):
    """(call, out): the call vLLM makes, flashinfer's trtllm_batch_decode_with_kv_cache -- backend trtllm-gen for NVFP4;
    the same call for FP8 / BF16 (backend auto), the layout negotiated: stack dim 1, then a (K, V) pair, then dim 0."""
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache as fi
    if arm == "nvfp4":
        out = torch.zeros((p.bs, p.qoh, p.hd), dtype=F8, device="cuda")
        L = p.std
        return (lambda: fi(query=p.q, kv_cache=(L.kd, L.vd), workspace_buffer=p.fi_ws, block_tables=p.bt,
                           seq_lens=p.seq, max_seq_len=p.max_len, bmm1_scale=p.bmm1, bmm2_scale=p.bmm2, out=out,
                           kv_layout="HND", backend="trtllm-gen", kv_cache_sf=(L.ks.view(F8), L.vs.view(F8)))), out
    kv_all, k, v = p.plain[arm]
    dt = F8 if arm == "fp8" else torch.bfloat16
    q = p.q if arm == "fp8" else p.q.to(torch.bfloat16)
    err = None
    for build in (lambda: kv_all, lambda: (k, v), lambda: torch.stack([k, v], dim=0)):
        kv = build()

        def call(kv=kv):
            return fi(q, kv, p.fi_ws, p.bt, p.seq, p.max_len, bmm1_scale=p.bmm1, bmm2_scale=p.bmm2, window_left=-1,
                      out=None, out_dtype=dt, kv_layout="HND", backend="auto", kv_cache_sf=None)
        try:
            call()
            return call, None
        except Exception as e:                                              # noqa: BLE001 -- the next layout form
            err = e
    raise RuntimeError("no kv_cache layout form worked for %s: %s" % (arm, err))


# ------------------------------------------------------------------------------------------------------------ check
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant(codes, sf):
    """fp32 values of NVFP4 codes [..., head_dim / 2] bytes (element 2i in byte i's low nibble) and E4M3 scales
    [..., head_dim / 16]."""
    lut = torch.tensor(E2M1 + tuple(-x for x in E2M1), dtype=torch.float32, device=codes.device)
    nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).reshape(*codes.shape[:-1], -1).long()
    return (lut[nib].reshape(*nib.shape[:-1], -1, 16) * sf.view(F8).float().unsqueeze(-1)).reshape(*nib.shape)


def reference(p):
    """fp32 attention on the dequantized standard cache, [batch, qo heads, head dim]: the kv_scale convention 1.0,
    bmm1 / bmm2 as the arms'. One request at a time (its K and V in fp32 are 2 GB at 256K)."""
    L, N, H, grp, B = p.std, p.page, p.kvh, p.qoh // p.kvh, p.hd // 16                      # B: blocks a token
    dev = L.kd.device
    t = torch.arange(N, device=dev)
    deint = ((t // 4)[:, None] * B + torch.arange(B, device=dev)[None, :]) * 4 + (t % 4)[:, None]   # V sf interleave
    out = torch.empty((p.bs, p.qoh, p.hd), dtype=torch.float32, device=dev)
    for b in range(p.bs):
        n = int(p.seq[b])
        pg = p.bt[b, : (n + N - 1) // N].long()
        k = dequant(L.kd[pg], L.ks[pg]).permute(0, 2, 1, 3).reshape(-1, H, p.hd)[:n]               # [n, H, hd]
        vs = L.vs[pg].reshape(len(pg), H, N * B).gather(2, deint.reshape(1, 1, -1).expand(len(pg), H, -1))
        v = dequant(L.vd[pg], vs.reshape(len(pg), H, N, B)).permute(0, 2, 1, 3).reshape(-1, H, p.hd)[:n]
        q = p.q[b].float().view(H, grp, p.hd)
        s = torch.einsum("hgd,nhd->hgn", q, k) * p.bmm1
        out[b] = (torch.einsum("hgn,nhd->hgd", torch.softmax(s, dim=-1), v) * p.bmm2).reshape(p.qoh, p.hd)
        del k, v, s
    return out


def errors(x, ref):
    d, r = x.float() - ref, ref
    return dict(rel_l2=float(d.pow(2).sum().sqrt() / r.pow(2).sum().sqrt().clamp_min(1e-30)),
                cos=float((x.float() * r).sum() / (x.float().norm() * r.norm()).clamp_min(1e-30)),
                max_abs=float(d.abs().max()))


# ------------------------------------------------------------------------------------------------------------- main
def sm_clock_mhz():
    try:
        import pynvml
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetClockInfo(pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device()),
                                             pynvml.NVML_CLOCK_SM)
    except Exception:                                                       # noqa: BLE001 -- nvidia-smi instead
        r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits",
                            "-i", str(torch.cuda.current_device())], capture_output=True, text=True)
        return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout.strip() else 0


def lists(s):
    return [int(x) for x in str(s).split(",") if x != ""]


def geomean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", default="nvfp4,fp8,bf16", help="trtllm-gen arms beside ours: nvfp4 (always), fp8, bf16")
    ap.add_argument("--bs", type=lists, default="1,4,8,16,32,64")
    ap.add_argument("--ctx", type=lists, default="8192,16384,32768,65536,131072,262144")
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--qo-heads", type=int, default=32)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--page", type=int, default=32)
    ap.add_argument("--lock-clock", action="store_true", help="sudo -n nvidia-smi -lgc 1965 before, -rgc after")
    ap.add_argument("--csv", help="per-cell numbers, the check's errors included")
    a = ap.parse_args(argv)
    refs = a.refs.split(",")
    if any(x not in ARMS[1:] for x in refs):
        ap.error("--refs: any of nvfp4, fp8, bf16")
    arms = [n for n in ARMS if n in ("ours", "nvfp4") or n in refs]
    kvh, qoh, hd, page = a.kv_heads, a.qo_heads, a.head_dim, a.page
    locked = False
    if a.lock_clock:
        if subprocess.run(["sudo", "-n", "nvidia-smi", "-lgc", "%d,%d" % (CLOCK_CAP, CLOCK_CAP)],
                          capture_output=True).returncode:
            print("[WARN] --lock-clock: `sudo -n nvidia-smi -lgc %d` failed; lock the clock yourself" % CLOCK_CAP)
        else:
            atexit.register(lambda: subprocess.run(["sudo", "-n", "nvidia-smi", "-rgc"], capture_output=True))
            locked = True
    import scaleshift as sm

    versions = []
    for label, dist in (("vLLM", "vllm"), ("FlashInfer", "flashinfer-python"), ("scaleshift", "scaleshift")):
        try:
            versions.append("%s %s" % (label, md.version(dist)))
        except md.PackageNotFoundError:
            pass
    drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
                         capture_output=True, text=True).stdout.strip()
    versions += ["torch %s (CUDA %s)" % (torch.__version__, torch.version.cuda), "driver %s" % (drv or "?")]
    prop = torch.cuda.get_device_properties(0)
    lock = ", SM clock locked at %d MHz" % CLOCK_CAP if locked else ""
    print("[env] %s, %d SMs%s · %s" % (prop.name, prop.multi_processor_count, lock, " / ".join(versions)))
    print("\n[shape] kv heads %d · qo heads %d · head dim %d · page %d" % (kvh, qoh, hd, page))
    print("%-3s %-5s%s %8s  %-17s %s" % ("bs", "ctx", "".join("%11s" % (COLUMN[n] + " us") for n in arms), "speedup",
                                        "BW ours / trtllm", "check"), flush=True)
    cols = (["bs", "ctx", "kv_heads", "qo_heads", "head_dim", "page", "S", "form", "ours_plan", "check", "clock_mhz",
             "speedup"] + [n + "_us" for n in arms] + [n + "_bw" for n in arms] + [n + "_kernel" for n in arms]
            + ["%s_%s" % (n, s) for n in ("ours", "nvfp4") for s in ("rel_l2", "cos", "max_abs")])
    out_csv = open(a.csv, "w", newline="") if a.csv else None
    w = csv.DictWriter(out_csv, fieldnames=cols) if out_csv else None
    if w:
        w.writeheader()
    rows, clocks, warned = [], [], False
    for bs in a.bs:
        for ctx in a.ctx:
            p = Problem(sm, bs, ctx, kvh, qoh, hd, page, 0, arms)
            calls, outs = {}, {}
            calls["ours"], outs["ours"] = ours_call(sm, p)
            for n in arms[1:]:
                calls[n], outs[n] = fi_call(p, n)
            S, form, name = sm.plan(hd, page, qoh, kvh, bs, p.max_len)
            row = dict(bs=bs, ctx=ctx, kv_heads=kvh, qo_heads=qoh, head_dim=hd, page=page, S=S, form=form,
                       ours_plan=name)

            # check: ours and trtllm-gen NVFP4 against the fp32 reference
            calls["ours"]()
            calls["nvfp4"]()
            ref = reference(p)
            for n in ("ours", "nvfp4"):
                row.update({"%s_%s" % (n, s): v for s, v in errors(outs[n], ref).items()})
            why = []
            if float(ref.abs().max()) == 0:
                why.append("the fp32 reference is all zero")
            if row["ours_rel_l2"] > ERR_FACTOR * row["nvfp4_rel_l2"]:
                why.append("rel L2 %.3g > %g x trtllm-gen's %.3g" % (row["ours_rel_l2"], ERR_FACTOR,
                                                                      row["nvfp4_rel_l2"]))
            if row["ours_cos"] < COS_FLOOR:
                why.append("cosine %.6f < %g" % (row["ours_cos"], COS_FLOOR))
            row["check"] = "FAIL (%s)" % "; ".join(why) if why else "PASS"
            del ref

            # time: every arm's WARMUP calls, then per arm ITERS calls under torch.profiler, the stream drained after
            # each; a call's time is the union of its kernels' device intervals (the kernels split evenly into calls)
            for n in arms:
                for _ in range(WARMUP):
                    calls[n]()
            torch.cuda.synchronize()
            cell_clocks = []
            for n in arms:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for _ in range(ITERS):
                        calls[n]()
                        torch.cuda.synchronize()
                        cell_clocks.append(sm_clock_mhz())
                ks = sorted((e.time_range.start, e.time_range.end, e.name) for e in prof.events()
                            if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA
                            and not getattr(e, "is_user_annotation", False)
                            and not e.name.strip().lower().startswith(NON_KERNEL) and "fill" not in e.name.lower())
                if not ks or len(ks) % ITERS:
                    raise RuntimeError("%s: the profile holds %d kernels over %d calls (CUPTI missing, or calls of "
                                       "unequal kernel counts)" % (n, len(ks), ITERS))
                k, us = len(ks) // ITERS, []
                for c in range(ITERS):
                    busy, end = 0.0, float("-inf")
                    for s, e, _ in ks[c * k:(c + 1) * k]:
                        busy += max(0.0, e - max(s, end))
                        end = max(end, e)
                    us.append(busy)
                row[n + "_us"] = statistics.median(us)
                row[n + "_kernel"] = max(ks[:k], key=lambda x: x[1] - x[0])[2]                # the longest: main
                row[n + "_bw"] = 2 * p.live * kvh * hd * KV_BYTES[n] / (row[n + "_us"] * 1e-6) / (PEAK_TBS * 1e12) * 100
            row["speedup"] = row["nvfp4_us"] / row["ours_us"]
            row["clock_mhz"] = int(statistics.median(cell_clocks))
            clocks += cell_clocks

            rows.append(row)
            print("%-3d %-5s%s %8s  %-17s %s" % (
                bs, "%dK" % (ctx // 1024) if ctx % 1024 == 0 else ctx, "".join("%11.1f" % row[n + "_us"] for n in arms),
                "%.2f×" % row["speedup"], "%.0f %% / %.0f %%" % (row["ours_bw"], row["nvfp4_bw"]), row["check"]),
                flush=True)
            if not warned and not CLOCK_READ_MIN <= row["clock_mhz"] <= CLOCK_CAP:
                print("[WARN] SM clock %d MHz (range %d-%d), outside the locked band (%d .. %d MHz): lock it (`sudo "
                      "nvidia-smi -lgc %d`, or --lock-clock), or the numbers are not comparable with the paper's" % (
                          row["clock_mhz"], min(cell_clocks), max(cell_clocks), CLOCK_READ_MIN, CLOCK_CAP, CLOCK_CAP),
                      flush=True)
                warned = True
            if w:
                w.writerow(row)
                out_csv.flush()
            del p, calls, outs
            torch.cuda.empty_cache()

    # the paper's summary: geomean speedups over all cells and, at the paper's shape, inside / outside its shaded cells;
    # the max; the bandwidth at 256K
    sp = [r["speedup"] for r in rows]
    parts = ["%.2f× (all)" % geomean(sp)]
    if (kvh, qoh, hd, page) == PAPER_SHAPE:
        kv_token_layer = 2 * kvh * hd * KV_BYTES["nvfp4"]                                    # 1152 B
        big = [all(r["bs"] * r["ctx"] * n * kv_token_layer > 2 * params for params, n in WEIGHTS.values())
               for r in rows]
        for label, keep in (("KV > weights", True), ("other", False)):
            v = [s for s, b in zip(sp, big) if b == keep]
            if v:
                parts.append("%.2f× (%s)" % (geomean(v), label))
    print("summary: geomean %s · max %.2f×" % (" · ".join(parts), max(sp)))
    at256 = sorted((r for r in rows if r["ctx"] == 262144), key=lambda r: r["bs"])
    if at256:
        print("256K BW: " + " · ".join("bs %d %.0f%% / %.0f%%" % (r["bs"], r["ours_bw"], r["nvfp4_bw"]) for r in at256))
    med = int(statistics.median(clocks))
    print("\nSM clock %d MHz median under load (%d-%d)%s" % (med, min(clocks), max(clocks), "" if (
        CLOCK_READ_MIN <= med <= CLOCK_CAP) else ", outside the paper's band %d-%d MHz" % (CLOCK_READ_MIN, CLOCK_CAP)))
    if out_csv:
        out_csv.close()
    return 1 if any(r["check"] != "PASS" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
