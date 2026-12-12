#!/usr/bin/env python3
"""The paper's Fig 1: whole-model decode step time in vLLM 0.31, ours against the stock NVFP4 path, through `vllm bench latency`.

    python eval/e2e_latency.py                                     # Qwen3-8B, 64K in / 1K out, batch 1 / 4 / 16 / 32
    python eval/e2e_latency.py --arms ours,nvfp4,fp8,bf16 --batches 16 --out e2e_latency

One `vllm bench latency` process per arm and batch, with:
  --attention-backend / --kv-cache-dtype   the arm's (table below)
  --input-len --output-len --batch-size    64K / 1K / B: B random-token prompts, ignore_eos, temperature 1
  --num-iters-warmup 1 --num-iters 3       the warm-up prefills every prompt once ...
  --enable-prefix-caching                  ... so the timed iterations are prefix-cache hits: decode-dominated
  --kv-cache-memory-bytes                  the same pool for every arm (default: the first arm's pool at
                                           --gpu-memory-utilization 0.96, read from its log)
  --hf-overrides                           YaRN for a Qwen3 model whose native range is below in + out (factor 4), and
                                           this script's --hf-overrides on top (e.g. {"head_dim": 256} with
                                           --load-format dummy: a head-dim-256 model of random weights)
  --block-size 32, --max-num-batched-tokens 8192, compilation mode 0 with FULL_DECODE_ONLY CUDA graphs at B (the paper's).
The decode step time is the mean timed latency / --output-len. The paper ran every batch in one engine (its own driver); the
CLI takes one batch size per process, so each (arm, batch) here builds its own engine -- the timed iterations are the same.
Lock the SM clock (sudo nvidia-smi -lgc 1965) for numbers comparable with the paper.
"""
import argparse
import json
import os
import re
import subprocess
import sys

ARMS = {"ours": ("SCALESHIFT", "nvfp4"), "nvfp4": ("FLASHINFER", "nvfp4"), "fp8": ("FLASHINFER", "fp8"),
        "bf16": ("FLASHINFER", "auto")}
LABEL = {"nvfp4": "trtllm-gen (NVFP4)"}
YARN_ORIGINAL = 32768   # Qwen3's original_max_position_embeddings (its model card's YaRN recipe)


def model_config(model):
    from huggingface_hub import hf_hub_download
    return json.load(open(hf_hub_download(model, "config.json")))


def yarn_overrides(cfg, max_len, factor):
    """--hf-overrides for YaRN on a Qwen3 model whose native range is below max_len, else None. The model's own rope dict
    is merged with the YaRN keys: an override replaces the whole dict, and without rope_theta the base becomes 10000."""
    if "qwen3" not in cfg.get("model_type", "") or cfg.get("max_position_embeddings", 0) >= max_len:
        return None
    rope = dict(cfg.get("rope_parameters") or {}, **(cfg.get("rope_scaling") or {}))
    rope.setdefault("rope_theta", cfg.get("rope_theta"))
    rope.update(rope_type="yarn", factor=factor, original_max_position_embeddings=YARN_ORIGINAL)
    return {"rope_parameters": rope, "max_position_embeddings": int(YARN_ORIGINAL * factor)}


def pool_bytes(log):
    """The KV memory a probing run had, from vLLM's "Available KV cache memory: X GiB" line (two decimals); passed back as
    --kv-cache-memory-bytes it gives every later run the same pool."""
    m = re.findall(r"Available KV cache memory: ([\d.]+) GiB", log)
    if not m:
        raise SystemExit("no 'Available KV cache memory' line in the probing run's log")
    return int(float(m[-1]) * 2**30)


def run(a, arm, batch, kv_bytes, cfg):
    """One `vllm bench latency`: (step ms, its log)."""
    backend, kv_dtype = ARMS[arm]
    out_json = os.path.join(a.out, "%s_b%d.json" % (arm, batch))
    cmd = [a.vllm, "bench", "latency", "--model", a.model, "--attention-backend", backend, "--kv-cache-dtype", kv_dtype,
           "--input-len", str(a.input_len), "--output-len", str(a.output_len), "--batch-size", str(batch),
           "--num-iters-warmup", "1", "--num-iters", str(a.num_iters), "--enable-prefix-caching", "--block-size", "32",
           "--max-model-len", str(a.input_len + a.output_len), "--max-num-seqs", str(batch),
           "--max-num-batched-tokens", "8192", "--disable-detokenize", "--output-json", out_json,
           "--compilation-config", json.dumps({"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                                               "cudagraph_capture_sizes": [batch]})]
    cmd += ["--kv-cache-memory-bytes", str(kv_bytes)] if kv_bytes else ["--gpu-memory-utilization", str(a.gpu_util)]
    over = dict(yarn_overrides(cfg, a.input_len + a.output_len, a.yarn_factor) or {}, **json.loads(a.hf_overrides))
    if over:
        cmd += ["--hf-overrides", json.dumps(over)]
    if a.load_format:
        cmd += ["--load-format", a.load_format]
    print("[e2e_latency] %s B=%d: %s" % (LABEL.get(arm, arm), batch, " ".join(cmd)), flush=True)
    log_path = os.path.join(a.out, "%s_b%d.log" % (arm, batch))
    with open(log_path, "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    text = open(log_path).read()
    if rc != 0:
        raise SystemExit("%s B=%d failed (rc %d); see %s:\n%s" % (LABEL.get(arm, arm), batch, rc, log_path, text[-3000:]))
    step_ms = json.load(open(out_json))["avg_latency"] / a.output_len * 1e3
    print("[e2e_latency] %s B=%d: decode step %.3f ms" % (LABEL.get(arm, arm), batch, step_ms), flush=True)
    return step_ms, text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="ours,nvfp4", help="comma list of %s" % ", ".join(ARMS))
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--input-len", type=int, default=65536)
    ap.add_argument("--output-len", type=int, default=1024)
    ap.add_argument("--batches", default="1,4,16,32")
    ap.add_argument("--num-iters", type=int, default=3)
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=0, help="every arm's KV pool (0: the first arm's probe)")
    ap.add_argument("--gpu-util", type=float, default=0.96, help="the probing run's --gpu-memory-utilization")
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--hf-overrides", default="{}", help="JSON merged over the model config (after YaRN's)")
    ap.add_argument("--load-format", default="", help="vLLM's --load-format, e.g. dummy (random weights)")
    ap.add_argument("--vllm", default="vllm", help="the vllm CLI")
    ap.add_argument("--out", default="e2e_latency")
    a = ap.parse_args()
    arms, batches = a.arms.split(","), sorted(int(b) for b in a.batches.split(","))
    if any(arm not in ARMS for arm in arms):
        ap.error("arms must be among %s" % ", ".join(ARMS))
    os.makedirs(a.out, exist_ok=True)
    cfg = model_config(a.model)
    kv_bytes = a.kv_cache_memory_bytes
    step = {}
    for arm in sorted(arms, key=lambda x: x != "nvfp4"):   # trtllm-gen (NVFP4) first: it probes the pool when none is given
        for batch in batches:
            step[arm, batch], log = run(a, arm, batch, kv_bytes, cfg)
            if not kv_bytes:
                kv_bytes = pool_bytes(log)
                print("[e2e_latency] KV pool pinned at %d bytes (%.2f GiB)" % (kv_bytes, kv_bytes / 2**30), flush=True)
    lines = ["decode step ms, %s, %d in / %d out, KV pool %.2f GiB%s" % (
        a.model, a.input_len, a.output_len, kv_bytes / 2**30, "; (arm / trtllm-gen (NVFP4))" if "nvfp4" in arms else ""),
        "%-18s" % "arm" + "".join("%18s" % ("B=%d" % b) for b in batches)]
    for arm in arms:
        cells = ["%.3f" % step[arm, b] + (" (%.3f)" % (step[arm, b] / step["nvfp4", b]) if "nvfp4" in arms else "")
                 for b in batches]
        lines.append("%-18s" % LABEL.get(arm, arm) + "".join("%18s" % c for c in cells))
    print("\n".join(lines), flush=True)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
