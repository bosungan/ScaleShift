#!/usr/bin/env python3
"""The paper's Fig 2: AIME25 served all at once in vLLM 0.31, ours against the stock NVFP4 path, through `vllm serve` +
`vllm bench serve`.

    python eval/e2e_throughput.py                                   # Qwen3-8B, AIME25 x 16 samples = 480 requests
    python eval/e2e_throughput.py --samples 1 --num-prompts 8 --max-tokens 1024 --out smoke   # a quick check

Per arm, `vllm serve` with the arm's --attention-backend / --kv-cache-dtype (table below), --block-size 32,
--max-model-len 40960, compilation mode 0 with FULL_DECODE_ONLY CUDA graphs and the same --kv-cache-memory-bytes for every
arm (default: the first arm's pool at --gpu-memory-utilization 0.96, read from its log); then `vllm bench serve` sends every
request at once (--request-rate inf) from a custom jsonl, Qwen3's sampling (temperature 0.6, top-p 0.95, top-k 20, min-p
0), and saves its detailed result. Reported per arm: the makespan (the bench's duration) and the output tokens per second,
with each arm / trtllm-gen (NVFP4).

The jsonl is AIME 2025 (opencompass/AIME2025, I then II: 30 problems), each problem + "Please reason step by step, and put
your final answer within \\boxed{}." in the model's chat template, thinking mode; --samples copies, sample-major (request i is
problem i % 30); every line {"prompt", "output_tokens": --max-tokens, "index"}. --jsonl uses another file in that format.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

ARMS = {"ours": ("SCALESHIFT", "nvfp4"), "nvfp4": ("FLASHINFER", "nvfp4"), "fp8": ("FLASHINFER", "fp8"),
        "bf16": ("FLASHINFER", "auto")}
LABEL = {"nvfp4": "trtllm-gen (NVFP4)"}
SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
CAPTURE_SIZES = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512]   # the paper's
SAMPLING = ["--temperature", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"]          # Qwen3's recommended


def build_aime25(model, samples, max_tokens, path):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    questions = []
    for f in ("aime2025-I.jsonl", "aime2025-II.jsonl"):
        for line in open(hf_hub_download("opencompass/AIME2025", f, repo_type="dataset"), encoding="utf-8"):
            if line.strip():
                questions.append(json.loads(line)["question"])
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + "\n\n" + SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True) for q in questions]
    with open(path, "w", encoding="utf-8") as f:
        for i in range(len(prompts) * samples):
            f.write(json.dumps({"prompt": prompts[i % len(prompts)], "output_tokens": max_tokens, "index": i},
                               ensure_ascii=False) + "\n")
    return len(prompts) * samples


def pool_bytes(log):
    """The KV memory a probing server had, from vLLM's "Available KV cache memory: X GiB" line (two decimals); passed back
    as --kv-cache-memory-bytes it gives every later server the same pool."""
    m = re.findall(r"Available KV cache memory: ([\d.]+) GiB", log)
    if not m:
        raise SystemExit("no 'Available KV cache memory' line in the probing server's log")
    return int(float(m[-1]) * 2**30)


def wait_healthy(proc, port, log_path, timeout_s=1800):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise SystemExit("the server exited (rc %s); see %s:\n%s" % (proc.returncode, log_path,
                                                                         open(log_path).read()[-3000:]))
        try:
            if urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5).status == 200:
                return
        except OSError:
            pass
        time.sleep(5)
    raise SystemExit("the server did not become healthy in %d s; see %s" % (timeout_s, log_path))


def run(a, arm, kv_bytes, jsonl, n):
    """One arm: serve, bench, stop. Returns (bench result dict, the server's log)."""
    backend, kv_dtype = ARMS[arm]
    srv = [a.vllm, "serve", a.model, "--host", "127.0.0.1", "--port", str(a.port), "--attention-backend", backend,
           "--kv-cache-dtype", kv_dtype, "--block-size", "32", "--max-model-len", str(a.max_model_len),
           "--compilation-config", json.dumps({"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                                               "cudagraph_capture_sizes": CAPTURE_SIZES,
                                               "pass_config": {"fuse_attn_quant": False}})]
    srv += ["--kv-cache-memory-bytes", str(kv_bytes)] if kv_bytes else ["--gpu-memory-utilization", str(a.gpu_util)]
    bench = [a.vllm, "bench", "serve", "--backend", "vllm", "--endpoint", "/v1/completions", "--host", "127.0.0.1",
             "--port", str(a.port), "--model", a.model, "--dataset-name", "custom", "--dataset-path", jsonl,
             "--custom-output-len", "-1", "--skip-chat-template", "--disable-shuffle", "--no-oversample", "--num-prompts",
             str(n), "--request-rate", "inf"] + SAMPLING + [
             "--seed", "0", "--save-result", "--save-detailed", "--result-dir", a.out, "--result-filename", arm + ".json"]
    srv_log = os.path.join(a.out, arm + "_server.log")
    print("[e2e_throughput] %s server: %s" % (LABEL.get(arm, arm), " ".join(srv)), flush=True)
    with open(srv_log, "w") as log:
        proc = subprocess.Popen(srv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_healthy(proc, a.port, srv_log)
        print("[e2e_throughput] %s bench: %s" % (LABEL.get(arm, arm), " ".join(bench)), flush=True)
        with open(os.path.join(a.out, arm + "_bench.log"), "w") as log:
            rc = subprocess.call(bench, stdout=log, stderr=subprocess.STDOUT)
        if rc != 0:
            raise SystemExit("%s: vllm bench serve failed (rc %d); see %s" % (LABEL.get(arm, arm), rc, log.name))
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    res = json.load(open(os.path.join(a.out, arm + ".json")))
    print("[e2e_throughput] %s: %d / %d requests, makespan %.1f s, %.1f output tok/s" % (
        LABEL.get(arm, arm), res["completed"], n, res["duration"], res["output_throughput"]), flush=True)
    return res, open(srv_log).read()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="ours,nvfp4", help="comma list of %s" % ", ".join(ARMS))
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--samples", type=int, default=16, help="AIME25 copies (16: 480 requests)")
    ap.add_argument("--num-prompts", type=int, default=0, help="send only the first N requests (0: all)")
    ap.add_argument("--max-tokens", type=int, default=32768, help="each request's output cap")
    ap.add_argument("--jsonl", default=None, help="a custom jsonl to serve instead of the AIME25 one")
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=0, help="every arm's KV pool (0: the first arm's probe)")
    ap.add_argument("--gpu-util", type=float, default=0.96, help="the probing server's --gpu-memory-utilization")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vllm", default="vllm", help="the vllm CLI")
    ap.add_argument("--out", default="e2e_throughput")
    a = ap.parse_args()
    arms = a.arms.split(",")
    if any(arm not in ARMS for arm in arms):
        ap.error("arms must be among %s" % ", ".join(ARMS))
    os.makedirs(a.out, exist_ok=True)
    jsonl = a.jsonl or os.path.join(a.out, "aime25_x%d.jsonl" % a.samples)
    total = sum(1 for _ in open(jsonl)) if a.jsonl else build_aime25(a.model, a.samples, a.max_tokens, jsonl)
    n = min(a.num_prompts or total, total)
    kv_bytes = a.kv_cache_memory_bytes
    res = {}
    for arm in sorted(arms, key=lambda x: x != "nvfp4"):   # trtllm-gen (NVFP4) first: it probes the pool when none is given
        res[arm], log = run(a, arm, kv_bytes, jsonl, n)
        if not kv_bytes:
            kv_bytes = pool_bytes(log)
            print("[e2e_throughput] KV pool pinned at %d bytes (%.2f GiB)" % (kv_bytes, kv_bytes / 2**30), flush=True)
    base = res.get("nvfp4")
    lines = ["%s, %d requests (%s), KV pool %.2f GiB" % (a.model, n, os.path.basename(jsonl), kv_bytes / 2**30),
             "%-18s %12s %14s%s" % ("arm", "makespan s", "output tok/s",
                                     "   vs trtllm-gen (NVFP4) (makespan, tok/s)" if base else "")]
    for arm in arms:
        r = res[arm]
        lines.append("%-18s %12.1f %14.1f%s" % (LABEL.get(arm, arm), r["duration"], r["output_throughput"], "   %.3f, %.3f" % (
            r["duration"] / base["duration"], r["output_throughput"] / base["output_throughput"]) if base else ""))
    print("\n".join(lines), flush=True)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
