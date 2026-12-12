#!/usr/bin/env python3
"""The paper's Table 2: the accuracy of each decode kernel in vLLM 0.31, with NeMo-Skills' prompts, graders and metrics
against `vllm serve`.

    python eval/accuracy_eval.py                      # the paper's 3 models x ours / trtllm-gen (NVFP4), every benchmark
    python eval/accuracy_eval.py --models Qwen/Qwen3-8B --benchmarks math-500 --runs 2 --max-samples 8 \
        --max-tokens 4096 --out smoke                 # a quick check
    python eval/accuracy_eval.py --dry-run            # print every command, run nothing

NeMo-Skills (NVIDIA-NeMo/Skills at bcf059af, frozen in eval/accuracy/requirements.txt) runs in its own venv, --ns-python.
data       NeMo-Skills' own prepare scripts write each benchmark into its dataset dir, once: MATH-500, AIME25, GPQA-Diamond,
           LiveCodeBench v5 2024-10..2025-02 (166 problems; a second copy keeps the tests, for the grader), and RULER's 13
           tasks x 100 prompts per length from NVIDIA/RULER at c3f5e3b4 (seed 42) in NeMo-Skills' default format (the reply
           starts with the task's answer prefix, capped at the task's own output length). 4K is prepared at
           --max_seq_length 4146: NeMo-Skills keeps 50 tokens for the chat template, so RULER sees 4096 (cwe's official
           variant). The Qwen3 models share Qwen3-8B's RULER items (identical tokenizers); DeepSeek-R1-Distill-Llama-8B's
           own items start the reply with "\\n</think>\\n\\n", so its RULER runs without thinking.
servers    per model and arm, `vllm serve` with the arm's --attention-backend / --kv-cache-dtype (table below),
           --block-size 32, compilation mode 0 with FULL_DECODE_ONLY CUDA graphs and the same --kv-cache-memory-bytes for
           every arm of a model (default: the first arm's pool at --gpu-memory-utilization 0.96, read from its log):
           reasoning   --max-model-len 40960, the model's --reasoning-parser (qwen3 / deepseek_r1)
           RULER       --max-model-len 40960 for 4K-32K; 65536 for 64K, with YaRN x2 for the Qwen3 models
generation one NeMo-Skills generate process per run (reasoning) or task (RULER), up to 13 at once; a rerun resumes.
           Reasoning: MATH-500 x10, AIME25 x50, GPQA-Diamond x10, LiveCodeBench x10 runs, run k sampled with seed k at the
           model's recommended settings (temperature 0.6, top-p 0.95, top-k 20 for Qwen3, min-p 0), thinking on, up to
           32,768 output tokens; prompts generic/math, eval/aai/mcq-4choices, eval/livecodebench/default_reasoning.
           RULER: greedy, thinking off, the text endpoint.
grading    NeMo-Skills' evaluators (math, multichoice, livecodebench -- the tests run on this machine, no sandbox --,
           ruler: string match all / part) and its metrics: pass@1 averaged over the runs with its standard error across
           runs; per RULER length, the mean accuracy over the 13 tasks.
DeepSeek-R1-Distill-Llama-8B loads a copy of its tokenizer whose tokenizer_class is PreTrainedTokenizerFast (server and
client): transformers 5 loads the original from a local dir as a LlamaTokenizer that drops spaces.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

ARMS = {"ours": ("SCALESHIFT", "nvfp4"), "nvfp4": ("FLASHINFER", "nvfp4"), "fp8": ("FLASHINFER", "fp8"),
        "bf16": ("FLASHINFER", "bfloat16")}     # the paper's accuracy runs name bfloat16; vLLM 0.31 treats it as auto
LABEL = {"ours": "ScaleShift (NVFP4)", "nvfp4": "trtllm-gen (NVFP4)", "fp8": "trtllm-gen (FP8)",
         "bf16": "trtllm-gen (BF16)"}
TABLE_ORDER = ("bf16", "fp8", "nvfp4", "ours")
CAPTURE_SIZES = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512]   # the paper's
MODELS = {   # the paper's: reasoning parser, sampling top-k (-1: none), Qwen3's thinking switch, RULER items
    "Qwen/Qwen3-8B": dict(parser="qwen3", top_k=20, thinking=True, ruler="qwen3_8b"),
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": dict(parser="deepseek_r1", top_k=-1, thinking=False, ruler="r1_llama_8b"),
    "Qwen/Qwen3-30B-A3B-FP8": dict(parser="qwen3", top_k=20, thinking=True, ruler="qwen3_8b"),
}
RULER_TOKENIZER = {"qwen3_8b": "Qwen/Qwen3-8B", "r1_llama_8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"}
NO_THINK = "\n</think>\n\n"           # DeepSeek-R1-Distill-Llama-8B's RULER replies start with an empty thought
FIX_TOKENIZER = ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B",)
REASONING = {   # NeMo-Skills benchmark: input file under its dataset dir, prompt config, evaluator, split, the paper's runs
    "math-500": ("math-500/test.jsonl", "generic/math", "math", "test", 10),
    "aime25": ("aime25/test.jsonl", "generic/math", "math", "test", 50),
    "gpqa": ("gpqa/diamond.jsonl", "eval/aai/mcq-4choices", "multichoice", "diamond", 10),
    "livecodebench": ("livecodebench/test_v5_2410_2502.jsonl", "eval/livecodebench/default_reasoning", "livecodebench",
                      "test_v5_2410_2502", 10),
}
SCORE = {"math": "symbolic_correct", "multichoice": "symbolic_correct", "livecodebench": "accuracy"}
COLUMN = {"math-500": "MATH-500", "aime25": "AIME25", "gpqa": "GPQA-D", "livecodebench": "LCB v5"}
LCB_WINDOW = ["--release_version", "v5", "--start_date", "2024-10", "--end_date", "2025-02"]
RULER_LENGTHS = {"4k": 4146, "8k": 8192, "16k": 16384, "32k": 32768, "64k": 65536}   # --max_seq_length (4K: see above)
RULER_SETUP = {"4k": "4kv2"}          # the paper's RULER setup names: <items>_default_<length>, 4K as re-prepared
RULER_TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
               "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
RULER_CAP = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}     # NeMo-Skills' (RULER's) output tokens per task
RULER_REPO, RULER_PIN = "https://github.com/NVIDIA/RULER", "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
RULER_CORPORA = {   # sha256 of the corpora the paper's RULER items were drawn from; RULER downloads them anew
    "PaulGrahamEssays.json": "58e352531a80cef2d22c205dbebfbfd64a8afe55a32434de845f200718756c65",
    "english_words.json": "affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca",
    "hotpotqa.json": "e3da074df24e8369009918aa5cdbdd254dadcde4c63f7569d36afd6f2268caa8",
    "squad.json": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"}
UNITS_AT_ONCE = 13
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


def ns_env(a):
    """NeMo-Skills' subprocesses: its venv first on PATH (RULER's prepare calls `python` and `pip`), no proxy for the
    local server, no LiteLLM cost-map download."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env.update(PATH=os.path.dirname(os.path.abspath(a.ns_python)) + os.pathsep + env.get("PATH", ""),
               NO_PROXY=",".join(x for x in (env.get("NO_PROXY"), "127.0.0.1,localhost") if x), HYDRA_FULL_ERROR="1",
               LITELLM_LOCAL_MODEL_COST_MAP="True", PYTHONUNBUFFERED="1")
    env["no_proxy"] = env["NO_PROXY"]
    return env


def run(a, cmd, env=None, cwd=None, log=None):
    """One preparation / grading command: printed, then run (output to log when given); --dry-run prints only."""
    print(("%s" if a.dry_run else "[accuracy] %s") % shlex.join(cmd), flush=True)
    if a.dry_run:
        return
    out = open(log, "a") if log else None
    rc = subprocess.call(cmd, env=env, cwd=cwd, stdout=out, stderr=subprocess.STDOUT if out else None)
    if rc != 0:
        raise SystemExit("rc %d: %s%s" % (rc, shlex.join(cmd), "; see " + log if log else ""))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fixed_tokenizer(a, model):
    """DeepSeek-R1-Distill-Llama-8B's tokenizer.json and tokenizer_config.json with only tokenizer_class changed to
    PreTrainedTokenizerFast: loaded from a dir, it then reads tokenizer.json as is."""
    dest = os.path.abspath(os.path.join(a.out, "tokenizers", model.split("/")[-1]))
    if a.dry_run or os.path.exists(os.path.join(dest, "tokenizer_config.json")):
        return dest
    from huggingface_hub import hf_hub_download
    os.makedirs(dest, exist_ok=True)
    shutil.copyfile(hf_hub_download(model, "tokenizer.json"), os.path.join(dest, "tokenizer.json"))
    cfg = json.load(open(hf_hub_download(model, "tokenizer_config.json")))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    with open(os.path.join(dest, "tokenizer_config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return dest


def ruler_setup(family, length):
    return "%s_default_%s" % (family, RULER_SETUP.get(length, length))


def prepare(a, models, benches, data, env):
    """NeMo-Skills' prepare scripts for what is missing from its dataset dir (all of it under --dry-run); RULER at the
    paper's commit with its corpora (NeMo-Skills' own download) beside --out."""
    reasoning = [b for b in REASONING if b in benches and (a.dry_run or not os.path.exists(os.path.join(
        data, REASONING[b][0])))]
    if [b for b in reasoning if b != "livecodebench"]:
        run(a, [a.ns_python, "-m", "nemo_skills.dataset.prepare"] + [b for b in reasoning if b != "livecodebench"], env)
    if "livecodebench" in reasoning:
        run(a, [a.ns_python, "-m", "nemo_skills.dataset.prepare", "livecodebench"] + LCB_WINDOW, env)
    tests = os.path.join(data, "livecodebench", "tests")
    if "livecodebench" in benches and (a.dry_run or not os.path.exists(os.path.join(tests, "test_v5_2410_2502.jsonl"))):
        run(a, [a.ns_python, "-m", "nemo_skills.dataset.prepare", "livecodebench"] + LCB_WINDOW + [
            "--keep_all_columns", "--output_dir", tests], env)
    setups = sorted({(MODELS[m]["ruler"], L) for m in models for L in RULER_LENGTHS if "ruler_" + L in benches})
    todo = [(r, L) for r, L in setups if a.dry_run or not os.path.exists(os.path.join(data, "ruler", ruler_setup(r, L),
                                                                                       "__init__.py"))]
    work = os.path.abspath(os.path.join(a.out, "ruler"))
    src = os.path.join(work, "RULER")
    corpora = os.path.join(src, "scripts", "data", "synthetic", "json")
    if todo and not os.path.isdir(src):
        if not a.dry_run and subprocess.call(["git", "lfs", "version"], stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL) != 0:
            raise SystemExit("RULER keeps its word list in git LFS: install git-lfs (`git lfs install`) first")
        run(a, ["git", "clone", "-q", RULER_REPO, src])
        run(a, ["git", "-C", src, "checkout", "-q", RULER_PIN])
    if todo and (a.dry_run or not all(os.path.exists(os.path.join(corpora, f)) for f in RULER_CORPORA)):
        run(a, ["bash", "-c", "python download_paulgraham_essay.py && bash download_qa_dataset.sh"], env, cwd=corpora,
            log=os.path.join(work, "corpora.log"))     # NeMo-Skills' own command
    for f, want in RULER_CORPORA.items() if todo and not a.dry_run else ():
        if sha256(os.path.join(corpora, f)) != want:
            print("[accuracy] WARN %s differs from the paper's (sha256 %s...): its RULER items will differ" % (
                f, want[:12]), flush=True)
    for family, L in todo:
        setup = ruler_setup(family, L)
        tmp = os.path.join(work, setup)       # NeMo-Skills' --tmp_data_dir: <tmp>/RULER (here a link) + <tmp>/ruler_data
        if not a.dry_run:
            os.makedirs(tmp, exist_ok=True)
            if not os.path.exists(os.path.join(tmp, "RULER")):
                os.symlink(src, os.path.join(tmp, "RULER"))
        tok = (fixed_tokenizer(a, RULER_TOKENIZER[family]) if RULER_TOKENIZER[family] in FIX_TOKENIZER
               else RULER_TOKENIZER[family])
        run(a, [a.ns_python, "-m", "nemo_skills.dataset.prepare", "ruler", "--setup", setup, "--tokenizer_path", tok,
                "--max_seq_length", str(RULER_LENGTHS[L]), "--data_format", "default", "--tmp_data_dir", tmp], env,
            log=os.path.join(work, setup + ".log"))
    for family, L in setups:                 # DeepSeek-R1-Distill-Llama-8B's replies start with an empty thought
        if family != "r1_llama_8b":
            continue
        if a.dry_run:
            print("# then every reply of ruler/%s starts with %r" % (ruler_setup(family, L), NO_THINK))
            continue
        for task in RULER_TASKS:
            f = os.path.join(data, "ruler", ruler_setup(family, L), task, "test.jsonl")
            rows = [json.loads(line) for line in open(f) if line.strip()]
            if all(r["generation"].startswith(NO_THINK) for r in rows):
                continue
            for r in rows:
                if not r["generation"].startswith(NO_THINK):
                    r["generation"] = NO_THINK + r["generation"]
            with open(f + "-tmp", "w") as fo:
                fo.writelines(json.dumps(r) + "\n" for r in rows)
            os.replace(f + "-tmp", f)


def runs(a, bench):
    return a.runs or REASONING[bench][4]


def units(a, model, bench, data, root, tok):
    """[(output file, NeMo-Skills generate command)] of one benchmark: one per run (reasoning) or per task (RULER)."""
    m = MODELS[model]
    server = ["++server.base_url=http://127.0.0.1:%d/v1" % a.port, "++server.model=" + model, "++server.server_type=vllm"]
    tail = (["++tokenizer=" + tok] if tok else []) + (["++max_samples=%d" % a.max_samples] if a.max_samples else [])
    out = []
    if bench in REASONING:
        path, prompt = REASONING[bench][:2]
        sampling = ["++inference.temperature=0.6", "++inference.top_p=0.95", "++inference.top_k=%d" % m["top_k"],
                    "++inference.min_p=0", "++inference.tokens_to_generate=%d" % a.max_tokens] + (
                    ["++chat_template_kwargs.enable_thinking=true"] if m["thinking"] else []) + ["++parse_reasoning=False"]
        for k in range(runs(a, bench)):
            f = os.path.join(root, "eval-results", bench, "output-rs%d.jsonl" % k)
            out.append((f, [a.ns_python, "-m", "nemo_skills.inference.generate", "++skip_filled=True",
                            "++input_file=" + os.path.join(data, path), "++output_file=" + f,
                            "++inference.random_seed=%d" % k] + server + ["++prompt_config=" + prompt] + sampling + tail))
        return out
    setup = ruler_setup(MODELS[model]["ruler"], bench.split("_")[1])
    for task in RULER_TASKS:
        f = os.path.join(root, "eval-results", "ruler." + setup, "ruler.%s.%s" % (setup, task), "output.jsonl")
        out.append((f, [a.ns_python, "-m", "nemo_skills.inference.generate", "++skip_filled=True",
                        "++input_file=" + os.path.join(data, "ruler", setup, task, "test.jsonl"), "++output_file=" + f]
                    + server + ["++prompt_config=generic/default",
                                "++inference.tokens_to_generate=%d" % RULER_CAP[task.split("_")[0]],
                                "++start_assistant_response_key=generation", "++inference.endpoint_type=text",
                                "++inference.temperature=0"] + (
                        ["++chat_template_kwargs.enable_thinking=false"] if m["thinking"] else []) + tail))
    return out


def generate(a, name, todo, env, logs):
    """Every unit of one benchmark, up to UNITS_AT_ONCE at once; a failed unit is relaunched once (it resumes)."""
    t0 = time.time()

    def one(i):
        f, cmd = todo[i]
        log = os.path.join(logs, "%s_%02d.log" % (name, i))
        for _ in range(2):
            if os.path.exists(f):
                return 0
            os.makedirs(os.path.dirname(f), exist_ok=True)
            with open(log, "a") as lg:
                lg.write("$ %s\n" % shlex.join(cmd))
                lg.flush()
                rc = subprocess.call(cmd, env=env, stdout=lg, stderr=subprocess.STDOUT)
            if rc == 0:
                return 0
        raise SystemExit("%s: a NeMo-Skills generate failed twice (rc %d); see %s:\n%s" % (
            name, rc, log, open(log).read()[-3000:]))

    with concurrent.futures.ThreadPoolExecutor(UNITS_AT_ONCE) as ex:
        list(ex.map(one, range(len(todo))))
    print("[accuracy]   %s: %d unit(s) in %.1f min" % (name, len(todo), (time.time() - t0) / 60), flush=True)


def serve(a, model, arm, kind, kv_bytes, tok, root, benches, data, env):
    """One server: start, generate its benchmarks, stop. Returns its log (the pool probe reads it)."""
    backend, kv_dtype = ARMS[arm]
    over = yarn_overrides(model_config(model), 65536, 2.0) if kind == "ruler_64k" else None
    srv = [a.vllm, "serve", model, "--host", "127.0.0.1", "--port", str(a.port), "--attention-backend", backend,
           "--kv-cache-dtype", kv_dtype, "--block-size", "32",
           "--compilation-config", json.dumps({"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                                               "cudagraph_capture_sizes": CAPTURE_SIZES,
                                               "pass_config": {"fuse_attn_quant": False}}),
           "--max-model-len", "65536" if kind == "ruler_64k" else "40960"]
    srv += ["--kv-cache-memory-bytes", str(kv_bytes)] if kv_bytes else ["--gpu-memory-utilization", str(a.gpu_util)]
    srv += ["--hf-overrides", json.dumps(over)] if over else []
    srv += ["--reasoning-parser", MODELS[model]["parser"]] if kind == "reasoning" else []
    srv += ["--tokenizer", tok] if tok else []
    who = "%s / %s" % (model.split("/")[-1], LABEL[arm])
    jobs = [(b, units(a, model, b, data, root, tok)) for b in benches]
    if a.dry_run:
        print("\n# %s, %s server\n%s" % (who, kind, shlex.join(srv)))
        for b, todo in jobs:
            print("# %s: %d NeMo-Skills generate command(s), up to %d at once" % (b, len(todo), UNITS_AT_ONCE))
            print("\n".join(shlex.join(cmd) for _, cmd in todo))
        return ""
    if all(os.path.exists(f) for _, todo in jobs for f, _ in todo):
        print("[accuracy] %s: %s done" % (who, ", ".join(benches)), flush=True)
        return ""
    srv_log = os.path.join(root, "server_%s.log" % kind)
    print("[accuracy] %s %s server: %s" % (who, kind, shlex.join(srv)), flush=True)
    with open(srv_log, "a") as log:
        proc = subprocess.Popen(srv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_healthy(proc, a.port, srv_log)
        for b, todo in jobs:
            generate(a, b, todo, env, os.path.join(root, "logs"))
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    return open(srv_log).read()


def grade(a, model, arm, root, benches, data, env):
    """NeMo-Skills' evaluators and metrics over one arm's outputs (eval/accuracy/ns_evaluate.py, in its venv); returns
    {benchmark: metrics}."""
    jobs = []
    for b in benches:
        if b in REASONING:
            _, _, ev, split, _ = REASONING[b]
            cfg = dict(split=split, data_dir=data)
            if b == "livecodebench":
                cfg["test_file"] = os.path.join(data, "livecodebench", "tests", "test_v5_2410_2502.jsonl")
            files = [f for f, _ in units(a, model, b, data, root, None)]
            jobs.append(dict(name=b, eval_type=ev, eval_config=cfg, files=files,
                             metrics=os.path.join(root, "eval-results", b, "accuracy_metrics.json")))
            continue
        for task, (f, _) in zip(RULER_TASKS, units(a, model, b, data, root, None)):
            jobs.append(dict(name="%s.%s" % (b, task), eval_type="ruler", files=[f],
                             eval_config=dict(match_type="part" if task.startswith("qa") else "all", split="test",
                                              data_dir=data),
                             metrics=os.path.join(os.path.dirname(f), "accuracy_metrics.json")))
    path = os.path.join(root, "grading_jobs.json")
    if not a.dry_run:
        with open(path, "w") as f:
            json.dump(jobs, f, indent=1)
    if a.dry_run:
        print("\n# %s / %s: grading (%d jobs in %s)" % (model.split("/")[-1], LABEL[arm], len(jobs), path))
    run(a, [a.ns_python, os.path.join(os.path.dirname(os.path.abspath(__file__)), "accuracy", "ns_evaluate.py"), path],
        env, log=os.path.join(root, "grading.log"))
    if a.dry_run:
        return {}
    return {j["name"]: json.load(open(j["metrics"]))["metrics"][j["name"]] for j in jobs}


def cells(a, metrics, benches):
    """The table's numbers for one arm: {benchmark: (mean, std err)} and {RULER length: (13-task mean, tasks)}."""
    res = {}
    for b in benches:
        if b in REASONING:
            n = runs(a, b)
            mode, sc = ("pass@1[avg-of-%d]" % n) if n > 1 else "pass@1", SCORE[REASONING[b][2]]
            m = metrics[b][mode]
            se = (m.get(sc + "_statistics") or {}).get("std_err_across_runs")
            res[b] = dict(mode=mode, mean=m[sc], std_err=None if se is None else 100.0 * se, runs=n)
        else:
            tasks = {t: metrics["%s.%s" % (b, t)]["pass@1"]["accuracy"] for t in RULER_TASKS}
            res[b] = dict(mean=sum(tasks.values()) / len(tasks), tasks=tasks)
    return res


def summary(a, models, arms, benches, results, kv):
    reasoning = [b for b in REASONING if b in benches]
    ruler = [b for b in benches if b.startswith("ruler_")]
    head = "%-28s %-20s" % ("model", "decode kernel") + "".join("%15s" % COLUMN[b] for b in reasoning) + (
        "%8s" % "Avg" if reasoning else "") + "".join("%8s" % b.split("_")[1].upper() for b in ruler) + (
        "%8s" % "Avg" if ruler else "")
    lines = ["accuracy: pass@1 %% ± std err across runs (%s); RULER: mean over 13 tasks%s" % (
        ", ".join("%s x%d" % (COLUMN[b], runs(a, b)) for b in reasoning) or "-",
        "; first %d problems / prompts" % a.max_samples if a.max_samples else ""), head]
    for model in models:
        for arm in [x for x in TABLE_ORDER if x in arms]:
            r = results.get(model, {}).get(arm, {})
            row = "%-28s %-20s" % (model.split("/")[-1], LABEL[arm])
            for b in reasoning:
                c = r.get(b)
                row += "%15s" % ("-" if not c else "%.2f ± %.2f" % (c["mean"], c["std_err"]) if c["std_err"] is not None
                                 else "%.2f" % c["mean"])
            if reasoning:
                row += "%8s" % ("%.2f" % (sum(r[b]["mean"] for b in reasoning) / len(reasoning))
                                if all(b in r for b in reasoning) else "-")
            row += "".join("%8s" % ("%.2f" % r[b]["mean"] if b in r else "-") for b in ruler)
            if ruler:
                row += "%8s" % ("%.2f" % (sum(r[b]["mean"] for b in ruler) / len(ruler)) if all(b in r for b in ruler)
                                else "-")
            lines.append(row)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "accuracy.json"), "w") as f:
        json.dump(dict(models=models, arms=arms, benchmarks=benches, runs={b: runs(a, b) for b in reasoning},
                       max_samples=a.max_samples, max_tokens=a.max_tokens, kv_cache_memory_bytes=kv, results=results),
                  f, indent=1)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=",".join(MODELS), help="comma list of %s" % ", ".join(MODELS))
    ap.add_argument("--arms", default="ours,nvfp4", help="comma list of %s" % ", ".join(ARMS))
    ap.add_argument("--benchmarks", default="math-500,aime25,gpqa,livecodebench,ruler",
                    help="comma list of %s, ruler_<4k|8k|16k|32k|64k>; ruler = every length" % ", ".join(REASONING))
    ap.add_argument("--runs", type=int, default=0, help="runs per reasoning benchmark (0: the paper's 10, AIME25 50)")
    ap.add_argument("--max-samples", type=int, default=0, help="only the first N problems / RULER prompts (0: all)")
    ap.add_argument("--max-tokens", type=int, default=32768, help="the reasoning output cap (RULER keeps its own)")
    ap.add_argument("--ns-python", default=os.environ.get("NS_PYTHON", ".venv-nemo-skills/bin/python"),
                    help="the python of NeMo-Skills' venv (eval/accuracy/requirements.txt; env NS_PYTHON)")
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=0,
                    help="every server's KV pool (0: probed per model by its first server)")
    ap.add_argument("--gpu-util", type=float, default=0.96, help="the probing server's --gpu-memory-utilization")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vllm", default="vllm", help="the vllm CLI")
    ap.add_argument("--out", default="accuracy")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    a = ap.parse_args()
    models, arms = a.models.split(","), a.arms.split(",")
    benches = []
    for b in a.benchmarks.split(","):
        benches += ["ruler_" + L for L in RULER_LENGTHS] if b == "ruler" else [b]
    if any(m not in MODELS for m in models):
        ap.error("models must be among %s" % ", ".join(MODELS))
    if any(arm not in ARMS for arm in arms):
        ap.error("arms must be among %s" % ", ".join(ARMS))
    if any(b not in REASONING and not (b.startswith("ruler_") and b[len("ruler_"):] in RULER_LENGTHS) for b in benches):
        ap.error("benchmarks must be among %s, ruler, ruler_<%s>" % (", ".join(REASONING), "|".join(RULER_LENGTHS)))
    if not os.path.exists(a.ns_python) and not a.dry_run:
        ap.error("no NeMo-Skills python at %s: build its venv (eval/README.md) or pass --ns-python" % a.ns_python)
    a.out = os.path.abspath(a.out)
    settings = dict(max_samples=a.max_samples, max_tokens=a.max_tokens)
    sp = os.path.join(a.out, "settings.json")
    if os.path.exists(sp) and json.load(open(sp)) != settings:
        raise SystemExit("%s holds outputs generated with %s: use another --out" % (a.out, open(sp).read().strip()))
    if not a.dry_run:
        os.makedirs(a.out, exist_ok=True)
        with open(sp, "w") as f:
            json.dump(settings, f)
    env = ns_env(a)
    if os.path.exists(a.ns_python):
        data = subprocess.check_output([a.ns_python, "-c", "import os, nemo_skills; print(os.path.join(os.path.dirname("
                                        "nemo_skills.__file__), 'dataset'))"], env=env, text=True).strip()
    else:
        data = "<nemo_skills>/dataset"
    print(("# " if a.dry_run else "[accuracy] ") + "NeMo-Skills dataset dir: " + data, flush=True)
    prepare(a, models, benches, data, env)
    kinds = [("reasoning", [b for b in benches if b in REASONING]),
             ("ruler", [b for b in benches if b.startswith("ruler_") and b != "ruler_64k"]),
             ("ruler_64k", [b for b in benches if b == "ruler_64k"])]
    results, kv = {}, {}
    for model in models:
        tok = fixed_tokenizer(a, model) if model in FIX_TOKENIZER else None
        kv[model] = a.kv_cache_memory_bytes
        for arm in sorted(arms, key=lambda x: x != "nvfp4"):  # trtllm-gen (NVFP4) first: it probes the pool when none is given
            root = os.path.join(a.out, model.split("/")[-1], arm)
            if not a.dry_run:
                os.makedirs(os.path.join(root, "logs"), exist_ok=True)
            for kind, bs in kinds:
                if not bs:
                    continue
                log = serve(a, model, arm, kind, kv[model], tok, root, bs, data, env)
                if not kv[model] and log:
                    kv[model] = pool_bytes(log)
                    print("[accuracy] %s: KV pool pinned at %d bytes (%.2f GiB)" % (
                        model, kv[model], kv[model] / 2**30), flush=True)
                elif not kv[model] and a.dry_run:
                    kv[model] = "<pool of the first server>"
            metrics = grade(a, model, arm, root, benches, data, env)
            if a.dry_run:
                continue
            results.setdefault(model, {})[arm] = cells(a, metrics, benches)
            summary(a, models, arms, benches, results, kv)
    if not a.dry_run:
        print("\n".join(summary(a, models, arms, benches, results, kv)), flush=True)


if __name__ == "__main__":
    sys.exit(main())
