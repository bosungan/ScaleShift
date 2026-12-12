# Evaluation

Run these from the repository root, after the [Installation](../README.md#installation) in the main README.

## kernel_eval.py

```bash
python eval/kernel_eval.py
```

- Times one layer of decode attention: ScaleShift against trtllm-gen's NVFP4 / FP8 / BF16 kernels, batch 1–64 × context 8K–256K (kv heads 8, qo heads 32, head dim 128, page 32)
- Options: `--bs`, `--ctx`, `--kv-heads`, `--qo-heads`, `--head-dim` and `--page` pick other cells and shapes; `--refs` picks the trtllm-gen kernels
- Output: per cell the time, the speedup over trtllm-gen (NVFP4), bandwidth utilization and PASS / FAIL against an fp32 reference, then the paper's geomean speedups; `--csv` saves the table

## e2e_latency.py

```bash
python eval/e2e_latency.py
```

- Measures vLLM's decoding step time: Qwen3-8B, 64K-token prompts, 1K output tokens, batch 1 / 4 / 16 / 32
- Options: `--model`, `--batches`, `--arms` (ScaleShift, vLLM's own NVFP4 path, FP8, BF16; the first two by default)
- Output: the step time per arm and batch, saved as JSON with a summary.txt in `e2e_latency/`

## e2e_throughput.py

```bash
python eval/e2e_throughput.py
```

- Sends AIME25 ×16 (480 requests) at once to `vllm serve`
- Options: `--model`, `--arms` (ScaleShift, vLLM's own NVFP4 path, FP8, BF16; the first two by default), `--num-prompts`
- Output: output tokens/s and makespan per arm, saved as JSON with a summary.txt in `e2e_throughput/`

## accuracy_eval.py

```bash
python eval/accuracy_eval.py
```

- Runs the paper's accuracy table with NeMo-Skills' prompts and graders against `vllm serve`: MATH-500 ×10, AIME25 ×50, GPQA-Diamond ×10 and LiveCodeBench v5 ×10 (thinking on, up to 32,768 output tokens), and RULER's 13 tasks at 4K–64K (greedy, thinking off), on Qwen3-8B, DeepSeek-R1-Distill-Llama-8B and Qwen3-30B-A3B-FP8
- Options: `--models`, `--arms` (ScaleShift, vLLM's own NVFP4 path, FP8, BF16; the first two by default), `--benchmarks`; `--runs`, `--max-samples` and `--max-tokens` for a quick check; `--dry-run` prints every command
- Output: pass@1 with its standard error across runs and each RULER length's 13-task mean, per model and arm, saved as JSON with a summary.txt laid out as the paper's accuracy table in `accuracy/`; each model and arm takes 3–6 hours on a B200 (BF16 the longest), so the default run takes about a day
- Setup: NeMo-Skills runs in its own venv, `python3.12 -m venv .venv-nemo-skills && .venv-nemo-skills/bin/pip install --no-deps -r eval/accuracy/requirements.txt`; GPQA-Diamond is gated on Hugging Face (accept its terms and log in), RULER needs git-lfs and wget, and LiveCodeBench runs the generated programs on this machine

## Notes

- The paper's numbers were measured on a B200 with the SM clock locked: `sudo nvidia-smi -lgc 1965`
- The model and the dataset download into `HF_HOME` on the first run; to run offline, `hf download Qwen/Qwen3-8B` and `hf download opencompass/AIME2025 --repo-type dataset` first, then set `HF_HUB_OFFLINE=1`
