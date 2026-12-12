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

## Notes

- The paper's numbers were measured on a B200 with the SM clock locked: `sudo nvidia-smi -lgc 1965`
- The model and the dataset download into `HF_HOME` on the first run; to run offline, `hf download Qwen/Qwen3-8B` and `hf download opencompass/AIME2025 --repo-type dataset` first, then set `HF_HUB_OFFLINE=1`
