<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <img alt="ScaleShift" src="assets/logo.png" width="480">
  </picture>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.20134"><img src="https://img.shields.io/badge/arXiv-2612.20134-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/GPU-B200%20%7C%20B300-76B900.svg" alt="GPU: B200 | B300">
  <img src="https://img.shields.io/badge/CUDA-13.0%2B-76B900.svg" alt="CUDA 13.0+">
  <img src="https://img.shields.io/badge/vLLM-0.31.0-30A2FF.svg" alt="vLLM 0.31.0">
</p>

<p align="center"><a href="#installation">Installation</a> · <a href="#benchmark">Benchmark</a> · <a href="#citation">Citation</a></p>

**ScaleShift** is a decode attention kernel for the NVFP4 KV cache that serving engines use on the NVIDIA Blackwell datacenter GPU (B200, B300).
It needs no new quantization: K and V are quantized token by token as in vLLM, SGLang and TensorRT-LLM, with FP8
queries. It runs up to 1.50× faster than trtllm-gen at up to 93 % of peak memory bandwidth, with comparable accuracy,
and plugs into vLLM as an attention backend. All experiments were run on a B200.

## Overview

<p align="center"><img src="assets/overview.png" alt="One KV tile through ScaleShift: two mixed-precision MMAs read the FP4 K and V, and only the scales move" width="800"></p>

The decode attention kernel that serving engines use for NVFP4 KV caches on the Blackwell datacenter GPU (trtllm-gen) is no longer memory-bound.
Two steps on the SMs hold it back:

- **Dequantization**: every K and V element detours through registers (SMEM load → scale multiply → TMEM store). The multiply is one fused `QMUL4` per four elements; the loads, stores and address math dominate.
- **Softmax**: each row's scores span 128 TMEM lanes but a warp reaches only 32, so the running maximum needs a cross-warp reduction and a barrier every tile, plus rescaling of the running sum and output.

ScaleShift removes both:

- **Move the Scale, Not the Data**: raw FP4 K and V go straight into mixed-precision MMAs; the block scales are applied to the per-block QKᵀ partial results and folded into the probabilities before PV.
- **Move the Scale, Not the Max**: softmax uses a fixed maximum and stores the probabilities in FP8 divided by a power-of-two scale, which the kernel raises in-kernel when they would grow large enough to overflow; the block-scaled PV MMA multiplies the scale back, so nothing is rescaled.

Implementation details: [csrc/README.md](csrc/README.md).

## Requirements

- GPU: B200, B300 (sm_100a or sm_103a)
- Driver: CUDA 13 capable (>= 580)
- CUDA toolkit: 13.0+
- g++: 11+
- Python: 3.9+

## Installation

```bash
git clone --recursive https://github.com/bosungan/ScaleShift.git
cd ScaleShift
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
CUDA_HOME=/usr/local/cuda pip install . --no-build-isolation
```

## Supported configurations

| | |
|---|---|
| Architecture | sm_100a, sm_103a |
| Query-group size (qo heads / kv heads) | 1 to 16 |
| Head dim | 128 or 256 (the decode, the writer and the gather) |
| Page size (vLLM `--block-size`) | 16, 32 or 64 |
| KV cache | NVFP4, in the in-page layout written by `write_kv(inpage=True)` |
| CUDA graphs | decode replay verified bitwise against eager launches at head dims 128 and 256 |

## Benchmark

### Kernel

<p align="center"><img src="assets/kernel_sweep.png" alt="Speedup over trtllm-gen (NVFP4) at batch 1 to 64 and context 8K to 256K: trtllm-gen (BF16), trtllm-gen (FP8), trtllm-gen (NVFP4) and ScaleShift" width="800"></p>

### Decoding latency (Qwen3-8B, 64K ISL / 1K OSL)

| Batch | trtllm-gen (BF16) | trtllm-gen (FP8) | trtllm-gen (NVFP4) | **ScaleShift** |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.91× | 1.00× | 1.00× | **1.02×** |
| 4 | 0.72× | 0.96× | 1.00× | **1.10×** |
| 16 | 0.53× | 0.89× | 1.00× | **1.23×** |
| 32 | OOM | 0.84× | 1.00× | **1.20×** |

### End-to-end throughput (Qwen3-8B, AIME25)

| | trtllm-gen (BF16) | trtllm-gen (FP8) | trtllm-gen (NVFP4) | **ScaleShift** |
|---|:---:|:---:|:---:|:---:|
| Output tokens/s | 3,327 | 6,014 | 7,407 | **8,508** |
| vs trtllm-gen (NVFP4) | 0.45× | 0.81× | 1.00× | **1.15×** |

### Accuracy

| Model | Decode kernel | MATH-500 | AIME25 | GPQA-D | LCB v5 | RULER 64K |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Qwen3-8B | trtllm-gen (NVFP4) | 95.76<sub>±0.16</sub> | 64.20<sub>±0.80</sub> | 56.87<sub>±0.57</sub> | 55.90<sub>±0.78</sub> | 79.99 |
|  | **ScaleShift** | 95.62<sub>±0.15</sub> | 64.80<sub>±0.80</sub> | 58.59<sub>±0.64</sub> | 56.33<sub>±0.52</sub> | 80.37 |
| Llama-3.1-8B | trtllm-gen (NVFP4) | 81.06<sub>±0.39</sub> | 32.53<sub>±0.73</sub> | 46.67<sub>±0.95</sub> | 36.39<sub>±0.36</sub> | 57.94 |
|  | **ScaleShift** | 81.34<sub>±0.40</sub> | 33.00<sub>±0.85</sub> | 46.36<sub>±0.69</sub> | 36.63<sub>±0.73</sub> | 57.27 |
| Qwen3-30B-A3B-FP8 | trtllm-gen (NVFP4) | 96.48<sub>±0.13</sub> | 65.47<sub>±0.63</sub> | 59.90<sub>±0.78</sub> | 58.07<sub>±0.43</sub> | 73.24 |
|  | **ScaleShift** | 96.16<sub>±0.17</sub> | 67.13<sub>±0.74</sub> | 60.96<sub>±0.53</sub> | 58.92<sub>±0.95</sub> | 74.23 |

Full evaluation results are in the paper. To run the kernel and end-to-end evaluations, see [eval/README.md](eval/README.md).

## Citation

```bibtex
@article{an2026scaleshift,
  title   = {ScaleShift: Shifting Block Scales to Accelerate Decode Attention on NVFP4 KV Caches},
  author  = {An, Bosung and Son, Donghwee and Kim, Jae-Joon},
  journal = {arXiv preprint arXiv:2612.20134},
  year    = {2026}
}
```
