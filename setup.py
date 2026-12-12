"""Builds and installs scaleshift: the NVFP4 decode attention (scaleshift._C), the cache writer and the prefill gather (_cache).

    pip install -r requirements.txt                                  # the paper's environment, in a fresh venv
    CUDA_HOME=/usr/local/cuda pip install . --no-build-isolation     # `pip install -e .` for development

Build needs torch, nvcc (CUDA 13.0+) and ninja; no network or git. CUTLASS 4.8.1 and CCCL 3.4.3 (cuda::ptx) are the git
submodules third_party/cutlass and third_party/cccl (clone with --recursive, or run `git submodule update --init`); the CCCL
headers go ahead of the toolkit's own. Both extensions are fat binaries for sm_100a (B200) and sm_103a (B300), GENCODE below,
built with -gencode (never -arch, which drops the `a`).
The 36 kernel translation units are written into build/generated from KERNELS below. Adding a kernel means one entry in
KERNELS plus one declaration and one table row in csrc/decode/runner.cu; a declared kernel with no translation unit is an
undefined symbol at link time.
"""
import os
import pathlib

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join(HERE, "csrc")
BUILD = os.path.join(HERE, "build")
GENCODE = ["-gencode=arch=compute_100a,code=sm_100a", "-gencode=arch=compute_103a,code=sm_103a"]

# (group tile rows, head dim) x schedule x page: Q{group}H{head_dim}P{page}_{schedule}
SHAPES = ((8, 128), (8, 256), (16, 128), (16, 256))
SCHEDULES = ("Persistent", "MultiCtasKv", "MultiCtasKvCga")
PAGES = (16, 32, 64)
KERNELS = [(g, hd, pg, sc) for g, hd in SHAPES for sc in SCHEDULES for pg in PAGES]

def third_party(name):
    """third_party/<name>, a submodule: checked out, or one line saying how."""
    d = os.path.join(HERE, "third_party", name)
    if not os.path.isdir(d) or not os.listdir(d):
        raise SystemExit("third_party/%s is empty: run `git submodule update --init` (or clone with --recursive)" % name)
    return d


def include_dirs():
    cutlass = os.path.join(third_party("cutlass"), "include")
    root = third_party("cccl")   # ahead of the toolkit's own CCCL: cuda::ptx needs 3.4.3
    cccl = [os.path.join(root, "libcudacxx", "include"), os.path.join(root, "cub"), os.path.join(root, "thrust")]
    return cutlass, cccl


def kernel_sources():
    """The kernel TUs, two lines each, written (when they differ) into build/generated."""
    out = os.path.join(BUILD, "generated")
    os.makedirs(out, exist_ok=True)
    paths = []
    for g, hd, pg, sc in KERNELS:
        name = "Q%dH%dP%d_%s" % (g, hd, pg, sc)
        text = ('#include "kernel.cuh"\n\n__global__ __launch_bounds__(scaleshift::Roles::kCtaThreads, 1)\n'
                'void %s(const __grid_constant__ DecodeParams p)\n'
                '{\n    scaleshift::decode_body<scaleshift::make_config(%d, %d, %d, scaleshift::Sched::%s)>(p);\n}\n' % (name, g, hd, pg, sc))
        path = pathlib.Path(out, name + ".cu")
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        paths.append(str(path))
    return paths


cutlass_inc, cccl_incs = include_dirs()
CACHE_SOURCES = [os.path.join(CSRC, "cache", f) for f in ("bindings.cpp", "kv_writer.cu", "prefill_gather.cu")]
setup(
    name="scaleshift",
    version="0.1.0",
    description="NVFP4 KV-cache decode attention for Blackwell datacenter GPUs (sm_100a, sm_103a)",
    license="MIT",
    package_dir={"": "python"},
    packages=["scaleshift"],
    python_requires=">=3.9",
    # the attention backend (scaleshift.vllm_backend) for vLLM 0.31 (requirements.txt), selected by
    # --attention-backend SCALESHIFT once vLLM has run its general plugins
    entry_points={"vllm.general_plugins": ["scaleshift = scaleshift.vllm_backend:register"]},
    ext_modules=[
        CUDAExtension(
            "scaleshift._C",
            [os.path.join(CSRC, "bindings.cpp"), os.path.join(CSRC, "decode", "runner.cu")] + kernel_sources(),
            include_dirs=[CSRC, os.path.join(CSRC, "decode"), cutlass_inc],
            extra_compile_args={
                "cxx": ["-O2", "-std=c++17"],
                # flush-to-zero and approximate division, so exp2f / 1.0f / x are one MUFU each
                "nvcc": GENCODE + ["-std=c++20", "--expt-relaxed-constexpr", "-ftz=true", "-prec-div=false"]
                        + ["-I" + d for d in cccl_incs]}),
        # the cache writer and the prefill gather: a bitwise contract with vLLM's NVFP4 cache bytes, so their own flags --
        # no fast math (the decode's -ftz / -prec-div=false would change the quantizer's arithmetic)
        CUDAExtension(
            "scaleshift._cache", CACHE_SOURCES,
            extra_compile_args={"cxx": ["-O2", "-std=c++17"],
                                "nvcc": GENCODE + ["-O2", "-std=c++17"]}),
    ],
    cmdclass={"build_ext": BuildExtension},
)
