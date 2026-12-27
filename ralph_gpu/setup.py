#!/usr/bin/env python3
"""
setup.py — Build configuration for `ralph_gpu._C` (CUDA C++ quantized GEMV & fused Ralph ops).

Targets Turing (sm_75, Kaggle 2x T4) through Hopper (sm_90+PTX) including Ada (sm_89).
Strict IEEE-754 precision: -O3 WITHOUT --use_fast_math, zero BF16 intrinsics.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import List

from setuptools import find_packages, setup


def _detect_cuda_home() -> str | None:
    for var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(var)
        if val and (Path(val) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")).exists():
            return val
    if os.name == "nt":
        base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        preferred = base / "v13.5"
        if (preferred / "bin" / "nvcc.exe").exists():
            return str(preferred)
        if base.exists():
            cands = sorted(base.glob("v1[23].*"), reverse=True)
            for cand in cands:
                if (cand / "bin" / "nvcc.exe").exists():
                    return str(cand)
    else:
        for cand in ("/usr/local/cuda", "/usr/local/cuda-13.5", "/usr/local/cuda-12.8"):
            if (Path(cand) / "bin" / "nvcc").exists():
                return cand
    return None


def _configure_cuda_env() -> None:
    cuda_home = _detect_cuda_home()
    if cuda_home:
        os.environ.setdefault("CUDA_HOME", cuda_home)
        os.environ.setdefault("CUDA_PATH", cuda_home)
        cuda_bin = str(Path(cuda_home) / "bin")
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        if cuda_bin not in path_parts:
            os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")

    arch_list = os.environ.get("RALPH_CUDA_ARCH_LIST", "7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX")
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
    if os.name == "nt" and os.environ.get("VCToolsInstallDir"):
        os.environ.setdefault("DISTUTILS_USE_SDK", "1")


def _build_extensions() -> List:
    _configure_cuda_env()
    from torch.utils.cpp_extension import CUDAExtension

    csrc_dir = Path(__file__).resolve().parent / "ralph_gpu" / "csrc"
    sources: List[str] = [
        str((csrc_dir / "bindings.cpp").relative_to(Path(__file__).resolve().parent)),
        str((csrc_dir / "ralph_gemv_q2.cu").relative_to(Path(__file__).resolve().parent)),
    ]
    has_ops = (csrc_dir / "ralph_ops.cu").exists()
    if has_ops:
        sources.append(str((csrc_dir / "ralph_ops.cu").relative_to(Path(__file__).resolve().parent)))

    if os.name == "nt":
        cxx_flags = ["/O2", "/std:c++20", "/Zc:preprocessor", "/DNOMINMAX"]
        nvcc_flags = [
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-DNOMINMAX",
            "-Xcompiler=/O2",
            "-Xcompiler=/std:c++20",
            "-Xcompiler=/Zc:preprocessor",
        ]
        if os.environ.get("RALPH_NVCC_ALLOW_UNSUPPORTED", "0") == "1":
            nvcc_flags.append("-allow-unsupported-compiler")
    else:
        cxx_flags = ["-O3", "-std=c++20"]
        nvcc_flags = [
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
        ]

    if has_ops:
        cxx_flags.append("-DRALPH_HAS_OPS=1" if os.name != "nt" else "/DRALPH_HAS_OPS=1")
        nvcc_flags.append("-DRALPH_HAS_OPS=1")

    return [
        CUDAExtension(
            name="ralph_gpu._C",
            sources=sources,
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": nvcc_flags,
            },
        )
    ]


def main() -> None:
    from torch.utils.cpp_extension import BuildExtension

    setup(
        name="ralph-gpu",
        version="0.1.0",
        packages=find_packages(include=["ralph_gpu*"]),
        ext_modules=_build_extensions(),
        cmdclass={"build_ext": BuildExtension.with_options(use_ninja=bool(shutil.which("ninja")))},
    )


if __name__ == "__main__":
    main()
