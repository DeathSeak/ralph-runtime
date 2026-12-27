"""ralph_gpu — Zero-repack CUDA & Triton 2-bit GPU engine for RalphForCausalLM (.ralph)."""

from __future__ import annotations

from .kv_cache import MAX_KV_BYTES, RalphGpuKvCache
from .loader import (
    ALIGN_BYTES,
    DTYPE_F16,
    DTYPE_F32,
    DTYPE_Q2_ARM7_M8,
    DTYPE_Q2_ARM10,
    DTYPE_Q2_ARM10_SPARSE_ROW,
    DTYPE_Q8_0,
    HEADER_SIZE,
    MAGIC,
    RECORD_SIZE,
    VERSION,
    LayerGpuWeights,
    Q2Arm7M8Tensor,
    Q2Arm10Tensor,
    Q2SparseRowTensor,
    Q8_0Tensor,
    RalphGpuWeights,
    RalphMetadata,
    VerifyMode,
    load_ralph_gpu,
)
from .reference import RalphGpuReference

__all__ = [
    "MAGIC",
    "VERSION",
    "HEADER_SIZE",
    "RECORD_SIZE",
    "ALIGN_BYTES",
    "MAX_KV_BYTES",
    "DTYPE_F32",
    "DTYPE_F16",
    "DTYPE_Q8_0",
    "DTYPE_Q2_ARM10",
    "DTYPE_Q2_ARM10_SPARSE_ROW",
    "DTYPE_Q2_ARM7_M8",
    "VerifyMode",
    "RalphMetadata",
    "Q2Arm10Tensor",
    "Q2Arm7M8Tensor",
    "Q2SparseRowTensor",
    "Q8_0Tensor",
    "LayerGpuWeights",
    "RalphGpuWeights",
    "load_ralph_gpu",
    "RalphGpuKvCache",
    "RalphGpuReference",
]


def __getattr__(name: str):
    import importlib

    if name in ("RalphGpuModel", "SamplingParams", "GpuWorkspace", "ForwardStats"):
        _model = importlib.import_module(".model", __name__)
        return getattr(_model, name)
    if name == "_C":
        return importlib.import_module("._C", __name__)
    raise AttributeError(f"module 'ralph_gpu' has no attribute {name!r}")
