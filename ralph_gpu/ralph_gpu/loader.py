"""
loader.py — Zero-repack `.ralph` v1 (`RLPH0001`) GPU container loader.

Mirrors every trust-boundary check in `ralph-engine/src/format.rs`:
  - Strict magic, version, header size, 64B alignment, and metadata/tensor caps
  - Mandatory header+meta+table SHA-256 AND payload SHA-256 in VerifyMode.STRICT
  - Overlapping tensor interval sweep + duplicate/shape/dtype checks
  - Finite FP16 scale bitmask scan (`(u16 & 0x7C00) != 0x7C00`) + finite F32 checks
  - Zero-repack pinned async H2D copy to GPU (`uint8` / `int32`-viewed `u32` / `float16` / `float32`)
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import stat
import struct
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

MAGIC_V1 = b"RLPH0001"
MAGIC_V2 = b"RLPH0002"
MAGIC = MAGIC_V1
VERSION_V1 = 1
VERSION_V2 = 2
VERSION = VERSION_V1
HEADER_SIZE = 128
RECORD_SIZE = 128
ALIGN_BYTES = 64
MAX_METADATA_LEN = 16 * 1024 * 1024
MAX_NUM_TENSORS = 65_536
MAX_ATTNRES_BLOCKS = 64

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8_0 = 2
DTYPE_Q2_ARM10 = 3
DTYPE_Q2_ARM10_SPARSE_ROW = 4
DTYPE_Q2_ARM7_M8 = 5
DTYPE_Q2_ARM10_G256 = 6
DTYPE_Q2_ARM7_M8_G256 = 7
DTYPE_Q6_K = 8
DTYPE_Q4_0 = 9
VALID_DTYPES = {
    DTYPE_F32,
    DTYPE_F16,
    DTYPE_Q8_0,
    DTYPE_Q2_ARM10,
    DTYPE_Q2_ARM10_SPARSE_ROW,
    DTYPE_Q2_ARM7_M8,
    DTYPE_Q2_ARM10_G256,
    DTYPE_Q2_ARM7_M8_G256,
    DTYPE_Q6_K,
    DTYPE_Q4_0,
}


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    if align <= 0:
        raise ValueError(f"align must be > 0, got {align}")
    return ((n + align - 1) // align) * align


def is_supported_fullh_dim(d: int) -> bool:
    return (
        d in (512, 768, 1024, 1536, 2048, 3072, 4096)
        or (64 <= d <= 4096 and (d & (d - 1)) == 0)
        or (d >= 256 and (d % 256) == 0)
    )


def _reject_nonfinite_json(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {val!r} is forbidden in .ralph metadata")


def _req_bool(d: Dict[str, Any], k: str) -> bool:
    v = d[k]
    if not isinstance(v, bool):
        raise ValueError(f"Metadata field {k!r} must be bool, got {type(v).__name__}")
    return v


def _req_int(d: Dict[str, Any], k: str, default: Optional[int] = None) -> int:
    v = d.get(k, default)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"Metadata field {k!r} must be int, got {type(v).__name__}")
    return int(v)


def _req_float(d: Dict[str, Any], k: str) -> float:
    v = d[k]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"Metadata field {k!r} must be numeric, got {type(v).__name__}")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Metadata field {k!r} must be finite, got {fv}")
    return fv


def _req_str(d: Dict[str, Any], k: str) -> str:
    v = d[k]
    if not isinstance(v, str):
        raise ValueError(f"Metadata field {k!r} must be str, got {type(v).__name__}")
    return v


def _open_readonly_file(path: Path):
    """Open file read-only without write-sharing on Windows where possible to mitigate TOCTOU."""
    if os.name == "nt":
        try:
            import ctypes
            import msvcrt

            GENERIC_READ = 0x80000000
            FILE_SHARE_READ = 0x00000001
            OPEN_EXISTING = 3
            FILE_ATTRIBUTE_NORMAL = 0x00000080
            INVALID_HANDLE = ctypes.c_void_p(-1).value

            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            k32.CreateFileW.argtypes = [
                ctypes.c_wchar_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            k32.CreateFileW.restype = ctypes.c_void_p
            handle = k32.CreateFileW(
                str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None
            )
            if handle == INVALID_HANDLE or handle is None:
                raise OSError(f"CreateFileW failed for {path}: winerror={ctypes.GetLastError()}")
            try:
                fd = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | getattr(os, "O_BINARY", 0))
            except Exception:
                k32.CloseHandle(handle)
                raise
            return os.fdopen(fd, "rb")
        except OSError:
            raise
        except Exception:
            pass
    return open(path, "rb")


class VerifyMode(str, Enum):
    STRICT = "strict"
    FAST_LOCAL = "fast_local"


@dataclass
class RalphMetadata:
    model_type: str
    format_version: int
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    swa_window_size: int
    global_attn_every: int
    use_block_attnres: bool
    use_value_residual: bool
    use_oga: bool
    canon_sites: str
    canon_kernel_size: int
    ffn_type: str
    tie_word_embeddings: bool
    quant_recipe: str
    use_fullh: bool
    rademacher_seed: int
    bos_token_id: int = 0
    eos_token_id: int = 0
    quant_group_size: int = 0
    use_qk_norm: bool = True
    use_sub_norm: bool = True
    use_rope_on_global: bool = False
    attention_multiplier: float = 0.0
    embedding_multiplier: float = 1.0
    residual_multiplier: float = 1.0
    logits_scaling: float = 1.0
    arch_ext: Dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RalphMetadata":
        req = (
            "model_type",
            "format_version",
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rms_norm_eps",
            "rope_theta",
            "max_position_embeddings",
            "swa_window_size",
            "global_attn_every",
            "use_block_attnres",
            "use_value_residual",
            "use_oga",
            "canon_sites",
            "canon_kernel_size",
            "ffn_type",
            "tie_word_embeddings",
            "quant_recipe",
            "use_fullh",
            "rademacher_seed",
        )
        missing = [k for k in req if k not in d]
        if missing:
            raise ValueError(f"Metadata missing required fields: {missing}")

        def _opt_float(k: str, default: float) -> float:
            if k not in d:
                return default
            return _req_float(d, k)

        def _opt_bool(k: str, default: bool) -> bool:
            if k not in d:
                return default
            return _req_bool(d, k)

        return cls(
            model_type=_req_str(d, "model_type"),
            format_version=_req_int(d, "format_version"),
            vocab_size=_req_int(d, "vocab_size"),
            hidden_size=_req_int(d, "hidden_size"),
            intermediate_size=_req_int(d, "intermediate_size"),
            num_hidden_layers=_req_int(d, "num_hidden_layers"),
            num_attention_heads=_req_int(d, "num_attention_heads"),
            num_key_value_heads=_req_int(d, "num_key_value_heads"),
            head_dim=_req_int(d, "head_dim"),
            rms_norm_eps=_req_float(d, "rms_norm_eps"),
            rope_theta=_req_float(d, "rope_theta"),
            max_position_embeddings=_req_int(d, "max_position_embeddings"),
            swa_window_size=_req_int(d, "swa_window_size"),
            global_attn_every=_req_int(d, "global_attn_every"),
            use_block_attnres=_req_bool(d, "use_block_attnres"),
            use_value_residual=_req_bool(d, "use_value_residual"),
            use_oga=_req_bool(d, "use_oga"),
            canon_sites=_req_str(d, "canon_sites"),
            canon_kernel_size=_req_int(d, "canon_kernel_size"),
            ffn_type=_req_str(d, "ffn_type"),
            tie_word_embeddings=_req_bool(d, "tie_word_embeddings"),
            quant_recipe=_req_str(d, "quant_recipe"),
            use_fullh=_req_bool(d, "use_fullh"),
            rademacher_seed=_req_int(d, "rademacher_seed"),
            bos_token_id=_req_int(d, "bos_token_id", 0),
            eos_token_id=_req_int(d, "eos_token_id", 0),
            quant_group_size=_req_int(d, "quant_group_size", 0),
            use_qk_norm=_opt_bool("use_qk_norm", True),
            use_sub_norm=_opt_bool("use_sub_norm", True),
            use_rope_on_global=_opt_bool("use_rope_on_global", False),
            attention_multiplier=_opt_float("attention_multiplier", 0.0),
            embedding_multiplier=_opt_float("embedding_multiplier", 1.0),
            residual_multiplier=_opt_float("residual_multiplier", 1.0),
            logits_scaling=_opt_float("logits_scaling", 1.0),
            arch_ext=d.get("arch_ext") if isinstance(d.get("arch_ext"), dict) else {},
        )

    def validate(self) -> None:
        if self.model_type not in ("ralph", "granite"):
            raise ValueError(f"model_type must be 'ralph' or 'granite', got {self.model_type!r}")
        if self.format_version not in (VERSION_V1, VERSION_V2):
            raise ValueError(f"format_version mismatch: {self.format_version}")
        if self.quant_group_size not in (0, 256):
            raise ValueError(f"Unsupported quant_group_size={self.quant_group_size} (expected 0 or 256)")
        if (
            self.vocab_size <= 0
            or self.hidden_size <= 0
            or self.intermediate_size <= 0
            or self.num_hidden_layers <= 0
            or self.num_attention_heads <= 0
            or self.num_key_value_heads <= 0
            or self.head_dim <= 0
            or self.max_position_embeddings <= 0
            or self.swa_window_size <= 0
            or self.global_attn_every <= 0
        ):
            raise ValueError("All structural model dimensions must be > 0")
        if (
            self.vocab_size > 4_194_304
            or self.hidden_size > 8192
            or self.intermediate_size > 65_536
            or self.num_hidden_layers > 256
            or self.head_dim > 256
            or self.max_position_embeddings > 262_144
        ):
            raise ValueError("Structural model dimensions exceed safe upper bounds")
        if self.bos_token_id < 0 or self.eos_token_id < 0:
            raise ValueError("bos_token_id and eos_token_id must be >= 0")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        if q_dim > 65_536 or kv_dim > 65_536:
            raise ValueError("q_dim/kv_dim exceed safe upper bounds")
        if self.hidden_size % 32 != 0 or self.intermediate_size % 32 != 0:
            raise ValueError("hidden_size and intermediate_size must be multiples of 32")
        if self.quant_group_size == 256 and (self.hidden_size % 256 != 0 or self.intermediate_size % 256 != 0 or q_dim % 256 != 0):
            raise ValueError("g=256 requires hidden_size, intermediate_size, q_dim multiples of 256")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even")
        if self.format_version == VERSION_V1 and not self.tie_word_embeddings:
            raise ValueError("tie_word_embeddings=false requires .ralph v2")
        if not np.isfinite(self.logits_scaling) or self.logits_scaling <= 0.0:
            raise ValueError("logits_scaling must be finite and > 0")
        if not np.isfinite(self.attention_multiplier) or self.attention_multiplier < 0.0:
            raise ValueError("attention_multiplier must be finite and >= 0")
        if self.use_block_attnres:
            if self.num_hidden_layers % self.global_attn_every != 0:
                raise ValueError("num_hidden_layers must be divisible by global_attn_every when use_block_attnres=true")
            max_blocks = (self.num_hidden_layers // self.global_attn_every) + 2
            if max_blocks > MAX_ATTNRES_BLOCKS:
                raise ValueError(f"max_blocks={max_blocks} exceeds MAX_ATTNRES_BLOCKS={MAX_ATTNRES_BLOCKS}")
        if not np.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps must be finite and > 0")
        if not np.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError("rope_theta must be finite and > 0")
        if self.canon_sites not in ("abc", "ac", "none", ""):
            raise ValueError(f"Unsupported canon_sites {self.canon_sites!r} (expected 'abc', 'ac', 'none', or '')")
        if self.canon_sites not in ("none", "") and self.canon_kernel_size != 4:
            raise ValueError(f"canon_kernel_size must be 4 when canon_sites={self.canon_sites!r}")
        if self.ffn_type not in ("reglu2", "swiglu"):
            raise ValueError(f"Unsupported ffn_type {self.ffn_type!r}")
        if self.quant_recipe != "hybrid_fullh_v_m8":
            raise ValueError(f"Unsupported quant_recipe {self.quant_recipe!r}")
        if self.use_fullh:
            for label, d in (("hidden_size", self.hidden_size), ("intermediate_size", self.intermediate_size), ("q_dim", q_dim)):
                if not is_supported_fullh_dim(d):
                    raise ValueError(f"{label}={d} unsupported by Full-Hadamard")


@dataclass(frozen=True)
class TensorRecord:
    name: str
    dtype: int
    ndim: int
    shape: Tuple[int, ...]
    offset: int
    nbytes: int


@dataclass
class Q2Arm10Tensor:
    out_dim: int
    in_dim: int
    out_pad: int
    n_tiles: int
    k_bytes: int
    weights: torch.Tensor  # [n_tiles, k_bytes, 32] uint8 OR [n_tiles, k_bytes/4, 32] int32 (prmt)
    scales_f16: torch.Tensor  # [out_pad] or [n_tiles, n_groups, 32] float16
    group_size: int = 0
    is_prmt_u32: bool = False

    def nbytes(self) -> int:
        return self.weights.numel() * self.weights.element_size() + self.scales_f16.numel() * self.scales_f16.element_size()


@dataclass
class Q2SparseRowTensor:
    out_dim: int
    in_dim: int
    row_stride: int
    k_bytes: int
    weights: torch.Tensor  # [out_dim, row_stride] uint8
    scales_f16: torch.Tensor  # [out_dim] float16

    def nbytes(self) -> int:
        return self.weights.numel() * self.weights.element_size() + self.scales_f16.numel() * self.scales_f16.element_size()


@dataclass
class Q2Arm7M8Tensor:
    out_dim: int
    in_dim: int
    out_pad: int
    n_tiles: int
    k_bytes: int
    k_groups: int
    weights: torch.Tensor  # [n_tiles, k_bytes, 32] uint8 OR [n_tiles, k_bytes/4, 32] int32 (prmt)
    polarity_i32: torch.Tensor  # [n_tiles, k_groups] int32 bit-view of <u4
    scales_f16: torch.Tensor  # [out_pad] or [n_tiles, n_groups, 32] float16
    group_size: int = 0
    is_prmt_u32: bool = False

    def nbytes(self) -> int:
        return (
            self.weights.numel() * self.weights.element_size()
            + self.polarity_i32.numel() * self.polarity_i32.element_size()
            + self.scales_f16.numel() * self.scales_f16.element_size()
        )


@dataclass
class Q8_0Tensor:
    out_dim: int
    in_dim: int
    n_blocks: int
    row_stride: int
    data: torch.Tensor  # [out_dim, row_stride] uint8
    dtype: int = DTYPE_Q8_0

    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size()


@dataclass
class Q4_0Tensor:
    out_dim: int
    in_dim: int
    n_blocks: int
    row_stride: int
    data: torch.Tensor  # [out_dim, row_stride] uint8
    dtype: int = DTYPE_Q4_0

    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size()


@dataclass
class Q6KTensor:
    out_dim: int
    in_dim: int
    n_blocks32: int
    n_sb16: int
    n_super: int
    row_stride: int
    data: torch.Tensor  # [out_dim, row_stride] uint8
    dtype: int = DTYPE_Q6_K

    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size()


HeadTensor = Q8_0Tensor | Q6KTensor | Q4_0Tensor


@dataclass
class LayerGpuWeights:
    is_global: bool
    is_block_boundary: bool
    qkog: Q2Arm10Tensor
    v: Q2Arm7M8Tensor
    o: Q2Arm10Tensor
    gate: Q2Arm10Tensor
    up: Optional[Q2SparseRowTensor]
    up_g256: Optional[Q2Arm10Tensor]
    down: Q2Arm10Tensor
    input_layernorm: torch.Tensor  # [H] float32
    post_attention_layernorm: torch.Tensor  # [H] float32
    q_norm: Optional[torch.Tensor]  # [hd] float32
    k_norm: Optional[torch.Tensor]  # [hd] float32
    attn_sub_norm: Optional[torch.Tensor]  # [Q] float32
    mlp_sub_norm: Optional[torch.Tensor]  # [I] float32
    v_res_logit: Optional[torch.Tensor]  # [nkv] float32
    attn_q_eff: Optional[torch.Tensor]  # [H] float32 (pre-folded pseudo_q * norm)
    ffn_q_eff: Optional[torch.Tensor]  # [H] float32
    canon_a_t: Optional[torch.Tensor]  # [4, H] float32
    canon_b_q_t: Optional[torch.Tensor]  # [4, Q] float32
    canon_b_k_t: Optional[torch.Tensor]  # [4, KV] float32
    canon_b_v_t: Optional[torch.Tensor]  # [4, KV] float32
    canon_c_t: Optional[torch.Tensor]  # [4, H] float32


@dataclass
class RalphGpuWeights:
    metadata: RalphMetadata
    device: torch.device
    embed_tokens: HeadTensor
    lm_head: Optional[HeadTensor]
    final_norm: torch.Tensor  # [H] float32
    final_q_eff: Optional[torch.Tensor]  # [H] float32
    rad_h: Optional[torch.Tensor]  # [H] float32
    rad_q: Optional[torch.Tensor]  # [Q] float32
    rad_i: Optional[torch.Tensor]  # [I] float32
    layers: List[LayerGpuWeights]
    rope_cos: torch.Tensor  # [rope_max_pos, hd // 2] float32
    rope_sin: torch.Tensor  # [rope_max_pos, hd // 2] float32
    weights_vram_bytes: int


def _check_f16_finite_bytes(raw: memoryview | bytes, name: str) -> np.ndarray:
    if len(raw) % 2 != 0:
        raise ValueError(f"Odd byte length {len(raw)} for FP16 tensor {name!r}")
    u16 = np.frombuffer(raw, dtype="<u2")
    bad = (u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)
    if np.any(bad):
        idx = int(np.argmax(bad))
        raise ValueError(f"Non-finite FP16 scale/value in tensor {name!r} at element {idx}")
    return np.ascontiguousarray(u16.view("<f2"))


def _upload_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    # Make a writable contiguous copy so torch.from_numpy never warns on read-only buffers.
    arr_w = np.array(arr, copy=True, order="C")
    t_cpu = torch.from_numpy(arr_w)
    if device.type == "cuda":
        t_pin = t_cpu.pin_memory()
        return t_pin.to(device=device, non_blocking=True)
    return t_cpu.to(device=device)


def _transpose_canon_4(arr_d4: np.ndarray, dim: int, name: str) -> np.ndarray:
    if arr_d4.size != dim * 4:
        raise ValueError(f"Tensor {name!r} size {arr_d4.size} != {dim * 4}")
    return np.ascontiguousarray(arr_d4.reshape(dim, 4).T, dtype=np.float32)


def _fold_q_eff(w: np.ndarray, norm: np.ndarray, name: str) -> np.ndarray:
    if w.shape != norm.shape:
        raise ValueError(f"AttnRes q_eff shape mismatch for {name!r}: {w.shape} vs {norm.shape}")
    prod = (w.astype(np.float32) * norm.astype(np.float32)).astype(np.float32)
    if not np.all(np.isfinite(prod)):
        raise ValueError(f"Non-finite value in folded q_eff for {name!r}")
    return np.ascontiguousarray(prod)


def _parse_q2_arm10(raw: memoryview, rec: TensorRecord, out_dim: int, in_dim: int, device: torch.device) -> Q2Arm10Tensor:
    if rec.dtype != DTYPE_Q2_ARM10 or rec.ndim != 2 or rec.shape != (out_dim, in_dim):
        raise ValueError(f"Tensor {rec.name!r} dtype/shape mismatch: got dtype={rec.dtype}, shape={rec.shape}")
    if out_dim <= 0 or in_dim <= 0 or in_dim % 4 != 0:
        raise ValueError(f"Invalid Q2_ARM10 dims [{out_dim}, {in_dim}] for {rec.name!r}")
    out_pad = align_up(out_dim, 32)
    n_tiles = out_pad // 32
    k_bytes = in_dim // 4
    w_bytes = n_tiles * k_bytes * 32
    w_pad = align_up(w_bytes, ALIGN_BYTES)
    s_bytes = out_pad * 2
    if rec.nbytes < w_pad + s_bytes:
        raise ValueError(f"Truncated Q2_ARM10 payload for {rec.name!r}: {rec.nbytes} < {w_pad + s_bytes}")

    w_np = np.frombuffer(raw[:w_bytes], dtype=np.uint8).reshape(n_tiles, k_bytes, 32)
    s_np = _check_f16_finite_bytes(raw[w_pad : w_pad + s_bytes], f"{rec.name}.scales")
    return Q2Arm10Tensor(
        out_dim=out_dim,
        in_dim=in_dim,
        out_pad=out_pad,
        n_tiles=n_tiles,
        k_bytes=k_bytes,
        weights=_upload_tensor(w_np, device),
        scales_f16=_upload_tensor(s_np, device),
    )


def _parse_q2_sparse(raw: memoryview, rec: TensorRecord, out_dim: int, in_dim: int, device: torch.device) -> Q2SparseRowTensor:
    if rec.dtype != DTYPE_Q2_ARM10_SPARSE_ROW or rec.ndim != 2 or rec.shape != (out_dim, in_dim):
        raise ValueError(f"Tensor {rec.name!r} dtype/shape mismatch: got dtype={rec.dtype}, shape={rec.shape}")
    if out_dim <= 0 or in_dim <= 0 or in_dim % 4 != 0:
        raise ValueError(f"Invalid Q2_ARM10_SPARSE_ROW dims [{out_dim}, {in_dim}] for {rec.name!r}")
    k_bytes = in_dim // 4
    row_stride = align_up(k_bytes, 4)
    w_bytes = out_dim * row_stride
    w_pad = align_up(w_bytes, ALIGN_BYTES)
    s_bytes = out_dim * 2
    if rec.nbytes < w_pad + s_bytes:
        raise ValueError(f"Truncated Q2_ARM10_SPARSE_ROW payload for {rec.name!r}: {rec.nbytes} < {w_pad + s_bytes}")

    w_np = np.frombuffer(raw[:w_bytes], dtype=np.uint8).reshape(out_dim, row_stride)
    s_np = _check_f16_finite_bytes(raw[w_pad : w_pad + s_bytes], f"{rec.name}.scales")
    return Q2SparseRowTensor(
        out_dim=out_dim,
        in_dim=in_dim,
        row_stride=row_stride,
        k_bytes=k_bytes,
        weights=_upload_tensor(w_np, device),
        scales_f16=_upload_tensor(s_np, device),
    )


def _parse_q2_arm7(raw: memoryview, rec: TensorRecord, out_dim: int, in_dim: int, device: torch.device) -> Q2Arm7M8Tensor:
    if rec.dtype != DTYPE_Q2_ARM7_M8 or rec.ndim != 2 or rec.shape != (out_dim, in_dim):
        raise ValueError(f"Tensor {rec.name!r} dtype/shape mismatch: got dtype={rec.dtype}, shape={rec.shape}")
    if out_dim <= 0 or in_dim <= 0 or in_dim % 8 != 0:
        raise ValueError(f"Invalid Q2_ARM7_M8 dims [{out_dim}, {in_dim}] for {rec.name!r}")
    out_pad = align_up(out_dim, 32)
    n_tiles = out_pad // 32
    k_bytes = in_dim // 4
    k_groups = in_dim // 8
    w_bytes = n_tiles * k_bytes * 32
    w_pad = align_up(w_bytes, ALIGN_BYTES)
    p_bytes = n_tiles * k_groups * 4
    p_pad = align_up(p_bytes, ALIGN_BYTES)
    s_bytes = out_pad * 2
    s_off = w_pad + p_pad
    if rec.nbytes < s_off + s_bytes:
        raise ValueError(f"Truncated Q2_ARM7_M8 payload for {rec.name!r}: {rec.nbytes} < {s_off + s_bytes}")

    w_np = np.frombuffer(raw[:w_bytes], dtype=np.uint8).reshape(n_tiles, k_bytes, 32)
    p_np = np.frombuffer(raw[w_pad : w_pad + p_bytes], dtype="<u4").view(np.int32).reshape(n_tiles, k_groups)
    s_np = _check_f16_finite_bytes(raw[s_off : s_off + s_bytes], f"{rec.name}.scales")
    return Q2Arm7M8Tensor(
        out_dim=out_dim,
        in_dim=in_dim,
        out_pad=out_pad,
        n_tiles=n_tiles,
        k_bytes=k_bytes,
        k_groups=k_groups,
        weights=_upload_tensor(w_np, device),
        polarity_i32=_upload_tensor(p_np, device),
        scales_f16=_upload_tensor(s_np, device),
    )


def _repack_to_prmt_u32(w_u8: torch.Tensor, n_tiles: int, k_bytes: int) -> torch.Tensor:
    # One-time in-VRAM repack; caller drops w_u8 immediately so steady-state extra VRAM is 0 bytes.
    from . import _C

    return _C.repack_q2_u8_to_u32_prmt(w_u8, n_tiles, k_bytes)


def _parse_q2_arm10_g256(
    raw: memoryview, rec: TensorRecord, out_dim: int, in_dim: int, device: torch.device, repack_prmt: bool = False
) -> Q2Arm10Tensor:
    if rec.dtype != DTYPE_Q2_ARM10_G256 or rec.ndim != 2 or rec.shape != (out_dim, in_dim):
        raise ValueError(f"Tensor {rec.name!r} dtype/shape mismatch: got dtype={rec.dtype}, shape={rec.shape}")
    if out_dim <= 0 or in_dim <= 0 or in_dim % 256 != 0:
        raise ValueError(f"Invalid Q2_ARM10_G256 dims [{out_dim}, {in_dim}] for {rec.name!r}")
    out_pad = align_up(out_dim, 32)
    n_tiles = out_pad // 32
    k_bytes = in_dim // 4
    n_groups = in_dim // 256
    w_bytes = n_tiles * k_bytes * 32
    w_pad = align_up(w_bytes, ALIGN_BYTES)
    s_bytes = n_tiles * n_groups * 32 * 2
    if rec.nbytes < w_pad + s_bytes:
        raise ValueError(f"Truncated Q2_ARM10_G256 payload for {rec.name!r}: {rec.nbytes} < {w_pad + s_bytes}")
    w_np = np.frombuffer(raw[:w_bytes], dtype=np.uint8).reshape(n_tiles, k_bytes, 32)
    s_np = _check_f16_finite_bytes(raw[w_pad : w_pad + s_bytes], f"{rec.name}.scales").reshape(n_tiles, n_groups, 32)
    w_dev = _upload_tensor(w_np, device)
    is_prmt = False
    if repack_prmt and device.type == "cuda":
        w_dev = _repack_to_prmt_u32(w_dev, n_tiles, k_bytes)
        is_prmt = True
    return Q2Arm10Tensor(
        out_dim=out_dim,
        in_dim=in_dim,
        out_pad=out_pad,
        n_tiles=n_tiles,
        k_bytes=k_bytes,
        weights=w_dev,
        scales_f16=_upload_tensor(s_np, device),
        group_size=256,
        is_prmt_u32=is_prmt,
    )


def _parse_q2_arm7_g256(
    raw: memoryview, rec: TensorRecord, out_dim: int, in_dim: int, device: torch.device, repack_prmt: bool = False
) -> Q2Arm7M8Tensor:
    if rec.dtype != DTYPE_Q2_ARM7_M8_G256 or rec.ndim != 2 or rec.shape != (out_dim, in_dim):
        raise ValueError(f"Tensor {rec.name!r} dtype/shape mismatch: got dtype={rec.dtype}, shape={rec.shape}")
    if out_dim <= 0 or in_dim <= 0 or in_dim % 256 != 0:
        raise ValueError(f"Invalid Q2_ARM7_M8_G256 dims [{out_dim}, {in_dim}] for {rec.name!r}")
    out_pad = align_up(out_dim, 32)
    n_tiles = out_pad // 32
    k_bytes = in_dim // 4
    k_groups = in_dim // 8
    n_groups = in_dim // 256
    w_bytes = n_tiles * k_bytes * 32
    w_pad = align_up(w_bytes, ALIGN_BYTES)
    p_bytes = n_tiles * k_groups * 4
    p_pad = align_up(p_bytes, ALIGN_BYTES)
    s_bytes = n_tiles * n_groups * 32 * 2
    s_off = w_pad + p_pad
    if rec.nbytes < s_off + s_bytes:
        raise ValueError(f"Truncated Q2_ARM7_M8_G256 payload for {rec.name!r}: {rec.nbytes} < {s_off + s_bytes}")
    w_np = np.frombuffer(raw[:w_bytes], dtype=np.uint8).reshape(n_tiles, k_bytes, 32)
    p_np = np.frombuffer(raw[w_pad : w_pad + p_bytes], dtype="<u4").view(np.int32).reshape(n_tiles, k_groups)
    s_np = _check_f16_finite_bytes(raw[s_off : s_off + s_bytes], f"{rec.name}.scales").reshape(n_tiles, n_groups, 32)
    w_dev = _upload_tensor(w_np, device)
    is_prmt = False
    if repack_prmt and device.type == "cuda":
        w_dev = _repack_to_prmt_u32(w_dev, n_tiles, k_bytes)
        is_prmt = True
    return Q2Arm7M8Tensor(
        out_dim=out_dim,
        in_dim=in_dim,
        out_pad=out_pad,
        n_tiles=n_tiles,
        k_bytes=k_bytes,
        k_groups=k_groups,
        weights=w_dev,
        polarity_i32=_upload_tensor(p_np, device),
        scales_f16=_upload_tensor(s_np, device),
        group_size=256,
        is_prmt_u32=is_prmt,
    )


def _parse_q8_0(raw: memoryview, rec: TensorRecord, out_dim: int, in_dim: int, device: torch.device) -> Q8_0Tensor:
    if rec.dtype != DTYPE_Q8_0 or rec.ndim != 2 or rec.shape != (out_dim, in_dim):
        raise ValueError(f"Tensor {rec.name!r} dtype/shape mismatch: got dtype={rec.dtype}, shape={rec.shape}")
    if out_dim <= 0 or in_dim <= 0 or in_dim % 32 != 0:
        raise ValueError(f"Invalid Q8_0 dims [{out_dim}, {in_dim}] for {rec.name!r}")
    n_blocks = in_dim // 32
    row_stride = align_up(in_dim + 2 * n_blocks, ALIGN_BYTES)
    need = out_dim * row_stride
    if rec.nbytes < need:
        raise ValueError(f"Truncated Q8_0 payload for {rec.name!r}: {rec.nbytes} < {need}")

    arr = np.frombuffer(raw[:need], dtype=np.uint8).reshape(out_dim, row_stride)
    # Vectorized finite FP16 scale scan across all Q8_0 block scales
    scales_u16 = np.ascontiguousarray(arr[:, in_dim : in_dim + 2 * n_blocks]).view("<u2")
    bad = (scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)
    if np.any(bad):
        raise ValueError(f"Non-finite FP16 scale in Q8_0 tensor {rec.name!r}")

    return Q8_0Tensor(
        out_dim=out_dim,
        in_dim=in_dim,
        n_blocks=n_blocks,
        row_stride=row_stride,
        data=_upload_tensor(arr, device),
    )


def _parse_q4_0(raw: memoryview, rec: TensorRecord, out_dim: int, in_dim: int, device: torch.device) -> Q4_0Tensor:
    if rec.dtype != DTYPE_Q4_0 or rec.ndim != 2 or rec.shape != (out_dim, in_dim):
        raise ValueError(f"Tensor {rec.name!r} dtype/shape mismatch: got dtype={rec.dtype}, shape={rec.shape}")
    if out_dim <= 0 or in_dim <= 0 or in_dim % 32 != 0:
        raise ValueError(f"Invalid Q4_0 dims [{out_dim}, {in_dim}] for {rec.name!r}")
    n_blocks = in_dim // 32
    half_k = in_dim // 2
    row_stride = align_up(half_k + 2 * n_blocks, ALIGN_BYTES)
    need = out_dim * row_stride
    if rec.nbytes < need:
        raise ValueError(f"Truncated Q4_0 payload for {rec.name!r}: {rec.nbytes} < {need}")

    arr = np.frombuffer(raw[:need], dtype=np.uint8).reshape(out_dim, row_stride)
    scales_u16 = np.ascontiguousarray(arr[:, half_k : half_k + 2 * n_blocks]).view("<u2")
    bad = (scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)
    if np.any(bad):
        raise ValueError(f"Non-finite FP16 scale in Q4_0 tensor {rec.name!r}")

    return Q4_0Tensor(
        out_dim=out_dim,
        in_dim=in_dim,
        n_blocks=n_blocks,
        row_stride=row_stride,
        data=_upload_tensor(arr, device),
    )


def _parse_q6_k(raw: memoryview, rec: TensorRecord, out_dim: int, in_dim: int, device: torch.device) -> Q6KTensor:
    if rec.dtype != DTYPE_Q6_K or rec.ndim != 2 or rec.shape != (out_dim, in_dim):
        raise ValueError(f"Tensor {rec.name!r} dtype/shape mismatch: got dtype={rec.dtype}, shape={rec.shape}")
    if out_dim <= 0 or in_dim <= 0 or in_dim % 256 != 0:
        raise ValueError(f"Invalid Q6_K dims [{out_dim}, {in_dim}] for {rec.name!r}")
    n_blocks32 = in_dim // 32
    n_sb16 = in_dim // 16
    n_super = in_dim // 256
    off_d = (13 * in_dim) // 16
    row_stride = align_up(off_d + 2 * n_super, ALIGN_BYTES)
    need = out_dim * row_stride
    if rec.nbytes < need:
        raise ValueError(f"Truncated Q6_K payload for {rec.name!r}: {rec.nbytes} < {need}")

    arr = np.frombuffer(raw[:need], dtype=np.uint8).reshape(out_dim, row_stride)
    d_u16 = np.ascontiguousarray(arr[:, off_d : off_d + 2 * n_super]).view("<u2")
    bad = (d_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)
    if np.any(bad):
        raise ValueError(f"Non-finite FP16 super-block scale in Q6_K tensor {rec.name!r}")

    return Q6KTensor(
        out_dim=out_dim,
        in_dim=in_dim,
        n_blocks32=n_blocks32,
        n_sb16=n_sb16,
        n_super=n_super,
        row_stride=row_stride,
        data=_upload_tensor(arr, device),
    )


def _parse_head_tensor(raw: memoryview, rec: TensorRecord, out_dim: int, in_dim: int, device: torch.device) -> HeadTensor:
    if rec.dtype == DTYPE_Q8_0:
        return _parse_q8_0(raw, rec, out_dim, in_dim, device)
    if rec.dtype == DTYPE_Q6_K:
        return _parse_q6_k(raw, rec, out_dim, in_dim, device)
    if rec.dtype == DTYPE_Q4_0:
        return _parse_q4_0(raw, rec, out_dim, in_dim, device)
    raise ValueError(f"Unsupported head tensor dtype={rec.dtype} for {rec.name!r} (expected Q8_0/Q6_K/Q4_0)")


def _parse_f32_np(raw: memoryview, rec: TensorRecord, expected_shape: Tuple[int, ...]) -> np.ndarray:
    if rec.dtype != DTYPE_F32 or rec.shape != expected_shape:
        raise ValueError(f"Tensor {rec.name!r} expected F32{expected_shape}, got dtype={rec.dtype}, shape={rec.shape}")
    expected_elems = 1
    for d in expected_shape:
        expected_elems *= d
    need = expected_elems * 4
    if rec.nbytes < need:
        raise ValueError(f"Truncated F32 payload for {rec.name!r}: {rec.nbytes} < {need}")
    arr = np.frombuffer(raw[:need], dtype="<f4")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite float32 value in tensor {rec.name!r}")
    return np.ascontiguousarray(arr, dtype=np.float32).reshape(expected_shape)


def _stream_verify_payload_sha256(f: Any, data_offset: int, data_len: int, expected: bytes) -> None:
    f.seek(data_offset)
    h = hashlib.sha256()
    rem = data_len
    while rem > 0:
        chunk = f.read(min(rem, 4 * 1024 * 1024))
        if not chunk:
            raise ValueError("Unexpected EOF while hashing .ralph payload")
        h.update(chunk)
        rem -= len(chunk)
    if h.digest() != expected:
        raise ValueError("Payload SHA-256 verification failed!")


def load_ralph_gpu(
    path: str | Path,
    device: torch.device | str = "cuda:0",
    verify: VerifyMode = VerifyMode.STRICT,
    max_pos_override: Optional[int] = None,
    repack_prmt: bool = False,
    cpu_embed: bool = False,
) -> RalphGpuWeights:
    """
    Strictly validate and zero-repack load a `.ralph` v1/v2 (`RLPH0001`/`RLPH0002`) file onto GPU.
    """
    if verify not in (VerifyMode.STRICT, VerifyMode.FAST_LOCAL):
        raise ValueError(f"Invalid VerifyMode: {verify!r}")
    p = Path(path)

    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False")

    with _open_readonly_file(p) as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Path is not a regular file: {p}")
        file_size = st.st_size
        if file_size < HEADER_SIZE:
            raise ValueError(f"File too short ({file_size} bytes < {HEADER_SIZE})")

        header = f.read(HEADER_SIZE)
        if len(header) != HEADER_SIZE:
            raise ValueError("Truncated .ralph header")
        magic, ver, hdr_sz, meta_len, n_tens, tbl_off, data_off, data_len, pay_sha, reserved = struct.unpack(
            "<8sIIQQQQQ32s40s", header
        )
        if (magic, ver) not in ((MAGIC_V1, VERSION_V1), (MAGIC_V2, VERSION_V2)):
            raise ValueError(f"Invalid magic/version: {magic!r} v{ver}")
        if hdr_sz != HEADER_SIZE:
            raise ValueError(f"Unsupported header_size={hdr_sz}")
        if meta_len == 0 or meta_len > MAX_METADATA_LEN:
            raise ValueError(f"Invalid metadata_len={meta_len}")
        if n_tens == 0 or n_tens > MAX_NUM_TENSORS:
            raise ValueError(f"Invalid num_tensors={n_tens}")
        if tbl_off % ALIGN_BYTES != 0 or data_off % ALIGN_BYTES != 0:
            raise ValueError(f"Unaligned offsets: tbl_off={tbl_off}, data_off={data_off}")
        expected_tbl_off = HEADER_SIZE + align_up(meta_len)
        if tbl_off != expected_tbl_off:
            raise ValueError(f"Unexpected tensor_table_offset={tbl_off} (expected {expected_tbl_off})")
        expected_data_off = align_up(tbl_off + n_tens * RECORD_SIZE)
        if data_off != expected_data_off:
            raise ValueError(f"Unexpected data_offset={data_off} (expected {expected_data_off})")
        if data_off + data_len > file_size:
            raise ValueError(f"Truncated payload: {data_off + data_len} > {file_size}")
        if verify == VerifyMode.STRICT and (data_off + data_len) != file_size:
            raise ValueError(f"Unauthenticated trailing bytes after payload: {data_off + data_len} != {file_size}")

        meta_padded = f.read(tbl_off - HEADER_SIZE)
        if len(meta_padded) != tbl_off - HEADER_SIZE:
            raise ValueError("Truncated metadata section")
        table_raw = f.read(n_tens * RECORD_SIZE)
        if len(table_raw) != n_tens * RECORD_SIZE:
            raise ValueError("Truncated tensor table")

        hdr_sha = reserved[:32]
        has_hdr_sha = any(b != 0 for b in hdr_sha)
        if verify == VerifyMode.STRICT and not has_hdr_sha:
            raise ValueError("Strict mode requires authenticated header+meta+table SHA-256 in reserved[0..32]")
        if has_hdr_sha:
            h = hashlib.sha256()
            h.update(header[:88])
            h.update(meta_padded)
            h.update(table_raw)
            if h.digest() != hdr_sha:
                raise ValueError("Header/metadata/table SHA-256 verification failed!")

        if verify == VerifyMode.STRICT:
            _stream_verify_payload_sha256(f, data_off, data_len, pay_sha)

        meta_dict = json.loads(meta_padded[:meta_len].decode("utf-8"), parse_constant=_reject_nonfinite_json)
        if not isinstance(meta_dict, dict):
            raise ValueError("Metadata JSON root must be an object")
        meta = RalphMetadata.from_dict(meta_dict)
        meta.validate()

        records: Dict[str, TensorRecord] = {}
        intervals: List[Tuple[int, int, str]] = []
        for i in range(n_tens):
            rec_raw = table_raw[i * RECORD_SIZE : (i + 1) * RECORD_SIZE]
            name_len, dtype, ndim, s0, s1, s2, s3, off, nb, name_raw, _ = struct.unpack(
                "<III4QQQ64sI", rec_raw
            )
            if name_len == 0 or name_len > 64:
                raise ValueError(f"Invalid tensor name_len={name_len} at index {i}")
            name = name_raw[:name_len].decode("utf-8")
            if name in records:
                raise ValueError(f"Duplicate tensor name: {name!r}")
            if dtype not in VALID_DTYPES:
                raise ValueError(f"Unknown dtype id {dtype} for tensor {name!r}")
            if not (1 <= ndim <= 4):
                raise ValueError(f"Invalid ndim={ndim} for tensor {name!r}")
            dims_all = (s0, s1, s2, s3)
            if any(x != 0 for x in dims_all[ndim:]):
                raise ValueError(f"Non-zero unused shape dimensions for {name!r}")
            shape = tuple(int(x) for x in dims_all[:ndim])
            if any(x <= 0 for x in shape):
                raise ValueError(f"Non-positive shape {shape} for tensor {name!r}")
            if off % ALIGN_BYTES != 0:
                raise ValueError(f"Unaligned tensor offset {off} for {name!r}")
            if off + nb > data_len:
                raise ValueError(f"Tensor {name!r} extends past data_len ({off + nb} > {data_len})")
            rec = TensorRecord(name=name, dtype=dtype, ndim=ndim, shape=shape, offset=off, nbytes=nb)
            records[name] = rec
            intervals.append((off, off + nb, name))

        # Reject overlapping tensor payloads
        intervals.sort(key=lambda x: x[0])
        for i in range(1, len(intervals)):
            prev_s, prev_e, prev_n = intervals[i - 1]
            cur_s, cur_e, cur_n = intervals[i]
            if cur_s < prev_e:
                raise ValueError(f"Overlapping tensor payloads: {prev_n!r} [{prev_s},{prev_e}) and {cur_n!r} [{cur_s},{cur_e})")

        def _req(name: str) -> TensorRecord:
            if name not in records:
                raise KeyError(f"Missing required tensor: {name!r}")
            return records[name]

        H = meta.hidden_size
        I = meta.intermediate_size
        V = meta.vocab_size
        L = meta.num_hidden_layers
        nq = meta.num_attention_heads
        nkv = meta.num_key_value_heads
        hd = meta.head_dim
        Q = nq * hd
        KV = nkv * hd
        qkog_dim = Q + KV + (Q if meta.use_oga else 0)

        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            def _slice(rec: TensorRecord) -> bytes:
                # Slicing mmap directly returns owned bytes without pinning exported buffer pointers.
                s = data_off + rec.offset
                return mm[s : s + rec.nbytes]

            if cpu_embed and meta.tie_word_embeddings:
                print(
                    "[warn] --cpu-embed ignored for tied-embedding model (embed_tokens is shared with lm_head)",
                    file=sys.stderr,
                )
            embed_dev = torch.device("cpu") if (cpu_embed and not meta.tie_word_embeddings) else dev
            embed_tokens = _parse_head_tensor(_slice(_req("embed_tokens")), records["embed_tokens"], V, H, embed_dev)
            lm_head = (
                _parse_head_tensor(_slice(_req("lm_head")), records["lm_head"], V, H, dev)
                if not meta.tie_word_embeddings
                else None
            )
            final_norm_np = _parse_f32_np(_slice(_req("final_norm")), records["final_norm"], (H,))
            final_norm = _upload_tensor(final_norm_np, dev)

            final_q_eff: Optional[torch.Tensor] = None
            if meta.use_block_attnres:
                w_np = _parse_f32_np(_slice(_req("final_attnres_w")), records["final_attnres_w"], (H,))
                n_np = _parse_f32_np(_slice(_req("final_attnres_norm")), records["final_attnres_norm"], (H,))
                final_q_eff = _upload_tensor(_fold_q_eff(w_np, n_np, "final"), dev)

            rad_h: Optional[torch.Tensor] = None
            rad_q: Optional[torch.Tensor] = None
            rad_i: Optional[torch.Tensor] = None
            if meta.use_fullh:
                def _check_rad(arr: np.ndarray, tag: str) -> None:
                    if verify == VerifyMode.STRICT and not bool(np.all((arr == 1.0) | (arr == -1.0))):
                        raise ValueError(f"Rademacher tensor {tag!r} contains non-(+/-1.0) entries")

                rad_h_np = _parse_f32_np(_slice(_req("fullh_rad_h")), records["fullh_rad_h"], (H,))
                _check_rad(rad_h_np, "fullh_rad_h")
                rad_h = _upload_tensor(rad_h_np, dev)
                if Q != H:
                    rad_q_np = _parse_f32_np(_slice(_req("fullh_rad_q")), records["fullh_rad_q"], (Q,))
                    _check_rad(rad_q_np, "fullh_rad_q")
                    rad_q = _upload_tensor(rad_q_np, dev)
                else:
                    rad_q = rad_h
                rad_i_np = _parse_f32_np(_slice(_req("fullh_rad_i")), records["fullh_rad_i"], (I,))
                _check_rad(rad_i_np, "fullh_rad_i")
                rad_i = _upload_tensor(rad_i_np, dev)

            has_a = meta.canon_sites in ("abc", "ac")
            has_b = meta.canon_sites == "abc"
            has_c = meta.canon_sites in ("abc", "ac")
            is_g256 = meta.quant_group_size == 256

            layers: List[LayerGpuWeights] = []
            for li in range(L):
                pfx = f"l{li:02d}"
                is_global = ((li + 1) % meta.global_attn_every) == 0

                if is_g256:
                    qkog = _parse_q2_arm10_g256(_slice(_req(f"{pfx}.attn.qkog")), records[f"{pfx}.attn.qkog"], qkog_dim, H, dev, repack_prmt=repack_prmt)
                    v = _parse_q2_arm7_g256(_slice(_req(f"{pfx}.attn.v")), records[f"{pfx}.attn.v"], KV, H, dev, repack_prmt=repack_prmt)
                    o = _parse_q2_arm10_g256(_slice(_req(f"{pfx}.attn.o")), records[f"{pfx}.attn.o"], H, Q, dev, repack_prmt=repack_prmt)
                    gate = _parse_q2_arm10_g256(_slice(_req(f"{pfx}.mlp.gate")), records[f"{pfx}.mlp.gate"], I, H, dev, repack_prmt=repack_prmt)
                    up = None
                    up_g256 = _parse_q2_arm10_g256(_slice(_req(f"{pfx}.mlp.up")), records[f"{pfx}.mlp.up"], I, H, dev, repack_prmt=repack_prmt)
                    down = _parse_q2_arm10_g256(_slice(_req(f"{pfx}.mlp.down")), records[f"{pfx}.mlp.down"], H, I, dev, repack_prmt=repack_prmt)
                else:
                    qkog = _parse_q2_arm10(_slice(_req(f"{pfx}.attn.qkog")), records[f"{pfx}.attn.qkog"], qkog_dim, H, dev)
                    v = _parse_q2_arm7(_slice(_req(f"{pfx}.attn.v")), records[f"{pfx}.attn.v"], KV, H, dev)
                    o = _parse_q2_arm10(_slice(_req(f"{pfx}.attn.o")), records[f"{pfx}.attn.o"], H, Q, dev)
                    gate = _parse_q2_arm10(_slice(_req(f"{pfx}.mlp.gate")), records[f"{pfx}.mlp.gate"], I, H, dev)
                    up = _parse_q2_sparse(_slice(_req(f"{pfx}.mlp.up")), records[f"{pfx}.mlp.up"], I, H, dev)
                    up_g256 = None
                    down = _parse_q2_arm10(_slice(_req(f"{pfx}.mlp.down")), records[f"{pfx}.mlp.down"], H, I, dev)

                in_ln = _upload_tensor(_parse_f32_np(_slice(_req(f"{pfx}.input_layernorm")), records[f"{pfx}.input_layernorm"], (H,)), dev)
                post_ln = _upload_tensor(_parse_f32_np(_slice(_req(f"{pfx}.post_attention_layernorm")), records[f"{pfx}.post_attention_layernorm"], (H,)), dev)
                q_norm = (
                    _upload_tensor(_parse_f32_np(_slice(_req(f"{pfx}.attn.q_norm")), records[f"{pfx}.attn.q_norm"], (hd,)), dev)
                    if meta.use_qk_norm
                    else None
                )
                k_norm = (
                    _upload_tensor(_parse_f32_np(_slice(_req(f"{pfx}.attn.k_norm")), records[f"{pfx}.attn.k_norm"], (hd,)), dev)
                    if meta.use_qk_norm
                    else None
                )
                attn_sub = (
                    _upload_tensor(_parse_f32_np(_slice(_req(f"{pfx}.attn.sub_norm")), records[f"{pfx}.attn.sub_norm"], (Q,)), dev)
                    if meta.use_sub_norm
                    else None
                )
                mlp_sub = (
                    _upload_tensor(_parse_f32_np(_slice(_req(f"{pfx}.mlp.sub_norm")), records[f"{pfx}.mlp.sub_norm"], (I,)), dev)
                    if meta.use_sub_norm
                    else None
                )

                v_res_logit: Optional[torch.Tensor] = None
                if meta.use_value_residual:
                    v_res_logit = _upload_tensor(
                        _parse_f32_np(_slice(_req(f"{pfx}.attn.v_res_logit")), records[f"{pfx}.attn.v_res_logit"], (nkv,)),
                        dev,
                    )

                attn_q_eff: Optional[torch.Tensor] = None
                ffn_q_eff: Optional[torch.Tensor] = None
                if meta.use_block_attnres:
                    aw = _parse_f32_np(_slice(_req(f"{pfx}.attn_attnres_w")), records[f"{pfx}.attn_attnres_w"], (H,))
                    an = _parse_f32_np(_slice(_req(f"{pfx}.attn_attnres_norm")), records[f"{pfx}.attn_attnres_norm"], (H,))
                    attn_q_eff = _upload_tensor(_fold_q_eff(aw, an, f"{pfx}.attn"), dev)
                    fw = _parse_f32_np(_slice(_req(f"{pfx}.ffn_attnres_w")), records[f"{pfx}.ffn_attnres_w"], (H,))
                    fn = _parse_f32_np(_slice(_req(f"{pfx}.ffn_attnres_norm")), records[f"{pfx}.ffn_attnres_norm"], (H,))
                    ffn_q_eff = _upload_tensor(_fold_q_eff(fw, fn, f"{pfx}.ffn"), dev)

                canon_a_t = (
                    _upload_tensor(_transpose_canon_4(_parse_f32_np(_slice(_req(f"{pfx}.canon_a")), records[f"{pfx}.canon_a"], (H, 4)), H, f"{pfx}.canon_a"), dev)
                    if has_a
                    else None
                )
                canon_b_q_t = (
                    _upload_tensor(_transpose_canon_4(_parse_f32_np(_slice(_req(f"{pfx}.canon_b_q")), records[f"{pfx}.canon_b_q"], (Q, 4)), Q, f"{pfx}.canon_b_q"), dev)
                    if has_b
                    else None
                )
                canon_b_k_t = (
                    _upload_tensor(_transpose_canon_4(_parse_f32_np(_slice(_req(f"{pfx}.canon_b_k")), records[f"{pfx}.canon_b_k"], (KV, 4)), KV, f"{pfx}.canon_b_k"), dev)
                    if has_b
                    else None
                )
                canon_b_v_t = (
                    _upload_tensor(_transpose_canon_4(_parse_f32_np(_slice(_req(f"{pfx}.canon_b_v")), records[f"{pfx}.canon_b_v"], (KV, 4)), KV, f"{pfx}.canon_b_v"), dev)
                    if has_b
                    else None
                )
                canon_c_t = (
                    _upload_tensor(_transpose_canon_4(_parse_f32_np(_slice(_req(f"{pfx}.canon_c")), records[f"{pfx}.canon_c"], (H, 4)), H, f"{pfx}.canon_c"), dev)
                    if has_c
                    else None
                )

                layers.append(
                    LayerGpuWeights(
                        is_global=is_global,
                        is_block_boundary=is_global,
                        qkog=qkog,
                        v=v,
                        o=o,
                        gate=gate,
                        up=up,
                        up_g256=up_g256,
                        down=down,
                        input_layernorm=in_ln,
                        post_attention_layernorm=post_ln,
                        q_norm=q_norm,
                        k_norm=k_norm,
                        attn_sub_norm=attn_sub,
                        mlp_sub_norm=mlp_sub,
                        v_res_logit=v_res_logit,
                        attn_q_eff=attn_q_eff,
                        ffn_q_eff=ffn_q_eff,
                        canon_a_t=canon_a_t,
                        canon_b_q_t=canon_b_q_t,
                        canon_b_k_t=canon_b_k_t,
                        canon_b_v_t=canon_b_v_t,
                        canon_c_t=canon_c_t,
                    )
                )

    # Precompute RoPE cos/sin table validated and aligned with kv_cache.py defaults
    half = hd // 2
    if max_pos_override is None:
        max_pos = (
            min(meta.max_position_embeddings, 4096)
            if meta.model_type == "granite"
            else meta.max_position_embeddings
        )
    else:
        mp = int(max_pos_override)
        if mp < 1 or mp > meta.max_position_embeddings:
            raise ValueError(
                f"max_pos_override={mp} must be in 1..{meta.max_position_embeddings}"
            )
        max_pos = mp
    inv_freq = 1.0 / (np.float64(meta.rope_theta) ** ((2.0 * np.arange(half, dtype=np.float64)) / np.float64(hd)))
    pos_idx = np.arange(max_pos, dtype=np.float64)[:, None]
    ang = pos_idx * inv_freq[None, :]
    rope_cos = _upload_tensor(np.cos(ang).astype(np.float32), dev)
    rope_sin = _upload_tensor(np.sin(ang).astype(np.float32), dev)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    def _tb(t: Optional[torch.Tensor]) -> int:
        return 0 if t is None else int(t.numel() * t.element_size())

    total_vram = (
        (embed_tokens.nbytes() if embed_tokens.data.device.type == "cuda" else 0)
        + (lm_head.nbytes() if lm_head is not None else 0)
        + _tb(final_norm)
        + _tb(final_q_eff)
        + _tb(rad_h)
        + (_tb(rad_q) if Q != H else 0)
        + _tb(rad_i)
        + _tb(rope_cos)
        + _tb(rope_sin)
    )
    for lw in layers:
        total_vram += (
            lw.qkog.nbytes()
            + lw.v.nbytes()
            + lw.o.nbytes()
            + lw.gate.nbytes()
            + (lw.up.nbytes() if lw.up is not None else 0)
            + (lw.up_g256.nbytes() if lw.up_g256 is not None else 0)
            + lw.down.nbytes()
            + _tb(lw.input_layernorm)
            + _tb(lw.post_attention_layernorm)
            + _tb(lw.q_norm)
            + _tb(lw.k_norm)
            + _tb(lw.attn_sub_norm)
            + _tb(lw.mlp_sub_norm)
            + _tb(lw.v_res_logit)
            + _tb(lw.attn_q_eff)
            + _tb(lw.ffn_q_eff)
            + _tb(lw.canon_a_t)
            + _tb(lw.canon_b_q_t)
            + _tb(lw.canon_b_k_t)
            + _tb(lw.canon_b_v_t)
            + _tb(lw.canon_c_t)
        )

    return RalphGpuWeights(
        metadata=meta,
        device=dev,
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        final_norm=final_norm,
        final_q_eff=final_q_eff,
        rad_h=rad_h,
        rad_q=rad_q,
        rad_i=rad_i,
        layers=layers,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        weights_vram_bytes=total_vram,
    )
