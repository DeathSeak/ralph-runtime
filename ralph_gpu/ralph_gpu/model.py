"""
model.py — Full `RalphForCausalLM` (`Ralph`) GPU inference engine with CUDA Graph decode
capture/replay, chunked Triton/cuBLAS W2A16 prefill, circular FP16 SWA KV cache, and GPU sampler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from . import _C, triton_gemm
from .kv_cache import RalphGpuKvCache
from .loader import (
    DTYPE_Q4_0,
    DTYPE_Q6_K,
    DTYPE_Q8_0,
    HeadTensor,
    RalphGpuWeights,
    RalphMetadata,
    VerifyMode,
    load_ralph_gpu,
)


@dataclass
class ForwardStats:
    active_ffn_rows: int = 0
    total_ffn_rows: int = 0

    @property
    def active_pct(self) -> float:
        if self.total_ffn_rows == 0:
            return 0.0
        return 100.0 * float(self.active_ffn_rows) / float(self.total_ffn_rows)


@dataclass
class SamplingParams:
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    seed: int = 42

    def validate(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {self.temperature}")
        if not math.isfinite(self.top_p) or not (0.0 <= self.top_p <= 1.0):
            raise ValueError(f"top_p must be finite and in [0, 1], got {self.top_p}")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty must be finite and > 0, got {self.repetition_penalty}")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {self.top_k!r}")


def sample_next_token(
    logits_f32: torch.Tensor,
    params: SamplingParams,
    recent_tokens: Sequence[int] = (),
    generator: Optional[torch.Generator] = None,
) -> int:
    """
    Validated GPU-native FP32 token sampler:
      - Rejects empty & NaN/Inf logits before argmax/softmax
      - Deduplicates recent_tokens before repetition_penalty (never rp^k exponential blowup)
      - Greedy fast path when temperature < 1e-3 or top_p == 0.0 or top_k == 1
    """
    params.validate()
    if logits_f32.dim() != 1:
        logits_f32 = logits_f32.view(-1)
    if logits_f32.numel() == 0:
        raise ValueError("Cannot sample from empty logits tensor")
    if not bool(torch.isfinite(logits_f32).all().item()):
        raise ValueError("Non-finite (NaN/Inf) logits detected in sampler")

    logits = logits_f32
    if params.repetition_penalty != 1.0 and recent_tokens:
        # Clone once only when modifying logits with repetition penalty
        logits = logits.clone()
        vocab = logits.shape[0]
        uniq = sorted({int(t) for t in recent_tokens if 0 <= int(t) < vocab})
        if uniq:
            idx = torch.tensor(uniq, dtype=torch.long, device=logits.device)
            vals = logits.index_select(0, idx)
            rp = float(params.repetition_penalty)
            penalized = torch.where(vals > 0.0, vals / rp, vals * rp)
            logits.index_copy_(0, idx, penalized)

    if params.temperature < 1e-3 or params.top_p == 0.0 or params.top_k == 1:
        return int(torch.argmax(logits).item())

    scaled = logits / float(params.temperature)
    v_size = scaled.shape[0]
    if 0 < params.top_k < v_size:
        top_vals, top_idx = torch.topk(scaled, k=params.top_k, sorted=True)
    else:
        top_vals, top_idx = torch.sort(scaled, descending=True)

    # Shift by max logit (top_vals[0]) to prevent FP32 overflow -> NaN in softmax
    probs = F.softmax(top_vals - top_vals[0], dim=-1)
    if params.top_p < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        remove = (cdf - probs) > float(params.top_p)
        remove[0] = False
        probs = probs.masked_fill(remove, 0.0)
    p_sum = probs.sum()
    if not bool(torch.isfinite(p_sum).item()) or float(p_sum.item()) <= 0.0:
        return int(top_idx[0].item())
    if params.top_p < 1.0:
        probs = probs / p_sum

    choice = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return int(top_idx[choice].item())


class GpuWorkspace:
    """Static-address GPU buffers guaranteeing zero dynamic allocation during CUDA Graph decode."""

    def __init__(self, meta: RalphMetadata, device: torch.device, num_splits: int = 16) -> None:
        self.device = device
        self.num_splits = int(num_splits)
        H = meta.hidden_size
        I = meta.intermediate_size
        V = meta.vocab_size
        nq = meta.num_attention_heads
        nkv = meta.num_key_value_heads
        hd = meta.head_dim
        Q = nq * hd
        KV = nkv * hd
        qkog_dim = Q + KV + (Q if meta.use_oga else 0)
        max_blocks = ((meta.num_hidden_layers // meta.global_attn_every) + 2) if meta.use_block_attnres else 1

        self.max_blocks = max_blocks
        self.blocks_flat = torch.zeros((max_blocks, H), dtype=torch.float16, device=device)
        self.block_inv_rms = torch.zeros((max_blocks,), dtype=torch.float32, device=device)
        self.partial = torch.zeros((H,), dtype=torch.float16, device=device)
        self.h_attn = torch.zeros((H,), dtype=torch.float16, device=device)
        self.h_ffn = torch.zeros((H,), dtype=torch.float16, device=device)
        self.xn = torch.zeros((H,), dtype=torch.float16, device=device)
        self.qkog = torch.zeros((qkog_dim,), dtype=torch.float16, device=device)
        self.v = torch.zeros((KV,), dtype=torch.float16, device=device)
        self.v0 = torch.zeros((KV,), dtype=torch.float16, device=device)
        self.q_head = torch.zeros((nq, hd), dtype=torch.float16, device=device)
        self.attn_out = torch.zeros((Q,), dtype=torch.float16, device=device)
        self.attn_norm_out = torch.zeros((Q,), dtype=torch.float16, device=device)
        self.delta = torch.zeros((H,), dtype=torch.float16, device=device)
        self.ffn_mid = torch.zeros((I,), dtype=torch.float16, device=device)
        self.ffn_norm_out = torch.zeros((I,), dtype=torch.float16, device=device)
        self.attn_partial_m = torch.zeros((nq, self.num_splits), dtype=torch.float32, device=device)
        self.attn_partial_l = torch.zeros((nq, self.num_splits), dtype=torch.float32, device=device)
        self.attn_partial_o = torch.zeros((nq, self.num_splits, hd), dtype=torch.float32, device=device)
        self.gemv_partial = torch.zeros((4, max(H, I)), dtype=torch.float32, device=device)
        max_dim = max(H, I)
        self.xq_buf = torch.zeros((max_dim,), dtype=torch.int8, device=device)
        self.xs_buf = torch.zeros((max_dim // 32,), dtype=torch.float32, device=device)
        self.logits = torch.zeros((V,), dtype=torch.float32, device=device)
        self.token_id_dev = torch.zeros((1,), dtype=torch.int32, device=device)
        self.active_ffn_dev = torch.zeros((1,), dtype=torch.int32, device=device)

        bufs = (
            self.blocks_flat,
            self.block_inv_rms,
            self.partial,
            self.h_attn,
            self.h_ffn,
            self.xn,
            self.qkog,
            self.v,
            self.v0,
            self.q_head,
            self.attn_out,
            self.attn_norm_out,
            self.delta,
            self.ffn_mid,
            self.ffn_norm_out,
            self.attn_partial_m,
            self.attn_partial_l,
            self.attn_partial_o,
            self.gemv_partial,
            self.xq_buf,
            self.xs_buf,
            self.logits,
            self.token_id_dev,
            self.active_ffn_dev,
        )
        self.workspace_vram_bytes = sum(int(t.numel() * t.element_size()) for t in bufs)


class RalphGpuModel:
    """
    Full Ralph GPU runtime supporting:
      - Zero-repack `.ralph` v1 weights
      - Chunked Triton W2A16 / cuBLAS FP16 Tensor-Core prefill with circular SWA
      - CUDA Graph captured 28-layer single-token decode (eager fallback selectable)
    """

    def __init__(
        self,
        weights: RalphGpuWeights,
        max_pos_override: Optional[int] = None,
        use_cuda_graph: bool = True,
        fp16_act: bool = False,
        kv_dtype: str = "fp16",
    ) -> None:
        self.weights = weights
        self.meta = weights.metadata
        self.device = weights.device
        self.kv = RalphGpuKvCache(
            self.meta, device=self.device, max_pos_override=max_pos_override, kv_dtype=kv_dtype
        )
        self.ws = GpuWorkspace(self.meta, device=self.device)
        self.is_reglu2 = self.meta.ffn_type == "reglu2"
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        self.fp16_act = bool(fp16_act)
        self.sm_count = (
            int(torch.cuda.get_device_properties(self.device).multi_processor_count)
            if self.device.type == "cuda"
            else 1
        )
        self.embed_on_cpu = weights.embed_tokens.data.device.type == "cpu"
        if self.embed_on_cpu:
            # 4-slot pinned ring + CUDA events keep Host->Device 1-row staging CUDA-Graph safe.
            self._embed_np = weights.embed_tokens.data.numpy()
            self._embed_ring = torch.zeros(
                (4, self.meta.hidden_size),
                dtype=torch.float16,
                pin_memory=(self.device.type == "cuda"),
            )
            self._embed_ring_np = self._embed_ring.numpy()
            self._embed_ring_events = (
                [torch.cuda.Event() for _ in range(4)] if self.device.type == "cuda" else []
            )
            self._embed_ring_idx = 0

        self._graph_logits: Optional[torch.cuda.CUDAGraph] = None
        self._graph_no_logits: Optional[torch.cuda.CUDAGraph] = None
        if self.use_cuda_graph:
            self._capture_decode_graphs()

    def _dequant_embed_rows_cpu(self, token_ids: Sequence[int]) -> np.ndarray:
        H = self.meta.hidden_size
        idx = np.asarray(token_ids, dtype=np.int64)
        rows = self._embed_np[idx]
        m = len(idx)
        dt = self.weights.embed_tokens.dtype
        if dt == DTYPE_Q8_0:
            nb = H // 32
            q = rows[:, :H].view(np.int8).reshape(m, nb, 32).astype(np.float32)
            s = np.ascontiguousarray(rows[:, H : H + 2 * nb]).view(np.float16).reshape(m, nb, 1).astype(np.float32)
            val = (q * s).reshape(m, H)
        elif dt == DTYPE_Q4_0:
            nb = H // 32
            half_h = H // 2
            p = rows[:, :half_h].reshape(m, nb, 16)
            q = np.concatenate([p & np.uint8(0x0F), p >> np.uint8(4)], axis=-1).astype(np.float32) - 8.0
            s = np.ascontiguousarray(rows[:, half_h : half_h + 2 * nb]).view(np.float16).reshape(m, nb, 1).astype(np.float32)
            val = (q * s).reshape(m, H)
        elif dt == DTYPE_Q6_K:
            nb32 = H // 32
            nsu = H // 256
            off_qh = H // 2
            off_sc = (3 * H) // 4
            off_d = (13 * H) // 16
            ql = rows[:, :off_qh].reshape(m, nb32, 16)
            qh = rows[:, off_qh:off_sc].reshape(m, nb32, 8)
            sc = rows[:, off_sc:off_d].view(np.int8).reshape(m, nsu, 16).astype(np.float32)
            d = np.ascontiguousarray(rows[:, off_d : off_d + 2 * nsu]).view(np.float16).reshape(m, nsu, 1).astype(np.float32)
            ql_u = np.concatenate([ql & np.uint8(0x0F), ql >> np.uint8(4)], axis=-1)
            qh_u = np.concatenate(
                [qh & np.uint8(3), (qh >> np.uint8(2)) & np.uint8(3), (qh >> np.uint8(4)) & np.uint8(3), (qh >> np.uint8(6)) & np.uint8(3)],
                axis=-1,
            )
            q6 = ((ql_u | (qh_u << np.uint8(4))).astype(np.float32) - 32.0).reshape(m, nsu, 16, 16)
            val = (q6 * (d * sc)[..., None]).reshape(m, H)
        else:
            raise ValueError(f"Unsupported CPU embed dtype={dt}")
        out_f16 = np.clip(val, -65504.0, 65504.0).astype(np.float16)
        if self.meta.embedding_multiplier != 1.0:
            out_f16 = np.clip(
                out_f16.astype(np.float32) * float(self.meta.embedding_multiplier), -65504.0, 65504.0
            ).astype(np.float16)
        return out_f16

    def _stage_cpu_embed_token(self, tid: int) -> None:
        slot = self._embed_ring_idx & 3
        self._embed_ring_idx += 1
        if self._embed_ring_events:
            self._embed_ring_events[slot].synchronize()
        out_f16 = self._dequant_embed_rows_cpu([tid])[0]
        self._embed_ring_np[slot][:] = out_f16
        self.ws.partial.copy_(self._embed_ring[slot], non_blocking=(self.device.type == "cuda"))
        if self._embed_ring_events:
            self._embed_ring_events[slot].record(torch.cuda.current_stream(self.device))

    @staticmethod
    def _embed_lookup_single(emb: HeadTensor, tok_dev: torch.Tensor, out: torch.Tensor, V: int, H: int) -> None:
        if emb.dtype == DTYPE_Q8_0:
            _C.embed_lookup_q8_0_f16(emb.data, tok_dev, out, V, H, emb.row_stride)
        elif emb.dtype == DTYPE_Q4_0:
            _C.embed_lookup_q4_0_f16(emb.data, tok_dev, out, V, H, emb.row_stride)
        elif emb.dtype == DTYPE_Q6_K:
            _C.embed_lookup_q6_k_f16(emb.data, tok_dev, out, V, H, emb.row_stride)
        else:
            raise ValueError(f"Unsupported embed dtype={emb.dtype}")

    @staticmethod
    def _embed_lookup_batch(emb: HeadTensor, tok_ids: torch.Tensor, out: torch.Tensor, V: int, H: int) -> None:
        if emb.dtype == DTYPE_Q8_0:
            _C.embed_lookup_q8_0_batch_f16(emb.data, tok_ids, out, V, H, emb.row_stride)
        elif emb.dtype == DTYPE_Q4_0:
            _C.embed_lookup_q4_0_batch_f16(emb.data, tok_ids, out, V, H, emb.row_stride)
        elif emb.dtype == DTYPE_Q6_K:
            _C.embed_lookup_q6_k_batch_f16(emb.data, tok_ids, out, V, H, emb.row_stride)
        else:
            raise ValueError(f"Unsupported embed dtype={emb.dtype}")

    @staticmethod
    def _gemv_head(
        head: HeadTensor,
        x_f16: torch.Tensor,
        out_f32: torch.Tensor,
        V: int,
        H: int,
        xq_pre: Optional[torch.Tensor] = None,
        xs_pre: Optional[torch.Tensor] = None,
    ) -> None:
        if head.dtype == DTYPE_Q8_0:
            _C.gemv_q8_0_dp4a_f16(head.data, x_f16, out_f32, V, H, head.row_stride, xq_pre, xs_pre)
        elif head.dtype == DTYPE_Q4_0:
            _C.gemv_q4_0_dp4a_f16(head.data, x_f16, out_f32, V, H, head.row_stride, xq_pre, xs_pre)
        elif head.dtype == DTYPE_Q6_K:
            _C.gemv_q6_k_dp4a_f16(head.data, x_f16, out_f32, V, H, head.row_stride, xq_pre, xs_pre)
        else:
            raise ValueError(f"Unsupported lm_head dtype={head.dtype}")

    @staticmethod
    def _quant_kv_q8(t_f16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tf = torch.clamp(t_f16, -65504.0, 65504.0).float()
        amax = tf.abs().amax(dim=-1)
        sc = torch.where(amax < 1e-30, torch.zeros_like(amax), amax / 127.0).clamp(0.0, 65504.0).to(torch.float16)
        sc_f = sc.float()
        inv = torch.where(sc_f > 0.0, 1.0 / sc_f.clamp(min=1e-30), torch.zeros_like(sc_f))
        q = torch.round(tf * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        return q, sc

    def _adaptive_split_k_g256(self, O: int, K: int) -> int:
        n_tiles = (O + 31) // 32
        n_chunks64 = K // 64
        if n_tiles < self.sm_count and n_chunks64 >= 32:
            return 4
        if K >= 8192 and n_tiles <= 8 * self.sm_count and n_chunks64 >= 32:
            return 4
        if n_tiles < 2 * self.sm_count and n_chunks64 >= 16:
            return 2
        return 1

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        device: torch.device | str = "cuda:0",
        verify: VerifyMode = VerifyMode.STRICT,
        max_pos_override: Optional[int] = None,
        use_cuda_graph: bool = True,
        fp16_act: bool = False,
        cpu_embed: bool = False,
        kv_dtype: str = "fp16",
    ) -> "RalphGpuModel":
        dev = torch.device(device)
        repack_prmt = (not fp16_act) and (dev.type == "cuda")
        weights = load_ralph_gpu(
            path,
            device=dev,
            verify=verify,
            max_pos_override=max_pos_override,
            repack_prmt=repack_prmt,
            cpu_embed=cpu_embed,
        )
        return cls(
            weights,
            max_pos_override=max_pos_override,
            use_cuda_graph=use_cuda_graph,
            fp16_act=fp16_act,
            kv_dtype=kv_dtype,
        )

    @property
    def static_vram_bytes(self) -> int:
        return self.weights.weights_vram_bytes + self.kv.kv_vram_bytes + self.ws.workspace_vram_bytes

    def reset(self) -> None:
        self.kv.reset()
        self.ws.logits.zero_()

    def _capture_decode_graphs(self) -> None:
        """Capture both logits and no-logits decode CUDA graphs on an isolated stream."""
        self.kv.reset()
        self.ws.token_id_dev.zero_()
        self.kv.set_pos(0)
        if self.embed_on_cpu:
            self._stage_cpu_embed_token(0)

        cap_stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                self._decode_body_ops(compute_logits=True)
            g_log = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_log, stream=cap_stream):
                self._decode_body_ops(compute_logits=True)

            for _ in range(2):
                self._decode_body_ops(compute_logits=False)
            g_nolog = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_nolog, stream=cap_stream):
                self._decode_body_ops(compute_logits=False)

        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        torch.cuda.synchronize(self.device)
        self._graph_logits = g_log
        self._graph_no_logits = g_nolog
        self.kv.reset()

    def _decode_body_ops(self, compute_logits: bool) -> None:
        w = self.weights
        meta = self.meta
        ws = self.ws
        kv = self.kv

        H = meta.hidden_size
        I = meta.intermediate_size
        V = meta.vocab_size
        nq = meta.num_attention_heads
        nkv = meta.num_key_value_heads
        hd = meta.head_dim
        Q = nq * hd
        KV = nkv * hd
        qkog_dim = Q + KV + (Q if meta.use_oga else 0)
        eps = float(meta.rms_norm_eps)
        max_blocks = ws.max_blocks

        ws.active_ffn_dev.zero_()

        # 1. Embedding lookup (Q8_0 / Q6_K / Q4_0) -> ws.partial so fused_pre_proj_decode handles both AttnRes and No-AttnRes
        if not self.embed_on_cpu:
            self._embed_lookup_single(w.embed_tokens, ws.token_id_dev, ws.partial, V, H)
            if meta.embedding_multiplier != 1.0:
                ws.partial.mul_(float(meta.embedding_multiplier))

        rad_h = w.rad_h if meta.use_fullh else None
        rad_q = w.rad_q if meta.use_fullh else None
        rad_i = w.rad_i if meta.use_fullh else None
        attn_scale = float(meta.attention_multiplier) if meta.attention_multiplier > 0.0 else 0.0
        is_g256 = meta.quant_group_size == 256
        use_preq = not self.fp16_act
        use_preq_2b = use_preq and is_g256
        delta_scale = float(meta.residual_multiplier)
        head_q8 = w.lm_head if w.lm_head is not None else w.embed_tokens
        xq_h = ws.xq_buf[:H] if use_preq else None
        xs_h = ws.xs_buf[: H // 32] if use_preq else None
        xq_h_2b = ws.xq_buf[:H] if use_preq_2b else None
        xs_h_2b = ws.xs_buf[: H // 32] if use_preq_2b else None
        xq_q_2b = ws.xq_buf[:Q] if use_preq_2b else None
        xs_q_2b = ws.xs_buf[: Q // 32] if use_preq_2b else None
        xq_i_2b = ws.xq_buf[:I] if use_preq_2b else None
        xs_i_2b = ws.xs_buf[: I // 32] if use_preq_2b else None

        # 2. Decoder layers (mega-fused pre-proj + fused QKOG/V + fused CanonB/RoPE/KV + GQA)
        for li, lw in enumerate(w.layers):
            n_blocks_done = (1 + (li // meta.global_attn_every)) if meta.use_block_attnres else 1
            has_partial = ((li % meta.global_attn_every) != 0) if meta.use_block_attnres else True
            apply_rope = (not lw.is_global) or meta.use_rope_on_global
            if lw.canon_a_t is not None:
                assert kv.canon_a is not None
                canon_a_st = kv.canon_a[li]
            else:
                canon_a_st = None

            if li == 0:
                _C.fused_pre_proj_decode_f16(
                    None,
                    None,
                    ws.blocks_flat,
                    ws.block_inv_rms,
                    ws.partial,
                    lw.attn_q_eff if meta.use_block_attnres else None,
                    lw.canon_a_t,
                    canon_a_st,
                    kv.pos_dev,
                    lw.input_layernorm,
                    rad_h,
                    ws.h_attn,
                    ws.xn,
                    H,
                    1,
                    max_blocks,
                    0 if meta.use_block_attnres else -1,
                    False,
                    False,
                    False,
                    meta.use_fullh,
                    eps,
                    out_xq=xq_h_2b,
                    out_xs=xs_h_2b,
                )
            else:
                prev_boundary = w.layers[li - 1].is_block_boundary
                _C.fused_pre_proj_decode_f16(
                    ws.delta,
                    None if meta.use_block_attnres else ws.h_ffn,
                    ws.blocks_flat,
                    ws.block_inv_rms,
                    ws.partial,
                    lw.attn_q_eff if meta.use_block_attnres else None,
                    lw.canon_a_t,
                    canon_a_st,
                    kv.pos_dev,
                    lw.input_layernorm,
                    rad_h,
                    ws.h_attn,
                    ws.xn,
                    H,
                    n_blocks_done,
                    max_blocks,
                    (n_blocks_done - 1) if (meta.use_block_attnres and prev_boundary) else -1,
                    False,
                    has_partial if meta.use_block_attnres else False,
                    False,
                    meta.use_fullh,
                    eps,
                    delta_scale=delta_scale,
                    out_xq=xq_h_2b,
                    out_xs=xs_h_2b,
                )

            if is_g256:
                if lw.qkog.is_prmt_u32 and not self.fp16_act:
                    _C.fused_gemv_qkog_v_g256_prmt_f16(
                        lw.qkog.weights,
                        lw.qkog.scales_f16,
                        lw.v.weights,
                        lw.v.polarity_i32,
                        lw.v.scales_f16,
                        ws.xn,
                        ws.qkog,
                        ws.v,
                        qkog_dim,
                        KV,
                        H,
                        xq_pre=xq_h_2b,
                        xs_pre=xs_h_2b,
                    )
                else:
                    _C.fused_gemv_qkog_v_g256_f16(
                        lw.qkog.weights,
                        lw.qkog.scales_f16,
                        lw.v.weights,
                        lw.v.polarity_i32,
                        lw.v.scales_f16,
                        ws.xn,
                        ws.qkog,
                        ws.v,
                        qkog_dim,
                        KV,
                        H,
                    )
            else:
                _C.fused_gemv_qkog_v_f16(
                    lw.qkog.weights,
                    lw.qkog.scales_f16,
                    lw.v.weights,
                    lw.v.polarity_i32,
                    lw.v.scales_f16,
                    ws.xn,
                    ws.qkog,
                    ws.v,
                    qkog_dim,
                    KV,
                    H,
                )

            if lw.canon_b_q_t is not None:
                assert (
                    lw.canon_b_k_t is not None
                    and lw.canon_b_v_t is not None
                    and kv.canon_b_q is not None
                    and kv.canon_b_k is not None
                    and kv.canon_b_v is not None
                )
                cbq_st, cbk_st, cbv_st = kv.canon_b_q[li], kv.canon_b_k[li], kv.canon_b_v[li]
            else:
                cbq_st, cbk_st, cbv_st = None, None, None

            if kv.kv_dtype == "q8":
                assert kv.k_scales is not None and kv.v_scales is not None
                _C.rope_qknorm_skipv1_kv_write_q8_f16(
                    ws.qkog,
                    ws.v,
                    ws.v0,
                    lw.q_norm,
                    lw.k_norm,
                    lw.v_res_logit,
                    w.rope_cos,
                    w.rope_sin,
                    ws.q_head,
                    kv.k_caches[li],
                    kv.v_caches[li],
                    kv.k_scales[li],
                    kv.v_scales[li],
                    kv.pos_dev,
                    nq,
                    nkv,
                    hd,
                    kv.capacities[li],
                    lw.is_global,
                    meta.use_value_residual,
                    li,
                    eps,
                    canon_bq_w4=lw.canon_b_q_t,
                    canon_bq_state=cbq_st,
                    canon_bk_w4=lw.canon_b_k_t,
                    canon_bk_state=cbk_st,
                    canon_bv_w4=lw.canon_b_v_t,
                    canon_bv_state=cbv_st,
                    apply_rope=apply_rope,
                )

                _C.gqa_decode_flash_q8_kv_f16(
                    ws.q_head,
                    kv.k_caches[li],
                    kv.v_caches[li],
                    kv.k_scales[li],
                    kv.v_scales[li],
                    ws.attn_partial_m,
                    ws.attn_partial_l,
                    ws.attn_partial_o,
                    ws.attn_out,
                    kv.pos_dev,
                    nq,
                    nkv,
                    hd,
                    kv.capacities[li],
                    ws.num_splits,
                    lw.is_global,
                    attn_scale=attn_scale,
                )
            else:
                _C.rope_qknorm_skipv1_kv_write_f16(
                    ws.qkog,
                    ws.v,
                    ws.v0,
                    lw.q_norm,
                    lw.k_norm,
                    lw.v_res_logit,
                    w.rope_cos,
                    w.rope_sin,
                    ws.q_head,
                    kv.k_caches[li],
                    kv.v_caches[li],
                    kv.pos_dev,
                    nq,
                    nkv,
                    hd,
                    kv.capacities[li],
                    lw.is_global,
                    meta.use_value_residual,
                    li,
                    eps,
                    canon_bq_w4=lw.canon_b_q_t,
                    canon_bq_state=cbq_st,
                    canon_bk_w4=lw.canon_b_k_t,
                    canon_bk_state=cbk_st,
                    canon_bv_w4=lw.canon_b_v_t,
                    canon_bv_state=cbv_st,
                    apply_rope=apply_rope,
                )

                _C.gqa_decode_flash_fp16_kv_f16(
                    ws.q_head,
                    kv.k_caches[li],
                    kv.v_caches[li],
                    ws.attn_partial_m,
                    ws.attn_partial_l,
                    ws.attn_partial_o,
                    ws.attn_out,
                    kv.pos_dev,
                    nq,
                    nkv,
                    hd,
                    kv.capacities[li],
                    ws.num_splits,
                    lw.is_global,
                    attn_scale=attn_scale,
                )

            og_view = ws.qkog[Q + KV : 2 * Q + KV] if meta.use_oga else None
            _C.rmsnorm_fwht_rademacher_f16(
                ws.attn_out, og_view, lw.attn_sub_norm, rad_q, ws.attn_norm_out, meta.use_fullh, eps,
                out_xq=xq_q_2b, out_xs=xs_q_2b,
            )
            if is_g256:
                if lw.o.is_prmt_u32 and not self.fp16_act:
                    _C.gemv_q2_arm10_g256_prmt_f16(
                        lw.o.weights, lw.o.scales_f16, ws.attn_norm_out, ws.delta, H, Q,
                        ws.gemv_partial, self._adaptive_split_k_g256(H, Q),
                        xq_pre=xq_q_2b, xs_pre=xs_q_2b,
                    )
                else:
                    _C.gemv_q2_arm10_g256_f16(lw.o.weights, lw.o.scales_f16, ws.attn_norm_out, ws.delta, H, Q)
            else:
                o_split_k = 2 if (Q >= 1024 and H <= 2048) else 1
                _C.gemv_q2_arm10_f16(
                    lw.o.weights, lw.o.scales_f16, ws.attn_norm_out, ws.delta, H, Q, 0, 0, ws.gemv_partial, o_split_k
                )

            if lw.canon_c_t is not None:
                assert kv.canon_c is not None
                canon_c_st = kv.canon_c[li]
            else:
                canon_c_st = None

            _C.fused_pre_proj_decode_f16(
                ws.delta,
                None if meta.use_block_attnres else ws.h_attn,
                ws.blocks_flat,
                ws.block_inv_rms,
                ws.partial,
                lw.ffn_q_eff if meta.use_block_attnres else None,
                lw.canon_c_t,
                canon_c_st,
                kv.pos_dev,
                lw.post_attention_layernorm,
                rad_h,
                ws.h_ffn,
                ws.xn,
                H,
                n_blocks_done,
                max_blocks,
                -1,
                (not has_partial) if meta.use_block_attnres else False,
                True if meta.use_block_attnres else False,
                False,
                meta.use_fullh,
                eps,
                delta_scale=delta_scale,
                out_xq=xq_h_2b,
                out_xs=xs_h_2b,
            )

            if is_g256:
                assert lw.up_g256 is not None
                if lw.gate.is_prmt_u32 and not self.fp16_act:
                    _C.ffn_dense_swiglu_q2_g256_prmt_f16(
                        lw.gate.weights,
                        lw.gate.scales_f16,
                        lw.up_g256.weights,
                        lw.up_g256.scales_f16,
                        ws.xn,
                        ws.ffn_mid,
                        I,
                        H,
                        xq_pre=xq_h_2b,
                        xs_pre=xs_h_2b,
                    )
                else:
                    _C.ffn_dense_swiglu_q2_g256_f16(
                        lw.gate.weights,
                        lw.gate.scales_f16,
                        lw.up_g256.weights,
                        lw.up_g256.scales_f16,
                        ws.xn,
                        ws.ffn_mid,
                        I,
                        H,
                    )
            elif self.is_reglu2:
                assert lw.up is not None
                _C.ffn_sparse_reglu2_q2_f16(
                    lw.gate.weights,
                    lw.gate.scales_f16,
                    lw.up.weights,
                    lw.up.scales_f16,
                    ws.xn,
                    ws.ffn_mid,
                    I,
                    H,
                    lw.up.row_stride,
                    ws.active_ffn_dev,
                )
            else:
                assert lw.up is not None
                _C.ffn_dense_swiglu_q2_f16(
                    lw.gate.weights,
                    lw.gate.scales_f16,
                    lw.up.weights,
                    lw.up.scales_f16,
                    ws.xn,
                    ws.ffn_mid,
                    I,
                    H,
                    lw.up.row_stride,
                )

            _C.rmsnorm_fwht_rademacher_f16(
                ws.ffn_mid, None, lw.mlp_sub_norm, rad_i, ws.ffn_norm_out, meta.use_fullh, eps,
                out_xq=xq_i_2b, out_xs=xs_i_2b,
            )
            if is_g256:
                if lw.down.is_prmt_u32 and not self.fp16_act:
                    _C.gemv_q2_arm10_g256_prmt_f16(
                        lw.down.weights, lw.down.scales_f16, ws.ffn_norm_out, ws.delta, H, I,
                        ws.gemv_partial, self._adaptive_split_k_g256(H, I),
                        xq_pre=xq_i_2b, xs_pre=xs_i_2b,
                    )
                else:
                    _C.gemv_q2_arm10_g256_f16(lw.down.weights, lw.down.scales_f16, ws.ffn_norm_out, ws.delta, H, I)
            else:
                down_split_k = 4 if (I >= 2048 and H <= 2048) else 1
                _C.gemv_q2_arm10_f16(
                    lw.down.weights, lw.down.scales_f16, ws.ffn_norm_out, ws.delta, H, I, 0, 0, ws.gemv_partial, down_split_k
                )

        if compute_logits:
            if meta.use_block_attnres:
                final_blocks = 1 + (meta.num_hidden_layers // meta.global_attn_every)
                last_boundary = w.layers[-1].is_block_boundary
                assert w.final_q_eff is not None
                _C.fused_pre_proj_decode_f16(
                    ws.delta,
                    None,
                    ws.blocks_flat,
                    ws.block_inv_rms,
                    ws.partial,
                    w.final_q_eff,
                    None,
                    None,
                    kv.pos_dev,
                    w.final_norm,
                    None,
                    None,
                    ws.xn,
                    H,
                    final_blocks,
                    max_blocks,
                    (final_blocks - 1) if last_boundary else -1,
                    False,
                    not last_boundary,
                    False,
                    False,
                    eps,
                    delta_scale=delta_scale,
                    out_xq=xq_h,
                    out_xs=xs_h,
                )
            else:
                _C.fused_pre_proj_decode_f16(
                    ws.delta,
                    ws.h_ffn,
                    ws.blocks_flat,
                    ws.block_inv_rms,
                    ws.partial,
                    None,
                    None,
                    None,
                    kv.pos_dev,
                    w.final_norm,
                    None,
                    None,
                    ws.xn,
                    H,
                    1,
                    max_blocks,
                    -1,
                    False,
                    False,
                    False,
                    False,
                    eps,
                    delta_scale=delta_scale,
                    out_xq=xq_h,
                    out_xs=xs_h,
                )

            self._gemv_head(head_q8, ws.xn, ws.logits, V, H, xq_pre=xq_h, xs_pre=xs_h)
            if meta.logits_scaling != 1.0:
                ws.logits.mul_(1.0 / float(meta.logits_scaling))

    @torch.no_grad()
    def forward_token(
        self,
        token_id: int,
        compute_logits: bool = True,
        record_stats: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[ForwardStats]]:
        """Single-token forward pass. Uses captured CUDA Graph when enabled."""
        tid = int(token_id)
        if tid < 0 or tid >= self.meta.vocab_size:
            raise ValueError(f"token_id={tid} out of range [0, {self.meta.vocab_size})")
        pos = self.kv.seq_len
        if pos >= self.kv.max_pos:
            raise ValueError(f"Context length exceeded: pos={pos}, max_pos={self.kv.max_pos}")

        self.ws.token_id_dev.fill_(tid)
        self.kv.set_pos(pos)
        if self.embed_on_cpu:
            self._stage_cpu_embed_token(tid)

        if self.use_cuda_graph:
            if self._graph_logits is None or self._graph_no_logits is None:
                self._capture_decode_graphs()
            graph = self._graph_logits if compute_logits else self._graph_no_logits
            assert graph is not None
            graph.replay()
        else:
            self._decode_body_ops(compute_logits=compute_logits)

        self.kv.seq_len = pos + 1

        stats: Optional[ForwardStats] = None
        if record_stats:
            total_rows = self.meta.num_hidden_layers * self.meta.intermediate_size
            act = int(self.ws.active_ffn_dev.item()) if self.is_reglu2 else total_rows
            stats = ForwardStats(active_ffn_rows=act, total_ffn_rows=total_rows)

        return (self.ws.logits if compute_logits else None), stats

    @torch.no_grad()
    def prefill(
        self,
        tokens: Sequence[int],
        compute_last_logits: bool = True,
    ) -> Optional[torch.Tensor]:
        """
        Chunked micro-batched prefill using Triton W2A16 / cuBLAS FP16 Tensor Cores and FP16 SDPA.
        Validates all token IDs and context bounds BEFORE mutating KV/Canon state.
        """
        n_tok = len(tokens)
        if n_tok == 0:
            raise ValueError("Prompt token list cannot be empty")
        V = self.meta.vocab_size
        for t in tokens:
            ti = int(t)
            if ti < 0 or ti >= V:
                raise ValueError(f"Token id {ti} out of range [0, {V})")
        if self.kv.seq_len + n_tok > self.kv.max_pos:
            raise ValueError(
                f"Context length exceeded: seq_len={self.kv.seq_len} + {n_tok} > max_pos={self.kv.max_pos}"
            )

        w = self.weights
        meta = self.meta
        kv = self.kv
        H = meta.hidden_size
        I = meta.intermediate_size
        nq = meta.num_attention_heads
        nkv = meta.num_key_value_heads
        hd = meta.head_dim
        Q = nq * hd
        KV = nkv * hd
        group = nq // nkv
        eps = float(meta.rms_norm_eps)
        max_blocks = self.ws.max_blocks
        chunk_max = min(512, meta.swa_window_size)
        is_g256 = meta.quant_group_size == 256
        qkog_dim = Q + KV + (Q if meta.use_oga else 0)
        use_int8_prefill = (
            is_g256
            and (not self.fp16_act)
            and (H % 256 == 0)
            and (Q % 256 == 0)
            and (I % 256 == 0)
            and triton_gemm.triton_int8_available(self.device)
        )
        sdpa_scale = float(meta.attention_multiplier) if meta.attention_multiplier > 0.0 else None
        head_q8 = w.lm_head if w.lm_head is not None else w.embed_tokens

        # Hoist prefill scratch allocations ONCE outside the chunk loop to eliminate per-chunk overhead.
        M_alloc = min(chunk_max, n_tok)
        blocks_flat_buf = torch.zeros((M_alloc, max_blocks, H), dtype=torch.float16, device=self.device)
        block_inv_rms_buf = torch.zeros((M_alloc, max_blocks), dtype=torch.float32, device=self.device)
        partial_buf = torch.zeros((M_alloc, H), dtype=torch.float16, device=self.device)
        h_attn_buf = torch.empty((M_alloc, H), dtype=torch.float16, device=self.device)
        h_ffn_buf = torch.empty((M_alloc, H), dtype=torch.float16, device=self.device)
        xn_buf = torch.empty((M_alloc, H), dtype=torch.float16, device=self.device)
        attn_norm_out_buf = torch.empty((M_alloc, Q), dtype=torch.float16, device=self.device)
        ffn_norm_out_buf = torch.empty((M_alloc, I), dtype=torch.float16, device=self.device)
        q_pm_flat = torch.empty((nq * M_alloc * hd,), dtype=torch.float16, device=self.device)
        k_pm_flat = torch.empty((nkv * M_alloc * hd,), dtype=torch.float16, device=self.device)
        v_pm_flat = torch.empty((nkv * M_alloc * hd,), dtype=torch.float16, device=self.device)
        v0_buf_full = torch.zeros((M_alloc, KV), dtype=torch.float16, device=self.device)
        qkog_buf = torch.empty((M_alloc, qkog_dim), dtype=torch.float16, device=self.device)
        v_in_buf = torch.empty((M_alloc, KV), dtype=torch.float16, device=self.device)
        delta_buf = torch.empty((M_alloc, H), dtype=torch.float16, device=self.device)
        g_out_buf = torch.empty((M_alloc, I), dtype=torch.float16, device=self.device)
        u_out_buf = torch.empty((M_alloc, I), dtype=torch.float16, device=self.device)
        ffn_act_buf = torch.empty((M_alloc, I), dtype=torch.float16, device=self.device)

        if use_int8_prefill and M_alloc >= 16:
            aq_h_buf: Optional[torch.Tensor] = torch.empty((M_alloc, H), dtype=torch.int8, device=self.device)
            sa_h_buf: Optional[torch.Tensor] = torch.empty((M_alloc, H // 256), dtype=torch.float16, device=self.device)
            aq_q_buf: Optional[torch.Tensor] = torch.empty((M_alloc, Q), dtype=torch.int8, device=self.device)
            sa_q_buf: Optional[torch.Tensor] = torch.empty((M_alloc, Q // 256), dtype=torch.float16, device=self.device)
            aq_i_buf: Optional[torch.Tensor] = torch.empty((M_alloc, I), dtype=torch.int8, device=self.device)
            sa_i_buf: Optional[torch.Tensor] = torch.empty((M_alloc, I // 256), dtype=torch.float16, device=self.device)
        else:
            aq_h_buf = sa_h_buf = aq_q_buf = sa_q_buf = aq_i_buf = sa_i_buf = None

        idx_start = 0
        last_final_h: Optional[torch.Tensor] = None

        try:
            while idx_start < n_tok:
                M = min(chunk_max, n_tok - idx_start)
                base_pos = kv.seq_len
                is_last_chunk = (idx_start + M) == n_tok

                chunk_toks = [int(x) for x in tokens[idx_start : idx_start + M]]
                tok_t = (
                    None
                    if self.embed_on_cpu
                    else torch.tensor(chunk_toks, dtype=torch.int32, device=self.device)
                )

                blocks_flat = blocks_flat_buf[:M]
                block_inv_rms = block_inv_rms_buf[:M]
                partial = partial_buf[:M]
                h_attn = h_attn_buf[:M]
                h_ffn = h_ffn_buf[:M]
                xn = xn_buf[:M]
                attn_norm_out = attn_norm_out_buf[:M]
                ffn_norm_out = ffn_norm_out_buf[:M]
                q_pm = q_pm_flat[: nq * M * hd].view(nq, M, hd)
                k_pm = k_pm_flat[: nkv * M * hd].view(nkv, M, hd)
                v_pm = v_pm_flat[: nkv * M * hd].view(nkv, M, hd)
                v0_buf = v0_buf_full[:M]
                qkog = qkog_buf[:M]
                v_in = v_in_buf[:M]
                delta = delta_buf[:M]
                g_out = g_out_buf[:M]
                u_out = u_out_buf[:M]
                ffn_act_f16 = ffn_act_buf[:M]

                if idx_start > 0:
                    blocks_flat.zero_()
                    block_inv_rms.zero_()
                    partial.zero_()
                    v0_buf.zero_()

                chunk_int8 = use_int8_prefill and M >= 16 and aq_h_buf is not None
                if chunk_int8:
                    assert sa_h_buf is not None and aq_q_buf is not None and sa_q_buf is not None and aq_i_buf is not None and sa_i_buf is not None
                    aq_h = aq_h_buf[:M]
                    sa_h = sa_h_buf[:M]
                    aq_q = aq_q_buf[:M]
                    sa_q = sa_q_buf[:M]
                    aq_i = aq_i_buf[:M]
                    sa_i = sa_i_buf[:M]

                # Precompute causal masks once per chunk (reused across all layers)
                global_mask: Optional[torch.Tensor] = None
                swa_mask: Optional[torch.Tensor] = None
                if base_pos > 0:
                    q_pos = torch.arange(base_pos, base_pos + M, device=self.device).unsqueeze(1)
                    k_pos_g = torch.arange(0, base_pos + M, device=self.device).unsqueeze(0)
                    global_mask = (k_pos_g <= q_pos).unsqueeze(0).unsqueeze(0)
                    if meta.swa_window_size < base_pos:
                        k_pos_s = torch.arange(base_pos - meta.swa_window_size, base_pos + M, device=self.device).unsqueeze(0)
                        swa_mask = ((k_pos_s <= q_pos) & ((q_pos - k_pos_s) < meta.swa_window_size)).unsqueeze(0).unsqueeze(0)
                    elif base_pos + M - 1 >= meta.swa_window_size:
                        swa_mask = global_mask & ((q_pos - k_pos_g) < meta.swa_window_size).unsqueeze(0).unsqueeze(0)
                    else:
                        swa_mask = global_mask

                if self.embed_on_cpu:
                    emb_gpu = torch.from_numpy(self._dequant_embed_rows_cpu(chunk_toks)).to(
                        self.device, non_blocking=True
                    )
                    if meta.use_block_attnres:
                        xn.copy_(emb_gpu)
                        _C.commit_block_f16(xn, blocks_flat, block_inv_rms, M, H, 0, max_blocks, eps)
                    else:
                        blocks_flat[:, 0, :].copy_(emb_gpu)
                elif meta.use_block_attnres:
                    assert tok_t is not None
                    self._embed_lookup_batch(w.embed_tokens, tok_t, xn, V, H)
                    if meta.embedding_multiplier != 1.0:
                        xn.mul_(float(meta.embedding_multiplier))
                    _C.commit_block_f16(xn, blocks_flat, block_inv_rms, M, H, 0, max_blocks, eps)
                else:
                    assert tok_t is not None
                    emb0 = blocks_flat[:, 0, :].contiguous()
                    self._embed_lookup_batch(w.embed_tokens, tok_t, emb0, V, H)
                    if meta.embedding_multiplier != 1.0:
                        emb0.mul_(float(meta.embedding_multiplier))
                    blocks_flat[:, 0, :] = emb0

                for li, lw in enumerate(w.layers):
                    n_blocks_done = 1 + (li // meta.global_attn_every)
                    has_partial = (li % meta.global_attn_every) != 0
                    apply_rope = (not lw.is_global) or meta.use_rope_on_global

                    if meta.use_block_attnres:
                        assert lw.attn_q_eff is not None
                        _C.block_attnres_f16(
                            blocks_flat,
                            block_inv_rms,
                            partial if has_partial else None,
                            lw.attn_q_eff,
                            h_attn,
                            M,
                            H,
                            n_blocks_done,
                            max_blocks,
                            eps,
                        )
                    else:
                        h_attn.copy_(partial if li > 0 else blocks_flat[:, 0, :])

                    if lw.canon_a_t is not None:
                        assert kv.canon_a is not None
                        _C.canon_conv1d_prefill_f16(h_attn, lw.canon_a_t, kv.canon_a[li], base_pos, M, H)

                    _C.rmsnorm_fwht_rademacher_f16(
                        h_attn, None, lw.input_layernorm, w.rad_h, xn, meta.use_fullh, eps
                    )
                    if chunk_int8:
                        triton_gemm.quant_f16_to_q8_g256(xn, aq_h, sa_h)
                        triton_gemm.gemm_q2_arm10_g256_int8_f16(lw.qkog, aq_h, sa_h, qkog)
                        triton_gemm.gemm_q2_arm7_m8_g256_int8_f16(lw.v, aq_h, sa_h, v_in)
                    elif is_g256:
                        triton_gemm.gemm_q2_arm10_g256_f16(lw.qkog, xn, qkog)
                        triton_gemm.gemm_q2_arm7_m8_g256_f16(lw.v, xn, v_in)
                    else:
                        triton_gemm.gemm_q2_arm10_f16(lw.qkog, xn, qkog)
                        triton_gemm.gemm_q2_arm7_m8_f16(lw.v, xn, v_in)

                    if lw.canon_b_q_t is not None:
                        assert (
                            lw.canon_b_k_t is not None
                            and lw.canon_b_v_t is not None
                            and kv.canon_b_q is not None
                            and kv.canon_b_k is not None
                            and kv.canon_b_v is not None
                        )
                        q_sl = qkog[:, :Q].contiguous()
                        k_sl = qkog[:, Q : Q + KV].contiguous()
                        _C.canon_conv1d_prefill_f16(q_sl, lw.canon_b_q_t, kv.canon_b_q[li], base_pos, M, Q)
                        _C.canon_conv1d_prefill_f16(k_sl, lw.canon_b_k_t, kv.canon_b_k[li], base_pos, M, KV)
                        _C.canon_conv1d_prefill_f16(v_in, lw.canon_b_v_t, kv.canon_b_v[li], base_pos, M, KV)
                        qkog[:, :Q] = q_sl
                        qkog[:, Q : Q + KV] = k_sl

                    _C.rope_qknorm_skipv1_prefill_f16(
                        qkog,
                        v_in,
                        v0_buf,
                        lw.q_norm,
                        lw.k_norm,
                        lw.v_res_logit,
                        w.rope_cos,
                        w.rope_sin,
                        q_pm,
                        k_pm,
                        v_pm,
                        base_pos,
                        M,
                        nq,
                        nkv,
                        hd,
                        lw.is_global,
                        meta.use_value_residual,
                        li,
                        eps,
                        apply_rope=apply_rope,
                    )

                    # Gather chronological history before writing chunk into circular KV slots
                    cap = kv.capacities[li]
                    if base_pos == 0:
                        attn_sdpa = F.scaled_dot_product_attention(
                            q_pm.unsqueeze(0),
                            k_pm.unsqueeze(0),
                            v_pm.unsqueeze(0),
                            is_causal=True,
                            scale=sdpa_scale,
                            enable_gqa=(group > 1),
                        )
                    else:
                        hist_len = base_pos if lw.is_global else min(base_pos, meta.swa_window_size)
                        if lw.is_global:
                            if kv.kv_dtype == "q8":
                                assert kv.k_scales is not None and kv.v_scales is not None
                                k_hist = kv.k_caches[li][:, :hist_len, :].to(torch.float16) * kv.k_scales[li][:, :hist_len].unsqueeze(-1)
                                v_hist = kv.v_caches[li][:, :hist_len, :].to(torch.float16) * kv.v_scales[li][:, :hist_len].unsqueeze(-1)
                            else:
                                k_hist = kv.k_caches[li][:, :hist_len, :]
                                v_hist = kv.v_caches[li][:, :hist_len, :]
                        else:
                            hist_slots = torch.arange(
                                base_pos - hist_len, base_pos, device=self.device, dtype=torch.long
                            ) % cap
                            if kv.kv_dtype == "q8":
                                assert kv.k_scales is not None and kv.v_scales is not None
                                k_hist = kv.k_caches[li][:, hist_slots, :].to(torch.float16) * kv.k_scales[li][:, hist_slots].unsqueeze(-1)
                                v_hist = kv.v_caches[li][:, hist_slots, :].to(torch.float16) * kv.v_scales[li][:, hist_slots].unsqueeze(-1)
                            else:
                                k_hist = kv.k_caches[li][:, hist_slots, :]
                                v_hist = kv.v_caches[li][:, hist_slots, :]
                        k_full = torch.cat([k_hist, k_pm], dim=1)
                        v_full = torch.cat([v_hist, v_pm], dim=1)
                        allowed_mask = global_mask if lw.is_global else swa_mask
                        attn_sdpa = F.scaled_dot_product_attention(
                            q_pm.unsqueeze(0),
                            k_full.unsqueeze(0),
                            v_full.unsqueeze(0),
                            attn_mask=allowed_mask,
                            is_causal=False,
                            scale=sdpa_scale,
                            enable_gqa=(group > 1),
                        )

                    # Write clamped K/V into circular/global KV cache
                    if kv.kv_dtype == "q8":
                        assert kv.k_scales is not None and kv.v_scales is not None
                        kq, ks = self._quant_kv_q8(k_pm)
                        vq, vs = self._quant_kv_q8(v_pm)
                        if lw.is_global:
                            kv.k_caches[li][:, base_pos : base_pos + M, :] = kq
                            kv.v_caches[li][:, base_pos : base_pos + M, :] = vq
                            kv.k_scales[li][:, base_pos : base_pos + M] = ks
                            kv.v_scales[li][:, base_pos : base_pos + M] = vs
                        else:
                            dst_slots = torch.arange(base_pos, base_pos + M, device=self.device, dtype=torch.long) % cap
                            kv.k_caches[li][:, dst_slots, :] = kq
                            kv.v_caches[li][:, dst_slots, :] = vq
                            kv.k_scales[li][:, dst_slots] = ks
                            kv.v_scales[li][:, dst_slots] = vs
                    elif lw.is_global:
                        kv.k_caches[li][:, base_pos : base_pos + M, :] = torch.clamp(k_pm, -65504.0, 65504.0)
                        kv.v_caches[li][:, base_pos : base_pos + M, :] = torch.clamp(v_pm, -65504.0, 65504.0)
                    else:
                        dst_slots = torch.arange(base_pos, base_pos + M, device=self.device, dtype=torch.long) % cap
                        kv.k_caches[li][:, dst_slots, :] = torch.clamp(k_pm, -65504.0, 65504.0)
                        kv.v_caches[li][:, dst_slots, :] = torch.clamp(v_pm, -65504.0, 65504.0)

                    attn_flat = attn_sdpa.squeeze(0).permute(1, 0, 2).reshape(M, Q)
                    og_flat = qkog[:, Q + KV : 2 * Q + KV].contiguous() if meta.use_oga else None
                    _C.rmsnorm_fwht_rademacher_f16(
                        attn_flat, og_flat, lw.attn_sub_norm, w.rad_q, attn_norm_out, meta.use_fullh, eps
                    )
                    if chunk_int8:
                        triton_gemm.quant_f16_to_q8_g256(attn_norm_out, aq_q, sa_q)
                        triton_gemm.gemm_q2_arm10_g256_int8_f16(lw.o, aq_q, sa_q, delta)
                    elif is_g256:
                        triton_gemm.gemm_q2_arm10_g256_f16(lw.o, attn_norm_out, delta)
                    else:
                        triton_gemm.gemm_q2_arm10_f16(lw.o, attn_norm_out, delta)
                    if meta.residual_multiplier != 1.0:
                        delta.mul_(float(meta.residual_multiplier))

                    if meta.use_block_attnres:
                        if not has_partial:
                            partial.copy_(delta)
                        else:
                            _C.residual_add_f16(partial, partial, delta, M * H)
                        assert lw.ffn_q_eff is not None
                        _C.block_attnres_f16(
                            blocks_flat, block_inv_rms, partial, lw.ffn_q_eff, h_ffn, M, H, n_blocks_done, max_blocks, eps
                        )
                    else:
                        _C.residual_add_f16(partial, h_attn, delta, M * H)
                        h_ffn.copy_(partial)

                    if lw.canon_c_t is not None:
                        assert kv.canon_c is not None
                        _C.canon_conv1d_prefill_f16(h_ffn, lw.canon_c_t, kv.canon_c[li], base_pos, M, H)

                    _C.rmsnorm_fwht_rademacher_f16(
                        h_ffn, None, lw.post_attention_layernorm, w.rad_h, xn, meta.use_fullh, eps
                    )
                    if chunk_int8:
                        assert lw.up_g256 is not None
                        triton_gemm.quant_f16_to_q8_g256(xn, aq_h, sa_h)
                        triton_gemm.gemm_q2_arm10_g256_int8_f16(lw.gate, aq_h, sa_h, g_out)
                        triton_gemm.gemm_q2_arm10_g256_int8_f16(lw.up_g256, aq_h, sa_h, u_out)
                    elif is_g256:
                        assert lw.up_g256 is not None
                        triton_gemm.gemm_q2_arm10_g256_f16(lw.gate, xn, g_out)
                        triton_gemm.gemm_q2_arm10_g256_f16(lw.up_g256, xn, u_out)
                    else:
                        assert lw.up is not None
                        triton_gemm.gemm_q2_arm10_f16(lw.gate, xn, g_out)
                        triton_gemm.gemm_q2_sparse_row_f16(lw.up, xn, u_out)
                    if self.is_reglu2:
                        ffn_act = (F.relu(g_out.float()).pow(2)) * u_out.float()
                        ffn_act_f16.copy_(torch.clamp(ffn_act, -65504.0, 65504.0).to(torch.float16))
                    else:
                        triton_gemm.swiglu_clamp_f16(g_out, u_out, ffn_act_f16)
                    _C.rmsnorm_fwht_rademacher_f16(
                        ffn_act_f16, None, lw.mlp_sub_norm, w.rad_i, ffn_norm_out, meta.use_fullh, eps
                    )
                    if chunk_int8:
                        triton_gemm.quant_f16_to_q8_g256(ffn_norm_out, aq_i, sa_i)
                        triton_gemm.gemm_q2_arm10_g256_int8_f16(lw.down, aq_i, sa_i, delta)
                    elif is_g256:
                        triton_gemm.gemm_q2_arm10_g256_f16(lw.down, ffn_norm_out, delta)
                    else:
                        triton_gemm.gemm_q2_arm10_f16(lw.down, ffn_norm_out, delta)
                    if meta.residual_multiplier != 1.0:
                        delta.mul_(float(meta.residual_multiplier))

                    if meta.use_block_attnres:
                        _C.residual_add_f16(partial, partial, delta, M * H)
                        if lw.is_block_boundary:
                            _C.commit_block_f16(
                                partial, blocks_flat, block_inv_rms, M, H, n_blocks_done, max_blocks, eps
                            )
                    else:
                        _C.residual_add_f16(partial, h_ffn, delta, M * H)

                kv.seq_len += M
                if is_last_chunk and compute_last_logits:
                    last_blocks = blocks_flat[M - 1 : M].contiguous()
                    last_inv = block_inv_rms[M - 1 : M].contiguous()
                    if meta.use_block_attnres:
                        final_blocks = 1 + (meta.num_hidden_layers // meta.global_attn_every)
                        assert w.final_q_eff is not None
                        _C.block_attnres_f16(
                            last_blocks,
                            last_inv,
                            None,
                            w.final_q_eff,
                            self.ws.h_attn,
                            1,
                            H,
                            final_blocks,
                            max_blocks,
                            eps,
                        )
                    else:
                        self.ws.h_attn.copy_(partial[M - 1])
                    _C.rmsnorm_fwht_rademacher_f16(
                        self.ws.h_attn, None, w.final_norm, None, self.ws.xn, False, eps
                    )
                    self._gemv_head(head_q8, self.ws.xn, self.ws.logits, V, H)
                    if meta.logits_scaling != 1.0:
                        self.ws.logits.mul_(1.0 / float(meta.logits_scaling))
                    last_final_h = self.ws.logits

                idx_start += M
        except Exception:
            # Roll back KV & Canon state cleanly if a mid-prompt failure occurred
            self.reset()
            raise

        return last_final_h
