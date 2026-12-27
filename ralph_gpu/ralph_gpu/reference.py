"""
reference.py — Pure-PyTorch FP32 reference oracle reading directly from `.ralph` GPU tensors.

Serves as the mathematical ground truth for every CUDA & Triton kernel.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .loader import (
    Q2Arm7M8Tensor,
    Q2Arm10Tensor,
    Q2SparseRowTensor,
    Q8_0Tensor,
    RalphGpuWeights,
)

# Exact non-negotiable 2-bit grids
ARM10_VALUES = (-1.0, -0.30, 0.30, 1.0)
ARM7_POS_VALUES = (-0.8125, 0.0, 0.375, 1.0)

_INV_SQRT12 = 1.0 / math.sqrt(12.0)
_PALEY12_ROWS = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, -1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1],
    [1, -1, -1, 1, -1, 1, 1, 1, -1, -1, -1, 1],
    [1, 1, -1, -1, 1, -1, 1, 1, 1, -1, -1, -1],
    [1, -1, 1, -1, -1, 1, -1, 1, 1, 1, -1, -1],
    [1, -1, -1, 1, -1, -1, 1, -1, 1, 1, 1, -1],
    [1, -1, -1, -1, 1, -1, -1, 1, -1, 1, 1, 1],
    [1, 1, -1, -1, -1, 1, -1, -1, 1, -1, 1, 1],
    [1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1, 1],
    [1, 1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1],
    [1, -1, 1, 1, 1, -1, -1, -1, 1, -1, -1, 1],
    [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1, -1],
]
_PALEY12_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _paley12_matrix(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (device, dtype)
    if key not in _PALEY12_CACHE:
        _PALEY12_CACHE[key] = torch.tensor(_PALEY12_ROWS, device=device, dtype=dtype) * _INV_SQRT12
    return _PALEY12_CACHE[key]


def _unpack_prmt_codes(weights_i32: torch.Tensor, out_pad: int, out_dim: int, in_dim: int) -> torch.Tensor:
    """Invert prmt-ready int32[n_tiles, K/16, 32] back to int64 code indices [out_dim, in_dim]."""
    w = weights_i32.to(torch.int64).permute(0, 2, 1)  # [n_tiles, 32, K/16]
    # Nibbles 0..3 hold (c0..c3 | c4..c7<<2); nibbles 4..7 hold (c8..c11 | c12..c15<<2)
    cols = []
    for base_shift in (0, 16):
        for low_off in (0, 2):
            for i in range(4):
                cols.append((w >> (base_shift + 4 * i + low_off)) & 3)
    return torch.stack(cols, dim=-1).reshape(out_pad, in_dim)[:out_dim]


def ref_dequant_q2_arm10(t: Q2Arm10Tensor) -> torch.Tensor:
    """Dequantize Q2_ARM10 (v1 per-row or v2 g=256, raw u8 or prmt u32) to FP32 `[out_dim, in_dim]`."""
    dev = t.weights.device
    if t.is_prmt_u32:
        codes = _unpack_prmt_codes(t.weights, t.out_pad, t.out_dim, t.in_dim)
    else:
        w_u8 = t.weights.to(torch.int64).permute(0, 2, 1)  # [n_tiles, 32, k_bytes]
        c0 = w_u8 & 3
        c1 = (w_u8 >> 2) & 3
        c2 = (w_u8 >> 4) & 3
        c3 = (w_u8 >> 6) & 3
        codes = torch.stack([c0, c1, c2, c3], dim=-1).reshape(t.out_pad, t.in_dim)[: t.out_dim]
    grid = torch.tensor(ARM10_VALUES, device=dev, dtype=torch.float32)
    if t.group_size == 256:
        n_groups = t.in_dim // 256
        scales = t.scales_f16.permute(0, 2, 1).float().reshape(t.out_pad, n_groups)[: t.out_dim]
        scales = scales.repeat_interleave(256, dim=1)
    else:
        scales = t.scales_f16[: t.out_dim].float().unsqueeze(-1)
    return grid[codes] * scales


def ref_dequant_q2_sparse(t: Q2SparseRowTensor) -> torch.Tensor:
    """Dequantize Q2_ARM10_SPARSE_ROW tensor to FP32 `[out_dim, in_dim]`."""
    dev = t.weights.device
    w_u8 = t.weights[:, : t.k_bytes].to(torch.int64)
    c0 = w_u8 & 3
    c1 = (w_u8 >> 2) & 3
    c2 = (w_u8 >> 4) & 3
    c3 = (w_u8 >> 6) & 3
    codes = torch.stack([c0, c1, c2, c3], dim=-1).reshape(t.out_dim, t.in_dim)
    grid = torch.tensor(ARM10_VALUES, device=dev, dtype=torch.float32)
    scales = t.scales_f16.float().unsqueeze(-1)
    return grid[codes] * scales


def ref_dequant_q2_arm7_m8(t: Q2Arm7M8Tensor) -> torch.Tensor:
    """Dequantize Q2_ARM7_M8 (v1 per-row or v2 g=256, raw u8 or prmt u32) to FP32 `[out_dim, in_dim]`."""
    dev = t.weights.device
    if t.is_prmt_u32:
        codes = _unpack_prmt_codes(t.weights, t.out_pad, t.out_dim, t.in_dim)
    else:
        w_u8 = t.weights.to(torch.int64).permute(0, 2, 1)  # [n_tiles, 32, k_bytes]
        c0 = w_u8 & 3
        c1 = (w_u8 >> 2) & 3
        c2 = (w_u8 >> 4) & 3
        c3 = (w_u8 >> 6) & 3
        codes = torch.stack([c0, c1, c2, c3], dim=-1).reshape(t.out_pad, t.in_dim)[: t.out_dim]
    grid = torch.tensor(ARM7_POS_VALUES, device=dev, dtype=torch.float32)
    vals = grid[codes]

    pol = t.polarity_i32  # [n_tiles, k_groups], bit r = 1 iff sign < 0
    r_idx = torch.arange(32, device=dev, dtype=torch.int32).view(1, 32, 1)
    neg = ((pol.unsqueeze(1) >> r_idx) & 1).ne(0).reshape(t.out_pad, t.k_groups)[: t.out_dim]
    signs = torch.where(neg, -1.0, 1.0).to(torch.float32).repeat_interleave(8, dim=1)
    if t.group_size == 256:
        n_groups = t.in_dim // 256
        scales = t.scales_f16.permute(0, 2, 1).float().reshape(t.out_pad, n_groups)[: t.out_dim]
        scales = scales.repeat_interleave(256, dim=1)
    else:
        scales = t.scales_f16[: t.out_dim].float().unsqueeze(-1)
    return (vals * signs) * scales


def ref_dequant_q8_0(t: Q8_0Tensor) -> torch.Tensor:
    """Dequantize Q8_0 tensor to FP32 `[out_dim, in_dim]`."""
    q = t.data[:, : t.in_dim].view(torch.int8).float().reshape(t.out_dim, t.n_blocks, 32)
    s_bytes = t.data[:, t.in_dim : t.in_dim + 2 * t.n_blocks].contiguous()
    s = s_bytes.view(torch.float16).float().reshape(t.out_dim, t.n_blocks, 1)
    return (q * s).reshape(t.out_dim, t.in_dim)


def ref_fwht_pow2(x: torch.Tensor) -> torch.Tensor:
    """Exact normalized radix-2 FWHT on last dim (power of 2)."""
    n = x.shape[-1]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Expected power-of-2 dim, got {n}")
    orig = x.shape
    y = x.float().reshape(-1, n)
    step = 1
    while step < n:
        y = y.reshape(-1, n // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2)
        step *= 2
    return (y.reshape(orig) * (1.0 / math.sqrt(float(n)))).contiguous()


def ref_fwht(x: torch.Tensor, rad: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact Full-Hadamard transform (pow2, Paley-12 {768,1536,3072}, or block-1024/256)."""
    y = x.float()
    if rad is not None:
        y = y * rad.float()
    n = y.shape[-1]
    if n >= 8 and (n & (n - 1)) == 0 and n <= 4096:
        return ref_fwht_pow2(y)
    if n in (768, 1536, 3072):
        m = n // 12
        orig = y.shape
        yb = y.reshape(-1, 12, m)
        yb = ref_fwht_pow2(yb)
        p12 = _paley12_matrix(y.device, torch.float32)
        mixed = torch.einsum("ca,bam->bcm", p12, yb)
        return mixed.reshape(orig)
    if n % 1024 == 0:
        blk = 1024
    elif n % 256 == 0:
        blk = 256
    else:
        raise ValueError(f"Unsupported Full-Hadamard dim {n}")
    orig = y.shape
    yb = y.reshape(-1, n // blk, blk)
    return ref_fwht_pow2(yb).reshape(orig)


def ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return xf * inv_rms * w.float()


def ref_canon_step(
    x: torch.Tensor,
    w4_t: torch.Tensor,
    state: torch.Tensor,
    pos: int,
) -> torch.Tensor:
    """Single-step Canon-ABC matching scalar.rs & modeling_ralph.py exactly (updates `state` in-place)."""
    h0 = pos % 3
    h1 = (h0 + 1) % 3
    h2 = (h0 + 2) % 3
    xi = x.float()
    a0 = state[h0].float()
    a1 = state[h1].float()
    a2 = state[h2].float()
    wf = w4_t.float()
    y = xi + a0 * wf[0] + a1 * wf[1] + a2 * wf[2] + xi * wf[3]
    state[h0].copy_(xi.to(state.dtype))
    return y


def ref_block_attnres(
    blocks: Sequence[torch.Tensor],
    partial: Optional[torch.Tensor],
    q_eff: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    srcs = list(blocks) if partial is None else (list(blocks) + [partial])
    if len(srcs) == 1:
        return srcs[0].float()
    v = torch.stack([s.float() for s in srcs], dim=0)  # [M, ..., H]
    inv_rms = torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    logits = (v * inv_rms) @ q_eff.float()  # [M, ...]
    alpha = F.softmax(logits, dim=0).unsqueeze(-1)
    return (alpha * v).sum(dim=0)


def ref_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    valid_len: int,
) -> torch.Tensor:
    """FP32 GQA attention over `[nkv, capacity, hd]` KV cache for `q: [nq, hd]`."""
    nq, hd = q.shape
    nkv = k_cache.shape[0]
    group = nq // nkv
    qf = q.float().reshape(nkv, group, hd)
    kf = k_cache[:, :valid_len, :].float()  # [nkv, S, hd]
    vf = v_cache[:, :valid_len, :].float()
    scale = 1.0 / math.sqrt(float(hd))
    scores = torch.einsum("kgh,ksh->kgs", qf, kf) * scale
    probs = F.softmax(scores, dim=-1)
    out = torch.einsum("kgs,ksh->kgh", probs, vf)
    return out.reshape(nq, hd)


class RalphGpuReference:
    """
    Pure-PyTorch FP32 reference forward pass over `RalphGpuWeights` (verification oracle).
    """

    def __init__(self, weights: RalphGpuWeights) -> None:
        self.w = weights
        self.meta = weights.metadata
        self.dev = weights.device
        self.embed_fp32 = ref_dequant_q8_0(weights.embed_tokens)

        self.layer_mats: List[Dict[str, torch.Tensor]] = []
        for lw in weights.layers:
            self.layer_mats.append(
                {
                    "qkog": ref_dequant_q2_arm10(lw.qkog),
                    "v": ref_dequant_q2_arm7_m8(lw.v),
                    "o": ref_dequant_q2_arm10(lw.o),
                    "gate": ref_dequant_q2_arm10(lw.gate),
                    "up": ref_dequant_q2_sparse(lw.up),
                    "down": ref_dequant_q2_arm10(lw.down),
                }
            )

    @torch.no_grad()
    def forward_tokens(self, tokens: Sequence[int]) -> torch.Tensor:
        """Run full sequential FP32 oracle over `tokens`, returning `[T, vocab_size]` FP32 logits."""
        meta = self.meta
        H = meta.hidden_size
        nq = meta.num_attention_heads
        nkv = meta.num_key_value_heads
        hd = meta.head_dim
        Q = nq * hd
        KV = nkv * hd
        eps = float(meta.rms_norm_eps)
        L = meta.num_hidden_layers

        k_hist: List[List[torch.Tensor]] = [[] for _ in range(L)]
        v_hist: List[List[torch.Tensor]] = [[] for _ in range(L)]
        ca_state = [torch.zeros((3, H), device=self.dev, dtype=torch.float32) for _ in range(L)]
        cbq_state = [torch.zeros((3, Q), device=self.dev, dtype=torch.float32) for _ in range(L)]
        cbk_state = [torch.zeros((3, KV), device=self.dev, dtype=torch.float32) for _ in range(L)]
        cbv_state = [torch.zeros((3, KV), device=self.dev, dtype=torch.float32) for _ in range(L)]
        cc_state = [torch.zeros((3, H), device=self.dev, dtype=torch.float32) for _ in range(L)]

        all_logits: List[torch.Tensor] = []
        for pos, tok in enumerate(tokens):
            x0 = self.embed_fp32[int(tok)].clone()
            blocks: List[torch.Tensor] = [x0]
            partial: Optional[torch.Tensor] = None
            v0: Optional[torch.Tensor] = None

            cos_h = self.w.rope_cos[pos]
            sin_h = self.w.rope_sin[pos]

            for li, (lw, mats) in enumerate(zip(self.w.layers, self.layer_mats)):
                if meta.use_block_attnres:
                    assert lw.attn_q_eff is not None
                    h_attn = ref_block_attnres(blocks, partial, lw.attn_q_eff, eps)
                else:
                    h_attn = partial if partial is not None else blocks[-1]

                if lw.canon_a_t is not None:
                    h_attn = ref_canon_step(h_attn, lw.canon_a_t, ca_state[li], pos)

                xn = ref_rmsnorm(h_attn, lw.input_layernorm, eps)
                if meta.use_fullh:
                    xn = ref_fwht(xn, self.w.rad_h)

                qkog = mats["qkog"] @ xn
                v_cur = mats["v"] @ xn
                q_vec = qkog[:Q]
                k_vec = qkog[Q : Q + KV]
                og_vec = qkog[Q + KV :] if meta.use_oga else None

                if lw.canon_b_q_t is not None:
                    assert lw.canon_b_k_t is not None and lw.canon_b_v_t is not None
                    q_vec = ref_canon_step(q_vec, lw.canon_b_q_t, cbq_state[li], pos)
                    k_vec = ref_canon_step(k_vec, lw.canon_b_k_t, cbk_state[li], pos)
                    v_cur = ref_canon_step(v_cur, lw.canon_b_v_t, cbv_state[li], pos)

                q_h = ref_rmsnorm(q_vec.view(nq, hd), lw.q_norm, eps)
                k_h = ref_rmsnorm(k_vec.view(nkv, hd), lw.k_norm, eps)
                v_h = v_cur.view(nkv, hd)

                if meta.use_value_residual:
                    if li == 0:
                        v0 = v_h.clone()
                    else:
                        assert v0 is not None and lw.v_res_logit is not None
                        alpha_v = torch.sigmoid(lw.v_res_logit.float()).view(nkv, 1)
                        v_h = (1.0 - alpha_v) * v_h + alpha_v * v0

                if not lw.is_global:
                    d2 = hd // 2
                    q0, q1 = q_h[:, :d2], q_h[:, d2:]
                    q_h = torch.cat([q0 * cos_h - q1 * sin_h, q1 * cos_h + q0 * sin_h], dim=-1)
                    k0, k1 = k_h[:, :d2], k_h[:, d2:]
                    k_h = torch.cat([k0 * cos_h - k1 * sin_h, k1 * cos_h + k0 * sin_h], dim=-1)

                k_hist[li].append(k_h)
                v_hist[li].append(v_h)
                if lw.is_global:
                    ks = torch.stack(k_hist[li], dim=1)
                    vs = torch.stack(v_hist[li], dim=1)
                else:
                    ks = torch.stack(k_hist[li][-meta.swa_window_size :], dim=1)
                    vs = torch.stack(v_hist[li][-meta.swa_window_size :], dim=1)

                attn_out = ref_gqa_decode(q_h, ks, vs, ks.shape[1]).reshape(Q)
                if og_vec is not None:
                    attn_out = attn_out * torch.sigmoid(og_vec)
                attn_out = ref_rmsnorm(attn_out, lw.attn_sub_norm, eps)
                if meta.use_fullh:
                    attn_out = ref_fwht(attn_out, self.w.rad_q)
                delta = mats["o"] @ attn_out

                if meta.use_block_attnres:
                    partial = delta if partial is None else (partial + delta)
                    assert lw.ffn_q_eff is not None
                    h_ffn = ref_block_attnres(blocks, partial, lw.ffn_q_eff, eps)
                else:
                    partial = h_attn + delta
                    h_ffn = partial

                if lw.canon_c_t is not None:
                    h_ffn = ref_canon_step(h_ffn, lw.canon_c_t, cc_state[li], pos)

                xm = ref_rmsnorm(h_ffn, lw.post_attention_layernorm, eps)
                if meta.use_fullh:
                    xm = ref_fwht(xm, self.w.rad_h)

                g = mats["gate"] @ xm
                u = mats["up"] @ xm
                if meta.ffn_type == "reglu2":
                    act = (F.relu(g).pow(2)) * u
                else:
                    act = F.silu(g) * u
                ffn_mid = ref_rmsnorm(act, lw.mlp_sub_norm, eps)
                if meta.use_fullh:
                    ffn_mid = ref_fwht(ffn_mid, self.w.rad_i)
                delta_ffn = mats["down"] @ ffn_mid

                if meta.use_block_attnres:
                    partial = partial + delta_ffn
                    if lw.is_block_boundary:
                        blocks.append(partial)
                        partial = None
                else:
                    partial = h_ffn + delta_ffn

            if meta.use_block_attnres:
                assert self.w.final_q_eff is not None
                h_final = ref_block_attnres(blocks, partial, self.w.final_q_eff, eps)
            else:
                h_final = partial if partial is not None else blocks[-1]

            h_final = ref_rmsnorm(h_final, self.w.final_norm, eps)
            logits = self.embed_fp32 @ h_final
            all_logits.append(logits)

        return torch.stack(all_logits, dim=0)
