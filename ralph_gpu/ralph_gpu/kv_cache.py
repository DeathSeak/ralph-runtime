"""Static GPU FP16 KV cache and Canon-ABC circular ring buffers for Ralph."""

from __future__ import annotations

from typing import List, Optional

import torch

from .loader import RalphMetadata

MAX_KV_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB CPU fallback guard


def _max_kv_bytes(device: torch.device) -> int:
    """Dynamic KV allocation guard: 85% of GPU VRAM on CUDA (unlocks 128K on 16GB+ GPUs), 4 GiB on CPU."""
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).total_memory * 0.85)
    return MAX_KV_BYTES


class RalphGpuKvCache:
    """
    Immutable-address GPU KV cache & Canon-ABC 3-slot ring buffers for CUDA Graph safety.

    Per-layer KV tensors are stored as contiguous FP16 `[nkv, capacity, hd]` where:
      - SWA layers (`(li + 1) % global_attn_every != 0`) use circular capacity `min(swa_window_size, max_pos)`
      - Global layers (`(li + 1) % global_attn_every == 0`) use capacity `max_pos`
    """

    def __init__(
        self,
        meta: RalphMetadata,
        device: torch.device | str = "cuda:0",
        max_pos_override: Optional[int] = None,
        kv_dtype: str = "fp16",
    ) -> None:
        meta.validate()
        kv_dt = str(kv_dtype).strip().lower()
        if kv_dt not in ("fp16", "q8"):
            raise ValueError(f"Unsupported kv_dtype={kv_dtype!r}; expected 'fp16' or 'q8'")
        self.kv_dtype = kv_dt
        self.device = torch.device(device)
        if max_pos_override is None:
            self.max_pos = min(meta.max_position_embeddings, 4096) if meta.model_type == "granite" else meta.max_position_embeddings
        else:
            mp = int(max_pos_override)
            if mp <= 0 or mp > meta.max_position_embeddings:
                raise ValueError(
                    f"max_pos_override={mp} must be in 1..{meta.max_position_embeddings}"
                )
            self.max_pos = mp

        self.num_layers = meta.num_hidden_layers
        self.hidden_size = meta.hidden_size
        self.nkv = meta.num_key_value_heads
        self.nq = meta.num_attention_heads
        self.hd = meta.head_dim
        self.q_dim = self.nq * self.hd
        self.kv_dim = self.nkv * self.hd
        self.swa_window_size = meta.swa_window_size
        self.global_attn_every = meta.global_attn_every

        cs = meta.canon_sites
        self.has_canon_a = cs in ("abc", "ac")
        self.has_canon_b = cs == "abc"
        self.has_canon_c = cs in ("abc", "ac")

        self.is_global: List[bool] = []
        self.capacities: List[int] = []
        total_kv_bytes = 0
        bytes_per_head_tok = (self.hd + 2) if self.kv_dtype == "q8" else (2 * self.hd)
        for li in range(self.num_layers):
            glob = ((li + 1) % self.global_attn_every) == 0
            cap = self.max_pos if glob else min(self.swa_window_size, self.max_pos)
            self.is_global.append(glob)
            self.capacities.append(cap)
            total_kv_bytes += 2 * self.nkv * cap * bytes_per_head_tok

        canon_elems = 0
        if self.has_canon_a:
            canon_elems += self.num_layers * 3 * self.hidden_size
        if self.has_canon_b:
            canon_elems += self.num_layers * 3 * (self.q_dim + 2 * self.kv_dim)
        if self.has_canon_c:
            canon_elems += self.num_layers * 3 * self.hidden_size

        total_bytes = total_kv_bytes + canon_elems * 2  # Canon ring is FP16
        kv_limit = _max_kv_bytes(self.device)
        if total_bytes > kv_limit:
            raise MemoryError(
                f"Requested KV + Canon cache ({total_bytes / (1024**3):.2f} GiB) exceeds {kv_limit / (1024**3):.2f} GiB safety guard"
            )

        if self.kv_dtype == "q8":
            self.k_caches: List[torch.Tensor] = [
                torch.zeros((self.nkv, cap, self.hd), dtype=torch.int8, device=self.device)
                for cap in self.capacities
            ]
            self.v_caches: List[torch.Tensor] = [
                torch.zeros((self.nkv, cap, self.hd), dtype=torch.int8, device=self.device)
                for cap in self.capacities
            ]
            self.k_scales: Optional[List[torch.Tensor]] = [
                torch.zeros((self.nkv, cap), dtype=torch.float16, device=self.device)
                for cap in self.capacities
            ]
            self.v_scales: Optional[List[torch.Tensor]] = [
                torch.zeros((self.nkv, cap), dtype=torch.float16, device=self.device)
                for cap in self.capacities
            ]
        else:
            self.k_caches = [
                torch.zeros((self.nkv, cap, self.hd), dtype=torch.float16, device=self.device)
                for cap in self.capacities
            ]
            self.v_caches = [
                torch.zeros((self.nkv, cap, self.hd), dtype=torch.float16, device=self.device)
                for cap in self.capacities
            ]
            self.k_scales = None
            self.v_scales = None

        self.canon_a: Optional[List[torch.Tensor]] = (
            [torch.zeros((3, self.hidden_size), dtype=torch.float16, device=self.device) for _ in range(self.num_layers)]
            if self.has_canon_a
            else None
        )
        self.canon_b_q: Optional[List[torch.Tensor]] = (
            [torch.zeros((3, self.q_dim), dtype=torch.float16, device=self.device) for _ in range(self.num_layers)]
            if self.has_canon_b
            else None
        )
        self.canon_b_k: Optional[List[torch.Tensor]] = (
            [torch.zeros((3, self.kv_dim), dtype=torch.float16, device=self.device) for _ in range(self.num_layers)]
            if self.has_canon_b
            else None
        )
        self.canon_b_v: Optional[List[torch.Tensor]] = (
            [torch.zeros((3, self.kv_dim), dtype=torch.float16, device=self.device) for _ in range(self.num_layers)]
            if self.has_canon_b
            else None
        )
        self.canon_c: Optional[List[torch.Tensor]] = (
            [torch.zeros((3, self.hidden_size), dtype=torch.float16, device=self.device) for _ in range(self.num_layers)]
            if self.has_canon_c
            else None
        )

        # Persistent device-resident position scalar for CUDA Graph decode capture/replay
        self.pos_dev = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.seq_len: int = 0
        self.kv_vram_bytes: int = total_bytes

    def valid_len(self, layer_idx: int, pos: Optional[int] = None) -> int:
        p = self.seq_len - 1 if pos is None else int(pos)
        if p < 0 or p >= self.max_pos:
            raise ValueError(f"Position pos={p} out of bounds [0, {self.max_pos})")
        if self.is_global[layer_idx]:
            return p + 1
        return min(p + 1, self.capacities[layer_idx])

    def set_pos(self, pos: int) -> None:
        if pos < 0 or pos >= self.max_pos:
            raise ValueError(f"Position pos={pos} exceeds max_pos={self.max_pos}")
        # Pass scalar by value via CUDA stream kernel (immune to CPU/GPU async DMA races)
        self.pos_dev.fill_(pos)

    def reset(self) -> None:
        for k, v in zip(self.k_caches, self.v_caches):
            k.zero_()
            v.zero_()
        if self.k_scales is not None and self.v_scales is not None:
            for ks, vs in zip(self.k_scales, self.v_scales):
                ks.zero_()
                vs.zero_()
        for ring_list in (self.canon_a, self.canon_b_q, self.canon_b_k, self.canon_b_v, self.canon_c):
            if ring_list is not None:
                for buf in ring_list:
                    buf.zero_()
        self.seq_len = 0
        self.pos_dev.zero_()
