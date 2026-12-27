//! Native `8K` FP16 Circular SWA + Global-NoPE KV Cache & Canon-ABC Ring-Indexed Arena.
//!
//! For `Ralph-0.01` (`L=28`, `21` SWA `W=1024` + `7` Global `8192`, `nkv=4`, `hd=64`):
//!   Logical `KV = (21 * 1024 + 7 * 8192) * 2 (K+V) * 4 * 64 * 2 B = 80,740,352 B` (`80.74 MB`).
//!
//! Notable properties:
//! - Length-checked `f32_slice_to_f16` with `[-65504.0, 65504.0]` finite clamp (prevents `±Inf` softmax NaN poisoning)
//! - Cached `has_f16c` + hoisted `#[target_feature(enable = "avx2,f16c")]` across all `nkv` heads (no per-head CPUID/vzeroupper)
//! - Strict `checked_mul`, 4 GiB cap, fallible `try_reserve_exact`, and `max_pos_override` range errors
//! - Anti-aliasing `+1`-slot per-head stride stagger eliminating 4-way Kaby Lake L2 set conflicts
//! - Flattened single-allocation Canon-ABC arena + per-layer 3-slot ring-head index (1x store vs 3x shift)
//! - Power-of-2 bitmask `pos & mask` replacing 64-bit `DIV` in `slot_for_pos`

use std::fmt;

use crate::format::{f32_to_f16, RalphMetadata};

const MAX_KV_BYTES: usize = 4usize * 1024 * 1024 * 1024;
const FP16_MAX_FINITE: f32 = 65_504.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    InvalidConfig(&'static str),
    LayerOutOfRange { layer: usize, num_layers: usize },
    ContextLengthExceeded { pos: usize, max_pos: usize },
    InvalidSliceLen { expected: usize, actual: usize },
    AllocationFailed { requested_bytes: usize },
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "Invalid KV cache config: {msg}"),
            Self::LayerOutOfRange { layer, num_layers } => {
                write!(f, "Layer {layer} out of range (num_layers={num_layers})")
            }
            Self::ContextLengthExceeded { pos, max_pos } => {
                write!(f, "Position {pos} exceeds max context length {max_pos}")
            }
            Self::InvalidSliceLen { expected, actual } => {
                write!(f, "Invalid KV slice length: expected {expected}, got {actual}")
            }
            Self::AllocationFailed { requested_bytes } => {
                write!(f, "KV cache allocation failed ({requested_bytes} bytes)")
            }
        }
    }
}

impl std::error::Error for KvError {}

#[inline]
fn f32_to_f16_clamped(x: f32) -> u16 {
    if !x.is_nan() {
        f32_to_f16(x.clamp(-FP16_MAX_FINITE, FP16_MAX_FINITE))
    } else {
        f32_to_f16(x)
    }
}

/// Safe FP32 -> clamped FP16 slice converter (prevents OOB & `±Inf` KV poisoning).
pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let src_s = &src[..n];
    let dst_s = &mut dst[..n];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            // SAFETY: CPUID verified `avx2` + `f16c`, and `src_s.len() == dst_s.len() == n`.
            unsafe {
                f32_slice_to_f16_f16c(src_s, dst_s);
            }
            return;
        }
    }
    for (d, &s) in dst_s.iter_mut().zip(src_s.iter()) {
        *d = f32_to_f16_clamped(s);
    }
}

/// Clamp finite floats to `[-65504.0, 65504.0]` (leaving NaN untouched) before `vcvtps2ph`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f32_slice_to_f16_f16c(src: &[f32], dst: &mut [u16]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = src.len().min(dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let vmax = _mm256_set1_ps(FP16_MAX_FINITE);
    let vmin = _mm256_set1_ps(-FP16_MAX_FINITE);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(sp.add(i));
        // If NaN: cmp(ORD) is 0 -> keep NaN; if finite: clamp to [-65504, 65504] so ±Inf never poisons softmax
        let clamped = _mm256_min_ps(vmax, _mm256_max_ps(vmin, v));
        let is_ord = _mm256_cmp_ps(v, v, _CMP_ORD_Q);
        let safe_v = _mm256_blendv_ps(v, clamped, is_ord);
        let h = _mm256_cvtps_ph(safe_v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(dp.add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        *dp.add(i) = f32_to_f16_clamped(*sp.add(i));
        i += 1;
    }
}

/// Write all `nkv` heads of K & V into `[nkv][head_stride_slots][hd]` under one F16C target-feature frame.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn write_kv_heads_f16c(
    k_f32: &[f32],
    v_f32: &[f32],
    k_dst: &mut [u16],
    v_dst: &mut [u16],
    nkv: usize,
    hd: usize,
    head_stride_slots: usize,
    slot: usize,
) {
    let head_stride_elems = head_stride_slots * hd;
    let slot_off = slot * hd;
    for kh in 0..nkv {
        let dst_off = kh * head_stride_elems + slot_off;
        let src_off = kh * hd;
        f32_slice_to_f16_f16c(&k_f32[src_off..src_off + hd], &mut k_dst[dst_off..dst_off + hd]);
        f32_slice_to_f16_f16c(&v_f32[src_off..src_off + hd], &mut v_dst[dst_off..dst_off + hd]);
    }
}

/// 64-byte-aligned backing buffer avoiding split-line loads/stores and L1/L2 conflict aliasing.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64U16([u16; 32]);

#[derive(Clone)]
struct AlignedU16Vec {
    blocks: Vec<Align64U16>,
    len: usize,
}

impl AlignedU16Vec {
    fn try_zeroed(len: usize) -> Result<Self, KvError> {
        let n_blocks = len.div_ceil(32);
        let req_bytes = n_blocks
            .checked_mul(64)
            .ok_or(KvError::AllocationFailed { requested_bytes: usize::MAX })?;
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(n_blocks)
            .map_err(|_| KvError::AllocationFailed { requested_bytes: req_bytes })?;
        blocks.resize(n_blocks, Align64U16([0u16; 32]));
        Ok(Self { blocks, len })
    }

    #[inline]
    fn as_slice(&self) -> &[u16] {
        // SAFETY: `self.len <= self.blocks.len() * 32`.
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr() as *const u16, self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u16] {
        // SAFETY: `self.len <= self.blocks.len() * 32`.
        unsafe { std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr() as *mut u16, self.len) }
    }
}

/// Per-layer FP16 KV buffer (`[nkv][head_stride_slots][hd]`) with invariant-enforced getters.
pub struct LayerKvCache {
    is_global: bool,
    capacity: usize,
    head_stride_slots: usize,
    cap_mask: Option<usize>,
    nkv: usize,
    hd: usize,
    k: AlignedU16Vec,
    v: AlignedU16Vec,
}

impl LayerKvCache {
    fn try_new(is_global: bool, capacity: usize, nkv: usize, hd: usize) -> Result<Self, KvError> {
        if capacity == 0 || nkv == 0 || hd == 0 {
            return Err(KvError::InvalidConfig("zero layer KV dimension"));
        }
        // Anti-aliasing +1-slot stagger breaks 64 KB / 1 MB L2 conflict multiples on Kaby Lake 4-way L2
        let head_stride_slots = if capacity >= 512 && capacity.is_power_of_two() {
            capacity.checked_add(1).ok_or(KvError::InvalidConfig("stride overflow"))?
        } else {
            capacity
        };
        let elems = nkv
            .checked_mul(head_stride_slots)
            .and_then(|v| v.checked_mul(hd))
            .ok_or(KvError::InvalidConfig("KV element count overflow"))?;
        let cap_mask = if capacity.is_power_of_two() {
            Some(capacity - 1)
        } else {
            None
        };
        Ok(Self {
            is_global,
            capacity,
            head_stride_slots,
            cap_mask,
            nkv,
            hd,
            k: AlignedU16Vec::try_zeroed(elems)?,
            v: AlignedU16Vec::try_zeroed(elems)?,
        })
    }

    #[inline]
    pub fn is_global(&self) -> bool {
        self.is_global
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn head_stride_slots(&self) -> usize {
        self.head_stride_slots
    }

    #[inline]
    pub fn nkv(&self) -> usize {
        self.nkv
    }

    #[inline]
    pub fn hd(&self) -> usize {
        self.hd
    }

    #[inline]
    pub fn k(&self) -> &[u16] {
        self.k.as_slice()
    }

    #[inline]
    pub fn v(&self) -> &[u16] {
        self.v.as_slice()
    }

    #[inline]
    pub fn slot_for_pos(&self, pos: usize) -> usize {
        if self.is_global {
            pos
        } else if let Some(mask) = self.cap_mask {
            pos & mask
        } else {
            pos % self.capacity
        }
    }

    #[inline]
    pub fn valid_len_for_pos(&self, pos: usize) -> usize {
        pos.saturating_add(1).min(self.capacity)
    }

    /// Exact logical FP16 KV bytes (excluding anti-aliasing padding slots).
    pub fn kv_bytes(&self) -> usize {
        2 * self.nkv * self.capacity * self.hd * std::mem::size_of::<u16>()
    }

    /// Physical allocated bytes including anti-aliasing head stagger.
    pub fn allocated_bytes(&self) -> usize {
        (self.k.len + self.v.len) * std::mem::size_of::<u16>()
    }
}

/// Per-layer descriptors indexing into the flattened `canon_arena: Vec<f32>`.
#[derive(Debug, Clone, Copy)]
pub struct CanonLayerSlice {
    pub a_off: usize,
    pub a_head: usize,
    pub b_q_off: usize,
    pub b_q_head: usize,
    pub b_k_off: usize,
    pub b_k_head: usize,
    pub b_v_off: usize,
    pub b_v_head: usize,
    pub c_off: usize,
    pub c_head: usize,
}

/// Complete incremental state for `RalphForCausalLM`: circular SWA + Global FP16 KV + Canon-ABC arena.
pub struct RalphKvCache {
    pub max_pos: usize,
    pub swa_window: usize,
    pub global_attn_every: usize,
    pub seq_len: usize,
    has_f16c: bool,
    has_a: bool,
    has_b: bool,
    has_c: bool,
    h_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    layers: Vec<LayerKvCache>,
    canon_arena: Vec<f32>,
    canon_meta: Vec<CanonLayerSlice>,
}

impl RalphKvCache {
    pub fn new(meta: &RalphMetadata, max_pos_override: Option<usize>) -> Result<Self, KvError> {
        meta.validate()
            .map_err(|_| KvError::InvalidConfig("invalid RalphMetadata"))?;

        let max_pos = match max_pos_override {
            Some(0) => return Err(KvError::InvalidConfig("ctx_len/max_pos override must be > 0")),
            Some(ov) if ov > meta.max_position_embeddings => {
                return Err(KvError::InvalidConfig("ctx_len override exceeds max_position_embeddings"));
            }
            Some(ov) => ov,
            None => meta.max_position_embeddings,
        };

        let h = meta.hidden_size;
        let q = meta.num_attention_heads * meta.head_dim;
        let kv_dim = meta.num_key_value_heads * meta.head_dim;
        let has_a = meta.canon_sites.contains('a');
        let has_b = meta.canon_sites.contains('b');
        let has_c = meta.canon_sites.contains('c');

        let per_layer_canon = (if has_a { 3 * h } else { 0 })
            + (if has_b { 3 * q + 6 * kv_dim } else { 0 })
            + (if has_c { 3 * h } else { 0 });
        let total_canon_elems = meta
            .num_hidden_layers
            .checked_mul(per_layer_canon)
            .ok_or(KvError::InvalidConfig("Canon arena size overflow"))?;

        let mut layer_caps: Vec<(bool, usize)> = Vec::with_capacity(meta.num_hidden_layers);
        let mut total_kv_alloc_bytes = 0usize;
        for l in 0..meta.num_hidden_layers {
            let is_global = ((l + 1) % meta.global_attn_every) == 0;
            let capacity = if is_global {
                max_pos
            } else {
                meta.swa_window_size.min(max_pos)
            };
            if capacity == 0 || meta.num_key_value_heads == 0 || meta.head_dim == 0 {
                return Err(KvError::InvalidConfig("zero layer KV dimension"));
            }
            let head_stride_slots = if capacity >= 512 && capacity.is_power_of_two() {
                capacity.checked_add(1).ok_or(KvError::InvalidConfig("stride overflow"))?
            } else {
                capacity
            };
            let elems = meta
                .num_key_value_heads
                .checked_mul(head_stride_slots)
                .and_then(|v| v.checked_mul(meta.head_dim))
                .ok_or(KvError::InvalidConfig("KV element count overflow"))?;
            let layer_bytes = elems
                .checked_mul(2 * std::mem::size_of::<u16>())
                .ok_or(KvError::InvalidConfig("layer KV byte overflow"))?;
            total_kv_alloc_bytes = total_kv_alloc_bytes
                .checked_add(layer_bytes)
                .ok_or(KvError::InvalidConfig("total KV byte overflow"))?;
            if total_kv_alloc_bytes > MAX_KV_BYTES {
                return Err(KvError::AllocationFailed {
                    requested_bytes: total_kv_alloc_bytes,
                });
            }
            layer_caps.push((is_global, capacity));
        }

        let mut layers = Vec::with_capacity(meta.num_hidden_layers);
        for (is_global, capacity) in layer_caps {
            let lkv = LayerKvCache::try_new(is_global, capacity, meta.num_key_value_heads, meta.head_dim)?;
            layers.push(lkv);
        }

        let mut canon_arena = Vec::new();
        canon_arena
            .try_reserve_exact(total_canon_elems)
            .map_err(|_| KvError::AllocationFailed {
                requested_bytes: total_canon_elems.saturating_mul(4),
            })?;
        canon_arena.resize(total_canon_elems, 0.0f32);

        let mut canon_meta = Vec::with_capacity(meta.num_hidden_layers);
        let mut cursor = 0usize;
        for _ in 0..meta.num_hidden_layers {
            let a_off = cursor;
            if has_a {
                cursor += 3 * h;
            }
            let b_q_off = cursor;
            let b_k_off = if has_b { cursor + 3 * q } else { cursor };
            let b_v_off = if has_b { b_k_off + 3 * kv_dim } else { cursor };
            if has_b {
                cursor += 3 * q + 6 * kv_dim;
            }
            let c_off = cursor;
            if has_c {
                cursor += 3 * h;
            }
            canon_meta.push(CanonLayerSlice {
                a_off,
                a_head: 0,
                b_q_off,
                b_q_head: 0,
                b_k_off,
                b_k_head: 0,
                b_v_off,
                b_v_head: 0,
                c_off,
                c_head: 0,
            });
        }

        let has_f16c = {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c")
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                false
            }
        };

        Ok(Self {
            max_pos,
            swa_window: meta.swa_window_size.min(max_pos),
            global_attn_every: meta.global_attn_every,
            seq_len: 0,
            has_f16c,
            has_a,
            has_b,
            has_c,
            h_dim: h,
            q_dim: q,
            kv_dim,
            layers,
            canon_arena,
            canon_meta,
        })
    }

    #[inline]
    pub fn layers(&self) -> &[LayerKvCache] {
        &self.layers
    }

    #[inline]
    pub fn has_canon_a(&self) -> bool {
        self.has_a
    }

    #[inline]
    pub fn has_canon_b(&self) -> bool {
        self.has_b
    }

    #[inline]
    pub fn has_canon_c(&self) -> bool {
        self.has_c
    }

    #[inline]
    pub fn dims(&self) -> (usize, usize, usize) {
        (self.h_dim, self.q_dim, self.kv_dim)
    }

    #[inline]
    pub(crate) fn canon_a_mut(&mut self, layer: usize) -> Result<(&mut [f32], &mut usize), KvError> {
        if !self.has_a || layer >= self.canon_meta.len() {
            return Err(KvError::LayerOutOfRange {
                layer,
                num_layers: self.layers.len(),
            });
        }
        let m = &mut self.canon_meta[layer];
        let end = m.a_off + 3 * self.h_dim;
        Ok((&mut self.canon_arena[m.a_off..end], &mut m.a_head))
    }

    #[inline]
    pub(crate) fn canon_b_q_mut(&mut self, layer: usize) -> Result<(&mut [f32], &mut usize), KvError> {
        if !self.has_b || layer >= self.canon_meta.len() {
            return Err(KvError::LayerOutOfRange {
                layer,
                num_layers: self.layers.len(),
            });
        }
        let m = &mut self.canon_meta[layer];
        let end = m.b_q_off + 3 * self.q_dim;
        Ok((&mut self.canon_arena[m.b_q_off..end], &mut m.b_q_head))
    }

    #[inline]
    pub(crate) fn canon_b_k_mut(&mut self, layer: usize) -> Result<(&mut [f32], &mut usize), KvError> {
        if !self.has_b || layer >= self.canon_meta.len() {
            return Err(KvError::LayerOutOfRange {
                layer,
                num_layers: self.layers.len(),
            });
        }
        let m = &mut self.canon_meta[layer];
        let end = m.b_k_off + 3 * self.kv_dim;
        Ok((&mut self.canon_arena[m.b_k_off..end], &mut m.b_k_head))
    }

    #[inline]
    pub(crate) fn canon_b_v_mut(&mut self, layer: usize) -> Result<(&mut [f32], &mut usize), KvError> {
        if !self.has_b || layer >= self.canon_meta.len() {
            return Err(KvError::LayerOutOfRange {
                layer,
                num_layers: self.layers.len(),
            });
        }
        let m = &mut self.canon_meta[layer];
        let end = m.b_v_off + 3 * self.kv_dim;
        Ok((&mut self.canon_arena[m.b_v_off..end], &mut m.b_v_head))
    }

    #[inline]
    pub(crate) fn canon_c_mut(&mut self, layer: usize) -> Result<(&mut [f32], &mut usize), KvError> {
        if !self.has_c || layer >= self.canon_meta.len() {
            return Err(KvError::LayerOutOfRange {
                layer,
                num_layers: self.layers.len(),
            });
        }
        let m = &mut self.canon_meta[layer];
        let end = m.c_off + 3 * self.h_dim;
        Ok((&mut self.canon_arena[m.c_off..end], &mut m.c_head))
    }

    /// Write a single token's FP32 `(k, v)` (`[nkv * hd]` each) into layer `layer` at absolute position `pos`.
    pub fn write_kv(&mut self, layer: usize, pos: usize, k_f32: &[f32], v_f32: &[f32]) -> Result<(), KvError> {
        if pos >= self.max_pos {
            return Err(KvError::ContextLengthExceeded {
                pos,
                max_pos: self.max_pos,
            });
        }
        let n_layers = self.layers.len();
        let lkv = self.layers.get_mut(layer).ok_or(KvError::LayerOutOfRange {
            layer,
            num_layers: n_layers,
        })?;
        let kv_dim = lkv.nkv * lkv.hd;
        if k_f32.len() != kv_dim {
            return Err(KvError::InvalidSliceLen {
                expected: kv_dim,
                actual: k_f32.len(),
            });
        }
        if v_f32.len() != kv_dim {
            return Err(KvError::InvalidSliceLen {
                expected: kv_dim,
                actual: v_f32.len(),
            });
        }

        let slot = lkv.slot_for_pos(pos);
        let head_stride_slots = lkv.head_stride_slots;
        let hd = lkv.hd;
        let nkv = lkv.nkv;
        let k_dst = lkv.k.as_mut_slice();
        let v_dst = lkv.v.as_mut_slice();

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.has_f16c {
            // SAFETY: `self.has_f16c` checked at construction; lengths verified above.
            unsafe {
                write_kv_heads_f16c(k_f32, v_f32, k_dst, v_dst, nkv, hd, head_stride_slots, slot);
            }
            return Ok(());
        }

        for kh in 0..nkv {
            let dst_off = (kh * head_stride_slots + slot) * hd;
            let src_off = kh * hd;
            for d in 0..hd {
                k_dst[dst_off + d] = f32_to_f16_clamped(k_f32[src_off + d]);
                v_dst[dst_off + d] = f32_to_f16_clamped(v_f32[src_off + d]);
            }
        }
        Ok(())
    }

    pub fn valid_len_checked(&self, layer: usize, pos: usize) -> Result<usize, KvError> {
        if pos >= self.max_pos {
            return Err(KvError::ContextLengthExceeded {
                pos,
                max_pos: self.max_pos,
            });
        }
        let lkv = self.layers.get(layer).ok_or(KvError::LayerOutOfRange {
            layer,
            num_layers: self.layers.len(),
        })?;
        Ok(lkv.valid_len_for_pos(pos))
    }

    /// Reset sequence position & zero the entire Canon-ABC arena in one fast `memset` (zero allocation).
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.canon_arena.fill(0.0);
        for m in &mut self.canon_meta {
            m.a_head = 0;
            m.b_q_head = 0;
            m.b_k_head = 0;
            m.b_v_head = 0;
            m.c_head = 0;
        }
    }

    /// Logical FP16 KV cache bytes (`80,740,352 B` = `80.74 MB` on the 8K configuration).
    pub fn kv_memory_bytes(&self) -> usize {
        self.layers.iter().map(LayerKvCache::kv_bytes).sum()
    }

    /// Total physical bytes allocated across KV + anti-aliasing stagger + Canon-ABC arena.
    pub fn total_memory_bytes(&self) -> usize {
        self.layers.iter().map(LayerKvCache::allocated_bytes).sum::<usize>()
            + self.canon_arena.len() * std::mem::size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::f16_to_f32;

    fn p2b_meta() -> RalphMetadata {
        RalphMetadata {
            model_type: "ralph".into(),
            format_version: 1,
            vocab_size: 49152,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            max_position_embeddings: 8192,
            swa_window_size: 1024,
            global_attn_every: 4,
            use_block_attnres: true,
            use_value_residual: true,
            use_oga: true,
            canon_sites: "abc".into(),
            canon_kernel_size: 4,
            ffn_type: "reglu2".into(),
            tie_word_embeddings: true,
            quant_recipe: "hybrid_fullh_v_m8".into(),
            use_fullh: true,
            rademacher_seed: 20260405,
            bos_token_id: 0,
            eos_token_id: 0,
            arch_ext: serde_json::Value::Null,
            quant_group_size: 0,
            use_qk_norm: true,
            use_sub_norm: true,
            use_rope_on_global: false,
            attention_multiplier: 0.0,
            embedding_multiplier: 1.0,
            residual_multiplier: 1.0,
            logits_scaling: 1.0,
        }
    }

    #[test]
    fn test_p2b_8k_kv_exact_memory_footprint() {
        let meta = p2b_meta();
        let kv = RalphKvCache::new(&meta, None).unwrap();
        // (21 * 1024 + 7 * 8192) * 2 (K+V) * 4 (nkv) * 64 (hd) * 2 B = 80,740,352 B = 80.74 MB
        assert_eq!(kv.kv_memory_bytes(), 80_740_352);
        assert_eq!(kv.layers().iter().filter(|l| l.is_global()).count(), 7);
        assert_eq!(kv.layers().iter().filter(|l| !l.is_global()).count(), 21);
        // L2 anti-aliasing stagger adds +1 slot (64 elements) on power-of-2 capacities >= 512
        assert_eq!(kv.layers()[0].head_stride_slots(), 1025);
        assert_eq!(kv.layers()[3].head_stride_slots(), 8193);
    }

    #[test]
    fn test_circular_swa_wrap_around_t12_w4_multi_head() {
        let mut meta = p2b_meta();
        meta.num_hidden_layers = 4;
        meta.hidden_size = 64;
        meta.intermediate_size = 128;
        meta.num_attention_heads = 2;
        meta.num_key_value_heads = 2;
        meta.head_dim = 18; // Also tests non-multiple-of-8 tail!
        meta.max_position_embeddings = 16;
        meta.swa_window_size = 4;
        meta.global_attn_every = 4;
        meta.use_fullh = false;

        let mut kv = RalphKvCache::new(&meta, None).unwrap();
        assert!(!kv.layers()[0].is_global());
        assert_eq!(kv.layers()[0].capacity(), 4);
        assert!(kv.layers()[3].is_global());
        assert_eq!(kv.layers()[3].capacity(), 16);

        for pos in 0..12usize {
            let mut k = vec![0.0f32; 36];
            let mut v = vec![0.0f32; 36];
            for kh in 0..2 {
                for d in 0..18 {
                    k[kh * 18 + d] = (pos as f32) + (kh as f32) * 20.0 + (d as f32) * 0.25;
                    v[kh * 18 + d] = (pos as f32) + 100.0 + (kh as f32) * 30.0 + (d as f32) * 0.5;
                }
            }
            kv.write_kv(0, pos, &k, &v).unwrap();
            kv.write_kv(3, pos, &k, &v).unwrap();
            assert_eq!(kv.valid_len_checked(0, pos).unwrap(), (pos + 1).min(4));
            assert_eq!(kv.valid_len_checked(3, pos).unwrap(), pos + 1);
        }

        // Verify both kh=0 and kh=1 heads across all d slots after 3x wrap-around
        let s0 = kv.layers()[0].head_stride_slots();
        for slot in 0..4usize {
            let expected_pos = 8.0 + (slot as f32);
            for kh in 0..2usize {
                for d in [0usize, 17] {
                    let idx = (kh * s0 + slot) * 18 + d;
                    assert_eq!(
                        f16_to_f32(kv.layers()[0].k()[idx]),
                        expected_pos + (kh as f32) * 20.0 + (d as f32) * 0.25
                    );
                    assert_eq!(
                        f16_to_f32(kv.layers()[0].v()[idx]),
                        expected_pos + 100.0 + (kh as f32) * 30.0 + (d as f32) * 0.5
                    );
                }
            }
        }
        // Global layer 3 retains all 12 positions intact
        let s3 = kv.layers()[3].head_stride_slots();
        for pos in 0..12usize {
            assert_eq!(f16_to_f32(kv.layers()[3].k()[s3 * 18 + pos * 18 + 17]), pos as f32 + 20.0 + 17.0 * 0.25);
        }
    }

    #[test]
    fn test_kv_clamping_f16c_parity_bounds_and_reset() {
        // Test short destination in safe wrapper (must not OOB)
        let src_short = [1.0f32, -2.0, 3.0, 4.0];
        let mut dst_short = [0u16; 2];
        f32_slice_to_f16(&src_short, &mut dst_short);
        assert_eq!(dst_short, [f32_to_f16(1.0), f32_to_f16(-2.0)]);

        // Extreme values >= 65520.0 & ±Inf must clamp to ±65504.0 (0x7BFF / 0xFBFF); NaN stays NaN across body + tail!
        let extremes = [
            70_000.0f32,
            -90_000.0,
            f32::INFINITY,
            -0.0,
            1e-7,
            -2.5,
            f32::NAN,
            3.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let mut out_f16 = [0u16; 11];
        f32_slice_to_f16(&extremes, &mut out_f16);
        assert_eq!(out_f16[0], 0x7BFF);
        assert_eq!(out_f16[1], 0xFBFF);
        assert_eq!(out_f16[2], 0x7BFF);
        assert_eq!(out_f16[3], 0x8000);
        assert!((out_f16[6] & 0x7FFF) > 0x7C00);
        assert_eq!(out_f16[8], 0x7BFF);
        assert_eq!(out_f16[9], 0xFBFF);
        assert!((out_f16[10] & 0x7FFF) > 0x7C00);

        let meta = p2b_meta();
        assert!(RalphKvCache::new(&meta, Some(0)).is_err());
        assert!(RalphKvCache::new(&meta, Some(meta.max_position_embeddings + 1)).is_err());

        let mut kv = RalphKvCache::new(&meta, Some(16)).unwrap();
        assert_eq!(kv.swa_window, 16);
        let (buf, head) = kv.canon_a_mut(0).unwrap();
        buf[0] = 3.5;
        *head = 2;
        kv.seq_len = 5;
        kv.reset();
        assert_eq!(kv.seq_len, 0);
        let (buf2, head2) = kv.canon_a_mut(0).unwrap();
        assert_eq!(*head2, 0);
        assert_eq!(buf2[0], 0.0);
        assert!(kv.valid_len_checked(99, 0).is_err());
    }
}
