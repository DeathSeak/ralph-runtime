//! Hardware-dispatched inference micro-kernels for `RalphForCausalLM`.
//!
//! Highlights:
//! - Typed zero-cost `LutBuf<Arm10Grid>` / `LutBuf<Arm7Grid>` (prevents silent grid swaps)
//! - Reusable `KernelWorkspace` (zero heap allocations on decode hot path)
//! - `Result<..., KernelError>` everywhere (no panics across C-ABI or `ralph serve`)
//! - Runtime CPUID dispatch (`avx2-fma-f16c-bmi1` -> `scalar-ref`) + `RALPH_BACKEND` override

pub mod scalar;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod avx2;

use std::ffi::CStr;
use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::format::{
    Q2Arm10G256View, Q2Arm10SparseRowView, Q2Arm10View, Q2Arm7M8G256View, Q2Arm7M8View, Q4_0View,
    Q6KView, Q8_0View,
};

/// Quantization block size for activation LUTs (32 inputs = 16 pairs = 8 packed bytes).
/// Max `i16` accumulator magnitude = `16 * 127 = 2,032 << 32,767` (16x safety margin).
pub const K_BLK: usize = 32;
pub const ARM10_GRID: [f32; 4] = [-1.0, -0.30, 0.30, 1.0];
pub const ARM7_POS_GRID: [f32; 4] = [-0.8125, 0.0, 0.375, 1.0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelError {
    InvalidDim,
    BufferTooSmall,
    InvalidEps,
    NonFiniteInput,
    UnsupportedHadamardDim,
    InvalidView,
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDim => write!(f, "Invalid kernel dimension"),
            Self::BufferTooSmall => write!(f, "Output or scratch buffer too small"),
            Self::InvalidEps => write!(f, "RMSNorm eps must be finite and > 0"),
            Self::NonFiniteInput => write!(f, "Non-finite (NaN/Inf) activation input"),
            Self::UnsupportedHadamardDim => write!(f, "Unsupported Full-Hadamard dimension"),
            Self::InvalidView => write!(f, "Inconsistent or out-of-bounds tensor view"),
        }
    }
}

impl std::error::Error for KernelError {}

/// Marker type for Arm 10 symmetric grid `{-1.0, -0.30, +0.30, +1.0}`.
#[derive(Debug, Clone, Copy)]
pub struct Arm10Grid;

/// Marker type for Arm 7 positive grid `{-0.8125, 0.0, +0.375, +1.0}`.
#[derive(Debug, Clone, Copy)]
pub struct Arm7Grid;

/// Typed LUT buffer storing unsigned-biased `u8` entries (`(q_i8 as u8) ^ 0x80 == q_i8 + 128`)
/// and per-`K_BLK` FP32 scales. Zero blocks are stored as `0x80` (`= 0i8`) with `scale == 0.0`.
#[derive(Debug, Clone)]
pub struct LutBuf<G> {
    pub biased_u8: Vec<u8>,
    pub scales: Vec<f32>,
    pub k: usize,
    _grid: PhantomData<G>,
}

impl<G> LutBuf<G> {
    pub fn new(k: usize) -> Self {
        let mut b = Self {
            biased_u8: Vec::new(),
            scales: Vec::new(),
            k: 0,
            _grid: PhantomData,
        };
        b.ensure_capacity(k);
        b
    }

    pub fn ensure_capacity(&mut self, k: usize) {
        let n_pairs = k / 2;
        let need_lut = n_pairs * 16;
        let need_sc = k.div_ceil(K_BLK);
        if self.biased_u8.len() < need_lut {
            self.biased_u8.resize(need_lut, 0x80);
        }
        if self.scales.len() < need_sc {
            self.scales.resize(need_sc, 0.0);
        }
        self.k = k;
    }

    #[inline]
    pub fn as_i8(&self, idx: usize) -> i8 {
        (self.biased_u8[idx] ^ 0x80) as i8
    }
}

/// Reusable scratch workspace eliminating all per-token heap allocations across decode & prefill.
#[derive(Debug, Clone)]
pub struct KernelWorkspace {
    pub lut_a10: LutBuf<Arm10Grid>,
    pub lut_a7: LutBuf<Arm7Grid>,
    pub xq_q8: Vec<i8>,
    pub xs_q8: Vec<f32>,
    pub t4_interleaved: Vec<u8>,
    pub fwht_tmp: Vec<f32>,
}

impl KernelWorkspace {
    pub fn new(max_k: usize) -> Self {
        Self {
            lut_a10: LutBuf::new(max_k),
            lut_a7: LutBuf::new(max_k),
            xq_q8: vec![0i8; max_k],
            xs_q8: vec![0.0f32; max_k.div_ceil(32)],
            t4_interleaved: vec![0x80u8; (max_k / 2) * 64],
            fwht_tmp: vec![0.0f32; max_k.min(4096)],
        }
    }

    pub fn ensure_q8(&mut self, k: usize) {
        if self.xq_q8.len() < k {
            self.xq_q8.resize(k, 0);
        }
        let nb = k.div_ceil(32);
        if self.xs_q8.len() < nb {
            self.xs_q8.resize(nb, 0.0);
        }
    }

    pub fn ensure_t4(&mut self, n_pairs: usize) {
        let need = n_pairs * 64;
        if self.t4_interleaved.len() < need {
            self.t4_interleaved.resize(need, 0x80);
        }
    }

    pub fn ensure_fwht(&mut self, n: usize) {
        if self.fwht_tmp.len() < n {
            self.fwht_tmp.resize(n, 0.0);
        }
    }
}

impl Default for KernelWorkspace {
    fn default() -> Self {
        Self::new(4096)
    }
}

/// Hardware-abstracted micro-kernel backend (AVX2, future AVX-512 / ARM64 NEON / WASM SIMD128).
pub trait KernelBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn c_name(&self) -> &'static CStr;

    /// In-place Full-Hadamard transform: `x = H_N(x * rad)` matching `full_hadamard_fwd_fast_np`.
    fn fwht_inplace(&self, x: &mut [f32], rad: &[f32], ws: &mut KernelWorkspace) -> Result<(), KernelError>;

    /// Build unsigned-biased `K_BLK=32` 16-entry LUTs for Arm 10 (`{-1.0, -0.30, +0.30, +1.0}`).
    fn build_lut_arm10(&self, x: &[f32], out: &mut LutBuf<Arm10Grid>) -> Result<(), KernelError>;

    /// Build unsigned-biased `K_BLK=32` 16-entry LUTs for Arm 7 positive grid (`{-0.8125, 0.0, +0.375, +1.0}`).
    fn build_lut_arm7(&self, x: &[f32], out: &mut LutBuf<Arm7Grid>) -> Result<(), KernelError>;

    /// Quantize FP32 activation vector to `Q8_0` (`[-127, +127]` clamped, NaN-checked).
    fn quantize_act_q8_0_into(&self, x: &[f32], xq: &mut [i8], xs: &mut [f32]) -> Result<(), KernelError>;

    /// Single-token decode GEMV for `Q2_ARM10` using pre-built Arm 10 LUTs.
    fn gemv_q2_arm10(
        &self,
        w: &Q2Arm10View<'_>,
        lut: &LutBuf<Arm10Grid>,
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Single-token decode GEMV for `v_proj` `Q2_ARM7_M8` with per-8-weight polarity flags.
    fn gemv_q2_arm7_m8(
        &self,
        w: &Q2Arm7M8View<'_>,
        lut: &LutBuf<Arm7Grid>,
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Single-token decode GEMV for `Q2_ARM10_G256` (group size 256, tiled `[n_tiles, n_groups, 32]` scales).
    fn gemv_q2_arm10_g256(
        &self,
        w: &Q2Arm10G256View<'_>,
        lut: &LutBuf<Arm10Grid>,
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Single-token decode GEMV for `Q2_ARM7_M8_G256` (group size 256 + per-8-weight polarity flags).
    fn gemv_q2_arm7_m8_g256(
        &self,
        w: &Q2Arm7M8G256View<'_>,
        lut: &LutBuf<Arm7Grid>,
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Micro-batched `T_blk = 4` prefill GEMM for `Q2_ARM10_G256`.
    fn gemm_q2_arm10_g256_t4(
        &self,
        w: &Q2Arm10G256View<'_>,
        luts: [&LutBuf<Arm10Grid>; 4],
        outs: &mut [&mut [f32]; 4],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError>;

    /// Micro-batched `T_blk = 4` prefill GEMM for `Q2_ARM7_M8_G256`.
    fn gemm_q2_arm7_m8_g256_t4(
        &self,
        w: &Q2Arm7M8G256View<'_>,
        luts: [&LutBuf<Arm7Grid>; 4],
        outs: &mut [&mut [f32]; 4],
    ) -> Result<(), KernelError>;

    /// Micro-batched `T_blk = 4` prefill GEMM for `Q2_ARM10` (interleaved K-blocked L1d-hot).
    fn gemm_q2_arm10_t4(
        &self,
        w: &Q2Arm10View<'_>,
        luts: [&LutBuf<Arm10Grid>; 4],
        outs: &mut [&mut [f32]; 4],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError>;

    /// Micro-batched `T_blk = 4` prefill GEMM for `v_proj` `Q2_ARM7_M8`.
    fn gemm_q2_arm7_m8_t4(
        &self,
        w: &Q2Arm7M8View<'_>,
        luts: [&LutBuf<Arm7Grid>; 4],
        outs: &mut [&mut [f32]; 4],
    ) -> Result<(), KernelError>;

    /// Fused zero-alloc single-barrier `Ralph-SparseGLU` (`SubLN-ReGLU^2`):
    /// computes `gate`, skips exact-zero rows (`gate[i] <= 0.0`) on `W_up`, computes
    /// `ReLU(gate)^2 * up` in FP32 with `f64` `sum_sq`, and applies FP32 SubLN.
    fn ffn_sparse_reglu2(
        &self,
        w_gate: &Q2Arm10View<'_>,
        w_up: &Q2Arm10SparseRowView<'_>,
        x_rot: &[f32],
        lut: &LutBuf<Arm10Grid>,
        subln_w: &[f32],
        eps: f32,
        out_normed: &mut [f32],
    ) -> Result<usize, KernelError>;

    /// Single-token decode GEMV for 64B-row-aligned `Q8_0` (`lm_head`).
    fn gemv_q8_0(
        &self,
        w: &Q8_0View<'_>,
        x: &[f32],
        out: &mut [f32],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError>;

    /// Single-token decode GEMV for 64B-row-aligned `Q6_K` (`lm_head`).
    fn gemv_q6_k(
        &self,
        w: &Q6KView<'_>,
        x: &[f32],
        out: &mut [f32],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError>;

    /// Single-token decode GEMV for 64B-row-aligned `Q4_0` (`lm_head`).
    fn gemv_q4_0(
        &self,
        w: &Q4_0View<'_>,
        x: &[f32],
        out: &mut [f32],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError>;

    // ---- Full-model primitives ----

    /// FP32 RMSNorm with `f64` sum-of-squares accumulation (`out[i] = x[i] * inv_rms * w[i]`).
    fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<(), KernelError>;

    /// In-place FP32 RMSNorm with `f64` sum-of-squares accumulation.
    fn rmsnorm_inplace(&self, x: &mut [f32], w: &[f32], eps: f32) -> Result<(), KernelError>;

    /// Dequantize a single `Q8_0` embedding row (`token_id`) into `out[0..H]` (rejecting non-finite scales).
    fn embed_lookup_q8_0(
        &self,
        w: &Q8_0View<'_>,
        token_id: usize,
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Dequantize a single `Q6_K` embedding row (`token_id`) into `out[0..H]` (rejecting non-finite scales).
    fn embed_lookup_q6_k(
        &self,
        w: &Q6KView<'_>,
        token_id: usize,
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Dequantize a single `Q4_0` embedding row (`token_id`) into `out[0..H]` (rejecting non-finite scales).
    fn embed_lookup_q4_0(
        &self,
        w: &Q4_0View<'_>,
        token_id: usize,
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// In-place 4-tap causal depthwise Canon-ABC step with 3-slot ring index (`ring_head in 0..3`):
    /// `y = x + s0*w0 + s1*w1 + s2*w2 + x*w3`, overwriting ONLY `state[ring_head * D..]` with raw `x`!
    fn canon_conv1d_step_inplace(
        &self,
        x: &mut [f32],
        w4_t: &[f32],
        state: &mut [f32],
        ring_head: &mut usize,
    ) -> Result<(), KernelError>;

    /// In-place half-split RoPE matching `modeling_ralph.py::_rotate_half`.
    fn rope_inplace(
        &self,
        x: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        cos_half: &[f32],
        sin_half: &[f32],
    ) -> Result<(), KernelError>;

    /// In-place Qwen3.5 Elementwise Output-Gated Attention: `attn_out[i] *= sigmoid(og[i])`.
    fn oga_sigmoid_mul_inplace(&self, attn_out: &mut [f32], og: &[f32]) -> Result<(), KernelError>;

    /// In-place SkipV1 value residual blend: `v = (1 - sigmoid(logit[kh])) * v + sigmoid(logit[kh]) * v0`.
    fn skip_v1_blend_inplace(
        &self,
        v: &mut [f32],
        v0: &[f32],
        v_res_logit: &[f32],
        nkv: usize,
        hd: usize,
    ) -> Result<(), KernelError>;

    /// Block AttnRes reduction using pre-folded `q_eff = pseudo_q * key_norm_w` & cached `block_inv_rms`.
    /// When `partial` is `Some`, computes its `sum_sq` and `dot(q_eff, partial)` in a single pass.
    fn block_attn_res_reduce(
        &self,
        blocks_flat: &[f32],
        block_inv_rms: &[f32],
        n_blocks_done: usize,
        partial: Option<&[f32]>,
        q_eff: &[f32],
        eps: f32,
        logits_scratch: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// GQA decode attention over contiguous `[nkv][head_stride_slots][hd]` FP16 KV cache.
    /// When `attn_scale > 0.0`, uses `attn_scale`; otherwise defaults to `1 / sqrt(hd)`.
    fn attn_decode_gqa_fp16_kv(
        &self,
        q: &[f32],
        k_cache_f16: &[u16],
        v_cache_f16: &[u16],
        head_stride_slots: usize,
        capacity: usize,
        valid_len: usize,
        nq: usize,
        nkv: usize,
        hd: usize,
        attn_scale: f32,
        scores_scratch: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Micro-batched `T = 4` causal/SWA GQA prefill attention (4x KV cache BW savings on long contexts).
    ///
    /// Contract: all 4 slots `[base_pos .. base_pos + 4)` must already be populated without overwriting
    /// earlier valid history needed by `base_pos`. Therefore callers MUST have `base_pos + 4 <= capacity`
    /// (both for Global and non-wrapped SWA); wrapped SWA ranges (`!is_global && base_pos + 4 > capacity`)
    /// or out-of-capacity writes MUST interleave per-token `write_kv` + `attn_decode_gqa_fp16_kv` instead,
    /// and this method returns `Err(KernelError::InvalidDim)`.
    fn attn_prefill_t4_gqa_fp16_kv(
        &self,
        q4: [&[f32]; 4],
        k_cache_f16: &[u16],
        v_cache_f16: &[u16],
        head_stride_slots: usize,
        capacity: usize,
        is_global: bool,
        base_pos: usize,
        nq: usize,
        nkv: usize,
        hd: usize,
        attn_scale: f32,
        scores_scratch: &mut [f32],
        out4: &mut [&mut [f32]; 4],
    ) -> Result<(), KernelError>;

    /// Dense `SubLN-SwiGLU` FFN fallback for checkpoints with `ffn_type == "swiglu"`.
    fn ffn_dense_swiglu(
        &self,
        w_gate: &Q2Arm10View<'_>,
        w_up: &Q2Arm10SparseRowView<'_>,
        x_rot: &[f32],
        lut: &LutBuf<Arm10Grid>,
        subln_w: &[f32],
        eps: f32,
        out_normed: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Fused `Q2_ARM10_G256` dense `SwiGLU` decode (shared L1d LUT + vectorized SiLU + optional SubLN).
    fn ffn_dense_swiglu_g256(
        &self,
        w_gate: &Q2Arm10G256View<'_>,
        w_up: &Q2Arm10G256View<'_>,
        lut: &LutBuf<Arm10Grid>,
        subln_w: Option<&[f32]>,
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Fused `T_blk = 4` `Q2_ARM10_G256` dense `SwiGLU` prefill (1 weight sweep per 4 tokens).
    fn ffn_dense_swiglu_g256_t4(
        &self,
        w_gate: &Q2Arm10G256View<'_>,
        w_up: &Q2Arm10G256View<'_>,
        luts: [&LutBuf<Arm10Grid>; 4],
        subln_w: Option<&[f32]>,
        eps: f32,
        outs: &mut [&mut [f32]; 4],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError>;

    /// Fused single-barrier `qkog` (`Q2_ARM10_G256`) + `v` (`Q2_ARM7_M8_G256`) decode projections.
    fn gemv_qkog_v_g256(
        &self,
        w_qkog: &Q2Arm10G256View<'_>,
        lut_a10: &LutBuf<Arm10Grid>,
        out_qkog: &mut [f32],
        w_v: &Q2Arm7M8G256View<'_>,
        lut_a7: &LutBuf<Arm7Grid>,
        out_v: &mut [f32],
    ) -> Result<(), KernelError>;

    /// Returns `true` when hardware-accelerated tiled `M <= 32` `AVX-VNNI` prefill GEMM is available.
    fn supports_fast_prefill_gemm(&self) -> bool {
        false
    }

    /// Quantize a batch of `M` FP32 activation rows (`K % 256 == 0`) to symmetric `i8` + per-256 scale + exact `sum_a`.
    fn quantize_batch_q8_g256(
        &self,
        xs: &[&[f32]],
        out_a: &mut [i8],
        out_s: &mut [f32],
        out_sum: &mut [i32],
    ) -> Result<(), KernelError>;

    /// Tiled batch `M <= 32` `Q2_ARM10_G256` GEMM (`{-10,-3,+3,+10}` shifted `u8` `{0,7,13,20}`).
    fn gemm_q2_arm10_g256_batch(
        &self,
        w: &Q2Arm10G256View<'_>,
        m: usize,
        a_i8: &[i8],
        a_s: &[f32],
        a_sum: &[i32],
        outs: &mut [&mut [f32]],
    ) -> Result<(), KernelError>;

    /// Tiled batch `M <= 32` `Q2_ARM7_M8_G256` GEMM (`{-13,0,+6,+16}*sgn` shifted `u8`).
    fn gemm_q2_arm7_m8_g256_batch(
        &self,
        w: &Q2Arm7M8G256View<'_>,
        m: usize,
        a_i8: &[i8],
        a_s: &[f32],
        a_sum: &[i32],
        outs: &mut [&mut [f32]],
    ) -> Result<(), KernelError>;
}

/// Shared FP64 inverse RMS computation matching `ScalarBackend::block_attn_res_reduce` bit-for-bit.
/// Cached by `ModelWorkspace` once per finished macro-block so `block_attn_res_reduce` skips ~80%
/// of per-layer RMSNorm passes during decode/prefill.
pub fn inv_rms_f64(x: &[f32], eps: f32) -> Result<f32, KernelError> {
    if x.is_empty() {
        return Err(KernelError::InvalidDim);
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(KernelError::InvalidEps);
    }
    let mut sum_sq = 0.0f64;
    for &v in x {
        if !v.is_finite() {
            return Err(KernelError::NonFiniteInput);
        }
        let vd = v as f64;
        sum_sq += vd * vd;
    }
    let denom = (sum_sq / (x.len() as f64) + (eps as f64)).sqrt();
    let inv = (1.0f64 / denom) as f32;
    if !inv.is_finite() {
        return Err(KernelError::NonFiniteInput);
    }
    Ok(inv)
}

static SCALAR_BACKEND: scalar::ScalarBackend = scalar::ScalarBackend;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
static AVX2_BACKEND: avx2::Avx2Backend = unsafe { avx2::Avx2Backend::new_unchecked() };

/// Cached backend mode (`0 = unset/auto`, `1 = force scalar`, `2 = auto/avx2`).
static BACKEND_MODE: AtomicU8 = AtomicU8::new(0);

pub fn scalar_backend() -> &'static dyn KernelBackend {
    &SCALAR_BACKEND
}

pub fn avx2_backend() -> Option<&'static dyn KernelBackend> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("bmi1")
        {
            return Some(&AVX2_BACKEND);
        }
    }
    None
}

/// Set explicit runtime backend override (`None` = auto CPUID, `Some(true)` = scalar, `Some(false)` = AVX2 if supported).
pub fn set_backend_override(force_scalar: Option<bool>) {
    let code = match force_scalar {
        None => 2,
        Some(true) => 1,
        Some(false) => 3,
    };
    BACKEND_MODE.store(code, Ordering::Release);
}

/// Cached CPUID + env dispatcher (reads `RALPH_BACKEND` at most once cleanly without Win32 `GetEnvironmentVariableW` overhead per call).
pub fn select_backend() -> &'static dyn KernelBackend {
    let mut mode = BACKEND_MODE.load(Ordering::Acquire);
    if mode == 0 {
        let m = match std::env::var("RALPH_BACKEND") {
            Ok(val) if val.eq_ignore_ascii_case("scalar") => 1u8,
            _ => 2u8,
        };
        let _ = BACKEND_MODE.compare_exchange(0, m, Ordering::AcqRel, Ordering::Acquire);
        mode = BACKEND_MODE.load(Ordering::Acquire);
    }
    if mode == 1 {
        return &SCALAR_BACKEND;
    }
    if let Some(b) = avx2_backend() {
        b
    } else {
        &SCALAR_BACKEND
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{align_up, ALIGN_BYTES};

    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32(&mut self) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            2.0 * u - 1.0
        }
        fn next_u8(&mut self) -> u8 {
            (self.next_u64() & 0xFF) as u8
        }
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        if v == 0.0 {
            return 0;
        }
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = ((bits & 0x007F_FFFF) + 0x1000) >> 13;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7BFF
        } else {
            sign | ((exp as u16) << 10) | ((mant & 0x3FF) as u16)
        }
    }

    fn make_q2_arm10(o: usize, k: usize, rng: &mut Rng) -> (Vec<u8>, Vec<u8>) {
        let o_pad = align_up(o, 32).unwrap();
        let n_tiles = o_pad / 32;
        let k_bytes = k / 4;
        let mut w = vec![0u8; n_tiles * k_bytes * 32];
        for t in 0..n_tiles {
            for kb in 0..k_bytes {
                for r in 0..32 {
                    if t * 32 + r < o {
                        w[(t * k_bytes + kb) * 32 + r] = rng.next_u8();
                    }
                }
            }
        }
        let mut s = vec![0u8; o_pad * 2];
        for r in 0..o {
            let bits = f32_to_f16_bits(0.02 + 0.03 * rng.next_f32().abs());
            s[2 * r..2 * r + 2].copy_from_slice(&bits.to_le_bytes());
        }
        (w, s)
    }

    fn make_q2_sparse(o: usize, k: usize, rng: &mut Rng) -> (Vec<u8>, Vec<u8>, usize) {
        let k_bytes = k / 4;
        let row_stride = align_up(k_bytes, 4).unwrap();
        let mut w = vec![0u8; o * row_stride];
        for r in 0..o {
            for kb in 0..k_bytes {
                w[r * row_stride + kb] = rng.next_u8();
            }
        }
        let mut s = vec![0u8; o * 2];
        for r in 0..o {
            let bits = f32_to_f16_bits(0.02 + 0.03 * rng.next_f32().abs());
            s[2 * r..2 * r + 2].copy_from_slice(&bits.to_le_bytes());
        }
        (w, s, row_stride)
    }

    fn make_q2_arm7_m8(o: usize, k: usize, rng: &mut Rng) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let (w, s) = make_q2_arm10(o, k, rng);
        let o_pad = align_up(o, 32).unwrap();
        let n_tiles = o_pad / 32;
        let k_groups = k / 8;
        let mut pol = vec![0u8; n_tiles * k_groups * 4];
        for t in 0..n_tiles {
            for g in 0..k_groups {
                let mut mask = rng.next_u64() as u32;
                if t == n_tiles - 1 && o % 32 != 0 {
                    mask &= (1u32 << (o % 32)) - 1;
                }
                let off = (t * k_groups + g) * 4;
                pol[off..off + 4].copy_from_slice(&mask.to_le_bytes());
            }
        }
        (w, pol, s)
    }

    fn make_q8_0(o: usize, k: usize, rng: &mut Rng) -> (Vec<u8>, usize) {
        let n_blocks = k / 32;
        let row_stride = align_up(k + 2 * n_blocks, ALIGN_BYTES).unwrap();
        let mut data = vec![0u8; o * row_stride];
        for r in 0..o {
            let row = &mut data[r * row_stride..(r + 1) * row_stride];
            for c in 0..k {
                let q = ((rng.next_u64() % 255) as i32 - 127) as i8;
                row[c] = q as u8;
            }
            for b in 0..n_blocks {
                let bits = f32_to_f16_bits(0.001 + 0.005 * rng.next_f32().abs());
                row[k + 2 * b..k + 2 * b + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        (data, row_stride)
    }

    #[test]
    fn test_avx2_vs_scalar_fwht_all_dims_and_reject_bad() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(101);
        let mut ws = KernelWorkspace::new(4096);
        for &dim in &[512usize, 768, 1024, 1536, 2048, 3072, 4096] {
            let rad: Vec<f32> = (0..dim)
                .map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
                .collect();
            let x0: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
            let mut xs = x0.clone();
            let mut xa = x0.clone();
            sc.fwht_inplace(&mut xs, &rad, &mut ws).unwrap();
            av.fwht_inplace(&mut xa, &rad, &mut ws).unwrap();
            let max_diff = xs.iter().zip(xa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "FWHT dim={dim} mismatch: {max_diff}");
        }
        // Unsupported non-multiple-of-8 dim must return Err cleanly (no OOB write or panic!)
        let mut bad_x = [1.0f32; 5];
        let bad_r = [1.0f32; 5];
        assert_eq!(av.fwht_inplace(&mut bad_x, &bad_r, &mut ws), Err(KernelError::UnsupportedHadamardDim));
        assert_eq!(bad_x, [1.0f32; 5], "bad_x must remain untouched on Err");
    }

    #[test]
    fn test_avx2_vs_scalar_lut_builders_and_nan_rejection() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(150);
        for &k in &[36usize, 64, 68, 100, 1024] {
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
            let mut ls10 = LutBuf::<Arm10Grid>::new(k);
            let mut la10 = LutBuf::<Arm10Grid>::new(k);
            sc.build_lut_arm10(&x, &mut ls10).unwrap();
            av.build_lut_arm10(&x, &mut la10).unwrap();
            for i in 0..(k / 2) * 16 {
                let d = (ls10.as_i8(i) as i32 - la10.as_i8(i) as i32).abs();
                assert!(d <= 1, "Arm10 LUT k={k} idx={i} diff={d}");
            }

            let mut ls7 = LutBuf::<Arm7Grid>::new(k);
            let mut la7 = LutBuf::<Arm7Grid>::new(k);
            sc.build_lut_arm7(&x, &mut ls7).unwrap();
            av.build_lut_arm7(&x, &mut la7).unwrap();
            for i in 0..(k / 2) * 16 {
                let d = (ls7.as_i8(i) as i32 - la7.as_i8(i) as i32).abs();
                assert!(d <= 1, "Arm7 LUT k={k} idx={i} diff={d}");
            }
        }

        // Single-element NaN & Inf must be rejected identically by both backends!
        let mut x_nan = vec![0.5f32; 64];
        x_nan[17] = f32::NAN;
        let mut l10 = LutBuf::<Arm10Grid>::new(64);
        assert_eq!(sc.build_lut_arm10(&x_nan, &mut l10), Err(KernelError::NonFiniteInput));
        assert_eq!(av.build_lut_arm10(&x_nan, &mut l10), Err(KernelError::NonFiniteInput));

        let mut x_inf = vec![0.5f32; 64];
        x_inf[3] = f32::INFINITY;
        assert_eq!(sc.build_lut_arm10(&x_inf, &mut l10), Err(KernelError::NonFiniteInput));
        assert_eq!(av.build_lut_arm10(&x_inf, &mut l10), Err(KernelError::NonFiniteInput));
    }

    #[test]
    fn test_avx2_vs_scalar_q2_arm10_and_tail_padding() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(202);
        // Includes non-multiple-of-32 O AND non-multiple-of-K_BLK K (36, 68)!
        for &(o, k) in &[(1usize, 36usize), (13, 68), (37, 256), (96, 1024), (128, 1024)] {
            let (w_bytes, s_bytes) = make_q2_arm10(o, k, &mut rng);
            let view = Q2Arm10View {
                out_dim: o,
                in_dim: k,
                out_pad: align_up(o, 32).unwrap(),
                n_tiles: align_up(o, 32).unwrap() / 32,
                k_bytes: k / 4,
                weights: &w_bytes,
                scales_f16_bytes: &s_bytes,
            };
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
            let mut lut = LutBuf::<Arm10Grid>::new(k);
            av.build_lut_arm10(&x, &mut lut).unwrap();

            let mut out_s = vec![0.0f32; o];
            let mut out_a = vec![0.0f32; o];
            sc.gemv_q2_arm10(&view, &lut, &mut out_s).unwrap();
            av.gemv_q2_arm10(&view, &lut, &mut out_a).unwrap();
            let max_diff = out_s.iter().zip(out_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "Q2_ARM10 (O={o}, K={k}) mismatch: {max_diff}");
        }
    }

    #[test]
    fn test_avx2_vs_scalar_q2_arm7_m8() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(303);
        for &(o, k) in &[(13usize, 40usize), (37, 256), (256, 1024)] {
            let (w_bytes, pol_bytes, s_bytes) = make_q2_arm7_m8(o, k, &mut rng);
            let view = Q2Arm7M8View {
                out_dim: o,
                in_dim: k,
                out_pad: align_up(o, 32).unwrap(),
                n_tiles: align_up(o, 32).unwrap() / 32,
                k_bytes: k / 4,
                k_groups: k / 8,
                weights: &w_bytes,
                polarity_u32_bytes: &pol_bytes,
                scales_f16_bytes: &s_bytes,
            };
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
            let mut lut = LutBuf::<Arm7Grid>::new(k);
            av.build_lut_arm7(&x, &mut lut).unwrap();

            let mut out_s = vec![0.0f32; o];
            let mut out_a = vec![0.0f32; o];
            sc.gemv_q2_arm7_m8(&view, &lut, &mut out_s).unwrap();
            av.gemv_q2_arm7_m8(&view, &lut, &mut out_a).unwrap();
            let max_diff = out_s.iter().zip(out_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "Q2_ARM7_M8 (O={o}, K={k}) mismatch: {max_diff}");
        }
    }

    #[test]
    fn test_avx2_vs_scalar_t4_prefill() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(404);
        let mut ws = KernelWorkspace::new(1024);
        for &(o, k) in &[(37usize, 72usize), (96, 512)] {
            let (w_bytes, s_bytes) = make_q2_arm10(o, k, &mut rng);
            let view = Q2Arm10View {
                out_dim: o,
                in_dim: k,
                out_pad: align_up(o, 32).unwrap(),
                n_tiles: align_up(o, 32).unwrap() / 32,
                k_bytes: k / 4,
                weights: &w_bytes,
                scales_f16_bytes: &s_bytes,
            };
            let mut luts_v = Vec::new();
            for _ in 0..4 {
                let x: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
                let mut l = LutBuf::<Arm10Grid>::new(k);
                av.build_lut_arm10(&x, &mut l).unwrap();
                luts_v.push(l);
            }
            let luts_ref = [&luts_v[0], &luts_v[1], &luts_v[2], &luts_v[3]];

            let mut os0 = vec![0.0f32; o];
            let mut os1 = vec![0.0f32; o];
            let mut os2 = vec![0.0f32; o];
            let mut os3 = vec![0.0f32; o];
            let mut oa0 = vec![0.0f32; o];
            let mut oa1 = vec![0.0f32; o];
            let mut oa2 = vec![0.0f32; o];
            let mut oa3 = vec![0.0f32; o];

            {
                let mut outs_s = [os0.as_mut_slice(), os1.as_mut_slice(), os2.as_mut_slice(), os3.as_mut_slice()];
                sc.gemm_q2_arm10_t4(&view, luts_ref, &mut outs_s, &mut ws).unwrap();
            }
            {
                let mut outs_a = [oa0.as_mut_slice(), oa1.as_mut_slice(), oa2.as_mut_slice(), oa3.as_mut_slice()];
                av.gemm_q2_arm10_t4(&view, luts_ref, &mut outs_a, &mut ws).unwrap();
            }
            for (t, (s_out, a_out)) in [(&os0, &oa0), (&os1, &oa1), (&os2, &oa2), (&os3, &oa3)].iter().enumerate() {
                let max_diff = s_out.iter().zip(a_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_diff < 1e-4, "T4 (O={o},K={k}) token {t} mismatch: {max_diff}");
            }
        }
    }

    #[test]
    fn test_avx2_vs_scalar_ffn_sparse_reglu2_and_edge_cases() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(505);
        for &(i_dim, h_dim) in &[(37usize, 72usize), (256, 512)] {
            let (wg_b, sg_b) = make_q2_arm10(i_dim, h_dim, &mut rng);
            let (wu_b, su_b, row_stride) = make_q2_sparse(i_dim, h_dim, &mut rng);
            let wg = Q2Arm10View {
                out_dim: i_dim,
                in_dim: h_dim,
                out_pad: align_up(i_dim, 32).unwrap(),
                n_tiles: align_up(i_dim, 32).unwrap() / 32,
                k_bytes: h_dim / 4,
                weights: &wg_b,
                scales_f16_bytes: &sg_b,
            };
            let wu = Q2Arm10SparseRowView {
                out_dim: i_dim,
                in_dim: h_dim,
                row_stride,
                weights: &wu_b,
                scales_f16_bytes: &su_b,
            };
            let subln_w: Vec<f32> = (0..i_dim).map(|_| 0.8 + 0.4 * rng.next_f32().abs()).collect();

            let x: Vec<f32> = (0..h_dim).map(|_| rng.next_f32()).collect();
            let mut lut = LutBuf::<Arm10Grid>::new(h_dim);
            av.build_lut_arm10(&x, &mut lut).unwrap();
            let mut out_s = vec![0.0f32; i_dim];
            let mut out_a = vec![0.0f32; i_dim];
            let act_s = sc.ffn_sparse_reglu2(&wg, &wu, &x, &lut, &subln_w, 1e-6, &mut out_s).unwrap();
            let act_a = av.ffn_sparse_reglu2(&wg, &wu, &x, &lut, &subln_w, 1e-6, &mut out_a).unwrap();
            assert_eq!(act_s, act_a);
            let max_diff = out_s.iter().zip(out_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "ffn_sparse_reglu2 ({i_dim},{h_dim}) mismatch: {max_diff}");

            // All-zero input -> 0 active, all finite zeros
            let x_zero = vec![0.0f32; h_dim];
            av.build_lut_arm10(&x_zero, &mut lut).unwrap();
            let act_z = av.ffn_sparse_reglu2(&wg, &wu, &x_zero, &lut, &subln_w, 1e-6, &mut out_a).unwrap();
            assert_eq!(act_z, 0);
            assert!(out_a.iter().all(|&v| v == 0.0 && v.is_finite()));

            // Invalid eps rejected cleanly
            assert_eq!(
                av.ffn_sparse_reglu2(&wg, &wu, &x, &lut, &subln_w, 0.0, &mut out_a),
                Err(KernelError::InvalidEps)
            );
            assert_eq!(
                sc.ffn_sparse_reglu2(&wg, &wu, &x, &lut, &subln_w, -1e-6, &mut out_s),
                Err(KernelError::InvalidEps)
            );
        }
    }

    #[test]
    fn test_avx2_vs_scalar_q8_0_incl_small_row_stride() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(606);
        let mut ws = KernelWorkspace::new(1024);
        // Includes small K=32 (row_stride=64 < 192 -> verifies bounded prefetch, zero GEP UB!)
        for &(o, k) in &[(5usize, 32usize), (33, 96), (640, 1024)] {
            let (data, row_stride) = make_q8_0(o, k, &mut rng);
            let view = Q8_0View {
                out_dim: o,
                in_dim: k,
                n_blocks: k / 32,
                row_stride,
                data: &data,
            };
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
            let mut out_s = vec![0.0f32; o];
            let mut out_a = vec![0.0f32; o];
            sc.gemv_q8_0(&view, &x, &mut out_s, &mut ws).unwrap();
            av.gemv_q8_0(&view, &x, &mut out_a, &mut ws).unwrap();
            let max_diff = out_s.iter().zip(out_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "Q8_0 (O={o},K={k}) mismatch: {max_diff}");

            // Zero input
            let x_zero = vec![0.0f32; k];
            av.gemv_q8_0(&view, &x_zero, &mut out_a, &mut ws).unwrap();
            assert!(out_a.iter().all(|&v| v == 0.0 && v.is_finite()));
        }
    }

    #[test]
    fn test_avx2_vs_scalar_m2_primitives() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(707);

        // 1. RMSNorm & in-place RMSNorm (incl. non-multiple-of-8 scalar tails + NaN rejection)
        for &dim in &[13usize, 37, 64, 768, 1024, 1539] {
            let x: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 2.0).collect();
            let w: Vec<f32> = (0..dim).map(|_| 0.5 + rng.next_f32().abs()).collect();
            let mut os = vec![0.0f32; dim];
            let mut oa = vec![0.0f32; dim];
            sc.rmsnorm(&x, &w, 1e-6, &mut os).unwrap();
            av.rmsnorm(&x, &w, 1e-6, &mut oa).unwrap();
            let diff = os.iter().zip(oa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-5, "rmsnorm dim={dim} diff={diff}");

            let mut xi_s = x.clone();
            let mut xi_a = x.clone();
            sc.rmsnorm_inplace(&mut xi_s, &w, 1e-6).unwrap();
            av.rmsnorm_inplace(&mut xi_a, &w, 1e-6).unwrap();
            let diff_i = xi_s.iter().zip(xi_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff_i < 1e-5, "rmsnorm_inplace dim={dim} diff={diff_i}");

            // Tail NaN must return Err(NonFiniteInput) and leave x untouched
            let mut bad_x = x.clone();
            bad_x[dim - 1] = f32::NAN;
            assert_eq!(av.rmsnorm(&bad_x, &w, 1e-6, &mut oa), Err(KernelError::NonFiniteInput));
            assert_eq!(sc.rmsnorm_inplace(&mut bad_x, &w, 1e-6), Err(KernelError::NonFiniteInput));
            assert!(bad_x[0] == x[0]);
            assert_eq!(av.rmsnorm(&x, &w, 0.0, &mut oa), Err(KernelError::InvalidEps));
        }

        // 2. Q8_0 embed lookup + malformed view guards + NaN scale rejection
        let (q8_data, row_stride) = make_q8_0(32, 1024, &mut rng);
        let q8v = Q8_0View {
            out_dim: 32,
            in_dim: 1024,
            n_blocks: 32,
            row_stride,
            data: &q8_data,
        };
        let mut es = vec![0.0f32; 1024];
        let mut ea = vec![0.0f32; 1024];
        sc.embed_lookup_q8_0(&q8v, 17, &mut es).unwrap();
        av.embed_lookup_q8_0(&q8v, 17, &mut ea).unwrap();
        let ediff = es.iter().zip(ea.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(ediff < 1e-6, "embed_lookup_q8_0 diff={ediff}");

        // Malformed Q8_0View checks (prevents CRITICAL OOB UB)
        let bad_nblocks = Q8_0View { n_blocks: 64, ..q8v };
        assert_eq!(av.embed_lookup_q8_0(&bad_nblocks, 0, &mut ea), Err(KernelError::InvalidView));
        let bad_stride = Q8_0View { out_dim: 1, row_stride: 0, data: &[], ..q8v };
        assert_eq!(av.embed_lookup_q8_0(&bad_stride, 0, &mut ea), Err(KernelError::InvalidView));

        // Corrupt scale with NaN must return Err(NonFiniteInput)
        let mut q8_nan = q8_data.clone();
        q8_nan[1024] = 0x00;
        q8_nan[1025] = 0x7E;
        let q8_nan_v = Q8_0View { data: &q8_nan, ..q8v };
        assert_eq!(av.embed_lookup_q8_0(&q8_nan_v, 0, &mut ea), Err(KernelError::NonFiniteInput));
        assert_eq!(sc.embed_lookup_q8_0(&q8_nan_v, 0, &mut es), Err(KernelError::NonFiniteInput));

        // 3. Canon-ABC ring-indexed step (incl. non-multiple-of-8 tail & multi-step wrap-around)
        for &d in &[37usize, 768, 1024] {
            let w4: Vec<f32> = (0..4 * d).map(|_| rng.next_f32() * 0.25).collect();
            let mut st_s = vec![0.0f32; 3 * d];
            let mut st_a = vec![0.0f32; 3 * d];
            let mut rh_s = 0usize;
            let mut rh_a = 0usize;
            for _ in 0..7 {
                let x0: Vec<f32> = (0..d).map(|_| rng.next_f32()).collect();
                let mut xs = x0.clone();
                let mut xa = x0.clone();
                sc.canon_conv1d_step_inplace(&mut xs, &w4, &mut st_s, &mut rh_s).unwrap();
                av.canon_conv1d_step_inplace(&mut xa, &w4, &mut st_a, &mut rh_a).unwrap();
                assert_eq!(rh_s, rh_a);
                let cd = xs.iter().zip(xa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(cd < 1e-5, "canon d={d} diff={cd}");
            }
        }

        // 4. RoPE (both hd=20 tail and hd=64 hoisted fast path), OGA (incl. extreme ±100), SkipV1
        for &(nq_t, hd_t) in &[(4usize, 20usize), (16usize, 64usize)] {
            let cos_h: Vec<f32> = (0..hd_t / 2).map(|i| ((i as f32) * 0.13).cos()).collect();
            let sin_h: Vec<f32> = (0..hd_t / 2).map(|i| ((i as f32) * 0.13).sin()).collect();
            let q0: Vec<f32> = (0..nq_t * hd_t).map(|_| rng.next_f32()).collect();
            let mut qs = q0.clone();
            let mut qa = q0.clone();
            sc.rope_inplace(&mut qs, nq_t, hd_t, &cos_h, &sin_h).unwrap();
            av.rope_inplace(&mut qa, nq_t, hd_t, &cos_h, &sin_h).unwrap();
            assert!(qs.iter().zip(qa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) < 1e-5);
        }

        let og_test: Vec<f32> = (0..133).map(|i| match i { 0 => 100.0, 1 => -100.0, _ => rng.next_f32() * 5.0 }).collect();
        let x_oga: Vec<f32> = (0..133).map(|_| rng.next_f32()).collect();
        let mut ogs = x_oga.clone();
        let mut oga = x_oga.clone();
        sc.oga_sigmoid_mul_inplace(&mut ogs, &og_test).unwrap();
        av.oga_sigmoid_mul_inplace(&mut oga, &og_test).unwrap();
        assert!(ogs.iter().zip(oga.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) < 1e-5);

        let v0: Vec<f32> = (0..4 * 21).map(|_| rng.next_f32()).collect();
        let v_in: Vec<f32> = (0..4 * 21).map(|_| rng.next_f32()).collect();
        let v_log = [-2.2f32, -0.5, 0.3, 1.1];
        let mut vs = v_in.clone();
        let mut va = v_in.clone();
        sc.skip_v1_blend_inplace(&mut vs, &v0, &v_log, 4, 21).unwrap();
        av.skip_v1_blend_inplace(&mut va, &v0, &v_log, 4, 21).unwrap();
        assert!(vs.iter().zip(va.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) < 1e-5);

        // 5. Block AttnRes reduction parity (varying m_done + partial, large m_done > 64)
        for &m_done in &[1usize, 5, 70] {
            let h = 259usize;
            let blocks: Vec<f32> = (0..m_done * h).map(|_| rng.next_f32()).collect();
            let inv_rms: Vec<f32> = (0..m_done).map(|m| {
                let sl = &blocks[m * h..(m + 1) * h];
                let s: f64 = sl.iter().map(|&v| (v as f64) * (v as f64)).sum();
                (1.0f64 / (s / (h as f64) + 1e-6).sqrt()) as f32
            }).collect();
            let partial: Vec<f32> = (0..h).map(|_| rng.next_f32()).collect();
            let q_eff: Vec<f32> = (0..h).map(|_| rng.next_f32() * 0.3).collect();
            let mut ls = vec![0.0f32; m_done + 1];
            let mut la = vec![0.0f32; m_done + 1];
            let mut os = vec![0.0f32; h];
            let mut oa = vec![0.0f32; h];
            sc.block_attn_res_reduce(&blocks, &inv_rms, m_done, Some(&partial), &q_eff, 1e-6, &mut ls, &mut os).unwrap();
            av.block_attn_res_reduce(&blocks, &inv_rms, m_done, Some(&partial), &q_eff, 1e-6, &mut la, &mut oa).unwrap();
            let diff = os.iter().zip(oa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "block_attn_res_reduce m={m_done} diff={diff}");
        }

        // 6. GQA FP16 KV decode & T=4 prefill attention across hd=64 (tiled Flash) and fallback shapes (G=12, hd=20)
        for &(nq_t, nkv_t, hd_t, stride_pad) in &[(16usize, 4usize, 64usize, 1usize), (12, 1, 20, 0)] {
            let cap = 260usize;
            let stride = cap + stride_pad;
            let k_f16: Vec<u16> = (0..nkv_t * stride * hd_t).map(|_| crate::format::f32_to_f16(rng.next_f32())).collect();
            let v_f16: Vec<u16> = (0..nkv_t * stride * hd_t).map(|_| crate::format::f32_to_f16(rng.next_f32())).collect();
            let q_vec: Vec<f32> = (0..nq_t * hd_t).map(|_| rng.next_f32()).collect();
            for &vlen in &[1usize, 7, 133, 258] {
                let mut scr_s = vec![0.0f32; nq_t * vlen];
                let mut scr_a = vec![0.0f32; nq_t * vlen];
                let mut aos = vec![0.0f32; nq_t * hd_t];
                let mut aoa = vec![0.0f32; nq_t * hd_t];
                sc.attn_decode_gqa_fp16_kv(&q_vec, &k_f16, &v_f16, stride, cap, vlen, nq_t, nkv_t, hd_t, 0.0, &mut scr_s, &mut aos).unwrap();
                av.attn_decode_gqa_fp16_kv(&q_vec, &k_f16, &v_f16, stride, cap, vlen, nq_t, nkv_t, hd_t, 0.0, &mut scr_a, &mut aoa).unwrap();
                let ad = aos.iter().zip(aoa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(ad < 1e-4, "attn_decode (nq={nq_t},nkv={nkv_t},hd={hd_t},vlen={vlen}) diff={ad}");
            }

            // T=4 prefill GQA parity
            let q4_vecs: [Vec<f32>; 4] = std::array::from_fn(|_| (0..nq_t * hd_t).map(|_| rng.next_f32()).collect());
            let q4_refs: [&[f32]; 4] = [&q4_vecs[0], &q4_vecs[1], &q4_vecs[2], &q4_vecs[3]];
            let mut o4s: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; nq_t * hd_t]);
            let mut o4a: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; nq_t * hd_t]);
            let mut sc4 = vec![0.0f32; nq_t * cap];
            {
                let [a, b, c, d] = &mut o4s;
                let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                sc.attn_prefill_t4_gqa_fp16_kv(q4_refs, &k_f16, &v_f16, stride, cap, false, 64, nq_t, nkv_t, hd_t, 0.0, &mut sc4, &mut refs).unwrap();
            }
            {
                let [a, b, c, d] = &mut o4a;
                let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                av.attn_prefill_t4_gqa_fp16_kv(q4_refs, &k_f16, &v_f16, stride, cap, false, 64, nq_t, nkv_t, hd_t, 0.0, &mut sc4, &mut refs).unwrap();
            }
            for t in 0..4 {
                let d4 = o4s[t].iter().zip(o4a[t].iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(d4 < 1e-4, "attn_prefill_t4 t={t} diff={d4}");
            }

            // Contract check: wrapped SWA (base_pos + 4 > capacity) and out-of-capacity Global MUST return Err
            for &bad_global in &[false, true] {
                for &bad_pos in &[cap - 2, cap] {
                    let [a, b, c, d] = &mut o4s;
                    let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                    assert_eq!(
                        sc.attn_prefill_t4_gqa_fp16_kv(q4_refs, &k_f16, &v_f16, stride, cap, bad_global, bad_pos, nq_t, nkv_t, hd_t, 0.0, &mut sc4, &mut refs),
                        Err(KernelError::InvalidDim)
                    );
                    let [a2, b2, c2, d2] = &mut o4a;
                    let mut refs2 = [a2.as_mut_slice(), b2.as_mut_slice(), c2.as_mut_slice(), d2.as_mut_slice()];
                    assert_eq!(
                        av.attn_prefill_t4_gqa_fp16_kv(q4_refs, &k_f16, &v_f16, stride, cap, bad_global, bad_pos, nq_t, nkv_t, hd_t, 0.0, &mut sc4, &mut refs2),
                        Err(KernelError::InvalidDim)
                    );
                }
            }

            // Global layer T=4 prefill MUST match 4 sequential attn_decode calls (<= 1e-5) on both backends
            let g_base = 64usize;
            {
                let [a, b, c, d] = &mut o4s;
                let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                sc.attn_prefill_t4_gqa_fp16_kv(q4_refs, &k_f16, &v_f16, stride, cap, true, g_base, nq_t, nkv_t, hd_t, 0.0, &mut sc4, &mut refs).unwrap();
            }
            {
                let [a, b, c, d] = &mut o4a;
                let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                av.attn_prefill_t4_gqa_fp16_kv(q4_refs, &k_f16, &v_f16, stride, cap, true, g_base, nq_t, nkv_t, hd_t, 0.0, &mut sc4, &mut refs).unwrap();
            }
            let mut dec_s = vec![0.0f32; nq_t * hd_t];
            let mut dec_a = vec![0.0f32; nq_t * hd_t];
            for t in 0..4 {
                let vlen = g_base + t + 1;
                sc.attn_decode_gqa_fp16_kv(q4_refs[t], &k_f16, &v_f16, stride, cap, vlen, nq_t, nkv_t, hd_t, 0.0, &mut sc4, &mut dec_s).unwrap();
                av.attn_decode_gqa_fp16_kv(q4_refs[t], &k_f16, &v_f16, stride, cap, vlen, nq_t, nkv_t, hd_t, 0.0, &mut sc4, &mut dec_a).unwrap();
                let ds = o4s[t].iter().zip(dec_s.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                let da = o4a[t].iter().zip(dec_a.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(ds <= 1e-5, "scalar global T4 vs decode t={t} diff={ds}");
                assert!(da <= 1e-5, "avx2 global T4 vs decode t={t} diff={da}");
            }
        }

        // 7. Dense SwiGLU fused tile & T=4 Arm7 m=8 GEMM (incl. non-32 O tail)
        for &(i_dim, h_dim) in &[(37usize, 64usize), (256usize, 128usize)] {
            let (wg_b, sg_b) = make_q2_arm10(i_dim, h_dim, &mut rng);
            let (wu_b, su_b, rstr) = make_q2_sparse(i_dim, h_dim, &mut rng);
            let wg = Q2Arm10View {
                out_dim: i_dim,
                in_dim: h_dim,
                out_pad: align_up(i_dim, 32).unwrap(),
                n_tiles: align_up(i_dim, 32).unwrap() / 32,
                k_bytes: h_dim / 4,
                weights: &wg_b,
                scales_f16_bytes: &sg_b,
            };
            let wu = Q2Arm10SparseRowView {
                out_dim: i_dim,
                in_dim: h_dim,
                row_stride: rstr,
                weights: &wu_b,
                scales_f16_bytes: &su_b,
            };
            let sub_w: Vec<f32> = (0..i_dim).map(|_| 0.8 + 0.3 * rng.next_f32().abs()).collect();
            let x: Vec<f32> = (0..h_dim).map(|_| rng.next_f32()).collect();
            let mut lut = LutBuf::<Arm10Grid>::new(h_dim);
            av.build_lut_arm10(&x, &mut lut).unwrap();
            let mut sw_s = vec![0.0f32; i_dim];
            let mut sw_a = vec![0.0f32; i_dim];
            sc.ffn_dense_swiglu(&wg, &wu, &x, &lut, &sub_w, 1e-6, &mut sw_s).unwrap();
            av.ffn_dense_swiglu(&wg, &wu, &x, &lut, &sub_w, 1e-6, &mut sw_a).unwrap();
            let swd = sw_s.iter().zip(sw_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(swd < 1e-4, "ffn_dense_swiglu ({i_dim},{h_dim}) diff={swd}");
            assert_eq!(av.ffn_dense_swiglu(&wg, &wu, &x, &lut, &sub_w, 0.0, &mut sw_a), Err(KernelError::InvalidEps));
        }

        // T=4 Arm7 m=8 parity
        let (wv_b, pv_b, sv_b) = make_q2_arm7_m8(64, 128, &mut rng);
        let wv = Q2Arm7M8View {
            out_dim: 64,
            in_dim: 128,
            out_pad: 64,
            n_tiles: 2,
            k_bytes: 32,
            k_groups: 16,
            weights: &wv_b,
            polarity_u32_bytes: &pv_b,
            scales_f16_bytes: &sv_b,
        };
        let l7: [LutBuf<Arm7Grid>; 4] = std::array::from_fn(|_| {
            let x: Vec<f32> = (0..128).map(|_| rng.next_f32()).collect();
            let mut lb = LutBuf::new(128);
            av.build_lut_arm7(&x, &mut lb).unwrap();
            lb
        });
        let l7_refs = [&l7[0], &l7[1], &l7[2], &l7[3]];
        let mut vo_s: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; 64]);
        let mut vo_a: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; 64]);
        {
            let [a, b, c, d] = &mut vo_s;
            let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
            sc.gemm_q2_arm7_m8_t4(&wv, l7_refs, &mut refs).unwrap();
        }
        {
            let [a, b, c, d] = &mut vo_a;
            let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
            av.gemm_q2_arm7_m8_t4(&wv, l7_refs, &mut refs).unwrap();
        }
        for t in 0..4 {
            let vd = vo_s[t].iter().zip(vo_a[t].iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(vd < 1e-4, "gemm_q2_arm7_m8_t4 t={t} diff={vd}");
        }
    }

    #[test]
    fn test_avx2_vs_scalar_g256_and_block256_fwht() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(808);
        let mut ws = KernelWorkspace::new(12800);

        // block_256 FWHT (incl. Granite I=12800 = 50 * H_256!)
        for &dim in &[512usize, 768, 1280, 4096, 12800] {
            let rad: Vec<f32> = (0..dim)
                .map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
                .collect();
            let x0: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
            let mut xs = x0.clone();
            let mut xa = x0.clone();
            sc.fwht_inplace(&mut xs, &rad, &mut ws).unwrap();
            av.fwht_inplace(&mut xa, &rad, &mut ws).unwrap();
            let max_diff = xs.iter().zip(xa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "FWHT dim={dim} mismatch: {max_diff}");
        }

        // Q2_ARM10_G256 GEMV + T4 GEMM (incl. non-32 O tail & multiple groups)
        for &(o, k) in &[(13usize, 256usize), (37, 512), (96, 1024)] {
            let n_tiles = align_up(o, 32).unwrap() / 32;
            let n_groups = k / 256;
            let (w_bytes, _) = make_q2_arm10(o, k, &mut rng);
            let mut s_bytes = vec![0u8; n_tiles * n_groups * 32 * 2];
            for idx in 0..(n_tiles * n_groups * 32) {
                let bits = f32_to_f16_bits(0.02 + 0.03 * rng.next_f32().abs());
                s_bytes[2 * idx..2 * idx + 2].copy_from_slice(&bits.to_le_bytes());
            }
            let view = Q2Arm10G256View {
                out_dim: o,
                in_dim: k,
                out_pad: n_tiles * 32,
                n_tiles,
                k_bytes: k / 4,
                n_groups,
                weights: &w_bytes,
                scales_f16_bytes: &s_bytes,
            };
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
            let mut lut = LutBuf::<Arm10Grid>::new(k);
            av.build_lut_arm10(&x, &mut lut).unwrap();
            let mut out_s = vec![0.0f32; o];
            let mut out_a = vec![0.0f32; o];
            sc.gemv_q2_arm10_g256(&view, &lut, &mut out_s).unwrap();
            av.gemv_q2_arm10_g256(&view, &lut, &mut out_a).unwrap();
            let max_diff = out_s.iter().zip(out_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "Q2_ARM10_G256 ({o},{k}) diff={max_diff}");

            let luts_v: [LutBuf<Arm10Grid>; 4] = std::array::from_fn(|_| {
                let xt: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
                let mut l = LutBuf::new(k);
                av.build_lut_arm10(&xt, &mut l).unwrap();
                l
            });
            let lrefs = [&luts_v[0], &luts_v[1], &luts_v[2], &luts_v[3]];
            let mut os: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; o]);
            let mut oa: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; o]);
            {
                let [a, b, c, d] = &mut os;
                let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                sc.gemm_q2_arm10_g256_t4(&view, lrefs, &mut refs, &mut ws).unwrap();
            }
            {
                let [a, b, c, d] = &mut oa;
                let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                av.gemm_q2_arm10_g256_t4(&view, lrefs, &mut refs, &mut ws).unwrap();
            }
            for t in 0..4 {
                let td = os[t].iter().zip(oa[t].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(td < 1e-4, "Q2_ARM10_G256 T4 ({o},{k}) t={t} diff={td}");
            }
        }

        // Q2_ARM7_M8_G256 GEMV + T4 GEMM
        for &(o, k) in &[(13usize, 256usize), (64, 512)] {
            let n_tiles = align_up(o, 32).unwrap() / 32;
            let n_groups = k / 256;
            let (w_bytes, pol_bytes, _) = make_q2_arm7_m8(o, k, &mut rng);
            let mut s_bytes = vec![0u8; n_tiles * n_groups * 32 * 2];
            for idx in 0..(n_tiles * n_groups * 32) {
                let bits = f32_to_f16_bits(0.02 + 0.03 * rng.next_f32().abs());
                s_bytes[2 * idx..2 * idx + 2].copy_from_slice(&bits.to_le_bytes());
            }
            let view = Q2Arm7M8G256View {
                out_dim: o,
                in_dim: k,
                out_pad: n_tiles * 32,
                n_tiles,
                k_bytes: k / 4,
                k_groups: k / 8,
                n_groups,
                weights: &w_bytes,
                polarity_u32_bytes: &pol_bytes,
                scales_f16_bytes: &s_bytes,
            };
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
            let mut lut = LutBuf::<Arm7Grid>::new(k);
            av.build_lut_arm7(&x, &mut lut).unwrap();
            let mut out_s = vec![0.0f32; o];
            let mut out_a = vec![0.0f32; o];
            sc.gemv_q2_arm7_m8_g256(&view, &lut, &mut out_s).unwrap();
            av.gemv_q2_arm7_m8_g256(&view, &lut, &mut out_a).unwrap();
            let max_diff = out_s.iter().zip(out_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "Q2_ARM7_M8_G256 ({o},{k}) diff={max_diff}");

            let l7: [LutBuf<Arm7Grid>; 4] = std::array::from_fn(|_| {
                let xt: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
                let mut l = LutBuf::new(k);
                av.build_lut_arm7(&xt, &mut l).unwrap();
                l
            });
            let l7_refs = [&l7[0], &l7[1], &l7[2], &l7[3]];
            let mut vo_s: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; o]);
            let mut vo_a: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; o]);
            {
                let [a, b, c, d] = &mut vo_s;
                let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                sc.gemm_q2_arm7_m8_g256_t4(&view, l7_refs, &mut refs).unwrap();
            }
            {
                let [a, b, c, d] = &mut vo_a;
                let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                av.gemm_q2_arm7_m8_g256_t4(&view, l7_refs, &mut refs).unwrap();
            }
            for t in 0..4 {
                let vd = vo_s[t].iter().zip(vo_a[t].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(vd < 1e-4, "Q2_ARM7_M8_G256 T4 ({o},{k}) t={t} diff={vd}");
            }
        }
    }

    #[test]
    fn test_avx2_vs_scalar_g256_superkernels_and_vnni() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(909);
        let mut ws = KernelWorkspace::new(4352);

        let make_a10_g256_bufs = |o: usize, k: usize, rng: &mut Rng| -> (Vec<u8>, Vec<u8>) {
            let n_tiles = align_up(o, 32).unwrap() / 32;
            let n_groups = k / 256;
            let (w_bytes, _) = make_q2_arm10(o, k, rng);
            let mut s_bytes = vec![0u8; n_tiles * n_groups * 32 * 2];
            for idx in 0..(n_tiles * n_groups * 32) {
                let bits = f32_to_f16_bits(0.02 + 0.03 * rng.next_f32().abs());
                s_bytes[2 * idx..2 * idx + 2].copy_from_slice(&bits.to_le_bytes());
            }
            (w_bytes, s_bytes)
        };
        fn mk_a10_view<'a>(o: usize, k: usize, w: &'a [u8], s: &'a [u8]) -> Q2Arm10G256View<'a> {
            let n_tiles = align_up(o, 32).unwrap() / 32;
            Q2Arm10G256View {
                out_dim: o,
                in_dim: k,
                out_pad: n_tiles * 32,
                n_tiles,
                k_bytes: k / 4,
                n_groups: k / 256,
                weights: w,
                scales_f16_bytes: s,
            }
        }

        // 1. K=4352 (17 groups, non-multiple of 8) L1d K-blocked GEMV
        for &o in &[37usize, 192] {
            let k = 4352usize;
            let (wb, sb) = make_a10_g256_bufs(o, k, &mut rng);
            let view = mk_a10_view(o, k, &wb, &sb);
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
            let mut lut = LutBuf::<Arm10Grid>::new(k);
            av.build_lut_arm10(&x, &mut lut).unwrap();
            let mut out_s = vec![0.0f32; o];
            let mut out_a = vec![0.0f32; o];
            sc.gemv_q2_arm10_g256(&view, &lut, &mut out_s).unwrap();
            av.gemv_q2_arm10_g256(&view, &lut, &mut out_a).unwrap();
            let d = out_s.iter().zip(out_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(d < 1e-4, "K=4352 g256 GEMV O={o} diff={d}");
        }

        // 2. Fused ffn_dense_swiglu_g256 (decode) at K=2304 (9 groups), O=37 & 160, SubLN None & Some
        for &o in &[37usize, 160] {
            let k = 2304usize;
            let (wg_b, sg_b) = make_a10_g256_bufs(o, k, &mut rng);
            let (wu_b, su_b) = make_a10_g256_bufs(o, k, &mut rng);
            let wg = mk_a10_view(o, k, &wg_b, &sg_b);
            let wu = mk_a10_view(o, k, &wu_b, &su_b);
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32() * 1.5).collect();
            let sub_w: Vec<f32> = (0..o).map(|_| 0.8 + 0.4 * rng.next_f32().abs()).collect();
            let mut lut = LutBuf::<Arm10Grid>::new(k);
            av.build_lut_arm10(&x, &mut lut).unwrap();

            for sub in [None, Some(sub_w.as_slice())] {
                let mut os = vec![0.0f32; o];
                let mut oa = vec![0.0f32; o];
                sc.ffn_dense_swiglu_g256(&wg, &wu, &lut, sub, 1e-6, &mut os).unwrap();
                av.ffn_dense_swiglu_g256(&wg, &wu, &lut, sub, 1e-6, &mut oa).unwrap();
                let d = os.iter().zip(oa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(d < 1e-4, "ffn_dense_swiglu_g256 O={o} subln={} diff={d}", sub.is_some());
            }
        }

        // 3. Fused ffn_dense_swiglu_g256_t4 (prefill) at K=768 (3 groups, non-multiple of 2), O=37 & 96
        for &o in &[37usize, 96] {
            let k = 768usize;
            let (wg_b, sg_b) = make_a10_g256_bufs(o, k, &mut rng);
            let (wu_b, su_b) = make_a10_g256_bufs(o, k, &mut rng);
            let wg = mk_a10_view(o, k, &wg_b, &sg_b);
            let wu = mk_a10_view(o, k, &wu_b, &su_b);
            let sub_w: Vec<f32> = (0..o).map(|_| 0.8 + 0.4 * rng.next_f32().abs()).collect();
            let luts_v: [LutBuf<Arm10Grid>; 4] = std::array::from_fn(|_| {
                let xt: Vec<f32> = (0..k).map(|_| rng.next_f32() * 1.5).collect();
                let mut l = LutBuf::new(k);
                av.build_lut_arm10(&xt, &mut l).unwrap();
                l
            });
            let lrefs = [&luts_v[0], &luts_v[1], &luts_v[2], &luts_v[3]];

            for sub in [None, Some(sub_w.as_slice())] {
                let mut os: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; o]);
                let mut oa: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; o]);
                {
                    let [a, b, c, d] = &mut os;
                    let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                    sc.ffn_dense_swiglu_g256_t4(&wg, &wu, lrefs, sub, 1e-6, &mut refs, &mut ws).unwrap();
                }
                {
                    let [a, b, c, d] = &mut oa;
                    let mut refs = [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice(), d.as_mut_slice()];
                    av.ffn_dense_swiglu_g256_t4(&wg, &wu, lrefs, sub, 1e-6, &mut refs, &mut ws).unwrap();
                }
                for t in 0..4 {
                    let td = os[t].iter().zip(oa[t].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(td < 1e-4, "ffn_dense_swiglu_g256_t4 O={o} subln={} t={t} diff={td}", sub.is_some());
                }
            }
        }

        // 4. Fused gemv_qkog_v_g256 at K=2304, O_qkog=160, O_v=37
        {
            let k = 2304usize;
            let o_qk = 160usize;
            let o_v = 37usize;
            let (wq_b, sq_b) = make_a10_g256_bufs(o_qk, k, &mut rng);
            let w_qk = mk_a10_view(o_qk, k, &wq_b, &sq_b);
            let nv_tiles = align_up(o_v, 32).unwrap() / 32;
            let n_groups = k / 256;
            let (wv_b, pv_b, _) = make_q2_arm7_m8(o_v, k, &mut rng);
            let mut sv_b = vec![0u8; nv_tiles * n_groups * 32 * 2];
            for idx in 0..(nv_tiles * n_groups * 32) {
                let bits = f32_to_f16_bits(0.02 + 0.03 * rng.next_f32().abs());
                sv_b[2 * idx..2 * idx + 2].copy_from_slice(&bits.to_le_bytes());
            }
            let w_v = Q2Arm7M8G256View {
                out_dim: o_v,
                in_dim: k,
                out_pad: nv_tiles * 32,
                n_tiles: nv_tiles,
                k_bytes: k / 4,
                k_groups: k / 8,
                n_groups,
                weights: &wv_b,
                polarity_u32_bytes: &pv_b,
                scales_f16_bytes: &sv_b,
            };
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
            let mut l10 = LutBuf::<Arm10Grid>::new(k);
            let mut l7 = LutBuf::<Arm7Grid>::new(k);
            av.build_lut_arm10(&x, &mut l10).unwrap();
            av.build_lut_arm7(&x, &mut l7).unwrap();
            let mut qs = vec![0.0f32; o_qk];
            let mut qa = vec![0.0f32; o_qk];
            let mut vs = vec![0.0f32; o_v];
            let mut va = vec![0.0f32; o_v];
            sc.gemv_qkog_v_g256(&w_qk, &l10, &mut qs, &w_v, &l7, &mut vs).unwrap();
            av.gemv_qkog_v_g256(&w_qk, &l10, &mut qa, &w_v, &l7, &mut va).unwrap();
            let dq = qs.iter().zip(qa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let dv = vs.iter().zip(va.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(dq < 1e-4 && dv < 1e-4, "gemv_qkog_v_g256 dq={dq} dv={dv}");
        }

        // 5. Q8_0 GEMV (AVX-VNNI / AVX-512 VNNI live) at O=1025, K=512 including w=-128 edge values!
        {
            let (o, k) = (1025usize, 512usize);
            let (mut q8_data, rstr) = make_q8_0(o, k, &mut rng);
            for &r in &[0usize, 1, o - 1] {
                for c in (0..k).step_by(3) {
                    q8_data[r * rstr + c] = (-128i8) as u8;
                }
            }
            let view = Q8_0View {
                out_dim: o,
                in_dim: k,
                n_blocks: k / 32,
                row_stride: rstr,
                data: &q8_data,
            };
            let x: Vec<f32> = (0..k).map(|i| if i % 5 == 0 { 3.5 } else { rng.next_f32() * 2.0 }).collect();
            let mut os = vec![0.0f32; o];
            let mut oa = vec![0.0f32; o];
            sc.gemv_q8_0(&view, &x, &mut os, &mut ws).unwrap();
            av.gemv_q8_0(&view, &x, &mut oa, &mut ws).unwrap();
            let d = os.iter().zip(oa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("[vnni-q8_0] backend={} O={o} K={k} max_diff={d:.2e}", av.name());
            assert!(d < 1e-4, "Q8_0 VNNI/AVX2 mismatch (incl. w=-128): {d}");
        }
    }

    #[test]
    fn test_phase4_q4_0_and_q6_k_parity() {
        let sc = &scalar::ScalarBackend;
        let av = select_backend();
        let mut rng = Rng(0x2026_1226_0004_u64);

        for &(o, k) in &[(65usize, 256usize), (301usize, 512usize), (35usize, 4096usize)] {
            let mut ws = KernelWorkspace::new(k);
            // Q4_0 buffer with zero block on row 0, block 0
            let n_blocks = k / 32;
            let half_k = k / 2;
            let rs4 = align_up(half_k + 2 * n_blocks, 64).unwrap();
            let mut d4 = vec![0u8; o * rs4];
            for r in 0..o {
                let row = &mut d4[r * rs4..(r + 1) * rs4];
                for b in 0..n_blocks {
                    if r == 0 && b == 0 {
                        row[..16].fill(0x88);
                        row[half_k..half_k + 2].copy_from_slice(&0u16.to_le_bytes());
                        continue;
                    }
                    for j in 0..16 {
                        let lo = (((rng.next_f32().abs() * 1000.0) as u32) % 15 + 1) as u8;
                        let hi = (((rng.next_f32().abs() * 1000.0) as u32) % 15 + 1) as u8;
                        row[b * 16 + j] = lo | (hi << 4);
                    }
                    let bits = f32_to_f16_bits(0.005 + 0.02 * rng.next_f32().abs());
                    row[half_k + 2 * b..half_k + 2 * b + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            let v4 = Q4_0View::from_raw(&d4, o, k, true).unwrap();

            // Q6_K buffer with zero super-block on row 0, super-block 0
            let n_super = k / 256;
            let off_qh = k / 2;
            let off_sc = (3 * k) / 4;
            let off_d = (13 * k) / 16;
            let rs6 = align_up(off_d + 2 * n_super, 64).unwrap();
            let mut d6 = vec![0u8; o * rs6];
            for r in 0..o {
                let row = &mut d6[r * rs6..(r + 1) * rs6];
                for i in 0..off_qh {
                    row[i] = (((rng.next_f32().abs() * 10000.0) as u32) & 0xFF) as u8;
                }
                for i in off_qh..off_sc {
                    row[i] = (((rng.next_f32().abs() * 10000.0) as u32) & 0xFF) as u8;
                }
                for i in off_sc..off_d {
                    let s = ((((rng.next_f32().abs() * 10000.0) as u32) % 255) as i32 - 127) as i8;
                    row[i] = s as u8;
                }
                for su in 0..n_super {
                    let bits = if r == 0 && su == 0 {
                        0u16
                    } else {
                        f32_to_f16_bits(0.0002 + 0.001 * rng.next_f32().abs())
                    };
                    row[off_d + 2 * su..off_d + 2 * su + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            let v6 = Q6KView::from_raw(&d6, o, k, true).unwrap();

            // Embed lookup parity
            for &tid in &[0usize, 1, o - 1] {
                let mut e4_s = vec![0.0f32; k];
                let mut e4_a = vec![0.0f32; k];
                sc.embed_lookup_q4_0(&v4, tid, &mut e4_s).unwrap();
                av.embed_lookup_q4_0(&v4, tid, &mut e4_a).unwrap();
                let d_e4 = e4_s.iter().zip(e4_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(d_e4 < 1e-6, "embed_lookup_q4_0 K={k} tid={tid} diff={d_e4}");

                let mut e6_s = vec![0.0f32; k];
                let mut e6_a = vec![0.0f32; k];
                sc.embed_lookup_q6_k(&v6, tid, &mut e6_s).unwrap();
                av.embed_lookup_q6_k(&v6, tid, &mut e6_a).unwrap();
                let d_e6 = e6_s.iter().zip(e6_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(d_e6 < 1e-6, "embed_lookup_q6_k K={k} tid={tid} diff={d_e6}");
            }

            // GEMV parity
            let mut x: Vec<f32> = (0..k).map(|_| rng.next_f32() * 1.5).collect();
            for v in &mut x[..32] {
                *v = 0.0; // zero activation block
            }
            let mut o4_s = vec![0.0f32; o];
            let mut o4_a = vec![0.0f32; o];
            sc.gemv_q4_0(&v4, &x, &mut o4_s, &mut ws).unwrap();
            av.gemv_q4_0(&v4, &x, &mut o4_a, &mut ws).unwrap();
            let d_g4 = o4_s.iter().zip(o4_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(d_g4 < 1e-4, "gemv_q4_0 O={o} K={k} diff={d_g4}");

            let mut o6_s = vec![0.0f32; o];
            let mut o6_a = vec![0.0f32; o];
            sc.gemv_q6_k(&v6, &x, &mut o6_s, &mut ws).unwrap();
            av.gemv_q6_k(&v6, &x, &mut o6_a, &mut ws).unwrap();
            let d_g6 = o6_s.iter().zip(o6_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(d_g6 < 1e-4, "gemv_q6_k O={o} K={k} diff={d_g6}");
        }
    }

    #[test]
    fn test_phase2_quantize_batch_q8_g256_parity_and_nonfinite() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        let mut rng = Rng::new(20261227);
        let m = 9usize;
        let k = 512usize;
        let ng = k / 256;
        let mut rows: Vec<Vec<f32>> = (0..m)
            .map(|_| (0..k).map(|_| rng.next_f32() * 2.0).collect())
            .collect();
        rows[3][256..].fill(0.0); // zero group edge case
        let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();

        let (mut qa_s, mut qs_s, mut qsum_s) = (vec![0i8; m * k], vec![0.0f32; m * ng], vec![0i32; m * ng]);
        let (mut qa_a, mut qs_a, mut qsum_a) = (vec![0i8; m * k], vec![0.0f32; m * ng], vec![0i32; m * ng]);
        sc.quantize_batch_q8_g256(&refs, &mut qa_s, &mut qs_s, &mut qsum_s).unwrap();
        av.quantize_batch_q8_g256(&refs, &mut qa_a, &mut qs_a, &mut qsum_a).unwrap();

        assert_eq!(qa_s, qa_a, "quantize_batch_q8_g256 int8 mismatch");
        assert_eq!(qsum_s, qsum_a, "quantize_batch_q8_g256 sum_a mismatch");
        for i in 0..m * ng {
            assert!((qs_s[i] - qs_a[i]).abs() < 1e-6, "scale mismatch at {i}");
        }
        assert_eq!(qs_a[3 * ng + 1], 0.0);
        assert_eq!(qsum_a[3 * ng + 1], 0);

        // Non-finite rejection on both NaN and Inf
        rows[5][13] = f32::NAN;
        let nan_refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        assert_eq!(sc.quantize_batch_q8_g256(&nan_refs, &mut qa_s, &mut qs_s, &mut qsum_s), Err(KernelError::NonFiniteInput));
        assert_eq!(av.quantize_batch_q8_g256(&nan_refs, &mut qa_a, &mut qs_a, &mut qsum_a), Err(KernelError::NonFiniteInput));

        rows[5][13] = f32::INFINITY;
        let inf_refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        assert_eq!(sc.quantize_batch_q8_g256(&inf_refs, &mut qa_s, &mut qs_s, &mut qsum_s), Err(KernelError::NonFiniteInput));
        assert_eq!(av.quantize_batch_q8_g256(&inf_refs, &mut qa_a, &mut qs_a, &mut qsum_a), Err(KernelError::NonFiniteInput));
    }

    #[test]
    fn test_phase2_avxvnni_batch_gemm_exact_parity() {
        let sc = scalar_backend();
        let Some(av) = avx2_backend() else {
            return;
        };
        if !av.supports_fast_prefill_gemm() {
            return;
        }
        let mut rng = Rng::new(777777);
        let (o, k) = (37usize, 512usize); // non-multiple-of-32 O + 2 g=256 groups
        let o_pad = align_up(o, 32).unwrap();
        let n_tiles = o_pad / 32;
        let k_bytes = k / 4;
        let k_groups = k / 8;
        let n_groups = k / 256;

        let mut w10 = vec![0u8; n_tiles * k_bytes * 32];
        for b in &mut w10 {
            *b = rng.next_u8();
        }
        let mut s10 = vec![0u8; n_tiles * n_groups * 64];
        for i in 0..n_tiles * n_groups * 32 {
            let bits = f32_to_f16_bits(0.01 + 0.05 * rng.next_f32().abs());
            s10[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
        }
        let v10 = Q2Arm10G256View {
            out_dim: o,
            in_dim: k,
            out_pad: o_pad,
            n_tiles,
            k_bytes,
            n_groups,
            weights: &w10,
            scales_f16_bytes: &s10,
        };

        let mut w7 = vec![0u8; n_tiles * k_bytes * 32];
        for b in &mut w7 {
            *b = rng.next_u8();
        }
        let mut p7 = vec![0u8; n_tiles * k_groups * 4];
        for i in 0..n_tiles * k_groups {
            p7[4 * i..4 * i + 4].copy_from_slice(&(rng.next_u64() as u32).to_le_bytes());
        }
        let v7 = Q2Arm7M8G256View {
            out_dim: o,
            in_dim: k,
            out_pad: o_pad,
            n_tiles,
            k_bytes,
            k_groups,
            n_groups,
            weights: &w7,
            polarity_u32_bytes: &p7,
            scales_f16_bytes: &s10,
        };

        for &m in &[1usize, 4, 7, 8, 16, 32] {
            let rows: Vec<Vec<f32>> = (0..m).map(|_| (0..k).map(|_| rng.next_f32() * 1.5).collect()).collect();
            let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
            let (mut a_i8, mut a_s, mut a_sum) = (vec![0i8; m * k], vec![0.0f32; m * n_groups], vec![0i32; m * n_groups]);
            av.quantize_batch_q8_g256(&refs, &mut a_i8, &mut a_s, &mut a_sum).unwrap();

            // Arm 10
            let mut o10_s: Vec<Vec<f32>> = (0..m).map(|_| vec![0.0f32; o]).collect();
            let mut o10_a: Vec<Vec<f32>> = (0..m).map(|_| vec![0.0f32; o]).collect();
            let mut s_refs: Vec<&mut [f32]> = o10_s.iter_mut().map(Vec::as_mut_slice).collect();
            let mut a_refs: Vec<&mut [f32]> = o10_a.iter_mut().map(Vec::as_mut_slice).collect();
            sc.gemm_q2_arm10_g256_batch(&v10, m, &a_i8, &a_s, &a_sum, &mut s_refs).unwrap();
            av.gemm_q2_arm10_g256_batch(&v10, m, &a_i8, &a_s, &a_sum, &mut a_refs).unwrap();
            let (mut dot, mut ns, mut na, mut maxd) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for mi in 0..m {
                for r in 0..o {
                    let (sv, avv) = (o10_s[mi][r], o10_a[mi][r]);
                    maxd = maxd.max((sv - avv).abs());
                    dot += (sv as f64) * (avv as f64);
                    ns += (sv as f64) * (sv as f64);
                    na += (avv as f64) * (avv as f64);
                }
            }
            let cos = dot / (ns.sqrt() * na.sqrt());
            assert!(maxd < 1e-3 && cos > 0.99999, "Arm10 batch M={m} maxd={maxd} cos={cos}");

            // Arm 7 m=8
            let mut o7_s: Vec<Vec<f32>> = (0..m).map(|_| vec![0.0f32; o]).collect();
            let mut o7_a: Vec<Vec<f32>> = (0..m).map(|_| vec![0.0f32; o]).collect();
            let mut s7_refs: Vec<&mut [f32]> = o7_s.iter_mut().map(Vec::as_mut_slice).collect();
            let mut a7_refs: Vec<&mut [f32]> = o7_a.iter_mut().map(Vec::as_mut_slice).collect();
            sc.gemm_q2_arm7_m8_g256_batch(&v7, m, &a_i8, &a_s, &a_sum, &mut s7_refs).unwrap();
            av.gemm_q2_arm7_m8_g256_batch(&v7, m, &a_i8, &a_s, &a_sum, &mut a7_refs).unwrap();
            let (mut dot, mut ns, mut na, mut maxd) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for mi in 0..m {
                for r in 0..o {
                    let (sv, avv) = (o7_s[mi][r], o7_a[mi][r]);
                    maxd = maxd.max((sv - avv).abs());
                    dot += (sv as f64) * (avv as f64);
                    ns += (sv as f64) * (sv as f64);
                    na += (avv as f64) * (avv as f64);
                }
            }
            let cos = dot / (ns.sqrt() * na.sqrt());
            assert!(maxd < 1e-3 && cos > 0.99999, "Arm7 batch M={m} maxd={maxd} cos={cos}");
        }
    }
}
