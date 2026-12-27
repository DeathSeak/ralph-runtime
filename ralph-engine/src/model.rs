//! Full `RalphForCausalLM` (`Ralph`) CPU inference runtime.
//!
//! Executes the `Ralph` architecture, matching the reference implementation in `modeling_ralph.py`:
//!   - Harmonic Macro-Block Alignment (`3:1` SWA-RoPE / Global-NoPE)
//!   - `Block AttnRes` depth-attention over completed macro-block summaries + active partial sum
//!   - `SkipV1` per-KV-head value residual from layer 0
//!   - `Canon-ABC` 4-tap causal depthwise convs with 3-step ring buffers
//!   - `QK-RMSNorm`, Qwen3.5 Elementwise `OGA`, Attention `SubLN`
//!   - `Ralph-SparseGLU` (`SubLN-ReGLU^2` with exact-zero `W_up` skip) & `SubLN-SwiGLU`
//!   - Micro-batched `T_blk = 4` prefill (`gemm_q2_arm10_t4`) + zero-alloc single-token decode
//!   - Deterministic `xorshift64*` sampler (greedy / top-k / top-p / repetition penalty)

use std::fmt;
use std::path::Path;

use rayon::prelude::*;

use crate::format::{
    FormatError, HeadWeightView, Q2Arm10G256View, Q2Arm10SparseRowView, Q2Arm10View,
    Q2Arm7M8G256View, Q2Arm7M8View, Q4_0View, Q6KView, Q8_0View, RalphFile, RalphMetadata,
    RalphOpenOptions, TensorDtype,
};
use crate::kernels::{
    inv_rms_f64, select_backend, Arm10Grid, Arm7Grid, KernelBackend, KernelError, KernelWorkspace,
    LutBuf,
};
use crate::kv_cache::{KvError, RalphKvCache};

#[derive(Debug)]
pub enum RuntimeError {
    Format(FormatError),
    Kernel(KernelError),
    Kv(KvError),
    TokenOutOfRange { token_id: u32, vocab_size: usize },
    ContextLengthExceeded { pos: usize, max_pos: usize },
    EmptyPrompt,
    UnsupportedConfig(String),
    WorkspaceMismatch(&'static str),
    InvalidSamplingParams(String),
    NonFiniteLogits,
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(e) => write!(f, "Format error: {e}"),
            Self::Kernel(e) => write!(f, "Kernel error: {e}"),
            Self::Kv(e) => write!(f, "KV cache error: {e}"),
            Self::TokenOutOfRange { token_id, vocab_size } => {
                write!(f, "Token id {token_id} out of range (vocab_size={vocab_size})")
            }
            Self::ContextLengthExceeded { pos, max_pos } => {
                write!(f, "Context length exceeded: pos={pos}, max_pos={max_pos}")
            }
            Self::EmptyPrompt => write!(f, "Prompt token list is empty"),
            Self::UnsupportedConfig(msg) => write!(f, "Unsupported model config: {msg}"),
            Self::WorkspaceMismatch(msg) => write!(f, "Workspace/KV cache mismatch: {msg}"),
            Self::InvalidSamplingParams(msg) => write!(f, "Invalid sampling parameters: {msg}"),
            Self::NonFiniteLogits => write!(f, "Non-finite (NaN/Inf) logits detected"),
        }
    }
}

fn try_alloc_f32(len: usize) -> Result<Vec<f32>, RuntimeError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        RuntimeError::Kv(KvError::AllocationFailed {
            requested_bytes: len.saturating_mul(std::mem::size_of::<f32>()),
        })
    })?;
    v.resize(len, 0.0f32);
    Ok(v)
}

fn fold_q_eff(w: &[f32], norm: &[f32]) -> Result<Vec<f32>, RuntimeError> {
    if w.len() != norm.len() {
        return Err(RuntimeError::UnsupportedConfig(
            "Block AttnRes weight and norm length mismatch".into(),
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(w.len()).map_err(|_| {
        RuntimeError::Kv(KvError::AllocationFailed {
            requested_bytes: w.len().saturating_mul(std::mem::size_of::<f32>()),
        })
    })?;
    for (&wv, &nv) in w.iter().zip(norm.iter()) {
        if !wv.is_finite() || !nv.is_finite() {
            return Err(RuntimeError::Kernel(KernelError::NonFiniteInput));
        }
        let prod = wv * nv;
        if !prod.is_finite() {
            return Err(RuntimeError::Kernel(KernelError::NonFiniteInput));
        }
        out.push(prod);
    }
    Ok(out)
}

impl std::error::Error for RuntimeError {}

impl From<FormatError> for RuntimeError {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}
impl From<KernelError> for RuntimeError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}
impl From<KvError> for RuntimeError {
    fn from(e: KvError) -> Self {
        Self::Kv(e)
    }
}

/// Pre-resolved zero-copy tensor slice handle (eliminates HashMap lookups on the decode hot path).
#[derive(Debug, Clone, Copy)]
struct TensorHandle {
    offset: usize,
    nbytes: usize,
    out_dim: usize,
    in_dim: usize,
    dtype: TensorDtype,
}

impl TensorHandle {
    fn resolve(file: &RalphFile, name: &str, expected_dtype: TensorDtype, o: usize, k: usize) -> Result<Self, RuntimeError> {
        let info = file.tensor_info(name)?;
        if info.dtype != expected_dtype {
            return Err(RuntimeError::Format(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: expected_dtype,
                actual: info.dtype,
            }));
        }
        if info.ndim != 2 || info.shape[0] != o || info.shape[1] != k {
            return Err(RuntimeError::Format(FormatError::InvalidShape {
                name: name.to_string(),
                msg: format!("expected [{o}, {k}], got {:?}", &info.shape[..info.ndim]),
            }));
        }
        Ok(Self {
            offset: info.offset,
            nbytes: info.nbytes,
            out_dim: o,
            in_dim: k,
            dtype: info.dtype,
        })
    }

    fn resolve_head(file: &RalphFile, name: &str, o: usize, k: usize) -> Result<Self, RuntimeError> {
        let info = file.tensor_info(name)?;
        if !matches!(info.dtype, TensorDtype::Q8_0 | TensorDtype::Q6K | TensorDtype::Q4_0) {
            return Err(RuntimeError::Format(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::Q8_0,
                actual: info.dtype,
            }));
        }
        if info.ndim != 2 || info.shape[0] != o || info.shape[1] != k {
            return Err(RuntimeError::Format(FormatError::InvalidShape {
                name: name.to_string(),
                msg: format!("expected [{o}, {k}], got {:?}", &info.shape[..info.ndim]),
            }));
        }
        Ok(Self {
            offset: info.offset,
            nbytes: info.nbytes,
            out_dim: o,
            in_dim: k,
            dtype: info.dtype,
        })
    }

    #[inline]
    fn as_q2_arm10<'a>(&self, file: &'a RalphFile) -> Result<Q2Arm10View<'a>, RuntimeError> {
        let raw = file.raw_tensor_slice(self.offset, self.nbytes)?;
        Ok(Q2Arm10View::from_raw(raw, self.out_dim, self.in_dim, false)?)
    }

    #[inline]
    fn as_q2_sparse<'a>(&self, file: &'a RalphFile) -> Result<Q2Arm10SparseRowView<'a>, RuntimeError> {
        let raw = file.raw_tensor_slice(self.offset, self.nbytes)?;
        Ok(Q2Arm10SparseRowView::from_raw(raw, self.out_dim, self.in_dim, false)?)
    }

    #[inline]
    fn as_q2_arm7<'a>(&self, file: &'a RalphFile) -> Result<Q2Arm7M8View<'a>, RuntimeError> {
        let raw = file.raw_tensor_slice(self.offset, self.nbytes)?;
        Ok(Q2Arm7M8View::from_raw(raw, self.out_dim, self.in_dim, false)?)
    }

    #[inline]
    fn as_q2_arm10_g256<'a>(&self, file: &'a RalphFile) -> Result<Q2Arm10G256View<'a>, RuntimeError> {
        let raw = file.raw_tensor_slice(self.offset, self.nbytes)?;
        Ok(Q2Arm10G256View::from_raw(raw, self.out_dim, self.in_dim, false)?)
    }

    #[inline]
    fn as_q2_arm7_g256<'a>(&self, file: &'a RalphFile) -> Result<Q2Arm7M8G256View<'a>, RuntimeError> {
        let raw = file.raw_tensor_slice(self.offset, self.nbytes)?;
        Ok(Q2Arm7M8G256View::from_raw(raw, self.out_dim, self.in_dim, false)?)
    }

    #[inline]
    fn as_head<'a>(&self, file: &'a RalphFile) -> Result<HeadWeightView<'a>, RuntimeError> {
        let raw = file.raw_tensor_slice(self.offset, self.nbytes)?;
        match self.dtype {
            TensorDtype::Q8_0 => Ok(HeadWeightView::Q8_0(Q8_0View::from_raw(raw, self.out_dim, self.in_dim, false)?)),
            TensorDtype::Q6K => Ok(HeadWeightView::Q6K(Q6KView::from_raw(raw, self.out_dim, self.in_dim, false)?)),
            TensorDtype::Q4_0 => Ok(HeadWeightView::Q4_0(Q4_0View::from_raw(raw, self.out_dim, self.in_dim, false)?)),
            other => Err(RuntimeError::Format(FormatError::DtypeMismatch {
                name: "head_weight".to_string(),
                expected: TensorDtype::Q8_0,
                actual: other,
            })),
        }
    }
}

#[inline]
fn embed_lookup_head(
    b: &dyn KernelBackend,
    w: &HeadWeightView<'_>,
    token_id: usize,
    out: &mut [f32],
) -> Result<(), KernelError> {
    match w {
        HeadWeightView::Q8_0(v) => b.embed_lookup_q8_0(v, token_id, out),
        HeadWeightView::Q6K(v) => b.embed_lookup_q6_k(v, token_id, out),
        HeadWeightView::Q4_0(v) => b.embed_lookup_q4_0(v, token_id, out),
    }
}

#[inline]
fn gemv_head(
    b: &dyn KernelBackend,
    w: &HeadWeightView<'_>,
    x: &[f32],
    out: &mut [f32],
    ws: &mut KernelWorkspace,
) -> Result<(), KernelError> {
    match w {
        HeadWeightView::Q8_0(v) => b.gemv_q8_0(v, x, out, ws),
        HeadWeightView::Q6K(v) => b.gemv_q6_k(v, x, out, ws),
        HeadWeightView::Q4_0(v) => b.gemv_q4_0(v, x, out, ws),
    }
}

/// Transpose `[D, 4]` row-major Canon weights into `[4, D]` unit-stride layout for AVX2 FMA.
fn transpose_canon_4(flat_d4: &[f32], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 4 * dim];
    for d in 0..dim {
        out[d] = flat_d4[4 * d];
        out[dim + d] = flat_d4[4 * d + 1];
        out[2 * dim + d] = flat_d4[4 * d + 2];
        out[3 * dim + d] = flat_d4[4 * d + 3];
    }
    out
}

struct LayerWeights {
    is_global: bool,
    is_block_boundary: bool,
    qkog: TensorHandle,
    v: TensorHandle,
    o: TensorHandle,
    gate: TensorHandle,
    up: TensorHandle,
    down: TensorHandle,
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    attn_sub_norm: Option<Vec<f32>>,
    mlp_sub_norm: Option<Vec<f32>>,
    v_res_logit: Option<Vec<f32>>,
    attn_q_eff: Option<Vec<f32>>,
    ffn_q_eff: Option<Vec<f32>>,
    canon_a_t: Option<Vec<f32>>,
    canon_b_q_t: Option<Vec<f32>>,
    canon_b_k_t: Option<Vec<f32>>,
    canon_b_v_t: Option<Vec<f32>>,
    canon_c_t: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ForwardStats {
    pub active_ffn_rows: usize,
    pub total_ffn_rows: usize,
}

impl ForwardStats {
    pub fn active_pct(&self) -> f64 {
        if self.total_ffn_rows == 0 {
            0.0
        } else {
            100.0 * (self.active_ffn_rows as f64) / (self.total_ffn_rows as f64)
        }
    }
}

/// Zero-allocation scratch workspace for single-token decode & `T_blk = 4` micro-batched prefill.
pub struct ModelWorkspace {
    h_dim: usize,
    vocab_size: usize,
    max_pos: usize,
    max_blocks: usize,
    num_layers: usize,
    blocks_flat: Vec<f32>,
    block_inv_rms: Vec<f32>,
    attnres_logits: Vec<f32>,
    partial: Vec<f32>,
    h_attn: Vec<f32>,
    h_ffn: Vec<f32>,
    xn: Vec<f32>,
    qkog: Vec<f32>,
    v: Vec<f32>,
    v0: Vec<f32>,
    attn_out: Vec<f32>,
    delta: Vec<f32>,
        // Remove unused ffn_up field now that g256 FFN is fused
    ffn_mid: Vec<f32>,
    attn_scores: Vec<f32>,
    pub logits: Vec<f32>,
    k_ws: KernelWorkspace,

    // T_blk = 4 prefill buffers (allocated once, reused across prompts)
    p4_blocks_flat: [Vec<f32>; 4],
    p4_block_inv_rms: [Vec<f32>; 4],
    p4_partial: [Vec<f32>; 4],
    p4_h: [Vec<f32>; 4],
    p4_xn: [Vec<f32>; 4],
    p4_qkog: [Vec<f32>; 4],
    p4_v: [Vec<f32>; 4],
    p4_v0: [Vec<f32>; 4],
    p4_attn_out: [Vec<f32>; 4],
    p4_delta: [Vec<f32>; 4],
    p4_ffn_mid: [Vec<f32>; 4],
    p4_luts: [LutBuf<Arm10Grid>; 4],
    p4_luts_a7: [LutBuf<Arm7Grid>; 4],

    // Lazy-allocated M <= 32 AVX-VNNI batch prefill scratch (0 bytes for decode-only callers).
    pb: Option<Box<BatchPrefillScratch>>,
}

const PB_MAX: usize = 32;

struct BatchPrefillScratch {
    h: Vec<f32>,
    xn: Vec<f32>,
    qkog: Vec<f32>,
    v: Vec<f32>,
    v0: Vec<f32>,
    attn: Vec<f32>,
    delta: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    ffn_mid: Vec<f32>,
    a_i8: Vec<i8>,
    a_s: Vec<f32>,
    a_sum: Vec<i32>,
}

impl BatchPrefillScratch {
    fn new(h: usize, i_dim: usize, q_dim: usize, kv_dim: usize, qkog_dim: usize) -> Result<Self, RuntimeError> {
        let max_k = h.max(q_dim).max(i_dim);
        let max_g = max_k / 256;
        let mut a_i8 = Vec::new();
        a_i8.try_reserve_exact(PB_MAX * max_k)
            .map_err(|_| RuntimeError::UnsupportedConfig("batch prefill a_i8 OOM".into()))?;
        a_i8.resize(PB_MAX * max_k, 0);
        let mut a_sum = Vec::new();
        a_sum
            .try_reserve_exact(PB_MAX * max_g)
            .map_err(|_| RuntimeError::UnsupportedConfig("batch prefill a_sum OOM".into()))?;
        a_sum.resize(PB_MAX * max_g, 0);
        Ok(Self {
            h: try_alloc_f32(PB_MAX * h)?,
            xn: try_alloc_f32(PB_MAX * h)?,
            qkog: try_alloc_f32(PB_MAX * qkog_dim)?,
            v: try_alloc_f32(PB_MAX * kv_dim)?,
            v0: try_alloc_f32(PB_MAX * kv_dim)?,
            attn: try_alloc_f32(PB_MAX * q_dim)?,
            delta: try_alloc_f32(PB_MAX * h)?,
            gate: try_alloc_f32(PB_MAX * i_dim)?,
            up: try_alloc_f32(PB_MAX * i_dim)?,
            ffn_mid: try_alloc_f32(PB_MAX * i_dim)?,
            a_i8,
            a_s: try_alloc_f32(PB_MAX * max_g)?,
            a_sum,
        })
    }
}

impl ModelWorkspace {
    pub fn new(meta: &RalphMetadata, max_pos: usize) -> Result<Self, RuntimeError> {
        let h = meta.hidden_size;
        let i_dim = meta.intermediate_size;
        if h == 0
            || i_dim == 0
            || meta.num_hidden_layers == 0
            || meta.global_attn_every == 0
            || max_pos == 0
        {
            return Err(RuntimeError::UnsupportedConfig(
                "invalid zero model dimension for workspace".into(),
            ));
        }
        let q = meta
            .num_attention_heads
            .checked_mul(meta.head_dim)
            .ok_or_else(|| RuntimeError::UnsupportedConfig("q_dim overflow".into()))?;
        let kv = meta
            .num_key_value_heads
            .checked_mul(meta.head_dim)
            .ok_or_else(|| RuntimeError::UnsupportedConfig("kv_dim overflow".into()))?;
        let qkog_dim = q
            .checked_add(kv)
            .and_then(|v| if meta.use_oga { v.checked_add(q) } else { Some(v) })
            .ok_or_else(|| RuntimeError::UnsupportedConfig("qkog_dim overflow".into()))?;
        let max_blocks = (meta.num_hidden_layers / meta.global_attn_every)
            .checked_add(2)
            .ok_or_else(|| RuntimeError::UnsupportedConfig("max_blocks overflow".into()))?;
        let blocks_flat_len = max_blocks
            .checked_mul(h)
            .ok_or_else(|| RuntimeError::UnsupportedConfig("blocks_flat size overflow".into()))?;
        let scores_len = meta
            .num_attention_heads
            .checked_mul(max_pos)
            .ok_or_else(|| RuntimeError::UnsupportedConfig("attn_scores size overflow".into()))?;
        let max_k = h.max(q).max(i_dim);

        Ok(Self {
            h_dim: h,
            vocab_size: meta.vocab_size,
            max_pos,
            max_blocks,
            num_layers: meta.num_hidden_layers,
            blocks_flat: try_alloc_f32(blocks_flat_len)?,
            block_inv_rms: try_alloc_f32(max_blocks)?,
            attnres_logits: try_alloc_f32(max_blocks)?,
            partial: try_alloc_f32(h)?,
            h_attn: try_alloc_f32(h)?,
            h_ffn: try_alloc_f32(h)?,
            xn: try_alloc_f32(h)?,
            qkog: try_alloc_f32(qkog_dim)?,
            v: try_alloc_f32(kv)?,
            v0: try_alloc_f32(kv)?,
            attn_out: try_alloc_f32(q)?,
            delta: try_alloc_f32(h)?,
            ffn_mid: try_alloc_f32(i_dim)?,
            attn_scores: try_alloc_f32(scores_len)?,
            logits: try_alloc_f32(meta.vocab_size)?,
            k_ws: KernelWorkspace::new(max_k),

            p4_blocks_flat: [
                try_alloc_f32(blocks_flat_len)?,
                try_alloc_f32(blocks_flat_len)?,
                try_alloc_f32(blocks_flat_len)?,
                try_alloc_f32(blocks_flat_len)?,
            ],
            p4_block_inv_rms: [
                try_alloc_f32(max_blocks)?,
                try_alloc_f32(max_blocks)?,
                try_alloc_f32(max_blocks)?,
                try_alloc_f32(max_blocks)?,
            ],
            p4_partial: [
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
            ],
            p4_h: [
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
            ],
            p4_xn: [
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
            ],
            p4_qkog: [
                try_alloc_f32(qkog_dim)?,
                try_alloc_f32(qkog_dim)?,
                try_alloc_f32(qkog_dim)?,
                try_alloc_f32(qkog_dim)?,
            ],
            p4_v: [
                try_alloc_f32(kv)?,
                try_alloc_f32(kv)?,
                try_alloc_f32(kv)?,
                try_alloc_f32(kv)?,
            ],
            p4_v0: [
                try_alloc_f32(kv)?,
                try_alloc_f32(kv)?,
                try_alloc_f32(kv)?,
                try_alloc_f32(kv)?,
            ],
            p4_attn_out: [
                try_alloc_f32(q)?,
                try_alloc_f32(q)?,
                try_alloc_f32(q)?,
                try_alloc_f32(q)?,
            ],
            p4_delta: [
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
                try_alloc_f32(h)?,
            ],
            p4_ffn_mid: [
                try_alloc_f32(i_dim)?,
                try_alloc_f32(i_dim)?,
                try_alloc_f32(i_dim)?,
                try_alloc_f32(i_dim)?,
            ],
            p4_luts: std::array::from_fn(|_| LutBuf::new(max_k)),
            p4_luts_a7: std::array::from_fn(|_| LutBuf::new(max_k)),
            pb: None,
        })
    }
}

/// Loaded `RalphForCausalLM` / Granite v2 model owning zero-copy `.ralph` weights and RoPE tables.
pub struct RalphModel {
    file: RalphFile,
    embed_tokens: TensorHandle,
    lm_head: Option<TensorHandle>,
    final_norm: Vec<f32>,
    final_q_eff: Option<Vec<f32>>,
    rad_h: Option<Vec<f32>>,
    rad_q: Option<Vec<f32>>,
    rad_i: Option<Vec<f32>>,
    layers: Vec<LayerWeights>,
    rope_cos: Vec<f32>, // [max_pos * (hd / 2)]
    rope_sin: Vec<f32>, // [max_pos * (hd / 2)]
    is_reglu2: bool,
    is_g256: bool,
    backend: &'static dyn KernelBackend,
}

impl RalphModel {
    pub fn open<P: AsRef<Path>>(path: P, opts: RalphOpenOptions) -> Result<Self, RuntimeError> {
        let file = RalphFile::open_with_options(path, opts)?;
        Self::from_file(file)
    }

    pub fn from_file(file: RalphFile) -> Result<Self, RuntimeError> {
        let meta = file.metadata.clone();
        if meta.ffn_type != "reglu2" && meta.ffn_type != "swiglu" {
            return Err(RuntimeError::UnsupportedConfig(format!(
                "unsupported ffn_type '{}' (expected 'reglu2' or 'swiglu')",
                meta.ffn_type
            )));
        }
        if !meta.tie_word_embeddings && meta.format_version < 2 {
            return Err(RuntimeError::UnsupportedConfig(
                "tie_word_embeddings=false requires .ralph v2".into(),
            ));
        }
        let is_g256 = meta.quant_group_size == 256;
        let q2_a10_dtype = if is_g256 {
            TensorDtype::Q2Arm10G256
        } else {
            TensorDtype::Q2Arm10
        };
        let q2_up_dtype = if is_g256 {
            TensorDtype::Q2Arm10G256
        } else {
            TensorDtype::Q2Arm10SparseRow
        };
        let q2_v_dtype = if is_g256 {
            TensorDtype::Q2Arm7M8G256
        } else {
            TensorDtype::Q2Arm7M8
        };
        if meta.global_attn_every == 0 || meta.max_position_embeddings == 0 {
            return Err(RuntimeError::UnsupportedConfig(
                "global_attn_every and max_position_embeddings must be > 0".into(),
            ));
        }
        if meta.quant_recipe != "hybrid_fullh_v_m8" {
            return Err(RuntimeError::UnsupportedConfig(format!(
                "unsupported quant_recipe '{}' (expected 'hybrid_fullh_v_m8')",
                meta.quant_recipe
            )));
        }
        if meta.head_dim == 0 || meta.head_dim % 2 != 0 {
            return Err(RuntimeError::UnsupportedConfig(format!(
                "head_dim={} must be even and > 0",
                meta.head_dim
            )));
        }
        let cs = meta.canon_sites.as_str();
        if !matches!(cs, "abc" | "ac" | "none" | "") {
            return Err(RuntimeError::UnsupportedConfig(format!(
                "unsupported canon_sites '{}' (expected 'abc', 'ac', or 'none')",
                meta.canon_sites
            )));
        }
        if cs != "none" && !cs.is_empty() && meta.canon_kernel_size != 4 {
            return Err(RuntimeError::UnsupportedConfig(format!(
                "canon_kernel_size={} unsupported (expected 4)",
                meta.canon_kernel_size
            )));
        }

        let h = meta.hidden_size;
        let i_dim = meta.intermediate_size;
        let v_size = meta.vocab_size;
        let nq = meta.num_attention_heads;
        let nkv = meta.num_key_value_heads;
        let hd = meta.head_dim;
        let q = nq
            .checked_mul(hd)
            .ok_or_else(|| RuntimeError::UnsupportedConfig("q_dim overflow".into()))?;
        let kv = nkv
            .checked_mul(hd)
            .ok_or_else(|| RuntimeError::UnsupportedConfig("kv_dim overflow".into()))?;
        let qkog_dim = q
            .checked_add(kv)
            .and_then(|v| if meta.use_oga { v.checked_add(q) } else { Some(v) })
            .ok_or_else(|| RuntimeError::UnsupportedConfig("qkog_dim overflow".into()))?;
        let _ = h.checked_mul(4).ok_or_else(|| RuntimeError::UnsupportedConfig("canon_a size overflow".into()))?;
        let _ = q.checked_mul(4).ok_or_else(|| RuntimeError::UnsupportedConfig("canon_b_q size overflow".into()))?;
        let _ = kv.checked_mul(4).ok_or_else(|| RuntimeError::UnsupportedConfig("canon_b_kv size overflow".into()))?;

        let embed_tokens = TensorHandle::resolve_head(&file, "embed_tokens", v_size, h)?;
        let lm_head = if meta.tie_word_embeddings {
            None
        } else {
            Some(TensorHandle::resolve_head(&file, "lm_head", v_size, h)?)
        };
        let final_norm = file.get_f32_vec("final_norm", h)?;
        let final_q_eff = if meta.use_block_attnres {
            let w = file.get_f32_vec("final_attnres_w", h)?;
            let n = file.get_f32_vec("final_attnres_norm", h)?;
            Some(fold_q_eff(&w, &n)?)
        } else {
            None
        };

        let (rad_h, rad_q, rad_i) = if meta.use_fullh {
            let rh = file.get_f32_vec("fullh_rad_h", h)?;
            let rq = if q != h {
                if file.tensor_info("fullh_rad_q").is_err() {
                    return Err(RuntimeError::UnsupportedConfig(
                        "use_fullh=true with q_dim != hidden_size requires 'fullh_rad_q'".into(),
                    ));
                }
                file.get_f32_vec("fullh_rad_q", q)?
            } else {
                rh.clone()
            };
            let ri = file.get_f32_vec("fullh_rad_i", i_dim)?;
            (Some(rh), Some(rq), Some(ri))
        } else {
            (None, None, None)
        };

        let has_a = cs == "abc" || cs == "ac";
        let has_b = cs == "abc";
        let has_c = cs == "abc" || cs == "ac";

        let mut layers = Vec::with_capacity(meta.num_hidden_layers);
        for li in 0..meta.num_hidden_layers {
            let pfx = format!("l{li:02}");
            let is_global = ((li + 1) % meta.global_attn_every) == 0;
            layers.push(LayerWeights {
                is_global,
                is_block_boundary: is_global,
                qkog: TensorHandle::resolve(&file, &format!("{pfx}.attn.qkog"), q2_a10_dtype, qkog_dim, h)?,
                v: TensorHandle::resolve(&file, &format!("{pfx}.attn.v"), q2_v_dtype, kv, h)?,
                o: TensorHandle::resolve(&file, &format!("{pfx}.attn.o"), q2_a10_dtype, h, q)?,
                gate: TensorHandle::resolve(&file, &format!("{pfx}.mlp.gate"), q2_a10_dtype, i_dim, h)?,
                up: TensorHandle::resolve(&file, &format!("{pfx}.mlp.up"), q2_up_dtype, i_dim, h)?,
                down: TensorHandle::resolve(&file, &format!("{pfx}.mlp.down"), q2_a10_dtype, h, i_dim)?,
                input_layernorm: file.get_f32_vec(&format!("{pfx}.input_layernorm"), h)?,
                post_attention_layernorm: file.get_f32_vec(&format!("{pfx}.post_attention_layernorm"), h)?,
                q_norm: if meta.use_qk_norm {
                    Some(file.get_f32_vec(&format!("{pfx}.attn.q_norm"), hd)?)
                } else {
                    None
                },
                k_norm: if meta.use_qk_norm {
                    Some(file.get_f32_vec(&format!("{pfx}.attn.k_norm"), hd)?)
                } else {
                    None
                },
                attn_sub_norm: if meta.use_sub_norm {
                    Some(file.get_f32_vec(&format!("{pfx}.attn.sub_norm"), q)?)
                } else {
                    None
                },
                mlp_sub_norm: if meta.use_sub_norm {
                    Some(file.get_f32_vec(&format!("{pfx}.mlp.sub_norm"), i_dim)?)
                } else {
                    None
                },
                v_res_logit: if meta.use_value_residual {
                    Some(file.get_f32_vec(&format!("{pfx}.attn.v_res_logit"), nkv)?)
                } else {
                    None
                },
                attn_q_eff: if meta.use_block_attnres {
                    let w = file.get_f32_vec(&format!("{pfx}.attn_attnres_w"), h)?;
                    let n = file.get_f32_vec(&format!("{pfx}.attn_attnres_norm"), h)?;
                    Some(fold_q_eff(&w, &n)?)
                } else {
                    None
                },
                ffn_q_eff: if meta.use_block_attnres {
                    let w = file.get_f32_vec(&format!("{pfx}.ffn_attnres_w"), h)?;
                    let n = file.get_f32_vec(&format!("{pfx}.ffn_attnres_norm"), h)?;
                    Some(fold_q_eff(&w, &n)?)
                } else {
                    None
                },
                canon_a_t: if has_a {
                    Some(transpose_canon_4(&file.get_f32_vec_shaped(&format!("{pfx}.canon_a"), &[h, 4])?, h))
                } else {
                    None
                },
                canon_b_q_t: if has_b {
                    Some(transpose_canon_4(&file.get_f32_vec_shaped(&format!("{pfx}.canon_b_q"), &[q, 4])?, q))
                } else {
                    None
                },
                canon_b_k_t: if has_b {
                    Some(transpose_canon_4(&file.get_f32_vec_shaped(&format!("{pfx}.canon_b_k"), &[kv, 4])?, kv))
                } else {
                    None
                },
                canon_b_v_t: if has_b {
                    Some(transpose_canon_4(&file.get_f32_vec_shaped(&format!("{pfx}.canon_b_v"), &[kv, 4])?, kv))
                } else {
                    None
                },
                canon_c_t: if has_c {
                    Some(transpose_canon_4(&file.get_f32_vec_shaped(&format!("{pfx}.canon_c"), &[h, 4])?, h))
                } else {
                    None
                },
            });
        }

        // Precompute RoPE cos/sin table [max_pos, hd/2] in f64 matching modeling_ralph.py
        let half = hd / 2;
        let max_pos = meta.max_position_embeddings;
        let rope_elems = max_pos
            .checked_mul(half)
            .ok_or_else(|| RuntimeError::UnsupportedConfig("RoPE table size overflow".into()))?;
        let theta = meta.rope_theta as f64;
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / (hd as f64)))
            .collect();
        let mut rope_cos = try_alloc_f32(rope_elems)?;
        let mut rope_sin = try_alloc_f32(rope_elems)?;
        for pos in 0..max_pos {
            let pf = pos as f64;
            let row = pos * half;
            for i in 0..half {
                let ang = pf * inv_freq[i];
                rope_cos[row + i] = ang.cos() as f32;
                rope_sin[row + i] = ang.sin() as f32;
            }
        }

        Ok(Self {
            file,
            embed_tokens,
            lm_head,
            final_norm,
            final_q_eff,
            rad_h,
            rad_q,
            rad_i,
            layers,
            rope_cos,
            rope_sin,
            is_reglu2: meta.ffn_type == "reglu2",
            is_g256,
            backend: select_backend(),
        })
    }

    pub fn metadata(&self) -> &RalphMetadata {
        &self.file.metadata
    }

    pub fn file_size(&self) -> usize {
        self.file.file_size()
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    pub fn new_kv_cache(&self, max_pos_override: Option<usize>) -> Result<RalphKvCache, RuntimeError> {
        let meta = &self.file.metadata;
        let eff_override = max_pos_override.or_else(|| {
            if meta.model_type == "granite" {
                Some(meta.max_position_embeddings.min(4096))
            } else {
                None
            }
        });
        Ok(RalphKvCache::new(meta, eff_override)?)
    }

    pub fn new_workspace(&self, kv: &RalphKvCache) -> Result<ModelWorkspace, RuntimeError> {
        let meta = &self.file.metadata;
        let exp_q = meta.num_attention_heads * meta.head_dim;
        let exp_kv = meta.num_key_value_heads * meta.head_dim;
        if kv.layers().len() != self.layers.len() || kv.dims() != (meta.hidden_size, exp_q, exp_kv) {
            return Err(RuntimeError::WorkspaceMismatch(
                "kv cache belongs to a different model geometry",
            ));
        }
        ModelWorkspace::new(meta, kv.max_pos)
    }

    fn validate_kv_ws(&self, kv: &RalphKvCache, ws: &ModelWorkspace) -> Result<(), RuntimeError> {
        let meta = &self.file.metadata;
        if meta.global_attn_every == 0 {
            return Err(RuntimeError::UnsupportedConfig(
                "global_attn_every must be > 0".into(),
            ));
        }
        let exp_q = meta.num_attention_heads * meta.head_dim;
        let exp_kv = meta.num_key_value_heads * meta.head_dim;
        let exp_qkog = exp_q + exp_kv + if meta.use_oga { exp_q } else { 0 };
        if kv.max_pos == 0 || kv.max_pos > meta.max_position_embeddings {
            return Err(RuntimeError::WorkspaceMismatch(
                "kv cache max_pos exceeds model max_position_embeddings",
            ));
        }
        let need_a = meta.canon_sites == "abc" || meta.canon_sites == "ac";
        let need_b = meta.canon_sites == "abc";
        let need_c = need_a;
        if kv.layers().len() != self.layers.len()
            || kv.dims() != (meta.hidden_size, exp_q, exp_kv)
            || kv.global_attn_every != meta.global_attn_every
            || kv.has_canon_a() != need_a
            || kv.has_canon_b() != need_b
            || kv.has_canon_c() != need_c
        {
            return Err(RuntimeError::WorkspaceMismatch(
                "kv cache dimensions, canon sites, or layer count do not match model",
            ));
        }
        for (lkv, lw) in kv.layers().iter().zip(self.layers.iter()) {
            let min_cap = if lw.is_global {
                kv.max_pos
            } else {
                meta.swa_window_size.min(kv.max_pos)
            };
            if lkv.is_global() != lw.is_global
                || lkv.nkv() != meta.num_key_value_heads
                || lkv.hd() != meta.head_dim
                || lkv.capacity() < min_cap
            {
                return Err(RuntimeError::WorkspaceMismatch(
                    "kv cache layer head geometry or SWA/global capacity does not match model",
                ));
            }
        }
        let need_blocks = (self.layers.len() / meta.global_attn_every) + 2;
        if ws.h_dim != meta.hidden_size
            || ws.vocab_size != meta.vocab_size
            || ws.num_layers != self.layers.len()
            || ws.max_pos < kv.max_pos
            || ws.logits.len() != meta.vocab_size
            || ws.attn_scores.len() < meta.num_attention_heads * kv.max_pos
            || ws.ffn_mid.len() < meta.intermediate_size
            || ws.qkog.len() < exp_qkog
            || ws.max_blocks < need_blocks
            || ws.blocks_flat.len() < need_blocks * meta.hidden_size
            || ws.p4_h.iter().any(|b| b.len() < meta.hidden_size)
            || ws.p4_ffn_mid.iter().any(|b| b.len() < meta.intermediate_size)
            || ws.p4_qkog.iter().any(|b| b.len() < exp_qkog)
        {
            return Err(RuntimeError::WorkspaceMismatch(
                "workspace dimensions, block capacity, or max_pos do not match model/kv",
            ));
        }
        Ok(())
    }

    /// Single-token forward pass (zero heap allocations). Writes `ws.logits` when `compute_logits=true`.
    /// On any mid-pass error after KV/Canon mutation begins, resets `kv` to prevent half-written state.
    pub fn forward_token(
        &self,
        token_id: u32,
        kv: &mut RalphKvCache,
        ws: &mut ModelWorkspace,
        compute_logits: bool,
    ) -> Result<ForwardStats, RuntimeError> {
        self.validate_kv_ws(kv, ws)?;
        let meta = &self.file.metadata;
        let v_size = meta.vocab_size;
        if (token_id as usize) >= v_size {
            return Err(RuntimeError::TokenOutOfRange {
                token_id,
                vocab_size: v_size,
            });
        }
        let pos = kv.seq_len;
        if pos >= kv.max_pos {
            return Err(RuntimeError::ContextLengthExceeded {
                pos,
                max_pos: kv.max_pos,
            });
        }

        let b = self.backend;
        let h = meta.hidden_size;
        let nq = meta.num_attention_heads;
        let nkv = meta.num_key_value_heads;
        let hd = meta.head_dim;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let half = hd / 2;
        let eps = meta.rms_norm_eps;
        let cos_h = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin_h = &self.rope_sin[pos * half..(pos + 1) * half];

        // 1. Embedding lookup (Q8_0 / Q6_K / Q4_0) + optional µP embedding_multiplier
        let emb_view = self.embed_tokens.as_head(&self.file)?;
        embed_lookup_head(b, &emb_view, token_id as usize, &mut ws.blocks_flat[..h])?;
        if meta.embedding_multiplier != 1.0 {
            let em = meta.embedding_multiplier;
            for v in &mut ws.blocks_flat[..h] {
                *v *= em;
            }
        }
        if meta.use_block_attnres {
            ws.block_inv_rms[0] = inv_rms_f64(&ws.blocks_flat[..h], eps)?;
        }

        let res = (|| -> Result<ForwardStats, RuntimeError> {
            let mut n_blocks_done = 1usize;
            let mut has_partial = false;
            let mut stats = ForwardStats::default();

            // 2. Decoder layers 0..L
            for (li, lw) in self.layers.iter().enumerate() {
                // 2.1 Block AttnRes (or standard residual)
                if meta.use_block_attnres {
                    b.block_attn_res_reduce(
                        &ws.blocks_flat,
                        &ws.block_inv_rms,
                        n_blocks_done,
                        if has_partial { Some(&ws.partial) } else { None },
                        lw.attn_q_eff.as_deref().unwrap(),
                        eps,
                        &mut ws.attnres_logits,
                        &mut ws.h_attn,
                    )?;
                } else if has_partial {
                    ws.h_attn.copy_from_slice(&ws.partial);
                } else {
                    let prev_off = (n_blocks_done - 1) * h;
                    ws.h_attn.copy_from_slice(&ws.blocks_flat[prev_off..prev_off + h]);
                }

                // 2.2 Canon-A
                if let Some(w_ca) = &lw.canon_a_t {
                    let (st, head) = kv.canon_a_mut(li)?;
                    b.canon_conv1d_step_inplace(&mut ws.h_attn, w_ca, st, head)?;
                }

                // 2.3 input_layernorm + optional Full-Hadamard(H) + QKOG & V projections
                b.rmsnorm(&ws.h_attn, &lw.input_layernorm, eps, &mut ws.xn)?;
                if let Some(rh) = &self.rad_h {
                    b.fwht_inplace(&mut ws.xn, rh, &mut ws.k_ws)?;
                }
                b.build_lut_arm10(&ws.xn, &mut ws.k_ws.lut_a10)?;
                b.build_lut_arm7(&ws.xn, &mut ws.k_ws.lut_a7)?;

                if self.is_g256 {
                    let w_qkog = lw.qkog.as_q2_arm10_g256(&self.file)?;
                    let w_v = lw.v.as_q2_arm7_g256(&self.file)?;
                    b.gemv_qkog_v_g256(
                        &w_qkog,
                        &ws.k_ws.lut_a10,
                        &mut ws.qkog,
                        &w_v,
                        &ws.k_ws.lut_a7,
                        &mut ws.v,
                    )?;
                } else {
                    let w_qkog = lw.qkog.as_q2_arm10(&self.file)?;
                    let w_v = lw.v.as_q2_arm7(&self.file)?;
                    b.gemv_q2_arm10(&w_qkog, &ws.k_ws.lut_a10, &mut ws.qkog)?;
                    b.gemv_q2_arm7_m8(&w_v, &ws.k_ws.lut_a7, &mut ws.v)?;
                }

                let (q_slice, rest_kog) = ws.qkog.split_at_mut(q_dim);
                let (k_slice, og_slice) = rest_kog.split_at_mut(kv_dim);

                // 2.4 Canon-B (Q, K, V only — NOT og)
                if let Some(wbq) = &lw.canon_b_q_t {
                    let (st_q, hd_q) = kv.canon_b_q_mut(li)?;
                    b.canon_conv1d_step_inplace(q_slice, wbq, st_q, hd_q)?;
                    let (st_k, hd_k) = kv.canon_b_k_mut(li)?;
                    b.canon_conv1d_step_inplace(k_slice, lw.canon_b_k_t.as_deref().unwrap(), st_k, hd_k)?;
                    let (st_v, hd_v) = kv.canon_b_v_mut(li)?;
                    b.canon_conv1d_step_inplace(&mut ws.v, lw.canon_b_v_t.as_deref().unwrap(), st_v, hd_v)?;
                }

                // 2.5 Per-head QK-RMSNorm (optional on v2 Granite)
                if let Some(qn) = &lw.q_norm {
                    for head in 0..nq {
                        b.rmsnorm_inplace(&mut q_slice[head * hd..(head + 1) * hd], qn, eps)?;
                    }
                }
                if let Some(kn) = &lw.k_norm {
                    for kh in 0..nkv {
                        b.rmsnorm_inplace(&mut k_slice[kh * hd..(kh + 1) * hd], kn, eps)?;
                    }
                }

                // 2.6 SkipV1 Value Residual
                if meta.use_value_residual {
                    if li == 0 {
                        ws.v0.copy_from_slice(&ws.v);
                    } else {
                        b.skip_v1_blend_inplace(
                            &mut ws.v,
                            &ws.v0,
                            lw.v_res_logit.as_deref().unwrap(),
                            nkv,
                            hd,
                        )?;
                    }
                }

                // 2.7 RoPE (SWA layers, plus global layers when use_rope_on_global=true)
                if !lw.is_global || meta.use_rope_on_global {
                    b.rope_inplace(q_slice, nq, hd, cos_h, sin_h)?;
                    b.rope_inplace(k_slice, nkv, hd, cos_h, sin_h)?;
                }

                // 2.8 FP16 Circular SWA / Global KV cache write & GQA Attention
                kv.write_kv(li, pos, k_slice, &ws.v)?;
                let valid_len = kv.valid_len_checked(li, pos)?;
                let lkv = &kv.layers()[li];
                b.attn_decode_gqa_fp16_kv(
                    q_slice,
                    lkv.k(),
                    lkv.v(),
                    lkv.head_stride_slots(),
                    lkv.capacity(),
                    valid_len,
                    nq,
                    nkv,
                    hd,
                    meta.attention_multiplier,
                    &mut ws.attn_scores,
                    &mut ws.attn_out,
                )?;

                // 2.9 Elementwise OGA + Attention SubLN + FWHT(Q) + o_proj
                if meta.use_oga {
                    b.oga_sigmoid_mul_inplace(&mut ws.attn_out, &og_slice[..q_dim])?;
                }
                if let Some(asn) = &lw.attn_sub_norm {
                    b.rmsnorm_inplace(&mut ws.attn_out, asn, eps)?;
                }
                if let Some(rq) = &self.rad_q {
                    b.fwht_inplace(&mut ws.attn_out, rq, &mut ws.k_ws)?;
                }
                b.build_lut_arm10(&ws.attn_out, &mut ws.k_ws.lut_a10)?;
                if self.is_g256 {
                    let w_o = lw.o.as_q2_arm10_g256(&self.file)?;
                    b.gemv_q2_arm10_g256(&w_o, &ws.k_ws.lut_a10, &mut ws.delta)?;
                } else {
                    let w_o = lw.o.as_q2_arm10(&self.file)?;
                    b.gemv_q2_arm10(&w_o, &ws.k_ws.lut_a10, &mut ws.delta)?;
                }
                if meta.residual_multiplier != 1.0 {
                    let rm = meta.residual_multiplier;
                    for v in &mut ws.delta {
                        *v *= rm;
                    }
                }

                // 2.10 Residual / Block AttnRes update before FFN
                if meta.use_block_attnres {
                    if !has_partial {
                        ws.partial.copy_from_slice(&ws.delta);
                        has_partial = true;
                    } else {
                        for j in 0..h {
                            ws.partial[j] += ws.delta[j];
                        }
                    }
                    b.block_attn_res_reduce(
                        &ws.blocks_flat,
                        &ws.block_inv_rms,
                        n_blocks_done,
                        Some(&ws.partial),
                        lw.ffn_q_eff.as_deref().unwrap(),
                        eps,
                        &mut ws.attnres_logits,
                        &mut ws.h_ffn,
                    )?;
                } else {
                    for j in 0..h {
                        ws.partial[j] = ws.h_attn[j] + ws.delta[j];
                    }
                    has_partial = true;
                    ws.h_ffn.copy_from_slice(&ws.partial);
                }

                // 2.11 Canon-C + post_attention_layernorm + FWHT(H) + FFN + FWHT(I) + down_proj
                if let Some(w_cc) = &lw.canon_c_t {
                    let (st, head) = kv.canon_c_mut(li)?;
                    b.canon_conv1d_step_inplace(&mut ws.h_ffn, w_cc, st, head)?;
                }
                b.rmsnorm(&ws.h_ffn, &lw.post_attention_layernorm, eps, &mut ws.xn)?;
                if let Some(rh) = &self.rad_h {
                    b.fwht_inplace(&mut ws.xn, rh, &mut ws.k_ws)?;
                }
                b.build_lut_arm10(&ws.xn, &mut ws.k_ws.lut_a10)?;
                if self.is_g256 {
                    let w_gate = lw.gate.as_q2_arm10_g256(&self.file)?;
                    let w_up = lw.up.as_q2_arm10_g256(&self.file)?;
                    b.ffn_dense_swiglu_g256(
                        &w_gate,
                        &w_up,
                        &ws.k_ws.lut_a10,
                        lw.mlp_sub_norm.as_deref(),
                        eps,
                        &mut ws.ffn_mid,
                    )?;
                    stats.active_ffn_rows += meta.intermediate_size;
                    stats.total_ffn_rows += meta.intermediate_size;
                } else {
                    let w_gate = lw.gate.as_q2_arm10(&self.file)?;
                    let w_up = lw.up.as_q2_sparse(&self.file)?;
                    if self.is_reglu2 {
                        let act = b.ffn_sparse_reglu2(
                            &w_gate,
                            &w_up,
                            &ws.xn,
                            &ws.k_ws.lut_a10,
                            lw.mlp_sub_norm.as_deref().unwrap(),
                            eps,
                            &mut ws.ffn_mid,
                        )?;
                        stats.active_ffn_rows += act;
                        stats.total_ffn_rows += meta.intermediate_size;
                    } else {
                        b.ffn_dense_swiglu(
                            &w_gate,
                            &w_up,
                            &ws.xn,
                            &ws.k_ws.lut_a10,
                            lw.mlp_sub_norm.as_deref().unwrap(),
                            eps,
                            &mut ws.ffn_mid,
                        )?;
                        stats.active_ffn_rows += meta.intermediate_size;
                        stats.total_ffn_rows += meta.intermediate_size;
                    }
                }

                if let Some(ri) = &self.rad_i {
                    b.fwht_inplace(&mut ws.ffn_mid, ri, &mut ws.k_ws)?;
                }
                b.build_lut_arm10(&ws.ffn_mid, &mut ws.k_ws.lut_a10)?;
                if self.is_g256 {
                    let w_down = lw.down.as_q2_arm10_g256(&self.file)?;
                    b.gemv_q2_arm10_g256(&w_down, &ws.k_ws.lut_a10, &mut ws.delta)?;
                } else {
                    let w_down = lw.down.as_q2_arm10(&self.file)?;
                    b.gemv_q2_arm10(&w_down, &ws.k_ws.lut_a10, &mut ws.delta)?;
                }
                if meta.residual_multiplier != 1.0 {
                    let rm = meta.residual_multiplier;
                    for v in &mut ws.delta {
                        *v *= rm;
                    }
                }

                // 2.12 Residual / Block AttnRes update after FFN
                if meta.use_block_attnres {
                    for j in 0..h {
                        ws.partial[j] += ws.delta[j];
                    }
                    if lw.is_block_boundary {
                        let dst = &mut ws.blocks_flat[n_blocks_done * h..(n_blocks_done + 1) * h];
                        dst.copy_from_slice(&ws.partial);
                        ws.block_inv_rms[n_blocks_done] = inv_rms_f64(dst, eps)?;
                        n_blocks_done += 1;
                        has_partial = false;
                    }
                } else {
                    for j in 0..h {
                        ws.partial[j] = ws.h_ffn[j] + ws.delta[j];
                    }
                    has_partial = true;
                }
            }

            kv.seq_len += 1;

            // 3. Final Block AttnRes + final_norm + tied Q8_0 lm_head
            if compute_logits {
                if meta.use_block_attnres {
                    b.block_attn_res_reduce(
                        &ws.blocks_flat,
                        &ws.block_inv_rms,
                        n_blocks_done,
                        if has_partial { Some(&ws.partial) } else { None },
                        self.final_q_eff.as_deref().unwrap(),
                        eps,
                        &mut ws.attnres_logits,
                        &mut ws.h_attn,
                    )?;
                } else if has_partial {
                    ws.h_attn.copy_from_slice(&ws.partial);
                } else {
                    let prev_off = (n_blocks_done - 1) * h;
                    ws.h_attn.copy_from_slice(&ws.blocks_flat[prev_off..prev_off + h]);
                }
                b.rmsnorm(&ws.h_attn, &self.final_norm, eps, &mut ws.xn)?;
                let head_view = if let Some(lh) = &self.lm_head {
                    lh.as_head(&self.file)?
                } else {
                    emb_view
                };
                gemv_head(b, &head_view, &ws.xn, &mut ws.logits, &mut ws.k_ws)?;
                if meta.logits_scaling != 1.0 {
                    let inv_ls = 1.0f32 / meta.logits_scaling;
                    for v in &mut ws.logits {
                        *v *= inv_ls;
                    }
                }
            }

            Ok(stats)
        })();
        if let Err(e) = res {
            kv.reset();
            return Err(e);
        }
        res
    }

    /// Micro-batched `T_blk = 4` prefill for a chunk of 4 tokens (`gemm_q2_arm10_t4` + `gemm_q2_arm7_m8_t4` + `T=4` GQA).
    fn prefill_chunk4(
        &self,
        toks: [u32; 4],
        kv: &mut RalphKvCache,
        ws: &mut ModelWorkspace,
        compute_last_logits: bool,
    ) -> Result<ForwardStats, RuntimeError> {
        let meta = &self.file.metadata;
        let v_size = meta.vocab_size;
        for &tok in &toks {
            if (tok as usize) >= v_size {
                return Err(RuntimeError::TokenOutOfRange {
                    token_id: tok,
                    vocab_size: v_size,
                });
            }
        }
        let base_pos = kv.seq_len;
        if base_pos.checked_add(4).map_or(true, |end| end > kv.max_pos) {
            return Err(RuntimeError::ContextLengthExceeded {
                pos: base_pos.saturating_add(3),
                max_pos: kv.max_pos,
            });
        }

        let b = self.backend;
        let h = meta.hidden_size;
        let nq = meta.num_attention_heads;
        let nkv = meta.num_key_value_heads;
        let hd = meta.head_dim;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let half = hd / 2;
        let eps = meta.rms_norm_eps;

        let emb_view = self.embed_tokens.as_head(&self.file)?;
        for t in 0..4 {
            embed_lookup_head(b, &emb_view, toks[t] as usize, &mut ws.p4_blocks_flat[t][..h])?;
            if meta.embedding_multiplier != 1.0 {
                let em = meta.embedding_multiplier;
                for v in &mut ws.p4_blocks_flat[t][..h] {
                    *v *= em;
                }
            }
            if meta.use_block_attnres {
                ws.p4_block_inv_rms[t][0] = inv_rms_f64(&ws.p4_blocks_flat[t][..h], eps)?;
            }
        }

        let res = (|| -> Result<ForwardStats, RuntimeError> {
            let mut n_blocks_done = 1usize;
            let mut has_partial = false;
            let mut stats = ForwardStats::default();

            for (li, lw) in self.layers.iter().enumerate() {
                // 1. Block AttnRes + Canon-A (sequential t=0..4) + input_layernorm + FWHT + Arm10/Arm7 LUTs
                let fwht_no_ws_h = h.is_power_of_two()
                    || (h >= 256 && h % 256 == 0 && !matches!(h, 768 | 1536 | 3072));
                if !meta.use_block_attnres && lw.canon_a_t.is_none() && fwht_no_ws_h && self.is_g256 {
                    let prev_off = (n_blocks_done - 1) * h;
                    let [h0, h1, h2, h3] = &mut ws.p4_h;
                    let [bf0, bf1, bf2, bf3] = &ws.p4_blocks_flat;
                    let [p0, p1, p2, p3] = &ws.p4_partial;
                    let [x0, x1, x2, x3] = &mut ws.p4_xn;
                    let [l0, l1, l2, l3] = &mut ws.p4_luts;
                    let [l70, l71, l72, l73] = &mut ws.p4_luts_a7;
                    let items = [
                        (h0, bf0, p0, x0, l0, l70),
                        (h1, bf1, p1, x1, l1, l71),
                        (h2, bf2, p2, x2, l2, l72),
                        (h3, bf3, p3, x3, l3, l73),
                    ];
                    let rad_h_ref = self.rad_h.as_deref();
                    let norm_w = &lw.input_layernorm;
                    let mut errs: [Option<RuntimeError>; 4] = [None, None, None, None];
                    rayon::scope(|s| {
                        for ((ht, bft, pt, xnt, lt, l7t), err_slot) in items.into_iter().zip(errs.iter_mut()) {
                            s.spawn(move |_| {
                                if has_partial {
                                    ht.copy_from_slice(pt);
                                } else {
                                    ht.copy_from_slice(&bft[prev_off..prev_off + h]);
                                }
                                let r = (|| -> Result<(), RuntimeError> {
                                    b.rmsnorm(ht, norm_w, eps, xnt)?;
                                    if let Some(rh) = rad_h_ref {
                                        let mut empty_ws = KernelWorkspace::new(0);
                                        b.fwht_inplace(xnt, rh, &mut empty_ws)?;
                                    }
                                    b.build_lut_arm10(xnt, lt)?;
                                    b.build_lut_arm7(xnt, l7t)?;
                                    Ok(())
                                })();
                                if let Err(e) = r {
                                    *err_slot = Some(e);
                                }
                            });
                        }
                    });
                    if let Some(e) = errs.into_iter().flatten().next() {
                        return Err(e);
                    }
                } else {
                    for t in 0..4 {
                        if meta.use_block_attnres {
                            b.block_attn_res_reduce(
                                &ws.p4_blocks_flat[t],
                                &ws.p4_block_inv_rms[t],
                                n_blocks_done,
                                if has_partial { Some(&ws.p4_partial[t]) } else { None },
                                lw.attn_q_eff.as_deref().unwrap(),
                                eps,
                                &mut ws.attnres_logits,
                                &mut ws.p4_h[t],
                            )?;
                        } else if has_partial {
                            ws.p4_h[t].copy_from_slice(&ws.p4_partial[t]);
                        } else {
                            let prev_off = (n_blocks_done - 1) * h;
                            ws.p4_h[t].copy_from_slice(&ws.p4_blocks_flat[t][prev_off..prev_off + h]);
                        }
                        if let Some(w_ca) = &lw.canon_a_t {
                            let (st, head) = kv.canon_a_mut(li)?;
                            b.canon_conv1d_step_inplace(&mut ws.p4_h[t], w_ca, st, head)?;
                        }
                        b.rmsnorm(&ws.p4_h[t], &lw.input_layernorm, eps, &mut ws.p4_xn[t])?;
                        if let Some(rh) = &self.rad_h {
                            b.fwht_inplace(&mut ws.p4_xn[t], rh, &mut ws.k_ws)?;
                        }
                        b.build_lut_arm10(&ws.p4_xn[t], &mut ws.p4_luts[t])?;
                        b.build_lut_arm7(&ws.p4_xn[t], &mut ws.p4_luts_a7[t])?;
                    }
                }

                // 2. Micro-batched QKOG (Arm10) & V (Arm7 m=8) GEMMs (1 weight sweep for 4 tokens!)
                if self.is_g256 {
                    let w_qkog = lw.qkog.as_q2_arm10_g256(&self.file)?;
                    {
                        let [o0, o1, o2, o3] = &mut ws.p4_qkog;
                        let mut outs = [o0.as_mut_slice(), o1.as_mut_slice(), o2.as_mut_slice(), o3.as_mut_slice()];
                        let lrefs = [&ws.p4_luts[0], &ws.p4_luts[1], &ws.p4_luts[2], &ws.p4_luts[3]];
                        b.gemm_q2_arm10_g256_t4(&w_qkog, lrefs, &mut outs, &mut ws.k_ws)?;
                    }
                    let w_v = lw.v.as_q2_arm7_g256(&self.file)?;
                    {
                        let [v0, v1, v2, v3] = &mut ws.p4_v;
                        let mut outs = [v0.as_mut_slice(), v1.as_mut_slice(), v2.as_mut_slice(), v3.as_mut_slice()];
                        let l7refs = [&ws.p4_luts_a7[0], &ws.p4_luts_a7[1], &ws.p4_luts_a7[2], &ws.p4_luts_a7[3]];
                        b.gemm_q2_arm7_m8_g256_t4(&w_v, l7refs, &mut outs)?;
                    }
                } else {
                    let w_qkog = lw.qkog.as_q2_arm10(&self.file)?;
                    {
                        let [o0, o1, o2, o3] = &mut ws.p4_qkog;
                        let mut outs = [o0.as_mut_slice(), o1.as_mut_slice(), o2.as_mut_slice(), o3.as_mut_slice()];
                        let lrefs = [&ws.p4_luts[0], &ws.p4_luts[1], &ws.p4_luts[2], &ws.p4_luts[3]];
                        b.gemm_q2_arm10_t4(&w_qkog, lrefs, &mut outs, &mut ws.k_ws)?;
                    }
                    let w_v = lw.v.as_q2_arm7(&self.file)?;
                    {
                        let [v0, v1, v2, v3] = &mut ws.p4_v;
                        let mut outs = [v0.as_mut_slice(), v1.as_mut_slice(), v2.as_mut_slice(), v3.as_mut_slice()];
                        let l7refs = [&ws.p4_luts_a7[0], &ws.p4_luts_a7[1], &ws.p4_luts_a7[2], &ws.p4_luts_a7[3]];
                        b.gemm_q2_arm7_m8_t4(&w_v, l7refs, &mut outs)?;
                    }
                }

                // 3. Per-token Canon-B -> QK-Norm -> SkipV1 -> RoPE -> KV write (+ interleaved decode on wrapped SWA)
                let (l_is_global, l_cap) = {
                    let lkv = &kv.layers()[li];
                    (lkv.is_global(), lkv.capacity())
                };
                let can_t4_attn = l_is_global || base_pos + 4 <= l_cap;

                for t in 0..4 {
                    let pos = base_pos + t;
                    let cos_h = &self.rope_cos[pos * half..(pos + 1) * half];
                    let sin_h = &self.rope_sin[pos * half..(pos + 1) * half];

                    let (q_slice, rest_kog) = ws.p4_qkog[t].split_at_mut(q_dim);
                    let (k_slice, _og_slice) = rest_kog.split_at_mut(kv_dim);

                    if let Some(wbq) = &lw.canon_b_q_t {
                        let (st_q, hd_q) = kv.canon_b_q_mut(li)?;
                        b.canon_conv1d_step_inplace(q_slice, wbq, st_q, hd_q)?;
                        let (st_k, hd_k) = kv.canon_b_k_mut(li)?;
                        b.canon_conv1d_step_inplace(k_slice, lw.canon_b_k_t.as_deref().unwrap(), st_k, hd_k)?;
                        let (st_v, hd_v) = kv.canon_b_v_mut(li)?;
                        b.canon_conv1d_step_inplace(&mut ws.p4_v[t], lw.canon_b_v_t.as_deref().unwrap(), st_v, hd_v)?;
                    }
                    if let Some(qn) = &lw.q_norm {
                        for head in 0..nq {
                            b.rmsnorm_inplace(&mut q_slice[head * hd..(head + 1) * hd], qn, eps)?;
                        }
                    }
                    if let Some(kn) = &lw.k_norm {
                        for kh in 0..nkv {
                            b.rmsnorm_inplace(&mut k_slice[kh * hd..(kh + 1) * hd], kn, eps)?;
                        }
                    }
                    if meta.use_value_residual {
                        if li == 0 {
                            ws.p4_v0[t].copy_from_slice(&ws.p4_v[t]);
                        } else {
                            b.skip_v1_blend_inplace(
                                &mut ws.p4_v[t],
                                &ws.p4_v0[t],
                                lw.v_res_logit.as_deref().unwrap(),
                                nkv,
                                hd,
                            )?;
                        }
                    }
                    if !lw.is_global || meta.use_rope_on_global {
                        b.rope_inplace(q_slice, nq, hd, cos_h, sin_h)?;
                        b.rope_inplace(k_slice, nkv, hd, cos_h, sin_h)?;
                    }
                    kv.write_kv(li, pos, k_slice, &ws.p4_v[t])?;
                    if !can_t4_attn {
                        let valid_len = kv.valid_len_checked(li, pos)?;
                        let lkv = &kv.layers()[li];
                        b.attn_decode_gqa_fp16_kv(
                            q_slice,
                            lkv.k(),
                            lkv.v(),
                            lkv.head_stride_slots(),
                            lkv.capacity(),
                            valid_len,
                            nq,
                            nkv,
                            hd,
                            meta.attention_multiplier,
                            &mut ws.attn_scores,
                            &mut ws.p4_attn_out[t],
                        )?;
                    }
                }

                if can_t4_attn {
                    let lkv = &kv.layers()[li];
                    let [qk0, qk1, qk2, qk3] = &ws.p4_qkog;
                    let q4 = [&qk0[..q_dim], &qk1[..q_dim], &qk2[..q_dim], &qk3[..q_dim]];
                    let [ao0, ao1, ao2, ao3] = &mut ws.p4_attn_out;
                    let mut out4 = [
                        ao0.as_mut_slice(),
                        ao1.as_mut_slice(),
                        ao2.as_mut_slice(),
                        ao3.as_mut_slice(),
                    ];
                    b.attn_prefill_t4_gqa_fp16_kv(
                        q4,
                        lkv.k(),
                        lkv.v(),
                        lkv.head_stride_slots(),
                        lkv.capacity(),
                        lkv.is_global(),
                        base_pos,
                        nq,
                        nkv,
                        hd,
                        meta.attention_multiplier,
                        &mut ws.attn_scores,
                        &mut out4,
                    )?;
                }

                for t in 0..4 {
                    if meta.use_oga {
                        let og_slice = &ws.p4_qkog[t][q_dim + kv_dim..];
                        b.oga_sigmoid_mul_inplace(&mut ws.p4_attn_out[t], &og_slice[..q_dim])?;
                    }
                    if let Some(asn) = &lw.attn_sub_norm {
                        b.rmsnorm_inplace(&mut ws.p4_attn_out[t], asn, eps)?;
                    }
                    if let Some(rq) = &self.rad_q {
                        b.fwht_inplace(&mut ws.p4_attn_out[t], rq, &mut ws.k_ws)?;
                    }
                    b.build_lut_arm10(&ws.p4_attn_out[t], &mut ws.p4_luts[t])?;
                }

                // 4. Micro-batched o_proj GEMM (1 weight sweep for 4 tokens!)
                if self.is_g256 {
                    let w_o = lw.o.as_q2_arm10_g256(&self.file)?;
                    let [o0, o1, o2, o3] = &mut ws.p4_delta;
                    let mut outs = [o0.as_mut_slice(), o1.as_mut_slice(), o2.as_mut_slice(), o3.as_mut_slice()];
                    let lrefs = [&ws.p4_luts[0], &ws.p4_luts[1], &ws.p4_luts[2], &ws.p4_luts[3]];
                    b.gemm_q2_arm10_g256_t4(&w_o, lrefs, &mut outs, &mut ws.k_ws)?;
                } else {
                    let w_o = lw.o.as_q2_arm10(&self.file)?;
                    let [o0, o1, o2, o3] = &mut ws.p4_delta;
                    let mut outs = [o0.as_mut_slice(), o1.as_mut_slice(), o2.as_mut_slice(), o3.as_mut_slice()];
                    let lrefs = [&ws.p4_luts[0], &ws.p4_luts[1], &ws.p4_luts[2], &ws.p4_luts[3]];
                    b.gemm_q2_arm10_t4(&w_o, lrefs, &mut outs, &mut ws.k_ws)?;
                }

                // 5. Residual + Block AttnRes + Canon-C + post_norm + FWHT(H) + Sparse/Dense FFN + FWHT(I) + LUT
                if self.is_g256 {
                    if !meta.use_block_attnres && lw.canon_c_t.is_none() && fwht_no_ws_h {
                        let rm = meta.residual_multiplier;
                        let [d0, d1, d2, d3] = &mut ws.p4_delta;
                        let [p0, p1, p2, p3] = &mut ws.p4_partial;
                        let [h0, h1, h2, h3] = &mut ws.p4_h;
                        let [x0, x1, x2, x3] = &mut ws.p4_xn;
                        let [l0, l1, l2, l3] = &mut ws.p4_luts;
                        let items = [
                            (d0, p0, h0, x0, l0),
                            (d1, p1, h1, x1, l1),
                            (d2, p2, h2, x2, l2),
                            (d3, p3, h3, x3, l3),
                        ];
                        let rad_h_ref = self.rad_h.as_deref();
                        let norm_w = &lw.post_attention_layernorm;
                        let mut errs: [Option<RuntimeError>; 4] = [None, None, None, None];
                        rayon::scope(|s| {
                            for ((dt, pt, ht, xnt, lt), err_slot) in items.into_iter().zip(errs.iter_mut()) {
                                s.spawn(move |_| {
                                    if rm != 1.0 {
                                        for v in dt.iter_mut() {
                                            *v *= rm;
                                        }
                                    }
                                    for j in 0..h {
                                        pt[j] = ht[j] + dt[j];
                                    }
                                    ht.copy_from_slice(pt);
                                    let r = (|| -> Result<(), RuntimeError> {
                                        b.rmsnorm(ht, norm_w, eps, xnt)?;
                                        if let Some(rh) = rad_h_ref {
                                            let mut empty_ws = KernelWorkspace::new(0);
                                            b.fwht_inplace(xnt, rh, &mut empty_ws)?;
                                        }
                                        b.build_lut_arm10(xnt, lt)?;
                                        Ok(())
                                    })();
                                    if let Err(e) = r {
                                        *err_slot = Some(e);
                                    }
                                });
                            }
                        });
                        if let Some(e) = errs.into_iter().flatten().next() {
                            return Err(e);
                        }
                    } else {
                        for t in 0..4 {
                            if meta.residual_multiplier != 1.0 {
                                let rm = meta.residual_multiplier;
                                for v in &mut ws.p4_delta[t] {
                                    *v *= rm;
                                }
                            }
                            if meta.use_block_attnres {
                                if !has_partial {
                                    ws.p4_partial[t].copy_from_slice(&ws.p4_delta[t]);
                                } else {
                                    for j in 0..h {
                                        ws.p4_partial[t][j] += ws.p4_delta[t][j];
                                    }
                                }
                                b.block_attn_res_reduce(
                                    &ws.p4_blocks_flat[t],
                                    &ws.p4_block_inv_rms[t],
                                    n_blocks_done,
                                    Some(&ws.p4_partial[t]),
                                    lw.ffn_q_eff.as_deref().unwrap(),
                                    eps,
                                    &mut ws.attnres_logits,
                                    &mut ws.p4_h[t],
                                )?;
                            } else {
                                for j in 0..h {
                                    ws.p4_partial[t][j] = ws.p4_h[t][j] + ws.p4_delta[t][j];
                                }
                                ws.p4_h[t].copy_from_slice(&ws.p4_partial[t]);
                            }
                            if let Some(w_cc) = &lw.canon_c_t {
                                let (st, head) = kv.canon_c_mut(li)?;
                                b.canon_conv1d_step_inplace(&mut ws.p4_h[t], w_cc, st, head)?;
                            }
                            b.rmsnorm(&ws.p4_h[t], &lw.post_attention_layernorm, eps, &mut ws.p4_xn[t])?;
                            if let Some(rh) = &self.rad_h {
                                b.fwht_inplace(&mut ws.p4_xn[t], rh, &mut ws.k_ws)?;
                            }
                            b.build_lut_arm10(&ws.p4_xn[t], &mut ws.p4_luts[t])?;
                        }
                    }
                    let w_gate = lw.gate.as_q2_arm10_g256(&self.file)?;
                    let w_up = lw.up.as_q2_arm10_g256(&self.file)?;
                    {
                        let [o0, o1, o2, o3] = &mut ws.p4_ffn_mid;
                        let mut outs = [o0.as_mut_slice(), o1.as_mut_slice(), o2.as_mut_slice(), o3.as_mut_slice()];
                        let lrefs = [&ws.p4_luts[0], &ws.p4_luts[1], &ws.p4_luts[2], &ws.p4_luts[3]];
                        b.ffn_dense_swiglu_g256_t4(
                            &w_gate,
                            &w_up,
                            lrefs,
                            lw.mlp_sub_norm.as_deref(),
                            eps,
                            &mut outs,
                            &mut ws.k_ws,
                        )?;
                    }
                    let i_dim = meta.intermediate_size;
                    stats.active_ffn_rows += 4 * i_dim;
                    stats.total_ffn_rows += 4 * i_dim;
                    let fwht_no_ws_i = i_dim.is_power_of_two()
                        || (i_dim >= 256 && i_dim % 256 == 0 && !matches!(i_dim, 768 | 1536 | 3072));
                    if fwht_no_ws_i {
                        // Run block_256 FWHT outside rayon::scope (already parallelized for D >= 4096).
                        if let Some(ri) = &self.rad_i {
                            for t in 0..4 {
                                b.fwht_inplace(&mut ws.p4_ffn_mid[t], ri, &mut ws.k_ws)?;
                            }
                        }
                        let [m0, m1, m2, m3] = &ws.p4_ffn_mid;
                        let [l0, l1, l2, l3] = &mut ws.p4_luts;
                        let mut errs: [Option<RuntimeError>; 4] = [None, None, None, None];
                        rayon::scope(|s| {
                            for ((mt, lt), err_slot) in [(m0, l0), (m1, l1), (m2, l2), (m3, l3)]
                                .into_iter()
                                .zip(errs.iter_mut())
                            {
                                s.spawn(move |_| {
                                    if let Err(e) = b.build_lut_arm10(mt, lt) {
                                        *err_slot = Some(e.into());
                                    }
                                });
                            }
                        });
                        if let Some(e) = errs.into_iter().flatten().next() {
                            return Err(e);
                        }
                    } else {
                        for t in 0..4 {
                            if let Some(ri) = &self.rad_i {
                                b.fwht_inplace(&mut ws.p4_ffn_mid[t], ri, &mut ws.k_ws)?;
                            }
                            b.build_lut_arm10(&ws.p4_ffn_mid[t], &mut ws.p4_luts[t])?;
                        }
                    }
                    has_partial = true;
                    let w_down = lw.down.as_q2_arm10_g256(&self.file)?;
                    let [o0, o1, o2, o3] = &mut ws.p4_delta;
                    let mut outs = [o0.as_mut_slice(), o1.as_mut_slice(), o2.as_mut_slice(), o3.as_mut_slice()];
                    let lrefs = [&ws.p4_luts[0], &ws.p4_luts[1], &ws.p4_luts[2], &ws.p4_luts[3]];
                    b.gemm_q2_arm10_g256_t4(&w_down, lrefs, &mut outs, &mut ws.k_ws)?;
                    if meta.residual_multiplier != 1.0 {
                        let rm = meta.residual_multiplier;
                        for t in 0..4 {
                            for v in &mut ws.p4_delta[t] {
                                *v *= rm;
                            }
                        }
                    }
                } else {
                    let w_gate = lw.gate.as_q2_arm10(&self.file)?;
                    let w_up = lw.up.as_q2_sparse(&self.file)?;
                    for t in 0..4 {
                        if meta.use_block_attnres {
                            if !has_partial {
                                ws.p4_partial[t].copy_from_slice(&ws.p4_delta[t]);
                            } else {
                                for j in 0..h {
                                    ws.p4_partial[t][j] += ws.p4_delta[t][j];
                                }
                            }
                            b.block_attn_res_reduce(
                                &ws.p4_blocks_flat[t],
                                &ws.p4_block_inv_rms[t],
                                n_blocks_done,
                                Some(&ws.p4_partial[t]),
                                lw.ffn_q_eff.as_deref().unwrap(),
                                eps,
                                &mut ws.attnres_logits,
                                &mut ws.p4_h[t],
                            )?;
                        } else {
                            for j in 0..h {
                                ws.p4_partial[t][j] = ws.p4_h[t][j] + ws.p4_delta[t][j];
                            }
                            ws.p4_h[t].copy_from_slice(&ws.p4_partial[t]);
                        }

                        if let Some(w_cc) = &lw.canon_c_t {
                            let (st, head) = kv.canon_c_mut(li)?;
                            b.canon_conv1d_step_inplace(&mut ws.p4_h[t], w_cc, st, head)?;
                        }
                        b.rmsnorm(&ws.p4_h[t], &lw.post_attention_layernorm, eps, &mut ws.p4_xn[t])?;
                        if let Some(rh) = &self.rad_h {
                            b.fwht_inplace(&mut ws.p4_xn[t], rh, &mut ws.k_ws)?;
                        }
                        b.build_lut_arm10(&ws.p4_xn[t], &mut ws.k_ws.lut_a10)?;
                        if self.is_reglu2 {
                            let act = b.ffn_sparse_reglu2(
                                &w_gate,
                                &w_up,
                                &ws.p4_xn[t],
                                &ws.k_ws.lut_a10,
                                lw.mlp_sub_norm.as_deref().unwrap(),
                                eps,
                                &mut ws.p4_ffn_mid[t],
                            )?;
                            stats.active_ffn_rows += act;
                            stats.total_ffn_rows += meta.intermediate_size;
                        } else {
                            b.ffn_dense_swiglu(
                                &w_gate,
                                &w_up,
                                &ws.p4_xn[t],
                                &ws.k_ws.lut_a10,
                                lw.mlp_sub_norm.as_deref().unwrap(),
                                eps,
                                &mut ws.p4_ffn_mid[t],
                            )?;
                            stats.active_ffn_rows += meta.intermediate_size;
                            stats.total_ffn_rows += meta.intermediate_size;
                        }
                        if let Some(ri) = &self.rad_i {
                            b.fwht_inplace(&mut ws.p4_ffn_mid[t], ri, &mut ws.k_ws)?;
                        }
                        b.build_lut_arm10(&ws.p4_ffn_mid[t], &mut ws.p4_luts[t])?;
                    }
                    has_partial = true;

                    // 6. Micro-batched down_proj GEMM (1 weight sweep for 4 tokens!)
                    let w_down = lw.down.as_q2_arm10(&self.file)?;
                    let [o0, o1, o2, o3] = &mut ws.p4_delta;
                    let mut outs = [o0.as_mut_slice(), o1.as_mut_slice(), o2.as_mut_slice(), o3.as_mut_slice()];
                    let lrefs = [&ws.p4_luts[0], &ws.p4_luts[1], &ws.p4_luts[2], &ws.p4_luts[3]];
                    b.gemm_q2_arm10_t4(&w_down, lrefs, &mut outs, &mut ws.k_ws)?;
                }

                // 7. Residual / Block AttnRes update after FFN
                for t in 0..4 {
                    if meta.use_block_attnres {
                        for j in 0..h {
                            ws.p4_partial[t][j] += ws.p4_delta[t][j];
                        }
                        if lw.is_block_boundary {
                            let dst = &mut ws.p4_blocks_flat[t][n_blocks_done * h..(n_blocks_done + 1) * h];
                            dst.copy_from_slice(&ws.p4_partial[t]);
                            ws.p4_block_inv_rms[t][n_blocks_done] = inv_rms_f64(dst, eps)?;
                        }
                    } else {
                        for j in 0..h {
                            ws.p4_partial[t][j] = ws.p4_h[t][j] + ws.p4_delta[t][j];
                        }
                    }
                }
                if meta.use_block_attnres && lw.is_block_boundary {
                    n_blocks_done += 1;
                    has_partial = false;
                }
            }

            kv.seq_len += 4;

            if compute_last_logits {
                if meta.use_block_attnres {
                    b.block_attn_res_reduce(
                        &ws.p4_blocks_flat[3],
                        &ws.p4_block_inv_rms[3],
                        n_blocks_done,
                        if has_partial { Some(&ws.p4_partial[3]) } else { None },
                        self.final_q_eff.as_deref().unwrap(),
                        eps,
                        &mut ws.attnres_logits,
                        &mut ws.h_attn,
                    )?;
                } else if has_partial {
                    ws.h_attn.copy_from_slice(&ws.p4_partial[3]);
                } else {
                    let prev_off = (n_blocks_done - 1) * h;
                    ws.h_attn.copy_from_slice(&ws.p4_blocks_flat[3][prev_off..prev_off + h]);
                }
                b.rmsnorm(&ws.h_attn, &self.final_norm, eps, &mut ws.xn)?;
                let head_view = if let Some(lh) = &self.lm_head {
                    lh.as_head(&self.file)?
                } else {
                    emb_view
                };
                gemv_head(b, &head_view, &ws.xn, &mut ws.logits, &mut ws.k_ws)?;
                if meta.logits_scaling != 1.0 {
                    let inv_ls = 1.0f32 / meta.logits_scaling;
                    for v in &mut ws.logits {
                        *v *= inv_ls;
                    }
                }
            }

            Ok(stats)
        })();
        if let Err(e) = res {
            kv.reset();
            return Err(e);
        }
        res
    }

    fn supports_batch_prefill(&self) -> bool {
        let meta = &self.file.metadata;
        let h = meta.hidden_size;
        let i_dim = meta.intermediate_size;
        let q_dim = meta.num_attention_heads * meta.head_dim;
        let no_paley = |d: usize| !matches!(d, 768 | 1536 | 3072);
        self.is_g256
            && !self.is_reglu2
            && !meta.use_block_attnres
            && self.backend.supports_fast_prefill_gemm()
            && (h % 256 == 0)
            && (q_dim % 256 == 0)
            && (i_dim % 256 == 0)
            && no_paley(h)
            && no_paley(q_dim)
            && no_paley(i_dim)
            && self
                .layers
                .iter()
                .all(|lw| lw.canon_a_t.is_none() && lw.canon_b_q_t.is_none() && lw.canon_c_t.is_none())
    }

    /// Tiled `M <= 32` `AVX-VNNI` (`dpbusd_vex`) batch prefill for dense `g=256` models (Granite-4.2-8B).
    fn prefill_chunk_batch(
        &self,
        tokens: &[u32],
        kv: &mut RalphKvCache,
        ws: &mut ModelWorkspace,
        compute_last_logits: bool,
    ) -> Result<ForwardStats, RuntimeError> {
        let m = tokens.len();
        debug_assert!((1..=PB_MAX).contains(&m));
        let meta = &self.file.metadata;
        let b = self.backend;
        let h = meta.hidden_size;
        let i_dim = meta.intermediate_size;
        let nq = meta.num_attention_heads;
        let nkv = meta.num_key_value_heads;
        let hd = meta.head_dim;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let qkog_dim = q_dim + kv_dim + if meta.use_oga { q_dim } else { 0 };
        let half = hd / 2;
        let eps = meta.rms_norm_eps;
        let rm = meta.residual_multiplier;
        let base_pos = kv.seq_len;

        if ws.pb.is_none() {
            ws.pb = Some(Box::new(BatchPrefillScratch::new(h, i_dim, q_dim, kv_dim, qkog_dim)?));
        }
        let pb = ws.pb.as_deref_mut().unwrap();

        let emb_view = self.embed_tokens.as_head(&self.file)?;
        for mi in 0..m {
            let row = &mut pb.h[mi * h..(mi + 1) * h];
            embed_lookup_head(b, &emb_view, tokens[mi] as usize, row)?;
            if meta.embedding_multiplier != 1.0 {
                let em = meta.embedding_multiplier;
                for v in row.iter_mut() {
                    *v *= em;
                }
            }
        }

        let ng_h = h / 256;
        let ng_q = q_dim / 256;
        let ng_i = i_dim / 256;
        let rad_h_ref = self.rad_h.as_deref();
        let rad_q_ref = self.rad_q.as_deref();
        let rad_i_ref = self.rad_i.as_deref();

        for (li, lw) in self.layers.iter().enumerate() {
            // 1. Parallel rmsnorm + FWHT(H) + batch Q8_g256 quantize
            let err_q = std::sync::Mutex::new(None);
            pb.h[..m * h]
                .par_chunks(h)
                .zip(pb.xn[..m * h].par_chunks_mut(h))
                .zip(pb.a_i8[..m * h].par_chunks_mut(h))
                .zip(pb.a_s[..m * ng_h].par_chunks_mut(ng_h))
                .zip(pb.a_sum[..m * ng_h].par_chunks_mut(ng_h))
                .for_each(|((((ht, xnt), aqt), ast), asmt)| {
                    let r = (|| -> Result<(), RuntimeError> {
                        b.rmsnorm(ht, &lw.input_layernorm, eps, xnt)?;
                        if let Some(rh) = rad_h_ref {
                            let mut empty_ws = KernelWorkspace::new(0);
                            b.fwht_inplace(xnt, rh, &mut empty_ws)?;
                        }
                        b.quantize_batch_q8_g256(&[xnt], aqt, ast, asmt)?;
                        Ok(())
                    })();
                    if let Err(e) = r {
                        let mut g = err_q.lock().unwrap_or_else(|p| p.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                });
            if let Some(e) = err_q.into_inner().unwrap_or_else(|p| p.into_inner()) {
                return Err(e);
            }

            // 2. Tiled AVX-VNNI QKOG (Arm 10) & V (Arm 7 m=8) sharing quantized H activations
            let w_qkog = lw.qkog.as_q2_arm10_g256(&self.file)?;
            {
                let mut outs: Vec<&mut [f32]> = pb.qkog[..m * qkog_dim].chunks_mut(qkog_dim).collect();
                b.gemm_q2_arm10_g256_batch(
                    &w_qkog,
                    m,
                    &pb.a_i8[..m * h],
                    &pb.a_s[..m * ng_h],
                    &pb.a_sum[..m * ng_h],
                    &mut outs,
                )?;
            }
            let w_v = lw.v.as_q2_arm7_g256(&self.file)?;
            {
                let mut outs: Vec<&mut [f32]> = pb.v[..m * kv_dim].chunks_mut(kv_dim).collect();
                b.gemm_q2_arm7_m8_g256_batch(
                    &w_v,
                    m,
                    &pb.a_i8[..m * h],
                    &pb.a_s[..m * ng_h],
                    &pb.a_sum[..m * ng_h],
                    &mut outs,
                )?;
            }

            // 3. Sequential QK-norm + SkipV1 + RoPE + KV write (m=0..M)
            for mi in 0..m {
                let pos = base_pos + mi;
                let cos_h = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin_h = &self.rope_sin[pos * half..(pos + 1) * half];
                let qk_row = &mut pb.qkog[mi * qkog_dim..(mi + 1) * qkog_dim];
                let (q_slice, rest_kog) = qk_row.split_at_mut(q_dim);
                let (k_slice, _) = rest_kog.split_at_mut(kv_dim);
                let v_row = &mut pb.v[mi * kv_dim..(mi + 1) * kv_dim];

                if let Some(qn) = &lw.q_norm {
                    for head in 0..nq {
                        b.rmsnorm_inplace(&mut q_slice[head * hd..(head + 1) * hd], qn, eps)?;
                    }
                }
                if let Some(kn) = &lw.k_norm {
                    for kh in 0..nkv {
                        b.rmsnorm_inplace(&mut k_slice[kh * hd..(kh + 1) * hd], kn, eps)?;
                    }
                }
                if meta.use_value_residual {
                    let v0_row = &mut pb.v0[mi * kv_dim..(mi + 1) * kv_dim];
                    if li == 0 {
                        v0_row.copy_from_slice(v_row);
                    } else {
                        b.skip_v1_blend_inplace(
                            v_row,
                            v0_row,
                            lw.v_res_logit.as_deref().unwrap(),
                            nkv,
                            hd,
                        )?;
                    }
                }
                if !lw.is_global || meta.use_rope_on_global {
                    b.rope_inplace(q_slice, nq, hd, cos_h, sin_h)?;
                    b.rope_inplace(k_slice, nkv, hd, cos_h, sin_h)?;
                }
                kv.write_kv(li, pos, k_slice, v_row)?;
            }

            // 4. Parallel causal GQA attention across m=0..M + OGA + attn_sub_norm + FWHT(Q) + quantize Q
            let lkv = &kv.layers()[li];
            let l_cap = lkv.capacity();
            let l_stride = lkv.head_stride_slots();
            let max_valid = (base_pos + m).min(l_cap);
            let k_buf = lkv.k();
            let v_buf = lkv.v();
            let err_a = std::sync::Mutex::new(None);
            pb.qkog[..m * qkog_dim]
                .par_chunks(qkog_dim)
                .zip(pb.attn[..m * q_dim].par_chunks_mut(q_dim))
                .zip(pb.a_i8[..m * q_dim].par_chunks_mut(q_dim))
                .zip(pb.a_s[..m * ng_q].par_chunks_mut(ng_q))
                .zip(pb.a_sum[..m * ng_q].par_chunks_mut(ng_q))
                .enumerate()
                .for_each_init(
                    || vec![0.0f32; nq * max_valid],
                    |scores, (mi, ((((qk_row, ao), aqt), ast), asmt))| {
                        let r = (|| -> Result<(), RuntimeError> {
                            let valid_len = kv.valid_len_checked(li, base_pos + mi)?;
                            b.attn_decode_gqa_fp16_kv(
                                &qk_row[..q_dim],
                                k_buf,
                                v_buf,
                                l_stride,
                                l_cap,
                                valid_len,
                                nq,
                                nkv,
                                hd,
                                meta.attention_multiplier,
                                &mut scores[..nq * valid_len],
                                ao,
                            )?;
                            if meta.use_oga {
                                b.oga_sigmoid_mul_inplace(ao, &qk_row[q_dim + kv_dim..q_dim + kv_dim + q_dim])?;
                            }
                            if let Some(asn) = &lw.attn_sub_norm {
                                b.rmsnorm_inplace(ao, asn, eps)?;
                            }
                            if let Some(rq) = rad_q_ref {
                                let mut empty_ws = KernelWorkspace::new(0);
                                b.fwht_inplace(ao, rq, &mut empty_ws)?;
                            }
                            b.quantize_batch_q8_g256(&[ao], aqt, ast, asmt)?;
                            Ok(())
                        })();
                        if let Err(e) = r {
                            let mut g = err_a.lock().unwrap_or_else(|p| p.into_inner());
                            if g.is_none() {
                                *g = Some(e);
                            }
                        }
                    },
                );
            if let Some(e) = err_a.into_inner().unwrap_or_else(|p| p.into_inner()) {
                return Err(e);
            }

            // 5. Tiled AVX-VNNI o_proj
            let w_o = lw.o.as_q2_arm10_g256(&self.file)?;
            {
                let mut outs: Vec<&mut [f32]> = pb.delta[..m * h].chunks_mut(h).collect();
                b.gemm_q2_arm10_g256_batch(
                    &w_o,
                    m,
                    &pb.a_i8[..m * q_dim],
                    &pb.a_s[..m * ng_q],
                    &pb.a_sum[..m * ng_q],
                    &mut outs,
                )?;
            }

            // 6. Parallel residual + post_attention_layernorm + FWHT(H) + quantize H
            let err_f1 = std::sync::Mutex::new(None);
            pb.h[..m * h]
                .par_chunks_mut(h)
                .zip(pb.delta[..m * h].par_chunks(h))
                .zip(pb.xn[..m * h].par_chunks_mut(h))
                .zip(pb.a_i8[..m * h].par_chunks_mut(h))
                .zip(pb.a_s[..m * ng_h].par_chunks_mut(ng_h))
                .zip(pb.a_sum[..m * ng_h].par_chunks_mut(ng_h))
                .for_each(|(((((ht, dt), xnt), aqt), ast), asmt)| {
                    if rm != 1.0 {
                        for j in 0..h {
                            ht[j] += rm * dt[j];
                        }
                    } else {
                        for j in 0..h {
                            ht[j] += dt[j];
                        }
                    }
                    let r = (|| -> Result<(), RuntimeError> {
                        b.rmsnorm(ht, &lw.post_attention_layernorm, eps, xnt)?;
                        if let Some(rh) = rad_h_ref {
                            let mut empty_ws = KernelWorkspace::new(0);
                            b.fwht_inplace(xnt, rh, &mut empty_ws)?;
                        }
                        b.quantize_batch_q8_g256(&[xnt], aqt, ast, asmt)?;
                        Ok(())
                    })();
                    if let Err(e) = r {
                        let mut g = err_f1.lock().unwrap_or_else(|p| p.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                });
            if let Some(e) = err_f1.into_inner().unwrap_or_else(|p| p.into_inner()) {
                return Err(e);
            }

            // 7. Tiled AVX-VNNI gate + up sharing quantized H activations
            let w_gate = lw.gate.as_q2_arm10_g256(&self.file)?;
            {
                let mut outs: Vec<&mut [f32]> = pb.gate[..m * i_dim].chunks_mut(i_dim).collect();
                b.gemm_q2_arm10_g256_batch(
                    &w_gate,
                    m,
                    &pb.a_i8[..m * h],
                    &pb.a_s[..m * ng_h],
                    &pb.a_sum[..m * ng_h],
                    &mut outs,
                )?;
            }
            let w_up = lw.up.as_q2_arm10_g256(&self.file)?;
            {
                let mut outs: Vec<&mut [f32]> = pb.up[..m * i_dim].chunks_mut(i_dim).collect();
                b.gemm_q2_arm10_g256_batch(
                    &w_up,
                    m,
                    &pb.a_i8[..m * h],
                    &pb.a_s[..m * ng_h],
                    &pb.a_sum[..m * ng_h],
                    &mut outs,
                )?;
            }

            // 8. Parallel SwiGLU + mlp_sub_norm + FWHT(I) + quantize I
            let err_f2 = std::sync::Mutex::new(None);
            pb.gate[..m * i_dim]
                .par_chunks(i_dim)
                .zip(pb.up[..m * i_dim].par_chunks(i_dim))
                .zip(pb.ffn_mid[..m * i_dim].par_chunks_mut(i_dim))
                .zip(pb.a_i8[..m * i_dim].par_chunks_mut(i_dim))
                .zip(pb.a_s[..m * ng_i].par_chunks_mut(ng_i))
                .zip(pb.a_sum[..m * ng_i].par_chunks_mut(ng_i))
                .for_each(|(((((gt, ut), mt), aqt), ast), asmt)| {
                    for j in 0..i_dim {
                        let g = gt[j];
                        mt[j] = (g / (1.0f32 + (-g).exp())) * ut[j];
                    }
                    let r = (|| -> Result<(), RuntimeError> {
                        if let Some(msn) = &lw.mlp_sub_norm {
                            b.rmsnorm_inplace(mt, msn, eps)?;
                        }
                        if let Some(ri) = rad_i_ref {
                            let mut empty_ws = KernelWorkspace::new(0);
                            b.fwht_inplace(mt, ri, &mut empty_ws)?;
                        }
                        b.quantize_batch_q8_g256(&[mt], aqt, ast, asmt)?;
                        Ok(())
                    })();
                    if let Err(e) = r {
                        let mut g = err_f2.lock().unwrap_or_else(|p| p.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                });
            if let Some(e) = err_f2.into_inner().unwrap_or_else(|p| p.into_inner()) {
                return Err(e);
            }

            // 9. Tiled AVX-VNNI down_proj
            let w_down = lw.down.as_q2_arm10_g256(&self.file)?;
            {
                let mut outs: Vec<&mut [f32]> = pb.delta[..m * h].chunks_mut(h).collect();
                b.gemm_q2_arm10_g256_batch(
                    &w_down,
                    m,
                    &pb.a_i8[..m * i_dim],
                    &pb.a_s[..m * ng_i],
                    &pb.a_sum[..m * ng_i],
                    &mut outs,
                )?;
            }

            // 10. Parallel residual add
            pb.h[..m * h]
                .par_chunks_mut(h)
                .zip(pb.delta[..m * h].par_chunks(h))
                .for_each(|(ht, dt)| {
                    if rm != 1.0 {
                        for j in 0..h {
                            ht[j] += rm * dt[j];
                        }
                    } else {
                        for j in 0..h {
                            ht[j] += dt[j];
                        }
                    }
                });
        }

        kv.seq_len = base_pos + m;
        if compute_last_logits {
            let last_h = &pb.h[(m - 1) * h..m * h];
            b.rmsnorm(last_h, &self.final_norm, eps, &mut ws.xn)?;
            let head_handle = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
            let head_view = head_handle.as_head(&self.file)?;
            gemv_head(b, &head_view, &ws.xn, &mut ws.logits, &mut ws.k_ws)?;
            if meta.logits_scaling != 1.0 {
                let inv_ls = 1.0f32 / meta.logits_scaling;
                for v in &mut ws.logits {
                    *v *= inv_ls;
                }
            }
            if ws.logits.iter().any(|v| !v.is_finite()) {
                return Err(RuntimeError::NonFiniteLogits);
            }
        }
        let total_ffn = self.layers.len() * i_dim * m;
        Ok(ForwardStats {
            active_ffn_rows: total_ffn,
            total_ffn_rows: total_ffn,
        })
    }

    /// Prefill a prompt token slice using tiled `M <= 32` `AVX-VNNI` batching (when eligible),
    /// then `T_blk = 4` micro-batching + tail `forward_token`.
    /// Validates workspace, KV cache, total context length, and every token BEFORE mutating state,
    /// and resets `kv` if any error occurs mid-pass. Computes `ws.logits` strictly for the final token.
    pub fn prefill(
        &self,
        tokens: &[u32],
        kv: &mut RalphKvCache,
        ws: &mut ModelWorkspace,
    ) -> Result<ForwardStats, RuntimeError> {
        self.validate_kv_ws(kv, ws)?;
        if tokens.is_empty() {
            return Err(RuntimeError::EmptyPrompt);
        }
        let end_pos = kv.seq_len.checked_add(tokens.len()).ok_or(RuntimeError::ContextLengthExceeded {
            pos: usize::MAX,
            max_pos: kv.max_pos,
        })?;
        if end_pos > kv.max_pos {
            return Err(RuntimeError::ContextLengthExceeded {
                pos: end_pos - 1,
                max_pos: kv.max_pos,
            });
        }
        let v_size = self.file.metadata.vocab_size;
        for &tok in tokens {
            if (tok as usize) >= v_size {
                return Err(RuntimeError::TokenOutOfRange {
                    token_id: tok,
                    vocab_size: v_size,
                });
            }
        }

        let mut total = ForwardStats::default();
        let n = tokens.len();
        let mut idx = 0usize;
        if self.supports_batch_prefill() {
            while n - idx >= 8 {
                let m = (n - idx).min(PB_MAX);
                let is_last = idx + m == n;
                let st = match self.prefill_chunk_batch(&tokens[idx..idx + m], kv, ws, is_last) {
                    Ok(s) => s,
                    Err(e) => {
                        kv.reset();
                        return Err(e);
                    }
                };
                total.active_ffn_rows += st.active_ffn_rows;
                total.total_ffn_rows += st.total_ffn_rows;
                idx += m;
            }
        }
        while idx + 4 <= n {
            let is_last = idx + 4 == n;
            let st = match self.prefill_chunk4(
                [tokens[idx], tokens[idx + 1], tokens[idx + 2], tokens[idx + 3]],
                kv,
                ws,
                is_last,
            ) {
                Ok(s) => s,
                Err(e) => {
                    kv.reset();
                    return Err(e);
                }
            };
            total.active_ffn_rows += st.active_ffn_rows;
            total.total_ffn_rows += st.total_ffn_rows;
            idx += 4;
        }
        while idx < n {
            let is_last = idx + 1 == n;
            let st = match self.forward_token(tokens[idx], kv, ws, is_last) {
                Ok(s) => s,
                Err(e) => {
                    kv.reset();
                    return Err(e);
                }
            };
            total.active_ffn_rows += st.active_ffn_rows;
            total.total_ffn_rows += st.total_ffn_rows;
            idx += 1;
        }
        Ok(total)
    }
}

// ==============================================================================
// Deterministic Sampler (Greedy / Temperature / Top-K / Top-P / Repetition Penalty)
// ==============================================================================

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

impl SamplingParams {
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if !self.temperature.is_finite() || !(0.0..=100.0).contains(&self.temperature) {
            return Err(RuntimeError::InvalidSamplingParams(format!(
                "temperature {} must be finite and in [0.0, 100.0]",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) {
            return Err(RuntimeError::InvalidSamplingParams(format!(
                "top_p {} must be finite and in [0.0, 1.0]",
                self.top_p
            )));
        }
        if !self.repetition_penalty.is_finite() || !(1.0..=10.0).contains(&self.repetition_penalty) {
            return Err(RuntimeError::InvalidSamplingParams(format!(
                "repetition_penalty {} must be finite and in [1.0, 10.0]",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

pub struct Sampler {
    params: SamplingParams,
    rng_state: u64,
    scratch: Vec<(u32, f32)>,
    rp_bitset: Vec<u64>,
    rp_touched_words: Vec<usize>,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Result<Self, RuntimeError> {
        params.validate()?;
        Ok(Self {
            params,
            rng_state: params.seed.max(1),
            scratch: Vec::new(),
            rp_bitset: Vec::new(),
            rp_touched_words: Vec::new(),
        })
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let u = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((u >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// Sample next token ID from `logits`, applying deduplicated repetition penalty over `recent_tokens`.
    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> Result<u32, RuntimeError> {
        if logits.is_empty() {
            return Err(RuntimeError::NonFiniteLogits);
        }
        if self.params.repetition_penalty > 1.0 && !recent_tokens.is_empty() {
            let need_words = logits.len().div_ceil(64);
            if self.rp_bitset.len() < need_words {
                self.rp_bitset.resize(need_words, 0);
            }
            self.rp_touched_words.clear();
            let rp = self.params.repetition_penalty;
            let start = recent_tokens.len().saturating_sub(128);
            for &tid in &recent_tokens[start..] {
                let idx = tid as usize;
                if idx < logits.len() {
                    let word = idx >> 6;
                    let mask = 1u64 << (idx & 63);
                    if (self.rp_bitset[word] & mask) == 0 {
                        if self.rp_bitset[word] == 0 {
                            self.rp_touched_words.push(word);
                        }
                        self.rp_bitset[word] |= mask;
                        let v = logits[idx];
                        logits[idx] = if v > 0.0 { v / rp } else { v * rp };
                    }
                }
            }
            for &w in &self.rp_touched_words {
                self.rp_bitset[w] = 0;
            }
        }

        // Greedy argmax when temperature < 1e-3 (prevents inv_t overflow/NaN) or top_p == 0.0
        if self.params.temperature < 1e-3 || self.params.top_p == 0.0 {
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if !v.is_finite() {
                    return Err(RuntimeError::NonFiniteLogits);
                }
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            return Ok(best_idx as u32);
        }

        let inv_t = 1.0f32 / self.params.temperature;
        self.scratch.clear();
        self.scratch.reserve(logits.len());
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                return Err(RuntimeError::NonFiniteLogits);
            }
            let s = v * inv_t;
            if !s.is_finite() {
                return Err(RuntimeError::NonFiniteLogits);
            }
            self.scratch.push((i as u32, s));
        }

        // O(V) top-k selection followed by O(k log k) sort (full O(V log V) sort only when top_k == 0)
        let k_limit = if self.params.top_k > 0 && self.params.top_k < self.scratch.len() {
            let k = self.params.top_k;
            self.scratch
                .select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            self.scratch.truncate(k);
            k
        } else {
            self.scratch.len()
        };
        let _ = k_limit;
        self.scratch
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_l = self.scratch[0].1;
        let mut sum_p = 0.0f32;
        for item in &mut self.scratch {
            let p = (item.1 - max_l).exp();
            item.1 = p;
            sum_p += p;
        }
        if sum_p <= 0.0 || !sum_p.is_finite() {
            return Ok(self.scratch[0].0);
        }

        let top_p = self.params.top_p;
        let mut cutoff = self.scratch.len();
        if top_p < 1.0 {
            let mut cum = 0.0f32;
            let inv_sum = 1.0 / sum_p;
            for (i, item) in self.scratch.iter().enumerate() {
                cum += item.1 * inv_sum;
                if cum >= top_p {
                    cutoff = i + 1;
                    break;
                }
            }
        }
        self.scratch.truncate(cutoff.max(1));

        let renorm: f32 = self.scratch.iter().map(|x| x.1).sum();
        let target = self.next_f32() * renorm;
        let mut acc = 0.0f32;
        for &(id, p) in &self.scratch {
            acc += p;
            if acc >= target {
                return Ok(id);
            }
        }
        Ok(self.scratch.last().unwrap().0)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::format::{align_up, ALIGN_BYTES, HEADER_SIZE, MAGIC, RECORD_SIZE, VERSION};
    use sha2::{Digest, Sha256};

    struct TestRng(u64);
    impl TestRng {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn next_f32(&mut self, scale: f32) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
            (2.0 * u - 1.0) * scale
        }
    }

    fn make_q2_a10(rng: &mut TestRng, o: usize, k: usize) -> Vec<u8> {
        let o_pad = align_up(o, 32).unwrap();
        let n_tiles = o_pad / 32;
        let kb = k / 4;
        let w_len = n_tiles * kb * 32;
        let w_pad = align_up(w_len, ALIGN_BYTES).unwrap();
        let s_pad = align_up(o_pad * 2, ALIGN_BYTES).unwrap();
        let mut buf = vec![0u8; w_pad + s_pad];
        for b in &mut buf[..w_len] {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        for r in 0..o {
            let sc = crate::format::f32_to_f16(0.02 + rng.next_f32(0.01).abs());
            buf[w_pad + 2 * r..w_pad + 2 * r + 2].copy_from_slice(&sc.to_le_bytes());
        }
        buf
    }

    fn make_q2_sparse(rng: &mut TestRng, o: usize, k: usize) -> Vec<u8> {
        let kb = k / 4;
        let rstr = align_up(kb, 4).unwrap();
        let w_len = o * rstr;
        let w_pad = align_up(w_len, ALIGN_BYTES).unwrap();
        let s_pad = align_up(o * 2, ALIGN_BYTES).unwrap();
        let mut buf = vec![0u8; w_pad + s_pad];
        for r in 0..o {
            for j in 0..kb {
                buf[r * rstr + j] = (rng.next_u64() & 0xFF) as u8;
            }
            let sc = crate::format::f32_to_f16(0.02 + rng.next_f32(0.01).abs());
            buf[w_pad + 2 * r..w_pad + 2 * r + 2].copy_from_slice(&sc.to_le_bytes());
        }
        buf
    }

    fn make_q2_arm7(rng: &mut TestRng, o: usize, k: usize) -> Vec<u8> {
        let o_pad = align_up(o, 32).unwrap();
        let n_tiles = o_pad / 32;
        let kb = k / 4;
        let kg = k / 8;
        let w_pad = align_up(n_tiles * kb * 32, ALIGN_BYTES).unwrap();
        let p_pad = align_up(n_tiles * kg * 4, ALIGN_BYTES).unwrap();
        let s_pad = align_up(o_pad * 2, ALIGN_BYTES).unwrap();
        let mut buf = vec![0u8; w_pad + p_pad + s_pad];
        for b in &mut buf[..n_tiles * kb * 32] {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        for g in 0..n_tiles * kg {
            let m = rng.next_u64() as u32;
            buf[w_pad + 4 * g..w_pad + 4 * g + 4].copy_from_slice(&m.to_le_bytes());
        }
        for r in 0..o {
            let sc = crate::format::f32_to_f16(0.02 + rng.next_f32(0.01).abs());
            buf[w_pad + p_pad + 2 * r..w_pad + p_pad + 2 * r + 2].copy_from_slice(&sc.to_le_bytes());
        }
        buf
    }

    fn make_q8(rng: &mut TestRng, o: usize, k: usize) -> Vec<u8> {
        let nb = k / 32;
        let rstr = align_up(k + 2 * nb, ALIGN_BYTES).unwrap();
        let mut buf = vec![0u8; o * rstr];
        for r in 0..o {
            let row = &mut buf[r * rstr..(r + 1) * rstr];
            for c in 0..k {
                row[c] = (((rng.next_u64() % 255) as i32 - 127) as i8) as u8;
            }
            for b in 0..nb {
                let sc = crate::format::f32_to_f16(0.002 + rng.next_f32(0.001).abs());
                row[k + 2 * b..k + 2 * b + 2].copy_from_slice(&sc.to_le_bytes());
            }
        }
        buf
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    /// Build a complete synthetic mini Ralph `.ralph` byte buffer in memory with non-zero
    /// Canon-ABC, Block AttnRes, SkipV1, OGA, and SWA W / Global-NoPE layers.
    pub(crate) fn build_mini_ralph_bytes_cfg(
        ffn_type: &str,
        num_layers: usize,
        max_pos: usize,
        swa: usize,
    ) -> Vec<u8> {
        let (l, h, i_dim, nq, nkv, hd, vocab) = (num_layers, 64usize, 128, 4, 2, 16, 64);
        let q = nq * hd;
        let kv = nkv * hd;
        let qkog = q + kv + q;

        let meta = serde_json::json!({
            "model_type": "ralph",
            "format_version": 1,
            "vocab_size": vocab,
            "hidden_size": h,
            "intermediate_size": i_dim,
            "num_hidden_layers": l,
            "num_attention_heads": nq,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": max_pos,
            "swa_window_size": swa,
            "global_attn_every": 4,
            "use_block_attnres": true,
            "use_value_residual": true,
            "use_oga": true,
            "canon_sites": "abc",
            "canon_kernel_size": 4,
            "ffn_type": ffn_type,
            "tie_word_embeddings": true,
            "quant_recipe": "hybrid_fullh_v_m8",
            "use_fullh": true,
            "rademacher_seed": 20260405,
            "bos_token_id": 0,
            "eos_token_id": 0,
            "arch_ext": {}
        });

        let mut rng = TestRng(123456789);
        let mut entries: Vec<(String, TensorDtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let rad_h: Vec<f32> = (0..h).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        let rad_i: Vec<f32> = (0..i_dim).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        let fnorm: Vec<f32> = (0..h).map(|_| 0.9 + rng.next_f32(0.1).abs()).collect();
        let far_w: Vec<f32> = (0..h).map(|_| rng.next_f32(0.15)).collect();
        let far_n: Vec<f32> = (0..h).map(|_| 0.9 + rng.next_f32(0.1).abs()).collect();

        entries.push(("embed_tokens".into(), TensorDtype::Q8_0, vec![vocab, h], make_q8(&mut rng, vocab, h)));
        entries.push(("final_norm".into(), TensorDtype::F32, vec![h], f32_bytes(&fnorm)));
        entries.push(("final_attnres_w".into(), TensorDtype::F32, vec![h], f32_bytes(&far_w)));
        entries.push(("final_attnres_norm".into(), TensorDtype::F32, vec![h], f32_bytes(&far_n)));
        entries.push(("fullh_rad_h".into(), TensorDtype::F32, vec![h], f32_bytes(&rad_h)));
        entries.push(("fullh_rad_i".into(), TensorDtype::F32, vec![i_dim], f32_bytes(&rad_i)));

        for li in 0..l {
            let pfx = format!("l{li:02}");
            entries.push((format!("{pfx}.attn.qkog"), TensorDtype::Q2Arm10, vec![qkog, h], make_q2_a10(&mut rng, qkog, h)));
            entries.push((format!("{pfx}.attn.v"), TensorDtype::Q2Arm7M8, vec![kv, h], make_q2_arm7(&mut rng, kv, h)));
            entries.push((format!("{pfx}.attn.o"), TensorDtype::Q2Arm10, vec![h, q], make_q2_a10(&mut rng, h, q)));
            entries.push((format!("{pfx}.mlp.gate"), TensorDtype::Q2Arm10, vec![i_dim, h], make_q2_a10(&mut rng, i_dim, h)));
            entries.push((format!("{pfx}.mlp.up"), TensorDtype::Q2Arm10SparseRow, vec![i_dim, h], make_q2_sparse(&mut rng, i_dim, h)));
            entries.push((format!("{pfx}.mlp.down"), TensorDtype::Q2Arm10, vec![h, i_dim], make_q2_a10(&mut rng, h, i_dim)));

            let mut push_f32 = |name: String, shape: Vec<usize>, scale: f32, bias: f32| {
                let n: usize = shape.iter().product();
                let v: Vec<f32> = (0..n).map(|_| bias + rng.next_f32(scale)).collect();
                entries.push((name, TensorDtype::F32, shape, f32_bytes(&v)));
            };
            push_f32(format!("{pfx}.input_layernorm"), vec![h], 0.1, 1.0);
            push_f32(format!("{pfx}.post_attention_layernorm"), vec![h], 0.1, 1.0);
            push_f32(format!("{pfx}.attn.q_norm"), vec![hd], 0.1, 1.0);
            push_f32(format!("{pfx}.attn.k_norm"), vec![hd], 0.1, 1.0);
            push_f32(format!("{pfx}.attn.sub_norm"), vec![q], 0.1, 1.0);
            push_f32(format!("{pfx}.mlp.sub_norm"), vec![i_dim], 0.1, 1.0);
            push_f32(format!("{pfx}.attn.v_res_logit"), vec![nkv], 0.8, -1.5);
            push_f32(format!("{pfx}.attn_attnres_w"), vec![h], 0.15, 0.0);
            push_f32(format!("{pfx}.attn_attnres_norm"), vec![h], 0.1, 1.0);
            push_f32(format!("{pfx}.ffn_attnres_w"), vec![h], 0.15, 0.0);
            push_f32(format!("{pfx}.ffn_attnres_norm"), vec![h], 0.1, 1.0);
            push_f32(format!("{pfx}.canon_a"), vec![h, 4], 0.1, 0.0);
            push_f32(format!("{pfx}.canon_b_q"), vec![q, 4], 0.1, 0.0);
            push_f32(format!("{pfx}.canon_b_k"), vec![kv, 4], 0.1, 0.0);
            push_f32(format!("{pfx}.canon_b_v"), vec![kv, 4], 0.1, 0.0);
            push_f32(format!("{pfx}.canon_c"), vec![h, 4], 0.1, 0.0);
        }

        let meta_bytes = serde_json::to_vec(&meta).unwrap();
        let meta_padded_len = align_up(meta_bytes.len(), ALIGN_BYTES).unwrap();
        let tbl_off = HEADER_SIZE + meta_padded_len;
        let data_off = align_up(tbl_off + entries.len() * RECORD_SIZE, ALIGN_BYTES).unwrap();

        let mut payload = Vec::new();
        let mut records = Vec::with_capacity(entries.len() * RECORD_SIZE);
        for (name, dtype, shape, data) in &entries {
            let off = payload.len();
            let nb = data.len();
            payload.extend_from_slice(data);
            let padded = align_up(nb, ALIGN_BYTES).unwrap();
            payload.resize(off + padded, 0);

            let mut rec = [0u8; RECORD_SIZE];
            let name_b = name.as_bytes();
            rec[0..4].copy_from_slice(&(name_b.len() as u32).to_le_bytes());
            rec[4..8].copy_from_slice(&(*dtype as u32).to_le_bytes());
            rec[8..12].copy_from_slice(&(shape.len() as u32).to_le_bytes());
            for (si, &dim) in shape.iter().enumerate() {
                rec[12 + 8 * si..20 + 8 * si].copy_from_slice(&(dim as u64).to_le_bytes());
            }
            rec[44..52].copy_from_slice(&(off as u64).to_le_bytes());
            rec[52..60].copy_from_slice(&(nb as u64).to_le_bytes());
            rec[60..60 + name_b.len()].copy_from_slice(name_b);
            records.extend_from_slice(&rec);
        }

        let data_len = payload.len();
        let pay_sha: [u8; 32] = Sha256::digest(&payload).into();
        let mut out = vec![0u8; data_off + data_len];
        out[0..8].copy_from_slice(MAGIC);
        out[8..12].copy_from_slice(&VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        out[16..24].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        out[24..32].copy_from_slice(&(entries.len() as u64).to_le_bytes());
        out[32..40].copy_from_slice(&(tbl_off as u64).to_le_bytes());
        out[40..48].copy_from_slice(&(data_off as u64).to_le_bytes());
        out[48..56].copy_from_slice(&(data_len as u64).to_le_bytes());
        out[56..88].copy_from_slice(&pay_sha);
        out[HEADER_SIZE..HEADER_SIZE + meta_bytes.len()].copy_from_slice(&meta_bytes);
        out[tbl_off..tbl_off + records.len()].copy_from_slice(&records);

        let mut h_sha = Sha256::new();
        h_sha.update(&out[0..88]);
        h_sha.update(&out[HEADER_SIZE..tbl_off]);
        h_sha.update(&out[tbl_off..tbl_off + records.len()]);
        let hdr_digest: [u8; 32] = h_sha.finalize().into();
        out[88..120].copy_from_slice(&hdr_digest);
        out[data_off..data_off + data_len].copy_from_slice(&payload);
        out
    }

    pub(crate) fn build_mini_ralph_bytes(ffn_type: &str) -> Vec<u8> {
        build_mini_ralph_bytes_cfg(ffn_type, 4, 24, 4)
    }

    #[test]
    fn test_prefill_t4_matches_token_by_token_across_swa_wraparound() {
        for ffn in &["reglu2", "swiglu"] {
            let bytes = build_mini_ralph_bytes(ffn);
            let rf = RalphFile::from_bytes(bytes).unwrap();
            let model = RalphModel::from_file(rf).unwrap();

            // T = 12 tokens across W = 4 SWA (3x full circular wrap-around!) + Global layer 3
            let tokens: Vec<u32> = vec![3, 17, 42, 5, 61, 12, 9, 28, 33, 1, 55, 19];

            let mut kv_seq = model.new_kv_cache(None).unwrap();
            let mut ws_seq = model.new_workspace(&kv_seq).unwrap();
            for (idx, &tok) in tokens.iter().enumerate() {
                model
                    .forward_token(tok, &mut kv_seq, &mut ws_seq, idx + 1 == tokens.len())
                    .unwrap();
            }

            let mut kv_pre = model.new_kv_cache(None).unwrap();
            let mut ws_pre = model.new_workspace(&kv_pre).unwrap();
            // Split into prefill(9) [2x T4 + 1 tail] + 3 incremental decode steps!
            model.prefill(&tokens[..9], &mut kv_pre, &mut ws_pre).unwrap();
            for (i, &tok) in tokens[9..].iter().enumerate() {
                model
                    .forward_token(tok, &mut kv_pre, &mut ws_pre, i + 1 == 3)
                    .unwrap();
            }

            assert_eq!(kv_seq.seq_len, 12);
            assert_eq!(kv_pre.seq_len, 12);
            let max_diff = ws_seq
                .logits
                .iter()
                .zip(ws_pre.logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "ffn={ffn}: prefill(T4)+decode vs sequential max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn test_prefill_long_across_swa_and_global_layers() {
        let bytes = build_mini_ralph_bytes_cfg("reglu2", 8, 32, 4);
        let rf = RalphFile::from_bytes(bytes).unwrap();
        let model = RalphModel::from_file(rf).unwrap();
        // 19 tokens = 4x T4 chunks + 3 tail across L=8 (global layers 3 & 7) & W=4 SWA wrap
        let tokens: Vec<u32> = (0..19).map(|i| ((i * 11 + 3) % 64) as u32).collect();

        let mut kv_seq = model.new_kv_cache(None).unwrap();
        let mut ws_seq = model.new_workspace(&kv_seq).unwrap();
        for (i, &tok) in tokens.iter().enumerate() {
            model
                .forward_token(tok, &mut kv_seq, &mut ws_seq, i + 1 == tokens.len())
                .unwrap();
        }

        let mut kv_pre = model.new_kv_cache(None).unwrap();
        let mut ws_pre = model.new_workspace(&kv_pre).unwrap();
        model.prefill(&tokens, &mut kv_pre, &mut ws_pre).unwrap();

        let max_diff = ws_seq
            .logits
            .iter()
            .zip(ws_pre.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "long prefill L=8 diff={max_diff}");
    }

    #[test]
    fn test_sampler_hardening_and_dedup() {
        // 1. Repetition penalty deduplication
        let mut s = Sampler::new(SamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplingParams::default()
        })
        .unwrap();
        let mut logits = vec![0.5f32; 16];
        logits[5] = 2.0;
        let tok = s.sample(&mut logits, &[5, 5, 5]).unwrap();
        assert_eq!(tok, 5);
        assert!((logits[5] - 1.0).abs() < 1e-6, "expected 1.0, got {}", logits[5]);

        // 2. Invalid params rejected
        assert!(Sampler::new(SamplingParams {
            temperature: f32::INFINITY,
            ..SamplingParams::default()
        })
        .is_err());
        assert!(Sampler::new(SamplingParams {
            repetition_penalty: 1e40_f64 as f32,
            ..SamplingParams::default()
        })
        .is_err());
        assert!(Sampler::new(SamplingParams {
            top_p: 1.5,
            ..SamplingParams::default()
        })
        .is_err());

        // 3. Subnormal temperature (1e-40) falls back to greedy without NaN corruption
        let mut sg = Sampler::new(SamplingParams {
            temperature: 1e-40,
            top_p: 0.9,
            top_k: 4,
            ..SamplingParams::default()
        })
        .unwrap();
        let mut l2 = vec![-100.0, 0.2, 5.0, -50.0];
        assert_eq!(sg.sample(&mut l2, &[]).unwrap(), 2);

        // 4. top_p = 0.0 produces exact argmax deterministically
        let mut sp0 = Sampler::new(SamplingParams {
            temperature: 0.8,
            top_p: 0.0,
            top_k: 4,
            ..SamplingParams::default()
        })
        .unwrap();
        let mut l3 = vec![0.1, 3.7, 1.2, -0.4];
        assert_eq!(sp0.sample(&mut l3, &[]).unwrap(), 1);
    }

    #[test]
    fn test_mismatched_workspace_and_error_safety() {
        let m1 = RalphModel::from_file(RalphFile::from_bytes(build_mini_ralph_bytes("reglu2")).unwrap()).unwrap();
        let m2 = RalphModel::from_file(RalphFile::from_bytes(build_mini_ralph_bytes_cfg("reglu2", 8, 32, 4)).unwrap()).unwrap();
        let mut kv1 = m1.new_kv_cache(None).unwrap();
        let kv2 = m2.new_kv_cache(None).unwrap();
        let mut ws2 = m2.new_workspace(&kv2).unwrap();

        let err = m1.forward_token(1, &mut kv1, &mut ws2, true);
        assert!(matches!(err, Err(RuntimeError::WorkspaceMismatch(_))));

        // TokenOutOfRange in prefill tail index must NOT mutate kv1.seq_len
        let mut ws1 = m1.new_workspace(&kv1).unwrap();
        let pre_err = m1.prefill(&[1, 2, 3, 4, 999], &mut kv1, &mut ws1);
        assert!(matches!(pre_err, Err(RuntimeError::TokenOutOfRange { token_id: 999, .. })));
        assert_eq!(kv1.seq_len, 0);
    }

    #[test]
    fn test_phase2_granite_prefill_chunk_batch_m35_parity() {
        let (l, h, i_dim, nq, nkv, hd, vocab, max_pos) = (2usize, 256usize, 512usize, 4usize, 2usize, 64usize, 128usize, 64usize);
        let q = nq * hd;
        let kv = nkv * hd;
        let qkog = q + kv;
        let meta = serde_json::json!({
            "model_type": "granite",
            "format_version": 2,
            "vocab_size": vocab,
            "hidden_size": h,
            "intermediate_size": i_dim,
            "num_hidden_layers": l,
            "num_attention_heads": nq,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000000.0,
            "max_position_embeddings": max_pos,
            "swa_window_size": max_pos,
            "global_attn_every": 1,
            "use_block_attnres": false,
            "use_value_residual": false,
            "use_oga": false,
            "use_qk_norm": false,
            "use_sub_norm": false,
            "canon_sites": "",
            "canon_kernel_size": 0,
            "ffn_type": "swiglu",
            "tie_word_embeddings": false,
            "quant_recipe": "hybrid_fullh_v_m8",
            "quant_group_size": 256,
            "use_fullh": true,
            "rademacher_seed": 20261226,
            "attention_multiplier": 1.0 / (hd as f32),
            "embedding_multiplier": 1.2,
            "residual_multiplier": 0.8,
            "logits_scaling": 1.5,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "arch_ext": {}
        });

        let mut rng = TestRng(20261227);
        let make_a10_g256 = |rng: &mut TestRng, o: usize, k: usize| -> Vec<u8> {
            let nt = o.div_ceil(32);
            let ng = k / 256;
            let kb = k / 4;
            let mut buf = vec![0u8; nt * kb * 32 + nt * ng * 64];
            for b in &mut buf[..nt * kb * 32] {
                *b = (rng.next_u64() & 0xFF) as u8;
            }
            for s in 0..nt * ng * 32 {
                let off = nt * kb * 32 + 2 * s;
                buf[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes()); // 0.0625
            }
            buf
        };
        let make_a7_g256 = |rng: &mut TestRng, o: usize, k: usize| -> Vec<u8> {
            let nt = o.div_ceil(32);
            let ng = k / 256;
            let kg = k / 8;
            let kb = k / 4;
            let mut buf = vec![0u8; nt * kb * 32 + nt * kg * 4 + nt * ng * 64];
            for b in &mut buf[..nt * kb * 32] {
                *b = (rng.next_u64() & 0xFF) as u8;
            }
            for p in 0..nt * kg {
                let off = nt * kb * 32 + 4 * p;
                buf[off..off + 4].copy_from_slice(&(rng.next_u64() as u32).to_le_bytes());
            }
            for s in 0..nt * ng * 32 {
                let off = nt * kb * 32 + nt * kg * 4 + 2 * s;
                buf[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
            }
            buf
        };

        let mut entries: Vec<(String, TensorDtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let rad_h: Vec<f32> = (0..h).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        let rad_i: Vec<f32> = (0..i_dim).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        let fnorm: Vec<f32> = (0..h).map(|_| 0.9 + rng.next_f32(0.1).abs()).collect();
        entries.push(("embed_tokens".into(), TensorDtype::Q8_0, vec![vocab, h], make_q8(&mut rng, vocab, h)));
        entries.push(("lm_head".into(), TensorDtype::Q8_0, vec![vocab, h], make_q8(&mut rng, vocab, h)));
        entries.push(("final_norm".into(), TensorDtype::F32, vec![h], f32_bytes(&fnorm)));
        entries.push(("fullh_rad_h".into(), TensorDtype::F32, vec![h], f32_bytes(&rad_h)));
        entries.push(("fullh_rad_i".into(), TensorDtype::F32, vec![i_dim], f32_bytes(&rad_i)));
        for li in 0..l {
            let pfx = format!("l{li:02}");
            entries.push((format!("{pfx}.attn.qkog"), TensorDtype::Q2Arm10G256, vec![qkog, h], make_a10_g256(&mut rng, qkog, h)));
            entries.push((format!("{pfx}.attn.v"), TensorDtype::Q2Arm7M8G256, vec![kv, h], make_a7_g256(&mut rng, kv, h)));
            entries.push((format!("{pfx}.attn.o"), TensorDtype::Q2Arm10G256, vec![h, q], make_a10_g256(&mut rng, h, q)));
            entries.push((format!("{pfx}.mlp.gate"), TensorDtype::Q2Arm10G256, vec![i_dim, h], make_a10_g256(&mut rng, i_dim, h)));
            entries.push((format!("{pfx}.mlp.up"), TensorDtype::Q2Arm10G256, vec![i_dim, h], make_a10_g256(&mut rng, i_dim, h)));
            entries.push((format!("{pfx}.mlp.down"), TensorDtype::Q2Arm10G256, vec![h, i_dim], make_a10_g256(&mut rng, h, i_dim)));
            let in_n: Vec<f32> = (0..h).map(|_| 0.9 + rng.next_f32(0.1).abs()).collect();
            let po_n: Vec<f32> = (0..h).map(|_| 0.9 + rng.next_f32(0.1).abs()).collect();
            entries.push((format!("{pfx}.input_layernorm"), TensorDtype::F32, vec![h], f32_bytes(&in_n)));
            entries.push((format!("{pfx}.post_attention_layernorm"), TensorDtype::F32, vec![h], f32_bytes(&po_n)));
        }

        let meta_bytes = serde_json::to_vec(&meta).unwrap();
        let meta_padded_len = align_up(meta_bytes.len(), ALIGN_BYTES).unwrap();
        let tbl_off = HEADER_SIZE + meta_padded_len;
        let data_off = align_up(tbl_off + entries.len() * RECORD_SIZE, ALIGN_BYTES).unwrap();
        let mut payload = Vec::new();
        let mut records = Vec::with_capacity(entries.len() * RECORD_SIZE);
        for (name, dtype, shape, data) in &entries {
            let off = payload.len();
            let nb = data.len();
            payload.extend_from_slice(data);
            payload.resize(off + align_up(nb, ALIGN_BYTES).unwrap(), 0);
            let mut rec = [0u8; RECORD_SIZE];
            let name_b = name.as_bytes();
            rec[0..4].copy_from_slice(&(name_b.len() as u32).to_le_bytes());
            rec[4..8].copy_from_slice(&(*dtype as u32).to_le_bytes());
            rec[8..12].copy_from_slice(&(shape.len() as u32).to_le_bytes());
            for (si, &dim) in shape.iter().enumerate() {
                rec[12 + 8 * si..20 + 8 * si].copy_from_slice(&(dim as u64).to_le_bytes());
            }
            rec[44..52].copy_from_slice(&(off as u64).to_le_bytes());
            rec[52..60].copy_from_slice(&(nb as u64).to_le_bytes());
            rec[60..60 + name_b.len()].copy_from_slice(name_b);
            records.extend_from_slice(&rec);
        }
        let pay_sha: [u8; 32] = Sha256::digest(&payload).into();
        let mut out = vec![0u8; data_off + payload.len()];
        out[0..8].copy_from_slice(crate::format::MAGIC_V2);
        out[8..12].copy_from_slice(&crate::format::VERSION_V2.to_le_bytes());
        out[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        out[16..24].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        out[24..32].copy_from_slice(&(entries.len() as u64).to_le_bytes());
        out[32..40].copy_from_slice(&(tbl_off as u64).to_le_bytes());
        out[40..48].copy_from_slice(&(data_off as u64).to_le_bytes());
        out[48..56].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        out[56..88].copy_from_slice(&pay_sha);
        out[HEADER_SIZE..HEADER_SIZE + meta_bytes.len()].copy_from_slice(&meta_bytes);
        out[tbl_off..tbl_off + records.len()].copy_from_slice(&records);
        let mut h_sha = Sha256::new();
        h_sha.update(&out[0..88]);
        h_sha.update(&out[HEADER_SIZE..tbl_off]);
        h_sha.update(&out[tbl_off..tbl_off + records.len()]);
        out[88..120].copy_from_slice(&h_sha.finalize());
        out[data_off..].copy_from_slice(&payload);

        let model = RalphModel::from_file(RalphFile::from_bytes(out).unwrap()).unwrap();
        if !model.supports_batch_prefill() {
            return;
        }
        let tokens: Vec<u32> = (0..35).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
        let mut kv_bat = model.new_kv_cache(Some(max_pos)).unwrap();
        let mut ws_bat = model.new_workspace(&kv_bat).unwrap();
        model.prefill(&tokens, &mut kv_bat, &mut ws_bat).unwrap();

        let mut kv_seq = model.new_kv_cache(Some(max_pos)).unwrap();
        let mut ws_seq = model.new_workspace(&kv_seq).unwrap();
        for (i, &tid) in tokens.iter().enumerate() {
            model.forward_token(tid, &mut kv_seq, &mut ws_seq, i + 1 == tokens.len()).unwrap();
        }
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in ws_bat.logits.iter().zip(ws_seq.logits.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        // Compare per-256 INT8 batch prefill vs per-32 LUT sequential decode on random weights.
        assert!(cos > 0.9995, "Granite M=35 batch vs seq forward_token cos={cos:.6}");
    }
}
