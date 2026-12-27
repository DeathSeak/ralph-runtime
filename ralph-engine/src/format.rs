//! Zero-copy, bounds-checked `.ralph` v1/v2 (`RLPH0001`/`RLPH0002`) binary container loader.
//!
//! Validates untrusted files before exposing any tensor view:
//! - Magic, version, header size, 64-byte alignment, max metadata/tensor caps
//! - Checked arithmetic on all offsets/lengths (no integer overflow or OOB slices)
//! - Authenticated header+metadata+tensor-table SHA-256 (when populated in `reserved[0..32]`)
//! - Payload SHA-256 verification (Strict mode) or fast trusted open (`FastLocal` mode)
//! - Windows `FILE_SHARE_READ` mmap protection + `open_in_ram()` 64B-aligned SIGBUS-free option
//! - Overlapping tensor interval detection + semantic `RalphMetadata::validate()`
//! - Bitmask finite-scale verification (`(bits & 0x7C00) == 0x7C00`) + finite `F32`/`F16` checks

use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"RLPH0001";
pub const VERSION: u32 = 1;
pub const MAGIC_V2: &[u8; 8] = b"RLPH0002";
pub const VERSION_V2: u32 = 2;
pub const HEADER_SIZE: usize = 128;
pub const RECORD_SIZE: usize = 128;
pub const ALIGN_BYTES: usize = 64;
pub const MAX_METADATA_LEN: usize = 16 * 1024 * 1024;
pub const MAX_NUM_TENSORS: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    /// Full payload SHA-256 + parallel finite-scale & finite-F32/F16 validation.
    Strict,
    /// Verifies header/metadata/table structure (+ header SHA-256 if present) without hashing 170 MB payload.
    FastLocal,
}

#[derive(Debug, Clone, Copy)]
pub struct RalphOpenOptions {
    pub verify: VerifyMode,
    pub load_in_ram: bool,
}

impl Default for RalphOpenOptions {
    fn default() -> Self {
        Self {
            verify: VerifyMode::Strict,
            load_in_ram: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum TensorDtype {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
    Q2Arm10 = 3,
    Q2Arm10SparseRow = 4,
    Q2Arm7M8 = 5,
    Q2Arm10G256 = 6,
    Q2Arm7M8G256 = 7,
    Q6K = 8,
    Q4_0 = 9,
}

impl TensorDtype {
    pub fn from_u32(v: u32) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q8_0),
            3 => Ok(Self::Q2Arm10),
            4 => Ok(Self::Q2Arm10SparseRow),
            5 => Ok(Self::Q2Arm7M8),
            6 => Ok(Self::Q2Arm10G256),
            7 => Ok(Self::Q2Arm7M8G256),
            8 => Ok(Self::Q6K),
            9 => Ok(Self::Q4_0),
            other => Err(FormatError::InvalidDtype(other)),
        }
    }
}

#[derive(Debug)]
pub enum FormatError {
    Io(std::io::Error),
    NotRegularFile,
    TooShort { expected: usize, actual: usize },
    InvalidMagic([u8; 8]),
    UnsupportedVersion(u32),
    InvalidHeaderSize(u32),
    UnalignedOffset { label: &'static str, offset: u64 },
    OutOfBounds { label: &'static str },
    HeaderSha256Mismatch,
    Sha256Mismatch,
    InvalidUtf8(&'static str),
    InvalidMetadataJson(String),
    InvalidMetadata(String),
    InvalidDtype(u32),
    InvalidShape { name: String, msg: String },
    OverlappingTensors { first: String, second: String },
    NonFiniteScale { name: String, index: usize },
    DuplicateTensor(String),
    TensorNotFound(String),
    DtypeMismatch { name: String, expected: TensorDtype, actual: TensorDtype },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::NotRegularFile => write!(f, "Path is not a regular file"),
            Self::TooShort { expected, actual } => {
                write!(f, "File too short: need >= {expected} bytes, got {actual}")
            }
            Self::InvalidMagic(m) => write!(f, "Invalid magic bytes: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "Unsupported .ralph version: {v}"),
            Self::InvalidHeaderSize(h) => write!(f, "Invalid header size: {h} (expected 128)"),
            Self::UnalignedOffset { label, offset } => {
                write!(f, "Unaligned offset for {label}: {offset} (must be 64B aligned)")
            }
            Self::OutOfBounds { label } => write!(f, "Bounds/overflow error in {label}"),
            Self::HeaderSha256Mismatch => write!(f, "Header/metadata/table SHA-256 verification failed"),
            Self::Sha256Mismatch => write!(f, "Payload SHA-256 verification failed"),
            Self::InvalidUtf8(lbl) => write!(f, "Invalid UTF-8 in {lbl}"),
            Self::InvalidMetadataJson(e) => write!(f, "Invalid metadata JSON: {e}"),
            Self::InvalidMetadata(e) => write!(f, "Invalid model metadata: {e}"),
            Self::InvalidDtype(d) => write!(f, "Unknown tensor dtype id: {d}"),
            Self::InvalidShape { name, msg } => write!(f, "Invalid shape for tensor '{name}': {msg}"),
            Self::OverlappingTensors { first, second } => {
                write!(f, "Overlapping tensor payloads: '{first}' and '{second}'")
            }
            Self::NonFiniteScale { name, index } => {
                write!(f, "Non-finite value/scale in tensor '{name}' at index {index}")
            }
            Self::DuplicateTensor(n) => write!(f, "Duplicate tensor name: '{n}'"),
            Self::TensorNotFound(n) => write!(f, "Tensor not found: '{n}'"),
            Self::DtypeMismatch { name, expected, actual } => {
                write!(f, "Dtype mismatch for '{name}': expected {expected:?}, got {actual:?}")
            }
        }
    }
}

impl std::error::Error for FormatError {}

impl From<std::io::Error> for FormatError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

fn default_true() -> bool {
    true
}

fn default_one_f32() -> f32 {
    1.0
}

/// Model metadata deserialized from `.ralph` v1/v2 JSON header.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RalphMetadata {
    pub model_type: String,
    pub format_version: u32,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub swa_window_size: usize,
    pub global_attn_every: usize,
    pub use_block_attnres: bool,
    pub use_value_residual: bool,
    pub use_oga: bool,
    pub canon_sites: String,
    pub canon_kernel_size: usize,
    pub ffn_type: String,
    pub tie_word_embeddings: bool,
    pub quant_recipe: String,
    pub use_fullh: bool,
    pub rademacher_seed: u64,
    #[serde(default)]
    pub bos_token_id: u32,
    #[serde(default)]
    pub eos_token_id: u32,
    #[serde(default)]
    pub arch_ext: serde_json::Value,
    // `.ralph` v2 optional fields (v1 defaults preserve 100% compatibility)
    #[serde(default)]
    pub quant_group_size: usize,
    #[serde(default = "default_true")]
    pub use_qk_norm: bool,
    #[serde(default = "default_true")]
    pub use_sub_norm: bool,
    #[serde(default)]
    pub use_rope_on_global: bool,
    #[serde(default)]
    pub attention_multiplier: f32,
    #[serde(default = "default_one_f32")]
    pub embedding_multiplier: f32,
    #[serde(default = "default_one_f32")]
    pub residual_multiplier: f32,
    #[serde(default = "default_one_f32")]
    pub logits_scaling: f32,
}

impl RalphMetadata {
    /// Strict semantic validation rejecting degenerate, overflowing, or NaN-producing configs.
    pub fn validate(&self) -> Result<(), FormatError> {
        let err = |msg: &str| Err(FormatError::InvalidMetadata(msg.to_string()));
        if self.model_type != "ralph" && self.model_type != "granite" {
            return err("model_type must be 'ralph' or 'granite'");
        }
        if self.format_version != VERSION && self.format_version != VERSION_V2 {
            return err("format_version mismatch");
        }
        if self.model_type == "granite" && self.format_version != VERSION_V2 {
            return err("model_type='granite' requires format_version=2");
        }
        if self.quant_group_size != 0 && self.quant_group_size != 256 {
            return err("quant_group_size must be 0 (per-row) or 256");
        }
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.max_position_embeddings == 0
            || self.swa_window_size == 0
            || self.global_attn_every == 0
        {
            return err("all structural model dimensions must be > 0");
        }
        if self.vocab_size > 4_194_304
            || self.hidden_size > 65_536
            || self.intermediate_size > 262_144
            || self.num_hidden_layers > 1024
            || self.max_position_embeddings > 1_048_576
        {
            return err("structural model dimensions exceed safe upper bounds");
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return err("num_attention_heads must be divisible by num_key_value_heads");
        }
        let q_dim = self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| FormatError::InvalidMetadata("q_dim overflow".to_string()))?;
        let kv_dim = self
            .num_key_value_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| FormatError::InvalidMetadata("kv_dim overflow".to_string()))?;
        if q_dim > 65_536 || kv_dim > 65_536 {
            return err("q_dim/kv_dim exceed safe upper bounds");
        }
        if self.hidden_size % 32 != 0 || self.intermediate_size % 32 != 0 {
            return err("hidden_size and intermediate_size must be multiples of 32");
        }
        if self.quant_group_size == 256
            && (self.hidden_size % 256 != 0 || self.intermediate_size % 256 != 0 || q_dim % 256 != 0)
        {
            return err("hidden_size, intermediate_size, and q_dim must be multiples of 256 for quant_group_size=256");
        }
        if self.head_dim % 2 != 0 {
            return err("head_dim must be even");
        }
        if self.use_block_attnres && (self.num_hidden_layers % self.global_attn_every != 0) {
            return err("num_hidden_layers must be divisible by global_attn_every when use_block_attnres=true");
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return err("rms_norm_eps must be finite and > 0");
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return err("rope_theta must be finite and > 0");
        }
        if !self.attention_multiplier.is_finite() || self.attention_multiplier < 0.0 {
            return err("attention_multiplier must be finite and >= 0");
        }
        if !self.embedding_multiplier.is_finite() || self.embedding_multiplier <= 0.0 {
            return err("embedding_multiplier must be finite and > 0");
        }
        if !self.residual_multiplier.is_finite() || self.residual_multiplier <= 0.0 {
            return err("residual_multiplier must be finite and > 0");
        }
        if !self.logits_scaling.is_finite() || self.logits_scaling <= 0.0 {
            return err("logits_scaling must be finite and > 0");
        }
        if !matches!(
            self.canon_sites.as_str(),
            "abc" | "ab" | "ac" | "bc" | "a" | "b" | "c" | "none" | ""
        ) {
            return err("canon_sites must be one of '', 'none', 'a', 'b', 'c', 'ab', 'ac', 'bc', 'abc'");
        }
        if !self.canon_sites.is_empty() && self.canon_sites != "none" && self.canon_kernel_size != 4 {
            return err("canon_kernel_size must be 4 when canon_sites is enabled");
        }
        if self.ffn_type != "reglu2" && self.ffn_type != "swiglu" {
            return err("ffn_type must be 'reglu2' or 'swiglu'");
        }
        if self.quant_recipe != "hybrid_fullh_v_m8" {
            return err("quant_recipe must be 'hybrid_fullh_v_m8'");
        }
        if self.use_fullh {
            let is_fwht = |d: usize| {
                matches!(d, 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096)
                    || (d >= 64 && d.is_power_of_two())
                    || (d >= 256 && d % 256 == 0)
            };
            if !is_fwht(self.hidden_size) || !is_fwht(self.intermediate_size) || !is_fwht(q_dim) {
                return err("hidden_size/intermediate_size/q_dim unsupported by Full-Hadamard");
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: TensorDtype,
    pub ndim: usize,
    pub shape: [usize; 4],
    pub offset: usize,
    pub nbytes: usize,
}

/// Branchless IEEE-754 binary16 -> binary32 conversion matching hardware `F16C` (`vcvtph2ps`)
/// bit-for-bit, including `-0.0`, subnormals (`lzcnt`), `±Inf`, and sNaN quietening (`0x0040_0000`).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "f16c"))]
    {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::{_mm_cvtph_ps, _mm_cvtss_f32, _mm_cvtsi32_si128};
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtss_f32, _mm_cvtsi32_si128};
        // SAFETY: `target_feature = "f16c"` is verified at compile time.
        unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32))) }
    }
    #[cfg(not(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "f16c")))]
    {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let mant = (bits & 0x03FF) as u32;

        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            // Branchless subnormal normalization via leading_zeros (compiles to lzcnt on Kaby Lake)
            let shift = (mant as u16).leading_zeros() - 5; // mant in 1..=0x3FF -> lz in 6..=15 -> shift in 1..=10
            let norm_mant = (mant << shift) & 0x03FF;
            let f_exp = (127u32 - 14u32 - shift) << 23;
            return f32::from_bits(sign | f_exp | (norm_mant << 13));
        } else if exp == 31 {
            if mant == 0 {
                return f32::from_bits(sign | 0x7F80_0000);
            }
            // Quiet NaN bit (0x0040_0000) matches hardware F16C vcvtph2ps
            return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
        }
        let f_exp = (exp + (127 - 15)) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

/// Exact IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even, matching hardware
/// `F16C` (`vcvtps2ph` with `_MM_FROUND_TO_NEAREST_INT`) including `-0.0`, subnormals, `±Inf`, and qNaN.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "f16c"))]
    {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::{_mm_cvtps_ph, _mm_cvtsi128_si32, _mm_set_ss, _MM_FROUND_TO_NEAREST_INT};
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::{_mm_cvtps_ph, _mm_cvtsi128_si32, _mm_set_ss, _MM_FROUND_TO_NEAREST_INT};
        // SAFETY: `target_feature = "f16c"` is verified at compile time.
        unsafe { _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(val), _MM_FROUND_TO_NEAREST_INT)) as u16 }
    }
    #[cfg(not(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "f16c")))]
    {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;

        if exp == 0xFF {
            if mant == 0 {
                return sign | 0x7C00; // ±Inf
            }
            // Quiet NaN preserving payload bits
            let payload = (mant >> 13) as u16;
            return sign | 0x7E00 | payload;
        }

        let unbiased = exp - 127;
        if unbiased > 15 {
            return sign | 0x7C00; // Overflow -> ±Inf
        }
        if unbiased >= -14 {
            // Normal binary16
            let h_exp = (unbiased + 15) as u32;
            let round_bit = 1u32 << 12;
            let sticky = mant & ((1u32 << 13) - 1);
            let mut h_mant = mant >> 13;
            if sticky > round_bit || (sticky == round_bit && (h_mant & 1) != 0) {
                h_mant += 1;
            }
            let combined = (h_exp << 10) + h_mant;
            if combined >= 0x7C00 {
                return sign | 0x7C00;
            }
            return sign | (combined as u16);
        }
        if unbiased >= -25 {
            // Subnormal binary16 (or rounds up to smallest normal 2^-14)
            let full_mant = mant | 0x0080_0000;
            let shift = (-14 - unbiased + 13) as u32; // in 14..=24
            let half = 1u32 << (shift - 1);
            let mask = (1u32 << shift) - 1;
            let rem = full_mant & mask;
            let mut h_mant = full_mant >> shift;
            if rem > half || (rem == half && (h_mant & 1) != 0) {
                h_mant += 1;
            }
            return sign | (h_mant as u16);
        }
        // Underflow to ±0.0
        sign
    }
}

#[inline]
pub fn align_up(n: usize, align: usize) -> Result<usize, FormatError> {
    if align == 0 {
        return Err(FormatError::OutOfBounds { label: "align_up_zero" });
    }
    let rem = n % align;
    if rem == 0 {
        Ok(n)
    } else {
        n.checked_add(align - rem)
            .ok_or(FormatError::OutOfBounds { label: "align_up" })
    }
}

/// Fast bitmask finite check for IEEE-754 binary16 scales: `(bits & 0x7C00) == 0x7C00` iff Inf/NaN.
pub fn check_f16_scales_finite(name: &str, bytes: &[u8]) -> Result<(), FormatError> {
    if bytes.len() % 2 != 0 {
        return Err(FormatError::OutOfBounds { label: "f16_odd_bytes" });
    }
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        if (bits & 0x7C00) == 0x7C00 {
            return Err(FormatError::NonFiniteScale {
                name: name.to_string(),
                index: idx,
            });
        }
    }
    Ok(())
}

/// Zero-copy view of a `Q2_ARM10` tiled tensor (`[O, K]`). Slice pointers are 1B-aligned (use unaligned SIMD loads).
#[derive(Debug, Clone, Copy)]
pub struct Q2Arm10View<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub out_pad: usize,
    pub n_tiles: usize,
    pub k_bytes: usize,
    pub weights: &'a [u8],
    pub scales_f16_bytes: &'a [u8],
}

impl<'a> Q2Arm10View<'a> {
    /// Checked single-source-of-truth constructor used by both `RalphFile` and C-ABI FFI.
    pub fn from_raw(raw: &'a [u8], out_dim: usize, in_dim: usize, verify_scales: bool) -> Result<Self, FormatError> {
        if out_dim == 0 || in_dim == 0 || in_dim % 4 != 0 {
            return Err(FormatError::InvalidShape {
                name: "Q2_ARM10".into(),
                msg: format!("expected [O>0, K>0 & K%4==0], got [{out_dim}, {in_dim}]"),
            });
        }
        let out_pad = align_up(out_dim, 32)?;
        let n_tiles = out_pad / 32;
        let k_bytes = in_dim / 4;
        let w_bytes = n_tiles
            .checked_mul(k_bytes)
            .and_then(|v| v.checked_mul(32))
            .ok_or(FormatError::OutOfBounds { label: "q2_arm10_weights" })?;
        let w_padded = align_up(w_bytes, ALIGN_BYTES)?;
        let s_bytes = out_pad
            .checked_mul(2)
            .ok_or(FormatError::OutOfBounds { label: "q2_arm10_scales" })?;
        let need = w_padded
            .checked_add(s_bytes)
            .ok_or(FormatError::OutOfBounds { label: "q2_arm10_total" })?;
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "q2_arm10_slice" });
        }
        let scales = &raw[w_padded..w_padded + s_bytes];
        if verify_scales {
            check_f16_scales_finite("Q2_ARM10", scales)?;
        }
        Ok(Self {
            out_dim,
            in_dim,
            out_pad,
            n_tiles,
            k_bytes,
            weights: &raw[..w_bytes],
            scales_f16_bytes: scales,
        })
    }
}

/// Zero-copy view of a `Q2_ARM10_SPARSE_ROW` row-contiguous tensor (`[O, K]` for `W_up`).
#[derive(Debug, Clone, Copy)]
pub struct Q2Arm10SparseRowView<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub row_stride: usize,
    pub weights: &'a [u8],
    pub scales_f16_bytes: &'a [u8],
}

impl<'a> Q2Arm10SparseRowView<'a> {
    pub fn from_raw(raw: &'a [u8], out_dim: usize, in_dim: usize, verify_scales: bool) -> Result<Self, FormatError> {
        if out_dim == 0 || in_dim == 0 || in_dim % 4 != 0 {
            return Err(FormatError::InvalidShape {
                name: "Q2_ARM10_SPARSE_ROW".into(),
                msg: format!("expected [O>0, K>0 & K%4==0], got [{out_dim}, {in_dim}]"),
            });
        }
        let row_stride = align_up(in_dim / 4, 4)?;
        let w_bytes = out_dim
            .checked_mul(row_stride)
            .ok_or(FormatError::OutOfBounds { label: "q2_sparse_weights" })?;
        let w_padded = align_up(w_bytes, ALIGN_BYTES)?;
        let s_bytes = out_dim
            .checked_mul(2)
            .ok_or(FormatError::OutOfBounds { label: "q2_sparse_scales" })?;
        let need = w_padded
            .checked_add(s_bytes)
            .ok_or(FormatError::OutOfBounds { label: "q2_sparse_total" })?;
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "q2_sparse_slice" });
        }
        let scales = &raw[w_padded..w_padded + s_bytes];
        if verify_scales {
            check_f16_scales_finite("Q2_ARM10_SPARSE_ROW", scales)?;
        }
        Ok(Self {
            out_dim,
            in_dim,
            row_stride,
            weights: &raw[..w_bytes],
            scales_f16_bytes: scales,
        })
    }
}

/// Zero-copy view of a `Q2_ARM10_G256` tiled tensor (`[O, K]`, group size 256).
/// Scales are tiled as `[n_tiles, n_groups, 32]` FP16 matching `pack_ralph.py::_pack_scales_g256_tiled`.
#[derive(Debug, Clone, Copy)]
pub struct Q2Arm10G256View<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub out_pad: usize,
    pub n_tiles: usize,
    pub k_bytes: usize,
    pub n_groups: usize,
    pub weights: &'a [u8],
    pub scales_f16_bytes: &'a [u8],
}

impl<'a> Q2Arm10G256View<'a> {
    pub fn from_raw(raw: &'a [u8], out_dim: usize, in_dim: usize, verify_scales: bool) -> Result<Self, FormatError> {
        if out_dim == 0 || in_dim == 0 || in_dim % 256 != 0 {
            return Err(FormatError::InvalidShape {
                name: "Q2_ARM10_G256".into(),
                msg: format!("expected [O>0, K>0 & K%256==0], got [{out_dim}, {in_dim}]"),
            });
        }
        let out_pad = align_up(out_dim, 32)?;
        let n_tiles = out_pad / 32;
        let k_bytes = in_dim / 4;
        let n_groups = in_dim / 256;
        let w_bytes = n_tiles
            .checked_mul(k_bytes)
            .and_then(|v| v.checked_mul(32))
            .ok_or(FormatError::OutOfBounds { label: "q2_arm10_g256_weights" })?;
        let w_padded = align_up(w_bytes, ALIGN_BYTES)?;
        let s_bytes = n_tiles
            .checked_mul(n_groups)
            .and_then(|v| v.checked_mul(32 * 2))
            .ok_or(FormatError::OutOfBounds { label: "q2_arm10_g256_scales" })?;
        let need = w_padded
            .checked_add(s_bytes)
            .ok_or(FormatError::OutOfBounds { label: "q2_arm10_g256_total" })?;
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "q2_arm10_g256_slice" });
        }
        let scales = &raw[w_padded..w_padded + s_bytes];
        if verify_scales {
            check_f16_scales_finite("Q2_ARM10_G256", scales)?;
        }
        Ok(Self {
            out_dim,
            in_dim,
            out_pad,
            n_tiles,
            k_bytes,
            n_groups,
            weights: &raw[..w_bytes],
            scales_f16_bytes: scales,
        })
    }
}

/// Zero-copy view of a `Q2_ARM7_M8_G256` tiled tensor (`[O, K]` for `v_proj`, group size 256).
#[derive(Debug, Clone, Copy)]
pub struct Q2Arm7M8G256View<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub out_pad: usize,
    pub n_tiles: usize,
    pub k_bytes: usize,
    pub k_groups: usize,
    pub n_groups: usize,
    pub weights: &'a [u8],
    pub polarity_u32_bytes: &'a [u8],
    pub scales_f16_bytes: &'a [u8],
}

impl<'a> Q2Arm7M8G256View<'a> {
    pub fn from_raw(raw: &'a [u8], out_dim: usize, in_dim: usize, verify_scales: bool) -> Result<Self, FormatError> {
        if out_dim == 0 || in_dim == 0 || in_dim % 256 != 0 {
            return Err(FormatError::InvalidShape {
                name: "Q2_ARM7_M8_G256".into(),
                msg: format!("expected [O>0, K>0 & K%256==0], got [{out_dim}, {in_dim}]"),
            });
        }
        let out_pad = align_up(out_dim, 32)?;
        let n_tiles = out_pad / 32;
        let k_bytes = in_dim / 4;
        let k_groups = in_dim / 8;
        let n_groups = in_dim / 256;
        let w_bytes = n_tiles
            .checked_mul(k_bytes)
            .and_then(|v| v.checked_mul(32))
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_g256_weights" })?;
        let w_padded = align_up(w_bytes, ALIGN_BYTES)?;
        let p_bytes = n_tiles
            .checked_mul(k_groups)
            .and_then(|v| v.checked_mul(4))
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_g256_polarity" })?;
        let p_padded = align_up(p_bytes, ALIGN_BYTES)?;
        let s_bytes = n_tiles
            .checked_mul(n_groups)
            .and_then(|v| v.checked_mul(32 * 2))
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_g256_scales" })?;
        let s_off = w_padded
            .checked_add(p_padded)
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_g256_s_off" })?;
        let need = s_off
            .checked_add(s_bytes)
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_g256_total" })?;
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "q2_arm7_g256_slice" });
        }
        let scales = &raw[s_off..s_off + s_bytes];
        if verify_scales {
            check_f16_scales_finite("Q2_ARM7_M8_G256", scales)?;
        }
        Ok(Self {
            out_dim,
            in_dim,
            out_pad,
            n_tiles,
            k_bytes,
            k_groups,
            n_groups,
            weights: &raw[..w_bytes],
            polarity_u32_bytes: &raw[w_padded..w_padded + p_bytes],
            scales_f16_bytes: scales,
        })
    }
}

/// Zero-copy view of a `Q2_ARM7_M8` tiled tensor (`[O, K]` for `v_proj`).
#[derive(Debug, Clone, Copy)]
pub struct Q2Arm7M8View<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub out_pad: usize,
    pub n_tiles: usize,
    pub k_bytes: usize,
    pub k_groups: usize,
    pub weights: &'a [u8],
    pub polarity_u32_bytes: &'a [u8],
    pub scales_f16_bytes: &'a [u8],
}

impl<'a> Q2Arm7M8View<'a> {
    pub fn from_raw(raw: &'a [u8], out_dim: usize, in_dim: usize, verify_scales: bool) -> Result<Self, FormatError> {
        if out_dim == 0 || in_dim == 0 || in_dim % 8 != 0 {
            return Err(FormatError::InvalidShape {
                name: "Q2_ARM7_M8".into(),
                msg: format!("expected [O>0, K>0 & K%8==0], got [{out_dim}, {in_dim}]"),
            });
        }
        let out_pad = align_up(out_dim, 32)?;
        let n_tiles = out_pad / 32;
        let k_bytes = in_dim / 4;
        let k_groups = in_dim / 8;

        let w_bytes = n_tiles
            .checked_mul(k_bytes)
            .and_then(|v| v.checked_mul(32))
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_weights" })?;
        let w_padded = align_up(w_bytes, ALIGN_BYTES)?;
        let p_bytes = n_tiles
            .checked_mul(k_groups)
            .and_then(|v| v.checked_mul(4))
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_polarity" })?;
        let p_padded = align_up(p_bytes, ALIGN_BYTES)?;
        let s_bytes = out_pad
            .checked_mul(2)
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_scales" })?;
        let s_off = w_padded
            .checked_add(p_padded)
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_s_off" })?;
        let need = s_off
            .checked_add(s_bytes)
            .ok_or(FormatError::OutOfBounds { label: "q2_arm7_total" })?;
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "q2_arm7_slice" });
        }
        let scales = &raw[s_off..s_off + s_bytes];
        if verify_scales {
            check_f16_scales_finite("Q2_ARM7_M8", scales)?;
        }
        Ok(Self {
            out_dim,
            in_dim,
            out_pad,
            n_tiles,
            k_bytes,
            k_groups,
            weights: &raw[..w_bytes],
            polarity_u32_bytes: &raw[w_padded..w_padded + p_bytes],
            scales_f16_bytes: scales,
        })
    }
}

/// Zero-copy view of a 64B-row-aligned `Q8_0` tensor (`[O, K]` for `embed_tokens` / `lm_head`).
#[derive(Debug, Clone, Copy)]
pub struct Q8_0View<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub n_blocks: usize,
    pub row_stride: usize,
    pub data: &'a [u8],
}

impl<'a> Q8_0View<'a> {
    pub fn from_raw(raw: &'a [u8], out_dim: usize, in_dim: usize, verify_scales: bool) -> Result<Self, FormatError> {
        if out_dim == 0 || in_dim == 0 || in_dim % 32 != 0 {
            return Err(FormatError::InvalidShape {
                name: "Q8_0".into(),
                msg: format!("expected [O>0, K>0 & K%32==0], got [{out_dim}, {in_dim}]"),
            });
        }
        let n_blocks = in_dim / 32;
        let scale_bytes = n_blocks
            .checked_mul(2)
            .ok_or(FormatError::OutOfBounds { label: "q8_0_scale_bytes" })?;
        let unaligned_stride = in_dim
            .checked_add(scale_bytes)
            .ok_or(FormatError::OutOfBounds { label: "q8_0_row_stride" })?;
        let row_stride = align_up(unaligned_stride, ALIGN_BYTES)?;
        let need = out_dim
            .checked_mul(row_stride)
            .ok_or(FormatError::OutOfBounds { label: "q8_0_total" })?;
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "q8_0_slice" });
        }
        let data = &raw[..need];
        if verify_scales {
            if out_dim >= 1024 {
                (0..out_dim).into_par_iter().try_for_each(|r| {
                    let row = &data[r * row_stride..(r + 1) * row_stride];
                    check_f16_scales_finite("Q8_0", &row[in_dim..in_dim + scale_bytes])
                })?;
            } else {
                for r in 0..out_dim {
                    let row = &data[r * row_stride..(r + 1) * row_stride];
                    check_f16_scales_finite("Q8_0", &row[in_dim..in_dim + scale_bytes])?;
                }
            }
        }
        Ok(Self {
            out_dim,
            in_dim,
            n_blocks,
            row_stride,
            data,
        })
    }
}

/// Zero-copy view of a 64B-row-aligned `Q4_0` tensor (`[O, K]`, 4.50 bpw).
#[derive(Debug, Clone, Copy)]
pub struct Q4_0View<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub n_blocks: usize,
    pub row_stride: usize,
    pub data: &'a [u8],
}

impl<'a> Q4_0View<'a> {
    pub fn from_raw(raw: &'a [u8], out_dim: usize, in_dim: usize, verify_scales: bool) -> Result<Self, FormatError> {
        if out_dim == 0 || in_dim == 0 || in_dim % 32 != 0 {
            return Err(FormatError::InvalidShape {
                name: "Q4_0".into(),
                msg: format!("expected [O>0, K>0 & K%32==0], got [{out_dim}, {in_dim}]"),
            });
        }
        let n_blocks = in_dim / 32;
        let half_k = in_dim / 2;
        let scale_bytes = n_blocks
            .checked_mul(2)
            .ok_or(FormatError::OutOfBounds { label: "q4_0_scale_bytes" })?;
        let unaligned_stride = half_k
            .checked_add(scale_bytes)
            .ok_or(FormatError::OutOfBounds { label: "q4_0_row_stride" })?;
        let row_stride = align_up(unaligned_stride, ALIGN_BYTES)?;
        let need = out_dim
            .checked_mul(row_stride)
            .ok_or(FormatError::OutOfBounds { label: "q4_0_total" })?;
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "q4_0_slice" });
        }
        let data = &raw[..need];
        if verify_scales {
            if out_dim >= 1024 {
                (0..out_dim).into_par_iter().try_for_each(|r| {
                    let row = &data[r * row_stride..(r + 1) * row_stride];
                    check_f16_scales_finite("Q4_0", &row[half_k..half_k + scale_bytes])
                })?;
            } else {
                for r in 0..out_dim {
                    let row = &data[r * row_stride..(r + 1) * row_stride];
                    check_f16_scales_finite("Q4_0", &row[half_k..half_k + scale_bytes])?;
                }
            }
        }
        Ok(Self {
            out_dim,
            in_dim,
            n_blocks,
            row_stride,
            data,
        })
    }
}

/// Zero-copy view of a 64B-row-aligned row-split `Q6_K` tensor (`[O, K]`, 6.5625 bpw, `K % 256 == 0`).
#[derive(Debug, Clone, Copy)]
pub struct Q6KView<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub n_blocks32: usize,
    pub n_sb16: usize,
    pub n_super: usize,
    pub row_stride: usize,
    pub data: &'a [u8],
}

impl<'a> Q6KView<'a> {
    pub fn from_raw(raw: &'a [u8], out_dim: usize, in_dim: usize, verify_scales: bool) -> Result<Self, FormatError> {
        if out_dim == 0 || in_dim == 0 || in_dim % 256 != 0 {
            return Err(FormatError::InvalidShape {
                name: "Q6_K".into(),
                msg: format!("expected [O>0, K>0 & K%256==0], got [{out_dim}, {in_dim}]"),
            });
        }
        let n_blocks32 = in_dim / 32;
        let n_sb16 = in_dim / 16;
        let n_super = in_dim / 256;
        let off_d = (13 * in_dim) / 16;
        let d_bytes = n_super
            .checked_mul(2)
            .ok_or(FormatError::OutOfBounds { label: "q6_k_d_bytes" })?;
        let unaligned_stride = off_d
            .checked_add(d_bytes)
            .ok_or(FormatError::OutOfBounds { label: "q6_k_row_stride" })?;
        let row_stride = align_up(unaligned_stride, ALIGN_BYTES)?;
        let need = out_dim
            .checked_mul(row_stride)
            .ok_or(FormatError::OutOfBounds { label: "q6_k_total" })?;
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "q6_k_slice" });
        }
        let data = &raw[..need];
        if verify_scales {
            if out_dim >= 1024 {
                (0..out_dim).into_par_iter().try_for_each(|r| {
                    let row = &data[r * row_stride..(r + 1) * row_stride];
                    check_f16_scales_finite("Q6_K", &row[off_d..off_d + d_bytes])
                })?;
            } else {
                for r in 0..out_dim {
                    let row = &data[r * row_stride..(r + 1) * row_stride];
                    check_f16_scales_finite("Q6_K", &row[off_d..off_d + d_bytes])?;
                }
            }
        }
        Ok(Self {
            out_dim,
            in_dim,
            n_blocks32,
            n_sb16,
            n_super,
            row_stride,
            data,
        })
    }
}

/// Polymorphic view for embedding / lm_head weights (`Q8_0`, `Q6_K`, or `Q4_0`).
#[derive(Debug, Clone, Copy)]
pub enum HeadWeightView<'a> {
    Q8_0(Q8_0View<'a>),
    Q6K(Q6KView<'a>),
    Q4_0(Q4_0View<'a>),
}

/// Zero-copy view of an `F32` tensor.
#[derive(Debug, Clone, Copy)]
pub struct F32View<'a> {
    pub shape: [usize; 4],
    pub ndim: usize,
    pub bytes: &'a [u8],
}

impl<'a> F32View<'a> {
    pub fn len(&self) -> usize {
        self.bytes.len() / 4
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let n = self.len();
        if n == 0 {
            return Vec::new();
        }
        #[cfg(target_endian = "little")]
        {
            let mut out = vec![0.0f32; n];
            // SAFETY: `self.bytes.len() >= n * 4` and `out.as_mut_ptr()` is valid & non-overlapping.
            unsafe {
                std::ptr::copy_nonoverlapping(self.bytes.as_ptr(), out.as_mut_ptr() as *mut u8, n * 4);
            }
            out
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = Vec::with_capacity(n);
            for chunk in self.bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            out
        }
    }
}

/// Zero-copy view of an `F16` tensor.
#[derive(Debug, Clone, Copy)]
pub struct F16View<'a> {
    pub shape: [usize; 4],
    pub ndim: usize,
    pub bytes: &'a [u8],
}

impl<'a> F16View<'a> {
    pub fn len(&self) -> usize {
        self.bytes.len() / 2
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// 64-byte aligned owned buffer for `open_in_ram()` (100% SIGBUS/TOCTOU-immune).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64([u8; 64]);

struct AlignedBytes {
    blocks: Vec<Align64>,
    len: usize,
}

impl AlignedBytes {
    fn from_reader(mut file: File, len: usize) -> Result<Self, FormatError> {
        let n_blocks = len.div_ceil(64);
        let req_bytes = n_blocks.checked_mul(64).ok_or_else(|| {
            FormatError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "AlignedBytes length overflow",
            ))
        })?;
        let mut blocks: Vec<Align64> = Vec::new();
        blocks.try_reserve_exact(n_blocks).map_err(|_| {
            FormatError::Io(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                format!("Failed to reserve {req_bytes} bytes for open_in_ram"),
            ))
        })?;
        // Zero-initialize all blocks before forming `&mut [u8]` so no uninitialized memory is exposed.
        blocks.resize(n_blocks, Align64([0u8; 64]));
        if len > 0 {
            // SAFETY: `blocks` is initialized for `n_blocks * 64 >= len` bytes; `[..len]` is valid `&mut [u8]`.
            let dst = unsafe { std::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut u8, len) };
            file.read_exact(dst)?;
        }
        Ok(Self { blocks, len })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.len <= self.blocks.len() * 64`.
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr() as *const u8, self.len) }
    }
}

enum Backing {
    Mmap(Mmap),
    AlignedOwned(AlignedBytes),
    Owned(Vec<u8>),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::AlignedOwned(a) => a.as_slice(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Validated `.ralph` v1 file handle backed by zero-copy `mmap` or 64B-aligned RAM buffer.
pub struct RalphFile {
    backing: Backing,
    pub metadata: RalphMetadata,
    pub data_offset: usize,
    pub data_len: usize,
    pub payload_sha256: [u8; 32],
    tensors: HashMap<String, TensorInfo>,
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, FormatError> {
    let end = off.checked_add(4).ok_or(FormatError::OutOfBounds { label: "read_u32_le" })?;
    let s = buf.get(off..end).ok_or(FormatError::OutOfBounds { label: "read_u32_le" })?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, FormatError> {
    let end = off.checked_add(8).ok_or(FormatError::OutOfBounds { label: "read_u64_le" })?;
    let s = buf.get(off..end).ok_or(FormatError::OutOfBounds { label: "read_u64_le" })?;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn open_readonly_file(path: &Path) -> Result<(File, usize), FormatError> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    // On Windows, deny FILE_SHARE_WRITE and FILE_SHARE_DELETE while mapped to close concurrent-mutation UB!
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.share_mode(1); // FILE_SHARE_READ only
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(FormatError::NotRegularFile);
    }
    let len = usize::try_from(meta.len()).map_err(|_| FormatError::OutOfBounds { label: "file_len" })?;
    if len < HEADER_SIZE {
        return Err(FormatError::TooShort {
            expected: HEADER_SIZE,
            actual: len,
        });
    }
    Ok((file, len))
}

impl RalphFile {
    /// Open and strictly validate a `.ralph` v1 file via read-only `mmap`.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        Self::open_with_options(path, RalphOpenOptions::default())
    }

    /// Open a `.ralph` v1 file into a 64B-aligned owned RAM buffer (zero SIGBUS/TOCTOU risk).
    pub fn open_in_ram<P: AsRef<Path>>(path: P, verify: VerifyMode) -> Result<Self, FormatError> {
        Self::open_with_options(path, RalphOpenOptions { verify, load_in_ram: true })
    }

    /// Open with explicit verification and RAM/mmap backing options.
    pub fn open_with_options<P: AsRef<Path>>(path: P, opts: RalphOpenOptions) -> Result<Self, FormatError> {
        let (file, len) = open_readonly_file(path.as_ref())?;
        let backing = if opts.load_in_ram {
            Backing::AlignedOwned(AlignedBytes::from_reader(file, len)?)
        } else {
            // SAFETY: File is a regular file opened read-only (with FILE_SHARE_READ on Windows).
            let mmap = unsafe { Mmap::map(&file)? };
            Backing::Mmap(mmap)
        };
        Self::parse(backing, opts.verify)
    }

    /// Parse and strictly validate a `.ralph` v1 buffer in memory (used by tests).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, FormatError> {
        Self::parse(Backing::Owned(bytes), VerifyMode::Strict)
    }

    fn parse(backing: Backing, verify: VerifyMode) -> Result<Self, FormatError> {
        let buf = backing.as_slice();
        if buf.len() < HEADER_SIZE {
            return Err(FormatError::TooShort {
                expected: HEADER_SIZE,
                actual: buf.len(),
            });
        }

        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        let version = read_u32_le(buf, 8)?;
        if (&magic == MAGIC && version == VERSION) || (&magic == MAGIC_V2 && version == VERSION_V2) {
            // valid v1 or v2 header
        } else if &magic != MAGIC && &magic != MAGIC_V2 {
            return Err(FormatError::InvalidMagic(magic));
        } else {
            return Err(FormatError::UnsupportedVersion(version));
        }
        let header_size = read_u32_le(buf, 12)?;
        if header_size as usize != HEADER_SIZE {
            return Err(FormatError::InvalidHeaderSize(header_size));
        }

        let metadata_len_u64 = read_u64_le(buf, 16)?;
        let num_tensors_u64 = read_u64_le(buf, 24)?;
        let tensor_table_offset_u64 = read_u64_le(buf, 32)?;
        let data_offset_u64 = read_u64_le(buf, 40)?;
        let data_len_u64 = read_u64_le(buf, 48)?;

        let mut payload_sha256 = [0u8; 32];
        payload_sha256.copy_from_slice(&buf[56..88]);
        let mut header_sha256 = [0u8; 32];
        header_sha256.copy_from_slice(&buf[88..120]);

        if tensor_table_offset_u64 % (ALIGN_BYTES as u64) != 0 {
            return Err(FormatError::UnalignedOffset {
                label: "tensor_table_offset",
                offset: tensor_table_offset_u64,
            });
        }
        if data_offset_u64 % (ALIGN_BYTES as u64) != 0 {
            return Err(FormatError::UnalignedOffset {
                label: "data_offset",
                offset: data_offset_u64,
            });
        }

        let metadata_len = usize::try_from(metadata_len_u64)
            .map_err(|_| FormatError::OutOfBounds { label: "metadata_len" })?;
        if metadata_len > MAX_METADATA_LEN {
            return Err(FormatError::OutOfBounds { label: "metadata_len_cap" });
        }
        let num_tensors = usize::try_from(num_tensors_u64)
            .map_err(|_| FormatError::OutOfBounds { label: "num_tensors" })?;
        if num_tensors > MAX_NUM_TENSORS {
            return Err(FormatError::OutOfBounds { label: "num_tensors_cap" });
        }
        let tensor_table_offset = usize::try_from(tensor_table_offset_u64)
            .map_err(|_| FormatError::OutOfBounds { label: "tensor_table_offset" })?;
        let data_offset = usize::try_from(data_offset_u64)
            .map_err(|_| FormatError::OutOfBounds { label: "data_offset" })?;
        let data_len = usize::try_from(data_len_u64)
            .map_err(|_| FormatError::OutOfBounds { label: "data_len" })?;

        let meta_end = HEADER_SIZE
            .checked_add(metadata_len)
            .ok_or(FormatError::OutOfBounds { label: "metadata_end" })?;
        if meta_end > tensor_table_offset || tensor_table_offset > buf.len() {
            return Err(FormatError::OutOfBounds { label: "metadata" });
        }

        let table_bytes = num_tensors
            .checked_mul(RECORD_SIZE)
            .ok_or(FormatError::OutOfBounds { label: "tensor_table_size" })?;
        let table_end = tensor_table_offset
            .checked_add(table_bytes)
            .ok_or(FormatError::OutOfBounds { label: "tensor_table_end" })?;
        if table_end > data_offset || data_offset > buf.len() {
            return Err(FormatError::OutOfBounds { label: "tensor_table" });
        }

        let data_end = data_offset
            .checked_add(data_len)
            .ok_or(FormatError::OutOfBounds { label: "data_end" })?;
        if data_end > buf.len() {
            return Err(FormatError::OutOfBounds { label: "payload" });
        }

        // Verify authenticated header+metadata+tensor-table SHA-256:
        // Required (must be non-zero and valid) in Strict mode; verified if populated in FastLocal.
        let hdr_nonzero = header_sha256.iter().any(|&b| b != 0);
        if verify == VerifyMode::Strict && !hdr_nonzero {
            return Err(FormatError::HeaderSha256Mismatch);
        }
        if hdr_nonzero {
            let mut h = Sha256::new();
            h.update(&buf[0..88]);
            h.update(&buf[HEADER_SIZE..tensor_table_offset]);
            h.update(&buf[tensor_table_offset..table_end]);
            let actual_hdr: [u8; 32] = h.finalize().into();
            if actual_hdr != header_sha256 {
                return Err(FormatError::HeaderSha256Mismatch);
            }
        }

        // Verify full payload SHA-256 in Strict mode
        if verify == VerifyMode::Strict {
            let mut hasher = Sha256::new();
            hasher.update(&buf[data_offset..data_end]);
            let actual: [u8; 32] = hasher.finalize().into();
            if actual != payload_sha256 {
                return Err(FormatError::Sha256Mismatch);
            }
        }

        let meta_str = std::str::from_utf8(&buf[HEADER_SIZE..meta_end])
            .map_err(|_| FormatError::InvalidUtf8("metadata"))?;
        let metadata: RalphMetadata = serde_json::from_str(meta_str)
            .map_err(|e| FormatError::InvalidMetadataJson(e.to_string()))?;
        if metadata.format_version != version {
            return Err(FormatError::UnsupportedVersion(metadata.format_version));
        }

        let mut tensors = HashMap::with_capacity(num_tensors);
        let mut intervals: Vec<(usize, usize, String)> = Vec::with_capacity(num_tensors);

        for i in 0..num_tensors {
            let rec_off = tensor_table_offset + i * RECORD_SIZE;
            let name_len = read_u32_le(buf, rec_off)? as usize;
            let dtype = TensorDtype::from_u32(read_u32_le(buf, rec_off + 4)?)?;
            let ndim = read_u32_le(buf, rec_off + 8)? as usize;
            if name_len == 0 || name_len > 64 {
                return Err(FormatError::OutOfBounds { label: "tensor_name_len" });
            }
            if ndim == 0 || ndim > 4 {
                return Err(FormatError::OutOfBounds { label: "tensor_ndim" });
            }
            let mut shape = [0usize; 4];
            for d in 0..4 {
                let dim_u64 = read_u64_le(buf, rec_off + 12 + d * 8)?;
                shape[d] = usize::try_from(dim_u64)
                    .map_err(|_| FormatError::OutOfBounds { label: "tensor_shape" })?;
                if d < ndim && shape[d] == 0 {
                    return Err(FormatError::OutOfBounds { label: "tensor_zero_dim" });
                }
                if d >= ndim && shape[d] != 0 {
                    return Err(FormatError::OutOfBounds { label: "tensor_unused_dim_nonzero" });
                }
            }
            let offset_u64 = read_u64_le(buf, rec_off + 44)?;
            let nbytes_u64 = read_u64_le(buf, rec_off + 52)?;
            if offset_u64 % (ALIGN_BYTES as u64) != 0 {
                return Err(FormatError::UnalignedOffset {
                    label: "tensor_offset",
                    offset: offset_u64,
                });
            }
            let offset = usize::try_from(offset_u64)
                .map_err(|_| FormatError::OutOfBounds { label: "tensor_offset" })?;
            let nbytes = usize::try_from(nbytes_u64)
                .map_err(|_| FormatError::OutOfBounds { label: "tensor_nbytes" })?;
            let t_end = offset
                .checked_add(nbytes)
                .ok_or(FormatError::OutOfBounds { label: "tensor_end" })?;
            if t_end > data_len {
                return Err(FormatError::OutOfBounds { label: "tensor_payload" });
            }

            let name_bytes = &buf[rec_off + 60..rec_off + 60 + name_len];
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| FormatError::InvalidUtf8("tensor_name"))?
                .to_string();
            if tensors.contains_key(&name) {
                return Err(FormatError::DuplicateTensor(name));
            }
            intervals.push((offset, t_end, name.clone()));
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dtype,
                    ndim,
                    shape,
                    offset,
                    nbytes,
                },
            );
        }

        // Sweep-line O(N log N) overlapping-tensor check
        intervals.sort_unstable_by_key(|v| v.0);
        for w in intervals.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(FormatError::OverlappingTensors {
                    first: w[0].2.clone(),
                    second: w[1].2.clone(),
                });
            }
        }

        let ralph = Self {
            backing,
            metadata,
            data_offset,
            data_len,
            payload_sha256,
            tensors,
        };

        // Validate every tensor's internal layout (and finite values/scales in Strict mode)
        let check_values = verify == VerifyMode::Strict;
        for info in ralph.tensors.values() {
            let raw = ralph.tensor_bytes(info);
            match info.dtype {
                TensorDtype::Q2Arm10 => {
                    if info.ndim != 2 {
                        return Err(FormatError::InvalidShape { name: info.name.clone(), msg: "expected 2D".into() });
                    }
                    let _ = Q2Arm10View::from_raw(raw, info.shape[0], info.shape[1], check_values)?;
                }
                TensorDtype::Q2Arm10SparseRow => {
                    if info.ndim != 2 {
                        return Err(FormatError::InvalidShape { name: info.name.clone(), msg: "expected 2D".into() });
                    }
                    let _ = Q2Arm10SparseRowView::from_raw(raw, info.shape[0], info.shape[1], check_values)?;
                }
                TensorDtype::Q2Arm7M8 => {
                    if info.ndim != 2 {
                        return Err(FormatError::InvalidShape { name: info.name.clone(), msg: "expected 2D".into() });
                    }
                    let _ = Q2Arm7M8View::from_raw(raw, info.shape[0], info.shape[1], check_values)?;
                }
                TensorDtype::Q2Arm10G256 => {
                    if info.ndim != 2 {
                        return Err(FormatError::InvalidShape { name: info.name.clone(), msg: "expected 2D".into() });
                    }
                    let _ = Q2Arm10G256View::from_raw(raw, info.shape[0], info.shape[1], check_values)?;
                }
                TensorDtype::Q2Arm7M8G256 => {
                    if info.ndim != 2 {
                        return Err(FormatError::InvalidShape { name: info.name.clone(), msg: "expected 2D".into() });
                    }
                    let _ = Q2Arm7M8G256View::from_raw(raw, info.shape[0], info.shape[1], check_values)?;
                }
                TensorDtype::Q8_0 => {
                    if info.ndim != 2 {
                        return Err(FormatError::InvalidShape { name: info.name.clone(), msg: "expected 2D".into() });
                    }
                    let _ = Q8_0View::from_raw(raw, info.shape[0], info.shape[1], check_values)?;
                }
                TensorDtype::Q6K => {
                    if info.ndim != 2 {
                        return Err(FormatError::InvalidShape { name: info.name.clone(), msg: "expected 2D".into() });
                    }
                    let _ = Q6KView::from_raw(raw, info.shape[0], info.shape[1], check_values)?;
                }
                TensorDtype::Q4_0 => {
                    if info.ndim != 2 {
                        return Err(FormatError::InvalidShape { name: info.name.clone(), msg: "expected 2D".into() });
                    }
                    let _ = Q4_0View::from_raw(raw, info.shape[0], info.shape[1], check_values)?;
                }
                TensorDtype::F32 => {
                    let v = ralph.get_f32_from_info(info)?;
                    if check_values {
                        for (idx, chunk) in v.bytes.chunks_exact(4).enumerate() {
                            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            if !val.is_finite() {
                                return Err(FormatError::NonFiniteScale {
                                    name: info.name.clone(),
                                    index: idx,
                                });
                            }
                        }
                    }
                }
                TensorDtype::F16 => {
                    let v = ralph.get_f16_from_info(info)?;
                    if check_values {
                        check_f16_scales_finite(&info.name, v.bytes)?;
                    }
                }
            }
        }

        Ok(ralph)
    }

    pub fn file_size(&self) -> usize {
        self.backing.as_slice().len()
    }

    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, FormatError> {
        self.tensors
            .get(name)
            .ok_or_else(|| FormatError::TensorNotFound(name.to_string()))
    }

    fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let start = self.data_offset + info.offset;
        &self.backing.as_slice()[start..start + info.nbytes]
    }

    pub fn get_q2_arm10(&self, name: &str) -> Result<Q2Arm10View<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::Q2Arm10 {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::Q2Arm10,
                actual: info.dtype,
            });
        }
        if info.ndim != 2 {
            return Err(FormatError::InvalidShape { name: name.to_string(), msg: "expected 2D".into() });
        }
        Q2Arm10View::from_raw(self.tensor_bytes(info), info.shape[0], info.shape[1], false)
    }

    pub fn get_q2_arm10_sparse_row(&self, name: &str) -> Result<Q2Arm10SparseRowView<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::Q2Arm10SparseRow {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::Q2Arm10SparseRow,
                actual: info.dtype,
            });
        }
        if info.ndim != 2 {
            return Err(FormatError::InvalidShape { name: name.to_string(), msg: "expected 2D".into() });
        }
        Q2Arm10SparseRowView::from_raw(self.tensor_bytes(info), info.shape[0], info.shape[1], false)
    }

    pub fn get_q2_arm7_m8(&self, name: &str) -> Result<Q2Arm7M8View<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::Q2Arm7M8 {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::Q2Arm7M8,
                actual: info.dtype,
            });
        }
        if info.ndim != 2 {
            return Err(FormatError::InvalidShape { name: name.to_string(), msg: "expected 2D".into() });
        }
        Q2Arm7M8View::from_raw(self.tensor_bytes(info), info.shape[0], info.shape[1], false)
    }

    pub fn get_q2_arm10_g256(&self, name: &str) -> Result<Q2Arm10G256View<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::Q2Arm10G256 {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::Q2Arm10G256,
                actual: info.dtype,
            });
        }
        if info.ndim != 2 {
            return Err(FormatError::InvalidShape { name: name.to_string(), msg: "expected 2D".into() });
        }
        Q2Arm10G256View::from_raw(self.tensor_bytes(info), info.shape[0], info.shape[1], false)
    }

    pub fn get_q2_arm7_m8_g256(&self, name: &str) -> Result<Q2Arm7M8G256View<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::Q2Arm7M8G256 {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::Q2Arm7M8G256,
                actual: info.dtype,
            });
        }
        if info.ndim != 2 {
            return Err(FormatError::InvalidShape { name: name.to_string(), msg: "expected 2D".into() });
        }
        Q2Arm7M8G256View::from_raw(self.tensor_bytes(info), info.shape[0], info.shape[1], false)
    }

    pub fn get_q8_0(&self, name: &str) -> Result<Q8_0View<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::Q8_0 {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::Q8_0,
                actual: info.dtype,
            });
        }
        if info.ndim != 2 {
            return Err(FormatError::InvalidShape { name: name.to_string(), msg: "expected 2D".into() });
        }
        Q8_0View::from_raw(self.tensor_bytes(info), info.shape[0], info.shape[1], false)
    }

    pub fn q6_k(&self, name: &str) -> Result<Q6KView<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::Q6K {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::Q6K,
                actual: info.dtype,
            });
        }
        if info.ndim != 2 {
            return Err(FormatError::InvalidShape { name: name.to_string(), msg: "expected 2D".into() });
        }
        Q6KView::from_raw(self.tensor_bytes(info), info.shape[0], info.shape[1], false)
    }

    pub fn q4_0(&self, name: &str) -> Result<Q4_0View<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::Q4_0 {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::Q4_0,
                actual: info.dtype,
            });
        }
        if info.ndim != 2 {
            return Err(FormatError::InvalidShape { name: name.to_string(), msg: "expected 2D".into() });
        }
        Q4_0View::from_raw(self.tensor_bytes(info), info.shape[0], info.shape[1], false)
    }

    fn get_f32_from_info(&self, info: &TensorInfo) -> Result<F32View<'_>, FormatError> {
        let mut elems: usize = 1;
        for &d in &info.shape[..info.ndim] {
            elems = elems
                .checked_mul(d)
                .ok_or(FormatError::OutOfBounds { label: "f32_elems" })?;
        }
        let need = elems
            .checked_mul(4)
            .ok_or(FormatError::OutOfBounds { label: "f32_bytes" })?;
        let raw = self.tensor_bytes(info);
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "f32_slice" });
        }
        Ok(F32View {
            shape: info.shape,
            ndim: info.ndim,
            bytes: &raw[..need],
        })
    }

    fn get_f16_from_info(&self, info: &TensorInfo) -> Result<F16View<'_>, FormatError> {
        let mut elems: usize = 1;
        for &d in &info.shape[..info.ndim] {
            elems = elems
                .checked_mul(d)
                .ok_or(FormatError::OutOfBounds { label: "f16_elems" })?;
        }
        let need = elems
            .checked_mul(2)
            .ok_or(FormatError::OutOfBounds { label: "f16_bytes" })?;
        let raw = self.tensor_bytes(info);
        if raw.len() < need {
            return Err(FormatError::OutOfBounds { label: "f16_slice" });
        }
        Ok(F16View {
            shape: info.shape,
            ndim: info.ndim,
            bytes: &raw[..need],
        })
    }

    pub fn get_f32(&self, name: &str) -> Result<F32View<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::F32 {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::F32,
                actual: info.dtype,
            });
        }
        self.get_f32_from_info(info)
    }

    pub fn get_f16(&self, name: &str) -> Result<F16View<'_>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::F16 {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::F16,
                actual: info.dtype,
            });
        }
        self.get_f16_from_info(info)
    }

    /// Load a validated `F32` tensor into an owned `Vec<f32>`, checking exact `ndim` and `shape`.
    pub fn get_f32_vec_shaped(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>, FormatError> {
        let info = self.tensor_info(name)?;
        if info.dtype != TensorDtype::F32 {
            return Err(FormatError::DtypeMismatch {
                name: name.to_string(),
                expected: TensorDtype::F32,
                actual: info.dtype,
            });
        }
        if info.ndim != expected_shape.len() || &info.shape[..info.ndim] != expected_shape {
            return Err(FormatError::InvalidShape {
                name: name.to_string(),
                msg: format!(
                    "expected shape {:?}, got {:?}",
                    expected_shape,
                    &info.shape[..info.ndim]
                ),
            });
        }
        let v = self.get_f32_from_info(info)?;
        Ok(v.to_vec())
    }

    /// Load a validated 1D `F32` tensor into an owned `Vec<f32>`.
    pub fn get_f32_vec(&self, name: &str, expected_len: usize) -> Result<Vec<f32>, FormatError> {
        self.get_f32_vec_shaped(name, &[expected_len])
    }

    /// Zero-copy raw byte slice bounded strictly within `[0..self.data_len]` verified payload.
    #[inline]
    pub fn raw_tensor_slice(&self, offset: usize, nbytes: usize) -> Result<&[u8], FormatError> {
        let end_rel = offset
            .checked_add(nbytes)
            .ok_or(FormatError::OutOfBounds { label: "raw_tensor_rel_end" })?;
        if end_rel > self.data_len {
            return Err(FormatError::OutOfBounds { label: "raw_tensor_data_len" });
        }
        let start = self
            .data_offset
            .checked_add(offset)
            .ok_or(FormatError::OutOfBounds { label: "raw_tensor_start" })?;
        let end = start
            .checked_add(nbytes)
            .ok_or(FormatError::OutOfBounds { label: "raw_tensor_end" })?;
        self.backing
            .as_slice()
            .get(start..end)
            .ok_or(FormatError::OutOfBounds { label: "raw_tensor_slice" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_valid_ralph_bytes(scale_bits: u16, with_hdr_sha: bool) -> Vec<u8> {
        let meta = serde_json::json!({
            "model_type": "ralph",
            "format_version": 1,
            "vocab_size": 64,
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 128,
            "swa_window_size": 64,
            "global_attn_every": 4,
            "use_block_attnres": true,
            "use_value_residual": true,
            "use_oga": true,
            "canon_sites": "abc",
            "canon_kernel_size": 4,
            "ffn_type": "reglu2",
            "tie_word_embeddings": true,
            "quant_recipe": "hybrid_fullh_v_m8",
            "use_fullh": true,
            "rademacher_seed": 20260405,
            "arch_ext": {}
        });
        let meta_bytes = serde_json::to_vec(&meta).unwrap();
        let meta_padded_len = align_up(meta_bytes.len(), ALIGN_BYTES).unwrap();
        let tensor_table_offset = HEADER_SIZE + meta_padded_len;
        let data_offset = align_up(tensor_table_offset + RECORD_SIZE, ALIGN_BYTES).unwrap();

        let mut payload = vec![0u8; 512 + 64];
        for i in 0..32 {
            let b = scale_bits.to_le_bytes();
            payload[512 + 2 * i] = b[0];
            payload[512 + 2 * i + 1] = b[1];
        }
        let data_len = payload.len();
        let sha: [u8; 32] = Sha256::digest(&payload).into();

        let mut out = vec![0u8; data_offset + data_len];
        out[0..8].copy_from_slice(MAGIC);
        out[8..12].copy_from_slice(&VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        out[16..24].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        out[24..32].copy_from_slice(&1u64.to_le_bytes());
        out[32..40].copy_from_slice(&(tensor_table_offset as u64).to_le_bytes());
        out[40..48].copy_from_slice(&(data_offset as u64).to_le_bytes());
        out[48..56].copy_from_slice(&(data_len as u64).to_le_bytes());
        out[56..88].copy_from_slice(&sha);
        out[HEADER_SIZE..HEADER_SIZE + meta_bytes.len()].copy_from_slice(&meta_bytes);

        let name = b"test_w";
        let r = tensor_table_offset;
        out[r..r + 4].copy_from_slice(&(name.len() as u32).to_le_bytes());
        out[r + 4..r + 8].copy_from_slice(&(TensorDtype::Q2Arm10 as u32).to_le_bytes());
        out[r + 8..r + 12].copy_from_slice(&2u32.to_le_bytes());
        out[r + 12..r + 20].copy_from_slice(&32u64.to_le_bytes());
        out[r + 20..r + 28].copy_from_slice(&64u64.to_le_bytes());
        out[r + 44..r + 52].copy_from_slice(&0u64.to_le_bytes());
        out[r + 52..r + 60].copy_from_slice(&(data_len as u64).to_le_bytes());
        out[r + 60..r + 60 + name.len()].copy_from_slice(name);

        if with_hdr_sha {
            let mut h = Sha256::new();
            h.update(&out[0..88]);
            h.update(&out[HEADER_SIZE..tensor_table_offset]);
            h.update(&out[tensor_table_offset..tensor_table_offset + RECORD_SIZE]);
            let hsha: [u8; 32] = h.finalize().into();
            out[88..120].copy_from_slice(&hsha);
        }

        out[data_offset..data_offset + data_len].copy_from_slice(&payload);
        out
    }

    #[test]
    fn test_f16_to_f32_exact_and_edge_cases() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000); // -0.0
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
        // sNaN quietened to qNaN matching F16C vcvtph2ps
        assert_eq!(f16_to_f32(0x7C01).to_bits(), 0x7FC0_2000);
        assert!(f16_to_f32(0x7E00).is_nan());
        // Subnormals: smallest +2^-24, smallest -2^-24, max subnormal 1023*2^-24
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x8001), -2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
    }

    #[test]
    fn test_f32_to_f16_exact_and_edge_cases() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-1.5), 0xBE00);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00); // overflow to +Inf
        assert_eq!(f32_to_f16(-1e9), 0xFC00); // overflow to -Inf
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001); // smallest subnormal
        assert_eq!(f32_to_f16(-2.0f32.powi(-24)), 0x8001);
        assert_eq!(f32_to_f16(1e-10), 0x0000);
        // Subnormal & normal ties-to-even boundaries + max subnormal carry
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000); // half of smallest subnormal, even=0 -> 0
        assert_eq!(f32_to_f16(2.0f32.powi(-25) * 1.0001), 0x0001); // above halfway -> rounds up
        assert_eq!(f32_to_f16(3.0 * 2.0f32.powi(-25)), 0x0002); // 1.5*2^-24 ties to even 2*2^-24
        assert_eq!(f32_to_f16(1023.5 * 2.0f32.powi(-24)), 0x0400); // max subnormal carry -> min normal
        assert_eq!(f32_to_f16(65519.996), 0x7BFF); // largest value before overflow (< 65520.0)
        // Full 65536 bit-pattern round-trip for all finite binary16 values
        for bits in 0u16..=u16::MAX {
            if (bits & 0x7C00) == 0x7C00 {
                continue;
            }
            let f = f16_to_f32(bits);
            assert_eq!(f32_to_f16(f), bits, "round-trip failed for 0x{bits:04X}");
        }
    }

    #[test]
    fn test_format_security_guards_and_overflow_poc() {
        let good = make_valid_ralph_bytes(0x3C00, true);
        let rf = RalphFile::from_bytes(good.clone()).expect("valid file should parse");
        assert_eq!(rf.num_tensors(), 1);

        // Zeroed header_sha256 must be rejected in Strict mode (no downgrade bypass!)
        let zero_hdr = make_valid_ralph_bytes(0x3C00, false);
        assert!(matches!(RalphFile::from_bytes(zero_hdr), Err(FormatError::HeaderSha256Mismatch)));

        // raw_tensor_slice rejects reading past authenticated data_len even if backing file has trailing bytes
        assert!(rf.raw_tensor_slice(rf.data_len, 64).is_err());

        // Bad magic
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert!(matches!(RalphFile::from_bytes(bad_magic), Err(FormatError::InvalidMagic(_))));

        // Truncated file
        assert!(matches!(RalphFile::from_bytes(good[..64].to_vec()), Err(FormatError::TooShort { .. })));

        // Payload SHA-256 mismatch
        let mut bad_sha = good.clone();
        let last = bad_sha.len() - 1;
        bad_sha[last] ^= 0xFF;
        assert!(matches!(RalphFile::from_bytes(bad_sha), Err(FormatError::Sha256Mismatch)));

        // Header/metadata tamper caught by header SHA-256!
        let mut tampered_meta = good.clone();
        tampered_meta[HEADER_SIZE + 1] ^= 0x01;
        assert!(matches!(RalphFile::from_bytes(tampered_meta), Err(FormatError::HeaderSha256Mismatch)));

        // NaN & Inf scale rejected
        assert!(matches!(
            RalphFile::from_bytes(make_valid_ralph_bytes(0x7E00, true)),
            Err(FormatError::NonFiniteScale { .. })
        ));
        assert!(matches!(
            RalphFile::from_bytes(make_valid_ralph_bytes(0x7C00, true)),
            Err(FormatError::NonFiniteScale { .. })
        ));

        // u64::MAX offset overflow rejected
        let mut ovf = good.clone();
        ovf[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(RalphFile::from_bytes(ovf).is_err());

        // Q8_0 in_dim + 2*n_blocks wraparound PoC rejected cleanly!
        let tiny = vec![0u8; 64];
        let evil_in_dim = 0xF0F0_F0F0_F0F0_F100usize;
        assert!(Q8_0View::from_raw(&tiny, 1, evil_in_dim, true).is_err());

        // align_up(n, 0) returns Err instead of panicking
        assert!(align_up(64, 0).is_err());
    }
}
