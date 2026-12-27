//! Portable scalar reference implementation of all `KernelBackend` micro-kernels.

use std::ffi::CStr;

use crate::format::{
    f16_to_f32, Q2Arm10G256View, Q2Arm10SparseRowView, Q2Arm10View, Q2Arm7M8G256View, Q2Arm7M8View,
    Q4_0View, Q6KView, Q8_0View,
};
use crate::kernels::{
    Arm10Grid, Arm7Grid, KernelBackend, KernelError, KernelWorkspace, LutBuf, ARM10_GRID,
    ARM7_POS_GRID, K_BLK,
};

pub struct ScalarBackend;

const INV_SQRT12: f32 = 0.288_675_13_f32; // 1 / sqrt(12)

/// Compile-time exact normalized 12x12 Paley Hadamard matrix matching `ralph001_pretrain_tpu.py`.
pub const PALEY12_MATRIX: [[f32; 12]; 12] = {
    let p = INV_SQRT12;
    let m = -INV_SQRT12;
    [
        [p, p, p, p, p, p, p, p, p, p, p, p],
        [p, m, p, m, p, p, p, m, m, m, p, m],
        [p, m, m, p, m, p, p, p, m, m, m, p],
        [p, p, m, m, p, m, p, p, p, m, m, m],
        [p, m, p, m, m, p, m, p, p, p, m, m],
        [p, m, m, p, m, m, p, m, p, p, p, m],
        [p, m, m, m, p, m, m, p, m, p, p, p],
        [p, p, m, m, m, p, m, m, p, m, p, p],
        [p, p, p, m, m, m, p, m, m, p, m, p],
        [p, p, p, p, m, m, m, p, m, m, p, m],
        [p, m, p, p, p, m, m, m, p, m, m, p],
        [p, p, m, p, p, p, m, m, m, p, m, m],
    ]
};

/// In-place radix-2 Walsh-Hadamard transform on a power-of-two slice (normalized by `1/sqrt(n)`).
pub fn fwht_pow2_scalar(x: &mut [f32]) -> Result<(), KernelError> {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(KernelError::UnsupportedHadamardDim);
    }
    let mut s = 1usize;
    while s < n {
        let step = s * 2;
        for base in (0..n).step_by(step) {
            for i in 0..s {
                let a = x[base + i];
                let b = x[base + i + s];
                x[base + i] = a + b;
                x[base + i + s] = a - b;
            }
        }
        s = step;
    }
    let scale = 1.0f32 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
    Ok(())
}

pub fn build_lut_generic<G>(
    x: &[f32],
    grid: &[f32; 4],
    is_arm7: bool,
    out: &mut LutBuf<G>,
) -> Result<(), KernelError> {
    let k = x.len();
    if k == 0 || k % 4 != 0 {
        return Err(KernelError::InvalidDim);
    }
    out.ensure_capacity(k);
    let n_pairs = k / 2;
    let n_blocks = k.div_ceil(K_BLK);

    for b in 0..n_blocks {
        let p_start = b * (K_BLK / 2);
        let p_end = (p_start + K_BLK / 2).min(n_pairs);
        let mut max_pair = 0.0f64;
        for p in p_start..p_end {
            let x0 = x[2 * p];
            let x1 = x[2 * p + 1];
            if !x0.is_finite() || !x1.is_finite() {
                return Err(KernelError::NonFiniteInput);
            }
            let ax0 = (x0 as f64).abs();
            let ax1 = (x1 as f64).abs();
            let m = if is_arm7 && ((x0 >= 0.0) != (x1 >= 0.0)) {
                0.8125 * (ax0 + ax1) + 0.1875 * ax0.max(ax1)
            } else {
                ax0 + ax1
            };
            if m > max_pair {
                max_pair = m;
            }
        }
        if max_pair < 1e-30 {
            out.scales[b] = 0.0;
            out.biased_u8[p_start * 16..p_end * 16].fill(0x80);
            continue;
        }
        let scale = (max_pair / 127.0) as f32;
        let inv_scale = (127.0 / max_pair) as f32;
        out.scales[b] = scale;

        for p in p_start..p_end {
            let sx0 = x[2 * p] * inv_scale;
            let sx1 = x[2 * p + 1] * inv_scale;
            let dst = &mut out.biased_u8[p * 16..(p + 1) * 16];
            for (c1, &g1) in grid.iter().enumerate() {
                for (c0, &g0) in grid.iter().enumerate() {
                    let q = g1
                        .mul_add(sx1, g0 * sx0)
                        .round_ties_even()
                        .clamp(-127.0, 127.0) as i8;
                    dst[c0 + (c1 << 2)] = (q as u8) ^ 0x80;
                }
            }
        }
    }
    Ok(())
}

/// Quantize FP32 activation vector into `Q8_0` (`[-127, +127]` clamped, NaN-checked, zero-alloc).
pub fn quantize_act_q8_0_scalar(x: &[f32], xq: &mut [i8], xs: &mut [f32]) -> Result<(), KernelError> {
    let k = x.len();
    if k == 0 || k % 32 != 0 {
        return Err(KernelError::InvalidDim);
    }
    let n_blocks = k / 32;
    if xq.len() < k || xs.len() < n_blocks {
        return Err(KernelError::BufferTooSmall);
    }
    for b in 0..n_blocks {
        let blk = &x[b * 32..(b + 1) * 32];
        let mut max_abs = 0.0f32;
        for &v in blk {
            if !v.is_finite() {
                return Err(KernelError::NonFiniteInput);
            }
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs < 1e-30 {
            xs[b] = 0.0;
            xq[b * 32..(b + 1) * 32].fill(0);
            continue;
        }
        let s = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        xs[b] = s;
        for i in 0..32 {
            xq[b * 32 + i] = (blk[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_q2_arm10(w: &Q2Arm10View<'_>, lut: &LutBuf<Arm10Grid>, out_len: usize) -> Result<(), KernelError> {
    if w.out_dim == 0 || w.in_dim == 0 || w.in_dim % 4 != 0 || out_len != w.out_dim {
        return Err(KernelError::InvalidDim);
    }
    let expected_tiles = w.out_dim.div_ceil(32);
    let expected_k_bytes = w.in_dim / 4;
    let n_kblk = w.in_dim.div_ceil(K_BLK);
    if w.n_tiles != expected_tiles
        || w.k_bytes != expected_k_bytes
        || w.weights.len() < w.n_tiles.saturating_mul(w.k_bytes).saturating_mul(32)
        || w.scales_f16_bytes.len() < w.n_tiles.saturating_mul(64)
        || lut.k < w.in_dim
        || lut.biased_u8.len() < (w.in_dim / 2) * 16
        || lut.scales.len() < n_kblk
    {
        return Err(KernelError::InvalidView);
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_q2_arm7(w: &Q2Arm7M8View<'_>, lut: &LutBuf<Arm7Grid>, out_len: usize) -> Result<(), KernelError> {
    if w.out_dim == 0 || w.in_dim == 0 || w.in_dim % 8 != 0 || out_len != w.out_dim {
        return Err(KernelError::InvalidDim);
    }
    let expected_tiles = w.out_dim.div_ceil(32);
    let expected_k_bytes = w.in_dim / 4;
    let expected_k_groups = w.in_dim / 8;
    let n_kblk = w.in_dim.div_ceil(K_BLK);
    if w.n_tiles != expected_tiles
        || w.k_bytes != expected_k_bytes
        || w.k_groups != expected_k_groups
        || w.weights.len() < w.n_tiles.saturating_mul(w.k_bytes).saturating_mul(32)
        || w.polarity_u32_bytes.len() < w.n_tiles.saturating_mul(w.k_groups).saturating_mul(4)
        || w.scales_f16_bytes.len() < w.n_tiles.saturating_mul(64)
        || lut.k < w.in_dim
        || lut.biased_u8.len() < (w.in_dim / 2) * 16
        || lut.scales.len() < n_kblk
    {
        return Err(KernelError::InvalidView);
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_q2_arm10_g256(w: &Q2Arm10G256View<'_>, lut: &LutBuf<Arm10Grid>, out_len: usize) -> Result<(), KernelError> {
    if w.out_dim == 0 || w.in_dim == 0 || w.in_dim % 256 != 0 || out_len != w.out_dim {
        return Err(KernelError::InvalidDim);
    }
    let expected_tiles = w.out_dim.div_ceil(32);
    let expected_k_bytes = w.in_dim / 4;
    let expected_groups = w.in_dim / 256;
    let n_kblk = w.in_dim / K_BLK;
    if w.n_tiles != expected_tiles
        || w.k_bytes != expected_k_bytes
        || w.n_groups != expected_groups
        || w.weights.len() < w.n_tiles.saturating_mul(w.k_bytes).saturating_mul(32)
        || w.scales_f16_bytes.len() < w.n_tiles.saturating_mul(w.n_groups).saturating_mul(64)
        || lut.k < w.in_dim
        || lut.biased_u8.len() < (w.in_dim / 2) * 16
        || lut.scales.len() < n_kblk
    {
        return Err(KernelError::InvalidView);
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_q2_arm7_g256(w: &Q2Arm7M8G256View<'_>, lut: &LutBuf<Arm7Grid>, out_len: usize) -> Result<(), KernelError> {
    if w.out_dim == 0 || w.in_dim == 0 || w.in_dim % 256 != 0 || out_len != w.out_dim {
        return Err(KernelError::InvalidDim);
    }
    let expected_tiles = w.out_dim.div_ceil(32);
    let expected_k_bytes = w.in_dim / 4;
    let expected_k_groups = w.in_dim / 8;
    let expected_groups = w.in_dim / 256;
    let n_kblk = w.in_dim / K_BLK;
    if w.n_tiles != expected_tiles
        || w.k_bytes != expected_k_bytes
        || w.k_groups != expected_k_groups
        || w.n_groups != expected_groups
        || w.weights.len() < w.n_tiles.saturating_mul(w.k_bytes).saturating_mul(32)
        || w.polarity_u32_bytes.len() < w.n_tiles.saturating_mul(w.k_groups).saturating_mul(4)
        || w.scales_f16_bytes.len() < w.n_tiles.saturating_mul(w.n_groups).saturating_mul(64)
        || lut.k < w.in_dim
        || lut.biased_u8.len() < (w.in_dim / 2) * 16
        || lut.scales.len() < n_kblk
    {
        return Err(KernelError::InvalidView);
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_q8_0(w: &Q8_0View<'_>, x_len: usize, out_len: usize) -> Result<(), KernelError> {
    if w.out_dim == 0 || w.in_dim == 0 || w.in_dim % 32 != 0 || x_len != w.in_dim || out_len != w.out_dim {
        return Err(KernelError::InvalidDim);
    }
    let expected_blocks = w.in_dim / 32;
    if w.n_blocks != expected_blocks
        || w.row_stride < w.in_dim.saturating_add(w.n_blocks.saturating_mul(2))
        || w.data.len() < w.out_dim.saturating_mul(w.row_stride)
    {
        return Err(KernelError::InvalidView);
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_q4_0(w: &Q4_0View<'_>, x_len: usize, out_len: usize) -> Result<(), KernelError> {
    if w.out_dim == 0 || w.in_dim == 0 || w.in_dim % 32 != 0 || x_len != w.in_dim || out_len != w.out_dim {
        return Err(KernelError::InvalidDim);
    }
    let expected_blocks = w.in_dim / 32;
    let min_stride = (w.in_dim / 2).saturating_add(expected_blocks.saturating_mul(2));
    if w.n_blocks != expected_blocks
        || w.row_stride < min_stride
        || w.data.len() < w.out_dim.saturating_mul(w.row_stride)
    {
        return Err(KernelError::InvalidView);
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_q6_k(w: &Q6KView<'_>, x_len: usize, out_len: usize) -> Result<(), KernelError> {
    if w.out_dim == 0 || w.in_dim == 0 || w.in_dim % 256 != 0 || x_len != w.in_dim || out_len != w.out_dim {
        return Err(KernelError::InvalidDim);
    }
    let expected_b32 = w.in_dim / 32;
    let expected_sb16 = w.in_dim / 16;
    let expected_super = w.in_dim / 256;
    let min_stride = ((13 * w.in_dim) / 16).saturating_add(expected_super.saturating_mul(2));
    if w.n_blocks32 != expected_b32
        || w.n_sb16 != expected_sb16
        || w.n_super != expected_super
        || w.row_stride < min_stride
        || w.data.len() < w.out_dim.saturating_mul(w.row_stride)
    {
        return Err(KernelError::InvalidView);
    }
    Ok(())
}

#[inline]
fn read_scale_f16(scales_bytes: &[u8], idx: usize) -> f32 {
    let bits = u16::from_le_bytes([scales_bytes[2 * idx], scales_bytes[2 * idx + 1]]);
    f16_to_f32(bits)
}

impl KernelBackend for ScalarBackend {
    fn name(&self) -> &'static str {
        "scalar-ref"
    }

    fn c_name(&self) -> &'static CStr {
        c"scalar-ref"
    }

    fn fwht_inplace(&self, x: &mut [f32], rad: &[f32], ws: &mut KernelWorkspace) -> Result<(), KernelError> {
        let n = x.len();
        if n == 0 || n != rad.len() {
            return Err(KernelError::InvalidDim);
        }
        let is_pow2 = n >= 8 && n.is_power_of_two();
        let is_paley12 = matches!(n, 768 | 1536 | 3072);
        let is_block256 = !is_pow2 && !is_paley12 && n >= 256 && n % 256 == 0;
        if !is_pow2 && !is_paley12 && !is_block256 {
            return Err(KernelError::UnsupportedHadamardDim);
        }
        for i in 0..n {
            x[i] *= rad[i];
        }
        if is_pow2 {
            fwht_pow2_scalar(x)?;
        } else if is_block256 {
            for blk in 0..(n / 256) {
                fwht_pow2_scalar(&mut x[blk * 256..(blk + 1) * 256])?;
            }
        } else {
            let m = n / 12;
            for blk in 0..12 {
                fwht_pow2_scalar(&mut x[blk * m..(blk + 1) * m])?;
            }
            ws.ensure_fwht(n);
            let tmp = &mut ws.fwht_tmp[..n];
            tmp.fill(0.0);
            for c in 0..12 {
                let dst = &mut tmp[c * m..(c + 1) * m];
                for a in 0..12 {
                    let w = PALEY12_MATRIX[c][a];
                    let src = &x[a * m..(a + 1) * m];
                    for j in 0..m {
                        dst[j] += w * src[j];
                    }
                }
            }
            x.copy_from_slice(tmp);
        }
        Ok(())
    }

    fn build_lut_arm10(&self, x: &[f32], out: &mut LutBuf<Arm10Grid>) -> Result<(), KernelError> {
        build_lut_generic(x, &ARM10_GRID, false, out)
    }

    fn build_lut_arm7(&self, x: &[f32], out: &mut LutBuf<Arm7Grid>) -> Result<(), KernelError> {
        build_lut_generic(x, &ARM7_POS_GRID, true, out)
    }

    fn quantize_act_q8_0_into(&self, x: &[f32], xq: &mut [i8], xs: &mut [f32]) -> Result<(), KernelError> {
        quantize_act_q8_0_scalar(x, xq, xs)
    }

    fn gemv_q2_arm10(
        &self,
        w: &Q2Arm10View<'_>,
        lut: &LutBuf<Arm10Grid>,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        validate_q2_arm10(w, lut, out.len())?;
        let n_kblk = w.in_dim.div_ceil(K_BLK);
        let bytes_per_kblk = K_BLK / 4; // 8 bytes = 32 weights

        for t in 0..w.n_tiles {
            let mut f_acc = [0.0f32; 32];
            let tile_base = t * w.k_bytes * 32;

            for b in 0..n_kblk {
                let lut_scale = lut.scales[b];
                if lut_scale == 0.0 {
                    continue;
                }
                let kb_start = b * bytes_per_kblk;
                let kb_end = (kb_start + bytes_per_kblk).min(w.k_bytes);
                let mut i_acc = [0i16; 32];

                for kb in kb_start..kb_end {
                    let w_slice = &w.weights[tile_base + kb * 32..tile_base + (kb + 1) * 32];
                    let lo_off = (2 * kb) * 16;
                    let hi_off = (2 * kb + 1) * 16;
                    for r in 0..32 {
                        let byte = w_slice[r];
                        let lo = (byte & 0x0F) as usize;
                        let hi = ((byte >> 4) & 0x0F) as usize;
                        i_acc[r] += (lut.as_i8(lo_off + lo) as i16) + (lut.as_i8(hi_off + hi) as i16);
                    }
                }
                for r in 0..32 {
                    f_acc[r] = (i_acc[r] as f32).mul_add(lut_scale, f_acc[r]);
                }
            }

            let row_start = t * 32;
            let valid_rows = w.out_dim.saturating_sub(row_start).min(32);
            for r in 0..valid_rows {
                out[row_start + r] = f_acc[r] * read_scale_f16(w.scales_f16_bytes, row_start + r);
            }
        }
        Ok(())
    }

    fn gemv_q2_arm7_m8(
        &self,
        w: &Q2Arm7M8View<'_>,
        lut: &LutBuf<Arm7Grid>,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        validate_q2_arm7(w, lut, out.len())?;
        let n_kblk = w.in_dim.div_ceil(K_BLK);
        let groups_per_kblk = K_BLK / 8; // 4 groups = 8 bytes = 32 weights

        for t in 0..w.n_tiles {
            let mut f_acc = [0.0f32; 32];
            let tile_w_base = t * w.k_bytes * 32;
            let tile_p_base = t * w.k_groups;

            for b in 0..n_kblk {
                let lut_scale = lut.scales[b];
                if lut_scale == 0.0 {
                    continue;
                }
                let g_start = b * groups_per_kblk;
                let g_end = (g_start + groups_per_kblk).min(w.k_groups);
                let mut i_acc = [0i16; 32];

                for g in g_start..g_end {
                    let p_off = (tile_p_base + g) * 4;
                    let pol = u32::from_le_bytes([
                        w.polarity_u32_bytes[p_off],
                        w.polarity_u32_bytes[p_off + 1],
                        w.polarity_u32_bytes[p_off + 2],
                        w.polarity_u32_bytes[p_off + 3],
                    ]);
                    let kb0 = 2 * g;
                    let kb1 = 2 * g + 1;
                    let w0 = &w.weights[tile_w_base + kb0 * 32..tile_w_base + (kb0 + 1) * 32];
                    let w1 = &w.weights[tile_w_base + kb1 * 32..tile_w_base + (kb1 + 1) * 32];
                    let l0_lo = (2 * kb0) * 16;
                    let l0_hi = (2 * kb0 + 1) * 16;
                    let l1_lo = (2 * kb1) * 16;
                    let l1_hi = (2 * kb1 + 1) * 16;

                    for r in 0..32 {
                        let b0 = w0[r];
                        let b1 = w1[r];
                        let mut grp = (lut.as_i8(l0_lo + (b0 & 0x0F) as usize) as i16)
                            + (lut.as_i8(l0_hi + ((b0 >> 4) & 0x0F) as usize) as i16)
                            + (lut.as_i8(l1_lo + (b1 & 0x0F) as usize) as i16)
                            + (lut.as_i8(l1_hi + ((b1 >> 4) & 0x0F) as usize) as i16);
                        if ((pol >> r) & 1) != 0 {
                            grp = -grp;
                        }
                        i_acc[r] += grp;
                    }
                }
                for r in 0..32 {
                    f_acc[r] = (i_acc[r] as f32).mul_add(lut_scale, f_acc[r]);
                }
            }

            let row_start = t * 32;
            let valid_rows = w.out_dim.saturating_sub(row_start).min(32);
            for r in 0..valid_rows {
                out[row_start + r] = f_acc[r] * read_scale_f16(w.scales_f16_bytes, row_start + r);
            }
        }
        Ok(())
    }

    fn gemm_q2_arm10_t4(
        &self,
        w: &Q2Arm10View<'_>,
        luts: [&LutBuf<Arm10Grid>; 4],
        outs: &mut [&mut [f32]; 4],
        _ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError> {
        for tok in 0..4 {
            self.gemv_q2_arm10(w, luts[tok], outs[tok])?;
        }
        Ok(())
    }

    fn gemm_q2_arm7_m8_t4(
        &self,
        w: &Q2Arm7M8View<'_>,
        luts: [&LutBuf<Arm7Grid>; 4],
        outs: &mut [&mut [f32]; 4],
    ) -> Result<(), KernelError> {
        for t in 0..4 {
            self.gemv_q2_arm7_m8(w, luts[t], outs[t])?;
        }
        Ok(())
    }

    fn gemv_q2_arm10_g256(
        &self,
        w: &Q2Arm10G256View<'_>,
        lut: &LutBuf<Arm10Grid>,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        validate_q2_arm10_g256(w, lut, out.len())?;
        let bytes_per_kblk = K_BLK / 4; // 8 bytes = 32 weights
        for t in 0..w.n_tiles {
            let mut tot = [0.0f32; 32];
            let tile_base = t * w.k_bytes * 32;
            let row_start = t * 32;
            let valid_rows = w.out_dim.saturating_sub(row_start).min(32);

            for g in 0..w.n_groups {
                let mut g_acc = [0.0f32; 32];
                for sb in 0..8 {
                    let b = g * 8 + sb;
                    let lut_scale = lut.scales[b];
                    if lut_scale == 0.0 {
                        continue;
                    }
                    let kb_start = b * bytes_per_kblk;
                    let mut i_acc = [0i16; 32];
                    for kb in kb_start..kb_start + bytes_per_kblk {
                        let w_slice = &w.weights[tile_base + kb * 32..tile_base + (kb + 1) * 32];
                        let lo_off = (2 * kb) * 16;
                        let hi_off = (2 * kb + 1) * 16;
                        for r in 0..32 {
                            let byte = w_slice[r];
                            i_acc[r] += (lut.as_i8(lo_off + (byte & 0x0F) as usize) as i16)
                                + (lut.as_i8(hi_off + ((byte >> 4) & 0x0F) as usize) as i16);
                        }
                    }
                    for r in 0..32 {
                        g_acc[r] = (i_acc[r] as f32).mul_add(lut_scale, g_acc[r]);
                    }
                }
                let s_base = (t * w.n_groups + g) * 32;
                for r in 0..valid_rows {
                    tot[r] = g_acc[r].mul_add(read_scale_f16(w.scales_f16_bytes, s_base + r), tot[r]);
                }
            }
            out[row_start..row_start + valid_rows].copy_from_slice(&tot[..valid_rows]);
        }
        Ok(())
    }

    fn gemv_q2_arm7_m8_g256(
        &self,
        w: &Q2Arm7M8G256View<'_>,
        lut: &LutBuf<Arm7Grid>,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        validate_q2_arm7_g256(w, lut, out.len())?;
        let groups_per_kblk = K_BLK / 8; // 4 polarity groups = 32 weights
        for t in 0..w.n_tiles {
            let mut tot = [0.0f32; 32];
            let tile_w_base = t * w.k_bytes * 32;
            let tile_p_base = t * w.k_groups;
            let row_start = t * 32;
            let valid_rows = w.out_dim.saturating_sub(row_start).min(32);

            for g in 0..w.n_groups {
                let mut g_acc = [0.0f32; 32];
                for sb in 0..8 {
                    let b = g * 8 + sb;
                    let lut_scale = lut.scales[b];
                    if lut_scale == 0.0 {
                        continue;
                    }
                    let kg_start = b * groups_per_kblk;
                    let mut i_acc = [0i16; 32];
                    for kg in kg_start..kg_start + groups_per_kblk {
                        let p_off = (tile_p_base + kg) * 4;
                        let pol = u32::from_le_bytes([
                            w.polarity_u32_bytes[p_off],
                            w.polarity_u32_bytes[p_off + 1],
                            w.polarity_u32_bytes[p_off + 2],
                            w.polarity_u32_bytes[p_off + 3],
                        ]);
                        let kb0 = 2 * kg;
                        let kb1 = 2 * kg + 1;
                        let w0 = &w.weights[tile_w_base + kb0 * 32..tile_w_base + (kb0 + 1) * 32];
                        let w1 = &w.weights[tile_w_base + kb1 * 32..tile_w_base + (kb1 + 1) * 32];
                        let l0_lo = (2 * kb0) * 16;
                        let l0_hi = (2 * kb0 + 1) * 16;
                        let l1_lo = (2 * kb1) * 16;
                        let l1_hi = (2 * kb1 + 1) * 16;
                        for r in 0..32 {
                            let b0 = w0[r];
                            let b1 = w1[r];
                            let mut grp = (lut.as_i8(l0_lo + (b0 & 0x0F) as usize) as i16)
                                + (lut.as_i8(l0_hi + ((b0 >> 4) & 0x0F) as usize) as i16)
                                + (lut.as_i8(l1_lo + (b1 & 0x0F) as usize) as i16)
                                + (lut.as_i8(l1_hi + ((b1 >> 4) & 0x0F) as usize) as i16);
                            if ((pol >> r) & 1) != 0 {
                                grp = -grp;
                            }
                            i_acc[r] += grp;
                        }
                    }
                    for r in 0..32 {
                        g_acc[r] = (i_acc[r] as f32).mul_add(lut_scale, g_acc[r]);
                    }
                }
                let s_base = (t * w.n_groups + g) * 32;
                for r in 0..valid_rows {
                    tot[r] = g_acc[r].mul_add(read_scale_f16(w.scales_f16_bytes, s_base + r), tot[r]);
                }
            }
            out[row_start..row_start + valid_rows].copy_from_slice(&tot[..valid_rows]);
        }
        Ok(())
    }

    fn gemm_q2_arm10_g256_t4(
        &self,
        w: &Q2Arm10G256View<'_>,
        luts: [&LutBuf<Arm10Grid>; 4],
        outs: &mut [&mut [f32]; 4],
        _ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError> {
        for tok in 0..4 {
            self.gemv_q2_arm10_g256(w, luts[tok], outs[tok])?;
        }
        Ok(())
    }

    fn gemm_q2_arm7_m8_g256_t4(
        &self,
        w: &Q2Arm7M8G256View<'_>,
        luts: [&LutBuf<Arm7Grid>; 4],
        outs: &mut [&mut [f32]; 4],
    ) -> Result<(), KernelError> {
        for t in 0..4 {
            self.gemv_q2_arm7_m8_g256(w, luts[t], outs[t])?;
        }
        Ok(())
    }

    fn ffn_sparse_reglu2(
        &self,
        w_gate: &Q2Arm10View<'_>,
        w_up: &Q2Arm10SparseRowView<'_>,
        x_rot: &[f32],
        lut: &LutBuf<Arm10Grid>,
        subln_w: &[f32],
        eps: f32,
        out_normed: &mut [f32],
    ) -> Result<usize, KernelError> {
        let i_dim = w_gate.out_dim;
        if i_dim == 0
            || w_up.out_dim != i_dim
            || w_up.in_dim != w_gate.in_dim
            || x_rot.len() != w_up.in_dim
            || subln_w.len() != i_dim
            || out_normed.len() != i_dim
        {
            return Err(KernelError::InvalidDim);
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(KernelError::InvalidEps);
        }
        let k_bytes = w_up.in_dim / 4;
        if w_up.row_stride < k_bytes
            || w_up.weights.len() < i_dim.saturating_mul(w_up.row_stride)
            || w_up.scales_f16_bytes.len() < i_dim.saturating_mul(2)
        {
            return Err(KernelError::InvalidView);
        }
        validate_q2_arm10(w_gate, lut, i_dim)?;

        let mut gate = vec![0.0f32; i_dim];
        self.gemv_q2_arm10(w_gate, lut, &mut gate)?;

        let mut active_count = 0usize;
        let mut sum_sq = 0.0f64;

        for r in 0..i_dim {
            let g = gate[r];
            // Ordered comparison: NaN or <= 0.0 is skipped identically to AVX2 _CMP_GT_OQ
            if g.is_nan() || g <= 0.0 {
                out_normed[r] = 0.0;
                continue;
            }
            active_count += 1;
            let row_w = &w_up.weights[r * w_up.row_stride..r * w_up.row_stride + k_bytes];
            let mut dot = 0.0f32;
            for kb in 0..k_bytes {
                let b = row_w[kb];
                let base = 4 * kb;
                dot += ARM10_GRID[(b & 3) as usize] * x_rot[base]
                    + ARM10_GRID[((b >> 2) & 3) as usize] * x_rot[base + 1]
                    + ARM10_GRID[((b >> 4) & 3) as usize] * x_rot[base + 2]
                    + ARM10_GRID[((b >> 6) & 3) as usize] * x_rot[base + 3];
            }
            let up_val = dot * read_scale_f16(w_up.scales_f16_bytes, r);
            let act = (g * g) * up_val;
            out_normed[r] = act;
            sum_sq += (act as f64) * (act as f64);
        }

        if active_count == 0 {
            return Ok(0);
        }

        let inv_rms = (1.0f64 / (sum_sq / (i_dim as f64) + (eps as f64)).sqrt()) as f32;
        for r in 0..i_dim {
            out_normed[r] = (out_normed[r] * inv_rms) * subln_w[r];
        }
        Ok(active_count)
    }

    fn gemv_q8_0(
        &self,
        w: &Q8_0View<'_>,
        x: &[f32],
        out: &mut [f32],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError> {
        validate_q8_0(w, x.len(), out.len())?;
        ws.ensure_q8(w.in_dim);
        self.quantize_act_q8_0_into(x, &mut ws.xq_q8[..w.in_dim], &mut ws.xs_q8[..w.n_blocks])?;
        let xq = &ws.xq_q8[..w.in_dim];
        let xs = &ws.xs_q8[..w.n_blocks];

        for r in 0..w.out_dim {
            let row = &w.data[r * w.row_stride..(r + 1) * w.row_stride];
            let q_bytes = &row[..w.in_dim];
            let s_bytes = &row[w.in_dim..w.in_dim + 2 * w.n_blocks];
            let mut sum = 0.0f32;
            for b in 0..w.n_blocks {
                let x_scale = xs[b];
                if x_scale == 0.0 {
                    continue;
                }
                let w_scale = read_scale_f16(s_bytes, b);
                let mut acc_i32 = 0i32;
                let base = b * 32;
                for i in 0..32 {
                    acc_i32 += (q_bytes[base + i] as i8 as i32) * (xq[base + i] as i32);
                }
                sum = (acc_i32 as f32).mul_add(w_scale * x_scale, sum);
            }
            out[r] = sum;
        }
        Ok(())
    }

    fn gemv_q4_0(
        &self,
        w: &Q4_0View<'_>,
        x: &[f32],
        out: &mut [f32],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError> {
        validate_q4_0(w, x.len(), out.len())?;
        ws.ensure_q8(w.in_dim);
        self.quantize_act_q8_0_into(x, &mut ws.xq_q8[..w.in_dim], &mut ws.xs_q8[..w.n_blocks])?;
        let xq = &ws.xq_q8[..w.in_dim];
        let xs = &ws.xs_q8[..w.n_blocks];
        let half_k = w.in_dim / 2;

        for r in 0..w.out_dim {
            let row = &w.data[r * w.row_stride..(r + 1) * w.row_stride];
            let p_bytes = &row[..half_k];
            let s_bytes = &row[half_k..half_k + 2 * w.n_blocks];
            let mut sum = 0.0f32;
            for b in 0..w.n_blocks {
                let x_scale = xs[b];
                if x_scale == 0.0 {
                    continue;
                }
                let w_scale = read_scale_f16(s_bytes, b);
                let mut acc_i32 = 0i32;
                let p_off = b * 16;
                let x_off = b * 32;
                for j in 0..16 {
                    let byte = p_bytes[p_off + j];
                    let q_lo = (byte & 0x0F) as i32 - 8;
                    let q_hi = (byte >> 4) as i32 - 8;
                    acc_i32 += q_lo * (xq[x_off + j] as i32) + q_hi * (xq[x_off + 16 + j] as i32);
                }
                sum = (acc_i32 as f32).mul_add(w_scale * x_scale, sum);
            }
            out[r] = sum;
        }
        Ok(())
    }

    fn gemv_q6_k(
        &self,
        w: &Q6KView<'_>,
        x: &[f32],
        out: &mut [f32],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError> {
        validate_q6_k(w, x.len(), out.len())?;
        ws.ensure_q8(w.in_dim);
        self.quantize_act_q8_0_into(x, &mut ws.xq_q8[..w.in_dim], &mut ws.xs_q8[..w.n_blocks32])?;
        let xq = &ws.xq_q8[..w.in_dim];
        let xs = &ws.xs_q8[..w.n_blocks32];
        let off_qh = w.in_dim / 2;
        let off_sc = (3 * w.in_dim) / 4;
        let off_d = (13 * w.in_dim) / 16;

        for r in 0..w.out_dim {
            let row = &w.data[r * w.row_stride..(r + 1) * w.row_stride];
            let ql = &row[..off_qh];
            let qh = &row[off_qh..off_sc];
            let sc = &row[off_sc..off_d];
            let d_bytes = &row[off_d..off_d + 2 * w.n_super];
            let mut sum = 0.0f32;
            for su in 0..w.n_super {
                let d_val = read_scale_f16(d_bytes, su);
                if d_val == 0.0 {
                    continue;
                }
                let mut su_sum = 0.0f32;
                for blk in 0..8 {
                    let b32 = su * 8 + blk;
                    let x_scale = xs[b32];
                    if x_scale == 0.0 {
                        continue;
                    }
                    let sb0 = su * 16 + blk * 2;
                    let sb1 = sb0 + 1;
                    let sc0 = sc[sb0] as i8 as i32;
                    let sc1 = sc[sb1] as i8 as i32;
                    let ql_off = b32 * 16;
                    let qh_off = b32 * 8;
                    let x_off = b32 * 32;
                    let mut dot0 = 0i32;
                    let mut dot1 = 0i32;
                    for j in 0..8 {
                        let qhb = qh[qh_off + j];
                        let q0 = ((ql[ql_off + j] & 0x0F) | ((qhb & 0x03) << 4)) as i32 - 32;
                        let q1 = ((ql[ql_off + j + 8] & 0x0F) | (((qhb >> 2) & 0x03) << 4)) as i32 - 32;
                        let q2 = ((ql[ql_off + j] >> 4) | (((qhb >> 4) & 0x03) << 4)) as i32 - 32;
                        let q3 = ((ql[ql_off + j + 8] >> 4) | (((qhb >> 6) & 0x03) << 4)) as i32 - 32;
                        dot0 += q0 * (xq[x_off + j] as i32) + q1 * (xq[x_off + j + 8] as i32);
                        dot1 += q2 * (xq[x_off + j + 16] as i32) + q3 * (xq[x_off + j + 24] as i32);
                    }
                    let blk_i32 = dot0 * sc0 + dot1 * sc1;
                    su_sum = (blk_i32 as f32).mul_add(x_scale, su_sum);
                }
                sum = su_sum.mul_add(d_val, sum);
            }
            out[r] = sum;
        }
        Ok(())
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<(), KernelError> {
        let n = x.len();
        if n == 0 || w.len() != n || out.len() != n {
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
            let vf = v as f64;
            sum_sq += vf * vf;
        }
        let inv_rms = (1.0f64 / (sum_sq / (n as f64) + (eps as f64)).sqrt()) as f32;
        for i in 0..n {
            out[i] = (x[i] * inv_rms) * w[i];
        }
        Ok(())
    }

    fn rmsnorm_inplace(&self, x: &mut [f32], w: &[f32], eps: f32) -> Result<(), KernelError> {
        let n = x.len();
        if n == 0 || w.len() != n {
            return Err(KernelError::InvalidDim);
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(KernelError::InvalidEps);
        }
        let mut sum_sq = 0.0f64;
        for &v in x.iter() {
            if !v.is_finite() {
                return Err(KernelError::NonFiniteInput);
            }
            let vf = v as f64;
            sum_sq += vf * vf;
        }
        let inv_rms = (1.0f64 / (sum_sq / (n as f64) + (eps as f64)).sqrt()) as f32;
        for i in 0..n {
            x[i] = (x[i] * inv_rms) * w[i];
        }
        Ok(())
    }

    fn embed_lookup_q8_0(
        &self,
        w: &Q8_0View<'_>,
        token_id: usize,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        if token_id >= w.out_dim || out.len() != w.in_dim || w.in_dim == 0 || w.in_dim % 32 != 0 {
            return Err(KernelError::InvalidDim);
        }
        let expected_blocks = w.in_dim / 32;
        let min_stride = w
            .in_dim
            .checked_add(expected_blocks * 2)
            .ok_or(KernelError::InvalidView)?;
        let need_bytes = w
            .out_dim
            .checked_mul(w.row_stride)
            .ok_or(KernelError::InvalidView)?;
        if w.n_blocks != expected_blocks || w.row_stride < min_stride || w.data.len() < need_bytes {
            return Err(KernelError::InvalidView);
        }
        let row = &w.data[token_id * w.row_stride..(token_id + 1) * w.row_stride];
        let q_bytes = &row[..w.in_dim];
        let s_bytes = &row[w.in_dim..w.in_dim + 2 * w.n_blocks];
        for b in 0..w.n_blocks {
            let sb = u16::from_le_bytes([s_bytes[2 * b], s_bytes[2 * b + 1]]);
            if (sb & 0x7C00) == 0x7C00 {
                return Err(KernelError::NonFiniteInput);
            }
            let s = f16_to_f32(sb);
            let base = b * 32;
            for i in 0..32 {
                out[base + i] = (q_bytes[base + i] as i8 as f32) * s;
            }
        }
        Ok(())
    }

    fn embed_lookup_q4_0(
        &self,
        w: &Q4_0View<'_>,
        token_id: usize,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        if token_id >= w.out_dim || out.len() != w.in_dim || w.in_dim == 0 || w.in_dim % 32 != 0 {
            return Err(KernelError::InvalidDim);
        }
        let expected_blocks = w.in_dim / 32;
        let half_k = w.in_dim / 2;
        let min_stride = half_k
            .checked_add(expected_blocks * 2)
            .ok_or(KernelError::InvalidView)?;
        let need_bytes = w
            .out_dim
            .checked_mul(w.row_stride)
            .ok_or(KernelError::InvalidView)?;
        if w.n_blocks != expected_blocks || w.row_stride < min_stride || w.data.len() < need_bytes {
            return Err(KernelError::InvalidView);
        }
        let row = &w.data[token_id * w.row_stride..(token_id + 1) * w.row_stride];
        let p_bytes = &row[..half_k];
        let s_bytes = &row[half_k..half_k + 2 * w.n_blocks];
        for b in 0..w.n_blocks {
            let sb = u16::from_le_bytes([s_bytes[2 * b], s_bytes[2 * b + 1]]);
            if (sb & 0x7C00) == 0x7C00 {
                return Err(KernelError::NonFiniteInput);
            }
            let s = f16_to_f32(sb);
            let p_off = b * 16;
            let base = b * 32;
            for j in 0..16 {
                let byte = p_bytes[p_off + j];
                out[base + j] = ((byte & 0x0F) as i32 - 8) as f32 * s;
                out[base + 16 + j] = ((byte >> 4) as i32 - 8) as f32 * s;
            }
        }
        Ok(())
    }

    fn embed_lookup_q6_k(
        &self,
        w: &Q6KView<'_>,
        token_id: usize,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        if token_id >= w.out_dim || out.len() != w.in_dim || w.in_dim == 0 || w.in_dim % 256 != 0 {
            return Err(KernelError::InvalidDim);
        }
        let expected_b32 = w.in_dim / 32;
        let expected_sb16 = w.in_dim / 16;
        let expected_super = w.in_dim / 256;
        let off_qh = w.in_dim / 2;
        let off_sc = (3 * w.in_dim) / 4;
        let off_d = (13 * w.in_dim) / 16;
        let min_stride = off_d
            .checked_add(expected_super * 2)
            .ok_or(KernelError::InvalidView)?;
        let need_bytes = w
            .out_dim
            .checked_mul(w.row_stride)
            .ok_or(KernelError::InvalidView)?;
        if w.n_blocks32 != expected_b32
            || w.n_sb16 != expected_sb16
            || w.n_super != expected_super
            || w.row_stride < min_stride
            || w.data.len() < need_bytes
        {
            return Err(KernelError::InvalidView);
        }
        let row = &w.data[token_id * w.row_stride..(token_id + 1) * w.row_stride];
        let ql = &row[..off_qh];
        let qh = &row[off_qh..off_sc];
        let sc = &row[off_sc..off_d];
        let d_bytes = &row[off_d..off_d + 2 * w.n_super];
        for su in 0..w.n_super {
            let db = u16::from_le_bytes([d_bytes[2 * su], d_bytes[2 * su + 1]]);
            if (db & 0x7C00) == 0x7C00 {
                return Err(KernelError::NonFiniteInput);
            }
            let d_val = f16_to_f32(db);
            for blk in 0..8 {
                let b32 = su * 8 + blk;
                let sb0 = su * 16 + blk * 2;
                let s0 = d_val * (sc[sb0] as i8 as f32);
                let s1 = d_val * (sc[sb0 + 1] as i8 as f32);
                let ql_off = b32 * 16;
                let qh_off = b32 * 8;
                let base = b32 * 32;
                for j in 0..8 {
                    let qhb = qh[qh_off + j];
                    let q0 = ((ql[ql_off + j] & 0x0F) | ((qhb & 0x03) << 4)) as i32 - 32;
                    let q1 = ((ql[ql_off + j + 8] & 0x0F) | (((qhb >> 2) & 0x03) << 4)) as i32 - 32;
                    let q2 = ((ql[ql_off + j] >> 4) | (((qhb >> 4) & 0x03) << 4)) as i32 - 32;
                    let q3 = ((ql[ql_off + j + 8] >> 4) | (((qhb >> 6) & 0x03) << 4)) as i32 - 32;
                    out[base + j] = (q0 as f32) * s0;
                    out[base + j + 8] = (q1 as f32) * s0;
                    out[base + j + 16] = (q2 as f32) * s1;
                    out[base + j + 24] = (q3 as f32) * s1;
                }
            }
        }
        Ok(())
    }

    fn canon_conv1d_step_inplace(
        &self,
        x: &mut [f32],
        w4_t: &[f32],
        state: &mut [f32],
        ring_head: &mut usize,
    ) -> Result<(), KernelError> {
        let d = x.len();
        let w_len = 4usize.checked_mul(d).ok_or(KernelError::InvalidDim)?;
        let s_len = 3usize.checked_mul(d).ok_or(KernelError::InvalidDim)?;
        if d == 0 || w4_t.len() != w_len || state.len() != s_len || *ring_head >= 3 {
            return Err(KernelError::InvalidDim);
        }
        let h0 = *ring_head;
        let h1 = (h0 + 1) % 3;
        let h2 = (h0 + 2) % 3;
        let (w0, rest) = w4_t.split_at(d);
        let (w1, rest) = rest.split_at(d);
        let (w2, w3) = rest.split_at(d);
        let off0 = h0 * d;
        let off1 = h1 * d;
        let off2 = h2 * d;
        for i in 0..d {
            let xi = x[i];
            let a0 = state[off0 + i];
            let a1 = state[off1 + i];
            let a2 = state[off2 + i];
            let y = a0
                .mul_add(w0[i], a1.mul_add(w1[i], a2.mul_add(w2[i], xi.mul_add(w3[i], xi))));
            state[off0 + i] = xi; // Store RAW input x into oldest slot (1x state write/step)
            x[i] = y;
        }
        *ring_head = h1;
        Ok(())
    }

    fn rope_inplace(
        &self,
        x: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        cos_half: &[f32],
        sin_half: &[f32],
    ) -> Result<(), KernelError> {
        let total = n_heads.checked_mul(head_dim).ok_or(KernelError::InvalidDim)?;
        if n_heads == 0 || head_dim == 0 || head_dim % 2 != 0 || x.len() != total {
            return Err(KernelError::InvalidDim);
        }
        let half = head_dim / 2;
        if cos_half.len() != half || sin_half.len() != half {
            return Err(KernelError::InvalidDim);
        }
        for h in 0..n_heads {
            let head = &mut x[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let x0 = head[i];
                let x1 = head[i + half];
                let c = cos_half[i];
                let s = sin_half[i];
                head[i] = x0.mul_add(c, -(x1 * s));
                head[i + half] = x1.mul_add(c, x0 * s);
            }
        }
        Ok(())
    }

    fn oga_sigmoid_mul_inplace(&self, attn_out: &mut [f32], og: &[f32]) -> Result<(), KernelError> {
        if attn_out.is_empty() || attn_out.len() != og.len() {
            return Err(KernelError::InvalidDim);
        }
        for i in 0..attn_out.len() {
            let g = og[i];
            let sig = 1.0f32 / (1.0f32 + (-g).exp());
            attn_out[i] *= sig;
        }
        Ok(())
    }

    fn skip_v1_blend_inplace(
        &self,
        v: &mut [f32],
        v0: &[f32],
        v_res_logit: &[f32],
        nkv: usize,
        hd: usize,
    ) -> Result<(), KernelError> {
        let total = nkv.checked_mul(hd).ok_or(KernelError::InvalidDim)?;
        if nkv == 0 || hd == 0 || v.len() != total || v0.len() != total || v_res_logit.len() != nkv {
            return Err(KernelError::InvalidDim);
        }
        for kh in 0..nkv {
            let alpha = 1.0f32 / (1.0f32 + (-v_res_logit[kh]).exp());
            let one_m = 1.0f32 - alpha;
            let base = kh * hd;
            for d in 0..hd {
                v[base + d] = one_m.mul_add(v[base + d], alpha * v0[base + d]);
            }
        }
        Ok(())
    }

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
    ) -> Result<(), KernelError> {
        let h = q_eff.len();
        if h == 0 || out.len() != h || n_blocks_done == 0 || block_inv_rms.len() < n_blocks_done {
            return Err(KernelError::InvalidDim);
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(KernelError::InvalidEps);
        }
        let blocks_need = n_blocks_done.checked_mul(h).ok_or(KernelError::InvalidDim)?;
        if blocks_flat.len() < blocks_need {
            return Err(KernelError::InvalidView);
        }
        let m_total = n_blocks_done + usize::from(partial.is_some());
        if logits_scratch.len() < m_total {
            return Err(KernelError::BufferTooSmall);
        }
        if m_total == 1 {
            out.copy_from_slice(&blocks_flat[..h]);
            return Ok(());
        }

        let mut max_l = f32::NEG_INFINITY;
        for m in 0..n_blocks_done {
            let src = &blocks_flat[m * h..(m + 1) * h];
            let mut dot = 0.0f32;
            for j in 0..h {
                dot = q_eff[j].mul_add(src[j], dot);
            }
            let logit = dot * block_inv_rms[m];
            if !logit.is_finite() {
                return Err(KernelError::NonFiniteInput);
            }
            logits_scratch[m] = logit;
            if logit > max_l {
                max_l = logit;
            }
        }
        if let Some(p) = partial {
            if p.len() != h {
                return Err(KernelError::InvalidDim);
            }
            let inv_rms = super::inv_rms_f64(p, eps)?;
            let mut dot = 0.0f32;
            for j in 0..h {
                dot = q_eff[j].mul_add(p[j], dot);
            }
            let logit = dot * inv_rms;
            if !logit.is_finite() {
                return Err(KernelError::NonFiniteInput);
            }
            logits_scratch[n_blocks_done] = logit;
            if logit > max_l {
                max_l = logit;
            }
        }

        let mut sum_e = 0.0f32;
        for l in &mut logits_scratch[..m_total] {
            let e = (*l - max_l).exp();
            *l = e;
            sum_e += e;
        }
        if !sum_e.is_finite() || sum_e <= 0.0 {
            return Err(KernelError::NonFiniteInput);
        }
        let inv_s = 1.0f32 / sum_e;

        out.fill(0.0);
        for m in 0..n_blocks_done {
            let alpha = logits_scratch[m] * inv_s;
            let src = &blocks_flat[m * h..(m + 1) * h];
            for j in 0..h {
                out[j] = alpha.mul_add(src[j], out[j]);
            }
        }
        if let Some(p) = partial {
            let alpha = logits_scratch[n_blocks_done] * inv_s;
            for j in 0..h {
                out[j] = alpha.mul_add(p[j], out[j]);
            }
        }
        Ok(())
    }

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
    ) -> Result<(), KernelError> {
        let q_len = nq.checked_mul(hd).ok_or(KernelError::InvalidDim)?;
        if nq == 0
            || nkv == 0
            || hd == 0
            || nq % nkv != 0
            || valid_len == 0
            || valid_len > capacity
            || head_stride_slots < capacity
            || q.len() != q_len
            || out.len() != q_len
        {
            return Err(KernelError::InvalidDim);
        }
        let kv_need = nkv
            .checked_mul(head_stride_slots)
            .and_then(|v| v.checked_mul(hd))
            .ok_or(KernelError::InvalidView)?;
        if k_cache_f16.len() < kv_need || v_cache_f16.len() < kv_need {
            return Err(KernelError::InvalidView);
        }
        let sc_need = nq.checked_mul(valid_len).ok_or(KernelError::InvalidDim)?;
        if scores_scratch.len() < sc_need {
            return Err(KernelError::BufferTooSmall);
        }
        for &qv in q {
            if !qv.is_finite() {
                return Err(KernelError::NonFiniteInput);
            }
        }

        let group = nq / nkv;
        let scale = if attn_scale > 0.0 && attn_scale.is_finite() {
            attn_scale
        } else {
            1.0f32 / (hd as f32).sqrt()
        };

        for kh in 0..nkv {
            let kv_head_off = kh * head_stride_slots * hd;
            let k_head = &k_cache_f16[kv_head_off..kv_head_off + valid_len * hd];
            let v_head = &v_cache_f16[kv_head_off..kv_head_off + valid_len * hd];

            for g in 0..group {
                let qh = kh * group + g;
                let q_vec = &q[qh * hd..(qh + 1) * hd];
                let sc = &mut scores_scratch[qh * valid_len..(qh + 1) * valid_len];

                let mut max_s = f32::NEG_INFINITY;
                for s in 0..valid_len {
                    let ks = &k_head[s * hd..(s + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot = q_vec[d].mul_add(f16_to_f32(ks[d]), dot);
                    }
                    let v = dot * scale;
                    if !v.is_finite() {
                        return Err(KernelError::NonFiniteInput);
                    }
                    sc[s] = v;
                    if v > max_s {
                        max_s = v;
                    }
                }

                let mut sum_p = 0.0f32;
                for s in 0..valid_len {
                    let p = (sc[s] - max_s).exp();
                    sc[s] = p;
                    sum_p += p;
                }
                if !sum_p.is_finite() || sum_p <= 0.0 {
                    return Err(KernelError::NonFiniteInput);
                }
                let inv_sum = 1.0f32 / sum_p;

                let o_vec = &mut out[qh * hd..(qh + 1) * hd];
                o_vec.fill(0.0);
                for s in 0..valid_len {
                    let w = sc[s] * inv_sum;
                    let vs = &v_head[s * hd..(s + 1) * hd];
                    for d in 0..hd {
                        o_vec[d] = w.mul_add(f16_to_f32(vs[d]), o_vec[d]);
                    }
                }
            }
        }
        Ok(())
    }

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
    ) -> Result<(), KernelError> {
        // Contract check: T=4 prefill cannot safely attend across wrapped SWA overwrites or past capacity
        if base_pos.checked_add(4).map_or(true, |end| end > capacity) {
            return Err(KernelError::InvalidDim);
        }
        // Note: all 4 K/V slots [base_pos..base_pos+4) are already written in ring buffer
        for t in 0..4 {
            let pos = base_pos + t;
            let vlen = pos + 1;
            let _ = is_global;
            self.attn_decode_gqa_fp16_kv(
                q4[t],
                k_cache_f16,
                v_cache_f16,
                head_stride_slots,
                capacity,
                vlen,
                nq,
                nkv,
                hd,
                attn_scale,
                scores_scratch,
                out4[t],
            )?;
        }
        Ok(())
    }

    fn ffn_dense_swiglu(
        &self,
        w_gate: &Q2Arm10View<'_>,
        w_up: &Q2Arm10SparseRowView<'_>,
        x_rot: &[f32],
        lut: &LutBuf<Arm10Grid>,
        subln_w: &[f32],
        eps: f32,
        out_normed: &mut [f32],
    ) -> Result<(), KernelError> {
        let i_dim = w_gate.out_dim;
        if i_dim == 0
            || w_up.out_dim != i_dim
            || w_up.in_dim != w_gate.in_dim
            || x_rot.len() != w_up.in_dim
            || subln_w.len() != i_dim
            || out_normed.len() != i_dim
        {
            return Err(KernelError::InvalidDim);
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(KernelError::InvalidEps);
        }
        let k_bytes = w_up.in_dim / 4;
        if w_up.row_stride < k_bytes
            || w_up.weights.len() < i_dim.saturating_mul(w_up.row_stride)
            || w_up.scales_f16_bytes.len() < i_dim.saturating_mul(2)
        {
            return Err(KernelError::InvalidView);
        }
        validate_q2_arm10(w_gate, lut, i_dim)?;

        // Compute W_gate in-place into out_normed (zero heap allocation!)
        self.gemv_q2_arm10(w_gate, lut, out_normed)?;

        let mut sum_sq = 0.0f64;
        for r in 0..i_dim {
            let g = out_normed[r];
            let silu = g / (1.0f32 + (-g).exp());
            let row_w = &w_up.weights[r * w_up.row_stride..r * w_up.row_stride + k_bytes];
            let mut dot = 0.0f32;
            for kb in 0..k_bytes {
                let b = row_w[kb];
                let base = 4 * kb;
                dot += ARM10_GRID[(b & 3) as usize] * x_rot[base]
                    + ARM10_GRID[((b >> 2) & 3) as usize] * x_rot[base + 1]
                    + ARM10_GRID[((b >> 4) & 3) as usize] * x_rot[base + 2]
                    + ARM10_GRID[((b >> 6) & 3) as usize] * x_rot[base + 3];
            }
            let up_val = dot * read_scale_f16(w_up.scales_f16_bytes, r);
            let act = silu * up_val;
            out_normed[r] = act;
            sum_sq += (act as f64) * (act as f64);
        }
        let inv_rms = (1.0f64 / (sum_sq / (i_dim as f64) + (eps as f64)).sqrt()) as f32;
        for r in 0..i_dim {
            out_normed[r] = (out_normed[r] * inv_rms) * subln_w[r];
        }
        Ok(())
    }

    fn ffn_dense_swiglu_g256(
        &self,
        w_gate: &Q2Arm10G256View<'_>,
        w_up: &Q2Arm10G256View<'_>,
        lut: &LutBuf<Arm10Grid>,
        subln_w: Option<&[f32]>,
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        let i_dim = w_gate.out_dim;
        if i_dim == 0 || w_up.out_dim != i_dim || w_up.in_dim != w_gate.in_dim || out.len() != i_dim {
            return Err(KernelError::InvalidDim);
        }
        if let Some(sw) = subln_w {
            if sw.len() != i_dim {
                return Err(KernelError::InvalidDim);
            }
            if !eps.is_finite() || eps <= 0.0 {
                return Err(KernelError::InvalidEps);
            }
        }
        validate_q2_arm10_g256(w_gate, lut, i_dim)?;
        validate_q2_arm10_g256(w_up, lut, i_dim)?;

        self.gemv_q2_arm10_g256(w_gate, lut, out)?;
        let mut up_buf = vec![0.0f32; i_dim];
        self.gemv_q2_arm10_g256(w_up, lut, &mut up_buf)?;
        for r in 0..i_dim {
            let g = out[r];
            out[r] = (g / (1.0f32 + (-g).exp())) * up_buf[r];
        }
        if let Some(sw) = subln_w {
            self.rmsnorm_inplace(out, sw, eps)?;
        }
        Ok(())
    }

    fn ffn_dense_swiglu_g256_t4(
        &self,
        w_gate: &Q2Arm10G256View<'_>,
        w_up: &Q2Arm10G256View<'_>,
        luts: [&LutBuf<Arm10Grid>; 4],
        subln_w: Option<&[f32]>,
        eps: f32,
        outs: &mut [&mut [f32]; 4],
        _ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError> {
        for t in 0..4 {
            self.ffn_dense_swiglu_g256(w_gate, w_up, luts[t], subln_w, eps, outs[t])?;
        }
        Ok(())
    }

    fn gemv_qkog_v_g256(
        &self,
        w_qkog: &Q2Arm10G256View<'_>,
        lut_a10: &LutBuf<Arm10Grid>,
        out_qkog: &mut [f32],
        w_v: &Q2Arm7M8G256View<'_>,
        lut_a7: &LutBuf<Arm7Grid>,
        out_v: &mut [f32],
    ) -> Result<(), KernelError> {
        self.gemv_q2_arm10_g256(w_qkog, lut_a10, out_qkog)?;
        self.gemv_q2_arm7_m8_g256(w_v, lut_a7, out_v)?;
        Ok(())
    }

    fn quantize_batch_q8_g256(
        &self,
        xs: &[&[f32]],
        out_a: &mut [i8],
        out_s: &mut [f32],
        out_sum: &mut [i32],
    ) -> Result<(), KernelError> {
        let m = xs.len();
        if m == 0 {
            return Ok(());
        }
        let k = xs[0].len();
        if k == 0 || k % 256 != 0 {
            return Err(KernelError::InvalidDim);
        }
        let n_groups = k / 256;
        if out_a.len() < m * k || out_s.len() < m * n_groups || out_sum.len() < m * n_groups {
            return Err(KernelError::BufferTooSmall);
        }
        for (mi, x) in xs.iter().enumerate() {
            if x.len() != k {
                return Err(KernelError::InvalidDim);
            }
            for g in 0..n_groups {
                let grp = &x[g * 256..(g + 1) * 256];
                let mut amax = 0.0f32;
                for &v in grp {
                    if !v.is_finite() {
                        return Err(KernelError::NonFiniteInput);
                    }
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let dst_q = &mut out_a[mi * k + g * 256..mi * k + (g + 1) * 256];
                if amax < 1e-30 {
                    dst_q.fill(0);
                    out_s[mi * n_groups + g] = 0.0;
                    out_sum[mi * n_groups + g] = 0;
                    continue;
                }
                let scale = amax / 127.0;
                let inv = 127.0 / amax;
                let mut sum_a = 0i32;
                for i in 0..256 {
                    let q = (grp[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                    dst_q[i] = q;
                    sum_a += q as i32;
                }
                out_s[mi * n_groups + g] = scale;
                out_sum[mi * n_groups + g] = sum_a;
            }
        }
        Ok(())
    }

    fn gemm_q2_arm10_g256_batch(
        &self,
        w: &Q2Arm10G256View<'_>,
        m: usize,
        a_i8: &[i8],
        a_s: &[f32],
        a_sum: &[i32],
        outs: &mut [&mut [f32]],
    ) -> Result<(), KernelError> {
        const ARM10_U8: [u8; 4] = [0, 7, 13, 20];
        if m == 0 || m > 32 || outs.len() < m {
            return Err(KernelError::InvalidDim);
        }
        if w.out_dim == 0 || w.in_dim == 0 || w.in_dim % 256 != 0 {
            return Err(KernelError::InvalidDim);
        }
        let n_tiles = w.out_dim.div_ceil(32);
        let k_bytes = w.in_dim / 4;
        let n_groups = w.in_dim / 256;
        if w.n_tiles != n_tiles
            || w.k_bytes != k_bytes
            || w.n_groups != n_groups
            || w.weights.len() < n_tiles.saturating_mul(k_bytes).saturating_mul(32)
            || w.scales_f16_bytes.len() < n_tiles.saturating_mul(n_groups).saturating_mul(64)
        {
            return Err(KernelError::InvalidView);
        }
        if a_i8.len() < m * w.in_dim || a_s.len() < m * n_groups || a_sum.len() < m * n_groups {
            return Err(KernelError::BufferTooSmall);
        }
        for o in outs.iter().take(m) {
            if o.len() != w.out_dim {
                return Err(KernelError::InvalidDim);
            }
        }

        for t in 0..n_tiles {
            let row_start = t * 32;
            let valid_rows = (w.out_dim - row_start).min(32);
            let mut acc = [[0.0f32; 32]; 32];
            for g in 0..n_groups {
                let mut w_u8 = [[0u8; 256]; 32];
                for kb in 0..64 {
                    let wp = &w.weights[(t * k_bytes + g * 64 + kb) * 32..];
                    for r in 0..valid_rows {
                        let b = wp[r];
                        w_u8[r][4 * kb] = ARM10_U8[(b & 3) as usize];
                        w_u8[r][4 * kb + 1] = ARM10_U8[((b >> 2) & 3) as usize];
                        w_u8[r][4 * kb + 2] = ARM10_U8[((b >> 4) & 3) as usize];
                        w_u8[r][4 * kb + 3] = ARM10_U8[((b >> 6) & 3) as usize];
                    }
                }
                let s_base = (t * n_groups + g) * 32;
                let mut sw = [0.0f32; 32];
                for r in 0..valid_rows {
                    sw[r] = read_scale_f16(w.scales_f16_bytes, s_base + r) * 0.1f32;
                }
                for mi in 0..m {
                    let sa = a_s[mi * n_groups + g];
                    if sa == 0.0 {
                        continue;
                    }
                    let bias = 10i32 * a_sum[mi * n_groups + g];
                    let a_grp = &a_i8[mi * w.in_dim + g * 256..mi * w.in_dim + (g + 1) * 256];
                    for r in 0..valid_rows {
                        let mut dot = 0i32;
                        for k in 0..256 {
                            dot += (w_u8[r][k] as i32) * (a_grp[k] as i32);
                        }
                        acc[mi][r] = ((dot - bias) as f32).mul_add(sa * sw[r], acc[mi][r]);
                    }
                }
            }
            for mi in 0..m {
                outs[mi][row_start..row_start + valid_rows].copy_from_slice(&acc[mi][..valid_rows]);
            }
        }
        Ok(())
    }

    fn gemm_q2_arm7_m8_g256_batch(
        &self,
        w: &Q2Arm7M8G256View<'_>,
        m: usize,
        a_i8: &[i8],
        a_s: &[f32],
        a_sum: &[i32],
        outs: &mut [&mut [f32]],
    ) -> Result<(), KernelError> {
        const ARM7_POS_U8: [u8; 4] = [3, 16, 22, 32];
        const ARM7_NEG_U8: [u8; 4] = [29, 16, 10, 0];
        if m == 0 || m > 32 || outs.len() < m {
            return Err(KernelError::InvalidDim);
        }
        if w.out_dim == 0 || w.in_dim == 0 || w.in_dim % 256 != 0 {
            return Err(KernelError::InvalidDim);
        }
        let n_tiles = w.out_dim.div_ceil(32);
        let k_bytes = w.in_dim / 4;
        let k_groups = w.in_dim / 8;
        let n_groups = w.in_dim / 256;
        if w.n_tiles != n_tiles
            || w.k_bytes != k_bytes
            || w.k_groups != k_groups
            || w.n_groups != n_groups
            || w.weights.len() < n_tiles.saturating_mul(k_bytes).saturating_mul(32)
            || w.polarity_u32_bytes.len() < n_tiles.saturating_mul(k_groups).saturating_mul(4)
            || w.scales_f16_bytes.len() < n_tiles.saturating_mul(n_groups).saturating_mul(64)
        {
            return Err(KernelError::InvalidView);
        }
        if a_i8.len() < m * w.in_dim || a_s.len() < m * n_groups || a_sum.len() < m * n_groups {
            return Err(KernelError::BufferTooSmall);
        }
        for o in outs.iter().take(m) {
            if o.len() != w.out_dim {
                return Err(KernelError::InvalidDim);
            }
        }

        for t in 0..n_tiles {
            let row_start = t * 32;
            let valid_rows = (w.out_dim - row_start).min(32);
            let mut acc = [[0.0f32; 32]; 32];
            for g in 0..n_groups {
                let mut w_u8 = [[0u8; 256]; 32];
                for kb in 0..64 {
                    let wp = &w.weights[(t * k_bytes + g * 64 + kb) * 32..];
                    let kg = g * 32 + (kb / 2);
                    let po = (t * k_groups + kg) * 4;
                    let pol = u32::from_le_bytes([
                        w.polarity_u32_bytes[po],
                        w.polarity_u32_bytes[po + 1],
                        w.polarity_u32_bytes[po + 2],
                        w.polarity_u32_bytes[po + 3],
                    ]);
                    for r in 0..valid_rows {
                        let lut = if ((pol >> r) & 1) != 0 { &ARM7_NEG_U8 } else { &ARM7_POS_U8 };
                        let b = wp[r];
                        w_u8[r][4 * kb] = lut[(b & 3) as usize];
                        w_u8[r][4 * kb + 1] = lut[((b >> 2) & 3) as usize];
                        w_u8[r][4 * kb + 2] = lut[((b >> 4) & 3) as usize];
                        w_u8[r][4 * kb + 3] = lut[((b >> 6) & 3) as usize];
                    }
                }
                let s_base = (t * n_groups + g) * 32;
                let mut sw = [0.0f32; 32];
                for r in 0..valid_rows {
                    sw[r] = read_scale_f16(w.scales_f16_bytes, s_base + r) * 0.0625f32;
                }
                for mi in 0..m {
                    let sa = a_s[mi * n_groups + g];
                    if sa == 0.0 {
                        continue;
                    }
                    let bias = 16i32 * a_sum[mi * n_groups + g];
                    let a_grp = &a_i8[mi * w.in_dim + g * 256..mi * w.in_dim + (g + 1) * 256];
                    for r in 0..valid_rows {
                        let mut dot = 0i32;
                        for k in 0..256 {
                            dot += (w_u8[r][k] as i32) * (a_grp[k] as i32);
                        }
                        acc[mi][r] = ((dot - bias) as f32).mul_add(sa * sw[r], acc[mi][r]);
                    }
                }
            }
            for mi in 0..m {
                outs[mi][row_start..row_start + valid_rows].copy_from_slice(&acc[mi][..valid_rows]);
            }
        }
        Ok(())
    }
}
