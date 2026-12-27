//! `AVX2 + FMA + F16C + BMI1` micro-kernels for `RalphForCausalLM`.
//!
//! Highlights:
//! 1. Unsigned-biased LUT (`^ 0x80`) replacing Port-0/1 shift sign-ext with `vpand` + 1 `vpsubw`/K_BLK.
//! 2. Fused zero-alloc single-barrier `ffn_sparse_reglu2` with 4-row batched prefetched `W_up` + `f64` `sum_sq`.
//! 3. `gemv_q8_0` (`_mm256_hadd_epi32` in-register, 2-row unroll, full-row `_MM_HINT_NTA` + scale prefetch)
//!    + AVX2 `quantize_act_q8_0_into`.
//! 4. Interleaved K-blocked `T_blk=4` prefill (`8 KB` L1d-hot even on `I=4096`, hoisted F16C scales).
//! 5. Vectorized `max_pair` + `ARM10` odd-symmetry half-LUT in `build_lut_avx2` + fused 1-shuffle `fwht_full_avx2`.
//! 6. Strict CPUID-gated private constructor `Avx2Backend(())` + full bounds & NaN/Inf validation.

#![cfg(any(target_arch = "x86", target_arch = "x86_64"))]

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use std::ffi::CStr;

use rayon::prelude::*;

use crate::format::{
    f16_to_f32, Q2Arm10G256View, Q2Arm10SparseRowView, Q2Arm10View, Q2Arm7M8G256View, Q2Arm7M8View,
    Q4_0View, Q6KView, Q8_0View,
};
use crate::kernels::scalar::{
    validate_q2_arm10, validate_q2_arm10_g256, validate_q2_arm7, validate_q2_arm7_g256,
    validate_q4_0, validate_q6_k, validate_q8_0, PALEY12_MATRIX,
};
use crate::kernels::{
    Arm10Grid, Arm7Grid, KernelBackend, KernelError, KernelWorkspace, LutBuf, ARM10_GRID,
    ARM7_POS_GRID, K_BLK,
};

/// CPUID-gated AVX2+FMA+F16C+BMI1 backend (private unit field prevents bypassing CPUID checks).
pub struct Avx2Backend(());

impl Avx2Backend {
    /// # Safety
    /// Caller must verify `avx2`, `fma`, `f16c`, and `bmi1` via CPUID before invoking methods.
    pub(crate) const unsafe fn new_unchecked() -> Self {
        Self(())
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum128_ps(v: __m128) -> f32 {
    let shuf = _mm_movehdup_ps(v);
    let sums = _mm_add_ps(v, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    hsum128_ps(_mm_add_ps(lo, hi))
}

/// Vectorized AVX2+FMA unsigned-biased LUT builder (`K_BLK = 32`, strict NaN/Inf rejection).
/// For Arm 10 (`!is_arm7`), exploits odd symmetry `lut[15-k] == -lut[k]` to halve FMAs & `vcvtps2dq`.
#[target_feature(enable = "avx2,fma")]
unsafe fn build_lut_avx2<G>(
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

    let g_c0 = _mm256_setr_ps(
        grid[0], grid[1], grid[2], grid[3], grid[0], grid[1], grid[2], grid[3],
    );
    let g_c1_lo = _mm256_setr_ps(
        grid[0], grid[0], grid[0], grid[0], grid[1], grid[1], grid[1], grid[1],
    );
    let g_c1_hi = _mm256_setr_ps(
        grid[2], grid[2], grid[2], grid[2], grid[3], grid[3], grid[3], grid[3],
    );
    let v_min = _mm256_set1_ps(-127.0);
    let v_max = _mm256_set1_ps(127.0);
    let x80_128 = _mm_set1_epi8(-128i8); // 0x80
    let zero_128 = _mm_setzero_si128();
    let rev_hi_mask = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 7, 6, 5, 4, 3, 2, 1, 0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let inf_vec = _mm256_set1_ps(f32::INFINITY);

    let xp = x.as_ptr();
    let dst_base = out.biased_u8.as_mut_ptr();

    for b in 0..n_blocks {
        let p_start = b * (K_BLK / 2);
        let p_end = (p_start + K_BLK / 2).min(n_pairs);

        // Fast vectorized finiteness + max_pair reduction for full 32-element Arm 10 blocks
        let mut max_pair = 0.0f64;
        if !is_arm7 && (p_end - p_start) == 16 {
            let base = xp.add(2 * p_start);
            let v0 = _mm256_loadu_ps(base);
            let v1 = _mm256_loadu_ps(base.add(8));
            let v2 = _mm256_loadu_ps(base.add(16));
            let v3 = _mm256_loadu_ps(base.add(24));

            // Detect ANY NaN or Inf across all 32 floats in 1 branch!
            let a0 = _mm256_and_ps(v0, abs_mask);
            let a1 = _mm256_and_ps(v1, abs_mask);
            let a2 = _mm256_and_ps(v2, abs_mask);
            let a3 = _mm256_and_ps(v3, abs_mask);

            let ok0 = _mm256_cmp_ps(a0, inf_vec, _CMP_LT_OQ);
            let ok1 = _mm256_cmp_ps(a1, inf_vec, _CMP_LT_OQ);
            let ok2 = _mm256_cmp_ps(a2, inf_vec, _CMP_LT_OQ);
            let ok3 = _mm256_cmp_ps(a3, inf_vec, _CMP_LT_OQ);
            let all_ok = _mm256_and_ps(_mm256_and_ps(ok0, ok1), _mm256_and_ps(ok2, ok3));
            if _mm256_movemask_ps(all_ok) != 0xFF {
                return Err(KernelError::NonFiniteInput);
            }

            // Pairwise sum |x_{2p}| + |x_{2p+1}| via hadd_ps across all 4 vectors
            let p01 = _mm256_hadd_ps(a0, a1);
            let p23 = _mm256_hadd_ps(a2, a3);
            let pm = _mm256_max_ps(p01, p23);
            let hi = _mm256_extractf128_ps(pm, 1);
            let lo = _mm256_castps256_ps128(pm);
            let m4 = _mm_max_ps(lo, hi);
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_movehdup_ps(m2));
            let mf = _mm_cvtss_f32(m1);
            if !mf.is_finite() {
                // Rare overflow of |2e38| + |2e38| -> fall back to f64 max_pair
                for p in p_start..p_end {
                    let m = (*xp.add(2 * p) as f64).abs() + (*xp.add(2 * p + 1) as f64).abs();
                    if m > max_pair {
                        max_pair = m;
                    }
                }
            } else {
                max_pair = mf as f64;
            }
        } else {
            for p in p_start..p_end {
                let x0 = *xp.add(2 * p);
                let x1 = *xp.add(2 * p + 1);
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
        }

        if max_pair < 1e-30 {
            *out.scales.get_unchecked_mut(b) = 0.0;
            out.biased_u8[p_start * 16..p_end * 16].fill(0x80);
            continue;
        }
        let scale = (max_pair / 127.0) as f32;
        let inv_scale = (127.0 / max_pair) as f32;
        *out.scales.get_unchecked_mut(b) = scale;

        if !is_arm7 {
            // Arm 10 odd-symmetry half-LUT: compute only k=0..7, derive k=8..15 via reverse+negate!
            for p in p_start..p_end {
                let sx0 = _mm256_set1_ps(*xp.add(2 * p) * inv_scale);
                let sx1 = _mm256_set1_ps(*xp.add(2 * p + 1) * inv_scale);
                let t0 = _mm256_mul_ps(g_c0, sx0);
                let v_lo = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(g_c1_lo, sx1, t0), v_min), v_max);
                let i0 = _mm256_cvtps_epi32(v_lo);
                let p16 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
                let lo8 = _mm_packs_epi16(p16, zero_128);
                let hi8_pos = _mm_shuffle_epi8(lo8, rev_hi_mask);
                let hi8_neg = _mm_sub_epi8(zero_128, hi8_pos);
                let full16 = _mm_or_si128(lo8, hi8_neg);
                let biased = _mm_xor_si128(full16, x80_128);
                _mm_storeu_si128(dst_base.add(p * 16) as *mut __m128i, biased);
            }
        } else {
            for p in p_start..p_end {
                let sx0 = _mm256_set1_ps(*xp.add(2 * p) * inv_scale);
                let sx1 = _mm256_set1_ps(*xp.add(2 * p + 1) * inv_scale);
                let t0 = _mm256_mul_ps(g_c0, sx0);
                let v_lo = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(g_c1_lo, sx1, t0), v_min), v_max);
                let v_hi = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(g_c1_hi, sx1, t0), v_min), v_max);
                let i0 = _mm256_cvtps_epi32(v_lo);
                let i1 = _mm256_cvtps_epi32(v_hi);
                let p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
                let p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
                let p8 = _mm_xor_si128(_mm_packs_epi16(p16_0, p16_1), x80_128);
                _mm_storeu_si128(dst_base.add(p * 16) as *mut __m128i, p8);
            }
        }
    }
    Ok(())
}

/// Vectorized AVX2 `Q8_0` activation quantizer (strict `[-127, +127]` clamp, NaN/Inf checked).
#[target_feature(enable = "avx2")]
unsafe fn quantize_act_q8_0_avx2(x: &[f32], xq: &mut [i8], xs: &mut [f32]) -> Result<(), KernelError> {
    let k = x.len();
    if k == 0 || k % 32 != 0 {
        return Err(KernelError::InvalidDim);
    }
    let n_blocks = k / 32;
    if xq.len() < k || xs.len() < n_blocks {
        return Err(KernelError::BufferTooSmall);
    }
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let inf_vec = _mm256_set1_ps(f32::INFINITY);
    let v_min = _mm256_set1_ps(-127.0);
    let v_max = _mm256_set1_ps(127.0);
    let xp = x.as_ptr();
    let qp = xq.as_mut_ptr();

    for b in 0..n_blocks {
        let base = xp.add(b * 32);
        let v0 = _mm256_loadu_ps(base);
        let v1 = _mm256_loadu_ps(base.add(8));
        let v2 = _mm256_loadu_ps(base.add(16));
        let v3 = _mm256_loadu_ps(base.add(24));

        let a0 = _mm256_and_ps(v0, abs_mask);
        let a1 = _mm256_and_ps(v1, abs_mask);
        let a2 = _mm256_and_ps(v2, abs_mask);
        let a3 = _mm256_and_ps(v3, abs_mask);

        let ok0 = _mm256_cmp_ps(a0, inf_vec, _CMP_LT_OQ);
        let ok1 = _mm256_cmp_ps(a1, inf_vec, _CMP_LT_OQ);
        let ok2 = _mm256_cmp_ps(a2, inf_vec, _CMP_LT_OQ);
        let ok3 = _mm256_cmp_ps(a3, inf_vec, _CMP_LT_OQ);
        let all_ok = _mm256_and_ps(_mm256_and_ps(ok0, ok1), _mm256_and_ps(ok2, ok3));
        if _mm256_movemask_ps(all_ok) != 0xFF {
            return Err(KernelError::NonFiniteInput);
        }

        let m01 = _mm256_max_ps(a0, a1);
        let m23 = _mm256_max_ps(a2, a3);
        let m = _mm256_max_ps(m01, m23);
        let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let max_abs = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehdup_ps(m2)));

        if max_abs < 1e-30 {
            *xs.get_unchecked_mut(b) = 0.0;
            _mm256_storeu_si256(qp.add(b * 32) as *mut __m256i, _mm256_setzero_si256());
            continue;
        }
        *xs.get_unchecked_mut(b) = max_abs / 127.0;
        let inv = _mm256_set1_ps(127.0 / max_abs);

        let i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, inv), v_min), v_max));
        let i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, inv), v_min), v_max));
        let i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, inv), v_min), v_max));
        let i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, inv), v_min), v_max));

        let p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        let p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        let p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        let p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));

        _mm_storeu_si128(qp.add(b * 32) as *mut __m128i, _mm_packs_epi16(p0, p1));
        _mm_storeu_si128(qp.add(b * 32 + 16) as *mut __m128i, _mm_packs_epi16(p2, p3));
    }
    Ok(())
}

/// De-interleave `(even_lo, odd_lo, even_hi, odd_hi)` into 32 natural-order floats,
/// multiply by 32 FP16 row scales via hardware `F16C`, and store `out_slice.len() <= 32`.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn finish_tile_32(
    f_even_lo: __m256,
    f_odd_lo: __m256,
    f_even_hi: __m256,
    f_odd_hi: __m256,
    scales_ptr: *const u8,
    out_slice: &mut [f32],
) {
    let u0_lo = _mm256_unpacklo_ps(f_even_lo, f_odd_lo);
    let u0_hi = _mm256_unpackhi_ps(f_even_lo, f_odd_lo);
    let r0_7 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x20);
    let r8_15 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x31);

    let u1_lo = _mm256_unpacklo_ps(f_even_hi, f_odd_hi);
    let u1_hi = _mm256_unpackhi_ps(f_even_hi, f_odd_hi);
    let r16_23 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x20);
    let r24_31 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x31);

    let s0 = _mm256_cvtph_ps(_mm_loadu_si128(scales_ptr as *const __m128i));
    let s1 = _mm256_cvtph_ps(_mm_loadu_si128(scales_ptr.add(16) as *const __m128i));
    let s2 = _mm256_cvtph_ps(_mm_loadu_si128(scales_ptr.add(32) as *const __m128i));
    let s3 = _mm256_cvtph_ps(_mm_loadu_si128(scales_ptr.add(48) as *const __m128i));

    let o0 = _mm256_mul_ps(r0_7, s0);
    let o1 = _mm256_mul_ps(r8_15, s1);
    let o2 = _mm256_mul_ps(r16_23, s2);
    let o3 = _mm256_mul_ps(r24_31, s3);

    if out_slice.len() == 32 {
        let dst = out_slice.as_mut_ptr();
        _mm256_storeu_ps(dst, o0);
        _mm256_storeu_ps(dst.add(8), o1);
        _mm256_storeu_ps(dst.add(16), o2);
        _mm256_storeu_ps(dst.add(24), o3);
    } else {
        let mut tmp = [0.0f32; 32];
        let dst = tmp.as_mut_ptr();
        _mm256_storeu_ps(dst, o0);
        _mm256_storeu_ps(dst.add(8), o1);
        _mm256_storeu_ps(dst.add(16), o2);
        _mm256_storeu_ps(dst.add(24), o3);
        out_slice.copy_from_slice(&tmp[..out_slice.len()]);
    }
}

/// Fused 1-shuffle in-place AVX2 radix-2 Walsh-Hadamard transform (optionally fusing Rademacher multiply).
#[target_feature(enable = "avx2")]
unsafe fn fwht_pow2_avx2(x: &mut [f32], rad_opt: Option<&[f32]>) {
    let n = x.len();
    debug_assert!(n >= 8 && n.is_power_of_two());
    let ptr = x.as_mut_ptr();

    let sign_1 = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
    let sign_2 = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
    let sign_4 = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0);

    // Fuse optional Rademacher multiply + 1-shuffle strides 1, 2, 4 in ONE pass!
    let mut i = 0usize;
    while i < n {
        let mut v = _mm256_loadu_ps(ptr.add(i));
        if let Some(rad) = rad_opt {
            v = _mm256_mul_ps(v, _mm256_loadu_ps(rad.as_ptr().add(i)));
        }
        // Stride 1: 1 shuffle (`vpermilps 0xB1` swaps adjacent pairs)
        let sw1 = _mm256_permute_ps(v, 0b10_11_00_01);
        v = _mm256_add_ps(_mm256_xor_ps(v, sign_1), sw1);

        // Stride 2: 1 shuffle (`vpermilps 0x4E` swaps 64-bit halves)
        let sw2 = _mm256_permute_ps(v, 0b01_00_11_10);
        v = _mm256_add_ps(_mm256_xor_ps(v, sign_2), sw2);

        // Stride 4: 1 shuffle (`vperm2f128 0x01` swaps 128-bit lanes)
        let sw4 = _mm256_permute2f128_ps(v, v, 0x01);
        v = _mm256_add_ps(_mm256_xor_ps(v, sign_4), sw4);

        _mm256_storeu_ps(ptr.add(i), v);
        i += 8;
    }

    // Outer strides 8..n/4
    let mut s = 8usize;
    let half_n = n / 2;
    while s < half_n {
        let step = s * 2;
        let mut base = 0usize;
        while base < n {
            let mut j = 0usize;
            while j < s {
                let pa = ptr.add(base + j);
                let pb = ptr.add(base + j + s);
                let a = _mm256_loadu_ps(pa);
                let b = _mm256_loadu_ps(pb);
                _mm256_storeu_ps(pa, _mm256_add_ps(a, b));
                _mm256_storeu_ps(pb, _mm256_sub_ps(a, b));
                j += 8;
            }
            base += step;
        }
        s = step;
    }

    // Fuse final stride (s == n/2) with 1/sqrt(n) scaling in ONE pass!
    let scale = _mm256_set1_ps(1.0f32 / (n as f32).sqrt());
    if half_n >= 8 {
        let mut j = 0usize;
        while j < half_n {
            let pa = ptr.add(j);
            let pb = ptr.add(j + half_n);
            let a = _mm256_loadu_ps(pa);
            let b = _mm256_loadu_ps(pb);
            _mm256_storeu_ps(pa, _mm256_mul_ps(_mm256_add_ps(a, b), scale));
            _mm256_storeu_ps(pb, _mm256_mul_ps(_mm256_sub_ps(a, b), scale));
            j += 8;
        }
    } else {
        let mut k = 0usize;
        while k < n {
            let p = ptr.add(k);
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), scale));
            k += 8;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fwht_full_avx2(x: &mut [f32], rad: &[f32], ws: &mut KernelWorkspace) -> Result<(), KernelError> {
    let n = x.len();
    if n == 0 || n != rad.len() {
        return Err(KernelError::InvalidDim);
    }
    let is_pow2 = n >= 8 && n.is_power_of_two();
    let is_paley12 = matches!(n, 768 | 1536 | 3072);
    let is_block256 = !is_pow2 && !is_paley12 && n >= 256 && n % 256 == 0;
    // Validate BEFORE touching any SIMD pointer!
    if !is_pow2 && !is_paley12 && !is_block256 {
        return Err(KernelError::UnsupportedHadamardDim);
    }

    if is_pow2 {
        fwht_pow2_avx2(x, Some(rad));
    } else if is_block256 {
        let n_thr = rayon::current_num_threads().max(1);
        if n >= 4096 && n_thr > 1 {
            let n_blks = n / 256;
            let blks_per_stripe = n_blks.div_ceil(n_thr);
            x.par_chunks_mut(blks_per_stripe * 256)
                .zip(rad.par_chunks(blks_per_stripe * 256))
                .for_each(|(xs, rs)| {
                    for blk in 0..(xs.len() / 256) {
                        fwht_pow2_avx2(
                            &mut xs[blk * 256..(blk + 1) * 256],
                            Some(&rs[blk * 256..(blk + 1) * 256]),
                        );
                    }
                });
        } else {
            for blk in 0..(n / 256) {
                fwht_pow2_avx2(
                    &mut x[blk * 256..(blk + 1) * 256],
                    Some(&rad[blk * 256..(blk + 1) * 256]),
                );
            }
        }
    } else {
        let m = n / 12;
        for blk in 0..12 {
            fwht_pow2_avx2(&mut x[blk * m..(blk + 1) * m], Some(&rad[blk * m..(blk + 1) * m]));
        }
        ws.ensure_fwht(n);
        let tp = ws.fwht_tmp.as_mut_ptr();
        let xp_ro = x.as_ptr();
        for c in 0..12 {
            let dst = tp.add(c * m);
            let w0 = _mm256_set1_ps(PALEY12_MATRIX[c][0]);
            let mut j = 0usize;
            while j < m {
                _mm256_storeu_ps(dst.add(j), _mm256_mul_ps(w0, _mm256_loadu_ps(xp_ro.add(j))));
                j += 8;
            }
            for a in 1..12 {
                let wa = _mm256_set1_ps(PALEY12_MATRIX[c][a]);
                let src = xp_ro.add(a * m);
                let mut jj = 0usize;
                while jj < m {
                    let acc = _mm256_loadu_ps(dst.add(jj));
                    let v = _mm256_loadu_ps(src.add(jj));
                    _mm256_storeu_ps(dst.add(jj), _mm256_fmadd_ps(wa, v, acc));
                    jj += 8;
                }
            }
        }
        x.copy_from_slice(&ws.fwht_tmp[..n]);
    }
    Ok(())
}

/// Core 32-row tile `Q2_ARM10` AVX2 micro-kernel using unsigned-biased LUT (`vpand` + `srli`, 1 `vpsubw`/K_BLK).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q2_arm10_tile_avx2(
    tile_w: &[u8],
    tile_scales_f16: &[u8],
    k_bytes: usize,
    n_kblk: usize,
    lut_u8: &[u8],
    lut_scales: &[f32],
    out_tile: &mut [f32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let mut f_even_lo = _mm256_setzero_ps();
    let mut f_even_hi = _mm256_setzero_ps();
    let mut f_odd_lo = _mm256_setzero_ps();
    let mut f_odd_hi = _mm256_setzero_ps();

    let w_ptr = tile_w.as_ptr();
    let lut_ptr = lut_u8.as_ptr();
    let bytes_per_kblk = K_BLK / 4; // 8 bytes = 16 pairs = 32 weights

    for b in 0..n_kblk {
        let lut_scale = *lut_scales.get_unchecked(b);
        if lut_scale == 0.0 {
            continue;
        }
        let kb_start = b * bytes_per_kblk;
        let kb_end = (kb_start + bytes_per_kblk).min(k_bytes);
        let n_pairs_blk = 2 * (kb_end - kb_start);

        let mut acc_even = _mm256_setzero_si256();
        let mut acc_odd = _mm256_setzero_si256();

        for kb in kb_start..kb_end {
            let w_vec = _mm256_loadu_si256(w_ptr.add(kb * 32) as *const __m256i);
            let lo_idx = _mm256_and_si256(w_vec, mask_0f);
            let hi_idx = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);

            let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut_ptr.add((2 * kb) * 16) as *const __m128i,
            ));
            let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut_ptr.add((2 * kb + 1) * 16) as *const __m128i,
            ));

            let v_lo = _mm256_shuffle_epi8(lut_lo, lo_idx);
            acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(v_lo, mask_00ff));
            acc_odd = _mm256_add_epi16(acc_odd, _mm256_srli_epi16(v_lo, 8));

            let v_hi = _mm256_shuffle_epi8(lut_hi, hi_idx);
            acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(v_hi, mask_00ff));
            acc_odd = _mm256_add_epi16(acc_odd, _mm256_srli_epi16(v_hi, 8));
        }

        // Remove unsigned 128 bias once per K_BLK
        let bias = _mm256_set1_epi16((128 * n_pairs_blk) as i16);
        acc_even = _mm256_sub_epi16(acc_even, bias);
        acc_odd = _mm256_sub_epi16(acc_odd, bias);

        let sc = _mm256_set1_ps(lut_scale);
        let e0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_even)));
        let e1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_even, 1)));
        let o0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_odd)));
        let o1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_odd, 1)));

        f_even_lo = _mm256_fmadd_ps(e0, sc, f_even_lo);
        f_even_hi = _mm256_fmadd_ps(e1, sc, f_even_hi);
        f_odd_lo = _mm256_fmadd_ps(o0, sc, f_odd_lo);
        f_odd_hi = _mm256_fmadd_ps(o1, sc, f_odd_hi);
    }

    finish_tile_32(
        f_even_lo,
        f_odd_lo,
        f_even_hi,
        f_odd_hi,
        tile_scales_f16.as_ptr(),
        out_tile,
    );
}

/// 2-tile (64-row) `Q2_ARM10` AVX2 micro-kernel: halves LUT L1d loads & doubles DRAM MLP
/// (especially impactful on `down_proj` `I=4096` where `lut_i` = 32 KB = 100% of L1d).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q2_arm10_2tiles_avx2(
    tile0_w: &[u8],
    tile1_w: &[u8],
    scales0_f16: &[u8],
    scales1_f16: &[u8],
    k_bytes: usize,
    n_kblk: usize,
    lut_u8: &[u8],
    lut_scales: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);

    let mut f0_el = _mm256_setzero_ps();
    let mut f0_eh = _mm256_setzero_ps();
    let mut f0_ol = _mm256_setzero_ps();
    let mut f0_oh = _mm256_setzero_ps();
    let mut f1_el = _mm256_setzero_ps();
    let mut f1_eh = _mm256_setzero_ps();
    let mut f1_ol = _mm256_setzero_ps();
    let mut f1_oh = _mm256_setzero_ps();

    let w0_ptr = tile0_w.as_ptr();
    let w1_ptr = tile1_w.as_ptr();
    let lut_ptr = lut_u8.as_ptr();
    let bytes_per_kblk = K_BLK / 4;

    for b in 0..n_kblk {
        let lut_scale = *lut_scales.get_unchecked(b);
        if lut_scale == 0.0 {
            continue;
        }
        let kb_start = b * bytes_per_kblk;
        let kb_end = (kb_start + bytes_per_kblk).min(k_bytes);
        let n_pairs_blk = 2 * (kb_end - kb_start);

        // Bounded prefetch for next K_BLK
        if kb_start + 16 < k_bytes {
            let pf_off = (kb_start + 16) * 32;
            _mm_prefetch(w0_ptr.add(pf_off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1_ptr.add(pf_off) as *const i8, _MM_HINT_T0);
        }

        let mut ae0 = _mm256_setzero_si256();
        let mut ao0 = _mm256_setzero_si256();
        let mut ae1 = _mm256_setzero_si256();
        let mut ao1 = _mm256_setzero_si256();

        for kb in kb_start..kb_end {
            let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut_ptr.add((2 * kb) * 16) as *const __m128i,
            ));
            let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut_ptr.add((2 * kb + 1) * 16) as *const __m128i,
            ));

            let w0 = _mm256_loadu_si256(w0_ptr.add(kb * 32) as *const __m256i);
            let v0_lo = _mm256_shuffle_epi8(lut_lo, _mm256_and_si256(w0, mask_0f));
            ae0 = _mm256_add_epi16(ae0, _mm256_and_si256(v0_lo, mask_00ff));
            ao0 = _mm256_add_epi16(ao0, _mm256_srli_epi16(v0_lo, 8));
            let v0_hi = _mm256_shuffle_epi8(lut_hi, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f));
            ae0 = _mm256_add_epi16(ae0, _mm256_and_si256(v0_hi, mask_00ff));
            ao0 = _mm256_add_epi16(ao0, _mm256_srli_epi16(v0_hi, 8));

            let w1 = _mm256_loadu_si256(w1_ptr.add(kb * 32) as *const __m256i);
            let v1_lo = _mm256_shuffle_epi8(lut_lo, _mm256_and_si256(w1, mask_0f));
            ae1 = _mm256_add_epi16(ae1, _mm256_and_si256(v1_lo, mask_00ff));
            ao1 = _mm256_add_epi16(ao1, _mm256_srli_epi16(v1_lo, 8));
            let v1_hi = _mm256_shuffle_epi8(lut_hi, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f));
            ae1 = _mm256_add_epi16(ae1, _mm256_and_si256(v1_hi, mask_00ff));
            ao1 = _mm256_add_epi16(ao1, _mm256_srli_epi16(v1_hi, 8));
        }

        let bias = _mm256_set1_epi16((128 * n_pairs_blk) as i16);
        ae0 = _mm256_sub_epi16(ae0, bias);
        ao0 = _mm256_sub_epi16(ao0, bias);
        ae1 = _mm256_sub_epi16(ae1, bias);
        ao1 = _mm256_sub_epi16(ao1, bias);

        let sc = _mm256_set1_ps(lut_scale);
        f0_el = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ae0))), sc, f0_el);
        f0_eh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ae0, 1))), sc, f0_eh);
        f0_ol = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ao0))), sc, f0_ol);
        f0_oh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ao0, 1))), sc, f0_oh);

        f1_el = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ae1))), sc, f1_el);
        f1_eh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ae1, 1))), sc, f1_eh);
        f1_ol = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ao1))), sc, f1_ol);
        f1_oh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ao1, 1))), sc, f1_oh);
    }

    finish_tile_32(f0_el, f0_ol, f0_eh, f0_oh, scales0_f16.as_ptr(), out0);
    finish_tile_32(f1_el, f1_ol, f1_eh, f1_oh, scales1_f16.as_ptr(), out1);
}

/// Core 32-row tile `Q2_ARM7_M8` (`v_proj`) AVX2 micro-kernel with direct 16-bit polarity negation `(grp ^ m) - m`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q2_arm7_m8_tile_avx2(
    tile_w: &[u8],
    tile_pol: &[u8],
    tile_scales_f16: &[u8],
    k_groups: usize,
    n_kblk: usize,
    lut_u8: &[u8],
    lut_scales: &[f32],
    out_tile: &mut [f32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let grp_bias = _mm256_set1_epi16(512); // 4 pairs * 128
    // Maps byte 0 -> i16 lanes 0..3, byte 1 -> lanes 4..7, byte 2 -> lanes 8..11, byte 3 -> lanes 12..15
    let shuf_16 = _mm256_setr_epi8(
        0, -1, 0, -1, 0, -1, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1,
        2, -1, 2, -1, 2, -1, 2, -1, 3, -1, 3, -1, 3, -1, 3, -1,
    );
    let bit_even = _mm256_setr_epi16(1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64);
    let bit_odd = _mm256_setr_epi16(2, 8, 32, 128, 2, 8, 32, 128, 2, 8, 32, 128, 2, 8, 32, 128);

    let mut f_even_lo = _mm256_setzero_ps();
    let mut f_even_hi = _mm256_setzero_ps();
    let mut f_odd_lo = _mm256_setzero_ps();
    let mut f_odd_hi = _mm256_setzero_ps();

    let w_ptr = tile_w.as_ptr();
    let p_ptr = tile_pol.as_ptr();
    let lut_ptr = lut_u8.as_ptr();
    let groups_per_kblk = K_BLK / 8; // 4 groups = 8 bytes = 32 weights

    for b in 0..n_kblk {
        let lut_scale = *lut_scales.get_unchecked(b);
        if lut_scale == 0.0 {
            continue;
        }
        let g_start = b * groups_per_kblk;
        let g_end = (g_start + groups_per_kblk).min(k_groups);

        let mut acc_even = _mm256_setzero_si256();
        let mut acc_odd = _mm256_setzero_si256();

        for g in g_start..g_end {
            let kb0 = 2 * g;
            let kb1 = 2 * g + 1;

            let w0 = _mm256_loadu_si256(w_ptr.add(kb0 * 32) as *const __m256i);
            let l0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb0) * 16) as *const __m128i));
            let l0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb0 + 1) * 16) as *const __m128i));
            let v0_lo = _mm256_shuffle_epi8(l0_lo, _mm256_and_si256(w0, mask_0f));
            let mut grp_even = _mm256_and_si256(v0_lo, mask_00ff);
            let mut grp_odd = _mm256_srli_epi16(v0_lo, 8);
            let v0_hi = _mm256_shuffle_epi8(l0_hi, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f));
            grp_even = _mm256_add_epi16(grp_even, _mm256_and_si256(v0_hi, mask_00ff));
            grp_odd = _mm256_add_epi16(grp_odd, _mm256_srli_epi16(v0_hi, 8));

            let w1 = _mm256_loadu_si256(w_ptr.add(kb1 * 32) as *const __m256i);
            let l1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb1) * 16) as *const __m128i));
            let l1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb1 + 1) * 16) as *const __m128i));
            let v1_lo = _mm256_shuffle_epi8(l1_lo, _mm256_and_si256(w1, mask_0f));
            grp_even = _mm256_add_epi16(grp_even, _mm256_and_si256(v1_lo, mask_00ff));
            grp_odd = _mm256_add_epi16(grp_odd, _mm256_srli_epi16(v1_lo, 8));
            let v1_hi = _mm256_shuffle_epi8(l1_hi, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f));
            grp_even = _mm256_add_epi16(grp_even, _mm256_and_si256(v1_hi, mask_00ff));
            grp_odd = _mm256_add_epi16(grp_odd, _mm256_srli_epi16(v1_hi, 8));

            // Remove 4*128=512 unsigned bias before polarity negation
            grp_even = _mm256_sub_epi16(grp_even, grp_bias);
            grp_odd = _mm256_sub_epi16(grp_odd, grp_bias);

            // Direct 16-bit polarity negation: (grp ^ m) - m
            let pol_u32 = u32::from_le_bytes([
                *p_ptr.add(g * 4),
                *p_ptr.add(g * 4 + 1),
                *p_ptr.add(g * 4 + 2),
                *p_ptr.add(g * 4 + 3),
            ]);
            let shuf = _mm256_shuffle_epi8(_mm256_set1_epi32(pol_u32 as i32), shuf_16);
            let m_even = _mm256_cmpeq_epi16(_mm256_and_si256(shuf, bit_even), bit_even);
            let m_odd = _mm256_cmpeq_epi16(_mm256_and_si256(shuf, bit_odd), bit_odd);

            let signed_e = _mm256_sub_epi16(_mm256_xor_si256(grp_even, m_even), m_even);
            let signed_o = _mm256_sub_epi16(_mm256_xor_si256(grp_odd, m_odd), m_odd);
            acc_even = _mm256_add_epi16(acc_even, signed_e);
            acc_odd = _mm256_add_epi16(acc_odd, signed_o);
        }

        let sc = _mm256_set1_ps(lut_scale);
        let e0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_even)));
        let e1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_even, 1)));
        let o0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_odd)));
        let o1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_odd, 1)));

        f_even_lo = _mm256_fmadd_ps(e0, sc, f_even_lo);
        f_even_hi = _mm256_fmadd_ps(e1, sc, f_even_hi);
        f_odd_lo = _mm256_fmadd_ps(o0, sc, f_odd_lo);
        f_odd_hi = _mm256_fmadd_ps(o1, sc, f_odd_hi);
    }

    finish_tile_32(
        f_even_lo,
        f_odd_lo,
        f_even_hi,
        f_odd_hi,
        tile_scales_f16.as_ptr(),
        out_tile,
    );
}

/// K-chunked interleaved `T_blk = 4` tile micro-kernel using unsigned-biased LUT (`9` shifts/iter vs `25`!)
/// and hoisted `F16C` scales on the final K-chunk.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_q2_arm10_t4_kchunk_tile_avx2(
    tile_w: &[u8],
    tile_scales_f16: &[u8],
    k_bytes: usize,
    b_start: usize,
    b_end: usize,
    is_final_chunk: bool,
    interleaved_lut: &[u8],
    scales: [&[f32]; 4],
    out_t0: &mut [f32],
    out_t1: &mut [f32],
    out_t2: &mut [f32],
    out_t3: &mut [f32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let mut f_el = [[0.0f32; 8]; 4];
    let mut f_eh = [[0.0f32; 8]; 4];
    let mut f_ol = [[0.0f32; 8]; 4];
    let mut f_oh = [[0.0f32; 8]; 4];

    let w_ptr = tile_w.as_ptr();
    let il_ptr = interleaved_lut.as_ptr();
    let bytes_per_kblk = K_BLK / 4; // 8

    for b in b_start..b_end {
        let s0 = *scales[0].get_unchecked(b);
        let s1 = *scales[1].get_unchecked(b);
        let s2 = *scales[2].get_unchecked(b);
        let s3 = *scales[3].get_unchecked(b);
        if s0 == 0.0 && s1 == 0.0 && s2 == 0.0 && s3 == 0.0 {
            continue;
        }
        let kb_start = b * bytes_per_kblk;
        let kb_end = (kb_start + bytes_per_kblk).min(k_bytes);
        let n_pairs_blk = 2 * (kb_end - kb_start);

        let mut ae0 = _mm256_setzero_si256();
        let mut ao0 = _mm256_setzero_si256();
        let mut ae1 = _mm256_setzero_si256();
        let mut ao1 = _mm256_setzero_si256();
        let mut ae2 = _mm256_setzero_si256();
        let mut ao2 = _mm256_setzero_si256();
        let mut ae3 = _mm256_setzero_si256();
        let mut ao3 = _mm256_setzero_si256();

        for kb in kb_start..kb_end {
            let w_vec = _mm256_loadu_si256(w_ptr.add(kb * 32) as *const __m256i);
            let lo_idx = _mm256_and_si256(w_vec, mask_0f);
            let hi_idx = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);
            // Interleaved layout: 64 bytes per pair (1 cache line = 4 tokens x 16B)
            let p_lo = il_ptr.add((2 * kb) * 64);
            let p_hi = il_ptr.add((2 * kb + 1) * 64);

            macro_rules! accum_tok {
                ($tok:expr, $ae:ident, $ao:ident) => {
                    let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_lo.add($tok * 16) as *const __m128i));
                    let v_lo = _mm256_shuffle_epi8(lut_lo, lo_idx);
                    $ae = _mm256_add_epi16($ae, _mm256_and_si256(v_lo, mask_00ff));
                    $ao = _mm256_add_epi16($ao, _mm256_srli_epi16(v_lo, 8));

                    let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_hi.add($tok * 16) as *const __m128i));
                    let v_hi = _mm256_shuffle_epi8(lut_hi, hi_idx);
                    $ae = _mm256_add_epi16($ae, _mm256_and_si256(v_hi, mask_00ff));
                    $ao = _mm256_add_epi16($ao, _mm256_srli_epi16(v_hi, 8));
                };
            }

            accum_tok!(0, ae0, ao0);
            accum_tok!(1, ae1, ao1);
            accum_tok!(2, ae2, ao2);
            accum_tok!(3, ae3, ao3);
        }

        let bias = _mm256_set1_epi16((128 * n_pairs_blk) as i16);
        macro_rules! flush_tok {
            ($idx:expr, $sc_val:expr, $ae:ident, $ao:ident) => {
                if $sc_val != 0.0 {
                    $ae = _mm256_sub_epi16($ae, bias);
                    $ao = _mm256_sub_epi16($ao, bias);
                    let sc = _mm256_set1_ps($sc_val);
                    let e0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128($ae)));
                    let e1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256($ae, 1)));
                    let o0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128($ao)));
                    let o1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256($ao, 1)));
                    let p_el = f_el[$idx].as_mut_ptr();
                    let p_eh = f_eh[$idx].as_mut_ptr();
                    let p_ol = f_ol[$idx].as_mut_ptr();
                    let p_oh = f_oh[$idx].as_mut_ptr();
                    _mm256_storeu_ps(p_el, _mm256_fmadd_ps(e0, sc, _mm256_loadu_ps(p_el)));
                    _mm256_storeu_ps(p_eh, _mm256_fmadd_ps(e1, sc, _mm256_loadu_ps(p_eh)));
                    _mm256_storeu_ps(p_ol, _mm256_fmadd_ps(o0, sc, _mm256_loadu_ps(p_ol)));
                    _mm256_storeu_ps(p_oh, _mm256_fmadd_ps(o1, sc, _mm256_loadu_ps(p_oh)));
                }
            };
        }

        flush_tok!(0, s0, ae0, ao0);
        flush_tok!(1, s1, ae1, ao1);
        flush_tok!(2, s2, ae2, ao2);
        flush_tok!(3, s3, ae3, ao3);
    }

    // Hoist F16C scale loads ONCE outside the 4 token epilogues!
    let sptr = tile_scales_f16.as_ptr();
    let (sc0, sc1, sc2, sc3) = if is_final_chunk {
        (
            _mm256_cvtph_ps(_mm_loadu_si128(sptr as *const __m128i)),
            _mm256_cvtph_ps(_mm_loadu_si128(sptr.add(16) as *const __m128i)),
            _mm256_cvtph_ps(_mm_loadu_si128(sptr.add(32) as *const __m128i)),
            _mm256_cvtph_ps(_mm_loadu_si128(sptr.add(48) as *const __m128i)),
        )
    } else {
        let ones = _mm256_set1_ps(1.0);
        (ones, ones, ones, ones)
    };

    let outs = [out_t0, out_t1, out_t2, out_t3];
    for (tok, out_slice) in outs.into_iter().enumerate() {
        let el = _mm256_loadu_ps(f_el[tok].as_ptr());
        let ol = _mm256_loadu_ps(f_ol[tok].as_ptr());
        let eh = _mm256_loadu_ps(f_eh[tok].as_ptr());
        let oh = _mm256_loadu_ps(f_oh[tok].as_ptr());

        let u0_lo = _mm256_unpacklo_ps(el, ol);
        let u0_hi = _mm256_unpackhi_ps(el, ol);
        let r0 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x20);
        let r1 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x31);

        let u1_lo = _mm256_unpacklo_ps(eh, oh);
        let u1_hi = _mm256_unpackhi_ps(eh, oh);
        let r2 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x20);
        let r3 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x31);

        if out_slice.len() == 32 {
            let dst = out_slice.as_mut_ptr();
            let a0 = _mm256_add_ps(_mm256_loadu_ps(dst), r0);
            let a1 = _mm256_add_ps(_mm256_loadu_ps(dst.add(8)), r1);
            let a2 = _mm256_add_ps(_mm256_loadu_ps(dst.add(16)), r2);
            let a3 = _mm256_add_ps(_mm256_loadu_ps(dst.add(24)), r3);
            if is_final_chunk {
                _mm256_storeu_ps(dst, _mm256_mul_ps(a0, sc0));
                _mm256_storeu_ps(dst.add(8), _mm256_mul_ps(a1, sc1));
                _mm256_storeu_ps(dst.add(16), _mm256_mul_ps(a2, sc2));
                _mm256_storeu_ps(dst.add(24), _mm256_mul_ps(a3, sc3));
            } else {
                _mm256_storeu_ps(dst, a0);
                _mm256_storeu_ps(dst.add(8), a1);
                _mm256_storeu_ps(dst.add(16), a2);
                _mm256_storeu_ps(dst.add(24), a3);
            }
        } else {
            let mut tmp = [0.0f32; 32];
            tmp[..out_slice.len()].copy_from_slice(out_slice);
            let dst = tmp.as_mut_ptr();
            let a0 = _mm256_add_ps(_mm256_loadu_ps(dst), r0);
            let a1 = _mm256_add_ps(_mm256_loadu_ps(dst.add(8)), r1);
            let a2 = _mm256_add_ps(_mm256_loadu_ps(dst.add(16)), r2);
            let a3 = _mm256_add_ps(_mm256_loadu_ps(dst.add(24)), r3);
            if is_final_chunk {
                _mm256_storeu_ps(dst, _mm256_mul_ps(a0, sc0));
                _mm256_storeu_ps(dst.add(8), _mm256_mul_ps(a1, sc1));
                _mm256_storeu_ps(dst.add(16), _mm256_mul_ps(a2, sc2));
                _mm256_storeu_ps(dst.add(24), _mm256_mul_ps(a3, sc3));
            } else {
                _mm256_storeu_ps(dst, a0);
                _mm256_storeu_ps(dst.add(8), a1);
                _mm256_storeu_ps(dst.add(16), a2);
                _mm256_storeu_ps(dst.add(24), a3);
            }
            out_slice.copy_from_slice(&tmp[..out_slice.len()]);
        }
    }
}

/// 4-row batched exact FP32 AVX2 dot product for active `W_up` rows (`Q2_ARM10_SPARSE_ROW`).
/// Loads `x_rot` ONCE for 4 active rows simultaneously (4x fewer L1d loads + full FMA latency hiding!).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_sparse_4rows_avx2(rows: [*const u8; 4], x_rot: &[f32]) -> [f32; 4] {
    let k = x_rot.len();
    let grid = _mm256_setr_ps(-1.0, -0.30, 0.30, 1.0, 0.0, 0.0, 0.0, 0.0);
    let shift_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shift_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let mask_3 = _mm256_set1_epi32(3);

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let xp = x_rot.as_ptr();
    let n_u32 = k / 16;

    for j in 0..n_u32 {
        let x_lo = _mm256_loadu_ps(xp.add(16 * j));
        let x_hi = _mm256_loadu_ps(xp.add(16 * j + 8));

        macro_rules! step_row {
            ($rptr:expr, $acc:ident) => {
                let word = u32::from_le_bytes([
                    *$rptr.add(4 * j),
                    *$rptr.add(4 * j + 1),
                    *$rptr.add(4 * j + 2),
                    *$rptr.add(4 * j + 3),
                ]);
                let bc = _mm256_set1_epi32(word as i32);
                let w_lo = _mm256_permutevar8x32_ps(grid, _mm256_and_si256(_mm256_srlv_epi32(bc, shift_lo), mask_3));
                let w_hi = _mm256_permutevar8x32_ps(grid, _mm256_and_si256(_mm256_srlv_epi32(bc, shift_hi), mask_3));
                $acc = _mm256_fmadd_ps(w_lo, x_lo, $acc);
                $acc = _mm256_fmadd_ps(w_hi, x_hi, $acc);
            };
        }

        step_row!(rows[0], acc0);
        step_row!(rows[1], acc1);
        step_row!(rows[2], acc2);
        step_row!(rows[3], acc3);
    }

    let mut sums = [
        hsum256_ps(acc0),
        hsum256_ps(acc1),
        hsum256_ps(acc2),
        hsum256_ps(acc3),
    ];

    let mut base = n_u32 * 16;
    let mut kb = n_u32 * 4;
    while base < k {
        let x0 = *xp.add(base);
        let x1 = *xp.add(base + 1);
        let x2 = *xp.add(base + 2);
        let x3 = *xp.add(base + 3);
        for ri in 0..4 {
            let b = *rows[ri].add(kb);
            sums[ri] += ARM10_GRID[(b & 3) as usize] * x0
                + ARM10_GRID[((b >> 2) & 3) as usize] * x1
                + ARM10_GRID[((b >> 4) & 3) as usize] * x2
                + ARM10_GRID[((b >> 6) & 3) as usize] * x3;
        }
        base += 4;
        kb += 1;
    }
    sums
}

/// Single-row exact FP32 AVX2 dot product for residual (<4) active `W_up` rows.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_sparse_row_avx2(row_w: *const u8, x_rot: &[f32]) -> f32 {
    let k = x_rot.len();
    let grid = _mm256_setr_ps(-1.0, -0.30, 0.30, 1.0, 0.0, 0.0, 0.0, 0.0);
    let shift_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shift_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let mask_3 = _mm256_set1_epi32(3);

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let xp = x_rot.as_ptr();
    let n_u32 = k / 16;

    for j in 0..n_u32 {
        let word = u32::from_le_bytes([
            *row_w.add(4 * j),
            *row_w.add(4 * j + 1),
            *row_w.add(4 * j + 2),
            *row_w.add(4 * j + 3),
        ]);
        let bcast = _mm256_set1_epi32(word as i32);
        let w_lo = _mm256_permutevar8x32_ps(grid, _mm256_and_si256(_mm256_srlv_epi32(bcast, shift_lo), mask_3));
        let w_hi = _mm256_permutevar8x32_ps(grid, _mm256_and_si256(_mm256_srlv_epi32(bcast, shift_hi), mask_3));
        acc0 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(xp.add(16 * j)), acc0);
        acc1 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(xp.add(16 * j + 8)), acc1);
    }

    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    let mut base = n_u32 * 16;
    let mut kb = n_u32 * 4;
    while base < k {
        let b = *row_w.add(kb);
        sum += ARM10_GRID[(b & 3) as usize] * *xp.add(base)
            + ARM10_GRID[((b >> 2) & 3) as usize] * *xp.add(base + 1)
            + ARM10_GRID[((b >> 4) & 3) as usize] * *xp.add(base + 2)
            + ARM10_GRID[((b >> 6) & 3) as usize] * *xp.add(base + 3);
        base += 4;
        kb += 1;
    }
    sum
}

/// Fused 32-row tile: `W_gate` (on stack) + `BMI1` active scan + 4-row batched prefetched `W_up` + `ReLU^2` + `f64` `sum_sq`.
#[target_feature(enable = "avx2,fma,f16c,bmi1")]
unsafe fn ffn_fused_tile_avx2(
    tile_idx: usize,
    w_gate_tile: &[u8],
    s_gate_tile: &[u8],
    w_up: &Q2Arm10SparseRowView<'_>,
    x_rot: &[f32],
    lut_u8: &[u8],
    lut_scales: &[f32],
    k_bytes: usize,
    n_kblk: usize,
    out_tile: &mut [f32],
) -> (usize, f64) {
    let valid_rows = out_tile.len();
    let mut gate_tile = [0.0f32; 32];
    gemv_q2_arm10_tile_avx2(
        w_gate_tile,
        s_gate_tile,
        k_bytes,
        n_kblk,
        lut_u8,
        lut_scales,
        &mut gate_tile[..valid_rows],
    );

    // BMI1 active-row scan into stack array [usize; 32] (zero heap alloc!)
    let mut active_local = [0usize; 32];
    let mut n_act = 0usize;
    let zero = _mm256_setzero_ps();
    let gp = gate_tile.as_ptr();
    let mut i = 0usize;
    while i + 8 <= valid_rows {
        let v = _mm256_loadu_ps(gp.add(i));
        let mut mask = _mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ)) as u32;
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            *active_local.get_unchecked_mut(n_act) = i + tz;
            n_act += 1;
            mask &= mask - 1;
        }
        i += 8;
    }
    while i < valid_rows {
        if *gp.add(i) > 0.0 {
            *active_local.get_unchecked_mut(n_act) = i;
            n_act += 1;
        }
        i += 1;
    }

    out_tile.fill(0.0);
    if n_act == 0 {
        return (0, 0.0);
    }

    let row_base = tile_idx * 32;
    let up_base = w_up.weights.as_ptr();
    let up_stride = w_up.row_stride;
    let up_scales = w_up.scales_f16_bytes;
    let mut sum_sq = 0.0f64;

    // Helper: safely prefetch up to 4 cache lines bounded strictly within row_stride
    let pf_row = |global_r: usize| {
        let p = up_base.add(global_r * up_stride);
        let mut off = 0usize;
        while off < up_stride && off < 256 {
            _mm_prefetch(p.add(off) as *const i8, _MM_HINT_T0);
            off += 64;
        }
    };

    // Process active rows in 4-row batches sharing L1-hot x_rot loads
    let mut idx = 0usize;
    while idx + 4 <= n_act {
        if idx + 6 < n_act {
            pf_row(row_base + *active_local.get_unchecked(idx + 4));
            pf_row(row_base + *active_local.get_unchecked(idx + 5));
        }
        let l0 = *active_local.get_unchecked(idx);
        let l1 = *active_local.get_unchecked(idx + 1);
        let l2 = *active_local.get_unchecked(idx + 2);
        let l3 = *active_local.get_unchecked(idx + 3);
        let g_r0 = row_base + l0;
        let g_r1 = row_base + l1;
        let g_r2 = row_base + l2;
        let g_r3 = row_base + l3;

        let dots = dot_sparse_4rows_avx2(
            [
                up_base.add(g_r0 * up_stride),
                up_base.add(g_r1 * up_stride),
                up_base.add(g_r2 * up_stride),
                up_base.add(g_r3 * up_stride),
            ],
            x_rot,
        );
        let locals = [l0, l1, l2, l3];
        let globals = [g_r0, g_r1, g_r2, g_r3];
        for m in 0..4 {
            let gr = globals[m];
            let lr = locals[m];
            let bits = u16::from_le_bytes([*up_scales.get_unchecked(2 * gr), *up_scales.get_unchecked(2 * gr + 1)]);
            let g = *gate_tile.get_unchecked(lr);
            let act = (g * g) * (dots[m] * f16_to_f32(bits));
            *out_tile.get_unchecked_mut(lr) = act;
            sum_sq += (act as f64) * (act as f64);
        }
        idx += 4;
    }

    while idx < n_act {
        let lr = *active_local.get_unchecked(idx);
        let gr = row_base + lr;
        let dot = dot_sparse_row_avx2(up_base.add(gr * up_stride), x_rot);
        let bits = u16::from_le_bytes([*up_scales.get_unchecked(2 * gr), *up_scales.get_unchecked(2 * gr + 1)]);
        let g = *gate_tile.get_unchecked(lr);
        let act = (g * g) * (dot * f16_to_f32(bits));
        *out_tile.get_unchecked_mut(lr) = act;
        sum_sq += (act as f64) * (act as f64);
        idx += 1;
    }

    (n_act, sum_sq)
}

/// Fast single-pass AVX2 SubLN scale-multiply (`out[i] *= inv_rms * subln_w[i]`).
#[target_feature(enable = "avx2")]
unsafe fn scale_subln_avx2(out: &mut [f32], subln_w: &[f32], inv_rms: f32) {
    let n = out.len();
    let op = out.as_mut_ptr();
    let wp = subln_w.as_ptr();
    let v_inv = _mm256_set1_ps(inv_rms);
    let mut j = 0usize;
    while j + 8 <= n {
        let v = _mm256_loadu_ps(op.add(j));
        let w = _mm256_loadu_ps(wp.add(j));
        _mm256_storeu_ps(op.add(j), _mm256_mul_ps(_mm256_mul_ps(v, v_inv), w));
        j += 8;
    }
    while j < n {
        *op.add(j) = (*op.add(j) * inv_rms) * *wp.add(j);
        j += 1;
    }
}

/// 2-row-unrolled `Q8_0` AVX2 GEMV:
/// - In-register 4-block `_mm256_hadd_epi32` + `_mm_cvtph_ps` (zero `c_arr` store-forwarding stall, zero branches!)
/// - Full-row + scale `_MM_HINT_NTA` prefetch strictly bounded within `row_stride` (zero GEP UB, preserves 3 MB L3!)
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q8_0_chunk_avx2(
    w_data: &[u8],
    row_start: usize,
    row_stride: usize,
    in_dim: usize,
    n_blocks: usize,
    xq: &[i8],
    xs: &[f32],
    out_chunk: &mut [f32],
) {
    let ones_16 = _mm256_set1_epi16(1);
    let xq_ptr = xq.as_ptr();
    let xs_ptr = xs.as_ptr();
    let n_rows = out_chunk.len();
    let base_ptr = w_data.as_ptr();

    let pf_row_nta = |abs_r: usize| {
        let p = base_ptr.add(abs_r * row_stride);
        // Prefetch scales cache line first (at +in_dim), then stream weight lines via NTA
        if in_dim < row_stride {
            _mm_prefetch(p.add(in_dim) as *const i8, _MM_HINT_T0);
        }
        let mut off = 0usize;
        while off < in_dim {
            _mm_prefetch(p.add(off) as *const i8, _MM_HINT_NTA);
            off += 256;
        }
    };

    let mut local_r = 0usize;
    // 2-row unrolled path: halves xq L1d loads and doubles DDR4 MLP!
    while local_r + 2 <= n_rows {
        let r0 = row_start + local_r;
        let r1 = r0 + 1;
        if local_r + 3 < n_rows {
            pf_row_nta(r0 + 2);
            pf_row_nta(r1 + 2);
        }

        let rp0 = base_ptr.add(r0 * row_stride);
        let rp1 = base_ptr.add(r1 * row_stride);
        let sp0 = rp0.add(in_dim);
        let sp1 = rp1.add(in_dim);

        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();

        let mut b = 0usize;
        while b + 4 <= n_blocks {
            let xq0 = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(xq_ptr.add((b + 1) * 32) as *const __m256i);
            let xq2 = _mm256_loadu_si256(xq_ptr.add((b + 2) * 32) as *const __m256i);
            let xq3 = _mm256_loadu_si256(xq_ptr.add((b + 3) * 32) as *const __m256i);
            let x_sc4 = _mm_loadu_ps(xs_ptr.add(b));

            macro_rules! dot4_row {
                ($rp:expr, $sp:expr, $acc:ident) => {
                    let w0 = _mm256_loadu_si256($rp.add(b * 32) as *const __m256i);
                    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(xq0, w0)), ones_16);
                    let w1 = _mm256_loadu_si256($rp.add((b + 1) * 32) as *const __m256i);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(xq1, w1)), ones_16);
                    let w2 = _mm256_loadu_si256($rp.add((b + 2) * 32) as *const __m256i);
                    let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w2, w2), _mm256_sign_epi8(xq2, w2)), ones_16);
                    let w3 = _mm256_loadu_si256($rp.add((b + 3) * 32) as *const __m256i);
                    let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w3, w3), _mm256_sign_epi8(xq3, w3)), ones_16);

                    let h01 = _mm256_hadd_epi32(p0, p1);
                    let h23 = _mm256_hadd_epi32(p2, p3);
                    let h0123 = _mm256_hadd_epi32(h01, h23);
                    let sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));

                    let w_sc4 = _mm_cvtph_ps(_mm_loadl_epi64($sp.add(2 * b) as *const __m128i));
                    $acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(w_sc4, x_sc4), $acc);
                };
            }

            dot4_row!(rp0, sp0, acc0);
            dot4_row!(rp1, sp1, acc1);
            b += 4;
        }

        let mut s0 = hsum128_ps(acc0);
        let mut s1 = hsum128_ps(acc1);
        while b < n_blocks {
            let x_sc = *xs_ptr.add(b);
            if x_sc != 0.0 {
                let xqv = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
                let w0 = _mm256_loadu_si256(rp0.add(b * 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(xqv, w0)), ones_16);
                let b0 = u16::from_le_bytes([*sp0.add(2 * b), *sp0.add(2 * b + 1)]);
                s0 = hsum256_ps(_mm256_cvtepi32_ps(p0)).mul_add(f16_to_f32(b0) * x_sc, s0);

                let w1 = _mm256_loadu_si256(rp1.add(b * 32) as *const __m256i);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(xqv, w1)), ones_16);
                let b1 = u16::from_le_bytes([*sp1.add(2 * b), *sp1.add(2 * b + 1)]);
                s1 = hsum256_ps(_mm256_cvtepi32_ps(p1)).mul_add(f16_to_f32(b1) * x_sc, s1);
            }
            b += 1;
        }

        *out_chunk.get_unchecked_mut(local_r) = s0;
        *out_chunk.get_unchecked_mut(local_r + 1) = s1;
        local_r += 2;
    }

    // Residual odd row
    if local_r < n_rows {
        let r = row_start + local_r;
        let rp = base_ptr.add(r * row_stride);
        let sp = rp.add(in_dim);
        let mut acc = _mm_setzero_ps();
        let mut b = 0usize;
        while b + 4 <= n_blocks {
            let xq0 = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(xq_ptr.add((b + 1) * 32) as *const __m256i);
            let xq2 = _mm256_loadu_si256(xq_ptr.add((b + 2) * 32) as *const __m256i);
            let xq3 = _mm256_loadu_si256(xq_ptr.add((b + 3) * 32) as *const __m256i);
            let x_sc4 = _mm_loadu_ps(xs_ptr.add(b));

            let w0 = _mm256_loadu_si256(rp.add(b * 32) as *const __m256i);
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(xq0, w0)), ones_16);
            let w1 = _mm256_loadu_si256(rp.add((b + 1) * 32) as *const __m256i);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(xq1, w1)), ones_16);
            let w2 = _mm256_loadu_si256(rp.add((b + 2) * 32) as *const __m256i);
            let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w2, w2), _mm256_sign_epi8(xq2, w2)), ones_16);
            let w3 = _mm256_loadu_si256(rp.add((b + 3) * 32) as *const __m256i);
            let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w3, w3), _mm256_sign_epi8(xq3, w3)), ones_16);

            let h01 = _mm256_hadd_epi32(p0, p1);
            let h23 = _mm256_hadd_epi32(p2, p3);
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            let w_sc4 = _mm_cvtph_ps(_mm_loadl_epi64(sp.add(2 * b) as *const __m128i));
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(w_sc4, x_sc4), acc);
            b += 4;
        }
        let mut s = hsum128_ps(acc);
        while b < n_blocks {
            let x_sc = *xs_ptr.add(b);
            if x_sc != 0.0 {
                let xqv = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
                let w = _mm256_loadu_si256(rp.add(b * 32) as *const __m256i);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(xqv, w)), ones_16);
                let bits = u16::from_le_bytes([*sp.add(2 * b), *sp.add(2 * b + 1)]);
                s = hsum256_ps(_mm256_cvtepi32_ps(p)).mul_add(f16_to_f32(bits) * x_sc, s);
            }
            b += 1;
        }
        *out_chunk.get_unchecked_mut(local_r) = s;
    }
}

/// Detect runtime AVX-512 BW+VL+VNNI support (x86_64 only).
#[inline]
fn has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Detect runtime AVX-512 BW+VL support for 512-bit 2-bit LUT `vpshufb` (x86_64 only).
#[inline]
fn has_avx512_bw() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// VEX-encoded `AVX-VNNI` `vpdpbusd` via inline asm.
/// `core::arch::x86_64::_mm256_dpbusd_epi32` emits EVEX (AVX-512VL+VNNI), which raises SIGILL
/// on AVX-VNNI-only CPUs (Intel 12th-14th / Core Ultra without AVX-512).
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dpbusd_vex(mut acc: __m256i, a_u8: __m256i, b_i8: __m256i) -> __m256i {
    std::arch::asm!(
        "{{vex}} vpdpbusd {acc}, {a}, {b}",
        acc = inout(ymm_reg) acc,
        a = in(ymm_reg) a_u8,
        b = in(ymm_reg) b_i8,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

/// Runtime-dispatched `AVX-VNNI` (VEX `vpdpbusd`) 2-row-unrolled `Q8_0` GEMV.
/// Exact even for `w == -128` because `xq` is clamped to `[-127, 127]` (`_mm256_sign_epi8(-128, -128) = 0x80 = 128u8`).
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn gemv_q8_0_chunk_avxvnni(
    w_data: &[u8],
    row_start: usize,
    row_stride: usize,
    in_dim: usize,
    n_blocks: usize,
    xq: &[i8],
    xs: &[f32],
    out_chunk: &mut [f32],
) {
    let zero = _mm256_setzero_si256();
    let xq_ptr = xq.as_ptr();
    let xs_ptr = xs.as_ptr();
    let n_rows = out_chunk.len();
    let base_ptr = w_data.as_ptr();

    let mut local_r = 0usize;
    while local_r + 2 <= n_rows {
        let r0 = row_start + local_r;
        let r1 = r0 + 1;
        let rp0 = base_ptr.add(r0 * row_stride);
        let rp1 = base_ptr.add(r1 * row_stride);
        let sp0 = rp0.add(in_dim);
        let sp1 = rp1.add(in_dim);
        if in_dim < row_stride {
            _mm_prefetch(sp0 as *const i8, _MM_HINT_T0);
            _mm_prefetch(sp1 as *const i8, _MM_HINT_T0);
        }

        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut b = 0usize;
        while b + 4 <= n_blocks {
            if b + 10 < n_blocks {
                let pf0 = (b + 8) * 32;
                let pf1 = (b + 10) * 32;
                _mm_prefetch(rp0.add(pf0) as *const i8, _MM_HINT_T0);
                _mm_prefetch(rp0.add(pf1) as *const i8, _MM_HINT_T0);
                _mm_prefetch(rp1.add(pf0) as *const i8, _MM_HINT_T0);
                _mm_prefetch(rp1.add(pf1) as *const i8, _MM_HINT_T0);
            }
            let xq0 = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(xq_ptr.add((b + 1) * 32) as *const __m256i);
            let xq2 = _mm256_loadu_si256(xq_ptr.add((b + 2) * 32) as *const __m256i);
            let xq3 = _mm256_loadu_si256(xq_ptr.add((b + 3) * 32) as *const __m256i);
            let x_sc4 = _mm_loadu_ps(xs_ptr.add(b));

            macro_rules! dpbusd4_row {
                ($rp:expr, $sp:expr, $acc:ident) => {
                    let w0 = _mm256_loadu_si256($rp.add(b * 32) as *const __m256i);
                    let p0 = dpbusd_vex(zero, _mm256_sign_epi8(w0, w0), _mm256_sign_epi8(xq0, w0));
                    let w1 = _mm256_loadu_si256($rp.add((b + 1) * 32) as *const __m256i);
                    let p1 = dpbusd_vex(zero, _mm256_sign_epi8(w1, w1), _mm256_sign_epi8(xq1, w1));
                    let w2 = _mm256_loadu_si256($rp.add((b + 2) * 32) as *const __m256i);
                    let p2 = dpbusd_vex(zero, _mm256_sign_epi8(w2, w2), _mm256_sign_epi8(xq2, w2));
                    let w3 = _mm256_loadu_si256($rp.add((b + 3) * 32) as *const __m256i);
                    let p3 = dpbusd_vex(zero, _mm256_sign_epi8(w3, w3), _mm256_sign_epi8(xq3, w3));

                    let h01 = _mm256_hadd_epi32(p0, p1);
                    let h23 = _mm256_hadd_epi32(p2, p3);
                    let h0123 = _mm256_hadd_epi32(h01, h23);
                    let sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
                    let w_sc4 = _mm_cvtph_ps(_mm_loadl_epi64($sp.add(2 * b) as *const __m128i));
                    $acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(w_sc4, x_sc4), $acc);
                };
            }
            dpbusd4_row!(rp0, sp0, acc0);
            dpbusd4_row!(rp1, sp1, acc1);
            b += 4;
        }
        let mut s0 = hsum128_ps(acc0);
        let mut s1 = hsum128_ps(acc1);
        while b < n_blocks {
            let x_sc = *xs_ptr.add(b);
            if x_sc != 0.0 {
                let xqv = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
                let w0 = _mm256_loadu_si256(rp0.add(b * 32) as *const __m256i);
                let p0 = dpbusd_vex(zero, _mm256_sign_epi8(w0, w0), _mm256_sign_epi8(xqv, w0));
                let b0 = u16::from_le_bytes([*sp0.add(2 * b), *sp0.add(2 * b + 1)]);
                s0 = hsum256_ps(_mm256_cvtepi32_ps(p0)).mul_add(f16_to_f32(b0) * x_sc, s0);

                let w1 = _mm256_loadu_si256(rp1.add(b * 32) as *const __m256i);
                let p1 = dpbusd_vex(zero, _mm256_sign_epi8(w1, w1), _mm256_sign_epi8(xqv, w1));
                let b1 = u16::from_le_bytes([*sp1.add(2 * b), *sp1.add(2 * b + 1)]);
                s1 = hsum256_ps(_mm256_cvtepi32_ps(p1)).mul_add(f16_to_f32(b1) * x_sc, s1);
            }
            b += 1;
        }
        *out_chunk.get_unchecked_mut(local_r) = s0;
        *out_chunk.get_unchecked_mut(local_r + 1) = s1;
        local_r += 2;
    }

    if local_r < n_rows {
        let r = row_start + local_r;
        let rp = base_ptr.add(r * row_stride);
        let sp = rp.add(in_dim);
        let mut acc = _mm_setzero_ps();
        let mut b = 0usize;
        while b + 4 <= n_blocks {
            let xq0 = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(xq_ptr.add((b + 1) * 32) as *const __m256i);
            let xq2 = _mm256_loadu_si256(xq_ptr.add((b + 2) * 32) as *const __m256i);
            let xq3 = _mm256_loadu_si256(xq_ptr.add((b + 3) * 32) as *const __m256i);
            let x_sc4 = _mm_loadu_ps(xs_ptr.add(b));

            let w0 = _mm256_loadu_si256(rp.add(b * 32) as *const __m256i);
            let p0 = dpbusd_vex(zero, _mm256_sign_epi8(w0, w0), _mm256_sign_epi8(xq0, w0));
            let w1 = _mm256_loadu_si256(rp.add((b + 1) * 32) as *const __m256i);
            let p1 = dpbusd_vex(zero, _mm256_sign_epi8(w1, w1), _mm256_sign_epi8(xq1, w1));
            let w2 = _mm256_loadu_si256(rp.add((b + 2) * 32) as *const __m256i);
            let p2 = dpbusd_vex(zero, _mm256_sign_epi8(w2, w2), _mm256_sign_epi8(xq2, w2));
            let w3 = _mm256_loadu_si256(rp.add((b + 3) * 32) as *const __m256i);
            let p3 = dpbusd_vex(zero, _mm256_sign_epi8(w3, w3), _mm256_sign_epi8(xq3, w3));

            let h01 = _mm256_hadd_epi32(p0, p1);
            let h23 = _mm256_hadd_epi32(p2, p3);
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            let w_sc4 = _mm_cvtph_ps(_mm_loadl_epi64(sp.add(2 * b) as *const __m128i));
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(w_sc4, x_sc4), acc);
            b += 4;
        }
        let mut s = hsum128_ps(acc);
        while b < n_blocks {
            let x_sc = *xs_ptr.add(b);
            if x_sc != 0.0 {
                let xqv = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
                let w = _mm256_loadu_si256(rp.add(b * 32) as *const __m256i);
                let p = dpbusd_vex(zero, _mm256_sign_epi8(w, w), _mm256_sign_epi8(xqv, w));
                let bits = u16::from_le_bytes([*sp.add(2 * b), *sp.add(2 * b + 1)]);
                s = hsum256_ps(_mm256_cvtepi32_ps(p)).mul_add(f16_to_f32(bits) * x_sc, s);
            }
            b += 1;
        }
        *out_chunk.get_unchecked_mut(local_r) = s;
    }
}

/// Compile-checked `AVX-512 VNNI` (`_mm512_dpbusd_epi32`) `Q8_0` GEMV for Xeon / Zen 4-5.
/// Exact for `w == -128` (`_mm512_abs_epi8(-128) = 0x80 = +128u8`, `xq` clamped to `[-127, 127]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_q8_0_chunk_avx512vnni(
    w_data: &[u8],
    row_start: usize,
    row_stride: usize,
    in_dim: usize,
    n_blocks: usize,
    xq: &[i8],
    xs: &[f32],
    out_chunk: &mut [f32],
) {
    let zero512 = _mm512_setzero_si512();
    let zero256 = _mm256_setzero_si256();
    let xq_ptr = xq.as_ptr();
    let xs_ptr = xs.as_ptr();
    let base_ptr = w_data.as_ptr();

    for (local_r, out_val) in out_chunk.iter_mut().enumerate() {
        let rp = base_ptr.add((row_start + local_r) * row_stride);
        let sp = rp.add(in_dim);
        let mut acc = _mm_setzero_ps();
        let mut b = 0usize;
        while b + 4 <= n_blocks {
            if b + 10 < n_blocks {
                _mm_prefetch(rp.add((b + 8) * 32) as *const i8, _MM_HINT_T0);
                _mm_prefetch(rp.add((b + 10) * 32) as *const i8, _MM_HINT_T0);
            }
            let x01 = _mm512_loadu_si512(xq_ptr.add(b * 32) as *const __m512i);
            let w01 = _mm512_loadu_si512(rp.add(b * 32) as *const __m512i);
            let neg01 = _mm512_cmpgt_epi8_mask(zero512, w01);
            let p01 = _mm512_dpbusd_epi32(
                zero512,
                _mm512_abs_epi8(w01),
                _mm512_mask_sub_epi8(x01, neg01, zero512, x01),
            );

            let x23 = _mm512_loadu_si512(xq_ptr.add((b + 2) * 32) as *const __m512i);
            let w23 = _mm512_loadu_si512(rp.add((b + 2) * 32) as *const __m512i);
            let neg23 = _mm512_cmpgt_epi8_mask(zero512, w23);
            let p23 = _mm512_dpbusd_epi32(
                zero512,
                _mm512_abs_epi8(w23),
                _mm512_mask_sub_epi8(x23, neg23, zero512, x23),
            );

            let h01 = _mm256_hadd_epi32(
                _mm512_castsi512_si256(p01),
                _mm512_extracti64x4_epi64(p01, 1),
            );
            let h23 = _mm256_hadd_epi32(
                _mm512_castsi512_si256(p23),
                _mm512_extracti64x4_epi64(p23, 1),
            );
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            let w_sc4 = _mm_cvtph_ps(_mm_loadl_epi64(sp.add(2 * b) as *const __m128i));
            let x_sc4 = _mm_loadu_ps(xs_ptr.add(b));
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(w_sc4, x_sc4), acc);
            b += 4;
        }
        let mut s = hsum128_ps(acc);
        while b < n_blocks {
            let x_sc = *xs_ptr.add(b);
            if x_sc != 0.0 {
                let xqv = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
                let w = _mm256_loadu_si256(rp.add(b * 32) as *const __m256i);
                let neg = _mm256_cmpgt_epi8_mask(zero256, w);
                let p = _mm256_dpbusd_epi32(
                    zero256,
                    _mm256_abs_epi8(w),
                    _mm256_mask_sub_epi8(xqv, neg, zero256, xqv),
                );
                let bits = u16::from_le_bytes([*sp.add(2 * b), *sp.add(2 * b + 1)]);
                s = hsum256_ps(_mm256_cvtepi32_ps(p)).mul_add(f16_to_f32(bits) * x_sc, s);
            }
            b += 1;
        }
        *out_val = s;
    }
}

impl KernelBackend for Avx2Backend {
    fn name(&self) -> &'static str {
        if has_avx512_vnni() {
            "avx512-vnni-f16c-bmi1"
        } else if std::is_x86_feature_detected!("avxvnni") {
            "avx2-vnni-fma-f16c-bmi1"
        } else {
            "avx2-fma-f16c-bmi1"
        }
    }

    fn c_name(&self) -> &'static CStr {
        if has_avx512_vnni() {
            c"avx512-vnni-f16c-bmi1"
        } else if std::is_x86_feature_detected!("avxvnni") {
            c"avx2-vnni-fma-f16c-bmi1"
        } else {
            c"avx2-fma-f16c-bmi1"
        }
    }

    fn fwht_inplace(&self, x: &mut [f32], rad: &[f32], ws: &mut KernelWorkspace) -> Result<(), KernelError> {
        unsafe { fwht_full_avx2(x, rad, ws) }
    }

    fn build_lut_arm10(&self, x: &[f32], out: &mut LutBuf<Arm10Grid>) -> Result<(), KernelError> {
        unsafe { build_lut_avx2(x, &ARM10_GRID, false, out) }
    }

    fn build_lut_arm7(&self, x: &[f32], out: &mut LutBuf<Arm7Grid>) -> Result<(), KernelError> {
        unsafe { build_lut_avx2(x, &ARM7_POS_GRID, true, out) }
    }

    fn quantize_act_q8_0_into(&self, x: &[f32], xq: &mut [i8], xs: &mut [f32]) -> Result<(), KernelError> {
        unsafe { quantize_act_q8_0_avx2(x, xq, xs) }
    }

    fn gemv_q2_arm10(
        &self,
        w: &Q2Arm10View<'_>,
        lut: &LutBuf<Arm10Grid>,
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        validate_q2_arm10(w, lut, out.len())?;
        let n_kblk = w.in_dim.div_ceil(K_BLK);
        let tile_w_stride = w.k_bytes * 32;
        let lut_u8 = &lut.biased_u8;
        let lut_scales = &lut.scales;

        // Use 64-row (2-tile) paired chunks to halve LUT L1d loads and double DRAM MLP
        if w.n_tiles >= 8 {
            out.par_chunks_mut(64).enumerate().for_each(|(pair_i, out_pair)| {
                let t0 = pair_i * 2;
                if out_pair.len() > 32 {
                    let (o0, o1) = out_pair.split_at_mut(32);
                    let w0 = &w.weights[t0 * tile_w_stride..(t0 + 1) * tile_w_stride];
                    let w1 = &w.weights[(t0 + 1) * tile_w_stride..(t0 + 2) * tile_w_stride];
                    let s0 = &w.scales_f16_bytes[t0 * 64..(t0 + 1) * 64];
                    let s1 = &w.scales_f16_bytes[(t0 + 1) * 64..(t0 + 2) * 64];
                    unsafe {
                        gemv_q2_arm10_2tiles_avx2(w0, w1, s0, s1, w.k_bytes, n_kblk, lut_u8, lut_scales, o0, o1);
                    }
                } else {
                    let w0 = &w.weights[t0 * tile_w_stride..(t0 + 1) * tile_w_stride];
                    let s0 = &w.scales_f16_bytes[t0 * 64..(t0 + 1) * 64];
                    unsafe {
                        gemv_q2_arm10_tile_avx2(w0, s0, w.k_bytes, n_kblk, lut_u8, lut_scales, out_pair);
                    }
                }
            });
        } else {
            for (pair_i, out_pair) in out.chunks_mut(64).enumerate() {
                let t0 = pair_i * 2;
                if out_pair.len() > 32 {
                    let (o0, o1) = out_pair.split_at_mut(32);
                    let w0 = &w.weights[t0 * tile_w_stride..(t0 + 1) * tile_w_stride];
                    let w1 = &w.weights[(t0 + 1) * tile_w_stride..(t0 + 2) * tile_w_stride];
                    let s0 = &w.scales_f16_bytes[t0 * 64..(t0 + 1) * 64];
                    let s1 = &w.scales_f16_bytes[(t0 + 1) * 64..(t0 + 2) * 64];
                    unsafe {
                        gemv_q2_arm10_2tiles_avx2(w0, w1, s0, s1, w.k_bytes, n_kblk, lut_u8, lut_scales, o0, o1);
                    }
                } else {
                    let w0 = &w.weights[t0 * tile_w_stride..(t0 + 1) * tile_w_stride];
                    let s0 = &w.scales_f16_bytes[t0 * 64..(t0 + 1) * 64];
                    unsafe {
                        gemv_q2_arm10_tile_avx2(w0, s0, w.k_bytes, n_kblk, lut_u8, lut_scales, out_pair);
                    }
                }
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
        let tile_w_stride = w.k_bytes * 32;
        let tile_p_stride = w.k_groups * 4;
        let lut_u8 = &lut.biased_u8;
        let lut_scales = &lut.scales;

        // Avoid Rayon barrier overhead on tiny 8-tile KV=256 v_proj (runs in ~5 us serial!)
        if w.n_tiles >= 16 {
            out.par_chunks_mut(32).enumerate().for_each(|(t, out_tile)| {
                let tile_w = &w.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let tile_p = &w.polarity_u32_bytes[t * tile_p_stride..(t + 1) * tile_p_stride];
                let tile_s = &w.scales_f16_bytes[t * 64..(t + 1) * 64];
                unsafe {
                    gemv_q2_arm7_m8_tile_avx2(
                        tile_w, tile_p, tile_s, w.k_groups, n_kblk, lut_u8, lut_scales, out_tile,
                    );
                }
            });
        } else {
            for (t, out_tile) in out.chunks_mut(32).enumerate() {
                let tile_w = &w.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let tile_p = &w.polarity_u32_bytes[t * tile_p_stride..(t + 1) * tile_p_stride];
                let tile_s = &w.scales_f16_bytes[t * 64..(t + 1) * 64];
                unsafe {
                    gemv_q2_arm7_m8_tile_avx2(
                        tile_w, tile_p, tile_s, w.k_groups, n_kblk, lut_u8, lut_scales, out_tile,
                    );
                }
            }
        }
        Ok(())
    }

    fn gemm_q2_arm10_t4(
        &self,
        w: &Q2Arm10View<'_>,
        luts: [&LutBuf<Arm10Grid>; 4],
        outs: &mut [&mut [f32]; 4],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError> {
        for tok in 0..4 {
            validate_q2_arm10(w, luts[tok], outs[tok].len())?;
        }
        let n_pairs = w.in_dim / 2;
        let n_kblk = w.in_dim.div_ceil(K_BLK);
        let tile_w_stride = w.k_bytes * 32;

        // Interleave 4 tokens' LUTs into [n_pairs][4][16] (64B/pair, 1 stream, zero 4K-aliasing!)
        ws.ensure_t4(n_pairs);
        let il = &mut ws.t4_interleaved[..n_pairs * 64];
        for p in 0..n_pairs {
            let dst = p * 64;
            let src = p * 16;
            il[dst..dst + 16].copy_from_slice(&luts[0].biased_u8[src..src + 16]);
            il[dst + 16..dst + 32].copy_from_slice(&luts[1].biased_u8[src..src + 16]);
            il[dst + 32..dst + 48].copy_from_slice(&luts[2].biased_u8[src..src + 16]);
            il[dst + 48..dst + 64].copy_from_slice(&luts[3].biased_u8[src..src + 16]);
        }

        let scales = [
            luts[0].scales.as_slice(),
            luts[1].scales.as_slice(),
            luts[2].scales.as_slice(),
            luts[3].scales.as_slice(),
        ];

        let [o0, o1, o2, o3] = outs;
        o0.fill(0.0);
        o1.fill(0.0);
        o2.fill(0.0);
        o3.fill(0.0);

        // K-block outer loop: 8 K_BLKs = 8 KB interleaved LUT -> 100% L1d-hot even for I=4096!
        const K_TILE_BLKS: usize = 8;
        let mut b_start = 0usize;
        while b_start < n_kblk {
            let b_end = (b_start + K_TILE_BLKS).min(n_kblk);
            let is_final = b_end == n_kblk;
            let il_ro: &[u8] = il;

            if w.n_tiles >= 4 {
                o0.par_chunks_mut(32)
                    .zip(o1.par_chunks_mut(32))
                    .zip(o2.par_chunks_mut(32))
                    .zip(o3.par_chunks_mut(32))
                    .enumerate()
                    .for_each(|(t, (((c0, c1), c2), c3))| {
                        let tile_w = &w.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                        let tile_s = &w.scales_f16_bytes[t * 64..(t + 1) * 64];
                        unsafe {
                            gemm_q2_arm10_t4_kchunk_tile_avx2(
                                tile_w, tile_s, w.k_bytes, b_start, b_end, is_final, il_ro, scales, c0, c1, c2, c3,
                            );
                        }
                    });
            } else {
                for (t, (((c0, c1), c2), c3)) in o0
                    .chunks_mut(32)
                    .zip(o1.chunks_mut(32))
                    .zip(o2.chunks_mut(32))
                    .zip(o3.chunks_mut(32))
                    .enumerate()
                {
                    let tile_w = &w.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                    let tile_s = &w.scales_f16_bytes[t * 64..(t + 1) * 64];
                    unsafe {
                        gemm_q2_arm10_t4_kchunk_tile_avx2(
                            tile_w, tile_s, w.k_bytes, b_start, b_end, is_final, il_ro, scales, c0, c1, c2, c3,
                        );
                    }
                }
            }
            b_start = b_end;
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
            validate_q2_arm7(w, luts[t], outs[t].len())?;
        }
        let tile_w_stride = w.k_bytes * 32;
        let tile_pol_stride = w.k_groups * 4;
        let n_kblk = w.in_dim.div_ceil(K_BLK);
        let [o0, o1, o2, o3] = outs;

        for (t, (((c0, c1), c2), c3)) in o0
            .chunks_mut(32)
            .zip(o1.chunks_mut(32))
            .zip(o2.chunks_mut(32))
            .zip(o3.chunks_mut(32))
            .enumerate()
        {
            let tw = &w.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
            let tp = &w.polarity_u32_bytes[t * tile_pol_stride..(t + 1) * tile_pol_stride];
            let ts = &w.scales_f16_bytes[t * 64..(t + 1) * 64];
            unsafe {
                gemm_q2_arm7_m8_t4_tile_avx2(tw, tp, ts, w.k_groups, n_kblk, luts, [c0, c1, c2, c3]);
            }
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
        let lut_u8 = &lut.biased_u8;
        let lut_scales = &lut.scales;
        let n_thr = rayon::current_num_threads().max(1);

        if w.n_tiles >= 4 && n_thr > 1 {
            let tiles_per_stripe = w.n_tiles.div_ceil(n_thr);
            let stripe_rows = tiles_per_stripe * 32;
            out.par_chunks_mut(stripe_rows)
                .enumerate()
                .for_each(|(si, out_stripe)| {
                    unsafe {
                        gemv_q2_arm10_g256_stripe_avx2(w, si * tiles_per_stripe, out_stripe, lut_u8, lut_scales);
                    }
                });
        } else {
            unsafe {
                gemv_q2_arm10_g256_stripe_avx2(w, 0, out, lut_u8, lut_scales);
            }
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
        let lut_u8 = &lut.biased_u8;
        let lut_scales = &lut.scales;
        let n_thr = rayon::current_num_threads().max(1);

        if w.n_tiles >= 4 && n_thr > 1 {
            let tiles_per_stripe = w.n_tiles.div_ceil(n_thr);
            let stripe_rows = tiles_per_stripe * 32;
            out.par_chunks_mut(stripe_rows)
                .enumerate()
                .for_each(|(si, out_stripe)| {
                    unsafe {
                        gemv_q2_arm7_m8_g256_stripe_avx2(w, si * tiles_per_stripe, out_stripe, lut_u8, lut_scales);
                    }
                });
        } else {
            unsafe {
                gemv_q2_arm7_m8_g256_stripe_avx2(w, 0, out, lut_u8, lut_scales);
            }
        }
        Ok(())
    }

    fn gemm_q2_arm10_g256_t4(
        &self,
        w: &Q2Arm10G256View<'_>,
        luts: [&LutBuf<Arm10Grid>; 4],
        outs: &mut [&mut [f32]; 4],
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError> {
        for tok in 0..4 {
            validate_q2_arm10_g256(w, luts[tok], outs[tok].len())?;
        }
        let n_pairs = w.in_dim / 2;
        ws.ensure_t4(n_pairs);
        let il = &mut ws.t4_interleaved[..n_pairs * 64];
        interleave_t4_luts(luts, n_pairs, il);
        let scales = [
            luts[0].scales.as_slice(),
            luts[1].scales.as_slice(),
            luts[2].scales.as_slice(),
            luts[3].scales.as_slice(),
        ];
        let il_ro: &[u8] = il;
        let [o0, o1, o2, o3] = outs;
        let n_thr = rayon::current_num_threads().max(1);

        if w.n_tiles >= 4 && n_thr > 1 {
            let tiles_per_stripe = w.n_tiles.div_ceil(n_thr);
            let stripe_rows = tiles_per_stripe * 32;
            o0.par_chunks_mut(stripe_rows)
                .zip(o1.par_chunks_mut(stripe_rows))
                .zip(o2.par_chunks_mut(stripe_rows))
                .zip(o3.par_chunks_mut(stripe_rows))
                .enumerate()
                .for_each(|(si, (((c0, c1), c2), c3))| unsafe {
                    gemm_q2_arm10_g256_t4_stripe_avx2(
                        w,
                        si * tiles_per_stripe,
                        il_ro,
                        scales,
                        [c0, c1, c2, c3],
                    );
                });
        } else {
            unsafe {
                gemm_q2_arm10_g256_t4_stripe_avx2(w, 0, il_ro, scales, [o0, o1, o2, o3]);
            }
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
            validate_q2_arm7_g256(w, luts[t], outs[t].len())?;
        }
        let tile_w_stride = w.k_bytes * 32;
        let tile_p_stride = w.k_groups * 4;
        let tile_s_stride = w.n_groups * 64;
        let [o0, o1, o2, o3] = outs;
        let n_thr = rayon::current_num_threads().max(1);

        if w.n_tiles >= 4 && n_thr > 1 {
            let tiles_per_stripe = w.n_tiles.div_ceil(n_thr);
            let stripe_rows = tiles_per_stripe * 32;
            o0.par_chunks_mut(stripe_rows)
                .zip(o1.par_chunks_mut(stripe_rows))
                .zip(o2.par_chunks_mut(stripe_rows))
                .zip(o3.par_chunks_mut(stripe_rows))
                .enumerate()
                .for_each(|(si, (((s0, s1), s2), s3))| {
                    let t_base = si * tiles_per_stripe;
                    for (lt, (((c0, c1), c2), c3)) in s0
                        .chunks_mut(32)
                        .zip(s1.chunks_mut(32))
                        .zip(s2.chunks_mut(32))
                        .zip(s3.chunks_mut(32))
                        .enumerate()
                    {
                        let t = t_base + lt;
                        let tw = &w.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                        let tp = &w.polarity_u32_bytes[t * tile_p_stride..(t + 1) * tile_p_stride];
                        let ts = &w.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
                        unsafe {
                            gemm_q2_arm7_m8_g256_t4_tile_avx2(tw, tp, ts, w.n_groups, luts, [c0, c1, c2, c3]);
                        }
                    }
                });
        } else {
            for (t, (((c0, c1), c2), c3)) in o0
                .chunks_mut(32)
                .zip(o1.chunks_mut(32))
                .zip(o2.chunks_mut(32))
                .zip(o3.chunks_mut(32))
                .enumerate()
            {
                let tw = &w.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let tp = &w.polarity_u32_bytes[t * tile_p_stride..(t + 1) * tile_p_stride];
                let ts = &w.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
                unsafe {
                    gemm_q2_arm7_m8_g256_t4_tile_avx2(tw, tp, ts, w.n_groups, luts, [c0, c1, c2, c3]);
                }
            }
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

        let n_kblk = w_gate.in_dim.div_ceil(K_BLK);
        let tile_w_stride = w_gate.k_bytes * 32;
        let lut_u8 = &lut.biased_u8;
        let lut_scales = &lut.scales;

        // Single fused Rayon barrier: W_gate + BMI1 scan + 4-row batched prefetched W_up + ReLU^2 + f64 sum_sq!
        let (active_count, sum_sq) = if w_gate.n_tiles >= 4 {
            out_normed
                .par_chunks_mut(32)
                .enumerate()
                .map(|(t, out_tile)| {
                    let wg_t = &w_gate.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                    let sg_t = &w_gate.scales_f16_bytes[t * 64..(t + 1) * 64];
                    unsafe {
                        ffn_fused_tile_avx2(
                            t, wg_t, sg_t, w_up, x_rot, lut_u8, lut_scales, k_bytes, n_kblk, out_tile,
                        )
                    }
                })
                .reduce(|| (0usize, 0.0f64), |(a0, s0), (a1, s1)| (a0 + a1, s0 + s1))
        } else {
            let mut act_tot = 0usize;
            let mut sq_tot = 0.0f64;
            for (t, out_tile) in out_normed.chunks_mut(32).enumerate() {
                let wg_t = &w_gate.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let sg_t = &w_gate.scales_f16_bytes[t * 64..(t + 1) * 64];
                let (a, s) = unsafe {
                    ffn_fused_tile_avx2(
                        t, wg_t, sg_t, w_up, x_rot, lut_u8, lut_scales, k_bytes, n_kblk, out_tile,
                    )
                };
                act_tot += a;
                sq_tot += s;
            }
            (act_tot, sq_tot)
        };

        if active_count == 0 {
            return Ok(0);
        }

        let inv_rms = (1.0f64 / (sum_sq / (i_dim as f64) + (eps as f64)).sqrt()) as f32;
        unsafe {
            scale_subln_avx2(out_normed, subln_w, inv_rms);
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

        let use_avx512vnni = has_avx512_vnni();
        let use_avxvnni = std::is_x86_feature_detected!("avxvnni");
        let n_thr = rayon::current_num_threads().max(1);

        let run_chunk = |row_start: usize, out_c: &mut [f32]| unsafe {
            #[cfg(target_arch = "x86_64")]
            if use_avx512vnni {
                gemv_q8_0_chunk_avx512vnni(w.data, row_start, w.row_stride, w.in_dim, w.n_blocks, xq, xs, out_c);
                return;
            }
            let _ = use_avx512vnni;
            if use_avxvnni {
                gemv_q8_0_chunk_avxvnni(w.data, row_start, w.row_stride, w.in_dim, w.n_blocks, xq, xs, out_c);
            } else {
                gemv_q8_0_chunk_avx2(w.data, row_start, w.row_stride, w.in_dim, w.n_blocks, xq, xs, out_c);
            }
        };

        if w.out_dim >= 256 && n_thr > 1 {
            // Static N_threads stripes rounded up to even row count for 2-row unroll efficiency.
            let stripe = ((w.out_dim.div_ceil(n_thr) + 1) & !1).max(2);
            out.par_chunks_mut(stripe)
                .enumerate()
                .for_each(|(si, out_c)| run_chunk(si * stripe, out_c));
        } else {
            run_chunk(0, out);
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

        let mut x_sum32 = vec![0i32; w.n_blocks];
        for b in 0..w.n_blocks {
            let mut s = 0i32;
            let base = b * 32;
            for i in 0..32 {
                s += xq[base + i] as i32;
            }
            x_sum32[b] = s;
        }

        let use_avxvnni = std::is_x86_feature_detected!("avxvnni");
        let n_thr = rayon::current_num_threads().max(1);
        let run_chunk = |row_start: usize, out_c: &mut [f32]| unsafe {
            if use_avxvnni {
                gemv_q4_0_chunk_avxvnni(w.data, row_start, w.row_stride, w.in_dim, w.n_blocks, xq, xs, &x_sum32, out_c);
            } else {
                gemv_q4_0_chunk_avx2(w.data, row_start, w.row_stride, w.in_dim, w.n_blocks, xq, xs, &x_sum32, out_c);
            }
        };

        if w.out_dim >= 256 && n_thr > 1 {
            let stripe = ((w.out_dim.div_ceil(n_thr) + 1) & !1).max(2);
            out.par_chunks_mut(stripe)
                .enumerate()
                .for_each(|(si, out_c)| run_chunk(si * stripe, out_c));
        } else {
            run_chunk(0, out);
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

        let mut x_sum16 = vec![0i32; w.n_sb16];
        for sb in 0..w.n_sb16 {
            let mut s = 0i32;
            let base = sb * 16;
            for i in 0..16 {
                s += xq[base + i] as i32;
            }
            x_sum16[sb] = s;
        }

        let use_avxvnni = std::is_x86_feature_detected!("avxvnni");
        let n_thr = rayon::current_num_threads().max(1);
        let run_chunk = |row_start: usize, out_c: &mut [f32]| unsafe {
            if use_avxvnni {
                gemv_q6_k_chunk_avxvnni(w.data, row_start, w.row_stride, w.in_dim, w.n_super, xq, xs, &x_sum16, out_c);
            } else {
                gemv_q6_k_chunk_avx2(w.data, row_start, w.row_stride, w.in_dim, w.n_super, xq, xs, &x_sum16, out_c);
            }
        };

        if w.out_dim >= 256 && n_thr > 1 {
            let stripe = ((w.out_dim.div_ceil(n_thr) + 1) & !1).max(2);
            out.par_chunks_mut(stripe)
                .enumerate()
                .for_each(|(si, out_c)| run_chunk(si * stripe, out_c));
        } else {
            run_chunk(0, out);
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
        unsafe { rmsnorm_avx2(x, w, eps, out) }
    }

    fn rmsnorm_inplace(&self, x: &mut [f32], w: &[f32], eps: f32) -> Result<(), KernelError> {
        let n = x.len();
        if n == 0 || w.len() != n {
            return Err(KernelError::InvalidDim);
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(KernelError::InvalidEps);
        }
        unsafe { rmsnorm_inplace_avx2(x, w, eps) }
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
        unsafe { embed_lookup_q8_0_avx2(w, token_id, out) }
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
        let min_stride = (w.in_dim / 2)
            .checked_add(expected_blocks * 2)
            .ok_or(KernelError::InvalidView)?;
        let need_bytes = w
            .out_dim
            .checked_mul(w.row_stride)
            .ok_or(KernelError::InvalidView)?;
        if w.n_blocks != expected_blocks || w.row_stride < min_stride || w.data.len() < need_bytes {
            return Err(KernelError::InvalidView);
        }
        unsafe { embed_lookup_q4_0_avx2(w, token_id, out) }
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
        unsafe { embed_lookup_q6_k_avx2(w, token_id, out) }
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
        unsafe { canon_conv1d_step_avx2(x, w4_t, state, ring_head) };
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
        unsafe { rope_inplace_avx2(x, n_heads, head_dim, cos_half, sin_half) };
        Ok(())
    }

    fn oga_sigmoid_mul_inplace(&self, attn_out: &mut [f32], og: &[f32]) -> Result<(), KernelError> {
        if attn_out.is_empty() || attn_out.len() != og.len() {
            return Err(KernelError::InvalidDim);
        }
        unsafe { oga_sigmoid_mul_avx2(attn_out, og) };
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
        unsafe { skip_v1_blend_avx2(v, v0, v_res_logit, nkv, hd) };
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
        if let Some(p) = partial {
            if p.len() != h {
                return Err(KernelError::InvalidDim);
            }
        }
        if m_total == 1 {
            out.copy_from_slice(&blocks_flat[..h]);
            return Ok(());
        }
        unsafe {
            block_attn_res_reduce_avx2(
                blocks_flat,
                block_inv_rms,
                n_blocks_done,
                partial,
                q_eff,
                eps,
                logits_scratch,
                out,
            )
        }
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
        // Only reject tiny scratch for non-Flash fallback path (`hd % 8 != 0 || nq/nkv > 8`)
        let group = nq / nkv;
        if (hd % 8 != 0 || group > 8) && scores_scratch.len() < nq.checked_mul(valid_len).ok_or(KernelError::InvalidDim)? {
            return Err(KernelError::BufferTooSmall);
        }
        unsafe { check_finite_avx2(q)? };

        let scale = if attn_scale > 0.0 && attn_scale.is_finite() {
            attn_scale
        } else {
            1.0f32 / (hd as f32).sqrt()
        };
        let out_group_len = group * hd;

        // Lower threshold for large nq*hd (e.g. Granite nq=32, hd=128) while keeping tiny 506M serial below 256.
        if nkv >= 2 && (valid_len >= 256 || (nq * hd * valid_len >= 262_144)) {
            out.par_chunks_mut(out_group_len)
                .enumerate()
                .try_for_each(|(kh, out_g)| unsafe {
                    let q_g = &q[kh * out_group_len..(kh + 1) * out_group_len];
                    let kv_off = kh * head_stride_slots * hd;
                    let k_h = &k_cache_f16[kv_off..kv_off + valid_len * hd];
                    let v_h = &v_cache_f16[kv_off..kv_off + valid_len * hd];
                    attn_decode_gqa_kv_group_avx2(q_g, k_h, v_h, valid_len, group, hd, scale, out_g)
                })?;
        } else {
            for kh in 0..nkv {
                let q_g = &q[kh * out_group_len..(kh + 1) * out_group_len];
                let out_g = &mut out[kh * out_group_len..(kh + 1) * out_group_len];
                let kv_off = kh * head_stride_slots * hd;
                let k_h = &k_cache_f16[kv_off..kv_off + valid_len * hd];
                let v_h = &v_cache_f16[kv_off..kv_off + valid_len * hd];
                unsafe {
                    attn_decode_gqa_kv_group_avx2(q_g, k_h, v_h, valid_len, group, hd, scale, out_g)?;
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
        let q_len = nq.checked_mul(hd).ok_or(KernelError::InvalidDim)?;
        if nq == 0
            || nkv == 0
            || hd == 0
            || nq % nkv != 0
            || head_stride_slots < capacity
            || base_pos.checked_add(4).map_or(true, |end| end > capacity)
        {
            return Err(KernelError::InvalidDim);
        }
        for t in 0..4 {
            if q4[t].len() != q_len || out4[t].len() != q_len {
                return Err(KernelError::InvalidDim);
            }
            unsafe { check_finite_avx2(q4[t])? };
        }
        let kv_need = nkv
            .checked_mul(head_stride_slots)
            .and_then(|v| v.checked_mul(hd))
            .ok_or(KernelError::InvalidView)?;
        if k_cache_f16.len() < kv_need || v_cache_f16.len() < kv_need {
            return Err(KernelError::InvalidView);
        }

        // Fast 4x-shared KV sweep when slots [base_pos..base_pos+4) don't wrap past capacity or is_global
        // (Or even simpler: all valid slots [0..vlen_max) already written in ring buffer)
        let group = nq / nkv;
        if hd % 8 == 0 && group <= 8 && (is_global || base_pos + 4 <= capacity) {
            let vlen_max = (base_pos + 4).min(capacity);
            let scale = if attn_scale > 0.0 && attn_scale.is_finite() {
                attn_scale
            } else {
                1.0f32 / (hd as f32).sqrt()
            };
            let out_group_len = group * hd;
            let [o0, o1, o2, o3] = out4;

            // Parallelize Granite (nq=32, hd=128) starting at vlen_max >= 32 while keeping 506M serial < 128.
            if nkv >= 2 && (vlen_max >= 128 || (nq * hd * vlen_max >= 131_072)) {
                o0.par_chunks_mut(out_group_len)
                    .zip(o1.par_chunks_mut(out_group_len))
                    .zip(o2.par_chunks_mut(out_group_len))
                    .zip(o3.par_chunks_mut(out_group_len))
                    .enumerate()
                    .try_for_each(|(kh, (((g0, g1), g2), g3))| unsafe {
                        let q_base = kh * out_group_len;
                        let kv_off = kh * head_stride_slots * hd;
                        let k_h = &k_cache_f16[kv_off..kv_off + vlen_max * hd];
                        let v_h = &v_cache_f16[kv_off..kv_off + vlen_max * hd];
                        attn_prefill_t4_shared_kv_avx2(
                            [
                                &q4[0][q_base..q_base + out_group_len],
                                &q4[1][q_base..q_base + out_group_len],
                                &q4[2][q_base..q_base + out_group_len],
                                &q4[3][q_base..q_base + out_group_len],
                            ],
                            k_h,
                            v_h,
                            base_pos,
                            group,
                            hd,
                            scale,
                            [g0, g1, g2, g3],
                        )
                    })?;
            } else {
                for (((kh, g0), g1), (g2, g3)) in o0
                    .chunks_mut(out_group_len)
                    .enumerate()
                    .zip(o1.chunks_mut(out_group_len))
                    .zip(o2.chunks_mut(out_group_len).zip(o3.chunks_mut(out_group_len)))
                {
                    let q_base = kh * out_group_len;
                    let kv_off = kh * head_stride_slots * hd;
                    let k_h = &k_cache_f16[kv_off..kv_off + vlen_max * hd];
                    let v_h = &v_cache_f16[kv_off..kv_off + vlen_max * hd];
                    unsafe {
                        attn_prefill_t4_shared_kv_avx2(
                            [
                                &q4[0][q_base..q_base + out_group_len],
                                &q4[1][q_base..q_base + out_group_len],
                                &q4[2][q_base..q_base + out_group_len],
                                &q4[3][q_base..q_base + out_group_len],
                            ],
                            k_h,
                            v_h,
                            base_pos,
                            group,
                            hd,
                            scale,
                            [g0, g1, g2, g3],
                        )?;
                    }
                }
            }
            return Ok(());
        }

        // General fallback (SWA wrap-around or fallback shapes)
        for t in 0..4 {
            let vlen = (base_pos + t + 1).min(capacity);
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

        let n_kblk = w_gate.in_dim.div_ceil(K_BLK);
        let tile_w_stride = w_gate.k_bytes * 32;
        let lut_u8 = &lut.biased_u8;
        let lut_scales = &lut.scales;

        // Single fused Rayon barrier: 32-row W_gate + AVX2 SiLU + 4-row batched W_up + f64 sum_sq
        let sum_sq = if w_gate.n_tiles >= 4 {
            out_normed
                .par_chunks_mut(32)
                .enumerate()
                .map(|(t, out_tile)| {
                    let wg_t = &w_gate.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                    let sg_t = &w_gate.scales_f16_bytes[t * 64..(t + 1) * 64];
                    unsafe { ffn_dense_swiglu_tile_avx2(t, wg_t, sg_t, w_up, x_rot, lut_u8, lut_scales, k_bytes, n_kblk, out_tile) }
                })
                .sum()
        } else {
            let mut sq = 0.0f64;
            for (t, out_tile) in out_normed.chunks_mut(32).enumerate() {
                let wg_t = &w_gate.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let sg_t = &w_gate.scales_f16_bytes[t * 64..(t + 1) * 64];
                sq += unsafe { ffn_dense_swiglu_tile_avx2(t, wg_t, sg_t, w_up, x_rot, lut_u8, lut_scales, k_bytes, n_kblk, out_tile) };
            }
            sq
        };

        let inv_rms = (1.0f64 / (sum_sq / (i_dim as f64) + (eps as f64)).sqrt()) as f32;
        unsafe {
            scale_subln_avx2(out_normed, subln_w, inv_rms);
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

        let lut_u8 = &lut.biased_u8;
        let lut_scales = &lut.scales;
        let compute_sq = subln_w.is_some();
        let n_thr = rayon::current_num_threads().max(1);

        let sum_sq = if w_gate.n_tiles >= 4 && n_thr > 1 {
            let tiles_per_stripe = w_gate.n_tiles.div_ceil(n_thr);
            let stripe_rows = tiles_per_stripe * 32;
            out.par_chunks_mut(stripe_rows)
                .enumerate()
                .map(|(si, out_stripe)| unsafe {
                    ffn_dense_swiglu_g256_stripe_avx2(
                        w_gate,
                        w_up,
                        si * tiles_per_stripe,
                        out_stripe,
                        lut_u8,
                        lut_scales,
                        compute_sq,
                    )
                })
                .sum()
        } else {
            unsafe {
                ffn_dense_swiglu_g256_stripe_avx2(
                    w_gate,
                    w_up,
                    0,
                    out,
                    lut_u8,
                    lut_scales,
                    compute_sq,
                )
            }
        };

        if let Some(sw) = subln_w {
            let inv_rms = (1.0f64 / (sum_sq / (i_dim as f64) + (eps as f64)).sqrt()) as f32;
            unsafe {
                scale_subln_avx2(out, sw, inv_rms);
            }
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
        ws: &mut KernelWorkspace,
    ) -> Result<(), KernelError> {
        let i_dim = w_gate.out_dim;
        if i_dim == 0 || w_up.out_dim != i_dim || w_up.in_dim != w_gate.in_dim {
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
        for tok in 0..4 {
            validate_q2_arm10_g256(w_gate, luts[tok], outs[tok].len())?;
            validate_q2_arm10_g256(w_up, luts[tok], outs[tok].len())?;
        }

        let n_pairs = w_gate.in_dim / 2;
        ws.ensure_t4(n_pairs);
        let il = &mut ws.t4_interleaved[..n_pairs * 64];
        interleave_t4_luts(luts, n_pairs, il);
        let scales = [
            luts[0].scales.as_slice(),
            luts[1].scales.as_slice(),
            luts[2].scales.as_slice(),
            luts[3].scales.as_slice(),
        ];
        let il_ro: &[u8] = il;
        let compute_sq = subln_w.is_some();
        let [o0, o1, o2, o3] = outs;
        let n_thr = rayon::current_num_threads().max(1);

        let sum_sqs: [f64; 4] = if w_gate.n_tiles >= 4 && n_thr > 1 {
            let tiles_per_stripe = w_gate.n_tiles.div_ceil(n_thr);
            let stripe_rows = tiles_per_stripe * 32;
            o0.par_chunks_mut(stripe_rows)
                .zip(o1.par_chunks_mut(stripe_rows))
                .zip(o2.par_chunks_mut(stripe_rows))
                .zip(o3.par_chunks_mut(stripe_rows))
                .enumerate()
                .map(|(si, (((c0, c1), c2), c3))| unsafe {
                    ffn_dense_swiglu_g256_t4_stripe_avx2(
                        w_gate,
                        w_up,
                        si * tiles_per_stripe,
                        il_ro,
                        scales,
                        [c0, c1, c2, c3],
                        compute_sq,
                    )
                })
                .reduce(
                    || [0.0f64; 4],
                    |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
                )
        } else {
            unsafe {
                ffn_dense_swiglu_g256_t4_stripe_avx2(
                    w_gate,
                    w_up,
                    0,
                    il_ro,
                    scales,
                    [o0, o1, o2, o3],
                    compute_sq,
                )
            }
        };

        if let Some(sw) = subln_w {
            let o_all: [&mut &mut [f32]; 4] = [o0, o1, o2, o3];
            for (tok, out_t) in o_all.into_iter().enumerate() {
                let inv_rms = (1.0f64 / (sum_sqs[tok] / (i_dim as f64) + (eps as f64)).sqrt()) as f32;
                unsafe {
                    scale_subln_avx2(out_t, sw, inv_rms);
                }
            }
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
        validate_q2_arm10_g256(w_qkog, lut_a10, out_qkog.len())?;
        validate_q2_arm7_g256(w_v, lut_a7, out_v.len())?;
        let n_thr = rayon::current_num_threads().max(1);
        let qk_lut = &lut_a10.biased_u8;
        let qk_sc = &lut_a10.scales;
        let v_lut = &lut_a7.biased_u8;
        let v_sc = &lut_a7.scales;

        if n_thr > 1 && (w_qkog.n_tiles + w_v.n_tiles) >= 8 {
            // Paired stripes per worker: zero idle P-cores and a single Rayon barrier!
            let q_tps = w_qkog.n_tiles.div_ceil(n_thr);
            let v_tps = w_v.n_tiles.div_ceil(n_thr);
            let mut q_iter = out_qkog.chunks_mut(q_tps * 32).enumerate();
            let mut v_iter = out_v.chunks_mut(v_tps * 32).enumerate();
            rayon::scope(|s| {
                loop {
                    let q_item = q_iter.next();
                    let v_item = v_iter.next();
                    if q_item.is_none() && v_item.is_none() {
                        break;
                    }
                    s.spawn(move |_| unsafe {
                        if let Some((qi, q_out)) = q_item {
                            gemv_q2_arm10_g256_stripe_avx2(w_qkog, qi * q_tps, q_out, qk_lut, qk_sc);
                        }
                        if let Some((vi, v_out)) = v_item {
                            gemv_q2_arm7_m8_g256_stripe_avx2(w_v, vi * v_tps, v_out, v_lut, v_sc);
                        }
                    });
                }
            });
        } else {
            unsafe {
                gemv_q2_arm10_g256_stripe_avx2(w_qkog, 0, out_qkog, qk_lut, qk_sc);
                gemv_q2_arm7_m8_g256_stripe_avx2(w_v, 0, out_v, v_lut, v_sc);
            }
        }
        Ok(())
    }

    fn supports_fast_prefill_gemm(&self) -> bool {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::is_x86_feature_detected!("avxvnni")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        false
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
        for x in xs {
            if x.len() != k {
                return Err(KernelError::InvalidDim);
            }
        }
        unsafe { quantize_batch_q8_g256_avx2(xs, k, n_groups, out_a, out_s, out_sum) }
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
        if !std::is_x86_feature_detected!("avxvnni") {
            return crate::kernels::scalar::ScalarBackend
                .gemm_q2_arm10_g256_batch(w, m, a_i8, a_s, a_sum, outs);
        }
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
        let out_ptrs: Vec<SyncOutPtr> = outs.iter_mut().take(m).map(|s| SyncOutPtr(s.as_mut_ptr())).collect();
        let n_thr = rayon::current_num_threads().max(1);
        if n_tiles >= 4 && n_thr > 1 {
            // Dynamic work-stealing 4-tile stripes (128 rows = 512B aligned, auto-balances hybrid P+E cores).
            let tps = 4usize.min(n_tiles.div_ceil(n_thr));
            let n_stripes = n_tiles.div_ceil(tps);
            (0..n_stripes).into_par_iter().for_each(|si| {
                let t0 = si * tps;
                let t1 = (t0 + tps).min(n_tiles);
                unsafe {
                    gemm_q2_arm10_g256_batch_stripe_avxvnni(
                        w, m, t0, t1, a_i8, a_s, a_sum, &out_ptrs,
                    );
                }
            });
        } else {
            unsafe {
                gemm_q2_arm10_g256_batch_stripe_avxvnni(
                    w, m, 0, n_tiles, a_i8, a_s, a_sum, &out_ptrs,
                );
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
        if !std::is_x86_feature_detected!("avxvnni") {
            return crate::kernels::scalar::ScalarBackend
                .gemm_q2_arm7_m8_g256_batch(w, m, a_i8, a_s, a_sum, outs);
        }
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
        let out_ptrs: Vec<SyncOutPtr> = outs.iter_mut().take(m).map(|s| SyncOutPtr(s.as_mut_ptr())).collect();
        let n_thr = rayon::current_num_threads().max(1);
        if n_tiles >= 4 && n_thr > 1 {
            // Dynamic work-stealing 4-tile stripes (128 rows = 512B aligned, auto-balances hybrid P+E cores).
            let tps = 4usize.min(n_tiles.div_ceil(n_thr));
            let n_stripes = n_tiles.div_ceil(tps);
            (0..n_stripes).into_par_iter().for_each(|si| {
                let t0 = si * tps;
                let t1 = (t0 + tps).min(n_tiles);
                unsafe {
                    gemm_q2_arm7_m8_g256_batch_stripe_avxvnni(
                        w, m, t0, t1, a_i8, a_s, a_sum, &out_ptrs,
                    );
                }
            });
        } else {
            unsafe {
                gemm_q2_arm7_m8_g256_batch_stripe_avxvnni(
                    w, m, 0, n_tiles, a_i8, a_s, a_sum, &out_ptrs,
                );
            }
        }
        Ok(())
    }
}

// ==============================================================================
// AVX2 + FMA + F16C full-model micro-kernels
// ==============================================================================

/// Fast 8-wide AVX2+FMA `exp(x)` minimax polynomial (< 2e-7 relative error, safe for x in [-inf, 88.376]).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_exp_avx2(x: __m256) -> __m256 {
    let x_lo = _mm256_set1_ps(-87.3365f32);
    let x_hi = _mm256_set1_ps(88.3762f32);
    let underflow = _mm256_cmp_ps(x, x_lo, _CMP_LT_OQ);
    let xc = _mm256_min_ps(_mm256_max_ps(x, x_lo), x_hi);

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_359_4_f32);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4_f32);

    let fx = _mm256_round_ps(_mm256_mul_ps(xc, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, xc));

    let p5 = _mm256_set1_ps(1.987_569_1e-4_f32);
    let p4 = _mm256_set1_ps(1.398_2e-3_f32);
    let p3 = _mm256_set1_ps(8.333_452e-3_f32);
    let p2 = _mm256_set1_ps(4.166_579_6e-2_f32);
    let p1 = _mm256_set1_ps(1.666_666_5e-1_f32);
    let p0 = _mm256_set1_ps(5e-1_f32);
    let one = _mm256_set1_ps(1.0f32);

    let mut y = _mm256_fmadd_ps(p5, r, p4);
    y = _mm256_fmadd_ps(y, r, p3);
    y = _mm256_fmadd_ps(y, r, p2);
    y = _mm256_fmadd_ps(y, r, p1);
    y = _mm256_fmadd_ps(y, r, p0);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));

    let k = _mm256_cvtps_epi32(fx);
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
    let res = _mm256_mul_ps(y, pow2k);
    let clamped = _mm256_andnot_ps(underflow, res);
    let is_ord = _mm256_cmp_ps(x, x, _CMP_ORD_Q);
    _mm256_blendv_ps(x, clamped, is_ord)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn check_finite_avx2(x: &[f32]) -> Result<(), KernelError> {
    let n = x.len();
    let xp = x.as_ptr();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let inf_v = _mm256_set1_ps(f32::INFINITY);
    let mut all_ok = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        let ok = _mm256_cmp_ps(_mm256_and_ps(v, abs_mask), inf_v, _CMP_LT_OQ);
        all_ok = _mm256_and_ps(all_ok, ok);
        i += 8;
    }
    if _mm256_movemask_ps(all_ok) != 0xFF {
        return Err(KernelError::NonFiniteInput);
    }
    while i < n {
        if !(*xp.add(i)).is_finite() {
            return Err(KernelError::NonFiniteInput);
        }
        i += 1;
    }
    Ok(())
}

/// 2-accumulator `f64` sum-of-squares with single post-loop NaN/Inf check (~2.5-3.5x faster `rmsnorm`).
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_sq_f64_checked_avx2(x: &[f32]) -> Result<f64, KernelError> {
    let n = x.len();
    let xp = x.as_ptr();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let inf_v = _mm256_set1_ps(f32::INFINITY);
    let mut all_ok = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    let mut sum_d0 = _mm256_setzero_pd();
    let mut sum_d1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        let ok = _mm256_cmp_ps(_mm256_and_ps(v, abs_mask), inf_v, _CMP_LT_OQ);
        all_ok = _mm256_and_ps(all_ok, ok);
        let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        sum_d0 = _mm256_fmadd_pd(lo, lo, sum_d0);
        sum_d1 = _mm256_fmadd_pd(hi, hi, sum_d1);
        i += 8;
    }
    if _mm256_movemask_ps(all_ok) != 0xFF {
        return Err(KernelError::NonFiniteInput);
    }
    let sum_d = _mm256_add_pd(sum_d0, sum_d1);
    let mut lanes = [0.0f64; 4];
    _mm256_storeu_pd(lanes.as_mut_ptr(), sum_d);
    let mut sum_sq = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    while i < n {
        let v = *xp.add(i);
        if !v.is_finite() {
            return Err(KernelError::NonFiniteInput);
        }
        let vf = v as f64;
        sum_sq += vf * vf;
        i += 1;
    }
    Ok(sum_sq)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_avx2(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<(), KernelError> {
    let n = x.len();
    let sum_sq = sum_sq_f64_checked_avx2(x)?;
    let inv_rms = (1.0f64 / (sum_sq / (n as f64) + (eps as f64)).sqrt()) as f32;
    let vinv = _mm256_set1_ps(inv_rms);
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(xp.add(i));
        let vw = _mm256_loadu_ps(wp.add(i));
        _mm256_storeu_ps(op.add(i), _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        i += 8;
    }
    while i < n {
        *op.add(i) = (*xp.add(i) * inv_rms) * *wp.add(i);
        i += 1;
    }
    Ok(())
}

#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_inplace_avx2(x: &mut [f32], w: &[f32], eps: f32) -> Result<(), KernelError> {
    let n = x.len();
    let sum_sq = sum_sq_f64_checked_avx2(x)?;
    let inv_rms = (1.0f64 / (sum_sq / (n as f64) + (eps as f64)).sqrt()) as f32;
    let vinv = _mm256_set1_ps(inv_rms);
    let xp = x.as_mut_ptr();
    let wp = w.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(xp.add(i));
        let vw = _mm256_loadu_ps(wp.add(i));
        _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        i += 8;
    }
    while i < n {
        *xp.add(i) = (*xp.add(i) * inv_rms) * *wp.add(i);
        i += 1;
    }
    Ok(())
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn embed_lookup_q8_0_avx2(w: &Q8_0View<'_>, token_id: usize, out: &mut [f32]) -> Result<(), KernelError> {
    let row = w.data.as_ptr().add(token_id * w.row_stride);
    let sp = row.add(w.in_dim);
    let op = out.as_mut_ptr();
    for b in 0..w.n_blocks {
        let sb = u16::from_le_bytes([*sp.add(2 * b), *sp.add(2 * b + 1)]);
        if (sb & 0x7C00) == 0x7C00 {
            return Err(KernelError::NonFiniteInput);
        }
        let s_f32 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb as i32)));
        let vs = _mm256_set1_ps(s_f32);
        let base = b * 32;
        let q0 = _mm_loadu_si128(row.add(base) as *const __m128i);
        let q1 = _mm_loadu_si128(row.add(base + 16) as *const __m128i);
        _mm256_storeu_ps(op.add(base), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs));
        _mm256_storeu_ps(
            op.add(base + 8),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs),
        );
        _mm256_storeu_ps(op.add(base + 16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs));
        _mm256_storeu_ps(
            op.add(base + 24),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs),
        );
    }
    Ok(())
}

/// Ring-indexed Canon-ABC step: breaks 4-deep FMA dependency into 2 independent chains and writes 1 slot/step (3x fewer stores).
#[target_feature(enable = "avx2,fma")]
unsafe fn canon_conv1d_step_avx2(x: &mut [f32], w4_t: &[f32], state: &mut [f32], ring_head: &mut usize) {
    let d = x.len();
    let h0 = *ring_head;
    let h1 = (h0 + 1) % 3;
    let h2 = (h0 + 2) % 3;

    let xp = x.as_mut_ptr();
    let w0p = w4_t.as_ptr();
    let w1p = w0p.add(d);
    let w2p = w0p.add(2 * d);
    let w3p = w0p.add(3 * d);
    let st_base = state.as_mut_ptr();
    let s0p = st_base.add(h0 * d);
    let s1p = st_base.add(h1 * d);
    let s2p = st_base.add(h2 * d);

    let mut i = 0usize;
    while i + 8 <= d {
        let vx = _mm256_loadu_ps(xp.add(i));
        let vs0 = _mm256_loadu_ps(s0p.add(i));
        let vs1 = _mm256_loadu_ps(s1p.add(i));
        let vs2 = _mm256_loadu_ps(s2p.add(i));

        let vw0 = _mm256_loadu_ps(w0p.add(i));
        let vw1 = _mm256_loadu_ps(w1p.add(i));
        let vw2 = _mm256_loadu_ps(w2p.add(i));
        let vw3 = _mm256_loadu_ps(w3p.add(i));

        let acc_lo = _mm256_fmadd_ps(vs1, vw1, _mm256_mul_ps(vs0, vw0));
        let acc_hi = _mm256_fmadd_ps(vs2, vw2, _mm256_fmadd_ps(vx, vw3, vx));
        let y = _mm256_add_ps(acc_lo, acc_hi);

        _mm256_storeu_ps(s0p.add(i), vx); // overwrite only oldest ring slot
        _mm256_storeu_ps(xp.add(i), y);
        i += 8;
    }
    while i < d {
        let xi = *xp.add(i);
        let a0 = *s0p.add(i);
        let a1 = *s1p.add(i);
        let a2 = *s2p.add(i);
        let y = a0.mul_add(
            *w0p.add(i),
            a1.mul_add(*w1p.add(i), a2.mul_add(*w2p.add(i), xi.mul_add(*w3p.add(i), xi))),
        );
        *s0p.add(i) = xi;
        *xp.add(i) = y;
        i += 1;
    }
    *ring_head = h1;
}

#[target_feature(enable = "avx2,fma")]
unsafe fn rope_inplace_avx2(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos_half: &[f32],
    sin_half: &[f32],
) {
    let half = head_dim / 2;
    let cp = cos_half.as_ptr();
    let sp = sin_half.as_ptr();

    // Fast hoisted YMM path for head_dim == 64 (half = 32 -> 4 cos + 4 sin cached across all 16/4 heads)
    if head_dim == 64 {
        let c0 = _mm256_loadu_ps(cp);
        let c1 = _mm256_loadu_ps(cp.add(8));
        let c2 = _mm256_loadu_ps(cp.add(16));
        let c3 = _mm256_loadu_ps(cp.add(24));
        let s0 = _mm256_loadu_ps(sp);
        let s1 = _mm256_loadu_ps(sp.add(8));
        let s2 = _mm256_loadu_ps(sp.add(16));
        let s3 = _mm256_loadu_ps(sp.add(24));
        for h in 0..n_heads {
            let hp = x.as_mut_ptr().add(h * 64);
            let hp_hi = hp.add(32);
            macro_rules! rot8 {
                ($off:expr, $cv:expr, $sv:expr) => {
                    let x0 = _mm256_loadu_ps(hp.add($off));
                    let x1 = _mm256_loadu_ps(hp_hi.add($off));
                    _mm256_storeu_ps(hp.add($off), _mm256_fnmadd_ps(x1, $sv, _mm256_mul_ps(x0, $cv)));
                    _mm256_storeu_ps(hp_hi.add($off), _mm256_fmadd_ps(x0, $sv, _mm256_mul_ps(x1, $cv)));
                };
            }
            rot8!(0, c0, s0);
            rot8!(8, c1, s1);
            rot8!(16, c2, s2);
            rot8!(24, c3, s3);
        }
        return;
    }

    for h in 0..n_heads {
        let hp = x.as_mut_ptr().add(h * head_dim);
        let hp_hi = hp.add(half);
        let mut i = 0usize;
        while i + 8 <= half {
            let x0 = _mm256_loadu_ps(hp.add(i));
            let x1 = _mm256_loadu_ps(hp_hi.add(i));
            let c = _mm256_loadu_ps(cp.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            let r0 = _mm256_fnmadd_ps(x1, s, _mm256_mul_ps(x0, c));
            let r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
            _mm256_storeu_ps(hp.add(i), r0);
            _mm256_storeu_ps(hp_hi.add(i), r1);
            i += 8;
        }
        while i < half {
            let x0 = *hp.add(i);
            let x1 = *hp_hi.add(i);
            let c = *cp.add(i);
            let s = *sp.add(i);
            *hp.add(i) = x0.mul_add(c, -(x1 * s));
            *hp_hi.add(i) = x1.mul_add(c, x0 * s);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn oga_sigmoid_mul_avx2(attn_out: &mut [f32], og: &[f32]) {
    let n = attn_out.len();
    let ap = attn_out.as_mut_ptr();
    let gp = og.as_ptr();
    let one = _mm256_set1_ps(1.0f32);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(ap.add(i));
        let vg = _mm256_loadu_ps(gp.add(i));
        let neg_g = _mm256_sub_ps(zero, vg);
        let denom = _mm256_add_ps(one, fast_exp_avx2(neg_g));
        _mm256_storeu_ps(ap.add(i), _mm256_div_ps(va, denom));
        i += 8;
    }
    while i < n {
        *ap.add(i) *= 1.0f32 / (1.0f32 + (-*gp.add(i)).exp());
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn skip_v1_blend_avx2(
    v: &mut [f32],
    v0: &[f32],
    v_res_logit: &[f32],
    nkv: usize,
    hd: usize,
) {
    let vp = v.as_mut_ptr();
    let v0p = v0.as_ptr();
    for kh in 0..nkv {
        let alpha = 1.0f32 / (1.0f32 + (-v_res_logit[kh]).exp());
        let one_m = 1.0f32 - alpha;
        let va = _mm256_set1_ps(alpha);
        let vom = _mm256_set1_ps(one_m);
        let base = kh * hd;
        let mut d = 0usize;
        while d + 8 <= hd {
            let cv = _mm256_loadu_ps(vp.add(base + d));
            let c0 = _mm256_loadu_ps(v0p.add(base + d));
            let res = _mm256_fmadd_ps(vom, cv, _mm256_mul_ps(va, c0));
            _mm256_storeu_ps(vp.add(base + d), res);
            d += 8;
        }
        while d < hd {
            *vp.add(base + d) = one_m.mul_add(*vp.add(base + d), alpha * *v0p.add(base + d));
            d += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)), acc1);
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum = (*a.add(i)).mul_add(*b.add(i), sum);
        i += 1;
    }
    sum
}

/// Fused AVX2+FMA Block AttnRes reduction with pre-folded `q_eff` & cached `block_inv_rms`.
#[target_feature(enable = "avx2,fma")]
unsafe fn block_attn_res_reduce_avx2(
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
    let m_total = n_blocks_done + usize::from(partial.is_some());
    let bp = blocks_flat.as_ptr();
    let qp = q_eff.as_ptr();

    let mut max_l = f32::NEG_INFINITY;
    for m in 0..n_blocks_done {
        let dot = dot_f32_avx2(qp, bp.add(m * h), h);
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
        let pp = p.as_ptr();
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
        let inf_v = _mm256_set1_ps(f32::INFINITY);
        let mut all_ok = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        let mut sum_d = _mm256_setzero_pd();
        let mut dot_v = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= h {
            let vp = _mm256_loadu_ps(pp.add(i));
            let ok = _mm256_cmp_ps(_mm256_and_ps(vp, abs_mask), inf_v, _CMP_LT_OQ);
            all_ok = _mm256_and_ps(all_ok, ok);
            let vq = _mm256_loadu_ps(qp.add(i));
            dot_v = _mm256_fmadd_ps(vq, vp, dot_v);
            let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vp));
            let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vp, 1));
            sum_d = _mm256_fmadd_pd(lo, lo, sum_d);
            sum_d = _mm256_fmadd_pd(hi, hi, sum_d);
            i += 8;
        }
        if _mm256_movemask_ps(all_ok) != 0xFF {
            return Err(KernelError::NonFiniteInput);
        }
        let mut lanes = [0.0f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), sum_d);
        let mut sum_sq = lanes[0] + lanes[1] + lanes[2] + lanes[3];
        let mut dot = hsum256_ps(dot_v);
        while i < h {
            let v = *pp.add(i);
            if !v.is_finite() {
                return Err(KernelError::NonFiniteInput);
            }
            sum_sq += (v as f64) * (v as f64);
            dot = (*qp.add(i)).mul_add(v, dot);
            i += 1;
        }
        let inv_rms = (1.0f64 / (sum_sq / (h as f64) + (eps as f64)).sqrt()) as f32;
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
    for l in &mut logits_scratch[..m_total] {
        *l *= inv_s;
    }

    // Weighted accumulation into out using AVX2+FMA (pairs of sources at a time for speed)
    let op = out.as_mut_ptr();
    let a0 = _mm256_set1_ps(logits_scratch[0]);
    let s0p = bp;
    let mut i = 0usize;
    if let Some(p) = partial {
        let pp = p.as_ptr();
        let ap = _mm256_set1_ps(logits_scratch[n_blocks_done]);
        while i + 8 <= h {
            let mut v = _mm256_mul_ps(a0, _mm256_loadu_ps(s0p.add(i)));
            for m in 1..n_blocks_done {
                let am = _mm256_set1_ps(logits_scratch[m]);
                v = _mm256_fmadd_ps(am, _mm256_loadu_ps(bp.add(m * h + i)), v);
            }
            v = _mm256_fmadd_ps(ap, _mm256_loadu_ps(pp.add(i)), v);
            _mm256_storeu_ps(op.add(i), v);
            i += 8;
        }
        while i < h {
            let mut v = logits_scratch[0] * *s0p.add(i);
            for m in 1..n_blocks_done {
                v = logits_scratch[m].mul_add(*bp.add(m * h + i), v);
            }
            v = logits_scratch[n_blocks_done].mul_add(*pp.add(i), v);
            *op.add(i) = v;
            i += 1;
        }
    } else {
        while i + 8 <= h {
            let mut v = _mm256_mul_ps(a0, _mm256_loadu_ps(s0p.add(i)));
            for m in 1..n_blocks_done {
                let am = _mm256_set1_ps(logits_scratch[m]);
                v = _mm256_fmadd_ps(am, _mm256_loadu_ps(bp.add(m * h + i)), v);
            }
            _mm256_storeu_ps(op.add(i), v);
            i += 8;
        }
        while i < h {
            let mut v = logits_scratch[0] * *s0p.add(i);
            for m in 1..n_blocks_done {
                v = logits_scratch[m].mul_add(*bp.add(m * h + i), v);
            }
            *op.add(i) = v;
            i += 1;
        }
    }
    Ok(())
}

/// Online block-tiled Flash-Decoding (`B_s = 64` L1d-hot) monomorphized for `G in {1, 2, 4, 8}`
/// with vectorized `fast_exp_avx2`, NTA KV prefetching, and register-blocked `O` accumulation!
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn flash_decode_gqa_const<const G: usize>(
    q_group: &[f32],
    k_head: &[u16],
    v_head: &[u16],
    valid_len: usize,
    hd: usize,
    scale: f32,
    out_group: &mut [f32],
) -> Result<(), KernelError> {
    const BS: usize = 64;
    let qp = q_group.as_ptr();
    let kp = k_head.as_ptr();
    let vp = v_head.as_ptr();
    let op = out_group.as_mut_ptr();

    let mut m_run = [f32::NEG_INFINITY; G];
    let mut l_run = [0.0f32; G];
    let mut scores = [[0.0f32; BS]; G];
    out_group.fill(0.0);

    let mut s0 = 0usize;
    while s0 < valid_len {
        let b_len = (valid_len - s0).min(BS);

        // Step 1: Compute G x b_len Q*K^T scores sharing every K[s] F16C load
        let mut m_blk = [f32::NEG_INFINITY; G];
        for b in 0..b_len {
            let s = s0 + b;
            if b + 4 < b_len {
                _mm_prefetch(kp.add((s + 4) * hd) as *const i8, _MM_HINT_NTA);
            }
            let ks = kp.add(s * hd);
            let mut accs = [_mm256_setzero_ps(); G];
            let mut d = 0usize;
            while d < hd {
                let kv = _mm256_cvtph_ps(_mm_loadu_si128(ks.add(d) as *const __m128i));
                for g in 0..G {
                    let qv = _mm256_loadu_ps(qp.add(g * hd + d));
                    accs[g] = _mm256_fmadd_ps(qv, kv, accs[g]);
                }
                d += 8;
            }
            for g in 0..G {
                let sc = hsum256_ps(accs[g]) * scale;
                if !sc.is_finite() {
                    return Err(KernelError::NonFiniteInput);
                }
                scores[g][b] = sc;
                if sc > m_blk[g] {
                    m_blk[g] = sc;
                }
            }
        }

        // Step 2: Online softmax rescaling & vectorized 8-wide fast_exp_avx2 on block scores
        let mut alpha_blk = [0.0f32; G];
        let mut m_new = [0.0f32; G];
        for g in 0..G {
            let mn = m_run[g].max(m_blk[g]);
            m_new[g] = mn;
            let alpha = if m_run[g].is_finite() {
                (m_run[g] - mn).exp()
            } else {
                0.0f32
            };
            alpha_blk[g] = alpha;

            let vmn = _mm256_set1_ps(mn);
            let mut sum_v = _mm256_setzero_ps();
            let sp = scores[g].as_mut_ptr();
            let mut b = 0usize;
            while b + 8 <= b_len {
                let sv = _mm256_sub_ps(_mm256_loadu_ps(sp.add(b)), vmn);
                let pv = fast_exp_avx2(sv);
                _mm256_storeu_ps(sp.add(b), pv);
                sum_v = _mm256_add_ps(sum_v, pv);
                b += 8;
            }
            let mut sum_b = hsum256_ps(sum_v);
            while b < b_len {
                let p = (*sp.add(b) - mn).exp();
                *sp.add(b) = p;
                sum_b += p;
                b += 1;
            }
            m_run[g] = mn;
            l_run[g] = l_run[g] * alpha + sum_b;
        }

        // Step 3: Register-blocked weighted V accumulation over 16-wide d strips (O stays in YMM across b_len steps!)
        let mut d0 = 0usize;
        while d0 + 16 <= hd {
            let mut o_lo = [_mm256_setzero_ps(); G];
            let mut o_hi = [_mm256_setzero_ps(); G];
            if s0 > 0 {
                for g in 0..G {
                    let va = _mm256_set1_ps(alpha_blk[g]);
                    o_lo[g] = _mm256_mul_ps(_mm256_loadu_ps(op.add(g * hd + d0)), va);
                    o_hi[g] = _mm256_mul_ps(_mm256_loadu_ps(op.add(g * hd + d0 + 8)), va);
                }
            }
            for b in 0..b_len {
                let s = s0 + b;
                if d0 == 0 && b + 4 < b_len {
                    _mm_prefetch(vp.add((s + 4) * hd) as *const i8, _MM_HINT_NTA);
                }
                let vs = vp.add(s * hd + d0);
                let v_lo = _mm256_cvtph_ps(_mm_loadu_si128(vs as *const __m128i));
                let v_hi = _mm256_cvtph_ps(_mm_loadu_si128(vs.add(8) as *const __m128i));
                for g in 0..G {
                    let wp = _mm256_set1_ps(scores[g][b]);
                    o_lo[g] = _mm256_fmadd_ps(wp, v_lo, o_lo[g]);
                    o_hi[g] = _mm256_fmadd_ps(wp, v_hi, o_hi[g]);
                }
            }
            for g in 0..G {
                _mm256_storeu_ps(op.add(g * hd + d0), o_lo[g]);
                _mm256_storeu_ps(op.add(g * hd + d0 + 8), o_hi[g]);
            }
            d0 += 16;
        }
        while d0 < hd {
            let mut o_lo = [_mm256_setzero_ps(); G];
            if s0 > 0 {
                for g in 0..G {
                    let va = _mm256_set1_ps(alpha_blk[g]);
                    o_lo[g] = _mm256_mul_ps(_mm256_loadu_ps(op.add(g * hd + d0)), va);
                }
            }
            for b in 0..b_len {
                let vs = vp.add((s0 + b) * hd + d0);
                let v_lo = _mm256_cvtph_ps(_mm_loadu_si128(vs as *const __m128i));
                for g in 0..G {
                    let wp = _mm256_set1_ps(scores[g][b]);
                    o_lo[g] = _mm256_fmadd_ps(wp, v_lo, o_lo[g]);
                }
            }
            for g in 0..G {
                _mm256_storeu_ps(op.add(g * hd + d0), o_lo[g]);
            }
            d0 += 8;
        }

        s0 += b_len;
    }

    // Final normalization O[g] /= l_run[g]
    for g in 0..G {
        if !l_run[g].is_finite() || l_run[g] <= 0.0 {
            return Err(KernelError::NonFiniteInput);
        }
        let vinv = _mm256_set1_ps(1.0f32 / l_run[g]);
        let dst = op.add(g * hd);
        let mut d = 0usize;
        while d < hd {
            _mm256_storeu_ps(dst.add(d), _mm256_mul_ps(_mm256_loadu_ps(dst.add(d)), vinv));
            d += 8;
        }
    }
    Ok(())
}

/// Zero-alloc online GQA softmax attention for arbitrary `group` / non-multiple-of-8 `hd` shapes.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn flash_decode_gqa_generic(
    q_group: &[f32],
    k_head: &[u16],
    v_head: &[u16],
    valid_len: usize,
    group: usize,
    hd: usize,
    scale: f32,
    out_group: &mut [f32],
) -> Result<(), KernelError> {
    const BS: usize = 64;
    // Process heads in chunks of <= 8 cleanly on stack (zero heap allocation!)
    let mut g_base = 0usize;
    while g_base < group {
        let gc = (group - g_base).min(8);
        let mut m_run = [f32::NEG_INFINITY; 8];
        let mut l_run = [0.0f32; 8];
        let mut scores = [[0.0f32; BS]; 8];
        for g in 0..gc {
            out_group[(g_base + g) * hd..(g_base + g + 1) * hd].fill(0.0);
        }

        let mut s0 = 0usize;
        while s0 < valid_len {
            let b_len = (valid_len - s0).min(BS);
            let mut m_blk = [f32::NEG_INFINITY; 8];
            for b in 0..b_len {
                let ks = &k_head[(s0 + b) * hd..(s0 + b + 1) * hd];
                for g in 0..gc {
                    let qv = &q_group[(g_base + g) * hd..(g_base + g + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot = qv[d].mul_add(f16_to_f32(ks[d]), dot);
                    }
                    let v = dot * scale;
                    if !v.is_finite() {
                        return Err(KernelError::NonFiniteInput);
                    }
                    scores[g][b] = v;
                    if v > m_blk[g] {
                        m_blk[g] = v;
                    }
                }
            }
            for g in 0..gc {
                let mn = m_run[g].max(m_blk[g]);
                let alpha = if m_run[g].is_finite() { (m_run[g] - mn).exp() } else { 0.0 };
                let og = &mut out_group[(g_base + g) * hd..(g_base + g + 1) * hd];
                if s0 > 0 {
                    for x in og.iter_mut() {
                        *x *= alpha;
                    }
                }
                let mut sum_b = 0.0f32;
                for b in 0..b_len {
                    let p = (scores[g][b] - mn).exp();
                    sum_b += p;
                    let vs = &v_head[(s0 + b) * hd..(s0 + b + 1) * hd];
                    for d in 0..hd {
                        og[d] = p.mul_add(f16_to_f32(vs[d]), og[d]);
                    }
                }
                m_run[g] = mn;
                l_run[g] = l_run[g] * alpha + sum_b;
            }
            s0 += b_len;
        }
        for g in 0..gc {
            if !l_run[g].is_finite() || l_run[g] <= 0.0 {
                return Err(KernelError::NonFiniteInput);
            }
            let inv = 1.0f32 / l_run[g];
            for x in &mut out_group[(g_base + g) * hd..(g_base + g + 1) * hd] {
                *x *= inv;
            }
        }
        g_base += gc;
    }
    Ok(())
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attn_decode_gqa_kv_group_avx2(
    q_group: &[f32],
    k_head: &[u16],
    v_head: &[u16],
    valid_len: usize,
    group: usize,
    hd: usize,
    scale: f32,
    out_group: &mut [f32],
) -> Result<(), KernelError> {
    if hd % 8 == 0 {
        match group {
            1 => return flash_decode_gqa_const::<1>(q_group, k_head, v_head, valid_len, hd, scale, out_group),
            2 => return flash_decode_gqa_const::<2>(q_group, k_head, v_head, valid_len, hd, scale, out_group),
            4 => return flash_decode_gqa_const::<4>(q_group, k_head, v_head, valid_len, hd, scale, out_group),
            8 => return flash_decode_gqa_const::<8>(q_group, k_head, v_head, valid_len, hd, scale, out_group),
            _ => {}
        }
    }
    flash_decode_gqa_generic(q_group, k_head, v_head, valid_len, group, hd, scale, out_group)
}

/// Shared 4-token GQA prefill Flash-Decoding (`K[s]`/`V[s]` loaded ONCE across all `4 * group` heads!).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attn_prefill_t4_shared_kv_avx2(
    q4_g: [&[f32]; 4],
    k_head: &[u16],
    v_head: &[u16],
    base_pos: usize,
    group: usize,
    hd: usize,
    scale: f32,
    out4_g: [&mut [f32]; 4],
) -> Result<(), KernelError> {
    const BS: usize = 32;
    let kp = k_head.as_ptr();
    let vp = v_head.as_ptr();
    let total_q = 4 * group;
    let mut m_run = [f32::NEG_INFINITY; 32]; // max 4 * 8 = 32
    let mut l_run = [0.0f32; 32];
    let mut scores = [[0.0f32; BS]; 32];
    for t in 0..4 {
        out4_g[t].fill(0.0);
    }
    let [o0, o1, o2, o3] = out4_g;
    let out_ptrs = [o0.as_mut_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), o3.as_mut_ptr()];

    let vlen_max = base_pos + 4;
    let mut s0 = 0usize;
    while s0 < vlen_max {
        let b_len = (vlen_max - s0).min(BS);
        let mut m_blk = [f32::NEG_INFINITY; 32];
        for b in 0..b_len {
            let s = s0 + b;
            let ks = kp.add(s * hd);
            let mut accs = [_mm256_setzero_ps(); 32];
            let mut d = 0usize;
            while d < hd {
                let kv = _mm256_cvtph_ps(_mm_loadu_si128(ks.add(d) as *const __m128i));
                for t in 0..4 {
                    if s <= base_pos + t {
                        for g in 0..group {
                            let idx = t * group + g;
                            let qv = _mm256_loadu_ps(q4_g[t].as_ptr().add(g * hd + d));
                            accs[idx] = _mm256_fmadd_ps(qv, kv, accs[idx]);
                        }
                    }
                }
                d += 8;
            }
            for t in 0..4 {
                if s <= base_pos + t {
                    for g in 0..group {
                        let idx = t * group + g;
                        let sc = hsum256_ps(accs[idx]) * scale;
                        if !sc.is_finite() {
                            return Err(KernelError::NonFiniteInput);
                        }
                        scores[idx][b] = sc;
                        if sc > m_blk[idx] {
                            m_blk[idx] = sc;
                        }
                    }
                } else {
                    for g in 0..group {
                        scores[t * group + g][b] = f32::NEG_INFINITY;
                    }
                }
            }
        }

        let mut alpha_blk = [0.0f32; 32];
        for idx in 0..total_q {
            let mn = m_run[idx].max(m_blk[idx]);
            let alpha = if m_run[idx].is_finite() { (m_run[idx] - mn).exp() } else { 0.0 };
            alpha_blk[idx] = alpha;
            let mut sum_b = 0.0f32;
            for b in 0..b_len {
                let sc = scores[idx][b];
                let p = if sc.is_finite() { (sc - mn).exp() } else { 0.0 };
                scores[idx][b] = p;
                sum_b += p;
            }
            m_run[idx] = mn;
            l_run[idx] = l_run[idx] * alpha + sum_b;
        }

        let mut d = 0usize;
        while d < hd {
            if s0 > 0 {
                for t in 0..4 {
                    for g in 0..group {
                        let idx = t * group + g;
                        let dst = out_ptrs[t].add(g * hd + d);
                        _mm256_storeu_ps(dst, _mm256_mul_ps(_mm256_loadu_ps(dst), _mm256_set1_ps(alpha_blk[idx])));
                    }
                }
            }
            for b in 0..b_len {
                let s = s0 + b;
                let vv = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(s * hd + d) as *const __m128i));
                for t in 0..4 {
                    if s <= base_pos + t {
                        for g in 0..group {
                            let idx = t * group + g;
                            let wp = _mm256_set1_ps(scores[idx][b]);
                            let dst = out_ptrs[t].add(g * hd + d);
                            _mm256_storeu_ps(dst, _mm256_fmadd_ps(wp, vv, _mm256_loadu_ps(dst)));
                        }
                    }
                }
            }
            d += 8;
        }
        s0 += b_len;
    }

    for t in 0..4 {
        for g in 0..group {
            let idx = t * group + g;
            if !l_run[idx].is_finite() || l_run[idx] <= 0.0 {
                return Err(KernelError::NonFiniteInput);
            }
            let vinv = _mm256_set1_ps(1.0f32 / l_run[idx]);
            let dst = out_ptrs[t].add(g * hd);
            let mut d = 0usize;
            while d < hd {
                _mm256_storeu_ps(dst.add(d), _mm256_mul_ps(_mm256_loadu_ps(dst.add(d)), vinv));
                d += 8;
            }
        }
    }
    Ok(())
}

/// Fused 32-row tile for `ffn_dense_swiglu`: `W_gate` + AVX2 SiLU + 4-row batched `W_up` + `f64 sum_sq`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ffn_dense_swiglu_tile_avx2(
    tile_idx: usize,
    w_gate_tile: &[u8],
    s_gate_tile: &[u8],
    w_up: &Q2Arm10SparseRowView<'_>,
    x_rot: &[f32],
    lut_u8: &[u8],
    lut_scales: &[f32],
    _k_bytes: usize,
    n_kblk: usize,
    out_tile: &mut [f32],
) -> f64 {
    let valid_rows = out_tile.len();
    let mut gate_tile = [0.0f32; 32];
    gemv_q2_arm10_tile_avx2(
        w_gate_tile,
        s_gate_tile,
        w_up.in_dim / 4,
        n_kblk,
        lut_u8,
        lut_scales,
        &mut gate_tile[..valid_rows],
    );

    // AVX2 vectorized SiLU(gate_tile[..valid_rows]) -> gate_tile
    let one = _mm256_set1_ps(1.0f32);
    let zero = _mm256_setzero_ps();
    let gp = gate_tile.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= valid_rows {
        let vg = _mm256_loadu_ps(gp.add(i));
        let denom = _mm256_add_ps(one, fast_exp_avx2(_mm256_sub_ps(zero, vg)));
        _mm256_storeu_ps(gp.add(i), _mm256_div_ps(vg, denom));
        i += 8;
    }
    while i < valid_rows {
        let g = *gp.add(i);
        *gp.add(i) = g / (1.0f32 + (-g).exp());
        i += 1;
    }

    let row_base = tile_idx * 32;
    let up_base = w_up.weights.as_ptr();
    let up_stride = w_up.row_stride;
    let up_scales = w_up.scales_f16_bytes;
    let mut sum_sq = 0.0f64;

    let mut r = 0usize;
    while r + 4 <= valid_rows {
        let gr0 = row_base + r;
        let dots = dot_sparse_4rows_avx2(
            [
                up_base.add(gr0 * up_stride),
                up_base.add((gr0 + 1) * up_stride),
                up_base.add((gr0 + 2) * up_stride),
                up_base.add((gr0 + 3) * up_stride),
            ],
            x_rot,
        );
        for m in 0..4 {
            let gr = gr0 + m;
            let bits = u16::from_le_bytes([*up_scales.get_unchecked(2 * gr), *up_scales.get_unchecked(2 * gr + 1)]);
            let sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)));
            let act = gate_tile[r + m] * (dots[m] * sc);
            *out_tile.get_unchecked_mut(r + m) = act;
            sum_sq += (act as f64) * (act as f64);
        }
        r += 4;
    }
    while r < valid_rows {
        let gr = row_base + r;
        let dot = dot_sparse_row_avx2(up_base.add(gr * up_stride), x_rot);
        let bits = u16::from_le_bytes([*up_scales.get_unchecked(2 * gr), *up_scales.get_unchecked(2 * gr + 1)]);
        let sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)));
        let act = gate_tile[r] * (dot * sc);
        *out_tile.get_unchecked_mut(r) = act;
        sum_sq += (act as f64) * (act as f64);
        r += 1;
    }
    sum_sq
}

/// Micro-batched `T = 4` `Q2_ARM7_M8` (`v_proj`) tile: streams weights & polarity masks ONCE for 4 tokens.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_q2_arm7_m8_t4_tile_avx2(
    tile_w: &[u8],
    tile_pol: &[u8],
    tile_scales_f16: &[u8],
    k_groups: usize,
    n_kblk: usize,
    luts: [&LutBuf<Arm7Grid>; 4],
    outs: [&mut [f32]; 4],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let grp_bias = _mm256_set1_epi16(512);
    let shuf_16 = _mm256_setr_epi8(
        0, -1, 0, -1, 0, -1, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1,
        2, -1, 2, -1, 2, -1, 2, -1, 3, -1, 3, -1, 3, -1, 3, -1,
    );
    let bit_even = _mm256_setr_epi16(1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64);
    let bit_odd = _mm256_setr_epi16(2, 8, 32, 128, 2, 8, 32, 128, 2, 8, 32, 128, 2, 8, 32, 128);

    let mut f_el = [_mm256_setzero_ps(); 4];
    let mut f_eh = [_mm256_setzero_ps(); 4];
    let mut f_ol = [_mm256_setzero_ps(); 4];
    let mut f_oh = [_mm256_setzero_ps(); 4];

    let w_ptr = tile_w.as_ptr();
    let p_ptr = tile_pol.as_ptr();
    let groups_per_kblk = K_BLK / 8;

    for b in 0..n_kblk {
        let g_start = b * groups_per_kblk;
        let g_end = (g_start + groups_per_kblk).min(k_groups);
        let mut acc_e = [_mm256_setzero_si256(); 4];
        let mut acc_o = [_mm256_setzero_si256(); 4];

        for g in g_start..g_end {
            let kb0 = 2 * g;
            let kb1 = 2 * g + 1;
            let w0 = _mm256_loadu_si256(w_ptr.add(kb0 * 32) as *const __m256i);
            let w1 = _mm256_loadu_si256(w_ptr.add(kb1 * 32) as *const __m256i);
            let w0_lo = _mm256_and_si256(w0, mask_0f);
            let w0_hi = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
            let w1_lo = _mm256_and_si256(w1, mask_0f);
            let w1_hi = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);

            let pol_u32 = u32::from_le_bytes([*p_ptr.add(g * 4), *p_ptr.add(g * 4 + 1), *p_ptr.add(g * 4 + 2), *p_ptr.add(g * 4 + 3)]);
            let shuf = _mm256_shuffle_epi8(_mm256_set1_epi32(pol_u32 as i32), shuf_16);
            let m_even = _mm256_cmpeq_epi16(_mm256_and_si256(shuf, bit_even), bit_even);
            let m_odd = _mm256_cmpeq_epi16(_mm256_and_si256(shuf, bit_odd), bit_odd);

            for t in 0..4 {
                if *luts[t].scales.get_unchecked(b) == 0.0 {
                    continue;
                }
                let lp = luts[t].biased_u8.as_ptr();
                let l0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add((2 * kb0) * 16) as *const __m128i));
                let l0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add((2 * kb0 + 1) * 16) as *const __m128i));
                let l1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add((2 * kb1) * 16) as *const __m128i));
                let l1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add((2 * kb1 + 1) * 16) as *const __m128i));

                let v0l = _mm256_shuffle_epi8(l0_lo, w0_lo);
                let v0h = _mm256_shuffle_epi8(l0_hi, w0_hi);
                let v1l = _mm256_shuffle_epi8(l1_lo, w1_lo);
                let v1h = _mm256_shuffle_epi8(l1_hi, w1_hi);

                let mut ge = _mm256_add_epi16(_mm256_and_si256(v0l, mask_00ff), _mm256_and_si256(v0h, mask_00ff));
                ge = _mm256_add_epi16(ge, _mm256_add_epi16(_mm256_and_si256(v1l, mask_00ff), _mm256_and_si256(v1h, mask_00ff)));
                let mut go = _mm256_add_epi16(_mm256_srli_epi16(v0l, 8), _mm256_srli_epi16(v0h, 8));
                go = _mm256_add_epi16(go, _mm256_add_epi16(_mm256_srli_epi16(v1l, 8), _mm256_srli_epi16(v1h, 8)));

                ge = _mm256_sub_epi16(ge, grp_bias);
                go = _mm256_sub_epi16(go, grp_bias);
                let se = _mm256_sub_epi16(_mm256_xor_si256(ge, m_even), m_even);
                let so = _mm256_sub_epi16(_mm256_xor_si256(go, m_odd), m_odd);
                acc_e[t] = _mm256_add_epi16(acc_e[t], se);
                acc_o[t] = _mm256_add_epi16(acc_o[t], so);
            }
        }

        for t in 0..4 {
            let l_sc = *luts[t].scales.get_unchecked(b);
            if l_sc == 0.0 {
                continue;
            }
            let sc = _mm256_set1_ps(l_sc);
            let e0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_e[t])));
            let e1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_e[t], 1)));
            let o0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_o[t])));
            let o1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_o[t], 1)));
            f_el[t] = _mm256_fmadd_ps(e0, sc, f_el[t]);
            f_eh[t] = _mm256_fmadd_ps(e1, sc, f_eh[t]);
            f_ol[t] = _mm256_fmadd_ps(o0, sc, f_ol[t]);
            f_oh[t] = _mm256_fmadd_ps(o1, sc, f_oh[t]);
        }
    }

    for t in 0..4 {
        finish_tile_32(f_el[t], f_ol[t], f_eh[t], f_oh[t], tile_scales_f16.as_ptr(), outs[t]);
    }
}

/// De-interleave `(even_lo, odd_lo, even_hi, odd_hi)` into natural order, multiply by 32 contiguous
/// FP16 group scales via `F16C`, and accumulate into `(tot0, tot1, tot2, tot3)`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn accum_group_scale_32(
    g_el: __m256,
    g_ol: __m256,
    g_eh: __m256,
    g_oh: __m256,
    scales_ptr: *const u8,
    tot0: &mut __m256,
    tot1: &mut __m256,
    tot2: &mut __m256,
    tot3: &mut __m256,
) {
    let u0_lo = _mm256_unpacklo_ps(g_el, g_ol);
    let u0_hi = _mm256_unpackhi_ps(g_el, g_ol);
    let r0_7 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x20);
    let r8_15 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x31);

    let u1_lo = _mm256_unpacklo_ps(g_eh, g_oh);
    let u1_hi = _mm256_unpackhi_ps(g_eh, g_oh);
    let r16_23 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x20);
    let r24_31 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x31);

    let s0 = _mm256_cvtph_ps(_mm_loadu_si128(scales_ptr as *const __m128i));
    let s1 = _mm256_cvtph_ps(_mm_loadu_si128(scales_ptr.add(16) as *const __m128i));
    let s2 = _mm256_cvtph_ps(_mm_loadu_si128(scales_ptr.add(32) as *const __m128i));
    let s3 = _mm256_cvtph_ps(_mm_loadu_si128(scales_ptr.add(48) as *const __m128i));

    *tot0 = _mm256_fmadd_ps(r0_7, s0, *tot0);
    *tot1 = _mm256_fmadd_ps(r8_15, s1, *tot1);
    *tot2 = _mm256_fmadd_ps(r16_23, s2, *tot2);
    *tot3 = _mm256_fmadd_ps(r24_31, s3, *tot3);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_tile_32(t0: __m256, t1: __m256, t2: __m256, t3: __m256, out_slice: &mut [f32]) {
    if out_slice.len() == 32 {
        let dst = out_slice.as_mut_ptr();
        _mm256_storeu_ps(dst, t0);
        _mm256_storeu_ps(dst.add(8), t1);
        _mm256_storeu_ps(dst.add(16), t2);
        _mm256_storeu_ps(dst.add(24), t3);
    } else {
        let mut tmp = [0.0f32; 32];
        let dst = tmp.as_mut_ptr();
        _mm256_storeu_ps(dst, t0);
        _mm256_storeu_ps(dst.add(8), t1);
        _mm256_storeu_ps(dst.add(16), t2);
        _mm256_storeu_ps(dst.add(24), t3);
        out_slice.copy_from_slice(&tmp[..out_slice.len()]);
    }
}

const G256_DECODE_K_TILE_GROUPS: usize = 128; // Contiguous streaming for K <= 32K (LUT fits L2)
const G256_DECODE_PANEL_TILES: usize = 16;   // 16 * 32 * 4 B = 2 KB output panel
const G256_T4_K_TILE_GROUPS: usize = 16;     // 4096 inputs = 128 KB interleaved LUT (1-pass H=4096)
const G256_T4_PANEL_TILES: usize = 8;

#[inline]
fn interleave_t4_luts(luts: [&LutBuf<Arm10Grid>; 4], n_pairs: usize, il: &mut [u8]) {
    for p in 0..n_pairs {
        let dst = p * 64;
        let src = p * 16;
        il[dst..dst + 16].copy_from_slice(&luts[0].biased_u8[src..src + 16]);
        il[dst + 16..dst + 32].copy_from_slice(&luts[1].biased_u8[src..src + 16]);
        il[dst + 32..dst + 48].copy_from_slice(&luts[2].biased_u8[src..src + 16]);
        il[dst + 48..dst + 64].copy_from_slice(&luts[3].biased_u8[src..src + 16]);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_or_add_tile_32(
    t0: __m256,
    t1: __m256,
    t2: __m256,
    t3: __m256,
    out_slice: &mut [f32],
    accumulate: bool,
) {
    if !accumulate {
        store_tile_32(t0, t1, t2, t3, out_slice);
        return;
    }
    if out_slice.len() == 32 {
        let dst = out_slice.as_mut_ptr();
        _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), t0));
        _mm256_storeu_ps(dst.add(8), _mm256_add_ps(_mm256_loadu_ps(dst.add(8)), t1));
        _mm256_storeu_ps(dst.add(16), _mm256_add_ps(_mm256_loadu_ps(dst.add(16)), t2));
        _mm256_storeu_ps(dst.add(24), _mm256_add_ps(_mm256_loadu_ps(dst.add(24)), t3));
    } else {
        let mut tmp = [0.0f32; 32];
        let dst = tmp.as_mut_ptr();
        _mm256_storeu_ps(dst, t0);
        _mm256_storeu_ps(dst.add(8), t1);
        _mm256_storeu_ps(dst.add(16), t2);
        _mm256_storeu_ps(dst.add(24), t3);
        for (o, &v) in out_slice.iter_mut().zip(tmp.iter()) {
            *o += v;
        }
    }
}

/// K-chunked 32-row tile `Q2_ARM10_G256` AVX2 micro-kernel with `_MM_HINT_NTA` streaming.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q2_arm10_g256_tile_kchunk_avx2(
    tile_w: &[u8],
    tile_scales_f16: &[u8],
    g_start: usize,
    g_end: usize,
    accumulate: bool,
    lut_u8: &[u8],
    lut_scales: &[f32],
    out_tile: &mut [f32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let bias = _mm256_set1_epi16((128 * 16) as i16);
    let kb_limit = g_end * 64;
    let mut tot0 = _mm256_setzero_ps();
    let mut tot1 = _mm256_setzero_ps();
    let mut tot2 = _mm256_setzero_ps();
    let mut tot3 = _mm256_setzero_ps();
    let w_ptr = tile_w.as_ptr();
    let s_ptr = tile_scales_f16.as_ptr();
    let lut_ptr = lut_u8.as_ptr();

    for g in g_start..g_end {
        let mut g_el = _mm256_setzero_ps();
        let mut g_eh = _mm256_setzero_ps();
        let mut g_ol = _mm256_setzero_ps();
        let mut g_oh = _mm256_setzero_ps();
        for sb in 0..8 {
            let b = g * 8 + sb;
            let lut_scale = *lut_scales.get_unchecked(b);
            if lut_scale == 0.0 {
                continue;
            }
            let kb_start = b * 8;
            if kb_start + 16 < kb_limit {
                _mm_prefetch(w_ptr.add((kb_start + 16) * 32) as *const i8, _MM_HINT_T0);
            }
            let mut acc_even = _mm256_setzero_si256();
            let mut acc_odd = _mm256_setzero_si256();
            for kb in kb_start..kb_start + 8 {
                let w_vec = _mm256_loadu_si256(w_ptr.add(kb * 32) as *const __m256i);
                let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb) * 16) as *const __m128i));
                let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb + 1) * 16) as *const __m128i));
                let v_lo = _mm256_shuffle_epi8(lut_lo, _mm256_and_si256(w_vec, mask_0f));
                acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(v_lo, mask_00ff));
                acc_odd = _mm256_add_epi16(acc_odd, _mm256_srli_epi16(v_lo, 8));
                let v_hi = _mm256_shuffle_epi8(lut_hi, _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f));
                acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(v_hi, mask_00ff));
                acc_odd = _mm256_add_epi16(acc_odd, _mm256_srli_epi16(v_hi, 8));
            }
            acc_even = _mm256_sub_epi16(acc_even, bias);
            acc_odd = _mm256_sub_epi16(acc_odd, bias);
            let sc = _mm256_set1_ps(lut_scale);
            g_el = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_even))), sc, g_el);
            g_eh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_even, 1))), sc, g_eh);
            g_ol = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_odd))), sc, g_ol);
            g_oh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_odd, 1))), sc, g_oh);
        }
        accum_group_scale_32(g_el, g_ol, g_eh, g_oh, s_ptr.add(g * 64), &mut tot0, &mut tot1, &mut tot2, &mut tot3);
    }
    store_or_add_tile_32(tot0, tot1, tot2, tot3, out_tile, accumulate);
}

/// Compile-checked `AVX-512` 2-tile (64-row) `Q2_ARM10_G256` micro-kernel (single `vpshufb` for 2 tiles).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn gemv_q2_arm10_g256_2tiles_kchunk_avx512(
    tile0_w: &[u8],
    tile1_w: &[u8],
    scales0_f16: &[u8],
    scales1_f16: &[u8],
    g_start: usize,
    g_end: usize,
    accumulate: bool,
    lut_u8: &[u8],
    lut_scales: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_00ff = _mm512_set1_epi16(0x00FF);
    let bias = _mm512_set1_epi16((128 * 16) as i16);
    let kb_limit = g_end * 64;

    let mut t0_0 = _mm256_setzero_ps();
    let mut t0_1 = _mm256_setzero_ps();
    let mut t0_2 = _mm256_setzero_ps();
    let mut t0_3 = _mm256_setzero_ps();
    let mut t1_0 = _mm256_setzero_ps();
    let mut t1_1 = _mm256_setzero_ps();
    let mut t1_2 = _mm256_setzero_ps();
    let mut t1_3 = _mm256_setzero_ps();

    let w0_ptr = tile0_w.as_ptr();
    let w1_ptr = tile1_w.as_ptr();
    let s0_ptr = scales0_f16.as_ptr();
    let s1_ptr = scales1_f16.as_ptr();
    let lut_ptr = lut_u8.as_ptr();

    for g in g_start..g_end {
        let mut g0_el = _mm256_setzero_ps();
        let mut g0_eh = _mm256_setzero_ps();
        let mut g0_ol = _mm256_setzero_ps();
        let mut g0_oh = _mm256_setzero_ps();
        let mut g1_el = _mm256_setzero_ps();
        let mut g1_eh = _mm256_setzero_ps();
        let mut g1_ol = _mm256_setzero_ps();
        let mut g1_oh = _mm256_setzero_ps();

        for sb in 0..8 {
            let b = g * 8 + sb;
            let lut_scale = *lut_scales.get_unchecked(b);
            if lut_scale == 0.0 {
                continue;
            }
            let kb_start = b * 8;
            if kb_start + 16 < kb_limit {
                let pf_off = (kb_start + 16) * 32;
                _mm_prefetch(w0_ptr.add(pf_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w1_ptr.add(pf_off) as *const i8, _MM_HINT_T0);
            }
            let mut ae = _mm512_setzero_si512();
            let mut ao = _mm512_setzero_si512();
            for kb in kb_start..kb_start + 8 {
                let l_lo_128 = _mm_loadu_si128(lut_ptr.add((2 * kb) * 16) as *const __m128i);
                let l_hi_128 = _mm_loadu_si128(lut_ptr.add((2 * kb + 1) * 16) as *const __m128i);
                let lut_lo = _mm512_broadcast_i32x4(l_lo_128);
                let lut_hi = _mm512_broadcast_i32x4(l_hi_128);

                let w0 = _mm256_loadu_si256(w0_ptr.add(kb * 32) as *const __m256i);
                let w1 = _mm256_loadu_si256(w1_ptr.add(kb * 32) as *const __m256i);
                let w01 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);

                let v_lo = _mm512_shuffle_epi8(lut_lo, _mm512_and_si512(w01, mask_0f));
                ae = _mm512_add_epi16(ae, _mm512_and_si512(v_lo, mask_00ff));
                ao = _mm512_add_epi16(ao, _mm512_srli_epi16(v_lo, 8));
                let v_hi = _mm512_shuffle_epi8(lut_hi, _mm512_and_si512(_mm512_srli_epi16(w01, 4), mask_0f));
                ae = _mm512_add_epi16(ae, _mm512_and_si512(v_hi, mask_00ff));
                ao = _mm512_add_epi16(ao, _mm512_srli_epi16(v_hi, 8));
            }
            ae = _mm512_sub_epi16(ae, bias);
            ao = _mm512_sub_epi16(ao, bias);
            let ae0 = _mm512_castsi512_si256(ae);
            let ae1 = _mm512_extracti64x4_epi64(ae, 1);
            let ao0 = _mm512_castsi512_si256(ao);
            let ao1 = _mm512_extracti64x4_epi64(ao, 1);
            let sc = _mm256_set1_ps(lut_scale);
            g0_el = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ae0))), sc, g0_el);
            g0_eh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ae0, 1))), sc, g0_eh);
            g0_ol = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ao0))), sc, g0_ol);
            g0_oh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ao0, 1))), sc, g0_oh);
            g1_el = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ae1))), sc, g1_el);
            g1_eh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ae1, 1))), sc, g1_eh);
            g1_ol = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ao1))), sc, g1_ol);
            g1_oh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ao1, 1))), sc, g1_oh);
        }
        accum_group_scale_32(g0_el, g0_ol, g0_eh, g0_oh, s0_ptr.add(g * 64), &mut t0_0, &mut t0_1, &mut t0_2, &mut t0_3);
        accum_group_scale_32(g1_el, g1_ol, g1_eh, g1_oh, s1_ptr.add(g * 64), &mut t1_0, &mut t1_1, &mut t1_2, &mut t1_3);
    }
    store_or_add_tile_32(t0_0, t0_1, t0_2, t0_3, out0, accumulate);
    store_or_add_tile_32(t1_0, t1_1, t1_2, t1_3, out1, accumulate);
}

/// K-chunked 2-tile (64-row) `Q2_ARM10_G256` AVX2 micro-kernel with `_MM_HINT_NTA` streaming.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q2_arm10_g256_2tiles_kchunk_avx2(
    tile0_w: &[u8],
    tile1_w: &[u8],
    scales0_f16: &[u8],
    scales1_f16: &[u8],
    g_start: usize,
    g_end: usize,
    accumulate: bool,
    lut_u8: &[u8],
    lut_scales: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let bias = _mm256_set1_epi16((128 * 16) as i16);
    let kb_limit = g_end * 64;
    let mut t0_0 = _mm256_setzero_ps();
    let mut t0_1 = _mm256_setzero_ps();
    let mut t0_2 = _mm256_setzero_ps();
    let mut t0_3 = _mm256_setzero_ps();
    let mut t1_0 = _mm256_setzero_ps();
    let mut t1_1 = _mm256_setzero_ps();
    let mut t1_2 = _mm256_setzero_ps();
    let mut t1_3 = _mm256_setzero_ps();
    let w0_ptr = tile0_w.as_ptr();
    let w1_ptr = tile1_w.as_ptr();
    let s0_ptr = scales0_f16.as_ptr();
    let s1_ptr = scales1_f16.as_ptr();
    let lut_ptr = lut_u8.as_ptr();

    for g in g_start..g_end {
        let mut g0_el = _mm256_setzero_ps();
        let mut g0_eh = _mm256_setzero_ps();
        let mut g0_ol = _mm256_setzero_ps();
        let mut g0_oh = _mm256_setzero_ps();
        let mut g1_el = _mm256_setzero_ps();
        let mut g1_eh = _mm256_setzero_ps();
        let mut g1_ol = _mm256_setzero_ps();
        let mut g1_oh = _mm256_setzero_ps();
        for sb in 0..8 {
            let b = g * 8 + sb;
            let lut_scale = *lut_scales.get_unchecked(b);
            if lut_scale == 0.0 {
                continue;
            }
            let kb_start = b * 8;
            if kb_start + 16 < kb_limit {
                let pf_off = (kb_start + 16) * 32;
                _mm_prefetch(w0_ptr.add(pf_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w1_ptr.add(pf_off) as *const i8, _MM_HINT_T0);
            }
            let mut ae0 = _mm256_setzero_si256();
            let mut ao0 = _mm256_setzero_si256();
            let mut ae1 = _mm256_setzero_si256();
            let mut ao1 = _mm256_setzero_si256();
            for kb in kb_start..kb_start + 8 {
                let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb) * 16) as *const __m128i));
                let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb + 1) * 16) as *const __m128i));
                let w0 = _mm256_loadu_si256(w0_ptr.add(kb * 32) as *const __m256i);
                let v0_lo = _mm256_shuffle_epi8(lut_lo, _mm256_and_si256(w0, mask_0f));
                ae0 = _mm256_add_epi16(ae0, _mm256_and_si256(v0_lo, mask_00ff));
                ao0 = _mm256_add_epi16(ao0, _mm256_srli_epi16(v0_lo, 8));
                let v0_hi = _mm256_shuffle_epi8(lut_hi, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f));
                ae0 = _mm256_add_epi16(ae0, _mm256_and_si256(v0_hi, mask_00ff));
                ao0 = _mm256_add_epi16(ao0, _mm256_srli_epi16(v0_hi, 8));

                let w1 = _mm256_loadu_si256(w1_ptr.add(kb * 32) as *const __m256i);
                let v1_lo = _mm256_shuffle_epi8(lut_lo, _mm256_and_si256(w1, mask_0f));
                ae1 = _mm256_add_epi16(ae1, _mm256_and_si256(v1_lo, mask_00ff));
                ao1 = _mm256_add_epi16(ao1, _mm256_srli_epi16(v1_lo, 8));
                let v1_hi = _mm256_shuffle_epi8(lut_hi, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f));
                ae1 = _mm256_add_epi16(ae1, _mm256_and_si256(v1_hi, mask_00ff));
                ao1 = _mm256_add_epi16(ao1, _mm256_srli_epi16(v1_hi, 8));
            }
            ae0 = _mm256_sub_epi16(ae0, bias);
            ao0 = _mm256_sub_epi16(ao0, bias);
            ae1 = _mm256_sub_epi16(ae1, bias);
            ao1 = _mm256_sub_epi16(ao1, bias);
            let sc = _mm256_set1_ps(lut_scale);
            g0_el = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ae0))), sc, g0_el);
            g0_eh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ae0, 1))), sc, g0_eh);
            g0_ol = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ao0))), sc, g0_ol);
            g0_oh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ao0, 1))), sc, g0_oh);
            g1_el = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ae1))), sc, g1_el);
            g1_eh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ae1, 1))), sc, g1_eh);
            g1_ol = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ao1))), sc, g1_ol);
            g1_oh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ao1, 1))), sc, g1_oh);
        }
        accum_group_scale_32(g0_el, g0_ol, g0_eh, g0_oh, s0_ptr.add(g * 64), &mut t0_0, &mut t0_1, &mut t0_2, &mut t0_3);
        accum_group_scale_32(g1_el, g1_ol, g1_eh, g1_oh, s1_ptr.add(g * 64), &mut t1_0, &mut t1_1, &mut t1_2, &mut t1_3);
    }
    store_or_add_tile_32(t0_0, t0_1, t0_2, t0_3, out0, accumulate);
    store_or_add_tile_32(t1_0, t1_1, t1_2, t1_3, out1, accumulate);
}

#[inline]
unsafe fn dispatch_2tiles_g256_kchunk(
    w0: &[u8],
    w1: &[u8],
    s0: &[u8],
    s1: &[u8],
    g_start: usize,
    g_end: usize,
    accumulate: bool,
    lut_u8: &[u8],
    lut_scales: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_bw() {
        gemv_q2_arm10_g256_2tiles_kchunk_avx512(
            w0, w1, s0, s1, g_start, g_end, accumulate, lut_u8, lut_scales, out0, out1,
        );
        return;
    }
    gemv_q2_arm10_g256_2tiles_kchunk_avx2(
        w0, w1, s0, s1, g_start, g_end, accumulate, lut_u8, lut_scales, out0, out1,
    );
}

/// L1d K-blocked (`16 KB` LUT) stripe executor for `Q2_ARM10_G256`.
unsafe fn gemv_q2_arm10_g256_stripe_avx2(
    w: &Q2Arm10G256View<'_>,
    tile_start: usize,
    out_stripe: &mut [f32],
    lut_u8: &[u8],
    lut_scales: &[f32],
) {
    let tile_w_stride = w.k_bytes * 32;
    let tile_s_stride = w.n_groups * 64;
    let n_groups = w.n_groups;
    let panel_rows = G256_DECODE_PANEL_TILES * 32;

    for (pi, panel_out) in out_stripe.chunks_mut(panel_rows).enumerate() {
        let panel_t0 = tile_start + pi * G256_DECODE_PANEL_TILES;
        let mut g_start = 0usize;
        while g_start < n_groups {
            let g_end = (g_start + G256_DECODE_K_TILE_GROUPS).min(n_groups);
            let accumulate = g_start > 0;
            for (pair_i, out_pair) in panel_out.chunks_mut(64).enumerate() {
                let t0 = panel_t0 + pair_i * 2;
                let w0 = &w.weights[t0 * tile_w_stride..(t0 + 1) * tile_w_stride];
                let s0 = &w.scales_f16_bytes[t0 * tile_s_stride..(t0 + 1) * tile_s_stride];
                if out_pair.len() > 32 {
                    let (o0, o1) = out_pair.split_at_mut(32);
                    let w1 = &w.weights[(t0 + 1) * tile_w_stride..(t0 + 2) * tile_w_stride];
                    let s1 = &w.scales_f16_bytes[(t0 + 1) * tile_s_stride..(t0 + 2) * tile_s_stride];
                    dispatch_2tiles_g256_kchunk(w0, w1, s0, s1, g_start, g_end, accumulate, lut_u8, lut_scales, o0, o1);
                } else {
                    gemv_q2_arm10_g256_tile_kchunk_avx2(w0, s0, g_start, g_end, accumulate, lut_u8, lut_scales, out_pair);
                }
            }
            g_start = g_end;
        }
    }
}

/// Fused L1d K-blocked `SwiGLU-g256` stripe: pairs `(w_gate[t], w_up[t])` sharing L1d-hot `16 KB` LUT
/// + AVX2 `fast_exp_avx2` SiLU directly into `out_stripe` (optional `f64` `sum_sq` for SubLN).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ffn_dense_swiglu_g256_stripe_avx2(
    w_gate: &Q2Arm10G256View<'_>,
    w_up: &Q2Arm10G256View<'_>,
    tile_start: usize,
    out_stripe: &mut [f32],
    lut_u8: &[u8],
    lut_scales: &[f32],
    compute_sq: bool,
) -> f64 {
    let tile_w_stride = w_gate.k_bytes * 32;
    let tile_s_stride = w_gate.n_groups * 64;
    let n_groups = w_gate.n_groups;
    let one = _mm256_set1_ps(1.0f32);
    let zero = _mm256_setzero_ps();
    let mut sum_sq = 0.0f64;

    // Fast 1-pass contiguous streaming path when n_groups fits in L2 (always true for H=4096).
    if n_groups <= G256_DECODE_K_TILE_GROUPS {
        let mut g_tile = [0.0f32; 32];
        let mut u_tile = [0.0f32; 32];
        for (lt, out_tile) in out_stripe.chunks_mut(32).enumerate() {
            let t = tile_start + lt;
            let valid = out_tile.len();
            let wg = &w_gate.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
            let sg = &w_gate.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
            let wu = &w_up.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
            let su = &w_up.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
            dispatch_2tiles_g256_kchunk(
                wg,
                wu,
                sg,
                su,
                0,
                n_groups,
                false,
                lut_u8,
                lut_scales,
                &mut g_tile[..valid],
                &mut u_tile[..valid],
            );
            let gp = g_tile.as_ptr();
            let up = u_tile.as_ptr();
            let op = out_tile.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= valid {
                let vg = _mm256_loadu_ps(gp.add(i));
                let vu = _mm256_loadu_ps(up.add(i));
                let denom = _mm256_add_ps(one, fast_exp_avx2(_mm256_sub_ps(zero, vg)));
                let act = _mm256_mul_ps(_mm256_div_ps(vg, denom), vu);
                _mm256_storeu_ps(op.add(i), act);
                if compute_sq {
                    let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(act));
                    let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(act, 1));
                    let sq = _mm256_add_pd(_mm256_mul_pd(lo, lo), _mm256_mul_pd(hi, hi));
                    let mut lanes = [0.0f64; 4];
                    _mm256_storeu_pd(lanes.as_mut_ptr(), sq);
                    sum_sq += lanes[0] + lanes[1] + lanes[2] + lanes[3];
                }
                i += 8;
            }
            while i < valid {
                let g = *gp.add(i);
                let act = (g / (1.0f32 + (-g).exp())) * *up.add(i);
                *op.add(i) = act;
                if compute_sq {
                    sum_sq += (act as f64) * (act as f64);
                }
                i += 1;
            }
        }
        return sum_sq;
    }

    // 4-tile (128-row) K-blocked mini-batches for extreme K > 32K.
    const MB_TILES: usize = 4;
    const MB_ROWS: usize = MB_TILES * 32;
    let mut g_buf = [0.0f32; MB_ROWS];
    let mut u_buf = [0.0f32; MB_ROWS];

    for (mbi, out_mb) in out_stripe.chunks_mut(MB_ROWS).enumerate() {
        let mb_t0 = tile_start + mbi * MB_TILES;
        let mb_rows = out_mb.len();
        let n_mb_tiles = mb_rows.div_ceil(32);

        let mut g_start = 0usize;
        while g_start < n_groups {
            let g_end = (g_start + G256_DECODE_K_TILE_GROUPS).min(n_groups);
            let accumulate = g_start > 0;
            for m in 0..n_mb_tiles {
                let t = mb_t0 + m;
                let off = m * 32;
                let valid = (mb_rows - off).min(32);
                let wg = &w_gate.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let sg = &w_gate.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
                let wu = &w_up.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let su = &w_up.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
                dispatch_2tiles_g256_kchunk(
                    wg,
                    wu,
                    sg,
                    su,
                    g_start,
                    g_end,
                    accumulate,
                    lut_u8,
                    lut_scales,
                    &mut g_buf[off..off + valid],
                    &mut u_buf[off..off + valid],
                );
            }
            g_start = g_end;
        }

        let gp = g_buf.as_ptr();
        let up = u_buf.as_ptr();
        let op = out_mb.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= mb_rows {
            let vg = _mm256_loadu_ps(gp.add(i));
            let vu = _mm256_loadu_ps(up.add(i));
            let denom = _mm256_add_ps(one, fast_exp_avx2(_mm256_sub_ps(zero, vg)));
            let act = _mm256_mul_ps(_mm256_div_ps(vg, denom), vu);
            _mm256_storeu_ps(op.add(i), act);
            if compute_sq {
                let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(act));
                let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(act, 1));
                let sq = _mm256_add_pd(_mm256_mul_pd(lo, lo), _mm256_mul_pd(hi, hi));
                let mut lanes = [0.0f64; 4];
                _mm256_storeu_pd(lanes.as_mut_ptr(), sq);
                sum_sq += lanes[0] + lanes[1] + lanes[2] + lanes[3];
            }
            i += 8;
        }
        while i < mb_rows {
            let g = *gp.add(i);
            let act = (g / (1.0f32 + (-g).exp())) * *up.add(i);
            *op.add(i) = act;
            if compute_sq {
                sum_sq += (act as f64) * (act as f64);
            }
            i += 1;
        }
    }
    sum_sq
}

/// Core 32-row tile `Q2_ARM7_M8_G256` AVX2 micro-kernel with `_MM_HINT_NTA` streaming.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q2_arm7_m8_g256_tile_avx2(
    tile_w: &[u8],
    tile_pol: &[u8],
    tile_scales_f16: &[u8],
    n_groups: usize,
    lut_u8: &[u8],
    lut_scales: &[f32],
    out_tile: &mut [f32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let grp_bias = _mm256_set1_epi16(512);
    let shuf_16 = _mm256_setr_epi8(
        0, -1, 0, -1, 0, -1, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1,
        2, -1, 2, -1, 2, -1, 2, -1, 3, -1, 3, -1, 3, -1, 3, -1,
    );
    let bit_even = _mm256_setr_epi16(1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64);
    let bit_odd = _mm256_setr_epi16(2, 8, 32, 128, 2, 8, 32, 128, 2, 8, 32, 128, 2, 8, 32, 128);

    let mut tot0 = _mm256_setzero_ps();
    let mut tot1 = _mm256_setzero_ps();
    let mut tot2 = _mm256_setzero_ps();
    let mut tot3 = _mm256_setzero_ps();
    let w_ptr = tile_w.as_ptr();
    let p_ptr = tile_pol.as_ptr();
    let s_ptr = tile_scales_f16.as_ptr();
    let lut_ptr = lut_u8.as_ptr();
    let kb_limit = n_groups * 64;

    for g in 0..n_groups {
        let mut g_el = _mm256_setzero_ps();
        let mut g_eh = _mm256_setzero_ps();
        let mut g_ol = _mm256_setzero_ps();
        let mut g_oh = _mm256_setzero_ps();
        for sb in 0..8 {
            let b = g * 8 + sb;
            let lut_scale = *lut_scales.get_unchecked(b);
            if lut_scale == 0.0 {
                continue;
            }
            let kg_start = b * 4;
            if kg_start * 2 + 16 < kb_limit {
                _mm_prefetch(w_ptr.add((kg_start * 2 + 16) * 32) as *const i8, _MM_HINT_T0);
            }
            let mut acc_e = _mm256_setzero_si256();
            let mut acc_o = _mm256_setzero_si256();
            for kg in kg_start..kg_start + 4 {
                let kb0 = 2 * kg;
                let kb1 = 2 * kg + 1;
                let w0 = _mm256_loadu_si256(w_ptr.add(kb0 * 32) as *const __m256i);
                let w1 = _mm256_loadu_si256(w_ptr.add(kb1 * 32) as *const __m256i);
                let l0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb0) * 16) as *const __m128i));
                let l0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb0 + 1) * 16) as *const __m128i));
                let l1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb1) * 16) as *const __m128i));
                let l1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut_ptr.add((2 * kb1 + 1) * 16) as *const __m128i));
                let v0l = _mm256_shuffle_epi8(l0_lo, _mm256_and_si256(w0, mask_0f));
                let v0h = _mm256_shuffle_epi8(l0_hi, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f));
                let v1l = _mm256_shuffle_epi8(l1_lo, _mm256_and_si256(w1, mask_0f));
                let v1h = _mm256_shuffle_epi8(l1_hi, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f));
                let mut ge = _mm256_add_epi16(_mm256_and_si256(v0l, mask_00ff), _mm256_and_si256(v0h, mask_00ff));
                ge = _mm256_add_epi16(ge, _mm256_add_epi16(_mm256_and_si256(v1l, mask_00ff), _mm256_and_si256(v1h, mask_00ff)));
                let mut go = _mm256_add_epi16(_mm256_srli_epi16(v0l, 8), _mm256_srli_epi16(v0h, 8));
                go = _mm256_add_epi16(go, _mm256_add_epi16(_mm256_srli_epi16(v1l, 8), _mm256_srli_epi16(v1h, 8)));
                ge = _mm256_sub_epi16(ge, grp_bias);
                go = _mm256_sub_epi16(go, grp_bias);
                let pol_u32 = u32::from_le_bytes([*p_ptr.add(kg * 4), *p_ptr.add(kg * 4 + 1), *p_ptr.add(kg * 4 + 2), *p_ptr.add(kg * 4 + 3)]);
                let shuf = _mm256_shuffle_epi8(_mm256_set1_epi32(pol_u32 as i32), shuf_16);
                let m_even = _mm256_cmpeq_epi16(_mm256_and_si256(shuf, bit_even), bit_even);
                let m_odd = _mm256_cmpeq_epi16(_mm256_and_si256(shuf, bit_odd), bit_odd);
                acc_e = _mm256_add_epi16(acc_e, _mm256_sub_epi16(_mm256_xor_si256(ge, m_even), m_even));
                acc_o = _mm256_add_epi16(acc_o, _mm256_sub_epi16(_mm256_xor_si256(go, m_odd), m_odd));
            }
            let sc = _mm256_set1_ps(lut_scale);
            g_el = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_e))), sc, g_el);
            g_eh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_e, 1))), sc, g_eh);
            g_ol = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_o))), sc, g_ol);
            g_oh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_o, 1))), sc, g_oh);
        }
        accum_group_scale_32(g_el, g_ol, g_eh, g_oh, s_ptr.add(g * 64), &mut tot0, &mut tot1, &mut tot2, &mut tot3);
    }
    store_tile_32(tot0, tot1, tot2, tot3, out_tile);
}

unsafe fn gemv_q2_arm7_m8_g256_stripe_avx2(
    w: &Q2Arm7M8G256View<'_>,
    tile_start: usize,
    out_stripe: &mut [f32],
    lut_u8: &[u8],
    lut_scales: &[f32],
) {
    let tile_w_stride = w.k_bytes * 32;
    let tile_p_stride = w.k_groups * 4;
    let tile_s_stride = w.n_groups * 64;
    for (lt, out_tile) in out_stripe.chunks_mut(32).enumerate() {
        let t = tile_start + lt;
        let tw = &w.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
        let tp = &w.polarity_u32_bytes[t * tile_p_stride..(t + 1) * tile_p_stride];
        let ts = &w.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
        gemv_q2_arm7_m8_g256_tile_avx2(tw, tp, ts, w.n_groups, lut_u8, lut_scales, out_tile);
    }
}

/// K-chunked micro-batched `T = 4` `Q2_ARM10_G256` tile kernel with `_MM_HINT_NTA` streaming.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_q2_arm10_g256_t4_tile_kchunk_avx2(
    tile_w: &[u8],
    tile_scales_f16: &[u8],
    g_start: usize,
    g_end: usize,
    accumulate: bool,
    interleaved_lut: &[u8],
    scales: [&[f32]; 4],
    out_t0: &mut [f32],
    out_t1: &mut [f32],
    out_t2: &mut [f32],
    out_t3: &mut [f32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let bias = _mm256_set1_epi16((128 * 16) as i16);
    let kb_limit = g_end * 64;
    let mut tot = [[_mm256_setzero_ps(); 4]; 4];
    let w_ptr = tile_w.as_ptr();
    let s_ptr = tile_scales_f16.as_ptr();
    let il_ptr = interleaved_lut.as_ptr();

    for g in g_start..g_end {
        let mut g_el = [_mm256_setzero_ps(); 4];
        let mut g_eh = [_mm256_setzero_ps(); 4];
        let mut g_ol = [_mm256_setzero_ps(); 4];
        let mut g_oh = [_mm256_setzero_ps(); 4];

        for sb in 0..8 {
            let b = g * 8 + sb;
            let ls = [
                *scales[0].get_unchecked(b),
                *scales[1].get_unchecked(b),
                *scales[2].get_unchecked(b),
                *scales[3].get_unchecked(b),
            ];
            if ls[0] == 0.0 && ls[1] == 0.0 && ls[2] == 0.0 && ls[3] == 0.0 {
                continue;
            }
            let kb_start = b * 8;
            if kb_start + 16 < kb_limit {
                _mm_prefetch(w_ptr.add((kb_start + 16) * 32) as *const i8, _MM_HINT_T0);
            }
            let mut ae0 = _mm256_setzero_si256();
            let mut ao0 = _mm256_setzero_si256();
            let mut ae1 = _mm256_setzero_si256();
            let mut ao1 = _mm256_setzero_si256();
            let mut ae2 = _mm256_setzero_si256();
            let mut ao2 = _mm256_setzero_si256();
            let mut ae3 = _mm256_setzero_si256();
            let mut ao3 = _mm256_setzero_si256();
            for kb in kb_start..kb_start + 8 {
                let w_vec = _mm256_loadu_si256(w_ptr.add(kb * 32) as *const __m256i);
                let lo_idx = _mm256_and_si256(w_vec, mask_0f);
                let hi_idx = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);
                let p_lo = il_ptr.add((2 * kb) * 64);
                let p_hi = il_ptr.add((2 * kb + 1) * 64);

                // Branchless unrolled t = 0..4 (zero blocks carry 0x80 -> 0i8, zeroed by ls[t] = 0.0).
                let l0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_lo as *const __m128i));
                let v0_lo = _mm256_shuffle_epi8(l0_lo, lo_idx);
                ae0 = _mm256_add_epi16(ae0, _mm256_and_si256(v0_lo, mask_00ff));
                ao0 = _mm256_add_epi16(ao0, _mm256_srli_epi16(v0_lo, 8));
                let l0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_hi as *const __m128i));
                let v0_hi = _mm256_shuffle_epi8(l0_hi, hi_idx);
                ae0 = _mm256_add_epi16(ae0, _mm256_and_si256(v0_hi, mask_00ff));
                ao0 = _mm256_add_epi16(ao0, _mm256_srli_epi16(v0_hi, 8));

                let l1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_lo.add(16) as *const __m128i));
                let v1_lo = _mm256_shuffle_epi8(l1_lo, lo_idx);
                ae1 = _mm256_add_epi16(ae1, _mm256_and_si256(v1_lo, mask_00ff));
                ao1 = _mm256_add_epi16(ao1, _mm256_srli_epi16(v1_lo, 8));
                let l1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_hi.add(16) as *const __m128i));
                let v1_hi = _mm256_shuffle_epi8(l1_hi, hi_idx);
                ae1 = _mm256_add_epi16(ae1, _mm256_and_si256(v1_hi, mask_00ff));
                ao1 = _mm256_add_epi16(ao1, _mm256_srli_epi16(v1_hi, 8));

                let l2_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_lo.add(32) as *const __m128i));
                let v2_lo = _mm256_shuffle_epi8(l2_lo, lo_idx);
                ae2 = _mm256_add_epi16(ae2, _mm256_and_si256(v2_lo, mask_00ff));
                ao2 = _mm256_add_epi16(ao2, _mm256_srli_epi16(v2_lo, 8));
                let l2_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_hi.add(32) as *const __m128i));
                let v2_hi = _mm256_shuffle_epi8(l2_hi, hi_idx);
                ae2 = _mm256_add_epi16(ae2, _mm256_and_si256(v2_hi, mask_00ff));
                ao2 = _mm256_add_epi16(ao2, _mm256_srli_epi16(v2_hi, 8));

                let l3_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_lo.add(48) as *const __m128i));
                let v3_lo = _mm256_shuffle_epi8(l3_lo, lo_idx);
                ae3 = _mm256_add_epi16(ae3, _mm256_and_si256(v3_lo, mask_00ff));
                ao3 = _mm256_add_epi16(ao3, _mm256_srli_epi16(v3_lo, 8));
                let l3_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(p_hi.add(48) as *const __m128i));
                let v3_hi = _mm256_shuffle_epi8(l3_hi, hi_idx);
                ae3 = _mm256_add_epi16(ae3, _mm256_and_si256(v3_hi, mask_00ff));
                ao3 = _mm256_add_epi16(ao3, _mm256_srli_epi16(v3_hi, 8));
            }
            let ae = [ae0, ae1, ae2, ae3];
            let ao = [ao0, ao1, ao2, ao3];
            for t in 0..4 {
                if ls[t] == 0.0 {
                    continue;
                }
                let aet = _mm256_sub_epi16(ae[t], bias);
                let aot = _mm256_sub_epi16(ao[t], bias);
                let sc = _mm256_set1_ps(ls[t]);
                g_el[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(aet))), sc, g_el[t]);
                g_eh[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(aet, 1))), sc, g_eh[t]);
                g_ol[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(aot))), sc, g_ol[t]);
                g_oh[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(aot, 1))), sc, g_oh[t]);
            }
        }
        let sp = s_ptr.add(g * 64);
        let s0 = _mm256_cvtph_ps(_mm_loadu_si128(sp as *const __m128i));
        let s1 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(16) as *const __m128i));
        let s2 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(32) as *const __m128i));
        let s3 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(48) as *const __m128i));
        for t in 0..4 {
            let u0_lo = _mm256_unpacklo_ps(g_el[t], g_ol[t]);
            let u0_hi = _mm256_unpackhi_ps(g_el[t], g_ol[t]);
            let r0_7 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x20);
            let r8_15 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x31);
            let u1_lo = _mm256_unpacklo_ps(g_eh[t], g_oh[t]);
            let u1_hi = _mm256_unpackhi_ps(g_eh[t], g_oh[t]);
            let r16_23 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x20);
            let r24_31 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x31);
            tot[t][0] = _mm256_fmadd_ps(r0_7, s0, tot[t][0]);
            tot[t][1] = _mm256_fmadd_ps(r8_15, s1, tot[t][1]);
            tot[t][2] = _mm256_fmadd_ps(r16_23, s2, tot[t][2]);
            tot[t][3] = _mm256_fmadd_ps(r24_31, s3, tot[t][3]);
        }
    }
    store_or_add_tile_32(tot[0][0], tot[0][1], tot[0][2], tot[0][3], out_t0, accumulate);
    store_or_add_tile_32(tot[1][0], tot[1][1], tot[1][2], tot[1][3], out_t1, accumulate);
    store_or_add_tile_32(tot[2][0], tot[2][1], tot[2][2], tot[2][3], out_t2, accumulate);
    store_or_add_tile_32(tot[3][0], tot[3][1], tot[3][2], tot[3][3], out_t3, accumulate);
}

/// L1d K-blocked (`16 KB` interleaved LUT) stripe executor for `T = 4` `Q2_ARM10_G256`.
unsafe fn gemm_q2_arm10_g256_t4_stripe_avx2(
    w: &Q2Arm10G256View<'_>,
    tile_start: usize,
    il_ro: &[u8],
    scales: [&[f32]; 4],
    outs: [&mut [f32]; 4],
) {
    let tile_w_stride = w.k_bytes * 32;
    let tile_s_stride = w.n_groups * 64;
    let n_groups = w.n_groups;
    let panel_rows = G256_T4_PANEL_TILES * 32;
    let [o0, o1, o2, o3] = outs;

    for (pi, (((p0, p1), p2), p3)) in o0
        .chunks_mut(panel_rows)
        .zip(o1.chunks_mut(panel_rows))
        .zip(o2.chunks_mut(panel_rows))
        .zip(o3.chunks_mut(panel_rows))
        .enumerate()
    {
        let panel_t0 = tile_start + pi * G256_T4_PANEL_TILES;
        let mut g_start = 0usize;
        while g_start < n_groups {
            let g_end = (g_start + G256_T4_K_TILE_GROUPS).min(n_groups);
            let accumulate = g_start > 0;
            for (lt, (((c0, c1), c2), c3)) in p0
                .chunks_mut(32)
                .zip(p1.chunks_mut(32))
                .zip(p2.chunks_mut(32))
                .zip(p3.chunks_mut(32))
                .enumerate()
            {
                let t = panel_t0 + lt;
                let tw = &w.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let ts = &w.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
                gemm_q2_arm10_g256_t4_tile_kchunk_avx2(
                    tw, ts, g_start, g_end, accumulate, il_ro, scales, c0, c1, c2, c3,
                );
            }
            g_start = g_end;
        }
    }
}

/// Fused L1d K-blocked `T = 4` `SwiGLU-g256` stripe: sweeps `w_gate` & `w_up` ONCE per 4 tokens
/// against the same `16 KB` interleaved LUT, then applies AVX2 `fast_exp_avx2` SiLU directly into `outs`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ffn_dense_swiglu_g256_t4_stripe_avx2(
    w_gate: &Q2Arm10G256View<'_>,
    w_up: &Q2Arm10G256View<'_>,
    tile_start: usize,
    il_ro: &[u8],
    scales: [&[f32]; 4],
    outs: [&mut [f32]; 4],
    compute_sq: bool,
) -> [f64; 4] {
    let tile_w_stride = w_gate.k_bytes * 32;
    let tile_s_stride = w_gate.n_groups * 64;
    let n_groups = w_gate.n_groups;
    let one = _mm256_set1_ps(1.0f32);
    let zero = _mm256_setzero_ps();
    let mut sum_sqs = [0.0f64; 4];

    // 2-tile (64-row) mini-batches keep g_buf & u_buf = 2 KB total on stack!
    const MB_TILES: usize = 2;
    const MB_ROWS: usize = MB_TILES * 32;
    let mut g_buf = [[0.0f32; MB_ROWS]; 4];
    let mut u_buf = [[0.0f32; MB_ROWS]; 4];
    let [o0, o1, o2, o3] = outs;

    for (mbi, (((m0, m1), m2), m3)) in o0
        .chunks_mut(MB_ROWS)
        .zip(o1.chunks_mut(MB_ROWS))
        .zip(o2.chunks_mut(MB_ROWS))
        .zip(o3.chunks_mut(MB_ROWS))
        .enumerate()
    {
        let mb_t0 = tile_start + mbi * MB_TILES;
        let mb_rows = m0.len();
        let n_mb_tiles = mb_rows.div_ceil(32);

        let mut g_start = 0usize;
        while g_start < n_groups {
            let g_end = (g_start + G256_T4_K_TILE_GROUPS).min(n_groups);
            let accumulate = g_start > 0;
            for m in 0..n_mb_tiles {
                let t = mb_t0 + m;
                let off = m * 32;
                let valid = (mb_rows - off).min(32);
                let wg = &w_gate.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let sg = &w_gate.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
                let [gb0, gb1, gb2, gb3] = &mut g_buf;
                gemm_q2_arm10_g256_t4_tile_kchunk_avx2(
                    wg,
                    sg,
                    g_start,
                    g_end,
                    accumulate,
                    il_ro,
                    scales,
                    &mut gb0[off..off + valid],
                    &mut gb1[off..off + valid],
                    &mut gb2[off..off + valid],
                    &mut gb3[off..off + valid],
                );
                let wu = &w_up.weights[t * tile_w_stride..(t + 1) * tile_w_stride];
                let su = &w_up.scales_f16_bytes[t * tile_s_stride..(t + 1) * tile_s_stride];
                let [ub0, ub1, ub2, ub3] = &mut u_buf;
                gemm_q2_arm10_g256_t4_tile_kchunk_avx2(
                    wu,
                    su,
                    g_start,
                    g_end,
                    accumulate,
                    il_ro,
                    scales,
                    &mut ub0[off..off + valid],
                    &mut ub1[off..off + valid],
                    &mut ub2[off..off + valid],
                    &mut ub3[off..off + valid],
                );
            }
            g_start = g_end;
        }

        let out_ptrs = [m0.as_mut_ptr(), m1.as_mut_ptr(), m2.as_mut_ptr(), m3.as_mut_ptr()];
        for tok in 0..4 {
            let gp = g_buf[tok].as_ptr();
            let up = u_buf[tok].as_ptr();
            let op = out_ptrs[tok];
            let mut i = 0usize;
            while i + 8 <= mb_rows {
                let vg = _mm256_loadu_ps(gp.add(i));
                let vu = _mm256_loadu_ps(up.add(i));
                let denom = _mm256_add_ps(one, fast_exp_avx2(_mm256_sub_ps(zero, vg)));
                let act = _mm256_mul_ps(_mm256_div_ps(vg, denom), vu);
                _mm256_storeu_ps(op.add(i), act);
                if compute_sq {
                    let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(act));
                    let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(act, 1));
                    let sq = _mm256_add_pd(_mm256_mul_pd(lo, lo), _mm256_mul_pd(hi, hi));
                    let mut lanes = [0.0f64; 4];
                    _mm256_storeu_pd(lanes.as_mut_ptr(), sq);
                    sum_sqs[tok] += lanes[0] + lanes[1] + lanes[2] + lanes[3];
                }
                i += 8;
            }
            while i < mb_rows {
                let g = *gp.add(i);
                let act = (g / (1.0f32 + (-g).exp())) * *up.add(i);
                *op.add(i) = act;
                if compute_sq {
                    sum_sqs[tok] += (act as f64) * (act as f64);
                }
                i += 1;
            }
        }
    }
    sum_sqs
}

/// Micro-batched `T = 4` `Q2_ARM7_M8_G256` tile kernel.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_q2_arm7_m8_g256_t4_tile_avx2(
    tile_w: &[u8],
    tile_pol: &[u8],
    tile_scales_f16: &[u8],
    n_groups: usize,
    luts: [&LutBuf<Arm7Grid>; 4],
    outs: [&mut [f32]; 4],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_00ff = _mm256_set1_epi16(0x00FF);
    let grp_bias = _mm256_set1_epi16(512);
    let shuf_16 = _mm256_setr_epi8(
        0, -1, 0, -1, 0, -1, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1,
        2, -1, 2, -1, 2, -1, 2, -1, 3, -1, 3, -1, 3, -1, 3, -1,
    );
    let bit_even = _mm256_setr_epi16(1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64);
    let bit_odd = _mm256_setr_epi16(2, 8, 32, 128, 2, 8, 32, 128, 2, 8, 32, 128, 2, 8, 32, 128);
    let mut tot = [[_mm256_setzero_ps(); 4]; 4];
    let w_ptr = tile_w.as_ptr();
    let p_ptr = tile_pol.as_ptr();
    let s_ptr = tile_scales_f16.as_ptr();

    for g in 0..n_groups {
        let mut g_el = [_mm256_setzero_ps(); 4];
        let mut g_eh = [_mm256_setzero_ps(); 4];
        let mut g_ol = [_mm256_setzero_ps(); 4];
        let mut g_oh = [_mm256_setzero_ps(); 4];
        for sb in 0..8 {
            let b = g * 8 + sb;
            let kg_start = b * 4;
            if kg_start * 2 + 16 < n_groups * 64 {
                _mm_prefetch(w_ptr.add((kg_start * 2 + 16) * 32) as *const i8, _MM_HINT_T0);
            }
            let mut acc_e = [_mm256_setzero_si256(); 4];
            let mut acc_o = [_mm256_setzero_si256(); 4];
            for kg in kg_start..kg_start + 4 {
                let kb0 = 2 * kg;
                let kb1 = 2 * kg + 1;
                let w0 = _mm256_loadu_si256(w_ptr.add(kb0 * 32) as *const __m256i);
                let w1 = _mm256_loadu_si256(w_ptr.add(kb1 * 32) as *const __m256i);
                let w0_lo = _mm256_and_si256(w0, mask_0f);
                let w0_hi = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
                let w1_lo = _mm256_and_si256(w1, mask_0f);
                let w1_hi = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);
                let pol_u32 = u32::from_le_bytes([*p_ptr.add(kg * 4), *p_ptr.add(kg * 4 + 1), *p_ptr.add(kg * 4 + 2), *p_ptr.add(kg * 4 + 3)]);
                let shuf = _mm256_shuffle_epi8(_mm256_set1_epi32(pol_u32 as i32), shuf_16);
                let m_even = _mm256_cmpeq_epi16(_mm256_and_si256(shuf, bit_even), bit_even);
                let m_odd = _mm256_cmpeq_epi16(_mm256_and_si256(shuf, bit_odd), bit_odd);
                for t in 0..4 {
                    if *luts[t].scales.get_unchecked(b) == 0.0 {
                        continue;
                    }
                    let lp = luts[t].biased_u8.as_ptr();
                    let l0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add((2 * kb0) * 16) as *const __m128i));
                    let l0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add((2 * kb0 + 1) * 16) as *const __m128i));
                    let l1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add((2 * kb1) * 16) as *const __m128i));
                    let l1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add((2 * kb1 + 1) * 16) as *const __m128i));
                    let v0l = _mm256_shuffle_epi8(l0_lo, w0_lo);
                    let v0h = _mm256_shuffle_epi8(l0_hi, w0_hi);
                    let v1l = _mm256_shuffle_epi8(l1_lo, w1_lo);
                    let v1h = _mm256_shuffle_epi8(l1_hi, w1_hi);
                    let mut ge = _mm256_add_epi16(_mm256_and_si256(v0l, mask_00ff), _mm256_and_si256(v0h, mask_00ff));
                    ge = _mm256_add_epi16(ge, _mm256_add_epi16(_mm256_and_si256(v1l, mask_00ff), _mm256_and_si256(v1h, mask_00ff)));
                    let mut go = _mm256_add_epi16(_mm256_srli_epi16(v0l, 8), _mm256_srli_epi16(v0h, 8));
                    go = _mm256_add_epi16(go, _mm256_add_epi16(_mm256_srli_epi16(v1l, 8), _mm256_srli_epi16(v1h, 8)));
                    ge = _mm256_sub_epi16(ge, grp_bias);
                    go = _mm256_sub_epi16(go, grp_bias);
                    acc_e[t] = _mm256_add_epi16(acc_e[t], _mm256_sub_epi16(_mm256_xor_si256(ge, m_even), m_even));
                    acc_o[t] = _mm256_add_epi16(acc_o[t], _mm256_sub_epi16(_mm256_xor_si256(go, m_odd), m_odd));
                }
            }
            for t in 0..4 {
                let l_sc = *luts[t].scales.get_unchecked(b);
                if l_sc == 0.0 {
                    continue;
                }
                let sc = _mm256_set1_ps(l_sc);
                g_el[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_e[t]))), sc, g_el[t]);
                g_eh[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_e[t], 1))), sc, g_eh[t]);
                g_ol[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_o[t]))), sc, g_ol[t]);
                g_oh[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_o[t], 1))), sc, g_oh[t]);
            }
        }
        let sp = s_ptr.add(g * 64);
        let s0 = _mm256_cvtph_ps(_mm_loadu_si128(sp as *const __m128i));
        let s1 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(16) as *const __m128i));
        let s2 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(32) as *const __m128i));
        let s3 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(48) as *const __m128i));
        for t in 0..4 {
            let u0_lo = _mm256_unpacklo_ps(g_el[t], g_ol[t]);
            let u0_hi = _mm256_unpackhi_ps(g_el[t], g_ol[t]);
            let r0_7 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x20);
            let r8_15 = _mm256_permute2f128_ps(u0_lo, u0_hi, 0x31);
            let u1_lo = _mm256_unpacklo_ps(g_eh[t], g_oh[t]);
            let u1_hi = _mm256_unpackhi_ps(g_eh[t], g_oh[t]);
            let r16_23 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x20);
            let r24_31 = _mm256_permute2f128_ps(u1_lo, u1_hi, 0x31);
            tot[t][0] = _mm256_fmadd_ps(r0_7, s0, tot[t][0]);
            tot[t][1] = _mm256_fmadd_ps(r8_15, s1, tot[t][1]);
            tot[t][2] = _mm256_fmadd_ps(r16_23, s2, tot[t][2]);
            tot[t][3] = _mm256_fmadd_ps(r24_31, s3, tot[t][3]);
        }
    }
    for t in 0..4 {
        store_tile_32(tot[t][0], tot[t][1], tot[t][2], tot[t][3], outs[t]);
    }
}

// ==============================================================================
// Q4_0 (4.50 bpw) & Q6_K (6.5625 bpw) AVX2 + AVX-VNNI head kernels
// ==============================================================================

#[target_feature(enable = "avx2,f16c")]
unsafe fn embed_lookup_q4_0_avx2(
    w: &Q4_0View<'_>,
    token_id: usize,
    out: &mut [f32],
) -> Result<(), KernelError> {
    let half_k = w.in_dim / 2;
    let row = &w.data[token_id * w.row_stride..(token_id + 1) * w.row_stride];
    let p_ptr = row.as_ptr();
    let s_ptr = p_ptr.add(half_k);
    let o_ptr = out.as_mut_ptr();
    let mask_0f = _mm_set1_epi8(0x0F);
    let bias_8 = _mm_set1_epi8(8);

    for b in 0..w.n_blocks {
        let sb = u16::from_le_bytes([*s_ptr.add(2 * b), *s_ptr.add(2 * b + 1)]);
        if (sb & 0x7C00) == 0x7C00 {
            return Err(KernelError::NonFiniteInput);
        }
        let s = _mm256_set1_ps(f16_to_f32(sb));
        let p16 = _mm_loadu_si128(p_ptr.add(b * 16) as *const __m128i);
        let lo = _mm_sub_epi8(_mm_and_si128(p16, mask_0f), bias_8);
        let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p16, 4), mask_0f), bias_8);
        let base = o_ptr.add(b * 32);
        _mm256_storeu_ps(base, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), s));
        _mm256_storeu_ps(base.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), s));
        _mm256_storeu_ps(base.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), s));
        _mm256_storeu_ps(base.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), s));
    }
    Ok(())
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn embed_lookup_q6_k_avx2(
    w: &Q6KView<'_>,
    token_id: usize,
    out: &mut [f32],
) -> Result<(), KernelError> {
    let off_qh = w.in_dim / 2;
    let off_sc = (3 * w.in_dim) / 4;
    let off_d = (13 * w.in_dim) / 16;
    let row = &w.data[token_id * w.row_stride..(token_id + 1) * w.row_stride];
    let ql_ptr = row.as_ptr();
    let qh_ptr = ql_ptr.add(off_qh);
    let sc_ptr = ql_ptr.add(off_sc);
    let d_ptr = ql_ptr.add(off_d);
    let o_ptr = out.as_mut_ptr();
    let mask_0f = _mm_set1_epi8(0x0F);
    let mask_30 = _mm_set1_epi8(0x30);
    let bias_32 = _mm_set1_epi8(32);

    for su in 0..w.n_super {
        let db = u16::from_le_bytes([*d_ptr.add(2 * su), *d_ptr.add(2 * su + 1)]);
        if (db & 0x7C00) == 0x7C00 {
            return Err(KernelError::NonFiniteInput);
        }
        let d_val = f16_to_f32(db);
        for blk in 0..8 {
            let b32 = su * 8 + blk;
            let sb0 = su * 16 + blk * 2;
            let s0 = _mm256_set1_ps(d_val * (*sc_ptr.add(sb0) as i8 as f32));
            let s1 = _mm256_set1_ps(d_val * (*sc_ptr.add(sb0 + 1) as i8 as f32));
            let ql16 = _mm_loadu_si128(ql_ptr.add(b32 * 16) as *const __m128i);
            let qhb = _mm_loadl_epi64(qh_ptr.add(b32 * 8) as *const __m128i);

            let q0 = _mm_and_si128(_mm_slli_epi16(qhb, 4), mask_30);
            let q1 = _mm_and_si128(_mm_slli_epi16(qhb, 2), mask_30);
            let qh_lo = _mm_unpacklo_epi64(q0, q1);
            let q2 = _mm_and_si128(qhb, mask_30);
            let q3 = _mm_and_si128(_mm_srli_epi16(qhb, 2), mask_30);
            let qh_hi = _mm_unpacklo_epi64(q2, q3);

            let lo = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql16, mask_0f), qh_lo), bias_32);
            let hi = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql16, 4), mask_0f), qh_hi), bias_32);
            let base = o_ptr.add(b32 * 32);
            _mm256_storeu_ps(base, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), s0));
            _mm256_storeu_ps(base.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), s0));
            _mm256_storeu_ps(base.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), s1));
            _mm256_storeu_ps(base.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), s1));
        }
    }
    Ok(())
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_q4_0_block(p_ptr: *const u8, mask_0f: __m128i) -> __m256i {
    let p16 = _mm_loadu_si128(p_ptr as *const __m128i);
    let lo = _mm_and_si128(p16, mask_0f);
    let hi = _mm_and_si128(_mm_srli_epi16(p16, 4), mask_0f);
    _mm256_set_m128i(hi, lo)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_q6_k_block(ql_ptr: *const u8, qh_ptr: *const u8, mask_0f: __m128i, mask_30: __m128i) -> __m256i {
    let ql16 = _mm_loadu_si128(ql_ptr as *const __m128i);
    let qhb = _mm_loadl_epi64(qh_ptr as *const __m128i);
    let q0 = _mm_and_si128(_mm_slli_epi16(qhb, 4), mask_30);
    let q1 = _mm_and_si128(_mm_slli_epi16(qhb, 2), mask_30);
    let qh_lo = _mm_unpacklo_epi64(q0, q1);
    let q2 = _mm_and_si128(qhb, mask_30);
    let q3 = _mm_and_si128(_mm_srli_epi16(qhb, 2), mask_30);
    let qh_hi = _mm_unpacklo_epi64(q2, q3);
    let lo = _mm_or_si128(_mm_and_si128(ql16, mask_0f), qh_lo);
    let hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql16, 4), mask_0f), qh_hi);
    _mm256_set_m128i(hi, lo)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q4_0_chunk_avx2(
    w_data: &[u8],
    row_start: usize,
    row_stride: usize,
    in_dim: usize,
    n_blocks: usize,
    xq: &[i8],
    xs: &[f32],
    x_sum32: &[i32],
    out_chunk: &mut [f32],
) {
    let ones_16 = _mm256_set1_epi16(1);
    let mask_0f = _mm_set1_epi8(0x0F);
    let half_k = in_dim / 2;
    let xq_ptr = xq.as_ptr();
    let xs_ptr = xs.as_ptr();
    let xsum_ptr = x_sum32.as_ptr();
    let base_ptr = w_data.as_ptr();
    let n_rows = out_chunk.len();

    let mut local_r = 0usize;
    while local_r + 2 <= n_rows {
        let rp0 = base_ptr.add((row_start + local_r) * row_stride);
        let rp1 = base_ptr.add((row_start + local_r + 1) * row_stride);
        let sp0 = rp0.add(half_k);
        let sp1 = rp1.add(half_k);
        _mm_prefetch(sp0 as *const i8, _MM_HINT_T0);
        _mm_prefetch(sp1 as *const i8, _MM_HINT_T0);

        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut b = 0usize;
        while b + 4 <= n_blocks {
            if b + 12 < n_blocks {
                let pf = (b + 8) * 16;
                _mm_prefetch(rp0.add(pf) as *const i8, _MM_HINT_T0);
                _mm_prefetch(rp1.add(pf) as *const i8, _MM_HINT_T0);
            }
            let xq0 = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(xq_ptr.add((b + 1) * 32) as *const __m256i);
            let xq2 = _mm256_loadu_si256(xq_ptr.add((b + 2) * 32) as *const __m256i);
            let xq3 = _mm256_loadu_si256(xq_ptr.add((b + 3) * 32) as *const __m256i);
            let x_sc4 = _mm_loadu_ps(xs_ptr.add(b));
            let bias4 = _mm_slli_epi32(_mm_loadu_si128(xsum_ptr.add(b) as *const __m128i), 3);

            macro_rules! q4_row_avx2 {
                ($rp:expr, $sp:expr, $acc:ident) => {
                    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block($rp.add(b * 16), mask_0f), xq0), ones_16);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block($rp.add((b + 1) * 16), mask_0f), xq1), ones_16);
                    let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block($rp.add((b + 2) * 16), mask_0f), xq2), ones_16);
                    let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block($rp.add((b + 3) * 16), mask_0f), xq3), ones_16);
                    let h01 = _mm256_hadd_epi32(p0, p1);
                    let h23 = _mm256_hadd_epi32(p2, p3);
                    let h0123 = _mm256_hadd_epi32(h01, h23);
                    let sums4 = _mm_sub_epi32(
                        _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1)),
                        bias4,
                    );
                    let w_sc4 = _mm_cvtph_ps(_mm_loadl_epi64($sp.add(2 * b) as *const __m128i));
                    $acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(w_sc4, x_sc4), $acc);
                };
            }
            q4_row_avx2!(rp0, sp0, acc0);
            q4_row_avx2!(rp1, sp1, acc1);
            b += 4;
        }
        let mut s0 = hsum128_ps(acc0);
        let mut s1 = hsum128_ps(acc1);
        while b < n_blocks {
            let x_sc = *xs_ptr.add(b);
            if x_sc != 0.0 {
                let xqv = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
                let bias = (*xsum_ptr.add(b) << 3) as f32;
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block(rp0.add(b * 16), mask_0f), xqv), ones_16);
                let b0 = u16::from_le_bytes([*sp0.add(2 * b), *sp0.add(2 * b + 1)]);
                s0 = (hsum256_ps(_mm256_cvtepi32_ps(p0)) - bias).mul_add(f16_to_f32(b0) * x_sc, s0);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block(rp1.add(b * 16), mask_0f), xqv), ones_16);
                let b1 = u16::from_le_bytes([*sp1.add(2 * b), *sp1.add(2 * b + 1)]);
                s1 = (hsum256_ps(_mm256_cvtepi32_ps(p1)) - bias).mul_add(f16_to_f32(b1) * x_sc, s1);
            }
            b += 1;
        }
        *out_chunk.get_unchecked_mut(local_r) = s0;
        *out_chunk.get_unchecked_mut(local_r + 1) = s1;
        local_r += 2;
    }

    if local_r < n_rows {
        let rp = base_ptr.add((row_start + local_r) * row_stride);
        let sp = rp.add(half_k);
        let mut acc = _mm_setzero_ps();
        let mut b = 0usize;
        while b + 4 <= n_blocks {
            let xq0 = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(xq_ptr.add((b + 1) * 32) as *const __m256i);
            let xq2 = _mm256_loadu_si256(xq_ptr.add((b + 2) * 32) as *const __m256i);
            let xq3 = _mm256_loadu_si256(xq_ptr.add((b + 3) * 32) as *const __m256i);
            let x_sc4 = _mm_loadu_ps(xs_ptr.add(b));
            let bias4 = _mm_slli_epi32(_mm_loadu_si128(xsum_ptr.add(b) as *const __m128i), 3);
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block(rp.add(b * 16), mask_0f), xq0), ones_16);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block(rp.add((b + 1) * 16), mask_0f), xq1), ones_16);
            let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block(rp.add((b + 2) * 16), mask_0f), xq2), ones_16);
            let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block(rp.add((b + 3) * 16), mask_0f), xq3), ones_16);
            let h01 = _mm256_hadd_epi32(p0, p1);
            let h23 = _mm256_hadd_epi32(p2, p3);
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let sums4 = _mm_sub_epi32(
                _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1)),
                bias4,
            );
            let w_sc4 = _mm_cvtph_ps(_mm_loadl_epi64(sp.add(2 * b) as *const __m128i));
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(w_sc4, x_sc4), acc);
            b += 4;
        }
        let mut s = hsum128_ps(acc);
        while b < n_blocks {
            let x_sc = *xs_ptr.add(b);
            if x_sc != 0.0 {
                let xqv = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
                let bias = (*xsum_ptr.add(b) << 3) as f32;
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_0_block(rp.add(b * 16), mask_0f), xqv), ones_16);
                let bits = u16::from_le_bytes([*sp.add(2 * b), *sp.add(2 * b + 1)]);
                s = (hsum256_ps(_mm256_cvtepi32_ps(p)) - bias).mul_add(f16_to_f32(bits) * x_sc, s);
            }
            b += 1;
        }
        *out_chunk.get_unchecked_mut(local_r) = s;
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn gemv_q4_0_chunk_avxvnni(
    w_data: &[u8],
    row_start: usize,
    row_stride: usize,
    in_dim: usize,
    n_blocks: usize,
    xq: &[i8],
    xs: &[f32],
    x_sum32: &[i32],
    out_chunk: &mut [f32],
) {
    let zero = _mm256_setzero_si256();
    let mask_0f = _mm_set1_epi8(0x0F);
    let half_k = in_dim / 2;
    let xq_ptr = xq.as_ptr();
    let xs_ptr = xs.as_ptr();
    let xsum_ptr = x_sum32.as_ptr();
    let base_ptr = w_data.as_ptr();
    let n_rows = out_chunk.len();

    let mut local_r = 0usize;
    while local_r + 2 <= n_rows {
        let rp0 = base_ptr.add((row_start + local_r) * row_stride);
        let rp1 = base_ptr.add((row_start + local_r + 1) * row_stride);
        let sp0 = rp0.add(half_k);
        let sp1 = rp1.add(half_k);
        _mm_prefetch(sp0 as *const i8, _MM_HINT_T0);
        _mm_prefetch(sp1 as *const i8, _MM_HINT_T0);

        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut b = 0usize;
        while b + 4 <= n_blocks {
            if b + 12 < n_blocks {
                let pf = (b + 8) * 16;
                _mm_prefetch(rp0.add(pf) as *const i8, _MM_HINT_T0);
                _mm_prefetch(rp1.add(pf) as *const i8, _MM_HINT_T0);
            }
            let xq0 = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(xq_ptr.add((b + 1) * 32) as *const __m256i);
            let xq2 = _mm256_loadu_si256(xq_ptr.add((b + 2) * 32) as *const __m256i);
            let xq3 = _mm256_loadu_si256(xq_ptr.add((b + 3) * 32) as *const __m256i);
            let x_sc4 = _mm_loadu_ps(xs_ptr.add(b));
            let bias4 = _mm_slli_epi32(_mm_loadu_si128(xsum_ptr.add(b) as *const __m128i), 3);

            macro_rules! q4_row_vnni {
                ($rp:expr, $sp:expr, $acc:ident) => {
                    let p0 = dpbusd_vex(zero, unpack_q4_0_block($rp.add(b * 16), mask_0f), xq0);
                    let p1 = dpbusd_vex(zero, unpack_q4_0_block($rp.add((b + 1) * 16), mask_0f), xq1);
                    let p2 = dpbusd_vex(zero, unpack_q4_0_block($rp.add((b + 2) * 16), mask_0f), xq2);
                    let p3 = dpbusd_vex(zero, unpack_q4_0_block($rp.add((b + 3) * 16), mask_0f), xq3);
                    let h01 = _mm256_hadd_epi32(p0, p1);
                    let h23 = _mm256_hadd_epi32(p2, p3);
                    let h0123 = _mm256_hadd_epi32(h01, h23);
                    let sums4 = _mm_sub_epi32(
                        _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1)),
                        bias4,
                    );
                    let w_sc4 = _mm_cvtph_ps(_mm_loadl_epi64($sp.add(2 * b) as *const __m128i));
                    $acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(w_sc4, x_sc4), $acc);
                };
            }
            q4_row_vnni!(rp0, sp0, acc0);
            q4_row_vnni!(rp1, sp1, acc1);
            b += 4;
        }
        let mut s0 = hsum128_ps(acc0);
        let mut s1 = hsum128_ps(acc1);
        while b < n_blocks {
            let x_sc = *xs_ptr.add(b);
            if x_sc != 0.0 {
                let xqv = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
                let bias = (*xsum_ptr.add(b) << 3) as f32;
                let p0 = dpbusd_vex(zero, unpack_q4_0_block(rp0.add(b * 16), mask_0f), xqv);
                let b0 = u16::from_le_bytes([*sp0.add(2 * b), *sp0.add(2 * b + 1)]);
                s0 = (hsum256_ps(_mm256_cvtepi32_ps(p0)) - bias).mul_add(f16_to_f32(b0) * x_sc, s0);
                let p1 = dpbusd_vex(zero, unpack_q4_0_block(rp1.add(b * 16), mask_0f), xqv);
                let b1 = u16::from_le_bytes([*sp1.add(2 * b), *sp1.add(2 * b + 1)]);
                s1 = (hsum256_ps(_mm256_cvtepi32_ps(p1)) - bias).mul_add(f16_to_f32(b1) * x_sc, s1);
            }
            b += 1;
        }
        *out_chunk.get_unchecked_mut(local_r) = s0;
        *out_chunk.get_unchecked_mut(local_r + 1) = s1;
        local_r += 2;
    }

    if local_r < n_rows {
        let rp = base_ptr.add((row_start + local_r) * row_stride);
        let sp = rp.add(half_k);
        let mut acc = _mm_setzero_ps();
        let mut b = 0usize;
        while b + 4 <= n_blocks {
            let xq0 = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
            let xq1 = _mm256_loadu_si256(xq_ptr.add((b + 1) * 32) as *const __m256i);
            let xq2 = _mm256_loadu_si256(xq_ptr.add((b + 2) * 32) as *const __m256i);
            let xq3 = _mm256_loadu_si256(xq_ptr.add((b + 3) * 32) as *const __m256i);
            let x_sc4 = _mm_loadu_ps(xs_ptr.add(b));
            let bias4 = _mm_slli_epi32(_mm_loadu_si128(xsum_ptr.add(b) as *const __m128i), 3);
            let p0 = dpbusd_vex(zero, unpack_q4_0_block(rp.add(b * 16), mask_0f), xq0);
            let p1 = dpbusd_vex(zero, unpack_q4_0_block(rp.add((b + 1) * 16), mask_0f), xq1);
            let p2 = dpbusd_vex(zero, unpack_q4_0_block(rp.add((b + 2) * 16), mask_0f), xq2);
            let p3 = dpbusd_vex(zero, unpack_q4_0_block(rp.add((b + 3) * 16), mask_0f), xq3);
            let h01 = _mm256_hadd_epi32(p0, p1);
            let h23 = _mm256_hadd_epi32(p2, p3);
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let sums4 = _mm_sub_epi32(
                _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1)),
                bias4,
            );
            let w_sc4 = _mm_cvtph_ps(_mm_loadl_epi64(sp.add(2 * b) as *const __m128i));
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sums4), _mm_mul_ps(w_sc4, x_sc4), acc);
            b += 4;
        }
        let mut s = hsum128_ps(acc);
        while b < n_blocks {
            let x_sc = *xs_ptr.add(b);
            if x_sc != 0.0 {
                let xqv = _mm256_loadu_si256(xq_ptr.add(b * 32) as *const __m256i);
                let bias = (*xsum_ptr.add(b) << 3) as f32;
                let p = dpbusd_vex(zero, unpack_q4_0_block(rp.add(b * 16), mask_0f), xqv);
                let bits = u16::from_le_bytes([*sp.add(2 * b), *sp.add(2 * b + 1)]);
                s = (hsum256_ps(_mm256_cvtepi32_ps(p)) - bias).mul_add(f16_to_f32(bits) * x_sc, s);
            }
            b += 1;
        }
        *out_chunk.get_unchecked_mut(local_r) = s;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q6_k_chunk_avx2(
    w_data: &[u8],
    row_start: usize,
    row_stride: usize,
    in_dim: usize,
    n_super: usize,
    xq: &[i8],
    xs: &[f32],
    x_sum16: &[i32],
    out_chunk: &mut [f32],
) {
    let ones_16 = _mm256_set1_epi16(1);
    let mask_0f = _mm_set1_epi8(0x0F);
    let mask_30 = _mm_set1_epi8(0x30);
    let off_qh = in_dim / 2;
    let off_sc = (3 * in_dim) / 4;
    let off_d = (13 * in_dim) / 16;
    let xq_ptr = xq.as_ptr();
    let xs_ptr = xs.as_ptr();
    let xsum_ptr = x_sum16.as_ptr();
    let base_ptr = w_data.as_ptr();
    let n_rows = out_chunk.len();

    let mut local_r = 0usize;
    while local_r + 2 <= n_rows {
        let rp0 = base_ptr.add((row_start + local_r) * row_stride);
        let rp1 = base_ptr.add((row_start + local_r + 1) * row_stride);
        let qh0 = rp0.add(off_qh);
        let qh1 = rp1.add(off_qh);
        let sc0_p = rp0.add(off_sc);
        let sc1_p = rp1.add(off_sc);
        let d0_p = rp0.add(off_d);
        let d1_p = rp1.add(off_d);
        _mm_prefetch(sc0_p as *const i8, _MM_HINT_T0);
        _mm_prefetch(sc1_p as *const i8, _MM_HINT_T0);

        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        for su in 0..n_super {
            if su + 1 < n_super {
                _mm_prefetch(rp0.add((su + 1) * 128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(rp1.add((su + 1) * 128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qh0.add((su + 1) * 64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qh1.add((su + 1) * 64) as *const i8, _MM_HINT_T0);
            }
            let d0 = f16_to_f32(u16::from_le_bytes([*d0_p.add(2 * su), *d0_p.add(2 * su + 1)]));
            let d1 = f16_to_f32(u16::from_le_bytes([*d1_p.add(2 * su), *d1_p.add(2 * su + 1)]));
            let mut su0 = 0.0f32;
            let mut su1 = 0.0f32;
            for blk in 0..8 {
                let b32 = su * 8 + blk;
                let x_sc = *xs_ptr.add(b32);
                if x_sc == 0.0 {
                    continue;
                }
                let sb0 = su * 16 + blk * 2;
                let xqv = _mm256_loadu_si256(xq_ptr.add(b32 * 32) as *const __m256i);
                let b_lo = *xsum_ptr.add(sb0) << 5;
                let b_hi = *xsum_ptr.add(sb0 + 1) << 5;

                let p0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(unpack_q6_k_block(rp0.add(b32 * 16), qh0.add(b32 * 8), mask_0f, mask_30), xqv),
                    ones_16,
                );
                let h0 = _mm_hadd_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
                let h0 = _mm_hadd_epi32(h0, h0);
                let dot0_lo = _mm_cvtsi128_si32(h0) - b_lo;
                let dot0_hi = _mm_extract_epi32(h0, 1) - b_hi;
                let blk0 = dot0_lo * (*sc0_p.add(sb0) as i8 as i32) + dot0_hi * (*sc0_p.add(sb0 + 1) as i8 as i32);
                su0 = (blk0 as f32).mul_add(x_sc, su0);

                let p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(unpack_q6_k_block(rp1.add(b32 * 16), qh1.add(b32 * 8), mask_0f, mask_30), xqv),
                    ones_16,
                );
                let h1 = _mm_hadd_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
                let h1 = _mm_hadd_epi32(h1, h1);
                let dot1_lo = _mm_cvtsi128_si32(h1) - b_lo;
                let dot1_hi = _mm_extract_epi32(h1, 1) - b_hi;
                let blk1 = dot1_lo * (*sc1_p.add(sb0) as i8 as i32) + dot1_hi * (*sc1_p.add(sb0 + 1) as i8 as i32);
                su1 = (blk1 as f32).mul_add(x_sc, su1);
            }
            sum0 = su0.mul_add(d0, sum0);
            sum1 = su1.mul_add(d1, sum1);
        }
        *out_chunk.get_unchecked_mut(local_r) = sum0;
        *out_chunk.get_unchecked_mut(local_r + 1) = sum1;
        local_r += 2;
    }

    if local_r < n_rows {
        let rp = base_ptr.add((row_start + local_r) * row_stride);
        let qh = rp.add(off_qh);
        let sc_p = rp.add(off_sc);
        let d_p = rp.add(off_d);
        let mut sum = 0.0f32;
        for su in 0..n_super {
            let d = f16_to_f32(u16::from_le_bytes([*d_p.add(2 * su), *d_p.add(2 * su + 1)]));
            if d == 0.0 {
                continue;
            }
            let mut su_s = 0.0f32;
            for blk in 0..8 {
                let b32 = su * 8 + blk;
                let x_sc = *xs_ptr.add(b32);
                if x_sc == 0.0 {
                    continue;
                }
                let sb0 = su * 16 + blk * 2;
                let xqv = _mm256_loadu_si256(xq_ptr.add(b32 * 32) as *const __m256i);
                let p = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(unpack_q6_k_block(rp.add(b32 * 16), qh.add(b32 * 8), mask_0f, mask_30), xqv),
                    ones_16,
                );
                let h = _mm_hadd_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                let h = _mm_hadd_epi32(h, h);
                let dot_lo = _mm_cvtsi128_si32(h) - (*xsum_ptr.add(sb0) << 5);
                let dot_hi = _mm_extract_epi32(h, 1) - (*xsum_ptr.add(sb0 + 1) << 5);
                let blk_v = dot_lo * (*sc_p.add(sb0) as i8 as i32) + dot_hi * (*sc_p.add(sb0 + 1) as i8 as i32);
                su_s = (blk_v as f32).mul_add(x_sc, su_s);
            }
            sum = su_s.mul_add(d, sum);
        }
        *out_chunk.get_unchecked_mut(local_r) = sum;
    }
}
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn gemv_q6_k_chunk_avxvnni(
    w_data: &[u8],
    row_start: usize,
    row_stride: usize,
    in_dim: usize,
    n_super: usize,
    xq: &[i8],
    xs: &[f32],
    x_sum16: &[i32],
    out_chunk: &mut [f32],
) {
    let zero = _mm256_setzero_si256();
    let mask_0f = _mm_set1_epi8(0x0F);
    let mask_30 = _mm_set1_epi8(0x30);
    let off_qh = in_dim / 2;
    let off_sc = (3 * in_dim) / 4;
    let off_d = (13 * in_dim) / 16;
    let xq_ptr = xq.as_ptr();
    let xs_ptr = xs.as_ptr();
    let xsum_ptr = x_sum16.as_ptr();
    let base_ptr = w_data.as_ptr();
    let n_rows = out_chunk.len();

    let mut local_r = 0usize;
    while local_r + 2 <= n_rows {
        let rp0 = base_ptr.add((row_start + local_r) * row_stride);
        let rp1 = base_ptr.add((row_start + local_r + 1) * row_stride);
        let qh0 = rp0.add(off_qh);
        let qh1 = rp1.add(off_qh);
        let sc0_p = rp0.add(off_sc);
        let sc1_p = rp1.add(off_sc);
        let d0_p = rp0.add(off_d);
        let d1_p = rp1.add(off_d);
        _mm_prefetch(sc0_p as *const i8, _MM_HINT_T0);
        _mm_prefetch(sc1_p as *const i8, _MM_HINT_T0);

        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        for su in 0..n_super {
            if su + 1 < n_super {
                _mm_prefetch(rp0.add((su + 1) * 128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(rp1.add((su + 1) * 128) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qh0.add((su + 1) * 64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(qh1.add((su + 1) * 64) as *const i8, _MM_HINT_T0);
            }
            let d0 = f16_to_f32(u16::from_le_bytes([*d0_p.add(2 * su), *d0_p.add(2 * su + 1)]));
            let d1 = f16_to_f32(u16::from_le_bytes([*d1_p.add(2 * su), *d1_p.add(2 * su + 1)]));
            let mut su0 = 0.0f32;
            let mut su1 = 0.0f32;
            for blk in 0..8 {
                let b32 = su * 8 + blk;
                let x_sc = *xs_ptr.add(b32);
                if x_sc == 0.0 {
                    continue;
                }
                let sb0 = su * 16 + blk * 2;
                let xqv = _mm256_loadu_si256(xq_ptr.add(b32 * 32) as *const __m256i);
                let b_lo = *xsum_ptr.add(sb0) << 5;
                let b_hi = *xsum_ptr.add(sb0 + 1) << 5;

                let p0 = dpbusd_vex(zero, unpack_q6_k_block(rp0.add(b32 * 16), qh0.add(b32 * 8), mask_0f, mask_30), xqv);
                let h0 = _mm_hadd_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
                let h0 = _mm_hadd_epi32(h0, h0);
                let dot0_lo = _mm_cvtsi128_si32(h0) - b_lo;
                let dot0_hi = _mm_extract_epi32(h0, 1) - b_hi;
                let blk0 = dot0_lo * (*sc0_p.add(sb0) as i8 as i32) + dot0_hi * (*sc0_p.add(sb0 + 1) as i8 as i32);
                su0 = (blk0 as f32).mul_add(x_sc, su0);

                let p1 = dpbusd_vex(zero, unpack_q6_k_block(rp1.add(b32 * 16), qh1.add(b32 * 8), mask_0f, mask_30), xqv);
                let h1 = _mm_hadd_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
                let h1 = _mm_hadd_epi32(h1, h1);
                let dot1_lo = _mm_cvtsi128_si32(h1) - b_lo;
                let dot1_hi = _mm_extract_epi32(h1, 1) - b_hi;
                let blk1 = dot1_lo * (*sc1_p.add(sb0) as i8 as i32) + dot1_hi * (*sc1_p.add(sb0 + 1) as i8 as i32);
                su1 = (blk1 as f32).mul_add(x_sc, su1);
            }
            sum0 = su0.mul_add(d0, sum0);
            sum1 = su1.mul_add(d1, sum1);
        }
        *out_chunk.get_unchecked_mut(local_r) = sum0;
        *out_chunk.get_unchecked_mut(local_r + 1) = sum1;
        local_r += 2;
    }

    if local_r < n_rows {
        let rp = base_ptr.add((row_start + local_r) * row_stride);
        let qh = rp.add(off_qh);
        let sc_p = rp.add(off_sc);
        let d_p = rp.add(off_d);
        let mut sum = 0.0f32;
        for su in 0..n_super {
            let d = f16_to_f32(u16::from_le_bytes([*d_p.add(2 * su), *d_p.add(2 * su + 1)]));
            if d == 0.0 {
                continue;
            }
            let mut su_s = 0.0f32;
            for blk in 0..8 {
                let b32 = su * 8 + blk;
                let x_sc = *xs_ptr.add(b32);
                if x_sc == 0.0 {
                    continue;
                }
                let sb0 = su * 16 + blk * 2;
                let xqv = _mm256_loadu_si256(xq_ptr.add(b32 * 32) as *const __m256i);
                let p = dpbusd_vex(zero, unpack_q6_k_block(rp.add(b32 * 16), qh.add(b32 * 8), mask_0f, mask_30), xqv);
                let h = _mm_hadd_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                let h = _mm_hadd_epi32(h, h);
                let dot_lo = _mm_cvtsi128_si32(h) - (*xsum_ptr.add(sb0) << 5);
                let dot_hi = _mm_extract_epi32(h, 1) - (*xsum_ptr.add(sb0 + 1) << 5);
                let blk_v = dot_lo * (*sc_p.add(sb0) as i8 as i32) + dot_hi * (*sc_p.add(sb0 + 1) as i8 as i32);
                su_s = (blk_v as f32).mul_add(x_sc, su_s);
            }
            sum = su_s.mul_add(d, sum);
        }
        *out_chunk.get_unchecked_mut(local_r) = sum;
    }
}

// ==============================================================================
// Batched WK4 prefill kernels using VEX-encoded AVX-VNNI (`dpbusd_vex`)
// ==============================================================================

#[derive(Clone, Copy)]
struct SyncOutPtr(*mut f32);
// SAFETY: Callers partition output rows into strictly disjoint 32-row tile stripes (`t0..t1`)
// across Rayon workers; each worker writes only `[t*32 .. min(out_dim, t*32+32)]`.
unsafe impl Send for SyncOutPtr {}
unsafe impl Sync for SyncOutPtr {}

#[repr(align(32))]
struct AlignedWK4([__m256i; 256]); // [kb 0..64][q 0..4]: each YMM = 8 rows x 4 consecutive K-bytes

/// Vectorized AVX2 per-row, per-g=256 symmetric INT8 quantizer with exact `sum_a` and NaN/Inf rejection.
#[target_feature(enable = "avx2")]
unsafe fn quantize_batch_q8_g256_avx2(
    xs: &[&[f32]],
    k: usize,
    n_groups: usize,
    out_a: &mut [i8],
    out_s: &mut [f32],
    out_sum: &mut [i32],
) -> Result<(), KernelError> {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let inf_vec = _mm256_set1_ps(f32::INFINITY);
    let v_min = _mm256_set1_ps(-127.0);
    let v_max = _mm256_set1_ps(127.0);

    for (mi, x) in xs.iter().enumerate() {
        let xp = x.as_ptr();
        let qp_row = out_a.as_mut_ptr().add(mi * k);
        for g in 0..n_groups {
            let gp = xp.add(g * 256);
            let mut max_v = _mm256_setzero_ps();
            let mut all_ok = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for i in (0..256).step_by(32) {
                let v0 = _mm256_loadu_ps(gp.add(i));
                let v1 = _mm256_loadu_ps(gp.add(i + 8));
                let v2 = _mm256_loadu_ps(gp.add(i + 16));
                let v3 = _mm256_loadu_ps(gp.add(i + 24));
                let a0 = _mm256_and_ps(v0, abs_mask);
                let a1 = _mm256_and_ps(v1, abs_mask);
                let a2 = _mm256_and_ps(v2, abs_mask);
                let a3 = _mm256_and_ps(v3, abs_mask);
                let ok0 = _mm256_cmp_ps(a0, inf_vec, _CMP_LT_OQ);
                let ok1 = _mm256_cmp_ps(a1, inf_vec, _CMP_LT_OQ);
                let ok2 = _mm256_cmp_ps(a2, inf_vec, _CMP_LT_OQ);
                let ok3 = _mm256_cmp_ps(a3, inf_vec, _CMP_LT_OQ);
                all_ok = _mm256_and_ps(all_ok, _mm256_and_ps(_mm256_and_ps(ok0, ok1), _mm256_and_ps(ok2, ok3)));
                max_v = _mm256_max_ps(max_v, _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3)));
            }
            if _mm256_movemask_ps(all_ok) != 0xFF {
                return Err(KernelError::NonFiniteInput);
            }
            let hi = _mm256_extractf128_ps(max_v, 1);
            let lo = _mm256_castps256_ps128(max_v);
            let m4 = _mm_max_ps(lo, hi);
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehdup_ps(m2)));
            let qp = qp_row.add(g * 256);
            let idx = mi * n_groups + g;
            if amax < 1e-30 {
                std::ptr::write_bytes(qp, 0, 256);
                *out_s.get_unchecked_mut(idx) = 0.0;
                *out_sum.get_unchecked_mut(idx) = 0;
                continue;
            }
            let scale = amax / 127.0;
            let inv_v = _mm256_set1_ps(127.0 / amax);
            let mut sum_v = _mm256_setzero_si256();
            for i in (0..256).step_by(32) {
                let q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(gp.add(i)), inv_v), v_min), v_max));
                let q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(gp.add(i + 8)), inv_v), v_min), v_max));
                let q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(gp.add(i + 16)), inv_v), v_min), v_max));
                let q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(gp.add(i + 24)), inv_v), v_min), v_max));
                sum_v = _mm256_add_epi32(sum_v, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
                let p16_0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
                let p16_1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
                let p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p16_0, p16_1), 0xD8);
                _mm256_storeu_si256(qp.add(i) as *mut __m256i, p8);
            }
            let s128 = _mm_add_epi32(_mm256_castsi256_si128(sum_v), _mm256_extracti128_si256(sum_v, 1));
            let s128 = _mm_hadd_epi32(s128, s128);
            let s128 = _mm_hadd_epi32(s128, s128);
            *out_s.get_unchecked_mut(idx) = scale;
            *out_sum.get_unchecked_mut(idx) = _mm_cvtsi128_si32(s128);
        }
    }
    Ok(())
}

/// In-register transpose 4 K-bytes across 32 rows into 4 aligned YMMs (each lane = 4 consecutive K u8s for 1 row).
/// Lane order: q0=[r0..3, r16..19], q1=[r4..7, r20..23], q2=[r8..11, r24..27], q3=[r12..15, r28..31].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_wk4_4b(dst: *mut __m256i, kb: usize, u0: __m256i, u1: __m256i, u2: __m256i, u3: __m256i) {
    let u01_lo = _mm256_unpacklo_epi8(u0, u1);
    let u01_hi = _mm256_unpackhi_epi8(u0, u1);
    let u23_lo = _mm256_unpacklo_epi8(u2, u3);
    let u23_hi = _mm256_unpackhi_epi8(u2, u3);
    let p = dst.add(kb * 4);
    _mm256_store_si256(p, _mm256_unpacklo_epi16(u01_lo, u23_lo));
    _mm256_store_si256(p.add(1), _mm256_unpackhi_epi16(u01_lo, u23_lo));
    _mm256_store_si256(p.add(2), _mm256_unpacklo_epi16(u01_hi, u23_hi));
    _mm256_store_si256(p.add(3), _mm256_unpackhi_epi16(u01_hi, u23_hi));
}

/// Unpack one Arm 10 `g=256` tile-group (`[64B][32 rows]`) into `8 KB` aligned `WK4` (`{0,7,13,20}`, zero scatter).
#[target_feature(enable = "avx2")]
unsafe fn unpack_arm10_g256_tile_wk4_avx2(tile_w_grp: *const u8, out: &mut AlignedWK4) {
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ));
    let mask_03 = _mm256_set1_epi8(0x03);
    let dst = out.0.as_mut_ptr();
    for kb in 0..64 {
        let b = _mm256_loadu_si256(tile_w_grp.add(kb * 32) as *const __m256i);
        let u0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask_03));
        let u1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 2), mask_03));
        let u2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 4), mask_03));
        let u3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(b, 6), mask_03));
        store_wk4_4b(dst, kb, u0, u1, u2, u3);
    }
}

/// Unpack one Arm 7 `m=8` `g=256` tile-group into `8 KB` aligned `WK4` (pos `[3,16,22,32]`, neg `[29,16,10,0]`).
#[target_feature(enable = "avx2")]
unsafe fn unpack_arm7_m8_g256_tile_wk4_avx2(
    tile_w_grp: *const u8,
    tile_p_grp: *const u8,
    out: &mut AlignedWK4,
) {
    let lut_pos = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        3, 16, 22, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ));
    let lut_neg = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        29, 16, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ));
    let mask_03 = _mm256_set1_epi8(0x03);
    let zero = _mm256_setzero_si256();
    let byte_sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit_sel = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
        1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
    );
    let dst = out.0.as_mut_ptr();
    for kg in 0..32 {
        let po = kg * 4;
        let pol = u32::from_le_bytes([
            *tile_p_grp.add(po),
            *tile_p_grp.add(po + 1),
            *tile_p_grp.add(po + 2),
            *tile_p_grp.add(po + 3),
        ]);
        let pol_b = _mm256_shuffle_epi8(_mm256_set1_epi32(pol as i32), byte_sel);
        let is_pos = _mm256_cmpeq_epi8(_mm256_and_si256(pol_b, bit_sel), zero);
        for sub in 0..2 {
            let kb = kg * 2 + sub;
            let b = _mm256_loadu_si256(tile_w_grp.add(kb * 32) as *const __m256i);
            let c0 = _mm256_and_si256(b, mask_03);
            let c1 = _mm256_and_si256(_mm256_srli_epi16(b, 2), mask_03);
            let c2 = _mm256_and_si256(_mm256_srli_epi16(b, 4), mask_03);
            let c3 = _mm256_and_si256(_mm256_srli_epi16(b, 6), mask_03);
            let u0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_neg, c0), _mm256_shuffle_epi8(lut_pos, c0), is_pos);
            let u1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_neg, c1), _mm256_shuffle_epi8(lut_pos, c1), is_pos);
            let u2 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_neg, c2), _mm256_shuffle_epi8(lut_pos, c2), is_pos);
            let u3 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_neg, c3), _mm256_shuffle_epi8(lut_pos, c3), is_pos);
            store_wk4_4b(dst, kb, u0, u1, u2, u3);
        }
    }
}

/// Load tile FP16 scales into `WK4` lane order (`q0=[r0..3,r16..19]`, `q1=[r4..7,r20..23]`, `q2=[r8..11,r24..27]`, `q3=[r12..15,r28..31]`).
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn load_sw_wk4(sp: *const u8, grid_scale: __m256) -> [__m256; 4] {
    let s01 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sp as *const __m128i)), grid_scale);
    let s23 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sp.add(16) as *const __m128i)), grid_scale);
    let s45 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sp.add(32) as *const __m128i)), grid_scale);
    let s67 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sp.add(48) as *const __m128i)), grid_scale);
    [
        _mm256_permute2f128_ps(s01, s45, 0x20),
        _mm256_permute2f128_ps(s01, s45, 0x31),
        _mm256_permute2f128_ps(s23, s67, 0x20),
        _mm256_permute2f128_ps(s23, s67, 0x31),
    ]
}

/// Store `WK4` lane-ordered FP32 tile accumulators back into row-major `out_ptr[row_start .. row_start + valid_rows]`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_acc_wk4_to_rowmajor(acc_q: &[__m256; 4], out_ptr: *mut f32, row_start: usize, valid_rows: usize) {
    let v01 = _mm256_permute2f128_ps(acc_q[0], acc_q[1], 0x20); // rows 0..7
    let v23 = _mm256_permute2f128_ps(acc_q[2], acc_q[3], 0x20); // rows 8..15
    let v45 = _mm256_permute2f128_ps(acc_q[0], acc_q[1], 0x31); // rows 16..23
    let v67 = _mm256_permute2f128_ps(acc_q[2], acc_q[3], 0x31); // rows 24..31
    if valid_rows == 32 {
        let p = out_ptr.add(row_start);
        _mm256_storeu_ps(p, v01);
        _mm256_storeu_ps(p.add(8), v23);
        _mm256_storeu_ps(p.add(16), v45);
        _mm256_storeu_ps(p.add(24), v67);
    } else {
        let mut tmp = [0.0f32; 32];
        _mm256_storeu_ps(tmp.as_mut_ptr(), v01);
        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), v23);
        _mm256_storeu_ps(tmp.as_mut_ptr().add(16), v45);
        _mm256_storeu_ps(tmp.as_mut_ptr().add(24), v67);
        std::ptr::copy_nonoverlapping(tmp.as_ptr(), out_ptr.add(row_start), valid_rows);
    }
}

/// Horizontal-add-free, spill-free 4-token x 16-row `dpbusd_vex` micro-kernel (8 rows x 4 K-MACs per instruction).
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn gemm_wk4_i8_tile_g256_avxvnni(
    wk4: &AlignedWK4,
    sw_q: &[__m256; 4],
    m: usize,
    k_dim: usize,
    g: usize,
    n_groups: usize,
    bias_shift: i32,
    a_i8: *const i8,
    a_s: *const f32,
    a_sum: *const i32,
    tile_acc: &mut [[__m256; 4]; 32],
) {
    let wp = wk4.0.as_ptr();
    let mut m0 = 0usize;
    while m0 + 4 <= m {
        let a0 = a_i8.add(m0 * k_dim + g * 256) as *const i32;
        let a1 = a_i8.add((m0 + 1) * k_dim + g * 256) as *const i32;
        let a2 = a_i8.add((m0 + 2) * k_dim + g * 256) as *const i32;
        let a3 = a_i8.add((m0 + 3) * k_dim + g * 256) as *const i32;
        let b0 = _mm256_set1_epi32(bias_shift * *a_sum.add(m0 * n_groups + g));
        let b1 = _mm256_set1_epi32(bias_shift * *a_sum.add((m0 + 1) * n_groups + g));
        let b2 = _mm256_set1_epi32(bias_shift * *a_sum.add((m0 + 2) * n_groups + g));
        let b3 = _mm256_set1_epi32(bias_shift * *a_sum.add((m0 + 3) * n_groups + g));
        let s0 = _mm256_set1_ps(*a_s.add(m0 * n_groups + g));
        let s1 = _mm256_set1_ps(*a_s.add((m0 + 1) * n_groups + g));
        let s2 = _mm256_set1_ps(*a_s.add((m0 + 2) * n_groups + g));
        let s3 = _mm256_set1_ps(*a_s.add((m0 + 3) * n_groups + g));

        for q_half in 0..2 {
            let qo = q_half * 2;
            let mut c00 = _mm256_setzero_si256();
            let mut c01 = _mm256_setzero_si256();
            let mut c02 = _mm256_setzero_si256();
            let mut c03 = _mm256_setzero_si256();
            let mut c10 = _mm256_setzero_si256();
            let mut c11 = _mm256_setzero_si256();
            let mut c12 = _mm256_setzero_si256();
            let mut c13 = _mm256_setzero_si256();

            for kb in 0..64 {
                let w0 = _mm256_load_si256(wp.add(kb * 4 + qo));
                let w1 = _mm256_load_si256(wp.add(kb * 4 + qo + 1));
                let x0 = _mm256_set1_epi32(std::ptr::read_unaligned(a0.add(kb)));
                let x1 = _mm256_set1_epi32(std::ptr::read_unaligned(a1.add(kb)));
                let x2 = _mm256_set1_epi32(std::ptr::read_unaligned(a2.add(kb)));
                let x3 = _mm256_set1_epi32(std::ptr::read_unaligned(a3.add(kb)));
                c00 = dpbusd_vex(c00, w0, x0);
                c01 = dpbusd_vex(c01, w0, x1);
                c02 = dpbusd_vex(c02, w0, x2);
                c03 = dpbusd_vex(c03, w0, x3);
                c10 = dpbusd_vex(c10, w1, x0);
                c11 = dpbusd_vex(c11, w1, x1);
                c12 = dpbusd_vex(c12, w1, x2);
                c13 = dpbusd_vex(c13, w1, x3);
            }

            let sw0 = sw_q[qo];
            let sw1 = sw_q[qo + 1];
            tile_acc[m0][qo] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c00, b0)), _mm256_mul_ps(sw0, s0), tile_acc[m0][qo]);
            tile_acc[m0 + 1][qo] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c01, b1)), _mm256_mul_ps(sw0, s1), tile_acc[m0 + 1][qo]);
            tile_acc[m0 + 2][qo] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c02, b2)), _mm256_mul_ps(sw0, s2), tile_acc[m0 + 2][qo]);
            tile_acc[m0 + 3][qo] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c03, b3)), _mm256_mul_ps(sw0, s3), tile_acc[m0 + 3][qo]);
            tile_acc[m0][qo + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c10, b0)), _mm256_mul_ps(sw1, s0), tile_acc[m0][qo + 1]);
            tile_acc[m0 + 1][qo + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c11, b1)), _mm256_mul_ps(sw1, s1), tile_acc[m0 + 1][qo + 1]);
            tile_acc[m0 + 2][qo + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c12, b2)), _mm256_mul_ps(sw1, s2), tile_acc[m0 + 2][qo + 1]);
            tile_acc[m0 + 3][qo + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c13, b3)), _mm256_mul_ps(sw1, s3), tile_acc[m0 + 3][qo + 1]);
        }
        m0 += 4;
    }

    for mi in m0..m {
        let sa = *a_s.add(mi * n_groups + g);
        if sa == 0.0 {
            continue;
        }
        let a_ptr = a_i8.add(mi * k_dim + g * 256) as *const i32;
        let bv = _mm256_set1_epi32(bias_shift * *a_sum.add(mi * n_groups + g));
        let sv = _mm256_set1_ps(sa);
        let mut c0 = _mm256_setzero_si256();
        let mut c1 = _mm256_setzero_si256();
        let mut c2 = _mm256_setzero_si256();
        let mut c3 = _mm256_setzero_si256();
        for kb in 0..64 {
            let x = _mm256_set1_epi32(std::ptr::read_unaligned(a_ptr.add(kb)));
            let p = wp.add(kb * 4);
            c0 = dpbusd_vex(c0, _mm256_load_si256(p), x);
            c1 = dpbusd_vex(c1, _mm256_load_si256(p.add(1)), x);
            c2 = dpbusd_vex(c2, _mm256_load_si256(p.add(2)), x);
            c3 = dpbusd_vex(c3, _mm256_load_si256(p.add(3)), x);
        }
        tile_acc[mi][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c0, bv)), _mm256_mul_ps(sw_q[0], sv), tile_acc[mi][0]);
        tile_acc[mi][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c1, bv)), _mm256_mul_ps(sw_q[1], sv), tile_acc[mi][1]);
        tile_acc[mi][2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c2, bv)), _mm256_mul_ps(sw_q[2], sv), tile_acc[mi][2]);
        tile_acc[mi][3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c3, bv)), _mm256_mul_ps(sw_q[3], sv), tile_acc[mi][3]);
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn gemm_q2_arm10_g256_batch_stripe_avxvnni(
    w: &Q2Arm10G256View<'_>,
    m: usize,
    t0: usize,
    t1: usize,
    a_i8: &[i8],
    a_s: &[f32],
    a_sum: &[i32],
    out_ptrs: &[SyncOutPtr],
) {
    let mut wk4 = AlignedWK4([_mm256_setzero_si256(); 256]);
    let grid_scale = _mm256_set1_ps(0.1f32);
    for t in t0..t1 {
        let row_start = t * 32;
        let valid_rows = (w.out_dim - row_start).min(32);
        let mut tile_acc = [[_mm256_setzero_ps(); 4]; 32];
        for g in 0..w.n_groups {
            let wp = w.weights.as_ptr().add((t * w.k_bytes + g * 64) * 32);
            unpack_arm10_g256_tile_wk4_avx2(wp, &mut wk4);
            let sp = w.scales_f16_bytes.as_ptr().add((t * w.n_groups + g) * 64);
            let sw_q = load_sw_wk4(sp, grid_scale);
            gemm_wk4_i8_tile_g256_avxvnni(
                &wk4,
                &sw_q,
                m,
                w.in_dim,
                g,
                w.n_groups,
                10,
                a_i8.as_ptr(),
                a_s.as_ptr(),
                a_sum.as_ptr(),
                &mut tile_acc,
            );
        }
        for mi in 0..m {
            store_acc_wk4_to_rowmajor(&tile_acc[mi], out_ptrs[mi].0, row_start, valid_rows);
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn gemm_q2_arm7_m8_g256_batch_stripe_avxvnni(
    w: &Q2Arm7M8G256View<'_>,
    m: usize,
    t0: usize,
    t1: usize,
    a_i8: &[i8],
    a_s: &[f32],
    a_sum: &[i32],
    out_ptrs: &[SyncOutPtr],
) {
    let mut wk4 = AlignedWK4([_mm256_setzero_si256(); 256]);
    let grid_scale = _mm256_set1_ps(0.0625f32);
    for t in t0..t1 {
        let row_start = t * 32;
        let valid_rows = (w.out_dim - row_start).min(32);
        let mut tile_acc = [[_mm256_setzero_ps(); 4]; 32];
        for g in 0..w.n_groups {
            let wp = w.weights.as_ptr().add((t * w.k_bytes + g * 64) * 32);
            let pp = w.polarity_u32_bytes.as_ptr().add((t * w.k_groups + g * 32) * 4);
            unpack_arm7_m8_g256_tile_wk4_avx2(wp, pp, &mut wk4);
            let sp = w.scales_f16_bytes.as_ptr().add((t * w.n_groups + g) * 64);
            let sw_q = load_sw_wk4(sp, grid_scale);
            gemm_wk4_i8_tile_g256_avxvnni(
                &wk4,
                &sw_q,
                m,
                w.in_dim,
                g,
                w.n_groups,
                16,
                a_i8.as_ptr(),
                a_s.as_ptr(),
                a_sum.as_ptr(),
                &mut tile_acc,
            );
        }
        for mi in 0..m {
            store_acc_wk4_to_rowmajor(&tile_acc[mi], out_ptrs[mi].0, row_start, valid_rows);
        }
    }
}
