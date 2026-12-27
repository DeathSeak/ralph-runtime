//! `ralph_engine` — Hardware-native 2.00-bit inference kernels & `.ralph` v1 runtime.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::unnecessary_map_or
)]

pub mod format;
pub mod kernels;
pub mod kv_cache;
pub mod model;
pub mod runtime;
pub mod server;
pub mod tokenizer;
pub mod unicode_letters;

use std::cell::RefCell;
use std::ffi::c_char;
use std::mem::align_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;
use std::sync::{Mutex, TryLockError};

use crate::format::{
    Q2Arm10SparseRowView, Q2Arm10View, Q2Arm7M8View, Q8_0View, RalphFile, RalphOpenOptions,
    VerifyMode,
};
use crate::kernels::{select_backend, Arm10Grid, KernelError, KernelWorkspace, LutBuf};
use crate::kv_cache::RalphKvCache;
use crate::model::{ModelWorkspace, RalphModel, RuntimeError};
use crate::runtime::{build_pinned_pool, physical_core_count};
use crate::tokenizer::RalphTokenizer;

thread_local! {
    static FFI_WS: RefCell<KernelWorkspace> = RefCell::new(KernelWorkspace::new(4096));
    static FFI_T4_LUTS: RefCell<[LutBuf<Arm10Grid>; 4]> = RefCell::new([
        LutBuf::new(1024),
        LutBuf::new(1024),
        LutBuf::new(1024),
        LutBuf::new(1024),
    ]);
}

fn map_kernel_err(e: KernelError) -> i32 {
    match e {
        KernelError::InvalidDim | KernelError::UnsupportedHadamardDim => -1,
        KernelError::BufferTooSmall => -2,
        KernelError::InvalidEps => -3,
        KernelError::NonFiniteInput => -4,
        KernelError::InvalidView => -7,
    }
}

/// Validate raw FFI pointer alignment, non-null, `len * size_of::<T>() <= isize::MAX`, and non-wrapping address.
fn validate_ptr_range<T>(ptr: *const T, len: usize) -> Result<(usize, usize), i32> {
    if ptr.is_null() || len == 0 {
        return Err(-1);
    }
    if (ptr as usize) % std::mem::align_of::<T>() != 0 {
        return Err(-5);
    }
    let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or(-5)?;
    if bytes > isize::MAX as usize {
        return Err(-5);
    }
    let start = ptr as usize;
    let end = start.checked_add(bytes).ok_or(-5)?;
    Ok((start, end))
}

fn ranges_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

// ==============================================================================
// C-ABI kernel parity & validation hooks
// ==============================================================================

#[no_mangle]
pub extern "C" fn ralph_m1_backend_name() -> *const c_char {
    select_backend().c_name().as_ptr()
}

/// Validate a `.ralph` v1 file on disk via `RalphFile::open` (Strict SHA-256 + metadata + finite scales).
/// Returns `0` on valid file, negative error code on failure.
/// # Safety
/// `path_utf8` must point to `path_len` readable UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ralph_m1_validate_ralph_file(path_utf8: *const u8, path_len: usize) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if validate_ptr_range(path_utf8, path_len).is_err() {
            return -1;
        }
        let bytes = slice::from_raw_parts(path_utf8, path_len);
        let Ok(s) = std::str::from_utf8(bytes) else {
            return -2;
        };
        match RalphFile::open(Path::new(s)) {
            Ok(_) => 0,
            Err(_) => -10,
        }
    }))
    .unwrap_or(-99)
}

/// # Safety
/// `x` and `rad` must point to valid, disjoint, 4B-aligned arrays of length `n`.
#[no_mangle]
pub unsafe extern "C" fn ralph_m1_fwht(x: *mut f32, rad: *const f32, n: usize) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Ok(rx) = validate_ptr_range(x as *const f32, n) else {
            return -5;
        };
        let Ok(rr) = validate_ptr_range(rad, n) else {
            return -5;
        };
        if ranges_overlap(rx, rr) {
            return -6;
        }
        let xs = slice::from_raw_parts_mut(x, n);
        let rs = slice::from_raw_parts(rad, n);
        FFI_WS.with(|cell| {
            let mut ws = cell.borrow_mut();
            match select_backend().fwht_inplace(xs, rs, &mut ws) {
                Ok(()) => 0,
                Err(e) => map_kernel_err(e),
            }
        })
    }))
    .unwrap_or(-99)
}

/// # Safety
/// All pointers must be valid, properly aligned, and `out` must not alias `x` or `payload`.
#[no_mangle]
pub unsafe extern "C" fn ralph_m1_gemv_q2_arm10(
    payload: *const u8,
    payload_len: usize,
    out_dim: usize,
    in_dim: usize,
    x: *const f32,
    out: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Ok(rp) = validate_ptr_range(payload, payload_len) else {
            return -5;
        };
        let Ok(rx) = validate_ptr_range(x, in_dim) else {
            return -5;
        };
        let Ok(ro) = validate_ptr_range(out as *const f32, out_dim) else {
            return -5;
        };
        if ranges_overlap(ro, rx) || ranges_overlap(ro, rp) {
            return -6;
        }
        let raw = slice::from_raw_parts(payload, payload_len);
        let Ok(view) = Q2Arm10View::from_raw(raw, out_dim, in_dim, true) else {
            return -3;
        };
        let xs = slice::from_raw_parts(x, in_dim);
        let outs = slice::from_raw_parts_mut(out, out_dim);
        let backend = select_backend();
        FFI_WS.with(|cell| {
            let mut ws = cell.borrow_mut();
            if let Err(e) = backend.build_lut_arm10(xs, &mut ws.lut_a10) {
                return map_kernel_err(e);
            }
            match backend.gemv_q2_arm10(&view, &ws.lut_a10, outs) {
                Ok(()) => 0,
                Err(e) => map_kernel_err(e),
            }
        })
    }))
    .unwrap_or(-99)
}

/// # Safety
/// All pointers must be valid, properly aligned, and `out` must not alias `x` or `payload`.
#[no_mangle]
pub unsafe extern "C" fn ralph_m1_gemv_q2_arm7_m8(
    payload: *const u8,
    payload_len: usize,
    out_dim: usize,
    in_dim: usize,
    x: *const f32,
    out: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Ok(rp) = validate_ptr_range(payload, payload_len) else {
            return -5;
        };
        let Ok(rx) = validate_ptr_range(x, in_dim) else {
            return -5;
        };
        let Ok(ro) = validate_ptr_range(out as *const f32, out_dim) else {
            return -5;
        };
        if ranges_overlap(ro, rx) || ranges_overlap(ro, rp) {
            return -6;
        }
        let raw = slice::from_raw_parts(payload, payload_len);
        let Ok(view) = Q2Arm7M8View::from_raw(raw, out_dim, in_dim, true) else {
            return -3;
        };
        let xs = slice::from_raw_parts(x, in_dim);
        let outs = slice::from_raw_parts_mut(out, out_dim);
        let backend = select_backend();
        FFI_WS.with(|cell| {
            let mut ws = cell.borrow_mut();
            if let Err(e) = backend.build_lut_arm7(xs, &mut ws.lut_a7) {
                return map_kernel_err(e);
            }
            match backend.gemv_q2_arm7_m8(&view, &ws.lut_a7, outs) {
                Ok(()) => 0,
                Err(e) => map_kernel_err(e),
            }
        })
    }))
    .unwrap_or(-99)
}

/// # Safety
/// `x4` points to `4 * in_dim` floats; `out4` points to `4 * out_dim` floats (disjoint).
#[no_mangle]
pub unsafe extern "C" fn ralph_m1_gemm_q2_arm10_t4(
    payload: *const u8,
    payload_len: usize,
    out_dim: usize,
    in_dim: usize,
    x4: *const f32,
    out4: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(x4_len) = in_dim.checked_mul(4) else {
            return -5;
        };
        let Some(o4_len) = out_dim.checked_mul(4) else {
            return -5;
        };
        let Ok(rp) = validate_ptr_range(payload, payload_len) else {
            return -5;
        };
        let Ok(rx) = validate_ptr_range(x4, x4_len) else {
            return -5;
        };
        let Ok(ro) = validate_ptr_range(out4 as *const f32, o4_len) else {
            return -5;
        };
        if ranges_overlap(ro, rx) || ranges_overlap(ro, rp) {
            return -6;
        }
        let raw = slice::from_raw_parts(payload, payload_len);
        let Ok(view) = Q2Arm10View::from_raw(raw, out_dim, in_dim, true) else {
            return -3;
        };
        let x_all = slice::from_raw_parts(x4, x4_len);
        let out_all = slice::from_raw_parts_mut(out4, o4_len);
        let backend = select_backend();

        FFI_T4_LUTS.with(|lcell| {
            let mut luts = lcell.borrow_mut();
            for t in 0..4 {
                if let Err(e) = backend.build_lut_arm10(&x_all[t * in_dim..(t + 1) * in_dim], &mut luts[t]) {
                    return map_kernel_err(e);
                }
            }
            let (o0, rest) = out_all.split_at_mut(out_dim);
            let (o1, rest) = rest.split_at_mut(out_dim);
            let (o2, o3) = rest.split_at_mut(out_dim);
            let lrefs = [&luts[0], &luts[1], &luts[2], &luts[3]];
            let mut outs = [o0, o1, o2, o3];
            FFI_WS.with(|wcell| {
                let mut ws = wcell.borrow_mut();
                match backend.gemm_q2_arm10_t4(&view, lrefs, &mut outs, &mut ws) {
                    Ok(()) => 0,
                    Err(e) => map_kernel_err(e),
                }
            })
        })
    }))
    .unwrap_or(-99)
}

/// # Safety
/// All pointers must be valid, properly aligned, and `out_normed` must not alias any input buffer.
/// Returns active row count (>= 0) on success, or negative error code.
#[no_mangle]
pub unsafe extern "C" fn ralph_m1_ffn_sparse_reglu2(
    gate_payload: *const u8,
    gate_len: usize,
    up_payload: *const u8,
    up_len: usize,
    i_dim: usize,
    h_dim: usize,
    x_rot: *const f32,
    subln_w: *const f32,
    eps: f32,
    out_normed: *mut f32,
) -> i64 {
    catch_unwind(AssertUnwindSafe(|| {
        if !eps.is_finite() || eps <= 0.0 {
            return -3i64;
        }
        let Ok(rg) = validate_ptr_range(gate_payload, gate_len) else {
            return -5;
        };
        let Ok(ru) = validate_ptr_range(up_payload, up_len) else {
            return -5;
        };
        let Ok(rx) = validate_ptr_range(x_rot, h_dim) else {
            return -5;
        };
        let Ok(rs) = validate_ptr_range(subln_w, i_dim) else {
            return -5;
        };
        let Ok(ro) = validate_ptr_range(out_normed as *const f32, i_dim) else {
            return -5;
        };
        if ranges_overlap(ro, rx) || ranges_overlap(ro, rs) || ranges_overlap(ro, rg) || ranges_overlap(ro, ru) {
            return -6;
        }
        let g_raw = slice::from_raw_parts(gate_payload, gate_len);
        let u_raw = slice::from_raw_parts(up_payload, up_len);
        let Ok(wg) = Q2Arm10View::from_raw(g_raw, i_dim, h_dim, true) else {
            return -3;
        };
        let Ok(wu) = Q2Arm10SparseRowView::from_raw(u_raw, i_dim, h_dim, true) else {
            return -4;
        };
        let xs = slice::from_raw_parts(x_rot, h_dim);
        let sw = slice::from_raw_parts(subln_w, i_dim);
        let outs = slice::from_raw_parts_mut(out_normed, i_dim);
        let backend = select_backend();
        FFI_WS.with(|cell| {
            let mut ws = cell.borrow_mut();
            if let Err(e) = backend.build_lut_arm10(xs, &mut ws.lut_a10) {
                return map_kernel_err(e) as i64;
            }
            match backend.ffn_sparse_reglu2(&wg, &wu, xs, &ws.lut_a10, sw, eps, outs) {
                Ok(cnt) => cnt as i64,
                Err(e) => map_kernel_err(e) as i64,
            }
        })
    }))
    .unwrap_or(-99)
}

/// # Safety
/// All pointers must be valid, properly aligned, and `out` must not alias `x` or `payload`.
#[no_mangle]
pub unsafe extern "C" fn ralph_m1_gemv_q8_0(
    payload: *const u8,
    payload_len: usize,
    out_dim: usize,
    in_dim: usize,
    x: *const f32,
    out: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Ok(rp) = validate_ptr_range(payload, payload_len) else {
            return -5;
        };
        let Ok(rx) = validate_ptr_range(x, in_dim) else {
            return -5;
        };
        let Ok(ro) = validate_ptr_range(out as *const f32, out_dim) else {
            return -5;
        };
        if ranges_overlap(ro, rx) || ranges_overlap(ro, rp) {
            return -6;
        }
        let raw = slice::from_raw_parts(payload, payload_len);
        let Ok(view) = Q8_0View::from_raw(raw, out_dim, in_dim, true) else {
            return -3;
        };
        let xs = slice::from_raw_parts(x, in_dim);
        let outs = slice::from_raw_parts_mut(out, out_dim);
        FFI_WS.with(|cell| {
            let mut ws = cell.borrow_mut();
            match select_backend().gemv_q8_0(&view, xs, outs, &mut ws) {
                Ok(()) => 0,
                Err(e) => map_kernel_err(e),
            }
        })
    }))
    .unwrap_or(-99)
}

// ==============================================================================
// C-ABI full-model & tokenizer parity hooks
// ==============================================================================

pub const RALPH_M2_OK: i32 = 0;
pub const RALPH_M2_ERR_NULL_PTR: i32 = -101;
pub const RALPH_M2_ERR_INVALID_ARG: i32 = -102;
pub const RALPH_M2_ERR_BUFFER_TOO_SMALL: i32 = -103;
pub const RALPH_M2_ERR_INVALID_UTF8: i32 = -104;
pub const RALPH_M2_ERR_IO_FORMAT: i32 = -105;
pub const RALPH_M2_ERR_TOKEN_RANGE: i32 = -106;
pub const RALPH_M2_ERR_CTX_EXCEEDED: i32 = -107;
pub const RALPH_M2_ERR_NONFINITE: i32 = -108;
pub const RALPH_M2_ERR_MISALIGNED: i32 = -109;
pub const RALPH_M2_ERR_RUNTIME: i32 = -110;
pub const RALPH_M2_ERR_BUSY: i32 = -111;
pub const RALPH_M2_ERR_POISONED_OR_PANIC: i32 = -112;

fn map_runtime_err(e: RuntimeError) -> i32 {
    match e {
        RuntimeError::Format(_) => RALPH_M2_ERR_IO_FORMAT,
        RuntimeError::TokenOutOfRange { .. } => RALPH_M2_ERR_TOKEN_RANGE,
        RuntimeError::ContextLengthExceeded { .. } => RALPH_M2_ERR_CTX_EXCEEDED,
        RuntimeError::NonFiniteLogits | RuntimeError::Kernel(KernelError::NonFiniteInput) => {
            RALPH_M2_ERR_NONFINITE
        }
        RuntimeError::EmptyPrompt
        | RuntimeError::UnsupportedConfig(_)
        | RuntimeError::WorkspaceMismatch(_)
        | RuntimeError::InvalidSamplingParams(_) => RALPH_M2_ERR_INVALID_ARG,
        RuntimeError::Kernel(_) | RuntimeError::Kv(_) => RALPH_M2_ERR_RUNTIME,
    }
}

#[inline]
fn check_ptr_aligned<T>(ptr: *const T) -> Result<(), i32> {
    if ptr.is_null() {
        return Err(RALPH_M2_ERR_NULL_PTR);
    }
    if (ptr as usize) % align_of::<T>() != 0 {
        return Err(RALPH_M2_ERR_MISALIGNED);
    }
    Ok(())
}

struct EngineInner {
    model: RalphModel,
    kv: RalphKvCache,
    ws: ModelWorkspace,
    pool: rayon::ThreadPool,
}

pub struct RalphCContext {
    inner: Mutex<EngineInner>,
}

pub struct RalphCTokenizer {
    tok: RalphTokenizer,
}

/// Open a `.ralph` v1 model for end-to-end C-ABI inference (`ctx_len == 0` uses model max;
/// `threads == 0` uses physical core count; rejects `threads > 64`).
/// Returns null on error.
/// # Safety
/// `path_utf8` must point to `path_len` readable UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ralph_m2_engine_open(
    path_utf8: *const u8,
    path_len: usize,
    ctx_len: usize,
    fast_open: i32,
    threads: usize,
) -> *mut RalphCContext {
    catch_unwind(AssertUnwindSafe(|| {
        if threads > 64 || validate_ptr_range(path_utf8, path_len).is_err() {
            return std::ptr::null_mut();
        }
        let bytes = slice::from_raw_parts(path_utf8, path_len);
        let Ok(path_str) = std::str::from_utf8(bytes) else {
            return std::ptr::null_mut();
        };
        let opts = RalphOpenOptions {
            verify: if fast_open != 0 {
                VerifyMode::FastLocal
            } else {
                VerifyMode::Strict
            },
            load_in_ram: false,
        };
        let Ok(model) = RalphModel::open(Path::new(path_str), opts) else {
            return std::ptr::null_mut();
        };
        let ctx_ov = if ctx_len > 0 { Some(ctx_len) } else { None };
        let Ok(kv) = model.new_kv_cache(ctx_ov) else {
            return std::ptr::null_mut();
        };
        let Ok(ws) = model.new_workspace(&kv) else {
            return std::ptr::null_mut();
        };
        let n_thr = if threads > 0 {
            threads
        } else {
            physical_core_count().clamp(1, 64)
        };
        let Ok(pool) = build_pinned_pool(n_thr) else {
            return std::ptr::null_mut();
        };
        Box::into_raw(Box::new(RalphCContext {
            inner: Mutex::new(EngineInner { model, kv, ws, pool }),
        }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Free a `RalphCContext` returned by `ralph_m2_engine_open`.
/// # Safety
/// `ctx` must be null or a properly aligned live pointer from `ralph_m2_engine_open`, freed at most once.
#[no_mangle]
pub unsafe extern "C" fn ralph_m2_engine_close(ctx: *mut RalphCContext) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if check_ptr_aligned(ctx).is_ok() {
            drop(Box::from_raw(ctx));
        }
    }));
}

/// Reset KV cache & Canon-ABC ring buffers to `seq_len = 0` (also clears any mutex poison).
/// # Safety
/// `ctx` must be a valid pointer from `ralph_m2_engine_open`.
#[no_mangle]
pub unsafe extern "C" fn ralph_m2_engine_reset(ctx: *mut RalphCContext) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if let Err(rc) = check_ptr_aligned(ctx) {
            return rc;
        }
        let ctx_ref = &*ctx;
        match ctx_ref.inner.try_lock() {
            Ok(mut inner) => {
                inner.kv.reset();
                RALPH_M2_OK
            }
            Err(TryLockError::Poisoned(p)) => {
                ctx_ref.inner.clear_poison();
                p.into_inner().kv.reset();
                RALPH_M2_OK
            }
            Err(TryLockError::WouldBlock) => RALPH_M2_ERR_BUSY,
        }
    }))
    .unwrap_or(RALPH_M2_ERR_POISONED_OR_PANIC)
}

/// Return vocabulary size (`0` if `ctx` is null/misaligned/busy).
/// # Safety
/// `ctx` must be null or a valid pointer from `ralph_m2_engine_open`.
#[no_mangle]
pub unsafe extern "C" fn ralph_m2_engine_vocab_size(ctx: *const RalphCContext) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        if check_ptr_aligned(ctx).is_err() {
            return 0;
        }
        let Ok(inner) = (*ctx).inner.try_lock() else {
            return 0;
        };
        inner.model.metadata().vocab_size
    }))
    .unwrap_or(0)
}

/// Run single-token forward pass. When `out_logits` is non-null, writes `vocab_size` logits;
/// when null, skips the `lm_head` GEMV & copy (`compute_logits = false`).
/// # Safety
/// `ctx` must be valid; if non-null, `out_logits` must be aligned and point to `out_len` writable `f32`s.
#[no_mangle]
pub unsafe extern "C" fn ralph_m2_engine_forward_token(
    ctx: *mut RalphCContext,
    token_id: u32,
    out_logits: *mut f32,
    out_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if let Err(rc) = check_ptr_aligned(ctx) {
            return rc;
        }
        let compute_logits = !out_logits.is_null();
        if compute_logits {
            if let Err(rc) = check_ptr_aligned(out_logits as *const f32) {
                return rc;
            }
            if validate_ptr_range(out_logits as *const f32, out_len).is_err() {
                return RALPH_M2_ERR_INVALID_ARG;
            }
        }
        let mut inner = match (*ctx).inner.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) => return RALPH_M2_ERR_BUSY,
            Err(TryLockError::Poisoned(_)) => return RALPH_M2_ERR_POISONED_OR_PANIC,
        };
        let v_size = inner.model.metadata().vocab_size;
        if compute_logits && out_len < v_size {
            return RALPH_M2_ERR_BUFFER_TOO_SMALL;
        }
        let g = &mut *inner;
        let res = g
            .pool
            .install(|| g.model.forward_token(token_id, &mut g.kv, &mut g.ws, compute_logits));
        match res {
            Ok(_) => {
                if compute_logits {
                    let dst = slice::from_raw_parts_mut(out_logits, v_size);
                    dst.copy_from_slice(&g.ws.logits[..v_size]);
                }
                RALPH_M2_OK
            }
            Err(e) => map_runtime_err(e),
        }
    }))
    .unwrap_or(RALPH_M2_ERR_POISONED_OR_PANIC)
}

/// Run micro-batched `T_blk=4` prefill on `token_ids[0..n_tokens]` and copy final token logits to `out_logits`.
/// # Safety
/// `ctx` must be valid; `token_ids` and `out_logits` must point to properly aligned disjoint arrays.
#[no_mangle]
pub unsafe extern "C" fn ralph_m2_engine_prefill(
    ctx: *mut RalphCContext,
    token_ids: *const u32,
    n_tokens: usize,
    out_logits: *mut f32,
    out_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if let Err(rc) = check_ptr_aligned(ctx) {
            return rc;
        }
        if let Err(rc) = check_ptr_aligned(token_ids) {
            return rc;
        }
        if let Err(rc) = check_ptr_aligned(out_logits as *const f32) {
            return rc;
        }
        let Ok(rt) = validate_ptr_range(token_ids, n_tokens) else {
            return RALPH_M2_ERR_INVALID_ARG;
        };
        let Ok(ro) = validate_ptr_range(out_logits as *const f32, out_len) else {
            return RALPH_M2_ERR_INVALID_ARG;
        };
        if ranges_overlap(rt, ro) {
            return RALPH_M2_ERR_INVALID_ARG;
        }
        let mut inner = match (*ctx).inner.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) => return RALPH_M2_ERR_BUSY,
            Err(TryLockError::Poisoned(_)) => return RALPH_M2_ERR_POISONED_OR_PANIC,
        };
        let v_size = inner.model.metadata().vocab_size;
        if out_len < v_size {
            return RALPH_M2_ERR_BUFFER_TOO_SMALL;
        }
        let toks = slice::from_raw_parts(token_ids, n_tokens);
        let g = &mut *inner;
        let res = g.pool.install(|| g.model.prefill(toks, &mut g.kv, &mut g.ws));
        match res {
            Ok(_) => {
                let dst = slice::from_raw_parts_mut(out_logits, v_size);
                dst.copy_from_slice(&g.ws.logits[..v_size]);
                RALPH_M2_OK
            }
            Err(e) => map_runtime_err(e),
        }
    }))
    .unwrap_or(RALPH_M2_ERR_POISONED_OR_PANIC)
}

/// Load & validate a HuggingFace `tokenizer.json` once into an opaque `RalphCTokenizer` handle.
/// # Safety
/// `path_utf8` and `out_handle` must be valid, properly aligned, non-overlapping pointers.
#[no_mangle]
pub unsafe extern "C" fn ralph_m2_tokenizer_open(
    path_utf8: *const u8,
    path_len: usize,
    out_handle: *mut *mut RalphCTokenizer,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if let Err(rc) = check_ptr_aligned(out_handle as *const *mut RalphCTokenizer) {
            return rc;
        }
        let Ok(rp) = validate_ptr_range(path_utf8, path_len) else {
            return RALPH_M2_ERR_INVALID_ARG;
        };
        let Ok(rh) = validate_ptr_range(out_handle as *const *mut RalphCTokenizer, 1) else {
            return RALPH_M2_ERR_INVALID_ARG;
        };
        if ranges_overlap(rp, rh) {
            return RALPH_M2_ERR_INVALID_ARG;
        }
        let path_b = slice::from_raw_parts(path_utf8, path_len);
        let Ok(path_s) = std::str::from_utf8(path_b) else {
            return RALPH_M2_ERR_INVALID_UTF8;
        };
        let Ok(tok) = RalphTokenizer::from_file(Path::new(path_s)) else {
            return RALPH_M2_ERR_IO_FORMAT;
        };
        *out_handle = Box::into_raw(Box::new(RalphCTokenizer { tok }));
        RALPH_M2_OK
    }))
    .unwrap_or(RALPH_M2_ERR_POISONED_OR_PANIC)
}

/// Encode UTF-8 `text` using a loaded `RalphCTokenizer` handle.
/// Always sets `*out_written` (`0` on UTF-8 error; full token count on `OK` or `BUFFER_TOO_SMALL`).
/// # Safety
/// `handle` and `out_written` must be valid, non-overlapping, properly aligned pointers; `out_ids`
/// must be disjoint and aligned when `out_cap > 0` or `ids.len() > 0`.
#[no_mangle]
pub unsafe extern "C" fn ralph_m2_tokenizer_encode(
    handle: *const RalphCTokenizer,
    text_utf8: *const u8,
    text_len: usize,
    allow_special: i32,
    out_ids: *mut u32,
    out_cap: usize,
    out_written: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if let Err(rc) = check_ptr_aligned(handle) {
            return rc;
        }
        if let Err(rc) = check_ptr_aligned(out_written as *const usize) {
            return rc;
        }
        let Ok(rw) = validate_ptr_range(out_written as *const usize, 1) else {
            return RALPH_M2_ERR_INVALID_ARG;
        };
        let rt = if text_len == 0 {
            (0usize, 0usize)
        } else {
            let Ok(r) = validate_ptr_range(text_utf8, text_len) else {
                return RALPH_M2_ERR_INVALID_ARG;
            };
            r
        };
        let ro = if out_cap == 0 {
            (0usize, 0usize)
        } else {
            if let Err(rc) = check_ptr_aligned(out_ids as *const u32) {
                return rc;
            }
            let Ok(r) = validate_ptr_range(out_ids as *const u32, out_cap) else {
                return RALPH_M2_ERR_INVALID_ARG;
            };
            r
        };
        if (rt.1 > rt.0 && ranges_overlap(rt, rw))
            || (ro.1 > ro.0 && ranges_overlap(ro, rw))
            || (rt.1 > rt.0 && ro.1 > ro.0 && ranges_overlap(rt, ro))
        {
            return RALPH_M2_ERR_INVALID_ARG;
        }

        *out_written = 0;
        let text_s = if text_len == 0 {
            ""
        } else {
            let tb = slice::from_raw_parts(text_utf8, text_len);
            match std::str::from_utf8(tb) {
                Ok(s) => s,
                Err(_) => return RALPH_M2_ERR_INVALID_UTF8,
            }
        };
        let ids = (*handle).tok.encode(text_s, allow_special != 0);
        *out_written = ids.len();
        if ids.len() > out_cap {
            return RALPH_M2_ERR_BUFFER_TOO_SMALL;
        }
        if !ids.is_empty() {
            let dst = slice::from_raw_parts_mut(out_ids, ids.len());
            dst.copy_from_slice(&ids);
        }
        RALPH_M2_OK
    }))
    .unwrap_or(RALPH_M2_ERR_POISONED_OR_PANIC)
}

/// Free a `RalphCTokenizer` returned by `ralph_m2_tokenizer_open`.
/// # Safety
/// `handle` must be null or a valid pointer from `ralph_m2_tokenizer_open`, freed at most once.
#[no_mangle]
pub unsafe extern "C" fn ralph_m2_tokenizer_close(handle: *mut RalphCTokenizer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if check_ptr_aligned(handle).is_ok() {
            drop(Box::from_raw(handle));
        }
    }));
}
