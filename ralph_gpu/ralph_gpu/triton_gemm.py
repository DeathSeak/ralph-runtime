"""
triton_gemm.py — W2A16 Tensor-Core GEMM Prefill Dispatch (Triton on Linux / triton-windows,
with built-in <= 32 MB chunked CUDA dequant_q2_*_to_f16 + cuBLAS FP16 Tensor-Core fallback).

Strict Turing sm_75 + Ada sm_89 compliance: FP16 inputs + FP32 accumulation (allow_tf32=False).
"""

from __future__ import annotations

import threading
from typing import Dict, Optional

import torch

from . import _C
from .loader import Q2Arm7M8Tensor, Q2Arm10Tensor, Q2SparseRowTensor

_MAX_TEMP_DEQUANT_BYTES = 32 * 1024 * 1024  # 32 MiB cap for chunked cuBLAS fallback

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORTED = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORTED = False

_TRITON_LOCK = threading.Lock()
_TRITON_USABLE_BY_DEV: Dict[int, bool] = {}
_TRITON_INT8_USABLE_BY_DEV: Dict[int, bool] = {}


if _TRITON_IMPORTED:

    @triton.jit
    def _triton_probe_kernel(x_ptr, n_elems, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        tl.store(x_ptr + offs, v, mask=mask)

    @triton.jit
    def _triton_probe_int8_kernel(a_ptr, b_ptr, c_ptr):
        rm = tl.arange(0, 16)
        rn = tl.arange(0, 16)
        rk = tl.arange(0, 32)
        a = tl.load(a_ptr + rm[:, None] * 32 + rk[None, :])
        b = tl.load(b_ptr + rk[:, None] * 16 + rn[None, :])
        c = tl.dot(a, b, out_dtype=tl.int32)
        tl.store(c_ptr + rm[:, None] * 16 + rn[None, :], c)

    @triton.jit
    def _triton_quant_f16_to_q8_g256_kernel(
        X_ptr,
        AQ_ptr,
        SA_ptr,
        n_groups,
        stride_xm,
        stride_xk,
        stride_aqm,
        stride_aqk,
        stride_sam,
        stride_sag,
        BLOCK: tl.constexpr,  # 256
    ):
        pid = tl.program_id(0)
        row = pid // n_groups
        g = pid % n_groups
        offs_k = g * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + row * stride_xm + offs_k * stride_xk).to(tl.float32)

        is_nan = x != x
        has_nan = tl.sum(is_nan.to(tl.int32), axis=0) > 0
        x_clean = tl.where(is_nan, 0.0, x)

        amax = tl.max(tl.abs(x_clean), axis=0)
        scale = tl.where(amax < 1e-30, 0.0, amax / 127.0)
        inv = tl.where(amax < 1e-30, 0.0, 127.0 / amax)

        # Pure Triton round-to-nearest (avoids libdevice portability issues across toolchains).
        v = x_clean * inv
        q_f = tl.where(v >= 0.0, tl.floor(v + 0.5), tl.ceil(v - 0.5))
        q_i8 = tl.minimum(127.0, tl.maximum(-127.0, q_f)).to(tl.int8)

        tl.store(AQ_ptr + row * stride_aqm + offs_k * stride_aqk, q_i8)
        sa_f16 = tl.where(has_nan, float("nan"), scale).to(tl.float16)
        tl.store(SA_ptr + row * stride_sam + g * stride_sag, sa_f16)

    @triton.jit
    def _triton_swiglu_clamp_f16_kernel(
        G_ptr,
        U_ptr,
        Out_ptr,
        n_elems,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        val = (g * tl.sigmoid(g)) * u
        clamped = tl.minimum(65504.0, tl.maximum(-65504.0, val))
        out = tl.where(val != val, float("nan"), clamped).to(tl.float16)
        tl.store(Out_ptr + offs, out, mask=mask)

    @triton.jit
    def _triton_gemm_q2_arm10_kernel(
        A_ptr,
        W_ptr,
        S_ptr,
        Out_ptr,
        M,
        N,
        K,
        k_bytes,
        stride_am,
        stride_ak,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,  # must be 32 (one .ralph tile!)
        BLOCK_K: tl.constexpr,  # must be 64 (16 bytes * 4 weights)
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)  # equals .ralph tile index!

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        lane_n = tl.arange(0, BLOCK_N)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        kb_block = BLOCK_K // 4  # 16

        for k_tile in range(0, tl.cdiv(K, BLOCK_K)):
            k_base = k_tile * BLOCK_K
            offs_k = k_base + tl.arange(0, BLOCK_K)
            a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            a_f16 = tl.load(a_ptrs, mask=a_mask, other=0.0)

            # Packed byte index per K element inside [n_tiles, k_bytes, 32]
            kb = (k_tile * kb_block) + (tl.arange(0, BLOCK_K) // 4)
            shift = (tl.arange(0, BLOCK_K) & 3) * 2
            w_ptrs = W_ptr + (pid_n * k_bytes + kb[:, None]) * 32 + lane_n[None, :]
            b_u8 = tl.load(w_ptrs, mask=(offs_k[:, None] < K), other=0).to(tl.uint32)
            c = (b_u8 >> shift[:, None]) & 3

            # Branchless Arm 10 decode: {0:-1.0, 1:-0.30, 2:+0.30, 3:+1.0}
            is_inner = (c ^ (c >> 1)) & 1
            mag = tl.where(is_inner != 0, 0.30, 1.0)
            sign = tl.where((c & 2) == 0, -1.0, 1.0)
            w_f16 = (mag * sign).to(tl.float16)

            acc += tl.dot(a_f16, w_f16, allow_tf32=False)

        scales = tl.load(S_ptr + offs_n, mask=(offs_n < N), other=0.0).to(tl.float32)
        out_f32 = acc * scales[None, :]
        out_clamped = tl.minimum(65504.0, tl.maximum(-65504.0, out_f32))
        out_f16 = tl.where(out_f32 != out_f32, float("nan"), out_clamped).to(tl.float16)

        out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(out_ptrs, out_f16, mask=out_mask)

    @triton.jit
    def _triton_gemm_q2_arm7_m8_kernel(
        A_ptr,
        W_ptr,
        P_ptr,
        S_ptr,
        Out_ptr,
        M,
        N,
        K,
        k_bytes,
        k_groups,
        stride_am,
        stride_ak,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,  # 32
        BLOCK_K: tl.constexpr,  # 64
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        lane_n = tl.arange(0, BLOCK_N)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        kb_block = BLOCK_K // 4

        for k_tile in range(0, tl.cdiv(K, BLOCK_K)):
            k_base = k_tile * BLOCK_K
            offs_k = k_base + tl.arange(0, BLOCK_K)
            a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            a_f16 = tl.load(a_ptrs, mask=a_mask, other=0.0)

            kb = (k_tile * kb_block) + (tl.arange(0, BLOCK_K) // 4)
            shift = (tl.arange(0, BLOCK_K) & 3) * 2
            kg = (k_tile * (BLOCK_K // 8)) + (tl.arange(0, BLOCK_K) // 8)
            w_ptrs = W_ptr + (pid_n * k_bytes + kb[:, None]) * 32 + lane_n[None, :]
            b_u8 = tl.load(w_ptrs, mask=(offs_k[:, None] < K), other=0).to(tl.uint32)
            c = (b_u8 >> shift[:, None]) & 3

            # Arm 7 positive grid: {0:-0.8125, 1:0.0, 2:+0.375, 3:+1.0}
            w_pos = tl.where(c == 0, -0.8125, tl.where(c == 2, 0.375, tl.where(c == 3, 1.0, 0.0)))

            pword = tl.load(P_ptr + pid_n * k_groups + kg, mask=(offs_k < K), other=0).to(tl.uint32)
            neg_bit = (pword[:, None] >> lane_n[None, :]) & 1
            sgn = tl.where(neg_bit != 0, -1.0, 1.0)
            w_f16 = (w_pos * sgn).to(tl.float16)

            acc += tl.dot(a_f16, w_f16, allow_tf32=False)

        scales = tl.load(S_ptr + offs_n, mask=(offs_n < N), other=0.0).to(tl.float32)
        out_f32 = acc * scales[None, :]
        out_clamped = tl.minimum(65504.0, tl.maximum(-65504.0, out_f32))
        out_f16 = tl.where(out_f32 != out_f32, float("nan"), out_clamped).to(tl.float16)

        out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(out_ptrs, out_f16, mask=out_mask)

    @triton.jit
    def _triton_gemm_q2_sparse_row_kernel(
        A_ptr,
        W_ptr,
        S_ptr,
        Out_ptr,
        M,
        N,
        K,
        row_stride,
        stride_am,
        stride_ak,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,  # 32
        BLOCK_K: tl.constexpr,  # 64
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        kb_block = BLOCK_K // 4

        for k_tile in range(0, tl.cdiv(K, BLOCK_K)):
            k_base = k_tile * BLOCK_K
            offs_k = k_base + tl.arange(0, BLOCK_K)
            a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            a_f16 = tl.load(a_ptrs, mask=a_mask, other=0.0)

            kb = (k_tile * kb_block) + (tl.arange(0, BLOCK_K) // 4)
            shift = (tl.arange(0, BLOCK_K) & 3) * 2
            w_ptrs = W_ptr + offs_n[None, :] * row_stride + kb[:, None]
            w_mask = (offs_n[None, :] < N) & (offs_k[:, None] < K)
            b_u8 = tl.load(w_ptrs, mask=w_mask, other=0).to(tl.uint32)
            c = (b_u8 >> shift[:, None]) & 3

            is_inner = (c ^ (c >> 1)) & 1
            mag = tl.where(is_inner != 0, 0.30, 1.0)
            sign = tl.where((c & 2) == 0, -1.0, 1.0)
            w_f16 = (mag * sign).to(tl.float16)

            acc += tl.dot(a_f16, w_f16, allow_tf32=False)

        scales = tl.load(S_ptr + offs_n, mask=(offs_n < N), other=0.0).to(tl.float32)
        out_f32 = acc * scales[None, :]
        out_clamped = tl.minimum(65504.0, tl.maximum(-65504.0, out_f32))
        out_f16 = tl.where(out_f32 != out_f32, float("nan"), out_clamped).to(tl.float16)

        out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(out_ptrs, out_f16, mask=out_mask)


    @triton.jit
    def _triton_gemm_q2_arm10_g256_kernel(
        A_ptr,
        W_ptr,
        S_ptr,
        Out_ptr,
        M,
        N,
        K,
        k_stride_n,
        n_groups,
        stride_am,
        stride_ak,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,  # 32 or 64 (multiple of 32-row .ralph tile)
        BLOCK_K: tl.constexpr,  # 64 (4 x 16 prmt u32 or 16 x 4 raw u8)
        GROUP_SIZE_M: tl.constexpr,
        IS_PRMT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        tile_n = (pid_n * (BLOCK_N // 32)) + (tl.arange(0, BLOCK_N) // 32)
        lane_n = tl.arange(0, BLOCK_N) & 31
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_tile in range(0, tl.cdiv(K, BLOCK_K)):
            k_base = k_tile * BLOCK_K
            offs_k = k_base + tl.arange(0, BLOCK_K)
            a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            a_f16 = tl.load(a_ptrs, mask=a_mask, other=0.0)

            if IS_PRMT:
                k16 = k_tile * (BLOCK_K // 16) + tl.arange(0, BLOCK_K // 16)
                w_ptrs = W_ptr + (tile_n[None, :] * k_stride_n + k16[:, None]) * 32 + lane_n[None, :]
                w_u32 = tl.load(w_ptrs, mask=n_mask[None, :], other=0).to(tl.uint32, bitcast=True)
                r = tl.arange(0, 16)
                shifts = (((r >> 3) & 1) * 16 + ((r >> 2) & 1) * 2 + (r & 3) * 4).to(tl.uint32)
                c = ((w_u32[:, None, :] >> shifts[None, :, None]) & 3).reshape(BLOCK_K, BLOCK_N)
            else:
                kb = k_tile * (BLOCK_K // 4) + tl.arange(0, BLOCK_K // 4)
                w_ptrs = W_ptr + (tile_n[None, :] * k_stride_n + kb[:, None]) * 32 + lane_n[None, :]
                b_u8 = tl.load(w_ptrs, mask=n_mask[None, :], other=0).to(tl.uint32)
                shifts = (tl.arange(0, 4) * 2).to(tl.uint32)
                c = ((b_u8[:, None, :] >> shifts[None, :, None]) & 3).reshape(BLOCK_K, BLOCK_N)

            # Branchless Arm 10 decode: {0:-1.0, 1:-0.30, 2:+0.30, 3:+1.0}
            is_inner = (c ^ (c >> 1)) & 1
            mag = tl.where(is_inner != 0, 0.30, 1.0)
            sign = tl.where((c & 2) == 0, -1.0, 1.0)

            g = k_tile >> 2
            scales = tl.load(S_ptr + (tile_n * n_groups + g) * 32 + lane_n, mask=n_mask, other=0.0).to(tl.float32)
            w_f16 = (mag * sign * scales[None, :]).to(tl.float16)

            acc += tl.dot(a_f16, w_f16, allow_tf32=False)

        out_clamped = tl.minimum(65504.0, tl.maximum(-65504.0, acc))
        out_f16 = tl.where(acc != acc, float("nan"), out_clamped).to(tl.float16)

        out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        out_mask = (offs_m[:, None] < M) & n_mask[None, :]
        tl.store(out_ptrs, out_f16, mask=out_mask)

    @triton.jit
    def _triton_gemm_q2_arm7_m8_g256_kernel(
        A_ptr,
        W_ptr,
        P_ptr,
        S_ptr,
        Out_ptr,
        M,
        N,
        K,
        k_stride_n,
        k_groups,
        n_groups,
        stride_am,
        stride_ak,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,  # 32 or 64
        BLOCK_K: tl.constexpr,  # 64
        GROUP_SIZE_M: tl.constexpr,
        IS_PRMT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        tile_n = (pid_n * (BLOCK_N // 32)) + (tl.arange(0, BLOCK_N) // 32)
        lane_n = tl.arange(0, BLOCK_N) & 31
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_tile in range(0, tl.cdiv(K, BLOCK_K)):
            k_base = k_tile * BLOCK_K
            offs_k = k_base + tl.arange(0, BLOCK_K)
            a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            a_f16 = tl.load(a_ptrs, mask=a_mask, other=0.0)

            if IS_PRMT:
                k16 = k_tile * (BLOCK_K // 16) + tl.arange(0, BLOCK_K // 16)
                w_ptrs = W_ptr + (tile_n[None, :] * k_stride_n + k16[:, None]) * 32 + lane_n[None, :]
                w_u32 = tl.load(w_ptrs, mask=n_mask[None, :], other=0).to(tl.uint32, bitcast=True)
                r = tl.arange(0, 16)
                shifts = (((r >> 3) & 1) * 16 + ((r >> 2) & 1) * 2 + (r & 3) * 4).to(tl.uint32)
                c = ((w_u32[:, None, :] >> shifts[None, :, None]) & 3).reshape(BLOCK_K, BLOCK_N)
            else:
                kb = k_tile * (BLOCK_K // 4) + tl.arange(0, BLOCK_K // 4)
                w_ptrs = W_ptr + (tile_n[None, :] * k_stride_n + kb[:, None]) * 32 + lane_n[None, :]
                b_u8 = tl.load(w_ptrs, mask=n_mask[None, :], other=0).to(tl.uint32)
                shifts = (tl.arange(0, 4) * 2).to(tl.uint32)
                c = ((b_u8[:, None, :] >> shifts[None, :, None]) & 3).reshape(BLOCK_K, BLOCK_N)

            # Arm 7 positive grid: {0:-0.8125, 1:0.0, 2:+0.375, 3:+1.0}
            w_pos = tl.where(c == 0, -0.8125, tl.where(c == 2, 0.375, tl.where(c == 3, 1.0, 0.0)))

            kg = k_tile * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
            pword = tl.load(P_ptr + tile_n[None, :] * k_groups + kg[:, None], mask=n_mask[None, :], other=0).to(tl.uint32, bitcast=True)
            neg_bit = (pword >> lane_n[None, :]) & 1
            sgn8 = tl.where(neg_bit != 0, -1.0, 1.0)
            sgn = tl.broadcast_to(sgn8[:, None, :], (BLOCK_K // 8, 8, BLOCK_N)).reshape(BLOCK_K, BLOCK_N)

            g = k_tile >> 2
            scales = tl.load(S_ptr + (tile_n * n_groups + g) * 32 + lane_n, mask=n_mask, other=0.0).to(tl.float32)
            w_f16 = (w_pos * sgn * scales[None, :]).to(tl.float16)

            acc += tl.dot(a_f16, w_f16, allow_tf32=False)

        out_clamped = tl.minimum(65504.0, tl.maximum(-65504.0, acc))
        out_f16 = tl.where(acc != acc, float("nan"), out_clamped).to(tl.float16)

        out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        out_mask = (offs_m[:, None] < M) & n_mask[None, :]
        tl.store(out_ptrs, out_f16, mask=out_mask)

    @triton.jit
    def _triton_gemm_q2_arm10_g256_int8_kernel(
        AQ_ptr,
        SA_ptr,
        W_ptr,
        SW_ptr,
        Out_ptr,
        M,
        N,
        K,
        k_stride_n,
        n_groups,
        stride_am,
        stride_ak,
        stride_sam,
        stride_sag,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,  # 32, 64, or 128 (multiple of 32-row .ralph tile)
        BLOCK_K: tl.constexpr,  # 64 (4 sub-tiles per g=256 group)
        GROUP_SIZE_M: tl.constexpr,
        IS_PRMT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        tile_n = (pid_n * (BLOCK_N // 32)) + (tl.arange(0, BLOCK_N) // 32)
        lane_n = tl.arange(0, BLOCK_N) & 31
        m_mask = offs_m < M
        n_mask = offs_n < N

        acc_f32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for g in range(0, n_groups):
            acc_i32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
            for sub in tl.static_range(0, 4):
                k_tile = g * 4 + sub
                k_base = k_tile * BLOCK_K
                offs_k = k_base + tl.arange(0, BLOCK_K)
                a_ptrs = AQ_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
                a_i8 = tl.load(a_ptrs, mask=m_mask[:, None], other=0)

                if IS_PRMT:
                    k16 = k_tile * (BLOCK_K // 16) + tl.arange(0, BLOCK_K // 16)
                    w_ptrs = W_ptr + (tile_n[None, :] * k_stride_n + k16[:, None]) * 32 + lane_n[None, :]
                    w_u32 = tl.load(w_ptrs, mask=n_mask[None, :], other=0).to(tl.uint32, bitcast=True)
                    r = tl.arange(0, 16)
                    shifts = (((r >> 3) & 1) * 16 + ((r >> 2) & 1) * 2 + (r & 3) * 4).to(tl.uint32)
                    c = ((w_u32[:, None, :] >> shifts[None, :, None]) & 3).reshape(BLOCK_K, BLOCK_N)
                else:
                    kb = k_tile * (BLOCK_K // 4) + tl.arange(0, BLOCK_K // 4)
                    w_ptrs = W_ptr + (tile_n[None, :] * k_stride_n + kb[:, None]) * 32 + lane_n[None, :]
                    b_u8 = tl.load(w_ptrs, mask=n_mask[None, :], other=0).to(tl.uint32)
                    shifts = (tl.arange(0, 4) * 2).to(tl.uint32)
                    c = ((b_u8[:, None, :] >> shifts[None, :, None]) & 3).reshape(BLOCK_K, BLOCK_N)

                # Exact integer Arm 10 grid: {0:-10, 1:-3, 2:+3, 3:+10}; rescaled * 0.1 once per group.
                is_inner = (c ^ (c >> 1)) & 1
                mag = tl.where(is_inner != 0, 3, 10)
                w_i8 = tl.where((c & 2) == 0, -mag, mag).to(tl.int8)

                acc_i32 = tl.dot(a_i8, w_i8, acc_i32, out_dtype=tl.int32)

            sa = tl.load(SA_ptr + offs_m * stride_sam + g * stride_sag, mask=m_mask, other=0.0).to(tl.float32)
            sw = tl.load(SW_ptr + (tile_n * n_groups + g) * 32 + lane_n, mask=n_mask, other=0.0).to(tl.float32)
            acc_f32 += acc_i32.to(tl.float32) * (sa[:, None] * (sw[None, :] * 0.1))

        out_clamped = tl.minimum(65504.0, tl.maximum(-65504.0, acc_f32))
        out_f16 = tl.where(acc_f32 != acc_f32, float("nan"), out_clamped).to(tl.float16)

        out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        out_mask = m_mask[:, None] & n_mask[None, :]
        tl.store(out_ptrs, out_f16, mask=out_mask)

    @triton.jit
    def _triton_gemm_q2_arm7_m8_g256_int8_kernel(
        AQ_ptr,
        SA_ptr,
        W_ptr,
        P_ptr,
        SW_ptr,
        Out_ptr,
        M,
        N,
        K,
        k_stride_n,
        k_groups,
        n_groups,
        stride_am,
        stride_ak,
        stride_sam,
        stride_sag,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,  # 32, 64, or 128
        BLOCK_K: tl.constexpr,  # 64
        GROUP_SIZE_M: tl.constexpr,
        IS_PRMT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        tile_n = (pid_n * (BLOCK_N // 32)) + (tl.arange(0, BLOCK_N) // 32)
        lane_n = tl.arange(0, BLOCK_N) & 31
        m_mask = offs_m < M
        n_mask = offs_n < N

        acc_f32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for g in range(0, n_groups):
            acc_i32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
            for sub in tl.static_range(0, 4):
                k_tile = g * 4 + sub
                k_base = k_tile * BLOCK_K
                offs_k = k_base + tl.arange(0, BLOCK_K)
                a_ptrs = AQ_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
                a_i8 = tl.load(a_ptrs, mask=m_mask[:, None], other=0)

                if IS_PRMT:
                    k16 = k_tile * (BLOCK_K // 16) + tl.arange(0, BLOCK_K // 16)
                    w_ptrs = W_ptr + (tile_n[None, :] * k_stride_n + k16[:, None]) * 32 + lane_n[None, :]
                    w_u32 = tl.load(w_ptrs, mask=n_mask[None, :], other=0).to(tl.uint32, bitcast=True)
                    r = tl.arange(0, 16)
                    shifts = (((r >> 3) & 1) * 16 + ((r >> 2) & 1) * 2 + (r & 3) * 4).to(tl.uint32)
                    c = ((w_u32[:, None, :] >> shifts[None, :, None]) & 3).reshape(BLOCK_K, BLOCK_N)
                else:
                    kb = k_tile * (BLOCK_K // 4) + tl.arange(0, BLOCK_K // 4)
                    w_ptrs = W_ptr + (tile_n[None, :] * k_stride_n + kb[:, None]) * 32 + lane_n[None, :]
                    b_u8 = tl.load(w_ptrs, mask=n_mask[None, :], other=0).to(tl.uint32)
                    shifts = (tl.arange(0, 4) * 2).to(tl.uint32)
                    c = ((b_u8[:, None, :] >> shifts[None, :, None]) & 3).reshape(BLOCK_K, BLOCK_N)

                # Exact integer Arm 7 positive grid: {0:-13, 1:0, 2:+6, 3:+16}; rescaled * 0.0625 (1/16) once per group.
                w_pos = tl.where(c == 0, -13, tl.where(c == 2, 6, tl.where(c == 3, 16, 0)))

                kg = k_tile * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
                pword = tl.load(
                    P_ptr + tile_n[None, :] * k_groups + kg[:, None], mask=n_mask[None, :], other=0
                ).to(tl.uint32, bitcast=True)
                neg_bit = (pword >> lane_n[None, :]) & 1
                sgn8 = tl.where(neg_bit != 0, -1, 1)
                sgn = tl.broadcast_to(sgn8[:, None, :], (BLOCK_K // 8, 8, BLOCK_N)).reshape(BLOCK_K, BLOCK_N)
                w_i8 = (w_pos * sgn).to(tl.int8)

                acc_i32 = tl.dot(a_i8, w_i8, acc_i32, out_dtype=tl.int32)

            sa = tl.load(SA_ptr + offs_m * stride_sam + g * stride_sag, mask=m_mask, other=0.0).to(tl.float32)
            sw = tl.load(SW_ptr + (tile_n * n_groups + g) * 32 + lane_n, mask=n_mask, other=0.0).to(tl.float32)
            acc_f32 += acc_i32.to(tl.float32) * (sa[:, None] * (sw[None, :] * 0.0625))

        out_clamped = tl.minimum(65504.0, tl.maximum(-65504.0, acc_f32))
        out_f16 = tl.where(acc_f32 != acc_f32, float("nan"), out_clamped).to(tl.float16)

        out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        out_mask = m_mask[:, None] & n_mask[None, :]
        tl.store(out_ptrs, out_f16, mask=out_mask)


def triton_available(device: torch.device | str = "cuda:0") -> bool:
    """Thread-safe per-device Triton JIT probe with clean cuBLAS fallback."""
    if not _TRITON_IMPORTED or not torch.cuda.is_available():
        return False
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with _TRITON_LOCK:
        cached = _TRITON_USABLE_BY_DEV.get(dev_idx)
        if cached is not None:
            return cached
        try:
            buf = torch.ones((16,), dtype=torch.float16, device=dev)
            _triton_probe_kernel[(1,)](buf, 16, BLOCK=16)
            torch.cuda.synchronize(buf.device)
            ok = True
        except Exception:
            ok = False
        _TRITON_USABLE_BY_DEV[dev_idx] = ok
        return ok


def triton_int8_available(device: torch.device | str = "cuda:0") -> bool:
    """Thread-safe per-device Triton INT8 Tensor-Core probe with FP16-TC fallback."""
    if not triton_available(device):
        return False
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with _TRITON_LOCK:
        cached = _TRITON_INT8_USABLE_BY_DEV.get(dev_idx)
        if cached is not None:
            return cached
        try:
            a = torch.ones((16, 32), dtype=torch.int8, device=dev)
            b = torch.ones((32, 16), dtype=torch.int8, device=dev)
            c = torch.empty((16, 16), dtype=torch.int32, device=dev)
            _triton_probe_int8_kernel[(1,)](a, b, c)
            torch.cuda.synchronize(c.device)
            ok = bool(int(c[0, 0].item()) == 32)
        except Exception:
            ok = False
        _TRITON_INT8_USABLE_BY_DEV[dev_idx] = ok
        return ok


def backend_name(device: torch.device | str = "cuda:0") -> str:
    if triton_int8_available(device):
        return "triton-int8+cuda"
    return "triton+cuda" if triton_available(device) else "cuda+cublas"


def _chunk_rows_for_k(O: int, K: int) -> int:
    raw = max(32, _MAX_TEMP_DEQUANT_BYTES // (2 * max(1, K)))
    aligned = (raw // 32) * 32
    return min(O, max(32, aligned))


def _clamp_f16(t: torch.Tensor) -> torch.Tensor:
    return torch.clamp(t, -65504.0, 65504.0)


def _prepare_out_2d(
    out_f16: Optional[torch.Tensor], M: int, O: int, dev: torch.device
) -> torch.Tensor:
    if out_f16 is None:
        return torch.empty((M, O), dtype=torch.float16, device=dev)
    if out_f16.dim() != 2 or out_f16.shape != (M, O) or out_f16.dtype != torch.float16 or out_f16.device != dev or not out_f16.is_contiguous():
        raise ValueError(f"out_f16 must be contiguous [{M}, {O}] float16 on {dev}")
    return out_f16


def gemm_q2_arm10_f16(w: Q2Arm10Tensor, x_f16: torch.Tensor, out_f16: Optional[torch.Tensor] = None) -> torch.Tensor:
    if x_f16.dim() == 1:
        out = torch.empty((w.out_dim,), dtype=torch.float16, device=x_f16.device) if out_f16 is None else out_f16
        _C.gemv_q2_arm10_f16(w.weights, w.scales_f16, x_f16.contiguous(), out, w.out_dim, w.in_dim)
        return out
    if x_f16.dim() != 2:
        raise ValueError("gemm_q2_arm10_f16 expects 1D or 2D activation")

    M, K = x_f16.shape
    if M <= 0 or K != w.in_dim:
        raise ValueError(f"Invalid shape [{M}, {K}] for in_dim={w.in_dim}")
    x_c = x_f16.contiguous()
    out = _prepare_out_2d(out_f16, M, w.out_dim, x_c.device)
    if M == 1:
        _C.gemv_q2_arm10_f16(w.weights, w.scales_f16, x_c.view(-1), out.view(-1), w.out_dim, w.in_dim)
        return out

    if triton_available(x_c.device) and M >= 16 and (K % 64 == 0 or K >= 64):
        BLOCK_M = 16 if M < 32 else 32
        BLOCK_N = 32
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(w.out_dim, BLOCK_N))
        _triton_gemm_q2_arm10_kernel[grid](
            x_c,
            w.weights,
            w.scales_f16,
            out,
            M,
            w.out_dim,
            K,
            w.k_bytes,
            x_c.stride(0),
            x_c.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out

    chunk = _chunk_rows_for_k(w.out_dim, K)
    w_tmp = torch.empty((chunk, K), dtype=torch.float16, device=x_c.device)
    for r0 in range(0, w.out_dim, chunk):
        rc = min(chunk, w.out_dim - r0)
        wv = w_tmp[:rc]
        _C.dequant_q2_arm10_to_f16(w.weights, w.scales_f16, wv, r0, rc, w.out_dim, K)
        # torch.matmul accumulates in FP32 by default on FP16 inputs for Turing/Ada Tensor Cores
        out[:, r0 : r0 + rc].copy_(_clamp_f16(torch.matmul(x_c, wv.t())))
    return out


def gemm_q2_arm7_m8_f16(w: Q2Arm7M8Tensor, x_f16: torch.Tensor, out_f16: Optional[torch.Tensor] = None) -> torch.Tensor:
    if x_f16.dim() == 1:
        out = torch.empty((w.out_dim,), dtype=torch.float16, device=x_f16.device) if out_f16 is None else out_f16
        _C.gemv_q2_arm7_m8_f16(w.weights, w.polarity_i32, w.scales_f16, x_f16.contiguous(), out, w.out_dim, w.in_dim)
        return out
    if x_f16.dim() != 2:
        raise ValueError("gemm_q2_arm7_m8_f16 expects 1D or 2D activation")

    M, K = x_f16.shape
    if M <= 0 or K != w.in_dim:
        raise ValueError(f"Invalid shape [{M}, {K}] for in_dim={w.in_dim}")
    x_c = x_f16.contiguous()
    out = _prepare_out_2d(out_f16, M, w.out_dim, x_c.device)
    if M == 1:
        _C.gemv_q2_arm7_m8_f16(w.weights, w.polarity_i32, w.scales_f16, x_c.view(-1), out.view(-1), w.out_dim, w.in_dim)
        return out

    if triton_available(x_c.device) and M >= 16 and (K % 64 == 0 or K >= 64):
        BLOCK_M = 16 if M < 32 else 32
        BLOCK_N = 32
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(w.out_dim, BLOCK_N))
        _triton_gemm_q2_arm7_m8_kernel[grid](
            x_c,
            w.weights,
            w.polarity_i32,
            w.scales_f16,
            out,
            M,
            w.out_dim,
            K,
            w.k_bytes,
            w.k_groups,
            x_c.stride(0),
            x_c.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out

    chunk = _chunk_rows_for_k(w.out_dim, K)
    w_tmp = torch.empty((chunk, K), dtype=torch.float16, device=x_c.device)
    for r0 in range(0, w.out_dim, chunk):
        rc = min(chunk, w.out_dim - r0)
        wv = w_tmp[:rc]
        _C.dequant_q2_arm7_m8_to_f16(w.weights, w.polarity_i32, w.scales_f16, wv, r0, rc, w.out_dim, K)
        out[:, r0 : r0 + rc].copy_(_clamp_f16(torch.matmul(x_c, wv.t())))
    return out


def gemm_q2_sparse_row_f16(
    w: Q2SparseRowTensor, x_f16: torch.Tensor, out_f16: Optional[torch.Tensor] = None
) -> torch.Tensor:
    if x_f16.dim() != 2:
        raise ValueError("gemm_q2_sparse_row_f16 expects 2D [M, K] activation")
    M, K = x_f16.shape
    if M <= 0 or K != w.in_dim:
        raise ValueError(f"Invalid shape [{M}, {K}] for in_dim={w.in_dim}")
    x_c = x_f16.contiguous()
    out = _prepare_out_2d(out_f16, M, w.out_dim, x_c.device)

    if triton_available(x_c.device) and M >= 16 and (K % 64 == 0 or K >= 64):
        BLOCK_M = 16 if M < 32 else 32
        BLOCK_N = 32
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(w.out_dim, BLOCK_N))
        _triton_gemm_q2_sparse_row_kernel[grid](
            x_c,
            w.weights,
            w.scales_f16,
            out,
            M,
            w.out_dim,
            K,
            w.row_stride,
            x_c.stride(0),
            x_c.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out

    chunk = _chunk_rows_for_k(w.out_dim, K)
    w_tmp = torch.empty((chunk, K), dtype=torch.float16, device=x_c.device)
    for r0 in range(0, w.out_dim, chunk):
        rc = min(chunk, w.out_dim - r0)
        wv = w_tmp[:rc]
        _C.dequant_q2_sparse_row_to_f16(w.weights, w.scales_f16, wv, r0, rc, w.out_dim, K, w.row_stride)
        out[:, r0 : r0 + rc].copy_(_clamp_f16(torch.matmul(x_c, wv.t())))
    return out


def _select_g256_triton_cfg(M: int, O: int) -> tuple[int, int, int, int]:
    block_m = 16 if M <= 16 else (32 if M <= 32 else 64)
    block_n = 64 if (O >= 64 and O % 64 == 0) else 32
    num_warps = 4
    # num_stages=2 minimizes register and shared-memory pressure for gate/down/qkog tiles.
    num_stages = 2
    return block_m, block_n, num_warps, num_stages


def gemm_q2_arm10_g256_f16(w: Q2Arm10Tensor, x_f16: torch.Tensor, out_f16: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Fused Triton W2A16 g=256 Tensor-Core GEMM with coalesced CUDA dequant + cuBLAS fallback."""
    if x_f16.dim() == 1:
        out = torch.empty((w.out_dim,), dtype=torch.float16, device=x_f16.device) if out_f16 is None else out_f16
        if w.is_prmt_u32:
            _C.gemv_q2_arm10_g256_prmt_f16(w.weights, w.scales_f16, x_f16.contiguous(), out, w.out_dim, w.in_dim)
        else:
            _C.gemv_q2_arm10_g256_f16(w.weights, w.scales_f16, x_f16.contiguous(), out, w.out_dim, w.in_dim)
        return out
    M, K = x_f16.shape
    x_c = x_f16.contiguous()
    out = _prepare_out_2d(out_f16, M, w.out_dim, x_c.device)
    if M == 1:
        if w.is_prmt_u32:
            _C.gemv_q2_arm10_g256_prmt_f16(w.weights, w.scales_f16, x_c.view(-1), out.view(-1), w.out_dim, w.in_dim)
        else:
            _C.gemv_q2_arm10_g256_f16(w.weights, w.scales_f16, x_c.view(-1), out.view(-1), w.out_dim, w.in_dim)
        return out

    if triton_available(x_c.device) and M >= 2 and (K % 256 == 0):
        block_m, block_n, num_warps, num_stages = _select_g256_triton_cfg(M, w.out_dim)
        grid = (triton.cdiv(M, block_m) * triton.cdiv(w.out_dim, block_n),)
        k_stride_n = (K // 16) if w.is_prmt_u32 else w.k_bytes
        _triton_gemm_q2_arm10_g256_kernel[grid](
            x_c,
            w.weights,
            w.scales_f16,
            out,
            M,
            w.out_dim,
            K,
            k_stride_n,
            K // 256,
            x_c.stride(0),
            x_c.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=64,
            GROUP_SIZE_M=8,
            IS_PRMT=w.is_prmt_u32,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out

    chunk = _chunk_rows_for_k(w.out_dim, K)
    w_tmp = torch.empty((chunk, K), dtype=torch.float16, device=x_c.device)
    deq_fn = _C.dequant_q2_arm10_g256_prmt_to_f16 if w.is_prmt_u32 else _C.dequant_q2_arm10_g256_to_f16
    for r0 in range(0, w.out_dim, chunk):
        rc = min(chunk, w.out_dim - r0)
        wv = w_tmp[:rc]
        deq_fn(w.weights, w.scales_f16, wv, r0, rc, w.out_dim, K)
        out[:, r0 : r0 + rc].copy_(_clamp_f16(torch.matmul(x_c, wv.t())))
    return out


def gemm_q2_arm7_m8_g256_f16(w: Q2Arm7M8Tensor, x_f16: torch.Tensor, out_f16: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Fused Triton W2A16 g=256 Arm 7 m=8 Tensor-Core GEMM with coalesced CUDA dequant + cuBLAS fallback."""
    if x_f16.dim() == 1:
        out = torch.empty((w.out_dim,), dtype=torch.float16, device=x_f16.device) if out_f16 is None else out_f16
        if w.is_prmt_u32:
            _C.gemv_q2_arm7_m8_g256_prmt_f16(w.weights, w.polarity_i32, w.scales_f16, x_f16.contiguous(), out, w.out_dim, w.in_dim)
        else:
            _C.gemv_q2_arm7_m8_g256_f16(w.weights, w.polarity_i32, w.scales_f16, x_f16.contiguous(), out, w.out_dim, w.in_dim)
        return out
    M, K = x_f16.shape
    x_c = x_f16.contiguous()
    out = _prepare_out_2d(out_f16, M, w.out_dim, x_c.device)
    if M == 1:
        if w.is_prmt_u32:
            _C.gemv_q2_arm7_m8_g256_prmt_f16(w.weights, w.polarity_i32, w.scales_f16, x_c.view(-1), out.view(-1), w.out_dim, w.in_dim)
        else:
            _C.gemv_q2_arm7_m8_g256_f16(w.weights, w.polarity_i32, w.scales_f16, x_c.view(-1), out.view(-1), w.out_dim, w.in_dim)
        return out

    if triton_available(x_c.device) and M >= 2 and (K % 256 == 0):
        block_m, block_n, num_warps, num_stages = _select_g256_triton_cfg(M, w.out_dim)
        grid = (triton.cdiv(M, block_m) * triton.cdiv(w.out_dim, block_n),)
        k_stride_n = (K // 16) if w.is_prmt_u32 else w.k_bytes
        _triton_gemm_q2_arm7_m8_g256_kernel[grid](
            x_c,
            w.weights,
            w.polarity_i32,
            w.scales_f16,
            out,
            M,
            w.out_dim,
            K,
            k_stride_n,
            w.k_groups,
            K // 256,
            x_c.stride(0),
            x_c.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=64,
            GROUP_SIZE_M=8,
            IS_PRMT=w.is_prmt_u32,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out

    chunk = _chunk_rows_for_k(w.out_dim, K)
    w_tmp = torch.empty((chunk, K), dtype=torch.float16, device=x_c.device)
    deq_fn = _C.dequant_q2_arm7_m8_g256_prmt_to_f16 if w.is_prmt_u32 else _C.dequant_q2_arm7_m8_g256_to_f16
    for r0 in range(0, w.out_dim, chunk):
        rc = min(chunk, w.out_dim - r0)
        wv = w_tmp[:rc]
        deq_fn(w.weights, w.polarity_i32, w.scales_f16, wv, r0, rc, w.out_dim, K)
        out[:, r0 : r0 + rc].copy_(_clamp_f16(torch.matmul(x_c, wv.t())))
    return out


def _select_g256_int8_triton_cfg(M: int, O: int) -> tuple[int, int, int, int]:
    block_m = 16 if M <= 16 else (32 if M <= 32 else 64)
    if O >= 128 and O % 128 == 0 and M >= 64:
        block_n = 128
    elif O >= 64 and O % 64 == 0:
        block_n = 64
    else:
        block_n = 32
    return block_m, block_n, 4, 2


def quant_f16_to_q8_g256(
    x_f16: torch.Tensor,
    out_aq: Optional[torch.Tensor] = None,
    out_sa: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row, per-g=256 symmetric INT8 activation quantizer with NaN propagation."""
    if x_f16.dim() != 2:
        raise ValueError("quant_f16_to_q8_g256 expects 2D [M, K] activation")
    M, K = x_f16.shape
    if M <= 0 or K <= 0 or (K % 256) != 0:
        raise ValueError(f"Invalid shape [{M}, {K}] for g=256 quantization (K must be multiple of 256)")
    n_groups = K // 256
    dev = x_f16.device
    aq = torch.empty((M, K), dtype=torch.int8, device=dev) if out_aq is None else out_aq
    sa = torch.empty((M, n_groups), dtype=torch.float16, device=dev) if out_sa is None else out_sa
    if aq.shape != (M, K) or aq.dtype != torch.int8 or aq.device != dev or not aq.is_contiguous():
        raise ValueError(f"out_aq must be contiguous [{M}, {K}] int8 on {dev}")
    if sa.shape != (M, n_groups) or sa.dtype != torch.float16 or sa.device != dev or not sa.is_contiguous():
        raise ValueError(f"out_sa must be contiguous [{M}, {n_groups}] float16 on {dev}")

    grid = (M * n_groups,)
    _triton_quant_f16_to_q8_g256_kernel[grid](
        x_f16,
        aq,
        sa,
        n_groups,
        x_f16.stride(0),
        x_f16.stride(1),
        aq.stride(0),
        aq.stride(1),
        sa.stride(0),
        sa.stride(1),
        BLOCK=256,
        num_warps=4,
    )
    return aq, sa


def gemm_q2_arm10_g256_int8_f16(
    w: Q2Arm10Tensor,
    aq_i8: torch.Tensor,
    sa_f16: torch.Tensor,
    out_f16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Triton W2A8 INT8 Tensor-Core g=256 GEMM (exact {-10,-3,+3,+10} * 0.1 grid)."""
    if aq_i8.dim() != 2 or sa_f16.dim() != 2:
        raise ValueError("gemm_q2_arm10_g256_int8_f16 expects 2D [M, K] aq_i8 and [M, K//256] sa_f16")
    M, K = aq_i8.shape
    if M <= 0 or K != w.in_dim or (K % 256) != 0:
        raise ValueError(f"Invalid shape [{M}, {K}] for in_dim={w.in_dim}")
    n_groups = K // 256
    if sa_f16.shape != (M, n_groups):
        raise ValueError(f"sa_f16 shape {tuple(sa_f16.shape)} != ({M}, {n_groups})")
    out = _prepare_out_2d(out_f16, M, w.out_dim, aq_i8.device)

    block_m, block_n, num_warps, num_stages = _select_g256_int8_triton_cfg(M, w.out_dim)
    grid = (triton.cdiv(M, block_m) * triton.cdiv(w.out_dim, block_n),)
    k_stride_n = (K // 16) if w.is_prmt_u32 else w.k_bytes
    _triton_gemm_q2_arm10_g256_int8_kernel[grid](
        aq_i8,
        sa_f16,
        w.weights,
        w.scales_f16,
        out,
        M,
        w.out_dim,
        K,
        k_stride_n,
        n_groups,
        aq_i8.stride(0),
        aq_i8.stride(1),
        sa_f16.stride(0),
        sa_f16.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=64,
        GROUP_SIZE_M=8,
        IS_PRMT=w.is_prmt_u32,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def gemm_q2_arm7_m8_g256_int8_f16(
    w: Q2Arm7M8Tensor,
    aq_i8: torch.Tensor,
    sa_f16: torch.Tensor,
    out_f16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Triton W2A8 INT8 Tensor-Core g=256 Arm 7 m=8 GEMM (exact {-13,0,+6,+16}*sgn * 1/16 grid)."""
    if aq_i8.dim() != 2 or sa_f16.dim() != 2:
        raise ValueError("gemm_q2_arm7_m8_g256_int8_f16 expects 2D [M, K] aq_i8 and [M, K//256] sa_f16")
    M, K = aq_i8.shape
    if M <= 0 or K != w.in_dim or (K % 256) != 0:
        raise ValueError(f"Invalid shape [{M}, {K}] for in_dim={w.in_dim}")
    n_groups = K // 256
    if sa_f16.shape != (M, n_groups):
        raise ValueError(f"sa_f16 shape {tuple(sa_f16.shape)} != ({M}, {n_groups})")
    out = _prepare_out_2d(out_f16, M, w.out_dim, aq_i8.device)

    block_m, block_n, num_warps, num_stages = _select_g256_int8_triton_cfg(M, w.out_dim)
    grid = (triton.cdiv(M, block_m) * triton.cdiv(w.out_dim, block_n),)
    k_stride_n = (K // 16) if w.is_prmt_u32 else w.k_bytes
    _triton_gemm_q2_arm7_m8_g256_int8_kernel[grid](
        aq_i8,
        sa_f16,
        w.weights,
        w.polarity_i32,
        w.scales_f16,
        out,
        M,
        w.out_dim,
        K,
        k_stride_n,
        w.k_groups,
        n_groups,
        aq_i8.stride(0),
        aq_i8.stride(1),
        sa_f16.stride(0),
        sa_f16.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=64,
        GROUP_SIZE_M=8,
        IS_PRMT=w.is_prmt_u32,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def swiglu_clamp_f16(
    gate: torch.Tensor,
    up: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-pass fused SwiGLU + FP16 clamp with NaN propagation."""
    if gate.shape != up.shape or gate.dtype != torch.float16 or up.dtype != torch.float16:
        raise ValueError("swiglu_clamp_f16 expects matching float16 gate and up tensors")
    if out is None:
        out = torch.empty_like(gate)
    elif out.shape != gate.shape or out.dtype != torch.float16 or out.device != gate.device or not out.is_contiguous():
        raise ValueError("swiglu_clamp_f16 out must be contiguous matching float16 tensor")
    if triton_available(gate.device) and gate.is_contiguous() and up.is_contiguous():
        n = gate.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _triton_swiglu_clamp_f16_kernel[grid](gate, up, out, n, BLOCK=BLOCK, num_warps=4)
        return out
    out.copy_(_clamp_f16(torch.nn.functional.silu(gate) * up))
    return out
