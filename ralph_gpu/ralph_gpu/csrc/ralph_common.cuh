#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ralph {

constexpr float FP16_CLAMP_MAX = 65504.0f;

__device__ __forceinline__ bool is_nan_f32(float v) {
    return (__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool is_finite_f32(float v) {
    return (__float_as_uint(v) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ __half clamp_f16(float v) {
    if (is_nan_f32(v)) {
        return __float2half_rn(v);
    }
    float c = fminf(FP16_CLAMP_MAX, fmaxf(-FP16_CLAMP_MAX, v));
    return __float2half_rn(c);
}

// Branchless 3-ALU IEEE-754 decode for Arm 10: {0:-1.0, 1:-0.30, 2:+0.30, 3:+1.0}
__device__ __forceinline__ float decode_arm10_u2(uint32_t c) {
    uint32_t is_inner = (c ^ (c >> 1u)) & 1u;
    float mag = is_inner ? 0.30f : 1.0f;
    uint32_t sign_bit = ((~c) & 2u) << 30u;
    return __uint_as_float(__float_as_uint(mag) | sign_bit);
}

// Register-predicated exact decode for Arm 7 positive grid: {0:-0.8125, 1:0.0, 2:+0.375, 3:+1.0}
__device__ __forceinline__ float decode_arm7_pos_u2(uint32_t c) {
    return (c == 0u) ? -0.8125f : ((c == 2u) ? 0.375f : ((c == 3u) ? 1.0f : 0.0f));
}

// Exact integer codebooks for single-cycle prmt.b32 (__byte_perm) + signed __dp4a:
//   Arm 10: {-1.0, -0.30, +0.30, +1.0}  = {-10, -3, +3, +10} * 0.1f
//   Arm 7+: {-0.8125, 0.0, +0.375, +1.0} = {-13, 0, +6, +16} * 0.0625f
constexpr uint32_t LUT_ARM10_I8 = 0x0A03FDF6u;
constexpr uint32_t LUT_ARM7_I8  = 0x100600F3u;
constexpr float ARM10_I8_SCALE  = 0.1f;
constexpr float ARM7_I8_SCALE   = 0.0625f;

// Signed int8 dot product over 16 prmt-packed 2-bit weights and 4 int8x4 activations.
__device__ __forceinline__ int32_t dot16_arm10_prmt(uint32_t w, const int32_t* x4) {
    int32_t w0 = static_cast<int32_t>(__byte_perm(LUT_ARM10_I8, 0u,  w        & 0x3333u));
    int32_t w1 = static_cast<int32_t>(__byte_perm(LUT_ARM10_I8, 0u, (w >>  2) & 0x3333u));
    int32_t w2 = static_cast<int32_t>(__byte_perm(LUT_ARM10_I8, 0u, (w >> 16) & 0x3333u));
    int32_t w3 = static_cast<int32_t>(__byte_perm(LUT_ARM10_I8, 0u, (w >> 18) & 0x3333u));
    int32_t dot = __dp4a(w0, x4[0], 0);
    dot = __dp4a(w1, x4[1], dot);
    dot = __dp4a(w2, x4[2], dot);
    dot = __dp4a(w3, x4[3], dot);
    return dot;
}

// Signed int8 dot product over 16 prmt-packed Arm 7 m=8 weights (2 polarity groups of 8).
__device__ __forceinline__ int32_t dot16_arm7_m8_prmt(
    uint32_t w, uint32_t p0, uint32_t p1, int lane, const int32_t* x4
) {
    int32_t w0 = static_cast<int32_t>(__byte_perm(LUT_ARM7_I8, 0u,  w        & 0x3333u));
    int32_t w1 = static_cast<int32_t>(__byte_perm(LUT_ARM7_I8, 0u, (w >>  2) & 0x3333u));
    int32_t w2 = static_cast<int32_t>(__byte_perm(LUT_ARM7_I8, 0u, (w >> 16) & 0x3333u));
    int32_t w3 = static_cast<int32_t>(__byte_perm(LUT_ARM7_I8, 0u, (w >> 18) & 0x3333u));
    int32_t d0 = __dp4a(w1, x4[1], __dp4a(w0, x4[0], 0));
    int32_t m0 = -static_cast<int32_t>((p0 >> lane) & 1u);
    d0 = (d0 ^ m0) - m0;
    int32_t d1 = __dp4a(w3, x4[3], __dp4a(w2, x4[2], 0));
    int32_t m1 = -static_cast<int32_t>((p1 >> lane) & 1u);
    d1 = (d1 ^ m1) - m1;
    return d0 + d1;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    float other;
    other = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v = fmaxf(v, other);
    other = __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v = fmaxf(v, other);
    other = __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v = fmaxf(v, other);
    other = __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v = fmaxf(v, other);
    other = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return fmaxf(v, other);
}

// Expert-slice helpers: zero-overhead pointer offsets (identity for dense models,
// usable for batched expert routing in MoE models).
struct ExpertSlice {
    int64_t weight_byte_offset;
    int64_t scale_elem_offset;
    int64_t pol_u32_offset;
};

__host__ __device__ __forceinline__ ExpertSlice expert_slice_arm10(
    int64_t expert_id,
    int64_t w_stride_bytes,
    int64_t s_stride_elems
) {
    return ExpertSlice{expert_id * w_stride_bytes, expert_id * s_stride_elems, 0};
}

__host__ __device__ __forceinline__ ExpertSlice expert_slice_arm7(
    int64_t expert_id,
    int64_t w_stride_bytes,
    int64_t p_stride_u32s,
    int64_t s_stride_elems
) {
    return ExpertSlice{expert_id * w_stride_bytes, expert_id * s_stride_elems, expert_id * p_stride_u32s};
}

__host__ __device__ __forceinline__ ExpertSlice expert_slice_sparse(
    int64_t expert_id,
    int64_t w_stride_bytes,
    int64_t s_stride_elems
) {
    return ExpertSlice{expert_id * w_stride_bytes, expert_id * s_stride_elems, 0};
}

}  // namespace ralph
