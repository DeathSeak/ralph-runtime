#include "ralph_common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace ralph {

constexpr int MAX_SMEM_X_ELEMS = 8192;

// +1 float padding per 16 floats avoids 16-way bank conflicts during j * 16 vectorized loads
#define SMEM_X_PAD(k) ((k) + ((k) >> 4))

// ==============================================================================
// 1. Q2_ARM10 Decode GEMV: weights[n_tiles][K/4][32] + scales_f16[O_pad]
// ==============================================================================

template <int SK, bool USE_SMEM_X>
__global__ void gemv_q2_arm10_kernel(
    const uint8_t* __restrict__ weights,
    const __half* __restrict__ scales_f16,
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t K
) {
    extern __shared__ float smem_x[];
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);  // 0..31 -> output row inside tile
    const int warp = static_cast<int>(threadIdx.y);  // 0..SK-1 -> K-split warp
    const int tid = warp * 32 + lane;
    constexpr int TOTAL_THREADS = SK * 32;

    if constexpr (USE_SMEM_X) {
        for (int64_t k = tid; k < K; k += TOTAL_THREADS) {
            smem_x[k] = __half2float(__ldg(&x_f16[k]));
        }
        __syncthreads();
    }

    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t row = tile * 32 + lane;
    const int64_t k_bytes = K >> 2;
    const uint8_t* tile_w = weights + (tile * k_bytes) * 32;

    float acc = 0.0f;
    int64_t kb = warp;
    for (; kb + SK < k_bytes; kb += 2 * SK) {
        uint8_t b0 = __ldg(&tile_w[kb * 32 + lane]);
        uint8_t b1 = __ldg(&tile_w[(kb + SK) * 32 + lane]);
        int64_t k0 = kb << 2;
        int64_t k1 = (kb + SK) << 2;
        float x0, x1, x2, x3, y0, y1, y2, y3;
        if constexpr (USE_SMEM_X) {
            x0 = smem_x[k0];     x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
            y0 = smem_x[k1];     y1 = smem_x[k1 + 1]; y2 = smem_x[k1 + 2]; y3 = smem_x[k1 + 3];
        } else {
            x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
            x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
            y0 = __half2float(__ldg(&x_f16[k1]));     y1 = __half2float(__ldg(&x_f16[k1 + 1]));
            y2 = __half2float(__ldg(&x_f16[k1 + 2])); y3 = __half2float(__ldg(&x_f16[k1 + 3]));
        }
        uint32_t u0 = static_cast<uint32_t>(b0);
        uint32_t u1 = static_cast<uint32_t>(b1);
        acc = fmaf(decode_arm10_u2(u0 & 3u), x0, acc);
        acc = fmaf(decode_arm10_u2((u0 >> 2u) & 3u), x1, acc);
        acc = fmaf(decode_arm10_u2((u0 >> 4u) & 3u), x2, acc);
        acc = fmaf(decode_arm10_u2((u0 >> 6u) & 3u), x3, acc);
        acc = fmaf(decode_arm10_u2(u1 & 3u), y0, acc);
        acc = fmaf(decode_arm10_u2((u1 >> 2u) & 3u), y1, acc);
        acc = fmaf(decode_arm10_u2((u1 >> 4u) & 3u), y2, acc);
        acc = fmaf(decode_arm10_u2((u1 >> 6u) & 3u), y3, acc);
    }
    if (kb < k_bytes) {
        uint8_t b = __ldg(&tile_w[kb * 32 + lane]);
        int64_t k0 = kb << 2;
        float x0, x1, x2, x3;
        if constexpr (USE_SMEM_X) {
            x0 = smem_x[k0]; x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
        } else {
            x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
            x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
        }
        uint32_t u = static_cast<uint32_t>(b);
        acc = fmaf(decode_arm10_u2(u & 3u), x0, acc);
        acc = fmaf(decode_arm10_u2((u >> 2u) & 3u), x1, acc);
        acc = fmaf(decode_arm10_u2((u >> 4u) & 3u), x2, acc);
        acc = fmaf(decode_arm10_u2((u >> 6u) & 3u), x3, acc);
    }

    smem_red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sum = smem_red[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            sum += smem_red[s][lane];
        }
        float sc = __half2float(__ldg(&scales_f16[row]));
        out_f16[row] = clamp_f16(sum * sc);
    }
}

template <int SK, bool USE_SMEM_X>
__global__ void gemv_q2_arm10_splitk_kernel(
    const uint8_t* __restrict__ weights,
    const __half* __restrict__ x_f16,
    float* __restrict__ partial_f32,
    int64_t O,
    int64_t K,
    int64_t split_k
) {
    extern __shared__ float smem_x[];
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid = warp * 32 + lane;
    constexpr int TOTAL_THREADS = SK * 32;

    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t sp = static_cast<int64_t>(blockIdx.y);
    const int64_t row = tile * 32 + lane;
    const int64_t k_bytes = K >> 2;
    const int64_t kb_start = (k_bytes * sp) / split_k;
    const int64_t kb_end = (k_bytes * (sp + 1)) / split_k;
    const int64_t k_start = kb_start << 2;
    const int64_t slice_k = (kb_end - kb_start) << 2;

    if constexpr (USE_SMEM_X) {
        for (int64_t k = tid; k < slice_k; k += TOTAL_THREADS) {
            smem_x[k] = __half2float(__ldg(&x_f16[k_start + k]));
        }
        __syncthreads();
    }

    const uint8_t* tile_w = weights + (tile * k_bytes) * 32;
    float acc = 0.0f;
    int64_t kb = kb_start + warp;
    for (; kb + SK < kb_end; kb += 2 * SK) {
        uint8_t b0 = __ldg(&tile_w[kb * 32 + lane]);
        uint8_t b1 = __ldg(&tile_w[(kb + SK) * 32 + lane]);
        int64_t k0 = (kb << 2) - (USE_SMEM_X ? k_start : 0);
        int64_t k1 = ((kb + SK) << 2) - (USE_SMEM_X ? k_start : 0);
        float x0, x1, x2, x3, y0, y1, y2, y3;
        if constexpr (USE_SMEM_X) {
            x0 = smem_x[k0];     x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
            y0 = smem_x[k1];     y1 = smem_x[k1 + 1]; y2 = smem_x[k1 + 2]; y3 = smem_x[k1 + 3];
        } else {
            x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
            x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
            y0 = __half2float(__ldg(&x_f16[k1]));     y1 = __half2float(__ldg(&x_f16[k1 + 1]));
            y2 = __half2float(__ldg(&x_f16[k1 + 2])); y3 = __half2float(__ldg(&x_f16[k1 + 3]));
        }
        uint32_t u0 = static_cast<uint32_t>(b0);
        uint32_t u1 = static_cast<uint32_t>(b1);
        acc = fmaf(decode_arm10_u2(u0 & 3u), x0, acc);
        acc = fmaf(decode_arm10_u2((u0 >> 2u) & 3u), x1, acc);
        acc = fmaf(decode_arm10_u2((u0 >> 4u) & 3u), x2, acc);
        acc = fmaf(decode_arm10_u2((u0 >> 6u) & 3u), x3, acc);
        acc = fmaf(decode_arm10_u2(u1 & 3u), y0, acc);
        acc = fmaf(decode_arm10_u2((u1 >> 2u) & 3u), y1, acc);
        acc = fmaf(decode_arm10_u2((u1 >> 4u) & 3u), y2, acc);
        acc = fmaf(decode_arm10_u2((u1 >> 6u) & 3u), y3, acc);
    }
    if (kb < kb_end) {
        uint8_t b = __ldg(&tile_w[kb * 32 + lane]);
        int64_t k0 = (kb << 2) - (USE_SMEM_X ? k_start : 0);
        float x0, x1, x2, x3;
        if constexpr (USE_SMEM_X) {
            x0 = smem_x[k0]; x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
        } else {
            x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
            x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
        }
        uint32_t u = static_cast<uint32_t>(b);
        acc = fmaf(decode_arm10_u2(u & 3u), x0, acc);
        acc = fmaf(decode_arm10_u2((u >> 2u) & 3u), x1, acc);
        acc = fmaf(decode_arm10_u2((u >> 4u) & 3u), x2, acc);
        acc = fmaf(decode_arm10_u2((u >> 6u) & 3u), x3, acc);
    }

    smem_red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sum = smem_red[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            sum += smem_red[s][lane];
        }
        partial_f32[sp * O + row] = sum;
    }
}

__global__ void gemv_q2_splitk_reduce_kernel(
    const float* __restrict__ partial_f32,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t split_k
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;
    if (row >= O) return;
    float sum = 0.0f;
    for (int64_t sp = 0; sp < split_k; ++sp) {
        sum += __ldg(&partial_f32[sp * O + row]);
    }
    float sc = __half2float(__ldg(&scales_f16[row]));
    out_f16[row] = clamp_f16(sum * sc);
}

void launch_gemv_q2_arm10_f16(
    const uint8_t* weights,
    const __half* scales_f16,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K,
    int64_t expert_offset_w,
    int64_t expert_offset_s,
    float* partial_f32,
    int64_t split_k
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const uint8_t* w_ptr = weights + expert_offset_w;
    const __half* s_ptr = scales_f16 + expert_offset_s;
    int64_t n_tiles = (O + 31) / 32;

    if (split_k > 1 && partial_f32 != nullptr) {
        int64_t k_bytes = K >> 2;
        int64_t max_slice_kb = (k_bytes + split_k - 1) / split_k;
        int64_t max_slice_k = max_slice_kb << 2;
        dim3 grid_sp(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(split_k), 1);
        dim3 block_sp(32, 8, 1);
        if (max_slice_k <= MAX_SMEM_X_ELEMS) {
            size_t smem_bytes = static_cast<size_t>(max_slice_k) * sizeof(float);
            gemv_q2_arm10_splitk_kernel<8, true><<<grid_sp, block_sp, smem_bytes, stream>>>(
                w_ptr, x_f16, partial_f32, O, K, split_k
            );
        } else {
            gemv_q2_arm10_splitk_kernel<8, false><<<grid_sp, block_sp, 0, stream>>>(
                w_ptr, x_f16, partial_f32, O, K, split_k
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        gemv_q2_splitk_reduce_kernel<<<static_cast<unsigned int>(n_tiles), 32, 0, stream>>>(
            partial_f32, s_ptr, out_f16, O, split_k
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);

    if (K <= MAX_SMEM_X_ELEMS) {
        size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
        if (K <= 1024) {
            dim3 block(32, 8, 1);
            gemv_q2_arm10_kernel<8, true><<<grid, block, smem_bytes, stream>>>(w_ptr, s_ptr, x_f16, out_f16, O, K);
        } else {
            dim3 block(32, 16, 1);
            gemv_q2_arm10_kernel<16, true><<<grid, block, smem_bytes, stream>>>(w_ptr, s_ptr, x_f16, out_f16, O, K);
        }
    } else {
        dim3 block(32, 16, 1);
        gemv_q2_arm10_kernel<16, false><<<grid, block, 0, stream>>>(w_ptr, s_ptr, x_f16, out_f16, O, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 2. Q2_ARM7_M8 Decode GEMV + Combined QKOG + V Single-Launch Kernel
// ==============================================================================

template <int SK, bool USE_SMEM_X>
__global__ void gemv_q2_arm7_m8_kernel(
    const uint8_t* __restrict__ weights,
    const uint32_t* __restrict__ polarity_u32,
    const __half* __restrict__ scales_f16,
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t K
) {
    extern __shared__ float smem_x[];
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid = warp * 32 + lane;
    constexpr int TOTAL_THREADS = SK * 32;

    if constexpr (USE_SMEM_X) {
        for (int64_t k = tid; k < K; k += TOTAL_THREADS) {
            smem_x[k] = __half2float(__ldg(&x_f16[k]));
        }
        __syncthreads();
    }

    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t row = tile * 32 + lane;
    const int64_t k_bytes = K >> 2;
    const int64_t k_groups = K >> 3;
    const uint8_t* tile_w = weights + (tile * k_bytes) * 32;
    const uint32_t* tile_p = polarity_u32 + tile * k_groups;

    float acc = 0.0f;
    for (int64_t g = warp; g < k_groups; g += SK) {
        uint32_t pword = __ldg(&tile_p[g]);
        uint8_t b0 = __ldg(&tile_w[(2 * g) * 32 + lane]);
        uint8_t b1 = __ldg(&tile_w[(2 * g + 1) * 32 + lane]);
        int64_t k0 = g << 3;

        float x0, x1, x2, x3, x4, x5, x6, x7;
        if constexpr (USE_SMEM_X) {
            x0 = smem_x[k0 + 0]; x1 = smem_x[k0 + 1];
            x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
            x4 = smem_x[k0 + 4]; x5 = smem_x[k0 + 5];
            x6 = smem_x[k0 + 6]; x7 = smem_x[k0 + 7];
        } else {
            x0 = __half2float(__ldg(&x_f16[k0 + 0])); x1 = __half2float(__ldg(&x_f16[k0 + 1]));
            x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
            x4 = __half2float(__ldg(&x_f16[k0 + 4])); x5 = __half2float(__ldg(&x_f16[k0 + 5]));
            x6 = __half2float(__ldg(&x_f16[k0 + 6])); x7 = __half2float(__ldg(&x_f16[k0 + 7]));
        }

        float gdot = 0.0f;
        gdot = fmaf(decode_arm7_pos_u2(static_cast<uint32_t>(b0) & 3u), x0, gdot);
        gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 2u) & 3u), x1, gdot);
        gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 4u) & 3u), x2, gdot);
        gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 6u) & 3u), x3, gdot);
        gdot = fmaf(decode_arm7_pos_u2(static_cast<uint32_t>(b1) & 3u), x4, gdot);
        gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 2u) & 3u), x5, gdot);
        gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 4u) & 3u), x6, gdot);
        gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 6u) & 3u), x7, gdot);

        float sign = ((pword >> lane) & 1u) ? -1.0f : 1.0f;
        acc = fmaf(sign, gdot, acc);
    }

    smem_red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sum = smem_red[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            sum += smem_red[s][lane];
        }
        float sc = __half2float(__ldg(&scales_f16[row]));
        out_f16[row] = clamp_f16(sum * sc);
    }
}

template <bool USE_SMEM_X>
__global__ void fused_gemv_qkog_v_kernel(
    const uint8_t* __restrict__ qkog_w,
    const __half* __restrict__ qkog_s,
    const uint8_t* __restrict__ v_w,
    const uint32_t* __restrict__ v_p,
    const __half* __restrict__ v_s,
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_qkog,
    __half* __restrict__ out_v,
    int64_t O_qkog,
    int64_t O_v,
    int64_t n_tiles_qkog,
    int64_t K
) {
    extern __shared__ float smem_x[];
    constexpr int SK = 8;
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid = warp * 32 + lane;

    if constexpr (USE_SMEM_X) {
        for (int64_t k = tid; k < K; k += SK * 32) {
            smem_x[k] = __half2float(__ldg(&x_f16[k]));
        }
        __syncthreads();
    }

    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t k_bytes = K >> 2;

    if (bid < n_tiles_qkog) {
        const int64_t tile = bid;
        const int64_t row = tile * 32 + lane;
        const uint8_t* tile_w = qkog_w + (tile * k_bytes) * 32;
        float acc = 0.0f;
        for (int64_t kb = warp; kb < k_bytes; kb += SK) {
            uint8_t b = __ldg(&tile_w[kb * 32 + lane]);
            int64_t k0 = kb << 2;
            float x0, x1, x2, x3;
            if constexpr (USE_SMEM_X) {
                x0 = smem_x[k0]; x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
            } else {
                x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
                x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
            }
            uint32_t u = static_cast<uint32_t>(b);
            acc = fmaf(decode_arm10_u2(u & 3u), x0, acc);
            acc = fmaf(decode_arm10_u2((u >> 2u) & 3u), x1, acc);
            acc = fmaf(decode_arm10_u2((u >> 4u) & 3u), x2, acc);
            acc = fmaf(decode_arm10_u2((u >> 6u) & 3u), x3, acc);
        }
        smem_red[warp][lane] = acc;
        __syncthreads();
        if (warp == 0 && row < O_qkog) {
            float sum = smem_red[0][lane];
            #pragma unroll
            for (int s = 1; s < SK; ++s) sum += smem_red[s][lane];
            out_qkog[row] = clamp_f16(sum * __half2float(__ldg(&qkog_s[row])));
        }
    } else {
        const int64_t tile = bid - n_tiles_qkog;
        const int64_t row = tile * 32 + lane;
        const int64_t k_groups = K >> 3;
        const uint8_t* tile_w = v_w + (tile * k_bytes) * 32;
        const uint32_t* tile_p = v_p + tile * k_groups;
        float acc = 0.0f;
        for (int64_t g = warp; g < k_groups; g += SK) {
            uint32_t pword = __ldg(&tile_p[g]);
            uint8_t b0 = __ldg(&tile_w[(2 * g) * 32 + lane]);
            uint8_t b1 = __ldg(&tile_w[(2 * g + 1) * 32 + lane]);
            int64_t k0 = g << 3;
            float x0, x1, x2, x3, x4, x5, x6, x7;
            if constexpr (USE_SMEM_X) {
                x0 = smem_x[k0 + 0]; x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
                x4 = smem_x[k0 + 4]; x5 = smem_x[k0 + 5]; x6 = smem_x[k0 + 6]; x7 = smem_x[k0 + 7];
            } else {
                x0 = __half2float(__ldg(&x_f16[k0 + 0])); x1 = __half2float(__ldg(&x_f16[k0 + 1]));
                x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
                x4 = __half2float(__ldg(&x_f16[k0 + 4])); x5 = __half2float(__ldg(&x_f16[k0 + 5]));
                x6 = __half2float(__ldg(&x_f16[k0 + 6])); x7 = __half2float(__ldg(&x_f16[k0 + 7]));
            }
            float gdot = 0.0f;
            gdot = fmaf(decode_arm7_pos_u2(static_cast<uint32_t>(b0) & 3u), x0, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 2u) & 3u), x1, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 4u) & 3u), x2, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 6u) & 3u), x3, gdot);
            gdot = fmaf(decode_arm7_pos_u2(static_cast<uint32_t>(b1) & 3u), x4, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 2u) & 3u), x5, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 4u) & 3u), x6, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 6u) & 3u), x7, gdot);
            float sign = ((pword >> lane) & 1u) ? -1.0f : 1.0f;
            acc = fmaf(sign, gdot, acc);
        }
        smem_red[warp][lane] = acc;
        __syncthreads();
        if (warp == 0 && row < O_v) {
            float sum = smem_red[0][lane];
            #pragma unroll
            for (int s = 1; s < SK; ++s) sum += smem_red[s][lane];
            out_v[row] = clamp_f16(sum * __half2float(__ldg(&v_s[row])));
        }
    }
}

void launch_gemv_q2_arm7_m8_f16(
    const uint8_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K,
    int64_t expert_offset_w,
    int64_t expert_offset_p,
    int64_t expert_offset_s
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const uint8_t* w_ptr = weights + expert_offset_w;
    const uint32_t* p_ptr = polarity_u32 + expert_offset_p;
    const __half* s_ptr = scales_f16 + expert_offset_s;
    int64_t n_tiles = (O + 31) / 32;
    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);

    if (K <= MAX_SMEM_X_ELEMS) {
        size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
        if (K <= 1024) {
            dim3 block(32, 8, 1);
            gemv_q2_arm7_m8_kernel<8, true><<<grid, block, smem_bytes, stream>>>(w_ptr, p_ptr, s_ptr, x_f16, out_f16, O, K);
        } else {
            dim3 block(32, 16, 1);
            gemv_q2_arm7_m8_kernel<16, true><<<grid, block, smem_bytes, stream>>>(w_ptr, p_ptr, s_ptr, x_f16, out_f16, O, K);
        }
    } else {
        dim3 block(32, 16, 1);
        gemv_q2_arm7_m8_kernel<16, false><<<grid, block, 0, stream>>>(w_ptr, p_ptr, s_ptr, x_f16, out_f16, O, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fused_gemv_qkog_v_f16(
    const uint8_t* qkog_w,
    const __half* qkog_s,
    const uint8_t* v_w,
    const uint32_t* v_p,
    const __half* v_s,
    const __half* x_f16,
    __half* out_qkog,
    __half* out_v,
    int64_t O_qkog,
    int64_t O_v,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles_qkog = (O_qkog + 31) / 32;
    int64_t n_tiles_v = (O_v + 31) / 32;
    dim3 grid(static_cast<unsigned int>(n_tiles_qkog + n_tiles_v), 1, 1);
    dim3 block(32, 8, 1);
    if (K <= MAX_SMEM_X_ELEMS) {
        size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
        fused_gemv_qkog_v_kernel<true><<<grid, block, smem_bytes, stream>>>(
            qkog_w, qkog_s, v_w, v_p, v_s, x_f16, out_qkog, out_v, O_qkog, O_v, n_tiles_qkog, K
        );
    } else {
        fused_gemv_qkog_v_kernel<false><<<grid, block, 0, stream>>>(
            qkog_w, qkog_s, v_w, v_p, v_s, x_f16, out_qkog, out_v, O_qkog, O_v, n_tiles_qkog, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 3 & 4. Fused Ralph-SparseGLU (Zero Bank Conflicts + 8 Warps/CTA) & SwiGLU
// ==============================================================================

template <bool IS_REGLU2, bool USE_SMEM_X>
__global__ void ffn_fused_q2_kernel(
    const uint8_t* __restrict__ gate_w,
    const __half* __restrict__ gate_s,
    const uint8_t* __restrict__ up_w,
    const __half* __restrict__ up_s,
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t K,
    int64_t up_row_stride,
    int32_t* __restrict__ active_count_dev
) {
    extern __shared__ float smem_x[];
    constexpr int SK = 16;
    __shared__ float smem_red[SK][32];
    __shared__ float smem_gate[32];
    __shared__ uint8_t smem_active_rows[32];
    __shared__ int smem_n_active;

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);  // 0..15
    const int tid = warp * 32 + lane;

    if constexpr (USE_SMEM_X) {
        for (int64_t k = tid; k < K; k += SK * 32) {
            smem_x[SMEM_X_PAD(k)] = __half2float(__ldg(&x_f16[k]));
        }
        __syncthreads();
    }

    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t row = tile * 32 + lane;
    const int64_t k_bytes = K >> 2;
    const uint8_t* g_tile = gate_w + (tile * k_bytes) * 32;

    float g_acc = 0.0f;
    int64_t kb = warp;
    for (; kb + SK < k_bytes; kb += 2 * SK) {
        uint8_t b0 = __ldg(&g_tile[kb * 32 + lane]);
        uint8_t b1 = __ldg(&g_tile[(kb + SK) * 32 + lane]);
        int64_t k0 = kb << 2;
        int64_t k1 = (kb + SK) << 2;
        float x0, x1, x2, x3, y0, y1, y2, y3;
        if constexpr (USE_SMEM_X) {
            x0 = smem_x[SMEM_X_PAD(k0)];     x1 = smem_x[SMEM_X_PAD(k0 + 1)];
            x2 = smem_x[SMEM_X_PAD(k0 + 2)]; x3 = smem_x[SMEM_X_PAD(k0 + 3)];
            y0 = smem_x[SMEM_X_PAD(k1)];     y1 = smem_x[SMEM_X_PAD(k1 + 1)];
            y2 = smem_x[SMEM_X_PAD(k1 + 2)]; y3 = smem_x[SMEM_X_PAD(k1 + 3)];
        } else {
            x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
            x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
            y0 = __half2float(__ldg(&x_f16[k1]));     y1 = __half2float(__ldg(&x_f16[k1 + 1]));
            y2 = __half2float(__ldg(&x_f16[k1 + 2])); y3 = __half2float(__ldg(&x_f16[k1 + 3]));
        }
        uint32_t u0 = static_cast<uint32_t>(b0);
        uint32_t u1 = static_cast<uint32_t>(b1);
        g_acc = fmaf(decode_arm10_u2(u0 & 3u), x0, g_acc);
        g_acc = fmaf(decode_arm10_u2((u0 >> 2u) & 3u), x1, g_acc);
        g_acc = fmaf(decode_arm10_u2((u0 >> 4u) & 3u), x2, g_acc);
        g_acc = fmaf(decode_arm10_u2((u0 >> 6u) & 3u), x3, g_acc);
        g_acc = fmaf(decode_arm10_u2(u1 & 3u), y0, g_acc);
        g_acc = fmaf(decode_arm10_u2((u1 >> 2u) & 3u), y1, g_acc);
        g_acc = fmaf(decode_arm10_u2((u1 >> 4u) & 3u), y2, g_acc);
        g_acc = fmaf(decode_arm10_u2((u1 >> 6u) & 3u), y3, g_acc);
    }
    if (kb < k_bytes) {
        uint8_t b = __ldg(&g_tile[kb * 32 + lane]);
        int64_t k0 = kb << 2;
        float x0, x1, x2, x3;
        if constexpr (USE_SMEM_X) {
            x0 = smem_x[SMEM_X_PAD(k0)];
            x1 = smem_x[SMEM_X_PAD(k0 + 1)];
            x2 = smem_x[SMEM_X_PAD(k0 + 2)];
            x3 = smem_x[SMEM_X_PAD(k0 + 3)];
        } else {
            x0 = __half2float(__ldg(&x_f16[k0]));
            x1 = __half2float(__ldg(&x_f16[k0 + 1]));
            x2 = __half2float(__ldg(&x_f16[k0 + 2]));
            x3 = __half2float(__ldg(&x_f16[k0 + 3]));
        }
        uint32_t u = static_cast<uint32_t>(b);
        g_acc = fmaf(decode_arm10_u2(u & 3u), x0, g_acc);
        g_acc = fmaf(decode_arm10_u2((u >> 2u) & 3u), x1, g_acc);
        g_acc = fmaf(decode_arm10_u2((u >> 4u) & 3u), x2, g_acc);
        g_acc = fmaf(decode_arm10_u2((u >> 6u) & 3u), x3, g_acc);
    }

    smem_red[warp][lane] = g_acc;
    __syncthreads();

    if (warp == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < SK; ++s) {
            sum += smem_red[s][lane];
        }
        float g_val = 0.0f;
        if (row < O) {
            g_val = sum * __half2float(__ldg(&gate_s[row]));
        }
        smem_gate[lane] = g_val;

        bool active = IS_REGLU2 ? ((row < O) && (g_val > 0.0f)) : (row < O);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
        if (row < O && !active) {
            out_f16[row] = is_nan_f32(g_val) ? __float2half_rn(NAN) : __float2half_rn(0.0f);
        }
        if (lane == 0) {
            int n_act = __popc(mask);
            smem_n_active = n_act;
            int idx = 0;
            uint32_t m = mask;
            while (m != 0u) {
                int r = __ffs(static_cast<int>(m)) - 1;
                smem_active_rows[idx++] = static_cast<uint8_t>(r);
                m &= (m - 1u);
            }
            if constexpr (IS_REGLU2) {
                if (active_count_dev != nullptr && n_act > 0) {
                    atomicAdd(reinterpret_cast<int*>(active_count_dev), n_act);
                }
            }
        }
    }
    __syncthreads();

    const int n_act = smem_n_active;
    const bool use_vec4 = ((reinterpret_cast<uintptr_t>(up_w) & 3u) == 0u) && ((up_row_stride & 3) == 0) && ((k_bytes & 3) == 0);

    for (int idx = warp; idx < n_act; idx += SK) {
        const int local_r = static_cast<int>(smem_active_rows[idx]);
        const int64_t active_row = tile * 32 + local_r;
        const uint8_t* row_ptr = up_w + active_row * up_row_stride;

        float up_acc = 0.0f;
        if (use_vec4) {
            const int64_t k_u32 = k_bytes >> 2;
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(row_ptr);
            for (int64_t j = lane; j < k_u32; j += 32) {
                uint32_t packed4 = __ldg(&row_u32[j]);
                int64_t k_base = j << 4;
                if constexpr (USE_SMEM_X) {
                    // Contiguous padded SMEM slice -> ZERO bank conflicts across all 32 lanes
                    const int64_t p_base = SMEM_X_PAD(k_base);
                    #pragma unroll
                    for (int b_idx = 0; b_idx < 4; ++b_idx) {
                        uint32_t byte_val = (packed4 >> (8 * b_idx)) & 0xFFu;
                        const int64_t p = p_base + (b_idx << 2);
                        up_acc = fmaf(decode_arm10_u2(byte_val & 3u), smem_x[p], up_acc);
                        up_acc = fmaf(decode_arm10_u2((byte_val >> 2u) & 3u), smem_x[p + 1], up_acc);
                        up_acc = fmaf(decode_arm10_u2((byte_val >> 4u) & 3u), smem_x[p + 2], up_acc);
                        up_acc = fmaf(decode_arm10_u2((byte_val >> 6u) & 3u), smem_x[p + 3], up_acc);
                    }
                } else {
                    #pragma unroll
                    for (int b_idx = 0; b_idx < 4; ++b_idx) {
                        uint32_t byte_val = (packed4 >> (8 * b_idx)) & 0xFFu;
                        int64_t kk = k_base + (b_idx << 2);
                        up_acc = fmaf(decode_arm10_u2(byte_val & 3u), __half2float(__ldg(&x_f16[kk])), up_acc);
                        up_acc = fmaf(decode_arm10_u2((byte_val >> 2u) & 3u), __half2float(__ldg(&x_f16[kk + 1])), up_acc);
                        up_acc = fmaf(decode_arm10_u2((byte_val >> 4u) & 3u), __half2float(__ldg(&x_f16[kk + 2])), up_acc);
                        up_acc = fmaf(decode_arm10_u2((byte_val >> 6u) & 3u), __half2float(__ldg(&x_f16[kk + 3])), up_acc);
                    }
                }
            }
        } else {
            for (int64_t kb = lane; kb < k_bytes; kb += 32) {
                uint8_t b = __ldg(&row_ptr[kb]);
                int64_t kk = kb << 2;
                float x0, x1, x2, x3;
                if constexpr (USE_SMEM_X) {
                    x0 = smem_x[SMEM_X_PAD(kk)];
                    x1 = smem_x[SMEM_X_PAD(kk + 1)];
                    x2 = smem_x[SMEM_X_PAD(kk + 2)];
                    x3 = smem_x[SMEM_X_PAD(kk + 3)];
                } else {
                    x0 = __half2float(__ldg(&x_f16[kk]));
                    x1 = __half2float(__ldg(&x_f16[kk + 1]));
                    x2 = __half2float(__ldg(&x_f16[kk + 2]));
                    x3 = __half2float(__ldg(&x_f16[kk + 3]));
                }
                uint32_t u = static_cast<uint32_t>(b);
                up_acc = fmaf(decode_arm10_u2(u & 3u), x0, up_acc);
                up_acc = fmaf(decode_arm10_u2((u >> 2u) & 3u), x1, up_acc);
                up_acc = fmaf(decode_arm10_u2((u >> 4u) & 3u), x2, up_acc);
                up_acc = fmaf(decode_arm10_u2((u >> 6u) & 3u), x3, up_acc);
            }
        }

        up_acc = warp_reduce_sum(up_acc);
        if (lane == 0) {
            float up_val = up_acc * __half2float(__ldg(&up_s[active_row]));
            float g = smem_gate[local_r];
            float out_val;
            if constexpr (IS_REGLU2) {
                out_val = (g * g) * up_val;
            } else {
                if (is_nan_f32(g)) {
                    out_val = NAN;
                } else {
                    float sig = 1.0f / (1.0f + expf(-g));
                    float silu = (sig == 0.0f) ? 0.0f : (g * sig);
                    out_val = silu * up_val;
                }
            }
            out_f16[active_row] = clamp_f16(out_val);
        }
    }
}

void launch_ffn_sparse_reglu2_q2_f16(
    const uint8_t* gate_w,
    const __half* gate_s,
    const uint8_t* up_w,
    const __half* up_s,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K,
    int64_t up_row_stride,
    int32_t* active_count_dev
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles = (O + 31) / 32;
    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);
    dim3 block(32, 16, 1);
    if (K <= MAX_SMEM_X_ELEMS) {
        size_t smem_bytes = static_cast<size_t>(SMEM_X_PAD(K)) * sizeof(float);
        ffn_fused_q2_kernel<true, true><<<grid, block, smem_bytes, stream>>>(
            gate_w, gate_s, up_w, up_s, x_f16, out_f16, O, K, up_row_stride, active_count_dev
        );
    } else {
        ffn_fused_q2_kernel<true, false><<<grid, block, 0, stream>>>(
            gate_w, gate_s, up_w, up_s, x_f16, out_f16, O, K, up_row_stride, active_count_dev
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_ffn_dense_swiglu_q2_f16(
    const uint8_t* gate_w,
    const __half* gate_s,
    const uint8_t* up_w,
    const __half* up_s,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K,
    int64_t up_row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles = (O + 31) / 32;
    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);
    dim3 block(32, 16, 1);
    if (K <= MAX_SMEM_X_ELEMS) {
        size_t smem_bytes = static_cast<size_t>(SMEM_X_PAD(K)) * sizeof(float);
        ffn_fused_q2_kernel<false, true><<<grid, block, smem_bytes, stream>>>(
            gate_w, gate_s, up_w, up_s, x_f16, out_f16, O, K, up_row_stride, nullptr
        );
    } else {
        ffn_fused_q2_kernel<false, false><<<grid, block, 0, stream>>>(
            gate_w, gate_s, up_w, up_s, x_f16, out_f16, O, K, up_row_stride, nullptr
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 5. Q8_0 Hardware __dp4a GEMV (lm_head -> FP32 logits)
// ==============================================================================

constexpr int Q8_ROWS_PER_WARP = 4;
constexpr int Q8_WARPS_PER_CTA = 4;
constexpr int Q8_ROWS_PER_CTA = Q8_ROWS_PER_WARP * Q8_WARPS_PER_CTA;  // 16

// Vectorized 16B load of pre-quantized raw Q8_1 activations into SMEM.
template <int SK>
__device__ __forceinline__ void load_prequant_x_q8_1_smem(
    const int8_t* __restrict__ xq_pre,
    const float* __restrict__ xs_pre,
    int8_t* smem_xq,
    float* smem_xs,
    int64_t K,
    int warp,
    int lane
) {
    constexpr int NTHREADS = SK * 32;
    const int tid = warp * 32 + lane;
    const int64_t n_vec = K >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(xq_pre);
    uint4* dst_v = reinterpret_cast<uint4*>(smem_xq);
    for (int64_t i = tid; i < n_vec; i += NTHREADS) {
        dst_v[i] = __ldg(&src_v[i]);
    }
    const int64_t n_blocks = K >> 5;
    for (int64_t b = tid; b < n_blocks; b += NTHREADS) {
        smem_xs[b] = __ldg(&xs_pre[b]);
    }
}

__global__ void gemv_q8_0_dp4a_kernel(
    const uint8_t* __restrict__ q8_data,
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ xq_pre,
    const float* __restrict__ xs_pre,
    float* __restrict__ out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride
) {
    extern __shared__ uint8_t smem_raw[];
    const int64_t n_blocks = K >> 5;
    int8_t* smem_xq = reinterpret_cast<int8_t*>(smem_raw);
    float* smem_xs = reinterpret_cast<float*>(smem_raw + K);

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);

    if (xq_pre != nullptr && xs_pre != nullptr) {
        load_prequant_x_q8_1_smem<Q8_WARPS_PER_CTA>(xq_pre, xs_pre, smem_xq, smem_xs, K, warp, lane);
    } else {
        for (int64_t b = warp; b < n_blocks; b += Q8_WARPS_PER_CTA) {
            float xv = __half2float(__ldg(&x_f16[b * 32 + lane]));
            bool has_nan = (__any_sync(0xFFFFFFFFu, is_nan_f32(xv)) != 0);
            if (has_nan) {
                if (lane == 0) smem_xs[b] = NAN;
                smem_xq[b * 32 + lane] = 1;
            } else {
                float amax = warp_reduce_max(fabsf(xv));
                if (amax < 1e-30f) {
                    if (lane == 0) smem_xs[b] = 0.0f;
                    smem_xq[b * 32 + lane] = 0;
                } else {
                    float scale = amax / 127.0f;
                    float inv = 127.0f / amax;
                    if (lane == 0) smem_xs[b] = scale;
                    float qf = rintf(xv * inv);
                    int qi = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, qf)));
                    smem_xq[b * 32 + lane] = static_cast<int8_t>(qi);
                }
            }
        }
    }
    __syncthreads();

    const int blk_sub = lane >> 3;
    const int word_in_blk = lane & 7;
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * Q8_ROWS_PER_CTA + warp * Q8_ROWS_PER_WARP;

    #pragma unroll
    for (int r_off = 0; r_off < Q8_ROWS_PER_WARP; ++r_off) {
        const int64_t row = row_base + r_off;
        if (row >= O) break;
        const uint8_t* row_ptr = q8_data + row * row_stride;
        const __half* w_scales = reinterpret_cast<const __half*>(row_ptr + K);
        float acc = 0.0f;

        for (int64_t base_b = 0; base_b < n_blocks; base_b += 4) {
            int64_t b = base_b + blk_sub;
            int32_t d4 = 0;
            if (b < n_blocks) {
                int32_t w4 = *reinterpret_cast<const int32_t*>(row_ptr + b * 32 + word_in_blk * 4);
                int32_t x4 = *reinterpret_cast<const int32_t*>(smem_xq + b * 32 + word_in_blk * 4);
                d4 = __dp4a(w4, x4, 0);
            }
            d4 += __shfl_xor_sync(0xFFFFFFFFu, d4, 4);
            d4 += __shfl_xor_sync(0xFFFFFFFFu, d4, 2);
            d4 += __shfl_xor_sync(0xFFFFFFFFu, d4, 1);
            if (b < n_blocks && word_in_blk == 0) {
                float ws = __half2float(__ldg(&w_scales[b]));
                float xs = smem_xs[b];
                acc = fmaf(static_cast<float>(d4), ws * xs, acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) out_f32[row] = acc;
    }
}

void launch_gemv_q8_0_dp4a_f16(
    const uint8_t* q8_data,
    const __half* x_f16,
    const int8_t* xq_pre,
    const float* xs_pre,
    float* out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t grid_x = (O + Q8_ROWS_PER_CTA - 1) / Q8_ROWS_PER_CTA;
    dim3 grid(static_cast<unsigned int>(grid_x), 1, 1);
    dim3 block(32, Q8_WARPS_PER_CTA, 1);
    int64_t n_blocks = K >> 5;
    size_t smem_bytes = static_cast<size_t>(K) + static_cast<size_t>(n_blocks) * sizeof(float);
    gemv_q8_0_dp4a_kernel<<<grid, block, smem_bytes, stream>>>(
        q8_data, x_f16, xq_pre, xs_pre, out_f32, O, K, row_stride
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 6. Q8_0 Embedding Lookup (CUDA-Graph-safe single token + batched prefill)
// ==============================================================================

__global__ void embed_lookup_q8_0_dev_kernel(
    const uint8_t* __restrict__ q8_data,
    const int32_t* __restrict__ token_id_dev,
    __half* __restrict__ out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    int64_t tid = static_cast<int64_t>(token_id_dev[0]);
    if (tid < 0 || tid >= V) {
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            out_f16[k] = __float2half_rn(NAN);
        }
        return;
    }
    const uint8_t* row_ptr = q8_data + tid * row_stride;
    const int8_t* q = reinterpret_cast<const int8_t*>(row_ptr);
    const __half* scales = reinterpret_cast<const __half*>(row_ptr + K);
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        float sc = __half2float(__ldg(&scales[k >> 5]));
        out_f16[k] = clamp_f16(static_cast<float>(q[k]) * sc);
    }
}

__global__ void embed_lookup_q8_0_batch_kernel(
    const uint8_t* __restrict__ q8_data,
    const int32_t* __restrict__ token_ids,
    __half* __restrict__ out_f16,
    int64_t M,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    int64_t tid = static_cast<int64_t>(token_ids[m]);
    __half* dst = out_f16 + m * K;
    if (tid < 0 || tid >= V) {
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            dst[k] = __float2half_rn(NAN);
        }
        return;
    }
    const uint8_t* row_ptr = q8_data + tid * row_stride;
    const int8_t* q = reinterpret_cast<const int8_t*>(row_ptr);
    const __half* scales = reinterpret_cast<const __half*>(row_ptr + K);
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        float sc = __half2float(__ldg(&scales[k >> 5]));
        dst[k] = clamp_f16(static_cast<float>(q[k]) * sc);
    }
}

void launch_embed_lookup_q8_0_f16(
    const uint8_t* q8_data,
    const int32_t* token_id_dev,
    __half* out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    unsigned int threads = static_cast<unsigned int>(K < 256 ? K : 256);
    embed_lookup_q8_0_dev_kernel<<<1, threads, 0, stream>>>(q8_data, token_id_dev, out_f16, V, K, row_stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_embed_lookup_q8_0_batch_f16(
    const uint8_t* q8_data,
    const int32_t* token_ids,
    __half* out_f16,
    int64_t M,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    unsigned int threads = static_cast<unsigned int>(K < 256 ? K : 256);
    embed_lookup_q8_0_batch_kernel<<<static_cast<unsigned int>(M), threads, 0, stream>>>(
        q8_data, token_ids, out_f16, M, V, K, row_stride
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 7. Chunked Dequant-to-FP16 Kernels (cuBLAS Prefill Fallback + Verification)
// ==============================================================================

__global__ void dequant_q2_arm10_to_f16_kernel(
    const uint8_t* __restrict__ weights,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    int64_t k_bytes = K >> 2;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_bytes = row_count * k_bytes;
    if (idx >= total_bytes) return;
    int64_t rel_r = idx / k_bytes;
    int64_t kb = idx - rel_r * k_bytes;
    int64_t row = row_start + rel_r;
    int64_t tile = row >> 5;
    int64_t lane = row & 31;

    uint8_t b = __ldg(&weights[(tile * k_bytes + kb) * 32 + lane]);
    float sc = __half2float(__ldg(&scales_f16[row]));
    __half* dst = out_f16 + rel_r * K + (kb << 2);
    dst[0] = clamp_f16(decode_arm10_u2(static_cast<uint32_t>(b) & 3u) * sc);
    dst[1] = clamp_f16(decode_arm10_u2((static_cast<uint32_t>(b) >> 2u) & 3u) * sc);
    dst[2] = clamp_f16(decode_arm10_u2((static_cast<uint32_t>(b) >> 4u) & 3u) * sc);
    dst[3] = clamp_f16(decode_arm10_u2((static_cast<uint32_t>(b) >> 6u) & 3u) * sc);
}

__global__ void dequant_q2_arm7_m8_to_f16_kernel(
    const uint8_t* __restrict__ weights,
    const uint32_t* __restrict__ polarity_u32,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    int64_t k_bytes = K >> 2;
    int64_t k_groups = K >> 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_bytes = row_count * k_bytes;
    if (idx >= total_bytes) return;
    int64_t rel_r = idx / k_bytes;
    int64_t kb = idx - rel_r * k_bytes;
    int64_t g = kb >> 1;
    int64_t row = row_start + rel_r;
    int64_t tile = row >> 5;
    int64_t lane = row & 31;

    uint8_t b = __ldg(&weights[(tile * k_bytes + kb) * 32 + lane]);
    uint32_t pword = __ldg(&polarity_u32[tile * k_groups + g]);
    float sc = __half2float(__ldg(&scales_f16[row]));
    float s = ((pword >> lane) & 1u) ? -sc : sc;

    __half* dst = out_f16 + rel_r * K + (kb << 2);
    dst[0] = clamp_f16(decode_arm7_pos_u2(static_cast<uint32_t>(b) & 3u) * s);
    dst[1] = clamp_f16(decode_arm7_pos_u2((static_cast<uint32_t>(b) >> 2u) & 3u) * s);
    dst[2] = clamp_f16(decode_arm7_pos_u2((static_cast<uint32_t>(b) >> 4u) & 3u) * s);
    dst[3] = clamp_f16(decode_arm7_pos_u2((static_cast<uint32_t>(b) >> 6u) & 3u) * s);
}

__global__ void dequant_q2_sparse_row_to_f16_kernel(
    const uint8_t* __restrict__ weights,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K,
    int64_t row_stride
) {
    int64_t k_bytes = K >> 2;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_bytes = row_count * k_bytes;
    if (idx >= total_bytes) return;
    int64_t rel_r = idx / k_bytes;
    int64_t kb = idx - rel_r * k_bytes;
    int64_t row = row_start + rel_r;

    uint8_t b = __ldg(&weights[row * row_stride + kb]);
    float sc = __half2float(__ldg(&scales_f16[row]));
    __half* dst = out_f16 + rel_r * K + (kb << 2);
    dst[0] = clamp_f16(decode_arm10_u2(static_cast<uint32_t>(b) & 3u) * sc);
    dst[1] = clamp_f16(decode_arm10_u2((static_cast<uint32_t>(b) >> 2u) & 3u) * sc);
    dst[2] = clamp_f16(decode_arm10_u2((static_cast<uint32_t>(b) >> 4u) & 3u) * sc);
    dst[3] = clamp_f16(decode_arm10_u2((static_cast<uint32_t>(b) >> 6u) & 3u) * sc);
}

void launch_dequant_q2_arm10_to_f16(
    const uint8_t* weights,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t total = row_count * (K >> 2);
    int64_t blocks = (total + 255) / 256;
    dequant_q2_arm10_to_f16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        weights, scales_f16, out_f16, row_start, row_count, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_dequant_q2_arm7_m8_to_f16(
    const uint8_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t total = row_count * (K >> 2);
    int64_t blocks = (total + 255) / 256;
    dequant_q2_arm7_m8_to_f16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        weights, polarity_u32, scales_f16, out_f16, row_start, row_count, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_dequant_q2_sparse_row_to_f16(
    const uint8_t* weights,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t total = row_count * (K >> 2);
    int64_t blocks = (total + 255) / 256;
    dequant_q2_sparse_row_to_f16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        weights, scales_f16, out_f16, row_start, row_count, K, row_stride
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 8. Group-wise (g=256) kernels
//    Scales layout: scales_f16[n_tiles][n_groups][32] (100% coalesced per warp)
// ==============================================================================

template <int SK, bool USE_SMEM_X>
__global__ void gemv_q2_arm10_g256_kernel(
    const uint8_t* __restrict__ weights,
    const __half* __restrict__ scales_f16,
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t K
) {
    extern __shared__ float smem_x[];
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid = warp * 32 + lane;
    constexpr int TOTAL_THREADS = SK * 32;

    if constexpr (USE_SMEM_X) {
        for (int64_t k = tid; k < K; k += TOTAL_THREADS) {
            smem_x[k] = __half2float(__ldg(&x_f16[k]));
        }
        __syncthreads();
    }

    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t row = tile * 32 + lane;
    const int64_t k_bytes = K >> 2;
    const int64_t n_groups = K >> 8;
    const uint8_t* tile_w = weights + (tile * k_bytes) * 32;
    const __half* tile_s = scales_f16 + (tile * n_groups) * 32;

    float acc = 0.0f;
    for (int64_t g = 0; g < n_groups; ++g) {
        int64_t kb_base = g << 6;  // 64 packed bytes = 256 weights
        int64_t kb_end = kb_base + 64;
        float g_acc = 0.0f;
        int64_t kb = kb_base + warp;
        for (; kb + SK < kb_end; kb += 2 * SK) {
            uint8_t b0 = __ldg(&tile_w[kb * 32 + lane]);
            uint8_t b1 = __ldg(&tile_w[(kb + SK) * 32 + lane]);
            int64_t k0 = kb << 2;
            int64_t k1 = (kb + SK) << 2;
            float x0, x1, x2, x3, y0, y1, y2, y3;
            if constexpr (USE_SMEM_X) {
                x0 = smem_x[k0];     x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
                y0 = smem_x[k1];     y1 = smem_x[k1 + 1]; y2 = smem_x[k1 + 2]; y3 = smem_x[k1 + 3];
            } else {
                x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
                x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
                y0 = __half2float(__ldg(&x_f16[k1]));     y1 = __half2float(__ldg(&x_f16[k1 + 1]));
                y2 = __half2float(__ldg(&x_f16[k1 + 2])); y3 = __half2float(__ldg(&x_f16[k1 + 3]));
            }
            uint32_t u0 = static_cast<uint32_t>(b0);
            uint32_t u1 = static_cast<uint32_t>(b1);
            g_acc = fmaf(decode_arm10_u2(u0 & 3u), x0, g_acc);
            g_acc = fmaf(decode_arm10_u2((u0 >> 2u) & 3u), x1, g_acc);
            g_acc = fmaf(decode_arm10_u2((u0 >> 4u) & 3u), x2, g_acc);
            g_acc = fmaf(decode_arm10_u2((u0 >> 6u) & 3u), x3, g_acc);
            g_acc = fmaf(decode_arm10_u2(u1 & 3u), y0, g_acc);
            g_acc = fmaf(decode_arm10_u2((u1 >> 2u) & 3u), y1, g_acc);
            g_acc = fmaf(decode_arm10_u2((u1 >> 4u) & 3u), y2, g_acc);
            g_acc = fmaf(decode_arm10_u2((u1 >> 6u) & 3u), y3, g_acc);
        }
        if (kb < kb_end) {
            uint8_t b = __ldg(&tile_w[kb * 32 + lane]);
            int64_t k0 = kb << 2;
            float x0, x1, x2, x3;
            if constexpr (USE_SMEM_X) {
                x0 = smem_x[k0]; x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
            } else {
                x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
                x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
            }
            uint32_t u = static_cast<uint32_t>(b);
            g_acc = fmaf(decode_arm10_u2(u & 3u), x0, g_acc);
            g_acc = fmaf(decode_arm10_u2((u >> 2u) & 3u), x1, g_acc);
            g_acc = fmaf(decode_arm10_u2((u >> 4u) & 3u), x2, g_acc);
            g_acc = fmaf(decode_arm10_u2((u >> 6u) & 3u), x3, g_acc);
        }
        float sc = __half2float(__ldg(&tile_s[g * 32 + lane]));
        acc = fmaf(g_acc, sc, acc);
    }

    smem_red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sum = smem_red[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            sum += smem_red[s][lane];
        }
        out_f16[row] = clamp_f16(sum);
    }
}

template <int SK, bool USE_SMEM_X>
__global__ void gemv_q2_arm7_m8_g256_kernel(
    const uint8_t* __restrict__ weights,
    const uint32_t* __restrict__ polarity_u32,
    const __half* __restrict__ scales_f16,
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t K
) {
    extern __shared__ float smem_x[];
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid = warp * 32 + lane;
    constexpr int TOTAL_THREADS = SK * 32;

    if constexpr (USE_SMEM_X) {
        for (int64_t k = tid; k < K; k += TOTAL_THREADS) {
            smem_x[k] = __half2float(__ldg(&x_f16[k]));
        }
        __syncthreads();
    }

    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t row = tile * 32 + lane;
    const int64_t k_bytes = K >> 2;
    const int64_t k_groups = K >> 3;
    const int64_t n_groups = K >> 8;
    const uint8_t* tile_w = weights + (tile * k_bytes) * 32;
    const uint32_t* tile_p = polarity_u32 + tile * k_groups;
    const __half* tile_s = scales_f16 + (tile * n_groups) * 32;

    float acc = 0.0f;
    for (int64_t grp = 0; grp < n_groups; ++grp) {
        int64_t g_base = grp << 5;  // 32 polarity groups of 8 weights = 256 weights
        int64_t g_end = g_base + 32;
        float grp_acc = 0.0f;
        for (int64_t g = g_base + warp; g < g_end; g += SK) {
            uint32_t pword = __ldg(&tile_p[g]);
            uint8_t b0 = __ldg(&tile_w[(2 * g) * 32 + lane]);
            uint8_t b1 = __ldg(&tile_w[(2 * g + 1) * 32 + lane]);
            int64_t k0 = g << 3;
            float x0, x1, x2, x3, x4, x5, x6, x7;
            if constexpr (USE_SMEM_X) {
                x0 = smem_x[k0 + 0]; x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
                x4 = smem_x[k0 + 4]; x5 = smem_x[k0 + 5]; x6 = smem_x[k0 + 6]; x7 = smem_x[k0 + 7];
            } else {
                x0 = __half2float(__ldg(&x_f16[k0 + 0])); x1 = __half2float(__ldg(&x_f16[k0 + 1]));
                x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
                x4 = __half2float(__ldg(&x_f16[k0 + 4])); x5 = __half2float(__ldg(&x_f16[k0 + 5]));
                x6 = __half2float(__ldg(&x_f16[k0 + 6])); x7 = __half2float(__ldg(&x_f16[k0 + 7]));
            }
            float gdot = 0.0f;
            gdot = fmaf(decode_arm7_pos_u2(static_cast<uint32_t>(b0) & 3u), x0, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 2u) & 3u), x1, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 4u) & 3u), x2, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 6u) & 3u), x3, gdot);
            gdot = fmaf(decode_arm7_pos_u2(static_cast<uint32_t>(b1) & 3u), x4, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 2u) & 3u), x5, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 4u) & 3u), x6, gdot);
            gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 6u) & 3u), x7, gdot);
            float sign = ((pword >> lane) & 1u) ? -1.0f : 1.0f;
            grp_acc = fmaf(sign, gdot, grp_acc);
        }
        float sc = __half2float(__ldg(&tile_s[grp * 32 + lane]));
        acc = fmaf(grp_acc, sc, acc);
    }

    smem_red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sum = smem_red[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            sum += smem_red[s][lane];
        }
        out_f16[row] = clamp_f16(sum);
    }
}

template <bool USE_SMEM_X>
__global__ void fused_gemv_qkog_v_g256_kernel(
    const uint8_t* __restrict__ qkog_w,
    const __half* __restrict__ qkog_s,
    const uint8_t* __restrict__ v_w,
    const uint32_t* __restrict__ v_p,
    const __half* __restrict__ v_s,
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_qkog,
    __half* __restrict__ out_v,
    int64_t O_qkog,
    int64_t O_v,
    int64_t n_tiles_qkog,
    int64_t K
) {
    extern __shared__ float smem_x[];
    constexpr int SK = 16;
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid = warp * 32 + lane;

    if constexpr (USE_SMEM_X) {
        for (int64_t k = tid; k < K; k += SK * 32) {
            smem_x[k] = __half2float(__ldg(&x_f16[k]));
        }
        __syncthreads();
    }

    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    const int64_t k_bytes = K >> 2;
    const int64_t n_groups = K >> 8;

    if (bid < n_tiles_qkog) {
        const int64_t tile = bid;
        const int64_t row = tile * 32 + lane;
        const uint8_t* tile_w = qkog_w + (tile * k_bytes) * 32;
        const __half* tile_s = qkog_s + (tile * n_groups) * 32;
        float acc = 0.0f;
        for (int64_t g = 0; g < n_groups; ++g) {
            int64_t kb_base = g << 6;
            int64_t kb_end = kb_base + 64;
            float g_acc = 0.0f;
            for (int64_t kb = kb_base + warp; kb < kb_end; kb += SK) {
                uint8_t b = __ldg(&tile_w[kb * 32 + lane]);
                int64_t k0 = kb << 2;
                float x0, x1, x2, x3;
                if constexpr (USE_SMEM_X) {
                    x0 = smem_x[k0]; x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
                } else {
                    x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
                    x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
                }
                uint32_t u = static_cast<uint32_t>(b);
                g_acc = fmaf(decode_arm10_u2(u & 3u), x0, g_acc);
                g_acc = fmaf(decode_arm10_u2((u >> 2u) & 3u), x1, g_acc);
                g_acc = fmaf(decode_arm10_u2((u >> 4u) & 3u), x2, g_acc);
                g_acc = fmaf(decode_arm10_u2((u >> 6u) & 3u), x3, g_acc);
            }
            acc = fmaf(g_acc, __half2float(__ldg(&tile_s[g * 32 + lane])), acc);
        }
        smem_red[warp][lane] = acc;
        __syncthreads();
        if (warp == 0 && row < O_qkog) {
            float sum = smem_red[0][lane];
            #pragma unroll
            for (int s = 1; s < SK; ++s) sum += smem_red[s][lane];
            out_qkog[row] = clamp_f16(sum);
        }
    } else {
        const int64_t tile = bid - n_tiles_qkog;
        const int64_t row = tile * 32 + lane;
        const int64_t k_groups = K >> 3;
        const uint8_t* tile_w = v_w + (tile * k_bytes) * 32;
        const uint32_t* tile_p = v_p + tile * k_groups;
        const __half* tile_s = v_s + (tile * n_groups) * 32;
        float acc = 0.0f;
        for (int64_t grp = 0; grp < n_groups; ++grp) {
            int64_t g_base = grp << 5;
            int64_t g_end = g_base + 32;
            float grp_acc = 0.0f;
            for (int64_t g = g_base + warp; g < g_end; g += SK) {
                uint32_t pword = __ldg(&tile_p[g]);
                uint8_t b0 = __ldg(&tile_w[(2 * g) * 32 + lane]);
                uint8_t b1 = __ldg(&tile_w[(2 * g + 1) * 32 + lane]);
                int64_t k0 = g << 3;
                float x0, x1, x2, x3, x4, x5, x6, x7;
                if constexpr (USE_SMEM_X) {
                    x0 = smem_x[k0 + 0]; x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
                    x4 = smem_x[k0 + 4]; x5 = smem_x[k0 + 5]; x6 = smem_x[k0 + 6]; x7 = smem_x[k0 + 7];
                } else {
                    x0 = __half2float(__ldg(&x_f16[k0 + 0])); x1 = __half2float(__ldg(&x_f16[k0 + 1]));
                    x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
                    x4 = __half2float(__ldg(&x_f16[k0 + 4])); x5 = __half2float(__ldg(&x_f16[k0 + 5]));
                    x6 = __half2float(__ldg(&x_f16[k0 + 6])); x7 = __half2float(__ldg(&x_f16[k0 + 7]));
                }
                float gdot = 0.0f;
                gdot = fmaf(decode_arm7_pos_u2(static_cast<uint32_t>(b0) & 3u), x0, gdot);
                gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 2u) & 3u), x1, gdot);
                gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 4u) & 3u), x2, gdot);
                gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b0) >> 6u) & 3u), x3, gdot);
                gdot = fmaf(decode_arm7_pos_u2(static_cast<uint32_t>(b1) & 3u), x4, gdot);
                gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 2u) & 3u), x5, gdot);
                gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 4u) & 3u), x6, gdot);
                gdot = fmaf(decode_arm7_pos_u2((static_cast<uint32_t>(b1) >> 6u) & 3u), x7, gdot);
                float sign = ((pword >> lane) & 1u) ? -1.0f : 1.0f;
                grp_acc = fmaf(sign, gdot, grp_acc);
            }
            acc = fmaf(grp_acc, __half2float(__ldg(&tile_s[grp * 32 + lane])), acc);
        }
        smem_red[warp][lane] = acc;
        __syncthreads();
        if (warp == 0 && row < O_v) {
            float sum = smem_red[0][lane];
            #pragma unroll
            for (int s = 1; s < SK; ++s) sum += smem_red[s][lane];
            out_v[row] = clamp_f16(sum);
        }
    }
}

template <bool USE_SMEM_X>
__global__ void ffn_dense_swiglu_q2_g256_kernel(
    const uint8_t* __restrict__ gate_w,
    const __half* __restrict__ gate_s,
    const uint8_t* __restrict__ up_w,
    const __half* __restrict__ up_s,
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t K
) {
    extern __shared__ float smem_x[];
    constexpr int SK = 16;
    __shared__ float smem_red_g[SK][32];
    __shared__ float smem_red_u[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid = warp * 32 + lane;

    if constexpr (USE_SMEM_X) {
        for (int64_t k = tid; k < K; k += SK * 32) {
            smem_x[k] = __half2float(__ldg(&x_f16[k]));
        }
        __syncthreads();
    }

    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t row = tile * 32 + lane;
    const int64_t k_bytes = K >> 2;
    const int64_t n_groups = K >> 8;
    const uint8_t* gw_tile = gate_w + (tile * k_bytes) * 32;
    const __half* gs_tile = gate_s + (tile * n_groups) * 32;
    const uint8_t* uw_tile = up_w + (tile * k_bytes) * 32;
    const __half* us_tile = up_s + (tile * n_groups) * 32;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int64_t g = 0; g < n_groups; ++g) {
        int64_t kb_base = g << 6;
        int64_t kb_end = kb_base + 64;
        float gg = 0.0f;
        float gu = 0.0f;
        for (int64_t kb = kb_base + warp; kb < kb_end; kb += SK) {
            uint8_t bg = __ldg(&gw_tile[kb * 32 + lane]);
            uint8_t bu = __ldg(&uw_tile[kb * 32 + lane]);
            int64_t k0 = kb << 2;
            float x0, x1, x2, x3;
            if constexpr (USE_SMEM_X) {
                x0 = smem_x[k0]; x1 = smem_x[k0 + 1]; x2 = smem_x[k0 + 2]; x3 = smem_x[k0 + 3];
            } else {
                x0 = __half2float(__ldg(&x_f16[k0]));     x1 = __half2float(__ldg(&x_f16[k0 + 1]));
                x2 = __half2float(__ldg(&x_f16[k0 + 2])); x3 = __half2float(__ldg(&x_f16[k0 + 3]));
            }
            uint32_t ug = static_cast<uint32_t>(bg);
            uint32_t uu = static_cast<uint32_t>(bu);
            gg = fmaf(decode_arm10_u2(ug & 3u), x0, gg);
            gg = fmaf(decode_arm10_u2((ug >> 2u) & 3u), x1, gg);
            gg = fmaf(decode_arm10_u2((ug >> 4u) & 3u), x2, gg);
            gg = fmaf(decode_arm10_u2((ug >> 6u) & 3u), x3, gg);
            gu = fmaf(decode_arm10_u2(uu & 3u), x0, gu);
            gu = fmaf(decode_arm10_u2((uu >> 2u) & 3u), x1, gu);
            gu = fmaf(decode_arm10_u2((uu >> 4u) & 3u), x2, gu);
            gu = fmaf(decode_arm10_u2((uu >> 6u) & 3u), x3, gu);
        }
        acc_g = fmaf(gg, __half2float(__ldg(&gs_tile[g * 32 + lane])), acc_g);
        acc_u = fmaf(gu, __half2float(__ldg(&us_tile[g * 32 + lane])), acc_u);
    }

    smem_red_g[warp][lane] = acc_g;
    smem_red_u[warp][lane] = acc_u;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sg = smem_red_g[0][lane];
        float su = smem_red_u[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            sg += smem_red_g[s][lane];
            su += smem_red_u[s][lane];
        }
        float out_val;
        if (is_nan_f32(sg)) {
            out_val = NAN;
        } else {
            float sig = 1.0f / (1.0f + expf(-sg));
            float silu = (sig == 0.0f) ? 0.0f : (sg * sig);
            out_val = silu * su;
        }
        out_f16[row] = clamp_f16(out_val);
    }
}

__global__ void dequant_q2_arm10_g256_to_f16_kernel(
    const uint8_t* __restrict__ weights,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    int64_t k_bytes = K >> 2;
    int64_t n_groups = K >> 8;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_bytes = row_count * k_bytes;
    if (idx >= total_bytes) return;
    int64_t rel_r = idx / k_bytes;
    int64_t kb = idx - rel_r * k_bytes;
    int64_t g = kb >> 6;
    int64_t row = row_start + rel_r;
    int64_t tile = row >> 5;
    int64_t lane = row & 31;

    uint8_t b = __ldg(&weights[(tile * k_bytes + kb) * 32 + lane]);
    float sc = __half2float(__ldg(&scales_f16[(tile * n_groups + g) * 32 + lane]));
    __half* dst = out_f16 + rel_r * K + (kb << 2);
    dst[0] = clamp_f16(decode_arm10_u2(static_cast<uint32_t>(b) & 3u) * sc);
    dst[1] = clamp_f16(decode_arm10_u2((static_cast<uint32_t>(b) >> 2u) & 3u) * sc);
    dst[2] = clamp_f16(decode_arm10_u2((static_cast<uint32_t>(b) >> 4u) & 3u) * sc);
    dst[3] = clamp_f16(decode_arm10_u2((static_cast<uint32_t>(b) >> 6u) & 3u) * sc);
}

__global__ void dequant_q2_arm7_m8_g256_to_f16_kernel(
    const uint8_t* __restrict__ weights,
    const uint32_t* __restrict__ polarity_u32,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    int64_t k_bytes = K >> 2;
    int64_t k_groups = K >> 3;
    int64_t n_groups = K >> 8;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_bytes = row_count * k_bytes;
    if (idx >= total_bytes) return;
    int64_t rel_r = idx / k_bytes;
    int64_t kb = idx - rel_r * k_bytes;
    int64_t g8 = kb >> 1;
    int64_t g256 = kb >> 6;
    int64_t row = row_start + rel_r;
    int64_t tile = row >> 5;
    int64_t lane = row & 31;

    uint8_t b = __ldg(&weights[(tile * k_bytes + kb) * 32 + lane]);
    uint32_t pword = __ldg(&polarity_u32[tile * k_groups + g8]);
    float sc = __half2float(__ldg(&scales_f16[(tile * n_groups + g256) * 32 + lane]));
    float s = ((pword >> lane) & 1u) ? -sc : sc;

    __half* dst = out_f16 + rel_r * K + (kb << 2);
    dst[0] = clamp_f16(decode_arm7_pos_u2(static_cast<uint32_t>(b) & 3u) * s);
    dst[1] = clamp_f16(decode_arm7_pos_u2((static_cast<uint32_t>(b) >> 2u) & 3u) * s);
    dst[2] = clamp_f16(decode_arm7_pos_u2((static_cast<uint32_t>(b) >> 4u) & 3u) * s);
    dst[3] = clamp_f16(decode_arm7_pos_u2((static_cast<uint32_t>(b) >> 6u) & 3u) * s);
}

void launch_gemv_q2_arm10_g256_f16(
    const uint8_t* weights,
    const __half* scales_f16,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles = (O + 31) / 32;
    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);
    dim3 block(32, 16, 1);
    if (K <= MAX_SMEM_X_ELEMS) {
        size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
        gemv_q2_arm10_g256_kernel<16, true><<<grid, block, smem_bytes, stream>>>(
            weights, scales_f16, x_f16, out_f16, O, K
        );
    } else {
        gemv_q2_arm10_g256_kernel<16, false><<<grid, block, 0, stream>>>(
            weights, scales_f16, x_f16, out_f16, O, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_gemv_q2_arm7_m8_g256_f16(
    const uint8_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles = (O + 31) / 32;
    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);
    dim3 block(32, 16, 1);
    if (K <= MAX_SMEM_X_ELEMS) {
        size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
        gemv_q2_arm7_m8_g256_kernel<16, true><<<grid, block, smem_bytes, stream>>>(
            weights, polarity_u32, scales_f16, x_f16, out_f16, O, K
        );
    } else {
        gemv_q2_arm7_m8_g256_kernel<16, false><<<grid, block, 0, stream>>>(
            weights, polarity_u32, scales_f16, x_f16, out_f16, O, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fused_gemv_qkog_v_g256_f16(
    const uint8_t* qkog_w,
    const __half* qkog_s,
    const uint8_t* v_w,
    const uint32_t* v_p,
    const __half* v_s,
    const __half* x_f16,
    __half* out_qkog,
    __half* out_v,
    int64_t O_qkog,
    int64_t O_v,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles_qkog = (O_qkog + 31) / 32;
    int64_t n_tiles_v = (O_v + 31) / 32;
    dim3 grid(static_cast<unsigned int>(n_tiles_qkog + n_tiles_v), 1, 1);
    dim3 block(32, 16, 1);
    if (K <= MAX_SMEM_X_ELEMS) {
        size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
        fused_gemv_qkog_v_g256_kernel<true><<<grid, block, smem_bytes, stream>>>(
            qkog_w, qkog_s, v_w, v_p, v_s, x_f16, out_qkog, out_v, O_qkog, O_v, n_tiles_qkog, K
        );
    } else {
        fused_gemv_qkog_v_g256_kernel<false><<<grid, block, 0, stream>>>(
            qkog_w, qkog_s, v_w, v_p, v_s, x_f16, out_qkog, out_v, O_qkog, O_v, n_tiles_qkog, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_ffn_dense_swiglu_q2_g256_f16(
    const uint8_t* gate_w,
    const __half* gate_s,
    const uint8_t* up_w,
    const __half* up_s,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles = (O + 31) / 32;
    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);
    dim3 block(32, 16, 1);
    if (K <= MAX_SMEM_X_ELEMS) {
        size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
        ffn_dense_swiglu_q2_g256_kernel<true><<<grid, block, smem_bytes, stream>>>(
            gate_w, gate_s, up_w, up_s, x_f16, out_f16, O, K
        );
    } else {
        ffn_dense_swiglu_q2_g256_kernel<false><<<grid, block, 0, stream>>>(
            gate_w, gate_s, up_w, up_s, x_f16, out_f16, O, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_dequant_q2_arm10_g256_to_f16(
    const uint8_t* weights,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t total = row_count * (K >> 2);
    int64_t blocks = (total + 255) / 256;
    dequant_q2_arm10_g256_to_f16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        weights, scales_f16, out_f16, row_start, row_count, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_dequant_q2_arm7_m8_g256_to_f16(
    const uint8_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t total = row_count * (K >> 2);
    int64_t blocks = (total + 255) / 256;
    dequant_q2_arm7_m8_g256_to_f16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        weights, polarity_u32, scales_f16, out_f16, row_start, row_count, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 9. prmt.b32 + __dp4a g=256 kernels + one-time repacker
//    In-VRAM layout: uint32_t[n_tiles, K/16, 32] (exact same byte count as u8)
// ==============================================================================

template <int SK>
__device__ __forceinline__ void quantize_x_q8_1_smem(
    const __half* __restrict__ x_f16,
    int8_t* smem_xq,
    float* smem_xs,
    int64_t K,
    int warp,
    int lane,
    float scale_mult = 1.0f
) {
    const int64_t n_blocks = K >> 5;
    for (int64_t b = warp; b < n_blocks; b += SK) {
        float xv = __half2float(__ldg(&x_f16[b * 32 + lane]));
        bool has_nan = (__any_sync(0xFFFFFFFFu, is_nan_f32(xv)) != 0);
        if (has_nan) {
            if (lane == 0) smem_xs[b] = NAN;
            smem_xq[b * 32 + lane] = 1;
        } else {
            float amax = warp_reduce_max(fabsf(xv));
            if (amax < 1e-30f) {
                if (lane == 0) smem_xs[b] = 0.0f;
                smem_xq[b * 32 + lane] = 0;
            } else {
                float scale = (amax / 127.0f) * scale_mult;
                float inv = 127.0f / amax;
                if (lane == 0) smem_xs[b] = scale;
                float qf = rintf(xv * inv);
                int qi = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, qf)));
                smem_xq[b * 32 + lane] = static_cast<int8_t>(qi);
            }
        }
    }
}

__global__ void repack_q2_u8_to_u32_prmt_kernel(
    const uint8_t* __restrict__ src,
    uint32_t* __restrict__ dst,
    int64_t total_u32
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_u32) return;
    int64_t lane = idx & 31;
    int64_t tk16 = idx >> 5;
    const uint8_t* base = src + (tk16 * 4) * 32 + lane;
    uint32_t b0 = static_cast<uint32_t>(__ldg(&base[0 * 32]));
    uint32_t b1 = static_cast<uint32_t>(__ldg(&base[1 * 32]));
    uint32_t b2 = static_cast<uint32_t>(__ldg(&base[2 * 32]));
    uint32_t b3 = static_cast<uint32_t>(__ldg(&base[3 * 32]));

    // Nibble j holds (c_{j} | c_{j+4}<<2) for low 4, and (c_{j+4} | c_{j+8}<<2) for high 4
    uint32_t w = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t s = static_cast<uint32_t>(2 * i);
        uint32_t n_lo = ((b0 >> s) & 3u) | (((b1 >> s) & 3u) << 2u);
        uint32_t n_hi = ((b2 >> s) & 3u) | (((b3 >> s) & 3u) << 2u);
        w |= (n_lo << (4 * i)) | (n_hi << (16 + 4 * i));
    }
    dst[idx] = w;
}

void launch_repack_q2_u8_to_u32_prmt(
    const uint8_t* src,
    uint32_t* dst,
    int64_t n_tiles,
    int64_t k_bytes
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t total_u32 = n_tiles * (k_bytes >> 2) * 32;
    int64_t blocks = (total_u32 + 255) / 256;
    repack_q2_u8_to_u32_prmt_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        src, dst, total_u32
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int SK>
__global__ void gemv_q2_arm10_g256_prmt_kernel(
    const uint32_t* __restrict__ weights,
    const __half* __restrict__ scales_f16,
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ xq_pre,
    const float* __restrict__ xs_pre,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t K
) {
    extern __shared__ uint8_t smem_raw[];
    int8_t* smem_xq = reinterpret_cast<int8_t*>(smem_raw);
    float* smem_xs = reinterpret_cast<float*>(smem_raw + K);
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    if (xq_pre != nullptr && xs_pre != nullptr) {
        load_prequant_x_q8_1_smem<SK>(xq_pre, xs_pre, smem_xq, smem_xs, K, warp, lane);
    } else {
        quantize_x_q8_1_smem<SK>(x_f16, smem_xq, smem_xs, K, warp, lane, 1.0f);
    }
    __syncthreads();

    const int32_t* x32 = reinterpret_cast<const int32_t*>(smem_xq);
    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t row = tile * 32 + lane;
    const int64_t k_u32 = K >> 4;
    const int64_t n_groups = K >> 8;
    const uint32_t* tile_w = weights + (tile * k_u32) * 32;
    const __half* tile_s = scales_f16 + (tile * n_groups) * 32;

    float acc = 0.0f;
    for (int64_t g = warp; g < n_groups; g += SK) {
        const int64_t b_base = g << 3;
        const int64_t k16_base = g << 4;
        float g_acc = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int64_t b = b_base + bi;
            const int64_t k16 = k16_base + (bi << 1);
            uint32_t w0 = __ldg(&tile_w[(k16 + 0) * 32 + lane]);
            uint32_t w1 = __ldg(&tile_w[(k16 + 1) * 32 + lane]);
            int32_t d_b = dot16_arm10_prmt(w0, x32 + b * 8) + dot16_arm10_prmt(w1, x32 + b * 8 + 4);
            g_acc = fmaf(static_cast<float>(d_b), smem_xs[b], g_acc);
        }
        float sc = __half2float(__ldg(&tile_s[g * 32 + lane])) * ARM10_I8_SCALE;
        acc = fmaf(g_acc, sc, acc);
    }

    smem_red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sum = smem_red[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) sum += smem_red[s][lane];
        out_f16[row] = clamp_f16(sum);
    }
}

template <int SK>
__global__ void gemv_q2_arm10_g256_prmt_splitk_kernel(
    const uint32_t* __restrict__ weights,
    const __half* __restrict__ scales_f16,
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ xq_pre,
    const float* __restrict__ xs_pre,
    float* __restrict__ partial_f32,
    int64_t O,
    int64_t K,
    int64_t split_k
) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t sp = static_cast<int64_t>(blockIdx.y);
    const int64_t row = tile * 32 + lane;
    const int64_t n_groups = K >> 8;
    const int64_t g_start = (n_groups * sp) / split_k;
    const int64_t g_end = (n_groups * (sp + 1)) / split_k;

    // Compact split-relative SMEM aligned on whole g=256 group boundaries.
    const int64_t b_start = g_start << 3;
    const int64_t b_end = g_end << 3;
    const int64_t n_blk_sp = b_end - b_start;
    int8_t* smem_xq = reinterpret_cast<int8_t*>(smem_raw);
    float* smem_xs = reinterpret_cast<float*>(smem_raw + n_blk_sp * 32);

    if (xq_pre != nullptr && xs_pre != nullptr) {
        constexpr int NTHREADS = SK * 32;
        const int tid = warp * 32 + lane;
        const int64_t n_vec = n_blk_sp << 1;  // 32 bytes per block / 16 bytes per uint4
        const uint4* src_v = reinterpret_cast<const uint4*>(xq_pre + (b_start << 5));
        uint4* dst_v = reinterpret_cast<uint4*>(smem_xq);
        for (int64_t i = tid; i < n_vec; i += NTHREADS) {
            dst_v[i] = __ldg(&src_v[i]);
        }
        for (int64_t lb = tid; lb < n_blk_sp; lb += NTHREADS) {
            smem_xs[lb] = __ldg(&xs_pre[b_start + lb]);
        }
    } else {
        for (int64_t b = b_start + warp; b < b_end; b += SK) {
            const int64_t lb = b - b_start;
            float xv = __half2float(__ldg(&x_f16[b * 32 + lane]));
            bool has_nan = (__any_sync(0xFFFFFFFFu, is_nan_f32(xv)) != 0);
            if (has_nan) {
                if (lane == 0) smem_xs[lb] = NAN;
                smem_xq[lb * 32 + lane] = 1;
            } else {
                float amax = warp_reduce_max(fabsf(xv));
                if (amax < 1e-30f) {
                    if (lane == 0) smem_xs[lb] = 0.0f;
                    smem_xq[lb * 32 + lane] = 0;
                } else {
                    if (lane == 0) smem_xs[lb] = amax / 127.0f;
                    float qf = rintf(xv * (127.0f / amax));
                    int qi = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, qf)));
                    smem_xq[lb * 32 + lane] = static_cast<int8_t>(qi);
                }
            }
        }
    }
    __syncthreads();

    const int32_t* x32 = reinterpret_cast<const int32_t*>(smem_xq);
    const int64_t k_u32 = K >> 4;
    const uint32_t* tile_w = weights + (tile * k_u32) * 32;
    const __half* tile_s = scales_f16 + (tile * n_groups) * 32;

    float acc = 0.0f;
    for (int64_t g = g_start + warp; g < g_end; g += SK) {
        const int64_t lb_base = (g - g_start) << 3;
        const int64_t k16_base = g << 4;
        float g_acc = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int64_t lb = lb_base + bi;
            const int64_t k16 = k16_base + (bi << 1);
            uint32_t w0 = __ldg(&tile_w[(k16 + 0) * 32 + lane]);
            uint32_t w1 = __ldg(&tile_w[(k16 + 1) * 32 + lane]);
            int32_t d_b = dot16_arm10_prmt(w0, x32 + lb * 8) + dot16_arm10_prmt(w1, x32 + lb * 8 + 4);
            g_acc = fmaf(static_cast<float>(d_b), smem_xs[lb], g_acc);
        }
        float sc = __half2float(__ldg(&tile_s[g * 32 + lane])) * ARM10_I8_SCALE;
        acc = fmaf(g_acc, sc, acc);
    }

    smem_red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sum = smem_red[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) sum += smem_red[s][lane];
        partial_f32[sp * O + row] = sum;
    }
}

__global__ void gemv_q2_g256_splitk_reduce_kernel(
    const float* __restrict__ partial_f32,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t split_k
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;
    if (row >= O) return;
    float sum = 0.0f;
    for (int64_t sp = 0; sp < split_k; ++sp) {
        sum += __ldg(&partial_f32[sp * O + row]);
    }
    out_f16[row] = clamp_f16(sum);
}

template <int SK>
__global__ void gemv_q2_arm7_m8_g256_prmt_kernel(
    const uint32_t* __restrict__ weights,
    const uint32_t* __restrict__ polarity_u32,
    const __half* __restrict__ scales_f16,
    const __half* __restrict__ x_f16,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t K
) {
    extern __shared__ uint8_t smem_raw[];
    int8_t* smem_xq = reinterpret_cast<int8_t*>(smem_raw);
    float* smem_xs = reinterpret_cast<float*>(smem_raw + K);
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    quantize_x_q8_1_smem<SK>(x_f16, smem_xq, smem_xs, K, warp, lane, ARM7_I8_SCALE);
    __syncthreads();

    const int32_t* x32 = reinterpret_cast<const int32_t*>(smem_xq);
    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t row = tile * 32 + lane;
    const int64_t k_u32 = K >> 4;
    const int64_t k_groups = K >> 3;
    const int64_t n_groups = K >> 8;
    const int64_t n_chunks64 = K >> 6;
    const uint32_t* tile_w = weights + (tile * k_u32) * 32;
    const uint32_t* tile_p = polarity_u32 + tile * k_groups;
    const __half* tile_s = scales_f16 + (tile * n_groups) * 32;

    float acc = 0.0f;
    for (int64_t c = warp; c < n_chunks64; c += SK) {
        const int64_t b0 = c << 1;
        const int64_t b1 = b0 + 1;
        const int64_t k16 = c << 2;
        const int64_t pg = k16 << 1;
        uint32_t w0 = __ldg(&tile_w[(k16 + 0) * 32 + lane]);
        uint32_t w1 = __ldg(&tile_w[(k16 + 1) * 32 + lane]);
        uint32_t w2 = __ldg(&tile_w[(k16 + 2) * 32 + lane]);
        uint32_t w3 = __ldg(&tile_w[(k16 + 3) * 32 + lane]);
        int32_t d_b0 = dot16_arm7_m8_prmt(w0, __ldg(&tile_p[pg + 0]), __ldg(&tile_p[pg + 1]), lane, x32 + b0 * 8)
                     + dot16_arm7_m8_prmt(w1, __ldg(&tile_p[pg + 2]), __ldg(&tile_p[pg + 3]), lane, x32 + b0 * 8 + 4);
        int32_t d_b1 = dot16_arm7_m8_prmt(w2, __ldg(&tile_p[pg + 4]), __ldg(&tile_p[pg + 5]), lane, x32 + b1 * 8)
                     + dot16_arm7_m8_prmt(w3, __ldg(&tile_p[pg + 6]), __ldg(&tile_p[pg + 7]), lane, x32 + b1 * 8 + 4);
        float cv = fmaf(static_cast<float>(d_b0), smem_xs[b0], static_cast<float>(d_b1) * smem_xs[b1]);
        float sc = __half2float(__ldg(&tile_s[(c >> 2) * 32 + lane]));
        acc = fmaf(cv, sc, acc);
    }

    smem_red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sum = smem_red[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) sum += smem_red[s][lane];
        out_f16[row] = clamp_f16(sum);
    }
}

template <int SK>
__global__ void fused_gemv_qkog_v_g256_prmt_kernel(
    const uint32_t* __restrict__ qkog_w,
    const __half* __restrict__ qkog_s,
    const uint32_t* __restrict__ v_w,
    const uint32_t* __restrict__ v_p,
    const __half* __restrict__ v_s,
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ xq_pre,
    const float* __restrict__ xs_pre,
    __half* __restrict__ out_qkog,
    __half* __restrict__ out_v,
    int64_t O_qkog,
    int64_t O_v,
    int64_t n_tiles_qkog,
    int64_t K
) {
    extern __shared__ uint8_t smem_raw[];
    int8_t* smem_xq = reinterpret_cast<int8_t*>(smem_raw);
    float* smem_xs = reinterpret_cast<float*>(smem_raw + K);
    __shared__ float smem_red[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int64_t bid = static_cast<int64_t>(blockIdx.x);
    if (xq_pre != nullptr && xs_pre != nullptr) {
        load_prequant_x_q8_1_smem<SK>(xq_pre, xs_pre, smem_xq, smem_xs, K, warp, lane);
    } else {
        quantize_x_q8_1_smem<SK>(x_f16, smem_xq, smem_xs, K, warp, lane, 1.0f);
    }
    __syncthreads();

    const int32_t* x32 = reinterpret_cast<const int32_t*>(smem_xq);
    const int64_t k_u32 = K >> 4;
    const int64_t n_groups = K >> 8;

    if (bid < n_tiles_qkog) {
        const int64_t tile = bid;
        const int64_t row = tile * 32 + lane;
        const uint32_t* tile_w = qkog_w + (tile * k_u32) * 32;
        const __half* tile_s = qkog_s + (tile * n_groups) * 32;
        float acc = 0.0f;
        for (int64_t g = warp; g < n_groups; g += SK) {
            const int64_t b_base = g << 3;
            const int64_t k16_base = g << 4;
            float g_acc = 0.0f;
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                const int64_t b = b_base + bi;
                const int64_t k16 = k16_base + (bi << 1);
                uint32_t w0 = __ldg(&tile_w[(k16 + 0) * 32 + lane]);
                uint32_t w1 = __ldg(&tile_w[(k16 + 1) * 32 + lane]);
                int32_t d_b = dot16_arm10_prmt(w0, x32 + b * 8) + dot16_arm10_prmt(w1, x32 + b * 8 + 4);
                g_acc = fmaf(static_cast<float>(d_b), smem_xs[b], g_acc);
            }
            float sc = __half2float(__ldg(&tile_s[g * 32 + lane])) * ARM10_I8_SCALE;
            acc = fmaf(g_acc, sc, acc);
        }
        smem_red[warp][lane] = acc;
        __syncthreads();
        if (warp == 0 && row < O_qkog) {
            float sum = smem_red[0][lane];
            #pragma unroll
            for (int s = 1; s < SK; ++s) sum += smem_red[s][lane];
            out_qkog[row] = clamp_f16(sum);
        }
    } else {
        const int64_t tile = bid - n_tiles_qkog;
        const int64_t row = tile * 32 + lane;
        const int64_t k_groups = K >> 3;
        const uint32_t* tile_w = v_w + (tile * k_u32) * 32;
        const uint32_t* tile_p = v_p + tile * k_groups;
        const __half* tile_s = v_s + (tile * n_groups) * 32;
        float acc = 0.0f;
        for (int64_t g = warp; g < n_groups; g += SK) {
            const int64_t b_base = g << 3;
            const int64_t k16_base = g << 4;
            float g_acc = 0.0f;
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                const int64_t b = b_base + bi;
                const int64_t k16 = k16_base + (bi << 1);
                const int64_t pg = k16 << 1;
                uint32_t w0 = __ldg(&tile_w[(k16 + 0) * 32 + lane]);
                uint32_t w1 = __ldg(&tile_w[(k16 + 1) * 32 + lane]);
                int32_t d_b = dot16_arm7_m8_prmt(w0, __ldg(&tile_p[pg + 0]), __ldg(&tile_p[pg + 1]), lane, x32 + b * 8)
                            + dot16_arm7_m8_prmt(w1, __ldg(&tile_p[pg + 2]), __ldg(&tile_p[pg + 3]), lane, x32 + b * 8 + 4);
                g_acc = fmaf(static_cast<float>(d_b), smem_xs[b], g_acc);
            }
            float sc = __half2float(__ldg(&tile_s[g * 32 + lane])) * ARM7_I8_SCALE;
            acc = fmaf(g_acc, sc, acc);
        }
        smem_red[warp][lane] = acc;
        __syncthreads();
        if (warp == 0 && row < O_v) {
            float sum = smem_red[0][lane];
            #pragma unroll
            for (int s = 1; s < SK; ++s) sum += smem_red[s][lane];
            out_v[row] = clamp_f16(sum);
        }
    }
}

__global__ void ffn_dense_swiglu_q2_g256_prmt_kernel(
    const uint32_t* __restrict__ gate_w,
    const __half* __restrict__ gate_s,
    const uint32_t* __restrict__ up_w,
    const __half* __restrict__ up_s,
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ xq_pre,
    const float* __restrict__ xs_pre,
    __half* __restrict__ out_f16,
    int64_t O,
    int64_t K
) {
    constexpr int SK = 8;
    extern __shared__ uint8_t smem_raw[];
    int8_t* smem_xq = reinterpret_cast<int8_t*>(smem_raw);
    float* smem_xs = reinterpret_cast<float*>(smem_raw + K);
    __shared__ float smem_red_g[SK][32];
    __shared__ float smem_red_u[SK][32];

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    if (xq_pre != nullptr && xs_pre != nullptr) {
        load_prequant_x_q8_1_smem<SK>(xq_pre, xs_pre, smem_xq, smem_xs, K, warp, lane);
    } else {
        quantize_x_q8_1_smem<SK>(x_f16, smem_xq, smem_xs, K, warp, lane, 1.0f);
    }
    __syncthreads();

    const int32_t* x32 = reinterpret_cast<const int32_t*>(smem_xq);
    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    const int64_t row = tile * 32 + lane;
    const int64_t k_u32 = K >> 4;
    const int64_t n_groups = K >> 8;
    const uint32_t* gw_tile = gate_w + (tile * k_u32) * 32;
    const __half* gs_tile = gate_s + (tile * n_groups) * 32;
    const uint32_t* uw_tile = up_w + (tile * k_u32) * 32;
    const __half* us_tile = up_s + (tile * n_groups) * 32;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int64_t g = warp; g < n_groups; g += SK) {
        const int64_t b_base = g << 3;
        const int64_t k16_base = g << 4;
        float g_acc_g = 0.0f;
        float g_acc_u = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int64_t b = b_base + bi;
            const int64_t k16 = k16_base + (bi << 1);
            const int32_t* xb = x32 + b * 8;
            const float xs = smem_xs[b];

            uint32_t gw0 = __ldg(&gw_tile[(k16 + 0) * 32 + lane]);
            uint32_t gw1 = __ldg(&gw_tile[(k16 + 1) * 32 + lane]);
            int32_t dg = dot16_arm10_prmt(gw0, xb) + dot16_arm10_prmt(gw1, xb + 4);
            g_acc_g = fmaf(static_cast<float>(dg), xs, g_acc_g);

            uint32_t uw0 = __ldg(&uw_tile[(k16 + 0) * 32 + lane]);
            uint32_t uw1 = __ldg(&uw_tile[(k16 + 1) * 32 + lane]);
            int32_t du = dot16_arm10_prmt(uw0, xb) + dot16_arm10_prmt(uw1, xb + 4);
            g_acc_u = fmaf(static_cast<float>(du), xs, g_acc_u);
        }
        const int64_t sc_idx = g * 32 + lane;
        float sc_g = __half2float(__ldg(&gs_tile[sc_idx])) * ARM10_I8_SCALE;
        float sc_u = __half2float(__ldg(&us_tile[sc_idx])) * ARM10_I8_SCALE;
        acc_g = fmaf(g_acc_g, sc_g, acc_g);
        acc_u = fmaf(g_acc_u, sc_u, acc_u);
    }

    smem_red_g[warp][lane] = acc_g;
    smem_red_u[warp][lane] = acc_u;
    __syncthreads();

    if (warp == 0 && row < O) {
        float sg = smem_red_g[0][lane];
        float su = smem_red_u[0][lane];
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            sg += smem_red_g[s][lane];
            su += smem_red_u[s][lane];
        }
        float out_val;
        if (is_nan_f32(sg)) {
            out_val = NAN;
        } else {
            float sig = 1.0f / (1.0f + expf(-sg));
            float silu = (sig == 0.0f) ? 0.0f : (sg * sig);
            out_val = silu * su;
        }
        out_f16[row] = clamp_f16(out_val);
    }
}

__device__ __forceinline__ void store_i8x4_scaled_h2(
    __half2* dst2, uint32_t w_i8x4, float sc
) {
    int8_t v0 = static_cast<int8_t>(w_i8x4 & 0xFFu);
    int8_t v1 = static_cast<int8_t>((w_i8x4 >> 8) & 0xFFu);
    int8_t v2 = static_cast<int8_t>((w_i8x4 >> 16) & 0xFFu);
    int8_t v3 = static_cast<int8_t>((w_i8x4 >> 24) & 0xFFu);
    dst2[0] = __halves2half2(clamp_f16(static_cast<float>(v0) * sc), clamp_f16(static_cast<float>(v1) * sc));
    dst2[1] = __halves2half2(clamp_f16(static_cast<float>(v2) * sc), clamp_f16(static_cast<float>(v3) * sc));
}

__global__ void dequant_q2_arm10_g256_prmt_to_f16_kernel(
    const uint32_t* __restrict__ weights,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    const int64_t k_u32 = K >> 4;
    const int64_t n_groups = K >> 8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_u32 = row_count * k_u32;
    if (idx >= total_u32) return;
    const int64_t rel_r = idx / k_u32;
    const int64_t k16 = idx - rel_r * k_u32;
    const int64_t g = k16 >> 4;
    const int64_t row = row_start + rel_r;
    const int64_t tile = row >> 5;
    const int64_t lane = row & 31;

    uint32_t w = __ldg(&weights[(tile * k_u32 + k16) * 32 + lane]);
    float sc = __half2float(__ldg(&scales_f16[(tile * n_groups + g) * 32 + lane])) * ARM10_I8_SCALE;
    __half2* dst2 = reinterpret_cast<__half2*>(out_f16 + rel_r * K + (k16 << 4));
    store_i8x4_scaled_h2(dst2 + 0, __byte_perm(LUT_ARM10_I8, 0u,  w        & 0x3333u), sc);
    store_i8x4_scaled_h2(dst2 + 2, __byte_perm(LUT_ARM10_I8, 0u, (w >>  2) & 0x3333u), sc);
    store_i8x4_scaled_h2(dst2 + 4, __byte_perm(LUT_ARM10_I8, 0u, (w >> 16) & 0x3333u), sc);
    store_i8x4_scaled_h2(dst2 + 6, __byte_perm(LUT_ARM10_I8, 0u, (w >> 18) & 0x3333u), sc);
}

__global__ void dequant_q2_arm7_m8_g256_prmt_to_f16_kernel(
    const uint32_t* __restrict__ weights,
    const uint32_t* __restrict__ polarity_u32,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    const int64_t k_u32 = K >> 4;
    const int64_t k_groups = K >> 3;
    const int64_t n_groups = K >> 8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_u32 = row_count * k_u32;
    if (idx >= total_u32) return;
    const int64_t rel_r = idx / k_u32;
    const int64_t k16 = idx - rel_r * k_u32;
    const int64_t g256 = k16 >> 4;
    const int64_t row = row_start + rel_r;
    const int64_t tile = row >> 5;
    const int64_t lane = row & 31;

    uint32_t w = __ldg(&weights[(tile * k_u32 + k16) * 32 + lane]);
    uint32_t p0 = __ldg(&polarity_u32[tile * k_groups + (k16 << 1)]);
    uint32_t p1 = __ldg(&polarity_u32[tile * k_groups + (k16 << 1) + 1]);
    float sc = __half2float(__ldg(&scales_f16[(tile * n_groups + g256) * 32 + lane])) * ARM7_I8_SCALE;
    float s0 = ((p0 >> lane) & 1u) ? -sc : sc;
    float s1 = ((p1 >> lane) & 1u) ? -sc : sc;
    __half2* dst2 = reinterpret_cast<__half2*>(out_f16 + rel_r * K + (k16 << 4));
    store_i8x4_scaled_h2(dst2 + 0, __byte_perm(LUT_ARM7_I8, 0u,  w        & 0x3333u), s0);
    store_i8x4_scaled_h2(dst2 + 2, __byte_perm(LUT_ARM7_I8, 0u, (w >>  2) & 0x3333u), s0);
    store_i8x4_scaled_h2(dst2 + 4, __byte_perm(LUT_ARM7_I8, 0u, (w >> 16) & 0x3333u), s1);
    store_i8x4_scaled_h2(dst2 + 6, __byte_perm(LUT_ARM7_I8, 0u, (w >> 18) & 0x3333u), s1);
}

__device__ __forceinline__ void unpack_i8x4_scaled_to_smem(
    __half* dst, uint32_t w_i8x4, float sc
) {
    int8_t v0 = static_cast<int8_t>(w_i8x4 & 0xFFu);
    int8_t v1 = static_cast<int8_t>((w_i8x4 >> 8) & 0xFFu);
    int8_t v2 = static_cast<int8_t>((w_i8x4 >> 16) & 0xFFu);
    int8_t v3 = static_cast<int8_t>((w_i8x4 >> 24) & 0xFFu);
    dst[0] = clamp_f16(static_cast<float>(v0) * sc);
    dst[1] = clamp_f16(static_cast<float>(v1) * sc);
    dst[2] = clamp_f16(static_cast<float>(v2) * sc);
    dst[3] = clamp_f16(static_cast<float>(v3) * sc);
}

// Coalesced tiled transpose dequant: 128B warp reads -> SMEM -> 16B (uint4) coalesced row-major writes.
__global__ void dequant_q2_arm10_g256_prmt_tiled_to_f16_kernel(
    const uint32_t* __restrict__ weights,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    __shared__ __half smem[4][32][18];
    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int64_t k_u32 = K >> 4;
    const int64_t n_groups = K >> 8;
    const int64_t k16 = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (k16 >= k_u32) return;

    const int64_t rel_tile = static_cast<int64_t>(blockIdx.y);
    const int64_t tile = (row_start >> 5) + rel_tile;
    const int64_t rel_r_base = rel_tile * 32;
    const int64_t g = k16 >> 4;

    uint32_t w = __ldg(&weights[(tile * k_u32 + k16) * 32 + lane]);
    float sc = __half2float(__ldg(&scales_f16[(tile * n_groups + g) * 32 + lane])) * ARM10_I8_SCALE;
    __half* srow = smem[warp][lane];
    unpack_i8x4_scaled_to_smem(srow +  0, __byte_perm(LUT_ARM10_I8, 0u,  w        & 0x3333u), sc);
    unpack_i8x4_scaled_to_smem(srow +  4, __byte_perm(LUT_ARM10_I8, 0u, (w >>  2) & 0x3333u), sc);
    unpack_i8x4_scaled_to_smem(srow +  8, __byte_perm(LUT_ARM10_I8, 0u, (w >> 16) & 0x3333u), sc);
    unpack_i8x4_scaled_to_smem(srow + 12, __byte_perm(LUT_ARM10_I8, 0u, (w >> 18) & 0x3333u), sc);
    __syncwarp();

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int r = s * 16 + (lane >> 1);
        int seg = lane & 1;
        if (rel_r_base + r < row_count) {
            const __half* src = &smem[warp][r][seg * 8];
            uint4 pack;
            pack.x = *reinterpret_cast<const uint32_t*>(src + 0);
            pack.y = *reinterpret_cast<const uint32_t*>(src + 2);
            pack.z = *reinterpret_cast<const uint32_t*>(src + 4);
            pack.w = *reinterpret_cast<const uint32_t*>(src + 6);
            *reinterpret_cast<uint4*>(out_f16 + (rel_r_base + r) * K + (k16 << 4) + seg * 8) = pack;
        }
    }
}

__global__ void dequant_q2_arm7_m8_g256_prmt_tiled_to_f16_kernel(
    const uint32_t* __restrict__ weights,
    const uint32_t* __restrict__ polarity_u32,
    const __half* __restrict__ scales_f16,
    __half* __restrict__ out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    __shared__ __half smem[4][32][18];
    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int64_t k_u32 = K >> 4;
    const int64_t k_groups = K >> 3;
    const int64_t n_groups = K >> 8;
    const int64_t k16 = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (k16 >= k_u32) return;

    const int64_t rel_tile = static_cast<int64_t>(blockIdx.y);
    const int64_t tile = (row_start >> 5) + rel_tile;
    const int64_t rel_r_base = rel_tile * 32;
    const int64_t g256 = k16 >> 4;

    uint32_t w = __ldg(&weights[(tile * k_u32 + k16) * 32 + lane]);
    uint32_t p0 = __ldg(&polarity_u32[tile * k_groups + (k16 << 1)]);
    uint32_t p1 = __ldg(&polarity_u32[tile * k_groups + (k16 << 1) + 1]);
    float sc = __half2float(__ldg(&scales_f16[(tile * n_groups + g256) * 32 + lane])) * ARM7_I8_SCALE;
    float s0 = ((p0 >> lane) & 1u) ? -sc : sc;
    float s1 = ((p1 >> lane) & 1u) ? -sc : sc;
    __half* srow = smem[warp][lane];
    unpack_i8x4_scaled_to_smem(srow +  0, __byte_perm(LUT_ARM7_I8, 0u,  w        & 0x3333u), s0);
    unpack_i8x4_scaled_to_smem(srow +  4, __byte_perm(LUT_ARM7_I8, 0u, (w >>  2) & 0x3333u), s0);
    unpack_i8x4_scaled_to_smem(srow +  8, __byte_perm(LUT_ARM7_I8, 0u, (w >> 16) & 0x3333u), s1);
    unpack_i8x4_scaled_to_smem(srow + 12, __byte_perm(LUT_ARM7_I8, 0u, (w >> 18) & 0x3333u), s1);
    __syncwarp();

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int r = s * 16 + (lane >> 1);
        int seg = lane & 1;
        if (rel_r_base + r < row_count) {
            const __half* src = &smem[warp][r][seg * 8];
            uint4 pack;
            pack.x = *reinterpret_cast<const uint32_t*>(src + 0);
            pack.y = *reinterpret_cast<const uint32_t*>(src + 2);
            pack.z = *reinterpret_cast<const uint32_t*>(src + 4);
            pack.w = *reinterpret_cast<const uint32_t*>(src + 6);
            *reinterpret_cast<uint4*>(out_f16 + (rel_r_base + r) * K + (k16 << 4) + seg * 8) = pack;
        }
    }
}

static inline void prefer_max_smem_once(const void* fn, bool& done_flag) {
    if (!done_flag) {
        cudaError_t err = cudaFuncSetAttribute(
            fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared
        );
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
        }
        done_flag = true;
    }
}

void launch_gemv_q2_arm10_g256_prmt_f16(
    const uint32_t* weights,
    const __half* scales_f16,
    const __half* x_f16,
    const int8_t* xq_pre,
    const float* xs_pre,
    __half* out_f16,
    int64_t O,
    int64_t K,
    float* partial_f32,
    int64_t split_k
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles = (O + 31) / 32;
    int64_t n_groups = K >> 8;

    if (split_k > 1 && partial_f32 != nullptr) {
        if (split_k > n_groups) split_k = n_groups;
    }
    if (split_k > 1 && partial_f32 != nullptr) {
        int64_t max_groups_sp = (n_groups + split_k - 1) / split_k;
        size_t smem_bytes = static_cast<size_t>(max_groups_sp * 8) * (32u + sizeof(float));
        static bool smem_attr_sp4 = false;
        prefer_max_smem_once(reinterpret_cast<const void*>(gemv_q2_arm10_g256_prmt_splitk_kernel<4>), smem_attr_sp4);
        dim3 grid_sp(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(split_k), 1);
        dim3 block4(32, 4, 1);
        gemv_q2_arm10_g256_prmt_splitk_kernel<4><<<grid_sp, block4, smem_bytes, stream>>>(
            weights, scales_f16, x_f16, xq_pre, xs_pre, partial_f32, O, K, split_k
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        gemv_q2_g256_splitk_reduce_kernel<<<static_cast<unsigned int>(n_tiles), 32, 0, stream>>>(
            partial_f32, out_f16, O, split_k
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    size_t smem_bytes = static_cast<size_t>(K) + static_cast<size_t>(K >> 5) * sizeof(float);
    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);
    if (n_tiles <= 256 && K <= 6144) {
        dim3 block4(32, 4, 1);
        gemv_q2_arm10_g256_prmt_kernel<4><<<grid, block4, smem_bytes, stream>>>(
            weights, scales_f16, x_f16, xq_pre, xs_pre, out_f16, O, K
        );
    } else {
        if (smem_bytes > 8192) {
            static bool smem_attr_sk8 = false;
            prefer_max_smem_once(reinterpret_cast<const void*>(gemv_q2_arm10_g256_prmt_kernel<8>), smem_attr_sk8);
        }
        dim3 block8(32, 8, 1);
        gemv_q2_arm10_g256_prmt_kernel<8><<<grid, block8, smem_bytes, stream>>>(
            weights, scales_f16, x_f16, xq_pre, xs_pre, out_f16, O, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_gemv_q2_arm7_m8_g256_prmt_f16(
    const uint32_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles = (O + 31) / 32;
    size_t smem_bytes = static_cast<size_t>(K) + static_cast<size_t>(K >> 5) * sizeof(float);
    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);
    dim3 block(32, 8, 1);
    gemv_q2_arm7_m8_g256_prmt_kernel<8><<<grid, block, smem_bytes, stream>>>(
        weights, polarity_u32, scales_f16, x_f16, out_f16, O, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fused_gemv_qkog_v_g256_prmt_f16(
    const uint32_t* qkog_w,
    const __half* qkog_s,
    const uint32_t* v_w,
    const uint32_t* v_p,
    const __half* v_s,
    const __half* x_f16,
    const int8_t* xq_pre,
    const float* xs_pre,
    __half* out_qkog,
    __half* out_v,
    int64_t O_qkog,
    int64_t O_v,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles_qkog = (O_qkog + 31) / 32;
    int64_t n_tiles_v = (O_v + 31) / 32;
    int64_t total_tiles = n_tiles_qkog + n_tiles_v;
    size_t smem_bytes = static_cast<size_t>(K) + static_cast<size_t>(K >> 5) * sizeof(float);
    dim3 grid(static_cast<unsigned int>(total_tiles), 1, 1);
    dim3 block8(32, 8, 1);
    fused_gemv_qkog_v_g256_prmt_kernel<8><<<grid, block8, smem_bytes, stream>>>(
        qkog_w, qkog_s, v_w, v_p, v_s, x_f16, xq_pre, xs_pre, out_qkog, out_v, O_qkog, O_v, n_tiles_qkog, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_ffn_dense_swiglu_q2_g256_prmt_f16(
    const uint32_t* gate_w,
    const __half* gate_s,
    const uint32_t* up_w,
    const __half* up_s,
    const __half* x_f16,
    const int8_t* xq_pre,
    const float* xs_pre,
    __half* out_f16,
    int64_t O,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_tiles = (O + 31) / 32;
    size_t smem_bytes = static_cast<size_t>(K) + static_cast<size_t>(K >> 5) * sizeof(float);
    dim3 grid(static_cast<unsigned int>(n_tiles), 1, 1);
    dim3 block(32, 8, 1);
    ffn_dense_swiglu_q2_g256_prmt_kernel<<<grid, block, smem_bytes, stream>>>(
        gate_w, gate_s, up_w, up_s, x_f16, xq_pre, xs_pre, out_f16, O, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_dequant_q2_arm10_g256_prmt_to_f16(
    const uint32_t* weights,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if ((row_start & 31) == 0 && (K & 15) == 0 && ((reinterpret_cast<uintptr_t>(out_f16) & 15u) == 0u)) {
        int64_t k_u32 = K >> 4;
        int64_t n_tiles_rc = (row_count + 31) / 32;
        dim3 grid(static_cast<unsigned int>((k_u32 + 3) / 4), static_cast<unsigned int>(n_tiles_rc), 1);
        dim3 block(32, 4, 1);
        dequant_q2_arm10_g256_prmt_tiled_to_f16_kernel<<<grid, block, 0, stream>>>(
            weights, scales_f16, out_f16, row_start, row_count, K
        );
    } else {
        int64_t total = row_count * (K >> 4);
        int64_t blocks = (total + 255) / 256;
        dequant_q2_arm10_g256_prmt_to_f16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            weights, scales_f16, out_f16, row_start, row_count, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_dequant_q2_arm7_m8_g256_prmt_to_f16(
    const uint32_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if ((row_start & 31) == 0 && (K & 15) == 0 && ((reinterpret_cast<uintptr_t>(out_f16) & 15u) == 0u)) {
        int64_t k_u32 = K >> 4;
        int64_t n_tiles_rc = (row_count + 31) / 32;
        dim3 grid(static_cast<unsigned int>((k_u32 + 3) / 4), static_cast<unsigned int>(n_tiles_rc), 1);
        dim3 block(32, 4, 1);
        dequant_q2_arm7_m8_g256_prmt_tiled_to_f16_kernel<<<grid, block, 0, stream>>>(
            weights, polarity_u32, scales_f16, out_f16, row_start, row_count, K
        );
    } else {
        int64_t total = row_count * (K >> 4);
        int64_t blocks = (total + 255) / 256;
        dequant_q2_arm7_m8_g256_prmt_to_f16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            weights, polarity_u32, scales_f16, out_f16, row_start, row_count, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// Q4_0 (4.50 bpw) & Q6_K (6.5625 bpw) Hardware __dp4a GEMV & Embed
// ==============================================================================

__global__ void gemv_q4_0_dp4a_kernel(
    const uint8_t* __restrict__ q4_data,
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ xq_pre,
    const float* __restrict__ xs_pre,
    float* __restrict__ out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride
) {
    extern __shared__ uint8_t smem_raw[];
    const int64_t n_blocks = K >> 5;
    int8_t* smem_xq = reinterpret_cast<int8_t*>(smem_raw);
    float* smem_xs = reinterpret_cast<float*>(smem_raw + K);

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);

    if (xq_pre != nullptr && xs_pre != nullptr) {
        load_prequant_x_q8_1_smem<Q8_WARPS_PER_CTA>(xq_pre, xs_pre, smem_xq, smem_xs, K, warp, lane);
    } else {
        for (int64_t b = warp; b < n_blocks; b += Q8_WARPS_PER_CTA) {
            float xv = __half2float(__ldg(&x_f16[b * 32 + lane]));
            bool has_nan = (__any_sync(0xFFFFFFFFu, is_nan_f32(xv)) != 0);
            if (has_nan) {
                if (lane == 0) smem_xs[b] = NAN;
                smem_xq[b * 32 + lane] = 1;
            } else {
                float amax = warp_reduce_max(fabsf(xv));
                if (amax < 1e-30f) {
                    if (lane == 0) smem_xs[b] = 0.0f;
                    smem_xq[b * 32 + lane] = 0;
                } else {
                    float scale = amax / 127.0f;
                    float inv = 127.0f / amax;
                    if (lane == 0) smem_xs[b] = scale;
                    float qf = rintf(xv * inv);
                    int qi = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, qf)));
                    smem_xq[b * 32 + lane] = static_cast<int8_t>(qi);
                }
            }
        }
    }
    __syncthreads();

    // 4 lanes per 32-elem block x 8 blocks = 256 weights/iter (128B coalesced load, zero duplicates).
    const int b_in_su = lane >> 2;
    const int w_in_blk = lane & 3;
    const int64_t half_k = K >> 1;
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * Q8_ROWS_PER_CTA + warp * Q8_ROWS_PER_WARP;

    #pragma unroll
    for (int r_off = 0; r_off < Q8_ROWS_PER_WARP; ++r_off) {
        const int64_t row = row_base + r_off;
        if (row >= O) break;
        const uint8_t* row_ptr = q4_data + row * row_stride;
        const __half* w_scales = reinterpret_cast<const __half*>(row_ptr + half_k);
        float acc = 0.0f;

        for (int64_t base_b = 0; base_b < n_blocks; base_b += 8) {
            int64_t b = base_b + b_in_su;
            int32_t d = 0;
            if (b < n_blocks) {
                uint32_t p4 = __ldg(reinterpret_cast<const uint32_t*>(row_ptr + b * 16 + w_in_blk * 4));
                // Zero-borrow signed int8x4 bias: u4 in [0..15] -> (u4 - 8) in [-8..+7]
                int32_t w_lo = static_cast<int32_t>(((p4 & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                int32_t w_hi = static_cast<int32_t>((((p4 >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                int32_t x_lo = *reinterpret_cast<const int32_t*>(smem_xq + b * 32 + w_in_blk * 4);
                int32_t x_hi = *reinterpret_cast<const int32_t*>(smem_xq + b * 32 + (w_in_blk + 4) * 4);
                d = __dp4a(w_lo, x_lo, __dp4a(w_hi, x_hi, 0));
            }
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            if (b < n_blocks && w_in_blk == 0) {
                float ws = __half2float(__ldg(&w_scales[b]));
                acc = fmaf(static_cast<float>(d), ws * smem_xs[b], acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) out_f32[row] = acc;
    }
}

void launch_gemv_q4_0_dp4a_f16(
    const uint8_t* q4_data,
    const __half* x_f16,
    const int8_t* xq_pre,
    const float* xs_pre,
    float* out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t grid_x = (O + Q8_ROWS_PER_CTA - 1) / Q8_ROWS_PER_CTA;
    dim3 grid(static_cast<unsigned int>(grid_x), 1, 1);
    dim3 block(32, Q8_WARPS_PER_CTA, 1);
    int64_t n_blocks = K >> 5;
    size_t smem_bytes = static_cast<size_t>(K) + static_cast<size_t>(n_blocks) * sizeof(float);
    gemv_q4_0_dp4a_kernel<<<grid, block, smem_bytes, stream>>>(
        q4_data, x_f16, xq_pre, xs_pre, out_f32, O, K, row_stride
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void embed_lookup_q4_0_dev_kernel(
    const uint8_t* __restrict__ q4_data,
    const int32_t* __restrict__ token_id_dev,
    __half* __restrict__ out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    int64_t tid = static_cast<int64_t>(token_id_dev[0]);
    if (tid < 0 || tid >= V) {
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            out_f16[k] = __float2half_rn(NAN);
        }
        return;
    }
    const uint8_t* row_ptr = q4_data + tid * row_stride;
    const __half* scales = reinterpret_cast<const __half*>(row_ptr + (K >> 1));
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        int64_t b = k >> 5;
        int64_t rem = k & 31;
        uint8_t byte = __ldg(&row_ptr[b * 16 + (rem & 15)]);
        uint8_t q_u4 = (rem < 16) ? (byte & 0x0Fu) : (byte >> 4);
        float sc = __half2float(__ldg(&scales[b]));
        out_f16[k] = clamp_f16(static_cast<float>(static_cast<int>(q_u4) - 8) * sc);
    }
}

__global__ void embed_lookup_q4_0_batch_kernel(
    const uint8_t* __restrict__ q4_data,
    const int32_t* __restrict__ token_ids,
    __half* __restrict__ out_f16,
    int64_t M,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    int64_t tid = static_cast<int64_t>(token_ids[m]);
    __half* dst = out_f16 + m * K;
    if (tid < 0 || tid >= V) {
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            dst[k] = __float2half_rn(NAN);
        }
        return;
    }
    const uint8_t* row_ptr = q4_data + tid * row_stride;
    const __half* scales = reinterpret_cast<const __half*>(row_ptr + (K >> 1));
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        int64_t b = k >> 5;
        int64_t rem = k & 31;
        uint8_t byte = __ldg(&row_ptr[b * 16 + (rem & 15)]);
        uint8_t q_u4 = (rem < 16) ? (byte & 0x0Fu) : (byte >> 4);
        float sc = __half2float(__ldg(&scales[b]));
        dst[k] = clamp_f16(static_cast<float>(static_cast<int>(q_u4) - 8) * sc);
    }
}

void launch_embed_lookup_q4_0_f16(
    const uint8_t* q4_data,
    const int32_t* token_id_dev,
    __half* out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    unsigned int threads = static_cast<unsigned int>(K < 256 ? K : 256);
    embed_lookup_q4_0_dev_kernel<<<1, threads, 0, stream>>>(q4_data, token_id_dev, out_f16, V, K, row_stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_embed_lookup_q4_0_batch_f16(
    const uint8_t* q4_data,
    const int32_t* token_ids,
    __half* out_f16,
    int64_t M,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    unsigned int threads = static_cast<unsigned int>(K < 256 ? K : 256);
    embed_lookup_q4_0_batch_kernel<<<static_cast<unsigned int>(M), threads, 0, stream>>>(
        q4_data, token_ids, out_f16, M, V, K, row_stride
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void gemv_q6_k_dp4a_kernel(
    const uint8_t* __restrict__ q6_data,
    const __half* __restrict__ x_f16,
    const int8_t* __restrict__ xq_pre,
    const float* __restrict__ xs_pre,
    float* __restrict__ out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride
) {
    extern __shared__ uint8_t smem_raw[];
    const int64_t n_blocks32 = K >> 5;
    int8_t* smem_xq = reinterpret_cast<int8_t*>(smem_raw);
    float* smem_xs = reinterpret_cast<float*>(smem_raw + K);

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);

    if (xq_pre != nullptr && xs_pre != nullptr) {
        load_prequant_x_q8_1_smem<Q8_WARPS_PER_CTA>(xq_pre, xs_pre, smem_xq, smem_xs, K, warp, lane);
    } else {
        for (int64_t b = warp; b < n_blocks32; b += Q8_WARPS_PER_CTA) {
            float xv = __half2float(__ldg(&x_f16[b * 32 + lane]));
            bool has_nan = (__any_sync(0xFFFFFFFFu, is_nan_f32(xv)) != 0);
            if (has_nan) {
                if (lane == 0) smem_xs[b] = NAN;
                smem_xq[b * 32 + lane] = 1;
            } else {
                float amax = warp_reduce_max(fabsf(xv));
                if (amax < 1e-30f) {
                    if (lane == 0) smem_xs[b] = 0.0f;
                    smem_xq[b * 32 + lane] = 0;
                } else {
                    float scale = amax / 127.0f;
                    float inv = 127.0f / amax;
                    if (lane == 0) smem_xs[b] = scale;
                    float qf = rintf(xv * inv);
                    int qi = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, qf)));
                    smem_xq[b * 32 + lane] = static_cast<int8_t>(qi);
                }
            }
        }
    }
    __syncthreads();

    // 1 full 256-weight super-block per warp iter: 4 lanes/block x 8 blocks = 32 lanes.
    const int b_in_su = lane >> 2;
    const int w_in_blk = lane & 3;
    const int qh_shift = w_in_blk & 2;
    const int64_t n_super = K >> 8;
    const int64_t off_qh = K >> 1;
    const int64_t off_sc = (3 * K) >> 2;
    const int64_t off_d = (13 * K) >> 4;
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * Q8_ROWS_PER_CTA + warp * Q8_ROWS_PER_WARP;

    #pragma unroll
    for (int r_off = 0; r_off < Q8_ROWS_PER_WARP; ++r_off) {
        const int64_t row = row_base + r_off;
        if (row >= O) break;
        const uint8_t* row_ptr = q6_data + row * row_stride;
        const uint8_t* ql_ptr = row_ptr;
        const uint8_t* qh_ptr = row_ptr + off_qh;
        const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(row_ptr + off_sc);
        const __half* d_scales = reinterpret_cast<const __half*>(row_ptr + off_d);
        float acc = 0.0f;

        for (int64_t su = 0; su < n_super; ++su) {
            // Single 128B coalesced ql load + single 64B cache-line qh load per super-block.
            uint32_t ql_raw = __ldg(reinterpret_cast<const uint32_t*>(ql_ptr + su * 128) + lane);
            uint32_t ql_lo = ql_raw & 0x0F0F0F0Fu;
            uint32_t ql_hi = (ql_raw >> 4) & 0x0F0F0F0Fu;

            uint32_t qh_raw = __ldg(reinterpret_cast<const uint32_t*>(qh_ptr + su * 64 + b_in_su * 8 + (w_in_blk & 1) * 4));
            uint32_t qh_lo = ((qh_raw >> qh_shift) & 0x03030303u) << 4;
            uint32_t qh_hi = ((qh_raw >> (qh_shift + 4)) & 0x03030303u) << 4;

            // Zero-borrow signed int8x4 bias: u6 in [0..63] -> (u6 - 32) in [-32..+31]
            int32_t w_lo = static_cast<int32_t>(((ql_lo | qh_lo) + 0x60606060u) ^ 0x80808080u);
            int32_t w_hi = static_cast<int32_t>(((ql_hi | qh_hi) + 0x60606060u) ^ 0x80808080u);

            int64_t b = (su << 3) + b_in_su;
            int32_t x_lo = *reinterpret_cast<const int32_t*>(smem_xq + b * 32 + w_in_blk * 4);
            int32_t x_hi = *reinterpret_cast<const int32_t*>(smem_xq + b * 32 + (w_in_blk + 4) * 4);
            int32_t d_lo = __dp4a(w_lo, x_lo, 0);
            int32_t d_hi = __dp4a(w_hi, x_hi, 0);

            d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 2);
            d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 1);
            d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 2);
            d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 1);
            if (w_in_blk == 0) {
                int32_t sc0 = static_cast<int32_t>(__ldg(&sc_ptr[b * 2 + 0]));
                int32_t sc1 = static_cast<int32_t>(__ldg(&sc_ptr[b * 2 + 1]));
                float d_val = __half2float(__ldg(&d_scales[su]));
                acc = fmaf(static_cast<float>(d_lo * sc0 + d_hi * sc1), d_val * smem_xs[b], acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) out_f32[row] = acc;
    }
}

void launch_gemv_q6_k_dp4a_f16(
    const uint8_t* q6_data,
    const __half* x_f16,
    const int8_t* xq_pre,
    const float* xs_pre,
    float* out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t grid_x = (O + Q8_ROWS_PER_CTA - 1) / Q8_ROWS_PER_CTA;
    dim3 grid(static_cast<unsigned int>(grid_x), 1, 1);
    dim3 block(32, Q8_WARPS_PER_CTA, 1);
    int64_t n_blocks32 = K >> 5;
    size_t smem_bytes = static_cast<size_t>(K) + static_cast<size_t>(n_blocks32) * sizeof(float);
    gemv_q6_k_dp4a_kernel<<<grid, block, smem_bytes, stream>>>(
        q6_data, x_f16, xq_pre, xs_pre, out_f32, O, K, row_stride
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void embed_lookup_q6_k_dev_kernel(
    const uint8_t* __restrict__ q6_data,
    const int32_t* __restrict__ token_id_dev,
    __half* __restrict__ out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    int64_t tid = static_cast<int64_t>(token_id_dev[0]);
    if (tid < 0 || tid >= V) {
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            out_f16[k] = __float2half_rn(NAN);
        }
        return;
    }
    const uint8_t* row_ptr = q6_data + tid * row_stride;
    const uint8_t* qh_ptr = row_ptr + (K >> 1);
    const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(row_ptr + ((3 * K) >> 2));
    const __half* d_scales = reinterpret_cast<const __half*>(row_ptr + ((13 * K) >> 4));
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        int64_t b32 = k >> 5;
        int64_t rem = k & 31;
        uint8_t ql_b = __ldg(&row_ptr[b32 * 16 + (rem & 15)]);
        uint8_t ql_u4 = (rem < 16) ? (ql_b & 0x0Fu) : (ql_b >> 4);
        uint8_t qh_b = __ldg(&qh_ptr[b32 * 8 + (rem & 7)]);
        uint8_t qh_u2 = (qh_b >> ((rem >> 3) * 2)) & 0x03u;
        int q_i6 = static_cast<int>(ql_u4 | (qh_u2 << 4)) - 32;
        float s_eff = static_cast<float>(__ldg(&sc_ptr[k >> 4])) * __half2float(__ldg(&d_scales[k >> 8]));
        out_f16[k] = clamp_f16(static_cast<float>(q_i6) * s_eff);
    }
}

__global__ void embed_lookup_q6_k_batch_kernel(
    const uint8_t* __restrict__ q6_data,
    const int32_t* __restrict__ token_ids,
    __half* __restrict__ out_f16,
    int64_t M,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    int64_t tid = static_cast<int64_t>(token_ids[m]);
    __half* dst = out_f16 + m * K;
    if (tid < 0 || tid >= V) {
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            dst[k] = __float2half_rn(NAN);
        }
        return;
    }
    const uint8_t* row_ptr = q6_data + tid * row_stride;
    const uint8_t* qh_ptr = row_ptr + (K >> 1);
    const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(row_ptr + ((3 * K) >> 2));
    const __half* d_scales = reinterpret_cast<const __half*>(row_ptr + ((13 * K) >> 4));
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        int64_t b32 = k >> 5;
        int64_t rem = k & 31;
        uint8_t ql_b = __ldg(&row_ptr[b32 * 16 + (rem & 15)]);
        uint8_t ql_u4 = (rem < 16) ? (ql_b & 0x0Fu) : (ql_b >> 4);
        uint8_t qh_b = __ldg(&qh_ptr[b32 * 8 + (rem & 7)]);
        uint8_t qh_u2 = (qh_b >> ((rem >> 3) * 2)) & 0x03u;
        int q_i6 = static_cast<int>(ql_u4 | (qh_u2 << 4)) - 32;
        float s_eff = static_cast<float>(__ldg(&sc_ptr[k >> 4])) * __half2float(__ldg(&d_scales[k >> 8]));
        dst[k] = clamp_f16(static_cast<float>(q_i6) * s_eff);
    }
}

void launch_embed_lookup_q6_k_f16(
    const uint8_t* q6_data,
    const int32_t* token_id_dev,
    __half* out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    unsigned int threads = static_cast<unsigned int>(K < 256 ? K : 256);
    embed_lookup_q6_k_dev_kernel<<<1, threads, 0, stream>>>(q6_data, token_id_dev, out_f16, V, K, row_stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_embed_lookup_q6_k_batch_f16(
    const uint8_t* q6_data,
    const int32_t* token_ids,
    __half* out_f16,
    int64_t M,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    unsigned int threads = static_cast<unsigned int>(K < 256 ? K : 256);
    embed_lookup_q6_k_batch_kernel<<<static_cast<unsigned int>(M), threads, 0, stream>>>(
        q6_data, token_ids, out_f16, M, V, K, row_stride
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace ralph
