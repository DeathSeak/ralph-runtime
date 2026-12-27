#include "ralph_common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace ralph {

// +1 float per 32 floats eliminates 32-way bank conflicts during transposed warp-shuffle FWHT
#define SMEM33(i) ((i) + ((i) >> 5))

// Compile-time exact normalized 12x12 Paley Hadamard matrix matching scalar.rs & reference.py
constexpr float INV_SQRT12 = 0.2886751345948129f;
__constant__ float PALEY12_MATRIX[12][12] = {
    { INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12},
    { INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12},
    { INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12},
    { INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12, -INV_SQRT12},
    { INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12},
    { INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12, -INV_SQRT12},
    { INV_SQRT12, -INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12},
    { INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12,  INV_SQRT12,  INV_SQRT12},
    { INV_SQRT12,  INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12,  INV_SQRT12},
    { INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12},
    { INV_SQRT12, -INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12},
    { INV_SQRT12,  INV_SQRT12, -INV_SQRT12,  INV_SQRT12,  INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12, -INV_SQRT12,  INV_SQRT12, -INV_SQRT12, -INV_SQRT12},
};

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_fwht32(float v, int lane) {
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, s);
        v = (lane & s) ? (other - v) : (v + other);
    }
    return v;
}

__device__ __forceinline__ void smem_fwht_pow2(float* buf, int n, int tid, int nthreads) {
    for (int step = 1; step < n; step <<= 1) {
        int low_mask = step - 1;
        for (int p = tid; p < (n >> 1); p += nthreads) {
            int idx0 = ((p & ~low_mask) << 1) | (p & low_mask);
            int idx1 = idx0 | step;
            float a = buf[idx0];
            float b = buf[idx1];
            buf[idx0] = a + b;
            buf[idx1] = a - b;
        }
        __syncthreads();
    }
}

// Fast shared-memory FWHT dispatcher operating in-place on `smem_buf` (which uses SMEM33 when D in {1024,4096}, else flat).
// Precondition: caller populated normalized & Rademacher-scaled values in smem_buf and executed __syncthreads().
__device__ __forceinline__ void run_fwht_from_smem33_and_store(
    float* smem_pad,
    __half* out_row,
    int64_t D,
    int tid
) {
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (D == 1024) {
        // 32 rows x 32 cols -> 1 barrier total, zero bank conflicts
        for (int blk = warp; blk < 32; blk += 8) {
            float v = smem_pad[blk * 33 + lane];
            smem_pad[blk * 33 + lane] = warp_fwht32(v, lane);
        }
        __syncthreads();
        constexpr float scale1024 = 0.03125f;  // 1 / sqrt(1024)
        for (int col = warp; col < 32; col += 8) {
            float v = smem_pad[lane * 33 + col];
            v = warp_fwht32(v, lane);
            out_row[lane * 32 + col] = clamp_f16(v * scale1024);
        }
        return;
    }

    if (D == 4096) {
        // 4 x 32 x 32 -> 2 barriers total, zero bank conflicts
        for (int blk = warp; blk < 128; blk += 8) {
            float v = smem_pad[blk * 33 + lane];
            smem_pad[blk * 33 + lane] = warp_fwht32(v, lane);
        }
        __syncthreads();
        for (int p = warp; p < 128; p += 8) {
            int sb = p >> 5;
            int col = p & 31;
            int off = (sb * 32 + lane) * 33 + col;
            float v = smem_pad[off];
            smem_pad[off] = warp_fwht32(v, lane);
        }
        __syncthreads();
        constexpr float scale4096 = 0.015625f;  // 1 / sqrt(4096)
        for (int idx = tid; idx < 1024; idx += 256) {
            int m = idx >> 5;
            int c = idx & 31;
            float v0 = smem_pad[m * 33 + c];
            float v1 = smem_pad[(32 + m) * 33 + c];
            float v2 = smem_pad[(64 + m) * 33 + c];
            float v3 = smem_pad[(96 + m) * 33 + c];
            float a0 = v0 + v1;
            float a1 = v0 - v1;
            float a2 = v2 + v3;
            float a3 = v2 - v3;
            int base = (m << 5) + c;
            out_row[base]        = clamp_f16((a0 + a2) * scale4096);
            out_row[1024 + base] = clamp_f16((a1 + a3) * scale4096);
            out_row[2048 + base] = clamp_f16((a0 - a2) * scale4096);
            out_row[3072 + base] = clamp_f16((a1 - a3) * scale4096);
        }
        return;
    }

    // Repack SMEM33 -> flat indices before generic pow2 / Paley-12 butterflies when D not in {1024, 4096}
    // For other D <= 4096 the caller uses flat smem indexing.
}

// ==============================================================================
// 1. Fused (optional OGA sigmoid) + RMSNorm + Rademacher + Warp-Shuffle FWHT
// ==============================================================================

__device__ __forceinline__ void quantize_block32_q8_1_store(
    float xv,
    int8_t* out_xq_i8,
    float* out_xs_f32,
    int64_t b,
    int lane
) {
    bool has_nan = (__any_sync(0xFFFFFFFFu, is_nan_f32(xv)) != 0);
    if (has_nan) {
        if (lane == 0) out_xs_f32[b] = NAN;
        out_xq_i8[b * 32 + lane] = 1;
    } else {
        float amax = warp_reduce_max(fabsf(xv));
        if (amax < 1e-30f) {
            if (lane == 0) out_xs_f32[b] = 0.0f;
            out_xq_i8[b * 32 + lane] = 0;
        } else {
            float scale = amax / 127.0f;
            float inv = 127.0f / amax;
            if (lane == 0) out_xs_f32[b] = scale;
            float qf = rintf(xv * inv);
            int qi = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, qf)));
            out_xq_i8[b * 32 + lane] = static_cast<int8_t>(qi);
        }
    }
}

// Quantize a freshly written FP16 row (L1-hot) into raw Q8_1 (no codebook scale baked in).
__device__ __forceinline__ void quantize_f16_row_q8_1(
    const __half* row_f16,
    int8_t* out_xq_i8,
    float* out_xs_f32,
    int64_t D,
    int warp,
    int lane
) {
    __syncthreads();
    const int64_t n_blocks = D >> 5;
    for (int64_t b = warp; b < n_blocks; b += 8) {
        float xv = __half2float(row_f16[b * 32 + lane]);
        quantize_block32_q8_1_store(xv, out_xq_i8, out_xs_f32, b, lane);
    }
}

__global__ void rmsnorm_fwht_rademacher_kernel(
    const __half* __restrict__ x_f16,
    const __half* __restrict__ og_f16,
    const float* __restrict__ norm_w_f32,
    const float* __restrict__ rad_f32,
    __half* __restrict__ out_f16,
    int8_t* __restrict__ out_xq_i8,
    float* __restrict__ out_xs_f32,
    int64_t D,
    bool apply_fwht,
    float eps
) {
    extern __shared__ float smem_d[];
    __shared__ double smem_sq[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const __half* x_row = x_f16 + m * D;
    const __half* og_row = og_f16 ? (og_f16 + m * D) : nullptr;
    __half* out_row = out_f16 + m * D;

    const bool use_pad33 = apply_fwht && (D == 1024 || D == 4096);
    const bool use_smem_full = (D <= 4096);
    double local_sq = 0.0;
    for (int64_t i = tid; i < D; i += 256) {
        float v = __half2float(__ldg(&x_row[i]));
        if (og_row != nullptr) {
            float g = __half2float(__ldg(&og_row[i]));
            v *= (1.0f / (1.0f + expf(-g)));
        }
        if (use_smem_full) {
            smem_d[use_pad33 ? SMEM33(i) : i] = v;
        }
        local_sq += static_cast<double>(v) * static_cast<double>(v);
    }

    float inv_rms = 1.0f;
    if (norm_w_f32 != nullptr) {
        double wsum = warp_reduce_sum_f64(local_sq);
        if (lane == 0) smem_sq[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 8) ? smem_sq[lane] : 0.0;
            double total = warp_reduce_sum_f64(v);
            if (lane == 0) smem_sq[0] = total;
        }
        __syncthreads();

        double sum_sq = smem_sq[0];
        inv_rms = static_cast<float>(rsqrt(sum_sq / static_cast<double>(D) + static_cast<double>(eps)));
        if (!is_finite_f32(static_cast<float>(sum_sq))) {
            inv_rms = NAN;
        }
    }

    if (!apply_fwht) {
        for (int64_t i = tid; i < D; i += 256) {
            float v = use_smem_full ? smem_d[i] : __half2float(__ldg(&x_row[i]));
            if (!use_smem_full && og_row != nullptr) {
                float g = __half2float(__ldg(&og_row[i]));
                v *= (1.0f / (1.0f + expf(-g)));
            }
            float w = norm_w_f32 ? __ldg(&norm_w_f32[i]) : 1.0f;
            float r = rad_f32 ? __ldg(&rad_f32[i]) : 1.0f;
            out_row[i] = clamp_f16(v * inv_rms * w * r);
        }
        if (m == 0 && out_xq_i8 != nullptr && out_xs_f32 != nullptr) {
            quantize_f16_row_q8_1(out_row, out_xq_i8, out_xs_f32, D, warp, lane);
        }
        return;
    }

    if (use_smem_full) {
        for (int64_t i = tid; i < D; i += 256) {
            int64_t idx = use_pad33 ? SMEM33(i) : i;
            float w = norm_w_f32 ? __ldg(&norm_w_f32[i]) : 1.0f;
            float v = smem_d[idx] * inv_rms * w;
            if (rad_f32 != nullptr) v *= __ldg(&rad_f32[i]);
            smem_d[idx] = v;
        }
        __syncthreads();

        if (use_pad33) {
            run_fwht_from_smem33_and_store(smem_d, out_row, D, tid);
        } else if ((D >= 8) && ((D & (D - 1)) == 0)) {
            int n = static_cast<int>(D);
            smem_fwht_pow2(smem_d, n, tid, 256);
            float scale = rsqrtf(static_cast<float>(n));
            for (int i = tid; i < n; i += 256) {
                out_row[i] = clamp_f16(smem_d[i] * scale);
            }
        } else if (D == 768 || D == 1536 || D == 3072) {
            int sub = static_cast<int>(D / 12);
            for (int step = 1; step < sub; step <<= 1) {
                int low_mask = step - 1;
                for (int p = tid; p < static_cast<int>(D >> 1); p += 256) {
                    int idx0 = ((p & ~low_mask) << 1) | (p & low_mask);
                    int idx1 = idx0 | step;
                    float a = smem_d[idx0];
                    float b = smem_d[idx1];
                    smem_d[idx0] = a + b;
                    smem_d[idx1] = a - b;
                }
                __syncthreads();
            }
            float sub_scale = rsqrtf(static_cast<float>(sub));
            for (int j = tid; j < sub; j += 256) {
                float x_a[12];
                #pragma unroll
                for (int a = 0; a < 12; ++a) x_a[a] = smem_d[a * sub + j] * sub_scale;
                #pragma unroll
                for (int c = 0; c < 12; ++c) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (int a = 0; a < 12; ++a) acc = fmaf(PALEY12_MATRIX[c][a], x_a[a], acc);
                    out_row[c * sub + j] = clamp_f16(acc);
                }
            }
        } else {
            int blk = (D % 1024 == 0) ? 1024 : 256;
            int n_blks = static_cast<int>(D) / blk;
            float b_scale = rsqrtf(static_cast<float>(blk));
            for (int b = 0; b < n_blks; ++b) {
                smem_fwht_pow2(smem_d + b * blk, blk, tid, 256);
            }
            for (int64_t i = tid; i < D; i += 256) {
                out_row[i] = clamp_f16(smem_d[i] * b_scale);
            }
        }
        if (m == 0 && out_xq_i8 != nullptr && out_xs_f32 != nullptr) {
            quantize_f16_row_q8_1(out_row, out_xq_i8, out_xs_f32, D, warp, lane);
        }
        return;
    }

    int blk = (D % 1024 == 0) ? 1024 : 256;
    int64_t n_blks = D / blk;
    float b_scale = rsqrtf(static_cast<float>(blk));
    for (int64_t b = 0; b < n_blks; ++b) {
        int64_t base = b * blk;
        for (int j = tid; j < blk; j += 256) {
            int64_t idx = base + j;
            float v = __half2float(__ldg(&x_row[idx]));
            if (og_row != nullptr) {
                float g = __half2float(__ldg(&og_row[idx]));
                v *= (1.0f / (1.0f + expf(-g)));
            }
            float w = norm_w_f32 ? __ldg(&norm_w_f32[idx]) : 1.0f;
            v = v * inv_rms * w;
            if (rad_f32 != nullptr) v *= __ldg(&rad_f32[idx]);
            smem_d[j] = v;
        }
        __syncthreads();
        smem_fwht_pow2(smem_d, blk, tid, 256);
        for (int j = tid; j < blk; j += 256) {
            out_row[base + j] = clamp_f16(smem_d[j] * b_scale);
        }
        __syncthreads();
    }
    if (m == 0 && out_xq_i8 != nullptr && out_xs_f32 != nullptr) {
        quantize_f16_row_q8_1(out_row, out_xq_i8, out_xs_f32, D, warp, lane);
    }
}

// Parallel multi-block H_256 FWHT for D > 4096 when norm_w_f32 == nullptr (e.g. D=12800 -> 50 blocks).
__global__ void fwht_block256_parallel_kernel(
    const __half* __restrict__ x_f16,
    const __half* __restrict__ og_f16,
    const float* __restrict__ rad_f32,
    __half* __restrict__ out_f16,
    int8_t* __restrict__ out_xq_i8,
    float* __restrict__ out_xs_f32,
    int64_t D
) {
    __shared__ float smem[32 * 9];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    const int64_t idx = blk * 256 + tid;
    const int64_t off = m * D + idx;

    float v = __half2float(__ldg(&x_f16[off]));
    if (og_f16 != nullptr) {
        float g = __half2float(__ldg(&og_f16[off]));
        v *= (1.0f / (1.0f + expf(-g)));
    }
    if (rad_f32 != nullptr) {
        v *= __ldg(&rad_f32[idx]);
    }

    // Stage 1: H_32 along lanes (in-register, zero barriers)
    v = warp_fwht32(v, lane);
    // Stride-9 transpose avoids shared-memory bank conflicts across warps
    smem[lane * 9 + warp] = v;
    __syncthreads();

    // Stage 2: H_8 along original warp index (r = 0..7 never crosses c boundary inside a warp)
    const int c = tid >> 3;
    const int r = tid & 7;
    float u = smem[c * 9 + r];
    #pragma unroll
    for (int s = 1; s < 8; s <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, u, s);
        u = (r & s) ? (other - u) : (u + other);
    }
    smem[c * 9 + r] = u;
    __syncthreads();

    __half h = clamp_f16(smem[lane * 9 + warp] * 0.0625f);
    out_f16[off] = h;
    if (m == 0 && out_xq_i8 != nullptr && out_xs_f32 != nullptr) {
        // Each warp already holds 32 contiguous outputs: blk*256 + warp*32 + lane.
        quantize_block32_q8_1_store(__half2float(h), out_xq_i8, out_xs_f32, (blk << 3) + warp, lane);
    }
}

void launch_rmsnorm_fwht_rademacher_f16(
    const __half* x_f16,
    const __half* og_f16,
    const float* norm_w_f32,
    const float* rad_f32,
    __half* out_f16,
    int8_t* out_xq_i8,
    float* out_xs_f32,
    int64_t M,
    int64_t D,
    bool apply_fwht,
    float eps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (apply_fwht && D > 4096 && norm_w_f32 == nullptr && (D % 1024 != 0) && (D % 256 == 0)) {
        dim3 grid(static_cast<unsigned int>(D / 256), static_cast<unsigned int>(M), 1);
        fwht_block256_parallel_kernel<<<grid, 256, 0, stream>>>(
            x_f16, og_f16, rad_f32, out_f16, out_xq_i8, out_xs_f32, D
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    int64_t smem_elems = (D <= 4096) ? ((apply_fwht && (D == 1024 || D == 4096)) ? SMEM33(D) : D)
                                     : (apply_fwht ? ((D % 1024 == 0) ? 1024 : 256) : 0);
    size_t smem_bytes = static_cast<size_t>(smem_elems) * sizeof(float);
    rmsnorm_fwht_rademacher_kernel<<<static_cast<unsigned int>(M), 256, smem_bytes, stream>>>(
        x_f16, og_f16, norm_w_f32, rad_f32, out_f16, out_xq_i8, out_xs_f32, D, apply_fwht, eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 1b. Mega-Fused Decode Pre-Projection Kernel:
//     [ResAdd + CommitBlock] -> [BlockAttnRes / PrevRead] -> [Canon-A/C] -> [RMSNorm + FWHT]
// ==============================================================================

__global__ void fused_pre_proj_decode_kernel(
    const __half* __restrict__ delta_f16,
    const __half* __restrict__ prev_h_f16,
    __half* __restrict__ blocks_flat_f16,
    float* __restrict__ block_inv_rms_f32,
    __half* __restrict__ partial_f16,
    const float* __restrict__ q_eff_f32,
    const float* __restrict__ canon_w4_t_f32,
    __half* __restrict__ canon_state_f16,
    const int32_t* __restrict__ pos_dev,
    const float* __restrict__ norm_w_f32,
    const float* __restrict__ rad_f32,
    __half* __restrict__ h_save_out_f16,
    __half* __restrict__ out_xn_f16,
    int8_t* __restrict__ out_xq_i8,
    float* __restrict__ out_xs_f32,
    int64_t H,
    int64_t n_blocks_done,
    int64_t commit_block_idx,
    bool overwrite_partial,
    bool use_partial_in_ar,
    bool read_blocks0_no_ar,
    bool apply_fwht,
    float eps,
    float delta_scale
) {
    extern __shared__ float smem_d[];
    __shared__ float smem_alpha[64];
    __shared__ float smem_dot[8];
    __shared__ double smem_sq[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool use_pad33 = apply_fwht && (H == 1024 || H == 4096);

    // Step A: Optional Residual Update (with folded residual_multiplier) & Macro-Block Commit
    if (delta_f16 != nullptr) {
        if (q_eff_f32 != nullptr) {
            if (overwrite_partial) {
                for (int64_t j = tid; j < H; j += 256) {
                    __half dh = __ldg(&delta_f16[j]);
                    partial_f16[j] = (delta_scale == 1.0f) ? dh : clamp_f16(delta_scale * __half2float(dh));
                }
            } else {
                for (int64_t j = tid; j < H; j += 256) {
                    float v = fmaf(delta_scale, __half2float(__ldg(&delta_f16[j])), __half2float(__ldg(&partial_f16[j])));
                    partial_f16[j] = clamp_f16(v);
                }
            }
        } else {
            for (int64_t j = tid; j < H; j += 256) {
                float v = fmaf(delta_scale, __half2float(__ldg(&delta_f16[j])), __half2float(__ldg(&prev_h_f16[j])));
                partial_f16[j] = clamp_f16(v);
            }
        }
        __syncthreads();
    }

    if (commit_block_idx >= 0) {
        __half* dst = blocks_flat_f16 + commit_block_idx * H;
        double lsq = 0.0;
        for (int64_t j = tid; j < H; j += 256) {
            __half pv = partial_f16[j];
            dst[j] = pv;
            float fv = __half2float(pv);
            lsq += static_cast<double>(fv) * static_cast<double>(fv);
        }
        double ws = warp_reduce_sum_f64(lsq);
        if (lane == 0) smem_sq[warp] = ws;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 8) ? smem_sq[lane] : 0.0;
            double tot = warp_reduce_sum_f64(v);
            if (lane == 0) {
                float inv = static_cast<float>(rsqrt(tot / static_cast<double>(H) + static_cast<double>(eps)));
                if (!is_finite_f32(static_cast<float>(tot))) inv = NAN;
                block_inv_rms_f32[commit_block_idx] = inv;
            }
        }
        __syncthreads();
    }

    // Step B: Compute h_cur directly into smem_d (use coherent global loads for step-A buffers)
    if (q_eff_f32 != nullptr) {
        const int has_p = use_partial_in_ar ? 1 : 0;
        const int m_total = static_cast<int>(n_blocks_done) + has_p;
        if (m_total == 1) {
            for (int64_t j = tid; j < H; j += 256) {
                smem_d[use_pad33 ? SMEM33(j) : j] = __half2float(blocks_flat_f16[j]);
            }
        } else {
            if (n_blocks_done <= 8) {
                __shared__ float smem_dot_mat[9][8];
                const int nb = static_cast<int>(n_blocks_done);
                float dots[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float pdot = 0.0f;
                double lsq = 0.0;
                for (int64_t j = tid; j < H; j += 256) {
                    float qe = __ldg(&q_eff_f32[j]);
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        if (b < nb) {
                            dots[b] = fmaf(qe, __half2float(blocks_flat_f16[b * H + j]), dots[b]);
                        }
                    }
                    if (use_partial_in_ar) {
                        float pv = __half2float(partial_f16[j]);
                        pdot = fmaf(qe, pv, pdot);
                        lsq += static_cast<double>(pv) * static_cast<double>(pv);
                    }
                }
                for (int b = 0; b < nb; ++b) {
                    float wd = warp_reduce_sum(dots[b]);
                    if (lane == 0) smem_dot_mat[b][warp] = wd;
                }
                if (use_partial_in_ar) {
                    float wd = warp_reduce_sum(pdot);
                    double ws = warp_reduce_sum_f64(lsq);
                    if (lane == 0) {
                        smem_dot_mat[nb][warp] = wd;
                        smem_sq[warp] = ws;
                    }
                }
                __syncthreads();

                if (warp < nb) {
                    float v = (lane < 8) ? smem_dot_mat[warp][lane] : 0.0f;
                    float tot = warp_reduce_sum(v);
                    if (lane == 0) smem_alpha[warp] = tot * block_inv_rms_f32[warp];
                }
                if (use_partial_in_ar) {
                    int p_warp = (nb < 8) ? nb : 0;
                    if (warp == p_warp) {
                        float vd = (lane < 8) ? smem_dot_mat[nb][lane] : 0.0f;
                        double vs = (lane < 8) ? smem_sq[lane] : 0.0;
                        float tot_d = warp_reduce_sum(vd);
                        double tot_s = warp_reduce_sum_f64(vs);
                        if (lane == 0) {
                            float inv = static_cast<float>(rsqrt(tot_s / static_cast<double>(H) + static_cast<double>(eps)));
                            if (!is_finite_f32(static_cast<float>(tot_s))) inv = NAN;
                            smem_alpha[nb] = tot_d * inv;
                        }
                    }
                }
                __syncthreads();
            } else {
                for (int b = 0; b < static_cast<int>(n_blocks_done); ++b) {
                    const __half* src = blocks_flat_f16 + b * H;
                    float dot = 0.0f;
                    for (int64_t j = tid; j < H; j += 256) {
                        dot = fmaf(__ldg(&q_eff_f32[j]), __half2float(src[j]), dot);
                    }
                    float wd = warp_reduce_sum(dot);
                    if (lane == 0) smem_dot[warp] = wd;
                    __syncthreads();
                    if (warp == 0) {
                        float v = (lane < 8) ? smem_dot[lane] : 0.0f;
                        float tot = warp_reduce_sum(v);
                        if (lane == 0) smem_alpha[b] = tot * block_inv_rms_f32[b];
                    }
                    __syncthreads();
                }

                if (use_partial_in_ar) {
                    float dot = 0.0f;
                    double lsq = 0.0;
                    for (int64_t j = tid; j < H; j += 256) {
                        float pv = __half2float(partial_f16[j]);
                        dot = fmaf(__ldg(&q_eff_f32[j]), pv, dot);
                        lsq += static_cast<double>(pv) * static_cast<double>(pv);
                    }
                    float wd = warp_reduce_sum(dot);
                    double ws = warp_reduce_sum_f64(lsq);
                    if (lane == 0) {
                        smem_dot[warp] = wd;
                        smem_sq[warp] = ws;
                    }
                    __syncthreads();
                    if (warp == 0) {
                        float vd = (lane < 8) ? smem_dot[lane] : 0.0f;
                        double vs = (lane < 8) ? smem_sq[lane] : 0.0;
                        float tot_d = warp_reduce_sum(vd);
                        double tot_s = warp_reduce_sum_f64(vs);
                        if (lane == 0) {
                            float inv = static_cast<float>(rsqrt(tot_s / static_cast<double>(H) + static_cast<double>(eps)));
                            if (!is_finite_f32(static_cast<float>(tot_s))) inv = NAN;
                            smem_alpha[n_blocks_done] = tot_d * inv;
                        }
                    }
                    __syncthreads();
                }
            }

            if (tid == 0) {
                float max_l = -INFINITY;
                for (int i = 0; i < m_total; ++i) max_l = fmaxf(max_l, smem_alpha[i]);
                float sum_e = 0.0f;
                for (int i = 0; i < m_total; ++i) {
                    float e = expf(smem_alpha[i] - max_l);
                    smem_alpha[i] = e;
                    sum_e += e;
                }
                float inv_s = (is_finite_f32(sum_e) && sum_e > 0.0f) ? (1.0f / sum_e) : NAN;
                for (int i = 0; i < m_total; ++i) smem_alpha[i] *= inv_s;
            }
            __syncthreads();

            for (int64_t j = tid; j < H; j += 256) {
                float acc = 0.0f;
                for (int b = 0; b < static_cast<int>(n_blocks_done); ++b) {
                    acc = fmaf(smem_alpha[b], __half2float(blocks_flat_f16[b * H + j]), acc);
                }
                if (use_partial_in_ar) {
                    acc = fmaf(smem_alpha[n_blocks_done], __half2float(partial_f16[j]), acc);
                }
                smem_d[use_pad33 ? SMEM33(j) : j] = acc;
            }
        }
    } else {
        const __half* src = read_blocks0_no_ar ? blocks_flat_f16 : partial_f16;
        for (int64_t j = tid; j < H; j += 256) {
            smem_d[use_pad33 ? SMEM33(j) : j] = __half2float(src[j]);
        }
    }

    // Step C: Optional Canon-A / Canon-C in-place on smem_d (+ optional h_save_out)
    int32_t pos = pos_dev ? pos_dev[0] : 0;
    if (canon_w4_t_f32 != nullptr && pos < 0) {
        for (int64_t j = tid; j < H; j += 256) out_xn_f16[j] = __float2half_rn(NAN);
        if (out_xq_i8 != nullptr && out_xs_f32 != nullptr) {
            quantize_f16_row_q8_1(out_xn_f16, out_xq_i8, out_xs_f32, H, warp, lane);
        }
        return;
    }

    double local_sq = 0.0;
    int64_t h0 = 0, h1 = 0, h2 = 0;
    if (canon_w4_t_f32 != nullptr) {
        h0 = static_cast<int64_t>(pos % 3);
        h1 = (h0 + 1) % 3;
        h2 = (h0 + 2) % 3;
    }

    for (int64_t j = tid; j < H; j += 256) {
        int64_t sidx = use_pad33 ? SMEM33(j) : j;
        float v = smem_d[sidx];
        if (canon_w4_t_f32 != nullptr) {
            float a0 = __half2float(canon_state_f16[h0 * H + j]);
            float a1 = __half2float(canon_state_f16[h1 * H + j]);
            float a2 = __half2float(canon_state_f16[h2 * H + j]);
            float w0 = __ldg(&canon_w4_t_f32[j]);
            float w1 = __ldg(&canon_w4_t_f32[H + j]);
            float w2 = __ldg(&canon_w4_t_f32[2 * H + j]);
            float w3 = __ldg(&canon_w4_t_f32[3 * H + j]);
            float y = fmaf(a0, w0, fmaf(a1, w1, fmaf(a2, w2, fmaf(v, w3, v))));
            canon_state_f16[h0 * H + j] = clamp_f16(v);
            // Round saved h_cur to FP16 matching standalone Canon step precision if requested
            v = y;
            smem_d[sidx] = v;
        }
        if (h_save_out_f16 != nullptr) {
            h_save_out_f16[j] = clamp_f16(v);
        }
        local_sq += static_cast<double>(v) * static_cast<double>(v);
    }

    // Step D: RMSNorm + Rademacher + FWHT
    double ws = warp_reduce_sum_f64(local_sq);
    if (lane == 0) smem_sq[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? smem_sq[lane] : 0.0;
        double total = warp_reduce_sum_f64(v);
        if (lane == 0) smem_sq[0] = total;
    }
    __syncthreads();

    double sum_sq = smem_sq[0];
    float inv_rms = static_cast<float>(rsqrt(sum_sq / static_cast<double>(H) + static_cast<double>(eps)));
    if (!is_finite_f32(static_cast<float>(sum_sq))) inv_rms = NAN;

    if (!apply_fwht) {
        for (int64_t j = tid; j < H; j += 256) {
            float v = smem_d[j] * inv_rms * __ldg(&norm_w_f32[j]);
            if (rad_f32 != nullptr) v *= __ldg(&rad_f32[j]);
            out_xn_f16[j] = clamp_f16(v);
        }
        if (out_xq_i8 != nullptr && out_xs_f32 != nullptr) {
            quantize_f16_row_q8_1(out_xn_f16, out_xq_i8, out_xs_f32, H, warp, lane);
        }
        return;
    }

    for (int64_t j = tid; j < H; j += 256) {
        int64_t sidx = use_pad33 ? SMEM33(j) : j;
        float v = smem_d[sidx] * inv_rms * __ldg(&norm_w_f32[j]);
        if (rad_f32 != nullptr) v *= __ldg(&rad_f32[j]);
        smem_d[sidx] = v;
    }
    __syncthreads();

    if (use_pad33) {
        run_fwht_from_smem33_and_store(smem_d, out_xn_f16, H, tid);
    } else if ((H >= 8) && ((H & (H - 1)) == 0)) {
        int n = static_cast<int>(H);
        smem_fwht_pow2(smem_d, n, tid, 256);
        float scale = rsqrtf(static_cast<float>(n));
        for (int i = tid; i < n; i += 256) out_xn_f16[i] = clamp_f16(smem_d[i] * scale);
    } else if (H == 768 || H == 1536 || H == 3072) {
        int sub = static_cast<int>(H / 12);
        for (int step = 1; step < sub; step <<= 1) {
            int low_mask = step - 1;
            for (int p = tid; p < static_cast<int>(H >> 1); p += 256) {
                int idx0 = ((p & ~low_mask) << 1) | (p & low_mask);
                int idx1 = idx0 | step;
                float a = smem_d[idx0];
                float b = smem_d[idx1];
                smem_d[idx0] = a + b;
                smem_d[idx1] = a - b;
            }
            __syncthreads();
        }
        float sub_scale = rsqrtf(static_cast<float>(sub));
        for (int j = tid; j < sub; j += 256) {
            float x_a[12];
            #pragma unroll
            for (int a = 0; a < 12; ++a) x_a[a] = smem_d[a * sub + j] * sub_scale;
            #pragma unroll
            for (int c = 0; c < 12; ++c) {
                float acc = 0.0f;
                #pragma unroll
                for (int a = 0; a < 12; ++a) acc = fmaf(PALEY12_MATRIX[c][a], x_a[a], acc);
                out_xn_f16[c * sub + j] = clamp_f16(acc);
            }
        }
    } else {
        int blk = (H % 1024 == 0) ? 1024 : 256;
        int n_blks = static_cast<int>(H) / blk;
        float b_scale = rsqrtf(static_cast<float>(blk));
        for (int b = 0; b < n_blks; ++b) smem_fwht_pow2(smem_d + b * blk, blk, tid, 256);
        for (int64_t j = tid; j < H; j += 256) out_xn_f16[j] = clamp_f16(smem_d[j] * b_scale);
    }
    if (out_xq_i8 != nullptr && out_xs_f32 != nullptr) {
        quantize_f16_row_q8_1(out_xn_f16, out_xq_i8, out_xs_f32, H, warp, lane);
    }
}

void launch_fused_pre_proj_decode_f16(
    const __half* delta_f16,
    const __half* prev_h_f16,
    __half* blocks_flat_f16,
    float* block_inv_rms_f32,
    __half* partial_f16,
    const float* q_eff_f32,
    const float* canon_w4_t_f32,
    __half* canon_state_f16,
    const int32_t* pos_dev,
    const float* norm_w_f32,
    const float* rad_f32,
    __half* h_save_out_f16,
    __half* out_xn_f16,
    int8_t* out_xq_i8,
    float* out_xs_f32,
    int64_t H,
    int64_t n_blocks_done,
    int64_t commit_block_idx,
    bool overwrite_partial,
    bool use_partial_in_ar,
    bool read_blocks0_no_ar,
    bool apply_fwht,
    float eps,
    float delta_scale
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t smem_elems = (apply_fwht && (H == 1024 || H == 4096)) ? SMEM33(H) : H;
    size_t smem_bytes = static_cast<size_t>(smem_elems) * sizeof(float);
    fused_pre_proj_decode_kernel<<<1, 256, smem_bytes, stream>>>(
        delta_f16, prev_h_f16, blocks_flat_f16, block_inv_rms_f32, partial_f16,
        q_eff_f32, canon_w4_t_f32, canon_state_f16, pos_dev, norm_w_f32, rad_f32,
        h_save_out_f16, out_xn_f16, out_xq_i8, out_xs_f32, H, n_blocks_done, commit_block_idx,
        overwrite_partial, use_partial_in_ar, read_blocks0_no_ar, apply_fwht, eps, delta_scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 2. Canon-ABC 4-Tap Causal Conv1d (Standalone Decode + Prefill Scan)
// ==============================================================================

__global__ void canon_conv1d_step_kernel(
    __half* __restrict__ x_f16,
    const float* __restrict__ w4_t_f32,
    __half* __restrict__ state_f16,
    const int32_t* __restrict__ pos_dev,
    int64_t D
) {
    int32_t pos = pos_dev[0];
    int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= D) return;
    if (pos < 0) {
        x_f16[d] = __float2half_rn(NAN);
        return;
    }
    int64_t h0 = static_cast<int64_t>(pos % 3);
    int64_t h1 = (h0 + 1) % 3;
    int64_t h2 = (h0 + 2) % 3;

    float xi = __half2float(x_f16[d]);
    float a0 = __half2float(state_f16[h0 * D + d]);
    float a1 = __half2float(state_f16[h1 * D + d]);
    float a2 = __half2float(state_f16[h2 * D + d]);
    float w0 = __ldg(&w4_t_f32[d]);
    float w1 = __ldg(&w4_t_f32[D + d]);
    float w2 = __ldg(&w4_t_f32[2 * D + d]);
    float w3 = __ldg(&w4_t_f32[3 * D + d]);

    float y = fmaf(a0, w0, fmaf(a1, w1, fmaf(a2, w2, fmaf(xi, w3, xi))));
    state_f16[h0 * D + d] = clamp_f16(xi);
    x_f16[d] = clamp_f16(y);
}

__global__ void canon_conv1d_prefill_kernel(
    __half* __restrict__ x_f16,
    const float* __restrict__ w4_t_f32,
    __half* __restrict__ state_f16,
    int64_t base_pos,
    int64_t M,
    int64_t D
) {
    int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= D) return;
    int64_t h0 = base_pos % 3;
    int64_t h1 = (h0 + 1) % 3;
    int64_t h2 = (h0 + 2) % 3;

    float a0 = __half2float(state_f16[h0 * D + d]);
    float a1 = __half2float(state_f16[h1 * D + d]);
    float a2 = __half2float(state_f16[h2 * D + d]);
    float w0 = __ldg(&w4_t_f32[d]);
    float w1 = __ldg(&w4_t_f32[D + d]);
    float w2 = __ldg(&w4_t_f32[2 * D + d]);
    float w3 = __ldg(&w4_t_f32[3 * D + d]);

    for (int64_t t = 0; t < M; ++t) {
        float xi = __half2float(x_f16[t * D + d]);
        float y = fmaf(a0, w0, fmaf(a1, w1, fmaf(a2, w2, fmaf(xi, w3, xi))));
        x_f16[t * D + d] = clamp_f16(y);
        a0 = a1;
        a1 = a2;
        a2 = xi;
    }

    int64_t nh0 = (base_pos + M) % 3;
    int64_t nh1 = (nh0 + 1) % 3;
    int64_t nh2 = (nh0 + 2) % 3;
    state_f16[nh0 * D + d] = clamp_f16(a0);
    state_f16[nh1 * D + d] = clamp_f16(a1);
    state_f16[nh2 * D + d] = clamp_f16(a2);
}

void launch_canon_conv1d_step_f16(
    __half* x_f16,
    const float* w4_t_f32,
    __half* state_f16,
    const int32_t* pos_dev,
    int64_t D
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t blocks = (D + 255) / 256;
    canon_conv1d_step_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        x_f16, w4_t_f32, state_f16, pos_dev, D
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_canon_conv1d_prefill_f16(
    __half* x_f16,
    const float* w4_t_f32,
    __half* state_f16,
    int64_t base_pos,
    int64_t M,
    int64_t D
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t blocks = (D + 255) / 256;
    canon_conv1d_prefill_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        x_f16, w4_t_f32, state_f16, base_pos, M, D
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 3. Fused (Canon-B) + QK-Norm + RoPE + SkipV1 + Clamped FP16 KV Cache Write
// ==============================================================================

__device__ __forceinline__ float apply_canon_elem(
    float xi,
    int64_t g_idx,
    int64_t dim_total,
    int64_t h0,
    int64_t h1,
    int64_t h2,
    const float* __restrict__ w4_t,
    __half* __restrict__ state_f16
) {
    float a0 = __half2float(state_f16[h0 * dim_total + g_idx]);
    float a1 = __half2float(state_f16[h1 * dim_total + g_idx]);
    float a2 = __half2float(state_f16[h2 * dim_total + g_idx]);
    float w0 = __ldg(&w4_t[g_idx]);
    float w1 = __ldg(&w4_t[dim_total + g_idx]);
    float w2 = __ldg(&w4_t[2 * dim_total + g_idx]);
    float w3 = __ldg(&w4_t[3 * dim_total + g_idx]);
    float y = fmaf(a0, w0, fmaf(a1, w1, fmaf(a2, w2, fmaf(xi, w3, xi))));
    state_f16[h0 * dim_total + g_idx] = clamp_f16(xi);
    return y;
}

__global__ void rope_qknorm_skipv1_kv_write_kernel(
    const __half* __restrict__ qkog_f16,
    const __half* __restrict__ v_in_f16,
    __half* __restrict__ v0_f16,
    const float* __restrict__ q_norm_f32,
    const float* __restrict__ k_norm_f32,
    const float* __restrict__ v_res_logit_f32,
    const float* __restrict__ rope_cos_f32,
    const float* __restrict__ rope_sin_f32,
    const float* __restrict__ canon_bq_w4,
    __half* __restrict__ canon_bq_state,
    const float* __restrict__ canon_bk_w4,
    __half* __restrict__ canon_bk_state,
    const float* __restrict__ canon_bv_w4,
    __half* __restrict__ canon_bv_state,
    __half* __restrict__ q_out_f16,
    __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t rope_max_pos,
    bool is_global,
    bool apply_rope,
    bool use_value_residual,
    int64_t layer_idx,
    float eps
) {
    __shared__ float smem_head[256];
    __shared__ double smem_sq[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t head_blk = static_cast<int64_t>(blockIdx.x);
    const int64_t Q = nq * hd;
    const int64_t KV = nkv * hd;
    const int64_t half = hd >> 1;
    const int32_t pos = pos_dev[0];

    bool bad_pos = (pos < 0) || (is_global && static_cast<int64_t>(pos) >= kv_cap) || (apply_rope && static_cast<int64_t>(pos) >= rope_max_pos);
    if (bad_pos) {
        if (head_blk < nq) {
            for (int64_t d = tid; d < hd; d += 128) {
                q_out_f16[head_blk * hd + d] = __float2half_rn(NAN);
            }
        }
        return;
    }

    const int64_t h0 = static_cast<int64_t>(pos % 3);
    const int64_t h1 = (h0 + 1) % 3;
    const int64_t h2 = (h0 + 2) % 3;
    const int64_t slot = is_global ? static_cast<int64_t>(pos) : (static_cast<int64_t>(pos) % kv_cap);
    const bool is_q = (head_blk < nq);
    const int64_t head_idx = is_q ? head_blk : (head_blk - nq);
    const __half* src = is_q ? (qkog_f16 + head_idx * hd) : (qkog_f16 + Q + head_idx * hd);
    const float* nw = is_q ? q_norm_f32 : k_norm_f32;
    const float* cb_w = is_q ? canon_bq_w4 : canon_bk_w4;
    __half* cb_st = is_q ? canon_bq_state : canon_bk_state;
    const int64_t dim_tot = is_q ? Q : KV;

    double local_sq = 0.0;
    for (int64_t d = tid; d < hd; d += 128) {
        float x = __half2float(__ldg(&src[d]));
        if (cb_w != nullptr) {
            x = apply_canon_elem(x, head_idx * hd + d, dim_tot, h0, h1, h2, cb_w, cb_st);
        }
        smem_head[d] = x;
        local_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    if (nw != nullptr) {
        double wsum = warp_reduce_sum_f64(local_sq);
        if (lane == 0) smem_sq[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 4) ? smem_sq[lane] : 0.0;
            double total = warp_reduce_sum_f64(v);
            if (lane == 0) smem_sq[0] = total;
        }
        __syncthreads();

        double sum_sq = smem_sq[0];
        float inv_rms = static_cast<float>(rsqrt(sum_sq / static_cast<double>(hd) + static_cast<double>(eps)));
        if (!is_finite_f32(static_cast<float>(sum_sq))) inv_rms = NAN;

        for (int64_t d = tid; d < hd; d += 128) {
            smem_head[d] = smem_head[d] * inv_rms * __ldg(&nw[d]);
        }
    }
    __syncthreads();

    __half* qk_dst = is_q ? (q_out_f16 + head_idx * hd) : (k_cache_f16 + (head_idx * kv_cap + slot) * hd);
    if (!apply_rope) {
        for (int64_t d = tid; d < hd; d += 128) {
            qk_dst[d] = clamp_f16(smem_head[d]);
        }
    } else {
        const float* cos_p = rope_cos_f32 + static_cast<int64_t>(pos) * half;
        const float* sin_p = rope_sin_f32 + static_cast<int64_t>(pos) * half;
        for (int64_t i = tid; i < half; i += 128) {
            float x0 = smem_head[i];
            float x1 = smem_head[i + half];
            float c = __ldg(&cos_p[i]);
            float s = __ldg(&sin_p[i]);
            qk_dst[i] = clamp_f16(fmaf(x0, c, -(x1 * s)));
            qk_dst[i + half] = clamp_f16(fmaf(x1, c, x0 * s));
        }
    }

    if (!is_q) {
        const __half* vin = v_in_f16 + head_idx * hd;
        __half* vdst = v_cache_f16 + (head_idx * kv_cap + slot) * hd;
        __half* v0_ptr = v0_f16 + head_idx * hd;
        float alpha = 0.0f;
        if (use_value_residual && layer_idx > 0) {
            alpha = 1.0f / (1.0f + expf(-__ldg(&v_res_logit_f32[head_idx])));
        }
        float one_m = 1.0f - alpha;
        for (int64_t d = tid; d < hd; d += 128) {
            float vf = __half2float(__ldg(&vin[d]));
            if (canon_bv_w4 != nullptr) {
                vf = apply_canon_elem(vf, head_idx * hd + d, KV, h0, h1, h2, canon_bv_w4, canon_bv_state);
            }
            if (use_value_residual) {
                if (layer_idx == 0) {
                    v0_ptr[d] = clamp_f16(vf);
                } else {
                    float v0f = __half2float(__ldg(&v0_ptr[d]));
                    vf = fmaf(one_m, vf, alpha * v0f);
                }
            }
            vdst[d] = clamp_f16(vf);
        }
    }
}

__global__ void rope_qknorm_skipv1_prefill_kernel(
    const __half* __restrict__ qkog_f16,
    const __half* __restrict__ v_in_f16,
    __half* __restrict__ v0_f16,
    const float* __restrict__ q_norm_f32,
    const float* __restrict__ k_norm_f32,
    const float* __restrict__ v_res_logit_f32,
    const float* __restrict__ rope_cos_f32,
    const float* __restrict__ rope_sin_f32,
    __half* __restrict__ q_out_f16,
    __half* __restrict__ k_out_f16,
    __half* __restrict__ v_out_f16,
    int64_t qkog_stride,
    int64_t base_pos,
    int64_t M,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    bool is_global,
    bool apply_rope,
    bool use_value_residual,
    int64_t layer_idx,
    float eps
) {
    __shared__ float smem_head[256];
    __shared__ double smem_sq[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t head_blk = static_cast<int64_t>(blockIdx.x);
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    const int64_t Q = nq * hd;
    const int64_t KV = nkv * hd;
    const int64_t half = hd >> 1;
    const int64_t pos = base_pos + m;

    const bool is_q = (head_blk < nq);
    const int64_t head_idx = is_q ? head_blk : (head_blk - nq);
    const __half* row_qkog = qkog_f16 + m * qkog_stride;
    const __half* src = is_q ? (row_qkog + head_idx * hd) : (row_qkog + Q + head_idx * hd);
    const float* nw = is_q ? q_norm_f32 : k_norm_f32;

    double local_sq = 0.0;
    for (int64_t d = tid; d < hd; d += 128) {
        float x = __half2float(__ldg(&src[d]));
        smem_head[d] = x;
        local_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    if (nw != nullptr) {
        double wsum = warp_reduce_sum_f64(local_sq);
        if (lane == 0) smem_sq[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 4) ? smem_sq[lane] : 0.0;
            double total = warp_reduce_sum_f64(v);
            if (lane == 0) smem_sq[0] = total;
        }
        __syncthreads();

        double sum_sq = smem_sq[0];
        float inv_rms = static_cast<float>(rsqrt(sum_sq / static_cast<double>(hd) + static_cast<double>(eps)));
        if (!is_finite_f32(static_cast<float>(sum_sq))) inv_rms = NAN;
        for (int64_t d = tid; d < hd; d += 128) {
            smem_head[d] = smem_head[d] * inv_rms * __ldg(&nw[d]);
        }
    }
    __syncthreads();

    __half* qk_dst = is_q
        ? (q_out_f16 + (head_idx * M + m) * hd)
        : (k_out_f16 + (head_idx * M + m) * hd);
    if (!apply_rope) {
        for (int64_t d = tid; d < hd; d += 128) qk_dst[d] = clamp_f16(smem_head[d]);
    } else {
        const float* cos_p = rope_cos_f32 + pos * half;
        const float* sin_p = rope_sin_f32 + pos * half;
        for (int64_t i = tid; i < half; i += 128) {
            float x0 = smem_head[i];
            float x1 = smem_head[i + half];
            float c = __ldg(&cos_p[i]);
            float s = __ldg(&sin_p[i]);
            qk_dst[i] = clamp_f16(fmaf(x0, c, -(x1 * s)));
            qk_dst[i + half] = clamp_f16(fmaf(x1, c, x0 * s));
        }
    }

    if (!is_q) {
        const __half* vin = v_in_f16 + m * KV + head_idx * hd;
        __half* vdst = v_out_f16 + (head_idx * M + m) * hd;
        __half* v0_ptr = v0_f16 + m * KV + head_idx * hd;
        float alpha = 0.0f;
        if (use_value_residual && layer_idx > 0) {
            alpha = 1.0f / (1.0f + expf(-__ldg(&v_res_logit_f32[head_idx])));
        }
        float one_m = 1.0f - alpha;
        for (int64_t d = tid; d < hd; d += 128) {
            float vf = __half2float(__ldg(&vin[d]));
            if (use_value_residual) {
                if (layer_idx == 0) {
                    v0_ptr[d] = clamp_f16(vf);
                } else {
                    float v0f = __half2float(__ldg(&v0_ptr[d]));
                    vf = fmaf(one_m, vf, alpha * v0f);
                }
            }
            vdst[d] = clamp_f16(vf);
        }
    }
}

void launch_rope_qknorm_skipv1_kv_write_f16(
    const __half* qkog_f16,
    const __half* v_in_f16,
    __half* v0_f16,
    const float* q_norm_f32,
    const float* k_norm_f32,
    const float* v_res_logit_f32,
    const float* rope_cos_f32,
    const float* rope_sin_f32,
    const float* canon_bq_w4,
    __half* canon_bq_state,
    const float* canon_bk_w4,
    __half* canon_bk_state,
    const float* canon_bv_w4,
    __half* canon_bv_state,
    __half* q_out_f16,
    __half* k_cache_f16,
    __half* v_cache_f16,
    const int32_t* pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t rope_max_pos,
    bool is_global,
    bool apply_rope,
    bool use_value_residual,
    int64_t layer_idx,
    float eps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    rope_qknorm_skipv1_kv_write_kernel<<<static_cast<unsigned int>(nq + nkv), 128, 0, stream>>>(
        qkog_f16, v_in_f16, v0_f16, q_norm_f32, k_norm_f32, v_res_logit_f32,
        rope_cos_f32, rope_sin_f32,
        canon_bq_w4, canon_bq_state, canon_bk_w4, canon_bk_state, canon_bv_w4, canon_bv_state,
        q_out_f16, k_cache_f16, v_cache_f16,
        pos_dev, nq, nkv, hd, kv_cap, rope_max_pos, is_global, apply_rope, use_value_residual, layer_idx, eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_rope_qknorm_skipv1_prefill_f16(
    const __half* qkog_f16,
    const __half* v_in_f16,
    __half* v0_f16,
    const float* q_norm_f32,
    const float* k_norm_f32,
    const float* v_res_logit_f32,
    const float* rope_cos_f32,
    const float* rope_sin_f32,
    __half* q_out_f16,
    __half* k_out_f16,
    __half* v_out_f16,
    int64_t qkog_stride,
    int64_t base_pos,
    int64_t M,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    bool is_global,
    bool apply_rope,
    bool use_value_residual,
    int64_t layer_idx,
    float eps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(static_cast<unsigned int>(nq + nkv), static_cast<unsigned int>(M), 1);
    rope_qknorm_skipv1_prefill_kernel<<<grid, 128, 0, stream>>>(
        qkog_f16, v_in_f16, v0_f16, q_norm_f32, k_norm_f32, v_res_logit_f32,
        rope_cos_f32, rope_sin_f32, q_out_f16, k_out_f16, v_out_f16,
        qkog_stride, base_pos, M, nq, nkv, hd, is_global, apply_rope, use_value_residual, layer_idx, eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 4. Block AttnRes Commit + Depth Reduction + Residual Add (Prefill & Unit Tests)
// ==============================================================================

__global__ void commit_block_kernel(
    const __half* __restrict__ src_f16,
    __half* __restrict__ blocks_flat_f16,
    float* __restrict__ block_inv_rms_f32,
    int64_t H,
    int64_t block_idx,
    int64_t max_blocks,
    float eps
) {
    __shared__ double smem_sq[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t m = static_cast<int64_t>(blockIdx.x);

    const __half* src = src_f16 + m * H;
    __half* dst = blocks_flat_f16 + (m * max_blocks + block_idx) * H;
    double local_sq = 0.0;
    for (int64_t j = tid; j < H; j += 256) {
        __half hv = __ldg(&src[j]);
        dst[j] = hv;
        float fv = __half2float(hv);
        local_sq += static_cast<double>(fv) * static_cast<double>(fv);
    }
    double wsum = warp_reduce_sum_f64(local_sq);
    if (lane == 0) smem_sq[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? smem_sq[lane] : 0.0;
        double total = warp_reduce_sum_f64(v);
        if (lane == 0) {
            float inv = static_cast<float>(rsqrt(total / static_cast<double>(H) + static_cast<double>(eps)));
            if (!is_finite_f32(static_cast<float>(total))) inv = NAN;
            block_inv_rms_f32[m * max_blocks + block_idx] = inv;
        }
    }
}

__global__ void block_attnres_kernel(
    const __half* __restrict__ blocks_flat_f16,
    const float* __restrict__ block_inv_rms_f32,
    const __half* __restrict__ partial_f16,
    const float* __restrict__ q_eff_f32,
    __half* __restrict__ out_f16,
    int64_t H,
    int64_t n_blocks_done,
    int64_t max_blocks,
    float eps
) {
    __shared__ float smem_alpha[64];
    __shared__ float smem_dot[8];
    __shared__ double smem_sq[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    const __half* b_base = blocks_flat_f16 + m * max_blocks * H;
    const __half* p_row = partial_f16 ? (partial_f16 + m * H) : nullptr;
    __half* out_row = out_f16 + m * H;

    const int has_p = (p_row != nullptr) ? 1 : 0;
    const int m_total = static_cast<int>(n_blocks_done) + has_p;
    if (m_total == 1) {
        for (int64_t j = tid; j < H; j += 256) out_row[j] = __ldg(&b_base[j]);
        return;
    }

    for (int b = 0; b < static_cast<int>(n_blocks_done); ++b) {
        const __half* src = b_base + b * H;
        float dot = 0.0f;
        for (int64_t j = tid; j < H; j += 256) {
            dot = fmaf(__ldg(&q_eff_f32[j]), __half2float(__ldg(&src[j])), dot);
        }
        float wd = warp_reduce_sum(dot);
        if (lane == 0) smem_dot[warp] = wd;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem_dot[lane] : 0.0f;
            float tot = warp_reduce_sum(v);
            if (lane == 0) smem_alpha[b] = tot * __ldg(&block_inv_rms_f32[m * max_blocks + b]);
        }
        __syncthreads();
    }

    if (p_row != nullptr) {
        float dot = 0.0f;
        double lsq = 0.0;
        for (int64_t j = tid; j < H; j += 256) {
            float pv = __half2float(__ldg(&p_row[j]));
            dot = fmaf(__ldg(&q_eff_f32[j]), pv, dot);
            lsq += static_cast<double>(pv) * static_cast<double>(pv);
        }
        float wd = warp_reduce_sum(dot);
        double ws = warp_reduce_sum_f64(lsq);
        if (lane == 0) {
            smem_dot[warp] = wd;
            smem_sq[warp] = ws;
        }
        __syncthreads();
        if (warp == 0) {
            float vd = (lane < 8) ? smem_dot[lane] : 0.0f;
            double vs = (lane < 8) ? smem_sq[lane] : 0.0;
            float tot_d = warp_reduce_sum(vd);
            double tot_s = warp_reduce_sum_f64(vs);
            if (lane == 0) {
                float inv = static_cast<float>(rsqrt(tot_s / static_cast<double>(H) + static_cast<double>(eps)));
                if (!is_finite_f32(static_cast<float>(tot_s))) inv = NAN;
                smem_alpha[n_blocks_done] = tot_d * inv;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float max_l = -INFINITY;
        for (int i = 0; i < m_total; ++i) max_l = fmaxf(max_l, smem_alpha[i]);
        float sum_e = 0.0f;
        for (int i = 0; i < m_total; ++i) {
            float e = expf(smem_alpha[i] - max_l);
            smem_alpha[i] = e;
            sum_e += e;
        }
        float inv_s = (is_finite_f32(sum_e) && sum_e > 0.0f) ? (1.0f / sum_e) : NAN;
        for (int i = 0; i < m_total; ++i) smem_alpha[i] *= inv_s;
    }
    __syncthreads();

    for (int64_t j = tid; j < H; j += 256) {
        float acc = 0.0f;
        for (int b = 0; b < static_cast<int>(n_blocks_done); ++b) {
            acc = fmaf(smem_alpha[b], __half2float(__ldg(&b_base[b * H + j])), acc);
        }
        if (p_row != nullptr) {
            acc = fmaf(smem_alpha[n_blocks_done], __half2float(__ldg(&p_row[j])), acc);
        }
        out_row[j] = clamp_f16(acc);
    }
}

__global__ void residual_add_kernel(
    __half* __restrict__ dst_f16,
    const __half* __restrict__ a_f16,
    const __half* __restrict__ b_f16,
    int64_t n_elems
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        float v = __half2float(__ldg(&a_f16[idx])) + __half2float(__ldg(&b_f16[idx]));
        dst_f16[idx] = clamp_f16(v);
    }
}

void launch_commit_block_f16(
    const __half* src_f16,
    __half* blocks_flat_f16,
    float* block_inv_rms_f32,
    int64_t M,
    int64_t H,
    int64_t block_idx,
    int64_t max_blocks,
    float eps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    commit_block_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        src_f16, blocks_flat_f16, block_inv_rms_f32, H, block_idx, max_blocks, eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_block_attnres_f16(
    const __half* blocks_flat_f16,
    const float* block_inv_rms_f32,
    const __half* partial_f16,
    const float* q_eff_f32,
    __half* out_f16,
    int64_t M,
    int64_t H,
    int64_t n_blocks_done,
    int64_t max_blocks,
    float eps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    block_attnres_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        blocks_flat_f16, block_inv_rms_f32, partial_f16, q_eff_f32, out_f16,
        H, n_blocks_done, max_blocks, eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_residual_add_f16(
    __half* dst_f16,
    const __half* a_f16,
    const __half* b_f16,
    int64_t n_elems
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t blocks = (n_elems + 255) / 256;
    residual_add_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        dst_f16, a_f16, b_f16, n_elems
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// 5. CUDA-Graph-Safe Split-K GQA Flash-Decoding (Specialized hd=64 + General)
// ==============================================================================

constexpr int MAX_HD_ITERS = 8;  // supports hd up to 256 across 32 warp lanes

// Specialized hd=64 Split-K Stage 1: zero register spills, coalesced 32-bit half2 K/V loads, halved expf()
__global__ void gqa_decode_splitk_stage1_hd64_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t kv_cap,
    int64_t num_splits,
    bool is_global,
    float attn_scale
) {
    const int lane = static_cast<int>(threadIdx.x);  // 0..31 -> half2 dims [2*lane, 2*lane+1]
    const int warp = static_cast<int>(threadIdx.y);
    const int64_t kh = static_cast<int64_t>(blockIdx.x);
    const int64_t sp = static_cast<int64_t>(blockIdx.y);
    const int64_t group = nq / nkv;
    const int64_t w_stride = static_cast<int64_t>(blockDim.y);

    const int32_t pos = pos_dev[0];
    if (pos < 0 || (is_global && static_cast<int64_t>(pos) >= kv_cap)) {
        for (int64_t g = warp; g < group; g += w_stride) {
            int64_t qh = kh * group + g;
            int64_t ml_idx = qh * num_splits + sp;
            if (lane == 0) {
                partial_m[ml_idx] = NAN;
                partial_l[ml_idx] = NAN;
            }
            partial_o[ml_idx * 64 + 2 * lane] = NAN;
            partial_o[ml_idx * 64 + 2 * lane + 1] = NAN;
        }
        return;
    }

    const int64_t abs_len = static_cast<int64_t>(pos) + 1;
    const int64_t valid_len = is_global ? abs_len : (abs_len < kv_cap ? abs_len : kv_cap);
    const int64_t s_start = (valid_len * sp) / num_splits;
    const int64_t s_end = (valid_len * (sp + 1)) / num_splits;

    const __half2* k_head2 = reinterpret_cast<const __half2*>(k_cache_f16 + kh * kv_cap * 64);
    const __half2* v_head2 = reinterpret_cast<const __half2*>(v_cache_f16 + kh * kv_cap * 64);
    const __half2* q_head2 = reinterpret_cast<const __half2*>(q_f16);
    const float eff_scale = (attn_scale > 0.0f) ? attn_scale : 0.125f;

    for (int64_t g = warp; g < group; g += w_stride) {
        int64_t qh = kh * group + g;
        int64_t ml_idx = qh * num_splits + sp;

        if (s_start >= s_end) {
            if (lane == 0) {
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            partial_o[ml_idx * 64 + 2 * lane] = 0.0f;
            partial_o[ml_idx * 64 + 2 * lane + 1] = 0.0f;
            continue;
        }

        float2 qf = __half22float2(__ldg(&q_head2[qh * 32 + lane]));
        float o0 = 0.0f;
        float o1 = 0.0f;
        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (int64_t s = s_start; s < s_end; ++s) {
            float2 kf = __half22float2(__ldg(&k_head2[s * 32 + lane]));
            float dot = fmaf(qf.x, kf.x, qf.y * kf.y);
            dot = warp_reduce_sum(dot);
            float score = dot * eff_scale;
            float2 vf = __half22float2(__ldg(&v_head2[s * 32 + lane]));

            if (is_nan_f32(score) || is_nan_f32(l_i)) {
                m_i = NAN;
                l_i = NAN;
                o0 = NAN;
                o1 = NAN;
            } else if (l_i == 0.0f) {
                m_i = score;
                l_i = 1.0f;
                o0 = vf.x;
                o1 = vf.y;
            } else if (score > m_i) {
                float exp_old = expf(m_i - score);
                m_i = score;
                l_i = l_i * exp_old + 1.0f;
                o0 = fmaf(o0, exp_old, vf.x);
                o1 = fmaf(o1, exp_old, vf.y);
            } else if (score == m_i) {
                l_i += 1.0f;
                o0 += vf.x;
                o1 += vf.y;
            } else {
                float p = expf(score - m_i);
                l_i += p;
                o0 = fmaf(p, vf.x, o0);
                o1 = fmaf(p, vf.y, o1);
            }
        }

        if (lane == 0) {
            partial_m[ml_idx] = m_i;
            partial_l[ml_idx] = l_i;
        }
        partial_o[ml_idx * 64 + 2 * lane] = o0;
        partial_o[ml_idx * 64 + 2 * lane + 1] = o1;
    }
}

// Specialized hd=128 Split-K Stage 1: coalesced 64-bit (2x half2) K/V loads, zero register spills.
__global__ void gqa_decode_splitk_stage1_hd128_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t kv_cap,
    int64_t num_splits,
    bool is_global,
    float attn_scale
) {
    const int lane = static_cast<int>(threadIdx.x);  // 0..31 -> 4 dims [4*lane .. 4*lane+3]
    const int warp = static_cast<int>(threadIdx.y);
    const int64_t kh = static_cast<int64_t>(blockIdx.x);
    const int64_t sp = static_cast<int64_t>(blockIdx.y);
    const int64_t group = nq / nkv;
    const int64_t w_stride = static_cast<int64_t>(blockDim.y);

    const int32_t pos = pos_dev[0];
    if (pos < 0 || (is_global && static_cast<int64_t>(pos) >= kv_cap)) {
        for (int64_t g = warp; g < group; g += w_stride) {
            int64_t qh = kh * group + g;
            int64_t ml_idx = qh * num_splits + sp;
            if (lane == 0) {
                partial_m[ml_idx] = NAN;
                partial_l[ml_idx] = NAN;
            }
            partial_o[ml_idx * 128 + 4 * lane + 0] = NAN;
            partial_o[ml_idx * 128 + 4 * lane + 1] = NAN;
            partial_o[ml_idx * 128 + 4 * lane + 2] = NAN;
            partial_o[ml_idx * 128 + 4 * lane + 3] = NAN;
        }
        return;
    }

    const int64_t abs_len = static_cast<int64_t>(pos) + 1;
    const int64_t valid_len = is_global ? abs_len : (abs_len < kv_cap ? abs_len : kv_cap);
    const int64_t s_start = (valid_len * sp) / num_splits;
    const int64_t s_end = (valid_len * (sp + 1)) / num_splits;

    const uint2* k_head4 = reinterpret_cast<const uint2*>(k_cache_f16 + kh * kv_cap * 128);
    const uint2* v_head4 = reinterpret_cast<const uint2*>(v_cache_f16 + kh * kv_cap * 128);
    const uint2* q_head4 = reinterpret_cast<const uint2*>(q_f16);
    const float eff_scale = (attn_scale > 0.0f) ? attn_scale : 0.08838834764831845f;

    for (int64_t g = warp; g < group; g += w_stride) {
        int64_t qh = kh * group + g;
        int64_t ml_idx = qh * num_splits + sp;

        if (s_start >= s_end) {
            if (lane == 0) {
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            partial_o[ml_idx * 128 + 4 * lane + 0] = 0.0f;
            partial_o[ml_idx * 128 + 4 * lane + 1] = 0.0f;
            partial_o[ml_idx * 128 + 4 * lane + 2] = 0.0f;
            partial_o[ml_idx * 128 + 4 * lane + 3] = 0.0f;
            continue;
        }

        uint2 qraw = __ldg(&q_head4[qh * 32 + lane]);
        float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&qraw.x));
        float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&qraw.y));

        // Peel first iteration to eliminate l_i==0 and score==m_i branches from hot loop.
        uint2 kraw0 = __ldg(&k_head4[s_start * 32 + lane]);
        float2 k0_i = __half22float2(*reinterpret_cast<const __half2*>(&kraw0.x));
        float2 k1_i = __half22float2(*reinterpret_cast<const __half2*>(&kraw0.y));
        float dot0 = warp_reduce_sum(fmaf(q0.x, k0_i.x, fmaf(q0.y, k0_i.y, fmaf(q1.x, k1_i.x, q1.y * k1_i.y))));
        float m_i = dot0 * eff_scale;
        uint2 vraw0 = __ldg(&v_head4[s_start * 32 + lane]);
        float2 v0_i = __half22float2(*reinterpret_cast<const __half2*>(&vraw0.x));
        float2 v1_i = __half22float2(*reinterpret_cast<const __half2*>(&vraw0.y));
        float l_i = is_nan_f32(m_i) ? NAN : 1.0f;
        float o0 = is_nan_f32(m_i) ? NAN : v0_i.x;
        float o1 = is_nan_f32(m_i) ? NAN : v0_i.y;
        float o2 = is_nan_f32(m_i) ? NAN : v1_i.x;
        float o3 = is_nan_f32(m_i) ? NAN : v1_i.y;

        for (int64_t s = s_start + 1; s < s_end; ++s) {
            uint2 kraw = __ldg(&k_head4[s * 32 + lane]);
            float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kraw.x));
            float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kraw.y));
            float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, q1.y * k1.y)));
            dot = warp_reduce_sum(dot);
            float score = dot * eff_scale;

            uint2 vraw = __ldg(&v_head4[s * 32 + lane]);
            float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.x));
            float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.y));

            if (is_nan_f32(score) || is_nan_f32(l_i)) {
                m_i = NAN;
                l_i = NAN;
                o0 = NAN; o1 = NAN; o2 = NAN; o3 = NAN;
            } else if (score > m_i) {
                float exp_old = __expf(m_i - score);
                m_i = score;
                l_i = fmaf(l_i, exp_old, 1.0f);
                o0 = fmaf(o0, exp_old, v0.x);
                o1 = fmaf(o1, exp_old, v0.y);
                o2 = fmaf(o2, exp_old, v1.x);
                o3 = fmaf(o3, exp_old, v1.y);
            } else {
                float p = __expf(score - m_i);
                l_i += p;
                o0 = fmaf(p, v0.x, o0);
                o1 = fmaf(p, v0.y, o1);
                o2 = fmaf(p, v1.x, o2);
                o3 = fmaf(p, v1.y, o3);
            }
        }

        if (lane == 0) {
            partial_m[ml_idx] = m_i;
            partial_l[ml_idx] = l_i;
        }
        partial_o[ml_idx * 128 + 4 * lane + 0] = o0;
        partial_o[ml_idx * 128 + 4 * lane + 1] = o1;
        partial_o[ml_idx * 128 + 4 * lane + 2] = o2;
        partial_o[ml_idx * 128 + 4 * lane + 3] = o3;
    }
}

__global__ void gqa_decode_splitk_stage1_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t num_splits,
    bool is_global,
    float attn_scale
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int64_t kh = static_cast<int64_t>(blockIdx.x);
    const int64_t sp = static_cast<int64_t>(blockIdx.y);
    const int64_t group = nq / nkv;
    const int64_t w_stride = static_cast<int64_t>(blockDim.y);

    const int32_t pos = pos_dev[0];
    if (pos < 0 || (is_global && static_cast<int64_t>(pos) >= kv_cap)) {
        for (int64_t g = warp; g < group; g += w_stride) {
            int64_t qh = kh * group + g;
            int64_t ml_idx = qh * num_splits + sp;
            if (lane == 0) {
                partial_m[ml_idx] = NAN;
                partial_l[ml_idx] = NAN;
            }
            for (int64_t d = lane; d < hd; d += 32) partial_o[ml_idx * hd + d] = NAN;
        }
        return;
    }

    const int64_t abs_len = static_cast<int64_t>(pos) + 1;
    const int64_t valid_len = is_global ? abs_len : (abs_len < kv_cap ? abs_len : kv_cap);
    const int64_t s_start = (valid_len * sp) / num_splits;
    const int64_t s_end = (valid_len * (sp + 1)) / num_splits;

    const __half* k_head = k_cache_f16 + kh * kv_cap * hd;
    const __half* v_head = v_cache_f16 + kh * kv_cap * hd;
    const float scale = (attn_scale > 0.0f) ? attn_scale : rsqrtf(static_cast<float>(hd));

    for (int64_t g = warp; g < group; g += w_stride) {
        int64_t qh = kh * group + g;
        int64_t ml_idx = qh * num_splits + sp;

        if (s_start >= s_end) {
            if (lane == 0) {
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            for (int64_t d = lane; d < hd; d += 32) partial_o[ml_idx * hd + d] = 0.0f;
            continue;
        }

        float q_reg[MAX_HD_ITERS];
        float o_acc[MAX_HD_ITERS];
        #pragma unroll
        for (int it = 0; it < MAX_HD_ITERS; ++it) {
            int64_t d = it * 32 + lane;
            q_reg[it] = (d < hd) ? __half2float(__ldg(&q_f16[qh * hd + d])) : 0.0f;
            o_acc[it] = 0.0f;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (int64_t s = s_start; s < s_end; ++s) {
            const __half* ks = k_head + s * hd;
            const __half* vs = v_head + s * hd;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < MAX_HD_ITERS; ++it) {
                int64_t d = it * 32 + lane;
                if (d < hd) dot = fmaf(q_reg[it], __half2float(__ldg(&ks[d])), dot);
            }
            dot = warp_reduce_sum(dot);
            float score = dot * scale;
            if (is_nan_f32(score) || is_nan_f32(l_i)) {
                m_i = NAN;
                l_i = NAN;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) o_acc[it] = NAN;
            } else if (l_i == 0.0f) {
                m_i = score;
                l_i = 1.0f;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) {
                    int64_t d = it * 32 + lane;
                    if (d < hd) o_acc[it] = __half2float(__ldg(&vs[d]));
                }
            } else if (score > m_i) {
                float exp_old = expf(m_i - score);
                m_i = score;
                l_i = l_i * exp_old + 1.0f;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) {
                    int64_t d = it * 32 + lane;
                    if (d < hd) {
                        float vv = __half2float(__ldg(&vs[d]));
                        o_acc[it] = fmaf(o_acc[it], exp_old, vv);
                    }
                }
            } else if (score == m_i) {
                l_i += 1.0f;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) {
                    int64_t d = it * 32 + lane;
                    if (d < hd) o_acc[it] += __half2float(__ldg(&vs[d]));
                }
            } else {
                float p = expf(score - m_i);
                l_i += p;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) {
                    int64_t d = it * 32 + lane;
                    if (d < hd) {
                        float vv = __half2float(__ldg(&vs[d]));
                        o_acc[it] = fmaf(p, vv, o_acc[it]);
                    }
                }
            }
        }

        if (lane == 0) {
            partial_m[ml_idx] = m_i;
            partial_l[ml_idx] = l_i;
        }
        #pragma unroll
        for (int it = 0; it < MAX_HD_ITERS; ++it) {
            int64_t d = it * 32 + lane;
            if (d < hd) partial_o[ml_idx * hd + d] = o_acc[it];
        }
    }
}

__global__ void gqa_decode_splitk_stage2_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    __half* __restrict__ out_f16,
    int64_t hd,
    int64_t num_splits
) {
    const int64_t qh = static_cast<int64_t>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const float* m_row = partial_m + qh * num_splits;
    const float* l_row = partial_l + qh * num_splits;
    const float* o_base = partial_o + qh * num_splits * hd;
    __half* dst = out_f16 + qh * hd;

    if (num_splits <= 32) {
        __shared__ float smem_w[32];
        float m_glob = -INFINITY;
        bool bad = false;
        for (int64_t sp = 0; sp < num_splits; ++sp) {
            float ls = __ldg(&l_row[sp]);
            float ms = __ldg(&m_row[sp]);
            if (is_nan_f32(ls) || (ls > 0.0f && is_nan_f32(ms))) {
                bad = true;
                break;
            }
            if (ls > 0.0f) m_glob = fmaxf(m_glob, ms);
        }
        if (bad) {
            for (int64_t d = lane; d < hd; d += 32) dst[d] = __float2half_rn(NAN);
            return;
        }
        float l_glob = 0.0f;
        for (int64_t sp = 0; sp < num_splits; ++sp) {
            float ls = __ldg(&l_row[sp]);
            float ws = (ls > 0.0f) ? __expf(__ldg(&m_row[sp]) - m_glob) : 0.0f;
            if (lane == sp) smem_w[sp] = ws;
            l_glob += ls * ws;
        }
        __syncwarp();
        if (!(l_glob > 0.0f) || !is_finite_f32(l_glob)) {
            float fill_v = is_nan_f32(l_glob) ? NAN : 0.0f;
            for (int64_t d = lane; d < hd; d += 32) dst[d] = clamp_f16(fill_v);
            return;
        }
        float inv_l = 1.0f / l_glob;
        if (lane < num_splits) smem_w[lane] *= inv_l;
        __syncwarp();

        if (hd == 128
            && ((reinterpret_cast<uintptr_t>(o_base) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t sp = 0; sp < num_splits; ++sp) {
                float w = smem_w[sp];
                if (w > 0.0f) {
                    float4 ov = __ldg(reinterpret_cast<const float4*>(o_base + sp * 128 + 4 * lane));
                    acc.x = fmaf(w, ov.x, acc.x);
                    acc.y = fmaf(w, ov.y, acc.y);
                    acc.z = fmaf(w, ov.z, acc.z);
                    acc.w = fmaf(w, ov.w, acc.w);
                }
            }
            uint2 out4;
            __half2 h0 = __halves2half2(clamp_f16(acc.x), clamp_f16(acc.y));
            __half2 h1 = __halves2half2(clamp_f16(acc.z), clamp_f16(acc.w));
            out4.x = *reinterpret_cast<const uint32_t*>(&h0);
            out4.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(dst + 4 * lane) = out4;
            return;
        }

        for (int64_t d = lane; d < hd; d += 32) {
            float acc = 0.0f;
            for (int64_t sp = 0; sp < num_splits; ++sp) {
                float w = smem_w[sp];
                if (w > 0.0f) acc = fmaf(w, __ldg(&o_base[sp * hd + d]), acc);
            }
            dst[d] = clamp_f16(acc);
        }
        return;
    }

    float m_glob = -INFINITY;
    for (int64_t sp = 0; sp < num_splits; ++sp) {
        float ls = __ldg(&l_row[sp]);
        float ms = __ldg(&m_row[sp]);
        if (is_nan_f32(ls) || (ls > 0.0f && is_nan_f32(ms))) {
            for (int64_t d = lane; d < hd; d += 32) dst[d] = __float2half_rn(NAN);
            return;
        }
        if (ls > 0.0f) m_glob = fmaxf(m_glob, ms);
    }

    float l_glob = 0.0f;
    for (int64_t sp = 0; sp < num_splits; ++sp) {
        float ls = __ldg(&l_row[sp]);
        if (ls > 0.0f) l_glob += ls * expf(__ldg(&m_row[sp]) - m_glob);
    }

    if (!(l_glob > 0.0f) || !is_finite_f32(l_glob)) {
        float fill_v = is_nan_f32(l_glob) ? NAN : 0.0f;
        for (int64_t d = lane; d < hd; d += 32) dst[d] = clamp_f16(fill_v);
        return;
    }
    float inv_l = 1.0f / l_glob;

    for (int64_t d = lane; d < hd; d += 32) {
        float acc = 0.0f;
        for (int64_t sp = 0; sp < num_splits; ++sp) {
            float ls = __ldg(&l_row[sp]);
            if (ls > 0.0f) {
                float w = expf(__ldg(&m_row[sp]) - m_glob);
                acc = fmaf(w, __ldg(&o_base[sp * hd + d]), acc);
            }
        }
        dst[d] = clamp_f16(acc * inv_l);
    }
}

void launch_gqa_decode_flash_fp16_kv_f16(
    const __half* q_f16,
    const __half* k_cache_f16,
    const __half* v_cache_f16,
    float* partial_m,
    float* partial_l,
    float* partial_o,
    __half* out_f16,
    const int32_t* pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t num_splits,
    bool is_global,
    float attn_scale
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t group = nq / nkv;
    unsigned int warps_y = static_cast<unsigned int>(group < 8 ? group : 8);
    dim3 grid1(static_cast<unsigned int>(nkv), static_cast<unsigned int>(num_splits), 1);
    dim3 block1(32, warps_y, 1);

    const bool aligned_hd64 = (hd == 64)
        && ((reinterpret_cast<uintptr_t>(q_f16) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(k_cache_f16) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(v_cache_f16) & 3u) == 0u);
    const bool aligned_hd128 = (hd == 128)
        && ((reinterpret_cast<uintptr_t>(q_f16) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(k_cache_f16) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(v_cache_f16) & 7u) == 0u);
    if (aligned_hd64) {
        gqa_decode_splitk_stage1_hd64_kernel<<<grid1, block1, 0, stream>>>(
            q_f16, k_cache_f16, v_cache_f16, partial_m, partial_l, partial_o,
            pos_dev, nq, nkv, kv_cap, num_splits, is_global, attn_scale
        );
    } else if (aligned_hd128) {
        gqa_decode_splitk_stage1_hd128_kernel<<<grid1, block1, 0, stream>>>(
            q_f16, k_cache_f16, v_cache_f16, partial_m, partial_l, partial_o,
            pos_dev, nq, nkv, kv_cap, num_splits, is_global, attn_scale
        );
    } else {
        gqa_decode_splitk_stage1_kernel<<<grid1, block1, 0, stream>>>(
            q_f16, k_cache_f16, v_cache_f16, partial_m, partial_l, partial_o,
            pos_dev, nq, nkv, hd, kv_cap, num_splits, is_global, attn_scale
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    gqa_decode_splitk_stage2_kernel<<<static_cast<unsigned int>(nq), 32, 0, stream>>>(
        partial_m, partial_l, partial_o, out_f16, hd, num_splits
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ==============================================================================
// Q8 KV Cache Decode Write & Split-K Flash-Decoding (CUDA-Graph-Safe)
// ==============================================================================

__global__ void rope_qknorm_skipv1_kv_write_q8_kernel(
    const __half* __restrict__ qkog_f16,
    const __half* __restrict__ v_in_f16,
    __half* __restrict__ v0_f16,
    const float* __restrict__ q_norm_f32,
    const float* __restrict__ k_norm_f32,
    const float* __restrict__ v_res_logit_f32,
    const float* __restrict__ rope_cos_f32,
    const float* __restrict__ rope_sin_f32,
    const float* __restrict__ canon_bq_w4,
    __half* __restrict__ canon_bq_state,
    const float* __restrict__ canon_bk_w4,
    __half* __restrict__ canon_bk_state,
    const float* __restrict__ canon_bv_w4,
    __half* __restrict__ canon_bv_state,
    __half* __restrict__ q_out_f16,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    __half* __restrict__ k_scales_f16,
    __half* __restrict__ v_scales_f16,
    const int32_t* __restrict__ pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t rope_max_pos,
    bool is_global,
    bool apply_rope,
    bool use_value_residual,
    int64_t layer_idx,
    float eps
) {
    __shared__ float smem_head[256];
    __shared__ double smem_sq[4];
    __shared__ float smem_max[4];
    __shared__ int smem_nan[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t head_blk = static_cast<int64_t>(blockIdx.x);
    const int64_t Q = nq * hd;
    const int64_t KV = nkv * hd;
    const int64_t half = hd >> 1;
    const int32_t pos = pos_dev[0];

    bool bad_pos = (pos < 0) || (is_global && static_cast<int64_t>(pos) >= kv_cap) || (apply_rope && static_cast<int64_t>(pos) >= rope_max_pos);
    if (bad_pos) {
        if (head_blk < nq) {
            for (int64_t d = tid; d < hd; d += 128) {
                q_out_f16[head_blk * hd + d] = __float2half_rn(NAN);
            }
        }
        return;
    }

    const int64_t h0 = static_cast<int64_t>(pos % 3);
    const int64_t h1 = (h0 + 1) % 3;
    const int64_t h2 = (h0 + 2) % 3;
    const int64_t slot = is_global ? static_cast<int64_t>(pos) : (static_cast<int64_t>(pos) % kv_cap);
    const bool is_q = (head_blk < nq);
    const int64_t head_idx = is_q ? head_blk : (head_blk - nq);
    const __half* src = is_q ? (qkog_f16 + head_idx * hd) : (qkog_f16 + Q + head_idx * hd);
    const float* nw = is_q ? q_norm_f32 : k_norm_f32;
    const float* cb_w = is_q ? canon_bq_w4 : canon_bk_w4;
    __half* cb_st = is_q ? canon_bq_state : canon_bk_state;
    const int64_t dim_tot = is_q ? Q : KV;

    double local_sq = 0.0;
    for (int64_t d = tid; d < hd; d += 128) {
        float x = __half2float(__ldg(&src[d]));
        if (cb_w != nullptr) {
            x = apply_canon_elem(x, head_idx * hd + d, dim_tot, h0, h1, h2, cb_w, cb_st);
        }
        smem_head[d] = x;
        local_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    if (nw != nullptr) {
        double wsum = warp_reduce_sum_f64(local_sq);
        if (lane == 0) smem_sq[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 4) ? smem_sq[lane] : 0.0;
            double total = warp_reduce_sum_f64(v);
            if (lane == 0) smem_sq[0] = total;
        }
        __syncthreads();

        double sum_sq = smem_sq[0];
        float inv_rms = static_cast<float>(rsqrt(sum_sq / static_cast<double>(hd) + static_cast<double>(eps)));
        if (!is_finite_f32(static_cast<float>(sum_sq))) inv_rms = NAN;

        for (int64_t d = tid; d < hd; d += 128) {
            smem_head[d] = smem_head[d] * inv_rms * __ldg(&nw[d]);
        }
    }
    __syncthreads();

    if (is_q) {
        __half* q_dst = q_out_f16 + head_idx * hd;
        if (!apply_rope) {
            for (int64_t d = tid; d < hd; d += 128) {
                q_dst[d] = clamp_f16(smem_head[d]);
            }
        } else {
            const float* cos_p = rope_cos_f32 + static_cast<int64_t>(pos) * half;
            const float* sin_p = rope_sin_f32 + static_cast<int64_t>(pos) * half;
            for (int64_t i = tid; i < half; i += 128) {
                float x0 = smem_head[i];
                float x1 = smem_head[i + half];
                float c = __ldg(&cos_p[i]);
                float s = __ldg(&sin_p[i]);
                q_dst[i] = clamp_f16(fmaf(x0, c, -(x1 * s)));
                q_dst[i + half] = clamp_f16(fmaf(x1, c, x0 * s));
            }
        }
        return;
    }

    // K path: optional RoPE in-place on smem_head, then symmetric per-head-token Q8 quantization
    if (apply_rope) {
        const float* cos_p = rope_cos_f32 + static_cast<int64_t>(pos) * half;
        const float* sin_p = rope_sin_f32 + static_cast<int64_t>(pos) * half;
        for (int64_t i = tid; i < half; i += 128) {
            float x0 = smem_head[i];
            float x1 = smem_head[i + half];
            float c = __ldg(&cos_p[i]);
            float s = __ldg(&sin_p[i]);
            smem_head[i] = fmaf(x0, c, -(x1 * s));
            smem_head[i + half] = fmaf(x1, c, x0 * s);
        }
        __syncthreads();
    }

    float local_kmax = 0.0f;
    int k_local_nan = 0;
    for (int64_t d = tid; d < hd; d += 128) {
        float kv = smem_head[d];
        if (is_nan_f32(kv)) {
            k_local_nan = 1;
        } else {
            local_kmax = fmaxf(local_kmax, fabsf(kv));
        }
    }
    float wkmax = warp_reduce_max(local_kmax);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k_local_nan |= __shfl_xor_sync(0xFFFFFFFFu, k_local_nan, off);
    }
    if (lane == 0) {
        smem_max[warp] = wkmax;
        smem_nan[warp] = k_local_nan;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? smem_max[lane] : 0.0f;
        float tot = warp_reduce_max(v);
        int n = (lane < 4) ? smem_nan[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            n |= __shfl_xor_sync(0xFFFFFFFFu, n, off);
        }
        if (lane == 0) {
            smem_max[0] = tot;
            smem_nan[0] = n;
        }
    }
    __syncthreads();

    int8_t* kdst = k_cache_i8 + (head_idx * kv_cap + slot) * hd;
    if (smem_nan[0] != 0) {
        if (tid == 0) {
            k_scales_f16[head_idx * kv_cap + slot] = __float2half_rn(NAN);
        }
        for (int64_t d = tid; d < hd; d += 128) {
            kdst[d] = 1;
        }
    } else {
        float k_amax = smem_max[0];
        __half k_sc_h = (k_amax < 1e-30f) ? __float2half_rn(0.0f) : clamp_f16(k_amax / 127.0f);
        float k_sc_eff = __half2float(k_sc_h);
        float k_inv = (k_sc_eff > 0.0f) ? (1.0f / k_sc_eff) : 0.0f;
        if (tid == 0) {
            k_scales_f16[head_idx * kv_cap + slot] = k_sc_h;
        }
        for (int64_t d = tid; d < hd; d += 128) {
            int qi = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, rintf(smem_head[d] * k_inv))));
            kdst[d] = static_cast<int8_t>(qi);
        }
    }
    __syncthreads();

    // V path: optional Canon-B + SkipV1, then symmetric per-head-token Q8 quantization
    const __half* vin = v_in_f16 + head_idx * hd;
    __half* v0_ptr = v0_f16 + head_idx * hd;
    float alpha = 0.0f;
    if (use_value_residual && layer_idx > 0) {
        alpha = 1.0f / (1.0f + expf(-__ldg(&v_res_logit_f32[head_idx])));
    }
    float one_m = 1.0f - alpha;
    float local_vmax = 0.0f;
    int v_local_nan = 0;
    for (int64_t d = tid; d < hd; d += 128) {
        float vf = __half2float(__ldg(&vin[d]));
        if (canon_bv_w4 != nullptr) {
            vf = apply_canon_elem(vf, head_idx * hd + d, KV, h0, h1, h2, canon_bv_w4, canon_bv_state);
        }
        if (use_value_residual) {
            if (layer_idx == 0) {
                v0_ptr[d] = clamp_f16(vf);
            } else {
                float v0f = __half2float(__ldg(&v0_ptr[d]));
                vf = fmaf(one_m, vf, alpha * v0f);
            }
        }
        smem_head[d] = vf;
        if (is_nan_f32(vf)) {
            v_local_nan = 1;
        } else {
            local_vmax = fmaxf(local_vmax, fabsf(vf));
        }
    }
    float wvmax = warp_reduce_max(local_vmax);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v_local_nan |= __shfl_xor_sync(0xFFFFFFFFu, v_local_nan, off);
    }
    if (lane == 0) {
        smem_max[warp] = wvmax;
        smem_nan[warp] = v_local_nan;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? smem_max[lane] : 0.0f;
        float tot = warp_reduce_max(v);
        int n = (lane < 4) ? smem_nan[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            n |= __shfl_xor_sync(0xFFFFFFFFu, n, off);
        }
        if (lane == 0) {
            smem_max[0] = tot;
            smem_nan[0] = n;
        }
    }
    __syncthreads();

    int8_t* vdst = v_cache_i8 + (head_idx * kv_cap + slot) * hd;
    if (smem_nan[0] != 0) {
        if (tid == 0) {
            v_scales_f16[head_idx * kv_cap + slot] = __float2half_rn(NAN);
        }
        for (int64_t d = tid; d < hd; d += 128) {
            vdst[d] = 1;
        }
    } else {
        float v_amax = smem_max[0];
        __half v_sc_h = (v_amax < 1e-30f) ? __float2half_rn(0.0f) : clamp_f16(v_amax / 127.0f);
        float v_sc_eff = __half2float(v_sc_h);
        float v_inv = (v_sc_eff > 0.0f) ? (1.0f / v_sc_eff) : 0.0f;
        if (tid == 0) {
            v_scales_f16[head_idx * kv_cap + slot] = v_sc_h;
        }
        for (int64_t d = tid; d < hd; d += 128) {
            int qi = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, rintf(smem_head[d] * v_inv))));
            vdst[d] = static_cast<int8_t>(qi);
        }
    }
}

void launch_rope_qknorm_skipv1_kv_write_q8_f16(
    const __half* qkog_f16,
    const __half* v_in_f16,
    __half* v0_f16,
    const float* q_norm_f32,
    const float* k_norm_f32,
    const float* v_res_logit_f32,
    const float* rope_cos_f32,
    const float* rope_sin_f32,
    const float* canon_bq_w4,
    __half* canon_bq_state,
    const float* canon_bk_w4,
    __half* canon_bk_state,
    const float* canon_bv_w4,
    __half* canon_bv_state,
    __half* q_out_f16,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __half* k_scales_f16,
    __half* v_scales_f16,
    const int32_t* pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t rope_max_pos,
    bool is_global,
    bool apply_rope,
    bool use_value_residual,
    int64_t layer_idx,
    float eps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    rope_qknorm_skipv1_kv_write_q8_kernel<<<static_cast<unsigned int>(nq + nkv), 128, 0, stream>>>(
        qkog_f16, v_in_f16, v0_f16, q_norm_f32, k_norm_f32, v_res_logit_f32,
        rope_cos_f32, rope_sin_f32,
        canon_bq_w4, canon_bq_state, canon_bk_w4, canon_bk_state, canon_bv_w4, canon_bv_state,
        q_out_f16, k_cache_i8, v_cache_i8, k_scales_f16, v_scales_f16,
        pos_dev, nq, nkv, hd, kv_cap, rope_max_pos, is_global, apply_rope, use_value_residual, layer_idx, eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void gqa_decode_splitk_stage1_q8_hd128_kernel(
    const __half* __restrict__ q_f16,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const __half* __restrict__ k_scales_f16,
    const __half* __restrict__ v_scales_f16,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t kv_cap,
    int64_t num_splits,
    bool is_global,
    float attn_scale
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int64_t kh = static_cast<int64_t>(blockIdx.x);
    const int64_t sp = static_cast<int64_t>(blockIdx.y);
    const int64_t group = nq / nkv;
    const int64_t w_stride = static_cast<int64_t>(blockDim.y);

    const int32_t pos = pos_dev[0];
    if (pos < 0 || (is_global && static_cast<int64_t>(pos) >= kv_cap)) {
        for (int64_t g = warp; g < group; g += w_stride) {
            int64_t qh = kh * group + g;
            int64_t ml_idx = qh * num_splits + sp;
            if (lane == 0) {
                partial_m[ml_idx] = NAN;
                partial_l[ml_idx] = NAN;
            }
            for (int64_t d = lane; d < 128; d += 32) partial_o[ml_idx * 128 + d] = NAN;
        }
        return;
    }

    const int64_t abs_len = static_cast<int64_t>(pos) + 1;
    const int64_t valid_len = is_global ? abs_len : (abs_len < kv_cap ? abs_len : kv_cap);
    const int64_t s_start = (valid_len * sp) / num_splits;
    const int64_t s_end = (valid_len * (sp + 1)) / num_splits;

    const int8_t* k_head = k_cache_i8 + kh * kv_cap * 128;
    const int8_t* v_head = v_cache_i8 + kh * kv_cap * 128;
    const __half* ks_head = k_scales_f16 + kh * kv_cap;
    const __half* vs_head = v_scales_f16 + kh * kv_cap;
    const float scale = (attn_scale > 0.0f) ? attn_scale : rsqrtf(128.0f);

    for (int64_t g = warp; g < group; g += w_stride) {
        int64_t qh = kh * group + g;
        int64_t ml_idx = qh * num_splits + sp;

        if (s_start >= s_end) {
            if (lane == 0) {
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            partial_o[ml_idx * 128 + 4 * lane + 0] = 0.0f;
            partial_o[ml_idx * 128 + 4 * lane + 1] = 0.0f;
            partial_o[ml_idx * 128 + 4 * lane + 2] = 0.0f;
            partial_o[ml_idx * 128 + 4 * lane + 3] = 0.0f;
            continue;
        }

        uint2 q4 = __ldg(reinterpret_cast<const uint2*>(q_f16 + qh * 128 + 4 * lane));
        float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(&q4.x));
        float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(&q4.y));
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (int64_t s = s_start; s < s_end; ++s) {
            int32_t k4 = __ldg(reinterpret_cast<const int32_t*>(k_head + s * 128 + 4 * lane));
            float k0 = static_cast<float>(static_cast<int8_t>(k4 & 0xFF));
            float k1 = static_cast<float>(static_cast<int8_t>((k4 >> 8) & 0xFF));
            float k2 = static_cast<float>(static_cast<int8_t>((k4 >> 16) & 0xFF));
            float k3 = static_cast<float>(static_cast<int8_t>(k4 >> 24));
            float dot = fmaf(q01.x, k0, fmaf(q01.y, k1, fmaf(q23.x, k2, q23.y * k3)));
            dot = warp_reduce_sum(dot);
            float k_sc = __half2float(__ldg(&ks_head[s]));
            float v_sc = __half2float(__ldg(&vs_head[s]));
            float score = dot * (k_sc * scale);

            int32_t v4 = __ldg(reinterpret_cast<const int32_t*>(v_head + s * 128 + 4 * lane));
            float v0 = static_cast<float>(static_cast<int8_t>(v4 & 0xFF));
            float v1 = static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFF));
            float v2 = static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFF));
            float v3 = static_cast<float>(static_cast<int8_t>(v4 >> 24));

            if (is_nan_f32(score) || is_nan_f32(l_i)) {
                m_i = NAN;
                l_i = NAN;
                o0 = o1 = o2 = o3 = NAN;
            } else if (l_i == 0.0f) {
                m_i = score;
                l_i = 1.0f;
                o0 = v0 * v_sc;
                o1 = v1 * v_sc;
                o2 = v2 * v_sc;
                o3 = v3 * v_sc;
            } else if (score > m_i) {
                float exp_old = __expf(m_i - score);
                m_i = score;
                l_i = l_i * exp_old + 1.0f;
                o0 = fmaf(o0, exp_old, v0 * v_sc);
                o1 = fmaf(o1, exp_old, v1 * v_sc);
                o2 = fmaf(o2, exp_old, v2 * v_sc);
                o3 = fmaf(o3, exp_old, v3 * v_sc);
            } else if (score == m_i) {
                l_i += 1.0f;
                o0 = fmaf(v0, v_sc, o0);
                o1 = fmaf(v1, v_sc, o1);
                o2 = fmaf(v2, v_sc, o2);
                o3 = fmaf(v3, v_sc, o3);
            } else {
                float p = __expf(score - m_i);
                l_i += p;
                float pv = p * v_sc;
                o0 = fmaf(pv, v0, o0);
                o1 = fmaf(pv, v1, o1);
                o2 = fmaf(pv, v2, o2);
                o3 = fmaf(pv, v3, o3);
            }
        }

        if (lane == 0) {
            partial_m[ml_idx] = m_i;
            partial_l[ml_idx] = l_i;
        }
        partial_o[ml_idx * 128 + 4 * lane + 0] = o0;
        partial_o[ml_idx * 128 + 4 * lane + 1] = o1;
        partial_o[ml_idx * 128 + 4 * lane + 2] = o2;
        partial_o[ml_idx * 128 + 4 * lane + 3] = o3;
    }
}

__global__ void gqa_decode_splitk_stage1_q8_kernel(
    const __half* __restrict__ q_f16,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const __half* __restrict__ k_scales_f16,
    const __half* __restrict__ v_scales_f16,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t num_splits,
    bool is_global,
    float attn_scale
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int64_t kh = static_cast<int64_t>(blockIdx.x);
    const int64_t sp = static_cast<int64_t>(blockIdx.y);
    const int64_t group = nq / nkv;
    const int64_t w_stride = static_cast<int64_t>(blockDim.y);

    const int32_t pos = pos_dev[0];
    if (pos < 0 || (is_global && static_cast<int64_t>(pos) >= kv_cap)) {
        for (int64_t g = warp; g < group; g += w_stride) {
            int64_t qh = kh * group + g;
            int64_t ml_idx = qh * num_splits + sp;
            if (lane == 0) {
                partial_m[ml_idx] = NAN;
                partial_l[ml_idx] = NAN;
            }
            for (int64_t d = lane; d < hd; d += 32) partial_o[ml_idx * hd + d] = NAN;
        }
        return;
    }

    const int64_t abs_len = static_cast<int64_t>(pos) + 1;
    const int64_t valid_len = is_global ? abs_len : (abs_len < kv_cap ? abs_len : kv_cap);
    const int64_t s_start = (valid_len * sp) / num_splits;
    const int64_t s_end = (valid_len * (sp + 1)) / num_splits;

    const int8_t* k_head = k_cache_i8 + kh * kv_cap * hd;
    const int8_t* v_head = v_cache_i8 + kh * kv_cap * hd;
    const __half* ks_head = k_scales_f16 + kh * kv_cap;
    const __half* vs_head = v_scales_f16 + kh * kv_cap;
    const float scale = (attn_scale > 0.0f) ? attn_scale : rsqrtf(static_cast<float>(hd));

    for (int64_t g = warp; g < group; g += w_stride) {
        int64_t qh = kh * group + g;
        int64_t ml_idx = qh * num_splits + sp;

        if (s_start >= s_end) {
            if (lane == 0) {
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
            for (int64_t d = lane; d < hd; d += 32) partial_o[ml_idx * hd + d] = 0.0f;
            continue;
        }

        float q_reg[MAX_HD_ITERS];
        float o_acc[MAX_HD_ITERS];
        #pragma unroll
        for (int it = 0; it < MAX_HD_ITERS; ++it) {
            int64_t d = it * 32 + lane;
            q_reg[it] = (d < hd) ? __half2float(__ldg(&q_f16[qh * hd + d])) : 0.0f;
            o_acc[it] = 0.0f;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (int64_t s = s_start; s < s_end; ++s) {
            const int8_t* ks = k_head + s * hd;
            const int8_t* vs = v_head + s * hd;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < MAX_HD_ITERS; ++it) {
                int64_t d = it * 32 + lane;
                if (d < hd) dot = fmaf(q_reg[it], static_cast<float>(__ldg(&ks[d])), dot);
            }
            dot = warp_reduce_sum(dot);
            float k_sc = __half2float(__ldg(&ks_head[s]));
            float v_sc = __half2float(__ldg(&vs_head[s]));
            float score = dot * (k_sc * scale);

            if (is_nan_f32(score) || is_nan_f32(l_i)) {
                m_i = NAN;
                l_i = NAN;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) o_acc[it] = NAN;
            } else if (l_i == 0.0f) {
                m_i = score;
                l_i = 1.0f;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) {
                    int64_t d = it * 32 + lane;
                    if (d < hd) o_acc[it] = static_cast<float>(__ldg(&vs[d])) * v_sc;
                }
            } else if (score > m_i) {
                float exp_old = expf(m_i - score);
                m_i = score;
                l_i = l_i * exp_old + 1.0f;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) {
                    int64_t d = it * 32 + lane;
                    if (d < hd) {
                        float vv = static_cast<float>(__ldg(&vs[d])) * v_sc;
                        o_acc[it] = fmaf(o_acc[it], exp_old, vv);
                    }
                }
            } else if (score == m_i) {
                l_i += 1.0f;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) {
                    int64_t d = it * 32 + lane;
                    if (d < hd) o_acc[it] = fmaf(static_cast<float>(__ldg(&vs[d])), v_sc, o_acc[it]);
                }
            } else {
                float p = expf(score - m_i);
                l_i += p;
                float pv = p * v_sc;
                #pragma unroll
                for (int it = 0; it < MAX_HD_ITERS; ++it) {
                    int64_t d = it * 32 + lane;
                    if (d < hd) {
                        o_acc[it] = fmaf(pv, static_cast<float>(__ldg(&vs[d])), o_acc[it]);
                    }
                }
            }
        }

        if (lane == 0) {
            partial_m[ml_idx] = m_i;
            partial_l[ml_idx] = l_i;
        }
        #pragma unroll
        for (int it = 0; it < MAX_HD_ITERS; ++it) {
            int64_t d = it * 32 + lane;
            if (d < hd) partial_o[ml_idx * hd + d] = o_acc[it];
        }
    }
}

void launch_gqa_decode_flash_q8_kv_f16(
    const __half* q_f16,
    const int8_t* k_cache_i8,
    const int8_t* v_cache_i8,
    const __half* k_scales_f16,
    const __half* v_scales_f16,
    float* partial_m,
    float* partial_l,
    float* partial_o,
    __half* out_f16,
    const int32_t* pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t num_splits,
    bool is_global,
    float attn_scale
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t group = nq / nkv;
    unsigned int warps_y = static_cast<unsigned int>(group < 8 ? group : 8);
    dim3 grid1(static_cast<unsigned int>(nkv), static_cast<unsigned int>(num_splits), 1);
    dim3 block1(32, warps_y, 1);

    const bool aligned_hd128 = (hd == 128)
        && ((reinterpret_cast<uintptr_t>(q_f16) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(k_cache_i8) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(v_cache_i8) & 3u) == 0u);
    if (aligned_hd128) {
        gqa_decode_splitk_stage1_q8_hd128_kernel<<<grid1, block1, 0, stream>>>(
            q_f16, k_cache_i8, v_cache_i8, k_scales_f16, v_scales_f16,
            partial_m, partial_l, partial_o,
            pos_dev, nq, nkv, kv_cap, num_splits, is_global, attn_scale
        );
    } else {
        gqa_decode_splitk_stage1_q8_kernel<<<grid1, block1, 0, stream>>>(
            q_f16, k_cache_i8, v_cache_i8, k_scales_f16, v_scales_f16,
            partial_m, partial_l, partial_o,
            pos_dev, nq, nkv, hd, kv_cap, num_splits, is_global, attn_scale
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    gqa_decode_splitk_stage2_kernel<<<static_cast<unsigned int>(nq), 32, 0, stream>>>(
        partial_m, partial_l, partial_o, out_f16, hd, num_splits
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace ralph
