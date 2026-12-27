#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ralph {

// CUDA kernel launchers (ralph_gemv_q2.cu)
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
);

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
);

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
);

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
);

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
);

void launch_gemv_q8_0_dp4a_f16(
    const uint8_t* q8_data,
    const __half* x_f16,
    const int8_t* xq_pre,
    const float* xs_pre,
    float* out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride
);

void launch_embed_lookup_q8_0_f16(
    const uint8_t* q8_data,
    const int32_t* token_id_dev,
    __half* out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
);

void launch_embed_lookup_q8_0_batch_f16(
    const uint8_t* q8_data,
    const int32_t* token_ids,
    __half* out_f16,
    int64_t M,
    int64_t V,
    int64_t K,
    int64_t row_stride
);

void launch_gemv_q4_0_dp4a_f16(
    const uint8_t* q4_data,
    const __half* x_f16,
    const int8_t* xq_pre,
    const float* xs_pre,
    float* out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride
);

void launch_embed_lookup_q4_0_f16(
    const uint8_t* q4_data,
    const int32_t* token_id_dev,
    __half* out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
);

void launch_embed_lookup_q4_0_batch_f16(
    const uint8_t* q4_data,
    const int32_t* token_ids,
    __half* out_f16,
    int64_t M,
    int64_t V,
    int64_t K,
    int64_t row_stride
);

void launch_gemv_q6_k_dp4a_f16(
    const uint8_t* q6_data,
    const __half* x_f16,
    const int8_t* xq_pre,
    const float* xs_pre,
    float* out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride
);

void launch_embed_lookup_q6_k_f16(
    const uint8_t* q6_data,
    const int32_t* token_id_dev,
    __half* out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
);

void launch_embed_lookup_q6_k_batch_f16(
    const uint8_t* q6_data,
    const int32_t* token_ids,
    __half* out_f16,
    int64_t M,
    int64_t V,
    int64_t K,
    int64_t row_stride
);

void launch_dequant_q2_arm10_to_f16(
    const uint8_t* weights,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
);

void launch_dequant_q2_arm7_m8_to_f16(
    const uint8_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
);

void launch_dequant_q2_sparse_row_to_f16(
    const uint8_t* weights,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K,
    int64_t row_stride
);

// Group-wise (g=256) launchers
void launch_gemv_q2_arm10_g256_f16(
    const uint8_t* weights,
    const __half* scales_f16,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K
);

void launch_gemv_q2_arm7_m8_g256_f16(
    const uint8_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K
);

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
);

void launch_ffn_dense_swiglu_q2_g256_f16(
    const uint8_t* gate_w,
    const __half* gate_s,
    const uint8_t* up_w,
    const __half* up_s,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K
);

void launch_dequant_q2_arm10_g256_to_f16(
    const uint8_t* weights,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
);

void launch_dequant_q2_arm7_m8_g256_to_f16(
    const uint8_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
);

// prmt.b32 + __dp4a g=256 launchers
void launch_repack_q2_u8_to_u32_prmt(
    const uint8_t* src,
    uint32_t* dst,
    int64_t n_tiles,
    int64_t k_bytes
);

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
);

void launch_gemv_q2_arm7_m8_g256_prmt_f16(
    const uint32_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    const __half* x_f16,
    __half* out_f16,
    int64_t O,
    int64_t K
);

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
);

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
);

void launch_dequant_q2_arm10_g256_prmt_to_f16(
    const uint32_t* weights,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
);

void launch_dequant_q2_arm7_m8_g256_prmt_to_f16(
    const uint32_t* weights,
    const uint32_t* polarity_u32,
    const __half* scales_f16,
    __half* out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t K
);

#ifdef RALPH_HAS_OPS
// Fused Ralph CUDA launchers (ralph_ops.cu)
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
);

void launch_canon_conv1d_step_f16(
    __half* x_f16,
    const float* w4_t_f32,
    __half* state_f16,
    const int32_t* pos_dev,
    int64_t D
);

void launch_canon_conv1d_prefill_f16(
    __half* x_f16,
    const float* w4_t_f32,
    __half* state_f16,
    int64_t base_pos,
    int64_t M,
    int64_t D
);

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
);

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
);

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
);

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
);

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
);

void launch_commit_block_f16(
    const __half* src_f16,
    __half* blocks_flat_f16,
    float* block_inv_rms_f32,
    int64_t M,
    int64_t H,
    int64_t block_idx,
    int64_t max_blocks,
    float eps
);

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
);

void launch_residual_add_f16(
    __half* dst_f16,
    const __half* a_f16,
    const __half* b_f16,
    int64_t n_elems
);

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
);
#endif

}  // namespace ralph

namespace {

inline void check_tensor(
    const torch::Tensor& t,
    const char* name,
    torch::ScalarType expected_dtype,
    const torch::Device& dev
) {
    if (!t.is_cuda()) {
        throw std::invalid_argument(std::string(name) + " must be a CUDA tensor");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(name) + " must be contiguous");
    }
    if (t.scalar_type() != expected_dtype) {
        throw std::invalid_argument(std::string(name) + " has wrong dtype");
    }
    if (t.device() != dev) {
        throw std::invalid_argument(std::string(name) + " must be on the same CUDA device");
    }
}

inline void check_positive(int64_t v, const char* name) {
    if (v <= 0) {
        throw std::invalid_argument(std::string(name) + " must be > 0");
    }
}

inline void check_eps(double eps) {
    if (!(eps > 0.0) || !std::isfinite(eps)) {
        throw std::invalid_argument("eps must be finite and > 0");
    }
}

inline int64_t checked_mul_i64(int64_t a, int64_t b, const char* ctx) {
    if (a < 0 || b < 0) {
        throw std::invalid_argument(std::string(ctx) + ": negative size");
    }
    if (a == 0 || b == 0) return 0;
    if (a > std::numeric_limits<int64_t>::max() / b) {
        throw std::invalid_argument(std::string(ctx) + ": int64 multiplication overflow");
    }
    return a * b;
}

inline int64_t checked_add_i64(int64_t a, int64_t b, const char* ctx) {
    if (a > std::numeric_limits<int64_t>::max() - b) {
        throw std::invalid_argument(std::string(ctx) + ": int64 addition overflow");
    }
    return a + b;
}

inline void check_ptr_align(const void* ptr, uintptr_t align, const char* name) {
    if ((reinterpret_cast<uintptr_t>(ptr) & (align - 1u)) != 0u) {
        throw std::invalid_argument(std::string(name) + " pointer is misaligned");
    }
}

inline void resolve_q8_pair(
    const std::optional<torch::Tensor>& xq,
    const std::optional<torch::Tensor>& xs,
    int64_t K,
    const torch::Device& dev,
    const char* xq_name,
    const char* xs_name,
    int8_t** xq_ptr_out,
    float** xs_ptr_out
) {
    *xq_ptr_out = nullptr;
    *xs_ptr_out = nullptr;
    if (xq.has_value() != xs.has_value()) {
        throw std::invalid_argument(std::string(xq_name) + " and " + xs_name + " must both be set or None");
    }
    if (!xq.has_value()) return;
    if ((K % 32) != 0) {
        throw std::invalid_argument(std::string(xq_name) + " requires K % 32 == 0");
    }
    check_tensor(*xq, xq_name, torch::kInt8, dev);
    check_tensor(*xs, xs_name, torch::kFloat32, dev);
    check_ptr_align(xq->data_ptr<int8_t>(), 16u, xq_name);
    if (xq->numel() < K || xs->numel() < (K / 32)) {
        throw std::invalid_argument(std::string(xq_name) + " / " + xs_name + " buffer too small");
    }
    *xq_ptr_out = xq->data_ptr<int8_t>();
    *xs_ptr_out = xs->data_ptr<float>();
}

inline int64_t align_up_i64(int64_t n, int64_t align) {
    if (n > std::numeric_limits<int64_t>::max() - (align - 1)) {
        throw std::invalid_argument("align_up_i64 overflow");
    }
    return ((n + align - 1) / align) * align;
}

inline const __half* f16_ptr(const torch::Tensor& t) {
    return reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
}

inline __half* f16_mut_ptr(torch::Tensor& t) {
    return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}

void gemv_q2_arm10_f16_op(
    torch::Tensor weights,
    torch::Tensor scales_f16,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K,
    int64_t expert_offset_w,
    int64_t expert_offset_s,
    std::optional<torch::Tensor> partial_f32,
    int64_t split_k
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 4 != 0) {
        throw std::invalid_argument("Q2_ARM10 requires K % 4 == 0");
    }
    if (expert_offset_w < 0 || expert_offset_s < 0) {
        throw std::invalid_argument("expert offsets must be >= 0");
    }
    if (split_k < 1 || split_k > 16) {
        throw std::invalid_argument("split_k must be in [1, 16]");
    }
    if (split_k > 1 && split_k > (K / 4)) {
        throw std::invalid_argument("split_k must not exceed K / 4");
    }
    auto dev = x_f16.device();
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(weights, "weights", torch::kUInt8, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);

    int64_t out_pad = align_up_i64(O, 32);
    int64_t w_need = (out_pad / 32) * (K / 4) * 32;
    if (weights.numel() < expert_offset_w + w_need) {
        throw std::invalid_argument("weights buffer too small");
    }
    if (scales_f16.numel() < expert_offset_s + out_pad) {
        throw std::invalid_argument("scales_f16 buffer too small");
    }
    if (x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("x_f16 or out_f16 buffer too small");
    }
    float* partial_ptr = nullptr;
    if (split_k > 1) {
        if (!partial_f32.has_value()) {
            throw std::invalid_argument("partial_f32 required when split_k > 1");
        }
        check_tensor(*partial_f32, "partial_f32", torch::kFloat32, dev);
        if (partial_f32->numel() < split_k * O) {
            throw std::invalid_argument("partial_f32 buffer too small for split_k * O");
        }
        partial_ptr = partial_f32->data_ptr<float>();
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gemv_q2_arm10_f16(
        weights.data_ptr<uint8_t>(),
        f16_ptr(scales_f16),
        f16_ptr(x_f16),
        f16_mut_ptr(out_f16),
        O,
        K,
        expert_offset_w,
        expert_offset_s,
        partial_ptr,
        split_k
    );
}

void gemv_q2_arm7_m8_f16_op(
    torch::Tensor weights,
    torch::Tensor polarity_i32,
    torch::Tensor scales_f16,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K,
    int64_t expert_offset_w,
    int64_t expert_offset_p,
    int64_t expert_offset_s
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 8 != 0) {
        throw std::invalid_argument("Q2_ARM7_M8 requires K % 8 == 0");
    }
    if (expert_offset_w < 0 || expert_offset_p < 0 || expert_offset_s < 0) {
        throw std::invalid_argument("expert offsets must be >= 0");
    }
    auto dev = x_f16.device();
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(weights, "weights", torch::kUInt8, dev);
    check_tensor(polarity_i32, "polarity_i32", torch::kInt32, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);

    int64_t out_pad = align_up_i64(O, 32);
    int64_t n_tiles = out_pad / 32;
    if (weights.numel() < expert_offset_w + n_tiles * (K / 4) * 32) {
        throw std::invalid_argument("weights buffer too small");
    }
    if (polarity_i32.numel() < expert_offset_p + n_tiles * (K / 8)) {
        throw std::invalid_argument("polarity_i32 buffer too small");
    }
    if (scales_f16.numel() < expert_offset_s + out_pad) {
        throw std::invalid_argument("scales_f16 buffer too small");
    }
    if (x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("x_f16 or out_f16 buffer too small");
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gemv_q2_arm7_m8_f16(
        weights.data_ptr<uint8_t>(),
        reinterpret_cast<const uint32_t*>(polarity_i32.data_ptr<int32_t>()),
        f16_ptr(scales_f16),
        f16_ptr(x_f16),
        f16_mut_ptr(out_f16),
        O,
        K,
        expert_offset_w,
        expert_offset_p,
        expert_offset_s
    );
}

void fused_gemv_qkog_v_f16_op(
    torch::Tensor qkog_w,
    torch::Tensor qkog_s,
    torch::Tensor v_w,
    torch::Tensor v_p,
    torch::Tensor v_s,
    torch::Tensor x_f16,
    torch::Tensor out_qkog,
    torch::Tensor out_v,
    int64_t O_qkog,
    int64_t O_v,
    int64_t K
) {
    check_positive(O_qkog, "O_qkog");
    check_positive(O_v, "O_v");
    check_positive(K, "K");
    if (K % 8 != 0) {
        throw std::invalid_argument("fused_gemv_qkog_v_f16 requires K % 8 == 0");
    }
    auto dev = x_f16.device();
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(qkog_w, "qkog_w", torch::kUInt8, dev);
    check_tensor(qkog_s, "qkog_s", torch::kFloat16, dev);
    check_tensor(v_w, "v_w", torch::kUInt8, dev);
    check_tensor(v_p, "v_p", torch::kInt32, dev);
    check_tensor(v_s, "v_s", torch::kFloat16, dev);
    check_tensor(out_qkog, "out_qkog", torch::kFloat16, dev);
    check_tensor(out_v, "out_v", torch::kFloat16, dev);

    int64_t pad_qkog = align_up_i64(O_qkog, 32);
    int64_t pad_v = align_up_i64(O_v, 32);
    int64_t n_tiles_v = pad_v / 32;
    if (qkog_w.numel() < (pad_qkog / 32) * (K / 4) * 32 || qkog_s.numel() < pad_qkog ||
        v_w.numel() < n_tiles_v * (K / 4) * 32 || v_p.numel() < n_tiles_v * (K / 8) ||
        v_s.numel() < pad_v || x_f16.numel() < K ||
        out_qkog.numel() < O_qkog || out_v.numel() < O_v) {
        throw std::invalid_argument("fused_gemv_qkog_v_f16 buffer too small");
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_fused_gemv_qkog_v_f16(
        qkog_w.data_ptr<uint8_t>(),
        f16_ptr(qkog_s),
        v_w.data_ptr<uint8_t>(),
        reinterpret_cast<const uint32_t*>(v_p.data_ptr<int32_t>()),
        f16_ptr(v_s),
        f16_ptr(x_f16),
        f16_mut_ptr(out_qkog),
        f16_mut_ptr(out_v),
        O_qkog,
        O_v,
        K
    );
}

void ffn_sparse_reglu2_q2_f16_op(
    torch::Tensor gate_w,
    torch::Tensor gate_s,
    torch::Tensor up_w,
    torch::Tensor up_s,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K,
    int64_t up_row_stride,
    std::optional<torch::Tensor> active_count_dev
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 4 != 0) {
        throw std::invalid_argument("FFN Q2 requires K % 4 == 0");
    }
    if (up_row_stride < align_up_i64(K / 4, 4)) {
        throw std::invalid_argument("up_row_stride smaller than minimum aligned k_bytes");
    }
    auto dev = x_f16.device();
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(gate_w, "gate_w", torch::kUInt8, dev);
    check_tensor(gate_s, "gate_s", torch::kFloat16, dev);
    check_tensor(up_w, "up_w", torch::kUInt8, dev);
    check_tensor(up_s, "up_s", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);

    int64_t out_pad = align_up_i64(O, 32);
    if (gate_w.numel() < (out_pad / 32) * (K / 4) * 32 || gate_s.numel() < out_pad) {
        throw std::invalid_argument("gate buffers too small");
    }
    if (up_w.numel() < O * up_row_stride || up_s.numel() < O) {
        throw std::invalid_argument("up buffers too small");
    }
    if (x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("x_f16 or out_f16 buffer too small");
    }

    int32_t* act_ptr = nullptr;
    if (active_count_dev.has_value()) {
        check_tensor(*active_count_dev, "active_count_dev", torch::kInt32, dev);
        if (active_count_dev->numel() < 1) {
            throw std::invalid_argument("active_count_dev must have numel >= 1");
        }
        act_ptr = active_count_dev->data_ptr<int32_t>();
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_ffn_sparse_reglu2_q2_f16(
        gate_w.data_ptr<uint8_t>(),
        f16_ptr(gate_s),
        up_w.data_ptr<uint8_t>(),
        f16_ptr(up_s),
        f16_ptr(x_f16),
        f16_mut_ptr(out_f16),
        O,
        K,
        up_row_stride,
        act_ptr
    );
}

void ffn_dense_swiglu_q2_f16_op(
    torch::Tensor gate_w,
    torch::Tensor gate_s,
    torch::Tensor up_w,
    torch::Tensor up_s,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K,
    int64_t up_row_stride
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 4 != 0) {
        throw std::invalid_argument("FFN Q2 requires K % 4 == 0");
    }
    if (up_row_stride < align_up_i64(K / 4, 4)) {
        throw std::invalid_argument("up_row_stride smaller than minimum aligned k_bytes");
    }
    auto dev = x_f16.device();
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(gate_w, "gate_w", torch::kUInt8, dev);
    check_tensor(gate_s, "gate_s", torch::kFloat16, dev);
    check_tensor(up_w, "up_w", torch::kUInt8, dev);
    check_tensor(up_s, "up_s", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);

    int64_t out_pad = align_up_i64(O, 32);
    if (gate_w.numel() < (out_pad / 32) * (K / 4) * 32 || gate_s.numel() < out_pad) {
        throw std::invalid_argument("gate buffers too small");
    }
    if (up_w.numel() < O * up_row_stride || up_s.numel() < O) {
        throw std::invalid_argument("up buffers too small");
    }
    if (x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("x_f16 or out_f16 buffer too small");
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_ffn_dense_swiglu_q2_f16(
        gate_w.data_ptr<uint8_t>(),
        f16_ptr(gate_s),
        up_w.data_ptr<uint8_t>(),
        f16_ptr(up_s),
        f16_ptr(x_f16),
        f16_mut_ptr(out_f16),
        O,
        K,
        up_row_stride
    );
}

void gemv_q8_0_dp4a_f16_op(
    torch::Tensor q8_data,
    torch::Tensor x_f16,
    torch::Tensor out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride,
    std::optional<torch::Tensor> xq_pre,
    std::optional<torch::Tensor> xs_pre
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 32 != 0 || K > 32768) {
        throw std::invalid_argument("gemv_q8_0_dp4a_f16 requires K % 32 == 0 and K <= 32768");
    }
    int64_t min_stride = K + 2 * (K / 32);
    if (row_stride < min_stride || (row_stride % 4) != 0) {
        throw std::invalid_argument("Q8_0 row_stride must be 4B aligned and >= K + 2*(K/32)");
    }
    auto dev = x_f16.device();
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(q8_data, "q8_data", torch::kUInt8, dev);
    check_tensor(out_f32, "out_f32", torch::kFloat32, dev);
    check_ptr_align(q8_data.data_ptr<uint8_t>(), 4u, "q8_data");
    if (q8_data.numel() < checked_mul_i64(O, row_stride, "q8_data") || x_f16.numel() < K || out_f32.numel() < O) {
        throw std::invalid_argument("Q8_0 buffer too small");
    }
    int8_t* xq_ptr = nullptr;
    float* xs_ptr = nullptr;
    resolve_q8_pair(xq_pre, xs_pre, K, dev, "xq_pre", "xs_pre", &xq_ptr, &xs_ptr);

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gemv_q8_0_dp4a_f16(
        q8_data.data_ptr<uint8_t>(),
        f16_ptr(x_f16),
        xq_ptr,
        xs_ptr,
        out_f32.data_ptr<float>(),
        O,
        K,
        row_stride
    );
}

void embed_lookup_q8_0_f16_op(
    torch::Tensor q8_data,
    torch::Tensor token_id_dev,
    torch::Tensor out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    check_positive(V, "V");
    check_positive(K, "K");
    if (K % 32 != 0 || row_stride < K + 2 * (K / 32) || (row_stride % 2) != 0) {
        throw std::invalid_argument("Q8_0 embed invalid K or row_stride (must be 2B aligned)");
    }
    auto dev = out_f16.device();
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    check_tensor(q8_data, "q8_data", torch::kUInt8, dev);
    check_tensor(token_id_dev, "token_id_dev", torch::kInt32, dev);
    check_ptr_align(q8_data.data_ptr<uint8_t>(), 2u, "q8_data");
    if (q8_data.numel() < checked_mul_i64(V, row_stride, "embed q8") || token_id_dev.numel() < 1 || out_f16.numel() < K) {
        throw std::invalid_argument("Q8_0 embed buffer too small");
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_embed_lookup_q8_0_f16(
        q8_data.data_ptr<uint8_t>(),
        token_id_dev.data_ptr<int32_t>(),
        f16_mut_ptr(out_f16),
        V,
        K,
        row_stride
    );
}

void embed_lookup_q8_0_batch_f16_op(
    torch::Tensor q8_data,
    torch::Tensor token_ids,
    torch::Tensor out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    check_positive(V, "V");
    check_positive(K, "K");
    int64_t M = token_ids.numel();
    check_positive(M, "M");
    if (K % 32 != 0 || row_stride < K + 2 * (K / 32) || (row_stride % 2) != 0) {
        throw std::invalid_argument("Q8_0 embed invalid K or row_stride (must be 2B aligned)");
    }
    auto dev = out_f16.device();
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    check_tensor(q8_data, "q8_data", torch::kUInt8, dev);
    check_tensor(token_ids, "token_ids", torch::kInt32, dev);
    check_ptr_align(q8_data.data_ptr<uint8_t>(), 2u, "q8_data");
    if (q8_data.numel() < checked_mul_i64(V, row_stride, "embed batch q8") ||
        out_f16.numel() < checked_mul_i64(M, K, "embed batch out")) {
        throw std::invalid_argument("Q8_0 batch embed buffer too small");
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_embed_lookup_q8_0_batch_f16(
        q8_data.data_ptr<uint8_t>(),
        token_ids.data_ptr<int32_t>(),
        f16_mut_ptr(out_f16),
        M,
        V,
        K,
        row_stride
    );
}

void dequant_q2_arm10_to_f16_op(
    torch::Tensor weights,
    torch::Tensor scales_f16,
    torch::Tensor out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    check_positive(row_count, "row_count");
    if (K % 4 != 0 || row_start < 0 || row_start + row_count > O) {
        throw std::invalid_argument("Invalid row slice or K for dequant_q2_arm10");
    }
    auto dev = out_f16.device();
    check_tensor(weights, "weights", torch::kUInt8, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);

    int64_t out_pad = align_up_i64(O, 32);
    if (weights.numel() < (out_pad / 32) * (K / 4) * 32 || scales_f16.numel() < out_pad || out_f16.numel() < row_count * K) {
        throw std::invalid_argument("dequant_q2_arm10 buffer too small");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_dequant_q2_arm10_to_f16(
        weights.data_ptr<uint8_t>(),
        f16_ptr(scales_f16),
        f16_mut_ptr(out_f16),
        row_start,
        row_count,
        K
    );
}

void dequant_q2_arm7_m8_to_f16_op(
    torch::Tensor weights,
    torch::Tensor polarity_i32,
    torch::Tensor scales_f16,
    torch::Tensor out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    check_positive(row_count, "row_count");
    if (K % 8 != 0 || row_start < 0 || row_start + row_count > O) {
        throw std::invalid_argument("Invalid row slice or K for dequant_q2_arm7_m8");
    }
    auto dev = out_f16.device();
    check_tensor(weights, "weights", torch::kUInt8, dev);
    check_tensor(polarity_i32, "polarity_i32", torch::kInt32, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);

    int64_t n_tiles = align_up_i64(O, 32) / 32;
    if (weights.numel() < n_tiles * (K / 4) * 32 || polarity_i32.numel() < n_tiles * (K / 8) || scales_f16.numel() < n_tiles * 32 || out_f16.numel() < row_count * K) {
        throw std::invalid_argument("dequant_q2_arm7_m8 buffer too small");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_dequant_q2_arm7_m8_to_f16(
        weights.data_ptr<uint8_t>(),
        reinterpret_cast<const uint32_t*>(polarity_i32.data_ptr<int32_t>()),
        f16_ptr(scales_f16),
        f16_mut_ptr(out_f16),
        row_start,
        row_count,
        K
    );
}

void dequant_q2_sparse_row_to_f16_op(
    torch::Tensor weights,
    torch::Tensor scales_f16,
    torch::Tensor out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t O,
    int64_t K,
    int64_t row_stride
) {
    check_positive(O, "O");
    check_positive(K, "K");
    check_positive(row_count, "row_count");
    if (K % 4 != 0 || row_start < 0 || row_start + row_count > O || row_stride < align_up_i64(K / 4, 4)) {
        throw std::invalid_argument("Invalid row slice, K, or row_stride for dequant_q2_sparse_row");
    }
    auto dev = out_f16.device();
    check_tensor(weights, "weights", torch::kUInt8, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);

    if (weights.numel() < O * row_stride || scales_f16.numel() < O || out_f16.numel() < row_count * K) {
        throw std::invalid_argument("dequant_q2_sparse_row buffer too small");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_dequant_q2_sparse_row_to_f16(
        weights.data_ptr<uint8_t>(),
        f16_ptr(scales_f16),
        f16_mut_ptr(out_f16),
        row_start,
        row_count,
        K,
        row_stride
    );
}

void gemv_q2_arm10_g256_f16_op(
    torch::Tensor weights,
    torch::Tensor scales_f16,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0) throw std::invalid_argument("Q2_ARM10_G256 requires K % 256 == 0");
    auto dev = x_f16.device();
    check_tensor(weights, "weights", torch::kUInt8, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    int64_t n_tiles = (O + 31) / 32;
    int64_t k_bytes = K / 4;
    int64_t n_groups = K / 256;
    if (weights.numel() < n_tiles * k_bytes * 32 || scales_f16.numel() < n_tiles * n_groups * 32 ||
        x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("gemv_q2_arm10_g256_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gemv_q2_arm10_g256_f16(
        weights.data_ptr<uint8_t>(), f16_ptr(scales_f16), f16_ptr(x_f16), f16_mut_ptr(out_f16), O, K
    );
}

void gemv_q2_arm7_m8_g256_f16_op(
    torch::Tensor weights,
    torch::Tensor polarity_i32,
    torch::Tensor scales_f16,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0) throw std::invalid_argument("Q2_ARM7_M8_G256 requires K % 256 == 0");
    auto dev = x_f16.device();
    check_tensor(weights, "weights", torch::kUInt8, dev);
    check_tensor(polarity_i32, "polarity_i32", torch::kInt32, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    int64_t n_tiles = (O + 31) / 32;
    int64_t k_bytes = K / 4;
    int64_t k_groups = K / 8;
    int64_t n_groups = K / 256;
    if (weights.numel() < n_tiles * k_bytes * 32 || polarity_i32.numel() < n_tiles * k_groups ||
        scales_f16.numel() < n_tiles * n_groups * 32 || x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("gemv_q2_arm7_m8_g256_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gemv_q2_arm7_m8_g256_f16(
        weights.data_ptr<uint8_t>(),
        reinterpret_cast<const uint32_t*>(polarity_i32.data_ptr<int32_t>()),
        f16_ptr(scales_f16), f16_ptr(x_f16), f16_mut_ptr(out_f16), O, K
    );
}

void fused_gemv_qkog_v_g256_f16_op(
    torch::Tensor qkog_w,
    torch::Tensor qkog_s,
    torch::Tensor v_w,
    torch::Tensor v_p,
    torch::Tensor v_s,
    torch::Tensor x_f16,
    torch::Tensor out_qkog,
    torch::Tensor out_v,
    int64_t O_qkog,
    int64_t O_v,
    int64_t K
) {
    check_positive(O_qkog, "O_qkog");
    check_positive(O_v, "O_v");
    check_positive(K, "K");
    if (K % 256 != 0) throw std::invalid_argument("fused_gemv_qkog_v_g256 requires K % 256 == 0");
    auto dev = x_f16.device();
    check_tensor(qkog_w, "qkog_w", torch::kUInt8, dev);
    check_tensor(qkog_s, "qkog_s", torch::kFloat16, dev);
    check_tensor(v_w, "v_w", torch::kUInt8, dev);
    check_tensor(v_p, "v_p", torch::kInt32, dev);
    check_tensor(v_s, "v_s", torch::kFloat16, dev);
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_qkog, "out_qkog", torch::kFloat16, dev);
    check_tensor(out_v, "out_v", torch::kFloat16, dev);
    int64_t n_tiles_q = (O_qkog + 31) / 32;
    int64_t n_tiles_v = (O_v + 31) / 32;
    int64_t k_bytes = K / 4;
    int64_t k_groups = K / 8;
    int64_t n_groups = K / 256;
    if (qkog_w.numel() < checked_mul_i64(checked_mul_i64(n_tiles_q, k_bytes, "qkog_w"), 32, "qkog_w") ||
        qkog_s.numel() < checked_mul_i64(checked_mul_i64(n_tiles_q, n_groups, "qkog_s"), 32, "qkog_s") ||
        v_w.numel() < checked_mul_i64(checked_mul_i64(n_tiles_v, k_bytes, "v_w"), 32, "v_w") ||
        v_p.numel() < checked_mul_i64(n_tiles_v, k_groups, "v_p") ||
        v_s.numel() < checked_mul_i64(checked_mul_i64(n_tiles_v, n_groups, "v_s"), 32, "v_s") ||
        x_f16.numel() < K || out_qkog.numel() < O_qkog || out_v.numel() < O_v) {
        throw std::invalid_argument("fused_gemv_qkog_v_g256_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_fused_gemv_qkog_v_g256_f16(
        qkog_w.data_ptr<uint8_t>(), f16_ptr(qkog_s),
        v_w.data_ptr<uint8_t>(), reinterpret_cast<const uint32_t*>(v_p.data_ptr<int32_t>()), f16_ptr(v_s),
        f16_ptr(x_f16), f16_mut_ptr(out_qkog), f16_mut_ptr(out_v), O_qkog, O_v, K
    );
}

void ffn_dense_swiglu_q2_g256_f16_op(
    torch::Tensor gate_w,
    torch::Tensor gate_s,
    torch::Tensor up_w,
    torch::Tensor up_s,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0) throw std::invalid_argument("ffn_dense_swiglu_q2_g256 requires K % 256 == 0");
    auto dev = x_f16.device();
    check_tensor(gate_w, "gate_w", torch::kUInt8, dev);
    check_tensor(gate_s, "gate_s", torch::kFloat16, dev);
    check_tensor(up_w, "up_w", torch::kUInt8, dev);
    check_tensor(up_s, "up_s", torch::kFloat16, dev);
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    int64_t n_tiles = (O + 31) / 32;
    int64_t k_bytes = K / 4;
    int64_t n_groups = K / 256;
    int64_t w_need = checked_mul_i64(checked_mul_i64(n_tiles, k_bytes, "swiglu_g256 w"), 32, "swiglu_g256 w");
    int64_t s_need = checked_mul_i64(checked_mul_i64(n_tiles, n_groups, "swiglu_g256 s"), 32, "swiglu_g256 s");
    if (gate_w.numel() < w_need || gate_s.numel() < s_need ||
        up_w.numel() < w_need || up_s.numel() < s_need ||
        x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("ffn_dense_swiglu_q2_g256_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_ffn_dense_swiglu_q2_g256_f16(
        gate_w.data_ptr<uint8_t>(), f16_ptr(gate_s),
        up_w.data_ptr<uint8_t>(), f16_ptr(up_s),
        f16_ptr(x_f16), f16_mut_ptr(out_f16), O, K
    );
}

void dequant_q2_arm10_g256_to_f16_op(
    torch::Tensor weights,
    torch::Tensor scales_f16,
    torch::Tensor out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0 || row_start < 0 || row_count <= 0 || row_start + row_count > O) {
        throw std::invalid_argument("Invalid dequant_q2_arm10_g256_to_f16 args");
    }
    auto dev = out_f16.device();
    check_tensor(weights, "weights", torch::kUInt8, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    int64_t n_tiles = (O + 31) / 32;
    int64_t k_bytes = K / 4;
    int64_t n_groups = K / 256;
    if (weights.numel() < checked_mul_i64(checked_mul_i64(n_tiles, k_bytes, "dq_arm10 w"), 32, "dq_arm10 w") ||
        scales_f16.numel() < checked_mul_i64(checked_mul_i64(n_tiles, n_groups, "dq_arm10 s"), 32, "dq_arm10 s") ||
        out_f16.numel() < checked_mul_i64(row_count, K, "dq_arm10 out")) {
        throw std::invalid_argument("dequant_q2_arm10_g256_to_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_dequant_q2_arm10_g256_to_f16(
        weights.data_ptr<uint8_t>(), f16_ptr(scales_f16), f16_mut_ptr(out_f16), row_start, row_count, K
    );
}

void dequant_q2_arm7_m8_g256_to_f16_op(
    torch::Tensor weights,
    torch::Tensor polarity_i32,
    torch::Tensor scales_f16,
    torch::Tensor out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0 || row_start < 0 || row_count <= 0 || row_start + row_count > O) {
        throw std::invalid_argument("Invalid dequant_q2_arm7_m8_g256_to_f16 args");
    }
    auto dev = out_f16.device();
    check_tensor(weights, "weights", torch::kUInt8, dev);
    check_tensor(polarity_i32, "polarity_i32", torch::kInt32, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    int64_t n_tiles = (O + 31) / 32;
    int64_t k_bytes = K / 4;
    int64_t k_groups = K / 8;
    int64_t n_groups = K / 256;
    if (weights.numel() < checked_mul_i64(checked_mul_i64(n_tiles, k_bytes, "dq_arm7 w"), 32, "dq_arm7 w") ||
        polarity_i32.numel() < checked_mul_i64(n_tiles, k_groups, "dq_arm7 p") ||
        scales_f16.numel() < checked_mul_i64(checked_mul_i64(n_tiles, n_groups, "dq_arm7 s"), 32, "dq_arm7 s") ||
        out_f16.numel() < checked_mul_i64(row_count, K, "dq_arm7 out")) {
        throw std::invalid_argument("dequant_q2_arm7_m8_g256_to_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_dequant_q2_arm7_m8_g256_to_f16(
        weights.data_ptr<uint8_t>(),
        reinterpret_cast<const uint32_t*>(polarity_i32.data_ptr<int32_t>()),
        f16_ptr(scales_f16), f16_mut_ptr(out_f16), row_start, row_count, K
    );
}

torch::Tensor repack_q2_u8_to_u32_prmt_op(
    torch::Tensor weights_u8,
    int64_t n_tiles,
    int64_t k_bytes
) {
    check_positive(n_tiles, "n_tiles");
    check_positive(k_bytes, "k_bytes");
    if ((k_bytes % 4) != 0) {
        throw std::invalid_argument("repack_q2_u8_to_u32_prmt requires k_bytes % 4 == 0");
    }
    auto dev = weights_u8.device();
    check_tensor(weights_u8, "weights_u8", torch::kUInt8, dev);
    int64_t need = checked_mul_i64(checked_mul_i64(n_tiles, k_bytes, "repack"), 32, "repack");
    if (weights_u8.numel() < need) {
        throw std::invalid_argument("repack_q2_u8_to_u32_prmt buffer too small");
    }
    c10::cuda::CUDAGuard guard(dev);
    auto opts = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    torch::Tensor out = torch::empty({n_tiles, k_bytes / 4, 32}, opts);
    ralph::launch_repack_q2_u8_to_u32_prmt(
        weights_u8.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>()),
        n_tiles,
        k_bytes
    );
    return out;
}

void gemv_q2_arm10_g256_prmt_f16_op(
    torch::Tensor weights_i32,
    torch::Tensor scales_f16,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K,
    std::optional<torch::Tensor> partial_f32,
    int64_t split_k,
    std::optional<torch::Tensor> xq_pre,
    std::optional<torch::Tensor> xs_pre
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0) throw std::invalid_argument("Q2_ARM10_G256 prmt requires K % 256 == 0");
    if (split_k < 1 || split_k > 8) throw std::invalid_argument("split_k must be in [1, 8]");
    auto dev = x_f16.device();
    check_tensor(weights_i32, "weights_i32", torch::kInt32, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    int64_t n_tiles = (O + 31) / 32;
    int64_t k_u32 = K / 16;
    int64_t n_groups = K / 256;
    if (weights_i32.numel() < n_tiles * k_u32 * 32 || scales_f16.numel() < n_tiles * n_groups * 32 ||
        x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("gemv_q2_arm10_g256_prmt_f16 buffer size mismatch");
    }
    int8_t* xq_ptr = nullptr;
    float* xs_ptr = nullptr;
    resolve_q8_pair(xq_pre, xs_pre, K, dev, "xq_pre", "xs_pre", &xq_ptr, &xs_ptr);
    float* partial_ptr = nullptr;
    if (split_k > 1) {
        if (!partial_f32.has_value()) {
            throw std::invalid_argument("partial_f32 required when split_k > 1");
        }
        check_tensor(*partial_f32, "partial_f32", torch::kFloat32, dev);
        if (partial_f32->numel() < checked_mul_i64(split_k, O, "prmt partial_f32")) {
            throw std::invalid_argument("partial_f32 buffer too small for split_k * O");
        }
        partial_ptr = partial_f32->data_ptr<float>();
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gemv_q2_arm10_g256_prmt_f16(
        reinterpret_cast<const uint32_t*>(weights_i32.data_ptr<int32_t>()),
        f16_ptr(scales_f16), f16_ptr(x_f16), xq_ptr, xs_ptr, f16_mut_ptr(out_f16),
        O, K, partial_ptr, split_k
    );
}

void gemv_q2_arm7_m8_g256_prmt_f16_op(
    torch::Tensor weights_i32,
    torch::Tensor polarity_i32,
    torch::Tensor scales_f16,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0) throw std::invalid_argument("Q2_ARM7_M8_G256 prmt requires K % 256 == 0");
    auto dev = x_f16.device();
    check_tensor(weights_i32, "weights_i32", torch::kInt32, dev);
    check_tensor(polarity_i32, "polarity_i32", torch::kInt32, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    int64_t n_tiles = (O + 31) / 32;
    int64_t k_u32 = K / 16;
    int64_t k_groups = K / 8;
    int64_t n_groups = K / 256;
    if (weights_i32.numel() < n_tiles * k_u32 * 32 || polarity_i32.numel() < n_tiles * k_groups ||
        scales_f16.numel() < n_tiles * n_groups * 32 || x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("gemv_q2_arm7_m8_g256_prmt_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gemv_q2_arm7_m8_g256_prmt_f16(
        reinterpret_cast<const uint32_t*>(weights_i32.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(polarity_i32.data_ptr<int32_t>()),
        f16_ptr(scales_f16), f16_ptr(x_f16), f16_mut_ptr(out_f16), O, K
    );
}

void fused_gemv_qkog_v_g256_prmt_f16_op(
    torch::Tensor qkog_w_i32,
    torch::Tensor qkog_s,
    torch::Tensor v_w_i32,
    torch::Tensor v_p,
    torch::Tensor v_s,
    torch::Tensor x_f16,
    torch::Tensor out_qkog,
    torch::Tensor out_v,
    int64_t O_qkog,
    int64_t O_v,
    int64_t K,
    std::optional<torch::Tensor> xq_pre,
    std::optional<torch::Tensor> xs_pre
) {
    check_positive(O_qkog, "O_qkog");
    check_positive(O_v, "O_v");
    check_positive(K, "K");
    if (K % 256 != 0) throw std::invalid_argument("fused_gemv_qkog_v_g256_prmt requires K % 256 == 0");
    auto dev = x_f16.device();
    check_tensor(qkog_w_i32, "qkog_w_i32", torch::kInt32, dev);
    check_tensor(qkog_s, "qkog_s", torch::kFloat16, dev);
    check_tensor(v_w_i32, "v_w_i32", torch::kInt32, dev);
    check_tensor(v_p, "v_p", torch::kInt32, dev);
    check_tensor(v_s, "v_s", torch::kFloat16, dev);
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_qkog, "out_qkog", torch::kFloat16, dev);
    check_tensor(out_v, "out_v", torch::kFloat16, dev);
    int64_t n_tiles_q = (O_qkog + 31) / 32;
    int64_t n_tiles_v = (O_v + 31) / 32;
    int64_t k_u32 = K / 16;
    int64_t k_groups = K / 8;
    int64_t n_groups = K / 256;
    if (qkog_w_i32.numel() < n_tiles_q * k_u32 * 32 || qkog_s.numel() < n_tiles_q * n_groups * 32 ||
        v_w_i32.numel() < n_tiles_v * k_u32 * 32 || v_p.numel() < n_tiles_v * k_groups ||
        v_s.numel() < n_tiles_v * n_groups * 32 || x_f16.numel() < K ||
        out_qkog.numel() < O_qkog || out_v.numel() < O_v) {
        throw std::invalid_argument("fused_gemv_qkog_v_g256_prmt_f16 buffer size mismatch");
    }
    int8_t* xq_ptr = nullptr;
    float* xs_ptr = nullptr;
    resolve_q8_pair(xq_pre, xs_pre, K, dev, "xq_pre", "xs_pre", &xq_ptr, &xs_ptr);
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_fused_gemv_qkog_v_g256_prmt_f16(
        reinterpret_cast<const uint32_t*>(qkog_w_i32.data_ptr<int32_t>()),
        f16_ptr(qkog_s),
        reinterpret_cast<const uint32_t*>(v_w_i32.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_p.data_ptr<int32_t>()),
        f16_ptr(v_s),
        f16_ptr(x_f16), xq_ptr, xs_ptr, f16_mut_ptr(out_qkog), f16_mut_ptr(out_v), O_qkog, O_v, K
    );
}

void ffn_dense_swiglu_q2_g256_prmt_f16_op(
    torch::Tensor gate_w_i32,
    torch::Tensor gate_s,
    torch::Tensor up_w_i32,
    torch::Tensor up_s,
    torch::Tensor x_f16,
    torch::Tensor out_f16,
    int64_t O,
    int64_t K,
    std::optional<torch::Tensor> xq_pre,
    std::optional<torch::Tensor> xs_pre
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0) throw std::invalid_argument("ffn_dense_swiglu_q2_g256_prmt requires K % 256 == 0");
    auto dev = x_f16.device();
    check_tensor(gate_w_i32, "gate_w_i32", torch::kInt32, dev);
    check_tensor(gate_s, "gate_s", torch::kFloat16, dev);
    check_tensor(up_w_i32, "up_w_i32", torch::kInt32, dev);
    check_tensor(up_s, "up_s", torch::kFloat16, dev);
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    int64_t n_tiles = (O + 31) / 32;
    int64_t k_u32 = K / 16;
    int64_t n_groups = K / 256;
    if (gate_w_i32.numel() < n_tiles * k_u32 * 32 || gate_s.numel() < n_tiles * n_groups * 32 ||
        up_w_i32.numel() < n_tiles * k_u32 * 32 || up_s.numel() < n_tiles * n_groups * 32 ||
        x_f16.numel() < K || out_f16.numel() < O) {
        throw std::invalid_argument("ffn_dense_swiglu_q2_g256_prmt_f16 buffer size mismatch");
    }
    int8_t* xq_ptr = nullptr;
    float* xs_ptr = nullptr;
    resolve_q8_pair(xq_pre, xs_pre, K, dev, "xq_pre", "xs_pre", &xq_ptr, &xs_ptr);
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_ffn_dense_swiglu_q2_g256_prmt_f16(
        reinterpret_cast<const uint32_t*>(gate_w_i32.data_ptr<int32_t>()),
        f16_ptr(gate_s),
        reinterpret_cast<const uint32_t*>(up_w_i32.data_ptr<int32_t>()),
        f16_ptr(up_s),
        f16_ptr(x_f16), xq_ptr, xs_ptr, f16_mut_ptr(out_f16), O, K
    );
}

void dequant_q2_arm10_g256_prmt_to_f16_op(
    torch::Tensor weights_i32,
    torch::Tensor scales_f16,
    torch::Tensor out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0 || row_start < 0 || row_count <= 0 || row_start + row_count > O) {
        throw std::invalid_argument("Invalid dequant_q2_arm10_g256_prmt_to_f16 args");
    }
    auto dev = out_f16.device();
    check_tensor(weights_i32, "weights_i32", torch::kInt32, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    check_ptr_align(out_f16.data_ptr(), 4u, "out_f16");
    int64_t n_tiles = (O + 31) / 32;
    if (weights_i32.numel() < n_tiles * (K / 16) * 32 || scales_f16.numel() < n_tiles * (K / 256) * 32 ||
        out_f16.numel() < checked_mul_i64(row_count, K, "dequant prmt out")) {
        throw std::invalid_argument("dequant_q2_arm10_g256_prmt_to_f16 buffer too small");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_dequant_q2_arm10_g256_prmt_to_f16(
        reinterpret_cast<const uint32_t*>(weights_i32.data_ptr<int32_t>()),
        f16_ptr(scales_f16), f16_mut_ptr(out_f16), row_start, row_count, K
    );
}

void dequant_q2_arm7_m8_g256_prmt_to_f16_op(
    torch::Tensor weights_i32,
    torch::Tensor polarity_i32,
    torch::Tensor scales_f16,
    torch::Tensor out_f16,
    int64_t row_start,
    int64_t row_count,
    int64_t O,
    int64_t K
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if (K % 256 != 0 || row_start < 0 || row_count <= 0 || row_start + row_count > O) {
        throw std::invalid_argument("Invalid dequant_q2_arm7_m8_g256_prmt_to_f16 args");
    }
    auto dev = out_f16.device();
    check_tensor(weights_i32, "weights_i32", torch::kInt32, dev);
    check_tensor(polarity_i32, "polarity_i32", torch::kInt32, dev);
    check_tensor(scales_f16, "scales_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    check_ptr_align(out_f16.data_ptr(), 4u, "out_f16");
    int64_t n_tiles = (O + 31) / 32;
    if (weights_i32.numel() < n_tiles * (K / 16) * 32 || polarity_i32.numel() < n_tiles * (K / 8) ||
        scales_f16.numel() < n_tiles * (K / 256) * 32 ||
        out_f16.numel() < checked_mul_i64(row_count, K, "dequant arm7 prmt out")) {
        throw std::invalid_argument("dequant_q2_arm7_m8_g256_prmt_to_f16 buffer too small");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_dequant_q2_arm7_m8_g256_prmt_to_f16(
        reinterpret_cast<const uint32_t*>(weights_i32.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(polarity_i32.data_ptr<int32_t>()),
        f16_ptr(scales_f16), f16_mut_ptr(out_f16), row_start, row_count, K
    );
}

#ifdef RALPH_HAS_OPS
void rmsnorm_fwht_rademacher_f16_op(
    torch::Tensor x_f16,
    std::optional<torch::Tensor> og_f16,
    std::optional<torch::Tensor> norm_w_f32,
    std::optional<torch::Tensor> rad_f32,
    torch::Tensor out_f16,
    bool apply_fwht,
    double eps,
    std::optional<torch::Tensor> out_xq,
    std::optional<torch::Tensor> out_xs
) {
    check_eps(eps);
    auto dev = x_f16.device();
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    if (x_f16.dim() < 1 || x_f16.dim() > 2) {
        throw std::invalid_argument("x_f16 must be 1D or 2D [M, D]");
    }
    int64_t D = x_f16.size(-1);
    int64_t M = x_f16.dim() == 1 ? 1 : x_f16.size(0);
    check_positive(M, "M");
    check_positive(D, "D");
    if (out_f16.numel() < M * D) {
        throw std::invalid_argument("out_f16 size mismatch");
    }
    const float* norm_ptr = nullptr;
    if (norm_w_f32.has_value()) {
        check_tensor(*norm_w_f32, "norm_w_f32", torch::kFloat32, dev);
        if (norm_w_f32->numel() != D) {
            throw std::invalid_argument("norm_w_f32 size mismatch");
        }
        norm_ptr = norm_w_f32->data_ptr<float>();
    }

    const __half* og_ptr = nullptr;
    if (og_f16.has_value()) {
        check_tensor(*og_f16, "og_f16", torch::kFloat16, dev);
        if (og_f16->numel() < M * D) {
            throw std::invalid_argument("og_f16 buffer too small");
        }
        og_ptr = f16_ptr(*og_f16);
    }

    const float* rad_ptr = nullptr;
    if (rad_f32.has_value()) {
        check_tensor(*rad_f32, "rad_f32", torch::kFloat32, dev);
        if (rad_f32->numel() != D) {
            throw std::invalid_argument("rad_f32 length != D");
        }
        rad_ptr = rad_f32->data_ptr<float>();
    }

    if (apply_fwht) {
        bool ok_pow2 = (D >= 8) && ((D & (D - 1)) == 0) && (D <= 4096);
        bool ok_p12 = (D == 768 || D == 1536 || D == 3072);
        bool ok_blk = (D % 256 == 0);
        if (!ok_pow2 && !ok_p12 && !ok_blk) {
            throw std::invalid_argument("Unsupported Full-Hadamard dimension D");
        }
    }

    int8_t* out_xq_ptr = nullptr;
    float* out_xs_ptr = nullptr;
    if (out_xq.has_value() || out_xs.has_value()) {
        if (M != 1) {
            throw std::invalid_argument("out_xq/out_xs in rmsnorm_fwht_rademacher_f16 require M == 1");
        }
        resolve_q8_pair(out_xq, out_xs, D, dev, "out_xq", "out_xs", &out_xq_ptr, &out_xs_ptr);
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_rmsnorm_fwht_rademacher_f16(
        f16_ptr(x_f16),
        og_ptr,
        norm_ptr,
        rad_ptr,
        f16_mut_ptr(out_f16),
        out_xq_ptr,
        out_xs_ptr,
        M,
        D,
        apply_fwht,
        static_cast<float>(eps)
    );
}

void canon_conv1d_step_f16_op(
    torch::Tensor x_f16,
    torch::Tensor w4_t_f32,
    torch::Tensor state_f16,
    torch::Tensor pos_dev,
    int64_t D
) {
    check_positive(D, "D");
    auto dev = x_f16.device();
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(w4_t_f32, "w4_t_f32", torch::kFloat32, dev);
    check_tensor(state_f16, "state_f16", torch::kFloat16, dev);
    check_tensor(pos_dev, "pos_dev", torch::kInt32, dev);
    if (x_f16.numel() < D || w4_t_f32.numel() != 4 * D || state_f16.numel() != 3 * D || pos_dev.numel() < 1) {
        throw std::invalid_argument("canon_conv1d_step_f16 dimension mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_canon_conv1d_step_f16(
        f16_mut_ptr(x_f16),
        w4_t_f32.data_ptr<float>(),
        f16_mut_ptr(state_f16),
        pos_dev.data_ptr<int32_t>(),
        D
    );
}

void canon_conv1d_prefill_f16_op(
    torch::Tensor x_f16,
    torch::Tensor w4_t_f32,
    torch::Tensor state_f16,
    int64_t base_pos,
    int64_t M,
    int64_t D
) {
    check_positive(M, "M");
    check_positive(D, "D");
    if (base_pos < 0) {
        throw std::invalid_argument("base_pos must be >= 0");
    }
    auto dev = x_f16.device();
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(w4_t_f32, "w4_t_f32", torch::kFloat32, dev);
    check_tensor(state_f16, "state_f16", torch::kFloat16, dev);
    if (x_f16.numel() < M * D || w4_t_f32.numel() != 4 * D || state_f16.numel() != 3 * D) {
        throw std::invalid_argument("canon_conv1d_prefill_f16 dimension mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_canon_conv1d_prefill_f16(
        f16_mut_ptr(x_f16),
        w4_t_f32.data_ptr<float>(),
        f16_mut_ptr(state_f16),
        base_pos,
        M,
        D
    );
}

void rope_qknorm_skipv1_kv_write_f16_op(
    torch::Tensor qkog_f16,
    torch::Tensor v_in_f16,
    torch::Tensor v0_f16,
    std::optional<torch::Tensor> q_norm_f32,
    std::optional<torch::Tensor> k_norm_f32,
    std::optional<torch::Tensor> v_res_logit_f32,
    torch::Tensor rope_cos_f32,
    torch::Tensor rope_sin_f32,
    torch::Tensor q_out_f16,
    torch::Tensor k_cache_f16,
    torch::Tensor v_cache_f16,
    torch::Tensor pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    bool is_global,
    bool use_value_residual,
    int64_t layer_idx,
    double eps,
    std::optional<torch::Tensor> canon_bq_w4,
    std::optional<torch::Tensor> canon_bq_state,
    std::optional<torch::Tensor> canon_bk_w4,
    std::optional<torch::Tensor> canon_bk_state,
    std::optional<torch::Tensor> canon_bv_w4,
    std::optional<torch::Tensor> canon_bv_state,
    std::optional<bool> apply_rope_opt
) {
    check_positive(nq, "nq");
    check_positive(nkv, "nkv");
    check_positive(hd, "hd");
    check_positive(kv_cap, "kv_cap");
    check_eps(eps);
    bool apply_rope = apply_rope_opt.has_value() ? *apply_rope_opt : (!is_global);
    if (hd > 256 || (hd % 2) != 0 || (nq % nkv) != 0) {
        throw std::invalid_argument("Invalid attention head geometry (hd must be even <= 256)");
    }
    if (use_value_residual && layer_idx < 0) {
        throw std::invalid_argument("layer_idx must be >= 0 when use_value_residual is true");
    }
    int64_t Q = nq * hd;
    int64_t KV = nkv * hd;
    int64_t half = hd / 2;
    auto dev = qkog_f16.device();
    check_tensor(qkog_f16, "qkog_f16", torch::kFloat16, dev);
    check_tensor(v_in_f16, "v_in_f16", torch::kFloat16, dev);
    check_tensor(v0_f16, "v0_f16", torch::kFloat16, dev);
    check_tensor(rope_cos_f32, "rope_cos_f32", torch::kFloat32, dev);
    check_tensor(rope_sin_f32, "rope_sin_f32", torch::kFloat32, dev);
    check_tensor(q_out_f16, "q_out_f16", torch::kFloat16, dev);
    check_tensor(k_cache_f16, "k_cache_f16", torch::kFloat16, dev);
    check_tensor(v_cache_f16, "v_cache_f16", torch::kFloat16, dev);
    check_tensor(pos_dev, "pos_dev", torch::kInt32, dev);

    const float* qn_ptr = nullptr;
    const float* kn_ptr = nullptr;
    if (q_norm_f32.has_value()) {
        check_tensor(*q_norm_f32, "q_norm_f32", torch::kFloat32, dev);
        if (q_norm_f32->numel() != hd) throw std::invalid_argument("q_norm_f32 numel != hd");
        qn_ptr = q_norm_f32->data_ptr<float>();
    }
    if (k_norm_f32.has_value()) {
        check_tensor(*k_norm_f32, "k_norm_f32", torch::kFloat32, dev);
        if (k_norm_f32->numel() != hd) throw std::invalid_argument("k_norm_f32 numel != hd");
        kn_ptr = k_norm_f32->data_ptr<float>();
    }

    int64_t kv_need = checked_mul_i64(nkv, checked_mul_i64(kv_cap, hd, "kv_cap*hd"), "nkv*kv_cap*hd");
    if (qkog_f16.numel() < Q + KV || v_in_f16.numel() < KV || v0_f16.numel() < KV ||
        q_out_f16.numel() < Q || k_cache_f16.numel() < kv_need || v_cache_f16.numel() < kv_need ||
        pos_dev.numel() < 1) {
        throw std::invalid_argument("rope_qknorm_skipv1_kv_write_f16 buffer size mismatch");
    }
    int64_t rope_max_pos = 0;
    if (apply_rope) {
        int64_t min_rc = std::min(rope_cos_f32.numel(), rope_sin_f32.numel());
        rope_max_pos = min_rc / half;
        if (rope_max_pos < 1) {
            throw std::invalid_argument("rope_cos_f32 / rope_sin_f32 too small");
        }
    }
    const float* vr_ptr = nullptr;
    if (use_value_residual && layer_idx > 0) {
        if (!v_res_logit_f32.has_value()) {
            throw std::invalid_argument("v_res_logit_f32 required for layer_idx > 0");
        }
        check_tensor(*v_res_logit_f32, "v_res_logit_f32", torch::kFloat32, dev);
        if (v_res_logit_f32->numel() != nkv) {
            throw std::invalid_argument("v_res_logit_f32 numel != nkv");
        }
        vr_ptr = v_res_logit_f32->data_ptr<float>();
    }

    auto check_canon_pair = [&](
        const std::optional<torch::Tensor>& w4,
        std::optional<torch::Tensor>& st,
        int64_t dim,
        const char* name,
        const float*& out_w4,
        __half*& out_st
    ) {
        if (w4.has_value() != st.has_value()) {
            throw std::invalid_argument(std::string(name) + " weight and state must both be present or None");
        }
        if (w4.has_value()) {
            check_tensor(*w4, name, torch::kFloat32, dev);
            check_tensor(*st, name, torch::kFloat16, dev);
            if (w4->numel() != 4 * dim || st->numel() != 3 * dim) {
                throw std::invalid_argument(std::string(name) + " dimension mismatch");
            }
            out_w4 = w4->data_ptr<float>();
            out_st = f16_mut_ptr(*st);
        } else {
            out_w4 = nullptr;
            out_st = nullptr;
        }
    };
    const float *cbq_w = nullptr, *cbk_w = nullptr, *cbv_w = nullptr;
    __half *cbq_s = nullptr, *cbk_s = nullptr, *cbv_s = nullptr;
    check_canon_pair(canon_bq_w4, canon_bq_state, Q, "canon_bq", cbq_w, cbq_s);
    check_canon_pair(canon_bk_w4, canon_bk_state, KV, "canon_bk", cbk_w, cbk_s);
    check_canon_pair(canon_bv_w4, canon_bv_state, KV, "canon_bv", cbv_w, cbv_s);

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_rope_qknorm_skipv1_kv_write_f16(
        f16_ptr(qkog_f16),
        f16_ptr(v_in_f16),
        f16_mut_ptr(v0_f16),
        qn_ptr,
        kn_ptr,
        vr_ptr,
        rope_cos_f32.data_ptr<float>(),
        rope_sin_f32.data_ptr<float>(),
        cbq_w,
        cbq_s,
        cbk_w,
        cbk_s,
        cbv_w,
        cbv_s,
        f16_mut_ptr(q_out_f16),
        f16_mut_ptr(k_cache_f16),
        f16_mut_ptr(v_cache_f16),
        pos_dev.data_ptr<int32_t>(),
        nq,
        nkv,
        hd,
        kv_cap,
        rope_max_pos,
        is_global,
        apply_rope,
        use_value_residual,
        layer_idx,
        static_cast<float>(eps)
    );
}

void fused_pre_proj_decode_f16_op(
    std::optional<torch::Tensor> delta_f16,
    std::optional<torch::Tensor> prev_h_f16,
    torch::Tensor blocks_flat_f16,
    torch::Tensor block_inv_rms_f32,
    torch::Tensor partial_f16,
    std::optional<torch::Tensor> q_eff_f32,
    std::optional<torch::Tensor> canon_w4_t_f32,
    std::optional<torch::Tensor> canon_state_f16,
    torch::Tensor pos_dev,
    torch::Tensor norm_w_f32,
    std::optional<torch::Tensor> rad_f32,
    std::optional<torch::Tensor> h_save_out_f16,
    torch::Tensor out_xn_f16,
    int64_t H,
    int64_t n_blocks_done,
    int64_t max_blocks,
    int64_t commit_block_idx,
    bool overwrite_partial,
    bool use_partial_in_ar,
    bool read_blocks0_no_ar,
    bool apply_fwht,
    double eps,
    double delta_scale,
    std::optional<torch::Tensor> out_xq,
    std::optional<torch::Tensor> out_xs
) {
    check_positive(H, "H");
    check_positive(max_blocks, "max_blocks");
    check_eps(eps);
    if (!std::isfinite(delta_scale)) {
        throw std::invalid_argument("delta_scale must be finite");
    }
    if (H > 4096 || max_blocks > 64 || n_blocks_done < 1 || n_blocks_done > max_blocks ||
        commit_block_idx < -1 || commit_block_idx >= max_blocks) {
        throw std::invalid_argument("Invalid fused_pre_proj_decode_f16 arguments");
    }
    if (apply_fwht) {
        bool ok_pow2 = (H >= 8) && ((H & (H - 1)) == 0) && (H <= 4096);
        bool ok_p12 = (H == 768 || H == 1536 || H == 3072);
        bool ok_blk = (H % 1024 == 0) || (H % 256 == 0);
        if (!ok_pow2 && !ok_p12 && !ok_blk) {
            throw std::invalid_argument("Unsupported Full-Hadamard dimension H");
        }
    }
    int64_t m_total = n_blocks_done + (use_partial_in_ar ? 1 : 0);
    if (m_total > 64) {
        throw std::invalid_argument("m_total > 64 in fused_pre_proj_decode_f16");
    }
    auto dev = out_xn_f16.device();
    check_tensor(blocks_flat_f16, "blocks_flat_f16", torch::kFloat16, dev);
    check_tensor(block_inv_rms_f32, "block_inv_rms_f32", torch::kFloat32, dev);
    check_tensor(partial_f16, "partial_f16", torch::kFloat16, dev);
    check_tensor(pos_dev, "pos_dev", torch::kInt32, dev);
    check_tensor(norm_w_f32, "norm_w_f32", torch::kFloat32, dev);
    check_tensor(out_xn_f16, "out_xn_f16", torch::kFloat16, dev);

    if (blocks_flat_f16.numel() < max_blocks * H || block_inv_rms_f32.numel() < max_blocks ||
        partial_f16.numel() < H || pos_dev.numel() < 1 || norm_w_f32.numel() != H ||
        out_xn_f16.numel() < H) {
        throw std::invalid_argument("fused_pre_proj_decode_f16 buffer size mismatch");
    }

    const __half* delta_ptr = nullptr;
    if (delta_f16.has_value()) {
        check_tensor(*delta_f16, "delta_f16", torch::kFloat16, dev);
        if (delta_f16->numel() < H) {
            throw std::invalid_argument("delta_f16 too small");
        }
        delta_ptr = f16_ptr(*delta_f16);
    }

    const float* q_eff_ptr = nullptr;
    if (q_eff_f32.has_value()) {
        check_tensor(*q_eff_f32, "q_eff_f32", torch::kFloat32, dev);
        if (q_eff_f32->numel() != H) {
            throw std::invalid_argument("q_eff_f32 numel != H");
        }
        q_eff_ptr = q_eff_f32->data_ptr<float>();
    }

    const __half* prev_h_ptr = nullptr;
    if (delta_ptr != nullptr && q_eff_ptr == nullptr) {
        if (!prev_h_f16.has_value()) {
            throw std::invalid_argument("prev_h_f16 required when delta_f16 set and q_eff_f32 is None");
        }
        check_tensor(*prev_h_f16, "prev_h_f16", torch::kFloat16, dev);
        if (prev_h_f16->numel() < H) {
            throw std::invalid_argument("prev_h_f16 too small");
        }
        prev_h_ptr = f16_ptr(*prev_h_f16);
    }

    if (canon_w4_t_f32.has_value() != canon_state_f16.has_value()) {
        throw std::invalid_argument("canon_w4_t_f32 and canon_state_f16 must both be set or None");
    }
    const float* canon_w_ptr = nullptr;
    __half* canon_s_ptr = nullptr;
    if (canon_w4_t_f32.has_value()) {
        check_tensor(*canon_w4_t_f32, "canon_w4_t_f32", torch::kFloat32, dev);
        check_tensor(*canon_state_f16, "canon_state_f16", torch::kFloat16, dev);
        if (canon_w4_t_f32->numel() != 4 * H || canon_state_f16->numel() != 3 * H) {
            throw std::invalid_argument("canon_w4_t_f32 / canon_state_f16 dimension mismatch");
        }
        canon_w_ptr = canon_w4_t_f32->data_ptr<float>();
        canon_s_ptr = f16_mut_ptr(*canon_state_f16);
    }

    const float* rad_ptr = nullptr;
    if (rad_f32.has_value()) {
        check_tensor(*rad_f32, "rad_f32", torch::kFloat32, dev);
        if (rad_f32->numel() != H) {
            throw std::invalid_argument("rad_f32 numel != H");
        }
        rad_ptr = rad_f32->data_ptr<float>();
    }

    __half* h_save_ptr = nullptr;
    if (h_save_out_f16.has_value()) {
        check_tensor(*h_save_out_f16, "h_save_out_f16", torch::kFloat16, dev);
        if (h_save_out_f16->numel() < H) {
            throw std::invalid_argument("h_save_out_f16 too small");
        }
        h_save_ptr = f16_mut_ptr(*h_save_out_f16);
    }

    int8_t* out_xq_ptr = nullptr;
    float* out_xs_ptr = nullptr;
    resolve_q8_pair(out_xq, out_xs, H, dev, "out_xq", "out_xs", &out_xq_ptr, &out_xs_ptr);

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_fused_pre_proj_decode_f16(
        delta_ptr,
        prev_h_ptr,
        f16_mut_ptr(blocks_flat_f16),
        block_inv_rms_f32.data_ptr<float>(),
        f16_mut_ptr(partial_f16),
        q_eff_ptr,
        canon_w_ptr,
        canon_s_ptr,
        pos_dev.data_ptr<int32_t>(),
        norm_w_f32.data_ptr<float>(),
        rad_ptr,
        h_save_ptr,
        f16_mut_ptr(out_xn_f16),
        out_xq_ptr,
        out_xs_ptr,
        H,
        n_blocks_done,
        commit_block_idx,
        overwrite_partial,
        use_partial_in_ar,
        read_blocks0_no_ar,
        apply_fwht,
        static_cast<float>(eps),
        static_cast<float>(delta_scale)
    );
}

void rope_qknorm_skipv1_prefill_f16_op(
    torch::Tensor qkog_f16,
    torch::Tensor v_in_f16,
    torch::Tensor v0_f16,
    std::optional<torch::Tensor> q_norm_f32,
    std::optional<torch::Tensor> k_norm_f32,
    std::optional<torch::Tensor> v_res_logit_f32,
    torch::Tensor rope_cos_f32,
    torch::Tensor rope_sin_f32,
    torch::Tensor q_out_f16,
    torch::Tensor k_out_f16,
    torch::Tensor v_out_f16,
    int64_t base_pos,
    int64_t M,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    bool is_global,
    bool use_value_residual,
    int64_t layer_idx,
    double eps,
    std::optional<bool> apply_rope_opt
) {
    check_positive(M, "M");
    check_positive(nq, "nq");
    check_positive(nkv, "nkv");
    check_positive(hd, "hd");
    check_eps(eps);
    bool apply_rope = apply_rope_opt.has_value() ? *apply_rope_opt : (!is_global);
    if (M > 65535 || base_pos < 0 || hd > 256 || (hd % 2) != 0 || (nq % nkv) != 0) {
        throw std::invalid_argument("Invalid prefill QKNorm/RoPE parameters (hd must be even <= 256, M <= 65535)");
    }
    if (use_value_residual && layer_idx < 0) {
        throw std::invalid_argument("layer_idx must be >= 0 when use_value_residual is true");
    }
    int64_t Q = nq * hd;
    int64_t KV = nkv * hd;
    int64_t half = hd / 2;
    int64_t qkog_stride = qkog_f16.dim() == 2 ? qkog_f16.size(1) : (Q + KV);
    auto dev = qkog_f16.device();
    check_tensor(qkog_f16, "qkog_f16", torch::kFloat16, dev);
    check_tensor(v_in_f16, "v_in_f16", torch::kFloat16, dev);
    check_tensor(v0_f16, "v0_f16", torch::kFloat16, dev);
    check_tensor(rope_cos_f32, "rope_cos_f32", torch::kFloat32, dev);
    check_tensor(rope_sin_f32, "rope_sin_f32", torch::kFloat32, dev);
    check_tensor(q_out_f16, "q_out_f16", torch::kFloat16, dev);
    check_tensor(k_out_f16, "k_out_f16", torch::kFloat16, dev);
    check_tensor(v_out_f16, "v_out_f16", torch::kFloat16, dev);

    const float* qn_ptr = nullptr;
    const float* kn_ptr = nullptr;
    if (q_norm_f32.has_value()) {
        check_tensor(*q_norm_f32, "q_norm_f32", torch::kFloat32, dev);
        if (q_norm_f32->numel() != hd) throw std::invalid_argument("q_norm_f32 numel != hd");
        qn_ptr = q_norm_f32->data_ptr<float>();
    }
    if (k_norm_f32.has_value()) {
        check_tensor(*k_norm_f32, "k_norm_f32", torch::kFloat32, dev);
        if (k_norm_f32->numel() != hd) throw std::invalid_argument("k_norm_f32 numel != hd");
        kn_ptr = k_norm_f32->data_ptr<float>();
    }

    if (qkog_stride < Q + KV || qkog_f16.numel() < checked_mul_i64(M, qkog_stride, "prefill qkog") ||
        v_in_f16.numel() < checked_mul_i64(M, KV, "prefill vin") ||
        v0_f16.numel() < checked_mul_i64(M, KV, "prefill v0") ||
        q_out_f16.numel() < checked_mul_i64(M, Q, "prefill qout") ||
        k_out_f16.numel() < checked_mul_i64(M, KV, "prefill kout") ||
        v_out_f16.numel() < checked_mul_i64(M, KV, "prefill vout")) {
        throw std::invalid_argument("rope_qknorm_skipv1_prefill_f16 buffer size mismatch");
    }
    if (apply_rope) {
        int64_t end_pos = checked_add_i64(base_pos, M, "prefill base_pos+M");
        int64_t rope_need = checked_mul_i64(end_pos, half, "prefill rope_need");
        if (rope_cos_f32.numel() < rope_need || rope_sin_f32.numel() < rope_need) {
            throw std::invalid_argument("rope_cos_f32 / rope_sin_f32 buffer too small for prefill range");
        }
    }
    const float* vr_ptr = nullptr;
    if (use_value_residual && layer_idx > 0) {
        if (!v_res_logit_f32.has_value()) {
            throw std::invalid_argument("v_res_logit_f32 required for layer_idx > 0");
        }
        check_tensor(*v_res_logit_f32, "v_res_logit_f32", torch::kFloat32, dev);
        if (v_res_logit_f32->numel() != nkv) {
            throw std::invalid_argument("v_res_logit_f32 numel != nkv");
        }
        vr_ptr = v_res_logit_f32->data_ptr<float>();
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_rope_qknorm_skipv1_prefill_f16(
        f16_ptr(qkog_f16),
        f16_ptr(v_in_f16),
        f16_mut_ptr(v0_f16),
        qn_ptr,
        kn_ptr,
        vr_ptr,
        rope_cos_f32.data_ptr<float>(),
        rope_sin_f32.data_ptr<float>(),
        f16_mut_ptr(q_out_f16),
        f16_mut_ptr(k_out_f16),
        f16_mut_ptr(v_out_f16),
        qkog_stride,
        base_pos,
        M,
        nq,
        nkv,
        hd,
        is_global,
        apply_rope,
        use_value_residual,
        layer_idx,
        static_cast<float>(eps)
    );
}

void commit_block_f16_op(
    torch::Tensor src_f16,
    torch::Tensor blocks_flat_f16,
    torch::Tensor block_inv_rms_f32,
    int64_t M,
    int64_t H,
    int64_t block_idx,
    int64_t max_blocks,
    double eps
) {
    check_positive(M, "M");
    check_positive(H, "H");
    check_eps(eps);
    if (block_idx < 0 || block_idx >= max_blocks || max_blocks > 64) {
        throw std::invalid_argument("Invalid block_idx/max_blocks");
    }
    auto dev = src_f16.device();
    check_tensor(src_f16, "src_f16", torch::kFloat16, dev);
    check_tensor(blocks_flat_f16, "blocks_flat_f16", torch::kFloat16, dev);
    check_tensor(block_inv_rms_f32, "block_inv_rms_f32", torch::kFloat32, dev);
    int64_t mh = checked_mul_i64(M, H, "commit M*H");
    int64_t mb = checked_mul_i64(M, max_blocks, "commit M*max_blocks");
    if (src_f16.numel() < mh || blocks_flat_f16.numel() < checked_mul_i64(mb, H, "commit M*max_blocks*H") ||
        block_inv_rms_f32.numel() < mb) {
        throw std::invalid_argument("commit_block_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_commit_block_f16(
        f16_ptr(src_f16),
        f16_mut_ptr(blocks_flat_f16),
        block_inv_rms_f32.data_ptr<float>(),
        M,
        H,
        block_idx,
        max_blocks,
        static_cast<float>(eps)
    );
}

void block_attnres_f16_op(
    torch::Tensor blocks_flat_f16,
    torch::Tensor block_inv_rms_f32,
    std::optional<torch::Tensor> partial_f16,
    torch::Tensor q_eff_f32,
    torch::Tensor out_f16,
    int64_t M,
    int64_t H,
    int64_t n_blocks_done,
    int64_t max_blocks,
    double eps
) {
    check_positive(M, "M");
    check_positive(H, "H");
    check_positive(n_blocks_done, "n_blocks_done");
    check_eps(eps);
    int64_t m_total = n_blocks_done + (partial_f16.has_value() ? 1 : 0);
    if (n_blocks_done > max_blocks || m_total > 64 || max_blocks > 64) {
        throw std::invalid_argument("Invalid AttnRes block count");
    }
    auto dev = out_f16.device();
    check_tensor(blocks_flat_f16, "blocks_flat_f16", torch::kFloat16, dev);
    check_tensor(block_inv_rms_f32, "block_inv_rms_f32", torch::kFloat32, dev);
    check_tensor(q_eff_f32, "q_eff_f32", torch::kFloat32, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    int64_t mh = checked_mul_i64(M, H, "attnres M*H");
    int64_t mb = checked_mul_i64(M, max_blocks, "attnres M*max_blocks");
    if (blocks_flat_f16.numel() < checked_mul_i64(mb, H, "attnres blocks") ||
        block_inv_rms_f32.numel() < mb ||
        q_eff_f32.numel() != H || out_f16.numel() < mh) {
        throw std::invalid_argument("block_attnres_f16 buffer size mismatch");
    }
    const __half* part_ptr = nullptr;
    if (partial_f16.has_value()) {
        check_tensor(*partial_f16, "partial_f16", torch::kFloat16, dev);
        if (partial_f16->numel() < M * H) {
            throw std::invalid_argument("partial_f16 buffer too small");
        }
        part_ptr = f16_ptr(*partial_f16);
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_block_attnres_f16(
        f16_ptr(blocks_flat_f16),
        block_inv_rms_f32.data_ptr<float>(),
        part_ptr,
        q_eff_f32.data_ptr<float>(),
        f16_mut_ptr(out_f16),
        M,
        H,
        n_blocks_done,
        max_blocks,
        static_cast<float>(eps)
    );
}

void residual_add_f16_op(torch::Tensor dst_f16, torch::Tensor a_f16, torch::Tensor b_f16, int64_t n_elems) {
    check_positive(n_elems, "n_elems");
    auto dev = dst_f16.device();
    check_tensor(dst_f16, "dst_f16", torch::kFloat16, dev);
    check_tensor(a_f16, "a_f16", torch::kFloat16, dev);
    check_tensor(b_f16, "b_f16", torch::kFloat16, dev);
    if (dst_f16.numel() < n_elems || a_f16.numel() < n_elems || b_f16.numel() < n_elems) {
        throw std::invalid_argument("residual_add_f16 buffer too small");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_residual_add_f16(f16_mut_ptr(dst_f16), f16_ptr(a_f16), f16_ptr(b_f16), n_elems);
}

void gqa_decode_flash_fp16_kv_f16_op(
    torch::Tensor q_f16,
    torch::Tensor k_cache_f16,
    torch::Tensor v_cache_f16,
    torch::Tensor partial_m,
    torch::Tensor partial_l,
    torch::Tensor partial_o,
    torch::Tensor out_f16,
    torch::Tensor pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t num_splits,
    bool is_global,
    double attn_scale
) {
    check_positive(nq, "nq");
    check_positive(nkv, "nkv");
    check_positive(hd, "hd");
    check_positive(kv_cap, "kv_cap");
    check_positive(num_splits, "num_splits");
    if ((nq % nkv) != 0 || hd > 256 || num_splits > 65535) {
        throw std::invalid_argument("nq must be divisible by nkv, hd <= 256, num_splits <= 65535");
    }
    if (!std::isfinite(attn_scale) || attn_scale < 0.0) {
        throw std::invalid_argument("attn_scale must be finite and >= 0");
    }
    auto dev = q_f16.device();
    check_tensor(q_f16, "q_f16", torch::kFloat16, dev);
    check_tensor(k_cache_f16, "k_cache_f16", torch::kFloat16, dev);
    check_tensor(v_cache_f16, "v_cache_f16", torch::kFloat16, dev);
    check_tensor(partial_m, "partial_m", torch::kFloat32, dev);
    check_tensor(partial_l, "partial_l", torch::kFloat32, dev);
    check_tensor(partial_o, "partial_o", torch::kFloat32, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    check_tensor(pos_dev, "pos_dev", torch::kInt32, dev);

    int64_t kv_need = checked_mul_i64(nkv, checked_mul_i64(kv_cap, hd, "gqa kv_cap*hd"), "gqa kv");
    int64_t ns_need = checked_mul_i64(nq, num_splits, "gqa nq*num_splits");
    int64_t po_need = checked_mul_i64(ns_need, hd, "gqa partial_o");
    if (q_f16.numel() < checked_mul_i64(nq, hd, "gqa q") || out_f16.numel() < nq * hd ||
        k_cache_f16.numel() < kv_need || v_cache_f16.numel() < kv_need ||
        partial_m.numel() < ns_need || partial_l.numel() < ns_need ||
        partial_o.numel() < po_need || pos_dev.numel() < 1) {
        throw std::invalid_argument("gqa_decode_flash_fp16_kv_f16 buffer size mismatch");
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gqa_decode_flash_fp16_kv_f16(
        f16_ptr(q_f16),
        f16_ptr(k_cache_f16),
        f16_ptr(v_cache_f16),
        partial_m.data_ptr<float>(),
        partial_l.data_ptr<float>(),
        partial_o.data_ptr<float>(),
        f16_mut_ptr(out_f16),
        pos_dev.data_ptr<int32_t>(),
        nq,
        nkv,
        hd,
        kv_cap,
        num_splits,
        is_global,
        static_cast<float>(attn_scale)
    );
}

void rope_qknorm_skipv1_kv_write_q8_f16_op(
    torch::Tensor qkog_f16,
    torch::Tensor v_in_f16,
    torch::Tensor v0_f16,
    std::optional<torch::Tensor> q_norm_f32,
    std::optional<torch::Tensor> k_norm_f32,
    std::optional<torch::Tensor> v_res_logit_f32,
    torch::Tensor rope_cos_f32,
    torch::Tensor rope_sin_f32,
    torch::Tensor q_out_f16,
    torch::Tensor k_cache_i8,
    torch::Tensor v_cache_i8,
    torch::Tensor k_scales_f16,
    torch::Tensor v_scales_f16,
    torch::Tensor pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    bool is_global,
    bool use_value_residual,
    int64_t layer_idx,
    double eps,
    std::optional<torch::Tensor> canon_bq_w4,
    std::optional<torch::Tensor> canon_bq_state,
    std::optional<torch::Tensor> canon_bk_w4,
    std::optional<torch::Tensor> canon_bk_state,
    std::optional<torch::Tensor> canon_bv_w4,
    std::optional<torch::Tensor> canon_bv_state,
    std::optional<bool> apply_rope
) {
    check_positive(nq, "nq");
    check_positive(nkv, "nkv");
    check_positive(hd, "hd");
    check_positive(kv_cap, "kv_cap");
    if ((hd & 1) != 0 || hd > 256 || (nq % nkv) != 0 || layer_idx < 0) {
        throw std::invalid_argument("Invalid Q8 KV write head dims");
    }
    if (!std::isfinite(eps) || eps <= 0.0) {
        throw std::invalid_argument("eps must be finite and > 0");
    }
    auto dev = qkog_f16.device();
    check_tensor(qkog_f16, "qkog_f16", torch::kFloat16, dev);
    check_tensor(v_in_f16, "v_in_f16", torch::kFloat16, dev);
    check_tensor(v0_f16, "v0_f16", torch::kFloat16, dev);
    check_tensor(rope_cos_f32, "rope_cos_f32", torch::kFloat32, dev);
    check_tensor(rope_sin_f32, "rope_sin_f32", torch::kFloat32, dev);
    check_tensor(q_out_f16, "q_out_f16", torch::kFloat16, dev);
    check_tensor(k_cache_i8, "k_cache_i8", torch::kInt8, dev);
    check_tensor(v_cache_i8, "v_cache_i8", torch::kInt8, dev);
    check_tensor(k_scales_f16, "k_scales_f16", torch::kFloat16, dev);
    check_tensor(v_scales_f16, "v_scales_f16", torch::kFloat16, dev);
    check_tensor(pos_dev, "pos_dev", torch::kInt32, dev);

    int64_t Q = checked_mul_i64(nq, hd, "Q");
    int64_t KV = checked_mul_i64(nkv, hd, "KV");
    int64_t kv_need = checked_mul_i64(nkv, checked_mul_i64(kv_cap, hd, "kv_cap*hd"), "kv_need");
    int64_t sc_need = checked_mul_i64(nkv, kv_cap, "sc_need");
    if (qkog_f16.numel() < Q + KV || v_in_f16.numel() < KV || q_out_f16.numel() < Q ||
        k_cache_i8.numel() < kv_need || v_cache_i8.numel() < kv_need ||
        k_scales_f16.numel() < sc_need || v_scales_f16.numel() < sc_need || pos_dev.numel() < 1) {
        throw std::invalid_argument("rope_qknorm_skipv1_kv_write_q8_f16 buffer size mismatch");
    }
    const float* qn_p = nullptr;
    const float* kn_p = nullptr;
    if (q_norm_f32.has_value()) {
        check_tensor(*q_norm_f32, "q_norm_f32", torch::kFloat32, dev);
        if (q_norm_f32->numel() < hd) throw std::invalid_argument("q_norm_f32 too small");
        qn_p = q_norm_f32->data_ptr<float>();
    }
    if (k_norm_f32.has_value()) {
        check_tensor(*k_norm_f32, "k_norm_f32", torch::kFloat32, dev);
        if (k_norm_f32->numel() < hd) throw std::invalid_argument("k_norm_f32 too small");
        kn_p = k_norm_f32->data_ptr<float>();
    }
    const float* vr_p = nullptr;
    if (use_value_residual) {
        if (v0_f16.numel() < KV) throw std::invalid_argument("v0_f16 too small");
        if (layer_idx > 0) {
            if (!v_res_logit_f32.has_value()) throw std::invalid_argument("v_res_logit_f32 required");
            check_tensor(*v_res_logit_f32, "v_res_logit_f32", torch::kFloat32, dev);
            if (v_res_logit_f32->numel() < nkv) throw std::invalid_argument("v_res_logit_f32 too small");
            vr_p = v_res_logit_f32->data_ptr<float>();
        }
    }
    const float* cbq_w = nullptr;
    __half* cbq_s = nullptr;
    const float* cbk_w = nullptr;
    __half* cbk_s = nullptr;
    const float* cbv_w = nullptr;
    __half* cbv_s = nullptr;
    if (canon_bq_w4.has_value() != canon_bq_state.has_value() ||
        canon_bk_w4.has_value() != canon_bk_state.has_value() ||
        canon_bv_w4.has_value() != canon_bv_state.has_value()) {
        throw std::invalid_argument("Canon-B weights and state must both be provided or both omitted");
    }
    if (canon_bq_w4.has_value()) {
        check_tensor(*canon_bq_w4, "canon_bq_w4", torch::kFloat32, dev);
        check_tensor(*canon_bq_state, "canon_bq_state", torch::kFloat16, dev);
        if (canon_bq_w4->numel() != 4 * Q || canon_bq_state->numel() != 3 * Q) {
            throw std::invalid_argument("canon_bq size mismatch");
        }
        cbq_w = canon_bq_w4->data_ptr<float>();
        cbq_s = f16_mut_ptr(*canon_bq_state);
    }
    if (canon_bk_w4.has_value()) {
        check_tensor(*canon_bk_w4, "canon_bk_w4", torch::kFloat32, dev);
        check_tensor(*canon_bk_state, "canon_bk_state", torch::kFloat16, dev);
        if (canon_bk_w4->numel() != 4 * KV || canon_bk_state->numel() != 3 * KV) {
            throw std::invalid_argument("canon_bk size mismatch");
        }
        cbk_w = canon_bk_w4->data_ptr<float>();
        cbk_s = f16_mut_ptr(*canon_bk_state);
    }
    if (canon_bv_w4.has_value()) {
        check_tensor(*canon_bv_w4, "canon_bv_w4", torch::kFloat32, dev);
        check_tensor(*canon_bv_state, "canon_bv_state", torch::kFloat16, dev);
        if (canon_bv_w4->numel() != 4 * KV || canon_bv_state->numel() != 3 * KV) {
            throw std::invalid_argument("canon_bv size mismatch");
        }
        cbv_w = canon_bv_w4->data_ptr<float>();
        cbv_s = f16_mut_ptr(*canon_bv_state);
    }
    int64_t half = hd / 2;
    int64_t rope_max_pos = std::min(rope_cos_f32.numel(), rope_sin_f32.numel()) / half;
    bool do_rope = apply_rope.has_value() ? *apply_rope : (!is_global);
    if (do_rope && rope_max_pos < 1) {
        throw std::invalid_argument("rope_cos_f32 / rope_sin_f32 too small");
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_rope_qknorm_skipv1_kv_write_q8_f16(
        f16_ptr(qkog_f16),
        f16_ptr(v_in_f16),
        f16_mut_ptr(v0_f16),
        qn_p,
        kn_p,
        vr_p,
        rope_cos_f32.data_ptr<float>(),
        rope_sin_f32.data_ptr<float>(),
        cbq_w,
        cbq_s,
        cbk_w,
        cbk_s,
        cbv_w,
        cbv_s,
        f16_mut_ptr(q_out_f16),
        k_cache_i8.data_ptr<int8_t>(),
        v_cache_i8.data_ptr<int8_t>(),
        f16_mut_ptr(k_scales_f16),
        f16_mut_ptr(v_scales_f16),
        pos_dev.data_ptr<int32_t>(),
        nq,
        nkv,
        hd,
        kv_cap,
        rope_max_pos,
        is_global,
        do_rope,
        use_value_residual,
        layer_idx,
        static_cast<float>(eps)
    );
}

void gqa_decode_flash_q8_kv_f16_op(
    torch::Tensor q_f16,
    torch::Tensor k_cache_i8,
    torch::Tensor v_cache_i8,
    torch::Tensor k_scales_f16,
    torch::Tensor v_scales_f16,
    torch::Tensor partial_m,
    torch::Tensor partial_l,
    torch::Tensor partial_o,
    torch::Tensor out_f16,
    torch::Tensor pos_dev,
    int64_t nq,
    int64_t nkv,
    int64_t hd,
    int64_t kv_cap,
    int64_t num_splits,
    bool is_global,
    double attn_scale
) {
    check_positive(nq, "nq");
    check_positive(nkv, "nkv");
    check_positive(hd, "hd");
    check_positive(kv_cap, "kv_cap");
    check_positive(num_splits, "num_splits");
    if ((nq % nkv) != 0 || hd > 256 || num_splits > 65535) {
        throw std::invalid_argument("nq must be divisible by nkv, hd <= 256, num_splits <= 65535");
    }
    if (!std::isfinite(attn_scale) || attn_scale < 0.0) {
        throw std::invalid_argument("attn_scale must be finite and >= 0");
    }
    auto dev = q_f16.device();
    check_tensor(q_f16, "q_f16", torch::kFloat16, dev);
    check_tensor(k_cache_i8, "k_cache_i8", torch::kInt8, dev);
    check_tensor(v_cache_i8, "v_cache_i8", torch::kInt8, dev);
    check_tensor(k_scales_f16, "k_scales_f16", torch::kFloat16, dev);
    check_tensor(v_scales_f16, "v_scales_f16", torch::kFloat16, dev);
    check_tensor(partial_m, "partial_m", torch::kFloat32, dev);
    check_tensor(partial_l, "partial_l", torch::kFloat32, dev);
    check_tensor(partial_o, "partial_o", torch::kFloat32, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    check_tensor(pos_dev, "pos_dev", torch::kInt32, dev);

    int64_t kv_need = checked_mul_i64(nkv, checked_mul_i64(kv_cap, hd, "gqa_q8 kv_cap*hd"), "gqa_q8 kv");
    int64_t sc_need = checked_mul_i64(nkv, kv_cap, "gqa_q8 sc");
    int64_t ns_need = checked_mul_i64(nq, num_splits, "gqa_q8 nq*num_splits");
    int64_t po_need = checked_mul_i64(ns_need, hd, "gqa_q8 partial_o");
    if (q_f16.numel() < checked_mul_i64(nq, hd, "gqa_q8 q") || out_f16.numel() < nq * hd ||
        k_cache_i8.numel() < kv_need || v_cache_i8.numel() < kv_need ||
        k_scales_f16.numel() < sc_need || v_scales_f16.numel() < sc_need ||
        partial_m.numel() < ns_need || partial_l.numel() < ns_need ||
        partial_o.numel() < po_need || pos_dev.numel() < 1) {
        throw std::invalid_argument("gqa_decode_flash_q8_kv_f16 buffer size mismatch");
    }

    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gqa_decode_flash_q8_kv_f16(
        f16_ptr(q_f16),
        k_cache_i8.data_ptr<int8_t>(),
        v_cache_i8.data_ptr<int8_t>(),
        f16_ptr(k_scales_f16),
        f16_ptr(v_scales_f16),
        partial_m.data_ptr<float>(),
        partial_l.data_ptr<float>(),
        partial_o.data_ptr<float>(),
        f16_mut_ptr(out_f16),
        pos_dev.data_ptr<int32_t>(),
        nq,
        nkv,
        hd,
        kv_cap,
        num_splits,
        is_global,
        static_cast<float>(attn_scale)
    );
}
#endif

void gemv_q4_0_dp4a_f16_op(
    torch::Tensor q4_data,
    torch::Tensor x_f16,
    torch::Tensor out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride,
    std::optional<torch::Tensor> xq_pre,
    std::optional<torch::Tensor> xs_pre
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if ((K % 32) != 0 || K > 32768) throw std::invalid_argument("Q4_0 requires K % 32 == 0 and K <= 32768");
    int64_t min_stride = align_up_i64((K / 2) + 2 * (K / 32), 64);
    if (row_stride < min_stride || (row_stride % 4) != 0) {
        throw std::invalid_argument("Q4_0 row_stride must be >= min_stride and divisible by 4");
    }
    auto dev = x_f16.device();
    check_tensor(q4_data, "q4_data", torch::kUInt8, dev);
    check_ptr_align(q4_data.data_ptr<uint8_t>(), 4u, "q4_data");
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_f32, "out_f32", torch::kFloat32, dev);
    if (q4_data.numel() < checked_mul_i64(O, row_stride, "q4_data") || x_f16.numel() < K || out_f32.numel() < O) {
        throw std::invalid_argument("gemv_q4_0_dp4a_f16 buffer size mismatch");
    }
    int8_t* xq_ptr = nullptr;
    float* xs_ptr = nullptr;
    resolve_q8_pair(xq_pre, xs_pre, K, dev, "xq_pre", "xs_pre", &xq_ptr, &xs_ptr);
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gemv_q4_0_dp4a_f16(
        q4_data.data_ptr<uint8_t>(), f16_ptr(x_f16), xq_ptr, xs_ptr, out_f32.data_ptr<float>(), O, K, row_stride
    );
}

void embed_lookup_q4_0_f16_op(
    torch::Tensor q4_data,
    torch::Tensor token_id_dev,
    torch::Tensor out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    check_positive(V, "V");
    check_positive(K, "K");
    if ((K % 32) != 0) throw std::invalid_argument("Q4_0 requires K % 32 == 0");
    int64_t min_stride = align_up_i64((K / 2) + 2 * (K / 32), 64);
    if (row_stride < min_stride || (row_stride % 2) != 0) {
        throw std::invalid_argument("Q4_0 row_stride must be >= min_stride and divisible by 2");
    }
    auto dev = out_f16.device();
    check_tensor(q4_data, "q4_data", torch::kUInt8, dev);
    check_ptr_align(q4_data.data_ptr<uint8_t>(), 2u, "q4_data");
    check_tensor(token_id_dev, "token_id_dev", torch::kInt32, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    if (q4_data.numel() < checked_mul_i64(V, row_stride, "q4_data") || token_id_dev.numel() < 1 || out_f16.numel() < K) {
        throw std::invalid_argument("embed_lookup_q4_0_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_embed_lookup_q4_0_f16(
        q4_data.data_ptr<uint8_t>(), token_id_dev.data_ptr<int32_t>(), f16_mut_ptr(out_f16), V, K, row_stride
    );
}

void embed_lookup_q4_0_batch_f16_op(
    torch::Tensor q4_data,
    torch::Tensor token_ids,
    torch::Tensor out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    check_positive(V, "V");
    check_positive(K, "K");
    int64_t M = token_ids.numel();
    if (M <= 0 || (K % 32) != 0) throw std::invalid_argument("Q4_0 batch requires M > 0 and K % 32 == 0");
    int64_t min_stride = align_up_i64((K / 2) + 2 * (K / 32), 64);
    if (row_stride < min_stride || (row_stride % 2) != 0) {
        throw std::invalid_argument("Q4_0 row_stride must be >= min_stride and divisible by 2");
    }
    auto dev = out_f16.device();
    check_tensor(q4_data, "q4_data", torch::kUInt8, dev);
    check_ptr_align(q4_data.data_ptr<uint8_t>(), 2u, "q4_data");
    check_tensor(token_ids, "token_ids", torch::kInt32, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    if (q4_data.numel() < checked_mul_i64(V, row_stride, "q4_data") || out_f16.numel() < checked_mul_i64(M, K, "M*K")) {
        throw std::invalid_argument("embed_lookup_q4_0_batch_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_embed_lookup_q4_0_batch_f16(
        q4_data.data_ptr<uint8_t>(), token_ids.data_ptr<int32_t>(), f16_mut_ptr(out_f16), M, V, K, row_stride
    );
}

void gemv_q6_k_dp4a_f16_op(
    torch::Tensor q6_data,
    torch::Tensor x_f16,
    torch::Tensor out_f32,
    int64_t O,
    int64_t K,
    int64_t row_stride,
    std::optional<torch::Tensor> xq_pre,
    std::optional<torch::Tensor> xs_pre
) {
    check_positive(O, "O");
    check_positive(K, "K");
    if ((K % 256) != 0 || K > 32768) throw std::invalid_argument("Q6_K requires K % 256 == 0 and K <= 32768");
    int64_t off_d = checked_mul_i64(13, K / 16, "q6_k off_d");
    int64_t min_stride = align_up_i64(checked_add_i64(off_d, 2 * (K / 256), "q6_k min_stride"), 64);
    if (row_stride < min_stride || (row_stride % 4) != 0) {
        throw std::invalid_argument("Q6_K row_stride must be >= min_stride and divisible by 4");
    }
    auto dev = x_f16.device();
    check_tensor(q6_data, "q6_data", torch::kUInt8, dev);
    check_ptr_align(q6_data.data_ptr<uint8_t>(), 4u, "q6_data");
    check_tensor(x_f16, "x_f16", torch::kFloat16, dev);
    check_tensor(out_f32, "out_f32", torch::kFloat32, dev);
    if (q6_data.numel() < checked_mul_i64(O, row_stride, "q6_data") || x_f16.numel() < K || out_f32.numel() < O) {
        throw std::invalid_argument("gemv_q6_k_dp4a_f16 buffer size mismatch");
    }
    int8_t* xq_ptr = nullptr;
    float* xs_ptr = nullptr;
    resolve_q8_pair(xq_pre, xs_pre, K, dev, "xq_pre", "xs_pre", &xq_ptr, &xs_ptr);
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_gemv_q6_k_dp4a_f16(
        q6_data.data_ptr<uint8_t>(), f16_ptr(x_f16), xq_ptr, xs_ptr, out_f32.data_ptr<float>(), O, K, row_stride
    );
}

void embed_lookup_q6_k_f16_op(
    torch::Tensor q6_data,
    torch::Tensor token_id_dev,
    torch::Tensor out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    check_positive(V, "V");
    check_positive(K, "K");
    if ((K % 256) != 0) throw std::invalid_argument("Q6_K requires K % 256 == 0");
    int64_t off_d = checked_mul_i64(13, K / 16, "q6_k off_d");
    int64_t min_stride = align_up_i64(checked_add_i64(off_d, 2 * (K / 256), "q6_k min_stride"), 64);
    if (row_stride < min_stride || (row_stride % 2) != 0) {
        throw std::invalid_argument("Q6_K row_stride must be >= min_stride and divisible by 2");
    }
    auto dev = out_f16.device();
    check_tensor(q6_data, "q6_data", torch::kUInt8, dev);
    check_ptr_align(q6_data.data_ptr<uint8_t>(), 2u, "q6_data");
    check_tensor(token_id_dev, "token_id_dev", torch::kInt32, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    if (q6_data.numel() < checked_mul_i64(V, row_stride, "q6_data") || token_id_dev.numel() < 1 || out_f16.numel() < K) {
        throw std::invalid_argument("embed_lookup_q6_k_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_embed_lookup_q6_k_f16(
        q6_data.data_ptr<uint8_t>(), token_id_dev.data_ptr<int32_t>(), f16_mut_ptr(out_f16), V, K, row_stride
    );
}

void embed_lookup_q6_k_batch_f16_op(
    torch::Tensor q6_data,
    torch::Tensor token_ids,
    torch::Tensor out_f16,
    int64_t V,
    int64_t K,
    int64_t row_stride
) {
    check_positive(V, "V");
    check_positive(K, "K");
    int64_t M = token_ids.numel();
    if (M <= 0 || (K % 256) != 0) throw std::invalid_argument("Q6_K batch requires M > 0 and K % 256 == 0");
    int64_t off_d = checked_mul_i64(13, K / 16, "q6_k off_d");
    int64_t min_stride = align_up_i64(checked_add_i64(off_d, 2 * (K / 256), "q6_k min_stride"), 64);
    if (row_stride < min_stride || (row_stride % 2) != 0) {
        throw std::invalid_argument("Q6_K row_stride must be >= min_stride and divisible by 2");
    }
    auto dev = out_f16.device();
    check_tensor(q6_data, "q6_data", torch::kUInt8, dev);
    check_ptr_align(q6_data.data_ptr<uint8_t>(), 2u, "q6_data");
    check_tensor(token_ids, "token_ids", torch::kInt32, dev);
    check_tensor(out_f16, "out_f16", torch::kFloat16, dev);
    if (q6_data.numel() < checked_mul_i64(V, row_stride, "q6_data") || out_f16.numel() < checked_mul_i64(M, K, "M*K")) {
        throw std::invalid_argument("embed_lookup_q6_k_batch_f16 buffer size mismatch");
    }
    c10::cuda::CUDAGuard guard(dev);
    ralph::launch_embed_lookup_q6_k_batch_f16(
        q6_data.data_ptr<uint8_t>(), token_ids.data_ptr<int32_t>(), f16_mut_ptr(out_f16), M, V, K, row_stride
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "ralph_gpu._C — Zero-repack CUDA kernels for RalphForCausalLM (.ralph)";

    m.def(
        "gemv_q2_arm10_f16",
        &gemv_q2_arm10_f16_op,
        "Q2_ARM10 decode GEMV",
        pybind11::arg("weights"),
        pybind11::arg("scales_f16"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("expert_offset_w") = 0,
        pybind11::arg("expert_offset_s") = 0,
        pybind11::arg("partial_f32") = pybind11::none(),
        pybind11::arg("split_k") = 1
    );
    m.def(
        "gemv_q2_arm7_m8_f16",
        &gemv_q2_arm7_m8_f16_op,
        "Q2_ARM7_M8 decode GEMV",
        pybind11::arg("weights"),
        pybind11::arg("polarity_i32"),
        pybind11::arg("scales_f16"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("expert_offset_w") = 0,
        pybind11::arg("expert_offset_p") = 0,
        pybind11::arg("expert_offset_s") = 0
    );
    m.def(
        "fused_gemv_qkog_v_f16",
        &fused_gemv_qkog_v_f16_op,
        "Fused QKOG (Arm10) + V (Arm7 m=8) GEMV sharing input activation",
        pybind11::arg("qkog_w"),
        pybind11::arg("qkog_s"),
        pybind11::arg("v_w"),
        pybind11::arg("v_p"),
        pybind11::arg("v_s"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_qkog"),
        pybind11::arg("out_v"),
        pybind11::arg("O_qkog"),
        pybind11::arg("O_v"),
        pybind11::arg("K")
    );
    m.def(
        "ffn_sparse_reglu2_q2_f16",
        &ffn_sparse_reglu2_q2_f16_op,
        "Fused Ralph-SparseGLU (ReLU^2 + __ballot_sync W_up skip)",
        pybind11::arg("gate_w"),
        pybind11::arg("gate_s"),
        pybind11::arg("up_w"),
        pybind11::arg("up_s"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("up_row_stride"),
        pybind11::arg("active_count_dev") = pybind11::none()
    );
    m.def(
        "ffn_dense_swiglu_q2_f16",
        &ffn_dense_swiglu_q2_f16_op,
        "Fused SwiGLU Q2 FFN",
        pybind11::arg("gate_w"),
        pybind11::arg("gate_s"),
        pybind11::arg("up_w"),
        pybind11::arg("up_s"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("up_row_stride")
    );
    m.def(
        "gemv_q8_0_dp4a_f16",
        &gemv_q8_0_dp4a_f16_op,
        "Q8_0 __dp4a GEMV outputting FP32 logits",
        pybind11::arg("q8_data"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f32"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("row_stride"),
        pybind11::arg("xq_pre") = pybind11::none(),
        pybind11::arg("xs_pre") = pybind11::none()
    );
    m.def(
        "embed_lookup_q8_0_f16",
        &embed_lookup_q8_0_f16_op,
        "CUDA-Graph-safe Q8_0 embedding lookup",
        pybind11::arg("q8_data"),
        pybind11::arg("token_id_dev"),
        pybind11::arg("out_f16"),
        pybind11::arg("V"),
        pybind11::arg("K"),
        pybind11::arg("row_stride")
    );
    m.def(
        "embed_lookup_q8_0_batch_f16",
        &embed_lookup_q8_0_batch_f16_op,
        "Batched Q8_0 embedding lookup for prefill",
        pybind11::arg("q8_data"),
        pybind11::arg("token_ids"),
        pybind11::arg("out_f16"),
        pybind11::arg("V"),
        pybind11::arg("K"),
        pybind11::arg("row_stride")
    );
    m.def(
        "dequant_q2_arm10_to_f16",
        &dequant_q2_arm10_to_f16_op,
        "Slice-chunked Q2_ARM10 -> FP16 dequantizer",
        pybind11::arg("weights"),
        pybind11::arg("scales_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("row_start"),
        pybind11::arg("row_count"),
        pybind11::arg("O"),
        pybind11::arg("K")
    );
    m.def(
        "dequant_q2_arm7_m8_to_f16",
        &dequant_q2_arm7_m8_to_f16_op,
        "Slice-chunked Q2_ARM7_M8 -> FP16 dequantizer",
        pybind11::arg("weights"),
        pybind11::arg("polarity_i32"),
        pybind11::arg("scales_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("row_start"),
        pybind11::arg("row_count"),
        pybind11::arg("O"),
        pybind11::arg("K")
    );
    m.def(
        "dequant_q2_sparse_row_to_f16",
        &dequant_q2_sparse_row_to_f16_op,
        "Slice-chunked Q2_ARM10_SPARSE_ROW -> FP16 dequantizer",
        pybind11::arg("weights"),
        pybind11::arg("scales_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("row_start"),
        pybind11::arg("row_count"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("row_stride")
    );
    m.def("gemv_q2_arm10_g256_f16", &gemv_q2_arm10_g256_f16_op, "Q2_ARM10_G256 decode GEMV");
    m.def("gemv_q2_arm7_m8_g256_f16", &gemv_q2_arm7_m8_g256_f16_op, "Q2_ARM7_M8_G256 decode GEMV");
    m.def("fused_gemv_qkog_v_g256_f16", &fused_gemv_qkog_v_g256_f16_op, "Fused QKOG+V g=256 decode GEMV");
    m.def("ffn_dense_swiglu_q2_g256_f16", &ffn_dense_swiglu_q2_g256_f16_op, "Fused SwiGLU Q2 g=256 FFN");
    m.def("dequant_q2_arm10_g256_to_f16", &dequant_q2_arm10_g256_to_f16_op, "Slice-chunked Q2_ARM10_G256 -> FP16");
    m.def("dequant_q2_arm7_m8_g256_to_f16", &dequant_q2_arm7_m8_g256_to_f16_op, "Slice-chunked Q2_ARM7_M8_G256 -> FP16");
    m.def(
        "repack_q2_u8_to_u32_prmt",
        &repack_q2_u8_to_u32_prmt_op,
        "One-time GPU repack from u8 tile layout to prmt-ready u32 (int32 view)",
        pybind11::arg("weights_u8"),
        pybind11::arg("n_tiles"),
        pybind11::arg("k_bytes")
    );
    m.def(
        "gemv_q2_arm10_g256_prmt_f16",
        &gemv_q2_arm10_g256_prmt_f16_op,
        "Q2_ARM10_G256 prmt+__dp4a GEMV",
        pybind11::arg("weights_i32"),
        pybind11::arg("scales_f16"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("partial_f32") = pybind11::none(),
        pybind11::arg("split_k") = 1,
        pybind11::arg("xq_pre") = pybind11::none(),
        pybind11::arg("xs_pre") = pybind11::none()
    );
    m.def(
        "gemv_q2_arm7_m8_g256_prmt_f16",
        &gemv_q2_arm7_m8_g256_prmt_f16_op,
        "Q2_ARM7_M8_G256 prmt+__dp4a GEMV",
        pybind11::arg("weights_i32"),
        pybind11::arg("polarity_i32"),
        pybind11::arg("scales_f16"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("O"),
        pybind11::arg("K")
    );
    m.def(
        "fused_gemv_qkog_v_g256_prmt_f16",
        &fused_gemv_qkog_v_g256_prmt_f16_op,
        "fused QKOG+V g=256 prmt+__dp4a GEMV",
        pybind11::arg("qkog_w_i32"),
        pybind11::arg("qkog_s"),
        pybind11::arg("v_w_i32"),
        pybind11::arg("v_p"),
        pybind11::arg("v_s"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_qkog"),
        pybind11::arg("out_v"),
        pybind11::arg("O_qkog"),
        pybind11::arg("O_v"),
        pybind11::arg("K"),
        pybind11::arg("xq_pre") = pybind11::none(),
        pybind11::arg("xs_pre") = pybind11::none()
    );
    m.def(
        "ffn_dense_swiglu_q2_g256_prmt_f16",
        &ffn_dense_swiglu_q2_g256_prmt_f16_op,
        "fused SwiGLU Q2 g=256 prmt+__dp4a FFN",
        pybind11::arg("gate_w_i32"),
        pybind11::arg("gate_s"),
        pybind11::arg("up_w_i32"),
        pybind11::arg("up_s"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("xq_pre") = pybind11::none(),
        pybind11::arg("xs_pre") = pybind11::none()
    );
    m.def(
        "dequant_q2_arm10_g256_prmt_to_f16",
        &dequant_q2_arm10_g256_prmt_to_f16_op,
        "Vectorized prmt Q2_ARM10_G256 -> FP16",
        pybind11::arg("weights_i32"),
        pybind11::arg("scales_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("row_start"),
        pybind11::arg("row_count"),
        pybind11::arg("O"),
        pybind11::arg("K")
    );
    m.def(
        "dequant_q2_arm7_m8_g256_prmt_to_f16",
        &dequant_q2_arm7_m8_g256_prmt_to_f16_op,
        "Vectorized prmt Q2_ARM7_M8_G256 -> FP16",
        pybind11::arg("weights_i32"),
        pybind11::arg("polarity_i32"),
        pybind11::arg("scales_f16"),
        pybind11::arg("out_f16"),
        pybind11::arg("row_start"),
        pybind11::arg("row_count"),
        pybind11::arg("O"),
        pybind11::arg("K")
    );

#ifdef RALPH_HAS_OPS
    m.def(
        "rmsnorm_fwht_rademacher_f16",
        &rmsnorm_fwht_rademacher_f16_op,
        "Fused (optional OGA sigmoid) + (optional RMSNorm) + Rademacher + Full-Hadamard",
        pybind11::arg("x_f16"),
        pybind11::arg("og_f16"),
        pybind11::arg("norm_w_f32"),
        pybind11::arg("rad_f32"),
        pybind11::arg("out_f16"),
        pybind11::arg("apply_fwht"),
        pybind11::arg("eps"),
        pybind11::arg("out_xq") = pybind11::none(),
        pybind11::arg("out_xs") = pybind11::none()
    );
    m.def("canon_conv1d_step_f16", &canon_conv1d_step_f16_op, "Decode Canon-ABC step");
    m.def("canon_conv1d_prefill_f16", &canon_conv1d_prefill_f16_op, "Prefill Canon-ABC scan");
    m.def(
        "fused_pre_proj_decode_f16",
        &fused_pre_proj_decode_f16_op,
        "Mega-fused decode ResAdd + CommitBlock + BlockAttnRes + Canon-A/C + RMSNorm + FWHT",
        pybind11::arg("delta_f16"),
        pybind11::arg("prev_h_f16"),
        pybind11::arg("blocks_flat_f16"),
        pybind11::arg("block_inv_rms_f32"),
        pybind11::arg("partial_f16"),
        pybind11::arg("q_eff_f32"),
        pybind11::arg("canon_w4_t_f32"),
        pybind11::arg("canon_state_f16"),
        pybind11::arg("pos_dev"),
        pybind11::arg("norm_w_f32"),
        pybind11::arg("rad_f32"),
        pybind11::arg("h_save_out_f16"),
        pybind11::arg("out_xn_f16"),
        pybind11::arg("H"),
        pybind11::arg("n_blocks_done"),
        pybind11::arg("max_blocks"),
        pybind11::arg("commit_block_idx"),
        pybind11::arg("overwrite_partial"),
        pybind11::arg("use_partial_in_ar"),
        pybind11::arg("read_blocks0_no_ar"),
        pybind11::arg("apply_fwht"),
        pybind11::arg("eps"),
        pybind11::arg("delta_scale") = 1.0,
        pybind11::arg("out_xq") = pybind11::none(),
        pybind11::arg("out_xs") = pybind11::none()
    );
    m.def(
        "rope_qknorm_skipv1_kv_write_f16",
        &rope_qknorm_skipv1_kv_write_f16_op,
        "Decode fused (optional Canon-B) + (optional QK-Norm) + RoPE + SkipV1 + KV write",
        pybind11::arg("qkog_f16"),
        pybind11::arg("v_in_f16"),
        pybind11::arg("v0_f16"),
        pybind11::arg("q_norm_f32"),
        pybind11::arg("k_norm_f32"),
        pybind11::arg("v_res_logit_f32"),
        pybind11::arg("rope_cos_f32"),
        pybind11::arg("rope_sin_f32"),
        pybind11::arg("q_out_f16"),
        pybind11::arg("k_cache_f16"),
        pybind11::arg("v_cache_f16"),
        pybind11::arg("pos_dev"),
        pybind11::arg("nq"),
        pybind11::arg("nkv"),
        pybind11::arg("hd"),
        pybind11::arg("kv_cap"),
        pybind11::arg("is_global"),
        pybind11::arg("use_value_residual"),
        pybind11::arg("layer_idx"),
        pybind11::arg("eps"),
        pybind11::arg("canon_bq_w4") = pybind11::none(),
        pybind11::arg("canon_bq_state") = pybind11::none(),
        pybind11::arg("canon_bk_w4") = pybind11::none(),
        pybind11::arg("canon_bk_state") = pybind11::none(),
        pybind11::arg("canon_bv_w4") = pybind11::none(),
        pybind11::arg("canon_bv_state") = pybind11::none(),
        pybind11::arg("apply_rope") = pybind11::none()
    );
    m.def(
        "rope_qknorm_skipv1_prefill_f16",
        &rope_qknorm_skipv1_prefill_f16_op,
        "Prefill fused (optional QK-Norm) + RoPE + SkipV1",
        pybind11::arg("qkog_f16"),
        pybind11::arg("v_in_f16"),
        pybind11::arg("v0_f16"),
        pybind11::arg("q_norm_f32"),
        pybind11::arg("k_norm_f32"),
        pybind11::arg("v_res_logit_f32"),
        pybind11::arg("rope_cos_f32"),
        pybind11::arg("rope_sin_f32"),
        pybind11::arg("q_out_f16"),
        pybind11::arg("k_out_f16"),
        pybind11::arg("v_out_f16"),
        pybind11::arg("base_pos"),
        pybind11::arg("M"),
        pybind11::arg("nq"),
        pybind11::arg("nkv"),
        pybind11::arg("hd"),
        pybind11::arg("is_global"),
        pybind11::arg("use_value_residual"),
        pybind11::arg("layer_idx"),
        pybind11::arg("eps"),
        pybind11::arg("apply_rope") = pybind11::none()
    );
    m.def("commit_block_f16", &commit_block_f16_op, "Commit macro-block summary + inv_rms");
    m.def("block_attnres_f16", &block_attnres_f16_op, "Block AttnRes depth-attention reduction");
    m.def("residual_add_f16", &residual_add_f16_op, "Clamped FP16 residual add");
    m.def(
        "gqa_decode_flash_fp16_kv_f16",
        &gqa_decode_flash_fp16_kv_f16_op,
        "CUDA-Graph-safe Split-K GQA Flash-Decoding",
        pybind11::arg("q_f16"),
        pybind11::arg("k_cache_f16"),
        pybind11::arg("v_cache_f16"),
        pybind11::arg("partial_m"),
        pybind11::arg("partial_l"),
        pybind11::arg("partial_o"),
        pybind11::arg("out_f16"),
        pybind11::arg("pos_dev"),
        pybind11::arg("nq"),
        pybind11::arg("nkv"),
        pybind11::arg("hd"),
        pybind11::arg("kv_cap"),
        pybind11::arg("num_splits"),
        pybind11::arg("is_global"),
        pybind11::arg("attn_scale") = 0.0
    );
    m.def(
        "rope_qknorm_skipv1_kv_write_q8_f16",
        &rope_qknorm_skipv1_kv_write_q8_f16_op,
        "Decode fused (optional Canon-B) + (optional QK-Norm) + RoPE + SkipV1 + Q8 KV write",
        pybind11::arg("qkog_f16"),
        pybind11::arg("v_in_f16"),
        pybind11::arg("v0_f16"),
        pybind11::arg("q_norm_f32"),
        pybind11::arg("k_norm_f32"),
        pybind11::arg("v_res_logit_f32"),
        pybind11::arg("rope_cos_f32"),
        pybind11::arg("rope_sin_f32"),
        pybind11::arg("q_out_f16"),
        pybind11::arg("k_cache_i8"),
        pybind11::arg("v_cache_i8"),
        pybind11::arg("k_scales_f16"),
        pybind11::arg("v_scales_f16"),
        pybind11::arg("pos_dev"),
        pybind11::arg("nq"),
        pybind11::arg("nkv"),
        pybind11::arg("hd"),
        pybind11::arg("kv_cap"),
        pybind11::arg("is_global"),
        pybind11::arg("use_value_residual"),
        pybind11::arg("layer_idx"),
        pybind11::arg("eps"),
        pybind11::arg("canon_bq_w4") = pybind11::none(),
        pybind11::arg("canon_bq_state") = pybind11::none(),
        pybind11::arg("canon_bk_w4") = pybind11::none(),
        pybind11::arg("canon_bk_state") = pybind11::none(),
        pybind11::arg("canon_bv_w4") = pybind11::none(),
        pybind11::arg("canon_bv_state") = pybind11::none(),
        pybind11::arg("apply_rope") = pybind11::none()
    );
    m.def(
        "gqa_decode_flash_q8_kv_f16",
        &gqa_decode_flash_q8_kv_f16_op,
        "CUDA-Graph-safe Split-K GQA Flash-Decoding over Q8 KV cache",
        pybind11::arg("q_f16"),
        pybind11::arg("k_cache_i8"),
        pybind11::arg("v_cache_i8"),
        pybind11::arg("k_scales_f16"),
        pybind11::arg("v_scales_f16"),
        pybind11::arg("partial_m"),
        pybind11::arg("partial_l"),
        pybind11::arg("partial_o"),
        pybind11::arg("out_f16"),
        pybind11::arg("pos_dev"),
        pybind11::arg("nq"),
        pybind11::arg("nkv"),
        pybind11::arg("hd"),
        pybind11::arg("kv_cap"),
        pybind11::arg("num_splits"),
        pybind11::arg("is_global"),
        pybind11::arg("attn_scale") = 0.0
    );
#endif
    m.def(
        "gemv_q4_0_dp4a_f16",
        &gemv_q4_0_dp4a_f16_op,
        "Q4_0 hardware __dp4a GEMV",
        pybind11::arg("q4_data"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f32"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("row_stride"),
        pybind11::arg("xq_pre") = pybind11::none(),
        pybind11::arg("xs_pre") = pybind11::none()
    );
    m.def("embed_lookup_q4_0_f16", &embed_lookup_q4_0_f16_op, "Q4_0 CUDA-Graph-safe single-token embed lookup");
    m.def("embed_lookup_q4_0_batch_f16", &embed_lookup_q4_0_batch_f16_op, "Q4_0 batched prefill embed lookup");
    m.def(
        "gemv_q6_k_dp4a_f16",
        &gemv_q6_k_dp4a_f16_op,
        "Q6_K hardware __dp4a GEMV",
        pybind11::arg("q6_data"),
        pybind11::arg("x_f16"),
        pybind11::arg("out_f32"),
        pybind11::arg("O"),
        pybind11::arg("K"),
        pybind11::arg("row_stride"),
        pybind11::arg("xq_pre") = pybind11::none(),
        pybind11::arg("xs_pre") = pybind11::none()
    );
    m.def("embed_lookup_q6_k_f16", &embed_lookup_q6_k_f16_op, "Q6_K CUDA-Graph-safe single-token embed lookup");
    m.def("embed_lookup_q6_k_batch_f16", &embed_lookup_q6_k_batch_f16_op, "Q6_K batched prefill embed lookup");
}
