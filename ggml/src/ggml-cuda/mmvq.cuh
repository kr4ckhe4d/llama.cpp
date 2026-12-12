#include "common-context.cuh"
#include "mm.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// RDNA4: a fused gate+up+GLU mul_mat_vec_q can take a gate of another weight type (see mmvq.cu)
bool ggml_cuda_mmvq_mixed_gate_supported(ggml_type type, ggml_type type_gate, int64_t ncols_x, int64_t ncols_dst, int cc);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// Qwen4 MoE block at 1 to 3 tokens, the shared expert run as a 9th expert in 3 launches: routed + shared gate/up/GLU (their
// q8_1 copies too), routed + shared down, then the weighted sum of the 8 with the sigmoid-gated shared expert.
// Bit-identical to the unfused nodes. Supported: RDNA4, shared Q8_0, routed gate/up and down each Q4_K, Q5_K, Q6_K or
// IQ4_XS, or all three Q8_0 (ggml_cuda_qwen4_moe9_supported).
bool ggml_cuda_qwen4_moe9_supported(int cc, ggml_type gate_up, ggml_type down, ggml_type shared, int64_t n_embd,
        int64_t n_ff, int n_tokens);
void ggml_cuda_op_qwen4_moe9(ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_id, const ggml_tensor * gate_w, ggml_glu_op glu_op, const ggml_tensor * down_id,
        const ggml_tensor * weights, const ggml_tensor * sh_up_w, const ggml_tensor * sh_gate_w, const ggml_tensor * sh_down_w,
        const ggml_tensor * gate_inp_w, const ggml_tensor * gate_inp_x, ggml_tensor * dst, bool dst_alias);
