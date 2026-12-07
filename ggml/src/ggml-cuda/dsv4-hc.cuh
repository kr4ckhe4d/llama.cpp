#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// Qwen4 hyper-connection mix (11 nodes, see dsv4-hc.cu) as two kernels: q8_0 down/up weights, 1..HC_MIX_MAX_T tokens
static constexpr int HC_MIX_MAX_T  = 3;
static constexpr int HC_MIX_MAX_LO = 512;
static constexpr int HC_MIX_NHC    = 4;   // streams (DSV4_HC)
static constexpr int HC_MIX_EPB    = 32;  // embedding columns per block of the up kernel (16 warps x 2): one q8_1 group
// mm_src1 (nullable): the input of the first quantized matmul reading pre; the up kernel then also writes pre's q8_1
// copy into a q8_1 cache slot for it
// post (nullable): the DSV4_HC_POST (no comb) whose output the mix reads, with its fused SIGMOID (post_sig) and SCALE
// (post_scale) weights; the down kernel then computes and writes the new streams itself
void ggml_cuda_op_qwen4_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * down, ggml_tensor * sc, const ggml_tensor * silu, const ggml_tensor * up, ggml_tensor * pre,
        const ggml_tensor * mm_src1, ggml_tensor * post = nullptr, const ggml_tensor * post_sig = nullptr,
        const ggml_tensor * post_scale = nullptr);

// Qwen4 shared-expert gate and the sum with the routed experts, 4 nodes as one kernel (see dsv4-hc.cu):
//   g = sigmoid(MUL_MAT(w [n_embd, 1] f32, x [n_embd, T])); out = moe + shexp*g
// Bit-identical to the separate kernels (mul_mat_vec_f with 256 threads, unary sigmoid, mul, add).
static constexpr int SHEXP_GATE_MAX_T = 8;
void ggml_cuda_op_qwen4_shexp_gate_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * shexp,
        const ggml_tensor * moe, ggml_tensor * dst);

// Qwen4 GDN layer inputs (see dsv4-hc.cu), each bit-identical to the separate kernels:
// the q and k l2 norms (RMS_NORM -> SCALE twice, 128-wide heads) as one launch
void ggml_cuda_op_qwen4_qk_l2norm(ggml_backend_cuda_context & ctx, const ggml_tensor * qn, ggml_tensor * qs,
        const ggml_tensor * kn, ggml_tensor * ks);
// gate = softplus(alpha + dt)*A and beta = sigmoid(beta_raw) as one launch
void ggml_cuda_op_qwen4_gdn_gate_beta(ggml_backend_cuda_context & ctx, const ggml_tensor * add, const ggml_tensor * mul,
        ggml_tensor * gate, const ggml_tensor * beta_view, ggml_tensor * beta);
// the rollback form's history: GET_ROWS(cache [C, H] contiguous, cols [3] I32) as the concat's first operand (dim 1)
static inline bool ggml_cuda_qwen4_gdn_conv_indexed(const ggml_tensor * concat) {
    const ggml_tensor * g = concat->src[0];
    return ggml_get_op_params_i32(concat, 0) == 1 && g->op == GGML_OP_GET_ROWS && g->src[0]->type == GGML_TYPE_F32 &&
        g->src[1]->type == GGML_TYPE_I32 && g->src[1]->ne[0] == 3 && ggml_nelements(g->src[1]) == 3 &&
        g->src[1]->nb[0] == sizeof(int32_t) && g->src[0]->ne[0] == g->ne[0] && g->src[0]->nb[0] == sizeof(float) &&
        g->src[0]->nb[1] == g->src[0]->ne[0]*sizeof(float) && g->src[0]->ne[2] == 1 && g->src[0]->ne[3] == 1;
}

// the GDN short convolution with its state (CONCAT, CPY of the state, SSM_CONV + SILU) and the q and k l2 norms of
// its output as one kernel, bit-identical to the separate ones
void ggml_cuda_op_qwen4_gdn_conv_qk(ggml_backend_cuda_context & ctx, const ggml_tensor * concat, const ggml_tensor * cpy,
        const ggml_tensor * conv, ggml_tensor * silu, const ggml_tensor * qn, ggml_tensor * qs,
        const ggml_tensor * kn, ggml_tensor * ks);

// the GDN layer's gated norm, MUL(MUL(RMS_NORM(x), w), SIGMOID(z)), as one kernel, bit-identical; with mm_src1 (the
// next matmul's input, a reshape of out) it also writes the q8_1 copy of out into a q8_1 cache slot for that matmul
// CONT(gate view) SIGMOID MUL(attn, sig) of a gated attention layer; mm_src1: the following matmul's input, or nullptr
void ggml_cuda_op_qwen4_attn_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * cont, const ggml_tensor * sig,
        ggml_tensor * mul, const ggml_tensor * mm_src1);

void ggml_cuda_op_qwen4_gdn_out(ggml_backend_cuda_context & ctx, const ggml_tensor * rn, const ggml_tensor * mw,
        const ggml_tensor * sig, ggml_tensor * out, const ggml_tensor * mm_src1);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
