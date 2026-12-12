#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "attn-prep.cuh"
#include "depth-mix.cuh"
#include "ctrl-batch.cuh"
#include "ctrl-mix.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "fwht.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"

// one node through the regular (unfused) op, defined in ggml-cuda.cu; for fusions that must run a node the graph
// placed inside their pattern first
bool ggml_cuda_compute_forward_node(ggml_backend_cuda_context & ctx, ggml_tensor * node);
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "situ.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"
#include "wo-conv.cuh"

#include <cstring>
#include <initializer_list>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

// glu_multi in GGML_CUDA_RDNA4_OFF
static bool mmvq_glu_multi_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_GLU_MULTI, ggml_cuda_info().devices[device].cc);
}

// gate + up + GLU into one mul_mat_vec_q at 2-4 columns: the same dot products and reductions as the two matmuls
static bool ggml_cuda_should_fuse_mul_mat_vec_q_glu_multi(const ggml_tensor * up, const ggml_tensor * gate) {
    if (!mmvq_glu_multi_enabled(ggml_cuda_get_device()) || up->op != GGML_OP_MUL_MAT || up->ne[1] < 2 || up->ne[1] > 4 || up->ne[2] != 1 ||
            up->ne[3] != 1 || ggml_get_src_scale(up, 0) || ggml_get_src_scale(gate, 0)) {
        return false;
    }
    const ggml_tensor * src0 = up->src[0];
    const ggml_tensor * src1 = up->src[1];
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return cc >= GGML_CUDA_CC_VOLTA && ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
           ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

// gate + up + GLU at 1-4 columns where gate and up have different weight types (RDNA4, glu_mixed in
// GGML_CUDA_RDNA4_OFF): one mul_mat_vec_q runs both K loops (ggml_cuda_mmvq_mixed_gate_supported). Dense 2D weights
// only; at 2-4 columns also needs glu_multi, the fused path those widths take.
static bool ggml_cuda_should_fuse_mul_mat_mixed_gate(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    if (up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU ||
            glu->src[0] != gate || glu->src[1] != up || ggml_get_op_params_i32(glu, 1) != 0 ||
            (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU && ggml_get_glu_op(glu) != GGML_GLU_OP_GEGLU) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(gate, 0) || up->src[1] != gate->src[1]) {
        return false;
    }
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * wg = gate->src[0];
    const ggml_tensor * x  = up->src[1];
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    if (wu->type == wg->type || !ggml_is_matrix(wu) || !ggml_is_matrix(wg) || !ggml_is_contiguous(wu) ||
            !ggml_is_contiguous(wg) || wu->ne[0] != wg->ne[0] || wu->ne[1] != wg->ne[1] ||
            !wu->buffer || !wg->buffer || ggml_backend_buffer_get_usage(wu->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            ggml_backend_buffer_get_usage(wg->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            x->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
            x->ne[2] != 1 || x->ne[3] != 1 || up->ne[1] < 1 || up->ne[1] > 4 ||
            (up->ne[1] > 1 && !mmvq_glu_multi_enabled(device)) ||
            !ggml_cuda_should_use_mmvq(wu->type, cc, x->ne[1]) || !ggml_cuda_should_use_mmvq(wg->type, cc, x->ne[1]) ||
            // only where both matmuls would run mul_mat_vec_q on their own (few-row MMQ takes e.g. Q5_K at 3 columns,
            // a hint may take another path): the fused kernel then reproduces them exactly
            ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE ||
            ggml_cuda_should_use_mmq_few(wu, x, nullptr, up, cc) || ggml_cuda_should_use_mmq_few(wg, x, nullptr, gate, cc)) {
        return false;
    }
    return ggml_cuda_mmvq_mixed_gate_supported(wu->type, wg->type, wu->ne[0], up->ne[1], cc);
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const ggml_tensor * may_alias = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias))) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu) || ggml_cuda_should_fuse_mul_mat_mixed_gate(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID ||
                                  unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS || unary_ops.begin()[0] == GGML_UNARY_OP_TANH)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = i + n_pre;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
    const bool in_place = cur_src == cur && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       dst = cgraph->nodes[i + 2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return 0;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return 0;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return 0;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return 0;
    }

    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns
    if (n_dst < 1 || n_dst > n_conv + n_t || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * xt    = cat->src[1];
    const ggml_tensor * w     = conv->src[1];

    if (ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE || tail->src[0] != cat || tail->view_src != cat ||
        nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat || silu->src[0] != conv ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    for (const ggml_tensor * t : { state, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the cell is a view of the state outside the group
    const int     idxs[]    = { i, i + 1, i + 3, i + 4, i + 5 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[3], ops[4], ops[5] };
    const int     outs[]    = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) state->data;
    args.state_sc = n_conv;
    args.state_sj = 1;
    args.state_ss = state->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = n_conv;
    args.store_sj = 1;
    args.store_ss = store->nb[1]/sizeof(float);
    args.n_dst    = n_conv;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, ggml_cuda_view_root(cpy->src[1]))) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k, alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = (const float *) q->data;
    pro.k        = (const float *) k->data;
    pro.sq1      = q->nb[1]/sizeof(float);
    pro.sq2      = q->nb[2]/sizeof(float);
    pro.sq3      = q->nb[3]/sizeof(float);
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            return ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// try and fuse nodes and return the number of nodes to skip
// a short convolution step for one token: CONCAT(history, x) -> VIEW(last n_conv - 1 columns) -> VIEW(state cell)
// -> CPY -> SSM_CONV -> RESHAPE -> ADD(residual) -> SCALE (Inkling 2), returns the index of the SCALE or -1
static int ggml_cuda_match_ssm_conv_step(const ggml_cgraph * cgraph, int i, bool check_memory = true) {
    if (i + 7 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * concat  = cgraph->nodes[i];
    const ggml_tensor * v_last  = cgraph->nodes[i + 1];
    const ggml_tensor * v_cell  = cgraph->nodes[i + 2];
    const ggml_tensor * cpy     = cgraph->nodes[i + 3];
    const ggml_tensor * conv    = cgraph->nodes[i + 4];
    const ggml_tensor * reshape = cgraph->nodes[i + 5];
    const ggml_tensor * add     = cgraph->nodes[i + 6];
    const ggml_tensor * scale   = cgraph->nodes[i + 7];

    if (concat->op != GGML_OP_CONCAT || v_last->op != GGML_OP_VIEW || v_cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            conv->op != GGML_OP_SSM_CONV || reshape->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD || scale->op != GGML_OP_SCALE) {
        return -1;
    }

    const ggml_tensor * past = concat->src[0];
    const ggml_tensor * x    = concat->src[1];
    const ggml_tensor * w    = conv->src[1];
    const int64_t n_cols = past->ne[0];
    const int64_t nc     = concat->ne[1];

    // one token and one sequence, F32, the window along dim 0
    if (ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 ||
            x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || x->ne[0] != 1 || concat->ne[2] != 1 || concat->ne[3] != 1 ||
            past->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || w->ne[0] != n_cols + 1 || w->ne[1] != nc ||
            n_cols < 1 || n_cols > 3) {
        return -1;
    }
    // the store copies the last n_cols columns of the window into a dense cell
    if (v_last->src[0] != concat || v_last->view_offs != sizeof(float) || v_last->ne[0] != n_cols || v_last->ne[1] != nc ||
            cpy->src[0] != v_last || cpy->src[1] != v_cell || v_cell->type != GGML_TYPE_F32 || !ggml_is_contiguous(v_cell) ||
            ggml_nelements(v_cell) != n_cols*nc) {
        return -1;
    }
    if (conv->src[0] != concat || reshape->src[0] != conv || scale->src[0] != add ||
            (add->src[0] != reshape && add->src[1] != reshape) || ggml_get_op_params_f32(scale, 1) != 0.0f) {
        return -1;
    }
    const ggml_tensor * res = add->src[0] == reshape ? add->src[1] : add->src[0];
    if (res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) || ggml_nelements(res) != nc || !ggml_is_contiguous(scale) ||
            scale->type != GGML_TYPE_F32) {
        return -1;
    }
    // the window and its views stay inside the step
    if (ggml_node_get_use_count(cgraph, i) != 2 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
            ggml_node_get_use_count(cgraph, i + 4) != 1 || ggml_node_get_use_count(cgraph, i + 5) != 1 ||
            ggml_node_get_use_count(cgraph, i + 6) != 1) {
        return -1;
    }
    for (int k = 0; k <= 7; ++k) {
        const ggml_tensor * t = cgraph->nodes[i + k];
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) || ((t->flags & GGML_TENSOR_FLAG_OUTPUT) && k != 3 && k != 7)) {
            return -1;
        }
    }
    // the history and the weights are read across channels, x and the residual element-wise (x as [1, nc] of cur)
    if (check_memory && (ggml_cuda_fusion_overlap(scale, past) || ggml_cuda_fusion_overlap(scale, w) ||
            !ggml_cuda_fusion_elementwise_ok(scale, res) ||
            (ggml_cuda_fusion_overlap(scale, x) && !(scale->data == x->data && x->nb[1] == sizeof(float))))) {
        return -1;
    }
    return i + 7;
}

// a residual ADD right after a conv step (Inkling 2: the layer residual after the attention-out and FFN-out convolutions),
// which the step can write instead of its own output: returns the index of the ADD, or -1
static int ggml_cuda_match_ssm_conv_step_residual(const ggml_cgraph * cgraph, int i, int last, bool check_memory = true) {
    const int k = last + 1;
    if (k >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * scale = cgraph->nodes[last];
    const ggml_tensor * add2  = cgraph->nodes[k];
    if (add2->op != GGML_OP_ADD || (add2->src[0] != scale && add2->src[1] != scale) || !(add2->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return -1;
    }
    const ggml_tensor * res2 = add2->src[0] == scale ? add2->src[1] : add2->src[0];
    if (add2->src[0] == add2->src[1] || res2->type != GGML_TYPE_F32 || add2->type != GGML_TYPE_F32 || !ggml_is_contiguous(res2) ||
            !ggml_is_contiguous(add2) || !ggml_are_same_shape(res2, scale) || !ggml_are_same_shape(add2, scale) ||
            ggml_node_get_use_count(cgraph, last) != 1 || (scale->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    if (check_memory) {
        const ggml_tensor * concat = cgraph->nodes[i];
        const ggml_tensor * cpy    = cgraph->nodes[i + 3];
        const ggml_tensor * conv   = cgraph->nodes[i + 4];
        const ggml_tensor * add    = cgraph->nodes[i + 6];
        const ggml_tensor * past   = concat->src[0];
        const ggml_tensor * x      = concat->src[1];
        const ggml_tensor * res    = add->src[0]->op == GGML_OP_RESHAPE && add->src[0]->src[0] == conv ? add->src[1] : add->src[0];
        // the sum is written where the step's output would have been: the same rules, plus its own residual
        if (ggml_cuda_fusion_overlap(add2, past) || ggml_cuda_fusion_overlap(add2, conv->src[1]) ||
                ggml_cuda_fusion_overlap(add2, cpy->src[1]) || !ggml_cuda_fusion_elementwise_ok(add2, res) ||
                !ggml_cuda_fusion_elementwise_ok(add2, res2) ||
                (ggml_cuda_fusion_overlap(add2, x) && !(add2->data == x->data && x->nb[1] == sizeof(float)))) {
            return -1;
        }
    }
    return k;
}

// one token: a MoE weighted reduction whose result goes only into the one-token conv step right after it (as its
// new column and its residual), optionally with the residual ADD after the step. Returns the index of the last node
// (the step's SCALE or that ADD), or -1. match receives the reduction.
static int ggml_cuda_match_moe_conv_step(const ggml_cgraph * cgraph, int i, ggml_cuda_moe_weighted_reduction_match & match,
        bool check_memory = true) {
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
        return -1;
    }
    const ggml_tensor * md = match.dst;
    if (md->ne[0] != match.experts->ne[0] || ggml_nelements(md) != md->ne[0] || cgraph->nodes[i + match.node_count - 1] != md) {
        return -1; // one token
    }
    // the [1, nc] view of the sum the concatenation takes sits between them
    int k = i + match.node_count;
    while (k < cgraph->n_nodes && (cgraph->nodes[k]->op == GGML_OP_RESHAPE || cgraph->nodes[k]->op == GGML_OP_TRANSPOSE ||
                                   cgraph->nodes[k]->op == GGML_OP_VIEW || cgraph->nodes[k]->op == GGML_OP_PERMUTE)) {
        ++k;
    }
    if (k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_CONCAT) {
        return -1;
    }
    const int last = ggml_cuda_match_ssm_conv_step(cgraph, k, false);
    if (last < 0) {
        return -1;
    }
    const ggml_tensor * concat = cgraph->nodes[k];
    const ggml_tensor * conv   = cgraph->nodes[k + 4];
    const ggml_tensor * add    = cgraph->nodes[k + 6];
    const ggml_tensor * x      = concat->src[1];
    const ggml_tensor * res    = add->src[0]->op == GGML_OP_RESHAPE && add->src[0]->src[0] == conv ? add->src[1] : add->src[0];
    // the step reads the sum as x (a [1, nc] view of it) and as the residual
    if (x->data != md->data || x->nb[1] != sizeof(float) || res->data != md->data || !ggml_is_contiguous(res) ||
            ggml_nelements(res) != ggml_nelements(md) || conv->src[1]->ne[1] != md->ne[0]) {
        return -1;
    }
    int end = last;
    const int last2 = ggml_cuda_match_ssm_conv_step_residual(cgraph, k, last, false);
    if (last2 > 0) {
        end = last2;
    }
    if (check_memory) {
        // read across the step: experts, scale, weights, history, conv weights; written: the sum, the state, the output
        const ggml_tensor * out  = cgraph->nodes[end];
        const ggml_tensor * cell = cgraph->nodes[k + 3]->src[1];
        const ggml_tensor * ins[] = { match.experts, match.expert_scale, match.weights, concat->src[0], conv->src[1] };
        // Upstream 7b74cb92d reads recurrent states in place instead of copying, so the step's state cell and
        // the history window it reads are now views of the same cache tensor. That pair is the rolling state
        // itself -- the kernel loads the window before storing the cell -- so it is not a hazard.
        for (const ggml_tensor * o : { (const ggml_tensor *) md, cell, out }) {
            for (const ggml_tensor * in : ins) {
                if (o == cell && in == concat->src[0]) {
                    continue;
                }
                if (in && ggml_cuda_fusion_overlap(o, in)) {
                    return -1;
                }
            }
        }
        if (ggml_cuda_fusion_overlap(md, cell) || ggml_cuda_fusion_overlap(md, out) || ggml_cuda_fusion_overlap(cell, out)) {
            return -1;
        }
        if (last2 > 0) {
            const ggml_tensor * add2 = cgraph->nodes[last2];
            const ggml_tensor * res2 = add2->src[0] == cgraph->nodes[last] ? add2->src[1] : add2->src[0];
            if (!ggml_cuda_fusion_elementwise_ok(out, res2) || ggml_cuda_fusion_overlap(md, res2) || ggml_cuda_fusion_overlap(cell, res2)) {
                return -1;
            }
        }
    }
    return end;
}

// one token: a BF16 MUL_MAT on one F32 vector (Inkling 2's attention output projection) whose result goes only into the
// one-token conv step right after it, as its new column and residual, optionally with the residual ADD after the step.
// Returns the index of the last node, or -1; k receives the step's CONCAT and step_last its SCALE.
static int ggml_cuda_match_wo_conv(const ggml_cgraph * cgraph, int i, int & k, int & step_last, bool check_memory = true) {
    const ggml_tensor * mm = cgraph->nodes[i];
    const ggml_tensor * x  = mm->src[0];
    const ggml_tensor * y  = mm->src[1];
    if (mm->op != GGML_OP_MUL_MAT || x->type != GGML_TYPE_BF16 || !ggml_is_contiguous(x) || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->ne[0] % 2 != 0 || y->type != GGML_TYPE_F32 || !ggml_is_contiguous(y) || ggml_nrows(y) != 1 ||
            mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) || ggml_nrows(mm) != 1 ||
            (mm->flags & GGML_TENSOR_FLAG_OUTPUT) || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return -1;
    }
    k = i + 1;
    while (k < cgraph->n_nodes && (cgraph->nodes[k]->op == GGML_OP_RESHAPE || cgraph->nodes[k]->op == GGML_OP_TRANSPOSE ||
                                   cgraph->nodes[k]->op == GGML_OP_VIEW || cgraph->nodes[k]->op == GGML_OP_PERMUTE)) {
        ++k;
    }
    if (k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_CONCAT) {
        return -1;
    }
    step_last = ggml_cuda_match_ssm_conv_step(cgraph, k, false);
    if (step_last < 0) {
        return -1;
    }
    const ggml_tensor * concat = cgraph->nodes[k];
    const ggml_tensor * conv   = cgraph->nodes[k + 4];
    const ggml_tensor * add    = cgraph->nodes[k + 6];
    const ggml_tensor * cx     = concat->src[1];
    const ggml_tensor * res    = add->src[0]->op == GGML_OP_RESHAPE && add->src[0]->src[0] == conv ? add->src[1] : add->src[0];
    if (cx->data != mm->data || cx->nb[1] != sizeof(float) || res->data != mm->data || !ggml_is_contiguous(res) ||
            ggml_nelements(res) != ggml_nelements(mm) || conv->src[1]->ne[1] != mm->ne[0]) {
        return -1;
    }
    int last = step_last;
    const int last2 = ggml_cuda_match_ssm_conv_step_residual(cgraph, k, step_last, false);
    if (last2 > 0) {
        last = last2;
    }
    if (check_memory) {
        const ggml_tensor * out  = cgraph->nodes[last];
        const ggml_tensor * cell = cgraph->nodes[k + 3]->src[1];
        const ggml_tensor * ins[] = { x, y, concat->src[0], conv->src[1] };
        // Upstream 7b74cb92d reads recurrent states in place instead of copying, so the step's state cell and
        // the history window it reads are now views of the same cache tensor. That pair is the rolling state
        // itself -- the kernel loads the window before storing the cell -- so it is not a hazard.
        for (const ggml_tensor * o : { (const ggml_tensor *) mm, cell, out }) {
            for (const ggml_tensor * in : ins) {
                if (o == cell && in == concat->src[0]) {
                    continue;
                }
                if (ggml_cuda_fusion_overlap(o, in)) {
                    return -1;
                }
            }
        }
        if (ggml_cuda_fusion_overlap(cell, mm) || ggml_cuda_fusion_overlap(cell, out) || !ggml_cuda_fusion_elementwise_ok(out, mm)) {
            return -1;
        }
        if (last2 > 0) {
            const ggml_tensor * add2 = cgraph->nodes[last2];
            const ggml_tensor * res2 = add2->src[0] == cgraph->nodes[step_last] ? add2->src[1] : add2->src[0];
            if (!ggml_cuda_fusion_elementwise_ok(out, res2) || ggml_cuda_fusion_overlap(mm, res2) || ggml_cuda_fusion_overlap(cell, res2)) {
                return -1;
            }
        }
    }
    return last;
}

// the number of consecutive MUL_MAT nodes from i, at most 4, that one mmvf launch can compute: one F32 vector, the
// same src1, 2D contiguous src0 of one type and row length, and no node reading another's result
static int ggml_cuda_mul_mat_vec_f_group(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * first = cgraph->nodes[i];
    const ggml_tensor * src1  = first->src[1];
    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    auto eligible = [&](const ggml_tensor * mm) {
        const ggml_tensor * src0 = mm->src[0];
        return mm->op == GGML_OP_MUL_MAT && mm->src[1] == src1 && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0->type == first->src[0]->type && src0->ne[0] == first->src[0]->ne[0] && src0->nb[1] == first->src[0]->nb[1] &&
            src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0) &&
            mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) && !ggml_cuda_op_mul_mat_use_fwht(mm) &&
            ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, 1, false);
    };

    if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || ggml_nrows(src1) != 1 || !eligible(first)) {
        return 1;
    }

    int n = 1;
    while (n < 4 && i + n < cgraph->n_nodes) {
        const ggml_tensor * mm = cgraph->nodes[i + n];
        if (!eligible(mm)) {
            break;
        }
        bool reads_group = false;
        for (int k = 0; k < n; ++k) {
            reads_group |= mm->src[0] == cgraph->nodes[i + k] || mm->src[0]->view_src == cgraph->nodes[i + k];
        }
        if (reads_group) {
            break;
        }
        ++n;
    }
    return n;
}


// hc_mix in GGML_CUDA_RDNA4_OFF
static bool hc_mix_fusion_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_HC_MIX, ggml_cuda_info().devices[device].cc);
}

// qwen4exp build_hc_mix with the combined down+inject matmul, nodes i..i+10:
//   RMS_NORM MUL RESHAPE RESHAPE MUL_MAT SCALE VIEW UNARY(SILU) MUL_MAT RESHAPE DSV4_HC_PRE
// Outputs that must still be written: the SCALE (its inject rows feed the combine later) and DSV4_HC_PRE; the MUL
// (normalized streams) is written too, hc_pre reads it.
static bool ggml_cuda_match_qwen4_hc_mix(const ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT,
        GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
    constexpr int n = 11;
    if (i + n > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return false;
        }
    }
    const ggml_tensor * rms  = cgraph->nodes[i + 0];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    const ggml_tensor * r2   = cgraph->nodes[i + 2];
    const ggml_tensor * r3   = cgraph->nodes[i + 3];
    const ggml_tensor * down = cgraph->nodes[i + 4];
    const ggml_tensor * sc   = cgraph->nodes[i + 5];
    const ggml_tensor * vw   = cgraph->nodes[i + 6];
    const ggml_tensor * silu = cgraph->nodes[i + 7];
    const ggml_tensor * up   = cgraph->nodes[i + 8];
    const ggml_tensor * r9   = cgraph->nodes[i + 9];
    const ggml_tensor * pre  = cgraph->nodes[i + 10];

    if (mul->src[0] != rms || r2->src[0] != mul || r3->src[0] != r2 || down->src[1] != r2 || sc->src[0] != down ||
        vw->src[0] != sc || silu->src[0] != vw || up->src[1] != silu || r9->src[0] != up ||
        pre->src[0] != r3 || pre->src[1] != r9) {
        return false;
    }
    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || ggml_get_op_params_i32(pre, 1) != 1 ||
        ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }

    const ggml_tensor * x  = rms->src[0];
    const ggml_tensor * wn = mul->src[1];
    const ggml_tensor * wd = down->src[0];
    const ggml_tensor * wu = up->src[0];
    const int64_t E = x->ne[0];
    const int64_t T = x->ne[2];
    const int64_t K = E*HC_MIX_NHC;

    if (x->type != GGML_TYPE_F32 || wn->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 ||
        pre->type != GGML_TYPE_F32 || wd->type != GGML_TYPE_Q8_0 ||
        // up: Q8_0, or Q6_K rows of one block (unsloth's IQ4_XS and IQ2_M quants)
        !(wu->type == GGML_TYPE_Q8_0 || (wu->type == GGML_TYPE_Q6_K && wu->ne[0] == QK_K))) {
        return false;
    }
    if (x->ne[1] != HC_MIX_NHC || x->ne[3] != 1 || T < 1 || T > HC_MIX_MAX_T || (E != 2048 && E != 2560) ||
        x->nb[0] != sizeof(float)) {
        return false;
    }
    if (wn->ne[0] != E || (wn->ne[1] != 1 && wn->ne[1] != HC_MIX_NHC) || wn->ne[2] != 1 || wn->ne[3] != 1 ||
        wn->nb[0] != sizeof(float) || !ggml_is_contiguous(mul) || mul->ne[2] != T) {
        return false;
    }
    const int64_t n_lo = vw->ne[0];
    if (wd->ne[0] != K || wd->ne[1] < n_lo || down->ne[1] != T || vw->view_offs != 0 || vw->ne[1] != T ||
        vw->nb[0] != sizeof(float) || sc->nb[0] != sizeof(float) || (n_lo != 128 && n_lo != 256 && n_lo != 512) ||
        wu->ne[0] != n_lo || wu->ne[1] != K || up->ne[1] != T || pre->ne[0] != E || pre->ne[1] != T ||
        pre->nb[0] != sizeof(float) || wd->nb[0] != sizeof(block_q8_0) || wu->nb[0] != ggml_type_size(wu->type)) {
        return false;
    }
    // the down kernel reads x and gamma as float4
    if ((uintptr_t) x->data % 16 != 0 || x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 ||
        (uintptr_t) wn->data % 16 != 0 || (wn->ne[1] > 1 && wn->nb[1] % 16 != 0)) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, (const int[]) { i + 5, i + 10 }, 2)) {
        return false;
    }

    // the kernels write mul, sc and pre while reading x, the weights and each other
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
        const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    const ggml_tensor * written[] = { mul, sc, pre };
    const ggml_tensor * read[]    = { x, wn, wd, wu };
    for (const ggml_tensor * w : written) {
        for (const ggml_tensor * r : read) {
            if (overlap(w, r)) {
                return false;
            }
        }
    }
    return !overlap(mul, sc) && !overlap(mul, pre) && !overlap(sc, pre);
}

// hc_post_mix in GGML_CUDA_RDNA4_OFF
static bool hc_post_mix_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_HC_POST_MIX, ggml_cuda_info().devices[device].cc);
}

// nodes i..i+2 are SIGMOID SCALE DSV4_HC_POST (no comb) and i+3..i+13 a hyper-connection mix that reads the hc_post's
// output: the mix's down kernel computes the new streams itself. Every down block reads all of the sublayer output,
// the old streams and the post weights, and the graph often puts the hc_post output or the down+inject rows in the
// post weights' memory, so the down kernel writes only scratch memory and the up kernel copies to the graph tensors.
static bool ggml_cuda_match_qwen4_hc_post_mix(const ggml_cgraph * cgraph, int i) {
    if (i + 14 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * sig  = cgraph->nodes[i + 0];
    const ggml_tensor * scl  = cgraph->nodes[i + 1];
    const ggml_tensor * post = cgraph->nodes[i + 2];
    const ggml_tensor * rms  = cgraph->nodes[i + 3];
    if (post->op != GGML_OP_DSV4_HC_POST || rms->op != GGML_OP_RMS_NORM || rms->src[0] != post ||
            post->src[2] != scl || scl->src[0] != sig || post->src[3] != nullptr) {
        return false;
    }
    if (!ggml_cuda_match_qwen4_hc_mix(cgraph, i + 3)) {
        return false;
    }
    const ggml_tensor * xo  = post->src[0];
    const ggml_tensor * res = post->src[1];
    const ggml_tensor * pw  = sig->src[0];
    const int64_t E = post->ne[0];
    const int64_t T = post->ne[2];
    if (xo->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || pw->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
            xo->ne[0] != E || xo->ne[1] != T || xo->ne[2] != 1 || xo->ne[3] != 1 ||
            res->ne[0] != E || res->ne[1] != HC_MIX_NHC || res->ne[2] != T || res->ne[3] != 1 ||
            pw->ne[0] != HC_MIX_NHC || pw->ne[1] != T || pw->ne[2] != 1 || pw->ne[3] != 1 ||
            xo->nb[0] != sizeof(float) || res->nb[0] != sizeof(float) || post->nb[0] != sizeof(float) ||
            pw->nb[0] % sizeof(float) != 0 || pw->nb[1] % sizeof(float) != 0) {
        return false;
    }
    // float4 loads and stores
    if ((uintptr_t) xo->data % 16 != 0 || xo->nb[1] % 16 != 0 || (uintptr_t) res->data % 16 != 0 ||
            res->nb[1] % 16 != 0 || res->nb[2] % 16 != 0 || (uintptr_t) post->data % 16 != 0 ||
            post->nb[1] % 16 != 0 || post->nb[2] % 16 != 0) {
        return false;
    }
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
        const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    // the down kernel writes only scratch memory; the up kernel then writes post, sc and pre (checked by the mix
    // matcher against each other and the weights) while reading scratch memory and the up weights
    return !overlap(post, cgraph->nodes[i + 3 + 8]->src[0]);
}

// hc_pre_q8 in GGML_CUDA_RDNA4_OFF
static bool hc_pre_q8_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_HC_PRE_Q8, ggml_cuda_info().devices[device].cc);
}

// The first quantized matmul after node `from` that reads all of t (the same memory, contiguous, rows of t->ne[0]) through
// mul_mat_vec_q's q8_1 input: its src1, or nullptr. Stops at a node that writes t's memory. A slot published for it
// is only a cache entry: if the matmul takes another path or never comes, nothing reads it.
static const ggml_tensor * ggml_cuda_find_q8_consumer(const ggml_cgraph * cgraph, int from, const ggml_tensor * t, int max_scan,
        int64_t max_rows = SHEXP_GATE_MAX_T) {
    const char * b = (const char *) t->data;
    const char * e = b + ggml_nbytes(t);
    for (int k = from + 1; k < cgraph->n_nodes && k <= from + max_scan; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if ((n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) && n->src[1]->data == t->data) {
            const ggml_tensor * s1 = n->src[1];
            if (!ggml_is_quantized(n->src[0]->type)) {
                continue;   // an f32/bf16 matmul (the MoE router) reads it as is
            }
            if (s1->type == GGML_TYPE_F32 && ggml_is_contiguous(s1) && ggml_nbytes(s1) == ggml_nbytes(t) &&
                    s1->ne[0] == t->ne[0] && ggml_nrows(s1) <= max_rows) {
                return s1;
            }
            return nullptr;
        }
        if (!ggml_cuda_is_view_or_noop(n) && n->data != nullptr) {
            const char * nb = (const char *) n->data;
            if (nb < e && b < nb + ggml_nbytes(n)) {
                return nullptr;
            }
        }
    }
    return nullptr;
}

// q8_out in GGML_CUDA_RDNA4_OFF
static bool mmvq_q8_out_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_Q8_OUT, ggml_cuda_info().devices[device].cc);
}

// a q8_1 cache slot for the matmul that reads the GLU output next, or nullptr
static void * ggml_cuda_glu_q8_out(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int glu_idx) {
    const ggml_tensor * glu = cgraph->nodes[glu_idx];
    if (!mmvq_q8_out_enabled(cuda_ctx->device) || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            glu->ne[0] % MATRIX_ROW_PADDING != 0 || ggml_nelements(glu)/QK8_1 > ggml_cuda_q8_1_cache::N_COUNTERS ||
            cuda_ctx->q8_1_cache.counters == nullptr) {
        return nullptr;
    }
    const ggml_tensor * s1 = ggml_cuda_find_q8_consumer(cgraph, glu_idx, glu, 64, 64);
    if (s1 == nullptr) {
        return nullptr;
    }
    const size_t size = ggml_nrows(s1) * (s1->ne[0]/QK8_1) * sizeof(block_q8_1);
    return cuda_ctx->q8_1_cache.reserve(s1, s1->ne[0], size, cuda_ctx->stream());
}

// norm_q8 in GGML_CUDA_RDNA4_OFF: RMS_NORM * w writes the q8_1 input of the quantized matmul that reads it next (the
// layer norms before attention/GDN and the FFN of dense models), or nullptr
static void * ggml_cuda_norm_q8_out(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int mul_idx) {
    const ggml_tensor * mul = cgraph->nodes[mul_idx];
    if (!ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_NORM_Q8, ggml_cuda_info().devices[cuda_ctx->device].cc) ||
            !cuda_ctx->q8_1_cache.enabled || mul->ne[0] % MATRIX_ROW_PADDING != 0 ||
            !ggml_cuda_rms_norm_q8_supported(cgraph->nodes[mul_idx - 1], mul)) {
        return nullptr;
    }
    const ggml_tensor * s1 = ggml_cuda_find_q8_consumer(cgraph, mul_idx, mul, 32, 8);
    if (s1 == nullptr) {
        return nullptr;
    }
    const size_t size = ggml_nrows(s1) * (s1->ne[0]/QK8_1) * sizeof(block_q8_1);
    return cuda_ctx->q8_1_cache.reserve(s1, s1->ne[0], size, cuda_ctx->stream());
}

// kpool in GGML_CUDA_RDNA4_OFF
static bool kpool_fusion_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_KPOOL, ggml_cuda_info().devices[device].cc);
}

// the tensor under a chain of views/reshapes
static const ggml_tensor * ggml_cuda_view_base(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// qwen4exp build_qsa_sel cache update, compute nodes from i (views and reshapes in between):
//   FILL CONCAT(k_raw, fill) SET_ROWS(cache rows) GET_ROWS(cache raw half) CONT ADD*(kpool-1) SCALE RMS_NORM MUL ROPE
//   SET_ROWS(cache pooled half)
struct qwen4_kpool_match {
    int cc, sr1, gr, sc, rms, mul, rope, sr2, kpool;
};

static bool ggml_cuda_match_qwen4_kpool(const ggml_cgraph * cgraph, int i, qwen4_kpool_match & m) {
    int idx[24];
    int n = 0;
    for (int k = i; k < cgraph->n_nodes && k < i + 64 && n < 24; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        idx[n++] = k;
        if (t->op == GGML_OP_SET_ROWS && n > 3) {
            break;
        }
    }
    auto N = [&](int j) { return cgraph->nodes[idx[j]]; };
    if (n < 12) {
        return false;
    }
    const ggml_tensor * fill = N(0), * concat = N(1), * sr1 = N(2), * gr = N(3), * cont = N(4);
    if (fill->op != GGML_OP_FILL || concat->op != GGML_OP_CONCAT || sr1->op != GGML_OP_SET_ROWS || gr->op != GGML_OP_GET_ROWS ||
            cont->op != GGML_OP_CONT) {
        return false;
    }
    int j = 5;
    const ggml_tensor * prev = cont;
    while (j < n && N(j)->op == GGML_OP_ADD) {
        if (N(j)->src[0] != prev) {
            return false;
        }
        prev = N(j++);
    }
    const int kpool = j - 4;   // CONT + (kpool - 1) ADDs
    if (n != j + 5 || kpool < 2) {
        return false;
    }
    const ggml_tensor * sc = N(j), * rms = N(j + 1), * mul = N(j + 2), * rope = N(j + 3), * sr2 = N(j + 4);
    if (sc->op != GGML_OP_SCALE || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE ||
            sr2->op != GGML_OP_SET_ROWS) {
        return false;
    }
    const int64_t D = 128;
    const ggml_tensor * kraw  = concat->src[0];
    const ggml_tensor * cache = ggml_cuda_view_base(sr1);
    // CONCAT(k_raw [D, T], FILL [D, T]) along dim 0
    if (concat->src[1] != fill || ggml_get_op_params_i32(concat, 0) != 0 || kraw->type != GGML_TYPE_F32 || kraw->ne[0] != D ||
            kraw->nb[0] != sizeof(float) || kraw->ne[2] != 1 || kraw->ne[3] != 1 || fill->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(fill, kraw) || kraw->ne[1] < 1 || kraw->ne[1] > SHEXP_GATE_MAX_T) {
        return false;
    }
    // SET_ROWS of the concat (as [2D, T]) into f16 cache rows
    const ggml_tensor * s1src = sr1->src[0];
    if (sr1->type != GGML_TYPE_F16 || s1src->data != concat->data || s1src->ne[0] != 2*D || s1src->ne[1] != kraw->ne[1] ||
            ggml_nrows(s1src) != kraw->ne[1] || sr1->ne[0] != 2*D || sr1->nb[0] != sizeof(half) ||
            (sr1->src[1]->type != GGML_TYPE_I64 && sr1->src[1]->type != GGML_TYPE_I32) ||
            ggml_nelements(sr1->src[1]) != kraw->ne[1]) {
        return false;
    }
    // GET_ROWS (f16 -> f32) of the raw half of the same cache, kpool*n_new I32 indices
    const ggml_tensor * gsrc = gr->src[0];
    const int64_t n_new = ggml_nelements(gr->src[1]) / kpool;
    if (gr->type != GGML_TYPE_F32 || gsrc->type != GGML_TYPE_F16 || ggml_cuda_view_base(gsrc) != cache || gsrc->data != sr1->data ||
            gsrc->ne[0] != D || gsrc->nb[0] != sizeof(half) || gsrc->nb[1] != sr1->nb[1] || gr->src[1]->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(gr->src[1]) || !ggml_is_contiguous(gr) || ggml_nelements(gr->src[1]) != kpool*n_new ||
            n_new < 1 || n_new > 64) {
        return false;
    }
    // CONT and the ADDs read slice m of gr viewed as [D, kpool, n_new]
    auto is_slice = [&](const ggml_tensor * v, int mm) {
        return ggml_cuda_view_base(v) == gr && v->type == GGML_TYPE_F32 && v->ne[0] == D && v->ne[1] == n_new &&
            v->nb[0] == sizeof(float) && v->nb[1] == (size_t) (D*kpool*sizeof(float)) &&
            (const char *) v->data == (const char *) gr->data + mm*D*sizeof(float);
    };
    if (!is_slice(cont->src[0], 0) || !ggml_is_contiguous(cont)) {
        return false;
    }
    for (int mm = 1; mm < kpool; ++mm) {
        const ggml_tensor * a = N(4 + mm);
        if (!is_slice(a->src[1], mm) || !ggml_are_same_shape(a, cont) || !ggml_is_contiguous(a)) {
            return false;
        }
    }
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    if (sc->src[0] != prev || rms->src[0] != sc || (mul->src[0] != rms && mul->src[1] != rms) || w->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w) || ggml_nelements(w) != D || (uintptr_t) w->data % 16 != 0 ||
            !ggml_is_contiguous(sc) || !ggml_is_contiguous(rms) || !ggml_is_contiguous(mul)) {
        return false;
    }
    // ROPE (multi, forward, no freq factors) of mul as [D, 1, n_new] with mrope positions
    const ggml_tensor * rsrc = rope->src[0];
    const int mode = ggml_get_op_params_i32(rope, 2);
    if (rsrc->data != mul->data || rsrc->ne[0] != D || rsrc->ne[1] != 1 || rsrc->ne[2] != n_new || rsrc->ne[3] != 1 ||
            !ggml_is_contiguous(rsrc) || rope->src[2] != nullptr || !(mode & GGML_ROPE_TYPE_MROPE) || mode == GGML_ROPE_TYPE_VISION ||
            (mode & GGML_ROPE_TYPE_NEOX) || rope->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope) ||
            rope->src[1]->type != GGML_TYPE_I32 || ggml_nelements(rope->src[1]) < 4*n_new) {
        return false;
    }
    // SET_ROWS of the rope result ([D, n_new]) into the pooled half of the same cache
    const ggml_tensor * s2src = sr2->src[0];
    if (sr2->type != GGML_TYPE_F16 || ggml_cuda_view_base(sr2) != cache || s2src->data != rope->data || s2src->ne[0] != D ||
            s2src->ne[1] != n_new || ggml_nrows(s2src) != n_new || sr2->ne[0] != D || sr2->nb[0] != sizeof(half) ||
            (sr2->src[1]->type != GGML_TYPE_I64 && sr2->src[1]->type != GGML_TYPE_I32) || ggml_nelements(sr2->src[1]) != n_new ||
            sr2->nb[1] != sr1->nb[1]) {
        return false;
    }
    // the whole node range (views included): the cache writes and the views of tensors from outside are outputs
    const int first = i, last = idx[n - 1];
    if (last - first + 1 > 48) {
        return false;
    }
    int     all[48];
    ggml_op ops[48];
    int     outs[48];
    int     n_all = 0, n_out = 0;
    for (int k = first; k <= last; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        all[n_all] = k;
        ops[n_all++] = t->op;
        bool out = k == idx[2] || k == last;
        if (!out && t->view_src) {
            bool inside = false;
            for (int q = first; q < k; ++q) {
                inside = inside || cgraph->nodes[q] == t->view_src;
            }
            out = !inside;
        }
        if (out) {
            outs[n_out++] = k;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, all, n_all, ops, outs, n_out)) {
        return false;
    }
    m = { idx[1], idx[2], idx[3], idx[j], idx[j + 1], idx[j + 2], idx[j + 3], idx[n - 1], kpool };
    return true;
}

// shexp_gate in GGML_CUDA_RDNA4_OFF
static bool shexp_gate_fusion_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_SHEXP_GATE, ggml_cuda_info().devices[device].cc);
}

// the block size launch_mul_mat_vec_f picks for a row of ncols on a 32-wide warp, max 256
static int ggml_cuda_mmvf_block_size(int64_t ncols) {
    int64_t best = 32, niter_best = (ncols + 63) / 64;
    for (int64_t bs = 64; bs <= 256; bs += 32) {
        const int64_t niter = (ncols + 2*bs - 1) / (2*bs);
        if (niter < niter_best) {
            niter_best = niter;
            best       = bs;
        }
    }
    return (int) best;
}

// a and b address the same elements in the same layout (strides of size-1 dims do not matter): a fused kernel
// that reads each element before writing the same element may then write in place over b
static bool ggml_cuda_is_exact_alias(const ggml_tensor * a, const ggml_tensor * b) {
    if (a->data != b->data || a->type != b->type) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (a->ne[i] != b->ne[i] || (a->ne[i] > 1 && a->nb[i] != b->nb[i])) {
            return false;
        }
    }
    return true;
}

static bool ggml_cuda_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
    const char * b0 = (const char *) b->data, * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

// qwen4exp shared expert, nodes i..i+3: MUL_MAT(w_gate f32 [n_embd, 1], x) -> UNARY(SIGMOID) -> MUL(shexp, gate)
// -> ADD(moe, gated). Only the ADD is read later.
static bool ggml_cuda_match_qwen4_shexp_gate(const ggml_cgraph * cgraph, int i, const ggml_tensor *& shexp, const ggml_tensor *& moe) {
    static constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    if (i + 4 > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < 4; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return false;
        }
    }
    const ggml_tensor * mm  = cgraph->nodes[i + 0];
    const ggml_tensor * sig = cgraph->nodes[i + 1];
    const ggml_tensor * mul = cgraph->nodes[i + 2];
    const ggml_tensor * add = cgraph->nodes[i + 3];
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * x   = mm->src[1];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) || w->ne[0] % 2 != 0 ||
            x->ne[0] != w->ne[0] || x->ne[1] < 1 || x->ne[1] > SHEXP_GATE_MAX_T || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || x->nb[1] % (2*sizeof(float)) != 0 ||
            ggml_cuda_mmvf_block_size(w->ne[0]) != 256) {
        return false;
    }
    const int64_t n = w->ne[0], T = x->ne[1];
    shexp = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    moe   = add->src[0] == mul ? add->src[1] : add->src[0];
    if ((mul->src[0] != sig && mul->src[1] != sig) || (add->src[0] != mul && add->src[1] != mul)) {
        return false;
    }
    // the unfused MUL is shexp*gate and the ADD moe+gated; both orders round the same
    auto is_rows = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == n && t->ne[1] == T && t->ne[2] == 1 && t->ne[3] == 1 &&
            t->nb[0] == sizeof(float);
    };
    if (!is_rows(shexp) || !is_rows(moe) || !is_rows(add) || mm->ne[0] != 1 || mm->ne[1] != T) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, (const int[]) { i + 3 }, 1)) {
        return false;
    }
    // element-wise inputs may be written in place (same address and strides); the dot product's input may not be touched
    auto inplace_ok = [&](const ggml_tensor * src) {
        return !ggml_cuda_ranges_overlap(add, src) || (add->data == src->data && add->nb[1] == src->nb[1]);
    };
    if (ggml_cuda_ranges_overlap(add, x) || ggml_cuda_ranges_overlap(add, w) || !inplace_ok(shexp) || !inplace_ok(moe)) {
        return false;
    }
    return true;
}

// moe9 in GGML_CUDA_RDNA4_OFF
static bool moe9_fusion_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_MOE9, ggml_cuda_info().devices[device].cc);
}

struct qwen4_moe9_match {
    const ggml_tensor * up_id = nullptr, * gate_w = nullptr, * down_id = nullptr, * weights = nullptr;
    const ggml_tensor * sh_up_w = nullptr, * sh_gate_w = nullptr, * sh_down_w = nullptr, * gate_inp_w = nullptr, * gate_inp_x = nullptr;
    ggml_tensor * dst = nullptr;
    ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU;
    int last = 0;
    bool alias = false;
};

// MUL_MAT_ID gate, up, GLU, down; the weighted sum of the experts (MUL, n_used VIEWs, n_used - 1 ADDs); MUL_MAT shared
// gate, up, GLU, down; the shared-expert gate (MUL_MAT, SIGMOID, MUL, ADD); 1 to 3 tokens
static bool ggml_cuda_match_qwen4_moe9(const ggml_cgraph * cgraph, int i, int cc, qwen4_moe9_match & m) {
    if (i + 7 >= cgraph->n_nodes) {
        return false;
    }
    // with routed and shared weights of one type, graph_optimize moves the shared gate/up/GLU up behind the routed
    // ones (ggml_cuda_match_shared_expert): then the order is routed gate/up/GLU, shared gate/up/GLU, routed down,
    // the weighted sum, shared down, gate; otherwise routed gate/up/GLU/down, the weighted sum, shared gate/up/GLU/down
    const bool rot = cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT;
    const int  down_i = rot ? i + 6 : i + 3;
    const ggml_tensor * a = cgraph->nodes[i], * b = cgraph->nodes[i + 1];
    const ggml_tensor * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[down_i];
    if (a->op != GGML_OP_MUL_MAT_ID || b->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU || down->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (!((gate == a && up == b) || (gate == b && up == a)) || !ggml_cuda_should_fuse_mul_mat(up, gate, glu) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(gate, 0) || ggml_get_src_scale(down, 0)) {
        return false;
    }
    const ggml_tensor * x   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const ggml_tensor * uw = up->src[0], * gw = gate->src[0], * dw = down->src[0];
    if (gate->src[1] != x || gate->src[2] != ids || down->src[1] != glu || down->src[2] != ids ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[1] != 1 || x->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->ne[1] != x->ne[2] || ids->ne[0] > 8 ||
            uw->type != gw->type || !ggml_are_same_stride(uw, gw) || !ggml_are_same_shape(uw, gw) ||
            !ggml_is_contiguous(uw) || !ggml_is_contiguous(dw) || uw->ne[3] != 1 || dw->ne[3] != 1 ||
            dw->ne[0] != uw->ne[1] || dw->ne[1] != uw->ne[0] || dw->ne[2] != uw->ne[2] ||
            uw->op != GGML_OP_NONE || dw->op != GGML_OP_NONE || gw->op != GGML_OP_NONE ||
            !ggml_is_contiguous(glu) || !ggml_is_contiguous(down) || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    const int64_t n_embd = uw->ne[0], n_ff = uw->ne[1];
    const int64_t T = x->ne[2];

    ggml_cuda_moe_weighted_reduction_match r;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, down_i + 1, r) || r.experts != down || r.expert_scale != nullptr ||
            r.weights->ne[1] != ids->ne[0] || r.weights->ne[2] != T) {
        return false;
    }
    const int j       = down_i + 1 + r.node_count;   // first node after the weighted sum
    const int sa_i    = rot ? i + 3 : j;
    const int sdown_i = rot ? j : j + 3;
    const int gate_i  = sdown_i + 1;                 // shared expert gate: MUL_MAT, SIGMOID, MUL, ADD
    if (gate_i + 4 > cgraph->n_nodes || gate_i + 4 - i >= 32) {
        return false;
    }
    const ggml_tensor * sa = cgraph->nodes[sa_i], * sb = cgraph->nodes[sa_i + 1];
    const ggml_tensor * sglu = cgraph->nodes[sa_i + 2], * sdown = cgraph->nodes[sdown_i];
    if (sa->op != GGML_OP_MUL_MAT || sb->op != GGML_OP_MUL_MAT || sglu->op != GGML_OP_GLU || sdown->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * sgate = sglu->src[0];
    const ggml_tensor * sup   = sglu->src[1];
    if (!((sgate == sa && sup == sb) || (sgate == sb && sup == sa)) || !ggml_cuda_should_fuse_mul_mat(sup, sgate, sglu) ||
            ggml_get_src_scale(sup, 0) || ggml_get_src_scale(sgate, 0) || ggml_get_src_scale(sdown, 0) ||
            ggml_get_glu_op(sglu) != ggml_get_glu_op(glu) ||
            ggml_get_op_params_f32(sglu, 3) != ggml_get_op_params_f32(glu, 3)) {
        return false;
    }
    const ggml_tensor * sx = sup->src[1];
    const ggml_tensor * suw = sup->src[0], * sgw = sgate->src[0], * sdw = sdown->src[0];
    if (sgate->src[1] != sx || sdown->src[1] != sglu || sx->data != x->data || sx->type != GGML_TYPE_F32 ||
            sx->ne[0] != n_embd || sx->ne[1] != T || !ggml_is_contiguous(sx) ||
            suw->type != sgw->type || suw->type != sdw->type || !ggml_are_same_shape(suw, sgw) ||
            !ggml_is_matrix(suw) || !ggml_is_matrix(sdw) || !ggml_is_contiguous(suw) || !ggml_is_contiguous(sgw) ||
            !ggml_is_contiguous(sdw) || suw->ne[0] != n_embd || suw->ne[1] != n_ff || sdw->ne[0] != n_ff || sdw->ne[1] != n_embd ||
            suw->op != GGML_OP_NONE || sgw->op != GGML_OP_NONE || sdw->op != GGML_OP_NONE) {
        return false;
    }
    if (!ggml_cuda_qwen4_moe9_supported(cc, uw->type, dw->type, suw->type, n_embd, n_ff, (int) T)) {
        return false;
    }

    const ggml_tensor * shexp = nullptr;
    const ggml_tensor * moe   = nullptr;
    if (!ggml_cuda_match_qwen4_shexp_gate(cgraph, gate_i, shexp, moe) || shexp != sdown || moe != r.dst) {
        return false;
    }
    const ggml_tensor * gmm = cgraph->nodes[gate_i];
    if (gmm->src[1]->data != x->data || gmm->src[0]->ne[0] != n_embd || gmm->src[1]->ne[1] != T) {
        return false;
    }

    const int count = gate_i + 4 - i;
    ggml_op ops[32];
    for (int k = 0; k < count; ++k) {
        ops[k] = cgraph->nodes[i + k]->op;
    }
    const int out = gate_i + 3;
    if (!ggml_can_fuse_subgraph(cgraph, i, count, ops, &out, 1)) {
        return false;
    }

    m.up_id = up; m.gate_w = gw; m.down_id = down; m.weights = r.weights;
    m.sh_up_w = suw; m.sh_gate_w = sgw; m.sh_down_w = sdw;
    m.gate_inp_w = gmm->src[0]; m.gate_inp_x = gmm->src[1];
    m.dst = cgraph->nodes[out];
    m.glu_op = ggml_get_glu_op(glu);
    m.last = out;
    m.alias = ggml_cuda_ranges_overlap(m.dst, m.gate_inp_x) || ggml_cuda_ranges_overlap(m.dst, m.gate_inp_w) ||
              ggml_cuda_ranges_overlap(m.dst, m.weights);
    if (m.alias && T > 1) {
        return false;  // the reduction runs one block per token, which could overwrite another token's inputs
    }
    return true;
}

// gdn_prep in GGML_CUDA_RDNA4_OFF
static bool gdn_prep_fusion_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_GDN_PREP, ggml_cuda_info().devices[device].cc);
}

// gdn_conv in GGML_CUDA_RDNA4_OFF
static bool gdn_conv_fusion_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_GDN_CONV, ggml_cuda_info().devices[device].cc);
}

// attn_gate in GGML_CUDA_RDNA4_OFF
static bool attn_gate_fusion_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_ATTN_GATE, ggml_cuda_info().devices[device].cc);
}

// qwen4exp gated attention output: CONT(view of the gate half of Qcur_full, [ne0, heads, T]) UNARY(SIGMOID) MUL(attn,
// sig), then, after views, the attn_output MUL_MAT reading the result (mm = -1 if not found)
struct qwen4_attn_gate_match {
    int mm;
};

static bool ggml_cuda_match_qwen4_attn_gate(const ggml_cgraph * cgraph, int i, qwen4_attn_gate_match & m) {
    const int n = cgraph->n_nodes;
    if (i + 2 >= n) {
        return false;
    }
    const ggml_tensor * cont = cgraph->nodes[i];
    const ggml_tensor * sig  = cgraph->nodes[i + 1];
    const ggml_tensor * mul  = cgraph->nodes[i + 2];
    if (cont->op != GGML_OP_CONT || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            sig->src[0] != cont || mul->op != GGML_OP_MUL || (mul->src[0] != sig && mul->src[1] != sig)) {
        return false;
    }
    const ggml_tensor * g = cont->src[0];
    const ggml_tensor * a = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const int64_t C = g->ne[0]*g->ne[1];
    if (g->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || a == sig ||
            g->ne[3] != 1 || g->nb[0] != sizeof(float) || g->ne[0] % 4 != 0 || g->nb[1] % 16 != 0 || g->nb[2] % 16 != 0 ||
            !ggml_cuda_is_aligned(g, 16) || g->nb[1] < (size_t) g->ne[0]*sizeof(float) || C % QK8_1 != 0 ||
            g->ne[2] > SHEXP_GATE_MAX_T || C*g->ne[2] > INT_MAX/2 ||
            !ggml_is_contiguous(cont) || !ggml_is_contiguous(sig) || !ggml_is_contiguous(mul) || !ggml_is_contiguous(a) ||
            !ggml_are_same_shape(a, cont) || !ggml_are_same_shape(mul, cont) || a->ne[0] != C ||
            (uintptr_t) a->data % 16 != 0 || (uintptr_t) mul->data % 16 != 0 ||
            // each thread reads its 4 values of g and a before writing the same 4: an exact alias is safe
            (ggml_cuda_ranges_overlap(mul, g) && !ggml_cuda_is_exact_alias(mul, g)) ||
            (ggml_cuda_ranges_overlap(mul, a) && !ggml_cuda_is_exact_alias(mul, a))) {
        return false;
    }
    const ggml_op ops[] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
    const int idxs[] = { i, i + 1, i + 2 };
    const int out    = i + 2;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, &out, 1)) {
        return false;
    }
    m.mm = -1;
    for (int k = i + 3; k < n && k < i + 6; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * b = t->src[1];
            if ((b == mul || b->view_src == mul) && b->data == mul->data && b->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(b) && ggml_nelements(b) == ggml_nelements(mul) && b->ne[2] == 1 && b->ne[3] == 1 &&
                    b->ne[0] == C && C % MATRIX_ROW_PADDING == 0 && ggml_is_quantized(t->src[0]->type)) {
                m.mm = k;
            }
            break;
        }
        if (!ggml_cuda_is_view_or_noop(t)) {
            break;
        }
    }
    return true;
}

// gdn_out in GGML_CUDA_RDNA4_OFF
static bool gdn_out_fusion_enabled(int device) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_GDN_OUT, ggml_cuda_info().devices[device].cc);
}

// GDN output, build_norm_gated: RMS_NORM(x) MUL(., w) [views] UNARY(SIGMOID, z) MUL(norm, sig) (qwen4exp), or
// UNARY(SILU, z) (qwen35, qwen35moe, qwen3next), on 128-wide
// rows; then, after views, the ssm_out MUL_MAT reading the result (mm = -1 if not found: the fusion runs without
// writing the q8_1 copy)
struct qwen4_gdn_out_match {
    int sig, mul, mm;
    int pre;   // qwen35: the z projection (MUL_MAT) the graph places between the norm and the gate, run first; -1 if none
};

static bool ggml_cuda_match_qwen4_gdn_out(const ggml_cgraph * cgraph, int i, qwen4_gdn_out_match & m) {
    const int n = cgraph->n_nodes;
    if (i + 3 >= n) {
        return false;
    }
    const ggml_tensor * rn = cgraph->nodes[i];
    const ggml_tensor * mw = cgraph->nodes[i + 1];
    if (rn->op != GGML_OP_RMS_NORM || mw->op != GGML_OP_MUL || (mw->src[0] != rn && mw->src[1] != rn)) {
        return false;
    }
    int j = i + 2;
    m.pre = -1;
    while (j < n && j < i + 8) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            ++j;
        } else if (t->op == GGML_OP_MUL_MAT && m.pre < 0) {
            m.pre = j++;
        } else {
            break;
        }
    }
    if (j + 1 >= n) {
        return false;
    }
    const ggml_tensor * sig = cgraph->nodes[j];
    const ggml_tensor * mul = cgraph->nodes[j + 1];
    if (sig->op != GGML_OP_UNARY ||
            (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID && ggml_get_unary_op(sig) != GGML_UNARY_OP_SILU) ||
            mul->op != GGML_OP_MUL ||
            !((mul->src[0] == mw && mul->src[1] == sig) || (mul->src[0] == sig && mul->src[1] == mw))) {
        return false;
    }
    m.sig = j;
    m.mul = j + 1;
    const ggml_tensor * x = rn->src[0];
    const ggml_tensor * w = mw->src[0] == rn ? mw->src[1] : mw->src[0];
    const ggml_tensor * z = sig->src[0];
    if (m.pre >= 0) {
        // the matmul must produce z (seen through views) and must not read the norm or overwrite x or w, which the
        // fused kernel reads after it
        const ggml_tensor * pre = cgraph->nodes[m.pre];
        const ggml_tensor * zb  = z;
        while (zb->view_src && zb != pre) {
            zb = zb->view_src;
        }
        if (zb != pre || pre->src[0] == rn || pre->src[0] == mw || pre->src[1] == rn || pre->src[1] == mw ||
                ggml_cuda_ranges_overlap(pre, x) || ggml_cuda_ranges_overlap(pre, w)) {
            return false;
        }
    }
    if (x->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || rn->type != GGML_TYPE_F32 ||
            mw->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            x->ne[0] != 128 || x->nb[0] != sizeof(float) || !ggml_cuda_is_aligned(x, 16) ||
            z->nb[0] != sizeof(float) || !ggml_cuda_is_aligned(z, 16) || !ggml_are_same_shape(x, z) ||
            !ggml_is_contiguous(w) || ggml_nelements(w) != 128 || w->ne[0] != 128 || (uintptr_t) w->data % 16 != 0 ||
            !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, x) || (uintptr_t) mul->data % 16 != 0 ||
            x->ne[1]*x->ne[2]*x->ne[3] > 64*SHEXP_GATE_MAX_T || x->ne[2]*x->ne[3] > SHEXP_GATE_MAX_T ||
            // each lane reads its 4 values of x and z before writing the same 4: an exact alias is safe
            (ggml_cuda_ranges_overlap(mul, x) && !ggml_cuda_is_exact_alias(mul, x)) ||
            (ggml_cuda_ranges_overlap(mul, z) && !ggml_cuda_is_exact_alias(mul, z)) || ggml_cuda_ranges_overlap(mul, w)) {
        return false;
    }
    const ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int idxs[] = { i, i + 1, m.sig, m.mul };
    const int out    = m.mul;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &out, 1)) {
        return false;
    }
    // the matmul: src1 a reshape/view of the whole result, [128*H, rows], no padding needed
    m.mm = -1;
    for (int k = m.mul + 1; k < n && k < m.mul + 4; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * b = t->src[1];
            if ((b == mul || b->view_src == mul) && b->data == mul->data && b->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(b) && ggml_nelements(b) == ggml_nelements(mul) && b->ne[2] == 1 && b->ne[3] == 1 &&
                    b->ne[0] % MATRIX_ROW_PADDING == 0 && b->ne[0] % 128 == 0 && b->ne[1] <= SHEXP_GATE_MAX_T &&
                    ggml_is_quantized(t->src[0]->type)) {
                m.mm = k;
            }
            break;
        }
        if (!ggml_cuda_is_view_or_noop(t)) {
            break;
        }
    }
    return true;
}

// qwen4exp q and k l2 norms, nodes i..i+4: RMS_NORM(q view) SCALE VIEW(k) RMS_NORM SCALE, both on 128-wide rows that
// rms_norm_f32 would take on its float4 path (16-byte aligned rows and output)
static bool ggml_cuda_match_qwen4_qk_l2norm(const ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE };
    if (i + 5 > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < 5; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return false;
        }
    }
    const ggml_tensor * qn = cgraph->nodes[i + 0];
    const ggml_tensor * qs = cgraph->nodes[i + 1];
    const ggml_tensor * kv = cgraph->nodes[i + 2];
    const ggml_tensor * kn = cgraph->nodes[i + 3];
    const ggml_tensor * ks = cgraph->nodes[i + 4];
    if (qs->src[0] != qn || kn->src[0] != kv || ks->src[0] != kn ||
            ggml_get_op_params_f32(qs, 1) != 0.0f || ggml_get_op_params_f32(ks, 1) != 0.0f) {
        return false;
    }
    for (const ggml_tensor * n : { qn, kn }) {
        const ggml_tensor * x = n->src[0];
        const ggml_tensor * o = n == qn ? qs : ks;
        if (x->type != GGML_TYPE_F32 || n->type != GGML_TYPE_F32 || o->type != GGML_TYPE_F32 ||
                x->ne[0] != 128 || x->nb[0] != sizeof(float) || !ggml_cuda_is_aligned(x, 16) ||
                (uintptr_t) o->data % 16 != 0 || !ggml_is_contiguous(o) || !ggml_are_same_shape(x, o) ||
                x->ne[2]*x->ne[3] > SHEXP_GATE_MAX_T || ggml_cuda_ranges_overlap(o, x)) {
            return false;
        }
    }
    if (ggml_cuda_ranges_overlap(qs, kv) || ggml_cuda_ranges_overlap(ks, qn->src[0])) {
        return false;
    }
    return ggml_can_fuse_subgraph(cgraph, i, 5, ops, (const int[]) { i + 1, i + 2, i + 4 }, 3);
}

// qwen4exp GDN gate and beta, nodes i..i+5: ADD(alpha, dt) UNARY(SOFTPLUS) MUL(., A) RESHAPE VIEW(beta) UNARY(SIGMOID)
static bool ggml_cuda_match_qwen4_gdn_gate_beta(const ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY };
    if (i + 6 > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < 6; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return false;
        }
    }
    const ggml_tensor * add = cgraph->nodes[i + 0];
    const ggml_tensor * sp  = cgraph->nodes[i + 1];
    const ggml_tensor * mul = cgraph->nodes[i + 2];
    const ggml_tensor * rs  = cgraph->nodes[i + 3];
    const ggml_tensor * bv  = cgraph->nodes[i + 4];
    const ggml_tensor * sg  = cgraph->nodes[i + 5];
    if (ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID ||
            sp->src[0] != add || rs->src[0] != mul || sg->src[0] != bv || (mul->src[0] != sp && mul->src[1] != sp)) {
        return false;
    }
    const ggml_tensor * dt    = add->src[1]->op == GGML_OP_NONE ? add->src[1] : add->src[0];
    const ggml_tensor * alpha = dt == add->src[1] ? add->src[0] : add->src[1];
    const ggml_tensor * A     = mul->src[0] == sp ? mul->src[1] : mul->src[0];
    const int64_t H = alpha->ne[0], T = alpha->ne[1];
    auto is_vec = [&](const ggml_tensor * t) {
        return t->op == GGML_OP_NONE && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == H &&
            ggml_nelements(t) == H;
    };
    if (alpha->op == GGML_OP_NONE || !is_vec(dt) || !is_vec(A) || alpha->type != GGML_TYPE_F32 ||
            alpha->nb[0] != sizeof(float) || alpha->ne[2] != 1 || alpha->ne[3] != 1 || T < 1 || T > SHEXP_GATE_MAX_T ||
            add->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || sg->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(add, alpha) || !ggml_are_same_shape(mul, alpha) || !ggml_is_contiguous(mul) ||
            bv->type != GGML_TYPE_F32 || bv->ne[0] != 1 || bv->ne[1] != H || bv->ne[2] != T || bv->ne[3] != 1 ||
            !ggml_are_same_shape(sg, bv) || !ggml_is_contiguous(sg)) {
        return false;
    }
    for (const ggml_tensor * o : { mul, sg }) {
        if (ggml_cuda_ranges_overlap(o, alpha) || ggml_cuda_ranges_overlap(o, bv)) {
            return false;
        }
    }
    return ggml_can_fuse_subgraph(cgraph, i, 6, ops, (const int[]) { i + 2, i + 3, i + 4, i + 5 }, 4);
}

// qwen4exp GDN convolution step and the q/k l2 norms. Two forms:
//   decode:   CONCAT(state [3, C], x^T [T, C], dim 0)  VIEW(last 3 columns) .. CPY(into the state)  ..  SSM_CONV(concat)
//   rollback: CONCAT(history [C, 3], x [C, T], dim 1)  VIEW(whole window) .. CPY(into the state)  ..
//             TRANSPOSE CONT  SSM_CONV(cont)
// each followed by UNARY(SILU) and VIEW(q) RMS_NORM SCALE VIEW(k) RMS_NORM SCALE on 128-wide heads at the start of the
// silu output. The nodes between the CPY and the convolution's input (the other recurrent states' copies) run first.
struct qwen4_gdn_conv_match {
    int cpy;      // the state update
    int launch;   // where the fused kernel runs: the SSM_CONV, or the CONT before it
    int conv;     // SSM_CONV; the pattern ends at conv + 7
};

static bool ggml_cuda_match_qwen4_gdn_conv_qk(const ggml_cgraph * cgraph, int i, qwen4_gdn_conv_match & m) {
    const ggml_tensor * concat = cgraph->nodes[i];
    if (concat->op != GGML_OP_CONCAT || concat->type != GGML_TYPE_F32 || !ggml_is_contiguous(concat) ||
            concat->ne[2] != 1 || concat->ne[3] != 1) {
        return false;
    }
    const int dim = ggml_get_op_params_i32(concat, 0);
    if (dim != 0 && dim != 1) {
        return false;
    }
    const ggml_tensor * past = concat->src[0];
    const ggml_tensor * x    = concat->src[1];
    const int64_t C = concat->ne[1 - dim];
    const int64_t T = x->ne[dim];
    if (past->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || past->ne[dim] != 3 || past->ne[1 - dim] != C ||
            x->ne[1 - dim] != C || T < 1 || T > SHEXP_GATE_MAX_T || concat->ne[dim] != 3 + T ||
            past->ne[2] != 1 || past->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || C % 128 != 0) {
        return false;
    }
    // the state update: views/reshapes, then CPY(VIEW(concat), state)
    int cp = i + 1;
    while (cp < cgraph->n_nodes && cp < i + 6 && cgraph->nodes[cp]->op != GGML_OP_CPY) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[cp])) {
            return false;
        }
        ++cp;
    }
    if (cp >= cgraph->n_nodes || cgraph->nodes[cp]->op != GGML_OP_CPY) {
        return false;
    }
    const ggml_tensor * cpy  = cgraph->nodes[cp];
    const ggml_tensor * kept = cpy->src[0];
    const ggml_tensor * st   = cpy->src[1];
    int kept_idx = -1;
    for (int j = i + 1; j < cp; ++j) {
        kept_idx = cgraph->nodes[j] == kept ? j : kept_idx;
    }
    if (kept_idx < 0 || kept->op != GGML_OP_VIEW || kept->src[0] != concat || kept->type != GGML_TYPE_F32 ||
            kept->nb[0] != sizeof(float) || kept->nb[1] != concat->nb[1] || kept->ne[2] != 1 || kept->ne[3] != 1 ||
            st->type != GGML_TYPE_F32 || !ggml_is_contiguous(st) || ggml_nelements(st) != ggml_nelements(kept)) {
        return false;
    }
    // the kept columns are the window's last ones
    const int64_t off = (const char *) kept->data - (const char *) concat->data;
    if (dim == 0) {
        if (kept->ne[1] != C || off % sizeof(float) != 0 || off/(int64_t) sizeof(float) + kept->ne[0] != 3 + T) {
            return false;
        }
    } else {
        if (kept->ne[0] != C || off % concat->nb[1] != 0 || off/(int64_t) concat->nb[1] + kept->ne[1] != 3 + T) {
            return false;
        }
    }
    // the history read: the concat operand, or (rollback) the cache the GET_ROWS picks its columns from
    const bool idx = ggml_cuda_qwen4_gdn_conv_indexed(concat);
    if (idx) {
        past = concat->src[0]->src[0];
    }
    // the state is updated in place (each thread reads its channel's whole window before writing its channel's state:
    // safe when every channel's elements stay that channel's) or elsewhere
    bool same = false;
    if (dim == 0) {
        same = st->data == past->data && past->nb[0] == sizeof(float) && past->nb[1] == 3*sizeof(float);
    } else if (idx) {
        const int64_t d = (const char *) st->data - (const char *) past->data;
        same = d >= 0 && d % (C*(int64_t) sizeof(float)) == 0;
    }
    if (!same && ggml_cuda_ranges_overlap(st, past)) {
        return false;
    }
    if (ggml_cuda_ranges_overlap(st, x)) {
        return false;
    }

    // the convolution: on the concat (decode) or on CONT(TRANSPOSE(concat)) (rollback)
    int s = cp + 1;
    while (s < cgraph->n_nodes && s < cp + 64 && cgraph->nodes[s]->op != GGML_OP_SSM_CONV) {
        ++s;
    }
    if (s + 8 > cgraph->n_nodes || cgraph->nodes[s]->op != GGML_OP_SSM_CONV) {
        return false;
    }
    const ggml_tensor * conv = cgraph->nodes[s];
    int launch = s;
    if (dim == 0) {
        if (conv->src[0] != concat) {
            return false;
        }
    } else {
        const ggml_tensor * cont = cgraph->nodes[s - 1];
        const ggml_tensor * tr   = cgraph->nodes[s - 2];
        if (conv->src[0] != cont || cont->op != GGML_OP_CONT || cont->src[0] != tr || tr->op != GGML_OP_TRANSPOSE ||
                tr->src[0] != concat || s - 2 <= cp) {
            return false;
        }
        launch = s - 1;
    }
    const ggml_tensor * silu = cgraph->nodes[s + 1];
    const ggml_tensor * qv   = cgraph->nodes[s + 2];
    const ggml_tensor * kv   = cgraph->nodes[s + 5];
    const ggml_tensor * w    = conv->src[1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv ||
            qv->op != GGML_OP_VIEW || qv->src[0] != silu || kv->op != GGML_OP_VIEW || kv->src[0] != silu ||
            !ggml_cuda_match_qwen4_qk_l2norm(cgraph, s + 3)) {
        return false;
    }
    const int64_t hq = qv->ne[1], hk = kv->ne[1];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || w->nb[0] != sizeof(float) || w->op != GGML_OP_NONE ||
            conv->type != GGML_TYPE_F32 || conv->ne[0] != C || conv->ne[1] != T ||
            silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu) || !ggml_are_same_shape(silu, conv) ||
            hq + hk > C / 128) {
        return false;
    }
    // q and k: heads 0..hq-1 and hq..hq+hk-1 of the silu output, the token stride of silu
    if (qv->data != silu->data || qv->ne[0] != 128 || qv->nb[1] != 128*sizeof(float) || qv->nb[2] != silu->nb[1] ||
            qv->ne[2] != T || kv->ne[0] != 128 || kv->nb[1] != 128*sizeof(float) || kv->nb[2] != silu->nb[1] || kv->ne[2] != T ||
            (const char *) kv->data != (const char *) silu->data + hq*128*sizeof(float)) {
        return false;
    }
    for (const ggml_tensor * o : { (const ggml_tensor *) cgraph->nodes[s + 4], (const ggml_tensor *) cgraph->nodes[s + 7], silu }) {
        if (ggml_cuda_ranges_overlap(o, x) || ggml_cuda_ranges_overlap(o, past) || ggml_cuda_ranges_overlap(o, st)) {
            return false;
        }
    }
    // the nodes between the state update and the convolution's input run before the fused kernel: none may touch the
    // window's inputs, the state or the concat
    for (int j = cp + 1; j < launch; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n) || ggml_is_empty(n)) {
            continue;
        }
        for (int k = -1; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * t = k < 0 ? n : n->src[k];
            if (t == nullptr || ggml_is_empty(t)) {
                continue;
            }
            if (ggml_cuda_ranges_overlap(t, past) || ggml_cuda_ranges_overlap(t, st) || ggml_cuda_ranges_overlap(t, x) ||
                    ggml_cuda_ranges_overlap(t, concat) || (idx && ggml_cuda_ranges_overlap(t, concat->src[0]->src[1]))) {
                return false;
            }
        }
    }
    int idxs[16];
    ggml_op ops[16];
    int n = 0;
    idxs[n] = i;        ops[n++] = GGML_OP_CONCAT;
    idxs[n] = kept_idx; ops[n++] = GGML_OP_VIEW;
    idxs[n] = cp;       ops[n++] = GGML_OP_CPY;
    if (dim == 1) {
        idxs[n] = s - 2; ops[n++] = GGML_OP_TRANSPOSE;
        idxs[n] = s - 1; ops[n++] = GGML_OP_CONT;
    }
    const ggml_op tail[] = { GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW,
        GGML_OP_RMS_NORM, GGML_OP_SCALE };
    for (int k = 0; k < 8; ++k) {
        idxs[n] = s + k; ops[n++] = tail[k];
    }
    const int outs[] = { cp, s + 1, s + 4, s + 7 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outs, 4)) {
        return false;
    }
    m.cpy    = cp;
    m.launch = launch;
    m.conv   = s;
    return true;
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_CONCAT) {
        const int last = ggml_cuda_match_ctrl_batch(cgraph, i);
        if (last > 0) {
            ggml_cuda_op_ctrl_batch(*cuda_ctx, cgraph, i, last);
            return last - i;
        }
    }

    if (node->op == GGML_OP_FILL && kpool_fusion_enabled(cuda_ctx->device) && ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32) {
        qwen4_kpool_match m;
        if (ggml_cuda_match_qwen4_kpool(cgraph, i, m)) {
            ggml_cuda_op_qwen4_kpool_update(*cuda_ctx, node, cgraph->nodes[m.cc], cgraph->nodes[m.sr1], cgraph->nodes[m.gr],
                    cgraph->nodes[m.sc], cgraph->nodes[m.rms], cgraph->nodes[m.mul], cgraph->nodes[m.rope], cgraph->nodes[m.sr2],
                    m.kpool);
            return m.sr2 - i;
        }
    }

    if (node->op == GGML_OP_RMS_NORM && hc_mix_fusion_enabled(cuda_ctx->device) &&
            ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32 && ggml_cuda_match_qwen4_hc_mix(cgraph, i)) {
        const ggml_tensor * pre = cgraph->nodes[i + 10];
        const ggml_tensor * mm_src1 = hc_pre_q8_enabled(cuda_ctx->device) && ggml_is_contiguous(pre) &&
                pre->ne[0] % MATRIX_ROW_PADDING == 0 ? ggml_cuda_find_q8_consumer(cgraph, i + 10, pre, 64) : nullptr;
        ggml_cuda_op_qwen4_hc_mix(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 4], cgraph->nodes[i + 5],
                cgraph->nodes[i + 7], cgraph->nodes[i + 8], cgraph->nodes[i + 10], mm_src1);
        return 10;
    }

    if (node->op == GGML_OP_MUL_MAT && shexp_gate_fusion_enabled(cuda_ctx->device) && ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32) {
        const ggml_tensor * shexp = nullptr;
        const ggml_tensor * moe   = nullptr;
        if (ggml_cuda_match_qwen4_shexp_gate(cgraph, i, shexp, moe)) {
            ggml_cuda_op_qwen4_shexp_gate_add(*cuda_ctx, node, shexp, moe, cgraph->nodes[i + 3]);
            return 3;
        }
    }

    if (gdn_prep_fusion_enabled(cuda_ctx->device) && ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32) {
        // the fused step runs where the convolution's input is: the concat and the state update are skipped at the
        // concat, the nodes in between (if any compute) run in order, and the kernel is launched at the SSM_CONV (or
        // the CONT before it); with nothing to run in between, it is launched at the concat
        if (gdn_conv_fusion_enabled(cuda_ctx->device)) {
            qwen4_gdn_conv_match m = {};
            auto launch = [&](int ci) {
                const int s = m.conv;
                ggml_cuda_op_qwen4_gdn_conv_qk(*cuda_ctx, cgraph->nodes[ci], cgraph->nodes[m.cpy], cgraph->nodes[s],
                        cgraph->nodes[s + 1], cgraph->nodes[s + 3], cgraph->nodes[s + 4], cgraph->nodes[s + 6], cgraph->nodes[s + 7]);
            };
            if (node->op == GGML_OP_CONCAT && ggml_cuda_match_qwen4_gdn_conv_qk(cgraph, i, m)) {
                bool idle = true;
                for (int j = m.cpy + 1; j < m.launch; ++j) {
                    idle = idle && (ggml_cuda_is_view_or_noop(cgraph->nodes[j]) || ggml_is_empty(cgraph->nodes[j]));
                }
                if (!idle) {
                    return m.cpy - i;
                }
                launch(i);
                return m.conv + 7 - i;
            }
            const ggml_tensor * concat = nullptr;
            if (node->op == GGML_OP_SSM_CONV && node->src[0]->op == GGML_OP_CONCAT) {
                concat = node->src[0];
            } else if (node->op == GGML_OP_CONT && node->src[0]->op == GGML_OP_TRANSPOSE &&
                    node->src[0]->src[0]->op == GGML_OP_CONCAT) {
                concat = node->src[0]->src[0];
            }
            if (concat) {
                for (int j = i - 1; j >= 0 && j > i - 80; --j) {
                    if (cgraph->nodes[j] != concat) {
                        continue;
                    }
                    if (ggml_cuda_match_qwen4_gdn_conv_qk(cgraph, j, m) && m.launch == i) {
                        launch(j);
                        return m.conv + 7 - i;
                    }
                    break;
                }
            }
        }
        if (node->op == GGML_OP_CONT && attn_gate_fusion_enabled(cuda_ctx->device)) {
            qwen4_attn_gate_match m;
            if (ggml_cuda_match_qwen4_attn_gate(cgraph, i, m)) {
                ggml_cuda_op_qwen4_attn_gate(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2],
                        m.mm >= 0 ? cgraph->nodes[m.mm]->src[1] : nullptr);
                return 2;
            }
        }
        if (node->op == GGML_OP_RMS_NORM && gdn_out_fusion_enabled(cuda_ctx->device)) {
            qwen4_gdn_out_match m;
            if (ggml_cuda_match_qwen4_gdn_out(cgraph, i, m)) {
                if (m.pre >= 0) {
                    GGML_ASSERT(ggml_cuda_compute_forward_node(*cuda_ctx, cgraph->nodes[m.pre]));
                }
                ggml_cuda_op_qwen4_gdn_out(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[m.sig],
                        cgraph->nodes[m.mul], m.mm >= 0 ? cgraph->nodes[m.mm]->src[1] : nullptr);
                return m.mul - i;
            }
        }
        if (node->op == GGML_OP_RMS_NORM && ggml_cuda_match_qwen4_qk_l2norm(cgraph, i)) {
            ggml_cuda_op_qwen4_qk_l2norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 3], cgraph->nodes[i + 4]);
            return 4;
        }
        if (node->op == GGML_OP_ADD && ggml_cuda_match_qwen4_gdn_gate_beta(cgraph, i)) {
            ggml_cuda_op_qwen4_gdn_gate_beta(*cuda_ctx, node, cgraph->nodes[i + 2], cgraph->nodes[i + 2],
                    cgraph->nodes[i + 4], cgraph->nodes[i + 5]);
            return 5;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        const int last = ggml_cuda_match_depth_mix_norm(cgraph, i);
        if (last > 0) {
            ggml_cuda_op_depth_mix_norm(*cuda_ctx, cgraph, i, last);
            return last - i;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        const int last = ggml_cuda_match_moe_conv_step(cgraph, i, match);
        if (last > 0) {
            int k = i + match.node_count;
            while (cgraph->nodes[k]->op != GGML_OP_CONCAT) {
                ++k;
            }
            const int last_step = k + 7;
            ggml_tensor * add2 = last > last_step ? cgraph->nodes[last] : nullptr;
            ggml_cuda_op_ssm_conv_step_moe(*cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst,
                cgraph->nodes[k], cgraph->nodes[k + 3], cgraph->nodes[k + 4], cgraph->nodes[last_step],
                add2 ? (add2->src[0] == cgraph->nodes[last_step] ? add2->src[1] : add2->src[0]) : nullptr, add2);
            return last - i;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        int k = -1, step_last = -1;
        const int last = ggml_cuda_match_wo_conv(cgraph, i, k, step_last);
        if (last > 0) {
            ggml_tensor * add2 = last > step_last ? cgraph->nodes[last] : nullptr;
            ggml_cuda_op_wo_conv(*cuda_ctx, node, cgraph->nodes[k]->src[0], cgraph->nodes[k + 4]->src[1],
                ggml_get_op_params_f32(cgraph->nodes[step_last], 0), cgraph->nodes[k + 3]->src[1], cgraph->nodes[step_last],
                add2 ? (add2->src[0] == cgraph->nodes[step_last] ? add2->src[1] : add2->src[0]) : nullptr, add2);
            return last - i;
        }
    }

    // the one-token Inkling 2 fusions of this branch are tried before the upstream patterns
    if (node->op == GGML_OP_CONCAT) {
        const int last = ggml_cuda_match_ssm_conv_step(cgraph, i);
        if (last > 0) {
            const int last2 = ggml_cuda_match_ssm_conv_step_residual(cgraph, i, last);
            if (last2 > 0) {
                ggml_tensor * add2 = cgraph->nodes[last2];
                ggml_cuda_op_ssm_conv_step(*cuda_ctx, node, cgraph->nodes[i + 3], cgraph->nodes[i + 4], cgraph->nodes[i + 6],
                                           cgraph->nodes[last], add2->src[0] == cgraph->nodes[last] ? add2->src[1] : add2->src[0], add2);
                return last2 - i;
            }
            ggml_cuda_op_ssm_conv_step(*cuda_ctx, node, cgraph->nodes[i + 3], cgraph->nodes[i + 4], cgraph->nodes[i + 6],
                                       cgraph->nodes[last]);
            return last - i;
        }
    }

    if (node->op == GGML_OP_RMS_NORM && ggml_cuda_match_depth_mix(cgraph, i)) {
        ggml_cuda_op_depth_mix(*cuda_ctx, cgraph, i);
        return 6;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        const int last = ggml_cuda_match_ctrl_mix(cgraph, i);
        if (last > 0) {
            ggml_cuda_op_ctrl_mix(*cuda_ctx, cgraph, i, last);
            return last - i;
        }
    }

    if (node->op == GGML_OP_MUL) {
        const int last = ggml_cuda_match_attn_prep(cgraph, i);
        if (last > 0) {
            ggml_cuda_op_attn_prep(*cuda_ctx, cgraph, i, last);
            return last - i;
        }
    }

    if (node->op == GGML_OP_MUL) {
        const int last = ggml_cuda_match_mul_l2_norm(cgraph, i);
        if (last > 0) {
            ggml_cuda_op_mul_l2_norm(*cuda_ctx, cgraph, i, last);
            return last - i;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        const int last = ggml_cuda_match_rel_bias(cgraph, i);
        if (last > 0) {
            ggml_cuda_op_rel_bias(*cuda_ctx, cgraph, i, last);
            return last - i;
        }
    }

    if (node->op == GGML_OP_GET_ROWS) {
        const int last = ggml_cuda_match_rel_bias_batch(cgraph, i);
        if (last > 0) {
            ggml_cuda_op_rel_bias_batch(*cuda_ctx, cgraph, i, last);
            return last - i;
        }
    }

    if (node->op == GGML_OP_SCALE) {
        const int last = ggml_cuda_match_situ(cgraph, i);
        if (last > 0) {
            ggml_cuda_op_situ(*cuda_ctx, cgraph, i, last);
            return last - i;
        }
    }

    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && moe9_fusion_enabled(cuda_ctx->device) && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32 && cuda_ctx->q8_1_cache.counters != nullptr) {
        qwen4_moe9_match m;
        if (ggml_cuda_match_qwen4_moe9(cgraph, i, ggml_cuda_info().devices[cuda_ctx->device].cc, m)) {
            ggml_cuda_op_qwen4_moe9(*cuda_ctx, m.up_id, m.gate_w, m.glu_op, m.down_id, m.weights, m.sh_up_w, m.sh_gate_w,
                    m.sh_down_w, m.gate_inp_w, m.gate_inp_x, m.dst, m.alias);
            return m.last - i;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up) || ggml_cuda_should_fuse_mul_mat_vec_q_glu_multi(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.q8_out     = ggml_cuda_glu_q8_out(cuda_ctx, cgraph, i + 2);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1], ggml_cuda_norm_q8_out(cuda_ctx, cgraph, i + 1));
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    // Qwen4 hyper-connection combine followed by the next mix: the mix's down kernel does the combine
    if (node->op == GGML_OP_UNARY && hc_mix_fusion_enabled(cuda_ctx->device) && hc_post_mix_enabled(cuda_ctx->device) &&
            ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32 &&
            ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID }) &&
            ggml_get_op_params_f32(cgraph->nodes[i + 1], 1) == 0.0f && ggml_cuda_match_qwen4_hc_post_mix(cgraph, i)) {
        const int j = i + 3;
        const ggml_tensor * pre = cgraph->nodes[j + 10];
        const ggml_tensor * mm_src1 = hc_pre_q8_enabled(cuda_ctx->device) && ggml_is_contiguous(pre) &&
                pre->ne[0] % MATRIX_ROW_PADDING == 0 ? ggml_cuda_find_q8_consumer(cgraph, j + 10, pre, 64) : nullptr;
        ggml_cuda_op_qwen4_hc_mix(*cuda_ctx, cgraph->nodes[j], cgraph->nodes[j + 1], cgraph->nodes[j + 4], cgraph->nodes[j + 5],
                cgraph->nodes[j + 7], cgraph->nodes[j + 8], cgraph->nodes[j + 10], mm_src1,
                cgraph->nodes[i + 2], node, cgraph->nodes[i + 1]);
        return 13;
    }

    // Qwen4 hyper-connection combine: w = 2 * sigmoid(inject), then hc_post (no scale before the sigmoid)
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // consecutive matrix-vector products on the same vector in one mmvf launch (e.g. separate Q, K, V projections)
    if (node->op == GGML_OP_MUL_MAT) {
        const int n_fused = ggml_cuda_mul_mat_vec_f_group(cgraph, i);
        if (n_fused > 1) {
            ggml_cuda_mm_fusion_args_host args;
            args.n_extra = n_fused - 1;
            for (int k = 1; k < n_fused; ++k) {
                args.x_extra[k - 1]   = cgraph->nodes[i + k]->src[0];
                args.dst_extra[k - 1] = cgraph->nodes[i + k];
            }
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, node->src[0], node->src[1], nullptr, node, &args);
            return n_fused - 1;
        }
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        {
            ggml_cuda_moe_weighted_reduction_match match;
            const int last = ggml_cuda_match_moe_conv_step(cgraph, i, match, false);
            if (last > i) {
                add_alloc_deps(i, last);
                i = last;
                continue;
            }
            }

        // the fused single-token kernels (Inkling 2): keep their inputs alive until their last node, so that
        // the output they write early is never placed over an input they still read
        {
            int last = -1;
            const ggml_op op = cgraph->nodes[i]->op;
            if (op == GGML_OP_CONCAT) {
                last = ggml_cuda_match_ctrl_batch(cgraph, i, false);
                if (last < 0) {
                    last = ggml_cuda_match_ssm_conv_step(cgraph, i, false);
                    if (last > 0) {
                        const int last2 = ggml_cuda_match_ssm_conv_step_residual(cgraph, i, last, false);
                        last = last2 > 0 ? last2 : last;
                    }
                }
            } else if (op == GGML_OP_RMS_NORM) {
                last = ggml_cuda_match_depth_mix_norm(cgraph, i, false);
                if (last < 0) {
                    last = ggml_cuda_match_depth_mix(cgraph, i, false) ? i + 6 : -1;
                }
            } else if (op == GGML_OP_MUL) {
                last = ggml_cuda_match_attn_prep(cgraph, i, false);
                if (last < 0) {
                    last = ggml_cuda_match_mul_l2_norm(cgraph, i, false);
                }
            } else if (op == GGML_OP_SCALE) {
                last = ggml_cuda_match_situ(cgraph, i, false);
            } else if (op == GGML_OP_GET_ROWS) {
                last = ggml_cuda_match_rel_bias_batch(cgraph, i, false);
            } else if (op == GGML_OP_MUL_MAT) {
                int wk = -1, ws = -1;
                last = ggml_cuda_match_wo_conv(cgraph, i, wk, ws, false);
                if (last < 0) {
                    last = ggml_cuda_match_rel_bias(cgraph, i, false);
                }
                if (last < 0) {
                    last = ggml_cuda_match_ctrl_mix(cgraph, i, false);
                }
            }
            if (last > i) {
                add_alloc_deps(i, last);
                i = last;
                continue;
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}
