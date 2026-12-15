#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "convert.cuh"
#include "unary.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

// Qwen4 (qwen4exp) hyper-connection mix with the combined hc_*_down_inject matmul, 11 graph nodes in two kernels:
//   RMS_NORM -> MUL -> RESHAPE -> RESHAPE -> MUL_MAT (down+inject, q8_0) -> SCALE -> VIEW -> SILU
//   -> MUL_MAT (up, q8_0) -> RESHAPE -> DSV4_HC_PRE (gated)
// The separate path launches 8 kernels (two of them quantize_q8_1) per mix, 80 mixes a token.
// Kernel 1 (1024 threads, 8 rows a block): gamma*x into shared memory and the per-stream sums of squares in one pass, the down+inject rows with
//           1/rms applied per q8_0 block, the 1/hc scale. Writes the normalized streams (each block a slice, for
//           hc_pre) and the scaled down+inject rows (the inject rows are read later by the combine).
// Kernel 2: silu of the down rows, the up rows (each warp 2 embedding columns x hc streams), hc_pre in the warp.
// Activations are rounded as quantize_q8_1 rounds them (int8 per value, an f16 scale per 32) and the dot products are
// int8 (dp4a), as in mul_mat_vec_q. With f32 activations the output was further from a Q8_0 reference (wikitext KLD
// 0.0279 against 0.0253 for the separate path); with this rounding it is 0.0248.

static constexpr int HC_MIX_THREADS   = 256;
static constexpr int HC_MIX_WARPS     = HC_MIX_THREADS / 32;
static_assert(HC_MIX_EPB % HC_MIX_WARPS == 0 && HC_MIX_NHC == DSV4_HC, "hc mix block layout");

// Each lane takes 8 of the 32 int8 of a q8_0 block (part q of 4). The weights of a lane are loaded into registers
// before anything else in the kernel, so their latency overlaps the norm / silu prologue.
struct hc_mix_wpart {
    uint32_t q[2];   // 8 int8
    uint32_t dh;     // f16 scale, raw: converting it at load time made the compiler wait for each load in turn
};

static __device__ __forceinline__ hc_mix_wpart hc_mix_load_part(const block_q8_0 * b, int q) {
    const uint16_t * p = (const uint16_t *) (b->qs + 8*q);   // qs sits at an even offset: 16-bit loads
    hc_mix_wpart r;
    r.q[0] = (uint32_t) p[0] | ((uint32_t) p[1] << 16);
    r.q[1] = (uint32_t) p[2] | ((uint32_t) p[3] << 16);
    r.dh   = *(const uint16_t *) &b->d;
    return r;
}

static __device__ __forceinline__ float hc_mix_d(const hc_mix_wpart & w) {
    return __half2float(__ushort_as_half((unsigned short) w.dh));
}

// the same 8 weights from a Q6_K row of 256 (one block; some smaller unsloth quants store the hyper-connection up
// matmul so): lane l holds values 8l..8l+7 as int8 (q6 - 32), all in scale group l/2
struct hc_mix_wpart6 {
    uint32_t q[2];
    uint32_t dh;     // f16 d, raw
    int32_t  sc;     // the group's int8 scale
};

static __device__ __forceinline__ hc_mix_wpart6 hc_mix_load_part6(const block_q6_K * b, int lane) {
    const int half    = lane / 16;
    const int quarter = (lane % 16) / 4;
    const int l0      = 8*(lane % 4);
    const uint16_t * pl = (const uint16_t *) (b->ql + half*64 + (quarter & 1)*32 + l0);   // blocks are 2-byte aligned
    const uint16_t * ph = (const uint16_t *) (b->qh + half*32 + l0);
    const int sl = quarter >= 2 ? 4 : 0;
    const int sh = 2*quarter;
    hc_mix_wpart6 r;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t vl = (uint32_t) pl[2*k] | ((uint32_t) pl[2*k + 1] << 16);
        const uint32_t vh = (uint32_t) ph[2*k] | ((uint32_t) ph[2*k + 1] << 16);
        r.q[k] = (uint32_t) __vsubss4((int) (((vl >> sl) & 0x0F0F0F0F) | (((vh >> sh) & 0x03030303) << 4)), 0x20202020);
    }
    r.dh = *(const uint16_t *) &b->d;
    r.sc = b->scales[lane / 2];
    return r;
}

static __device__ __forceinline__ float hc_mix_d(const hc_mix_wpart6 & w) {
    return __half2float(__ushort_as_half((unsigned short) w.dh)) * (float) w.sc;
}

// N independent warp reductions, one butterfly level at a time: each level's shuffles (ds_bpermute on RDNA) are issued
// together, so N reductions cost about one reduction's latency, not N
template <int N, bool is_max>
static __device__ __forceinline__ void hc_mix_warp_reduce(float * v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float o[N];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            o[i] = ggml_cuda_shfl_xor(v[i], offset, 32);
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            v[i] = is_max ? fmaxf(v[i], o[i]) : v[i] + o[i];
        }
    }
}

static constexpr int HC_MIX_DOWN_THREADS = 1024;
static constexpr int HC_MIX_DOWN_ROWS    = 8;

// The hc_post before a mix (sigmoid -> scale -> DSV4_HC_POST, no comb), folded into the down kernel: every block
// rebuilds the new streams x = xo*p + res from the sublayer output and the old streams with dsv4_hc_post_f32's
// expressions, and writes its share of them (the groups g with g % gridDim.x == blockIdx.x) to a scratch buffer that
// the up kernel copies to the hc_post's output.
struct qwen4_hc_post_in {
    const float * xo;  int64_t so1;             // sublayer output [n_embd, T]
    const float * res; int64_t sr1, sr2;        // old streams [n_embd, hc, T]
    const float * pw;  int64_t sp0, sp1;        // raw post weights, the sigmoid's input [hc, T]
    float gin, gout;                            // p = gout*sigmoid(gin*pw)
    float * dst;       int64_t sd1, sd2;        // new streams [n_embd, hc, T] (a scratch buffer)
};

template <int T, int NE, int NT, int ROWS, bool POST>
static __global__ void __launch_bounds__(NT) qwen4_hc_mix_down(
        const float * __restrict__ x, const int64_t sx1, const int64_t sx2,
        const float * __restrict__ wn, const int64_t swn1,
        const block_q8_0 * __restrict__ wd, const int64_t swd1, const int nrows,
        float * __restrict__ xn, const int64_t sxn1,
        float * __restrict__ lo, const int64_t slo1,
        const float eps, const float scale, const qwen4_hc_post_in pin) {
    constexpr int HC     = DSV4_HC;
    constexpr int NW     = NT / 32;                       // warps per block
    constexpr int WPR = NW / ROWS;  // warps per down row
    constexpr int n_embd = NE;
    constexpr int K      = HC*n_embd;
    constexpr int GPS    = n_embd / QK8_0;               // q8 groups per stream
    constexpr int NG     = T*K / QK8_0;                  // q8 groups in the block's input
    static_assert(NG <= NT, "one q8 group per thread");
    // gamma*x as q8_1 would hold it: int8 [T][K] and one f32 scale (f16-rounded) per 32 values [T][K/32]
    extern __shared__ char hc_mix_smem[];
    int8_t * xq = (int8_t *) hc_mix_smem;
    float  * xd = (float *) (hc_mix_smem + T*K);
    __shared__ __align__(16) float gss[NG];             // sum of squares of each group
    __shared__ float red[NW][T];
    __shared__ float inv[T*HC];

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;

    // 0a. one q8 group (32 consecutive values of one stream of one token) per thread, x and gamma as float4. Threads
    //     past the last group load the last group again (no branch around loads) and store nothing.
    const bool g_in = tid < NG;
    const int  g    = min(tid, NG - 1);
    const int  gt   = g / (K/QK8_0);                     // token
    const int  gk   = (g - gt*(K/QK8_0))*QK8_0;          // first k of the group
    const int  gh   = gk / n_embd;                       // stream
    const int  ge   = gk - gh*n_embd;                    // first embedding column
    float4 xg[QK8_0/4];
    float4 wg[QK8_0/4];
    const bool g_own = POST && g_in && g % gridDim.x == blockIdx.x;   // this block writes the group's outputs
    if constexpr (POST) {
        float praw = pin.pw[gh*pin.sp0 + gt*pin.sp1];
        const float4 * op  = (const float4 *) (pin.xo  + ge + gt*pin.so1);
        const float4 * rp  = (const float4 *) (pin.res + ge + gh*pin.sr1 + gt*pin.sr2);
        const float4 * wp4 = (const float4 *) (wn + ge + gh*swn1);
        float4 og[QK8_0/4];
#pragma unroll
        for (int i = 0; i < QK8_0/4; ++i) {
            og[i] = op[i];
        }
#pragma unroll
        for (int i = 0; i < QK8_0/4; ++i) {
            xg[i] = rp[i];
        }
#pragma unroll
        for (int i = 0; i < QK8_0/4; ++i) {
            wg[i] = wp4[i];
        }
        const float p = pin.gout * (1.0f / (1.0f + expf(-(pin.gin * praw))));
#pragma unroll
        for (int i = 0; i < QK8_0/4; ++i) {
            float s0 = og[i].x * p; s0 += xg[i].x;
            float s1 = og[i].y * p; s1 += xg[i].y;
            float s2 = og[i].z * p; s2 += xg[i].z;
            float s3 = og[i].w * p; s3 += xg[i].w;
            xg[i] = make_float4(s0, s1, s2, s3);
        }
        if (g_own) {
            float4 * dp = (float4 *) (pin.dst + ge + gh*pin.sd1 + gt*pin.sd2);
#pragma unroll
            for (int i = 0; i < QK8_0/4; ++i) {
                dp[i] = xg[i];
            }
        }
    } else {
        const float4 * xp = (const float4 *) (x  + ge + gh*sx1 + gt*sx2);
        const float4 * wp4 = (const float4 *) (wn + ge + gh*swn1);
#pragma unroll
        for (int i = 0; i < QK8_0/4; ++i) {
            xg[i] = xp[i];
        }
#pragma unroll
        for (int i = 0; i < QK8_0/4; ++i) {
            wg[i] = wp4[i];
        }
    }
    // 0b. this lane's weights: WPR warps per row, 4 lanes per q8_0 block, 8 blocks per warp step
    const int  row    = blockIdx.x*ROWS + warp / WPR;
    const int  wr     = warp % WPR;
    const int  q      = lane % 4;
    constexpr int nb  = K / QK8_0;
    constexpr int nbh = n_embd / QK8_0;   // blocks per stream
    const int  ib0    = wr*8 + lane/4;
    constexpr int stride = WPR*8;
    constexpr int NJ     = (nb + stride - 1) / stride;
    static_assert(nb % stride == 0, "whole warp steps");
    // no branch around the loads (a branch made the compiler wait for each one): the padding rows of the last block
    // load a valid row and their sums are dropped
    const int row_ld = min(row, nrows - 1);
    hc_mix_wpart wp[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        wp[j] = hc_mix_load_part(wd + (int64_t) row_ld*swd1 + ib0 + j*stride, q);
    }

    // 1. gamma*x rounded as quantize_q8_1 rounds the normalized stream (1/rms is one factor per stream, so the
    //    int8 are the same), sum of squares of the group
    {
        float v[QK8_0];
        float ss   = 0.0f;
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < QK8_0/4; ++i) {
            const float4 a = xg[i], w = wg[i];
            ss += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
            v[4*i + 0] = a.x*w.x; v[4*i + 1] = a.y*w.y; v[4*i + 2] = a.z*w.z; v[4*i + 3] = a.w*w.w;
        }
#pragma unroll
        for (int i = 0; i < QK8_0; ++i) {
            amax = fmaxf(amax, fabsf(v[i]));
        }
        const float d  = amax / 127.0f;
        const float id = amax == 0.0f ? 0.0f : 1.0f / d;
        int packed[QK8_0/4];
#pragma unroll
        for (int i = 0; i < QK8_0/4; ++i) {
            const int q0 = (int) roundf(v[4*i + 0]*id) & 0xff;
            const int q1 = (int) roundf(v[4*i + 1]*id) & 0xff;
            const int q2 = (int) roundf(v[4*i + 2]*id) & 0xff;
            const int q3 = (int) roundf(v[4*i + 3]*id) & 0xff;
            packed[i] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (g_in) {
            int4 * dstq = (int4 *) (xq + gt*K + gk);
            dstq[0] = make_int4(packed[0], packed[1], packed[2], packed[3]);
            dstq[1] = make_int4(packed[4], packed[5], packed[6], packed[7]);
            xd[g] = __half2float(__float2half(d));
            gss[g] = ss;
        }
    }
    __syncthreads();
    // per-stream sums: thread (t, h) adds the GPS group sums of its stream in a fixed order
    if (tid < T*HC) {
        const float4 * p = (const float4 *) (gss + tid*GPS);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < GPS/4; ++i) {
            const float4 v4 = p[i];
            s += (v4.x + v4.y) + (v4.z + v4.w);
        }
        inv[tid] = rsqrtf(s / n_embd + eps);
    }
    __syncthreads();

    // 2. this block's slice of the normalized streams (f32, read by hc_pre in the second kernel); with POST, the
    //    owned groups from the registers (x * inv * gamma as below)
    if constexpr (POST) {
        if (g_own) {
            const float iv = inv[gt*HC + gh];
            float4 * dq = (float4 *) (xn + gk + gt*sxn1);
#pragma unroll
            for (int i = 0; i < QK8_0/4; ++i) {
                dq[i] = make_float4(xg[i].x * iv * wg[i].x, xg[i].y * iv * wg[i].y,
                                    xg[i].z * iv * wg[i].z, xg[i].w * iv * wg[i].w);
            }
        }
    }
    const int chunk = (K + gridDim.x - 1) / gridDim.x;
    for (int j = tid; !POST && j < T*chunk; j += NT) {
        const int t = j / chunk;
        const int k = blockIdx.x*chunk + (j - t*chunk);
        if (k < K) {
            const int h = k / n_embd;
            const int e = k - h*n_embd;
            xn[k + t*sxn1] = x[e + h*sx1 + t*sx2] * inv[t*HC + h] * wn[e + h*swn1];
        }
    }

    // 3. down+inject rows from the registers, int8 dot products; 1/rms of the block's stream applied per block
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int ib = ib0 + j*stride;
        {
            const int h = ib / nbh;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int2 xv   = *(const int2 *) (xq + t*K + ib*QK8_0 + 8*q);
                const int  sumi = ggml_cuda_dp4a((int) wp[j].q[1], xv.y, ggml_cuda_dp4a((int) wp[j].q[0], xv.x, 0));
                acc[t] += (hc_mix_d(wp[j])*xd[t*(K/QK8_0) + ib]*inv[t*HC + h])*(float) sumi;
            }
        }
    }
    hc_mix_warp_reduce<T, false>(acc);
    __syncthreads();   // red is reused
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[warp][t] = acc[t];
        }
    }
    __syncthreads();
    if (tid < ROWS*T) {
        const int r     = tid / T;
        const int t     = tid % T;
        const int row_r = blockIdx.x*ROWS + r;
        if (row_r < nrows) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < WPR; ++w) {
                s += red[r*WPR + w][t];
            }
            lo[row_r + t*slo1] = scale*s;
        }
    }
}

// with the hc_post folded into the down kernel, the down kernel writes only scratch memory (the graph may have put
// the hc_post output or the down+inject rows in the memory of the post weights, which every down block reads); the up
// kernel copies the new streams (xs -> xd) and the down+inject rows (ls -> ld) to the graph tensors
struct qwen4_hc_mix_copy {
    const float * xs; float * xd; int64_t sxd1, sxd2;
    const float * ls; float * ld; int64_t sld1; int nrows;
};

// the up kernel: 16 warps of 2 embedding columns, so a block holds one q8_1 group (32 columns) of pre
static constexpr int HC_MIX_UP_THREADS = 512;
static constexpr int HC_MIX_UP_WARPS   = HC_MIX_UP_THREADS / 32;
static constexpr int HC_MIX_UP_EPW  = HC_MIX_EPB / HC_MIX_UP_WARPS;   // embedding columns per warp
static_assert(HC_MIX_EPB == QK8_1 && HC_MIX_UP_EPW == 2, "hc mix up layout");
static constexpr int HC_MIX_UP_RPW  = HC_MIX_UP_EPW*DSV4_HC;       // rows per warp

template <int T, int NLO, ggml_type WT = GGML_TYPE_Q8_0>
static __global__ void __launch_bounds__(HC_MIX_UP_THREADS) qwen4_hc_mix_up_pre(
        const float * __restrict__ lo, const int64_t slo1,
        const void * __restrict__ wu_v, const int64_t swu1,
        const float * __restrict__ xn, const int64_t sxn1,
        float * __restrict__ dst, const int64_t sd1,
        const int n_embd, const float pre_scale, block_q8_1 * __restrict__ yq,
        const qwen4_hc_mix_copy cp) {
    constexpr int HC = DSV4_HC;
    constexpr int n_lo = NLO;
    constexpr int nb   = NLO / QK8_0;                 // q8_0 blocks per up row
    constexpr int MAXB = (nb + 7) / 8;                // per lane (4 lanes a block, 8 blocks a warp step)
    static_assert(WT == GGML_TYPE_Q8_0 || (WT == GGML_TYPE_Q6_K && NLO == QK_K), "hc mix up: Q8_0, or Q6_K rows of 256");
    __shared__ __align__(16) int8_t lq[T][NLO];       // silu of the down rows as q8_1 would hold it
    __shared__ float ld[T][NLO/QK8_0];
    __shared__ float po[T][HC_MIX_EPB];               // pre for the q8_1 copy

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int q    = lane % 4;
    const int e0   = (blockIdx.x*HC_MIX_UP_WARPS + warp)*HC_MIX_UP_EPW;   // first embedding column of this warp

    // 0. loads in the order of use (they complete in order): the down rows for silu, the weights, the streams
    constexpr int LPT = (NLO + HC_MIX_UP_THREADS - 1) / HC_MIX_UP_THREADS;
    float lv[T][LPT];
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < LPT; ++i) {
            const int c = tid + i*HC_MIX_UP_THREADS;
            if (c < n_lo) {
                lv[t][i] = lo[c + t*slo1];
            }
        }
    }
    // weights of this lane: rows h*n_embd + e for the warp's columns e and all streams h. No branches around the
    // loads (the compiler waited for each load inside one): lanes past the last block (n_lo < 256) load the last
    // block again and their sums are zeroed
    std::conditional_t<WT == GGML_TYPE_Q8_0, hc_mix_wpart, hc_mix_wpart6> wp[HC_MIX_UP_RPW][MAXB];
#pragma unroll
    for (int r = 0; r < HC_MIX_UP_RPW; ++r) {
        const int64_t row = (int64_t) ((r % HC)*n_embd + e0 + r / HC)*swu1;
        if constexpr (WT == GGML_TYPE_Q8_0) {
            const block_q8_0 * wrow = (const block_q8_0 *) wu_v + row;
#pragma unroll
            for (int j = 0; j < MAXB; ++j) {
                wp[r][j] = hc_mix_load_part(wrow + min(lane/4 + 8*j, nb - 1), q);
            }
        } else {
            wp[r][0] = hc_mix_load_part6((const block_q6_K *) wu_v + row, lane);
        }
    }
    // lanes l < EPW*T finish column e0 + l/T of token l%T; their normalized streams (other lanes load a valid copy)
    const int lc = min(lane, HC_MIX_UP_EPW*T - 1);
    const int el = lc / T;
    const int te = lc % T;
    float xv[HC];
#pragma unroll
    for (int ih = 0; ih < HC; ++ih) {
        xv[ih] = xn[ih*n_embd + e0 + el + te*sxn1];
    }

    // 1. silu of the down rows, rounded as quantize_q8_1 (n_lo is a multiple of 32: a q8 group is one warp)
    float sv[T*LPT];
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < LPT; ++i) {
            const bool in = tid + i*HC_MIX_UP_THREADS < n_lo;
            const float v = in ? lv[t][i] / (1.0f + expf(-lv[t][i])) : 0.0f;
            lv[t][i]          = v;
            sv[t*LPT + i]     = fabsf(v);
        }
    }
    hc_mix_warp_reduce<T*LPT, true>(sv);
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < LPT; ++i) {
            const int c = tid + i*HC_MIX_UP_THREADS;
            if (c < n_lo) {
                const float amax = sv[t*LPT + i];
                const float d    = amax / 127.0f;
#if defined(GGML_USE_HIP)
                const float r = __builtin_amdgcn_rcpf(d);   // the hardware reciprocal (v_rcp_f32), not a full division
#else
                const float r = 1.0f / d;
#endif // defined(GGML_USE_HIP)
                lq[t][c] = (int8_t) (amax == 0.0f ? 0.0f : roundf(lv[t][i] * r));
                if (lane == 0) {
                    ld[t][c/QK8_0] = __half2float(__float2half(d));
                }
            }
        }
    }
    __syncthreads();

    // 2. up rows, reduced over the warp (every lane gets every sum)
    float acc[HC_MIX_UP_RPW][T];
#pragma unroll
    for (int r = 0; r < HC_MIX_UP_RPW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }
#pragma unroll
    for (int j = 0; j < MAXB; ++j) {
        const int  ibr = lane/4 + 8*j;
        const int  ib  = min(ibr, nb - 1);
        {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int2  xv = *(const int2 *) &lq[t][ib*QK8_0 + 8*q];
                const float dx = nb % 8 == 0 || ibr < nb ? ld[t][ib] : 0.0f;
#pragma unroll
                for (int r = 0; r < HC_MIX_UP_RPW; ++r) {
                    const int sumi = ggml_cuda_dp4a((int) wp[r][j].q[1], xv.y, ggml_cuda_dp4a((int) wp[r][j].q[0], xv.x, 0));
                    acc[r][t] += (hc_mix_d(wp[r][j])*dx)*(float) sumi;
                }
            }
        }
    }
    hc_mix_warp_reduce<HC_MIX_UP_RPW*T, false>(&acc[0][0]);

    // 3. hc_pre: mean over the streams of xn * sigmoid(gate)
    if (lane < HC_MIX_UP_EPW*T) {
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < HC; ++ih) {
            float gv = 0.0f;
#pragma unroll
            for (int c = 0; c < HC_MIX_UP_EPW; ++c) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (c == el && t == te) {
                        gv = acc[c*HC + ih][t];
                    }
                }
            }
            sum += xv[ih] / (1.0f + expf(-gv));
        }
        dst[e0 + el + te*sd1] = pre_scale*sum;
        if (yq != nullptr) {
            po[te][warp*HC_MIX_UP_EPW + el] = pre_scale*sum;
        }
    }

    // 4. the q8_1 copy of this block's 32 columns, as quantize_q8_1 makes it (a value per lane, warp max and sum)
    if (yq != nullptr) {
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float xi   = po[t][lane];
                const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
                const float d    = amax / 127.0f;
                const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);
                const int  sum   = warp_reduce_sum<QK8_1, true>((int) q);
                block_q8_1 * yb  = yq + (int64_t) t*(n_embd/QK8_1) + blockIdx.x;
                yb->qs[lane] = q;
                if (lane == 0) {
                    yb->ds = make_half2(d, d * sum);
                }
            }
        }
    }
    // with the hc_post folded into the down kernel: copy the new streams of this block's columns from the scratch
    // buffer to the hc_post's output (the down kernel could not write it: it may share memory with the post weights
    // that all down blocks read)
    if (cp.xs) {
        if (tid < T*HC*HC_MIX_EPB) {
            const int t = tid / (HC*HC_MIX_EPB);
            const int h = (tid / HC_MIX_EPB) % HC;
            const int e = blockIdx.x*HC_MIX_EPB + tid % HC_MIX_EPB;
            cp.xd[e + h*cp.sxd1 + t*cp.sxd2] = cp.xs[e + h*n_embd + t*HC*n_embd];
        }
        // and the down+inject rows (the inject rows feed the next combine)
        for (int k = blockIdx.x*HC_MIX_UP_THREADS + tid; k < T*cp.nrows; k += gridDim.x*HC_MIX_UP_THREADS) {
            const int t = k / cp.nrows;
            cp.ld[k - t*cp.nrows + t*cp.sld1] = cp.ls[k];
        }
    }
}

template <int T>
static void qwen4_hc_mix_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * down, ggml_tensor * sc, const ggml_tensor * silu, const ggml_tensor * up, ggml_tensor * pre,
        const ggml_tensor * mm_src1, ggml_tensor * post, const ggml_tensor * post_sig, const ggml_tensor * post_scale) {
    const ggml_tensor * x  = rms->src[0];
    const ggml_tensor * wn = mul->src[1];
    const ggml_tensor * wd = down->src[0];
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * lo = silu->src[0];   // view of the first n_lo rows of sc

    const int   n_embd = (int) x->ne[0];
    const int   K      = DSV4_HC*n_embd;
    const int   nrows  = (int) wd->ne[1];
    const int   n_lo   = (int) lo->ne[0];
    const float eps    = ggml_get_op_params_f32(rms, 0);
    const float scale  = ggml_get_op_params_f32(sc, 0);
    const float pscale = ggml_get_op_params_f32(pre, 0);

    // 1024 threads, 8 rows (4 warps each) a block: every block reads all of x and gamma, so fewer, bigger blocks
    // cut that L2 traffic (33 blocks: 5.2 / 8.0 us at 1 / 3 tokens cache-warm, against 7.0 / 14.3 with 130 blocks of 256)
    // at 1 token 512 threads / 4 rows (65 blocks instead of 33 on a 64-CU card; each block still reads all of x, which at
    // 1 token is cheap); hc_mix_narrow in GGML_CUDA_RDNA4_OFF keeps 1024 / 8 there too (A/B)
    // (traced at 1 token, n_embd 2048: 1024 / 8 rows 7.9 us, 512 / 4 6.7, 512 / 2 7.2, 256 / 2 6.9)
    const bool narrow = T == 1 && !ggml_cuda_rdna4_off(GGML_CUDA_RDNA4_OPT_HC_MIX_NARROW);
    const int  rows_b = narrow ? HC_MIX_DOWN_ROWS/2 : HC_MIX_DOWN_ROWS;
    const dim3 grid_down((nrows + rows_b - 1) / rows_b, 1, 1);
    const dim3 block_down(narrow ? HC_MIX_DOWN_THREADS/2 : HC_MIX_DOWN_THREADS, 1, 1);
    const size_t smem = (size_t) T*K + (size_t) T*(K/QK8_0)*sizeof(float);
    GGML_ASSERT(n_embd == 2048 || n_embd == 2560);
    // with the hc_post folded into the down kernel, it writes the normalized streams, the new streams and the
    // down+inject rows to a scratch buffer (see qwen4_hc_mix_copy)
    qwen4_hc_post_in  pin = {};
    qwen4_hc_mix_copy cp  = {};
    ggml_cuda_pool_alloc<float> xn_tmp(ctx.pool());
    float * xn = (float *) mul->data;
    int64_t sxn1 = (int64_t) (mul->nb[2]/sizeof(float));
    float * lo_d = (float *) sc->data;
    int64_t slo1 = (int64_t) (sc->nb[1]/sizeof(float));
    if (post) {
        const ggml_tensor * xo  = post->src[0];
        const ggml_tensor * res = post->src[1];
        const ggml_tensor * pw  = post_sig->src[0];
        pin = { (const float *) xo->data, (int64_t) (xo->nb[1]/sizeof(float)),
                (const float *) res->data, (int64_t) (res->nb[1]/sizeof(float)), (int64_t) (res->nb[2]/sizeof(float)),
                (const float *) pw->data, (int64_t) (pw->nb[0]/sizeof(float)), (int64_t) (pw->nb[1]/sizeof(float)),
                1.0f, ggml_get_op_params_f32(post_scale, 0),
                nullptr, n_embd, K };
        xn   = xn_tmp.alloc((size_t) 2*T*K + (size_t) T*nrows);
        sxn1 = K;
        pin.dst = xn + T*K;
        lo_d = xn + 2*T*K;
        cp = { pin.dst, (float *) post->data, (int64_t) (post->nb[1]/sizeof(float)), (int64_t) (post->nb[2]/sizeof(float)),
               lo_d, (float *) sc->data, slo1, nrows };
        slo1 = nrows;
    }
    constexpr int NTn = T == 1 ? HC_MIX_DOWN_THREADS/2 : HC_MIX_DOWN_THREADS, RWn = T == 1 ? HC_MIX_DOWN_ROWS/2 : HC_MIX_DOWN_ROWS;
    auto down_kernel = narrow ?
        (post ? (n_embd == 2048 ? qwen4_hc_mix_down<T, 2048, NTn, RWn, true>  : qwen4_hc_mix_down<T, 2560, NTn, RWn, true>)
              : (n_embd == 2048 ? qwen4_hc_mix_down<T, 2048, NTn, RWn, false> : qwen4_hc_mix_down<T, 2560, NTn, RWn, false>)) :
        (post ? (n_embd == 2048 ? qwen4_hc_mix_down<T, 2048, HC_MIX_DOWN_THREADS, HC_MIX_DOWN_ROWS, true>
                                : qwen4_hc_mix_down<T, 2560, HC_MIX_DOWN_THREADS, HC_MIX_DOWN_ROWS, true>)
              : (n_embd == 2048 ? qwen4_hc_mix_down<T, 2048, HC_MIX_DOWN_THREADS, HC_MIX_DOWN_ROWS, false>
                                : qwen4_hc_mix_down<T, 2560, HC_MIX_DOWN_THREADS, HC_MIX_DOWN_ROWS, false>));
    ggml_cuda_kernel_launch(down_kernel, ggml_cuda_kernel_launch_params(grid_down, block_down, smem, ctx.stream()),
            (const float *) x->data, (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)),
            (const float *) wn->data, (int64_t) (wn->ne[1] == 1 ? 0 : wn->nb[1]/sizeof(float)),
            (const block_q8_0 *) wd->data, (int64_t) (wd->nb[1]/sizeof(block_q8_0)), nrows,
            xn, sxn1,
            lo_d, slo1,
            eps, scale, pin);

    block_q8_1 * yq = nullptr;
    if (mm_src1) {
        // the matmul's input holds pre's values in the same order, [n_embd, tokens], no row padding
        GGML_ASSERT(mm_src1->ne[0] == n_embd && n_embd % MATRIX_ROW_PADDING == 0 && ggml_is_contiguous(pre));
        const size_t size = (size_t) ggml_nrows(mm_src1) * n_embd/QK8_1 * sizeof(block_q8_1);
        yq = (block_q8_1 *) ctx.q8_1_cache.reserve(mm_src1, n_embd, size, ctx.stream());
    }
    const dim3 grid_up(n_embd / HC_MIX_EPB, 1, 1);   // HC_MIX_EPB columns per block
    const dim3 block_up(HC_MIX_UP_THREADS, 1, 1);
    GGML_ASSERT(n_lo == 128 || n_lo == 256 || n_lo == 512);
    GGML_ASSERT(wu->type == GGML_TYPE_Q8_0 || (wu->type == GGML_TYPE_Q6_K && n_lo == QK_K));
    auto up_kernel = wu->type == GGML_TYPE_Q6_K ? qwen4_hc_mix_up_pre<T, 256, GGML_TYPE_Q6_K> :
        n_lo == 128 ? qwen4_hc_mix_up_pre<T, 128> : n_lo == 256 ? qwen4_hc_mix_up_pre<T, 256> : qwen4_hc_mix_up_pre<T, 512>;
    ggml_cuda_kernel_launch(up_kernel, ggml_cuda_kernel_launch_params(grid_up, block_up, 0, ctx.stream()),
            post ? (const float *) lo_d : (const float *) lo->data, post ? slo1 : (int64_t) (lo->nb[1]/sizeof(float)),
            (const void *) wu->data, (int64_t) (wu->nb[1]/ggml_type_size(wu->type)),
            (const float *) xn, sxn1,
            (float *) pre->data, (int64_t) (pre->nb[1]/sizeof(float)),
            n_embd, pscale, yq, cp);
}

void ggml_cuda_op_qwen4_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * down, ggml_tensor * sc, const ggml_tensor * silu, const ggml_tensor * up, ggml_tensor * pre,
        const ggml_tensor * mm_src1, ggml_tensor * post, const ggml_tensor * post_sig, const ggml_tensor * post_scale) {
    switch (rms->src[0]->ne[2]) {
        case 1: qwen4_hc_mix_launch<1>(ctx, rms, mul, down, sc, silu, up, pre, mm_src1, post, post_sig, post_scale); break;
        case 2: qwen4_hc_mix_launch<2>(ctx, rms, mul, down, sc, silu, up, pre, mm_src1, post, post_sig, post_scale); break;
        case 3: qwen4_hc_mix_launch<3>(ctx, rms, mul, down, sc, silu, up, pre, mm_src1, post, post_sig, post_scale); break;
        default: GGML_ABORT("qwen4 hc mix: unsupported token count");
    }
}

// ---- Qwen4 shared-expert gate + sum with the routed experts ----
// One block per token. The dot product repeats mul_mat_vec_f's arithmetic for a [n_embd, 1] f32 weight exactly (256
// threads, float2 steps, acc += w*x, the same two-level warp reduction), the sigmoid is unary.cu's, and the multiply
// and add are rounded separately as the bin_bcast kernels round them, so the result is bit-identical.
static constexpr int SHEXP_GATE_THREADS = 256;

static __global__ void __launch_bounds__(SHEXP_GATE_THREADS) qwen4_shexp_gate_add(
        const float2 * __restrict__ w2, const float * __restrict__ x, const int64_t sx1, const int ncols2,
        const float * shexp, const int64_t ssh1, const float * moe, const int64_t smoe1,
        float * dst, const int64_t sd1, const int n) {
    __shared__ float buf_iw[32];
    __shared__ float gate;

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid < 32) {
        buf_iw[tid] = 0.0f;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    const float2 * x2 = (const float2 *) (x + t*sx1);
    float sumf = 0.0f;
    for (int col2 = tid; col2 < ncols2; col2 += SHEXP_GATE_THREADS) {
        const float2 tmpx = w2[col2];
        const float2 tmpy = x2[col2];
        ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
        ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
    }
    ggml_cuda_pdl_lc();
    sumf = warp_reduce_sum<32, true>(sumf);
    if (tid % 32 == 0) {
        buf_iw[tid/32] = sumf;
    }
    __syncthreads();
    if (tid < 32) {
        sumf = buf_iw[tid];
        sumf = warp_reduce_sum<32, true>(sumf);
        if (tid == 0) {
            gate = 1.0f / (1.0f + expf(-sumf));
        }
    }
    __syncthreads();
    const float g = gate;

    for (int i = tid; i < n; i += SHEXP_GATE_THREADS) {
#if defined(GGML_USE_HIP)   // the multiply rounded on its own, as the unfused MUL then ADD (the kernel runs on RDNA4 only)
#pragma clang fp contract(off)
#endif // defined(GGML_USE_HIP)
        const float gated = shexp[i + t*ssh1] * g;
        dst[i + t*sd1] = moe[i + t*smoe1] + gated;
    }
}

void ggml_cuda_op_qwen4_shexp_gate_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * shexp,
        const ggml_tensor * moe, ggml_tensor * dst) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const int n = (int) w->ne[0];
    const int T = (int) x->ne[1];
    GGML_ASSERT(n % 2 == 0 && T >= 1 && T <= SHEXP_GATE_MAX_T);

    const dim3 block_dims(SHEXP_GATE_THREADS, 1, 1);
    const dim3 grid(T, 1, 1);
    ggml_cuda_kernel_launch(qwen4_shexp_gate_add, ggml_cuda_kernel_launch_params(grid, block_dims, 0, ctx.stream()),
            (const float2 *) w->data, (const float *) x->data, (int64_t) (x->nb[1]/sizeof(float)), n/2,
            (const float *) shexp->data, (int64_t) (shexp->nb[1]/sizeof(float)),
            (const float *) moe->data, (int64_t) (moe->nb[1]/sizeof(float)),
            (float *) dst->data, (int64_t) (dst->nb[1]/sizeof(float)), n);
}

// ---- Qwen4 GDN layer inputs ----
// q and k l2 norms: build_gdn_l2_norm is SCALE(RMS_NORM(x, eps/n), 1/sqrt(n)), which runs as rms_norm_f32<float, 32, 1,
// vec, ..., do_scale> for 128-wide aligned rows: a 32-thread block per row, a float4 per thread. One launch here for
// both, the same arithmetic per row.
static constexpr int QK_NORM_COLS = 128;

static __global__ void __launch_bounds__(32) qwen4_qk_l2norm(
        const float * q, const int64_t qs1, const int64_t qs2, const int64_t qs3, const int qn1, const int qn2, float * qd,
        const float * k, const int64_t ks1, const int64_t ks2, const int64_t ks3, const int kn1, const int kn2, float * kd,
        const int nq, const float q_eps, const float q_scale, const float k_eps, const float k_scale) {
    __shared__ float s_sum[32];
    ggml_cuda_pdl_lc();

    int r = blockIdx.x;
    const bool is_q = r < nq;
    if (!is_q) {
        r -= nq;
    }
    const int n1 = is_q ? qn1 : kn1;
    const int n2 = is_q ? qn2 : kn2;
    const int i1 = r % n1;
    const int i2 = (r / n1) % n2;
    const int i3 = r / (n1*n2);
    const float * xc   = is_q ? q + i3*qs3 + i2*qs2 + i1*qs1 : k + i3*ks3 + i2*ks2 + i1*ks1;
    float       * dstc = (is_q ? qd : kd) + (int64_t) r*QK_NORM_COLS;
    const float eps       = is_q ? q_eps   : k_eps;
    const float scale_out = is_q ? q_scale : k_scale;
    const int   ncols     = QK_NORM_COLS;
    const int   tid       = threadIdx.x;

    ggml_cuda_pdl_sync();

    const float4 xs = ((const float4 *) xc)[tid];
    float tmp = 0.0f;
    tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    tmp = block_reduce<block_reduce_method::SUM, 32>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 rr = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
    rr.x *= scale_out;
    rr.y *= scale_out;
    rr.z *= scale_out;
    rr.w *= scale_out;
    ((float4 *) dstc)[tid] = rr;
}

void ggml_cuda_op_qwen4_qk_l2norm(ggml_backend_cuda_context & ctx, const ggml_tensor * qn, ggml_tensor * qs,
        const ggml_tensor * kn, ggml_tensor * ks) {
    const ggml_tensor * q = qn->src[0];
    const ggml_tensor * k = kn->src[0];
    GGML_ASSERT(q->ne[0] == QK_NORM_COLS && k->ne[0] == QK_NORM_COLS);
    float q_eps, k_eps, q_scale, k_scale;
    memcpy(&q_eps,   qn->op_params, sizeof(float));
    memcpy(&k_eps,   kn->op_params, sizeof(float));
    memcpy(&q_scale, qs->op_params, sizeof(float));
    memcpy(&k_scale, ks->op_params, sizeof(float));
    const int nq = (int) (q->ne[1]*q->ne[2]*q->ne[3]);
    const int nk = (int) (k->ne[1]*k->ne[2]*k->ne[3]);
    const int64_t ts = sizeof(float);
    ggml_cuda_kernel_launch(qwen4_qk_l2norm, ggml_cuda_kernel_launch_params(dim3(nq + nk, 1, 1), dim3(32, 1, 1), 0, ctx.stream()),
            (const float *) q->data, (int64_t) (q->nb[1]/ts), (int64_t) (q->nb[2]/ts), (int64_t) (q->nb[3]/ts),
            (int) q->ne[1], (int) q->ne[2], (float *) qs->data,
            (const float *) k->data, (int64_t) (k->nb[1]/ts), (int64_t) (k->nb[2]/ts), (int64_t) (k->nb[3]/ts),
            (int) k->ne[1], (int) k->ne[2], (float *) ks->data,
            nq, q_eps, q_scale, k_eps, k_scale);
}

// gate[h, t] = softplus(alpha[h, t] + dt[h])*A[h] (the add, then unary_gated softplus*A) and beta[h, t] = sigmoid(b[h, t])
static __device__ __forceinline__ float qwen4_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));   // unary.cu op_softplus
}

static __global__ void __launch_bounds__(256) qwen4_gdn_gate_beta(
        const float * alpha, const int64_t sa1, const float * dt, const float * A,
        const float * braw, const int64_t sb1, const int64_t sb2,
        float * gate, const int64_t sg1, float * beta, const int64_t sbd1, const int64_t sbd2, const int H, const int T) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    for (int i = threadIdx.x; i < H*T; i += blockDim.x) {
        const int h = i % H;
        const int t = i / H;
        const float biased = alpha[h + t*sa1] + dt[h];
        gate[h + t*sg1] = qwen4_softplus(biased) * A[h];
        const float b = braw[h*sb1 + t*sb2];
        beta[h*sbd1 + t*sbd2] = 1.0f / (1.0f + expf(-b));   // unary.cu op_sigmoid
    }
}

void ggml_cuda_op_qwen4_gdn_gate_beta(ggml_backend_cuda_context & ctx, const ggml_tensor * add, const ggml_tensor * mul,
        ggml_tensor * gate, const ggml_tensor * beta_view, ggml_tensor * beta) {
    const ggml_tensor * alpha = add->src[0]->op == GGML_OP_NONE ? add->src[1] : add->src[0];
    const ggml_tensor * dt    = add->src[0] == alpha ? add->src[1] : add->src[0];
    const ggml_tensor * A     = mul->src[0]->op == GGML_OP_NONE ? mul->src[0] : mul->src[1];
    const int H = (int) alpha->ne[0];
    const int T = (int) alpha->ne[1];
    const int64_t ts = sizeof(float);
    ggml_cuda_kernel_launch(qwen4_gdn_gate_beta, ggml_cuda_kernel_launch_params(dim3(1, 1, 1), dim3(256, 1, 1), 0, ctx.stream()),
            (const float *) alpha->data, (int64_t) (alpha->nb[1]/ts), (const float *) dt->data, (const float *) A->data,
            (const float *) beta_view->data, (int64_t) (beta_view->nb[1]/ts), (int64_t) (beta_view->nb[2]/ts),
            (float *) gate->data, (int64_t) (gate->nb[1]/ts),
            (float *) beta->data, (int64_t) (beta->nb[1]/ts), (int64_t) (beta->nb[2]/ts), H, T);
}

// ---- Qwen4 GDN convolution step + q/k l2 norms ----
// A block per 128 channels (one head). Each thread holds its channel's window (3 columns of history, then the n_t new
// columns), computes the convolution and silu as ssm_conv_f32<true, 128, 4> does, and writes the columns of the window
// the state keeps. In the q and k heads the warps then normalize one token each, as rms_norm_f32 (32 threads, float4)
// does. Two layouts: the window as [3 + T, C] (decode: the state keeps the last 3 columns) or as [C, 3 + T] (rollback
// for drafts: the state keeps the whole window), given by the strides. In the rollback form the history columns are
// read from the cache through their indices (cols), as the GET_ROWS before the concat does.
static constexpr int GDN_CONV_W   = 4;
static constexpr int GDN_CONV_WIN = GDN_CONV_W - 1 + SHEXP_GATE_MAX_T;

static __global__ void __launch_bounds__(QK_NORM_COLS) qwen4_gdn_conv_qk(
        const float * past, const int64_t ps_c, const int64_t ps_k, const int32_t * cols,
        const char * x, const int64_t xs_c, const int64_t xs_t,
        const float * w, const int64_t w_s1, float * state, const int64_t st_c, const int64_t st_k, const int keep_first,
        float * y, const int64_t y_s1, float * qd, float * kd, const int hq, const int hk,
        const float q_eps, const float q_scale, const float k_eps, const float k_scale, const int n_t) {
    __shared__ float sm[SHEXP_GATE_MAX_T][QK_NORM_COLS];
    ggml_cuda_pdl_lc();

    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    const int c   = h*QK_NORM_COLS + tid;
    const int n_w = GDN_CONV_W - 1 + n_t;

    float wr[GDN_CONV_W];
    float win[GDN_CONV_WIN];

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int j = 0; j < GDN_CONV_W; j++) {
        wr[j] = w[c*w_s1 + j];
    }
    // the whole window is read before anything is written (the state may be updated in place)
#pragma unroll
    for (int k = 0; k < GDN_CONV_WIN; ++k) {
        if (k < GDN_CONV_W - 1) {
            win[k] = past[c*ps_c + (cols ? (int64_t) cols[k] : k)*ps_k];
        } else if (k < n_w) {
            win[k] = *(const float *) (x + c*xs_c + (k - (GDN_CONV_W - 1))*xs_t);
        } else {
            win[k] = 0.0f;
        }
    }
    const float b = 0.0f;   // no conv bias; ssm_conv_f32 adds it all the same

#pragma unroll
    for (int i = 0; i < SHEXP_GATE_MAX_T; i++) {
        if (i < n_t) {
            float sumf = 0.0f;
#pragma unroll
            for (int j = 0; j < GDN_CONV_W; j++) {
                sumf += win[i + j] * wr[j];
            }
            sumf += b;
            const float yv = ggml_cuda_op_silu_single(sumf);
            y[i*y_s1 + c] = yv;
            sm[i][tid] = yv;
        }
    }
#pragma unroll
    for (int k = 0; k < GDN_CONV_WIN; ++k) {
        if (k >= keep_first && k < n_w) {
            state[c*st_c + (k - keep_first)*st_k] = win[k];
        }
    }
    if (h >= hq + hk) {
        return;
    }
    __syncthreads();

    const bool  is_q      = h < hq;
    const float eps       = is_q ? q_eps   : k_eps;
    const float scale_out = is_q ? q_scale : k_scale;
    const int   lane      = tid % 32;
    for (int i = tid / 32; i < n_t; i += QK_NORM_COLS / 32) {
        const float4 xs = make_float4(sm[i][4*lane + 0], sm[i][4*lane + 1], sm[i][4*lane + 2], sm[i][4*lane + 3]);
        const int ncols = QK_NORM_COLS;
        float tmp = 0.0f;
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        tmp = block_reduce<block_reduce_method::SUM, 32>(tmp, (float *) nullptr);
        const float scale = rsqrtf(tmp / ncols + eps);
        float4 rr = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        rr.x *= scale_out;
        rr.y *= scale_out;
        rr.z *= scale_out;
        rr.w *= scale_out;
        float * dst = is_q ? qd + ((int64_t) i*hq + h)*QK_NORM_COLS : kd + ((int64_t) i*hk + (h - hq))*QK_NORM_COLS;
        ((float4 *) dst)[lane] = rr;
    }
}

void ggml_cuda_op_qwen4_gdn_conv_qk(ggml_backend_cuda_context & ctx, const ggml_tensor * concat, const ggml_tensor * cpy,
        const ggml_tensor * conv, ggml_tensor * silu, const ggml_tensor * qn, ggml_tensor * qs,
        const ggml_tensor * kn, ggml_tensor * ks) {
    const int     dim  = ggml_get_op_params_i32(concat, 0);
    // [3, C] or [C, 3]; or GET_ROWS(cache [C, H], cols [3]), read from the cache directly
    const bool    idx  = ggml_cuda_qwen4_gdn_conv_indexed(concat);
    const ggml_tensor * past = idx ? concat->src[0]->src[0] : concat->src[0];
    const int32_t * cols = idx ? (const int32_t *) concat->src[0]->src[1]->data : nullptr;
    const ggml_tensor * x    = concat->src[1];   // [T, C] or [C, T]
    const ggml_tensor * w    = conv->src[1];     // [4, C]
    const ggml_tensor * kept = cpy->src[0];      // the columns of the window the state keeps
    const ggml_tensor * st   = cpy->src[1];
    const int C   = (int) w->ne[1];
    const int n_t = (int) conv->ne[1];
    const int64_t ts = sizeof(float);
    // the first kept column, and the state's strides per channel and per column (it is written in kept's element order)
    const int64_t off   = (const char *) kept->data - (const char *) concat->data;
    const int     first = (int) (dim == 0 ? off / ts : off / concat->nb[1]);
    const int64_t n_k   = dim == 0 ? kept->ne[0] : kept->ne[1];
    const int64_t st_c  = dim == 0 ? n_k : 1;
    const int64_t st_k  = dim == 0 ? 1 : C;
    float q_eps, k_eps, q_scale, k_scale;
    memcpy(&q_eps,   qn->op_params, sizeof(float));
    memcpy(&k_eps,   kn->op_params, sizeof(float));
    memcpy(&q_scale, qs->op_params, sizeof(float));
    memcpy(&k_scale, ks->op_params, sizeof(float));
    const int hq = (int) qn->src[0]->ne[1];
    const int hk = (int) kn->src[0]->ne[1];
    GGML_ASSERT(C % QK_NORM_COLS == 0 && w->ne[0] == GDN_CONV_W && n_t >= 1 && n_t <= SHEXP_GATE_MAX_T);
    ggml_cuda_kernel_launch(qwen4_gdn_conv_qk,
            ggml_cuda_kernel_launch_params(dim3(C / QK_NORM_COLS, 1, 1), dim3(QK_NORM_COLS, 1, 1), 0, ctx.stream()),
            (const float *) past->data, (int64_t) (past->nb[dim == 0 ? 1 : 0]/ts), (int64_t) (past->nb[dim == 0 ? 0 : 1]/ts), cols,
            (const char *) x->data, (int64_t) x->nb[dim == 0 ? 1 : 0], (int64_t) x->nb[dim == 0 ? 0 : 1],
            (const float *) w->data, (int64_t) (w->nb[1]/ts), (float *) st->data, st_c, st_k, first,
            (float *) silu->data, (int64_t) (silu->nb[1]/ts), (float *) qs->data, (float *) ks->data, hq, hk,
            q_eps, q_scale, k_eps, k_scale, n_t);
}

// ---- Qwen4 / Qwen3.5 GDN layer output ----
// build_norm_gated: MUL(MUL(RMS_NORM(x), w), SIGMOID(z)) (qwen4exp) or SILU(z) (qwen35, qwen35moe, qwen3next) on
// 128-wide rows, which runs as rms_norm_f32<float, 32, 1, vec, mul> (a 32-thread block per row, a float4 per thread)
// and unary_gated_op_kernel<op_sigmoid or op_silu>; then ssm_out's mul_mat_vec_q quantizes the result with
// quantize_q8_1. Here a warp per row does all three with the same arithmetic. The q8_1 copy goes into a q8_1 cache
// slot (yq, nullptr if none) that the matmul then finds.
static constexpr int GDN_OUT_COLS  = 128;
static constexpr int GDN_OUT_WARPS = 8;

template <bool silu>
static __global__ void __launch_bounds__(32*GDN_OUT_WARPS) qwen4_gdn_out_gate(
        const float * x, const int64_t xs1, const int64_t xs2, const int64_t xs3, const int n1, const int n2,
        const float * w, const float * z, const int64_t zs1, const int64_t zs2, const int64_t zs3, const float eps,
        float * dst, block_q8_1 * yq, const int n_rows) {
    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x % 32;
    const int r    = blockIdx.x*GDN_OUT_WARPS + threadIdx.x/32;
    if (r >= n_rows) {
        return;   // whole warps only: no block-wide sync below
    }
    const int i1 = r % n1;
    const int i2 = (r / n1) % n2;
    const int i3 = r / (n1*n2);

    ggml_cuda_pdl_sync();

    const float4 xs = ((const float4 *) (x + i3*xs3 + i2*xs2 + i1*xs1))[lane];
    const float4 zz = ((const float4 *) (z + i3*zs3 + i2*zs2 + i1*zs1))[lane];
    const float4 m  = ((const float4 *) w)[lane];

    // rms_norm_f32 (block_reduce<SUM, 32> is one warp reduction), then the fused multiply by w
    float tmp = 0.0f;
    tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    tmp = block_reduce_policy<block_reduce_method::SUM, float>::reduce(tmp);
    const float scale = rsqrtf(tmp / GDN_OUT_COLS + eps);
    float4 rr = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
    rr.x *= m.x;
    rr.y *= m.y;
    rr.z *= m.z;
    rr.w *= m.w;

    // unary_gated: op_sigmoid(z) * normed, or op_silu(z) * normed (ggml_cuda_op_silu_single)
    float4 o;
    if constexpr (silu) {
        o.x = (zz.x / (1.0f + expf(-zz.x))) * rr.x;
        o.y = (zz.y / (1.0f + expf(-zz.y))) * rr.y;
        o.z = (zz.z / (1.0f + expf(-zz.z))) * rr.z;
        o.w = (zz.w / (1.0f + expf(-zz.w))) * rr.w;
    } else {
        o.x = (1.0f / (1.0f + expf(-zz.x))) * rr.x;
        o.y = (1.0f / (1.0f + expf(-zz.y))) * rr.y;
        o.z = (1.0f / (1.0f + expf(-zz.z))) * rr.z;
        o.w = (1.0f / (1.0f + expf(-zz.w))) * rr.w;
    }
    ((float4 *) (dst + (int64_t) r*GDN_OUT_COLS))[lane] = o;

    if (yq == nullptr) {
        return;
    }
    // quantize_q8_1: a block of 32 values is 8 lanes here; max and the integer sum do not depend on the order
    float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, off, 32));
    }
    const float  d  = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(o.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(o.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : roundf(o.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : roundf(o.w / d);
    int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        sum += ggml_cuda_shfl_xor(sum, off, 32);
    }
    block_q8_1 * yb = yq + (int64_t) r*(GDN_OUT_COLS/QK8_1) + lane/8;
    char4 qv;
    qv.x = q0;
    qv.y = q1;
    qv.z = q2;
    qv.w = q3;
    *((char4 *) (yb->qs + 4*(lane % 8))) = qv;
    if (lane % 8 == 0) {
        yb->ds = make_half2(d, d * sum);
    }
}

void ggml_cuda_op_qwen4_gdn_out(ggml_backend_cuda_context & ctx, const ggml_tensor * rn, const ggml_tensor * mw,
        const ggml_tensor * sig, ggml_tensor * out, const ggml_tensor * mm_src1) {
    const ggml_tensor * x = rn->src[0];
    const ggml_tensor * w = mw->src[0] == rn ? mw->src[1] : mw->src[0];
    const ggml_tensor * z = sig->src[0];
    GGML_ASSERT(x->ne[0] == GDN_OUT_COLS && z->ne[0] == GDN_OUT_COLS && ggml_nelements(w) == GDN_OUT_COLS);
    float eps;
    memcpy(&eps, rn->op_params, sizeof(float));
    const int     n_rows = (int) (x->ne[1]*x->ne[2]*x->ne[3]);
    const int64_t ts     = sizeof(float);
    cudaStream_t  stream = ctx.stream();

    block_q8_1 * yq = nullptr;
    if (mm_src1) {
        // the matmul's input is a reshape of out: [ne10, rows]; only without row padding, so the layout is the same
        const int64_t ne10 = mm_src1->ne[0];
        const size_t  size = (size_t) ggml_nrows(mm_src1) * ne10/QK8_1 * sizeof(block_q8_1);
        if (ne10 % MATRIX_ROW_PADDING == 0) {
            yq = (block_q8_1 *) ctx.q8_1_cache.reserve(mm_src1, ne10, size, stream);
        }
    }
    const int nb = (n_rows + GDN_OUT_WARPS - 1) / GDN_OUT_WARPS;
    const bool silu = ggml_get_unary_op(sig) == GGML_UNARY_OP_SILU;
    GGML_ASSERT(silu || ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID);
    ggml_cuda_kernel_launch(silu ? qwen4_gdn_out_gate<true> : qwen4_gdn_out_gate<false>,
            ggml_cuda_kernel_launch_params(dim3(nb, 1, 1), dim3(32*GDN_OUT_WARPS, 1, 1), 0, stream),
            (const float *) x->data, (int64_t) (x->nb[1]/ts), (int64_t) (x->nb[2]/ts), (int64_t) (x->nb[3]/ts),
            (int) x->ne[1], (int) x->ne[2], (const float *) w->data,
            (const float *) z->data, (int64_t) (z->nb[1]/ts), (int64_t) (z->nb[2]/ts), (int64_t) (z->nb[3]/ts), eps,
            (float *) out->data, yq, n_rows);
}

// ---- Qwen4 attention output gate ----
// gated attention: CONT(view of the gate half of Qcur_full) UNARY(SIGMOID) MUL(attn, sig) -- cpy_scalar and
// unary_gated_op_kernel<op_sigmoid>, then attn_output's mul_mat_vec_q quantizes the result with quantize_q8_1. Here a
// thread per 4 values does all three with the same arithmetic and writes the q8_1 copy to a q8_1 cache slot (yq,
// nullptr if none).
static constexpr int ATTN_GATE_THREADS = 256;

static __global__ void __launch_bounds__(ATTN_GATE_THREADS) qwen4_attn_gate(
        const float * g, const int64_t gs1, const int64_t gs2, const int ne0, const int C,
        const float * a, const int64_t as1, float * dst, block_q8_1 * yq, const int n4) {
    ggml_cuda_pdl_lc();
    const int f = blockIdx.x*ATTN_GATE_THREADS + threadIdx.x;
    if (f >= n4) {
        return;   // whole q8_1 blocks (8 threads) only, C % 32 == 0
    }
    const int t = f / (C/4);
    const int c = (f - t*(C/4))*4;
    const int h = c / ne0;
    const int e = c - h*ne0;

    ggml_cuda_pdl_sync();

    const float4 gg = *(const float4 *) (g + t*gs2 + h*gs1 + e);
    const float4 aa = *(const float4 *) (a + t*as1 + c);
    float4 o;
    o.x = (1.0f / (1.0f + expf(-gg.x))) * aa.x;
    o.y = (1.0f / (1.0f + expf(-gg.y))) * aa.y;
    o.z = (1.0f / (1.0f + expf(-gg.z))) * aa.z;
    o.w = (1.0f / (1.0f + expf(-gg.w))) * aa.w;
    *(float4 *) (dst + (int64_t) t*C + c) = o;

    if (yq == nullptr) {
        return;
    }
    // quantize_q8_1 as in qwen4_gdn_out_gate: a block of 32 values is 8 threads
    float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, off, 32));
    }
    const float  d  = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(o.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(o.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : roundf(o.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : roundf(o.w / d);
    int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        sum += ggml_cuda_shfl_xor(sum, off, 32);
    }
    const int    k  = t*C + c;
    block_q8_1 * yb = yq + k/QK8_1;
    char4 qv;
    qv.x = q0;
    qv.y = q1;
    qv.z = q2;
    qv.w = q3;
    *((char4 *) (yb->qs + k % QK8_1)) = qv;
    if (k % QK8_1 == 0) {
        yb->ds = make_half2(d, d * sum);
    }
}

void ggml_cuda_op_qwen4_attn_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * cont, const ggml_tensor * sig,
        ggml_tensor * mul, const ggml_tensor * mm_src1) {
    GGML_UNUSED(sig);
    const ggml_tensor * g = cont->src[0];
    const ggml_tensor * a = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const int     ne0 = (int) g->ne[0];
    const int     C   = (int) (g->ne[0]*g->ne[1]);
    const int     T   = (int) g->ne[2];
    const int64_t ts  = sizeof(float);
    cudaStream_t  stream = ctx.stream();

    block_q8_1 * yq = nullptr;
    if (mm_src1) {
        // the matmul's input is mul itself or a reshape of it: [C, T], no row padding, so the layout is the same
        GGML_ASSERT(mm_src1->ne[0] == C && C % MATRIX_ROW_PADDING == 0);
        const size_t size = (size_t) ggml_nrows(mm_src1) * C/QK8_1 * sizeof(block_q8_1);
        yq = (block_q8_1 *) ctx.q8_1_cache.reserve(mm_src1, C, size, stream);
    }
    const int n4 = C*T/4;
    ggml_cuda_kernel_launch(qwen4_attn_gate,
            ggml_cuda_kernel_launch_params(dim3((n4 + ATTN_GATE_THREADS - 1) / ATTN_GATE_THREADS, 1, 1),
                                           dim3(ATTN_GATE_THREADS, 1, 1), 0, stream),
            (const float *) g->data, (int64_t) (g->nb[1]/ts), (int64_t) (g->nb[2]/ts), ne0, C,
            (const float *) a->data, (int64_t) (C), (float *) mul->data, yq, n4);
}
