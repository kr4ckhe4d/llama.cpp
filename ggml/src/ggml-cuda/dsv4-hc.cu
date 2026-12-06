#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "convert.cuh"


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
// Activations stay f32 (bf16 in shared memory for 2-3 tokens) where the separate path quantizes them to q8_1, so the
// results differ by about the q8_1 rounding (test-backend-ops NMSE 3e-7 .. 1e-4 against the CPU reference).

static constexpr int HC_MIX_THREADS   = 256;
static constexpr int HC_MIX_WARPS     = HC_MIX_THREADS / 32;
static_assert(HC_MIX_EPB % HC_MIX_WARPS == 0 && HC_MIX_NHC == DSV4_HC, "hc mix block layout");

// Each lane takes 8 of the 32 int8 of a q8_0 block (part q of 4). The weights of a lane are loaded into registers
// before anything else in the kernel, so their latency overlaps the norm / silu prologue.
struct hc_mix_wpart {
    uint32_t q[2];   // 8 int8
    float    d;
};

static __device__ __forceinline__ hc_mix_wpart hc_mix_load_part(const block_q8_0 * b, int q) {
    const uint16_t * p = (const uint16_t *) (b->qs + 8*q);   // qs sits at an even offset: 16-bit loads
    hc_mix_wpart r;
    r.q[0] = (uint32_t) p[0] | ((uint32_t) p[1] << 16);
    r.q[1] = (uint32_t) p[2] | ((uint32_t) p[3] << 16);
    r.d    = __half2float(b->d);
    return r;
}

static __device__ __forceinline__ float hc_mix_q(const hc_mix_wpart & w, int i) {
    return (float) (int8_t) ((w.q[i/4] >> (8*(i%4))) & 0xff);
}


// gamma*x (not yet normalized) in shared memory: f32 for one token (32 KiB at n_embd 2048), bf16 for 2-3 tokens. The
// raw residual streams can exceed the f16 range; bf16 keeps 8 bits of mantissa, no coarser than the q8_1 activations
// of the separate path.
template <int T> struct hc_mix_xs_type { using type = nv_bfloat16; };
template <>      struct hc_mix_xs_type<1> { using type = float; };

static __device__ __forceinline__ void hc_mix_get8(const float * p, float * v) {
    const float4 a = ((const float4 *) p)[0];
    const float4 b = ((const float4 *) p)[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
static __device__ __forceinline__ void hc_mix_get8(const nv_bfloat16 * p, float * v) {
    const uint4 u = *(const uint4 *) p;
    const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2*i + 0] = __uint_as_float(w[i] << 16);
        v[2*i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

// EPT = n_embd / HC_MIX_THREADS: elements of each stream per thread in the norm pass (compile time, so x and gamma
// are loaded into registers in one batch). Loads complete in order (vmcnt), so the loads used first are issued first:
// x and gamma, then the weights, which arrive while the norm is computed.
static constexpr int HC_MIX_DOWN_THREADS = 1024;
static constexpr int HC_MIX_DOWN_ROWS    = 8;

template <int T, int NE, int NT, int ROWS>
static __global__ void __launch_bounds__(NT) qwen4_hc_mix_down(
        const float * __restrict__ x, const int64_t sx1, const int64_t sx2,
        const float * __restrict__ wn, const int64_t swn1,
        const block_q8_0 * __restrict__ wd, const int64_t swd1, const int nrows,
        float * __restrict__ xn, const int64_t sxn1,
        float * __restrict__ lo, const int64_t slo1,
        const float eps, const float scale) {
    constexpr int HC     = DSV4_HC;
    constexpr int NW     = NT / 32;                       // warps per block
    constexpr int WPR = NW / ROWS;  // warps per down row
    constexpr int n_embd = NE;
    constexpr int EPT    = (NE + NT - 1) / NT;            // elements of each stream per thread
    constexpr int K      = HC*n_embd;
    using xs_t = typename hc_mix_xs_type<T>::type;
    extern __shared__ char hc_mix_smem[];
    xs_t * xs = (xs_t *) hc_mix_smem;   // [T][K]
    __shared__ float red[NW][T*HC];
    __shared__ float inv[T*HC];

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;

    // 0a. x and gamma of this thread: e = tid + i*NT
    float xr[T][HC][EPT];
    float gr[HC][EPT];
#pragma unroll
    for (int h = 0; h < HC; ++h) {
#pragma unroll
        for (int i = 0; i < EPT; ++i) {
            const int e = tid + i*NT;
            if (NE % NT == 0 || e < NE) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    xr[t][h][i] = x[e + h*sx1 + t*sx2];
                }
                gr[h][i] = wn[e + h*swn1];
            }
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
    hc_mix_wpart wp[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int ib = ib0 + j*stride;
        if (row < nrows && ib < nb) {
            wp[j] = hc_mix_load_part(wd + (int64_t) row*swd1 + ib, q);
        }
    }

    // 1. gamma*x into shared memory, sum of squares of each stream of each token
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int h = 0; h < HC; ++h) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < EPT; ++i) {
                if (NE % NT == 0 || tid + i*NT < NE) {
                    const float v = xr[t][h][i];
                    s += v*v;
                    xs[t*K + h*n_embd + tid + i*NT] = ggml_cuda_cast<xs_t>(v*gr[h][i]);
                }
            }
            s = warp_reduce_sum<32>(s);
            if (lane == 0) {
                red[warp][t*HC + h] = s;
            }
        }
    }
    __syncthreads();
    if (tid < T*HC) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            s += red[w][tid];
        }
        inv[tid] = rsqrtf(s / n_embd + eps);
    }
    __syncthreads();

    // 2. this block's slice of the normalized streams (f32, read by hc_pre in the second kernel)
    const int chunk = (K + gridDim.x - 1) / gridDim.x;
    for (int j = tid; j < T*chunk; j += NT) {
        const int t = j / chunk;
        const int k = blockIdx.x*chunk + (j - t*chunk);
        if (k < K) {
            const int h = k / n_embd;
            const int e = k - h*n_embd;
            xn[k + t*sxn1] = x[e + h*sx1 + t*sx2] * inv[t*HC + h] * wn[e + h*swn1];
        }
    }

    // 3. down+inject rows from the registers; 1/rms of the block's stream applied per block
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int ib = ib0 + j*stride;
        if (row < nrows && ib < nb) {
            const int h = ib / nbh;
            float w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] = hc_mix_q(wp[j], i);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float xv[8];
                hc_mix_get8(xs + t*K + ib*QK8_0 + 8*q, xv);
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s += w[i]*xv[i];
                }
                acc[t] += (wp[j].d*inv[t*HC + h])*s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = warp_reduce_sum<32>(acc[t]);
    }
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

static constexpr int HC_MIX_UP_MAXB = HC_MIX_MAX_LO / QK8_0 / 8;   // q8_0 blocks per lane and row in the up kernel
static constexpr int HC_MIX_UP_EPW  = HC_MIX_EPB / HC_MIX_WARPS;   // embedding columns per warp
static constexpr int HC_MIX_UP_RPW  = HC_MIX_UP_EPW*DSV4_HC;       // rows per warp

template <int T>
static __global__ void __launch_bounds__(HC_MIX_THREADS) qwen4_hc_mix_up_pre(
        const float * __restrict__ lo, const int64_t slo1, const int n_lo,
        const block_q8_0 * __restrict__ wu, const int64_t swu1,
        const float * __restrict__ xn, const int64_t sxn1,
        float * __restrict__ dst, const int64_t sd1,
        const int n_embd, const float pre_scale) {
    constexpr int HC = DSV4_HC;
    __shared__ float los[T][HC_MIX_MAX_LO];

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int q    = lane % 4;
    const int nb   = n_lo / QK8_0;
    const int e0   = (blockIdx.x*HC_MIX_WARPS + warp)*HC_MIX_UP_EPW;   // first embedding column of this warp

    // 0. loads in the order of use (they complete in order): the down rows for silu, the weights, the streams
    constexpr int LPT = (HC_MIX_MAX_LO + HC_MIX_THREADS - 1) / HC_MIX_THREADS;
    float lv[T][LPT];
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < LPT; ++i) {
            const int c = tid + i*HC_MIX_THREADS;
            if (c < n_lo) {
                lv[t][i] = lo[c + t*slo1];
            }
        }
    }
    // weights of this lane: rows h*n_embd + e for the warp's columns e and all streams h
    hc_mix_wpart wp[HC_MIX_UP_RPW][HC_MIX_UP_MAXB];
#pragma unroll
    for (int r = 0; r < HC_MIX_UP_RPW; ++r) {
        const block_q8_0 * wrow = wu + (int64_t) ((r % HC)*n_embd + e0 + r / HC)*swu1;
#pragma unroll
        for (int j = 0; j < HC_MIX_UP_MAXB; ++j) {
            const int ib = lane/4 + 8*j;
            if (ib < nb) {
                wp[r][j] = hc_mix_load_part(wrow + ib, q);
            }
        }
    }
    // lanes l < EPW*T finish column e0 + l/T of token l%T; their normalized streams
    const int el = lane / T;
    const int te = lane % T;
    float xv[HC];
    if (lane < HC_MIX_UP_EPW*T) {
#pragma unroll
        for (int ih = 0; ih < HC; ++ih) {
            xv[ih] = xn[ih*n_embd + e0 + el + te*sxn1];
        }
    }

    // 1. silu of the down rows
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < LPT; ++i) {
            const int c = tid + i*HC_MIX_THREADS;
            if (c < n_lo) {
                los[t][c] = lv[t][i] / (1.0f + expf(-lv[t][i]));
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
    for (int j = 0; j < HC_MIX_UP_MAXB; ++j) {
        const int ib = lane/4 + 8*j;
        if (ib < nb) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float x8[8];
                hc_mix_get8(&los[t][ib*QK8_0 + 8*q], x8);
#pragma unroll
                for (int r = 0; r < HC_MIX_UP_RPW; ++r) {
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s += hc_mix_q(wp[r][j], i)*x8[i];
                    }
                    acc[r][t] += wp[r][j].d*s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < HC_MIX_UP_RPW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = warp_reduce_sum<32>(acc[r][t]);
        }
    }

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
    }
}

template <int T>
static void qwen4_hc_mix_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * down, ggml_tensor * sc, const ggml_tensor * silu, const ggml_tensor * up, ggml_tensor * pre) {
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

    const dim3 block_dims(HC_MIX_THREADS, 1, 1);
    // 1024 threads, 8 rows (4 warps each) a block: every block reads all of x and gamma, so fewer, bigger blocks
    // cut that L2 traffic (33 blocks: 5.2 / 8.0 us at 1 / 3 tokens cache-warm, against 7.0 / 14.3 with 130 blocks of 256)
    const dim3 grid_down((nrows + HC_MIX_DOWN_ROWS - 1) / HC_MIX_DOWN_ROWS, 1, 1);
    const dim3 block_down(HC_MIX_DOWN_THREADS, 1, 1);
    const size_t smem = (size_t) T*K*sizeof(typename hc_mix_xs_type<T>::type);
    auto down_kernel = n_embd == 2048 ? qwen4_hc_mix_down<T, 2048, HC_MIX_DOWN_THREADS, HC_MIX_DOWN_ROWS>
                                      : qwen4_hc_mix_down<T, 2560, HC_MIX_DOWN_THREADS, HC_MIX_DOWN_ROWS>;
    GGML_ASSERT(n_embd == 2048 || n_embd == 2560);
    ggml_cuda_kernel_launch(down_kernel, ggml_cuda_kernel_launch_params(grid_down, block_down, smem, ctx.stream()),
            (const float *) x->data, (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)),
            (const float *) wn->data, (int64_t) (wn->ne[1] == 1 ? 0 : wn->nb[1]/sizeof(float)),
            (const block_q8_0 *) wd->data, (int64_t) (wd->nb[1]/sizeof(block_q8_0)), nrows,
            (float *) mul->data, (int64_t) (mul->nb[2]/sizeof(float)),
            (float *) sc->data, (int64_t) (sc->nb[1]/sizeof(float)),
            eps, scale);

    const dim3 grid_up(n_embd / HC_MIX_EPB, 1, 1);   // HC_MIX_EPB columns per block
    ggml_cuda_kernel_launch(qwen4_hc_mix_up_pre<T>, ggml_cuda_kernel_launch_params(grid_up, block_dims, 0, ctx.stream()),
            (const float *) lo->data, (int64_t) (lo->nb[1]/sizeof(float)), n_lo,
            (const block_q8_0 *) wu->data, (int64_t) (wu->nb[1]/sizeof(block_q8_0)),
            (const float *) mul->data, (int64_t) (mul->nb[2]/sizeof(float)),
            (float *) pre->data, (int64_t) (pre->nb[1]/sizeof(float)),
            n_embd, pscale);
}

void ggml_cuda_op_qwen4_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * down, ggml_tensor * sc, const ggml_tensor * silu, const ggml_tensor * up, ggml_tensor * pre) {
    switch (rms->src[0]->ne[2]) {
        case 1: qwen4_hc_mix_launch<1>(ctx, rms, mul, down, sc, silu, up, pre); break;
        case 2: qwen4_hc_mix_launch<2>(ctx, rms, mul, down, sc, silu, up, pre); break;
        case 3: qwen4_hc_mix_launch<3>(ctx, rms, mul, down, sc, silu, up, pre); break;
        default: GGML_ABORT("qwen4 hc mix: unsupported token count");
    }
}
