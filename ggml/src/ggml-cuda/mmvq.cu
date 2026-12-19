#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

// small_k on RDNA4 (small_k in GGML_CUDA_RDNA4_OFF turns it off). It pays only when one warp covers the whole row in
// one loop iteration (Q8_0 K <= 256, Q6_K K <= 512). With more iterations a warp runs them back to back: Q6_K K = 2048
// (8 blocks, 4 iterations) took 31.6 us against 25.1 on the 8-warp block, Q8_0 K = 512 12.1 against 5.2.
static bool rdna4_small_k_enabled() {
    return !ggml_cuda_rdna4_off(GGML_CUDA_RDNA4_OPT_SMALL_K);
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        // 2..8 columns (MTP / draft verify): one warp per row left small matrices (e.g. 260-row hyper-connection
        // down) with too few waves in flight; use the generic counts.
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    // RDNA4, one token, small K (e.g. Qwen4 hyper-connection up K=256, expert down K=512): one row per warp instead of
    // the whole 8-warp block on one row, where most lanes would idle. Chosen on the host by should_use_small_k.
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        if (small_k) {
            return nwarps;
        }
        return ncols_dst == 1 ? 1 : 2;  // 2..8 columns: two rows per block as the generic table
    }
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// The fused gate/up/GLU kernels can also write the q8_1 copy of dst for the matmul that reads it next. A q8_1 group
// (32 consecutive dst elements) is spread over several blocks, so each lane that stored an element counts it into
// its group (after a fence); the warp that completes a group reads the 32 values back (device-scope loads) and
// rounds them as quantize_q8_1 does, then resets the counter for the next kernel.

// count the element at p (nullptr: none) into its group; the group index if this completed it, else -1. Call after a
// __threadfence that follows the store.
static __device__ __forceinline__ int mmvq_q8_count(const ggml_cuda_mm_fusion_args_device & fusion, const float * p) {
    if (p == nullptr) {
        return -1;
    }
    const int g = (int) ((p - fusion.q8_base) / QK8_1);
    return atomicAdd(fusion.q8_cnt + g, 1u) == QK8_1 - 1 ? g : -1;
}

// the whole warp quantizes the groups that lanes 0..max_lanes-1 completed
template <int max_lanes>
static __device__ __forceinline__ void mmvq_q8_finish(const ggml_cuda_mm_fusion_args_device & fusion, const int done) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(max_lanes <= warp_size, "one row per lane");
    const int lane = threadIdx.x;
#pragma unroll
    for (int src = 0; src < max_lanes; ++src) {
        const int g = ggml_cuda_shfl(done, src, warp_size);
        if (g < 0) {
            continue;
        }
        __threadfence();
        float xi = 0.0f;
        if (lane < QK8_1) {
#if defined(GGML_USE_HIP)
            xi = __hip_atomic_load(fusion.q8_base + (int64_t) g*QK8_1 + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
            xi = __ldcg(fusion.q8_base + (int64_t) g*QK8_1 + lane);
#endif
        }
        const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
        const float d    = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);
        const int  sum   = warp_reduce_sum<QK8_1, true>((int) q);
        if (lane < QK8_1) {
            block_q8_1 * yb = (block_q8_1 *) fusion.q8_out + g;
            yb->qs[lane] = q;
            if (lane == 0) {
                yb->ds = make_half2(d, d * sum);
                fusion.q8_cnt[g] = 0;
            }
        }
    }
}

// the K loop of mul_mat_vec_q for weights of type t, the block shape (nwarps, rows) given by the launched type: the
// Qwen4 MoE launch runs its shared-expert channel (Q8_0) inside the routed experts' (Q6_K) kernel this way
template <ggml_type t, int ncols_dst, int nwarps, int rows_per_cuda_block, bool has_fusion>
static __device__ __forceinline__ void mmvq_k_loop(
        const void * vx, const void * vgate, const bool use_gate, const block_q8_1 * y, const uint32_t stride_col_y,
        const int kbx_offset, const uint32_t stride_row_x, const int blocks_per_row_x,
        float (&tmp)[ncols_dst][rows_per_cuda_block], float (&tmp_gate)[ncols_dst][rows_per_cuda_block]) {
    constexpr int qk  = ggml_cuda_type_traits<t>::qk;
    constexpr int qi  = ggml_cuda_type_traits<t>::qi;
    constexpr int vdr = get_vdr_mmvq(t);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(t);
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;
    const int tid = warp_size*threadIdx.y + threadIdx.x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
// type_sh != GGML_TYPE_COUNT: the last channel (blockIdx.y) is a shared expert with weights of type type_sh
// (fusion.shared_up, and fusion.shared_gate if gated), input channel fusion.shared_channel_y, output fusion.shared_dst
// type_g != GGML_TYPE_COUNT (has_fusion only): the gate (fusion.gate) has its own weight type, a contiguous matrix with
// rows fusion.gate_stride_row blocks apart; its K loop runs after the up's with the launched block shape, which must be
// the shape the gate's own launch would have (see ggml_cuda_mmvq_mixed_gate_supported)
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, ggml_type type_sh = GGML_TYPE_COUNT,
          ggml_type type_g = GGML_TYPE_COUNT, bool bias_only = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    constexpr bool mixed_sh = type_sh != GGML_TYPE_COUNT;
    const bool shared_expert = (has_fusion || mixed_sh) && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    if (mixed_sh && shared_expert && fusion.shared_channel_y >= 0) {
        channel_y = fusion.shared_channel_y;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }
    // add_multi: the residual is the only fusion, so the gate partial sums and their shared memory compile away
    static_assert(!bias_only || (has_fusion && type_sh == GGML_TYPE_COUNT && type_g == GGML_TYPE_COUNT), "bias_only is a plain fused launch");
    if constexpr (bias_only) {
        use_gate      = false;
        use_gate_bias = false;
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    static_assert(type_g == GGML_TYPE_COUNT || (has_fusion && !mixed_sh), "a mixed-type gate needs fusion");
    if constexpr (type_g != GGML_TYPE_COUNT) {
        // the up rows, then the gate rows with the gate's type: each partial sum as in the two unfused launches
        constexpr int qk_g = ggml_cuda_type_traits<type_g>::qk;
        mmvq_k_loop<type, ncols_dst, nwarps, rows_per_cuda_block, false>(vx, nullptr, false, y, stride_col_y,
            kbx_offset, stride_row_x, blocks_per_row_x, tmp, tmp_gate);
        mmvq_k_loop<type_g, ncols_dst, nwarps, rows_per_cuda_block, false>(vgate, nullptr, false, y, stride_col_y,
            row0*fusion.gate_stride_row, fusion.gate_stride_row, ncols_x / qk_g, tmp_gate, tmp);
    } else if constexpr (mixed_sh) {
        if (shared_expert) {
            constexpr int qk_sh = ggml_cuda_type_traits<type_sh>::qk;
            const uint32_t stride_row_sh = ncols_x / qk_sh;  // contiguous [ncols_x, nrows] matrix
            mmvq_k_loop<type_sh, ncols_dst, nwarps, rows_per_cuda_block, has_fusion>(vx, vgate, use_gate, y, stride_col_y,
                row0*stride_row_sh, stride_row_sh, ncols_x / qk_sh, tmp, tmp_gate);
        } else {
            mmvq_k_loop<type, ncols_dst, nwarps, rows_per_cuda_block, has_fusion>(vx, vgate, use_gate, y, stride_col_y,
                kbx_offset, stride_row_x, blocks_per_row_x, tmp, tmp_gate);
        }
    } else {
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

            // x block quant index when casting the quants to int
            const int kqs = vdr * (tid % (qi/vdr));

    #if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
            // start the next iterations' weight loads early
            if constexpr (mmvq_should_prefetch(type)) {
                // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
                constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
                const int kbx_pf = kbx + pf_dist*blocks_per_iter;
                if (kbx_pf < blocks_per_row_x) {
    #pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                        ggml_cuda_prefetch_l2((const char *) vx + off);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_prefetch_l2((const char *) vgate + off);
                            }
                        }
                    }
                }
            }
    #endif

    #pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
    #pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion && !small_k) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    // (not with a mixed-type shared channel: mmvq_k_loop has read the gate already)
    if constexpr (has_fusion && small_k && !mixed_sh) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && !bias_only && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (has_fusion && ncols_dst <= 4) {
        if (fusion.q8_out != nullptr) {
            // one fence, then all columns' counts in flight together
            const float * dst_f = (const float *) dst + offset_dst;
            const bool stored = threadIdx.x < rows_per_cuda_block &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst);
            if (stored) {
                __threadfence();
            }
            int done[ncols_dst];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                done[j] = mmvq_q8_count(fusion, stored ? dst_f + j*stride_col_dst + threadIdx.x : nullptr);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                mmvq_q8_finish<rows_per_cuda_block>(fusion, done[j]);
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// The shared-expert channel of the Qwen4 MoE launch at 2..4 tokens (see ggml_cuda_op_qwen4_moe9): the arithmetic of
// mul_mat_vec_q<t, ncols, has_fusion> for a contiguous [ncols_x, nrows_x] matrix (the K loop over nwarps warps, the
// shared-memory sum, the GLU and q8_1 epilogue), run by a block of the MoE kernel with blockDim.y == nwarps
template <ggml_type t, int ncols, bool has_fusion>
static __device__ __forceinline__ void mmvq_shared_channel(const ggml_cuda_mm_fusion_args_device & fusion,
        const block_q8_1 * y, const uint32_t stride_col_y, const uint32_t ncols_x, const uint32_t nrows_x) {
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps    = calc_nwarps(t, ncols, table_id);
    constexpr int rpb       = calc_rows_per_block(t, ncols, table_id, false, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int qk        = ggml_cuda_type_traits<t>::qk;

    const int      row0       = rpb*blockIdx.x;
    const uint32_t stride_row = ncols_x / qk;
    const bool     use_gate   = has_fusion && fusion.shared_gate != nullptr;
    float * dst = (float *) fusion.shared_dst + row0;
    const uint32_t stride_col_dst = fusion.shared_stride_col_dst;

    float tmp[ncols][rpb]      = {{0.0f}};
    float tmp_gate[ncols][rpb] = {{0.0f}};
    ggml_cuda_pdl_sync();
    if constexpr (t == GGML_TYPE_Q8_0) {
        // vec_dot_q8_0_q8_1 with the accumulation spelled out: the plain kernel compiles d8_0*d8_1*sumi + tmp to a
        // multiply and an fma; left to contraction here, some unrolled (column, row) instances round differently
        constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
        constexpr int qi  = ggml_cuda_type_traits<t>::qi;
        constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;
        const int tid = warp_size*threadIdx.y + threadIdx.x;
        const block_q8_0 * xu = (const block_q8_0 *) fusion.shared_up;
        const block_q8_0 * xg = (const block_q8_0 *) fusion.shared_gate;
        for (int kbx = tid / (qi/vdr); kbx < (int) (ncols_x / qk); kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const block_q8_1 * by = &y[j*stride_col_y + kby];
                int u[vdr];
#pragma unroll
                for (int l = 0; l < vdr; ++l) {
                    u[l] = get_int_b4(by->qs, kqs + l);
                }
                const float d8_1 = __low2float(by->ds);
#pragma unroll
                for (int i = 0; i < rpb; ++i) {
                    const block_q8_0 * bx = xu + row0*stride_row + i*stride_row + kbx;
                    int sumi = 0;
#pragma unroll
                    for (int l = 0; l < vdr; ++l) {
                        sumi = ggml_cuda_dp4a(get_int_b2(bx->qs, kqs + l), u[l], sumi);
                    }
                    tmp[j][i] = fmaf((float) bx->d * d8_1, (float) sumi, tmp[j][i]);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const block_q8_0 * bg = xg + row0*stride_row + i*stride_row + kbx;
                            int sumg = 0;
#pragma unroll
                            for (int l = 0; l < vdr; ++l) {
                                sumg = ggml_cuda_dp4a(get_int_b2(bg->qs, kqs + l), u[l], sumg);
                            }
                            tmp_gate[j][i] = fmaf((float) bg->d * d8_1, (float) sumg, tmp_gate[j][i]);
                        }
                    }
                }
            }
        }
    } else {
        mmvq_k_loop<t, ncols, nwarps, rpb, has_fusion>(fusion.shared_up, fusion.shared_gate, use_gate, y, stride_col_y,
            row0*stride_row, stride_row, ncols_x / qk, tmp, tmp_gate);
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols][rpb][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols][rpb][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }
            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }
            if (threadIdx.x == i && (rpb == 1 || uint32_t(row0 + i) < nrows_x)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    result += 0.0f;  // the unfused kernel adds its (zero) bias
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        gate_value += 0.0f;
                        switch (fusion.glu_op) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }
    if constexpr (has_fusion && ncols <= 4) {
        if (fusion.q8_out != nullptr) {
            const bool stored = threadIdx.x < rpb && (rpb == 1 || uint32_t(row0 + threadIdx.x) < nrows_x);
            if (stored) {
                __threadfence();
            }
            int done[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                done[j] = mmvq_q8_count(fusion, stored ? dst + j*stride_col_dst + threadIdx.x : nullptr);
            }
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                mmvq_q8_finish<rpb>(fusion, done[j]);
            }
        }
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
// type_sh != GGML_TYPE_COUNT: the last channel is the Qwen4 shared expert of type type_sh at ncols_sh tokens
// (mmvq_shared_channel; input channel fusion.shared_channel_y of vy, or 0 if negative)
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst = GGML_TYPE_F32, ggml_type type_sh = GGML_TYPE_COUNT, int ncols_sh = 1>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    if constexpr (type_sh != GGML_TYPE_COUNT) {
        if (blockIdx.y == gridDim.y - 1) {
            const int sc = fusion.shared_channel_y;
            mmvq_shared_channel<type_sh, ncols_sh, has_fusion>(fusion,
                (const block_q8_1 *) vy + (sc >= 0 ? sc*stride_channel_y : 0), stride_col_y, ncols_x, nrows_x);
            return;
        }
    }

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (has_fusion && std::is_same_v<dst_t, float>) {
        if (fusion.q8_out != nullptr) {
            const bool stored = threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x);
            if (stored) {
                __threadfence();
            }
            mmvq_q8_finish<c_rows_per_block>(fusion, mmvq_q8_count(fusion,
                stored ? dst + channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x : nullptr));
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst >= 2 && c_ncols_dst <= 4 && type != GGML_TYPE_NVFP4) {
        // add_multi: a residual and nothing else, at 2-4 columns
        if (fusion.x_bias != nullptr && fusion.gate == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr &&
                fusion.gate_scale == nullptr && fusion.shared_up == nullptr) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, GGML_TYPE_COUNT, GGML_TYPE_COUNT, true>,
                 launch_params,
                 vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }
    if constexpr (c_ncols_dst <= 4) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst <= 4");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                (GGML_CUDA_CC_IS_RDNA(cc) && !(GGML_CUDA_CC_IS_RDNA4(cc) && rdna4_small_k_enabled()))) {
            use = false;
        }
        if (GGML_CUDA_CC_IS_RDNA4(cc) && blocks_per_row_x > blocks_per_iter_1warp) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
// ---- gate + up + GLU with different gate and up weight types (RDNA4, glu_mixed in GGML_CUDA_RDNA4_OFF) ----
// unsloth's dynamic quants pick each matrix's type separately, e.g. Qwen3.8-27B UD-Q6_K_XL pairs a Q6_K gate with a
// Q8_0 up in 27 of 64 FFN layers; upstream's fusion wants one type, so those layers ran gate, up and the GLU as three
// launches. On RDNA4 Q4_K, Q5_K, Q6_K and Q8_0 get the same block shape (8 warps on one row at one column, 4 warps on
// two rows at 2-4), so one kernel can run each matrix's K loop exactly as its own launch does.
static bool mmvq_mixed_gate_type(const ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0;
}

template <ggml_type t>
static bool mmvq_mixed_gate_shape_ok(const int64_t ncols_x, const int ncols_dst) {
    constexpr int qk  = ggml_cuda_type_traits<t>::qk;
    constexpr int qi  = ggml_cuda_type_traits<t>::qi;
    constexpr int vdr = get_vdr_mmvq(t);
    constexpr int blocks_per_iter_1warp = vdr * 32 / qi;
    if (ncols_x % qk != 0) {
        return false;
    }
    // small_k (see should_use_small_k) never picks a row a warp needs more than one pass for: stay clear of it
    return ncols_x / qk > blocks_per_iter_1warp &&
        calc_nwarps(t, ncols_dst, MMVQ_PARAMETERS_RDNA4) == calc_nwarps(GGML_TYPE_Q8_0, ncols_dst, MMVQ_PARAMETERS_RDNA4) &&
        calc_rows_per_block(t, ncols_dst, MMVQ_PARAMETERS_RDNA4) == calc_rows_per_block(GGML_TYPE_Q8_0, ncols_dst, MMVQ_PARAMETERS_RDNA4);
}

static bool mmvq_mixed_gate_shape_ok(const ggml_type t, const int64_t ncols_x, const int ncols_dst) {
    switch (t) {
        case GGML_TYPE_Q4_K: return mmvq_mixed_gate_shape_ok<GGML_TYPE_Q4_K>(ncols_x, ncols_dst);
        case GGML_TYPE_Q5_K: return mmvq_mixed_gate_shape_ok<GGML_TYPE_Q5_K>(ncols_x, ncols_dst);
        case GGML_TYPE_Q6_K: return mmvq_mixed_gate_shape_ok<GGML_TYPE_Q6_K>(ncols_x, ncols_dst);
        case GGML_TYPE_Q8_0: return mmvq_mixed_gate_shape_ok<GGML_TYPE_Q8_0>(ncols_x, ncols_dst);
        default:             return false;
    }
}

bool ggml_cuda_mmvq_mixed_gate_supported(const ggml_type type, const ggml_type type_gate, const int64_t ncols_x,
        const int64_t ncols_dst, const int cc) {
    return ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_GLU_MIXED, cc) && type != type_gate &&
        mmvq_mixed_gate_type(type) && mmvq_mixed_gate_type(type_gate) && ncols_dst >= 1 && ncols_dst <= 4 &&
        get_device_table_id(cc) == MMVQ_PARAMETERS_RDNA4 &&
        mmvq_mixed_gate_shape_ok(type, ncols_x, (int) ncols_dst) && mmvq_mixed_gate_shape_ok(type_gate, ncols_x, (int) ncols_dst);
}

template <ggml_type type, ggml_type type_g, int c_ncols_dst>
static void mul_mat_vec_q_mixed_gate_launch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    if constexpr (type == type_g) {
        GGML_ABORT("same types take the plain fused launch");
    } else {
        const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
        const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, 1, 1, warp_size, MMVQ_PARAMETERS_RDNA4);
        const uint3 one = init_fastdiv_values(1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dims.first, dims.second, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, false, false, GGML_TYPE_COUNT, type_g>, launch_params,
            vx, vy, (const int32_t *) nullptr, fusion, (void *) dst, GGML_TYPE_F32, (uint32_t) ncols_x, (uint32_t) nrows_x, make_uint3(0, 0, 0), (uint32_t) stride_row_x,
            (uint32_t) stride_col_y, (uint32_t) stride_col_dst, one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u);
    }
}

template <ggml_type type, ggml_type type_g>
static void mul_mat_vec_q_mixed_gate_ncols(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, cudaStream_t stream) {
    switch (ncols_dst) {
        case 1: mul_mat_vec_q_mixed_gate_launch<type, type_g, 1>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 2: mul_mat_vec_q_mixed_gate_launch<type, type_g, 2>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 3: mul_mat_vec_q_mixed_gate_launch<type, type_g, 3>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 4: mul_mat_vec_q_mixed_gate_launch<type, type_g, 4>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

template <ggml_type type>
static void mul_mat_vec_q_mixed_gate_switch_g(
        const ggml_type type_g, const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int stride_row_x,
        const int stride_col_y, const int stride_col_dst, cudaStream_t stream) {
    switch (type_g) {
        case GGML_TYPE_Q4_K: mul_mat_vec_q_mixed_gate_ncols<type, GGML_TYPE_Q4_K>(vx, vy, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case GGML_TYPE_Q5_K: mul_mat_vec_q_mixed_gate_ncols<type, GGML_TYPE_Q5_K>(vx, vy, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case GGML_TYPE_Q6_K: mul_mat_vec_q_mixed_gate_ncols<type, GGML_TYPE_Q6_K>(vx, vy, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case GGML_TYPE_Q8_0: mul_mat_vec_q_mixed_gate_ncols<type, GGML_TYPE_Q8_0>(vx, vy, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_mixed_gate(
        const ggml_type type, const ggml_type type_g, const void * vx, const void * vy,
        const ggml_cuda_mm_fusion_args_device & fusion, float * dst, const int ncols_x, const int nrows_x,
        const int ncols_dst, const int stride_row_x, const int stride_col_y, const int stride_col_dst, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q4_K: mul_mat_vec_q_mixed_gate_switch_g<GGML_TYPE_Q4_K>(type_g, vx, vy, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case GGML_TYPE_Q5_K: mul_mat_vec_q_mixed_gate_switch_g<GGML_TYPE_Q5_K>(type_g, vx, vy, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case GGML_TYPE_Q6_K: mul_mat_vec_q_mixed_gate_switch_g<GGML_TYPE_Q6_K>(type_g, vx, vy, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case GGML_TYPE_Q8_0: mul_mat_vec_q_mixed_gate_switch_g<GGML_TYPE_Q8_0>(type_g, vx, vy, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        // 2-4 columns: gate + GLU, or a residual x_bias alone (add_multi) read with dst's column stride
        GGML_ASSERT(  ids || dst->ne[1] == 1 || (dst->ne[1] <= 4 && fusion->gate && !fusion->x_bias && !fusion->gate_bias &&
                                                  !fusion->x_scale && !fusion->gate_scale && !fusion->shared_up) ||
                      (dst->ne[1] <= 4 && fusion->x_bias && !fusion->gate && !fusion->gate_bias && !fusion->x_scale &&
                       !fusion->gate_scale && !fusion->shared_up && !fusion->q8_out &&
                       fusion->x_bias->nb[1] == dst->nb[1] && ggml_are_same_shape(fusion->x_bias, dst)));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            if (fusion->gate->type != src0->type) {
                const int cc_g = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
                GGML_ASSERT(!ids && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
                            !fusion->shared_up);
                GGML_ASSERT(ggml_cuda_mmvq_mixed_gate_supported(src0->type, fusion->gate->type, ne00, ne11, cc_g));
                GGML_ASSERT(ggml_is_contiguous(fusion->gate) && ggml_is_matrix(fusion->gate) && ggml_is_matrix(src0) &&
                            ggml_is_contiguous(src0) && fusion->gate->ne[0] == ne00 && fusion->gate->ne[1] == ne01 &&
                            ne12 == 1 && ne13 == 1);
                fusion_local.gate_stride_row = fusion->gate->nb[1] / ggml_type_size(fusion->gate->type);
            } else {
                GGML_ASSERT(ggml_are_same_stride(fusion->gate, src0));
            }
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        if (fusion->q8_out) {
            GGML_ASSERT(!fusion->shared_up && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && dst->ne[0] % MATRIX_ROW_PADDING == 0);
            GGML_ASSERT(ctx.q8_1_cache.counters && ggml_nelements(dst)/QK8_1 <= ggml_cuda_q8_1_cache::N_COUNTERS);
            fusion_local.q8_out  = fusion->q8_out;
            fusion_local.q8_cnt  = ctx.q8_1_cache.counters;
            fusion_local.q8_base = (const float *) dst->data;
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1_pool(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        const size_t src1_q_size = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
        bool src1_q_hit = false;
        char * src1_q_slot = ctx.q8_1_cache.get(src1, ne10_padded, src1_q_size, stream, src1_q_hit);
        char * src1_q8_1 = src1_q_slot ? src1_q_slot : src1_q8_1_pool.alloc(src1_q_size);
        if (!src1_q_hit) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        }
        src1_q8_1_d = src1_q8_1;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (fusion && fusion->gate && fusion->gate->type != src0->type) {
        GGML_ASSERT(dst->type == GGML_TYPE_F32);
        mul_mat_vec_q_mixed_gate(src0->type, fusion->gate->type, src0->data, src1_q8_1_d, fusion_local, (float *) dst_d, ne00, ne01,
            ncols_dst, s01, stride_col_y, stride_col_dst, stream);
        return;
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

// ---- Qwen4 MoE: the shared expert as a 9th expert (see mmvq.cuh) ----
static constexpr int MOE9_RED_THREADS = 256;
static constexpr int MOE9_MAX_USED    = 8;
static constexpr int MOE9_MAX_T       = 3;

// one block per (token, column slice): the shared-expert gate dot repeats mul_mat_vec_f's arithmetic for a [n, 1] f32
// weight (256 threads, float2 steps, the two-level warp reduction; as qwen4_shexp_gate_add), the routed sum
// moe_weighted_reduction_f32's, and the gate multiply and add round separately as the bin_bcast kernels do
static __global__ void __launch_bounds__(MOE9_RED_THREADS) qwen4_moe9_reduce(
        const float2 * __restrict__ wg2, const float * __restrict__ xg, const int64_t sxg1, const int ncols2,
        const float * __restrict__ o, const int n_used, const float * __restrict__ weights, const int64_t sw1,
        float * __restrict__ dst, const int64_t sd1, const int n) {
    __shared__ float buf_iw[32];
    __shared__ float gate;
    __shared__ float wts[MOE9_MAX_USED];

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid < 32) {
        buf_iw[tid] = 0.0f;
    }
    ggml_cuda_pdl_sync();
    if (tid < n_used) {
        wts[tid] = weights[t*sw1 + tid];
    }
    __syncthreads();

    const float2 * x2 = (const float2 *) (xg + t*sxg1);
    float sumf = 0.0f;
    for (int col2 = tid; col2 < ncols2; col2 += MOE9_RED_THREADS) {
        const float2 tmpx = wg2[col2];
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

    // o: [n, n_used + 1] per token, the shared expert last
    const float * ot = o + (int64_t) t*n*(n_used + 1);
    const int per_block = (n + gridDim.y - 1) / gridDim.y;
    const int i0 = blockIdx.y*per_block;
    const int i1 = min(n, i0 + per_block);
    for (int i = i0 + tid; i < i1; i += MOE9_RED_THREADS) {
        const float scale = 1.0f;
        float sum = (ot[i] * scale) * wts[0];
        for (int e = 1; e < n_used; ++e) {
            sum += (ot[(int64_t) e*n + i] * scale) * wts[e];
        }
        {
#if defined(GGML_USE_HIP)   // the multiply rounded on its own, as the unfused MUL then ADD (the kernel runs on RDNA4 only)
#pragma clang fp contract(off)
#endif // defined(GGML_USE_HIP)
            const float gated = ot[(int64_t) n_used*n + i] * g;
            dst[i + t*sd1] = sum + gated;
        }
    }
}

// should_use_small_k for one token on RDNA4, for a weight type and K
template <ggml_type t>
static bool moe9_rdna4_small_k(int64_t k) {
    constexpr int bpi1   = get_vdr_mmvq(t) * 32 / ggml_cuda_type_traits<t>::qi;
    constexpr int nwarps = calc_nwarps(t, 1, MMVQ_PARAMETERS_RDNA4);
    const int64_t blocks = k / ggml_cuda_type_traits<t>::qk;
    return nwarps > 1 && blocks < nwarps*bpi1 && rdna4_small_k_enabled() && blocks <= bpi1;
}

// routed types run with a Q8_0 shared expert in the routed kernels: one token gives them 8 warps a row on RDNA4, as
// Q8_0, so the shared channel's sums split over the threads as in its own kernel
static bool moe9_small_k(ggml_type t, int64_t k, bool & ok) {
    ok = true;
    switch (t) {
        case GGML_TYPE_Q4_K:   return moe9_rdna4_small_k<GGML_TYPE_Q4_K>(k);
        case GGML_TYPE_Q5_K:   return moe9_rdna4_small_k<GGML_TYPE_Q5_K>(k);
        case GGML_TYPE_Q6_K:   return moe9_rdna4_small_k<GGML_TYPE_Q6_K>(k);
        case GGML_TYPE_IQ4_XS: return moe9_rdna4_small_k<GGML_TYPE_IQ4_XS>(k);
        case GGML_TYPE_Q8_0:   return moe9_rdna4_small_k<GGML_TYPE_Q8_0>(k);
        default: ok = false; return false;
    }
}

bool ggml_cuda_qwen4_moe9_supported(int cc, ggml_type gate_up, ggml_type down, ggml_type shared, int64_t n_embd,
        int64_t n_ff, int n_tokens) {
    if (!ggml_cuda_rdna4_opt_on(GGML_CUDA_RDNA4_OPT_MOE9, cc) || n_embd % QK_K != 0 || n_ff % QK_K != 0 || n_ff % MATRIX_ROW_PADDING != 0 ||
            n_tokens < 1 || n_tokens > MOE9_MAX_T || n_tokens > get_mmvq_mmid_max_batch(gate_up, cc) ||
            n_tokens > get_mmvq_mmid_max_batch(down, cc) || shared != GGML_TYPE_Q8_0 ||
            n_ff/QK8_1*(MOE9_MAX_USED + 1)*n_tokens > ggml_cuda_q8_1_cache::N_COUNTERS) {
        return false;
    }
    bool ok_gu, ok_d, ok_sh;
    const bool gu_small_k = moe9_small_k(gate_up, n_embd, ok_gu);
    const bool d_small_k  = moe9_small_k(down, n_ff, ok_d);
    const bool sh_small_k = moe9_small_k(GGML_TYPE_Q8_0, n_ff, ok_sh) || moe9_small_k(GGML_TYPE_Q8_0, n_embd, ok_sh);
    if (!ok_gu || !ok_d || gu_small_k || sh_small_k) {
        return false;
    }
    if (gate_up == GGML_TYPE_Q8_0 || down == GGML_TYPE_Q8_0) {
        // all Q8_0: every matmul of the block keeps the default layout, as the launches do
        return gate_up == GGML_TYPE_Q8_0 && down == GGML_TYPE_Q8_0 && !d_small_k;
    }
    // k-quant / IQ4_XS experts: the layouts the unfused kernels use on RDNA4, which the 9-channel launches repeat:
    // gate/up 8 warps x 1 row, down small_k (8 warps x 8 rows; a Q8_0 row there splits over the threads as with 1 row)
    return d_small_k;
}

// gate/up/GLU of the routed experts (weights of type t) with the shared expert as the last channel: at 1 token a
// mixed Q8_0 channel (for Q8_0 itself a routed channel, as upstream's shared-expert fusion runs it); at 2-3 tokens
// mul_mat_vec_q_moe, the shared channel with the plain kernel's layout (calc_nwarps warps, so the launch has that many
// warps per block; the routed blocks leave the extra ones idle)
template <ggml_type t, int NT>
static void qwen4_moe9_gate_up_multi(const void * up_w, const ggml_cuda_mm_fusion_args_device & f1, const void * xq,
        const int32_t * ids, float * h, int64_t n_embd, int64_t n_ff, int nsh, int64_t s01u, int64_t s02u, int64_t s11x,
        uint32_t ids_stride, cudaStream_t stream) {
    const uint3 one_fd = init_fastdiv_values(1);
    constexpr int nw = calc_nwarps(GGML_TYPE_Q8_0, NT, MMVQ_PARAMETERS_RDNA4);
    static_assert(nw >= NT && calc_rows_per_block(GGML_TYPE_Q8_0, NT, MMVQ_PARAMETERS_RDNA4, false, nw) == 2, "moe9 layout");
    static_assert(nw <= get_mmvq_mmid_max_batch_rdna4(t), "moe9: more warps than the MoE kernel's launch bounds");
    if constexpr (t == GGML_TYPE_Q8_0) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<t, 2, true, GGML_TYPE_F32>,
            ggml_cuda_kernel_launch_params(dim3(n_ff/2, nsh), dim3(32, NT), 0, stream),
            up_w, xq, ids, f1, h, (uint32_t) n_embd, one_fd, (uint32_t) n_ff, (uint32_t) s01u, (uint32_t) s11x,
            (uint32_t) (n_ff*nsh), (uint32_t) s02u, (uint32_t) s11x, (uint32_t) n_ff, (uint32_t) NT, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<t, 2, true, GGML_TYPE_F32, GGML_TYPE_Q8_0, NT>,
            ggml_cuda_kernel_launch_params(dim3(n_ff/2, nsh), dim3(32, nw), 0, stream),
            up_w, xq, ids, f1, h, (uint32_t) n_embd, one_fd, (uint32_t) n_ff, (uint32_t) s01u, (uint32_t) s11x,
            (uint32_t) (n_ff*nsh), (uint32_t) s02u, (uint32_t) s11x, (uint32_t) n_ff, (uint32_t) NT, ids_stride);
    }
}

template <ggml_type t>
static void qwen4_moe9_gate_up(int T, const void * up_w, const ggml_cuda_mm_fusion_args_device & f1, const void * xq,
        const int32_t * ids, float * h, int64_t n_embd, int64_t n_ff, int nsh, int64_t s01u, int64_t s02u, int64_t s11x,
        uint32_t ids_stride, int warp_size, cudaStream_t stream) {
    const uint3 one_fd = init_fastdiv_values(1);
    if (T == 1) {
        constexpr ggml_type type_sh = t == GGML_TYPE_Q8_0 ? GGML_TYPE_COUNT : GGML_TYPE_Q8_0;
        const auto d = calc_launch_params<t>(1, n_ff, nsh, 1, warp_size, MMVQ_PARAMETERS_RDNA4, false, false);
        ggml_cuda_kernel_launch(mul_mat_vec_q<t, 1, true, false, false, type_sh>,
            ggml_cuda_kernel_launch_params(d.first, d.second, 0, stream),
            up_w, xq, ids, f1, (void *) h, GGML_TYPE_F32, (uint32_t) n_embd, (uint32_t) n_ff, one_fd, (uint32_t) s01u, (uint32_t) s11x,
            (uint32_t) (n_ff*nsh), one_fd, (uint32_t) s02u, (uint32_t) s11x, (uint32_t) n_ff, one_fd, 0u, 0u, 0u, ids_stride);
        return;
    }
    switch (T) {
        case 2: qwen4_moe9_gate_up_multi<t, 2>(up_w, f1, xq, ids, h, n_embd, n_ff, nsh, s01u, s02u, s11x, ids_stride, stream); break;
        case 3: qwen4_moe9_gate_up_multi<t, 3>(up_w, f1, xq, ids, h, n_embd, n_ff, nsh, s01u, s02u, s11x, ids_stride, stream); break;
        default: GGML_ABORT("moe9: %d tokens", T);
    }
}

// down of the routed experts (type t) with the shared expert as a mixed Q8_0 channel reading q8_1 channel n_used;
// at 1 token small_k as the unfused down, except for Q8_0
template <ggml_type t, int NT>
static void qwen4_moe9_down_multi(const void * down_w, const ggml_cuda_mm_fusion_args_device & f2, const block_q8_1 * hq,
        const int32_t * ids, float * o, int64_t n_embd, int64_t n_ff, int n_used, int64_t s01d, int64_t s02d,
        uint32_t ids_stride, cudaStream_t stream) {
    const int nsh = n_used + 1;
    constexpr int nw = calc_nwarps(GGML_TYPE_Q8_0, NT, MMVQ_PARAMETERS_RDNA4);
    static_assert(nw <= get_mmvq_mmid_max_batch_rdna4(t), "moe9: more warps than the MoE kernel's launch bounds");
    ggml_cuda_kernel_launch(mul_mat_vec_q_moe<t, 2, false, GGML_TYPE_F32, GGML_TYPE_Q8_0, NT>,
        ggml_cuda_kernel_launch_params(dim3(n_embd/2, nsh), dim3(32, nw), 0, stream),
        down_w, (const void *) hq, ids, f2, o, (uint32_t) n_ff, init_fastdiv_values(n_used), (uint32_t) n_embd,
        (uint32_t) s01d, (uint32_t) (nsh*n_ff/QK8_1), (uint32_t) (n_embd*nsh),
        (uint32_t) s02d, (uint32_t) (n_ff/QK8_1), (uint32_t) n_embd, (uint32_t) NT, ids_stride);
}

template <ggml_type t>
static void qwen4_moe9_down(int T, const void * down_w, const ggml_cuda_mm_fusion_args_device & f2, const block_q8_1 * hq,
        const int32_t * ids, float * o, int64_t n_embd, int64_t n_ff, int n_used, int64_t s01d, int64_t s02d,
        uint32_t ids_stride, int warp_size, cudaStream_t stream) {
    const int nsh = n_used + 1;
    const uint3 one_fd = init_fastdiv_values(1);
    if (T == 1) {
        constexpr bool sk = t != GGML_TYPE_Q8_0;
        const uint32_t s11 = n_ff/QK8_1;
        const auto d = calc_launch_params<t>(1, n_embd, nsh, 1, warp_size, MMVQ_PARAMETERS_RDNA4, sk, false);
        ggml_cuda_kernel_launch(mul_mat_vec_q<t, 1, false, sk, false, GGML_TYPE_Q8_0>,
            ggml_cuda_kernel_launch_params(d.first, d.second, 0, stream),
            down_w, (const void *) hq, ids, f2, (void *) o, GGML_TYPE_F32, (uint32_t) n_ff, (uint32_t) n_embd, init_fastdiv_values(n_used), (uint32_t) s01d, s11*n_used,
            (uint32_t) (n_embd*nsh), one_fd, (uint32_t) s02d, s11, (uint32_t) n_embd, one_fd, 0u, 0u, 0u, ids_stride);
        return;
    }
    switch (T) {
        case 2: qwen4_moe9_down_multi<t, 2>(down_w, f2, hq, ids, o, n_embd, n_ff, n_used, s01d, s02d, ids_stride, stream); break;
        case 3: qwen4_moe9_down_multi<t, 3>(down_w, f2, hq, ids, o, n_embd, n_ff, n_used, s01d, s02d, ids_stride, stream); break;
        default: GGML_ABORT("moe9: %d tokens", T);
    }
}

void ggml_cuda_op_qwen4_moe9(ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_id, const ggml_tensor * gate_w, ggml_glu_op glu_op, const ggml_tensor * down_id,
        const ggml_tensor * weights, const ggml_tensor * sh_up_w, const ggml_tensor * sh_gate_w, const ggml_tensor * sh_down_w,
        const ggml_tensor * gate_inp_w, const ggml_tensor * gate_inp_x, ggml_tensor * dst, bool dst_alias) {
    const ggml_tensor * up_w   = up_id->src[0];
    const ggml_tensor * x      = up_id->src[1];   // [n_embd, 1, T]
    const ggml_tensor * ids    = up_id->src[2];   // [n_used, T]
    const ggml_tensor * down_w = down_id->src[0];
    const int64_t n_embd = up_w->ne[0];
    const int64_t n_ff   = up_w->ne[1];
    const int     n_used = (int) ids->ne[0];
    const int     nsh    = n_used + 1;
    const int     T      = (int) x->ne[2];
    GGML_ASSERT(x->ne[1] == 1 && T >= 1 && T <= MOE9_MAX_T && ids->ne[1] == T && n_used <= MOE9_MAX_USED);
    cudaStream_t stream = ctx.stream();
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int64_t s01u = up_w->nb[1]/ggml_type_size(up_w->type),   s02u = up_w->nb[2]/ggml_type_size(up_w->type);
    const int64_t s01d = down_w->nb[1]/ggml_type_size(down_w->type), s02d = down_w->nb[2]/ggml_type_size(down_w->type);

    // q8_1 of the block input, from the convert scratch or cache as the unfused gate/up matmul would take it
    const int64_t ne10_padded = GGML_PAD(n_embd, MATRIX_ROW_PADDING);
    const void * xq = ggml_cuda_convert_lookup(ctx, x, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> xq_pool(ctx.pool());
    if (xq == nullptr) {
        const size_t xq_size = T * ne10_padded * sizeof(block_q8_1)/QK8_1;
        bool xq_hit = false;
        char * xq_slot = ctx.q8_1_cache.get(x, ne10_padded, xq_size, stream, xq_hit);
        char * xq_buf = xq_slot ? xq_slot : xq_pool.alloc(xq_size);
        if (!xq_hit) {
            quantize_row_q8_1_cuda(x->data, x->type, xq_buf, n_embd, x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), x->nb[3]/sizeof(float),
                    ne10_padded, 1, T, 1, stream);
        }
        xq = xq_buf;
    }
    const int64_t s11x = ne10_padded/QK8_1;

    // scratch, per token: GLU outputs [n_ff, 9] with their q8_1 copy, down outputs [n_embd, 9]; the shared expert is
    // channel 8
    ggml_cuda_pool_alloc<float> h(ctx.pool(), n_ff*nsh*T);
    ggml_cuda_pool_alloc<block_q8_1> hq(ctx.pool(), n_ff/QK8_1*nsh*T);
    ggml_cuda_pool_alloc<float> o(ctx.pool(), n_embd*nsh*T);

    const uint32_t ids_stride = ids->nb[1] / sizeof(int32_t);

    ggml_cuda_mm_fusion_args_device f1{};   // gate/up/GLU, 9 channels of n_ff rows
    f1.gate        = gate_w->data;
    f1.glu_op      = glu_op;
    f1.shared_up   = sh_up_w->data;
    f1.shared_gate = sh_gate_w->data;
    f1.shared_dst  = h.get() + (int64_t) n_used*n_ff;
    f1.shared_stride_col_dst = n_ff*nsh;
    f1.q8_out  = hq.get();
    f1.q8_cnt  = ctx.q8_1_cache.counters;
    f1.q8_base = h.get();
    ggml_cuda_mm_fusion_args_device f2{};   // down, 9 channels of n_embd rows; the shared expert reads q8_1 channel 8
    f2.shared_up  = sh_down_w->data;
    f2.shared_dst = o.get() + (int64_t) n_used*n_embd;
    f2.shared_stride_col_dst = n_embd*nsh;
    f2.shared_channel_y = n_used;

    if (T > 1) {
        f1.shared_channel_y = -1;
    }
#define MOE9_GU(TY) qwen4_moe9_gate_up<TY>(T, up_w->data, f1, xq, (const int32_t *) ids->data, h.get(), n_embd, n_ff, nsh, \
            s01u, s02u, s11x, ids_stride, warp_size, stream)
    switch (up_w->type) {
        case GGML_TYPE_Q4_K:   MOE9_GU(GGML_TYPE_Q4_K);   break;
        case GGML_TYPE_Q5_K:   MOE9_GU(GGML_TYPE_Q5_K);   break;
        case GGML_TYPE_Q6_K:   MOE9_GU(GGML_TYPE_Q6_K);   break;
        case GGML_TYPE_IQ4_XS: MOE9_GU(GGML_TYPE_IQ4_XS); break;
        case GGML_TYPE_Q8_0:   MOE9_GU(GGML_TYPE_Q8_0);   break;
        default: GGML_ABORT("moe9: gate/up type %s", ggml_type_name(up_w->type));
    }
#undef MOE9_GU
#define MOE9_DOWN(TY) qwen4_moe9_down<TY>(T, down_w->data, f2, hq.get(), (const int32_t *) ids->data, o.get(), n_embd, n_ff, \
            n_used, s01d, s02d, ids_stride, warp_size, stream)
    switch (down_w->type) {
        case GGML_TYPE_Q4_K:   MOE9_DOWN(GGML_TYPE_Q4_K);   break;
        case GGML_TYPE_Q5_K:   MOE9_DOWN(GGML_TYPE_Q5_K);   break;
        case GGML_TYPE_Q6_K:   MOE9_DOWN(GGML_TYPE_Q6_K);   break;
        case GGML_TYPE_IQ4_XS: MOE9_DOWN(GGML_TYPE_IQ4_XS); break;
        case GGML_TYPE_Q8_0:   MOE9_DOWN(GGML_TYPE_Q8_0);   break;
        default: GGML_ABORT("moe9: down type %s", ggml_type_name(down_w->type));
    }
#undef MOE9_DOWN
    // weighted sum + gated shared expert; one column slice per block unless dst may alias an input of the gate dot
    // or the router weights (dst_alias, only at 1 token), then one block that reads them all before it writes
    {
        GGML_ASSERT(!dst_alias || T == 1);
        const dim3 grid(T, dst_alias ? 1 : (unsigned) (n_embd / MOE9_RED_THREADS), 1);
        ggml_cuda_kernel_launch(qwen4_moe9_reduce, ggml_cuda_kernel_launch_params(grid, dim3(MOE9_RED_THREADS, 1, 1), 0, stream),
            (const float2 *) gate_inp_w->data, (const float *) gate_inp_x->data, (int64_t) (gate_inp_x->nb[1]/sizeof(float)),
            (int) (n_embd/2), (const float *) o.get(), n_used, (const float *) weights->data,
            (int64_t) (weights->nb[2]/sizeof(float)), (float *) dst->data, (int64_t) (dst->nb[1]/sizeof(float)), (int) n_embd);
    }
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
