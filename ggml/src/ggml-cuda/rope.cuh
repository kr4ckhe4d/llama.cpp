#include "common-context.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// out: the SET_ROWS or CPY that takes the rope result
void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * out);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * out);

// Qwen4 QSA: the raw indexer key rows and the new pooled keys of the k-pool cache in one kernel (bit-identical)
void ggml_cuda_op_qwen4_kpool_update(ggml_backend_cuda_context & ctx, const ggml_tensor * fill, const ggml_tensor * concat,
        const ggml_tensor * sr1, const ggml_tensor * gr, const ggml_tensor * sc, const ggml_tensor * rms,
        const ggml_tensor * mul, const ggml_tensor * rope, const ggml_tensor * sr2, int kpool);
