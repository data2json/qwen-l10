#ifndef QWEN4B_L10_W8A32_H
#define QWEN4B_L10_W8A32_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4BL10Context Q4BL10Context;

/* Create mmap-backed zero-VRAM W8A32 C99 context directly from qwen4b_l10_int8_cpu.safetensors. */
Q4BL10Context *q4b_l10_create(const char *safetensors_path, int num_threads);

/* Release mmap and scratch buffers. */
void q4b_l10_free(Q4BL10Context *ctx);

/* Change OpenMP thread count (physical cores recommended: 4 on i7-4790K). */
void q4b_l10_set_threads(Q4BL10Context *ctx, int num_threads);

/*
 * Select linear kernel mode:
 *   0 = Pure IEEE FP32 cache-tiled 4x3 FMA (`W8A32_FP32`)
 *   1 = 32-element sub-block FP32-scaled AVX2 `maddubs` + FP32 accum (`W8A32_Q8BLK32`, default, fastest)
 */
void q4b_l10_set_kernel_mode(Q4BL10Context *ctx, int kernel_mode);

/*
 * Single-prompt forward pass (`L0..10` + cleaved `L10.down_proj[17x9216]` + `A_4x21`).
 *   token_ids:     [seq_len] int32 Qwen3.5 token IDs (including BOS if applicable)
 *   seq_len:       number of tokens (>= 1)
 *   surf_exact_4:  [4] float32 `[rp_count, word_len, log1p(word_len), 1.0 / word_len]`
 *   out_z4:        [4] float32 output manifold coordinates
 *   out_mean17:    optional [17] float32 pooled Layer-10 channels (may be NULL)
 * Returns 0 on success, non-zero on error.
 */
int q4b_l10_forward_one(
    Q4BL10Context *ctx,
    const int32_t *token_ids,
    int seq_len,
    const float surf_exact_4[4],
    float out_z4[4],
    float *out_mean17
);

/*
 * Ragged / zero-padding batched forward pass across `num_prompts` prompts!
 * Concatenates all prompts into `[total_tokens, 2560]` with `0` wasted padding FLOPs in
 * embeddings, RMSNorm, all W8A32 linear projections, and SwiGLU MLPs, while running
 * per-sequence causal DeltaNet / RoPE GQA attention across `cu_seqlens[0..num_prompts]`.
 *
 *   flat_token_ids: [total_tokens] int32 concatenated token IDs
 *   cu_seqlens:     [num_prompts + 1] int32 cumulative offsets (`cu_seqlens[0] = 0`, `cu_seqlens[B] = total_tokens`)
 *   num_prompts:    number of prompts in batch (`B >= 1`)
 *   surf_exact_4:   [num_prompts * 4] float32 row-major surface scalars
 *   out_z4:         [num_prompts * 4] float32 row-major output `z4`
 * Returns 0 on success, non-zero on error.
 */
int q4b_l10_forward_ragged_batch(
    Q4BL10Context *ctx,
    const int32_t *flat_token_ids,
    const int32_t *cu_seqlens,
    int num_prompts,
    const float *surf_exact_4,
    float *out_z4
);

/*
 * Attach the 737 KB algebraically fused Full-Width (2,560-channel) 16D + 14-Archetype head:
 *   z16 = b_16 + mean_h_post[2560] @ W_post_16 + mean_swiglu[9216] @ (W_down^T W_16) - surf_len_6 @ B_len_16
 * Reads all 2,560 Layer-10 channels with 0.0 ms extra latency over the 17-channel 4D pass.
 */
int q4b_l10_load_16d_head(Q4BL10Context *ctx, const char *head_bin_path);

int q4b_l10_forward_16d_ragged_batch(
    Q4BL10Context *ctx,
    const int32_t *flat_token_ids,
    const int32_t *cu_seqlens,
    int num_prompts,
    const float *word_counts,
    float *out_z16,
    int32_t *out_archetype_id
);

#ifdef __cplusplus
}
#endif

#endif /* QWEN4B_L10_W8A32_H */
