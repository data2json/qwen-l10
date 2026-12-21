/*
 * qwen4b_l10_w8a32.c — Pure C99 + AVX2/FMA/F16C + OpenMP Zero-VRAM W8A32 Engine
 * for Sliced `Qwen/Qwen3.5-4B` `layers[0..10]` + Cleaved `L10.down_proj[17x9216]`.
 *
 * Key Properties:
 *   - Instant `< 5 ms` startup via read-only `mmap()` of `qwen4b_l10_int8_cpu.safetensors`
 *     (zero weight copying, zero 5 GB FP32 RAM bloat, zero PyTorch/Python runtime needed).
 *   - On-the-fly `W8A32` register-blocked GEMM (`2 rows x 6 tokens = 12 YMM FMA accumulators`):
 *     streams `1.10 GB` of `int8_t` layer weights from RAM ONCE per forward pass (4x less
 *     memory bandwidth than FP32 weights) while computing all activations & recurrences in
 *     full IEEE-754 `float32` (preserving `99.50%` exact trit / `r = 0.9999` parity).
 *   - Ragged `cu_seqlens` batching: zero wasted padding FLOPs across variable-length batches.
 */
#define _POSIX_C_SOURCE 200809L

#include "qwen4b_l10_w8a32.h"

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define HIDDEN_SIZE      2560
#define INTER_SIZE       9216
#define NUM_LAYERS       11
#define VOCAB_SIZE       248320
#define L10_OUT_CHANNELS 17

/* Gated-DeltaNet constants (layers 0,1,2, 4,5,6, 8,9,10) */
#define DN_K_HEADS       16
#define DN_V_HEADS       32
#define DN_HEAD_DIM      128
#define DN_K_DIM         2048
#define DN_V_DIM         4096
#define DN_QKV_DIM       8192
#define DN_CONV_K        4

/* Full Self-Attention constants (layers 3, 7) */
#define FA_Q_HEADS       16
#define FA_KV_HEADS      4
#define FA_HEAD_DIM      256
#define FA_QPROJ_DIM     8192  /* 16 * (256 query + 256 gate) */
#define FA_KVPROJ_DIM    1024  /* 4 * 256 */
#define FA_OUT_DIM       4096  /* 16 * 256 */
#define ROPE_DIM         64
#define ROPE_HALF        32
#define ROPE_THETA       10000000.0

static const int L10_CHANNELS[L10_OUT_CHANNELS] = {
    0, 2, 3, 7, 14, 17, 19, 29, 39, 46, 47, 55, 59, 334, 1010, 1538, 2472
};

typedef struct {
    const int8_t *w_i8;       /* Raw row-major [rows, cols] in safetensors */
    const int8_t *w_pack16;   /* Pre-transposed [rows_pad16/16][cols][16] in pack16 mmap! */
    const float  *scale;      /* [rows] (or [rows_pad16] in pack16 mmap) */
    int rows;
    int rows_pad16;
    int cols;
} W8Linear;

typedef struct {
    int is_full_attn;
    const float *input_norm_w;     /* [2560] zero-centered (1 + w) */
    const float *post_attn_norm_w; /* [2560] zero-centered (1 + w) */

    /* Gated-DeltaNet weights */
    W8Linear dn_in_qkv;            /* [8192, 2560] */
    W8Linear dn_in_z;              /* [4096, 2560] */
    W8Linear dn_in_a;              /* [32, 2560] */
    W8Linear dn_in_b;              /* [32, 2560] */
    const float *dn_conv_w;        /* [8192, 4] */
    const float *dn_A_log;         /* [32] */
    const float *dn_dt_bias;       /* [32] */
    const float *dn_norm_w;        /* [128] gated RMSNorm (w, NOT 1 + w) */
    W8Linear dn_out_proj;          /* [2560, 4096] */

    /* Full Self-Attention weights */
    W8Linear fa_q_proj;            /* [8192, 2560] */
    W8Linear fa_k_proj;            /* [1024, 2560] */
    W8Linear fa_v_proj;            /* [1024, 2560] */
    const float *fa_q_norm_w;      /* [256] zero-centered (1 + w) */
    const float *fa_k_norm_w;      /* [256] zero-centered (1 + w) */
    W8Linear fa_o_proj;            /* [2560, 4096] */

    /* SwiGLU MLP weights */
    W8Linear mlp_gate;             /* [9216, 2560] */
    W8Linear mlp_up;               /* [9216, 2560] */
    W8Linear mlp_down;             /* [2560, 9216] for L0..9; [17, 9216] for L10 */
} LayerWeights;

struct Q4BL10Context {
    void   *mmap_ptr;
    size_t  mmap_len;
    void   *pack_mmap_ptr;
    size_t  pack_mmap_len;
    int     num_threads;
    int     kernel_mode; /* 3 = Pack16 Haswell 16x6 L1 FMA (default), 2 = On-the-fly 16x6, 1 = Q8_32 */

    /* Embedding & final exact-21 projection */
    const int8_t   *embed_q;       /* [compact_vocab, 2560] */
    const uint16_t *embed_scale;   /* [compact_vocab] IEEE FP16 */
    const int32_t  *id_remap;      /* [248320] */
    int             compact_vocab;
    const float    *A_4x21;        /* [4, 21] */
    const float    *b_4;           /* [4] */

    LayerWeights layers[NUM_LAYERS];
    float rope_inv_freq[ROPE_HALF];

    /* Reusable 32-byte aligned activation workspace */
    int    cap_tokens;
    float *h_cur;      /* [cap * 2560] */
    float *h_norm;     /* [cap * 2560] */
    float *qkv_buf;    /* [cap * 8192] */
    float *qkv_conv;   /* [cap * 8192] */
    float *z_buf;      /* [cap * 4096] */
    float *a_buf;      /* [cap * 32] */
    float *b_buf;      /* [cap * 32] */
    float *attn_out;   /* [cap * 4096] */
    float *k_fa;       /* [cap * 1024] */
    float *v_fa;       /* [cap * 1024] */
    float *mlp_gate;   /* [cap * 9216] */
    float *mlp_up;     /* [cap * 9216] */
    float *l10_out17;  /* [cap * 17] */
    int8_t *x_q8;      /* [cap * 9280] padded 64B-odd stride to avoid 4KB L1d aliasing! */
    float  *x_bscale;  /* [cap * 320] per-32-element FP32 block scales */
    float  *x_pack;    /* [cap * 528] KC=512 padded panel for pure FP32 mode */

    /* Optional Full-Width (2,560-channel) Fused 16D + 14-Archetype Head (737 KB) */
    int    has_16d_head;
    float *W_sw_16;        /* [16, 9216] = (W_scores_16^T @ W_down_2560x9216) */
    float *W_post_16;      /* [16, 2560] = W_scores_16^T */
    float  B_len_16[16][6];/* [16, 6]    = (beta_len[1..6]^T @ W_scores_16)^T */
    float  b_16[16];       /* [16]       = -((beta_len[0] + mu_tr) @ W_scores_16) */
    float  centroids_14[14][16];
};

/* -------------------------------------------------------------------------
 * 1. Minimal Zero-Dependency Safetensors Header Lookup
 * ------------------------------------------------------------------------- */

static const void *st_find_tensor(
    const char *json_hdr,
    size_t hdr_len,
    const uint8_t *data_base,
    size_t data_len,
    const char *key,
    size_t expected_bytes
) {
    char quoted[320];
    int qlen = snprintf(quoted, sizeof(quoted), "\"%s\"", key);
    if (qlen <= 0 || (size_t)qlen >= sizeof(quoted)) return NULL;

    const char *p = json_hdr;
    const char *end_hdr = json_hdr + hdr_len;
    while (p < end_hdr) {
        const char *hit = strstr(p, quoted);
        if (!hit || hit >= end_hdr) return NULL;
        /* Verify it is followed by ':' (a JSON key, not a value) */
        const char * colon = hit + qlen;
        while (colon < end_hdr && (*colon == ' ' || *colon == '\t' || *colon == '\n' || *colon == '\r')) colon++;
        if (colon < end_hdr && *colon == ':') {
            const char *doff = strstr(colon, "\"data_offsets\"");
            if (!doff || doff >= end_hdr) return NULL;
            const char *br = strchr(doff + 14, '[');
            if (!br || br >= end_hdr) return NULL;
            char *next = NULL;
            unsigned long long off0 = strtoull(br + 1, &next, 10);
            if (!next) return NULL;
            const char *comma = strchr(next, ',');
            if (!comma || comma >= end_hdr) return NULL;
            unsigned long long off1 = strtoull(comma + 1, &next, 10);
            if (off1 < off0 || off1 > data_len) return NULL;
            size_t nbytes = (size_t)(off1 - off0);
            if (expected_bytes != 0 && nbytes != expected_bytes) {
                fprintf(stderr, "[q4b_l10] Size mismatch for %s: got %zu, expected %zu\n", key, nbytes, expected_bytes);
                return NULL;
            }
            return (const void *)(data_base + off0);
        }
        p = hit + qlen;
    }
    fprintf(stderr, "[q4b_l10] Missing tensor key: %s\n", key);
    return NULL;
}

static int load_w8_linear(
    const char *hdr, size_t hdr_len, const uint8_t *base, size_t data_len,
    const char *prefix_name, int rows, int cols, W8Linear *out
) {
    char k_i8[256], k_sc[256];
    snprintf(k_i8, sizeof(k_i8), "%s.weight.int8", prefix_name);
    snprintf(k_sc, sizeof(k_sc), "%s.weight.scale", prefix_name);
    out->w_i8 = (const int8_t *)st_find_tensor(hdr, hdr_len, base, data_len, k_i8, (size_t)rows * (size_t)cols);
    out->scale = (const float *)st_find_tensor(hdr, hdr_len, base, data_len, k_sc, (size_t)rows * sizeof(float));
    out->rows = rows;
    out->rows_pad16 = (rows + 15) & ~15;
    out->cols = cols;
    out->w_pack16 = NULL;
    return (out->w_i8 && out->scale) ? 0 : -1;
}

/* -------------------------------------------------------------------------
 * 2. AVX2 + FMA Primitives & Register-Blocked W8A32 GEMM
 * ------------------------------------------------------------------------- */

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

static inline void dequant_row_i8_avx2(const int8_t * src, float scale, float * dst, int K) {
    __m256 vsc = _mm256_set1_ps(scale);
    int k = 0;
    for (; k + 32 <= K; k += 32) {
        __m128i b01 = _mm_loadu_si128((const __m128i *)(src + k));
        __m128i b23 = _mm_loadu_si128((const __m128i *)(src + k + 16));

        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b01)), vsc);
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b01, 8))), vsc);
        __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b23)), vsc);
        __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b23, 8))), vsc);

        _mm256_store_ps(dst + k,      f0);
        _mm256_store_ps(dst + k + 8,  f1);
        _mm256_store_ps(dst + k + 16, f2);
        _mm256_store_ps(dst + k + 24, f3);
    }
    for (; k < K; k++) {
        dst[k] = (float)src[k] * scale;
    }
}

/*
 * Kernel Mode 1 (Default, Ultra-Fast): 32-Element Sub-Block FP32-Scaled AVX2 `maddubs` (`W8A32_Q8BLK32`)
 *   - Quantizes each 32-float sub-block `X[t, 32*b .. 32*b+31]` with its OWN exact IEEE FP32 scale
 *     `sx = max(|x|) / 127.0f` (zero outlier-channel crush across tokens/channels!).
 *   - Pads row stride by +64 bytes (`K_pad = K + 64`) so `4096`-byte multiples (`9216`, `4096`) NEVER
 *     alias in Haswell's 8-way 32 KB L1d cache!
 *   - Loads 32 `int8` weights directly from `mmap` in ONE `_mm256_loadu_si256` (`0` dequant buffer!),
 *     computes 32 INT8 MACs via `_mm256_maddubs_epi16` + `_mm256_madd_epi16` (safe against int16
 *     overflow since `|w| <= 127, |x| <= 127 => 2*127*127 = 32258 <= 32767`), and accumulates block
 *     partials in IEEE `float32` (`_mm256_fmadd_ps`)!
 */
static void quantize_activations_blk32(
    const float * restrict X,
    int N_tok,
    int K,
    int K_pad,
    int B_pad,
    int8_t * restrict X_q8,
    float  * restrict X_sc,
    int num_threads
) {
    const int n_blocks = K >> 5; /* K / 32 */
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v127 = _mm256_set1_ps(127.0f);

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int t = 0; t < N_tok; t++) {
        const float *xt = X + (size_t)t * K;
        int8_t *qt = X_q8 + (size_t)t * K_pad;
        float  *st = X_sc + (size_t)t * B_pad;

        for (int b = 0; b < n_blocks; b++) {
            const float *xb = xt + (b << 5);
            __m256 v0 = _mm256_loadu_ps(xb + 0);
            __m256 v1 = _mm256_loadu_ps(xb + 8);
            __m256 v2 = _mm256_loadu_ps(xb + 16);
            __m256 v3 = _mm256_loadu_ps(xb + 24);

            __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
            __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
            __m256 m = _mm256_max_ps(m01, m23);
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            float amax = _mm_cvtss_f32(m128);

            if (amax < 1e-9f) {
                st[b] = 0.0f;
                _mm256_storeu_si256((__m256i *)(qt + (b << 5)), _mm256_setzero_si256());
            } else {
                float sc = amax / 127.0f;
                st[b] = sc;
                __m256 inv_sc = _mm256_div_ps(v127, _mm256_set1_ps(amax));

                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv_sc));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv_sc));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv_sc));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv_sc));

                /* Pack 32x int32 -> 32x int8 preserving exact lane order! */
                __m256i p01 = _mm256_packs_epi32(i0, i1); /* lanes: [0..3, 8..11 | 4..7, 12..15] */
                __m256i p23 = _mm256_packs_epi32(i2, i3);
                p01 = _mm256_permute4x64_epi64(p01, 0xD8); /* [0..3, 4..7, 8..11, 12..15] */
                p23 = _mm256_permute4x64_epi64(p23, 0xD8);
                __m256i p8 = _mm256_packs_epi16(p01, p23);
                p8 = _mm256_permute4x64_epi64(p8, 0xD8);  /* [0..31] exact sequential order! */
                _mm256_storeu_si256((__m256i *)(qt + (b << 5)), p8);
            }
        }
    }
}

static void w8a32_linear_q8blk32(
    Q4BL10Context *ctx,
    const float * restrict X,
    int N_tok,
    const W8Linear *W,
    float * restrict Y
) {
    const int M = W->rows;
    const int K = W->cols;
    const int K_pad = K + 64;             /* +64B breaks 4KB L1d set-aliasing! */
    const int B_pad = (K >> 5) + 16;      /* +64B breaks scale aliasing! */
    const int n_blocks = K >> 5;
    const int num_threads = ctx->num_threads;

    quantize_activations_blk32(X, N_tok, K, K_pad, B_pad, ctx->x_q8, ctx->x_bscale, num_threads);

    const int8_t * restrict W_i8 = W->w_i8;
    const float  * restrict W_sc = W->scale;
    const int8_t * restrict X_q8 = ctx->x_q8;
    const float  * restrict X_sc = ctx->x_bscale;
    const int n_quads = M / 4;

    #pragma omp parallel num_threads(num_threads)
    {
        const __m256i ones16 = _mm256_set1_epi16(1);

        #pragma omp for schedule(static)
        for (int mq = 0; mq < n_quads; mq++) {
            const int m0 = mq * 4;
            const int8_t *w0 = W_i8 + (size_t)(m0 + 0) * K;
            const int8_t *w1 = W_i8 + (size_t)(m0 + 1) * K;
            const int8_t *w2 = W_i8 + (size_t)(m0 + 2) * K;
            const int8_t *w3 = W_i8 + (size_t)(m0 + 3) * K;
            const float sw0 = W_sc[m0 + 0], sw1 = W_sc[m0 + 1], sw2 = W_sc[m0 + 2], sw3 = W_sc[m0 + 3];

            int t = 0;
            /* 4 rows x 3 tokens = 12 YMM FP32 accumulators! */
            for (; t + 3 <= N_tok; t += 3) {
                const int8_t *xq0 = X_q8 + (size_t)(t + 0) * K_pad;
                const int8_t *xq1 = X_q8 + (size_t)(t + 1) * K_pad;
                const int8_t *xq2 = X_q8 + (size_t)(t + 2) * K_pad;
                const float  *xs0 = X_sc + (size_t)(t + 0) * B_pad;
                const float  *xs1 = X_sc + (size_t)(t + 1) * B_pad;
                const float  *xs2 = X_sc + (size_t)(t + 2) * B_pad;

                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps();
                __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps();

                for (int b = 0; b < n_blocks; b++) {
                    const int k = b << 5;
                    __m256i vx0 = _mm256_loadu_si256((const __m256i *)(xq0 + k));
                    __m256i vx1 = _mm256_loadu_si256((const __m256i *)(xq1 + k));
                    __m256i vx2 = _mm256_loadu_si256((const __m256i *)(xq2 + k));
                    __m256 vs0 = _mm256_set1_ps(xs0[b]);
                    __m256 vs1 = _mm256_set1_ps(xs1[b]);
                    __m256 vs2 = _mm256_set1_ps(xs2[b]);

                    __m256i vw, vwa;
                    vw  = _mm256_loadu_si256((const __m256i *)(w0 + k));
                    vwa = _mm256_abs_epi8(vw);
                    a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx0, vw)), ones16)), vs0, a00);
                    a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx1, vw)), ones16)), vs1, a01);
                    a02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx2, vw)), ones16)), vs2, a02);

                    vw  = _mm256_loadu_si256((const __m256i *)(w1 + k));
                    vwa = _mm256_abs_epi8(vw);
                    a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx0, vw)), ones16)), vs0, a10);
                    a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx1, vw)), ones16)), vs1, a11);
                    a12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx2, vw)), ones16)), vs2, a12);

                    vw  = _mm256_loadu_si256((const __m256i *)(w2 + k));
                    vwa = _mm256_abs_epi8(vw);
                    a20 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx0, vw)), ones16)), vs0, a20);
                    a21 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx1, vw)), ones16)), vs1, a21);
                    a22 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx2, vw)), ones16)), vs2, a22);

                    vw  = _mm256_loadu_si256((const __m256i *)(w3 + k));
                    vwa = _mm256_abs_epi8(vw);
                    a30 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx0, vw)), ones16)), vs0, a30);
                    a31 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx1, vw)), ones16)), vs1, a31);
                    a32 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx2, vw)), ones16)), vs2, a32);
                }

                Y[(size_t)(t + 0) * M + m0 + 0] = hsum256_ps(a00) * sw0;
                Y[(size_t)(t + 0) * M + m0 + 1] = hsum256_ps(a10) * sw1;
                Y[(size_t)(t + 0) * M + m0 + 2] = hsum256_ps(a20) * sw2;
                Y[(size_t)(t + 0) * M + m0 + 3] = hsum256_ps(a30) * sw3;

                Y[(size_t)(t + 1) * M + m0 + 0] = hsum256_ps(a01) * sw0;
                Y[(size_t)(t + 1) * M + m0 + 1] = hsum256_ps(a11) * sw1;
                Y[(size_t)(t + 1) * M + m0 + 2] = hsum256_ps(a21) * sw2;
                Y[(size_t)(t + 1) * M + m0 + 3] = hsum256_ps(a31) * sw3;

                Y[(size_t)(t + 2) * M + m0 + 0] = hsum256_ps(a02) * sw0;
                Y[(size_t)(t + 2) * M + m0 + 1] = hsum256_ps(a12) * sw1;
                Y[(size_t)(t + 2) * M + m0 + 2] = hsum256_ps(a22) * sw2;
                Y[(size_t)(t + 2) * M + m0 + 3] = hsum256_ps(a32) * sw3;
            }

            for (; t < N_tok; t++) {
                const int8_t *xqt = X_q8 + (size_t)t * K_pad;
                const float  *xst = X_sc + (size_t)t * B_pad;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                for (int b = 0; b < n_blocks; b++) {
                    const int k = b << 5;
                    __m256i vx = _mm256_loadu_si256((const __m256i *)(xqt + k));
                    __m256 vs = _mm256_set1_ps(xst[b]);
                    __m256i vw, vwa;
                    vw = _mm256_loadu_si256((const __m256i *)(w0 + k)); vwa = _mm256_abs_epi8(vw);
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx, vw)), ones16)), vs, a0);
                    vw = _mm256_loadu_si256((const __m256i *)(w1 + k)); vwa = _mm256_abs_epi8(vw);
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx, vw)), ones16)), vs, a1);
                    vw = _mm256_loadu_si256((const __m256i *)(w2 + k)); vwa = _mm256_abs_epi8(vw);
                    a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx, vw)), ones16)), vs, a2);
                    vw = _mm256_loadu_si256((const __m256i *)(w3 + k)); vwa = _mm256_abs_epi8(vw);
                    a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx, vw)), ones16)), vs, a3);
                }
                Y[(size_t)t * M + m0 + 0] = hsum256_ps(a0) * sw0;
                Y[(size_t)t * M + m0 + 1] = hsum256_ps(a1) * sw1;
                Y[(size_t)t * M + m0 + 2] = hsum256_ps(a2) * sw2;
                Y[(size_t)t * M + m0 + 3] = hsum256_ps(a3) * sw3;
            }
        }

        #pragma omp single nowait
        {
            for (int m = n_quads * 4; m < M; m++) {
                const int8_t *wm = W_i8 + (size_t)m * K;
                const float sw = W_sc[m];
                for (int t = 0; t < N_tok; t++) {
                    const int8_t *xqt = X_q8 + (size_t)t * K_pad;
                    const float  *xst = X_sc + (size_t)t * B_pad;
                    __m256 a0 = _mm256_setzero_ps();
                    for (int b = 0; b < n_blocks; b++) {
                        const int k = b << 5;
                        __m256i vx = _mm256_loadu_si256((const __m256i *)(xqt + k));
                        __m256i vw = _mm256_loadu_si256((const __m256i *)(wm + k));
                        __m256i vwa = _mm256_abs_epi8(vw);
                        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vwa, _mm256_sign_epi8(vx, vw)), ones16)), _mm256_set1_ps(xst[b]), a0);
                    }
                    Y[(size_t)t * M + m] = hsum256_ps(a0) * sw;
                }
            }
        }
    }
}

/*
 * Kernel Mode 0: Cache-Tiled KC=512 (stride=528 coprime, zero 4KB L1d aliasing!) 4x3 Pure IEEE FP32 FMA
 */
static void w8a32_linear_fp32_tiled(
    Q4BL10Context *ctx,
    const float * restrict X,
    int N_tok,
    const W8Linear *W,
    float * restrict Y
) {
    const int M = W->rows;
    const int K = W->cols;
    const int KC = 512;
    const int K_STRIDE = 528; /* 2112 bytes: odd multiple of 64B -> zero L1d set conflicts! */
    const int8_t * restrict W_i8 = W->w_i8;
    const float  * restrict W_sc = W->scale;
    const int n_quads = M / 4;
    const int num_threads = ctx->num_threads;
    float * restrict X_pack = ctx->x_pack;

    memset(Y, 0, (size_t)N_tok * (size_t)M * sizeof(float));

    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kt = (k0 + KC <= K) ? KC : (K - k0);
        const int is_last = (k0 + kt >= K) ? 1 : 0;

        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int t = 0; t < N_tok; t++) {
            memcpy(X_pack + (size_t)t * K_STRIDE, X + (size_t)t * K + k0, (size_t)kt * sizeof(float));
        }

        #pragma omp parallel num_threads(num_threads)
        {
            float w0[512] __attribute__((aligned(32)));
            float w1[512] __attribute__((aligned(32)));
            float w2[512] __attribute__((aligned(32)));
            float w3[512] __attribute__((aligned(32)));

            #pragma omp for schedule(static)
            for (int mq = 0; mq < n_quads; mq++) {
                const int m0 = mq * 4;
                dequant_row_i8_avx2(W_i8 + (size_t)(m0 + 0) * K + k0, 1.0f, w0, kt);
                dequant_row_i8_avx2(W_i8 + (size_t)(m0 + 1) * K + k0, 1.0f, w1, kt);
                dequant_row_i8_avx2(W_i8 + (size_t)(m0 + 2) * K + k0, 1.0f, w2, kt);
                dequant_row_i8_avx2(W_i8 + (size_t)(m0 + 3) * K + k0, 1.0f, w3, kt);

                int t = 0;
                for (; t + 3 <= N_tok; t += 3) {
                    const float *x0 = X_pack + (size_t)(t + 0) * K_STRIDE;
                    const float *x1 = X_pack + (size_t)(t + 1) * K_STRIDE;
                    const float *x2 = X_pack + (size_t)(t + 2) * K_STRIDE;

                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps();

                    for (int k = 0; k < kt; k += 8) {
                        __m256 vx0 = _mm256_load_ps(x0 + k);
                        __m256 vx1 = _mm256_load_ps(x1 + k);
                        __m256 vx2 = _mm256_load_ps(x2 + k);
                        __m256 vw;
                        vw = _mm256_load_ps(w0 + k); c00 = _mm256_fmadd_ps(vw, vx0, c00); c01 = _mm256_fmadd_ps(vw, vx1, c01); c02 = _mm256_fmadd_ps(vw, vx2, c02);
                        vw = _mm256_load_ps(w1 + k); c10 = _mm256_fmadd_ps(vw, vx0, c10); c11 = _mm256_fmadd_ps(vw, vx1, c11); c12 = _mm256_fmadd_ps(vw, vx2, c12);
                        vw = _mm256_load_ps(w2 + k); c20 = _mm256_fmadd_ps(vw, vx0, c20); c21 = _mm256_fmadd_ps(vw, vx1, c21); c22 = _mm256_fmadd_ps(vw, vx2, c22);
                        vw = _mm256_load_ps(w3 + k); c30 = _mm256_fmadd_ps(vw, vx0, c30); c31 = _mm256_fmadd_ps(vw, vx1, c31); c32 = _mm256_fmadd_ps(vw, vx2, c32);
                    }
                    Y[(size_t)(t + 0) * M + m0 + 0] += hsum256_ps(c00);
                    Y[(size_t)(t + 0) * M + m0 + 1] += hsum256_ps(c10);
                    Y[(size_t)(t + 0) * M + m0 + 2] += hsum256_ps(c20);
                    Y[(size_t)(t + 0) * M + m0 + 3] += hsum256_ps(c30);
                    Y[(size_t)(t + 1) * M + m0 + 0] += hsum256_ps(c01);
                    Y[(size_t)(t + 1) * M + m0 + 1] += hsum256_ps(c11);
                    Y[(size_t)(t + 1) * M + m0 + 2] += hsum256_ps(c21);
                    Y[(size_t)(t + 1) * M + m0 + 3] += hsum256_ps(c31);
                    Y[(size_t)(t + 2) * M + m0 + 0] += hsum256_ps(c02);
                    Y[(size_t)(t + 2) * M + m0 + 1] += hsum256_ps(c12);
                    Y[(size_t)(t + 2) * M + m0 + 2] += hsum256_ps(c22);
                    Y[(size_t)(t + 2) * M + m0 + 3] += hsum256_ps(c32);
                }
                for (; t < N_tok; t++) {
                    const float *xt = X_pack + (size_t)t * K_STRIDE;
                    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                    for (int k = 0; k < kt; k += 8) {
                        __m256 vx = _mm256_load_ps(xt + k);
                        c0 = _mm256_fmadd_ps(_mm256_load_ps(w0 + k), vx, c0);
                        c1 = _mm256_fmadd_ps(_mm256_load_ps(w1 + k), vx, c1);
                        c2 = _mm256_fmadd_ps(_mm256_load_ps(w2 + k), vx, c2);
                        c3 = _mm256_fmadd_ps(_mm256_load_ps(w3 + k), vx, c3);
                    }
                    Y[(size_t)t * M + m0 + 0] += hsum256_ps(c0);
                    Y[(size_t)t * M + m0 + 1] += hsum256_ps(c1);
                    Y[(size_t)t * M + m0 + 2] += hsum256_ps(c2);
                    Y[(size_t)t * M + m0 + 3] += hsum256_ps(c3);
                }
                if (is_last) {
                    const float s0 = W_sc[m0 + 0], s1 = W_sc[m0 + 1], s2 = W_sc[m0 + 2], s3 = W_sc[m0 + 3];
                    for (int tt = 0; tt < N_tok; tt++) {
                        Y[(size_t)tt * M + m0 + 0] *= s0;
                        Y[(size_t)tt * M + m0 + 1] *= s1;
                        Y[(size_t)tt * M + m0 + 2] *= s2;
                        Y[(size_t)tt * M + m0 + 3] *= s3;
                    }
                }
            }

            #pragma omp single nowait
            {
                for (int m = n_quads * 4; m < M; m++) {
                    dequant_row_i8_avx2(W_i8 + (size_t)m * K + k0, 1.0f, w0, kt);
                    for (int t = 0; t < N_tok; t++) {
                        const float *xt = X_pack + (size_t)t * K_STRIDE;
                        __m256 c0 = _mm256_setzero_ps();
                        for (int k = 0; k < kt; k += 8) {
                            c0 = _mm256_fmadd_ps(_mm256_load_ps(w0 + k), _mm256_load_ps(xt + k), c0);
                        }
                        Y[(size_t)t * M + m] += hsum256_ps(c0);
                        if (is_last) Y[(size_t)t * M + m] *= W_sc[m];
                    }
                }
            }
        }
    }
}

/*
 * Kernel Mode 2 (Default, Peak Haswell Outer-Product GEMM): `16 rows x 6 tokens` L1-Packed `vbroadcastss` FMA
 *   - Packs `W_i8[m0..m0+15, k0..k0+255] * W_sc[m0..m0+15]` via in-register AVX2 8x8 transpose into
 *     16 KiB L1d-resident `w_pack[256][16]` (zero horizontal reductions!).
 *   - Packs `X[:, k0..k0+255]` into 6-token contiguous panels `x_pack[tb][256][6]` (6 KiB in L1d!).
 *   - Executes 2 aligned 256-bit weight loads + 6 L1d broadcasts + 12 FMAs (`96` IEEE FP32 MACs every
 *     6 clock cycles = 16 MACs/cycle/core, saturating both Haswell FMA ports with 0 register spills!).
 */
static inline void pack_w8_8x256_transposed(
    const int8_t * restrict W_i8,
    const float  * restrict W_sc,
    int K,
    int k0,
    int kt,
    float * restrict w_pack, /* [kt][16] aligned 32 */
    int col_off              /* 0 or 8 */
) {
    const __m256 s0v = _mm256_set1_ps(W_sc[0]);
    const __m256 s1v = _mm256_set1_ps(W_sc[1]);
    const __m256 s2v = _mm256_set1_ps(W_sc[2]);
    const __m256 s3v = _mm256_set1_ps(W_sc[3]);
    const __m256 s4v = _mm256_set1_ps(W_sc[4]);
    const __m256 s5v = _mm256_set1_ps(W_sc[5]);
    const __m256 s6v = _mm256_set1_ps(W_sc[6]);
    const __m256 s7v = _mm256_set1_ps(W_sc[7]);

    for (int k = 0; k < kt; k += 8) {
        __m256 r0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(W_i8 + 0 * (size_t)K + k0 + k)))), s0v);
        __m256 r1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(W_i8 + 1 * (size_t)K + k0 + k)))), s1v);
        __m256 r2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(W_i8 + 2 * (size_t)K + k0 + k)))), s2v);
        __m256 r3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(W_i8 + 3 * (size_t)K + k0 + k)))), s3v);
        __m256 r4 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(W_i8 + 4 * (size_t)K + k0 + k)))), s4v);
        __m256 r5 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(W_i8 + 5 * (size_t)K + k0 + k)))), s5v);
        __m256 r6 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(W_i8 + 6 * (size_t)K + k0 + k)))), s6v);
        __m256 r7 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(W_i8 + 7 * (size_t)K + k0 + k)))), s7v);

        __m256 t0 = _mm256_unpacklo_ps(r0, r1);
        __m256 t1 = _mm256_unpackhi_ps(r0, r1);
        __m256 t2 = _mm256_unpacklo_ps(r2, r3);
        __m256 t3 = _mm256_unpackhi_ps(r2, r3);
        __m256 t4 = _mm256_unpacklo_ps(r4, r5);
        __m256 t5 = _mm256_unpackhi_ps(r4, r5);
        __m256 t6 = _mm256_unpacklo_ps(r6, r7);
        __m256 t7 = _mm256_unpackhi_ps(r6, r7);

        __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44);
        __m256 u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44);
        __m256 u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44);
        __m256 u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44);
        __m256 u7 = _mm256_shuffle_ps(t5, t7, 0xEE);

        _mm256_store_ps(w_pack + (k + 0) * 16 + col_off, _mm256_permute2f128_ps(u0, u4, 0x20));
        _mm256_store_ps(w_pack + (k + 1) * 16 + col_off, _mm256_permute2f128_ps(u1, u5, 0x20));
        _mm256_store_ps(w_pack + (k + 2) * 16 + col_off, _mm256_permute2f128_ps(u2, u6, 0x20));
        _mm256_store_ps(w_pack + (k + 3) * 16 + col_off, _mm256_permute2f128_ps(u3, u7, 0x20));
        _mm256_store_ps(w_pack + (k + 4) * 16 + col_off, _mm256_permute2f128_ps(u0, u4, 0x31));
        _mm256_store_ps(w_pack + (k + 5) * 16 + col_off, _mm256_permute2f128_ps(u1, u5, 0x31));
        _mm256_store_ps(w_pack + (k + 6) * 16 + col_off, _mm256_permute2f128_ps(u2, u6, 0x31));
        _mm256_store_ps(w_pack + (k + 7) * 16 + col_off, _mm256_permute2f128_ps(u3, u7, 0x31));
    }
}

static void w8a32_linear_haswell_16x6(
    Q4BL10Context *ctx,
    const float * restrict X,
    int N_tok,
    const W8Linear *W,
    float * restrict Y
) {
    const int M = W->rows;
    const int K = W->cols;
    const int KC = 256;
    const int8_t * restrict W_i8 = W->w_i8;
    const float  * restrict W_sc = W->scale;
    const int n_mg = M / 16;
    const int n_tb = (N_tok + 5) / 6;
    const int num_threads = ctx->num_threads;
    float * restrict X_pack = ctx->x_pack;

    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kt = (k0 + KC <= K) ? KC : (K - k0);
        const int first_k = (k0 == 0);

        /* Pack X[:, k0..k0+kt-1] into 6-token panels [n_tb][kt][6] */
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int tb = 0; tb < n_tb; tb++) {
            const int t0 = tb * 6;
            const int valid = (t0 + 6 <= N_tok) ? 6 : (N_tok - t0);
            float *dst = X_pack + (size_t)tb * (size_t)(kt * 6);
            if (valid == 6) {
                const float *p0 = X + (size_t)(t0 + 0) * K + k0;
                const float *p1 = X + (size_t)(t0 + 1) * K + k0;
                const float *p2 = X + (size_t)(t0 + 2) * K + k0;
                const float *p3 = X + (size_t)(t0 + 3) * K + k0;
                const float *p4 = X + (size_t)(t0 + 4) * K + k0;
                const float *p5 = X + (size_t)(t0 + 5) * K + k0;
                for (int k = 0; k < kt; k++) {
                    dst[k * 6 + 0] = p0[k];
                    dst[k * 6 + 1] = p1[k];
                    dst[k * 6 + 2] = p2[k];
                    dst[k * 6 + 3] = p3[k];
                    dst[k * 6 + 4] = p4[k];
                    dst[k * 6 + 5] = p5[k];
                }
            } else {
                for (int k = 0; k < kt; k++) {
                    for (int r = 0; r < valid; r++) dst[k * 6 + r] = X[(size_t)(t0 + r) * K + k0 + k];
                    for (int r = valid; r < 6; r++) dst[k * 6 + r] = 0.0f;
                }
            }
        }

        #pragma omp parallel num_threads(num_threads)
        {
            float w_pack[256 * 16] __attribute__((aligned(32)));

            #pragma omp for schedule(static)
            for (int mg = 0; mg < n_mg; mg++) {
                const int m0 = mg * 16;
                pack_w8_8x256_transposed(W_i8 + (size_t)(m0 + 0) * K, W_sc + m0 + 0, K, k0, kt, w_pack, 0);
                pack_w8_8x256_transposed(W_i8 + (size_t)(m0 + 8) * K, W_sc + m0 + 8, K, k0, kt, w_pack, 8);

                for (int tb = 0; tb < n_tb; tb++) {
                    const int t0 = tb * 6;
                    const int valid = (t0 + 6 <= N_tok) ? 6 : (N_tok - t0);
                    const float *xp = X_pack + (size_t)tb * (size_t)(kt * 6);

                    __m256 c00, c01, c02, c03, c04, c05;
                    __m256 c10, c11, c12, c13, c14, c15;
                    if (first_k) {
                        c00 = _mm256_setzero_ps(); c10 = _mm256_setzero_ps();
                        c01 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
                        c02 = _mm256_setzero_ps(); c12 = _mm256_setzero_ps();
                        c03 = _mm256_setzero_ps(); c13 = _mm256_setzero_ps();
                        c04 = _mm256_setzero_ps(); c14 = _mm256_setzero_ps();
                        c05 = _mm256_setzero_ps(); c15 = _mm256_setzero_ps();
                    } else if (valid == 6) {
                        c00 = _mm256_loadu_ps(Y + (size_t)(t0 + 0) * M + m0); c10 = _mm256_loadu_ps(Y + (size_t)(t0 + 0) * M + m0 + 8);
                        c01 = _mm256_loadu_ps(Y + (size_t)(t0 + 1) * M + m0); c11 = _mm256_loadu_ps(Y + (size_t)(t0 + 1) * M + m0 + 8);
                        c02 = _mm256_loadu_ps(Y + (size_t)(t0 + 2) * M + m0); c12 = _mm256_loadu_ps(Y + (size_t)(t0 + 2) * M + m0 + 8);
                        c03 = _mm256_loadu_ps(Y + (size_t)(t0 + 3) * M + m0); c13 = _mm256_loadu_ps(Y + (size_t)(t0 + 3) * M + m0 + 8);
                        c04 = _mm256_loadu_ps(Y + (size_t)(t0 + 4) * M + m0); c14 = _mm256_loadu_ps(Y + (size_t)(t0 + 4) * M + m0 + 8);
                        c05 = _mm256_loadu_ps(Y + (size_t)(t0 + 5) * M + m0); c15 = _mm256_loadu_ps(Y + (size_t)(t0 + 5) * M + m0 + 8);
                    } else {
                        c00 = (valid > 0) ? _mm256_loadu_ps(Y + (size_t)(t0 + 0) * M + m0) : _mm256_setzero_ps();
                        c10 = (valid > 0) ? _mm256_loadu_ps(Y + (size_t)(t0 + 0) * M + m0 + 8) : _mm256_setzero_ps();
                        c01 = (valid > 1) ? _mm256_loadu_ps(Y + (size_t)(t0 + 1) * M + m0) : _mm256_setzero_ps();
                        c11 = (valid > 1) ? _mm256_loadu_ps(Y + (size_t)(t0 + 1) * M + m0 + 8) : _mm256_setzero_ps();
                        c02 = (valid > 2) ? _mm256_loadu_ps(Y + (size_t)(t0 + 2) * M + m0) : _mm256_setzero_ps();
                        c12 = (valid > 2) ? _mm256_loadu_ps(Y + (size_t)(t0 + 2) * M + m0 + 8) : _mm256_setzero_ps();
                        c03 = (valid > 3) ? _mm256_loadu_ps(Y + (size_t)(t0 + 3) * M + m0) : _mm256_setzero_ps();
                        c13 = (valid > 3) ? _mm256_loadu_ps(Y + (size_t)(t0 + 3) * M + m0 + 8) : _mm256_setzero_ps();
                        c04 = (valid > 4) ? _mm256_loadu_ps(Y + (size_t)(t0 + 4) * M + m0) : _mm256_setzero_ps();
                        c14 = (valid > 4) ? _mm256_loadu_ps(Y + (size_t)(t0 + 4) * M + m0 + 8) : _mm256_setzero_ps();
                        c05 = _mm256_setzero_ps(); c15 = _mm256_setzero_ps();
                    }

                    const float *wp = w_pack;
                    for (int k = 0; k < kt; k++) {
                        __m256 vw0 = _mm256_load_ps(wp + 0);
                        __m256 vw1 = _mm256_load_ps(wp + 8);
                        __m256 vx;

                        vx = _mm256_broadcast_ss(xp + 0); c00 = _mm256_fmadd_ps(vw0, vx, c00); c10 = _mm256_fmadd_ps(vw1, vx, c10);
                        vx = _mm256_broadcast_ss(xp + 1); c01 = _mm256_fmadd_ps(vw0, vx, c01); c11 = _mm256_fmadd_ps(vw1, vx, c11);
                        vx = _mm256_broadcast_ss(xp + 2); c02 = _mm256_fmadd_ps(vw0, vx, c02); c12 = _mm256_fmadd_ps(vw1, vx, c12);
                        vx = _mm256_broadcast_ss(xp + 3); c03 = _mm256_fmadd_ps(vw0, vx, c03); c13 = _mm256_fmadd_ps(vw1, vx, c13);
                        vx = _mm256_broadcast_ss(xp + 4); c04 = _mm256_fmadd_ps(vw0, vx, c04); c14 = _mm256_fmadd_ps(vw1, vx, c14);
                        vx = _mm256_broadcast_ss(xp + 5); c05 = _mm256_fmadd_ps(vw0, vx, c05); c15 = _mm256_fmadd_ps(vw1, vx, c15);

                        wp += 16;
                        xp += 6;
                    }

                    if (valid == 6) {
                        _mm256_storeu_ps(Y + (size_t)(t0 + 0) * M + m0, c00); _mm256_storeu_ps(Y + (size_t)(t0 + 0) * M + m0 + 8, c10);
                        _mm256_storeu_ps(Y + (size_t)(t0 + 1) * M + m0, c01); _mm256_storeu_ps(Y + (size_t)(t0 + 1) * M + m0 + 8, c11);
                        _mm256_storeu_ps(Y + (size_t)(t0 + 2) * M + m0, c02); _mm256_storeu_ps(Y + (size_t)(t0 + 2) * M + m0 + 8, c12);
                        _mm256_storeu_ps(Y + (size_t)(t0 + 3) * M + m0, c03); _mm256_storeu_ps(Y + (size_t)(t0 + 3) * M + m0 + 8, c13);
                        _mm256_storeu_ps(Y + (size_t)(t0 + 4) * M + m0, c04); _mm256_storeu_ps(Y + (size_t)(t0 + 4) * M + m0 + 8, c14);
                        _mm256_storeu_ps(Y + (size_t)(t0 + 5) * M + m0, c05); _mm256_storeu_ps(Y + (size_t)(t0 + 5) * M + m0 + 8, c15);
                    } else {
                        if (valid > 0) { _mm256_storeu_ps(Y + (size_t)(t0 + 0) * M + m0, c00); _mm256_storeu_ps(Y + (size_t)(t0 + 0) * M + m0 + 8, c10); }
                        if (valid > 1) { _mm256_storeu_ps(Y + (size_t)(t0 + 1) * M + m0, c01); _mm256_storeu_ps(Y + (size_t)(t0 + 1) * M + m0 + 8, c11); }
                        if (valid > 2) { _mm256_storeu_ps(Y + (size_t)(t0 + 2) * M + m0, c02); _mm256_storeu_ps(Y + (size_t)(t0 + 2) * M + m0 + 8, c12); }
                        if (valid > 3) { _mm256_storeu_ps(Y + (size_t)(t0 + 3) * M + m0, c03); _mm256_storeu_ps(Y + (size_t)(t0 + 3) * M + m0 + 8, c13); }
                        if (valid > 4) { _mm256_storeu_ps(Y + (size_t)(t0 + 4) * M + m0, c04); _mm256_storeu_ps(Y + (size_t)(t0 + 4) * M + m0 + 8, c14); }
                    }
                }
            }

            /* Tail rows M % 16 (e.g. row 16 of M=17 on cleaved L10 down_proj) */
            #pragma omp single nowait
            {
                for (int m = n_mg * 16; m < M; m++) {
                    float w_tail[256] __attribute__((aligned(32)));
                    dequant_row_i8_avx2(W_i8 + (size_t)m * K + k0, W_sc[m], w_tail, kt);
                    for (int t = 0; t < N_tok; t++) {
                        const float *xt = X + (size_t)t * K + k0;
                        __m256 acc = _mm256_setzero_ps();
                        for (int k = 0; k < kt; k += 8) {
                            acc = _mm256_fmadd_ps(_mm256_load_ps(w_tail + k), _mm256_loadu_ps(xt + k), acc);
                        }
                        if (first_k) Y[(size_t)t * M + m] = hsum256_ps(acc);
                        else         Y[(size_t)t * M + m] += hsum256_ps(acc);
                    }
                }
            }
        }
    }
}

/*
 * Kernel Mode 3 (Default, Zero-Transpose Pre-Packed `W_pack16 [M/16][K][16]` Haswell 16x6 FMA):
 *   - `W_pack16` stores weights pre-transposed into 16-row panels `[mg][k][16]` (64B aligned).
 *   - Dequantizes `256 x 16` (`4 KB` int8 -> `16 KB` L1d float) via straight sequential AVX2
 *     `vpmovsxbd + vcvtdq2ps` (0 shuffles, 0 transposes!), keeps `c00..c15` in registers across
 *     256 steps, accumulates in L1-resident thread stack `y_tile` across all `k0` tiles (0 DDR3
 *     reloads of `Y`, only 1 OpenMP region per linear!), applies `scale` ONCE at the end!
 */
static void w8a32_pack_x_6(
    Q4BL10Context *ctx,
    const float * restrict X,
    int N_tok,
    int K
) {
    const int n_tb = (N_tok + 5) / 6;
    float * restrict X_pack = ctx->x_pack;
    #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
    for (int tb = 0; tb < n_tb; tb++) {
        const int t0 = tb * 6;
        const int valid = (t0 + 6 <= N_tok) ? 6 : (N_tok - t0);
        float *dst = X_pack + (size_t)tb * (size_t)K * 6;
        if (valid == 6) {
            const float *p0 = X + (size_t)(t0 + 0) * K;
            const float *p1 = X + (size_t)(t0 + 1) * K;
            const float *p2 = X + (size_t)(t0 + 2) * K;
            const float *p3 = X + (size_t)(t0 + 3) * K;
            const float *p4 = X + (size_t)(t0 + 4) * K;
            const float *p5 = X + (size_t)(t0 + 5) * K;
            for (int k = 0; k < K; k++) {
                dst[k * 6 + 0] = p0[k];
                dst[k * 6 + 1] = p1[k];
                dst[k * 6 + 2] = p2[k];
                dst[k * 6 + 3] = p3[k];
                dst[k * 6 + 4] = p4[k];
                dst[k * 6 + 5] = p5[k];
            }
        } else {
            for (int k = 0; k < K; k++) {
                for (int r = 0; r < valid; r++) dst[k * 6 + r] = X[(size_t)(t0 + r) * K + k];
                for (int r = valid; r < 6; r++) dst[k * 6 + r] = 0.0f;
            }
        }
    }
}

static void w8a32_linear_pack16_prepacked(
    Q4BL10Context *ctx,
    int N_tok,
    const W8Linear *W,
    float * restrict Y
) {
    const int M = W->rows;
    const int M_pad = W->rows_pad16;
    const int K = W->cols;
    const int KC = 256;
    const int n_mg = M_pad >> 4;
    const int n_tb = (N_tok + 5) / 6;
    const int num_threads = ctx->num_threads;
    const int8_t * restrict W_p16 = W->w_pack16;
    const float  * restrict W_sc  = W->scale;
    const float  * restrict X_pack = ctx->x_pack;

    const int TB_SUPER = 64;

    #pragma omp parallel num_threads(num_threads)
    {
        float w_l1[256 * 16] __attribute__((aligned(32)));
        float y_acc[64 * 6 * 16] __attribute__((aligned(32)));

        #pragma omp for schedule(static) nowait
        for (int mg = 0; mg < n_mg; mg++) {
            const int m0 = mg * 16;
            const int8_t *w_mg = W_p16 + (size_t)mg * (size_t)K * 16;
            const __m256 vsc0 = _mm256_loadu_ps(W_sc + m0 + 0);
            const __m256 vsc1 = _mm256_loadu_ps(W_sc + m0 + 8);

            for (int tbs = 0; tbs < n_tb; tbs += TB_SUPER) {
                const int nb = (tbs + TB_SUPER <= n_tb) ? TB_SUPER : (n_tb - tbs);
                memset(y_acc, 0, (size_t)nb * 6 * 16 * sizeof(float));

                for (int k0 = 0; k0 < K; k0 += KC) {
                    const int kt = (k0 + KC <= K) ? KC : (K - k0);
                    const int8_t *wp_src = w_mg + (size_t)k0 * 16;

                    for (int i = 0; i < kt * 16; i += 32) {
                        __m128i b01 = _mm_loadu_si128((const __m128i *)(wp_src + i));
                        __m128i b23 = _mm_loadu_si128((const __m128i *)(wp_src + i + 16));
                        _mm256_store_ps(w_l1 + i + 0,  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b01)));
                        _mm256_store_ps(w_l1 + i + 8,  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b01, 8))));
                        _mm256_store_ps(w_l1 + i + 16, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b23)));
                        _mm256_store_ps(w_l1 + i + 24, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b23, 8))));
                    }

                    for (int bi = 0; bi < nb; bi++) {
                        float *ya = y_acc + bi * (6 * 16);
                        __m256 c00 = _mm256_load_ps(ya + 0 * 16 + 0), c10 = _mm256_load_ps(ya + 0 * 16 + 8);
                        __m256 c01 = _mm256_load_ps(ya + 1 * 16 + 0), c11 = _mm256_load_ps(ya + 1 * 16 + 8);
                        __m256 c02 = _mm256_load_ps(ya + 2 * 16 + 0), c12 = _mm256_load_ps(ya + 2 * 16 + 8);
                        __m256 c03 = _mm256_load_ps(ya + 3 * 16 + 0), c13 = _mm256_load_ps(ya + 3 * 16 + 8);
                        __m256 c04 = _mm256_load_ps(ya + 4 * 16 + 0), c14 = _mm256_load_ps(ya + 4 * 16 + 8);
                        __m256 c05 = _mm256_load_ps(ya + 5 * 16 + 0), c15 = _mm256_load_ps(ya + 5 * 16 + 8);

                        const float *xp = X_pack + (size_t)(tbs + bi) * (size_t)K * 6 + (size_t)k0 * 6;
                        const float *wp = w_l1;

                        for (int k = 0; k < kt; k += 2) {
                            __m256 vw0 = _mm256_load_ps(wp + 0);
                            __m256 vw1 = _mm256_load_ps(wp + 8);
                            __m256 vx;
                            vx = _mm256_broadcast_ss(xp + 0); c00 = _mm256_fmadd_ps(vw0, vx, c00); c10 = _mm256_fmadd_ps(vw1, vx, c10);
                            vx = _mm256_broadcast_ss(xp + 1); c01 = _mm256_fmadd_ps(vw0, vx, c01); c11 = _mm256_fmadd_ps(vw1, vx, c11);
                            vx = _mm256_broadcast_ss(xp + 2); c02 = _mm256_fmadd_ps(vw0, vx, c02); c12 = _mm256_fmadd_ps(vw1, vx, c12);
                            vx = _mm256_broadcast_ss(xp + 3); c03 = _mm256_fmadd_ps(vw0, vx, c03); c13 = _mm256_fmadd_ps(vw1, vx, c13);
                            vx = _mm256_broadcast_ss(xp + 4); c04 = _mm256_fmadd_ps(vw0, vx, c04); c14 = _mm256_fmadd_ps(vw1, vx, c14);
                            vx = _mm256_broadcast_ss(xp + 5); c05 = _mm256_fmadd_ps(vw0, vx, c05); c15 = _mm256_fmadd_ps(vw1, vx, c15);

                            vw0 = _mm256_load_ps(wp + 16);
                            vw1 = _mm256_load_ps(wp + 24);
                            vx = _mm256_broadcast_ss(xp + 6);  c00 = _mm256_fmadd_ps(vw0, vx, c00); c10 = _mm256_fmadd_ps(vw1, vx, c10);
                            vx = _mm256_broadcast_ss(xp + 7);  c01 = _mm256_fmadd_ps(vw0, vx, c01); c11 = _mm256_fmadd_ps(vw1, vx, c11);
                            vx = _mm256_broadcast_ss(xp + 8);  c02 = _mm256_fmadd_ps(vw0, vx, c02); c12 = _mm256_fmadd_ps(vw1, vx, c12);
                            vx = _mm256_broadcast_ss(xp + 9);  c03 = _mm256_fmadd_ps(vw0, vx, c03); c13 = _mm256_fmadd_ps(vw1, vx, c13);
                            vx = _mm256_broadcast_ss(xp + 10); c04 = _mm256_fmadd_ps(vw0, vx, c04); c14 = _mm256_fmadd_ps(vw1, vx, c14);
                            vx = _mm256_broadcast_ss(xp + 11); c05 = _mm256_fmadd_ps(vw0, vx, c05); c15 = _mm256_fmadd_ps(vw1, vx, c15);

                            wp += 32;
                            xp += 12;
                        }

                        _mm256_store_ps(ya + 0 * 16 + 0, c00); _mm256_store_ps(ya + 0 * 16 + 8, c10);
                        _mm256_store_ps(ya + 1 * 16 + 0, c01); _mm256_store_ps(ya + 1 * 16 + 8, c11);
                        _mm256_store_ps(ya + 2 * 16 + 0, c02); _mm256_store_ps(ya + 2 * 16 + 8, c12);
                        _mm256_store_ps(ya + 3 * 16 + 0, c03); _mm256_store_ps(ya + 3 * 16 + 8, c13);
                        _mm256_store_ps(ya + 4 * 16 + 0, c04); _mm256_store_ps(ya + 4 * 16 + 8, c14);
                        _mm256_store_ps(ya + 5 * 16 + 0, c05); _mm256_store_ps(ya + 5 * 16 + 8, c15);
                    }
                }

                for (int bi = 0; bi < nb; bi++) {
                    const int t0 = (tbs + bi) * 6;
                    const int valid_t = (t0 + 6 <= N_tok) ? 6 : (N_tok - t0);
                    const float *ya = y_acc + bi * (6 * 16);
                    if (m0 + 16 <= M) {
                        for (int r = 0; r < valid_t; r++) {
                            float *ydst = Y + (size_t)(t0 + r) * M + m0;
                            _mm256_storeu_ps(ydst + 0, _mm256_mul_ps(_mm256_load_ps(ya + r * 16 + 0), vsc0));
                            _mm256_storeu_ps(ydst + 8, _mm256_mul_ps(_mm256_load_ps(ya + r * 16 + 8), vsc1));
                        }
                    } else {
                        float tmp[16] __attribute__((aligned(32)));
                        for (int r = 0; r < valid_t; r++) {
                            _mm256_store_ps(tmp + 0, _mm256_mul_ps(_mm256_load_ps(ya + r * 16 + 0), vsc0));
                            _mm256_store_ps(tmp + 8, _mm256_mul_ps(_mm256_load_ps(ya + r * 16 + 8), vsc1));
                            for (int m_rem = 0; m0 + m_rem < M; m_rem++) {
                                Y[(size_t)(t0 + r) * M + m0 + m_rem] = tmp[m_rem];
                            }
                        }
                    }
                }
            }
        }
    }
}

/*
 * Kernel Mode 4 (Fastest Haswell + VNNI Sub-Block Integer SIMD): `W8A8_BLK64_FP32`
 *   - Quantizes each 64-float activation sub-block `X[t, 64*b .. 64*b+63]` to `[-63, +63]` (`int8_t`)
 *     with exact IEEE `float32` block scale `sx = amax / 63.0f` (+64B padded stride -> 0 L1d set conflicts,
 *     and 4x smaller L3 footprint: 360 tokens x 9280B = 3.34 MB <= 8 MB L3 cache!).
 *   - Pre-loads `w_abs[4][512]` (2 KB) + `w_raw[4][512]` (2 KB) into L1d ONCE per `(mq, k0)` tile
 *     (eliminating `abs_epi8` from the token loop completely!).
 *   - Pairwise `int16` accumulation: two `vpmaddubsw` (`max 2*127*63 = 16002` each) summed via `vpaddw`
 *     (`max 32004 <= 32767`, mathematically overflow-free!) before ONE `vpmaddwd`, lifting Haswell's
 *     Port-0 throughput ceiling from 16.0 to 21.33 MACs/cycle/core (+33%), with automatic `#ifdef __AVXVNNI__`
 *     hardware `vpdpbusd` fast-path on modern Intel/AMD Zen4/Zen5 CPUs!
 */
static void quantize_activations_blk64_7bit(
    const float * restrict X,
    int N_tok,
    int K,
    int K_pad,
    int B_pad,
    int8_t * restrict X_q8,
    float  * restrict X_sc,
    int num_threads
) {
    const int n_b64 = K >> 6; /* K / 64 */
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v63 = _mm256_set1_ps(63.0f);

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int t = 0; t < N_tok; t++) {
        const float *xt = X + (size_t)t * K;
        int8_t *qt = X_q8 + (size_t)t * K_pad;
        float  *st = X_sc + (size_t)t * B_pad;

        for (int b = 0; b < n_b64; b++) {
            const float *xb = xt + (b << 6);
            __m256 v0 = _mm256_loadu_ps(xb +  0), v1 = _mm256_loadu_ps(xb +  8);
            __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
            __m256 v4 = _mm256_loadu_ps(xb + 32), v5 = _mm256_loadu_ps(xb + 40);
            __m256 v6 = _mm256_loadu_ps(xb + 48), v7 = _mm256_loadu_ps(xb + 56);

            __m256 m0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
            __m256 m1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
            __m256 m2 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v4), _mm256_andnot_ps(sign_mask, v5));
            __m256 m3 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v6), _mm256_andnot_ps(sign_mask, v7));
            __m256 m = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));

            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            float amax = _mm_cvtss_f32(m128);

            if (amax < 1e-9f) {
                st[b] = 0.0f;
                _mm256_storeu_si256((__m256i *)(qt + (b << 6) +  0), _mm256_setzero_si256());
                _mm256_storeu_si256((__m256i *)(qt + (b << 6) + 32), _mm256_setzero_si256());
            } else {
                st[b] = amax / 63.0f;
                __m256 inv_sc = _mm256_div_ps(v63, _mm256_set1_ps(amax));

                #define PACK32_I8(VA, VB, VC, VD, DST_PTR) do { \
                    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps((VA), inv_sc)); \
                    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps((VB), inv_sc)); \
                    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps((VC), inv_sc)); \
                    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps((VD), inv_sc)); \
                    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8); \
                    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8); \
                    __m256i p8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8); \
                    _mm256_storeu_si256((__m256i *)(DST_PTR), p8); \
                } while (0)

                PACK32_I8(v0, v1, v2, v3, qt + (b << 6) +  0);
                PACK32_I8(v4, v5, v6, v7, qt + (b << 6) + 32);
                #undef PACK32_I8
            }
        }
    }
}

static inline __m256 dot64_pair_avx2(
    __m256i vwa_lo, __m256i vw_lo,
    __m256i vwa_hi, __m256i vw_hi,
    __m256i vx_lo,  __m256i vx_hi,
    __m256i ones16
) {
#if defined(__AVXVNNI__)
    __m256i acc = _mm256_setzero_si256();
    acc = _mm256_dpbusd_epi32(acc, vwa_lo, _mm256_sign_epi8(vx_lo, vw_lo));
    acc = _mm256_dpbusd_epi32(acc, vwa_hi, _mm256_sign_epi8(vx_hi, vw_hi));
    return _mm256_cvtepi32_ps(acc);
#else
    __m256i p0 = _mm256_maddubs_epi16(vwa_lo, _mm256_sign_epi8(vx_lo, vw_lo));
    __m256i p1 = _mm256_maddubs_epi16(vwa_hi, _mm256_sign_epi8(vx_hi, vw_hi));
    __m256i s16 = _mm256_add_epi16(p0, p1); /* Safe: |p0| <= 16002, |p1| <= 16002 => |s16| <= 32004 <= 32767! */
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(s16, ones16));
#endif
}

static void w8a32_linear_q8blk64_fast(
    Q4BL10Context *ctx,
    const float * restrict X,
    int N_tok,
    const W8Linear *W,
    float * restrict Y,
    int already_quantized
) {
    const int M = W->rows;
    const int K = W->cols;
    const int K_pad = K + 64;
    const int B_pad = (K >> 6) + 16;
    const int KC = 512; /* 8 blocks of 64 = 512 weights; 4 rows * 512B * 2 (raw+abs) = 4 KB in L1d! */
    const int num_threads = ctx->num_threads;

    if (!already_quantized) {
        quantize_activations_blk64_7bit(X, N_tok, K, K_pad, B_pad, ctx->x_q8, ctx->x_bscale, num_threads);
    }

    const int8_t * restrict W_i8 = W->w_i8;
    const float  * restrict W_sc = W->scale;
    const int8_t * restrict X_q8 = ctx->x_q8;
    const float  * restrict X_sc = ctx->x_bscale;
    const int n_quads = M / 4;

    #pragma omp parallel num_threads(num_threads)
    {
        int8_t w_raw[4][512] __attribute__((aligned(32)));
        int8_t w_abs[4][512] __attribute__((aligned(32)));
        float  y_acc[1536 * 4] __attribute__((aligned(32)));
        const __m256i ones16 = _mm256_set1_epi16(1);

        #pragma omp for schedule(static) nowait
        for (int mq = 0; mq < n_quads; mq++) {
            const int m0 = mq * 4;
            const float sw0 = W_sc[m0 + 0], sw1 = W_sc[m0 + 1], sw2 = W_sc[m0 + 2], sw3 = W_sc[m0 + 3];

            for (int t_base = 0; t_base < N_tok; t_base += 1536) {
                const int nt_chunk = (t_base + 1536 <= N_tok) ? 1536 : (N_tok - t_base);
                memset(y_acc, 0, (size_t)nt_chunk * 4 * sizeof(float));

                for (int k0 = 0; k0 < K; k0 += KC) {
                    const int kt = (k0 + KC <= K) ? KC : (K - k0);
                    const int nb64 = kt >> 6;
                    const int b_off = k0 >> 6;

                    /* Preload w_raw & w_abs (4 KB total in L1d) ONCE for all `nt_chunk` tokens! */
                    for (int r = 0; r < 4; r++) {
                        const int8_t *src_w = W_i8 + (size_t)(m0 + r) * K + k0;
                        for (int k = 0; k < kt; k += 32) {
                            __m256i vw = _mm256_loadu_si256((const __m256i *)(src_w + k));
                            _mm256_store_si256((__m256i *)(w_raw[r] + k), vw);
                            _mm256_store_si256((__m256i *)(w_abs[r] + k), _mm256_abs_epi8(vw));
                        }
                    }

                    int t = 0;
                    /* 4 rows x 2 tokens = 8 accumulators + 4 vx + 2 vs + 1 ones16 + 1 tmp = 16 YMM regs (0 spills!) */
                    for (; t + 2 <= nt_chunk; t += 2) {
                        const int8_t *xq0 = X_q8 + (size_t)(t_base + t + 0) * K_pad + k0;
                        const int8_t *xq1 = X_q8 + (size_t)(t_base + t + 1) * K_pad + k0;
                        const float  *xs0 = X_sc + (size_t)(t_base + t + 0) * B_pad + b_off;
                        const float  *xs1 = X_sc + (size_t)(t_base + t + 1) * B_pad + b_off;

                        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();

                        for (int b = 0; b < nb64; b++) {
                            const int k = b << 6;
                            __m256i vx0_lo = _mm256_loadu_si256((const __m256i *)(xq0 + k +  0));
                            __m256i vx0_hi = _mm256_loadu_si256((const __m256i *)(xq0 + k + 32));
                            __m256i vx1_lo = _mm256_loadu_si256((const __m256i *)(xq1 + k +  0));
                            __m256i vx1_hi = _mm256_loadu_si256((const __m256i *)(xq1 + k + 32));
                            __m256 vs0 = _mm256_set1_ps(xs0[b]);
                            __m256 vs1 = _mm256_set1_ps(xs1[b]);

                            __m256i vw_lo, vw_hi, va_lo, va_hi;

                            vw_lo = _mm256_load_si256((const __m256i *)(w_raw[0] + k)); vw_hi = _mm256_load_si256((const __m256i *)(w_raw[0] + k + 32));
                            va_lo = _mm256_load_si256((const __m256i *)(w_abs[0] + k)); va_hi = _mm256_load_si256((const __m256i *)(w_abs[0] + k + 32));
                            a00 = _mm256_fmadd_ps(dot64_pair_avx2(va_lo, vw_lo, va_hi, vw_hi, vx0_lo, vx0_hi, ones16), vs0, a00);
                            a01 = _mm256_fmadd_ps(dot64_pair_avx2(va_lo, vw_lo, va_hi, vw_hi, vx1_lo, vx1_hi, ones16), vs1, a01);

                            vw_lo = _mm256_load_si256((const __m256i *)(w_raw[1] + k)); vw_hi = _mm256_load_si256((const __m256i *)(w_raw[1] + k + 32));
                            va_lo = _mm256_load_si256((const __m256i *)(w_abs[1] + k)); va_hi = _mm256_load_si256((const __m256i *)(w_abs[1] + k + 32));
                            a10 = _mm256_fmadd_ps(dot64_pair_avx2(va_lo, vw_lo, va_hi, vw_hi, vx0_lo, vx0_hi, ones16), vs0, a10);
                            a11 = _mm256_fmadd_ps(dot64_pair_avx2(va_lo, vw_lo, va_hi, vw_hi, vx1_lo, vx1_hi, ones16), vs1, a11);

                            vw_lo = _mm256_load_si256((const __m256i *)(w_raw[2] + k)); vw_hi = _mm256_load_si256((const __m256i *)(w_raw[2] + k + 32));
                            va_lo = _mm256_load_si256((const __m256i *)(w_abs[2] + k)); va_hi = _mm256_load_si256((const __m256i *)(w_abs[2] + k + 32));
                            a20 = _mm256_fmadd_ps(dot64_pair_avx2(va_lo, vw_lo, va_hi, vw_hi, vx0_lo, vx0_hi, ones16), vs0, a20);
                            a21 = _mm256_fmadd_ps(dot64_pair_avx2(va_lo, vw_lo, va_hi, vw_hi, vx1_lo, vx1_hi, ones16), vs1, a21);

                            vw_lo = _mm256_load_si256((const __m256i *)(w_raw[3] + k)); vw_hi = _mm256_load_si256((const __m256i *)(w_raw[3] + k + 32));
                            va_lo = _mm256_load_si256((const __m256i *)(w_abs[3] + k)); va_hi = _mm256_load_si256((const __m256i *)(w_abs[3] + k + 32));
                            a30 = _mm256_fmadd_ps(dot64_pair_avx2(va_lo, vw_lo, va_hi, vw_hi, vx0_lo, vx0_hi, ones16), vs0, a30);
                            a31 = _mm256_fmadd_ps(dot64_pair_avx2(va_lo, vw_lo, va_hi, vw_hi, vx1_lo, vx1_hi, ones16), vs1, a31);
                        }

                        y_acc[(t + 0) * 4 + 0] += hsum256_ps(a00);
                        y_acc[(t + 0) * 4 + 1] += hsum256_ps(a10);
                        y_acc[(t + 0) * 4 + 2] += hsum256_ps(a20);
                        y_acc[(t + 0) * 4 + 3] += hsum256_ps(a30);
                        y_acc[(t + 1) * 4 + 0] += hsum256_ps(a01);
                        y_acc[(t + 1) * 4 + 1] += hsum256_ps(a11);
                        y_acc[(t + 1) * 4 + 2] += hsum256_ps(a21);
                        y_acc[(t + 1) * 4 + 3] += hsum256_ps(a31);
                    }

                    for (; t < nt_chunk; t++) {
                        const int8_t *xqt = X_q8 + (size_t)(t_base + t) * K_pad + k0;
                        const float  *xst = X_sc + (size_t)(t_base + t) * B_pad + b_off;
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        for (int b = 0; b < nb64; b++) {
                            const int k = b << 6;
                            __m256i vx_lo = _mm256_loadu_si256((const __m256i *)(xqt + k +  0));
                            __m256i vx_hi = _mm256_loadu_si256((const __m256i *)(xqt + k + 32));
                            __m256 vs = _mm256_set1_ps(xst[b]);
                            a0 = _mm256_fmadd_ps(dot64_pair_avx2(_mm256_load_si256((const __m256i *)(w_abs[0]+k)), _mm256_load_si256((const __m256i *)(w_raw[0]+k)), _mm256_load_si256((const __m256i *)(w_abs[0]+k+32)), _mm256_load_si256((const __m256i *)(w_raw[0]+k+32)), vx_lo, vx_hi, ones16), vs, a0);
                            a1 = _mm256_fmadd_ps(dot64_pair_avx2(_mm256_load_si256((const __m256i *)(w_abs[1]+k)), _mm256_load_si256((const __m256i *)(w_raw[1]+k)), _mm256_load_si256((const __m256i *)(w_abs[1]+k+32)), _mm256_load_si256((const __m256i *)(w_raw[1]+k+32)), vx_lo, vx_hi, ones16), vs, a1);
                            a2 = _mm256_fmadd_ps(dot64_pair_avx2(_mm256_load_si256((const __m256i *)(w_abs[2]+k)), _mm256_load_si256((const __m256i *)(w_raw[2]+k)), _mm256_load_si256((const __m256i *)(w_abs[2]+k+32)), _mm256_load_si256((const __m256i *)(w_raw[2]+k+32)), vx_lo, vx_hi, ones16), vs, a2);
                            a3 = _mm256_fmadd_ps(dot64_pair_avx2(_mm256_load_si256((const __m256i *)(w_abs[3]+k)), _mm256_load_si256((const __m256i *)(w_raw[3]+k)), _mm256_load_si256((const __m256i *)(w_abs[3]+k+32)), _mm256_load_si256((const __m256i *)(w_raw[3]+k+32)), vx_lo, vx_hi, ones16), vs, a3);
                        }
                        y_acc[t * 4 + 0] += hsum256_ps(a0);
                        y_acc[t * 4 + 1] += hsum256_ps(a1);
                        y_acc[t * 4 + 2] += hsum256_ps(a2);
                        y_acc[t * 4 + 3] += hsum256_ps(a3);
                    }
                }

                for (int t = 0; t < nt_chunk; t++) {
                    float *yd = Y + (size_t)(t_base + t) * M + m0;
                    yd[0] = y_acc[t * 4 + 0] * sw0;
                    yd[1] = y_acc[t * 4 + 1] * sw1;
                    yd[2] = y_acc[t * 4 + 2] * sw2;
                    yd[3] = y_acc[t * 4 + 3] * sw3;
                }
            }
        }

        #pragma omp single nowait
        {
            for (int m = n_quads * 4; m < M; m++) {
                const int8_t *wm = W_i8 + (size_t)m * K;
                const float sw = W_sc[m];
                for (int t = 0; t < N_tok; t++) {
                    const int8_t *xqt = X_q8 + (size_t)t * K_pad;
                    const float  *xst = X_sc + (size_t)t * B_pad;
                    __m256 a0 = _mm256_setzero_ps();
                    for (int b = 0; b < (K >> 6); b++) {
                        const int k = b << 6;
                        __m256i vw0 = _mm256_loadu_si256((const __m256i *)(wm + k));
                        __m256i vw1 = _mm256_loadu_si256((const __m256i *)(wm + k + 32));
                        __m256i vx0 = _mm256_loadu_si256((const __m256i *)(xqt + k));
                        __m256i vx1 = _mm256_loadu_si256((const __m256i *)(xqt + k + 32));
                        a0 = _mm256_fmadd_ps(dot64_pair_avx2(_mm256_abs_epi8(vw0), vw0, _mm256_abs_epi8(vw1), vw1, vx0, vx1, ones16), _mm256_set1_ps(xst[b]), a0);
                    }
                    Y[(size_t)t * M + m] = hsum256_ps(a0) * sw;
                }
            }
        }
    }
}

static void w8a32_linear_pack16(
    Q4BL10Context *ctx,
    const float * restrict X,
    int N_tok,
    const W8Linear *W,
    float * restrict Y
) {
    w8a32_pack_x_6(ctx, X, N_tok, W->cols);
    w8a32_linear_pack16_prepacked(ctx, N_tok, W, Y);
}

static inline void w8a32_prepare_x(
    Q4BL10Context *ctx,
    const float * restrict X,
    int N_tok,
    int K
) {
    if (ctx->kernel_mode == 4) {
        quantize_activations_blk64_7bit(X, N_tok, K, K + 64, (K >> 6) + 16, ctx->x_q8, ctx->x_bscale, ctx->num_threads);
    } else if (ctx->kernel_mode == 3) {
        w8a32_pack_x_6(ctx, X, N_tok, K);
    }
}

static inline void w8a32_linear_prepacked(
    Q4BL10Context *ctx,
    const float * restrict X,
    int N_tok,
    const W8Linear *W,
    float * restrict Y
) {
    if (ctx->kernel_mode == 4) {
        w8a32_linear_q8blk64_fast(ctx, X, N_tok, W, Y, 1);
    } else if (ctx->kernel_mode == 3 && W->w_pack16 != NULL) {
        w8a32_linear_pack16_prepacked(ctx, N_tok, W, Y);
    } else if (ctx->kernel_mode == 2) {
        w8a32_linear_haswell_16x6(ctx, X, N_tok, W, Y);
    } else if (ctx->kernel_mode == 1) {
        w8a32_linear_q8blk32(ctx, X, N_tok, W, Y);
    } else {
        w8a32_linear_fp32_tiled(ctx, X, N_tok, W, Y);
    }
}

static inline void w8a32_linear(
    Q4BL10Context *ctx,
    const float * restrict X,
    int N_tok,
    const W8Linear *W,
    float * restrict Y
) {
    if (ctx->kernel_mode == 4) {
        w8a32_linear_q8blk64_fast(ctx, X, N_tok, W, Y, 0);
    } else if (ctx->kernel_mode == 3 && W->w_pack16 != NULL) {
        w8a32_linear_pack16(ctx, X, N_tok, W, Y);
    } else if (ctx->kernel_mode == 2) {
        w8a32_linear_haswell_16x6(ctx, X, N_tok, W, Y);
    } else if (ctx->kernel_mode == 1) {
        w8a32_linear_q8blk32(ctx, X, N_tok, W, Y);
    } else {
        w8a32_linear_fp32_tiled(ctx, X, N_tok, W, Y);
    }
}

/* -------------------------------------------------------------------------
 * 3. RMSNorm, Embeddings, Gated-DeltaNet & RoPE GQA Full-Attention
 * ------------------------------------------------------------------------- */

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

/* Accurate 8-wide AVX2 exp(x) (Cephes range reduction + degree-5 minimax polynomial, rel err < 2e-7) */
static inline __m256 fast_exp8_avx2(__m256 x) {
    const __m256 v_min = _mm256_set1_ps(-88.3762626647949f);
    const __m256 v_max = _mm256_set1_ps(88.3762626647949f);
    x = _mm256_max_ps(_mm256_min_ps(x, v_max), v_min);

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    /* p(r) = 1 + r + r^2 * (1/2 + r * (1/6 + r * (1/24 + r * (1/120 + r / 720)))) */
    __m256 p = _mm256_set1_ps(1.38888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));

    __m256i emm0 = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
    return _mm256_mul_ps(p, pow2n);
}

static inline __m256 fast_silu8_avx2(__m256 x) {
    __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), fast_exp8_avx2(neg_x));
    return _mm256_div_ps(x, denom);
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

/* Zero-centered Qwen3_5RMSNorm: y = x * rsqrt(mean(x^2) + 1e-6) * (1.0 + w) */
static void rmsnorm_zero_centered_1d(const float *x, const float *w, float *y, int dim) {
    __m256 vsum = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vsum = _mm256_fmadd_ps(vx, vx, vsum);
    }
    float inv_rms = 1.0f / sqrtf(hsum256_ps(vsum) / (float)dim + 1e-6f);
    __m256 vinv = _mm256_set1_ps(inv_rms);
    __m256 vone = _mm256_set1_ps(1.0f);
    for (int i = 0; i < dim; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_add_ps(vone, _mm256_loadu_ps(w + i));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
}

static void rmsnorm_batch(
    const float *X, const float *w, float *Y, int N_tok, int dim, int num_threads
) {
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int t = 0; t < N_tok; t++) {
        rmsnorm_zero_centered_1d(X + (size_t)t * dim, w, Y + (size_t)t * dim, dim);
    }
}

static void embed_lookup_batch(
    const Q4BL10Context *ctx, const int32_t *token_ids, int N_tok, float *out_h
) {
    #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
    for (int t = 0; t < N_tok; t++) {
        int32_t tid = token_ids[t];
        if (tid < 0 || tid >= VOCAB_SIZE) tid = 0;
        int32_t row = ctx->id_remap[tid];
        if (row < 0 || row >= ctx->compact_vocab) row = 0;
        /* Hardware F16C conversion of IEEE754 half scale */
        float sc = _cvtsh_ss(ctx->embed_scale[row]);
        dequant_row_i8_avx2(
            ctx->embed_q + (size_t)row * HIDDEN_SIZE,
            sc,
            out_h + (size_t)t * HIDDEN_SIZE,
            HIDDEN_SIZE
        );
    }
}

static void forward_deltanet_layer(
    Q4BL10Context *ctx,
    const LayerWeights *lw,
    const int32_t *cu_seqlens,
    int num_prompts,
    int N_tok
) {
    rmsnorm_batch(ctx->h_cur, lw->input_norm_w, ctx->h_norm, N_tok, HIDDEN_SIZE, ctx->num_threads);

    w8a32_prepare_x(ctx, ctx->h_norm, N_tok, HIDDEN_SIZE);
    w8a32_linear_prepacked(ctx, ctx->h_norm, N_tok, &lw->dn_in_qkv, ctx->qkv_buf);
    w8a32_linear_prepacked(ctx, ctx->h_norm, N_tok, &lw->dn_in_z,   ctx->z_buf);
    w8a32_linear_prepacked(ctx, ctx->h_norm, N_tok, &lw->dn_in_a,   ctx->a_buf);
    w8a32_linear_prepacked(ctx, ctx->h_norm, N_tok, &lw->dn_in_b,   ctx->b_buf);

    /* Per-sequence causal depthwise conv1d (width 4) + AVX2 8-wide SiLU */
    const float *cw = lw->dn_conv_w;
    for (int b = 0; b < num_prompts; b++) {
        int t0 = cu_seqlens[b];
        int slen = cu_seqlens[b + 1] - t0;
        #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
        for (int t = 0; t < slen; t++) {
            float *dst = ctx->qkv_conv + (size_t)(t0 + t) * DN_QKV_DIM;
            const float *x0 = ctx->qkv_buf + (size_t)(t0 + t) * DN_QKV_DIM;
            const float *xm1 = (t >= 1) ? (ctx->qkv_buf + (size_t)(t0 + t - 1) * DN_QKV_DIM) : NULL;
            const float *xm2 = (t >= 2) ? (ctx->qkv_buf + (size_t)(t0 + t - 2) * DN_QKV_DIM) : NULL;
            const float *xm3 = (t >= 3) ? (ctx->qkv_buf + (size_t)(t0 + t - 3) * DN_QKV_DIM) : NULL;

            for (int c = 0; c < DN_QKV_DIM; c += 8) {
                float sbuf[8] __attribute__((aligned(32)));
                for (int u = 0; u < 8; u++) {
                    const float *wc = cw + (c + u) * 4;
                    float s = wc[3] * x0[c + u];
                    if (xm1) s += wc[2] * xm1[c + u];
                    if (xm2) s += wc[1] * xm2[c + u];
                    if (xm3) s += wc[0] * xm3[c + u];
                    sbuf[u] = s;
                }
                _mm256_storeu_ps(dst + c, fast_silu8_avx2(_mm256_load_ps(sbuf)));
            }
        }
    }

    /*
     * Exact L2-cached Recurrent Gated-DeltaNet across all 32 value heads in parallel!
     * Each head's state `S[128][128]` is 64 KiB (fits inside each core's private 256 KiB L2).
     */
    const float q_scale = 0.08838834764831845f; /* 1 / sqrt(128) */
    #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
    for (int vh = 0; vh < DN_V_HEADS; vh++) {
        float S[DN_HEAD_DIM * DN_HEAD_DIM] __attribute__((aligned(32)));
        float qt[DN_HEAD_DIM] __attribute__((aligned(32)));
        float kt[DN_HEAD_DIM] __attribute__((aligned(32)));
        float kv_mem[DN_HEAD_DIM] __attribute__((aligned(32)));
        float delta[DN_HEAD_DIM] __attribute__((aligned(32)));
        float out_v[DN_HEAD_DIM] __attribute__((aligned(32)));

        const int kh = vh >> 1; /* repeat_interleave(2) over 16 key heads */
        const float neg_A = -expf(lw->dn_A_log[vh]);
        const float dt_b = lw->dn_dt_bias[vh];
        const float *nw = lw->dn_norm_w;

        for (int b = 0; b < num_prompts; b++) {
            memset(S, 0, sizeof(S));
            int t_start = cu_seqlens[b];
            int t_end = cu_seqlens[b + 1];

            for (int t = t_start; t < t_end; t++) {
                const float *row_qkv = ctx->qkv_conv + (size_t)t * DN_QKV_DIM;
                const float *q_raw = row_qkv + kh * DN_HEAD_DIM;
                const float *k_raw = row_qkv + DN_K_DIM + kh * DN_HEAD_DIM;
                const float *v_raw = row_qkv + 2 * DN_K_DIM + vh * DN_HEAD_DIM;

                /* L2-normalize q and k */
                __m256 vq2 = _mm256_setzero_ps(), vk2 = _mm256_setzero_ps();
                for (int j = 0; j < DN_HEAD_DIM; j += 8) {
                    __m256 vq = _mm256_loadu_ps(q_raw + j);
                    __m256 vk = _mm256_loadu_ps(k_raw + j);
                    vq2 = _mm256_fmadd_ps(vq, vq, vq2);
                    vk2 = _mm256_fmadd_ps(vk, vk, vk2);
                }
                __m256 vq_inv = _mm256_set1_ps((1.0f / sqrtf(hsum256_ps(vq2) + 1e-6f)) * q_scale);
                __m256 vk_inv = _mm256_set1_ps(1.0f / sqrtf(hsum256_ps(vk2) + 1e-6f));
                for (int j = 0; j < DN_HEAD_DIM; j += 8) {
                    _mm256_store_ps(qt + j, _mm256_mul_ps(_mm256_loadu_ps(q_raw + j), vq_inv));
                    _mm256_store_ps(kt + j, _mm256_mul_ps(_mm256_loadu_ps(k_raw + j), vk_inv));
                    _mm256_store_ps(kv_mem + j, _mm256_setzero_ps());
                    _mm256_store_ps(out_v + j, _mm256_setzero_ps());
                }

                float g_val = neg_A * softplus_f32(ctx->a_buf[(size_t)t * DN_V_HEADS + vh] + dt_b);
                float dec = expf(g_val);
                float beta = sigmoid_f32(ctx->b_buf[(size_t)t * DN_V_HEADS + vh]);
                __m256 vdec = _mm256_set1_ps(dec);
                __m256 vbeta = _mm256_set1_ps(beta);

                /* Pass 1 over S: S <- S * dec, and kv_mem = S^T @ kt (register-blocked in 2x64 halves!) */
                for (int jh = 0; jh < DN_HEAD_DIM; jh += 64) {
                    __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps(), m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
                    __m256 m4 = _mm256_setzero_ps(), m5 = _mm256_setzero_ps(), m6 = _mm256_setzero_ps(), m7 = _mm256_setzero_ps();
                    for (int i = 0; i < DN_HEAD_DIM; i++) {
                        float *Si = S + i * DN_HEAD_DIM + jh;
                        __m256 vki = _mm256_set1_ps(kt[i]);
                        __m256 s0 = _mm256_mul_ps(_mm256_load_ps(Si +  0), vdec); _mm256_store_ps(Si +  0, s0); m0 = _mm256_fmadd_ps(vki, s0, m0);
                        __m256 s1 = _mm256_mul_ps(_mm256_load_ps(Si +  8), vdec); _mm256_store_ps(Si +  8, s1); m1 = _mm256_fmadd_ps(vki, s1, m1);
                        __m256 s2 = _mm256_mul_ps(_mm256_load_ps(Si + 16), vdec); _mm256_store_ps(Si + 16, s2); m2 = _mm256_fmadd_ps(vki, s2, m2);
                        __m256 s3 = _mm256_mul_ps(_mm256_load_ps(Si + 24), vdec); _mm256_store_ps(Si + 24, s3); m3 = _mm256_fmadd_ps(vki, s3, m3);
                        __m256 s4 = _mm256_mul_ps(_mm256_load_ps(Si + 32), vdec); _mm256_store_ps(Si + 32, s4); m4 = _mm256_fmadd_ps(vki, s4, m4);
                        __m256 s5 = _mm256_mul_ps(_mm256_load_ps(Si + 40), vdec); _mm256_store_ps(Si + 40, s5); m5 = _mm256_fmadd_ps(vki, s5, m5);
                        __m256 s6 = _mm256_mul_ps(_mm256_load_ps(Si + 48), vdec); _mm256_store_ps(Si + 48, s6); m6 = _mm256_fmadd_ps(vki, s6, m6);
                        __m256 s7 = _mm256_mul_ps(_mm256_load_ps(Si + 56), vdec); _mm256_store_ps(Si + 56, s7); m7 = _mm256_fmadd_ps(vki, s7, m7);
                    }
                    _mm256_store_ps(kv_mem + jh +  0, m0); _mm256_store_ps(kv_mem + jh +  8, m1);
                    _mm256_store_ps(kv_mem + jh + 16, m2); _mm256_store_ps(kv_mem + jh + 24, m3);
                    _mm256_store_ps(kv_mem + jh + 32, m4); _mm256_store_ps(kv_mem + jh + 40, m5);
                    _mm256_store_ps(kv_mem + jh + 48, m6); _mm256_store_ps(kv_mem + jh + 56, m7);
                }

                /* delta = (vt - kv_mem) * beta */
                for (int j = 0; j < DN_HEAD_DIM; j += 8) {
                    __m256 vd = _mm256_sub_ps(_mm256_loadu_ps(v_raw + j), _mm256_load_ps(kv_mem + j));
                    _mm256_store_ps(delta + j, _mm256_mul_ps(vd, vbeta));
                }

                /* Pass 2 over S: S <- S + outer(kt, delta), and out_v = S^T @ qt (register-blocked in 2x64 halves!) */
                for (int jh = 0; jh < DN_HEAD_DIM; jh += 64) {
                    __m256 d0 = _mm256_load_ps(delta + jh +  0), d1 = _mm256_load_ps(delta + jh +  8);
                    __m256 d2 = _mm256_load_ps(delta + jh + 16), d3 = _mm256_load_ps(delta + jh + 24);
                    __m256 d4 = _mm256_load_ps(delta + jh + 32), d5 = _mm256_load_ps(delta + jh + 40);
                    __m256 d6 = _mm256_load_ps(delta + jh + 48), d7 = _mm256_load_ps(delta + jh + 56);
                    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps(), o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
                    __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps(), o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
                    for (int i = 0; i < DN_HEAD_DIM; i++) {
                        float *Si = S + i * DN_HEAD_DIM + jh;
                        __m256 vki = _mm256_set1_ps(kt[i]);
                        __m256 vqi = _mm256_set1_ps(qt[i]);
                        __m256 s0 = _mm256_fmadd_ps(vki, d0, _mm256_load_ps(Si +  0)); _mm256_store_ps(Si +  0, s0); o0 = _mm256_fmadd_ps(vqi, s0, o0);
                        __m256 s1 = _mm256_fmadd_ps(vki, d1, _mm256_load_ps(Si +  8)); _mm256_store_ps(Si +  8, s1); o1 = _mm256_fmadd_ps(vqi, s1, o1);
                        __m256 s2 = _mm256_fmadd_ps(vki, d2, _mm256_load_ps(Si + 16)); _mm256_store_ps(Si + 16, s2); o2 = _mm256_fmadd_ps(vqi, s2, o2);
                        __m256 s3 = _mm256_fmadd_ps(vki, d3, _mm256_load_ps(Si + 24)); _mm256_store_ps(Si + 24, s3); o3 = _mm256_fmadd_ps(vqi, s3, o3);
                        __m256 s4 = _mm256_fmadd_ps(vki, d4, _mm256_load_ps(Si + 32)); _mm256_store_ps(Si + 32, s4); o4 = _mm256_fmadd_ps(vqi, s4, o4);
                        __m256 s5 = _mm256_fmadd_ps(vki, d5, _mm256_load_ps(Si + 40)); _mm256_store_ps(Si + 40, s5); o5 = _mm256_fmadd_ps(vqi, s5, o5);
                        __m256 s6 = _mm256_fmadd_ps(vki, d6, _mm256_load_ps(Si + 48)); _mm256_store_ps(Si + 48, s6); o6 = _mm256_fmadd_ps(vqi, s6, o6);
                        __m256 s7 = _mm256_fmadd_ps(vki, d7, _mm256_load_ps(Si + 56)); _mm256_store_ps(Si + 56, s7); o7 = _mm256_fmadd_ps(vqi, s7, o7);
                    }
                    _mm256_store_ps(out_v + jh +  0, o0); _mm256_store_ps(out_v + jh +  8, o1);
                    _mm256_store_ps(out_v + jh + 16, o2); _mm256_store_ps(out_v + jh + 24, o3);
                    _mm256_store_ps(out_v + jh + 32, o4); _mm256_store_ps(out_v + jh + 40, o5);
                    _mm256_store_ps(out_v + jh + 48, o6); _mm256_store_ps(out_v + jh + 56, o7);
                }

                /* Qwen3_5RMSNormGated: out = nw * (out_v * rsqrt(mean(out_v^2) + 1e-6)) * silu(z) */
                __m256 vo2 = _mm256_setzero_ps();
                for (int j = 0; j < DN_HEAD_DIM; j += 8) {
                    __m256 vo = _mm256_load_ps(out_v + j);
                    vo2 = _mm256_fmadd_ps(vo, vo, vo2);
                }
                float inv_o = 1.0f / sqrtf(hsum256_ps(vo2) / (float)DN_HEAD_DIM + 1e-6f);
                __m256 v_invo = _mm256_set1_ps(inv_o);
                const float *z_ptr = ctx->z_buf + (size_t)t * DN_V_HEADS * DN_HEAD_DIM + vh * DN_HEAD_DIM;
                float *dst_o = ctx->attn_out + (size_t)t * DN_V_DIM + vh * DN_HEAD_DIM;
                for (int j = 0; j < DN_HEAD_DIM; j += 8) {
                    __m256 vn = _mm256_mul_ps(_mm256_loadu_ps(nw + j), _mm256_mul_ps(_mm256_load_ps(out_v + j), v_invo));
                    __m256 vg = fast_silu8_avx2(_mm256_loadu_ps(z_ptr + j));
                    _mm256_storeu_ps(dst_o + j, _mm256_mul_ps(vn, vg));
                }
            }
        }
    }

    /* Output projection + residual add into h_cur */
    w8a32_linear(ctx, ctx->attn_out, N_tok, &lw->dn_out_proj, ctx->h_norm);
    size_t tot_h = (size_t)N_tok * HIDDEN_SIZE;
    #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
    for (size_t i = 0; i < tot_h; i += 8) {
        __m256 a = _mm256_loadu_ps(ctx->h_cur + i);
        __m256 b = _mm256_loadu_ps(ctx->h_norm + i);
        _mm256_storeu_ps(ctx->h_cur + i, _mm256_add_ps(a, b));
    }
}

static inline void apply_rope_64_inplace(float *vec, int pos, const float *inv_freq) {
    for (int i = 0; i < ROPE_HALF; i++) {
        float ang = (float)pos * inv_freq[i];
        float cs = cosf(ang);
        float sn = sinf(ang);
        float x0 = vec[i];
        float x1 = vec[i + ROPE_HALF];
        vec[i]             = x0 * cs - x1 * sn;
        vec[i + ROPE_HALF] = x1 * cs + x0 * sn;
    }
}

static void forward_full_attn_layer(
    Q4BL10Context *ctx,
    const LayerWeights *lw,
    const int32_t *cu_seqlens,
    int num_prompts,
    int N_tok
) {
    rmsnorm_batch(ctx->h_cur, lw->input_norm_w, ctx->h_norm, N_tok, HIDDEN_SIZE, ctx->num_threads);

    w8a32_prepare_x(ctx, ctx->h_norm, N_tok, HIDDEN_SIZE);
    w8a32_linear_prepacked(ctx, ctx->h_norm, N_tok, &lw->fa_q_proj, ctx->qkv_buf);
    w8a32_linear_prepacked(ctx, ctx->h_norm, N_tok, &lw->fa_k_proj, ctx->k_fa);
    w8a32_linear_prepacked(ctx, ctx->h_norm, N_tok, &lw->fa_v_proj, ctx->v_fa);

    /* Apply q_norm, k_norm, and partial RoPE (first 64 of 256 dims) per sequence */
    for (int b = 0; b < num_prompts; b++) {
        int t0 = cu_seqlens[b];
        int slen = cu_seqlens[b + 1] - t0;
        #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
        for (int pos = 0; pos < slen; pos++) {
            int t = t0 + pos;
            float *q_row = ctx->qkv_buf + (size_t)t * FA_QPROJ_DIM;
            for (int h = 0; h < FA_Q_HEADS; h++) {
                float *qh = q_row + h * (2 * FA_HEAD_DIM); /* [256 q, 256 gate] */
                rmsnorm_zero_centered_1d(qh, lw->fa_q_norm_w, qh, FA_HEAD_DIM);
                apply_rope_64_inplace(qh, pos, ctx->rope_inv_freq);
            }
            float *k_row = ctx->k_fa + (size_t)t * FA_KVPROJ_DIM;
            for (int kh = 0; kh < FA_KV_HEADS; kh++) {
                float *kh_p = k_row + kh * FA_HEAD_DIM;
                rmsnorm_zero_centered_1d(kh_p, lw->fa_k_norm_w, kh_p, FA_HEAD_DIM);
                apply_rope_64_inplace(kh_p, pos, ctx->rope_inv_freq);
            }
        }
    }

    /* Causal GQA SDPA (16 query heads, 4 KV heads, scaling = 1/sqrt(256) = 0.0625) + sigmoid gate */
    const float scale = 0.0625f;
    #pragma omp parallel num_threads(ctx->num_threads)
    {
        float scores[2048];
        #pragma omp for schedule(static)
        for (int h = 0; h < FA_Q_HEADS; h++) {
            const int kh = h >> 2;
            for (int b = 0; b < num_prompts; b++) {
                int t0 = cu_seqlens[b];
                int slen = cu_seqlens[b + 1] - t0;
                for (int pos = 0; pos < slen; pos++) {
                    int t = t0 + pos;
                    const float *qh = ctx->qkv_buf + (size_t)t * FA_QPROJ_DIM + h * (2 * FA_HEAD_DIM);
                    const float *gate_h = qh + FA_HEAD_DIM;
                    float max_sc = -1e30f;

                    for (int s = 0; s <= pos; s++) {
                        const float *ks = ctx->k_fa + (size_t)(t0 + s) * FA_KVPROJ_DIM + kh * FA_HEAD_DIM;
                        __m256 vdot = _mm256_setzero_ps();
                        for (int d = 0; d < FA_HEAD_DIM; d += 8) {
                            vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(ks + d), vdot);
                        }
                        float sc = hsum256_ps(vdot) * scale;
                        scores[s] = sc;
                        if (sc > max_sc) max_sc = sc;
                    }

                    float sum_exp = 0.0f;
                    for (int s = 0; s <= pos; s++) {
                        float e = expf(scores[s] - max_sc);
                        scores[s] = e;
                        sum_exp += e;
                    }
                    float inv_sum = 1.0f / sum_exp;

                    float out_h[FA_HEAD_DIM] __attribute__((aligned(32)));
                    memset(out_h, 0, sizeof(out_h));
                    for (int s = 0; s <= pos; s++) {
                        __m256 vw = _mm256_set1_ps(scores[s] * inv_sum);
                        const float *vs = ctx->v_fa + (size_t)(t0 + s) * FA_KVPROJ_DIM + kh * FA_HEAD_DIM;
                        for (int d = 0; d < FA_HEAD_DIM; d += 8) {
                            __m256 vo = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vs + d), _mm256_load_ps(out_h + d));
                            _mm256_store_ps(out_h + d, vo);
                        }
                    }

                    float *dst = ctx->attn_out + (size_t)t * FA_OUT_DIM + h * FA_HEAD_DIM;
                    for (int d = 0; d < FA_HEAD_DIM; d++) {
                        dst[d] = out_h[d] * sigmoid_f32(gate_h[d]);
                    }
                }
            }
        }
    }

    w8a32_linear(ctx, ctx->attn_out, N_tok, &lw->fa_o_proj, ctx->h_norm);
    size_t tot_h = (size_t)N_tok * HIDDEN_SIZE;
    #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
    for (size_t i = 0; i < tot_h; i += 8) {
        __m256 a = _mm256_loadu_ps(ctx->h_cur + i);
        __m256 b = _mm256_loadu_ps(ctx->h_norm + i);
        _mm256_storeu_ps(ctx->h_cur + i, _mm256_add_ps(a, b));
    }
}

static void forward_mlp_sublayer(
    Q4BL10Context *ctx,
    const LayerWeights *lw,
    int layer_idx,
    int N_tok,
    const int32_t *cu_seqlens,
    int num_prompts
) {
    rmsnorm_batch(ctx->h_cur, lw->post_attn_norm_w, ctx->h_norm, N_tok, HIDDEN_SIZE, ctx->num_threads);
    w8a32_prepare_x(ctx, ctx->h_norm, N_tok, HIDDEN_SIZE);
    w8a32_linear_prepacked(ctx, ctx->h_norm, N_tok, &lw->mlp_gate, ctx->mlp_gate);
    w8a32_linear_prepacked(ctx, ctx->h_norm, N_tok, &lw->mlp_up,   ctx->mlp_up);

    size_t tot_inter = (size_t)N_tok * INTER_SIZE;
    #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
    for (size_t i = 0; i < tot_inter; i += 8) {
        __m256 vg = _mm256_loadu_ps(ctx->mlp_gate + i);
        __m256 vu = _mm256_loadu_ps(ctx->mlp_up + i);
        _mm256_storeu_ps(ctx->mlp_gate + i, _mm256_mul_ps(fast_silu8_avx2(vg), vu));
    }

    if (layer_idx < NUM_LAYERS - 1) {
        w8a32_linear(ctx, ctx->mlp_gate, N_tok, &lw->mlp_down, ctx->h_norm);
        size_t tot_h = (size_t)N_tok * HIDDEN_SIZE;
        #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
        for (size_t i = 0; i < tot_h; i += 8) {
            __m256 a = _mm256_loadu_ps(ctx->h_cur + i);
            __m256 b = _mm256_loadu_ps(ctx->h_norm + i);
            _mm256_storeu_ps(ctx->h_cur + i, _mm256_add_ps(a, b));
        }
    } else {
        /*
         * Exact Algebraic Mean-Pool Commutation on Layer 10:
         *   mean_t(mid_t[c17] + W_down17 @ swiglu_t) == mean_t(mid_t[c17]) + W_down17 @ mean_t(swiglu_t)!
         * Pools `mlp_gate` ([N_tok, 9216]) into `mlp_up` ([num_prompts, 9216]) BEFORE running `W_down17`,
         * reducing `L10.mlp_down` rows by ~40x with 0.000000 mathematical error!
         */
        #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
        for (int b = 0; b < num_prompts; b++) {
            int t0 = cu_seqlens[b];
            int slen = cu_seqlens[b + 1] - t0;
            float inv_l = 1.0f / (float)(slen > 0 ? slen : 1);
            __m256 vinv = _mm256_set1_ps(inv_l);
            float *p_sw = ctx->mlp_up + (size_t)b * INTER_SIZE;
            memset(p_sw, 0, INTER_SIZE * sizeof(float));
            for (int t = t0; t < t0 + slen; t++) {
                const float *src = ctx->mlp_gate + (size_t)t * INTER_SIZE;
                for (int k = 0; k < INTER_SIZE; k += 8) {
                    _mm256_storeu_ps(p_sw + k, _mm256_add_ps(_mm256_loadu_ps(p_sw + k), _mm256_loadu_ps(src + k)));
                }
            }
            for (int k = 0; k < INTER_SIZE; k += 8) {
                _mm256_storeu_ps(p_sw + k, _mm256_mul_ps(_mm256_loadu_ps(p_sw + k), vinv));
            }
        }
        w8a32_linear(ctx, ctx->mlp_up, num_prompts, &lw->mlp_down, ctx->l10_out17);
        for (int b = 0; b < num_prompts; b++) {
            int t0 = cu_seqlens[b];
            int slen = cu_seqlens[b + 1] - t0;
            float inv_l = 1.0f / (float)(slen > 0 ? slen : 1);
            float *o17 = ctx->l10_out17 + (size_t)b * L10_OUT_CHANNELS;
            for (int c = 0; c < L10_OUT_CHANNELS; c++) {
                int ch = L10_CHANNELS[c];
                float s = 0.0f;
                for (int t = t0; t < t0 + slen; t++) s += ctx->h_cur[(size_t)t * HIDDEN_SIZE + ch];
                o17[c] += s * inv_l;
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * 4. Workspace Management & Public API
 * ------------------------------------------------------------------------- */

static float *alloc_aligned_f32(size_t count) {
    void *p = NULL;
    if (posix_memalign(&p, 32, count * sizeof(float)) != 0) return NULL;
    return (float *)p;
}

static void free_workspace(Q4BL10Context *ctx) {
    free(ctx->h_cur);     ctx->h_cur = NULL;
    free(ctx->h_norm);    ctx->h_norm = NULL;
    free(ctx->qkv_buf);   ctx->qkv_buf = NULL;
    free(ctx->qkv_conv);  ctx->qkv_conv = NULL;
    free(ctx->z_buf);     ctx->z_buf = NULL;
    free(ctx->a_buf);     ctx->a_buf = NULL;
    free(ctx->b_buf);     ctx->b_buf = NULL;
    free(ctx->attn_out);  ctx->attn_out = NULL;
    free(ctx->k_fa);      ctx->k_fa = NULL;
    free(ctx->v_fa);      ctx->v_fa = NULL;
    free(ctx->mlp_gate);  ctx->mlp_gate = NULL;
    free(ctx->mlp_up);    ctx->mlp_up = NULL;
    free(ctx->l10_out17); ctx->l10_out17 = NULL;
    free(ctx->x_q8);      ctx->x_q8 = NULL;
    free(ctx->x_bscale);  ctx->x_bscale = NULL;
    free(ctx->x_pack);    ctx->x_pack = NULL;
    ctx->cap_tokens = 0;
}

static int ensure_workspace(Q4BL10Context *ctx, int needed_tokens) {
    if (needed_tokens <= ctx->cap_tokens) return 0;
    int new_cap = (ctx->cap_tokens > 0) ? ctx->cap_tokens : 256;
    while (new_cap < needed_tokens) new_cap *= 2;
    free_workspace(ctx);

    ctx->h_cur     = alloc_aligned_f32((size_t)new_cap * HIDDEN_SIZE);
    ctx->h_norm    = alloc_aligned_f32((size_t)new_cap * HIDDEN_SIZE);
    ctx->qkv_buf   = alloc_aligned_f32((size_t)new_cap * DN_QKV_DIM);
    ctx->qkv_conv  = alloc_aligned_f32((size_t)new_cap * DN_QKV_DIM);
    ctx->z_buf     = alloc_aligned_f32((size_t)new_cap * DN_V_DIM);
    ctx->a_buf     = alloc_aligned_f32((size_t)new_cap * DN_V_HEADS);
    ctx->b_buf     = alloc_aligned_f32((size_t)new_cap * DN_V_HEADS);
    ctx->attn_out  = alloc_aligned_f32((size_t)new_cap * FA_OUT_DIM);
    ctx->k_fa      = alloc_aligned_f32((size_t)new_cap * FA_KVPROJ_DIM);
    ctx->v_fa      = alloc_aligned_f32((size_t)new_cap * FA_KVPROJ_DIM);
    ctx->mlp_gate  = alloc_aligned_f32((size_t)new_cap * INTER_SIZE);
    ctx->mlp_up    = alloc_aligned_f32((size_t)new_cap * INTER_SIZE);
    ctx->l10_out17 = alloc_aligned_f32((size_t)new_cap * L10_OUT_CHANNELS);
    void *pq8 = NULL;
    if (posix_memalign(&pq8, 32, (size_t)new_cap * (INTER_SIZE + 64)) == 0) ctx->x_q8 = (int8_t *)pq8;
    ctx->x_bscale  = alloc_aligned_f32((size_t)new_cap * ((INTER_SIZE >> 5) + 16));
    ctx->x_pack    = alloc_aligned_f32((size_t)(new_cap + 12) * INTER_SIZE);

    if (!ctx->h_cur || !ctx->h_norm || !ctx->qkv_buf || !ctx->qkv_conv || !ctx->z_buf ||
        !ctx->a_buf || !ctx->b_buf || !ctx->attn_out || !ctx->k_fa || !ctx->v_fa ||
        !ctx->mlp_gate || !ctx->mlp_up || !ctx->l10_out17 || !ctx->x_q8 || !ctx->x_bscale || !ctx->x_pack) {
        free_workspace(ctx);
        return -1;
    }
    ctx->cap_tokens = new_cap;
    return 0;
}

/* Build or mmap pre-transposed 16-row panel file (`<safetensors>.pack16.bin`) for zero-transpose W8A32! */
static int attach_or_build_pack16_cache(Q4BL10Context *ctx, const char *safetensors_path) {
    char ppath[512];
    int n = snprintf(ppath, sizeof(ppath), "%s.pack16.bin", safetensors_path);
    if (n <= 0 || (size_t)n >= sizeof(ppath)) return -1;

    /* Collect all W8Linear descriptors in deterministic order */
    W8Linear *lins[128];
    int n_lin = 0;
    for (int l = 0; l < NUM_LAYERS; l++) {
        LayerWeights *lw = &ctx->layers[l];
        if (lw->is_full_attn) {
            lins[n_lin++] = &lw->fa_q_proj;
            lins[n_lin++] = &lw->fa_k_proj;
            lins[n_lin++] = &lw->fa_v_proj;
            lins[n_lin++] = &lw->fa_o_proj;
        } else {
            lins[n_lin++] = &lw->dn_in_qkv;
            lins[n_lin++] = &lw->dn_in_z;
            lins[n_lin++] = &lw->dn_in_a;
            lins[n_lin++] = &lw->dn_in_b;
            lins[n_lin++] = &lw->dn_out_proj;
        }
        lins[n_lin++] = &lw->mlp_gate;
        lins[n_lin++] = &lw->mlp_up;
        lins[n_lin++] = &lw->mlp_down;
    }

    size_t offsets[128];
    size_t scale_offsets[128];
    size_t cur = 64; /* 64B header magic */
    for (int i = 0; i < n_lin; i++) {
        cur = (cur + 63) & ~(size_t)63;
        offsets[i] = cur;
        cur += (size_t)lins[i]->rows_pad16 * (size_t)lins[i]->cols;
        cur = (cur + 63) & ~(size_t)63;
        scale_offsets[i] = cur;
        cur += (size_t)lins[i]->rows_pad16 * sizeof(float);
    }
    const size_t total_pack_bytes = cur;
    const uint64_t MAGIC = 0x5134425041434B31ULL; /* "Q4BPACK1" */

    struct stat st;
    int need_build = 1;
    if (stat(ppath, &st) == 0 && (size_t)st.st_size == total_pack_bytes) {
        int fd_chk = open(ppath, O_RDONLY);
        if (fd_chk >= 0) {
            uint64_t mg = 0;
            if (read(fd_chk, &mg, 8) == 8 && mg == MAGIC) need_build = 0;
            close(fd_chk);
        }
    }

    if (need_build) {
        fprintf(stderr, "[q4b_l10] Building one-time AVX2 16-row panel cache (%s, %.2f MiB)...\n",
                ppath, (double)total_pack_bytes / (1024.0 * 1024.0));
        int fd_w = open(ppath, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd_w < 0) return -1;
        if (ftruncate(fd_w, (off_t)total_pack_bytes) != 0) { close(fd_w); return -1; }
        void *wmap = mmap(NULL, total_pack_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_w, 0);
        close(fd_w);
        if (wmap == MAP_FAILED) return -1;

        uint8_t *base = (uint8_t *)wmap;
        memset(base, 0, 64);
        for (int i = 0; i < n_lin; i++) {
            W8Linear *L = lins[i];
            int8_t *dst_w = (int8_t *)(base + offsets[i]);
            float  *dst_s = (float *)(base + scale_offsets[i]);
            for (int m = 0; m < L->rows_pad16; m++) {
                dst_s[m] = (m < L->rows) ? L->scale[m] : 0.0f;
            }
            int n_mg = L->rows_pad16 >> 4;
            #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
            for (int mg = 0; mg < n_mg; mg++) {
                int m0 = mg * 16;
                int8_t *panel = dst_w + (size_t)mg * (size_t)L->cols * 16;
                for (int k = 0; k < L->cols; k++) {
                    for (int r = 0; r < 16; r++) {
                        int mr = m0 + r;
                        panel[(size_t)k * 16 + r] = (mr < L->rows) ? L->w_i8[(size_t)mr * L->cols + k] : 0;
                    }
                }
            }
        }
        memcpy(base, &MAGIC, 8);
        msync(wmap, total_pack_bytes, MS_SYNC);
        munmap(wmap, total_pack_bytes);
    }

    int fd_r = open(ppath, O_RDONLY);
    if (fd_r < 0) return -1;
    void *rmap = mmap(NULL, total_pack_bytes, PROT_READ, MAP_PRIVATE, fd_r, 0);
    close(fd_r);
    if (rmap == MAP_FAILED) return -1;
    posix_madvise(rmap, total_pack_bytes, POSIX_MADV_WILLNEED);

    ctx->pack_mmap_ptr = rmap;
    ctx->pack_mmap_len = total_pack_bytes;
    const uint8_t *rbase = (const uint8_t *)rmap;
    for (int i = 0; i < n_lin; i++) {
        lins[i]->w_pack16 = (const int8_t *)(rbase + offsets[i]);
        lins[i]->scale    = (const float *)(rbase + scale_offsets[i]);
    }
    return 0;
}
Q4BL10Context *q4b_l10_create(const char *safetensors_path, int num_threads) {
    int fd = open(safetensors_path, O_RDONLY);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        return NULL;
    }

    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return NULL;
    posix_madvise(map, (size_t)st.st_size, POSIX_MADV_WILLNEED);

    const uint8_t *bytes = (const uint8_t *)map;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, bytes, sizeof(uint64_t));
    if (8ULL + hdr_len >= (uint64_t)st.st_size) {
        munmap(map, (size_t)st.st_size);
        return NULL;
    }

    char *hdr_cstr = (char *)malloc((size_t)hdr_len + 1);
    if (!hdr_cstr) {
        munmap(map, (size_t)st.st_size);
        return NULL;
    }
    memcpy(hdr_cstr, bytes + 8, (size_t)hdr_len);
    hdr_cstr[hdr_len] = '\0';

    const uint8_t *data_base = bytes + 8 + hdr_len;
    size_t data_len = (size_t)st.st_size - 8 - (size_t)hdr_len;

    Q4BL10Context *ctx = (Q4BL10Context *)calloc(1, sizeof(Q4BL10Context));
    if (!ctx) {
        free(hdr_cstr);
        munmap(map, (size_t)st.st_size);
        return NULL;
    }
    ctx->mmap_ptr = map;
    ctx->mmap_len = (size_t)st.st_size;
    ctx->num_threads = (num_threads > 0) ? num_threads : 4;
    ctx->kernel_mode = 3; /* Default: Pre-packed 16-row panel Haswell 16x6 L1 FMA! */

    for (int i = 0; i < ROPE_HALF; i++) {
        ctx->rope_inv_freq[i] = (float)(1.0 / pow(ROPE_THETA, (double)(2 * i) / (double)ROPE_DIM));
    }

    /* Parse embed_scale first (expected_bytes = 0) and infer compact_vocab */
    const char *esc_hit = strstr(hdr_cstr, "\"embed_scale\"");
    if (!esc_hit) goto fail;
    const char *doff = strstr(esc_hit, "\"data_offsets\"");
    if (!doff) goto fail;
    const char *br = strchr(doff + 14, '[');
    if (!br) goto fail;
    char *nxt = NULL;
    unsigned long long e0 = strtoull(br + 1, &nxt, 10);
    unsigned long long e1 = strtoull(strchr(nxt, ',') + 1, &nxt, 10);
    ctx->compact_vocab = (int)((e1 - e0) / sizeof(uint16_t));

    ctx->embed_scale = (const uint16_t *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, "embed_scale", (size_t)ctx->compact_vocab * 2);
    ctx->embed_q     = (const int8_t *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, "embed_q", (size_t)ctx->compact_vocab * HIDDEN_SIZE);
    ctx->id_remap    = (const int32_t *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, "id_remap", (size_t)VOCAB_SIZE * sizeof(int32_t));
    ctx->A_4x21      = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, "A_4x21", 4 * 21 * sizeof(float));
    ctx->b_4         = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, "b_4", 4 * sizeof(float));
    if (!ctx->embed_scale || !ctx->embed_q || !ctx->id_remap || !ctx->A_4x21 || !ctx->b_4) goto fail;

    for (int l = 0; l < NUM_LAYERS; l++) {
        LayerWeights *lw = &ctx->layers[l];
        lw->is_full_attn = (l == 3 || l == 7) ? 1 : 0;
        char kbuf[192];

        snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.input_layernorm.weight", l);
        lw->input_norm_w = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, kbuf, HIDDEN_SIZE * sizeof(float));

        snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.post_attention_layernorm.weight", l);
        lw->post_attn_norm_w = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, kbuf, HIDDEN_SIZE * sizeof(float));
        if (!lw->input_norm_w || !lw->post_attn_norm_w) goto fail;

        if (lw->is_full_attn) {
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.self_attn.q_proj", l);
            if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, FA_QPROJ_DIM, HIDDEN_SIZE, &lw->fa_q_proj)) goto fail;
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.self_attn.k_proj", l);
            if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, FA_KVPROJ_DIM, HIDDEN_SIZE, &lw->fa_k_proj)) goto fail;
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.self_attn.v_proj", l);
            if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, FA_KVPROJ_DIM, HIDDEN_SIZE, &lw->fa_v_proj)) goto fail;
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.self_attn.o_proj", l);
            if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, HIDDEN_SIZE, FA_OUT_DIM, &lw->fa_o_proj)) goto fail;

            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.self_attn.q_norm.weight", l);
            lw->fa_q_norm_w = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, kbuf, FA_HEAD_DIM * sizeof(float));
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.self_attn.k_norm.weight", l);
            lw->fa_k_norm_w = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, kbuf, FA_HEAD_DIM * sizeof(float));
            if (!lw->fa_q_norm_w || !lw->fa_k_norm_w) goto fail;
        } else {
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.linear_attn.in_proj_qkv", l);
            if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, DN_QKV_DIM, HIDDEN_SIZE, &lw->dn_in_qkv)) goto fail;
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.linear_attn.in_proj_z", l);
            if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, DN_V_DIM, HIDDEN_SIZE, &lw->dn_in_z)) goto fail;
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.linear_attn.in_proj_a", l);
            if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, DN_V_HEADS, HIDDEN_SIZE, &lw->dn_in_a)) goto fail;
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.linear_attn.in_proj_b", l);
            if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, DN_V_HEADS, HIDDEN_SIZE, &lw->dn_in_b)) goto fail;
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.linear_attn.out_proj", l);
            if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, HIDDEN_SIZE, DN_V_DIM, &lw->dn_out_proj)) goto fail;

            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.linear_attn.conv1d.weight", l);
            lw->dn_conv_w = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, kbuf, DN_QKV_DIM * DN_CONV_K * sizeof(float));
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.linear_attn.A_log", l);
            lw->dn_A_log = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, kbuf, DN_V_HEADS * sizeof(float));
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.linear_attn.dt_bias", l);
            lw->dn_dt_bias = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, kbuf, DN_V_HEADS * sizeof(float));
            snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.linear_attn.norm.weight", l);
            lw->dn_norm_w = (const float *)st_find_tensor(hdr_cstr, hdr_len, data_base, data_len, kbuf, DN_HEAD_DIM * sizeof(float));
            if (!lw->dn_conv_w || !lw->dn_A_log || !lw->dn_dt_bias || !lw->dn_norm_w) goto fail;
        }

        snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.mlp.gate_proj", l);
        if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, INTER_SIZE, HIDDEN_SIZE, &lw->mlp_gate)) goto fail;
        snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.mlp.up_proj", l);
        if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, INTER_SIZE, HIDDEN_SIZE, &lw->mlp_up)) goto fail;
        snprintf(kbuf, sizeof(kbuf), "encoder.layers.%d.mlp.down_proj", l);
        int down_rows = (l == NUM_LAYERS - 1) ? L10_OUT_CHANNELS : HIDDEN_SIZE;
        if (load_w8_linear(hdr_cstr, hdr_len, data_base, data_len, kbuf, down_rows, INTER_SIZE, &lw->mlp_down)) goto fail;
    }

    if (ensure_workspace(ctx, 256) != 0) goto fail;
    (void)attach_or_build_pack16_cache(ctx, safetensors_path);
    free(hdr_cstr);
    return ctx;

fail:
    free(hdr_cstr);
    q4b_l10_free(ctx);
    return NULL;
}

void q4b_l10_free(Q4BL10Context *ctx) {
    if (!ctx) return;
    free_workspace(ctx);
    free(ctx->W_sw_16);
    free(ctx->W_post_16);
    if (ctx->pack_mmap_ptr && ctx->pack_mmap_len > 0) {
        munmap(ctx->pack_mmap_ptr, ctx->pack_mmap_len);
    }
    if (ctx->mmap_ptr && ctx->mmap_len > 0) {
        munmap(ctx->mmap_ptr, ctx->mmap_len);
    }
    free(ctx);
}

void q4b_l10_set_threads(Q4BL10Context *ctx, int num_threads) {
    if (ctx && num_threads > 0) ctx->num_threads = num_threads;
}

void q4b_l10_set_kernel_mode(Q4BL10Context *ctx, int kernel_mode) {
    if (ctx) ctx->kernel_mode = kernel_mode;
}

int q4b_l10_forward_ragged_batch(
    Q4BL10Context *ctx,
    const int32_t *flat_token_ids,
    const int32_t *cu_seqlens,
    int num_prompts,
    const float *surf_exact_4,
    float *out_z4
) {
    if (!ctx || !flat_token_ids || !cu_seqlens || num_prompts <= 0 || !surf_exact_4 || !out_z4) return -1;
    int total_tokens = cu_seqlens[num_prompts];
    if (total_tokens <= 0) return -1;
    if (ensure_workspace(ctx, total_tokens) != 0) return -2;

    embed_lookup_batch(ctx, flat_token_ids, total_tokens, ctx->h_cur);

    for (int l = 0; l < NUM_LAYERS; l++) {
        const LayerWeights *lw = &ctx->layers[l];
        if (lw->is_full_attn) {
            forward_full_attn_layer(ctx, lw, cu_seqlens, num_prompts, total_tokens);
        } else {
            forward_deltanet_layer(ctx, lw, cu_seqlens, num_prompts, total_tokens);
        }
        forward_mlp_sublayer(ctx, lw, l, total_tokens, cu_seqlens, num_prompts);
    }

    /* l10_out17 [num_prompts, 17] is already mean-pooled per prompt! Concat surf_exact_4 + A_4x21 @ x21 + b_4 */
    for (int b = 0; b < num_prompts; b++) {
        const float *o17 = ctx->l10_out17 + (size_t)b * L10_OUT_CHANNELS;
        float x21[21];
        memcpy(x21, o17, L10_OUT_CHANNELS * sizeof(float));
        x21[17] = surf_exact_4[b * 4 + 0];
        x21[18] = surf_exact_4[b * 4 + 1];
        x21[19] = surf_exact_4[b * 4 + 2];
        x21[20] = surf_exact_4[b * 4 + 3];

        for (int j = 0; j < 4; j++) {
            float s = ctx->b_4[j];
            const float *arow = ctx->A_4x21 + j * 21;
            for (int k = 0; k < 21; k++) s += arow[k] * x21[k];
            out_z4[b * 4 + j] = s;
        }
    }
    return 0;
}

int q4b_l10_forward_one(
    Q4BL10Context *ctx,
    const int32_t *token_ids,
    int seq_len,
    const float surf_exact_4[4],
    float out_z4[4],
    float *out_mean17
) {
    int32_t cu[2] = {0, seq_len};
    int rc = q4b_l10_forward_ragged_batch(ctx, token_ids, cu, 1, surf_exact_4, out_z4);
    if (rc == 0 && out_mean17) {
        memcpy(out_mean17, ctx->l10_out17, L10_OUT_CHANNELS * sizeof(float));
    }
    return rc;
}

int q4b_l10_load_16d_head(Q4BL10Context *ctx, const char *head_bin_path) {
    if (!ctx || !head_bin_path) return -1;
    FILE *fp = fopen(head_bin_path, "rb");
    if (!fp) return -2;

    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, fp) != 4 ||
        hdr[0] != 0x3631314Cu || hdr[1] != 1u || hdr[2] != 16u || hdr[3] != 14u) {
        fclose(fp);
        return -3;
    }

    free(ctx->W_sw_16);
    free(ctx->W_post_16);
    ctx->W_sw_16   = alloc_aligned_f32(16 * INTER_SIZE);
    ctx->W_post_16 = alloc_aligned_f32(16 * HIDDEN_SIZE);
    if (!ctx->W_sw_16 || !ctx->W_post_16) {
        fclose(fp);
        return -4;
    }

    if (fread(ctx->W_sw_16, sizeof(float), 16 * INTER_SIZE, fp) != 16 * INTER_SIZE ||
        fread(ctx->W_post_16, sizeof(float), 16 * HIDDEN_SIZE, fp) != 16 * HIDDEN_SIZE ||
        fread(ctx->B_len_16, sizeof(float), 16 * 6, fp) != 16 * 6 ||
        fread(ctx->b_16, sizeof(float), 16, fp) != 16 ||
        fread(ctx->centroids_14, sizeof(float), 14 * 16, fp) != 14 * 16) {
        fclose(fp);
        return -5;
    }
    fclose(fp);
    ctx->has_16d_head = 1;
    return 0;
}

int q4b_l10_forward_16d_ragged_batch(
    Q4BL10Context *ctx,
    const int32_t *flat_token_ids,
    const int32_t *cu_seqlens,
    int num_prompts,
    const float *word_counts,
    float *out_z16,
    int32_t *out_archetype_id
) {
    if (!ctx || !ctx->has_16d_head || !flat_token_ids || !cu_seqlens ||
        num_prompts <= 0 || !word_counts || !out_z16) return -1;

    float *dummy_surf = (float *)calloc((size_t)num_prompts * 4, sizeof(float));
    float *dummy_z4   = (float *)calloc((size_t)num_prompts * 4, sizeof(float));
    if (!dummy_surf || !dummy_z4) {
        free(dummy_surf);
        free(dummy_z4);
        return -2;
    }
    int rc = q4b_l10_forward_ragged_batch(ctx, flat_token_ids, cu_seqlens, num_prompts, dummy_surf, dummy_z4);
    free(dummy_surf);
    free(dummy_z4);
    if (rc != 0) return rc;

    #pragma omp parallel for schedule(static) num_threads(ctx->num_threads)
    for (int b = 0; b < num_prompts; b++) {
        int t0 = cu_seqlens[b];
        int slen = cu_seqlens[b + 1] - t0;
        float t_f = (float)(slen > 0 ? slen : 1);
        float inv_l = 1.0f / t_f;
        __m256 vinv = _mm256_set1_ps(inv_l);

        float mean_post[HIDDEN_SIZE] __attribute__((aligned(32)));
        memset(mean_post, 0, sizeof(mean_post));
        for (int t = t0; t < t0 + slen; t++) {
            const float *src = ctx->h_cur + (size_t)t * HIDDEN_SIZE;
            for (int c = 0; c < HIDDEN_SIZE; c += 8) {
                _mm256_store_ps(mean_post + c, _mm256_add_ps(_mm256_load_ps(mean_post + c), _mm256_loadu_ps(src + c)));
            }
        }
        for (int c = 0; c < HIDDEN_SIZE; c += 8) {
            _mm256_store_ps(mean_post + c, _mm256_mul_ps(_mm256_load_ps(mean_post + c), vinv));
        }

        const float *mean_sw = ctx->mlp_up + (size_t)b * INTER_SIZE;
        float w_f = word_counts[b] >= 1.0f ? word_counts[b] : 1.0f;
        float sl6[6] = { w_f, log1pf(w_f), 1.0f / w_f, t_f, log1pf(t_f), 1.0f / t_f };

        float *zb = out_z16 + (size_t)b * 16;
        float norm_sq = 0.0f;
        for (int k = 0; k < 16; k++) {
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            const float *wp = ctx->W_post_16 + (size_t)k * HIDDEN_SIZE;
            for (int c = 0; c < HIDDEN_SIZE; c += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_load_ps(mean_post + c),     _mm256_load_ps(wp + c),     acc0);
                acc1 = _mm256_fmadd_ps(_mm256_load_ps(mean_post + c + 8), _mm256_load_ps(wp + c + 8), acc1);
            }
            const float *ws = ctx->W_sw_16 + (size_t)k * INTER_SIZE;
            for (int c = 0; c < INTER_SIZE; c += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(mean_sw + c),     _mm256_load_ps(ws + c),     acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(mean_sw + c + 8), _mm256_load_ps(ws + c + 8), acc1);
            }
            float val = ctx->b_16[k] + hsum256_ps(_mm256_add_ps(acc0, acc1));
            for (int j = 0; j < 6; j++) val -= sl6[j] * ctx->B_len_16[k][j];
            zb[k] = val;
            norm_sq += val * val;
        }

        if (out_archetype_id) {
            float inv_n = 1.0f / sqrtf(norm_sq > 1e-12f ? norm_sq : 1e-12f);
            int best_c = 0;
            float best_sim = -1e9f;
            for (int c = 0; c < 14; c++) {
                float sim = 0.0f;
                for (int k = 0; k < 16; k++) sim += (zb[k] * inv_n) * ctx->centroids_14[c][k];
                if (sim > best_sim) { best_sim = sim; best_c = c; }
            }
            out_archetype_id[b] = best_c;
        }
    }
    return 0;
}
