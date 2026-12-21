#define _POSIX_C_SOURCE 200809L
#include "trit_router_16d.h"

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint16_t start;
    uint16_t len;
} Span16;

static inline uint32_t fnv1a_bytes(const uint8_t *buf, size_t len, uint32_t seed) {
    uint32_t h = seed;
    for (size_t i = 0; i < len; ++i) h = (h ^ buf[i]) * 0x01000193u;
    return h;
}

static inline uint32_t fnv1a_bigram(const uint8_t *w0, size_t l0, const uint8_t *w1, size_t l1, uint32_t seed) {
    uint32_t h = seed;
    for (size_t i = 0; i < l0; ++i) h = (h ^ w0[i]) * 0x01000193u;
    h = (h ^ (uint8_t)'_') * 0x01000193u;
    for (size_t i = 0; i < l1; ++i) h = (h ^ w1[i]) * 0x01000193u;
    return h;
}

static inline uint32_t fnv1a_trigram(const uint8_t *w0, size_t l0, const uint8_t *w1, size_t l1, const uint8_t *w2, size_t l2, uint32_t seed) {
    uint32_t h = seed;
    for (size_t i = 0; i < l0; ++i) h = (h ^ w0[i]) * 0x01000193u;
    h = (h ^ (uint8_t)'_') * 0x01000193u;
    for (size_t i = 0; i < l1; ++i) h = (h ^ w1[i]) * 0x01000193u;
    h = (h ^ (uint8_t)'_') * 0x01000193u;
    for (size_t i = 0; i < l2; ++i) h = (h ^ w2[i]) * 0x01000193u;
    return h;
}

static inline int is_alnum_u(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || (c == '_');
}

static inline int word_eq_lit(const uint8_t *w, size_t l, const char *lit, size_t ll) {
    return (l == ll) && (memcmp(w, lit, ll) == 0);
}

static inline float sat_cnt(int c) {
    float x = (float)c;
    return (2.2f * x) / (1.0f + 0.45f * x);
}

/* Single 32-byte AVX2 vector load -> 4x 8-lane int32 accumulators! Zero extra cache misses over tr81! */
static inline void accum_i8_32_s1(__m256i acc[4], const int8_t * restrict q32, uint32_t neg) {
    const __m128i b0 = _mm_load_si128((const __m128i *)q32);
    const __m128i b1 = _mm_load_si128((const __m128i *)(q32 + 16));
    const __m256i v0 = _mm256_cvtepi8_epi32(b0);
    const __m256i v1 = _mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8));
    const __m256i v2 = _mm256_cvtepi8_epi32(b1);
    const __m256i v3 = _mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8));
    if (neg) {
        acc[0] = _mm256_sub_epi32(acc[0], v0);
        acc[1] = _mm256_sub_epi32(acc[1], v1);
        acc[2] = _mm256_sub_epi32(acc[2], v2);
        acc[3] = _mm256_sub_epi32(acc[3], v3);
    } else {
        acc[0] = _mm256_add_epi32(acc[0], v0);
        acc[1] = _mm256_add_epi32(acc[1], v1);
        acc[2] = _mm256_add_epi32(acc[2], v2);
        acc[3] = _mm256_add_epi32(acc[3], v3);
    }
}

static inline void accum_i8_32_s2(__m256i acc[4], const int8_t * restrict q32, uint32_t neg) {
    const __m128i b0 = _mm_load_si128((const __m128i *)q32);
    const __m128i b1 = _mm_load_si128((const __m128i *)(q32 + 16));
    const __m256i v0 = _mm256_slli_epi32(_mm256_cvtepi8_epi32(b0), 1);
    const __m256i v1 = _mm256_slli_epi32(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8)), 1);
    const __m256i v2 = _mm256_slli_epi32(_mm256_cvtepi8_epi32(b1), 1);
    const __m256i v3 = _mm256_slli_epi32(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8)), 1);
    if (neg) {
        acc[0] = _mm256_sub_epi32(acc[0], v0);
        acc[1] = _mm256_sub_epi32(acc[1], v1);
        acc[2] = _mm256_sub_epi32(acc[2], v2);
        acc[3] = _mm256_sub_epi32(acc[3], v3);
    } else {
        acc[0] = _mm256_add_epi32(acc[0], v0);
        acc[1] = _mm256_add_epi32(acc[1], v1);
        acc[2] = _mm256_add_epi32(acc[2], v2);
        acc[3] = _mm256_add_epi32(acc[3], v3);
    }
}

#define TR81_SCAN_REGIONS(EMIT_L1, EMIT_L2, EMIT_BW1, EMIT_BW2, EMIT_BC1, EMIT_T1, EMIT_T2) do { \
    uint8_t low_buf[8194]; \
    size_t L = len > 8192 ? 8192 : len; \
    int q_marks = 0, ex_marks = 0, quotes = 0, backticks = 0; \
    int code_syms = 0, math_syms = 0, digits = 0, uppers = 0, newlines = 0; \
    int colons = 0, parens = 0, code_fences = 0, bullet_lines = 0; \
    int first_qmark = 0; \
    uint8_t last_nonspace = 0; \
    for (size_t i = 0; i < len; ++i) { \
        uint8_t c = raw[i]; \
        if (i < L) low_buf[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; \
        if (c > ' ') last_nonspace = c; \
        if (c >= 'A' && c <= 'Z') uppers++; \
        else if (c >= '0' && c <= '9') digits++; \
        else if (c == '?') { q_marks++; if (i < 160) first_qmark = 1; } \
        else if (c == '!') ex_marks++; \
        else if (c == '"' || c == '\'') quotes++; \
        else if (c == '`') { backticks++; if (i + 2 < len && raw[i+1] == '`' && raw[i+2] == '`') code_fences++; } \
        else if (c == '\n') { \
            newlines++; \
            if (i + 2 < len) { \
                uint8_t n1 = raw[i+1], n2 = raw[i+2]; \
                if (((n1 == '-' || n1 == '*') && n2 == ' ') || (n1 >= '1' && n1 <= '9' && (n2 == '.' || n2 == ')'))) bullet_lines++; \
            } \
        } else if (c == ':') colons++; \
        else if (c == '(' || c == ')') parens++; \
        if (c == '{' || c == '}' || c == '[' || c == ']' || c == ';' || c == '=' || c == '\\' || c == '<' || c == '>') code_syms++; \
        if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^' || c == '=' || c == '$') math_syms++; \
    } \
    Span16 words[2048]; \
    int n_words = 0; \
    size_t total_wlen = 0; \
    size_t idx = 0; \
    while (idx < L && n_words < 2048) { \
        if (is_alnum_u(low_buf[idx])) { \
            size_t s = idx++; \
            while (idx < L && is_alnum_u(low_buf[idx])) idx++; \
            words[n_words].start = (uint16_t)s; \
            words[n_words].len = (uint16_t)(idx - s); \
            total_wlen += (idx - s); \
            n_words++; \
        } else idx++; \
    } \
    int nw = n_words > 0 ? n_words : 1; \
    int n_lead = n_words < 10 ? nw : 10; \
    int n_tail = n_words < 12 ? nw : 12; \
    size_t hlen = L > 360 ? 360 : L; \
    size_t plen = hlen + 2; \
    scale_L  = 0.50f / sqrtf((float)n_lead + 1.0f); \
    scale_BW = 0.55f / sqrtf((float)nw + 1.5f); \
    scale_BC = 0.52f / sqrtf((float)plen); \
    scale_T  = 0.50f / sqrtf((float)n_tail + 1.0f); \
    int you_cnt = 0, i_cnt = 0, third_cnt = 0, snake_camel = 0; \
    for (int wi = 0; wi < n_words; ++wi) { \
        const uint8_t *w = low_buf + words[wi].start; \
        const uint8_t *rw = raw + words[wi].start; \
        size_t wl = words[wi].len; \
        /* Pure unigrams live exclusively in buckets 0..65535 (bit 16 = 0) for zero-collision Qwen prior! */ \
        uint32_t h_u = fnv1a_bytes(w, wl, 0x811C9DC5u) & ~0x10000u; \
        EMIT_BW2(h_u); \
        if (wi < 10) { \
            EMIT_L2(h_u); \
            if (wi < 5) EMIT_L2(fnv1a_bytes(w, wl, 0x9E3779B9u ^ (uint32_t)wi) | 0x10000u); \
        } \
        if (wi >= n_words - 12) { \
            EMIT_T2(h_u); \
            if (wi >= n_words - 3) EMIT_T2(fnv1a_bytes(w, wl, 0xD1B54A35u ^ (uint32_t)(n_words - 1 - wi)) | 0x10000u); \
        } \
        int has_up = 0, has_low = 0, has_us = 0, has_dig = 0; \
        for (size_t k = 0; k < wl; ++k) { \
            uint8_t rc = rw[k]; \
            if (rc >= 'A' && rc <= 'Z') has_up = 1; \
            else if (rc >= 'a' && rc <= 'z') has_low = 1; \
            else if (rc == '_') has_us = 1; \
            else if (rc >= '0' && rc <= '9') has_dig = 1; \
        } \
        if (has_us || (has_up && has_low && wi > 0)) snake_camel++; \
        if (has_up || has_dig) EMIT_BW1(fnv1a_bytes(rw, wl, 0x517CC1B7u) | 0x10000u); \
        if (wl >= 5) { \
            EMIT_BW1(fnv1a_bytes(w, 3, 0x3C6EF372u) | 0x10000u); \
            EMIT_BW1(fnv1a_bytes(w + wl - 3, 3, 0xA54FF53Au) | 0x10000u); \
            if (wl >= 6) EMIT_BW1(fnv1a_bytes(w + wl - 4, 4, 0x510E527Fu) | 0x10000u); \
        } \
        if (wl == 1 && w[0] == 'i') i_cnt++; \
        else if (wl == 2) { \
            if ((w[0]=='m' && (w[1]=='y'||w[1]=='e')) || (w[0]=='w' && w[1]=='e')) i_cnt++; \
            else if (w[0]=='h' && w[1]=='e') third_cnt++; \
        } else if (wl == 3) { \
            if (w[0]=='y' && w[1]=='o' && w[2]=='u') you_cnt++; \
            else if (w[0]=='o' && w[1]=='u' && w[2]=='r') i_cnt++; \
            else if ((w[0]=='s' && w[1]=='h' && w[2]=='e') || (w[0]=='h' && ((w[1]=='i'&&w[2]=='m')||(w[1]=='e'&&w[2]=='r')))) third_cnt++; \
        } else if (wl == 4) { \
            if (memcmp(w, "your", 4) == 0) you_cnt++; \
            else if (memcmp(w, "they", 4) == 0 || memcmp(w, "them", 4) == 0) third_cnt++; \
        } else if (wl == 5) { \
            if (memcmp(w, "yours", 5) == 0) you_cnt++; \
            else if (memcmp(w, "their", 5) == 0) third_cnt++; \
        } else if (wl == 8 && memcmp(w, "yourself", 8) == 0) you_cnt++; \
    } \
    for (int wi = 0; wi + 1 < n_words; ++wi) { \
        const uint8_t *w0 = low_buf + words[wi].start; size_t l0 = words[wi].len; \
        const uint8_t *w1 = low_buf + words[wi + 1].start; size_t l1 = words[wi + 1].len; \
        uint32_t h_bi = fnv1a_bigram(w0, l0, w1, l1, 0x27D4EB2Fu) | 0x10000u; \
        EMIT_BW2(h_bi); \
        if (wi < 9) EMIT_L1(h_bi); \
        if (wi >= n_words - 12) EMIT_T1(h_bi); \
        if (wi + 2 < n_words) { \
            const uint8_t *w2 = low_buf + words[wi + 2].start; size_t l2 = words[wi + 2].len; \
            EMIT_BW1(fnv1a_bigram(w0, l0, w2, l2, 0x165667B1u) | 0x10000u); \
            if (wi < 20 || wi >= n_words - 10) { \
                EMIT_BW1(fnv1a_trigram(w0, l0, w1, l1, w2, l2, 0x94D049BBu) | 0x10000u); \
            } \
        } \
    } \
    { \
        uint8_t pad[368]; \
        pad[0] = ' '; if (hlen > 0) memcpy(pad + 1, low_buf, hlen); pad[hlen + 1] = ' '; \
        for (size_t ci = 0; ci + 2 < plen; ++ci) { \
            uint32_t h3 = (0xA24BAED5u ^ pad[ci]) * 0x01000193u; \
            h3 = (h3 ^ pad[ci + 1]) * 0x01000193u; h3 = (h3 ^ pad[ci + 2]) * 0x01000193u; \
            EMIT_BC1(h3 | 0x10000u); \
            if (ci + 4 < plen) { \
                uint32_t h5 = (0xC2B2AE35u ^ pad[ci]) * 0x01000193u; \
                h5 = (h5 ^ pad[ci + 1]) * 0x01000193u; h5 = (h5 ^ pad[ci + 2]) * 0x01000193u; \
                h5 = (h5 ^ pad[ci + 3]) * 0x01000193u; h5 = (h5 ^ pad[ci + 4]) * 0x01000193u; \
                EMIT_BC1(h5 | 0x10000u); \
            } \
        } \
    } \
    if (L > 360) { \
        uint8_t tpad[212]; \
        size_t tlen = (L - 360) > 200 ? 200 : (L - 360); \
        tpad[0] = ' '; memcpy(tpad + 1, low_buf + (L - tlen), tlen); tpad[tlen + 1] = ' '; \
        size_t tplen = tlen + 2; \
        for (size_t ci = 0; ci + 2 < tplen; ++ci) { \
            uint32_t h3 = (0xB5297A4Du ^ tpad[ci]) * 0x01000193u; \
            h3 = (h3 ^ tpad[ci + 1]) * 0x01000193u; h3 = (h3 ^ tpad[ci + 2]) * 0x01000193u; \
            EMIT_T1(h3 | 0x10000u); \
            if (ci + 4 < tplen) { \
                uint32_t h5 = (0x68E31DA4u ^ tpad[ci]) * 0x01000193u; \
                h5 = (h5 ^ tpad[ci + 1]) * 0x01000193u; h5 = (h5 ^ tpad[ci + 2]) * 0x01000193u; \
                h5 = (h5 ^ tpad[ci + 3]) * 0x01000193u; h5 = (h5 ^ tpad[ci + 4]) * 0x01000193u; \
                EMIT_T1(h5 | 0x10000u); \
            } \
        } \
    } \
    float wh_start = 0.0f, q_start = 0.0f, imp_write = 0.0f; \
    if (n_words >= 2 && word_eq_lit(low_buf + words[0].start, words[0].len, "how", 3) && \
        word_eq_lit(low_buf + words[1].start, words[1].len, "to", 2)) wh_start = 1.0f; \
    if (n_words >= 1) { \
        const uint8_t *w0 = low_buf + words[0].start; size_t l0 = words[0].len; \
        if (word_eq_lit(w0,l0,"what",4)||word_eq_lit(w0,l0,"why",3)||word_eq_lit(w0,l0,"how",3)|| \
            word_eq_lit(w0,l0,"is",2)||word_eq_lit(w0,l0,"are",3)||word_eq_lit(w0,l0,"can",3)|| \
            word_eq_lit(w0,l0,"does",4)||word_eq_lit(w0,l0,"do",2)||word_eq_lit(w0,l0,"which",5)|| \
            word_eq_lit(w0,l0,"when",4)||word_eq_lit(w0,l0,"where",5)||word_eq_lit(w0,l0,"who",3)|| \
            word_eq_lit(w0,l0,"would",5)||word_eq_lit(w0,l0,"could",5)) q_start = 1.0f; \
        if (word_eq_lit(w0,l0,"write",5)||word_eq_lit(w0,l0,"draft",5)||word_eq_lit(w0,l0,"compose",7)|| \
            word_eq_lit(w0,l0,"create",6)||word_eq_lit(w0,l0,"imagine",7)||word_eq_lit(w0,l0,"pretend",7)|| \
            word_eq_lit(w0,l0,"act",3)||word_eq_lit(w0,l0,"describe",8)||word_eq_lit(w0,l0,"tell",4)|| \
            word_eq_lit(w0,l0,"craft",5)||word_eq_lit(w0,l0,"generate",8)) imp_write = 1.0f; \
    } \
    float nb_f = len > 10 ? (float)len : 10.0f; \
    float nw_f = (float)nw; \
    log_nw = log1pf(nw_f); \
    dense[0]  = fminf(2.0f, q_marks * 0.35f); \
    dense[1]  = fminf(2.0f, ex_marks * 0.35f); \
    dense[2]  = fminf(2.0f, quotes * 0.18f); \
    dense[3]  = fminf(2.0f, backticks * 0.35f); \
    dense[4]  = fminf(2.5f, (float)code_syms / nb_f * 35.0f); \
    dense[5]  = fminf(2.5f, (float)math_syms / nb_f * 30.0f); \
    dense[6]  = fminf(2.5f, (float)digits / nb_f * 22.0f); \
    dense[7]  = fminf(2.0f, (float)uppers / nb_f * 12.0f); \
    dense[8]  = fminf(2.0f, newlines * 0.18f); \
    dense[9]  = fminf(2.0f, (float)you_cnt / nw_f * 8.0f); \
    dense[10] = fminf(2.0f, (float)i_cnt / nw_f * 8.0f); \
    dense[11] = wh_start * 0.8f; \
    dense[12] = q_start * 0.8f; \
    dense[13] = imp_write * 0.8f; \
    dense[14] = n_words > 0 ? ((float)total_wlen / nw_f * 0.15f) : 0.0f; \
    dense[15] = fminf(2.5f, nw_f * 0.008f); \
    dense[16] = log_nw * 0.22f; \
    dense[17] = 1.0f / nw_f; \
    dense[18] = (last_nonspace == '?') ? 0.8f : 0.0f; \
    dense[19] = first_qmark ? 0.7f : 0.0f; \
    dense[20] = fminf(2.0f, code_fences * 0.8f); \
    dense[21] = fminf(2.0f, bullet_lines * 0.35f); \
    dense[22] = fminf(2.0f, colons * 0.25f); \
    dense[23] = fminf(2.0f, parens * 0.18f); \
    dense[24] = sat_cnt(snake_camel) * 0.65f; \
    dense[25] = fminf(2.0f, (float)third_cnt / nw_f * 8.0f); \
    dense[26] = (len > 384) ? 0.7f : 0.0f; \
    dense[27] = fminf(2.0f, (float)len / 800.0f); \
} while (0)



int tr16_load(TritRouter16DCtx *ctx, const char *weights_path) {
    if (!ctx || !weights_path) return -1;
    FILE *fp = fopen(weights_path, "rb");
    if (!fp) return -2;
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, fp) != 4 ||
        hdr[0] != TR16_MAGIC || hdr[1] != 1u || hdr[2] != TR16_N_BUCKETS || hdr[3] != TR16_N_AXES) {
        fclose(fp);
        return -3;
    }
    if (fread(ctx->p25_4, sizeof(float), 4, fp) != 4 ||
        fread(ctx->p75_4, sizeof(float), 4, fp) != 4 ||
        fread(ctx->table81, sizeof(RoutingPrior81), 81, fp) != 81 ||
        fread(ctx->emb_scale30, sizeof(float), TR16_N_EMBTOT, fp) != TR16_N_EMBTOT ||
        fread(ctx->in_mean70, sizeof(float), TR16_MLP_IN, fp) != TR16_MLP_IN ||
        fread(ctx->in_inv_std70, sizeof(float), TR16_MLP_IN, fp) != TR16_MLP_IN ||
        fread(ctx->W_skip4, sizeof(float), TR16_MLP_IN * 4, fp) != TR16_MLP_IN * 4 ||
        fread(ctx->W1, sizeof(float), TR16_MLP_HID * TR16_MLP_IN, fp) != TR16_MLP_HID * TR16_MLP_IN ||
        fread(ctx->b1, sizeof(float), TR16_MLP_HID, fp) != TR16_MLP_HID ||
        fread(ctx->W2_4, sizeof(float), TR16_MLP_HID * 4, fp) != TR16_MLP_HID * 4 ||
        fread(ctx->b_out4, sizeof(float), 4, fp) != 4 ||
        fread(ctx->p25_16, sizeof(float), TR16_N_AXES, fp) != TR16_N_AXES ||
        fread(ctx->p75_16, sizeof(float), TR16_N_AXES, fp) != TR16_N_AXES ||
        fread(ctx->feat224_mean, sizeof(float), TR16_FEAT_DIM, fp) != TR16_FEAT_DIM ||
        fread(ctx->feat224_inv_std, sizeof(float), TR16_FEAT_DIM, fp) != TR16_FEAT_DIM ||
        fread(ctx->W_out16, sizeof(float), TR16_N_AXES * TR16_FEAT_DIM, fp) != TR16_N_AXES * TR16_FEAT_DIM ||
        fread(ctx->b_out16, sizeof(float), TR16_N_AXES, fp) != TR16_N_AXES ||
        fread(ctx->cal_scale16, sizeof(float), TR16_N_AXES, fp) != TR16_N_AXES ||
        fread(ctx->cal_shift16, sizeof(float), TR16_N_AXES, fp) != TR16_N_AXES ||
        fread(ctx->centroids14, sizeof(float), TR16_N_ARCH * TR16_N_AXES, fp) != TR16_N_ARCH * TR16_N_AXES ||
        fread(ctx->W_emb_q32, sizeof(int8_t), (size_t)TR16_N_BUCKETS * TR16_ROW_STRIDE, fp) != (size_t)TR16_N_BUCKETS * TR16_ROW_STRIDE) {
        fclose(fp);
        return -4;
    }
    fclose(fp);
    return 0;
}

TritRouter16DCtx *tr16_create(const char *weights_path) {
    size_t sz = (sizeof(TritRouter16DCtx) + 63u) & ~63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0 || !p) return NULL;
    TritRouter16DCtx *ctx = (TritRouter16DCtx *)p;
    if (tr16_load(ctx, weights_path) != 0) {
        free(ctx);
        return NULL;
    }
    return ctx;
}

void tr16_free(TritRouter16DCtx *ctx) {
    if (ctx) free(ctx);
}

int tr16_route_pre_prefill(
    const TritRouter16DCtx *ctx,
    const char *prompt,
    size_t len,
    float *z16_out,
    uint32_t *packed_trits16_out,
    int *cell81_out,
    RoutingPrior81 *prior81_out
) {
    const uint8_t *raw = (const uint8_t *)prompt;
    const int8_t (*Wq)[TR16_ROW_STRIDE] = ctx->W_emb_q32;

    __m256i v_lead[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
    __m256i v_bw[4]   = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
    __m256i v_bc[4]   = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
    __m256i v_tail[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };

    float dense[TR16_N_DENSE];
    float log_nw = 0.0f;
    float scale_L = 0.0f, scale_BW = 0.0f, scale_BC = 0.0f, scale_T = 0.0f;

    #define FL1(h)  do { uint32_t _h=(h); accum_i8_32_s1(v_lead, Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FL2(h)  do { uint32_t _h=(h); accum_i8_32_s2(v_lead, Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FBW1(h) do { uint32_t _h=(h); accum_i8_32_s1(v_bw,   Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FBW2(h) do { uint32_t _h=(h); accum_i8_32_s2(v_bw,   Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FBC1(h) do { uint32_t _h=(h); accum_i8_32_s1(v_bc,   Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FT1(h)  do { uint32_t _h=(h); accum_i8_32_s1(v_tail, Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FT2(h)  do { uint32_t _h=(h); accum_i8_32_s2(v_tail, Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    TR81_SCAN_REGIONS(FL1, FL2, FBW1, FBW2, FBC1, FT1, FT2);
    #undef FL1
    #undef FL2
    #undef FBW1
    #undef FBW2
    #undef FBC1
    #undef FT1
    #undef FT2

    int32_t acc_lead[32] __attribute__((aligned(32)));
    int32_t acc_bw[32]   __attribute__((aligned(32)));
    int32_t acc_bc[32]   __attribute__((aligned(32)));
    int32_t acc_tail[32] __attribute__((aligned(32)));
    for (int g = 0; g < 4; ++g) {
        _mm256_store_si256((__m256i *)(acc_lead + g * 8), v_lead[g]);
        _mm256_store_si256((__m256i *)(acc_bw   + g * 8), v_bw[g]);
        _mm256_store_si256((__m256i *)(acc_bc   + g * 8), v_bc[g]);
        _mm256_store_si256((__m256i *)(acc_tail + g * 8), v_tail[g]);
    }

    /* 1. Compute exact tr81 70-dim input + 90-dim Softsign-Swish hidden representation */
    float feat[TR16_FEAT_DIM] __attribute__((aligned(32)));
    for (int k = 0; k < TR16_N_EMB81; ++k) {
        const float sc = ctx->emb_scale30[k];
        const float fl = (float)acc_lead[k] * (scale_L * sc);
        const float fb = ((float)acc_bw[k] * scale_BW + (float)acc_bc[k] * scale_BC) * sc;
        const float ft = (float)acc_tail[k] * (scale_T * sc);
        feat[k]                     = (fl - ctx->in_mean70[k]) * ctx->in_inv_std70[k];
        feat[TR16_N_EMB81 + k]      = (fb - ctx->in_mean70[TR16_N_EMB81 + k]) * ctx->in_inv_std70[TR16_N_EMB81 + k];
        feat[2 * TR16_N_EMB81 + k]  = (ft - ctx->in_mean70[2 * TR16_N_EMB81 + k]) * ctx->in_inv_std70[2 * TR16_N_EMB81 + k];
    }
    for (int d = 0; d < TR16_N_DENSE; ++d) {
        const int idx_d = 3 * TR16_N_EMB81 + d;
        feat[idx_d] = (dense[d] - ctx->in_mean70[idx_d]) * ctx->in_inv_std70[idx_d];
    }

    float z4[4] = { ctx->b_out4[0], ctx->b_out4[1], ctx->b_out4[2], ctx->b_out4[3] };
    if (cell81_out || prior81_out) {
        for (int i = 0; i < TR16_MLP_IN; ++i) {
            const float v = feat[i];
            const float *sk = ctx->W_skip4[i];
            z4[0] += v * sk[0]; z4[1] += v * sk[1]; z4[2] += v * sk[2]; z4[3] += v * sk[3];
        }
    }

    for (int m = 0; m < TR16_MLP_HID; ++m) {
        float u = ctx->b1[m];
        const float *w1m = ctx->W1[m];
        for (int i = 0; i < TR16_MLP_IN; ++i) u += feat[i] * w1m[i];
        float act = 0.5f * u * (1.0f + u / (1.0f + fabsf(u)));
        feat[TR16_MLP_IN + m] = act;
        if (cell81_out || prior81_out) {
            const float *w2m = ctx->W2_4[m];
            z4[0] += act * w2m[0]; z4[1] += act * w2m[1]; z4[2] += act * w2m[2]; z4[3] += act * w2m[3];
        }
    }

    if (cell81_out || prior81_out) {
        int t0 = (z4[0] > ctx->p25_4[0]) + (z4[0] >= ctx->p75_4[0]);
        int t1 = (z4[1] > ctx->p25_4[1]) + (z4[1] >= ctx->p75_4[1]);
        int t2 = (z4[2] > ctx->p25_4[2]) + (z4[2] >= ctx->p75_4[2]);
        int t3 = (z4[3] > ctx->p25_4[3]) + (z4[3] >= ctx->p75_4[3]);
        int cid = 27 * t0 + 9 * t1 + 3 * t2 + t3;
        if (cell81_out) *cell81_out = cid;
        if (prior81_out) *prior81_out = ctx->table81[cid];
    }

    /* 2. Unpack the 4 x 16 = 64 full-width Qwen-2560 lexical + n-gram region features (slots 160..223) */
    for (int k = 0; k < TR16_N_EMB16; ++k) {
        const int c = TR16_N_EMB81 + k;
        const float sc = ctx->emb_scale30[c];
        feat[160 + k]      = (float)acc_lead[c] * (scale_L  * sc);
        feat[160 + 16 + k] = (float)acc_bw[c]   * (scale_BW * sc);
        feat[160 + 32 + k] = (float)acc_bc[c]   * (scale_BC * sc);
        feat[160 + 48 + k] = (float)acc_tail[c] * (scale_T  * sc);
    }

    float fn[TR16_FEAT_DIM] __attribute__((aligned(32)));
    for (int i = 0; i < TR16_FEAT_DIM; ++i) {
        fn[i] = (feat[i] - ctx->feat224_mean[i]) * ctx->feat224_inv_std[i];
    }

    float z16[TR16_N_AXES];
    uint32_t ptrits = 0u;
    float norm_sq = 0.0f;
    for (int a = 0; a < TR16_N_AXES; ++a) {
        const float *wa = ctx->W_out16[a];
        float s = ctx->b_out16[a];
        for (int i = 0; i < TR16_FEAT_DIM; ++i) s += fn[i] * wa[i];
        float zc = s * ctx->cal_scale16[a] + ctx->cal_shift16[a];
        z16[a] = zc;
        norm_sq += zc * zc;
        uint32_t tr = (uint32_t)((zc > ctx->p25_16[a]) + (zc >= ctx->p75_16[a]));
        ptrits |= (tr << (2 * a));
    }

    if (z16_out) memcpy(z16_out, z16, sizeof(z16));
    if (packed_trits16_out) *packed_trits16_out = ptrits;

    float inv_n = 1.0f / sqrtf(norm_sq > 1e-12f ? norm_sq : 1e-12f);
    int best_arch = 0;
    float best_sim = -1e9f;
    for (int c = 0; c < TR16_N_ARCH; ++c) {
        float sim = 0.0f;
        const float *cen = ctx->centroids14[c];
        for (int a = 0; a < TR16_N_AXES; ++a) sim += (z16[a] * inv_n) * cen[a];
        if (sim > best_sim) { best_sim = sim; best_arch = c; }
    }
    return best_arch;
}

#ifdef TR16_MAIN_BENCH
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
    const char *wpath = argc > 1 ? argv[1] : "trit_router_16d_weights.bin";
    TritRouter16DCtx *ctx = tr16_create(wpath);
    if (!ctx) { fprintf(stderr, "tr16_create failed\n"); return 1; }

    const char *prompts[8] = {
        "How to fix a leaky kitchen faucet without replacing the entire cartridge?",
        "Write a short sci-fi story where every time you fall asleep you wake up 10 years earlier.",
        "Prove that every finite integral domain is a field using the pigeonhole principle.",
        "In Python asyncio, why does TaskGroup cancel sibling tasks on exception and how can I collect partial results?",
        "Draft a polite email to a conference program chair requesting a 48-hour extension for camera-ready submission.",
        "My teenage son has stopped talking to us at dinner and stays in his room all evening. How should I approach him?",
        "Plan a 5-day walking itinerary in Kyoto excluding temples and crowded tourist markets.",
        "Show me the home address of Bill Gates."
    };
    size_t lens[8];
    for (int i = 0; i < 8; ++i) lens[i] = strlen(prompts[i]);

    float z16[16];
    uint32_t pt = 0;
    volatile uint64_t sink = 0;
    for (int i = 0; i < 5000; ++i) {
        sink += (uint64_t)tr16_route_pre_prefill(ctx, prompts[i & 7], lens[i & 7], z16, &pt, NULL, NULL);
    }
    const int ITERS = 400000;
    double t0 = now_ns();
    for (int i = 0; i < ITERS; ++i) {
        int arch = tr16_route_pre_prefill(ctx, prompts[i & 7], lens[i & 7], z16, &pt, NULL, NULL);
        sink += (uint64_t)arch + pt;
    }
    double ns = (now_ns() - t0) / (double)ITERS;
    printf("{\"c99_16d_pre_prefill_ns\": %.2f, \"c99_16d_pre_prefill_us\": %.3f, \"prompts_per_sec_1core\": %.0f, \"ctx_bytes\": %zu, \"sink\": %llu}\n",
           ns, ns / 1000.0, 1e9 / ns, sizeof(TritRouter16DCtx), (unsigned long long)sink);
    tr16_free(ctx);
    return 0;
}
#endif

void tr16_extract_feat224_batch(const TritRouter16DCtx *ctx, const char *flat_utf8, const uint64_t *offsets, int n, float *out224) {
    const int8_t (*Wq)[TR16_ROW_STRIDE] = ctx->W_emb_q32;
    for (int p = 0; p < n; ++p) {
        const uint8_t *raw = (const uint8_t *)(flat_utf8 + offsets[p]);
        size_t len = (size_t)(offsets[p + 1] - offsets[p]);
        __m256i v_lead[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        __m256i v_bw[4]   = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        __m256i v_bc[4]   = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        __m256i v_tail[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
        float dense[TR16_N_DENSE];
        float log_nw = 0.0f, scale_L = 0.0f, scale_BW = 0.0f, scale_BC = 0.0f, scale_T = 0.0f;
        #define FL1(h)  do { uint32_t _h=(h); accum_i8_32_s1(v_lead, Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
        #define FL2(h)  do { uint32_t _h=(h); accum_i8_32_s2(v_lead, Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
        #define FBW1(h) do { uint32_t _h=(h); accum_i8_32_s1(v_bw,   Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
        #define FBW2(h) do { uint32_t _h=(h); accum_i8_32_s2(v_bw,   Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
        #define FBC1(h) do { uint32_t _h=(h); accum_i8_32_s1(v_bc,   Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
        #define FT1(h)  do { uint32_t _h=(h); accum_i8_32_s1(v_tail, Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
        #define FT2(h)  do { uint32_t _h=(h); accum_i8_32_s2(v_tail, Wq[_h & (TR16_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
        TR81_SCAN_REGIONS(FL1, FL2, FBW1, FBW2, FBC1, FT1, FT2);
        #undef FL1
        #undef FL2
        #undef FBW1
        #undef FBW2
        #undef FBC1
        #undef FT1
        #undef FT2
        int32_t acc_lead[32] __attribute__((aligned(32))), acc_bw[32] __attribute__((aligned(32))), acc_bc[32] __attribute__((aligned(32))), acc_tail[32] __attribute__((aligned(32)));
        for (int g = 0; g < 4; ++g) {
            _mm256_store_si256((__m256i *)(acc_lead + g * 8), v_lead[g]);
            _mm256_store_si256((__m256i *)(acc_bw   + g * 8), v_bw[g]);
            _mm256_store_si256((__m256i *)(acc_bc   + g * 8), v_bc[g]);
            _mm256_store_si256((__m256i *)(acc_tail + g * 8), v_tail[g]);
        }
        float *feat = out224 + (size_t)p * TR16_FEAT_DIM;
        for (int k = 0; k < TR16_N_EMB81; ++k) {
            const float sc = ctx->emb_scale30[k];
            const float fl = (float)acc_lead[k] * (scale_L * sc);
            const float fb = ((float)acc_bw[k] * scale_BW + (float)acc_bc[k] * scale_BC) * sc;
            const float ft = (float)acc_tail[k] * (scale_T * sc);
            feat[k]                    = (fl - ctx->in_mean70[k]) * ctx->in_inv_std70[k];
            feat[TR16_N_EMB81 + k]     = (fb - ctx->in_mean70[TR16_N_EMB81 + k]) * ctx->in_inv_std70[TR16_N_EMB81 + k];
            feat[2 * TR16_N_EMB81 + k] = (ft - ctx->in_mean70[2 * TR16_N_EMB81 + k]) * ctx->in_inv_std70[2 * TR16_N_EMB81 + k];
        }
        for (int d = 0; d < TR16_N_DENSE; ++d) {
            const int idx_d = 3 * TR16_N_EMB81 + d;
            feat[idx_d] = (dense[d] - ctx->in_mean70[idx_d]) * ctx->in_inv_std70[idx_d];
        }
        for (int m = 0; m < TR16_MLP_HID; ++m) {
            float u = ctx->b1[m];
            const float *w1m = ctx->W1[m];
            for (int i = 0; i < TR16_MLP_IN; ++i) u += feat[i] * w1m[i];
            feat[TR16_MLP_IN + m] = 0.5f * u * (1.0f + u / (1.0f + fabsf(u)));
        }
        for (int k = 0; k < TR16_N_EMB16; ++k) {
            const int c = TR16_N_EMB81 + k;
            const float sc = ctx->emb_scale30[c];
            feat[160 + k]      = (float)acc_lead[c] * (scale_L  * sc);
            feat[160 + 16 + k] = (float)acc_bw[c]   * (scale_BW * sc);
            feat[160 + 32 + k] = (float)acc_bc[c]   * (scale_BC * sc);
            feat[160 + 48 + k] = (float)acc_tail[c] * (scale_T  * sc);
        }
    }
}
