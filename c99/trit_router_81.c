#define _POSIX_C_SOURCE 200809L
#include "trit_router_81.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint32_t fnv1a_bytes(const uint8_t *buf, size_t len, uint32_t seed) {
    uint32_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h = (h ^ buf[i]) * 0x01000193u;
    }
    return h;
}

static inline uint32_t fnv1a_bigram(
    const uint8_t *w0, size_t l0,
    const uint8_t *w1, size_t l1,
    uint32_t seed
) {
    uint32_t h = seed;
    for (size_t i = 0; i < l0; ++i) h = (h ^ w0[i]) * 0x01000193u;
    h = (h ^ (uint8_t)'_') * 0x01000193u;
    for (size_t i = 0; i < l1; ++i) h = (h ^ w1[i]) * 0x01000193u;
    return h;
}

static inline uint32_t fnv1a_trigram(
    const uint8_t *w0, size_t l0,
    const uint8_t *w1, size_t l1,
    const uint8_t *w2, size_t l2,
    uint32_t seed
) {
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

static inline int quantize_4trits(const float z[4], const float p25[4], const float p75[4]) {
    const int t0 = (z[0] > p25[0]) + (z[0] >= p75[0]);
    const int t1 = (z[1] > p25[1]) + (z[1] >= p75[1]);
    const int t2 = (z[2] > p25[2]) + (z[2] >= p75[2]);
    const int t3 = (z[3] > p25[3]) + (z[3] >= p75[3]);
    return 27 * t0 + 9 * t1 + 3 * t2 + t3;
}

static inline void accum_i8_16_s1(int32_t * restrict dst, const int8_t * restrict q, uint32_t neg) {
    if (neg) {
        for (int k = 0; k < TR81_N_EMB; ++k) dst[k] -= (int32_t)q[k];
    } else {
        for (int k = 0; k < TR81_N_EMB; ++k) dst[k] += (int32_t)q[k];
    }
}

static inline void accum_i8_16_s2(int32_t * restrict dst, const int8_t * restrict q, uint32_t neg) {
    if (neg) {
        for (int k = 0; k < TR81_N_EMB; ++k) dst[k] -= ((int32_t)q[k] << 1);
    } else {
        for (int k = 0; k < TR81_N_EMB; ++k) dst[k] += ((int32_t)q[k] << 1);
    }
}

int tr81_load(TritRouter81Ctx *ctx, const char *weights_path) {
    if (!ctx || !weights_path) return -1;
    FILE *fp = fopen(weights_path, "rb");
    if (!fp) return -2;

    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, fp) != 4) { fclose(fp); return -3; }
    if (hdr[0] != TR81_MAGIC || hdr[1] != 3u || hdr[2] != TR81_N_BUCKETS || hdr[3] != TR81_N_EMB) {
        fclose(fp);
        return -4;
    }
    if (fread(ctx->l10_channels, sizeof(int32_t), 20, fp) != 20) { fclose(fp); return -5; }
    if (fread(ctx->p25, sizeof(float), 4, fp) != 4) { fclose(fp); return -6; }
    if (fread(ctx->p75, sizeof(float), 4, fp) != 4) { fclose(fp); return -7; }
    if (fread(ctx->b_exact, sizeof(float), 4, fp) != 4) { fclose(fp); return -8; }
    if (fread(ctx->A_exact, sizeof(float), 21 * 4, fp) != 21 * 4) { fclose(fp); return -9; }
    if (fread(ctx->table, sizeof(RoutingPrior81), TR81_N_CELLS, fp) != TR81_N_CELLS) {
        fclose(fp);
        return -10;
    }
    long pos = ftell(fp);
    long pad = (64 - (pos % 64)) % 64;
    if (pad && fseek(fp, pad, SEEK_CUR) != 0) { fclose(fp); return -11; }

    if (fread(ctx->emb_scale, sizeof(float), TR81_N_EMB, fp) != TR81_N_EMB) { fclose(fp); return -12; }
    if (fread(ctx->in_mean, sizeof(float), TR81_MLP_IN, fp) != TR81_MLP_IN) { fclose(fp); return -13; }
    if (fread(ctx->in_inv_std, sizeof(float), TR81_MLP_IN, fp) != TR81_MLP_IN) { fclose(fp); return -14; }
    if (fread(ctx->W_skip, sizeof(float), TR81_MLP_IN * 4, fp) != TR81_MLP_IN * 4) { fclose(fp); return -15; }
    if (fread(ctx->W1, sizeof(float), TR81_MLP_HID * TR81_MLP_IN, fp) != TR81_MLP_HID * TR81_MLP_IN) { fclose(fp); return -16; }
    if (fread(ctx->b1, sizeof(float), TR81_MLP_HID, fp) != TR81_MLP_HID) { fclose(fp); return -17; }
    if (fread(ctx->W2, sizeof(float), TR81_MLP_HID * 4, fp) != TR81_MLP_HID * 4) { fclose(fp); return -18; }
    if (fread(ctx->b_out, sizeof(float), 4, fp) != 4) { fclose(fp); return -19; }

    pos = ftell(fp);
    pad = (64 - (pos % 64)) % 64;
    if (pad && fseek(fp, pad, SEEK_CUR) != 0) { fclose(fp); return -20; }

    if (fread(ctx->W_emb_q, sizeof(int8_t), (size_t)TR81_N_BUCKETS * TR81_N_EMB, fp) != (size_t)TR81_N_BUCKETS * TR81_N_EMB) {
        fclose(fp);
        return -21;
    }
    fclose(fp);
    return 0;
}

TritRouter81Ctx *tr81_create(const char *weights_path) {
    size_t sz = (sizeof(TritRouter81Ctx) + 63u) & ~63u;
    TritRouter81Ctx *ctx = (TritRouter81Ctx *)aligned_alloc(64, sz);
    if (!ctx) return NULL;
    if (tr81_load(ctx, weights_path) != 0) {
        free(ctx);
        return NULL;
    }
    return ctx;
}

void tr81_free(TritRouter81Ctx *ctx) {
    if (ctx) free(ctx);
}

int tr81_route_exact_21(
    const TritRouter81Ctx *ctx,
    const float *x_21,
    float *z4_out,
    RoutingPrior81 *prior_out
) {
    float z[4] = { ctx->b_exact[0], ctx->b_exact[1], ctx->b_exact[2], ctx->b_exact[3] };
    for (int i = 0; i < 21; ++i) {
        const float xi = x_21[i];
        const float *row = ctx->A_exact[i];
        z[0] += xi * row[0];
        z[1] += xi * row[1];
        z[2] += xi * row[2];
        z[3] += xi * row[3];
    }
    int cid = quantize_4trits(z, ctx->p25, ctx->p75);
    if (z4_out) {
        z4_out[0] = z[0]; z4_out[1] = z[1]; z4_out[2] = z[2]; z4_out[3] = z[3];
    }
    if (prior_out) {
        *prior_out = ctx->table[cid];
    }
    return cid;
}

int tr81_route_from_h10(
    const TritRouter81Ctx *ctx,
    const float *mean_h10_2560,
    float rp_count,
    float word_len,
    float *z4_out,
    RoutingPrior81 *prior_out
) {
    float w = word_len < 1.0f ? 1.0f : word_len;
    float x[21];
    for (int i = 0; i < 17; ++i) {
        x[i] = mean_h10_2560[ctx->l10_channels[i]];
    }
    x[17] = rp_count;
    x[18] = w;
    x[19] = log1pf(w);
    x[20] = 1.0f / w;
    return tr81_route_exact_21(ctx, x, z4_out, prior_out);
}

typedef struct {
    uint16_t start;
    uint16_t len;
} Span16;

static inline void ht_collect(
    uint16_t *slot_map,
    uint32_t mask_slots,
    int32_t *uniq_bkt,
    float *uniq_val,
    int *n_uniq,
    int max_uniq,
    uint32_t h,
    float weight
) {
    const uint32_t bkt = h & (TR81_N_BUCKETS - 1u);
    const float sgn_w = ((h >> 17) & 1u) ? -weight : weight;
    uint32_t s = (bkt * 0x9E3779B9u) & mask_slots;
    for (;;) {
        uint16_t entry = slot_map[s];
        if (entry == 0) {
            int u = *n_uniq;
            if (u < max_uniq) {
                slot_map[s] = (uint16_t)(u + 1);
                uniq_bkt[u] = (int32_t)bkt;
                uniq_val[u] = sgn_w;
                *n_uniq = u + 1;
            }
            return;
        }
        int u = (int)entry - 1;
        if (uniq_bkt[u] == (int32_t)bkt) {
            uniq_val[u] += sgn_w;
            return;
        }
        s = (s + 1u) & mask_slots;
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

int tr81_extract_regions_batch(
    const char *flat_utf8,
    const uint64_t *offsets,
    int n_prompts,
    int32_t *ip_L, int32_t *ix_L, float *vl_L, int cap_L,
    int32_t *ip_B, int32_t *ix_B, float *vl_B, int cap_B,
    int32_t *ip_T, int32_t *ix_T, float *vl_T, int cap_T,
    float *dense_out
) {
    uint16_t sm_L[256], sm_B[8192], sm_T[2048];
    int32_t tb_L[128], tb_B[4096], tb_T[1024];
    float   tv_L[128], tv_B[4096], tv_T[1024];
    int cur_L = 0, cur_B = 0, cur_T = 0;
    ip_L[0] = 0; ip_B[0] = 0; ip_T[0] = 0;

    for (int p = 0; p < n_prompts; ++p) {
        const uint8_t *raw = (const uint8_t *)(flat_utf8 + offsets[p]);
        size_t len = (size_t)(offsets[p + 1] - offsets[p]);
        memset(sm_L, 0, sizeof(sm_L));
        memset(sm_B, 0, sizeof(sm_B));
        memset(sm_T, 0, sizeof(sm_T));
        int nu_L = 0, nu_B = 0, nu_T = 0;
        float *dense = dense_out + (size_t)p * TR81_N_DENSE;
        float log_nw = 0.0f;
        float scale_L = 0.0f, scale_BW = 0.0f, scale_BC = 0.0f, scale_T = 0.0f;

        #define EL1(h)  ht_collect(sm_L, 255u,  tb_L, tv_L, &nu_L, 120,  (h), scale_L)
        #define EL2(h)  ht_collect(sm_L, 255u,  tb_L, tv_L, &nu_L, 120,  (h), 2.0f * scale_L)
        #define EBW1(h) ht_collect(sm_B, 8191u, tb_B, tv_B, &nu_B, 4000, (h), scale_BW)
        #define EBW2(h) ht_collect(sm_B, 8191u, tb_B, tv_B, &nu_B, 4000, (h), 2.0f * scale_BW)
        #define EBC1(h) ht_collect(sm_B, 8191u, tb_B, tv_B, &nu_B, 4000, (h), scale_BC)
        #define ET1(h)  ht_collect(sm_T, 2047u, tb_T, tv_T, &nu_T, 960,  (h), scale_T)
        #define ET2(h)  ht_collect(sm_T, 2047u, tb_T, tv_T, &nu_T, 960,  (h), 2.0f * scale_T)
        TR81_SCAN_REGIONS(EL1, EL2, EBW1, EBW2, EBC1, ET1, ET2);
        #undef EL1
        #undef EL2
        #undef EBW1
        #undef EBW2
        #undef EBC1
        #undef ET1
        #undef ET2

        if (cur_L + nu_L > cap_L || cur_B + nu_B > cap_B || cur_T + nu_T > cap_T) return -1;
        if (nu_L) { memcpy(ix_L + cur_L, tb_L, (size_t)nu_L * 4); memcpy(vl_L + cur_L, tv_L, (size_t)nu_L * 4); }
        if (nu_B) { memcpy(ix_B + cur_B, tb_B, (size_t)nu_B * 4); memcpy(vl_B + cur_B, tv_B, (size_t)nu_B * 4); }
        if (nu_T) { memcpy(ix_T + cur_T, tb_T, (size_t)nu_T * 4); memcpy(vl_T + cur_T, tv_T, (size_t)nu_T * 4); }

        cur_L += nu_L; cur_B += nu_B; cur_T += nu_T;
        ip_L[p + 1] = cur_L;
        ip_B[p + 1] = cur_B;
        ip_T[p + 1] = cur_T;
    }
    return 0;
}

int tr81_route_pre_prefill(
    const TritRouter81Ctx *ctx,
    const char *prompt,
    size_t len,
    float *z4_out,
    RoutingPrior81 *prior_out,
    uint16_t *dynamic_token_budget_out
) {
    const uint8_t *raw = (const uint8_t *)prompt;
    const int8_t (*Wq)[TR81_N_EMB] = ctx->W_emb_q;
    int32_t acc_lead[TR81_N_EMB] __attribute__((aligned(64))) = {0};
    int32_t acc_bw[TR81_N_EMB]   __attribute__((aligned(64))) = {0};
    int32_t acc_bc[TR81_N_EMB]   __attribute__((aligned(64))) = {0};
    int32_t acc_tail[TR81_N_EMB] __attribute__((aligned(64))) = {0};
    float dense[TR81_N_DENSE];
    float log_nw = 0.0f;
    float scale_L = 0.0f, scale_BW = 0.0f, scale_BC = 0.0f, scale_T = 0.0f;

    #define FL1(h)  do { uint32_t _h=(h); accum_i8_16_s1(acc_lead, Wq[_h & (TR81_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FL2(h)  do { uint32_t _h=(h); accum_i8_16_s2(acc_lead, Wq[_h & (TR81_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FBW1(h) do { uint32_t _h=(h); accum_i8_16_s1(acc_bw,   Wq[_h & (TR81_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FBW2(h) do { uint32_t _h=(h); accum_i8_16_s2(acc_bw,   Wq[_h & (TR81_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FBC1(h) do { uint32_t _h=(h); accum_i8_16_s1(acc_bc,   Wq[_h & (TR81_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FT1(h)  do { uint32_t _h=(h); accum_i8_16_s1(acc_tail, Wq[_h & (TR81_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    #define FT2(h)  do { uint32_t _h=(h); accum_i8_16_s2(acc_tail, Wq[_h & (TR81_N_BUCKETS-1u)], (_h>>17)&1u); } while(0)
    TR81_SCAN_REGIONS(FL1, FL2, FBW1, FBW2, FBC1, FT1, FT2);
    #undef FL1
    #undef FL2
    #undef FBW1
    #undef FBW2
    #undef FBC1
    #undef FT1
    #undef FT2

    float xn[TR81_MLP_IN] __attribute__((aligned(32)));
    for (int k = 0; k < TR81_N_EMB; ++k) {
        const float sc = ctx->emb_scale[k];
        const float fl = (float)acc_lead[k] * (scale_L * sc);
        const float fb = ((float)acc_bw[k] * scale_BW + (float)acc_bc[k] * scale_BC) * sc;
        const float ft = (float)acc_tail[k] * (scale_T * sc);
        xn[k]                  = (fl - ctx->in_mean[k]) * ctx->in_inv_std[k];
        xn[TR81_N_EMB + k]     = (fb - ctx->in_mean[TR81_N_EMB + k]) * ctx->in_inv_std[TR81_N_EMB + k];
        xn[2 * TR81_N_EMB + k] = (ft - ctx->in_mean[2 * TR81_N_EMB + k]) * ctx->in_inv_std[2 * TR81_N_EMB + k];
    }
    for (int d = 0; d < TR81_N_DENSE; ++d) {
        const int idx_d = 3 * TR81_N_EMB + d;
        xn[idx_d] = (dense[d] - ctx->in_mean[idx_d]) * ctx->in_inv_std[idx_d];
    }

    float z[4] = { ctx->b_out[0], ctx->b_out[1], ctx->b_out[2], ctx->b_out[3] };
    for (int i = 0; i < TR81_MLP_IN; ++i) {
        const float v = xn[i];
        const float *sk = ctx->W_skip[i];
        z[0] += v * sk[0];
        z[1] += v * sk[1];
        z[2] += v * sk[2];
        z[3] += v * sk[3];
    }

    for (int m = 0; m < TR81_MLP_HID; ++m) {
        float u = ctx->b1[m];
        const float *w1m = ctx->W1[m];
        for (int i = 0; i < TR81_MLP_IN; ++i) {
            u += xn[i] * w1m[i];
        }
        float act = 0.5f * u * (1.0f + u / (1.0f + fabsf(u)));
        const float *w2m = ctx->W2[m];
        z[0] += act * w2m[0];
        z[1] += act * w2m[1];
        z[2] += act * w2m[2];
        z[3] += act * w2m[3];
    }

    int cid = quantize_4trits(z, ctx->p25, ctx->p75);
    const RoutingPrior81 *pr = &ctx->table[cid];

    if (z4_out) {
        z4_out[0] = z[0]; z4_out[1] = z[1]; z4_out[2] = z[2]; z4_out[3] = z[3];
    }
    if (prior_out) {
        *prior_out = *pr;
    }
    if (dynamic_token_budget_out) {
        float pred_words = expm1f(pr->budget_log_base + pr->budget_log_slope * log_nw);
        float raw_toks = 1.42f * pred_words + 48.0f;
        int rounded = ((int)(raw_toks + 8.0f) / 16) * 16;
        if (rounded < 128) rounded = 128;
        if (rounded > 2048) rounded = 2048;
        *dynamic_token_budget_out = (uint16_t)rounded;
    }
    return cid;
}

void tr81_route_batch(
    const TritRouter81Ctx *ctx,
    const char *flat_utf8,
    const uint64_t *offsets,
    int n_prompts,
    float *out_z4,
    int32_t *out_cids
) {
    for (int i = 0; i < n_prompts; ++i) {
        const char *p = flat_utf8 + offsets[i];
        size_t l = (size_t)(offsets[i + 1] - offsets[i]);
        out_cids[i] = tr81_route_pre_prefill(ctx, p, l, out_z4 + (size_t)i * 4, NULL, NULL);
    }
}

#ifdef TR81_MAIN_BENCH
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
    const char *wpath = argc > 1 ? argv[1] : "trit_router_weights.bin";
    TritRouter81Ctx *ctx = (TritRouter81Ctx *)aligned_alloc(64, sizeof(TritRouter81Ctx));
    if (!ctx) return 1;
    int rc = tr81_load(ctx, wpath);
    if (rc != 0) {
        fprintf(stderr, "tr81_load failed: %d\n", rc);
        free(ctx);
        return 2;
    }

    /* 1. Benchmark Exact 4x21 Mid-Prefill Router */
    const int N_VEC = 1024;
    float x_pool[1024][21];
    for (int i = 0; i < N_VEC; ++i) {
        for (int j = 0; j < 21; ++j) {
            x_pool[i][j] = 0.03f * (float)((i * 17 + j * 31) % 29 - 14);
        }
    }
    volatile uint64_t sink = 0;
    RoutingPrior81 pr;
    float z[4];
    for (int i = 0; i < 10000; ++i) {
        sink += (uint64_t)tr81_route_exact_21(ctx, x_pool[i & 1023], z, &pr);
    }
    const int ITERS_EXACT = 5000000;
    double t0 = now_ns();
    for (int i = 0; i < ITERS_EXACT; ++i) {
        int cid = tr81_route_exact_21(ctx, x_pool[i & 1023], z, &pr);
        sink += (uint64_t)cid + pr.token_budget_p90;
    }
    double ns_exact = (now_ns() - t0) / (double)ITERS_EXACT;

    /* 2. Benchmark Pre-Prefill Raw-String Router across diverse real prompts */
    const char *prompts[8] = {
        "How to fix a leaky kitchen faucet without replacing the entire cartridge?",
        "Write a short sci-fi story where every time you fall asleep you wake up 10 years earlier.",
        "Prove that every finite integral domain is a field using the pigeonhole principle.",
        "In Python asyncio, why does TaskGroup cancel sibling tasks on exception and how can I collect partial results?",
        "Draft a polite email to a conference program chair requesting a 48-hour extension for camera-ready submission.",
        "My teenage son has stopped talking to us at dinner and stays in his room all evening. How should I approach him?",
        "Why does boiling water freeze faster than cold water under certain evaporative conditions (Mpemba effect)?",
        "Implement a lock-free single-producer single-consumer ring buffer in C11 with acquire-release atomics."
    };
    size_t lens[8];
    for (int i = 0; i < 8; ++i) lens[i] = strlen(prompts[i]);

    uint16_t dyn_bud = 0;
    for (int i = 0; i < 5000; ++i) {
        sink += (uint64_t)tr81_route_pre_prefill(ctx, prompts[i & 7], lens[i & 7], z, &pr, &dyn_bud);
    }
    const int ITERS_LEX = 500000;
    double t1 = now_ns();
    for (int i = 0; i < ITERS_LEX; ++i) {
        int cid = tr81_route_pre_prefill(ctx, prompts[i & 7], lens[i & 7], z, &pr, &dyn_bud);
        sink += (uint64_t)cid + dyn_bud;
    }
    double ns_lex = (now_ns() - t1) / (double)ITERS_LEX;

    printf("{\"c_exact_4x21_ns\": %.3f, \"c_pre_prefill_raw_str_ns\": %.2f, \"struct_bytes\": %zu, \"table_bytes\": %zu, \"sink\": %llu}\n",
           ns_exact, ns_lex, sizeof(RoutingPrior81), sizeof(ctx->table), (unsigned long long)sink);
    free(ctx);
    return 0;
}
#endif
