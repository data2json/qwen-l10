#ifndef TRIT_ROUTER_16D_H
#define TRIT_ROUTER_16D_H

#include <stdint.h>
#include <stddef.h>
#include "trit_router_81.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TR16_MAGIC       0x36315254u
#define TR16_N_BUCKETS   131072
#define TR16_N_EMB81     14
#define TR16_N_EMB16     16
#define TR16_N_EMBTOT    30
#define TR16_ROW_STRIDE  32
#define TR16_N_DENSE     28
#define TR16_MLP_IN      70
#define TR16_MLP_HID     90
#define TR16_FEAT_DIM    224
#define TR16_N_AXES      16
#define TR16_N_ARCH      14

typedef struct {
    float          p25_4[4];
    float          p75_4[4];
    RoutingPrior81 table81[81] __attribute__((aligned(64)));
    float          emb_scale30[TR16_N_EMBTOT];
    float          in_mean70[TR16_MLP_IN];
    float          in_inv_std70[TR16_MLP_IN];
    float          W_skip4[TR16_MLP_IN][4];
    float          W1[TR16_MLP_HID][TR16_MLP_IN] __attribute__((aligned(64)));
    float          b1[TR16_MLP_HID];
    float          W2_4[TR16_MLP_HID][4];
    float          b_out4[4];

    /* 16D Full-Width Taxonomy Head + 14 Archetype Centroids */
    float          p25_16[TR16_N_AXES];
    float          p75_16[TR16_N_AXES];
    float          feat224_mean[TR16_FEAT_DIM];
    float          feat224_inv_std[TR16_FEAT_DIM];
    float          W_out16[TR16_N_AXES][TR16_FEAT_DIM] __attribute__((aligned(64)));
    float          b_out16[TR16_N_AXES];
    float          cal_scale16[TR16_N_AXES];
    float          cal_shift16[TR16_N_AXES];
    float          centroids14[TR16_N_ARCH][TR16_N_AXES] __attribute__((aligned(64)));

    /* Single 32-byte-aligned [131072][32] int8 table: 0..13 = tr81, 14..29 = full-2560 Qwen lexical+ngram 16D */
    int8_t         W_emb_q32[TR16_N_BUCKETS][TR16_ROW_STRIDE] __attribute__((aligned(64)));
} TritRouter16DCtx;

int tr16_load(TritRouter16DCtx *ctx, const char *weights_path);
TritRouter16DCtx *tr16_create(const char *weights_path);
void tr16_free(TritRouter16DCtx *ctx);

/*
 * Single-pass ~5 us raw-UTF8 pre-prefill router:
 *   Returns 14-archetype ID (0..13).
 *   Populates z16_out[16], packed_trits16_out (2 bits/axis: 0=Low, 1=Mid, 2=High),
 *   and optionally legacy cell81_out + prior81_out!
 */
int tr16_route_pre_prefill(
    const TritRouter16DCtx *ctx,
    const char *prompt,
    size_t len,
    float *z16_out,
    uint32_t *packed_trits16_out,
    int *cell81_out,
    RoutingPrior81 *prior81_out
);

#ifdef __cplusplus
}
#endif

#endif /* TRIT_ROUTER_16D_H */
