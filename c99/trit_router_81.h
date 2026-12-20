#ifndef TRIT_ROUTER_81_H
#define TRIT_ROUTER_81_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TR81_MAGIC       0x31385254u
#define TR81_N_BUCKETS   131072
#define TR81_N_DENSE     28
#define TR81_N_EMB       14
#define TR81_MLP_IN      70
#define TR81_MLP_HID     90
#define TR81_N_CELLS     81

typedef struct {
    float    temperature;
    float    top_p;
    float    budget_log_base;
    float    budget_log_slope;
    float    cot_verbosity_scale;
    float    target_decomp_breadth;
    uint16_t token_budget_p90;
    uint8_t  cell_id;
    uint8_t  few_shot_card_id;
    uint8_t  lora_route_id;
    uint8_t  solver_route_id;
    uint8_t  packed_trits;
    uint8_t  eval_rubric_id;
} RoutingPrior81;

typedef struct {
    int32_t        l10_channels[20];
    float          p25[4];
    float          p75[4];
    float          b_exact[4];
    float          A_exact[21][4] __attribute__((aligned(64)));
    RoutingPrior81 table[TR81_N_CELLS] __attribute__((aligned(64)));
    float          emb_scale[TR81_N_EMB];
    float          in_mean[TR81_MLP_IN];
    float          in_inv_std[TR81_MLP_IN];
    float          W_skip[TR81_MLP_IN][4];
    float          W1[TR81_MLP_HID][TR81_MLP_IN] __attribute__((aligned(64)));
    float          b1[TR81_MLP_HID];
    float          W2[TR81_MLP_HID][4];
    float          b_out[4];
    int8_t         W_emb_q[TR81_N_BUCKETS][TR81_N_EMB] __attribute__((aligned(64)));
} TritRouter81Ctx;

int tr81_load(TritRouter81Ctx *ctx, const char *weights_path);
TritRouter81Ctx *tr81_create(const char *weights_path);
void tr81_free(TritRouter81Ctx *ctx);

int tr81_route_exact_21(
    const TritRouter81Ctx *ctx,
    const float *x_21,
    float *z4_out,
    RoutingPrior81 *prior_out
);

int tr81_route_from_h10(
    const TritRouter81Ctx *ctx,
    const float *mean_h10_2560,
    float rp_count,
    float word_len,
    float *z4_out,
    RoutingPrior81 *prior_out
);

int tr81_route_pre_prefill(
    const TritRouter81Ctx *ctx,
    const char *prompt,
    size_t len,
    float *z4_out,
    RoutingPrior81 *prior_out,
    uint16_t *dynamic_token_budget_out
);

void tr81_route_batch(
    const TritRouter81Ctx *ctx,
    const char *flat_utf8,
    const uint64_t *offsets,
    int n_prompts,
    float *out_z4,
    int32_t *out_cids
);

int tr81_extract_regions_batch(
    const char *flat_utf8,
    const uint64_t *offsets,
    int n_prompts,
    int32_t *ip_L, int32_t *ix_L, float *vl_L, int cap_L,
    int32_t *ip_B, int32_t *ix_B, float *vl_B, int cap_B,
    int32_t *ip_T, int32_t *ix_T, float *vl_T, int cap_T,
    float *dense_out
);

#ifdef __cplusplus
}
#endif

#endif /* TRIT_ROUTER_81_H */
