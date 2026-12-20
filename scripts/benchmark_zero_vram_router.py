#!/usr/bin/env python3
"""Comprehensive latency (p50/p95/p99), throughput, accuracy & economics benchmark for Zero-VRAM 81-Cell Router."""

import csv
import ctypes
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from zero_vram_router import ZeroVRAMRouter81, _CRoutingPrior81
from cell_routed_rubric import score_with_routed_rubric

BASE_DIR = Path(__file__).resolve().parent.parent

# 1. Compile a per-prompt percentile timer in C on the real 300 held-out LIMA test prompts!
C_BENCH_REAL = r"""
#define _POSIX_C_SOURCE 200809L
#include "trit_router_81.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(void) {
    TritRouter81Ctx *ctx = tr81_create("trit_router_weights.bin");
    if (!ctx) return 1;

    FILE *fp = fopen("/tmp/lima_test_300_prompts.bin", "rb");
    if (!fp) return 2;
    uint32_t n_prompts = 0;
    if (fread(&n_prompts, 4, 1, fp) != 1) return 3;
    char **prompts = malloc(n_prompts * sizeof(char *));
    size_t *lens = malloc(n_prompts * sizeof(size_t));
    for (uint32_t i = 0; i < n_prompts; ++i) {
        uint32_t l = 0;
        if (fread(&l, 4, 1, fp) != 1) return 4;
        prompts[i] = malloc(l + 1);
        if (l > 0 && fread(prompts[i], 1, l, fp) != l) return 5;
        prompts[i][l] = '\0';
        lens[i] = l;
    }
    fclose(fp);

    float z[4];
    RoutingPrior81 pr;
    uint16_t dyn_b = 0;
    volatile uint64_t sink = 0;

    /* Measure per-prompt latency distribution across 300 real held-out prompts (1000 reps each) */
    double *lat_lex = malloc(n_prompts * sizeof(double));
    for (uint32_t w = 0; w < n_prompts; ++w) {
        sink += (uint64_t)tr81_route_pre_prefill(ctx, prompts[w], lens[w], z, &pr, &dyn_b);
    }
    const int REPS_PER_PROMPT = 1000;
    double t_bulk0 = now_ns();
    for (uint32_t i = 0; i < n_prompts; ++i) {
        double t0 = now_ns();
        for (int r = 0; r < REPS_PER_PROMPT; ++r) {
            sink += (uint64_t)tr81_route_pre_prefill(ctx, prompts[i], lens[i], z, &pr, &dyn_b);
        }
        lat_lex[i] = (now_ns() - t0) / (double)REPS_PER_PROMPT;
    }
    double mean_lex_ns = (now_ns() - t_bulk0) / (double)(n_prompts * REPS_PER_PROMPT);
    qsort(lat_lex, n_prompts, sizeof(double), cmp_dbl);

    /* Measure Exact 4x21 latency distribution across 1000 blocks of 10000 calls */
    float x_pool[1024][21];
    for (int i = 0; i < 1024; ++i)
        for (int j = 0; j < 21; ++j)
            x_pool[i][j] = 0.04f * (float)((i * 13 + j * 29) % 31 - 15);

    double lat_ex[1000];
    for (int i = 0; i < 10000; ++i) sink += (uint64_t)tr81_route_exact_21(ctx, x_pool[i & 1023], z, &pr);
    double t_ex_all = now_ns();
    for (int b = 0; b < 1000; ++b) {
        double tb0 = now_ns();
        for (int r = 0; r < 5000; ++r) {
            sink += (uint64_t)tr81_route_exact_21(ctx, x_pool[(b * 7 + r) & 1023], z, &pr);
        }
        lat_ex[b] = (now_ns() - tb0) / 5000.0;
    }
    double mean_ex_ns = (now_ns() - t_ex_all) / 5000000.0;
    qsort(lat_ex, 1000, sizeof(double), cmp_dbl);

    printf("{\"c_exact_ns\": {\"mean\": %.2f, \"p50\": %.2f, \"p95\": %.2f, \"p99\": %.2f, \"mops_s\": %.2f}, "
           "\"c_lex_300_ns\": {\"mean\": %.1f, \"min\": %.1f, \"p50\": %.1f, \"p95\": %.1f, \"p99\": %.1f, \"kops_s\": %.1f}, \"sink\": %llu}\n",
           mean_ex_ns, lat_ex[500], lat_ex[950], lat_ex[990], 1000.0 / mean_ex_ns,
           mean_lex_ns, lat_lex[0], lat_lex[n_prompts / 2], lat_lex[(int)(n_prompts * 0.95)], lat_lex[(int)(n_prompts * 0.99)],
           1e6 / mean_lex_ns, (unsigned long long)sink);

    tr81_free(ctx);
    return 0;
}
"""

def main():
    te_rows = []
    with open(BASE_DIR / "exp1_lima_orthogonal_6d.tsv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] == "test":
                te_rows.append(r)
    te_prompts = [r["prompt"] for r in te_rows]

    with open("/tmp/lima_test_300_prompts.bin", "wb") as f:
        f.write(len(te_prompts).to_bytes(4, "little"))
        for p in te_prompts:
            b = p.encode("utf-8", errors="ignore")
            f.write(len(b).to_bytes(4, "little"))
            f.write(b)

    Path("/tmp/tr81_real_bench.c").write_text(C_BENCH_REAL, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-ffast-math", "-I", str(BASE_DIR), "/tmp/tr81_real_bench.c", str(BASE_DIR / "trit_router_81.c"), "-o", "/tmp/tr81_real_bench", "-lm"],
        check=True,
    )
    c_stats = json.loads(subprocess.check_output(["/tmp/tr81_real_bench"], cwd=str(BASE_DIR), text=True).strip())

    router = ZeroVRAMRouter81(load_cards=True)
    rng = np.random.default_rng(123)

    # Python NumPy batch scaling
    batch_stats = {}
    for bs in (1, 32, 256, 1024):
        Xb = rng.normal(size=(bs, 21)).astype(np.float32)
        for _ in range(50):
            router.route_exact_21_batch(Xb)
        iters = 2000 if bs <= 256 else 800
        lats = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            router.route_exact_21_batch(Xb)
            lats.append((time.perf_counter_ns() - t0) / bs)
        lats.sort()
        batch_stats[f"batch_{bs}"] = {
            "ns_per_prompt_p50": round(lats[len(lats) // 2], 2),
            "ns_per_prompt_p95": round(lats[int(len(lats) * 0.95)], 2),
            "mops_per_sec": round(1000.0 / lats[len(lats) // 2], 2),
        }

    # Python ctypes single-prompt + rubric compilation latency across 300 real test prompts
    py_route_us = []
    py_full_with_rubric_us = []
    for p in te_prompts[:30]:
        d = router.route_prompt(p)
        router.get_eval_noul_schema(d)

    for p in te_prompts:
        t0 = time.perf_counter_ns()
        for _ in range(50):
            d = router.route_prompt(p)
        py_route_us.append((time.perf_counter_ns() - t0) / 50.0 / 1e3)

        t1 = time.perf_counter_ns()
        for _ in range(20):
            d = router.route_prompt(p)
            _ = router.get_eval_noul_schema(d)
        py_full_with_rubric_us.append((time.perf_counter_ns() - t1) / 20.0 / 1e3)

    py_route_us.sort()
    py_full_with_rubric_us.sort()

    # Retrospective rubric & compute audit on N=2,000 steered completions
    base_eval = json.loads((BASE_DIR / "exp1_zero_vram_router_eval.json").read_text(encoding="utf-8"))
    uniform_hp, routed_hp = 0, 0
    rescued_creative_g6, caught_t1_g3, caught_tech_g5 = 0, 0, 0
    rubric_counts = {}
    with open(BASE_DIR / "lima_2k_steered_11d.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            d = router.route_prompt(j["prompt"])
            rubric_counts[d.eval_rubric_name] = rubric_counts.get(d.eval_rubric_name, 0) + 1
            p_map = {
                "G1": j["q_g1_intent_alignment"],
                "G2": j["q_g2_completeness"],
                "G3": j["q_g3_constraint_compliance"],
                "G4": j["q_g4_internal_consistency"],
                "G5": j["q_g5_epistemic_calibration"],
                "G6": j["q_g6_structural_organization"],
                "G7": j["q_g7_actionable_clarity"],
                "G8": j["q_g8_token_economy"],
                # For offline retrospective on saved G1..G8 columns, treat neutral S1..S4 = 0.85
                "S1": 0.85, "S2": 0.85, "S3": 0.85, "S4": 0.85,
            }
            sc = score_with_routed_rubric(p_map, d.eval_rubric_id, d.trits)
            if j["q_hard_pass"]:
                uniform_hp += 1
            if sc["q_hard_pass"]:
                routed_hp += 1
            if d.eval_rubric_id == 3 and j["q_g6_structural_organization"] < 0.65 and j["q_g1_intent_alignment"] > 0.7:
                rescued_creative_g6 += 1
            if d.trits[1] == 2 and j["q_hard_pass"] and j["q_g3_constraint_compliance"] < 0.5:
                caught_t1_g3 += 1
            if d.eval_rubric_id in (0, 1) and j["q_hard_pass"] and j["q_g5_epistemic_calibration"] < 0.5:
                caught_tech_g5 += 1

    summary = {
        "c_native_latency": c_stats,
        "python_numpy_batch_exact_21": batch_stats,
        "python_ctypes_single_prompt_300_test_us": {
            "route_only_p50_us": round(py_route_us[150], 2),
            "route_only_p95_us": round(py_route_us[285], 2),
            "route_only_p99_us": round(py_route_us[297], 2),
            "route_plus_12slot_rubric_p50_us": round(py_full_with_rubric_us[150], 2),
            "route_plus_12slot_rubric_p95_us": round(py_full_with_rubric_us[285], 2),
        },
        "accuracy_and_parity": {
            "mid_prefill_4x21": base_eval["mid_prefill_exact_4x21_parity"],
            "pre_prefill_lexical_300_test": base_eval["pre_prefill_lexical_router_heldout_test_300"],
        },
        "economics_and_rubric_impact": {
            **base_eval["routing_utility_summary"],
            "retrospective_2k_rubric_distribution": rubric_counts,
            "uniform_hardpass_count_2k": uniform_hp,
            "routed_g1_g8_hardpass_count_2k": routed_hp,
            "creative_stories_rescued_from_g6_bias": rescued_creative_g6,
            "broken_constraints_caught_by_hard_g3": caught_t1_g3,
            "tech_epistemic_slips_caught_by_hard_g5": caught_tech_g5,
        },
    }
    out_p = BASE_DIR / "exp1_zero_vram_benchmark_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
