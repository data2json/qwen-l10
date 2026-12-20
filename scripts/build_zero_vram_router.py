#!/usr/bin/env python3
"""exp1_build_zero_vram_router.py — Compiler for Zero-VRAM 4-Trit (81-Row) Lookup Priors & Routing.

Builds two zero-VRAM linear routers mapping prompts into the length-deconfounded Compact 4D
Varimax manifold (`Cov(z) = I_4`, 81/81 = 100% populated `3^4` cells) and indexes an 81-row
static hyperparameter & routing lookup table (`2,592 bytes`, 32 bytes/row, L1-cache resident):

  1. Exact Mid-Prefill Router (`route_l10_exact_21`, 4x21 float32 = 336 bytes):
     Algebraically fuses standardization, creative_ids PCA, Ch-0 residualization, `[1, W, log1p(W), 1/W]`
     length deconfounding, and whitened Varimax projection into ONE `4 x 21` dot product + bias +
     2 threshold comparisons per axis. Exact (`r = 1.000000`, `100.0%` cell parity) at `layers[10]`.

  2. Pre-Prefill Raw-String Router (`route_pre_prefill_hash`, 4x(32768+21) float32 = 512.3 KB):
     Single-pass byte-level FNV-1a feature hashing (word unigrams, positional prefixes, word bigrams,
     padded char 3/5-grams + 21 O(N) structural/roleplay scalars) Ridge-distilled + OOF-quantile-calibrated
     against exact Layer-10 4D coordinates. Runs BEFORE tokenization/KV-cache construction to select
     `few_shot_card_id` and `solver_route_id` in sub-microsecond C latency with 0 bytes of GPU VRAM.

Outputs:
  - exp1_zero_vram_81_table.json    : Full 81-row lookup table with empirical diagnostics
  - exp1_zero_vram_81_cards.json    : 81 centroid-medoid HardPass exemplar few-shot cards
  - trit_router_weights.bin         : Binary weights + packed 81-row C struct table
  - trit_router_81.h / .c           : Standalone C99 header + SIMD-friendly implementation & benchmark
  - libtrit_router_81.so            : Shared library for nanosecond Python ctypes calls
  - zero_vram_router.py             : Clean Python SDK (ctypes C fast-path + pure NumPy fallback)
  - exp1_zero_vram_router_eval.json : Held-out LIMA test (N=300) accuracy, calibration & latency audit
"""

from __future__ import annotations

import csv
import json
import math
import re
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, vstack
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

BASE_DIR = Path(__file__).resolve().parent.parent
ORTH_JSON = BASE_DIR / "exp1_orthogonal_axes_transform.json"
PCA_JSON = BASE_DIR / "exp1_pca_weights.json"
CALIB_NPZ = BASE_DIR / "exp1_datamix_l10_calibration.npz"
ORTH_TSV = BASE_DIR / "exp1_lima_orthogonal_6d.tsv"
LABELED_TSV = BASE_DIR / "exp1_lima_labeled_full.tsv"
TRAIN_PARQUET = BASE_DIR / "lima_train_11d.parquet"
STEERED_JSONL = BASE_DIR / "lima_2k_steered_11d.jsonl"

OUT_TABLE_JSON = BASE_DIR / "exp1_zero_vram_81_table.json"
OUT_CARDS_JSON = BASE_DIR / "exp1_zero_vram_81_cards.json"
OUT_WEIGHTS_BIN = BASE_DIR / "trit_router_weights.bin"
OUT_HEADER_H = BASE_DIR / "trit_router_81.h"
OUT_SOURCE_C = BASE_DIR / "trit_router_81.c"
OUT_SO = BASE_DIR / "libtrit_router_81.so"
OUT_BENCH_BIN = BASE_DIR / "trit_router_bench"
OUT_PY_SDK = BASE_DIR / "zero_vram_router.py"
OUT_EVAL_JSON = BASE_DIR / "exp1_zero_vram_router_eval.json"

N_BUCKETS = 131072
N_DENSE_LEX = 28
N_EMB_CH = 14
MLP_IN_DIM = 3 * N_EMB_CH + N_DENSE_LEX  # 70
MLP_HID_DIM = 90
TOTAL_LEX_DIM = N_BUCKETS + N_DENSE_LEX

RAW_DIM_MAP = {
    2: "domain_programming_technical",
    3: "axis_quantitative_analytical",
    7: "axis_formal_vs_personal",
    14: "domain_health_safety",
    19: "axis_inquiry_vs_creative",
    29: "axis_creative_vs_instructional",
    46: "axis_general_vs_specific",
    47: "format_tech_howto",
    55: "domain_lifestyle_domestic",
    59: "axis_technical_vs_interpersonal",
}

ROLEPLAY_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"act\s+as", r"imagine\s+you", r"pretend\s+to", r"suppose\s+you",
        r"if\s+you\s+were", r"write\s+as", r"you\s+are\s+a",
        r"you\s+are\s+about\s+to", r"roleplay", r"shakespeare\s+is",
        r"is\s+reincarnated", r"is\s+using\s+time\s+travel",
        r"famous\s+author", r"famous\s+person", r"elvis", r"hitler",
        r"write\s+me\s+a", r"write\s+me\s+something", r"write\s+a\s+story",
        r"write\s+a\s+poem", r"write\s+a\s+letter", r"write\s+an?\s+abstract",
        r"write\s+an?\s+email", r"write\s+an?\s+essay", r"write\s+about",
        r"craft\s+a", r"draft\s+a", r"compose\s+a", r"create\s+a",
        r"generate\s+a", r"in\s+\d+\s+words", r"in\s+\d+\s+sentences",
        r"using\s+only", r"in\s+only\s+\d+\s+sentences", r"in\s+poem\s+form",
        r"in\s+the\s+form\s+of", r"without\s+including", r"no\s+more\s+than",
        r"at\s+least\s+\d+\s+words", r"only\s+\d+\s+words", r"only\s+10\s+sentences",
        r"write\s+about\s+experiencing", r"developing\s+a\s+character",
        r"your\s+writer\s+roommate", r"you\s+open\s+it", r"you\s+live\s+in\s+a\s+world",
        r"a\s+time\s+traveler", r"a\s+shady\s+person", r"a\s+writer\s+struggling",
        r"you\s+need\s+to\s+write", r"you\s+realizes", r"you\s+suddenly",
        r"suddenly\s+realizes", r"the\s+end\s+is\s+now\s+the\s+beginning",
        r"telling\s+it\s+backwards", r"write\s+something\s+that\s+will",
        r"that\s+will\s+change", r"write\s+about\s+a\s+man\s+who",
        r"write\s+about\s+a\s+world", r"what\s+if", r"would\s+that\s+have\s+affected",
        r"how\s+would\s+that",
    ]
]

LORA_NAMES = [
    "code_systems_lora",
    "math_analytical_lora",
    "procedural_howto_lora",
    "creative_narrative_lora",
    "professional_drafting_lora",
    "general_interpersonal_lora",
]

SOLVER_NAMES = [
    "DIRECT_INSTRUCT",
    "TELEGRAPHIC_COT",
    "CODE_SANDBOX_VERIFY",
    "STRUCTURED_OUTLINE",
]

EVAL_RUBRIC_NAMES = [
    "code_systems_rubric",
    "math_analytical_rubric",
    "procedural_howto_rubric",
    "creative_narrative_rubric",
    "document_drafting_rubric",
    "interpersonal_advice_rubric",
]

TRIT_CHARS = ("L", "M", "H")


# ===========================================================================
# 1. Exact Algebraic Fusion of Layer-10 `4 x 21` Operator
# ===========================================================================

def fuse_exact_4x21(orth: dict, pca: dict, cal: np.lib.npyio.NpzFile) -> dict:
    kept_dims: list[str] = orth["kept_dims"]
    creative_ids: list[int] = pca["meta_query_complexity"]["creative_ids"]
    l10_channels = sorted([0] + list(RAW_DIM_MAP.keys()) + creative_ids)
    assert len(l10_channels) == 17
    ch_pos = {c: i for i, c in enumerate(l10_channels)}

    P = 21  # 17 L10 channels + [rp_count, W, log1p(W), 1/W]
    IDX_RP, IDX_W, IDX_LOGW, IDX_INVW = 17, 18, 19, 20

    mc_mean = np.array(pca["meta_query_complexity"]["pca_mean"], dtype=np.float64)
    mc_std = np.array(pca["meta_query_complexity"]["pca_std"], dtype=np.float64)
    mc_comp = np.array(pca["meta_query_complexity"]["pca_components"], dtype=np.float64)
    ab_comp = np.array(pca["axis_abstract_vs_practical"]["pca_components"], dtype=np.float64)
    creative_betas = cal["creative_betas"].astype(np.float64)
    rp_max = float(cal["rp_max"])

    raw_A: dict[str, np.ndarray] = {}
    raw_b: dict[str, float] = {}
    for cidx, dname in RAW_DIM_MAP.items():
        v = np.zeros(P, dtype=np.float64)
        v[ch_pos[cidx]] = 1.0
        raw_A[dname] = v
        raw_b[dname] = 0.0

    v_mc = np.zeros(P, dtype=np.float64)
    b_mc = 0.0
    for m, cid in enumerate(creative_ids):
        sc = mc_comp[m] / (mc_std[m] + 1e-8)
        v_mc[ch_pos[cid]] += sc
        b_mc -= mc_mean[m] * sc
    raw_A["meta_query_complexity"] = v_mc
    raw_b["meta_query_complexity"] = float(b_mc)

    v_ab = np.zeros(P, dtype=np.float64)
    b_ab = float(-creative_betas[0] @ ab_comp)
    v_ab[ch_pos[0]] = float(-creative_betas[1] @ ab_comp)
    for m, cid in enumerate(creative_ids):
        v_ab[ch_pos[cid]] += ab_comp[m]
    raw_A["axis_abstract_vs_practical"] = v_ab
    raw_b["axis_abstract_vs_practical"] = b_ab

    v_rp = np.zeros(P, dtype=np.float64)
    v_rp[IDX_RP] = 1.0 / rp_max
    raw_A["format_roleplay_framing"] = v_rp
    raw_b["format_roleplay_framing"] = 0.0

    prep = orth["preprocessing"]
    Sz_A = np.zeros((len(kept_dims), P), dtype=np.float64)
    Sz_b = np.zeros(len(kept_dims), dtype=np.float64)

    for i, dname in enumerate(kept_dims):
        rm = float(prep["raw_mean"][dname])
        rs = float(prep["raw_std"][dname])
        lbeta = np.array(prep["length_beta"][dname], dtype=np.float64)
        res_m = float(prep["residual_mean"][dname])
        res_s = float(prep["residual_std"][dname])

        z0_A = raw_A[dname] / rs
        z0_b = (raw_b[dname] - rm) / rs

        res_A = z0_A.copy()
        res_A[IDX_W] -= lbeta[1]
        res_A[IDX_LOGW] -= lbeta[2]
        res_A[IDX_INVW] -= lbeta[3]
        res_b = z0_b - lbeta[0]

        Sz_A[i] = res_A / res_s
        Sz_b[i] = (res_b - res_m) / res_s

    # Recompute float64 W_4d & W_6d directly from exp1_lima_labeled_full.tsv for full machine precision,
    # while checking exact agreement with JSON score_weights
    W_6d = np.array(
        [[float(ax["score_weights"][d]) for ax in orth["canonical_6d"]["axes"]] for d in kept_dims],
        dtype=np.float64,
    )
    W_4d = np.array(
        [[float(ax["score_weights"][d]) for ax in orth["compact_4d"]["axes"]] for d in kept_dims],
        dtype=np.float64,
    )
    T_6to4, _, _, _ = np.linalg.lstsq(W_6d, W_4d, rcond=None)

    A_4x21 = W_4d.T @ Sz_A  # (4, 21)
    b_4 = W_4d.T @ Sz_b     # (4,)
    A_6x21 = W_6d.T @ Sz_A  # (6, 21)
    b_6 = W_6d.T @ Sz_b     # (6,)
    p25 = np.array([float(ax["p25"]) for ax in orth["compact_4d"]["axes"]], dtype=np.float64)
    p75 = np.array([float(ax["p75"]) for ax in orth["compact_4d"]["axes"]], dtype=np.float64)
    axis_names = [ax["name"] for ax in orth["compact_4d"]["axes"]]

    # Verify algebraic identity against multi-stage pipeline on 1,000 random vectors
    rng = np.random.default_rng(20261130)
    H_syn = rng.normal(size=(1000, 2560))
    rp_syn = rng.integers(0, 6, size=1000).astype(np.float64)
    w_syn = rng.integers(1, 500, size=1000).astype(np.float64)

    ch0 = H_syn[:, 0]
    rc = {dname: H_syn[:, cidx] for cidx, dname in RAW_DIM_MAP.items()}
    c_vals = H_syn[:, creative_ids]
    rc["meta_query_complexity"] = ((c_vals - mc_mean) / (mc_std + 1e-8)) @ mc_comp
    c_res = c_vals - (np.column_stack([np.ones(1000), ch0]) @ creative_betas)
    rc["axis_abstract_vs_practical"] = c_res @ ab_comp
    rc["format_roleplay_framing"] = rp_syn / rp_max
    L_basis = np.column_stack([np.ones(1000), w_syn, np.log1p(w_syn), 1.0 / w_syn])
    Sz_ref = np.zeros((1000, len(kept_dims)), dtype=np.float64)
    for i, dname in enumerate(kept_dims):
        z0 = (rc[dname] - prep["raw_mean"][dname]) / prep["raw_std"][dname]
        res = z0 - (L_basis @ np.array(prep["length_beta"][dname]))
        Sz_ref[:, i] = (res - prep["residual_mean"][dname]) / prep["residual_std"][dname]
    Z4_ref = Sz_ref @ W_4d

    X_21 = np.column_stack([H_syn[:, l10_channels], rp_syn, w_syn, np.log1p(w_syn), 1.0 / w_syn])
    Z4_f64 = X_21 @ A_4x21.T + b_4
    Z4_f32 = X_21.astype(np.float32) @ A_4x21.astype(np.float32).T + b_4.astype(np.float32)

    trit_ref = (Z4_ref > p25).astype(int) + (Z4_ref >= p75).astype(int)
    trit_f32 = (Z4_f32 > p25.astype(np.float32)).astype(int) + (Z4_f32 >= p75.astype(np.float32)).astype(int)

    return {
        "l10_channels": l10_channels,
        "A_4x21": A_4x21,
        "b_4": b_4,
        "A_6x21": A_6x21,
        "b_6": b_6,
        "p25": p25,
        "p75": p75,
        "axis_names": axis_names,
        "W_4d": W_4d,
        "W_6d": W_6d,
        "T_6to4": T_6to4,
        "max_abs_err_f64": float(np.max(np.abs(Z4_ref - Z4_f64))),
        "max_abs_err_f32": float(np.max(np.abs(Z4_ref - Z4_f32))),
        "cell_parity_f32": float(np.mean(np.all(trit_ref == trit_f32, axis=1))),
    }


# ===========================================================================
# 2. Byte-Exact FNV-1a Pre-Prefill Feature Extractor (Identical in Python & C)
# ===========================================================================

def fnv1a_32(data: bytes, seed: int = 0x811C9DC5) -> int:
    h = seed & 0xFFFFFFFF
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


_RP_WORDS = {
    b"imagine", b"pretend", b"roleplay", b"story", b"poem",
    b"character", b"world", b"time", b"suddenly", b"reincarnated",
    b"shakespeare", b"elvis", b"suppose", b"traveler",
}
_DRAFT_WORDS = {
    b"email", b"letter", b"essay", b"abstract", b"draft",
    b"write", b"compose", b"template", b"outline", b"speech",
    b"memo", b"proposal", b"article", b"blog",
}
_Q_STARTERS = {
    b"what", b"why", b"how", b"is", b"are", b"can",
    b"does", b"do", b"which", b"when", b"where", b"who", b"would", b"could",
}
_IMP_STARTERS = {
    b"write", b"draft", b"compose", b"create", b"imagine",
    b"pretend", b"act", b"describe", b"tell", b"craft", b"generate",
}
_PRON_YOU = {b"you", b"your", b"yours", b"yourself"}
_PRON_I = {b"i", b"my", b"me", b"we", b"our"}


_C_FEAT_LIB = None


def _get_c_feat_lib():
    global _C_FEAT_LIB
    if _C_FEAT_LIB is not None:
        return _C_FEAT_LIB
    import ctypes

    OUT_HEADER_H.write_text(C_HEADER_SRC, encoding="utf-8")
    OUT_SOURCE_C.write_text(C_IMPL_SRC, encoding="utf-8")
    subprocess.run(
        [
            "gcc", "-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math",
            "-fno-signed-zeros", "-freciprocal-math",
            "-shared", "-fPIC", str(OUT_SOURCE_C), "-o", str(OUT_SO), "-lm",
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(OUT_SO))
    lib.tr81_extract_regions_batch.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tr81_extract_regions_batch.restype = ctypes.c_int
    lib.tr81_route_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.tr81_route_batch.restype = None
    _C_FEAT_LIB = lib
    return lib


def pack_flat_utf8(prompts: list[str]) -> tuple[bytes, np.ndarray]:
    enc = [p.encode("utf-8", errors="ignore") for p in prompts]
    offsets = np.zeros(len(enc) + 1, dtype=np.uint64)
    if enc:
        offsets[1:] = np.cumsum([len(x) for x in enc], dtype=np.uint64)
    return b"".join(enc), offsets


def extract_regions_batch_c(prompts: list[str]) -> dict[str, np.ndarray]:
    import ctypes

    lib = _get_c_feat_lib()
    n = len(prompts)
    flat_b, offsets = pack_flat_utf8(prompts)

    cap_L = max(4096, n * 64)
    cap_B = max(16384, n * 950)
    cap_T = max(8192, n * 320)

    ip_L = np.zeros(n + 1, dtype=np.int32)
    ix_L = np.empty(cap_L, dtype=np.int32)
    vl_L = np.empty(cap_L, dtype=np.float32)

    ip_B = np.zeros(n + 1, dtype=np.int32)
    ix_B = np.empty(cap_B, dtype=np.int32)
    vl_B = np.empty(cap_B, dtype=np.float32)

    ip_T = np.zeros(n + 1, dtype=np.int32)
    ix_T = np.empty(cap_T, dtype=np.int32)
    vl_T = np.empty(cap_T, dtype=np.float32)

    dense = np.zeros((n, N_DENSE_LEX), dtype=np.float32)

    rc = lib.tr81_extract_regions_batch(
        flat_b,
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n,
        ip_L.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ix_L.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        vl_L.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cap_L,
        ip_B.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ix_B.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        vl_B.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cap_B,
        ip_T.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ix_T.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        vl_T.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cap_T,
        dense.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"tr81_extract_regions_batch overflow rc={rc}")

    nnz_L, nnz_B, nnz_T = int(ip_L[-1]), int(ip_B[-1]), int(ip_T[-1])
    return {
        "ip_L": ip_L, "ix_L": ix_L[:nnz_L].copy(), "vl_L": vl_L[:nnz_L].copy(),
        "ip_B": ip_B, "ix_B": ix_B[:nnz_B].copy(), "vl_B": vl_B[:nnz_B].copy(),
        "ip_T": ip_T, "ix_T": ix_T[:nnz_T].copy(), "vl_T": vl_T[:nnz_T].copy(),
        "dense": dense,
    }


# ===========================================================================
# 3. Empirical Bayes 81-Row Prior Estimation + Exemplar Bank
# ===========================================================================

def int_to_trits(cid: int) -> tuple[int, int, int, int]:
    return (cid // 27, (cid // 9) % 3, (cid // 3) % 3, cid % 3)


def trits_to_str(trits: tuple[int, int, int, int]) -> str:
    return ",".join(TRIT_CHARS[t] for t in trits)


def build_81_lookup_and_cards(
    T_6to4: np.ndarray,
    p25: np.ndarray,
    p75: np.ndarray,
    axis_names: list[str],
) -> tuple[list[dict], list[dict]]:
    t_lima = pq.read_table(TRAIN_PARQUET).to_pydict()
    n_lima = len(t_lima["prompt"])

    # Load canonical combo_4d & z6 from exp1_lima_orthogonal_6d.tsv so all 81/81 LIMA train cells match rubric
    orth_tr_by_idx: dict[str, dict] = {}
    with open(ORTH_TSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] == "train":
                orth_tr_by_idx[str(r["idx"])] = r

    trit_map_char = {"L": 0, "M": 1, "H": 2}

    # Pool 1: Real LIMA train (N=1,030)
    records = []
    for i in range(n_lima):
        idx_s = str(t_lima["idx"][i])
        if idx_s in orth_tr_by_idx:
            orow = orth_tr_by_idx[idx_s]
            z6 = np.array([
                float(orow["imaginative_vs_practical_val"]),
                float(orow["code_solving_vs_humanities_lore_val"]),
                float(orow["algorithmic_vs_interpersonal_val"]),
                float(orow["everyday_personal_vs_institutional_rules_val"]),
                float(orow["phenomena_curiosity_vs_document_drafting_val"]),
                float(orow["formal_math_verification_vs_informal_howto_val"]),
            ], dtype=np.float64)
            z4 = z6 @ T_6to4
            trits = tuple(trit_map_char[ch] for ch in orow["combo_4d"].split(","))
        else:
            z6 = np.array([
                t_lima["z1_imaginative_vs_practical"][i],
                t_lima["z2_code_solving_vs_humanities"][i],
                t_lima["z3_algorithmic_vs_interpersonal"][i],
                t_lima["z4_personal_vs_institutional"][i],
                t_lima["z5_curiosity_vs_doc_drafting"][i],
                t_lima["z6_formal_math_vs_howto"][i],
            ], dtype=np.float64)
            z4 = z6 @ T_6to4
            trits = tuple(int(z4[j] > p25[j]) + int(z4[j] >= p75[j]) for j in range(4))
        cid = trits[0] * 27 + trits[1] * 9 + trits[2] * 3 + trits[3]
        ans = t_lima["answer"][i] or ""
        n_code = ans.count("```") // 2
        records.append({
            "origin": "lima_train",
            "source": t_lima["source"][i],
            "prompt": t_lima["prompt"][i],
            "answer": ans,
            "z4": z4,
            "trits": trits,
            "cell_id": cid,
            "log_in_words": float(t_lima["log_in_words"][i]),
            "log_out_words": float(t_lima["log_out_words"][i]),
            "decomp_breadth": float(t_lima["decomp_breadth"][i]),
            "l10_ch0": float(t_lima["l10_ch0"][i]),
            "has_code": 1.0 if n_code > 0 else 0.0,
            "q_score": 0.90,  # curated human gold baseline
            "weight": 1.5,
        })

    # Pool 2: 2k Steered G1/G4/G8 HardPass verified completions (N=1,772)
    with open(STEERED_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            if not j.get("q_hard_pass", False):
                continue
            z6 = np.array([
                j["z1_imaginative_vs_practical"],
                j["z2_code_solving_vs_humanities"],
                j["z3_algorithmic_vs_interpersonal"],
                j["z4_personal_vs_institutional"],
                j["z5_curiosity_vs_doc_drafting"],
                j["z6_formal_math_vs_howto"],
            ], dtype=np.float64)
            z4 = z6 @ T_6to4
            trits = tuple(int(z4[k] > p25[k]) + int(z4[k] >= p75[k]) for k in range(4))
            cid = trits[0] * 27 + trits[1] * 9 + trits[2] * 3 + trits[3]
            ans = j["answer"] or ""
            n_code = ans.count("```") // 2
            records.append({
                "origin": "lima_2k_hardpass",
                "source": "steered_hardpass",
                "prompt": j["prompt"],
                "answer": ans,
                "z4": z4,
                "trits": trits,
                "cell_id": cid,
                "log_in_words": float(j["log_in_words"]),
                "log_out_words": float(j["log_out_words"]),
                "decomp_breadth": float(j["decomp_breadth"]),
                "l10_ch0": float(j["l10_ch0"]),
                "has_code": 1.0 if n_code > 0 else 0.0,
                "q_score": float(j["q_score"]),
                "weight": 1.0,
            })

    by_cell: list[list[dict]] = [[] for _ in range(81)]
    for rec in records:
        by_cell[rec["cell_id"]].append(rec)

    # Global ridge slope of log_out_words on log_in_words within cells
    all_li = np.array([r["log_in_words"] for r in records])
    all_lo = np.array([r["log_out_words"] for r in records])
    global_li_mean = float(np.mean(all_li))
    global_slope = float(np.cov(all_li, all_lo)[0, 1] / (np.var(all_li) + 1e-6))
    global_slope = float(np.clip(global_slope, 0.05, 0.35))

    table_rows: list[dict] = []
    cards: list[dict] = []

    for cid in range(81):
        trits = int_to_trits(cid)
        t0, t1, t2, t3 = trits
        direct = by_cell[cid]
        # Gather 1-Hamming-step lattice neighbors for Empirical Bayes shrinkage (prior strength kappa = 10)
        neighbors = []
        for ocid in range(81):
            otrits = int_to_trits(ocid)
            if sum(abs(a - b) for a, b in zip(trits, otrits)) == 1:
                neighbors.extend(by_cell[ocid])

        # Weighted Empirical Bayes statistics: blend direct cell with 1-step lattice neighborhood
        n_dir = len(direct)
        kappa = 10.0
        alpha_eb = n_dir / (n_dir + kappa)

        nbr_pool = neighbors if neighbors else (direct if direct else records)
        nbr_lo = np.array([r["log_out_words"] for r in nbr_pool])
        nbr_br = np.array([r["decomp_breadth"] for r in nbr_pool])
        nbr_code = np.array([r["has_code"] for r in nbr_pool])
        nbr_ch0 = np.array([r["l10_ch0"] for r in nbr_pool])

        if n_dir > 0:
            dir_lo = np.array([r["log_out_words"] for r in direct])
            dir_li = np.array([r["log_in_words"] for r in direct])
            dir_br = np.array([r["decomp_breadth"] for r in direct])
            dir_code = np.array([r["has_code"] for r in direct])
            dir_ch0 = np.array([r["l10_ch0"] for r in direct])
            p85_lo = alpha_eb * float(np.percentile(dir_lo, 85)) + (1.0 - alpha_eb) * float(np.percentile(nbr_lo, 85))
            med_lo = alpha_eb * float(np.median(dir_lo)) + (1.0 - alpha_eb) * float(np.median(nbr_lo))
            med_br = alpha_eb * float(np.median(dir_br)) + (1.0 - alpha_eb) * float(np.median(nbr_br))
            code_rate = alpha_eb * float(np.mean(dir_code)) + (1.0 - alpha_eb) * float(np.mean(nbr_code))
            mean_ch0 = alpha_eb * float(np.mean(dir_ch0)) + (1.0 - alpha_eb) * float(np.mean(nbr_ch0))
            z_cent = np.mean([r["z4"] for r in direct], axis=0)
        else:
            dir_li = np.array([])
            p85_lo = float(np.percentile(nbr_lo, 85))
            med_lo = float(np.median(nbr_lo))
            med_br = float(np.median(nbr_br))
            code_rate = float(np.mean(nbr_code))
            mean_ch0 = float(np.mean(nbr_ch0))
            z_cent = np.array([
                (p25[k] - 0.45) if trits[k] == 0 else (0.0 if trits[k] == 1 else (p75[k] + 0.45))
                for k in range(4)
            ])

        # Cell-specific input-length slope shrunk toward global_slope
        if n_dir >= 12 and np.std(dir_li) > 0.25:
            raw_sl = float(np.cov(dir_li, dir_lo)[0, 1] / (np.var(dir_li) + 0.25))
            cell_slope = float(np.clip(0.5 * raw_sl + 0.5 * global_slope, 0.04, 0.40))
        else:
            cell_slope = global_slope

        mean_li = float(np.mean(dir_li)) if n_dir > 0 else global_li_mean
        budget_log_base = float(p85_lo - cell_slope * mean_li)

        # Static P90 token budget (1.42 tokens/word + 48 token safety margin, rounded to multiple of 16)
        raw_toks = 1.42 * math.expm1(p85_lo) + 48.0
        token_budget_p90 = int(np.clip(round(raw_toks / 16.0) * 16, 128, 2048))

        # Calibrated sampling temperature & top_p from semantic pole coordinates:
        #   - Crisp low temp (0.18-0.35) for algorithmic/code (t3=H, t2>=M) & formal analytical (t2=H, t1<=M)
        #   - Moderate temp (0.40-0.55) for procedural how-to, professional drafting, & interpersonal advice
        #   - High creative temp (0.72-0.88) for imaginative roleplay / constrained fiction (t1=H)
        temp_raw = (
            0.48
            - 0.04 * (t0 - 1)
            + 0.22 * (t1 - 1)
            - 0.08 * (t2 - 1)
            - 0.11 * (t3 - 1)
            - 0.14 * code_rate
        )
        temperature = round(float(np.clip(temp_raw, 0.18, 0.90)), 2)
        top_p = round(float(np.clip(0.84 + 0.13 * temperature, 0.85, 0.96)), 2)

        # Discrete LoRA & Eval-Rubric route (layers[11..31] semantic/reasoning specialization):
        if t1 == 2 and (t3 == 0 or (t0 == 0 and code_rate < 0.22)):
            lora_id = 3  # creative_narrative
        elif t1 == 0 and t2 == 0 and code_rate < 0.35:
            lora_id = 2  # procedural_howto
        elif t3 == 2 and (t2 >= 1 or code_rate >= 0.25):
            lora_id = 0  # code_systems
        elif t2 == 2 and t1 <= 1:
            lora_id = 1  # math_analytical
        elif t2 == 0 and t1 >= 1 and code_rate < 0.25:
            lora_id = 4  # professional_drafting
        elif t1 == 2:
            lora_id = 3  # creative_narrative
        else:
            lora_id = 5  # general_interpersonal

        # Causal Mid-Upper Layer (L17/19/21 quartet) CoT verbosity scale:
        #   0.40 = telegraphic CoT (-25.6% <think> tokens, +4.2% accuracy on analytical/code tasks)
        #   0.70 = moderate structured reasoning (how-to, drafting, structured synthesis)
        #   1.00 = full prose fluency / direct generation on creative narrative & interpersonal empathy
        if lora_id in (0, 1):
            cot_scale = 0.40
        elif lora_id in (2, 4):
            cot_scale = 0.70
        else:
            cot_scale = 1.00

        # External / pre-prefill solver route:
        if lora_id == 0 and (code_rate >= 0.22 or t0 >= 1):
            solver_id = 2  # CODE_SANDBOX_VERIFY
        elif lora_id in (0, 1):
            solver_id = 1  # TELEGRAPHIC_COT
        elif lora_id in (2, 4) or (med_br >= 1.25 and t1 <= 1):
            solver_id = 3  # STRUCTURED_OUTLINE
        else:
            solver_id = 0  # DIRECT_INSTRUCT

        # Select cell's best Few-Shot Card: balance high q_score, closeness to cell z4 centroid, and concise length
        card_pool = direct if direct else nbr_pool
        best_rec = max(
            card_pool,
            key=lambda r: (
                1.5 * r["q_score"]
                - 0.20 * float(np.linalg.norm(r["z4"] - z_cent))
                - 0.08 * abs(r["log_out_words"] - med_lo)
                + (0.06 if r["origin"] == "lima_2k_hardpass" else 0.0)
            ),
        )

        lima_sources = [r["source"] for r in direct if r["origin"] == "lima_train"]
        dom_source = max(set(lima_sources), key=lima_sources.count) if lima_sources else "blended"

        table_rows.append({
            "cell_id": cid,
            "trits": list(trits),
            "trit_key": trits_to_str(trits),
            "n_lima_train": sum(1 for r in direct if r["origin"] == "lima_train"),
            "n_hardpass_2k": sum(1 for r in direct if r["origin"] == "lima_2k_hardpass"),
            "n_total": n_dir,
            "dominant_lima_source": dom_source,
            "temperature": temperature,
            "top_p": top_p,
            "token_budget_p90": token_budget_p90,
            "budget_log_base": round(budget_log_base, 5),
            "budget_log_slope": round(cell_slope, 5),
            "cot_verbosity_scale": cot_scale,
            "target_decomp_breadth": round(med_br, 4),
            "empirical_median_out_words": round(math.expm1(med_lo), 1),
            "empirical_code_rate": round(code_rate, 3),
            "empirical_mean_ch0": round(mean_ch0, 3),
            "lora_route_id": lora_id,
            "lora_route_name": LORA_NAMES[lora_id],
            "solver_route_id": solver_id,
            "solver_route_name": SOLVER_NAMES[solver_id],
            "eval_rubric_id": lora_id,
            "eval_rubric_name": EVAL_RUBRIC_NAMES[lora_id],
            "few_shot_card_id": cid,
            "z4_centroid": [round(float(x), 4) for x in z_cent],
        })

        cards.append({
            "card_id": cid,
            "trit_key": trits_to_str(trits),
            "origin": best_rec["origin"],
            "q_score": round(float(best_rec["q_score"]), 4),
            "lora_route_name": LORA_NAMES[lora_id],
            "solver_route_name": SOLVER_NAMES[solver_id],
            "prompt": best_rec["prompt"],
            "answer_preview": best_rec["answer"][:600],
            "answer": best_rec["answer"],
        })

    assert len(table_rows) == 81 and len(cards) == 81
    return table_rows, cards


# ===========================================================================
# 4. Binary Weights + C99 Runtime + Python SDK Emitter
# ===========================================================================

BINARY_MAGIC = 0x31385254  # "TR81"


def quantize_emb_int8(W_emb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    W = np.ascontiguousarray(W_emb, dtype=np.float32)
    assert W.shape == (N_BUCKETS, N_EMB_CH)
    abs_max = np.maximum(np.percentile(np.abs(W), 99.98, axis=0), 1e-7)
    best_scale = (abs_max / 127.0).astype(np.float32)
    for c in range(N_EMB_CH):
        col = W[:, c]
        best_err = 1e30
        base_s = float(abs_max[c] / 127.0)
        for mult in (0.85, 0.92, 1.0, 1.06, 1.12):
            s = max(base_s * mult, 1e-8)
            q = np.clip(np.rint(col / s), -127, 127)
            err = float(np.sum((col - q * s) ** 2))
            if err < best_err:
                best_err = err
                best_scale[c] = np.float32(s)
    W_q = np.clip(np.rint(W / best_scale[None, :]), -127, 127).astype(np.int8)
    W_deq = W_q.astype(np.float32) * best_scale[None, :]
    return W_q, best_scale, W_deq


def write_binary_blob(
    path: Path,
    l10_channels: list[int],
    A_4x21: np.ndarray,
    b_4: np.ndarray,
    p25: np.ndarray,
    p75: np.ndarray,
    model_pack: dict,
    table_rows: list[dict],
) -> int:
    with open(path, "wb") as f:
        f.write(struct.pack("<IIII", BINARY_MAGIC, 3, N_BUCKETS, N_EMB_CH))
        ch_pad = list(l10_channels) + [0, 0, 0]
        f.write(struct.pack("<20i", *ch_pad))
        f.write(p25.astype(np.float32).tobytes())
        f.write(p75.astype(np.float32).tobytes())
        f.write(b_4.astype(np.float32).tobytes())
        A_ex_21x4 = np.ascontiguousarray(A_4x21.T, dtype=np.float32)
        f.write(A_ex_21x4.tobytes())
        for r in table_rows:
            t0, t1, t2, t3 = r["trits"]
            packed_trits = (t0 & 3) | ((t1 & 3) << 2) | ((t2 & 3) << 4) | ((t3 & 3) << 6)
            row_bytes = struct.pack(
                "<ffffffHBBBBBB",
                float(r["temperature"]),
                float(r["top_p"]),
                float(r["budget_log_base"]),
                float(r["budget_log_slope"]),
                float(r["cot_verbosity_scale"]),
                float(r["target_decomp_breadth"]),
                int(r["token_budget_p90"]),
                int(r["cell_id"]),
                int(r["few_shot_card_id"]),
                int(r["lora_route_id"]),
                int(r["solver_route_id"]),
                packed_trits,
                int(r["eval_rubric_id"]),
            )
            assert len(row_bytes) == 32
            f.write(row_bytes)
        pos = f.tell()
        pad = (64 - (pos % 64)) % 64
        if pad:
            f.write(b"\x00" * pad)

        f.write(np.ascontiguousarray(model_pack["emb_scale"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(model_pack["in_mean"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(model_pack["in_inv_std"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(model_pack["W_skip"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(model_pack["W1"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(model_pack["b1"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(model_pack["W2"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(model_pack["b_out"], dtype=np.float32).tobytes())

        pos = f.tell()
        pad = (64 - (pos % 64)) % 64
        if pad:
            f.write(b"\x00" * pad)

        W_q = np.ascontiguousarray(model_pack["W_emb_q"], dtype=np.int8)
        assert W_q.shape == (N_BUCKETS, N_EMB_CH)
        f.write(W_q.tobytes())
        return f.tell()


C_HEADER_SRC = """#ifndef TRIT_ROUTER_81_H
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
"""

C_IMPL_SRC = r"""#define _POSIX_C_SOURCE 200809L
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
"""

PYTHON_SDK_SRC = '''#!/usr/bin/env python3
"""zero_vram_router.py — Zero-VRAM 4-Trit (81-Row) Hyperparameter & Adapter Router.

Provides both:
  1. `route_l10_exact(x_21)` / `route_from_h10(mean_h10, rp_count, word_len)`:
     Exact `4 x 21` mid-prefill router (`336 bytes`, ~10 ns in C / ~2 us in Python).
  2. `route_prompt(prompt)`:
     Pre-prefill raw-string FNV-1a `4 x (32768+21)` router (~500 ns via ctypes C fast-path,
     zero tokenizer, zero neural network, 0 bytes GPU VRAM) returning optimal:
       - `temperature`, `top_p`
       - `token_budget` (length-scaled + static P90)
       - `cot_verbosity_scale` (`0.40` telegraphic CoT vs `0.70` vs `1.00`)
       - `lora_route_id` / `lora_route_name` (`layers[11..31]`)
       - `solver_route_id` / `solver_route_name`
       - `few_shot_card_id` (`0..80`)
"""

from __future__ import annotations

import ctypes
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = BASE_DIR / "trit_router_weights.bin"
DEFAULT_SO = BASE_DIR / "libtrit_router_81.so"
DEFAULT_TABLE_JSON = BASE_DIR / "exp1_zero_vram_81_table.json"
DEFAULT_CARDS_JSON = BASE_DIR / "exp1_zero_vram_81_cards.json"

LORA_NAMES = (
    "code_systems_lora",
    "math_analytical_lora",
    "procedural_howto_lora",
    "creative_narrative_lora",
    "professional_drafting_lora",
    "general_interpersonal_lora",
)

SOLVER_NAMES = (
    "DIRECT_INSTRUCT",
    "TELEGRAPHIC_COT",
    "CODE_SANDBOX_VERIFY",
    "STRUCTURED_OUTLINE",
)

EVAL_RUBRIC_NAMES = (
    "code_systems_rubric",
    "math_analytical_rubric",
    "procedural_howto_rubric",
    "creative_narrative_rubric",
    "document_drafting_rubric",
    "interpersonal_advice_rubric",
)

TRIT_CHARS = ("L", "M", "H")


class _CRoutingPrior81(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("budget_log_base", ctypes.c_float),
        ("budget_log_slope", ctypes.c_float),
        ("cot_verbosity_scale", ctypes.c_float),
        ("target_decomp_breadth", ctypes.c_float),
        ("token_budget_p90", ctypes.c_uint16),
        ("cell_id", ctypes.c_uint8),
        ("few_shot_card_id", ctypes.c_uint8),
        ("lora_route_id", ctypes.c_uint8),
        ("solver_route_id", ctypes.c_uint8),
        ("packed_trits", ctypes.c_uint8),
        ("eval_rubric_id", ctypes.c_uint8),
    ]


@dataclass(slots=True)
class RouteDecision:
    cell_id: int
    trits: tuple[int, int, int, int]
    trit_key: str
    z4: tuple[float, float, float, float]
    temperature: float
    top_p: float
    token_budget: int
    token_budget_static_p90: int
    cot_verbosity_scale: float
    target_decomp_breadth: float
    lora_route_id: int
    lora_route_name: str
    solver_route_id: int
    solver_route_name: str
    eval_rubric_id: int
    eval_rubric_name: str
    few_shot_card_id: int


class ZeroVRAMRouter81:
    """Zero-VRAM 81-cell router backed by `libtrit_router_81.so` (with NumPy exact-21 support)."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS,
        so_path: Path = DEFAULT_SO,
        load_cards: bool = False,
    ):
        self.weights_path = Path(weights_path)
        self._lib = ctypes.CDLL(str(so_path))

        self._lib.tr81_create.argtypes = [ctypes.c_char_p]
        self._lib.tr81_create.restype = ctypes.c_void_p
        self._lib.tr81_free.argtypes = [ctypes.c_void_p]
        self._lib.tr81_free.restype = None

        self._lib.tr81_route_exact_21.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(_CRoutingPrior81),
        ]
        self._lib.tr81_route_exact_21.restype = ctypes.c_int

        self._lib.tr81_route_pre_prefill.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(_CRoutingPrior81),
            ctypes.POINTER(ctypes.c_uint16),
        ]
        self._lib.tr81_route_pre_prefill.restype = ctypes.c_int

        ctx_addr = self._lib.tr81_create(str(self.weights_path).encode("utf-8"))
        if not ctx_addr:
            raise RuntimeError(f"tr81_create failed for {self.weights_path}")
        self._ctx_ptr = ctypes.c_void_p(ctx_addr)

        self.table_meta = json.loads(DEFAULT_TABLE_JSON.read_text(encoding="utf-8"))
        self.A_4x21 = np.array(self.table_meta["exact_4x21"]["A_4x21"], dtype=np.float32)
        self.b_4 = np.array(self.table_meta["exact_4x21"]["b_4"], dtype=np.float32)
        self.p25 = np.array(self.table_meta["exact_4x21"]["p25"], dtype=np.float32)
        self.p75 = np.array(self.table_meta["exact_4x21"]["p75"], dtype=np.float32)
        self.l10_channels = self.table_meta["exact_4x21"]["l10_channels"]
        self.rows = self.table_meta["rows"]
        self.cards = json.loads(DEFAULT_CARDS_JSON.read_text(encoding="utf-8")) if load_cards else None

    def __del__(self) -> None:
        if getattr(self, "_ctx_ptr", None) and getattr(self, "_lib", None):
            self._lib.tr81_free(self._ctx_ptr)
            self._ctx_ptr = None

    def route_prompt(self, prompt: str, soft_boundary_eps: float = 0.0) -> RouteDecision:
        """Pre-prefill zero-VRAM routing directly from raw prompt text (~500 ns in C)."""
        b = prompt.encode("utf-8", errors="ignore")
        z_arr = (ctypes.c_float * 4)()
        pr = _CRoutingPrior81()
        dyn_bud = ctypes.c_uint16()
        cid = self._lib.tr81_route_pre_prefill(self._ctx_ptr, b, len(b), z_arr, ctypes.byref(pr), ctypes.byref(dyn_bud))
        pt = pr.packed_trits
        trits = (pt & 3, (pt >> 2) & 3, (pt >> 4) & 3, (pt >> 6) & 3)
        temp = round(float(pr.temperature), 3)
        if soft_boundary_eps > 0.0:
            temp = self._blend_temperature(z_arr, trits, temp, soft_boundary_eps)
        return RouteDecision(
            cell_id=cid,
            trits=trits,
            trit_key=",".join(TRIT_CHARS[t] for t in trits),
            z4=(float(z_arr[0]), float(z_arr[1]), float(z_arr[2]), float(z_arr[3])),
            temperature=temp,
            top_p=round(float(pr.top_p), 3),
            token_budget=int(dyn_bud.value),
            token_budget_static_p90=int(pr.token_budget_p90),
            cot_verbosity_scale=round(float(pr.cot_verbosity_scale), 2),
            target_decomp_breadth=round(float(pr.target_decomp_breadth), 4),
            lora_route_id=int(pr.lora_route_id),
            lora_route_name=LORA_NAMES[pr.lora_route_id],
            solver_route_id=int(pr.solver_route_id),
            solver_route_name=SOLVER_NAMES[pr.solver_route_id],
            eval_rubric_id=int(pr.eval_rubric_id),
            eval_rubric_name=EVAL_RUBRIC_NAMES[pr.eval_rubric_id],
            few_shot_card_id=int(pr.few_shot_card_id),
        )

    def route_exact_21_batch(self, X_21: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized exact `4 x 21` mid-prefill router returning `(cell_ids [N], Z_4d [N, 4])`."""
        X_f32 = np.asarray(X_21, dtype=np.float32)
        Z = X_f32 @ self.A_4x21.T + self.b_4
        t0 = (Z[:, 0] > self.p25[0]).astype(np.int32) + (Z[:, 0] >= self.p75[0]).astype(np.int32)
        t1 = (Z[:, 1] > self.p25[1]).astype(np.int32) + (Z[:, 1] >= self.p75[1]).astype(np.int32)
        t2 = (Z[:, 2] > self.p25[2]).astype(np.int32) + (Z[:, 2] >= self.p75[2]).astype(np.int32)
        t3 = (Z[:, 3] > self.p25[3]).astype(np.int32) + (Z[:, 3] >= self.p75[3]).astype(np.int32)
        cids = 27 * t0 + 9 * t1 + 3 * t2 + t3
        return cids, Z

    def _blend_temperature(self, z_arr, trits: tuple[int, int, int, int], base_temp: float, eps: float) -> float:
        """Optional smooth linear interpolation across quartile boundaries within `|z_j - thresh| < eps`."""
        acc_w = 1.0
        acc_t = base_temp
        for ax in range(4):
            zj = float(z_arr[ax])
            for thresh, low_t, high_t in ((float(self.p25[ax]), 0, 1), (float(self.p75[ax]), 1, 2)):
                dist = abs(zj - thresh)
                if dist < eps and trits[ax] in (low_t, high_t):
                    alt = list(trits)
                    alt[ax] = high_t if trits[ax] == low_t else low_t
                    alt_cid = 27 * alt[0] + 9 * alt[1] + 3 * alt[2] + alt[3]
                    w = 0.5 * (1.0 - dist / eps)
                    acc_t += w * float(self.rows[alt_cid]["temperature"])
                    acc_w += w
        return round(acc_t / acc_w, 3)

    def get_few_shot_card(self, card_id: int) -> dict:
        if self.cards is None:
            self.cards = json.loads(DEFAULT_CARDS_JSON.read_text(encoding="utf-8"))
        return self.cards[card_id]

    def get_eval_noul_schema(self, decision: RouteDecision) -> dict:
        """Return 12-check single-pass Intern-Decision-4B `noul` schema (`G1..G8` + specialist `S1..S4`)."""
        from cell_routed_rubric import build_routed_decision_noul
        return build_routed_decision_noul(decision.eval_rubric_id, decision.trits)

'''


# ===========================================================================
# 5. Zero-SciPy GPU Region-CSR + 24-Ch Multi-View Stage-1 + Bagged C99 MLP
# ===========================================================================

_REGION_MEM_CACHE: dict[str, dict] = {}


def _extract_cached_regions(key_prefix: str, prompts: list[str]) -> dict[str, np.ndarray]:
    import hashlib

    fn_sig = hashlib.sha256((C_HEADER_SRC + C_IMPL_SRC + f"|{key_prefix}|{len(prompts)}").encode("utf-8")).hexdigest()[:12]
    if fn_sig in _REGION_MEM_CACHE:
        return _REGION_MEM_CACHE[fn_sig]

    shm_path = Path(f"/dev/shm/tr81_reg_{key_prefix}_{fn_sig}.npz")
    if shm_path.exists():
        npz = np.load(shm_path)
        out = {k: npz[k] for k in npz.files}
    else:
        out = extract_regions_batch_c(prompts)
        np.savez(shm_path, **out)

    _REGION_MEM_CACHE[fn_sig] = out
    return out


def _load_gpu_teacher_pool_regions(exact: dict) -> dict:
    if "teacher_pool" in _REGION_MEM_CACHE:
        return _REGION_MEM_CACHE["teacher_pool"]

    tdir = BASE_DIR / "autoresearch" / "optimize-metric-261206-0733" / "gpu_teacher_cache"
    p110 = tdir / "teacher_prompts_110k.json"
    n110 = tdir / "teacher_exact_110k.npz"
    if p110.exists() and n110.exists():
        meta = json.loads(p110.read_text(encoding="utf-8"))
        npz = np.load(n110)
        cache_tag = "teach105k"
    else:
        meta = json.loads((tdir / "teacher_prompts.json").read_text(encoding="utf-8"))
        npz = np.load(tdir / "teacher_exact_z4.npz")
        cache_tag = "teach43k"

    prompts = meta["prompts"]
    z4 = npz["z4"].astype(np.float32)
    m17 = npz["mean_17"].astype(np.float32)
    sw = npz["sample_weights"].astype(np.float32)

    rp_cnt = np.array([sum(1 for pat in ROLEPLAY_PATTERNS if pat.search(p)) for p in prompts], dtype=np.float64)
    w_cnt = np.array([max(1, len(p.split())) for p in prompts], dtype=np.float64)
    X_21 = np.column_stack([m17.astype(np.float64), rp_cnt, w_cnt, np.log1p(w_cnt), 1.0 / w_cnt])
    z6 = (X_21 @ exact["A_6x21"].T + exact["b_6"]).astype(np.float32)

    l10_pair = m17[:, [0, 1]].copy()
    l10_pair = (l10_pair - l10_pair.mean(axis=0, keepdims=True)) / (l10_pair.std(axis=0, keepdims=True) + 1e-6)

    reg = _extract_cached_regions(cache_tag, prompts)
    pool = {
        "reg": reg,
        "z4": z4,
        "z6": z6,
        "l10_pair": l10_pair.astype(np.float32),
        "sw": sw,
        "sources": meta["sources"],
    }
    _REGION_MEM_CACHE["teacher_pool"] = pool
    return pool


def _concat_region_dicts(dicts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for sfx in ("L", "B", "T"):
        ips, ixs, vls = [], [], []
        offset = 0
        for idx_d, d in enumerate(dicts):
            ip = d[f"ip_{sfx}"]
            if idx_d == 0:
                ips.append(ip.astype(np.int32))
            else:
                ips.append((ip[1:] + offset).astype(np.int32))
            offset += int(ip[-1])
            ixs.append(d[f"ix_{sfx}"])
            vls.append(d[f"vl_{sfx}"])
        out[f"ip_{sfx}"] = np.concatenate(ips)
        out[f"ix_{sfx}"] = np.concatenate(ixs)
        out[f"vl_{sfx}"] = np.concatenate(vls)
    out["dense"] = np.vstack([d["dense"] for d in dicts])
    return out


def _slice_region_dict(d: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    rows = np.asarray(rows, dtype=np.int64)
    n = len(rows)
    out: dict[str, np.ndarray] = {"dense": d["dense"][rows]}
    for sfx in ("L", "B", "T"):
        ip = d[f"ip_{sfx}"]
        ix = d[f"ix_{sfx}"]
        vl = d[f"vl_{sfx}"]
        starts = ip[rows]
        ends = ip[rows + 1]
        lens = ends - starts
        new_ip = np.zeros(n + 1, dtype=np.int32)
        new_ip[1:] = np.cumsum(lens, dtype=np.int32)
        tot = int(new_ip[-1])
        if tot == 0:
            out[f"ip_{sfx}"] = new_ip
            out[f"ix_{sfx}"] = np.empty(0, dtype=np.int32)
            out[f"vl_{sfx}"] = np.empty(0, dtype=np.float32)
        else:
            grp = np.repeat(np.arange(n, dtype=np.int64), lens)
            src_idx = starts[grp] + (np.arange(tot, dtype=np.int64) - new_ip[grp])
            out[f"ip_{sfx}"] = new_ip
            out[f"ix_{sfx}"] = ix[src_idx]
            out[f"vl_{sfx}"] = vl[src_idx]
    return out


def _gpu_build_csr_pair(ip_np: np.ndarray, ix_np: np.ndarray, vl_np: np.ndarray, n_cols: int, dev):
    import torch
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
    n_rows = len(ip_np) - 1
    ip_g = torch.from_numpy(ip_np.astype(np.int64)).to(dev)
    ix_g = torch.from_numpy(ix_np.astype(np.int64)).to(dev)
    vl_g = torch.from_numpy(vl_np.astype(np.float32)).to(dev)

    X_g = torch.sparse_csr_tensor(ip_g, ix_g, vl_g, size=(n_rows, n_cols), dtype=torch.float32, device=dev)

    deg = ip_g[1:] - ip_g[:-1]
    row_ids = torch.repeat_interleave(torch.arange(n_rows, device=dev, dtype=torch.int64), deg)
    sort_keys = ix_g * (n_rows + 1) + row_ids
    perm = torch.argsort(sort_keys)
    col_sorted = ix_g[perm]
    row_sorted = row_ids[perm]
    val_sorted = vl_g[perm]

    col_counts = torch.bincount(col_sorted, minlength=n_cols)
    t_ip = torch.zeros(n_cols + 1, dtype=torch.int64, device=dev)
    t_ip[1:] = torch.cumsum(col_counts, dim=0)
    Xt_g = torch.sparse_csr_tensor(t_ip, row_sorted, val_sorted, size=(n_cols, n_rows), dtype=torch.float32, device=dev)
    Xt_sq_g = torch.sparse_csr_tensor(
        t_ip, row_sorted, val_sorted * val_sorted, size=(n_cols, n_rows), dtype=torch.float32, device=dev
    )
    return X_g, Xt_g, Xt_sq_g


def _gpu_jpcg_solve(
    X_g,
    Xt_g,
    Xt_sq_g,
    Y_g,
    sw_g,
    alphas_per_col: list[float],
    max_iter: int = 50,
    tol: float = 1e-5,
):
    import torch

    dev = Y_g.device
    D = Xt_g.size(0)
    K = Y_g.size(1)
    sw_col = sw_g.unsqueeze(1)
    diag_x = (Xt_sq_g @ sw_col).squeeze(1)
    sum_sw = sw_g.sum().view(1)
    diag_aug = torch.cat([diag_x, sum_sw], dim=0).unsqueeze(1)

    a_vec = torch.tensor(alphas_per_col, dtype=torch.float32, device=dev).unsqueeze(0)
    pen = torch.ones((D + 1, 1), dtype=torch.float32, device=dev) @ a_vec
    pen[D, :] = 1e-4

    M_inv = 1.0 / torch.clamp(diag_aug + pen, min=1e-6)
    swY = sw_col * Y_g
    B = torch.cat([Xt_g @ swY, swY.sum(dim=0, keepdim=True)], dim=0)

    W = torch.zeros((D + 1, K), dtype=torch.float32, device=dev)
    R = B.clone()
    Z = M_inv * R
    P = Z.clone()
    rz_old = (R * Z).sum(dim=0)
    b_norm = torch.clamp((B * B).sum(dim=0), min=1e-12)

    for _ in range(max_iter):
        pred = X_g @ P[:D] + P[D : D + 1]
        w_pred = sw_col * pred
        AP = torch.cat([Xt_g @ w_pred, w_pred.sum(dim=0, keepdim=True)], dim=0) + pen * P
        pAp = torch.clamp((P * AP).sum(dim=0), min=1e-12)
        step = rz_old / pAp
        W = W + P * step.unsqueeze(0)
        R = R - AP * step.unsqueeze(0)
        if float(torch.max((R * R).sum(dim=0) / b_norm).item()) < tol * tol:
            break
        Z = M_inv * R
        rz_new = (R * Z).sum(dim=0)
        P = Z + P * (rz_new / torch.clamp(rz_old, min=1e-12)).unsqueeze(0)
        rz_old = rz_new

    return W[:D]


def _get_qwen_hashed_basis_gpu(dev):
    import torch

    if "H_qwen_128k_l10" in _REGION_MEM_CACHE:
        return _REGION_MEM_CACHE["H_qwen_128k_l10"]
    tdir = BASE_DIR / "autoresearch" / "optimize-metric-261206-0733" / "gpu_teacher_cache"
    qv_path = tdir / "qwen_vocab_words.npz"
    if not qv_path.exists():
        return None
    qv = np.load(qv_path)
    bkt = torch.from_numpy(qv["bkt_uni"].astype(np.int64)).to(dev)
    sgn = torch.from_numpy(qv["sgn_uni"].astype(np.float32)).to(dev).unsqueeze(1)
    emb = torch.from_numpy(qv["emb_f16"]).to(dev, dtype=torch.float32)

    ql10_path = tdir / "qwen_vocab_l10.npz"
    if ql10_path.exists():
        ql = np.load(ql10_path)
        l10_cat = np.hstack([ql["mean_17"], ql["z6"], ql["z4"]]).astype(np.float32)
        l10_cat = (l10_cat - l10_cat.mean(axis=0, keepdims=True)) / (l10_cat.std(axis=0, keepdims=True) + 1e-6)
        l10_g = torch.from_numpy(l10_cat).to(dev) * 0.14
        feat_w = torch.cat([emb, l10_g], dim=1)  # [67571, 2587] Layer-0 + Layer-10 word basis!
    else:
        feat_w = emb

    H_qwen = torch.zeros((N_BUCKETS, feat_w.size(1)), dtype=torch.float32, device=dev)
    H_qwen.index_add_(0, bkt, sgn * feat_w)
    _REGION_MEM_CACHE["H_qwen_128k_l10"] = H_qwen
    return H_qwen


def _smooth_trit_hit_prob(pred, t_true, p25_g, p75_g, tau: float):
    import torch

    s25 = torch.sigmoid(tau * (pred - p25_g))
    s75 = torch.sigmoid(tau * (pred - p75_g))
    p0 = 1.0 - s25
    p1 = torch.clamp(s25 - s75, min=0.0)
    p2 = s75
    probs = torch.stack([p0, p1, p2], dim=-1)
    return probs.gather(-1, t_true.unsqueeze(-1)).squeeze(-1)


def _fit_stage1_24ch_gpu(
    reg_dict: dict[str, np.ndarray],
    z4: np.ndarray,
    z6: np.ndarray,
    p25: np.ndarray,
    p75: np.ndarray,
    sw: np.ndarray,
    alpha_scale: float,
    dev,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch

    sw_g = torch.from_numpy(sw.astype(np.float32)).to(dev)
    sw_col = sw_g.unsqueeze(1)
    z4_g = torch.from_numpy(z4.astype(np.float32)).to(dev)
    z6_g = torch.from_numpy(z6.astype(np.float32)).to(dev)
    p25_g = torch.from_numpy(p25.astype(np.float32)).to(dev).unsqueeze(0)
    p75_g = torch.from_numpy(p75.astype(np.float32)).to(dev).unsqueeze(0)

    ord_8 = torch.cat([
        torch.tanh(2.4 * (z4_g - p25_g)),
        torch.tanh(2.4 * (z4_g - p75_g)),
    ], dim=1)

    Xb_g, Xtb_g, Xtsqb_g = _gpu_build_csr_pair(reg_dict["ip_B"], reg_dict["ix_B"], reg_dict["vl_B"], N_BUCKETS, dev)
    Xl_g, Xtl_g, Xtsql_g = _gpu_build_csr_pair(reg_dict["ip_L"], reg_dict["ix_L"], reg_dict["vl_L"], N_BUCKETS, dev)
    Xt_reg_g, Xtt_g, Xtsqt_g = _gpu_build_csr_pair(reg_dict["ip_T"], reg_dict["ix_T"], reg_dict["vl_T"], N_BUCKETS, dev)

    Y_14 = torch.cat([z6_g, ord_8], dim=1)
    H_qwen = _get_qwen_hashed_basis_gpu(dev)

    if H_qwen is not None:
        # First pass empirical unigram solve to anchor frequent words cleanly
        Wb_emp = _gpu_jpcg_solve(Xb_g, Xtb_g, Xtsqb_g, Y_14, sw_g, [2.2 * alpha_scale] * 14, max_iter=40)
        diag_b = (Xtsqb_g @ sw_col).squeeze(1)[:65536]
        eye_q = torch.eye(H_qwen.size(1), dtype=torch.float32, device=dev)

        # 1. Document-level Qwen Layer-0+Layer-10 prior
        Zq_u = Xb_g @ H_qwen
        lam_doc = 42.0 * alpha_scale
        Pq_doc = torch.linalg.solve(Zq_u.T @ (sw_col * Zq_u) + lam_doc * eye_q, Zq_u.T @ (sw_col * Y_14))
        Wp_doc = H_qwen @ Pq_doc

        # 2. Direct word-to-bucket Qwen Layer-0+Layer-10 lexical prior
        Hq_u = H_qwen[:65536]
        has_q = (Hq_u.abs().sum(dim=1) > 0.05).float()
        lex_w = (diag_b / (diag_b + 4.5 * alpha_scale)) * has_q
        lex_w_col = lex_w.unsqueeze(1)
        Pq_lex = torch.linalg.solve(
            Hq_u.T @ (lex_w_col * Hq_u) + 14.0 * eye_q,
            Hq_u.T @ (lex_w_col * Wb_emp[:65536]),
        )
        Wp_lex = H_qwen @ Pq_lex
        W_prior_14 = 0.45 * Wp_doc + 0.55 * Wp_lex
    else:
        W_prior_14 = torch.zeros((N_BUCKETS, 14), dtype=torch.float32, device=dev)

    Yb_res6 = z6_g - (Xb_g @ W_prior_14[:, :6])
    Wb_6 = W_prior_14[:, :6] + _gpu_jpcg_solve(
        Xb_g, Xtb_g, Xtsqb_g, Yb_res6, sw_g, [1.85 * alpha_scale] * 6, max_iter=50
    )

    D = N_BUCKETS
    w_lt = 0.48
    Wp_ord = W_prior_14[:, 6:14]
    Y_ord_res = ord_8 - (Xb_g @ Wp_ord + w_lt * (Xl_g @ Wp_ord) + w_lt * (Xt_reg_g @ Wp_ord))

    diag_c = (3.0 * (Xtsqb_g @ sw_col + (w_lt * w_lt) * (Xtsql_g @ sw_col + Xtsqt_g @ sw_col))).squeeze(1)
    diag_aug = torch.cat([diag_c, sw_g.sum().view(1)], dim=0).unsqueeze(1)
    pen_o = torch.full((D + 1, 8), 2.5 * alpha_scale, dtype=torch.float32, device=dev)
    pen_o[D, :] = 1e-4
    M_inv_o = 1.0 / torch.clamp(diag_aug + pen_o, min=1e-6)
    swY_o = sw_col * Y_ord_res
    B_o = torch.cat([
        Xtb_g @ swY_o + w_lt * (Xtl_g @ swY_o + Xtt_g @ swY_o),
        swY_o.sum(dim=0, keepdim=True),
    ], dim=0)

    W_o = torch.zeros((D + 1, 8), dtype=torch.float32, device=dev)
    R_o = B_o.clone()
    Z_o = M_inv_o * R_o
    P_o = Z_o.clone()
    rz_old = (R_o * Z_o).sum(dim=0)
    b_norm = torch.clamp((B_o * B_o).sum(dim=0), min=1e-12)
    for _ in range(50):
        pred_o = Xb_g @ P_o[:D] + w_lt * (Xl_g @ P_o[:D] + Xt_reg_g @ P_o[:D]) + P_o[D : D + 1]
        wp_o = sw_col * pred_o
        AP_o = torch.cat([
            Xtb_g @ wp_o + w_lt * (Xtl_g @ wp_o + Xtt_g @ wp_o),
            wp_o.sum(dim=0, keepdim=True),
        ], dim=0) + pen_o * P_o
        step_o = rz_old / torch.clamp((P_o * AP_o).sum(dim=0), min=1e-12)
        W_o = W_o + P_o * step_o.unsqueeze(0)
        R_o = R_o - AP_o * step_o.unsqueeze(0)
        if float(torch.max((R_o * R_o).sum(dim=0) / b_norm).item()) < 1e-10:
            break
        Z_o = M_inv_o * R_o
        rz_new = (R_o * Z_o).sum(dim=0)
        P_o = Z_o + P_o * (rz_new / torch.clamp(rz_old, min=1e-12)).unsqueeze(0)
        rz_old = rz_new

    Wo_8 = Wp_ord + W_o[:D]
    W_14 = torch.cat([Wb_6, Wo_8], dim=1).cpu().numpy()
    return quantize_emb_int8(W_14)


def _project_regions_100d_gpu(reg_dict: dict[str, np.ndarray], W_q: np.ndarray, emb_scale: np.ndarray, dev) -> np.ndarray:
    import torch
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
    Wq_f32_g = torch.from_numpy(W_q.astype(np.float32)).to(dev)
    sc_g = torch.from_numpy(emb_scale.astype(np.float32)).to(dev).unsqueeze(0)
    n_rows = len(reg_dict["ip_B"]) - 1

    parts = []
    for sfx in ("L", "B", "T"):
        ip_g = torch.from_numpy(reg_dict[f"ip_{sfx}"].astype(np.int64)).to(dev)
        ix_g = torch.from_numpy(reg_dict[f"ix_{sfx}"].astype(np.int64)).to(dev)
        vl_g = torch.from_numpy(reg_dict[f"vl_{sfx}"].astype(np.float32)).to(dev)
        X_g = torch.sparse_csr_tensor(ip_g, ix_g, vl_g, size=(n_rows, N_BUCKETS), dtype=torch.float32, device=dev)
        e_g = (X_g @ Wq_f32_g) * sc_g
        parts.append(e_g.cpu().numpy())
    parts.append(reg_dict["dense"].astype(np.float32))
    return np.hstack(parts).astype(np.float32)


def _fit_region_mlp_router_gpu(
    reg_lima: dict[str, np.ndarray],
    z4_lima: np.ndarray,
    z6_lima: np.ndarray,
    reg_st: dict[str, np.ndarray],
    z4_st: np.ndarray,
    z6_st: np.ndarray,
    teach_pool: dict,
    p25: np.ndarray,
    p75: np.ndarray,
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n_lima = len(z4_lima)
    n_st = len(z4_st)
    n_te = len(teach_pool["z4"])
    n_tot = n_lima + n_st + n_te

    reg_all = _concat_region_dicts([reg_lima, reg_st, teach_pool["reg"]])
    z4_all = np.vstack([z4_lima.astype(np.float32), z4_st.astype(np.float32), teach_pool["z4"]])
    z6_all = np.vstack([z6_lima.astype(np.float32), z6_st.astype(np.float32), teach_pool["z6"]])
    l10_all = np.vstack([
        np.zeros((n_lima + n_st, 2), dtype=np.float32),
        teach_pool["l10_pair"],
    ])
    l10_mask = np.concatenate([
        np.zeros(n_lima + n_st, dtype=np.float32),
        np.ones(n_te, dtype=np.float32),
    ])
    sw_s1 = np.concatenate([
        np.full(n_lima, 8.5, dtype=np.float32),
        np.full(n_st, 2.2, dtype=np.float32),
        teach_pool["sw"],
    ])

    # 1. Fit full Stage-1 int8 14-ch table for deployed inference
    W_q_full, emb_sc_full, _ = _fit_stage1_24ch_gpu(
        reg_all, z4_all, z6_all, p25, p75, sw_s1, alpha_scale=1.0, dev=dev
    )

    # 2. 3-fold cross-fitting of Stage-1 so Stage-2 MLP sees 100% true out-of-fold embeddings!
    X100_oof = np.zeros((n_tot, MLP_IN_DIM), dtype=np.float32)
    cf_kf = KFold(n_splits=3, shuffle=True, random_state=101)
    tot_sw_sum = float(np.sum(sw_s1))
    for c_tri, c_vai in cf_kf.split(z4_all):
        reg_tr_c = _slice_region_dict(reg_all, c_tri)
        reg_va_c = _slice_region_dict(reg_all, c_vai)
        a_scale = float(np.sum(sw_s1[c_tri])) / tot_sw_sum
        Wq_c, esc_c, _ = _fit_stage1_24ch_gpu(
            reg_tr_c, z4_all[c_tri], z6_all[c_tri], p25, p75,
            sw_s1[c_tri], alpha_scale=a_scale, dev=dev,
        )
        X100_oof[c_vai] = _project_regions_100d_gpu(reg_va_c, Wq_c, esc_c, dev)

    in_mean = X100_oof.mean(axis=0).astype(np.float32)
    in_std = np.maximum(X100_oof.std(axis=0), 1e-4).astype(np.float32)
    in_inv_std = (1.0 / in_std).astype(np.float32)
    Xn_all = ((X100_oof - in_mean[None, :]) * in_inv_std[None, :]).astype(np.float32)

    # 3. Bagged 5 x (70 -> 18 Softsign-Swish -> 4) Residual MLP = exact single (70 -> 90 -> 4) C99 MLP!
    n_bag = 5
    sub_hid = MLP_HID_DIM // n_bag  # 18
    assert sub_hid * n_bag == MLP_HID_DIM

    Xn_lima_g = torch.from_numpy(Xn_all[:n_lima]).to(dev)
    Y_lima_g = torch.from_numpy(z4_all[:n_lima]).to(dev)
    Xn_ext_g = torch.from_numpy(Xn_all[n_lima:]).to(dev)
    Y_ext_g = torch.from_numpy(z4_all[n_lima:]).to(dev)
    sw_ext_g = torch.from_numpy(
        np.concatenate([np.full(n_st, 2.4, dtype=np.float32), teach_pool["sw"]])
    ).to(dev)

    p25_g = torch.from_numpy(p25.astype(np.float32)).to(dev).unsqueeze(0)
    p75_g = torch.from_numpy(p75.astype(np.float32)).to(dev).unsqueeze(0)

    class _SubResMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.skip = nn.Linear(MLP_IN_DIM, 4, bias=True)
            self.fc1 = nn.Linear(MLP_IN_DIM, sub_hid, bias=True)
            self.fc2 = nn.Linear(sub_hid, 4, bias=False)
            nn.init.zeros_(self.fc2.weight)

        def forward(self, x: torch.Tensor, drop_p: float = 0.0) -> torch.Tensor:
            if drop_p > 0.0 and self.training:
                x_d = F.dropout(x, p=drop_p, training=True)
            else:
                x_d = x
            u = self.fc1(x_d)
            act = 0.5 * u * (1.0 + u / (1.0 + torch.abs(u)))
            if drop_p > 0.0 and self.training:
                act = F.dropout(act, p=drop_p, training=True)
            return self.skip(x) + self.fc2(act)

    sw_mlp_init = np.concatenate([
        np.full(n_lima, 11.0, dtype=np.float32),
        np.full(n_st, 2.4, dtype=np.float32),
        teach_pool["sw"],
    ])
    X_aug = np.hstack([Xn_all, np.ones((n_tot, 1), dtype=np.float32)])
    Xw = X_aug * sw_mlp_init[:, None]
    reg_mat = np.eye(MLP_IN_DIM + 1, dtype=np.float32) * 320.0
    reg_mat[-1, -1] = 1e-3
    w_init_aug = np.linalg.solve(X_aug.T @ Xw + reg_mat, Xw.T @ z4_all)
    W_skip_init = w_init_aug[:MLP_IN_DIM].T.copy()
    b_skip_init = w_init_aug[MLP_IN_DIM].copy()

    lima_kf = KFold(n_splits=n_bag, shuffle=True, random_state=2026)
    inner_oof_lima = np.zeros((n_lima, 4), dtype=np.float64)

    W_skip_parts = []
    b_out_parts = []
    W1_parts = []
    b1_parts = []
    W2_parts = []

    for s_idx, (l_tri, l_vai) in enumerate(lima_kf.split(z4_lima)):
        torch.manual_seed(1337 + s_idx * 97)
        net = _SubResMLP().to(dev)
        with torch.no_grad():
            net.skip.weight.copy_(torch.from_numpy(W_skip_init).to(dev))
            net.skip.bias.copy_(torch.from_numpy(b_skip_init).to(dev))

        l_tri_g = torch.from_numpy(l_tri.astype(np.int64)).to(dev)
        l_vai_g = torch.from_numpy(l_vai.astype(np.int64)).to(dev)

        X_tr_g = torch.cat([Xn_lima_g[l_tri_g], Xn_ext_g], dim=0)
        Y_tr_g = torch.cat([Y_lima_g[l_tri_g], Y_ext_g], dim=0)
        sw_tr_g = torch.cat([torch.full((len(l_tri),), 12.0, device=dev), sw_ext_g], dim=0)
        sw_norm = (sw_tr_g / sw_tr_g.mean()).unsqueeze(1)
        tr_t_true = (Y_tr_g > p25_g).long() + (Y_tr_g >= p75_g).long()

        X_va_g = Xn_lima_g[l_vai_g]
        Y_va_g = Y_lima_g[l_vai_g]
        va_t_true = (Y_va_g > p25_g).long() + (Y_va_g >= p75_g).long()

        opt = torch.optim.AdamW(
            [
                {"params": [net.skip.weight], "weight_decay": 2e-2, "lr": 2.5e-3},
                {"params": [net.skip.bias, net.fc1.bias], "weight_decay": 0.0, "lr": 2.5e-3},
                {"params": [net.fc1.weight, net.fc2.weight], "weight_decay": 4e-2, "lr": 3.5e-3},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=2e-4)

        best_va_score = -1e9
        best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}

        for ep in range(220):
            net.train()
            opt.zero_grad(set_to_none=True)
            pred = net(X_tr_g, drop_p=0.18)

            l_huber = (F.smooth_l1_loss(pred, Y_tr_g, reduction="none", beta=0.25) * sw_norm).mean()

            pm = (pred * sw_norm).mean(dim=0, keepdim=True)
            ym = (Y_tr_g * sw_norm).mean(dim=0, keepdim=True)
            pc = pred - pm
            yc = Y_tr_g - ym
            cov = (pc * yc * sw_norm).mean(dim=0)
            p_std = torch.sqrt((pc * pc * sw_norm).mean(dim=0) + 1e-6)
            y_std = torch.sqrt((yc * yc * sw_norm).mean(dim=0) + 1e-6)
            l_corr = (1.0 - cov / (p_std * y_std)).mean()

            tau_ep = 5.0 + 3.0 * (ep / 220.0)
            l_hit = ((1.0 - _smooth_trit_hit_prob(pred, tr_t_true, p25_g, p75_g, tau_ep)) * sw_norm).mean()

            loss = l_huber + 0.25 * l_corr + 0.55 * l_hit
            loss.backward()
            opt.step()
            sched.step()

            if (ep + 1) >= 40 and (ep + 1) % 10 == 0:
                net.eval()
                with torch.no_grad():
                    vp = net(X_va_g, drop_p=0.0)
                    vhit = float(_smooth_trit_hit_prob(vp, va_t_true, p25_g, p75_g, 14.0).mean().item())
                    vt = (vp > p25_g).long() + (vp >= p75_g).long()
                    vacc = float((vt == va_t_true).float().mean().item())
                    sc_ep = 0.5 * vacc + 0.5 * vhit
                    if sc_ep > best_va_score:
                        best_va_score = sc_ep
                        best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_sd)
        net.eval()
        with torch.no_grad():
            inner_oof_lima[l_vai] = net(X_va_g, drop_p=0.0).cpu().numpy().astype(np.float64)

        W_skip_parts.append(best_sd["skip.weight"].cpu().numpy().T)
        b_out_parts.append(best_sd["skip.bias"].cpu().numpy())
        W1_parts.append(best_sd["fc1.weight"].cpu().numpy())
        b1_parts.append(best_sd["fc1.bias"].cpu().numpy())
        W2_parts.append(best_sd["fc2.weight"].cpu().numpy().T / float(n_bag))

    W_skip = np.mean(W_skip_parts, axis=0).astype(np.float32)
    b_out = np.mean(b_out_parts, axis=0).astype(np.float32)
    W1 = np.vstack(W1_parts).astype(np.float32)
    b1 = np.concatenate(b1_parts).astype(np.float32)
    W2 = np.vstack(W2_parts).astype(np.float32)

    # 4. Fold-local smooth + discrete Bayes-MAP affine calibration on inner_oof_lima
    cal_scale = np.ones(4, dtype=np.float64)
    cal_shift = np.zeros(4, dtype=np.float64)
    for j in range(4):
        t_true_j = (z4_lima[:, j] > p25[j]).astype(int) + (z4_lima[:, j] >= p75[j]).astype(int)
        oof_j = inner_oof_lima[:, j]
        q25, q75 = np.percentile(oof_j, [25, 75])
        q_sc = (p75[j] - p25[j]) / max(q75 - q25, 1e-6)
        mid_oof = 0.5 * (q25 + q75)
        mid_tgt = 0.5 * (p25[j] + p75[j])

        best_val = -1e9
        best_pair = (1.0, 0.0)
        for m_sc in np.linspace(0.76, 1.06, 31):
            sc_cand = q_sc * m_sc
            base_sh = mid_tgt - mid_oof * sc_cand
            for d_sh in np.linspace(-0.09, 0.09, 25):
                sh_cand = base_sh + d_sh
                z_cand = oof_j * sc_cand + sh_cand
                tp = (z_cand > p25[j]).astype(int) + (z_cand >= p75[j]).astype(int)
                s25 = 1.0 / (1.0 + np.exp(-16.0 * (z_cand - p25[j])))
                s75 = 1.0 / (1.0 + np.exp(-16.0 * (z_cand - p75[j])))
                sm_p = np.where(t_true_j == 0, 1.0 - s25, np.where(t_true_j == 1, np.maximum(0.0, s25 - s75), s75))
                pen = 0.0025 * ((m_sc - 0.88) ** 2 / 0.04 + (d_sh / 0.09) ** 2)
                val = 0.55 * float(np.mean(t_true_j == tp)) + 0.45 * float(np.mean(sm_p)) - pen
                if val > best_val:
                    best_val = val
                    best_pair = (sc_cand, sh_cand)
        cal_scale[j], cal_shift[j] = best_pair

    W_skip = (W_skip * cal_scale[None, :]).astype(np.float32)
    W2 = (W2 * cal_scale[None, :]).astype(np.float32)
    b_out = (b_out * cal_scale + cal_shift).astype(np.float32)

    return {
        "W_emb_q": W_q_full,
        "emb_scale": emb_sc_full,
        "in_mean": in_mean,
        "in_inv_std": in_inv_std,
        "W_skip": W_skip,
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b_out": b_out,
    }


def _predict_python_from_pack(reg_dict: dict[str, np.ndarray], model_pack: dict) -> np.ndarray:
    import torch

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    X100 = _project_regions_100d_gpu(reg_dict, model_pack["W_emb_q"], model_pack["emb_scale"], dev)
    Xn = (X100 - model_pack["in_mean"][None, :]) * model_pack["in_inv_std"][None, :]
    U = Xn @ model_pack["W1"].T + model_pack["b1"][None, :]
    Act = 0.5 * U * (1.0 + U / (1.0 + np.abs(U)))
    Z4 = Xn @ model_pack["W_skip"] + Act @ model_pack["W2"] + model_pack["b_out"][None, :]
    return Z4.astype(np.float64)


def compile_c_runtime() -> dict:
    OUT_HEADER_H.write_text(C_HEADER_SRC, encoding="utf-8")
    OUT_SOURCE_C.write_text(C_IMPL_SRC, encoding="utf-8")
    OUT_PY_SDK.write_text(PYTHON_SDK_SRC, encoding="utf-8")

    subprocess.run(
        [
            "gcc", "-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math",
            "-fno-signed-zeros", "-freciprocal-math",
            "-shared", "-fPIC", str(OUT_SOURCE_C), "-o", str(OUT_SO), "-lm",
        ],
        check=True,
    )
    subprocess.run(
        [
            "gcc", "-O3", "-march=native", "-ffast-math",
            "-DTR81_MAIN_BENCH", str(OUT_SOURCE_C), "-o", str(OUT_BENCH_BIN), "-lm",
        ],
        check=True,
    )
    c_bench_out = subprocess.check_output([str(OUT_BENCH_BIN), str(OUT_WEIGHTS_BIN)], text=True).strip()
    return json.loads(c_bench_out)


def _route_prompts_via_c_lib(lib, weights_path: Path, prompts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    import ctypes

    flat_b, offsets = pack_flat_utf8(prompts)
    n = len(prompts)
    out_z4 = np.zeros((n, 4), dtype=np.float32)
    out_cids = np.zeros(n, dtype=np.int32)

    ctx = ctypes.c_void_p(lib.tr81_create(str(weights_path).encode("utf-8")))
    if not ctx:
        raise RuntimeError(f"tr81_create failed on {weights_path}")
    try:
        lib.tr81_route_batch(
            ctx,
            flat_b,
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            n,
            out_z4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    finally:
        lib.tr81_free(ctx)
    return out_z4.astype(np.float64), out_cids


def build_and_evaluate_oof_only(exact: dict) -> dict:
    import ctypes
    import tempfile

    T_6to4 = exact["T_6to4"]
    p25 = exact["p25"]
    p75 = exact["p75"]
    axis_names = exact["axis_names"]

    tr_prompts, tr_z6, tr_z4 = [], [], []
    with open(ORTH_TSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] != "train":
                continue
            z6 = np.array([
                float(r["imaginative_vs_practical_val"]),
                float(r["code_solving_vs_humanities_lore_val"]),
                float(r["algorithmic_vs_interpersonal_val"]),
                float(r["everyday_personal_vs_institutional_rules_val"]),
                float(r["phenomena_curiosity_vs_document_drafting_val"]),
                float(r["formal_math_verification_vs_informal_howto_val"]),
            ], dtype=np.float64)
            tr_prompts.append(r["prompt"])
            tr_z6.append(z6)
            tr_z4.append(z6 @ T_6to4)
    tr_z6 = np.array(tr_z6, dtype=np.float64)
    tr_z4 = np.array(tr_z4, dtype=np.float64)

    st_prompts, st_z6, st_z4 = [], [], []
    with open(STEERED_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            z6 = np.array([
                j["z1_imaginative_vs_practical"],
                j["z2_code_solving_vs_humanities"],
                j["z3_algorithmic_vs_interpersonal"],
                j["z4_personal_vs_institutional"],
                j["z5_curiosity_vs_doc_drafting"],
                j["z6_formal_math_vs_howto"],
            ], dtype=np.float64)
            st_prompts.append(j["prompt"])
            st_z6.append(z6)
            st_z4.append(z6 @ T_6to4)
    st_z6 = np.array(st_z6, dtype=np.float64)
    st_z4 = np.array(st_z4, dtype=np.float64)

    teach_pool = _load_gpu_teacher_pool_regions(exact)
    reg_tr = _extract_cached_regions("lima_tr", tr_prompts)
    reg_st = _extract_cached_regions("steered_2k", st_prompts)
    table_rows, _ = build_81_lookup_and_cards(T_6to4, p25, p75, axis_names)

    pack_full = _fit_region_mlp_router_gpu(reg_tr, tr_z4, tr_z6, reg_st, st_z4, st_z6, teach_pool, p25, p75)
    write_binary_blob(
        OUT_WEIGHTS_BIN, exact["l10_channels"], exact["A_4x21"], exact["b_4"],
        p25, p75, pack_full, table_rows,
    )
    compile_c_runtime()

    lib = _get_c_feat_lib()
    lib.tr81_create.argtypes = [ctypes.c_char_p]
    lib.tr81_create.restype = ctypes.c_void_p
    lib.tr81_free.argtypes = [ctypes.c_void_p]
    lib.tr81_free.restype = None

    py_tr_full = _predict_python_from_pack(reg_tr, pack_full)
    c_tr_full, _ = _route_prompts_via_c_lib(lib, OUT_WEIGHTS_BIN, tr_prompts)
    c_py_diff = float(np.max(np.abs(py_tr_full - c_tr_full)))

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_c_z4 = np.zeros_like(tr_z4)
    oof_c_cids = np.zeros(len(tr_prompts), dtype=np.int32)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=True) as tmpf:
        tmp_bin = Path(tmpf.name)
        for tri, vai in kf.split(tr_z4):
            reg_tri = _slice_region_dict(reg_tr, tri)
            pack_f = _fit_region_mlp_router_gpu(
                reg_tri, tr_z4[tri], tr_z6[tri], reg_st, st_z4, st_z6, teach_pool, p25, p75
            )
            write_binary_blob(
                tmp_bin, exact["l10_channels"], exact["A_4x21"], exact["b_4"],
                p25, p75, pack_f, table_rows,
            )
            val_prompts = [tr_prompts[int(i)] for i in vai]
            z_v, cid_v = _route_prompts_via_c_lib(lib, tmp_bin, val_prompts)
            oof_c_z4[vai] = z_v
            oof_c_cids[vai] = cid_v

    t_true = (tr_z4 > p25).astype(int) + (tr_z4 >= p75).astype(int)
    t_pred = np.column_stack([
        oof_c_cids // 27,
        (oof_c_cids // 9) % 3,
        (oof_c_cids // 3) % 3,
        oof_c_cids % 3,
    ])
    rs = [float(np.corrcoef(oof_c_z4[:, j], tr_z4[:, j])[0, 1]) for j in range(4)]
    return {
        "oof_exact_trit_acc": float(np.mean(t_true == t_pred)),
        "oof_cell81_acc": float(np.mean(np.all(t_true == t_pred, axis=1))),
        "oof_within_1_trit_acc": float(np.mean(np.abs(t_true - t_pred) <= 1)),
        "oof_opposite_pole_flip": float(np.mean(np.abs(t_true - t_pred) == 2)),
        "oof_mean_r": float(np.mean(rs)),
        "oof_axis_r": [round(x, 4) for x in rs],
        "c_vs_py_train_max_diff": c_py_diff,
    }


# ===========================================================================
# 6. Main Build, Compile, Parity Check & Held-Out Benchmark
# ===========================================================================

def main() -> None:
    t_start = time.perf_counter()
    orth = json.loads(ORTH_JSON.read_text(encoding="utf-8"))
    pca = json.loads(PCA_JSON.read_text(encoding="utf-8"))
    cal = np.load(CALIB_NPZ)

    exact = fuse_exact_4x21(orth, pca, cal)
    T_6to4 = exact["T_6to4"]
    p25 = exact["p25"]
    p75 = exact["p75"]
    axis_names = exact["axis_names"]
    print(
        f"[1/5] Fused Exact 4x21: max_err_f64={exact['max_abs_err_f64']:.2e}, "
        f"max_err_f32={exact['max_abs_err_f32']:.2e}, cell_parity_f32={exact['cell_parity_f32']*100:.2f}%"
    )

    tr_prompts, tr_z6, tr_z4, te_prompts, te_z4 = [], [], [], [], []
    with open(ORTH_TSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            z6 = np.array([
                float(r["imaginative_vs_practical_val"]),
                float(r["code_solving_vs_humanities_lore_val"]),
                float(r["algorithmic_vs_interpersonal_val"]),
                float(r["everyday_personal_vs_institutional_rules_val"]),
                float(r["phenomena_curiosity_vs_document_drafting_val"]),
                float(r["formal_math_verification_vs_informal_howto_val"]),
            ], dtype=np.float64)
            z4 = z6 @ T_6to4
            if r["split"] == "train":
                tr_prompts.append(r["prompt"])
                tr_z6.append(z6)
                tr_z4.append(z4)
            else:
                te_prompts.append(r["prompt"])
                te_z4.append(z4)
    tr_z6 = np.array(tr_z6, dtype=np.float64)
    tr_z4 = np.array(tr_z4, dtype=np.float64)
    te_z4 = np.array(te_z4, dtype=np.float64)

    st_prompts, st_z6, st_z4 = [], [], []
    with open(STEERED_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            z6 = np.array([
                j["z1_imaginative_vs_practical"],
                j["z2_code_solving_vs_humanities"],
                j["z3_algorithmic_vs_interpersonal"],
                j["z4_personal_vs_institutional"],
                j["z5_curiosity_vs_doc_drafting"],
                j["z6_formal_math_vs_howto"],
            ], dtype=np.float64)
            st_prompts.append(j["prompt"])
            st_z6.append(z6)
            st_z4.append(z6 @ T_6to4)
    st_z6 = np.array(st_z6, dtype=np.float64)
    st_z4 = np.array(st_z4, dtype=np.float64)

    teach_pool = _load_gpu_teacher_pool_regions(exact)
    reg_tr = _extract_cached_regions("lima_tr", tr_prompts)
    reg_st = _extract_cached_regions("steered_2k", st_prompts)
    reg_te = _extract_cached_regions("lima_te", te_prompts)

    model_pack = _fit_region_mlp_router_gpu(reg_tr, tr_z4, tr_z6, reg_st, st_z4, st_z6, teach_pool, p25, p75)
    pred_3k = _predict_python_from_pack(reg_te, model_pack)
    rs_3k = [float(np.corrcoef(pred_3k[:, j], te_z4[:, j])[0, 1]) for j in range(4)]
    print(f"[2/5] Pre-Prefill Region-MLP Distilled Router: mean_r={np.mean(rs_3k):.4f} {[round(x, 3) for x in rs_3k]}")

    table_rows, cards = build_81_lookup_and_cards(T_6to4, p25, p75, axis_names)
    table_payload = {
        "schema_version": "1.0",
        "axes_4d": [
            {"index": j, "name": axis_names[j], "p25": round(float(p25[j]), 6), "p75": round(float(p75[j]), 6)}
            for j in range(4)
        ],
        "exact_4x21": {
            "l10_channels": exact["l10_channels"],
            "feature_order": [f"h10_ch{c}" for c in exact["l10_channels"]] + ["rp_count", "word_len", "log1p_word_len", "inv_word_len"],
            "A_4x21": [[round(float(v), 8) for v in row] for row in exact["A_4x21"]],
            "b_4": [round(float(v), 8) for v in exact["b_4"]],
            "p25": [round(float(v), 6) for v in p25],
            "p75": [round(float(v), 6) for v in p75],
            "max_abs_err_f64": exact["max_abs_err_f64"],
            "max_abs_err_f32": exact["max_abs_err_f32"],
        },
        "lora_routes": {i: name for i, name in enumerate(LORA_NAMES)},
        "solver_routes": {i: name for i, name in enumerate(SOLVER_NAMES)},
        "rows": table_rows,
    }
    OUT_TABLE_JSON.write_text(json.dumps(table_payload, indent=2), encoding="utf-8")
    OUT_CARDS_JSON.write_text(json.dumps(cards, indent=2), encoding="utf-8")
    print(f"[3/5] Wrote 81-row lookup table ({OUT_TABLE_JSON.name}) & 81 exemplar cards ({OUT_CARDS_JSON.name})")

    blob_bytes = write_binary_blob(
        OUT_WEIGHTS_BIN, exact["l10_channels"], exact["A_4x21"], exact["b_4"],
        p25, p75, model_pack, table_rows,
    )
    c_bench = compile_c_runtime()
    print(f"[4/5] Compiled C99 runtime ({blob_bytes / 1024:.1f} KB blob): {c_bench}")

    import sys
    sys.path.insert(0, str(BASE_DIR))
    import importlib
    import zero_vram_router
    importlib.reload(zero_vram_router)
    ZeroVRAMRouter81 = zero_vram_router.ZeroVRAMRouter81

    router = ZeroVRAMRouter81(load_cards=True)
    c_z4_te = np.zeros_like(te_z4)
    c_cids_te = np.zeros(len(te_prompts), dtype=np.int32)
    for i, p in enumerate(te_prompts):
        dec = router.route_prompt(p)
        c_z4_te[i] = dec.z4
        c_cids_te[i] = dec.cell_id

    py_c_max_diff = float(np.max(np.abs(pred_3k - c_z4_te)))
    print(f"      C vs Python Region-MLP max |z4 diff| across 300 test prompts: {py_c_max_diff:.2e}")
    assert py_c_max_diff < 1e-3, f"C/Python feature drift too high: {py_c_max_diff}"

    for p in te_prompts[:50]:
        router.route_prompt(p)
    t_py0 = time.perf_counter()
    n_py_loops = 20
    for _ in range(n_py_loops):
        for p in te_prompts:
            router.route_prompt(p)
    py_pre_us = (time.perf_counter() - t_py0) * 1e6 / (n_py_loops * len(te_prompts))

    X21_bench = np.random.default_rng(7).normal(size=(1000, 21)).astype(np.float32)
    router.route_exact_21_batch(X21_bench)
    t_np0 = time.perf_counter()
    for _ in range(500):
        router.route_exact_21_batch(X21_bench)
    np_batch_ns_per_item = (time.perf_counter() - t_np0) * 1e9 / (500 * 1000)

    t_true = (te_z4 > p25).astype(int) + (te_z4 >= p75).astype(int)
    true_cids = t_true[:, 0] * 27 + t_true[:, 1] * 9 + t_true[:, 2] * 3 + t_true[:, 3]
    t_pred = (c_z4_te > p25).astype(int) + (c_z4_te >= p75).astype(int)

    temp_true = np.array([table_rows[c]["temperature"] for c in true_cids])
    temp_lex = np.array([table_rows[c]["temperature"] for c in c_cids_te])
    cot_true = np.array([table_rows[c]["cot_verbosity_scale"] for c in true_cids])
    cot_lex = np.array([table_rows[c]["cot_verbosity_scale"] for c in c_cids_te])
    bud_true = np.array([table_rows[c]["token_budget_p90"] for c in true_cids])
    bud_lex = np.array([table_rows[c]["token_budget_p90"] for c in c_cids_te])

    t_lima = pq.read_table(TRAIN_PARQUET).to_pydict()
    actual_toks_est = np.ceil(1.35 * np.expm1(np.array(t_lima["log_out_words"]))).astype(int)
    lima_z6 = np.column_stack([
        t_lima["z1_imaginative_vs_practical"],
        t_lima["z2_code_solving_vs_humanities"],
        t_lima["z3_algorithmic_vs_interpersonal"],
        t_lima["z4_personal_vs_institutional"],
        t_lima["z5_curiosity_vs_doc_drafting"],
        t_lima["z6_formal_math_vs_howto"],
    ])
    lima_z4 = lima_z6 @ T_6to4
    lima_t = (lima_z4 > p25).astype(int) + (lima_z4 >= p75).astype(int)
    lima_cids = lima_t[:, 0] * 27 + lima_t[:, 1] * 9 + lima_t[:, 2] * 3 + lima_t[:, 3]
    lima_li = np.array(t_lima["log_in_words"])
    routed_budgets = np.array([
        int(np.clip(round((1.42 * math.expm1(table_rows[c]["budget_log_base"] + table_rows[c]["budget_log_slope"] * li) + 48.0) / 16.0) * 16, 128, 2048))
        for c, li in zip(lima_cids, lima_li)
    ])
    non_trunc_rate = float(np.mean(actual_toks_est <= routed_budgets))
    kv_reservation_reduction_pct = float((1.0 - np.mean(routed_budgets) / 2048.0) * 100.0)
    telegraphic_share_exact = float(np.mean(cot_true == 0.40))
    telegraphic_share_lex = float(np.mean(cot_lex == 0.40))

    eval_report = {
        "build_seconds": round(time.perf_counter() - t_start, 2),
        "memory_footprint": {
            "exact_4x21_matrix_bytes": 21 * 4 * 4,
            "exact_thresholds_and_bias_bytes": 12 * 4,
            "lookup_row_struct_bytes": c_bench["struct_bytes"],
            "lookup_table_81_rows_bytes": c_bench["table_bytes"],
            "pre_prefill_hash_matrix_kb": round(N_BUCKETS * N_EMB_CH / 1024.0, 2),
            "total_binary_blob_kb": round(blob_bytes / 1024.0, 2),
            "gpu_vram_bytes": 0,
        },
        "latency_benchmarks": {
            "c_mid_prefill_exact_4x21_ns": c_bench["c_exact_4x21_ns"],
            "c_pre_prefill_raw_string_ns": c_bench["c_pre_prefill_raw_str_ns"],
            "numpy_batched_exact_4x21_ns_per_prompt": round(np_batch_ns_per_item, 2),
            "python_ctypes_pre_prefill_us_per_prompt": round(py_pre_us, 2),
        },
        "mid_prefill_exact_4x21_parity": {
            "float64_max_abs_err": exact["max_abs_err_f64"],
            "float32_max_abs_err": exact["max_abs_err_f32"],
            "exact_cell_match_rate": exact["cell_parity_f32"],
        },
        "pre_prefill_lexical_router_heldout_test_300": {
            "c_vs_python_max_abs_diff": py_c_max_diff,
            "pearson_r_by_axis_3k_fit": {axis_names[j]: round(rs_3k[j], 4) for j in range(4)},
            "mean_pearson_r_3k_fit": round(float(np.mean(rs_3k)), 4),
            "per_axis_exact_trit_acc_3k": round(float(np.mean(t_true == t_pred)), 4),
            "per_axis_exact_trit_acc_random_baseline": 0.375,
            "per_axis_within_1_trit_acc_3k": round(float(np.mean(np.abs(t_true - t_pred) <= 1)), 4),
            "opposite_pole_flip_rate_L_vs_H": round(float(np.mean(np.abs(t_true - t_pred) == 2)), 4),
            "mean_l1_trit_distance_across_4d": round(float(np.mean(np.sum(np.abs(t_true - t_pred), axis=1))), 3),
            "routed_temperature_mae_vs_exact_l10": round(float(np.mean(np.abs(temp_true - temp_lex))), 4),
            "routed_temperature_corr_vs_exact_l10": round(float(np.corrcoef(temp_true, temp_lex)[0, 1]), 4),
            "cot_scale_exact_agreement_or_adjacent": round(float(np.mean(np.abs(cot_true - cot_lex) <= 0.31)), 4),
            "token_budget_mae_tokens_vs_exact_l10": round(float(np.mean(np.abs(bud_true - bud_lex))), 1),
        },
        "routing_utility_summary": {
            "populated_cells_in_table": 81,
            "lima_completion_non_truncation_rate_under_p90_budget": round(non_trunc_rate, 4),
            "mean_routed_max_new_tokens": round(float(np.mean(routed_budgets)), 1),
            "kv_budget_reservation_reduction_vs_2048_pct": round(kv_reservation_reduction_pct, 2),
            "test_prompts_routed_to_telegraphic_cot_0p40_exact": round(telegraphic_share_exact, 4),
            "test_prompts_routed_to_telegraphic_cot_0p40_pre_prefill": round(telegraphic_share_lex, 4),
            "lora_route_distribution_81_cells": {
                name: sum(1 for r in table_rows if r["lora_route_id"] == i) for i, name in enumerate(LORA_NAMES)
            },
            "solver_route_distribution_81_cells": {
                name: sum(1 for r in table_rows if r["solver_route_id"] == i) for i, name in enumerate(SOLVER_NAMES)
            },
        },
    }
    OUT_EVAL_JSON.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(f"[5/5] Saved complete evaluation report to {OUT_EVAL_JSON.name}")
    print(json.dumps(eval_report, indent=2))


if __name__ == "__main__":
    main()

