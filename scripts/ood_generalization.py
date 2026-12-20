#!/usr/bin/env python3
"""Out-of-distribution generalization test of Qwen/Qwen3.5-4B Layer-10 dimensions on UltraFeedback.

Runs an 11-layer truncated Qwen/Qwen3.5-4B (`layers[0..10]`) forward pass over
`HuggingFaceH4/ultrafeedback_binarized` (`test_sft`, N=1,000) and computes Kolmogorov-Smirnov D
and Cohen's d against the GAIR/LIMA calibration baseline (`data/lima_15d_features.tsv`).

Usage:
    python3 scripts/ood_generalization.py --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import ks_2samp
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_TSV = REPO_ROOT / "data" / "lima_15d_features.tsv"
DEFAULT_PCA_JSON = REPO_ROOT / "data" / "pca_weights.json"

RAW_DIMS = {
    0: "meta_prompt_length",
    3: "axis_quantitative_analytical",
    7: "axis_formal_vs_personal",
    19: "axis_inquiry_vs_creative",
    29: "axis_creative_vs_instructional",
    46: "axis_general_vs_specific",
    47: "format_tech_howto",
    59: "axis_technical_vs_interpersonal",
    261: "format_procedural_instructional",
}

ROLEPLAY_PATTERNS = [
    r"act\s+as", r"imagine\s+you", r"pretend\s+to", r"suppose\s+you",
    r"if\s+you\s+were", r"write\s+as", r"you\s+are\s+a", r"roleplay",
    r"write\s+me\s+a", r"write\s+a\s+story", r"write\s+a\s+poem",
    r"write\s+a\s+letter", r"write\s+an?\s+email", r"write\s+an?\s?essay",
    r"craft\s+a", r"draft\s+a", r"compose\s+a", r"in\s+\d+\s+words",
    r"in\s+\d+\s+sentences", r"without\s+including", r"no\s+more\s+than",
]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--dataset", default="HuggingFaceH4/ultrafeedback_binarized")
    ap.add_argument("--split", default="test_sft")
    ap.add_argument("--max-samples", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--baseline-tsv", type=Path, default=DEFAULT_BASELINE_TSV)
    ap.add_argument("--pca-json", type=Path, default=DEFAULT_PCA_JSON)
    args = ap.parse_args()

    pca_weights = json.loads(args.pca_json.read_text(encoding="utf-8"))
    creative_ids = pca_weights["meta_query_complexity"]["creative_ids"]
    mc_components = np.array(pca_weights["meta_query_complexity"]["pca_components"])
    mc_mean = np.array(pca_weights["meta_query_complexity"]["pca_mean"])
    mc_std = np.array(pca_weights["meta_query_complexity"]["pca_std"])
    ab_components = np.array(pca_weights["axis_abstract_vs_practical"]["pca_components"])

    with open(args.baseline_tsv, "r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f, delimiter="\t"))

    full_dim_order = list(RAW_DIMS.values()) + [
        "meta_query_complexity",
        "axis_abstract_vs_practical",
        "format_roleplay_framing",
    ]
    baseline = {
        d: np.array([float(r[f"{d}_val"]) for r in base_rows], dtype=np.float64)
        for d in full_dim_order
    }

    ood_ds = load_dataset(args.dataset, split=args.split)
    prompts: list[str] = []
    for item in ood_ds:
        if "messages" in item and isinstance(item["messages"], list):
            for msg in item["messages"]:
                if msg.get("role") == "user":
                    prompts.append(msg["content"])
                    break
        elif "prompt" in item:
            prompts.append(item["prompt"])
        if len(prompts) >= args.max_samples:
            break

    tok = AutoTokenizer.from_pretrained(args.model)
    full_lm = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device
    )
    backbone = getattr(full_lm, "model", full_lm)
    if hasattr(backbone, "layers"):
        backbone.layers = backbone.layers[:11]

    captured = {}

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h10"] = h.detach()

    handle = backbone.layers[10].register_forward_hook(_hook)
    pooled = []
    try:
        for s in range(0, len(prompts), args.batch_size):
            batch = prompts[s : s + args.batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(args.device)
            backbone(input_ids=enc.input_ids, attention_mask=enc.attention_mask)
            h10 = captured["h10"].to(torch.float32)
            mask = enc.attention_mask.unsqueeze(-1).to(torch.float32)
            mean_h = (h10 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            pooled.append(mean_h.cpu().numpy())
    finally:
        handle.remove()

    acts = np.concatenate(pooled, axis=0)
    ood_vals = {label: acts[:, ch] for ch, label in RAW_DIMS.items()}

    c_vals = acts[:, creative_ids]
    ood_vals["meta_query_complexity"] = ((c_vals - mc_mean) / (mc_std + 1e-8)) @ mc_components

    X_reg = np.column_stack([np.ones(len(acts)), acts[:, 0]])
    beta, *_ = np.linalg.lstsq(X_reg, c_vals, rcond=None)
    ood_vals["axis_abstract_vs_practical"] = (c_vals - X_reg @ beta) @ ab_components

    rp_raw = np.array([
        sum(1 for p in ROLEPLAY_PATTERNS if re.search(p, text.lower())) for text in prompts
    ], dtype=np.float64)
    ood_vals["format_roleplay_framing"] = rp_raw / max(float(rp_raw.max()), 1.0)

    print(f"\n{'Dimension':>36s} | {'KS D':>6s} | {'Cohen d':>8s}")
    print("-" * 58)
    for d in full_dim_order:
        b, o = baseline[d], ood_vals[d]
        ks_d = float(ks_2samp(b, o).statistic)
        pooled_sd = np.sqrt(0.5 * (b.var() + o.var()) + 1e-12)
        cohen_d = float((o.mean() - b.mean()) / pooled_sd)
        print(f"{d:>36s} | {ks_d:6.3f} | {cohen_d:+8.3f}")


if __name__ == "__main__":
    main()
