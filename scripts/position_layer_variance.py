#!/usr/bin/env python3
"""Compute per-(position, layer) inter-source variance fraction across Qwen/Qwen3.5-4B hidden states.

Reproduces the `36 positions x 31 layers` decomposition in `logs/cache_inter_source.txt`,
showing that between-source variance peaks at token position 0 (`0.227` across L0-30, `0.294` at
`Pos 0 x L10`, `0.309` at `Pos 0 x L15`) and drops 7.8x by position 4 (`0.029`).

Usage:
    python3 scripts/position_layer_variance.py --device cuda
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SAMPLE_POSITIONS = list(range(0, 10)) + list(range(10, 310, 20))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--hf-dataset", default="essobi/qwen35-4b-l10-manifold")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ds = load_dataset(args.hf_dataset, split="train")
    tok = AutoTokenizer.from_pretrained(args.model)
    lm = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device
    )

    # (pos, layer) -> source -> list of vectors
    buckets: dict[tuple[int, int], dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))

    for idx, row in enumerate(ds):
        ids = tok(row["prompt"], return_tensors="pt", truncation=True, max_length=512).input_ids.to(args.device)
        seq_len = ids.shape[1]
        out = lm(input_ids=ids, output_hidden_states=True)
        # hidden_states[1..32] correspond to layers 0..31; match original 31-layer [0..30] sweep
        for layer_idx in range(min(31, len(out.hidden_states) - 1)):
            h = out.hidden_states[layer_idx + 1][0].to(torch.float32).cpu().numpy()
            for pos in SAMPLE_POSITIONS:
                if pos < seq_len:
                    buckets[(pos, layer_idx)][row["source"]].append(h[pos])
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(ds)} prompts...")

    pos_summary = defaultdict(list)
    top_cells = []
    for (pos, layer_idx), by_src in sorted(buckets.items()):
        valid = {s: np.stack(v) for s, v in by_src.items() if len(v) > 2}
        if len(valid) < 3:
            continue
        all_feats = np.concatenate(list(valid.values()), axis=0)
        grand_mean = all_feats.mean(axis=0)
        total_eigenvar = float(((all_feats - grand_mean) ** 2).sum())
        between_var = sum(
            len(arr) * float(np.linalg.norm(arr.mean(axis=0) - grand_mean) ** 2)
            for arr in valid.values()
        )
        btw_frac = between_var / max(total_eigenvar, 1e-12)
        pos_summary[pos].append(btw_frac)
        top_cells.append((btw_frac, pos, layer_idx, sum(len(a) for a in valid.values()), len(valid)))

    print("\nMean Between-Source Variance Fraction by Token Position (L0-30):")
    for pos in sorted(pos_summary):
        print(f"  Pos {pos:3d}: mean_between_frac = {np.mean(pos_summary[pos]):.3f}")

    print("\nTop 10 (Position x Layer) Cells by Between-Source Variance Fraction:")
    for btw_frac, pos, layer_idx, n_items, n_src in sorted(top_cells, reverse=True)[:10]:
        print(f"  Pos {pos:3d} x L{layer_idx:02d}: between_frac={btw_frac:.3f} (n={n_items}, sources={n_src})")


if __name__ == "__main__":
    main()
