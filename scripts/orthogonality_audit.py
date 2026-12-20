#!/usr/bin/env python3
"""Pairwise cosine similarity & Gram-Schmidt variance-loss audit across all 15 Layer-10 dimensions.

Usage:
    python3 scripts/orthogonality_audit.py
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TSV = REPO_ROOT / "data" / "lima_15d_features.tsv"
DEFAULT_OUT = REPO_ROOT / "data" / "orthogonality_matrix.json"

DIM_ORDER = [
    "meta_prompt_length",
    "domain_programming_technical",
    "axis_quantitative_analytical",
    "axis_formal_vs_personal",
    "domain_health_safety",
    "axis_inquiry_vs_creative",
    "axis_creative_vs_instructional",
    "axis_general_vs_specific",
    "format_tech_howto",
    "domain_lifestyle_domestic",
    "axis_technical_vs_interpersonal",
    "format_procedural_instructional",
    "meta_query_complexity",
    "axis_abstract_vs_practical",
    "format_roleplay_framing",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-tsv", type=Path, default=DEFAULT_TSV)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--threshold", type=float, default=0.35)
    args = ap.parse_args()

    with open(args.input_tsv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    N = len(rows)
    X = np.column_stack([
        np.array([float(r[f"{d}_val"]) for r in rows], dtype=np.float64)
        for d in DIM_ORDER
    ])
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    norms = np.linalg.norm(Xz, axis=0, keepdims=True) + 1e-12
    cos_mat = (Xz / norms).T @ (Xz / norms)

    flagged = []
    for i, j in combinations(range(len(DIM_ORDER)), 2):
        c = float(cos_mat[i, j])
        if abs(c) > args.threshold:
            flagged.append({
                "dim_a": DIM_ORDER[i],
                "dim_b": DIM_ORDER[j],
                "cosine": round(c, 4),
                "variance_lost_pct": round(c * c * 100.0, 2),
            })

    out = {
        "n_samples": N,
        "dimensions": DIM_ORDER,
        "cosine_matrix": [[round(float(v), 4) for v in row] for row in cos_mat],
        "flagged_pairs": flagged,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Audited {N} items across {len(DIM_ORDER)} Layer-10 dimensions -> {len(flagged)} pairs with |cos| > {args.threshold}:")
    for fp in flagged:
        print(f"  {fp['dim_a']:>34s} <-> {fp['dim_b']:<34s} cos={fp['cosine']:+.4f} ({fp['variance_lost_pct']:.1f}% var overlap)")


if __name__ == "__main__":
    main()
