#!/usr/bin/env python3
"""Compare Layer-10 activation channels against keyword/pattern regexes across LIMA prompts.

Loads the Hugging Face dataset `essobi/qwen35-4b-l10-manifold` (or a local TSV containing `prompt`
and `raw15_*` / `*_val` columns) and prints Pearson correlation between each Layer-10 channel and
its hand-written regex battery.

Usage:
    python3 scripts/regex_validation.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHED_LOG = REPO_ROOT / "logs" / "regex_validation.json"

REGEX_BATTERIES = {
    "domain_programming_technical": [
        r"\b(code|function|class|import|def |return |if |else |for |while |try |catch)\b",
        r"\b(python|javascript|java|c\+\+|rust|golang|ruby|php|swift|kotlin)\b",
        r"\b(api|library|framework|package|module|dependency|error|exception|bug|debug)\b",
        r"\b(http|url|json|xml|html|css|sql|database|server|client|git|github)\b",
        r"```|<code>|<pre>",
    ],
    "axis_quantitative_analytical": [
        r"\b(math|mathematical|equation|formula|theorem|proof|lemma|corollary)\b",
        r"\b(calculus|algebra|geometry|topology|number theory|probability|statistics)\b",
        r"\b(\d+\s*[+\-*/^]\s*\d+|integral|derivative|limit|matrix|vector)\b",
        r"\b(quantum|relativity|physics|particle|atom|molecule)\b",
        r"\\frac|\\sum|\\int|\\sqrt",
    ],
    "domain_health_safety": [
        r"\b(safety|safe|danger|risk|hazard|warning|emergency|first aid|poison)\b",
        r"\b(medical|health|doctor|hospital|medicine|drug|treatment|diagnosis|symptom)\b",
        r"\b(allergy|asthma|diabetes|cancer|heart|brain|protect|prevent|heal|cure)\b",
    ],
    "axis_general_vs_specific": [
        r"\b(travel|flight|airline|airport|hotel|vacation|trip|destination|itinerary|passport|visa)\b",
        r"\b(europe|asia|africa|london|paris|tokyo|new york|berlin|rome)\b",
    ],
    "domain_lifestyle_domestic": [
        r"\b(cook|recipe|baking|kitchen|ingredient|dish|meal|food)\b",
        r"\b(clean|cleaning|laundry|organize|home|house|garden|plant|craft|diy|fashion|outfit|budget)\b",
    ],
    "axis_technical_vs_interpersonal": [
        r"\b(relationship|dating|marriage|divorce|boyfriend|girlfriend|husband|wife|breakup)\b",
        r"\b(love|romance|family|parent|child|sibling|mother|father|friend|lonely|advice)\b",
    ],
    "format_procedural_instructional": [
        r"^How to\b", r"^How do I\b", r"^How can I\b", r"^What is the best way to\b", r"^What are the steps to\b",
    ],
    "axis_creative_vs_instructional": [
        r"^(Write|Create|Generate|Draft|Compose) (a|an|about)\b",
    ],
    "axis_inquiry_vs_creative": [
        r"\b(how to|how do I|how can I|steps to)\b",
    ],
    "format_tech_howto": [
        r"\?$",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-dataset", default="essobi/qwen35-4b-l10-manifold")
    ap.add_argument("--print-cached-log", action="store_true", help="Print archived August 2026 regex validation JSON")
    args = ap.parse_args()

    if args.print_cached_log:
        print(CACHED_LOG.read_text(encoding="utf-8"))
        return

    ds = load_dataset(args.hf_dataset, split="train")
    prompts = ds["prompt"]
    print(f"Loaded {len(prompts)} LIMA train prompts from {args.hf_dataset}\n")
    print(f"{'Layer-10 Channel':>34s} | {'Regex Match%':>12s} | {'Pearson r':>9s}")
    print("-" * 63)
    for col, pats in REGEX_BATTERIES.items():
        act = np.array(ds[f"raw15_{col}"], dtype=np.float64)
        hits = np.array([
            1.0 if any(re.search(p, text, flags=re.IGNORECASE | re.MULTILINE) for p in pats) else 0.0
            for text in prompts
        ])
        r = float(np.corrcoef(act, hits)[0, 1]) if hits.std() > 0 else 0.0
        print(f"{col:>34s} | {100.0 * hits.mean():11.1f}% | {r:+9.3f}")


if __name__ == "__main__":
    main()
