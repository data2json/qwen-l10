#!/usr/bin/env python3
"""
Direct zero-copy safetensors slicing (`safe_open`) of `Qwen/Qwen3.5-4B`'s
`model.language_model.embed_tokens.weight` ([248320, 2560]) to extract clean
ASCII words/identifiers and compute their exact FNV-1a bucket indices + signs
for zero-byte Bayesian prior-anchored Stage-1 distillation.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

OUT_NPZ = Path("/home/essobi/exp1/autoresearch/optimize-metric-261206-0733/gpu_teacher_cache/qwen_vocab_words.npz")
WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,27}$")


def fnv1a_bytes_py(b: bytes, seed: int = 0x811C9DC5) -> int:
    h = seed & 0xFFFFFFFF
    for x in b:
        h = ((h ^ x) * 0x01000193) & 0xFFFFFFFF
    return h


def main() -> None:
    if OUT_NPZ.exists():
        npz = np.load(OUT_NPZ)
        print(f"Already cached: {OUT_NPZ} ({len(npz['bkt_uni'])} words, E={npz['emb_f16'].shape})")
        return

    t0 = time.perf_counter()
    snap = Path(snapshot_download("Qwen/Qwen3.5-4B", local_files_only=True))
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    idx_json = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    emb_key = "model.language_model.embed_tokens.weight"
    shard_file = snap / idx_json["weight_map"][emb_key]

    with safe_open(str(shard_file), framework="pt", device="cpu") as f:
        emb_full = f.get_tensor(emb_key)  # [248320, 2560] bf16

    vocab = tok.get_vocab()
    # Group token IDs by lowercased clean word (prefer space-prefixed word token if multiple exist)
    best_by_word: dict[str, tuple[int, int]] = {}  # low_word -> (priority, token_id)
    for raw_tok, tid in vocab.items():
        if tid >= emb_full.shape[0]:
            continue
        s = tok.convert_tokens_to_string([raw_tok])
        has_lead_space = s.startswith(" ")
        w = s.strip()
        if not WORD_RE.match(w):
            continue
        low_w = w.lower()
        # Priority: space-prefixed lowercase > space-prefixed cased > bare lowercase > bare cased
        prio = (2 if has_lead_space else 0) + (1 if w == low_w else 0)
        prev = best_by_word.get(low_w)
        if prev is None or prio > prev[0]:
            best_by_word[low_w] = (prio, int(tid))

    words_sorted = sorted(best_by_word.keys())
    tids = np.array([best_by_word[w][1] for w in words_sorted], dtype=np.int64)
    tid_t = torch.from_numpy(tids)

    # L2-normalize each 2560D pretrained embedding on GPU and store compact float16
    emb_sub = emb_full.index_select(0, tid_t).to(device="cuda:0", dtype=torch.float32)
    emb_norm = torch.nn.functional.normalize(emb_sub, p=2, dim=1).to(torch.float16).cpu().numpy()

    n_w = len(words_sorted)
    bkt_uni = np.empty(n_w, dtype=np.int32)
    sgn_uni = np.empty(n_w, dtype=np.float32)
    for i, w in enumerate(words_sorted):
        h = fnv1a_bytes_py(w.encode("ascii"), 0x811C9DC5)
        bkt_uni[i] = h & 65535
        sgn_uni[i] = -1.0 if ((h >> 17) & 1) else 1.0

    np.savez(
        OUT_NPZ,
        words=np.array(words_sorted),
        bkt_uni=bkt_uni,
        sgn_uni=sgn_uni,
        emb_f16=emb_norm,
    )
    print(f"Extracted {n_w} clean Qwen3.5-4B word embeddings via safe_open in {time.perf_counter()-t0:.2f}s -> {OUT_NPZ}")


if __name__ == "__main__":
    main()
