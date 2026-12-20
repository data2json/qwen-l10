#!/usr/bin/env python3
"""
RTX 4090 Teacher Expansion (~110,000 exact Layer-10 prompts + 67,571 Layer-10 Qwen words).
Uses truncated `Qwen/Qwen3.5-4B` (`layers[0..10]` only) to:
  1. Score all 67,571 vocabulary words in `qwen_vocab_words.npz` through `layers[0..10]`
     -> `qwen_vocab_l10.npz` (`mean_17 [67571, 17]`, `z6 [67571, 6]`, `z4 [67571, 4]`).
  2. Expand the 43,319 prompt pool with ~67,000 additional deduplicated English human/instruction
     prompts from `nvidia/help_steer3`, `OpenAssistant/oasst2`, `HuggingFaceH4/ultrafeedback_binarized`,
     and `Anthropic/hh-rlhf`, strictly blacklisted against ALL `GAIR/lima` train + test prompts!
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, "/tmp/cv6_no_ext_fa")
sys.path.insert(0, "/home/essobi/exp1/jacobian-lens")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import transformers
import jlens
from datasets import load_dataset
import exp1_build_zero_vram_router as b

CACHE_DIR = Path("/home/essobi/exp1/autoresearch/optimize-metric-261206-0733/gpu_teacher_cache")
PREV_PROMPTS = CACHE_DIR / "teacher_prompts.json"
PREV_NPZ = CACHE_DIR / "teacher_exact_z4.npz"
QWEN_WORDS_NPZ = CACHE_DIR / "qwen_vocab_words.npz"

OUT_VOCAB_L10 = CACHE_DIR / "qwen_vocab_l10.npz"
OUT_PROMPTS_110K = CACHE_DIR / "teacher_prompts_110k.json"
OUT_NPZ_110K = CACHE_DIR / "teacher_exact_110k.npz"

_NORM_RE = re.compile(r"[^a-z0-9]+")


def norm_key(s: str) -> str:
    return _NORM_RE.sub("", s.lower())


def is_mostly_ascii(s: str) -> bool:
    if not s:
        return False
    asc = sum(1 for c in s if ord(c) < 128)
    return (asc / len(s)) >= 0.94


class _StopAtLayer10(Exception):
    pass


def load_truncated_qwen_l10():
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=True)
    if getattr(tok, "bos_token_id", None) is not None and hasattr(tok, "add_bos_token"):
        tok.add_bos_token = True

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-4B", dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    hf.eval()
    lm = jlens.from_hf(hf, tok)
    del lm._text_module.layers[11:]
    if hasattr(hf, "lm_head"):
        hf.lm_head = torch.nn.Identity()
    torch.cuda.empty_cache()
    return tok, lm


def main() -> None:
    t0 = time.perf_counter()
    orth = json.loads(b.ORTH_JSON.read_text(encoding="utf-8"))
    pca = json.loads(b.PCA_JSON.read_text(encoding="utf-8"))
    cal = np.load(b.CALIB_NPZ)
    exact = b.fuse_exact_4x21(orth, pca, cal)
    l10_ch = exact["l10_channels"]
    A_4x21, b_4 = exact["A_4x21"], exact["b_4"]
    A_6x21, b_6 = exact["A_6x21"], exact["b_6"]

    # 1. Build strict GAIR/lima (train + test) blacklist + existing 43k dedup set
    blacklist_full: set[str] = set()
    blacklist_pref: set[str] = set()
    for split in ("train", "test"):
        ds_l = load_dataset("GAIR/lima", split=split)
        for rec in ds_l:
            conv = rec["conversations"]
            p = conv[0] if isinstance(conv, list) else conv
            nk = norm_key(p)
            if nk:
                blacklist_full.add(nk)
                if len(nk) >= 40:
                    blacklist_pref.add(nk[:56])

    prev_meta = json.loads(PREV_PROMPTS.read_text(encoding="utf-8"))
    prev_npz = np.load(PREV_NPZ)
    prev_prompts: list[str] = prev_meta["prompts"]
    prev_sources: list[str] = prev_meta["sources"]
    prev_z4 = prev_npz["z4"]
    prev_m17 = prev_npz["mean_17"]
    prev_sw = prev_npz["sample_weights"]

    seen = set(blacklist_full)
    for p in prev_prompts:
        nk = norm_key(p)
        if nk:
            seen.add(nk)

    new_prompts: list[str] = []
    new_sources: list[str] = []
    new_weights: list[float] = []

    def try_add(p: str, src: str, w: float) -> bool:
        p = (p or "").strip()
        if len(p) < 10 or len(p) > 3600 or not is_mostly_ascii(p):
            return False
        nk = norm_key(p)
        if len(nk) < 8 or nk in seen:
            return False
        if len(nk) >= 40 and nk[:56] in blacklist_pref:
            return False
        seen.add(nk)
        new_prompts.append(p)
        new_sources.append(src)
        new_weights.append(w)
        return True

    rng = np.random.default_rng(20261207)

    # A. nvidia/help_steer3 (real multi-domain user prompts: code, stem, general, creative)
    ds_hs3 = load_dataset("nvidia/help_steer3", split="train")
    c_hs3 = 0
    for r in ds_hs3:
        ctx = r.get("context")
        if isinstance(ctx, list) and len(ctx) >= 1 and isinstance(ctx[0], dict):
            if ctx[0].get("role") == "user":
                if try_add(ctx[0].get("content", ""), "help_steer3", 0.95):
                    c_hs3 += 1
                    if c_hs3 >= 20000:
                        break

    # B. OpenAssistant/oasst2 (root English human prompts)
    ds_oa2 = load_dataset("OpenAssistant/oasst2", split="train")
    c_oa2 = 0
    for r in ds_oa2:
        if r.get("parent_id") is None and r.get("lang") == "en" and r.get("role") == "prompter":
            if try_add(r.get("text", ""), "oasst2", 1.15):
                c_oa2 += 1

    # C. Remaining HuggingFaceH4/ultrafeedback_binarized prompts
    ds_uf = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    c_uf = 0
    for idx in rng.permutation(len(ds_uf)):
        if try_add(ds_uf[int(idx)]["prompt"], "ultrafeedback", 0.85):
            c_uf += 1
            if c_uf >= 26000:
                break

    # D. Anthropic/hh-rlhf first-turn human queries (everyday personal, interpersonal, advice, curiosity)
    ds_hh = load_dataset("Anthropic/hh-rlhf", split="train")
    c_hh = 0
    for idx in rng.permutation(len(ds_hh)):
        txt = ds_hh[int(idx)]["chosen"]
        if txt.startswith("\n\nHuman: "):
            pos = txt.find("\n\nAssistant:")
            if pos > 12:
                q_str = txt[9:pos].strip()
                if try_add(q_str, "hh_rlhf", 0.90):
                    c_hh += 1
                    if c_hh >= 16000:
                        break

    print(
        f"Collected {len(new_prompts)} NEW clean prompts "
        f"(hs3={c_hs3}, oasst2={c_oa2}, uf={c_uf}, hh={c_hh}) in {time.perf_counter()-t0:.1f}s!",
        flush=True,
    )

    tok, lm = load_truncated_qwen_l10()
    l10_idx_gpu = torch.tensor(l10_ch, dtype=torch.long, device="cuda:0")
    captured: dict[str, torch.Tensor] = {}

    def hook_fn(mod, inp, out):
        captured["h10"] = (out if torch.is_tensor(out) else out[0]).detach()
        raise _StopAtLayer10()

    h_ref = lm.layers[10].register_forward_hook(hook_fn)

    # 2. Score all 67,571 Qwen vocabulary words through layers[0..10]!
    if not OUT_VOCAB_L10.exists():
        tv0 = time.perf_counter()
        qv = np.load(QWEN_WORDS_NPZ)
        words = [str(w) for w in qv["words"]]
        nw_tot = len(words)
        vocab_m17 = np.zeros((nw_tot, 17), dtype=np.float32)
        bs_w = 512
        with torch.no_grad():
            for st in range(0, nw_tot, bs_w):
                bw = words[st : st + bs_w]
                enc = tok(bw, return_tensors="pt", padding=True, truncation=True, max_length=12, return_attention_mask=True)
                ids = enc.input_ids.to("cuda:0", non_blocking=True)
                msk = enc.attention_mask.to("cuda:0", non_blocking=True)
                try:
                    lm.forward(ids)
                except _StopAtLayer10:
                    pass
                h17 = captured["h10"].index_select(-1, l10_idx_gpu).to(torch.float32)
                mf = msk.unsqueeze(-1).to(torch.float32)
                vocab_m17[st : st + bs_w] = ((h17 * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)).cpu().numpy()

        X21_w = np.column_stack([
            vocab_m17.astype(np.float64),
            np.zeros(nw_tot),
            np.ones(nw_tot),
            np.full(nw_tot, np.log1p(1.0)),
            np.ones(nw_tot),
        ])
        vocab_z4 = (X21_w @ A_4x21.T + b_4).astype(np.float32)
        vocab_z6 = (X21_w @ A_6x21.T + b_6).astype(np.float32)
        np.savez(
            OUT_VOCAB_L10,
            bkt_uni=qv["bkt_uni"],
            sgn_uni=qv["sgn_uni"],
            mean_17=vocab_m17,
            z6=vocab_z6,
            z4=vocab_z4,
        )
        print(f"Scored {nw_tot} vocabulary words at Layer-10 in {time.perf_counter()-tv0:.2f}s!", flush=True)

    # 3. Score all new prompts in length-sorted batches of 96!
    N_new = len(new_prompts)
    order = np.argsort([len(p) for p in new_prompts])
    new_m17 = np.zeros((N_new, 17), dtype=np.float32)
    bs_p = 96
    tp0 = time.perf_counter()
    with torch.no_grad():
        for st in range(0, N_new, bs_p):
            b_idx = order[st : st + bs_p]
            b_p = [new_prompts[int(i)] for i in b_idx]
            enc = tok(b_p, return_tensors="pt", padding=True, truncation=True, max_length=512, return_attention_mask=True)
            ids = enc.input_ids.to("cuda:0", non_blocking=True)
            msk = enc.attention_mask.to("cuda:0", non_blocking=True)
            try:
                lm.forward(ids)
            except _StopAtLayer10:
                pass
            h17 = captured["h10"].index_select(-1, l10_idx_gpu).to(torch.float32)
            mf = msk.unsqueeze(-1).to(torch.float32)
            new_m17[b_idx] = ((h17 * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)).cpu().numpy()

            if (st // bs_p) % 100 == 0:
                done = min(N_new, st + bs_p)
                el = time.perf_counter() - tp0
                print(f"  Scored {done}/{N_new} new prompts ({done/max(el,1e-3):.1f} p/s)", flush=True)

    h_ref.remove()

    rp_cnt = np.array([sum(1 for pat in b.ROLEPLAY_PATTERNS if pat.search(p)) for p in new_prompts], dtype=np.float64)
    w_cnt = np.array([max(1, len(p.split())) for p in new_prompts], dtype=np.float64)
    X21_new = np.column_stack([new_m17.astype(np.float64), rp_cnt, w_cnt, np.log1p(w_cnt), 1.0 / w_cnt])
    new_z4 = (X21_new @ A_4x21.T + b_4).astype(np.float32)

    all_prompts = prev_prompts + new_prompts
    all_sources = prev_sources + new_sources
    all_z4 = np.vstack([prev_z4, new_z4])
    all_m17 = np.vstack([prev_m17, new_m17])
    all_sw = np.concatenate([prev_sw, np.array(new_weights, dtype=np.float32)])

    OUT_PROMPTS_110K.write_text(json.dumps({"prompts": all_prompts, "sources": all_sources}), encoding="utf-8")
    np.savez(OUT_NPZ_110K, z4=all_z4, mean_17=all_m17, sample_weights=all_sw)
    print(f"Saved {len(all_prompts)} total exact L10 prompts -> {OUT_NPZ_110K} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
