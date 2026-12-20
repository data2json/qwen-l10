#!/usr/bin/env python3
"""Layer-10 Causal Activation Steering Probe on Qwen/Qwen3.5-4B (Scratch Experiment).

Tests whether the 6 length-deconfounded LIMA Varimax axes (Z1..Z6) + Ch 0 (response-effort demand)
at Layer 10 (`layers[10]`, feeding directly into full-attention `layers[11]`) function as clean,
orthogonal causal steering vectors:

  1. Fast 11-Layer Early-Exit Encoder (`layers[0..10]` only):
     - Extracts Layer-10 activations across LIMA train (`N = 1,030`), verifies exact parity with
       `exp1_lima_orthogonal_6d.tsv`, and locks deterministic single-item L10 -> (Ch0, Ch261, Z1..Z6) encoding.
  2. Dense 2560-D Steering Vector Extraction:
     - Lifts Z1..Z6 into dense residual space via M = Z^T H_10 / N, applies symmetric Löwdin
       orthonormalization so u_i . u_j = delta_ij in R^2560 with minimal rotation from each axis,
       and extracts u_effort (Ch 0 residual direction projected orthogonal to span(u_1..u_6)).
  3. Experiment A — Semantic Axis Steering & 6x6 Cross-Talk Sweep (alpha in {-2, -1, 0, +1, +2}):
     - Generates user prompts from neutral stubs under L10 steering along each u_k, re-encodes outputs
       through the 11-layer L10 encoder, and measures on-axis slope, r(alpha, Z_k), off-axis cross-talk,
       and unsteered base-model perplexity.
  4. Experiment B — Effort Vector (`u_effort` / Ch 0) Answer-Length & Perplexity Sweep:
     - Steers assistant generation on held-out LIMA test prompts across alpha in {-2, -1, 0, +1, +2},
       measuring answer word/char length shift and unsteered base-model answer perplexity (PPL).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

BASE_DIR = Path(__file__).resolve().parent.parent
ORTH_TSV = BASE_DIR / "exp1_lima_orthogonal_6d.tsv"
ORTH_JSON = BASE_DIR / "exp1_orthogonal_axes_transform.json"
PCA_JSON = BASE_DIR / "exp1_pca_weights.json"
OUT_VECS = BASE_DIR / "exp1_l10_steering_vectors.npz"
OUT_RESULTS = BASE_DIR / "exp1_l10_steering_results.json"

AXIS_NAMES = [
    "imaginative_vs_practical",
    "code_solving_vs_humanities_lore",
    "algorithmic_vs_interpersonal",
    "everyday_personal_vs_institutional_rules",
    "phenomena_curiosity_vs_document_drafting",
    "formal_math_verification_vs_informal_howto",
]

RAW_DIM_MAP = {
    0: "meta_prompt_length",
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
    261: "format_procedural_instructional",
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


class _EarlyStopLayer10(Exception):
    """Internal control-flow signal terminating forward execution right after `layers[10]`."""


def load_qwen35_text_only(model_id: str = "Qwen/Qwen3.5-4B", device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
    """Load Qwen3.5-4B language model directly from cached safetensors without the unused vision tower."""
    ckpt = Path(snapshot_download(model_id, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    cfg_raw = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    tcfg_dict = dict(cfg_raw["text_config"])
    tcfg_dict["_attn_implementation"] = "sdpa"
    tcfg = Qwen3_5TextConfig(**tcfg_dict)

    with init_empty_weights():
        model = Qwen3_5ForCausalLM(tcfg)

    idx_map = json.loads((ckpt / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    has_lm_prefix = any(k.startswith("model.language_model.") for k in idx_map)
    prefix = "model.language_model." if has_lm_prefix else "model."
    shards = sorted({sh for k, sh in idx_map.items() if k.startswith(prefix)})

    state_dict: dict[str, torch.Tensor] = {}
    for sh in shards:
        with safe_open(str(ckpt / sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith(prefix):
                    continue
                new_k = "model." + k[len(prefix) :]
                t = f.get_tensor(k)
                if t.is_floating_point() and not new_k.endswith(("A_log", "dt_bias")):
                    t = t.to(dtype)
                state_dict[new_k] = t

    model.load_state_dict(state_dict, strict=False, assign=True)
    model.tie_weights()
    del state_dict
    gc.collect()
    model = model.to(device).eval()
    return model, tokenizer


@torch.inference_mode()
def extract_layer10_states(
    model: Qwen3_5ForCausalLM,
    tokenizer: Any,
    texts: list[str],
    batch_size: int = 32,
    max_length: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ONLY `embed_tokens + layers[0..10]` via early-exit hook; return `(mean_acts, last_tok_acts)` in fp32."""
    dev = next(model.parameters()).device
    mean_list: list[np.ndarray] = []
    last_list: list[np.ndarray] = []
    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h10"] = h.detach()
        raise _EarlyStopLayer10()

    handle = model.model.layers[10].register_forward_hook(_hook)
    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                return_attention_mask=True,
            )
            input_ids = enc.input_ids.to(dev)
            attn_mask = enc.attention_mask.to(dev)
            try:
                model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            except _EarlyStopLayer10:
                pass
            h10 = captured["h10"].float()  # [B, T, 2560]
            mask_f = attn_mask.unsqueeze(-1).float()
            mean_h = (h10 * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            # With left-padding, index -1 is ALWAYS the final real token of every sequence!
            last_h = h10[:, -1, :]
            mean_list.append(mean_h.cpu().numpy())
            last_list.append(last_h.cpu().numpy())
    finally:
        handle.remove()

    return np.concatenate(mean_list, axis=0), np.concatenate(last_list, axis=0)


class L10OrthogonalProjector:
    """Deterministic closed-form projection from Layer-10 mean activation `h_10` + prompt text -> `(Ch0, Ch261, Z_6d)`."""

    def __init__(self, orth_cfg: dict[str, Any], pca_cfg: dict[str, Any], train_mean_acts: np.ndarray, train_prompts: list[str]):
        self.orth_cfg = orth_cfg
        self.pca_cfg = pca_cfg
        self.kept_dims: list[str] = orth_cfg["kept_dims"]
        self.creative_ids: list[int] = pca_cfg["meta_query_complexity"]["creative_ids"]
        self.mc_mean = np.array(pca_cfg["meta_query_complexity"]["pca_mean"], dtype=np.float64)
        self.mc_std = np.array(pca_cfg["meta_query_complexity"]["pca_std"], dtype=np.float64)
        self.mc_comp = np.array(pca_cfg["meta_query_complexity"]["pca_components"], dtype=np.float64)
        self.ab_comp = np.array(pca_cfg["axis_abstract_vs_practical"]["pca_components"], dtype=np.float64)

        # Fit and freeze exact train OLS parameters for creative_ids ~ [1, Ch0] and roleplay min/max on train!
        ch0_tr = train_mean_acts[:, 0].astype(np.float64)
        X_reg = np.column_stack([np.ones(len(ch0_tr)), ch0_tr])
        self.creative_betas = np.linalg.lstsq(X_reg, train_mean_acts[:, self.creative_ids].astype(np.float64), rcond=None)[0]  # [2, 6]

        rp_raw_tr = np.array([sum(1 for pat in ROLEPLAY_PATTERNS if pat.search(p)) for p in train_prompts], dtype=np.float64)
        self.rp_max = max(1.0, float(rp_raw_tr.max()))

        prep = orth_cfg["preprocessing"]
        self.raw_mean = prep["raw_mean"]
        self.raw_std = prep["raw_std"]
        self.length_beta = {k: np.array(v, dtype=np.float64) for k, v in prep["length_beta"].items()}
        self.res_mean = prep["residual_mean"]
        self.res_std = prep["residual_std"]

        # Score weight matrix W_6d: [13, 6]
        self.W_6d = np.zeros((len(self.kept_dims), 6), dtype=np.float64)
        for j, ax in enumerate(orth_cfg["canonical_6d"]["axes"]):
            for i, dname in enumerate(self.kept_dims):
                self.W_6d[i, j] = float(ax["score_weights"][dname])

    def transform(self, mean_acts: np.ndarray, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(ch0, ch261, Z_6d)` for arbitrary single or batched prompts."""
        acts = mean_acts.astype(np.float64)
        n = len(texts)
        ch0 = acts[:, 0]
        ch261 = acts[:, 261]

        raw_cols: dict[str, np.ndarray] = {}
        for cidx, dname in RAW_DIM_MAP.items():
            raw_cols[dname] = acts[:, cidx]

        c_vals = acts[:, self.creative_ids]
        raw_cols["meta_query_complexity"] = ((c_vals - self.mc_mean) / (self.mc_std + 1e-8)) @ self.mc_comp

        X_c = np.column_stack([np.ones(n), ch0])
        c_res = c_vals - (X_c @ self.creative_betas)
        raw_cols["axis_abstract_vs_practical"] = c_res @ self.ab_comp

        rp_counts = np.array([sum(1 for pat in ROLEPLAY_PATTERNS if pat.search(t)) for t in texts], dtype=np.float64)
        raw_cols["format_roleplay_framing"] = rp_counts / self.rp_max

        w_len = np.array([max(1, len(t.split())) for t in texts], dtype=np.float64)
        L_basis = np.column_stack([np.ones(n), w_len, np.log1p(w_len), 1.0 / w_len])

        Sz = np.zeros((n, len(self.kept_dims)), dtype=np.float64)
        for i, dname in enumerate(self.kept_dims):
            z0 = (raw_cols[dname] - self.raw_mean[dname]) / self.raw_std[dname]
            res = z0 - (L_basis @ self.length_beta[dname])
            Sz[:, i] = (res - self.res_mean[dname]) / self.res_std[dname]

        Z_6d = Sz @ self.W_6d
        return ch0, ch261, Z_6d


def lowdin_orthonormalize(M: np.ndarray) -> np.ndarray:
    """Symmetric Löwdin orthonormalization of rows of `M` (`[K, D]`), preserving maximal alignment with each row."""
    gram = M @ M.T
    evals, evecs = np.linalg.eigh(gram)
    inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-12))) @ evecs.T
    U = inv_sqrt @ M
    return U / np.linalg.norm(U, axis=1, keepdims=True)


@torch.inference_mode()
def generate_with_l10_steering(
    model: Qwen3_5ForCausalLM,
    tokenizer: Any,
    prompts: list[str],
    steer_vec: np.ndarray | None,
    coeff: float,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    seed: int = 42,
) -> list[str]:
    """Generate continuations while adding `coeff * steer_vec` to `layers[10]` output across all positions."""
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    handle = None
    if steer_vec is not None and abs(coeff) > 1e-9:
        delta = torch.tensor(steer_vec * coeff, device=dev, dtype=dtype).view(1, 1, -1)

        def _steer_hook(_mod, _inp, out):
            if isinstance(out, tuple):
                return (out[0] + delta,) + out[1:]
            return out + delta

        handle = model.model.layers[10].register_forward_hook(_steer_hook)

    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(dev)
        prompt_len = enc.input_ids.shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.92})
        else:
            gen_kwargs.update({"do_sample": False})

        out_ids = model.generate(**enc, **gen_kwargs)
        texts = tokenizer.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)
        return [t.strip() for t in texts]
    finally:
        if handle is not None:
            handle.remove()


@torch.inference_mode()
def compute_continuation_perplexity(
    model: Qwen3_5ForCausalLM,
    tokenizer: Any,
    prefixes: list[str],
    continuations: list[str],
    batch_size: int = 16,
) -> float:
    """Evaluate unsteered base-model perplexity on `continuations` conditioned on `prefixes` (hooks OFF)."""
    dev = next(model.parameters()).device
    total_nll = 0.0
    total_toks = 0

    for start in range(0, len(prefixes), batch_size):
        b_pre = prefixes[start : start + batch_size]
        b_con = continuations[start : start + batch_size]
        valid_pairs = [(p, c) for p, c in zip(b_pre, b_con) if c.strip()]
        if not valid_pairs:
            continue
        full_texts = [p + c for p, c in valid_pairs]
        pre_lens = [len(tokenizer(p, add_special_tokens=False).input_ids) for p, _ in valid_pairs]

        enc = tokenizer(full_texts, add_special_tokens=False, return_tensors="pt", padding=True, truncation=True, max_length=1536)
        input_ids = enc.input_ids.to(dev)
        attn_mask = enc.attention_mask.to(dev)
        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits.float()

        for bi, p_len in enumerate(pre_lens):
            # Left-padded sequence: real tokens start where attn_mask == 1
            real_start = int((attn_mask[bi] == 0).sum().item())
            ans_start = real_start + p_len
            seq_end = input_ids.shape[1]
            if ans_start >= seq_end:
                continue
            # Next-token prediction: position t-1 predicts token t
            pred_logits = logits[bi, ans_start - 1 : seq_end - 1, :]
            target_ids = input_ids[bi, ans_start:seq_end]
            loss = torch.nn.functional.cross_entropy(pred_logits, target_ids, reduction="sum")
            total_nll += float(loss.item())
            total_toks += int(target_ids.numel())

    return float(math.exp(total_nll / max(1, total_toks)))


def clean_generated_prompt(raw_text: str) -> str:
    """Extract first standalone prompt block if continuation emits quotes or trailing turns."""
    s = raw_text.strip()
    s = re.sub(r"^\s*<think>.*?</think>\s*", "", s, flags=re.S)
    for stop_marker in ("\nAssistant:", "\nAI:", "\n---", "\n\nUser:", "<|im_end|>"):
        if stop_marker in s:
            s = s.split(stop_marker, 1)[0].strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    return s.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Layer-10 Causal Steering Probe on Qwen3.5-4B")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    ap.add_argument("--alphas", type=float, nargs="+", default=[-2.0, -1.0, 0.0, 1.0, 2.0])
    ap.add_argument("--norm-fraction-per-sigma", type=float, default=0.08, help="Residual norm fraction ||delta_h||/||h_10|| per 1.0 alpha unit")
    ap.add_argument("--n-prompt-trials", type=int, default=12, help="Prompts generated per (axis, alpha) point")
    ap.add_argument("--n-test-answers", type=int, default=12, help="Held-out LIMA test prompts for Effort answer sweep")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("1. Loading LIMA 6D reference & Qwen3.5-4B (text-only bf16)...")
    with open(ORTH_TSV, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f, delimiter="\t"))
    train_rows = [r for r in all_rows if r["split"] == "train"]
    test_rows = [r for r in all_rows if r["split"] == "test"]
    train_prompts = [r["prompt"] for r in train_rows]

    Z_ref = np.array([[float(r[f"{ax}_val"]) for ax in AXIS_NAMES] for r in train_rows], dtype=np.float64)
    orth_cfg = json.loads(ORTH_JSON.read_text(encoding="utf-8"))
    pca_cfg = json.loads(PCA_JSON.read_text(encoding="utf-8"))

    model, tokenizer = load_qwen35_text_only(args.model)
    vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"   Loaded in {time.perf_counter() - t0:.1f}s (allocated VRAM: {vram_gb:.2f} GB)")

    # ------------------------------------------------------------------
    # Step 1: Extract Layer-10 states on LIMA Train (N=1,030) in ~6 sec
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    mean_acts_tr, last_acts_tr = extract_layer10_states(model, tokenizer, train_prompts, batch_size=32)
    projector = L10OrthogonalProjector(orth_cfg, pca_cfg, mean_acts_tr, train_prompts)
    ch0_tr, ch261_tr, Z_pred_tr = projector.transform(mean_acts_tr, train_prompts)

    parity_r = [float(np.corrcoef(Z_ref[:, j], Z_pred_tr[:, j])[0, 1]) for j in range(6)]
    print(f"2. Extracted 1,030 L10 states via 11-layer early-exit in {time.perf_counter() - t1:.2f}s")
    print("   Encoder parity r(Z_ref, Z_pred) across 6 axes:", [round(x, 5) for x in parity_r])

    # Also extract assistant-boundary Layer-10 states for effort vector extraction
    asst_prefixes_tr = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for p in train_prompts
    ]
    _, asst_last_tr = extract_layer10_states(model, tokenizer, asst_prefixes_tr, batch_size=32)

    # ------------------------------------------------------------------
    # Step 2: Build Orthonormal 2560-D Steering Vectors at Layer 10
    # ------------------------------------------------------------------
    # Use mean-pooled centered residual states for semantic prompt-space directions (or last-token; check alignment!)
    H_sem = last_acts_tr.astype(np.float64)
    H_sem_centered = H_sem - H_sem.mean(axis=0, keepdims=True)
    mean_h10_norm = float(np.linalg.norm(H_sem, axis=1).mean())

    # Raw regression directions M = (Z^T H_centered) / N  -> [6, 2560], then symmetric Löwdin orthonormalization
    M_raw = (Z_ref.T @ H_sem_centered) / len(Z_ref)
    M_raw_unit = M_raw / np.linalg.norm(M_raw, axis=1, keepdims=True)
    U_sem = lowdin_orthonormalize(M_raw_unit)  # [6, 2560], exact U_sem @ U_sem.T == I_6!

    # Check alignment cosine between raw regression direction and Löwdin-orthogonalized direction
    lowdin_cos = [float(np.dot(M_raw_unit[k], U_sem[k])) for k in range(6)]
    proj_stds = [float(np.std(H_sem_centered @ U_sem[k])) for k in range(6)]

    # Effort vector u_effort: regress assistant-start H_10 onto standardized Ch 0, then project orthogonal to U_sem!
    H_asst = asst_last_tr.astype(np.float64)
    H_asst_c = H_asst - H_asst.mean(axis=0, keepdims=True)
    asst_h10_norm = float(np.linalg.norm(H_asst, axis=1).mean())
    ch0_z = (ch0_tr - ch0_tr.mean()) / ch0_tr.std()
    v_eff_raw = (ch0_z @ H_asst_c) / len(ch0_z)
    # Remove any component in span(U_sem) so u_effort is strictly orthogonal to all 6 semantic vectors!
    v_eff_orth = v_eff_raw - (U_sem.T @ (U_sem @ v_eff_raw))
    u_effort = v_eff_orth / np.linalg.norm(v_eff_orth)
    eff_proj_std = float(np.std(H_asst_c @ u_effort))

    # Calibrate 1.0 alpha unit as `norm_fraction_per_sigma * ||h_10||_2` (standard CAA residual-norm calibration)
    sem_step_mag = args.norm_fraction_per_sigma * mean_h10_norm
    eff_step_mag = args.norm_fraction_per_sigma * asst_h10_norm

    print(f"3. Steering basis constructed in R^2560:")
    print(f"   ||h_10||_2 (last prompt tok) = {mean_h10_norm:.2f}, ||h_10||_2 (asst start) = {asst_h10_norm:.2f}")
    print(f"   1.0sigma step magnitude      = {sem_step_mag:.2f} ({args.norm_fraction_per_sigma*100:.1f}% of ||h_10||_2; natural 1D proj stds={[round(s,2) for s in proj_stds]})")
    print(f"   Löwdin alignment cos(raw, orth): {[round(c, 4) for c in lowdin_cos]}")
    print(f"   Max |u_i . u_j| off-diag (7x7 incl. effort): {float(np.max(np.abs(np.vstack([U_sem, u_effort]) @ np.vstack([U_sem, u_effort]).T - np.eye(7)))):.2e}")

    np.savez(
        OUT_VECS,
        U_sem=U_sem.astype(np.float32),
        u_effort=u_effort.astype(np.float32),
        axis_names=np.array(AXIS_NAMES),
        mean_h10_norm=mean_h10_norm,
        asst_h10_norm=asst_h10_norm,
        proj_stds=np.array(proj_stds),
        eff_proj_std=eff_proj_std,
    )

    # ------------------------------------------------------------------
    # Step 3: Experiment A — Closed-Loop Semantic Steering & 6x6 Cross-Talk
    # ------------------------------------------------------------------
    print("\n4. Running Experiment A: 6-Axis Semantic Prompt Steering & Cross-Talk Sweep...")
    stubs = [
        "Write one realistic, standalone message or request that a human user might send to an AI assistant. Output ONLY the user's message:",
        "Give a single authentic prompt from a real person asking an AI assistant for help or creative/technical work. Output ONLY the prompt:",
        "Draft one natural standalone user query or task for an AI assistant (no quotes or preamble, just the user prompt):",
        "Provide one plausible, self-contained user prompt to an assistant. Output ONLY the raw prompt text:",
    ]
    formatted_stubs = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for s in (stubs * ((args.n_prompt_trials + len(stubs) - 1) // len(stubs)))[: args.n_prompt_trials]
    ]

    alphas = args.alphas
    exp_a_axes: dict[str, Any] = {}
    slope_matrix = np.zeros((6, 6), dtype=np.float64)  # row = steered axis k, col = measured axis j

    for k, ax_name in enumerate(AXIS_NAMES):
        per_alpha_means: list[np.ndarray] = []
        per_alpha_ppls: list[float] = []
        samples_by_alpha: dict[str, list[str]] = {}

        for a_idx, alpha in enumerate(alphas):
            raw_outs = generate_with_l10_steering(
                model,
                tokenizer,
                formatted_stubs,
                steer_vec=U_sem[k],
                coeff=alpha * sem_step_mag,
                max_new_tokens=96,
                temperature=0.75,
                seed=100 + a_idx,
            )
            cleaned = [clean_generated_prompt(x) for x in raw_outs]
            cleaned = [x if len(x.split()) >= 3 else "Can you explain how this works?" for x in cleaned]
            m_acts, _ = extract_layer10_states(model, tokenizer, cleaned, batch_size=32)
            _, _, z_out = projector.transform(m_acts, cleaned)
            ppl = compute_continuation_perplexity(model, tokenizer, formatted_stubs, raw_outs)

            per_alpha_means.append(z_out.mean(axis=0))
            per_alpha_ppls.append(ppl)
            samples_by_alpha[f"{alpha:+.1f}"] = [c[:160] for c in cleaned[:2]]

        means_arr = np.stack(per_alpha_means, axis=0)  # [len(alphas), 6]
        a_arr = np.array(alphas, dtype=np.float64)
        a_centered = a_arr - a_arr.mean()
        denom = float(np.sum(a_centered**2))
        for j in range(6):
            slope_matrix[k, j] = float(np.sum(a_centered * (means_arr[:, j] - means_arr[:, j].mean())) / denom)

        on_r = float(np.corrcoef(a_arr, means_arr[:, k])[0, 1])
        delta_span = float(means_arr[-1, k] - means_arr[0, k])
        off_slopes = [abs(slope_matrix[k, j]) for j in range(6) if j != k]
        selectivity = abs(slope_matrix[k, k]) / max(1e-9, float(np.mean(off_slopes)))

        print(
            f"   Axis {k+1} ({ax_name:42s}): "
            f"dZ[{alphas[0]:+.0f}->{alphas[-1]:+.0f}]={delta_span:+.3f}, "
            f"slope={slope_matrix[k,k]:+.3f}, r={on_r:+.3f}, "
            f"selectivity={selectivity:.2f}x, PPL={per_alpha_ppls[0]:.1f}/{per_alpha_ppls[len(alphas)//2]:.1f}/{per_alpha_ppls[-1]:.1f}"
        )

        exp_a_axes[ax_name] = {
            "alphas": alphas,
            "mean_Z_by_alpha": [[round(float(v), 4) for v in row] for row in means_arr],
            "on_axis_slope": round(float(slope_matrix[k, k]), 4),
            "on_axis_pearson_r": round(on_r, 4),
            "on_axis_span_neg2_to_pos2": round(delta_span, 4),
            "mean_off_axis_abs_slope": round(float(np.mean(off_slopes)), 4),
            "max_off_axis_abs_slope": round(float(np.max(off_slopes)), 4),
            "selectivity_vs_mean_off": round(selectivity, 2),
            "unsteered_ppl_by_alpha": [round(p, 2) for p in per_alpha_ppls],
            "samples": samples_by_alpha,
        }

    # ------------------------------------------------------------------
    # Step 4: Experiment B — `u_effort` (Ch 0) Answer Length & PPL Sweep
    # ------------------------------------------------------------------
    print("\n5. Running Experiment B: `u_effort` (Ch 0) Answer-Length & Perplexity Sweep...")
    # Pick evenly spaced held-out test prompts of moderate length (8..60 words)
    cand_test = [r["prompt"] for r in test_rows if 8 <= int(r["word_len"]) <= 60]
    step_stride = max(1, len(cand_test) // args.n_test_answers)
    eval_prompts = cand_test[::step_stride][: args.n_test_answers]
    eval_prefixes = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for p in eval_prompts
    ]

    effort_sweep: list[dict[str, Any]] = []
    effort_examples: dict[str, dict[str, str]] = {p[:90]: {} for p in eval_prompts[:3]}

    for alpha in alphas:
        ans_outs = generate_with_l10_steering(
            model,
            tokenizer,
            eval_prefixes,
            steer_vec=u_effort,
            coeff=alpha * eff_step_mag,
            max_new_tokens=512,
            temperature=0.0,  # Greedy decoding isolates pure causal effect of alpha * u_effort!
            seed=42,
        )
        cleaned_ans = [re.sub(r"^\s*<think>.*?</think>\s*", "", a, flags=re.S).strip() for a in ans_outs]
        word_lens = [len(a.split()) for a in cleaned_ans]
        char_lens = [len(a) for a in cleaned_ans]
        ppl = compute_continuation_perplexity(model, tokenizer, eval_prefixes, cleaned_ans)

        rec = {
            "alpha": alpha,
            "mean_words": round(float(np.mean(word_lens)), 1),
            "median_words": round(float(np.median(word_lens)), 1),
            "mean_chars": round(float(np.mean(char_lens)), 1),
            "unsteered_base_ppl": round(ppl, 2),
        }
        effort_sweep.append(rec)
        print(
            f"   alpha={alpha:+4.1f}: mean_words={rec['mean_words']:6.1f}, "
            f"median_words={rec['median_words']:6.1f}, mean_chars={rec['mean_chars']:7.1f}, base_PPL={rec['unsteered_base_ppl']:.2f}"
        )
        for i in range(min(3, len(eval_prompts))):
            effort_examples[eval_prompts[i][:90]][f"{alpha:+.1f}"] = cleaned_ans[i][:280]

    a_arr = np.array(alphas, dtype=np.float64)
    w_arr = np.array([r["mean_words"] for r in effort_sweep], dtype=np.float64)
    effort_r = float(np.corrcoef(a_arr, w_arr)[0, 1])

    summary = {
        "model": args.model,
        "norm_fraction_per_sigma": args.norm_fraction_per_sigma,
        "mean_h10_norm_prompt_last": round(mean_h10_norm, 3),
        "mean_h10_norm_asst_start": round(asst_h10_norm, 3),
        "encoder_parity_pearson_r": {AXIS_NAMES[i]: round(parity_r[i], 5) for i in range(6)},
        "lowdin_alignment_cos": {AXIS_NAMES[i]: round(lowdin_cos[i], 4) for i in range(6)},
        "slope_matrix_6x6": [[round(float(v), 4) for v in row] for row in slope_matrix],
        "experiment_a_semantic_axes": exp_a_axes,
        "experiment_b_effort_sweep": {
            "pearson_r_alpha_vs_mean_words": round(effort_r, 4),
            "rows": effort_sweep,
            "sample_comparisons": effort_examples,
        },
        "total_wall_sec": round(time.perf_counter() - t0, 1),
    }
    OUT_RESULTS.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved vectors -> {OUT_VECS} and full report -> {OUT_RESULTS} in {summary['total_wall_sec']}s")


if __name__ == "__main__":
    main()
