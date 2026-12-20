#!/usr/bin/env python3
"""datamix_steerer.py — Self-Balancing L10-Steered Prompt/Completion Generator & Continuous 11D Labeler.

Clean-slate system built around Qwen/Qwen3.5-4B's Layer-10 representation space:
  - Labels ANY dataset (Hugging Face Hub or local JSONL/Parquet/TSV) with 11 continuous coordinates:
      [0..5] z1..z6         : Length-deconfounded whitened Varimax semantic coordinates (~ N(0, I_6))
      [6]    l10_ch0        : Continuous Layer-10 Channel-0 response-effort demand activation
      [7]    l10_ch261      : Continuous Layer-10 Channel-261 inverse-input-length activation
      [8]    log_in_words   : Continuous prompt length log(1 + W_prompt)
      [9]    log_out_words  : Continuous completion length log(1 + W_completion)
      [10]   decomp_breadth : Continuous completion decomposition breadth
                              log(1 + n_sections + 0.5*n_bullets + 1.5*n_code_blocks)

  - Synthesizes new prompt/completion datasets of arbitrary size (e.g. N=2,000 for 2x LIMA) matching
    the empirical 11D joint distribution of one or more reference profiles via:
      1. Stratified KDE/bootstrap target point-cloud sampling preserving joint couplings.
      2. Closed-loop Layer-10 activation steering (`layers[10]` residual injection using damped
         inverse-Jacobian cross-talk preconditioning + online integral drift cancellation).
      3. Fast 11-layer early-exit re-encoding (`layers[0..10]` only) + cosine deduplication +
         Hungarian minimum-cost bipartite matching (`linear_sum_assignment`) with running mean-balance bonus.
      4. Length-sorted batched completion synthesis conditioned on continuous `(out_words*, decomp_breadth*)`
         with closed-loop best-of-K completion selection.

Usage:
  # 1. Profile & label an existing dataset (e.g. GAIR/lima)
  python3 datamix_steerer.py label --hf-dataset GAIR/lima --split train \
      --profile-out lima_11d_profile.npz --labeled-out lima_train_11d.parquet

  # 2. Synthesize a self-balanced steered dataset matching a target profile (or weighted mix)
  python3 datamix_steerer.py generate --profile lima_11d_profile.npz \
      --n 2000 --output lima_2x_steered.parquet

  # 3. Audit Wasserstein-1 & moment fidelity between reference profile and generated dataset
  python3 datamix_steerer.py compare --ref lima_11d_profile.npz --cand lima_2x_steered.parquet
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import safe_open
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

BASE_DIR = Path(__file__).resolve().parent.parent
ORTH_JSON = BASE_DIR / "exp1_orthogonal_axes_transform.json"
PCA_JSON = BASE_DIR / "exp1_pca_weights.json"
STEER_VECS_NPZ = BASE_DIR / "exp1_l10_steering_vectors.npz"
STEER_RES_JSON = BASE_DIR / "exp1_l10_steering_results.json"
ORTH_TSV = BASE_DIR / "exp1_lima_orthogonal_6d.tsv"

COORD_NAMES = [
    "z1_imaginative_vs_practical",
    "z2_code_solving_vs_humanities",
    "z3_algorithmic_vs_interpersonal",
    "z4_personal_vs_institutional",
    "z5_curiosity_vs_doc_drafting",
    "z6_formal_math_vs_howto",
    "l10_ch0",
    "l10_ch261",
    "log_in_words",
    "log_out_words",
    "decomp_breadth",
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

# Diverse domain/topic micro-anchors to prevent lexical mode collapse across large N=2,000+ runs
TOPIC_SEEDS = [
    "distributed consensus", "fermentation chemistry", "medieval maritime trade", "compiler register allocation",
    "urban stormwater design", "jazz chord substitutions", "contract indemnification", "orbital mechanics",
    "pediatric sleep routines", "sqlite indexing", "ceramic glaze firing", "macroeconomic inflation",
    "graph coloring proofs", "wildfire ecology", "film lighting ratios", "rust borrow checker",
    "autoimmune pathways", "renaissance portraiture", "bayesian ab testing", "sourdough hydration",
    "tenant lease renewal", "bicycle drivetrain wear", "quantum spin lattices", "linguistic语ergativity".replace("语", " "),
    "postgres vacuuming", "beekeeping winterization", "constitutional federalism", "fourier audio filtering",
    "Supply-chain lead times", "migraine triggers", "victorian detective fiction", "linear programming duality",
    "kubernetes pod eviction", "soil nitrogen fixation", "board game economy balance", "latex bibliography styling",
    "battery cathode degradation", "ancient numismatics", "stochastic gradient noise", "woodworking mortise joints",
    "hospital triage scheduling", "improvisational theater", "elliptic curve cryptography", "coral reef bleaching",
    "corporate memo drafting", "espresso extraction yield", "thermodynamic entropy", "git rebase recovery",
]


class _EarlyStopLayer10(Exception):
    """Terminates forward pass immediately after `layers[10]`."""


# ===========================================================================
# 1. Completion Structural & Length Observables (Continuous)
# ===========================================================================

_SECTION_RE = re.compile(r"(^|\n)\s*(#{1,4}\s+\S|\d+[\.\)]\s+[A-Z*_`]|(?:\*\*[A-Z][^*\n]{2,55}\*\*)\s*:?)", re.M)
_BULLET_RE = re.compile(r"(^|\n)\s*[-*•]\s+\S", re.M)


def measure_completion_continuous(answer: str) -> tuple[float, float, int, int, int]:
    """Return `(log_out_words, decomp_breadth, n_sections, n_bullets, n_code_blocks)`."""
    clean = (answer or "").strip()
    words = len(clean.split()) if clean else 0
    log_out = math.log1p(words)

    # Strip fenced blocks before counting prose headings/bullets so code comments aren't miscounted as headings!
    n_code = clean.count("```") // 2
    prose_only = re.sub(r"```.*?```", "\n", clean, flags=re.S)
    n_sec = len(_SECTION_RE.findall(prose_only))
    n_bul = len(_BULLET_RE.findall(prose_only))
    breadth = math.log1p(n_sec + 0.5 * n_bul + 1.5 * n_code)
    return log_out, breadth, n_sec, n_bul, n_code


# ===========================================================================
# 2. Model Loader + 11-Layer Continuous Encoder & Steering Engine
# ===========================================================================

def lowdin_orthonormalize(M: np.ndarray) -> np.ndarray:
    gram = M @ M.T
    evals, evecs = np.linalg.eigh(gram)
    inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-12))) @ evecs.T
    U = inv_sqrt @ M
    return U / np.linalg.norm(U, axis=1, keepdims=True)


class Layer10Engine:
    """Unified Qwen3.5-4B wrapper providing 11-layer continuous labeling + batched per-item L10 steering."""

    def __init__(self, model_id: str = "Qwen/Qwen3.5-4B", device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        try:
            ckpt = Path(snapshot_download(model_id, local_files_only=True))
        except Exception:
            ckpt = Path(snapshot_download(model_id))

        self.device = torch.device(device)
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        cfg_raw = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
        tcfg_dict = dict(cfg_raw["text_config"])
        tcfg_dict["_attn_implementation"] = "sdpa"
        tcfg = Qwen3_5TextConfig(**tcfg_dict)

        with init_empty_weights():
            model = Qwen3_5ForCausalLM(tcfg)

        idx_map = json.loads((ckpt / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in idx_map) else "model."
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
        self.model = model.to(self.device).eval()

        # Load orthogonal axis transform + calibration
        self.orth_cfg = json.loads(ORTH_JSON.read_text(encoding="utf-8"))
        self.pca_cfg = json.loads(PCA_JSON.read_text(encoding="utf-8"))
        self._init_projector_and_steering()

    def _init_projector_and_steering(self) -> None:
        self.kept_dims: list[str] = self.orth_cfg["kept_dims"]
        self.creative_ids: list[int] = self.pca_cfg["meta_query_complexity"]["creative_ids"]
        self.mc_mean = np.array(self.pca_cfg["meta_query_complexity"]["pca_mean"], dtype=np.float64)
        self.mc_std = np.array(self.pca_cfg["meta_query_complexity"]["pca_std"], dtype=np.float64)
        self.mc_comp = np.array(self.pca_cfg["meta_query_complexity"]["pca_components"], dtype=np.float64)
        self.ab_comp = np.array(self.pca_cfg["axis_abstract_vs_practical"]["pca_components"], dtype=np.float64)

        prep = self.orth_cfg["preprocessing"]
        self.raw_mean = prep["raw_mean"]
        self.raw_std = prep["raw_std"]
        self.length_beta = {k: np.array(v, dtype=np.float64) for k, v in prep["length_beta"].items()}
        self.res_mean = prep["residual_mean"]
        self.res_std = prep["residual_std"]

        self.W_6d = np.zeros((len(self.kept_dims), 6), dtype=np.float64)
        for j, ax in enumerate(self.orth_cfg["canonical_6d"]["axes"]):
            for i, dname in enumerate(self.kept_dims):
                self.W_6d[i, j] = float(ax["score_weights"][dname])

        calib_cache = BASE_DIR / "exp1_datamix_l10_calibration.npz"
        if calib_cache.exists():
            cal = np.load(calib_cache)
            self.creative_betas = cal["creative_betas"]
            self.rp_max = float(cal["rp_max"])
            self.U_sem = cal["U_sem"]
            self.mean_h10_norm = float(cal["mean_h10_norm"])
            self.J_response = cal["J_response"]
            return

        # Calibrate creative_betas & U_sem once from LIMA train (`N = 1,030`) and cache to disk
        with open(ORTH_TSV, "r", encoding="utf-8") as f:
            tr_rows = [r for r in csv.DictReader(f, delimiter="\t") if r["split"] == "train"]
        tr_prompts = [r["prompt"] for r in tr_rows]
        axis_cols = [ax["name"] for ax in self.orth_cfg["canonical_6d"]["axes"]]
        Z_ref = np.array([[float(r[f"{ax}_val"]) for ax in axis_cols] for r in tr_rows], dtype=np.float64)

        mean_acts, last_acts = self.extract_l10_raw(tr_prompts, batch_size=32)
        ch0_tr = mean_acts[:, 0].astype(np.float64)
        X_reg = np.column_stack([np.ones(len(ch0_tr)), ch0_tr])
        self.creative_betas = np.linalg.lstsq(X_reg, mean_acts[:, self.creative_ids].astype(np.float64), rcond=None)[0]
        rp_raw = np.array([sum(1 for pat in ROLEPLAY_PATTERNS if pat.search(p)) for p in tr_prompts], dtype=np.float64)
        self.rp_max = max(1.0, float(rp_raw.max()))

        if STEER_VECS_NPZ.exists():
            sv = np.load(STEER_VECS_NPZ)
            self.U_sem = sv["U_sem"].astype(np.float64)
            self.mean_h10_norm = float(sv["mean_h10_norm"])
        else:
            H_c = last_acts.astype(np.float64) - last_acts.astype(np.float64).mean(axis=0, keepdims=True)
            M_raw = (Z_ref.T @ H_c) / len(Z_ref)
            self.U_sem = lowdin_orthonormalize(M_raw / np.linalg.norm(M_raw, axis=1, keepdims=True))
            self.mean_h10_norm = float(np.linalg.norm(last_acts, axis=1).mean())

        if STEER_RES_JSON.exists():
            sr = json.loads(STEER_RES_JSON.read_text(encoding="utf-8"))
            self.J_response = np.array(sr["slope_matrix_6x6"], dtype=np.float64)
        else:
            self.J_response = np.diag([0.25, 0.75, 0.35, 0.48, 0.65, 0.32])

        np.savez(
            calib_cache,
            creative_betas=self.creative_betas,
            rp_max=self.rp_max,
            U_sem=self.U_sem,
            mean_h10_norm=self.mean_h10_norm,
            J_response=self.J_response,
        )

    @torch.inference_mode()
    def extract_l10_raw(self, texts: list[str], batch_size: int = 32, max_length: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Fast 11-layer early-exit pass returning `(mean_acts [N, 2560], last_tok_acts [N, 2560])`."""
        mean_list, last_list = [], []
        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out):
            captured["h10"] = (out[0] if isinstance(out, tuple) else out).detach()
            raise _EarlyStopLayer10()

        handle = self.model.model.layers[10].register_forward_hook(_hook)
        try:
            for start in range(0, len(texts), batch_size):
                batch = [t if t.strip() else "." for t in texts[start : start + batch_size]]
                enc = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_attention_mask=True,
                )
                input_ids = enc.input_ids.to(self.device)
                attn_mask = enc.attention_mask.to(self.device)
                try:
                    self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                except _EarlyStopLayer10:
                    pass
                h10 = captured["h10"].float()
                mask_f = attn_mask.unsqueeze(-1).float()
                mean_h = (h10 * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                last_h = h10[:, -1, :]
                mean_list.append(mean_h.cpu().numpy())
                last_list.append(last_h.cpu().numpy())
        finally:
            handle.remove()

        return np.concatenate(mean_list, axis=0), np.concatenate(last_list, axis=0)

    def label_pairs(
        self, prompts: list[str], answers: list[str] | None = None, batch_size: int = 32
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute full 11D continuous coordinates `[N, 11]`, normalized `last_h10` `[N, 2560]`, and struct counts `[N, 3]`."""
        mean_acts, last_acts = self.extract_l10_raw(prompts, batch_size=batch_size)
        acts = mean_acts.astype(np.float64)
        n = len(prompts)

        ch0 = acts[:, 0]
        ch261 = acts[:, 261]

        raw_cols: dict[str, np.ndarray] = {dname: acts[:, cidx] for cidx, dname in RAW_DIM_MAP.items()}
        c_vals = acts[:, self.creative_ids]
        raw_cols["meta_query_complexity"] = ((c_vals - self.mc_mean) / (self.mc_std + 1e-8)) @ self.mc_comp
        c_res = c_vals - (np.column_stack([np.ones(n), ch0]) @ self.creative_betas)
        raw_cols["axis_abstract_vs_practical"] = c_res @ self.ab_comp
        rp_counts = np.array([sum(1 for pat in ROLEPLAY_PATTERNS if pat.search(p)) for p in prompts], dtype=np.float64)
        raw_cols["format_roleplay_framing"] = rp_counts / self.rp_max

        w_in = np.array([max(1, len(p.split())) for p in prompts], dtype=np.float64)
        log_in = np.log1p(w_in)
        L_basis = np.column_stack([np.ones(n), w_in, log_in, 1.0 / w_in])

        Sz = np.zeros((n, len(self.kept_dims)), dtype=np.float64)
        for i, dname in enumerate(self.kept_dims):
            z0 = (raw_cols[dname] - self.raw_mean[dname]) / self.raw_std[dname]
            res = z0 - (L_basis @ self.length_beta[dname])
            Sz[:, i] = (res - self.res_mean[dname]) / self.res_std[dname]

        Z_6d = Sz @ self.W_6d  # [N, 6]

        log_out = np.zeros(n, dtype=np.float64)
        breadth = np.zeros(n, dtype=np.float64)
        struct_counts = np.zeros((n, 3), dtype=np.int32)
        if answers is not None:
            for i, ans in enumerate(answers):
                lo, br, n_sec, n_bul, n_code = measure_completion_continuous(ans)
                log_out[i] = lo
                breadth[i] = br
                struct_counts[i] = (n_sec, n_bul, n_code)

        coords_11d = np.column_stack([Z_6d, ch0, ch261, log_in, log_out, breadth])
        norms = np.linalg.norm(last_acts, axis=1, keepdims=True)
        unit_h10 = (last_acts / np.maximum(norms, 1e-8)).astype(np.float32)
        return coords_11d, unit_h10, struct_counts

    @torch.inference_mode()
    def generate_batched(
        self,
        chat_prefixes: list[str],
        batch_deltas_2560: np.ndarray | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        seed: int = 42,
    ) -> list[str]:
        """Generate continuations with optional per-sequence Layer-10 steering vectors `batch_deltas_2560` (`[B, 2560]`)."""
        if not chat_prefixes:
            return []
        handle = None
        if batch_deltas_2560 is not None:
            delta_t = torch.tensor(batch_deltas_2560, device=self.device, dtype=self.dtype).unsqueeze(1)  # [B, 1, 2560]

            def _batch_steer_hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[0] == delta_t.shape[0]:
                    h_steered = h + delta_t
                else:
                    h_steered = h
                return (h_steered,) + out[1:] if isinstance(out, tuple) else h_steered

            handle = self.model.model.layers[10].register_forward_hook(_batch_steer_hook)

        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            enc = self.tokenizer(
                chat_prefixes, return_tensors="pt", padding=True, truncation=True, max_length=1536
            ).to(self.device)
            p_len = enc.input_ids.shape[1]
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "repetition_penalty": 1.05,
            }
            if temperature > 0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.92})
            else:
                gen_kwargs.update({"do_sample": False})
            out_ids = self.model.generate(**enc, **gen_kwargs)
            decoded = self.tokenizer.batch_decode(out_ids[:, p_len:], skip_special_tokens=True)
            return [re.sub(r"^\s*<think>.*?</think>\s*", "", d, flags=re.S).strip() for d in decoded]
        finally:
            if handle is not None:
                handle.remove()


# ===========================================================================
# 3. Dataset Loader & Profile I/O
# ===========================================================================

def load_qa_pairs(hf_dataset: str | None = None, split: str = "train", local_path: Path | None = None, max_rows: int = 0) -> tuple[list[str], list[str], list[str]]:
    """Extract `(prompts, answers, sources)` from any HF dataset or local Parquet/JSONL/TSV file."""
    prompts, answers, sources = [], [], []

    def _push_row(row: Mapping[str, Any], default_src: str) -> None:
        q, a = "", ""
        if "conversations" in row and isinstance(row["conversations"], list) and row["conversations"]:
            c0 = row["conversations"][0]
            c1 = row["conversations"][1] if len(row["conversations"]) > 1 else ""
            q = c0.get("content", c0.get("value", "")) if isinstance(c0, Mapping) else str(c0)
            a = c1.get("content", c1.get("value", "")) if isinstance(c1, Mapping) else str(c1)
        elif "messages" in row and isinstance(row["messages"], list) and row["messages"]:
            for m in row["messages"]:
                if isinstance(m, Mapping):
                    if m.get("role") == "user" and not q:
                        q = str(m.get("content", ""))
                    elif m.get("role") == "assistant" and not a:
                        a = str(m.get("content", ""))
        else:
            q = str(row.get("prompt") or row.get("q") or row.get("instruction") or row.get("question") or "")
            a = str(row.get("answer") or row.get("completion") or row.get("response") or row.get("output") or "")
        q = q.strip()
        if q:
            prompts.append(q)
            answers.append(a.strip())
            sources.append(str(row.get("source", default_src)))

    if hf_dataset:
        try:
            ds = datasets.load_dataset(hf_dataset, split=split, download_mode="reuse_dataset_if_exists")
        except Exception:
            ds = datasets.load_dataset(hf_dataset, split=split)
        for row in ds:
            _push_row(row, hf_dataset)
            if max_rows > 0 and len(prompts) >= max_rows:
                break
        return prompts, answers, sources

    assert local_path is not None and local_path.exists(), f"Missing dataset path: {local_path}"
    suf = local_path.suffix.lower()
    if suf == ".parquet":
        for row in pq.read_table(local_path).to_pylist():
            _push_row(row, local_path.stem)
            if max_rows > 0 and len(prompts) >= max_rows:
                break
    elif suf == ".tsv":
        with open(local_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                _push_row(row, local_path.stem)
                if max_rows > 0 and len(prompts) >= max_rows:
                    break
    else:
        with open(local_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    _push_row(json.loads(line), local_path.stem)
                    if max_rows > 0 and len(prompts) >= max_rows:
                        break
    return prompts, answers, sources


# ===========================================================================
# 4. Self-Balancing Steered Synthesizer Matching Continuous 11D Datamix
# ===========================================================================

def sample_target_cloud(
    profiles: list[tuple[np.ndarray, np.ndarray, float]],
    n_target: int,
    jitter_scale: float = 0.12,
    decorrelate_lengths: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw `n_target` 11D target coordinates + discrete struct hints `(n_sec, n_bul, n_code)` from profile mixture."""
    rng = np.random.default_rng(seed)
    weights = np.array([w for _, _, w in profiles], dtype=np.float64)
    weights /= weights.sum()
    exact = n_target * weights
    counts = np.floor(exact).astype(int)
    rem = n_target - int(counts.sum())
    if rem > 0:
        counts[np.argsort(exact - counts)[::-1][:rem]] += 1

    all_targets, all_structs = [], []
    for (coords_ref, structs_ref, _), cnt in zip(profiles, counts):
        if cnt <= 0:
            continue
        m = len(coords_ref)
        # Stratified draw across full empirical cloud (every point used floor(cnt/m) times + shuffled remainder)
        reps = cnt // m
        extra = cnt % m
        idx = np.concatenate(
            [np.tile(np.arange(m), reps), rng.choice(m, size=extra, replace=False)]
        )
        rng.shuffle(idx)
        drawn = coords_ref[idx].copy()
        drawn_st = structs_ref[idx].copy()

        if jitter_scale > 0:
            stds = np.std(coords_ref, axis=0, keepdims=True)
            noise = rng.normal(0.0, jitter_scale * stds, size=drawn.shape)
            # Keep non-negative observables bounded cleanly
            drawn[:, :6] += noise[:, :6]
            drawn[:, 6] = np.clip(drawn[:, 6] + noise[:, 6], np.percentile(coords_ref[:, 6], 1), np.percentile(coords_ref[:, 6], 99))
            drawn[:, 8] = np.clip(drawn[:, 8] + 0.5 * noise[:, 8], math.log1p(2), math.log1p(320))
            drawn[:, 9] = np.clip(drawn[:, 9] + 0.5 * noise[:, 9], math.log1p(5), math.log1p(2400))
            drawn[:, 10] = np.maximum(0.0, drawn[:, 10] + 0.4 * noise[:, 10])

        if decorrelate_lengths:
            # Optional: break scraped input-length <-> output-length confounds via independent permutation
            perm = rng.permutation(cnt)
            drawn[:, 9:11] = drawn[perm, 9:11]
            drawn_st = drawn_st[perm]

        all_targets.append(drawn)
        all_structs.append(drawn_st)

    Y = np.concatenate(all_targets, axis=0)
    S = np.concatenate(all_structs, axis=0)
    order = rng.permutation(len(Y))
    return Y[order], S[order]


def build_rich_topic_bank(seed: int = 42) -> list[str | None]:
    """Build a 5,000+ unique topic-spark bank from cached `HuggingFaceH4/no_robots` + `TOPIC_SEEDS` (35% open None)."""
    rng = np.random.default_rng(seed)
    stop = {
        "the", "and", "for", "that", "this", "with", "from", "your", "have", "what", "when", "where", "which",
        "write", "please", "make", "create", "give", "tell", "explain", "about", "into", "using", "only", "more",
        "than", "some", "would", "could", "should", "need", "want", "help", "like", "just", "also", "very",
        "short", "long", "paragraph", "essay", "story", "email", "letter", "list", "following", "below", "text",
        "words", "sentences", "bullet", "points", "include", "make", "sure", "user", "assistant", "question",
    }
    phrases: list[str] = list(TOPIC_SEEDS)
    try:
        ds = datasets.load_dataset("HuggingFaceH4/no_robots", split="train", download_mode="reuse_dataset_if_exists")
        for row in ds:
            msgs = row.get("messages") or []
            if not msgs:
                continue
            txt = str(msgs[0].get("content", ""))[:260]
            toks = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,16}", txt) if w.lower() not in stop]
            if len(toks) >= 3:
                # Pick 3 distinct content words as a loose conceptual spark (never copying sentences)
                seen: list[str] = []
                for t in toks:
                    if t not in seen:
                        seen.append(t)
                    if len(seen) == 4:
                        break
                if len(seen) >= 3:
                    phrases.append(" ".join(seen))
            if len(phrases) >= 5500:
                break
    except Exception:
        pass

    rng.shuffle(phrases)
    bank: list[str | None] = []
    for i, ph in enumerate(phrases):
        # Leave 35% completely unseeded (`None`) so L10 steering drives open/personal prompts organically
        bank.append(None if (i % 20 < 7) else ph)
    return bank


def build_prompt_elicitation_prefix(tokenizer: Any, y_target: np.ndarray, topic_anchor: str | None, variant: int) -> str:
    """Build a lightweight, rubric-free prompt-elicitation prefix conditioned on continuous length & Ch 0 / Z_1."""
    z1 = float(y_target[0])
    z5 = float(y_target[4])
    ch0 = float(y_target[6])
    target_w = max(3, min(220, int(round(math.expm1(float(y_target[8]))))))
    seed_line = f"Optional topic spark (use loosely or ignore): {topic_anchor}\n" if topic_anchor else ""

    if ch0 < 3.45 and target_w <= 10:
        sys_msg = "Output ONLY one short, natural everyday message, greeting, quick question, or playful one-liner a user might send an AI."
        usr_msg = f"Write one natural user message (~{target_w} words). Output ONLY the raw message text:"
    elif z1 > 0.75:
        sys_msg = "Output ONLY one standalone creative writing prompt, imaginative scenario, roleplay premise, or 'what-if' prompt from a user. Zero preamble or quotes."
        usr_msg = f"{seed_line}Target length: ~{target_w} words.\nOutput ONLY the user prompt:"
    elif z5 < -0.55:
        sys_msg = "Output ONLY one realistic standalone request where a user asks an assistant to draft, write, plan, or structure a concrete document, email, guide, or artifact. Zero preamble or quotes."
        usr_msg = f"{seed_line}Target length: ~{target_w} words.\nOutput ONLY the user prompt:"
    else:
        styles = [
            "Output ONLY one realistic, self-contained question or task a human user would send an AI assistant. Zero preamble or quotes.",
            "Output ONLY one authentic user prompt asking an AI to solve, explain, debug, analyze, or advise on a specific problem. Zero preamble.",
        ]
        sys_msg = styles[variant % len(styles)]
        usr_msg = f"{seed_line}Target length: ~{target_w} words.\nOutput ONLY the raw user prompt:"

    return tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


_BAD_PROMPT_META_RE = re.compile(
    r"(^(here is|sure[,!]|certainly[,!]|of course[,!])|target length:|optional topic spark:|output only the)",
    re.I,
)


def clean_candidate_prompt(raw: str) -> str:
    s = raw.strip()
    for stop in ("\nAssistant:", "\nAI:", "\n---", "\n\nAnswer:", "<|im_end|>"):
        if stop in s:
            s = s.split(stop, 1)[0].strip()
    s = re.sub(r"^(user prompt|prompt|query|user message)\s*:\s*", "", s, flags=re.I).strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    if _BAD_PROMPT_META_RE.search(s) or s.count("```") % 2 != 0:
        return ""
    return s


def build_completion_prefix(tokenizer: Any, prompt: str, y_target: np.ndarray, struct_hint: np.ndarray) -> tuple[str, int]:
    """Condition assistant completion generation on continuous `(target_out_words, target_decomp_breadth)`."""
    target_out_w = max(8, min(1600, int(round(math.expm1(float(y_target[9]))))))
    breadth = float(y_target[10])
    n_sec, n_bul, n_code = int(struct_hint[0]), int(struct_hint[1]), int(struct_hint[2])

    if breadth < 0.25 and n_code == 0:
        struct_inst = "Write in natural, cohesive paragraphs (continuous prose; avoid bullet lists or markdown headings unless explicitly asked)."
    elif n_code > 0:
        struct_inst = "Include clean, working fenced code block(s) alongside concise, accurate technical explanation."
    elif n_sec >= 2 or breadth >= 1.6:
        est_sec = max(2, min(8, n_sec if n_sec > 0 else int(round(math.expm1(breadth) / 2.0))))
        struct_inst = f"Organize clearly into ~{est_sec} focused sections or numbered steps with concise bullet points where helpful."
    else:
        struct_inst = "Use clear prose with a brief list or key points only where natural."

    sys_msg = (
        f"You are a knowledgeable, direct, authentic assistant. Aim for roughly ~{target_out_w} words "
        f"(complete every sentence cleanly without padding or meta-commentary). {struct_inst}"
    )
    prefix = tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    max_toks = max(48, min(2200, int(target_out_w * 1.85 + 48)))
    return prefix, max_toks


def synthesize_steered_prompts(
    engine: Layer10Engine,
    target_Y: np.ndarray,
    target_S: np.ndarray,
    ckpt_path: Path,
    wave_size: int = 48,
    oversample_ratio: float = 1.45,
    max_waves_multiplier: int = 4,
    norm_cap_fraction: float = 0.24,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stage 1: Closed-loop L10-steered prompt synthesis + Hungarian matching with periodic checkpointing."""
    n_total = len(target_Y)
    topic_bank = build_rich_topic_bank(seed=seed)

    prompt_cols = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    col_weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.75, 0.55, 0.85], dtype=np.float64)
    ref_mean_p = target_Y[:, prompt_cols].mean(axis=0)
    ref_std_p = np.maximum(target_Y[:, prompt_cols].std(axis=0), 0.15)

    J = engine.J_response
    JT = J.T
    lam = 0.14
    K_inv = np.linalg.inv(JT.T @ JT + lam * np.eye(6)) @ JT.T
    step_mag = 0.08 * engine.mean_h10_norm
    max_delta_norm = norm_cap_fraction * engine.mean_h10_norm

    z_base_ema = np.array([-0.55, 0.05, 0.15, 0.45, -0.85, 0.0], dtype=np.float64)
    unfilled = list(range(n_total))
    matched_prompts: dict[int, tuple[str, np.ndarray, float]] = {}
    accepted_mat = np.zeros((0, 2560), dtype=np.float32)
    running_sum_p = np.zeros(len(prompt_cols), dtype=np.float64)

    max_waves = max(6, int(math.ceil(n_total / wave_size)) * max_waves_multiplier)
    topic_cursor = 0
    last_ckpt_count = 0

    def _serialize_ckpt() -> list[dict[str, Any]]:
        rows_out = []
        for tid in sorted(matched_prompts.keys()):
            q_s, p_c, p_d = matched_prompts[tid]
            rows_out.append({
                "tid": int(tid),
                "prompt": q_s,
                "p_coords": [float(x) for x in p_c],
                "p_dist": float(p_d),
                "y_target": [float(x) for x in target_Y[tid]],
                "s_target": [int(x) for x in target_S[tid]],
            })
        save_records(rows_out, ckpt_path)
        return rows_out

    print(
        f"   [Stage 1: Steered Prompts] Matching {n_total} continuous targets "
        f"(wave={wave_size}, oversample={oversample_ratio}x, topic_bank={len(topic_bank)})...",
        flush=True,
    )
    t_start = time.perf_counter()

    for wave_idx in range(max_waves):
        if not unfilled:
            break

        b_slots = unfilled[:wave_size]
        n_cands = max(len(b_slots), int(math.ceil(len(b_slots) * oversample_ratio)))
        cand_target_ids = [b_slots[i % len(b_slots)] for i in range(n_cands)]

        prefixes: list[str] = []
        deltas = np.zeros((n_cands, 2560), dtype=np.float32)
        alphas_used = np.zeros((n_cands, 6), dtype=np.float64)

        n_acc = len(matched_prompts)
        mean_deficit_z = np.zeros(6, dtype=np.float64)
        if n_acc >= 12:
            realized_mean_z = running_sum_p[:6] / n_acc
            mean_deficit_z = np.clip(ref_mean_p[:6] - realized_mean_z, -0.85, 0.85)

        for ci, tid in enumerate(cand_target_ids):
            y_t = target_Y[tid]
            z_des = y_t[:6] + 0.75 * mean_deficit_z
            alpha_vec = np.clip(0.90 * (K_inv @ (z_des - z_base_ema)), -2.8, 2.8)
            raw_delta = step_mag * (alpha_vec @ engine.U_sem)
            d_norm = float(np.linalg.norm(raw_delta))
            if d_norm > max_delta_norm:
                raw_delta *= max_delta_norm / d_norm
            deltas[ci] = raw_delta.astype(np.float32)
            alphas_used[ci] = alpha_vec

            anchor = topic_bank[topic_cursor % len(topic_bank)]
            topic_cursor += 1
            prefixes.append(build_prompt_elicitation_prefix(engine.tokenizer, y_t, anchor, wave_idx + ci))

        raw_gens = engine.generate_batched(
            prefixes,
            batch_deltas_2560=deltas,
            max_new_tokens=136,
            temperature=0.84,
            seed=seed + wave_idx * 37,
        )
        cleaned_qs = [clean_candidate_prompt(g) for g in raw_gens]

        valid_idx = [i for i, q in enumerate(cleaned_qs) if len(q.split()) >= 2 and len(q) >= 8]
        if not valid_idx:
            continue

        v_qs = [cleaned_qs[i] for i in valid_idx]
        v_alphas = alphas_used[valid_idx]
        v_coords, v_h10, _ = engine.label_pairs(v_qs, answers=None, batch_size=48)

        est_bases = v_coords[:, :6] - (v_alphas @ JT.T)
        z_base_ema = 0.80 * z_base_ema + 0.20 * est_bases.mean(axis=0)

        # Fast vectorized cosine deduplication against accepted pool (< 0.90) & within wave (< 0.90)
        keep_local: list[int] = []
        wave_vecs: list[np.ndarray] = []
        if len(accepted_mat) > 0:
            max_acc_sims = (v_h10 @ accepted_mat.T).max(axis=1)
        else:
            max_acc_sims = np.zeros(len(v_qs), dtype=np.float32)

        for li in range(len(v_qs)):
            if max_acc_sims[li] > 0.90:
                continue
            vec = v_h10[li]
            if wave_vecs and float(np.max(np.dot(np.stack(wave_vecs), vec))) > 0.90:
                continue
            keep_local.append(li)
            wave_vecs.append(vec)

        if not keep_local:
            continue

        cand_qs = [v_qs[i] for i in keep_local]
        cand_coords = v_coords[keep_local]
        cand_vecs = v_h10[keep_local]

        # Match against up to 320 unfilled targets at once for tight multi-dimensional assignment!
        pool_tids = unfilled[: min(len(unfilled), max(wave_size * 6, 320))]
        C_cand = (cand_coords[:, prompt_cols] - ref_mean_p) / ref_std_p * col_weights
        C_targ = (target_Y[pool_tids][:, prompt_cols] - ref_mean_p) / ref_std_p * col_weights

        diff = C_cand[:, None, :] - C_targ[None, :, :]
        dist_mat = np.sqrt(np.sum(diff**2, axis=-1) / np.sum(col_weights**2))

        if len(matched_prompts) >= 10:
            cur_mean_std = ((running_sum_p / len(matched_prompts)) - ref_mean_p) / ref_std_p * col_weights
            surplus_align = (C_cand @ cur_mean_std)[:, None] * 0.32
            cost_mat = dist_mat + surplus_align
        else:
            cost_mat = dist_mat

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        progress = wave_idx / max(1, max_waves - 1)
        dist_tol = 0.85 + 1.20 * (progress**1.6)
        is_last_wave = wave_idx == max_waves - 1

        newly_filled: set[int] = set()
        new_vecs: list[np.ndarray] = []
        pairs_sorted = sorted(zip(row_ind, col_ind), key=lambda rc: dist_mat[rc[0], rc[1]])
        for r_i, c_i in pairs_sorted:
            d_val = float(dist_mat[r_i, c_i])
            if d_val <= dist_tol or is_last_wave:
                tid = pool_tids[c_i]
                matched_prompts[tid] = (cand_qs[r_i], cand_coords[r_i].copy(), d_val)
                new_vecs.append(cand_vecs[r_i])
                running_sum_p += cand_coords[r_i, prompt_cols]
                newly_filled.add(tid)

        if new_vecs:
            accepted_mat = np.vstack([accepted_mat, np.stack(new_vecs)]) if len(accepted_mat) else np.stack(new_vecs)
            unfilled = [t for t in unfilled if t not in newly_filled]

        if len(matched_prompts) - last_ckpt_count >= 250:
            _serialize_ckpt()
            last_ckpt_count = len(matched_prompts)

        elapsed = time.perf_counter() - t_start
        mean_d_val = float(np.mean([v[2] for v in matched_prompts.values()])) if matched_prompts else 0.0
        print(
            f"     Wave {wave_idx+1:03d}: +{len(newly_filled):2d} matched "
            f"({len(matched_prompts):4d}/{n_total} filled, mean_d={mean_d_val:.3f}, {elapsed:.0f}s)",
            flush=True,
        )

    return _serialize_ckpt()


def run_vllm_completions_from_ckpt(
    ckpt_path: Path,
    out_path: Path,
    model_id: str = "Qwen/Qwen3.5-4B",
    completion_candidates: int = 2,
    chunk_size: int = 256,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stage 2: High-throughput vLLM offline batch engine generating length- & breadth-calibrated completions."""
    import os
    import sys

    # Guard against stale external `flash_attn` ABI `.so` so vLLM falls back cleanly to its bundled `vllm_flash_attn`
    shim_dir = Path("/tmp/cv6_no_ext_fa")
    shim_dir.mkdir(parents=True, exist_ok=True)
    (shim_dir / "flash_attn.py").write_text(
        'raise ModuleNotFoundError("Skipping external flash_attn; using bundled vllm_flash_attn")\n', encoding="utf-8"
    )
    os.environ["PYTHONPATH"] = f"{shim_dir}:{os.environ.get('PYTHONPATH', '')}"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if str(shim_dir) not in sys.path:
        sys.path.insert(0, str(shim_dir))

    from vllm import LLM, SamplingParams

    try:
        ckpt_dir = str(Path(snapshot_download(model_id, local_files_only=True)))
    except Exception:
        ckpt_dir = model_id

    prompt_rows = pq.read_table(ckpt_path).to_pylist()
    prompt_rows.sort(key=lambda r: float(r["y_target"][9]))
    n_total = len(prompt_rows)

    print(f"   [Stage 2: vLLM Completions] Launching vLLM text-only engine for {n_total} prompts (best-of-{completion_candidates})...", flush=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=ckpt_dir,
        dtype="bfloat16",
        gpu_memory_utilization=0.80,
        max_model_len=4096,
        max_num_seqs=64,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        language_model_only=True,
    )
    tok = llm.get_tokenizer()

    records_by_tid: dict[int, dict[str, Any]] = {}
    for start in range(0, n_total, chunk_size):
        chunk = prompt_rows[start : start + chunk_size]
        all_prompts: list[str] = []
        all_sps: list[Any] = []
        item_indices: list[int] = []

        for bi, row in enumerate(chunk):
            y_t = np.array(row["y_target"], dtype=np.float64)
            s_t = np.array(row["s_target"], dtype=np.int32)
            pref, m_tok = build_completion_prefix(tok, row["prompt"], y_t, s_t)
            n_fanout = max(1, int(completion_candidates))
            all_prompts.append(pref)
            all_sps.append(
                SamplingParams(
                    n=n_fanout,
                    max_tokens=m_tok,
                    temperature=0.75 if n_fanout > 1 else 0.65,
                    top_p=0.92,
                    repetition_penalty=1.04,
                    seed=seed + start + bi * 13,
                )
            )
            item_indices.append(bi)

        v_outs = llm.generate(all_prompts, sampling_params=all_sps, use_tqdm=False)
        grouped: list[list[str]] = [[] for _ in chunk]
        for bi, out in zip(item_indices, v_outs):
            for seq_out in out.outputs:
                txt = re.sub(r"^\s*<think>.*?</think>\s*", "", seq_out.text, flags=re.S).strip()
                if txt:
                    grouped[bi].append(txt)

        for bi, row in enumerate(chunk):
            tid = int(row["tid"])
            q_str = str(row["prompt"])
            p_coords = np.array(row["p_coords"], dtype=np.float64)
            y_t = np.array(row["y_target"], dtype=np.float64)
            tgt_lo, tgt_br = float(y_t[9]), float(y_t[10])

            best_ans = grouped[bi][0] if grouped[bi] else ""
            best_score = float("inf")
            best_meas = (0.0, 0.0, 0, 0, 0)
            for cand_a in grouped[bi]:
                if not cand_a.strip():
                    continue
                lo, br, ns, nb, nc = measure_completion_continuous(cand_a)
                err = 1.2 * abs(lo - tgt_lo) + 0.9 * abs(br - tgt_br)
                if err < best_score:
                    best_score = err
                    best_ans = cand_a
                    best_meas = (lo, br, ns, nb, nc)

            realized_11d = p_coords.copy()
            realized_11d[9] = best_meas[0]
            realized_11d[10] = best_meas[1]

            rec: dict[str, Any] = {
                "id": f"lima2k_{tid:05d}",
                "messages": [
                    {"role": "user", "content": q_str},
                    {"role": "assistant", "content": best_ans},
                ],
                "prompt": q_str,
                "answer": best_ans,
                "candidate_answers": [c for c in grouped[bi] if c.strip()],
                "prompt_match_dist": round(float(row["p_dist"]), 4),
                "completion_match_err": round(best_score, 4),
            }
            for ci_idx, cname in enumerate(COORD_NAMES):
                rec[cname] = round(float(realized_11d[ci_idx]), 5)
                rec[f"target_{cname}"] = round(float(y_t[ci_idx]), 5)
            records_by_tid[tid] = rec

        # Save incremental progress after every 256-item chunk!
        partial = [records_by_tid[k] for k in sorted(records_by_tid.keys())]
        save_records(partial, out_path)
        print(
            f"     vLLM chunk {start + len(chunk):4d}/{n_total} saved ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    return [records_by_tid[k] for k in sorted(records_by_tid.keys())]


# ===========================================================================
# 4B. Stage 3 — Local `Intern-Decision-4B` General Answer Quality Annotator (G1..G8)
# ===========================================================================

DECISION_TOKEN = "<decision>"
DECISION_DEFAULT_TEMP = 1.99241824
DECISION_SYSTEM_PROMPT = (
    "You are a careful decision assistant. Use the state and decision schema in the user message "
    "to make the requested decisions. For every field, choose exactly one answer symbol (e.g. A, B, C, ...) "
    "from its listed options and return one valid JSON object mapping each field name to its chosen symbol. "
    "Use the field names and symbols exactly as given. Do not include explanations, Markdown, or extra text."
)


class InternDecisionQualityJudge:
    """In-process local `internlm/Intern-Decision-4B` evaluator scoring G1..G8 (`noul`) in ONE forward pass per pair."""

    def __init__(
        self,
        model_id_or_path: str = "internlm/Intern-Decision-4B",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        temperature: float = DECISION_DEFAULT_TEMP,
        micro_batch_size: int = 12,
        max_length: int = 8192,
    ):
        from general_answer_rubric import GENERAL_ANSWER_SPECS, build_decision_noul_questions

        p = Path(model_id_or_path)
        if p.exists():
            ckpt = p.resolve()
        else:
            try:
                ckpt = Path(snapshot_download(model_id_or_path, local_files_only=True))
            except Exception:
                ckpt = Path(snapshot_download(model_id_or_path))

        self.device = torch.device(device)
        self.dtype = dtype
        self.temperature = float(temperature)
        self.micro_batch_size = max(1, int(micro_batch_size))
        self.max_length = int(max_length)
        self.specs = GENERAL_ANSWER_SPECS
        self.questions = build_decision_noul_questions()
        self.field_keys = tuple(self.questions.keys())

        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
        self.tokenizer.padding_side = "left"
        if DECISION_TOKEN not in self.tokenizer.get_added_vocab():
            raise ValueError(f"Checkpoint {ckpt} missing trained {DECISION_TOKEN!r} token")
        self.marker_id = int(self.tokenizer.convert_tokens_to_ids(DECISION_TOKEN))
        self.pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0)

        # In Intern-Decision `noul`, options are strictly `[('no', no_desc), ('yes', yes_desc)]` -> A='no', B='yes'
        tid_a = self.tokenizer.encode("A", add_special_tokens=False)
        tid_b = self.tokenizer.encode("B", add_special_tokens=False)
        assert len(tid_a) == 1 and len(tid_b) == 1
        self.no_tid = int(tid_a[0])
        self.yes_tid = int(tid_b[0])

        # Pre-render static G1..G8 schema text & `<decision>` assistant skeleton once
        schema_lines: list[str] = []
        for fk, qdef in self.questions.items():
            crit = qdef["criteria"]
            no_desc = str(crit["no"]).replace(DECISION_TOKEN, "<dec_tok>")
            yes_desc = str(crit["yes"]).replace(DECISION_TOKEN, "<dec_tok>")
            schema_lines.append(f"{fk}: {qdef['instructions']}")
            schema_lines.append(f"    A = no: {no_desc}")
            schema_lines.append(f"    B = yes: {yes_desc}")
        self.schema_block = "\n".join(schema_lines)
        self.skeleton_json = json.dumps(dict.fromkeys(self.field_keys, DECISION_TOKEN), ensure_ascii=False, indent=4)

        # Load ONLY language model weights (`Qwen3_5ForCausalLM`), skipping vision tower & projector (~667 MB saved)
        cfg_raw = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
        tcfg_dict = dict(cfg_raw["text_config"])
        tcfg_dict["_attn_implementation"] = "sdpa"
        tcfg = Qwen3_5TextConfig(**tcfg_dict)

        with init_empty_weights():
            model = Qwen3_5ForCausalLM(tcfg)

        idx_map = json.loads((ckpt / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in idx_map) else "model."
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
        self.model = model.to(self.device).eval()

    def compile_pair_ids(self, query: str, response: str) -> tuple[list[int], list[int]]:
        from general_answer_rubric import build_decision_state

        q_clean = query.replace(DECISION_TOKEN, "<dec_tok>")
        r_clean = response.replace(DECISION_TOKEN, "<dec_tok>")

        def _render_ids(r_txt: str) -> list[int]:
            state_str = build_decision_state(q_clean, r_txt)
            state_json = json.dumps(state_str, ensure_ascii=False, indent=2)
            user_text = (
                "Return one answer for every field using the supplied answer symbols.\n\n"
                f"## State\n{state_json}\n## Decision schema\n{self.schema_block}"
            )
            messages = [
                {"role": "system", "content": DECISION_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": self.skeleton_json},
            ]
            txt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, enable_thinking=False, add_vision_id=True
            )
            return self.tokenizer(txt, add_special_tokens=False).input_ids

        ids = _render_ids(r_clean)
        if len(ids) > self.max_length:
            # Preserve head + tail of ultra-long responses if exceeding 8,192 tokens
            words = r_clean.split()
            keep_w = max(200, int(len(words) * 0.65))
            r_trim = " ".join(words[: keep_w // 2]) + "\n...[truncated]...\n" + " ".join(words[-keep_w // 2 :])
            ids = _render_ids(r_trim)

        m_pos = [i - 1 for i, tid in enumerate(ids) if tid == self.marker_id]
        if len(m_pos) != len(self.field_keys):
            raise ValueError(f"Expected {len(self.field_keys)} <decision> markers, got {len(m_pos)}")
        return ids, m_pos

    @torch.inference_mode()
    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        """Score a list of `(query, response)` pairs on G1..G8, returning `summarize_rubric_scores` dicts."""
        from general_answer_rubric import summarize_rubric_scores

        if not pairs:
            return []
        encoded: list[tuple[int, list[int], list[int]]] = []
        for idx, (q, r) in enumerate(pairs):
            ids, m_pos = self.compile_pair_ids(q, r)
            encoded.append((idx, ids, m_pos))

        # Sort by token length so left-padding waste is minimal
        encoded.sort(key=lambda x: len(x[1]))
        results: list[dict[str, Any] | None] = [None] * len(pairs)

        cursor = 0
        while cursor < len(encoded):
            est_len = len(encoded[cursor][1])
            mb = 4 if est_len > 2800 else (8 if est_len > 1600 else self.micro_batch_size)
            chunk = encoded[cursor : cursor + mb]
            cursor += len(chunk)

            max_seq = max(len(x[1]) for x in chunk)
            batch_ids = torch.full((len(chunk), max_seq), self.pad_id, dtype=torch.long, device=self.device)
            attn_mask = torch.zeros((len(chunk), max_seq), dtype=torch.long, device=self.device)
            shifted_pos: list[list[int]] = []
            min_s_pos = max_seq

            for bi, (_, ids, m_pos) in enumerate(chunk):
                pad_len = max_seq - len(ids)
                batch_ids[bi, pad_len:] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attn_mask[bi, pad_len:] = 1
                s_pos = [p + pad_len for p in m_pos]
                shifted_pos.append(s_pos)
                min_s_pos = min(min_s_pos, min(s_pos))

            tail_keep = max(1, max_seq - min_s_pos)
            tail_offset = max_seq - tail_keep
            logits_tail = self.model(
                input_ids=batch_ids,
                attention_mask=attn_mask,
                use_cache=False,
                logits_to_keep=tail_keep,
            ).logits

            pair_tids = [self.no_tid, self.yes_tid]
            for bi, (orig_idx, _, _) in enumerate(chunk):
                s_pos = shifted_pos[bi]
                p_yes_map: dict[str, float] = {}
                for fi, fk in enumerate(self.field_keys):
                    rel_pos = s_pos[fi] - tail_offset
                    cand_logits = logits_tail[bi, rel_pos, pair_tids].float()
                    # Exact Intern-Decision temperature calibration: softmax(log(softmax(z)) / T) == softmax(z / T)
                    cal_probs = torch.softmax(cand_logits / self.temperature, dim=-1)
                    p_yes_map[fk] = float(cal_probs[1].item())
                results[orig_idx] = summarize_rubric_scores(p_yes_map)

        return [r for r in results if r is not None]


def annotate_and_select_records(
    records: list[dict[str, Any]],
    decision_model: str = "internlm/Intern-Decision-4B",
    micro_batch_size: int = 12,
    judge_top_m: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run local Intern-Decision-4B across records (pre-funneling `n=X` -> `top_m` datamix matches on CPU)."""
    from general_answer_rubric import GENERAL_ANSWER_SPECS

    t0 = time.perf_counter()
    judge = InternDecisionQualityJudge(model_id_or_path=decision_model, micro_batch_size=micro_batch_size)

    # Flatten candidate (prompt, answer) pairs; if `len(cands) > judge_top_m`, pre-filter on CPU by 11D datamix fit!
    flat_pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, int, list[str]]] = []
    for rec in records:
        q = str(rec.get("prompt") or rec["messages"][0]["content"])
        cands_raw = rec.get("candidate_answers")
        if not isinstance(cands_raw, list) or not cands_raw:
            cands = [str(rec.get("answer") or rec["messages"][1]["content"])]
        else:
            # Deduplicate identical rollouts & pre-rank by continuous `(log_out_words, decomp_breadth)` + closed fences
            uniq_c: list[str] = []
            for c in cands_raw:
                cs = str(c).strip()
                if cs and cs not in uniq_c:
                    uniq_c.append(cs)
            if not uniq_c:
                uniq_c = [str(rec.get("answer") or "")]
            if judge_top_m > 0 and len(uniq_c) > judge_top_m and "target_log_out_words" in rec:
                tgt_lo = float(rec["target_log_out_words"])
                tgt_br = float(rec["target_decomp_breadth"])
                ranked = sorted(
                    uniq_c,
                    key=lambda ca: (
                        (2.0 if ca.count("```") % 2 != 0 else 0.0)
                        + 1.2 * abs(measure_completion_continuous(ca)[0] - tgt_lo)
                        + 0.9 * abs(measure_completion_continuous(ca)[1] - tgt_br)
                    ),
                )
                cands = ranked[:judge_top_m]
            else:
                cands = uniq_c
        s_idx = len(flat_pairs)
        for ca in cands:
            flat_pairs.append((q, str(ca)))
        spans.append((s_idx, len(flat_pairs), [str(c) for c in cands]))

    print(
        f"   [Stage 3: Intern-Decision-4B Quality Judge] Scoring {len(flat_pairs)} (query, response) pairs across G1..G8...",
        flush=True,
    )
    all_scores = []
    step_sz = 256
    for start in range(0, len(flat_pairs), step_sz):
        sub_scores = judge.score_pairs(flat_pairs[start : start + step_sz])
        all_scores.extend(sub_scores)
        print(
            f"     Judged {min(len(flat_pairs), start + step_sz):4d}/{len(flat_pairs)} pairs ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    del judge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    updated_records: list[dict[str, Any]] = []
    upgraded_by_gate = 0

    for rec, (s_i, e_i, cands) in zip(records, spans):
        cand_scores = all_scores[s_i:e_i]
        q_str = str(rec.get("prompt") or rec["messages"][0]["content"])

        if len(cands) > 1 and "target_log_out_words" in rec and "target_decomp_breadth" in rec:
            tgt_lo = float(rec["target_log_out_words"])
            tgt_br = float(rec["target_decomp_breadth"])
            any_hard_pass = any(cs["q_hard_pass"] for cs in cand_scores)
            best_j = 0
            best_obj = float("inf")
            for j, (ca, cs) in enumerate(zip(cands, cand_scores)):
                if any_hard_pass and not cs["q_hard_pass"]:
                    continue
                lo, br, _, _, _ = measure_completion_continuous(ca)
                dmix_err = 1.2 * abs(lo - tgt_lo) + 0.9 * abs(br - tgt_br)
                # Reward higher G1..G8 quality while respecting continuous datamix target
                obj = dmix_err - 0.85 * float(cs["q_score"])
                if obj < best_obj:
                    best_obj = obj
                    best_j = j
            chosen_ans = cands[best_j]
            chosen_q = cand_scores[best_j]
            if chosen_ans != rec.get("answer"):
                upgraded_by_gate += 1
            lo, br, _, _, _ = measure_completion_continuous(chosen_ans)
            rec["answer"] = chosen_ans
            rec["messages"] = [
                {"role": "user", "content": q_str},
                {"role": "assistant", "content": chosen_ans},
            ]
            rec["log_out_words"] = round(lo, 5)
            rec["decomp_breadth"] = round(br, 5)
        else:
            chosen_q = cand_scores[0]

        # Drop transient multi-candidate list from final serialized rows to keep Parquet/JSONL lean
        rec.pop("candidate_answers", None)
        rec.update(chosen_q)
        updated_records.append(rec)

    # Summarize dataset-wide G1..G8 quality statistics
    n_recs = max(1, len(updated_records))
    hard_pass_rate = sum(1 for r in updated_records if r["q_hard_pass"]) / n_recs
    mean_q = float(np.mean([r["q_score"] for r in updated_records]))
    p10_q, p50_q, p90_q = (float(x) for x in np.percentile([r["q_score"] for r in updated_records], [10, 50, 90]))

    gate_summary: dict[str, Any] = {}
    print(f"\n=== Intern-Decision-4B General Answer Quality Summary (N={len(updated_records)}) ===")
    print(f"Hard-Gate Pass Rate (G1 & G4 & G8): {hard_pass_rate*100:.2f}% | Mean q_score: {mean_q:.4f} (P10={p10_q:.3f}, P50={p50_q:.3f}, P90={p90_q:.3f})")
    if upgraded_by_gate:
        print(f"Candidate upgrades driven by G1..G8 quality gate: {upgraded_by_gate}/{len(updated_records)}")
    for s in GENERAL_ANSWER_SPECS:
        col = f"q_{s.id.lower()}_{s.dimension}"
        vals = np.array([float(r[col]) for r in updated_records])
        pass_pct = float(np.mean(vals >= 0.5) * 100.0)
        mean_p = float(np.mean(vals))
        tag = "HARD" if s.is_hard_gate else "soft"
        print(f"  {s.id} ({tag:4s}, w={s.weight:4.2f}) {s.dimension:24s}: mean_P(YES)={mean_p:.4f} | pass(>=0.5)={pass_pct:6.2f}%")
        gate_summary[col] = {"mean_p_yes": round(mean_p, 4), "pass_pct": round(pass_pct, 2)}

    q_report = {
        "n_scored": len(updated_records),
        "hard_gate_pass_rate": round(hard_pass_rate, 4),
        "mean_q_score": round(mean_q, 4),
        "q_score_quantiles_10_50_90": [round(p10_q, 4), round(p50_q, 4), round(p90_q, 4)],
        "candidate_upgrades": upgraded_by_gate,
        "gates": gate_summary,
        "judge_wall_sec": round(time.perf_counter() - t0, 1),
    }
    return updated_records, q_report


# ===========================================================================
# 5. Continuous Distribution Fidelity Report (Moments + Wasserstein-1)
# ===========================================================================

def compare_distributions(ref_coords: np.ndarray, cand_coords: np.ndarray) -> dict[str, Any]:
    report: dict[str, Any] = {"n_ref": len(ref_coords), "n_cand": len(cand_coords), "dimensions": {}}
    print(f"\n=== 11D Continuous Datamix Fidelity (Ref N={len(ref_coords)} vs Cand N={len(cand_coords)}) ===")
    print(f"{'Dimension':32s} | {'Ref Mean±Std':16s} | {'Cand Mean±Std':16s} | {'W1 / Std':8s} | {'Ref P50':7s} | {'Cand P50':8s}")
    print("-" * 102)
    w1_ratios = []
    for j, cname in enumerate(COORD_NAMES):
        r_col = ref_coords[:, j]
        c_col = cand_coords[:, j]
        r_m, r_s = float(np.mean(r_col)), max(1e-6, float(np.std(r_col)))
        c_m, c_s = float(np.mean(c_col)), float(np.std(c_col))
        w1 = float(wasserstein_distance(r_col, c_col))
        w1_norm = w1 / r_s
        w1_ratios.append(w1_norm)
        r_p50, c_p50 = float(np.median(r_col)), float(np.median(c_col))
        print(f"{cname:32s} | {r_m:+7.3f} ± {r_s:5.3f} | {c_m:+7.3f} ± {c_s:5.3f} | {w1_norm:8.3f} | {r_p50:+7.3f} | {c_p50:+8.3f}")
        report["dimensions"][cname] = {
            "ref_mean": round(r_m, 4),
            "ref_std": round(r_s, 4),
            "cand_mean": round(c_m, 4),
            "cand_std": round(c_s, 4),
            "wasserstein_1": round(w1, 4),
            "wasserstein_1_in_ref_stds": round(w1_norm, 4),
            "ref_quantiles_10_50_90": [round(float(x), 4) for x in np.percentile(r_col, [10, 50, 90])],
            "cand_quantiles_10_50_90": [round(float(x), 4) for x in np.percentile(c_col, [10, 50, 90])],
        }
    corr_ref = np.corrcoef(ref_coords, rowvar=False)
    corr_cand = np.corrcoef(cand_coords, rowvar=False)
    corr_mae = float(np.mean(np.abs(corr_ref - corr_cand)))
    report["mean_normalized_w1"] = round(float(np.mean(w1_ratios)), 4)
    report["joint_11x11_corr_mae"] = round(corr_mae, 4)
    print("-" * 102)
    print(f"Mean Standardized Wasserstein-1 = {report['mean_normalized_w1']:.3f} stds | 11x11 Joint Correlation MAE = {corr_mae:.3f}")
    return report


# ===========================================================================
# 6. CLI Entrypoint (`label`, `generate`, `compare`)
# ===========================================================================

def save_records(records: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".parquet":
        pq.write_table(pa.Table.from_pylist(records), out_path, compression="zstd")
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Self-Balancing L10-Steered Generator & Continuous 11D Datamix Labeler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lbl = sub.add_parser("label", help="Label any dataset with continuous 11D coordinates and save datamix profile")
    p_lbl.add_argument("--hf-dataset", type=str, default=None, help="Hugging Face dataset repo ID (e.g. GAIR/lima)")
    p_lbl.add_argument("--split", type=str, default="train")
    p_lbl.add_argument("--input", type=Path, default=None, help="Local .parquet / .jsonl / .tsv input dataset")
    p_lbl.add_argument("--max-rows", type=int, default=0)
    p_lbl.add_argument("--source-filter", type=str, default=None, help="Optional source filter (e.g. 'authors')")
    p_lbl.add_argument("--profile-out", type=Path, required=True, help="Output .npz datamix profile path")
    p_lbl.add_argument("--labeled-out", type=Path, default=None, help="Optional labeled dataset output (.parquet or .jsonl)")
    p_lbl.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")

    p_gen = sub.add_parser("generate", help="Synthesize a self-balanced steered dataset matching reference profile(s)")
    p_gen.add_argument("--profile", action="append", required=True, help="Profile path or path:weight (e.g. lima.npz:0.8)")
    p_gen.add_argument("--n", type=int, required=True, help="Target number of examples to synthesize (e.g. 2000)")
    p_gen.add_argument("--output", type=Path, required=True, help="Output .parquet or .jsonl path")
    p_gen.add_argument("--jsonl-out", type=Path, default=None, help="Optional secondary JSONL output path for TRL/SFT")
    p_gen.add_argument("--report-out", type=Path, default=None, help="Optional JSON fidelity report path")
    p_gen.add_argument("--wave-size", type=int, default=48)
    p_gen.add_argument("--oversample", type=float, default=1.45)
    p_gen.add_argument("--completion-candidates", type=int, default=4, help="vLLM parallel fan-out SamplingParams(n=X) sharing prompt KV")
    p_gen.add_argument("--judge-top-m", type=int, default=2, help="Pre-funnel top M datamix-aligned completions per prompt into Intern-Decision-4B (0=score all X)")
    p_gen.add_argument("--decorrelate-lengths", action="store_true", help="Permute input vs output length coupling")
    p_gen.add_argument("--resume-prompts", action="store_true", help="Reuse existing .prompts_ckpt.parquet if complete")
    p_gen.add_argument("--decision-model", type=str, default="internlm/Intern-Decision-4B", help="Local Intern-Decision model for G1..G8 quality annotations")
    p_gen.add_argument("--no-quality-judge", action="store_true", help="Skip Stage-3 Intern-Decision-4B G1..G8 annotation")
    p_gen.add_argument("--trl-jsonl-out", type=Path, default=None, help="Optional pure {'messages': [...]} JSONL output path")
    p_gen.add_argument("--filter-hard-pass", action="store_true", help="Only include q_hard_pass==True rows in --trl-jsonl-out")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")

    p_ann = sub.add_parser("annotate", help="Attach local Intern-Decision-4B G1..G8 quality annotations to an existing dataset")
    p_ann.add_argument("--input", type=Path, required=True, help="Input .parquet or .jsonl dataset")
    p_ann.add_argument("--output", type=Path, required=True, help="Output annotated .parquet or .jsonl dataset")
    p_ann.add_argument("--jsonl-out", type=Path, default=None, help="Optional full annotated .jsonl output")
    p_ann.add_argument("--trl-jsonl-out", type=Path, default=None, help="Optional clean {'messages': [...]} TRL JSONL output")
    p_ann.add_argument("--filter-hard-pass", action="store_true", help="Keep only q_hard_pass==True rows in --trl-jsonl-out")
    p_ann.add_argument("--report-out", type=Path, default=None, help="Optional JSON quality summary report")
    p_ann.add_argument("--decision-model", type=str, default="internlm/Intern-Decision-4B")
    p_ann.add_argument("--micro-batch", type=int, default=12)

    p_vllm = sub.add_parser("complete-vllm", help="Internal/standalone Stage-2 vLLM completion runner from prompt ckpt")
    p_vllm.add_argument("--ckpt", type=Path, required=True)
    p_vllm.add_argument("--output", type=Path, required=True)
    p_vllm.add_argument("--completion-candidates", type=int, default=2)
    p_vllm.add_argument("--chunk-size", type=int, default=256)
    p_vllm.add_argument("--seed", type=int, default=42)
    p_vllm.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")

    p_cmp = sub.add_parser("compare", help="Compare 11D distribution fidelity between reference profile and dataset")
    p_cmp.add_argument("--ref", type=Path, required=True, help="Reference .npz profile")
    p_cmp.add_argument("--cand", type=Path, required=True, help="Candidate .parquet / .jsonl / .npz")

    args = ap.parse_args()

    if args.cmd == "label":
        t0 = time.perf_counter()
        prompts, answers, sources = load_qa_pairs(args.hf_dataset, args.split, args.input, args.max_rows)
        if args.source_filter:
            keep = [i for i, s in enumerate(sources) if s == args.source_filter]
            prompts = [prompts[i] for i in keep]
            answers = [answers[i] for i in keep]
            sources = [sources[i] for i in keep]
        print(f"Loaded {len(prompts)} pairs. Running 11-layer Layer-10 continuous labeler...")
        eng = Layer10Engine(args.model)
        coords_11d, _, struct_counts = eng.label_pairs(prompts, answers, batch_size=32)

        args.profile_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.profile_out,
            coords_11d=coords_11d.astype(np.float32),
            struct_counts=struct_counts.astype(np.int32),
            coord_names=np.array(COORD_NAMES),
            sources=np.array(sources),
        )
        print(f"Saved 11D profile ({coords_11d.shape}) -> {args.profile_out} in {time.perf_counter() - t0:.1f}s")

        if args.labeled_out:
            recs = []
            for i in range(len(prompts)):
                r: dict[str, Any] = {
                    "idx": i,
                    "source": sources[i],
                    "prompt": prompts[i],
                    "answer": answers[i],
                }
                for j, cname in enumerate(COORD_NAMES):
                    r[cname] = round(float(coords_11d[i, j]), 5)
                recs.append(r)
            save_records(recs, args.labeled_out)
            print(f"Saved labeled dataset -> {args.labeled_out}")
        return

    if args.cmd == "complete-vllm":
        run_vllm_completions_from_ckpt(
            ckpt_path=args.ckpt,
            out_path=args.output,
            model_id=args.model,
            completion_candidates=args.completion_candidates,
            chunk_size=args.chunk_size,
            seed=args.seed,
        )
        return

    if args.cmd == "generate":
        import os
        import subprocess
        import sys

        t0 = time.perf_counter()
        prof_list: list[tuple[np.ndarray, np.ndarray, float]] = []
        for spec in args.profile:
            if ":" in spec and not Path(spec).exists():
                p_str, w_str = spec.rsplit(":", 1)
                w = float(w_str)
            else:
                p_str, w = spec, 1.0
            pdata = np.load(p_str)
            prof_list.append((pdata["coords_11d"].astype(np.float64), pdata["struct_counts"].astype(np.int32), w))

        target_Y, target_S = sample_target_cloud(
            prof_list, args.n, decorrelate_lengths=args.decorrelate_lengths, seed=args.seed
        )
        ckpt_path = args.output.with_suffix(".prompts_ckpt.parquet")

        need_stage1 = True
        if args.resume_prompts and ckpt_path.exists():
            existing = pq.read_table(ckpt_path).num_rows
            if existing == args.n:
                print(f"   [Stage 1] Resuming from complete prompt checkpoint ({existing} rows): {ckpt_path}", flush=True)
                need_stage1 = False

        if need_stage1:
            eng = Layer10Engine(args.model)
            synthesize_steered_prompts(
                eng,
                target_Y,
                target_S,
                ckpt_path=ckpt_path,
                wave_size=args.wave_size,
                oversample_ratio=args.oversample,
                seed=args.seed,
            )
            # Release Stage-1 PyTorch model & CUDA cache completely before spawning vLLM Stage 2!
            del eng
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        env = dict(os.environ)
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "complete-vllm",
            "--ckpt", str(ckpt_path),
            "--output", str(args.output),
            "--completion-candidates", str(args.completion_candidates),
            "--seed", str(args.seed),
            "--model", args.model,
        ]
        subprocess.run(cmd, env=env, check=True)

        records = pq.read_table(args.output).to_pylist() if args.output.suffix.lower() == ".parquet" else [
            json.loads(line) for line in open(args.output, encoding="utf-8") if line.strip()
        ]

        q_report = None
        if not args.no_quality_judge:
            records, q_report = annotate_and_select_records(
                records, decision_model=args.decision_model, judge_top_m=args.judge_top_m
            )
            save_records(records, args.output)
        else:
            for r in records:
                r.pop("candidate_answers", None)
            save_records(records, args.output)

        if args.jsonl_out:
            save_records(records, args.jsonl_out)
        if args.trl_jsonl_out:
            trl_rows = [
                {"messages": r["messages"]}
                for r in records
                if (not args.filter_hard_pass or r.get("q_hard_pass", True))
            ]
            save_records(trl_rows, args.trl_jsonl_out)

        cand_coords = np.array([[r[c] for c in COORD_NAMES] for r in records], dtype=np.float64)
        rep = compare_distributions(target_Y, cand_coords)
        if q_report is not None:
            rep["quality_rubric_summary"] = q_report
        rep["wall_sec"] = round(time.perf_counter() - t0, 1)
        if args.report_out:
            args.report_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"Saved {len(records)} synthesized & annotated rows -> {args.output} ({rep['wall_sec']}s)", flush=True)
        return

    if args.cmd == "annotate":
        records = pq.read_table(args.input).to_pylist() if args.input.suffix.lower() == ".parquet" else [
            json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()
        ]
        records, q_report = annotate_and_select_records(
            records, decision_model=args.decision_model, micro_batch_size=args.micro_batch
        )
        save_records(records, args.output)
        if args.jsonl_out:
            save_records(records, args.jsonl_out)
        if args.trl_jsonl_out:
            trl_rows = [
                {"messages": r["messages"]}
                for r in records
                if (not args.filter_hard_pass or r.get("q_hard_pass", True))
            ]
            save_records(trl_rows, args.trl_jsonl_out)
            print(f"Saved {len(trl_rows)}/{len(records)} TRL rows -> {args.trl_jsonl_out}")
        if args.report_out:
            args.report_out.write_text(json.dumps(q_report, indent=2), encoding="utf-8")
        print(f"Saved {len(records)} G1..G8 quality-annotated rows -> {args.output}")
        return

    if args.cmd == "compare":
        ref_c = np.load(args.ref)["coords_11d"].astype(np.float64)
        if args.cand.suffix.lower() == ".npz":
            cand_c = np.load(args.cand)["coords_11d"].astype(np.float64)
        elif args.cand.suffix.lower() == ".parquet":
            tbl = pq.read_table(args.cand).to_pylist()
            cand_c = np.array([[row[c] for c in COORD_NAMES] for row in tbl], dtype=np.float64)
        else:
            rows = [json.loads(line) for line in open(args.cand, encoding="utf-8") if line.strip()]
            cand_c = np.array([[row[c] for c in COORD_NAMES] for row in rows], dtype=np.float64)
        compare_distributions(ref_c, cand_c)


if __name__ == "__main__":
    main()
