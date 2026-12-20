#!/usr/bin/env python3
"""
l10_voyager_demo.py — Frozen 4-Arm Head-to-Head Demonstration Combining
Layer-10 Manifold Control (`qwen-l10`) with DataVOYAGER DPP + Textual Gradients (`DataVOYAGER`).

Zero external topic corpus (`0` `no_robots` sparks in every arm).
Single local `Qwen/Qwen3.5-4B` backbone (`~7.8 GB` BF16 VRAM, zero `Qwen3-Embedding-4B` model):
  - `layers[10]` -> length-deconfounded 6D/9D prompt manifold + 81-cell coordinates
  - `layers[19]` -> unit-normalized dense topical sentence embeddings for VOYAGER's
                    `0.7 * RBF + 0.3 * Jaccard` DPP & Schur-complement marginal-gain kernel
  - `trit_router_81` -> `4.1 us` C99 CPU pre-screening of candidate prompts before GPU encoding

Arms compared (`N = 96` prompts each, calibrated strictly on `LIMA-train` `N=1,030` and
evaluated strictly against locked-out `LIMA-test` `N=300`):
  1. `unsteered_llm`     : Standard diverse-prompt generation (no L10, no VOYAGER)
  2. `stock_voyager`     : Unbounded DataVOYAGER (DPP anchors + Schur marginal gain + prose Textual Gradients)
  3. `l10_only_no_bank`  : Pure L10 inverse-Jacobian steerer + Hungarian matching (zero external topic bank, no DPP)
  4. `l10_voyager`       : Unified L10 manifold quotas + inverse-Jacobian steering + C99 pre-gate
                           + DataVOYAGER Schur-complement DPP repulsion + Delta-z Coordinate Textual Gradients
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, "/home/essobi/exp1")
sys.path.insert(0, "/home/essobi/DataVOYAGER")

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance

from voyager.dpp import DPPSampler
from voyager.kernels import ComputeKernelMatrix
from voyager.marginal_gain import MarginalGainCalculator, initialize_tau, update_tau

import datamix_steerer as ds
from zero_vram_router import ZeroVRAMRouter81

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "l10_voyager_results"

PROMPT_DIM_NAMES = [
    "z1_imaginative_vs_practical",
    "z2_code_solving_vs_humanities",
    "z3_algorithmic_vs_interpersonal",
    "z4_personal_vs_institutional",
    "z5_curiosity_vs_doc_drafting",
    "z6_formal_math_vs_howto",
    "l10_ch0_response_demand",
    "l10_ch261_inv_len_sink",
    "log_in_words",
]

SCIFI_RE = re.compile(
    r"\b(alien|aliens|spaceship|space station|mars|galaxy|interstellar|time travel|time-travel|"
    r"teleport\w*|superpower\w*|superhero\w*|dragon\w*|wizard\w*|magic\w*|cyberpunk|dystopia\w*|"
    r"futuristic|zero gravity|parallel universe|portal|immortal\w*|sentient ai|twilight city|"
    r"post-apocalyptic|quantum realm|sorcerer|mythical|extraterrestrial)\b",
    re.I,
)

CONTENT_STOP = (
    ComputeKernelMatrix().kernels.STOP_WORDS
    | {
        "write", "create", "explain", "describe", "help", "make", "give", "generate", "design",
        "develop", "provide", "compose", "draft", "build", "plan", "using", "include", "including",
        "based", "need", "want", "please", "could", "should", "would", "about", "like", "into",
        "short", "simple", "detailed", "specific", "different", "unique", "new", "example",
    }
)


class _EarlyStopLayer19(Exception):
    pass


@torch.inference_mode()
def extract_l10_and_l19(
    engine: ds.Layer10Engine, texts: list[str], batch_size: int = 16, max_length: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Single 20-layer early-exit pass extracting BOTH `coords_9d` (Layer 10) and L2-normed `emb_19` (Layer 19)."""
    mean10_list, emb19_list = [], []
    cap: dict[str, torch.Tensor] = {}

    def _hook10(_mod, _inp, out):
        cap["h10"] = (out[0] if isinstance(out, tuple) else out).detach()

    def _hook19(_mod, _inp, out):
        cap["h19"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _EarlyStopLayer19()

    h10_handle = engine.model.model.layers[10].register_forward_hook(_hook10)
    h19_handle = engine.model.model.layers[19].register_forward_hook(_hook19)
    try:
        for start in range(0, len(texts), batch_size):
            batch = [t if t.strip() else "." for t in texts[start : start + batch_size]]
            enc = engine.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                return_attention_mask=True,
            )
            input_ids = enc.input_ids.to(engine.device)
            attn_mask = enc.attention_mask.to(engine.device)
            try:
                engine.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            except _EarlyStopLayer19:
                pass
            mask_f = attn_mask.unsqueeze(-1).float()
            denom = mask_f.sum(dim=1).clamp(min=1.0)

            m10 = (cap["h10"].float() * mask_f).sum(dim=1) / denom
            m19 = (cap["h19"].float() * mask_f).sum(dim=1) / denom
            m19 = m19 / m19.norm(dim=1, keepdim=True).clamp(min=1e-8)

            mean10_list.append(m10.cpu().numpy())
            emb19_list.append(m19.cpu().numpy())
    finally:
        h10_handle.remove()
        h19_handle.remove()

    acts = np.concatenate(mean10_list, axis=0).astype(np.float64)
    emb19 = np.concatenate(emb19_list, axis=0).astype(np.float32)

    # Project mean_h10 -> exact 9D prompt coordinates (z1..z6, ch0, ch261, log_in_words)
    n = len(texts)
    ch0 = acts[:, 0]
    ch261 = acts[:, 261]
    raw_cols: dict[str, np.ndarray] = {dname: acts[:, cidx] for cidx, dname in ds.RAW_DIM_MAP.items()}
    c_vals = acts[:, engine.creative_ids]
    raw_cols["meta_query_complexity"] = ((c_vals - engine.mc_mean) / (engine.mc_std + 1e-8)) @ engine.mc_comp
    c_res = c_vals - (np.column_stack([np.ones(n), ch0]) @ engine.creative_betas)
    raw_cols["axis_abstract_vs_practical"] = c_res @ engine.ab_comp
    rp_counts = np.array([sum(1 for pat in ds.ROLEPLAY_PATTERNS if pat.search(p)) for p in texts], dtype=np.float64)
    raw_cols["format_roleplay_framing"] = rp_counts / engine.rp_max

    w_in = np.array([max(1, len(p.split())) for p in texts], dtype=np.float64)
    log_in = np.log1p(w_in)
    L_basis = np.column_stack([np.ones(n), w_in, log_in, 1.0 / w_in])

    Sz = np.zeros((n, len(engine.kept_dims)), dtype=np.float64)
    for i, dname in enumerate(engine.kept_dims):
        z0 = (raw_cols[dname] - engine.raw_mean[dname]) / engine.raw_std[dname]
        res = z0 - (L_basis @ engine.length_beta[dname])
        Sz[:, i] = (res - engine.res_mean[dname]) / engine.res_std[dname]

    Z_6d = Sz @ engine.W_6d
    coords_9d = np.column_stack([Z_6d, ch0, ch261, log_in])
    return coords_9d, emb19


META_LEAK_RE = re.compile(
    r"\b(prompt for an ai|for an ai assistant|realistic prompt|user prompt|example prompt|"
    r"standalone prompt|send to an ai|ask an ai assistant)\b",
    re.I,
)
REQUEST_SIGNAL_RE = re.compile(
    r"(\?|^(how|what|why|when|where|who|which|can|could|would|should|is|are|do|does|did|"
    r"explain|describe|write|draft|help|give|suggest|list|compare|solve|calculate|design|"
    r"build|plan|fix|debug|tell|recommend|outline|summarize|translate|convert|prove|analyze|"
    r"check|create|make|find|show|imagine|suppose|pretend|act)\b|\b(i'm|i am|my |please|help me)\b)",
    re.I,
)


def clean_prompt(raw: str) -> str:
    s = ds.clean_candidate_prompt(raw)
    if not s:
        return ""
    first_line = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not first_line:
        return ""
    s = re.sub(r"^\d+[\.\)]\s+", "", s).strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    if META_LEAK_RE.search(s):
        return ""
    w = len(s.split())
    if w < 4 or w > 180:
        return ""
    # Block poetic non-request fragments on ultra-short outputs (e.g. "Theft made everything sparkle.")
    if w <= 10 and not REQUEST_SIGNAL_RE.search(s):
        return ""
    return s


# ---------------------------------------------------------------------------
# Arm 1: Unsteered Standard Diverse Prompting Baseline
# ---------------------------------------------------------------------------

def run_arm_unsteered(engine: ds.Layer10Engine, n_target: int, batch_size: int = 12, seed: int = 42) -> tuple[list[str], dict]:
    t0 = time.perf_counter()
    templates = [
        "Write one realistic, standalone prompt or question a human user might send to an AI assistant. Output ONLY the raw user prompt with no quotes or preamble.",
        "Generate a diverse, authentic user instruction or question for an AI assistant on any topic. Output ONLY the prompt text.",
        "Output one self-contained question, problem, or writing task a person would ask an AI. No explanation or quotes.",
        "Create one natural user query or request spanning everyday life, work, coding, science, or creative writing. Output ONLY the query.",
    ]
    accepted: list[str] = []
    seen_norm: set[str] = set()
    total_generated = 0
    step = 0
    while len(accepted) < n_target and step < 30:
        step += 1
        prefixes = [
            engine.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": "Output ONLY one raw user prompt. Zero preamble or quotes."},
                    {"role": "user", "content": templates[(step + j) % len(templates)]},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for j in range(batch_size)
        ]
        outs = engine.generate_batched(prefixes, max_new_tokens=96, temperature=0.90, seed=seed + step * 17)
        total_generated += len(outs)
        for o in outs:
            c = clean_prompt(o)
            key = re.sub(r"\W+", "", c.lower())[:80]
            if c and key not in seen_norm:
                seen_norm.add(key)
                accepted.append(c)
                if len(accepted) >= n_target:
                    break
    return accepted[:n_target], {"wall_sec": round(time.perf_counter() - t0, 2), "raw_rollouts": total_generated}


# ---------------------------------------------------------------------------
# Arm 2: Stock Unbounded DataVOYAGER (DPP + Schur Marginal Gain + Prose Textual Gradients)
# ---------------------------------------------------------------------------

def evolve_explorers_stock_voyager(
    engine: ds.Layer10Engine,
    current_explorers: list[str],
    rejected: list[str],
    anchors: list[str],
    seed: int,
) -> list[str]:
    """Faithful local-LLM implementation of DataVOYAGER's TextualGradientRefiner (blind prose critique -> refined explorers)."""
    rej_snip = "\n".join(f"- {s[:140]}" for s in rejected[:5])
    anc_snip = "\n".join(f"- {s[:140]}" for s in anchors[-6:])
    grad_prompt = (
        "You are refining prompt-generation explorers for a diverse dataset generator.\n"
        f"Existing anchor prompts:\n{anc_snip}\n\n"
        f"Recently rejected prompts (too similar / low kernel marginal gain):\n{rej_snip}\n\n"
        "Write 4 distinct, one-sentence explorer instructions that push the generator into completely different, "
        "unexplored regions of the prompt space with high novelty. Put each instruction on its own line."
    )
    pref = engine.tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "Output 4 distinct one-line explorer instructions, one per line. No numbering."},
            {"role": "user", "content": grad_prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    raw = engine.generate_batched([pref], max_new_tokens=160, temperature=0.85, seed=seed)[0]
    lines = [
        re.sub(r"^[\-\*\d\.\)\s]+", "", ln).strip()
        for ln in raw.splitlines()
        if len(ln.strip().split()) >= 5
    ]
    if len(lines) >= 2:
        return (lines + current_explorers)[:4]
    return current_explorers


def run_arm_stock_voyager(engine: ds.Layer10Engine, n_target: int, batch_size: int = 12, seed: int = 1042) -> tuple[list[str], dict]:
    t0 = time.perf_counter()
    kernel_comp = ComputeKernelMatrix(rbf_gamma=1.0, rbf_weight=0.7, lexical_weight=0.3)
    dpp = DPPSampler(regularization=1e-6)
    mg = MarginalGainCalculator()

    explorers = [
        "Generate a novel, diverse user prompt or task for an AI assistant.",
        "Create a unique instruction or question covering an under-represented domain or style.",
        "Write a distinctive, self-contained user request that differs strongly from typical chatbot queries.",
        "Produce an imaginative, analytical, or practical user prompt exploring a fresh topic.",
    ]
    sys_msg = "Output ONLY one standalone user prompt for an AI assistant. Zero preamble or quotes."

    # Initialize tau via DataVOYAGER Algorithm 5
    init_prefs = [
        engine.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": explorers[j % len(explorers)]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for j in range(batch_size)
    ]
    init_raw = engine.generate_batched(init_prefs, max_new_tokens=110, temperature=0.88, seed=seed)
    init_clean = [c for c in (clean_prompt(x) for x in init_raw) if c]
    _, init_emb = extract_l10_and_l19(engine, init_clean, batch_size=batch_size)
    K_init = kernel_comp.compute(init_clean, init_emb)
    tau = initialize_tau(K_init, dpp, alpha=1.0, tau_min=0.12, tau_max=0.55, sample_size=min(8, len(init_clean)))

    accepted: list[str] = []
    acc_embs: list[np.ndarray] = []
    anchor_samples: list[str] = []
    anchor_embs: list[np.ndarray] = []
    max_anchors = 32
    total_generated = len(init_raw)
    grad_refinements = 0

    it = 0
    max_iters = 45
    while len(accepted) < n_target and it < max_iters:
        it += 1
        prefs = [
            engine.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"{explorers[j % len(explorers)]}\nOutput ONLY the raw user prompt:"},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for j in range(batch_size)
        ]
        outs = engine.generate_batched(prefs, max_new_tokens=110, temperature=0.88, seed=seed + it * 31)
        total_generated += len(outs)
        cands = [c for c in (clean_prompt(x) for x in outs) if c]
        if not cands:
            continue
        _, cand_embs = extract_l10_and_l19(engine, cands, batch_size=batch_size)

        rejected: list[str] = []
        for idx_c, (c_txt, c_emb) in enumerate(zip(cands, cand_embs)):
            if not anchor_samples:
                accepted.append(c_txt)
                acc_embs.append(c_emb)
                anchor_samples.append(c_txt)
                anchor_embs.append(c_emb)
                continue

            # Check max similarity against all accepted + Schur complement marginal gain against DPP anchors
            all_e = np.stack(acc_embs, axis=0)
            max_cos = float(np.max(all_e @ c_emb))
            cos_cap = 0.80 if it < 28 else 0.86
            if max_cos > cos_cap:
                rejected.append(c_txt)
                continue

            comb_txt = anchor_samples + [c_txt]
            comb_emb = np.vstack([np.stack(anchor_embs, axis=0), c_emb[None, :]])
            K_comb = kernel_comp.compute(comb_txt, comb_emb)
            gain = mg.compute_marginal_gain(K_comb, list(range(len(anchor_samples))), len(anchor_samples))
            if gain >= tau:
                accepted.append(c_txt)
                acc_embs.append(c_emb)
                anchor_samples.append(c_txt)
                anchor_embs.append(c_emb)
                if len(anchor_samples) > max_anchors:
                    K_anc = kernel_comp.compute(anchor_samples, np.stack(anchor_embs, axis=0))
                    keep_idx = dpp.sample_k_dpp(K_anc, max_anchors)
                    anchor_samples = [anchor_samples[k] for k in keep_idx]
                    anchor_embs = [anchor_embs[k] for k in keep_idx]
                if len(accepted) >= n_target:
                    break
            else:
                rejected.append(c_txt)

        if rejected and len(accepted) < n_target:
            explorers = evolve_explorers_stock_voyager(engine, explorers, rejected, anchor_samples, seed=seed + it * 97)
            grad_refinements += 1
        tau = update_tau(tau, it, max_iters, decay_rate=0.96, tau_min=0.12)

    return accepted[:n_target], {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "raw_rollouts": total_generated,
        "textual_grad_steps": grad_refinements,
        "final_tau": round(float(tau), 4),
    }


# ---------------------------------------------------------------------------
# Arm 3: Pure L10 Closed-Loop Steerer (Zero External Topic Bank, No DPP)
# ---------------------------------------------------------------------------

def run_arm_l10_only_no_bank(
    engine: ds.Layer10Engine, target_Y9: np.ndarray, batch_size: int = 12, seed: int = 2042
) -> tuple[list[str], dict]:
    t0 = time.perf_counter()
    n_total = len(target_Y9)
    col_weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.75, 0.55, 0.85], dtype=np.float64)
    ref_mean = target_Y9.mean(axis=0)
    ref_std = np.maximum(target_Y9.std(axis=0), 0.15)

    J = engine.J_response
    K_inv = np.linalg.inv(J.T @ J + 0.14 * np.eye(6)) @ J.T
    step_mag = 0.08 * engine.mean_h10_norm
    max_delta_norm = 0.24 * engine.mean_h10_norm
    z_base_ema = np.array([-0.55, 0.05, 0.15, 0.45, -0.85, 0.0], dtype=np.float64)

    unfilled = list(range(n_total))
    matched: dict[int, str] = {}
    running_sum = np.zeros(9, dtype=np.float64)
    seen_exact: set[str] = set()
    total_generated = 0

    wave = 0
    while unfilled and wave < 24:
        wave += 1
        active_slots = unfilled[: min(len(unfilled), 24)]
        n_gen = max(batch_size, int(math.ceil(len(active_slots) * 1.5)))
        n_done = len(matched)
        drift_6d = ((running_sum[:6] / n_done) - ref_mean[:6]) if n_done >= 12 else np.zeros(6)

        prefixes: list[str] = []
        deltas: list[np.ndarray] = []
        for g in range(n_gen):
            tid = active_slots[g % len(active_slots)]
            y_t = target_Y9[tid]
            # Pad dummy 11D vector for build_prompt_elicitation_prefix (uses indices 0, 4, 6, 8)
            y_11 = np.zeros(11, dtype=np.float64)
            y_11[:9] = y_t
            # ZERO external topic bank (`topic_anchor = None`)
            prefixes.append(ds.build_prompt_elicitation_prefix(engine.tokenizer, y_11, topic_anchor=None, variant=wave + g))

            err = (y_t[:6] - z_base_ema) - 0.55 * drift_6d
            alpha = np.clip(K_inv @ err, -2.6, 2.6)
            d_vec = (alpha * step_mag) @ engine.U_sem
            dn = float(np.linalg.norm(d_vec))
            if dn > max_delta_norm:
                d_vec *= max_delta_norm / dn
            deltas.append(d_vec.astype(np.float32))

        deltas_arr = np.stack(deltas, axis=0)
        raw_outs: list[str] = []
        for s in range(0, n_gen, batch_size):
            raw_outs.extend(
                engine.generate_batched(
                    prefixes[s : s + batch_size],
                    batch_deltas_2560=deltas_arr[s : s + batch_size],
                    max_new_tokens=96,
                    temperature=0.88,
                    seed=seed + wave * 53 + s,
                )
            )
        total_generated += len(raw_outs)

        cands: list[str] = []
        for o in raw_outs:
            c = clean_prompt(o)
            k = re.sub(r"\W+", "", c.lower())[:90]
            if c and k not in seen_exact:
                cands.append(c)
        if not cands:
            continue

        coords_c, _ = extract_l10_and_l19(engine, cands, batch_size=batch_size)
        z_base_ema = 0.85 * z_base_ema + 0.15 * np.clip(coords_c[:, :6].mean(axis=0), -1.5, 1.5)

        t_sub = (target_Y9[active_slots] - ref_mean) / ref_std
        c_sub = (coords_c - ref_mean) / ref_std
        diff = c_sub[:, None, :] - t_sub[None, :, :]
        cost = np.sqrt(np.mean((diff * col_weights[None, None, :]) ** 2, axis=2))

        row_ind, col_ind = linear_sum_assignment(cost)
        newly_filled = set()
        for r_i, c_j in zip(row_ind, col_ind):
            if cost[r_i, c_j] <= 1.35 or wave >= 14:
                tid = active_slots[c_j]
                matched[tid] = cands[r_i]
                seen_exact.add(re.sub(r"\W+", "", cands[r_i].lower())[:90])
                running_sum += coords_c[r_i]
                newly_filled.add(tid)
        unfilled = [u for u in unfilled if u not in newly_filled]

    # Fill any stragglers if needed
    prompts_out = [matched[i] for i in sorted(matched.keys())]
    return prompts_out[:n_total], {"wall_sec": round(time.perf_counter() - t0, 2), "raw_rollouts": total_generated}


# ---------------------------------------------------------------------------
# Arm 4: L10-VOYAGER (L10 Quotas + Inverse-Jacobian Steering + C99 Pre-Screen
#                     + VOYAGER Schur-Complement DPP + Delta-z Coordinate Textual Gradients)
# ---------------------------------------------------------------------------

AXIS_HINTS = [
    ("z1", "concrete practical physical/everyday task", "imaginative fictional/roleplay/what-if premise"),
    ("z2", "humanities, history, linguistics, arts, or culinary lore", "software engineering, debugging, SQL/CLI, or formal equations"),
    ("z3", "interpersonal conflict, family/workplace advice, or ethics", "algorithmic design, data structures, or quantitative systems"),
    ("z4", "institutional law, policy, corporate rules, or economics", "everyday personal hobby, home repair, cooking, or health"),
    ("z5", "drafting a concrete email, letter, proposal, or structured plan", "curious 'why/how does X happen' scientific or physical phenomenon"),
    ("z6", "informal practical how-to guide", "crisp mathematical proof, geometry, or factual premise verification"),
]


def build_voyager_elicitation_prefix(tokenizer: Any, y_target: np.ndarray, topic_spark: str | None, variant: int) -> str:
    """Stance- and length-calibrated elicitation prefix (fixes z4 institutional skew & eliminates fragment one-liners)."""
    z1 = float(y_target[0])
    z2 = float(y_target[1])
    z3 = float(y_target[2])
    z4 = float(y_target[3])
    z5 = float(y_target[4])
    target_w = max(5, min(160, int(round(math.expm1(float(y_target[8]))))))
    seed_line = f"Subject area (use naturally, do not quote verbatim): {topic_spark}\n" if topic_spark else ""

    if z1 > 0.75:
        sys_msg = (
            "Output ONLY one standalone creative writing prompt, imaginative 'what-if' scenario, or persona/roleplay "
            "request from a user. Zero preamble or quotes."
        )
    elif target_w <= 10:
        if z4 > 0.10:
            sys_msg = "Output ONLY one brief, natural everyday question or practical how-to question (5-10 words) a person would ask."
        else:
            sys_msg = "Output ONLY one concise, direct factual, technical, or analytical question (5-10 words). Zero preamble."
    elif z4 > 0.20:
        if z3 < -0.20:
            sys_msg = (
                "Output ONLY one authentic first-person user question seeking advice on an everyday interpersonal, "
                "family, friendship, workplace, or household situation. Zero preamble or quotes."
            )
        else:
            sys_msg = (
                "Output ONLY one practical first-person or everyday user question about a personal hobby, home/kitchen task, "
                "health, parenting, or consumer decision. Zero preamble or quotes."
            )
    elif z5 < -0.55:
        sys_msg = (
            "Output ONLY one realistic request where a user asks an assistant to draft, structure, or revise a "
            "specific document, letter, outline, or plan. Zero preamble or quotes."
        )
    elif z2 > 0.35 or z3 > 0.35:
        sys_msg = (
            "Output ONLY one concrete programming, math, engineering, data, or quantitative troubleshooting question "
            "from a user. Zero preamble or quotes."
        )
    else:
        styles = [
            "Output ONLY one specific, self-contained question about history, science, law, economics, or culture. Zero preamble.",
            "Output ONLY one realistic analytical or 'why/how does this work' question a curious user would ask. Zero preamble.",
        ]
        sys_msg = styles[variant % len(styles)]

    usr_msg = f"{seed_line}Length: roughly ~{target_w} words (natural phrasing, NEVER mention word counts).\nOutput ONLY the raw user prompt:"
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def evolve_explorers_l10_voyager(
    engine: ds.Layer10Engine,
    unfilled_targets: np.ndarray,
    recent_obs_coords: np.ndarray | None,
    accepted_prompts: list[str],
    used_sparks: set[str],
    seed: int,
) -> tuple[list[str], list[str]]:
    """Zero-example, stance-split Coordinate-Residual Textual Gradients returning (personal_sparks, inst_tech_sparks)."""
    mean_tgt = unfilled_targets.mean(axis=0)
    if recent_obs_coords is not None and len(recent_obs_coords) > 0:
        delta_z = mean_tgt[:6] - recent_obs_coords[:, :6].mean(axis=0)
    else:
        delta_z = mean_tgt[:6]

    top_axes = np.argsort(np.abs(delta_z))[::-1][:2]
    axis_directives = []
    for ax_i in top_axes:
        name, neg_desc, pos_desc = AXIS_HINTS[int(ax_i)]
        direction = pos_desc if delta_z[ax_i] >= 0 else neg_desc
        axis_directives.append(f"{name}: shift {delta_z[ax_i]:+.2f} sigma toward {direction}")

    avoid_words = Counter()
    for a in accepted_prompts:
        for w in re.findall(r"[a-z]{4,}", a.lower()):
            if w not in CONTENT_STOP:
                avoid_words[w] += 1
    banned_list = ", ".join(w for w, _ in avoid_words.most_common(24)) or "itinerary, python, garden"

    # Zero concrete topic examples in the prompt so the model cannot echo few-shot topics!
    p_personal = (
        f"Manifold residual guidance: {'; '.join(axis_directives)}.\n"
        f"Words already over-used (DO NOT repeat any of these): {banned_list}.\n"
        "List 14 completely distinct everyday personal, household, hobby, culinary, health, parenting, or interpersonal "
        "situations (2 to 4 words each, one per line, strictly real-world, NO sci-fi, NO bullet numbers)."
    )
    p_inst = (
        f"Manifold residual guidance: {'; '.join(axis_directives)}.\n"
        f"Words already over-used (DO NOT repeat any of these): {banned_list}.\n"
        "List 14 completely distinct technical, scientific, historical, mathematical, legal, civic, or software "
        "subjects across unrelated fields (2 to 4 words each, one per line, strictly real-world, NO sci-fi, NO bullet numbers)."
    )
    prefs = [
        engine.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Output ONLY 14 distinct 2-4 word topic phrases, one per line. Zero numbering or commentary."},
                {"role": "user", "content": msg},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for msg in (p_personal, p_inst)
    ]
    outs = engine.generate_batched(prefs, max_new_tokens=150, temperature=0.95, seed=seed)

    def _parse(raw_txt: str) -> list[str]:
        out = []
        for ln in raw_txt.splitlines():
            cl = re.sub(r"^[\-\*\d\.\)\s]+", "", ln).strip().strip("\"'")
            key = cl.lower()
            if 2 <= len(cl.split()) <= 6 and key not in used_sparks and not SCIFI_RE.search(cl):
                used_sparks.add(key)
                out.append(cl)
        return out

    return _parse(outs[0]), _parse(outs[1])


def _rare_stems(text: str) -> set[str]:
    generic = {
        "code", "data", "system", "time", "work", "best", "good", "first", "years", "year",
        "people", "person", "friend", "company", "team", "project", "file", "list", "guide",
        "email", "letter", "question", "problem", "issue", "water", "home", "city", "world",
    }
    return {w[:6] for w in re.findall(r"[a-z]{5,}", text.lower()) if w not in CONTENT_STOP and w not in generic}


def run_arm_l10_voyager(
    engine: ds.Layer10Engine,
    c99_router: ZeroVRAMRouter81,
    target_Y9: np.ndarray,
    batch_size: int = 12,
    seed: int = 3042,
) -> tuple[list[str], dict]:
    t0 = time.perf_counter()
    n_total = len(target_Y9)
    kernel_comp = ComputeKernelMatrix(rbf_gamma=1.0, rbf_weight=0.7, lexical_weight=0.3)
    dpp = DPPSampler(regularization=1e-6)
    mg = MarginalGainCalculator()

    col_weights = np.array([1.15, 1.0, 1.0, 1.25, 1.0, 1.0, 0.75, 0.55, 1.05], dtype=np.float64)
    ref_mean = target_Y9.mean(axis=0)
    ref_std = np.maximum(target_Y9.std(axis=0), 0.15)

    orth_cfg = engine.orth_cfg
    w6 = np.column_stack([[ax["score_weights"][d] for d in engine.kept_dims] for ax in orth_cfg["canonical_6d"]["axes"]])
    w4 = np.column_stack([[ax["score_weights"][d] for d in engine.kept_dims] for ax in orth_cfg["compact_4d"]["axes"]])
    T_6to4 = np.linalg.lstsq(w6, w4, rcond=None)[0]
    p25_4 = np.array([ax["p25"] for ax in orth_cfg["compact_4d"]["axes"]])
    p75_4 = np.array([ax["p75"] for ax in orth_cfg["compact_4d"]["axes"]])
    target_z4 = target_Y9[:, :6] @ T_6to4
    target_trits4 = (target_z4 > p25_4[None, :]).astype(int) + (target_z4 >= p75_4[None, :]).astype(int)

    J = engine.J_response
    K_inv = np.linalg.inv(J.T @ J + 0.14 * np.eye(6)) @ J.T
    step_mag = 0.08 * engine.mean_h10_norm
    max_delta_norm = 0.24 * engine.mean_h10_norm
    z_base_ema = np.array([-0.55, 0.05, 0.15, 0.45, -0.85, 0.0], dtype=np.float64)

    unfilled = list(range(n_total))
    matched: dict[int, str] = {}
    acc_prompts: list[str] = []
    acc_embs19: list[np.ndarray] = []
    acc_stem_sets: list[set[str]] = []
    anchor_samples: list[str] = []
    anchor_embs19: list[np.ndarray] = []
    used_sparks: set[str] = set()
    max_anchors = 36

    running_sum = np.zeros(9, dtype=np.float64)
    total_generated = 0
    c99_rejected = 0
    dpp_rejected = 0
    grad_steps = 0

    pers_sparks, inst_sparks = evolve_explorers_l10_voyager(engine, target_Y9, None, [], used_sparks, seed=seed)
    grad_steps += 1
    tau = 0.24
    last_obs_coords: np.ndarray | None = None

    wave = 0
    while unfilled and wave < 26:
        wave += 1
        active_slots = unfilled[: min(len(unfilled), 24)]
        n_gen = max(batch_size, int(math.ceil(len(active_slots) * 1.65)))
        n_done = len(matched)
        drift_6d = ((running_sum[:6] / n_done) - ref_mean[:6]) if n_done >= 10 else np.zeros(6)

        if len(pers_sparks) < n_gen // 2 or len(inst_sparks) < n_gen // 2:
            new_p, new_i = evolve_explorers_l10_voyager(
                engine, target_Y9[active_slots], last_obs_coords, acc_prompts, used_sparks, seed=seed + wave * 131
            )
            pers_sparks.extend(new_p)
            inst_sparks.extend(new_i)
            grad_steps += 1

        prefixes: list[str] = []
        deltas: list[np.ndarray] = []
        for g in range(n_gen):
            tid = active_slots[g % len(active_slots)]
            y_t = target_Y9[tid]
            if g % 4 == 0:
                spark = None
            elif float(y_t[3]) > 0.10 and pers_sparks:
                spark = pers_sparks.pop(0)
            elif inst_sparks:
                spark = inst_sparks.pop(0)
            elif pers_sparks:
                spark = pers_sparks.pop(0)
            else:
                spark = None

            prefixes.append(build_voyager_elicitation_prefix(engine.tokenizer, y_t, topic_spark=spark, variant=wave + g))

            err = (y_t[:6] - z_base_ema) - 0.65 * drift_6d
            alpha = np.clip(K_inv @ err, -2.6, 2.6)
            d_vec = (alpha * step_mag) @ engine.U_sem
            dn = float(np.linalg.norm(d_vec))
            if dn > max_delta_norm:
                d_vec *= max_delta_norm / dn
            deltas.append(d_vec.astype(np.float32))

        deltas_arr = np.stack(deltas, axis=0)
        raw_outs: list[str] = []
        for s in range(0, n_gen, batch_size):
            raw_outs.extend(
                engine.generate_batched(
                    prefixes[s : s + batch_size],
                    batch_deltas_2560=deltas_arr[s : s + batch_size],
                    max_new_tokens=96,
                    temperature=0.88,
                    seed=seed + wave * 61 + s,
                )
            )
        total_generated += len(raw_outs)

        active_trits = target_trits4[active_slots]
        pre_cands: list[str] = []
        for o in raw_outs:
            c = clean_prompt(o)
            if not c:
                continue
            r_pre = c99_router.route_prompt(c)
            t_pre = np.array(r_pre.trits, dtype=int)
            min_flips = int(np.min(np.sum(np.abs(active_trits - t_pre[None, :]) == 2, axis=1)))
            if min_flips >= 2 and wave < 18:
                c99_rejected += 1
                continue
            pre_cands.append(c)

        if not pre_cands:
            continue

        coords_c, embs19_c = extract_l10_and_l19(engine, pre_cands, batch_size=batch_size)
        last_obs_coords = coords_c
        z_base_ema = 0.85 * z_base_ema + 0.15 * np.clip(coords_c[:, :6].mean(axis=0), -1.5, 1.5)

        t_sub = (target_Y9[active_slots] - ref_mean) / ref_std
        c_sub = (coords_c - ref_mean) / ref_std
        diff = c_sub[:, None, :] - t_sub[None, :, :]
        cost = np.sqrt(np.mean((diff * col_weights[None, None, :]) ** 2, axis=2))

        row_ind, col_ind = linear_sum_assignment(cost)
        pairs_sorted = sorted(zip(row_ind, col_ind), key=lambda rc: float(cost[rc[0], rc[1]]))
        newly_filled = set()

        for r_i, c_j in pairs_sorted:
            if cost[r_i, c_j] > 1.32 and wave < 20:
                continue
            c_txt = pre_cands[r_i]
            c_emb = embs19_c[r_i]
            c_stems = _rare_stems(c_txt)

            # Live check against ALL previously accepted prompts (including earlier picks in this wave!)
            if acc_embs19 and wave < 22:
                max_cos = float(np.max(np.stack(acc_embs19, axis=0) @ c_emb))
                stem_clash = any(len(c_stems & prev_s) >= 2 for prev_s in acc_stem_sets) if len(c_stems) >= 2 else False
                if max_cos > 0.755 or stem_clash:
                    dpp_rejected += 1
                    continue

            if anchor_samples and wave < 22:
                comb_txt = anchor_samples + [c_txt]
                comb_emb = np.vstack([np.stack(anchor_embs19, axis=0), c_emb[None, :]])
                K_comb = kernel_comp.compute(comb_txt, comb_emb)
                gain = mg.compute_marginal_gain(K_comb, list(range(len(anchor_samples))), len(anchor_samples))
                if gain < tau:
                    dpp_rejected += 1
                    continue

            tid = active_slots[c_j]
            matched[tid] = c_txt
            running_sum += coords_c[r_i]
            newly_filled.add(tid)

            acc_prompts.append(c_txt)
            acc_embs19.append(c_emb)
            acc_stem_sets.append(c_stems)
            anchor_samples.append(c_txt)
            anchor_embs19.append(c_emb)
            if len(anchor_samples) > max_anchors:
                K_anc = kernel_comp.compute(anchor_samples, np.stack(anchor_embs19, axis=0))
                keep_idx = dpp.sample_k_dpp(K_anc, max_anchors)
                anchor_samples = [anchor_samples[k] for k in keep_idx]
                anchor_embs19 = [anchor_embs19[k] for k in keep_idx]

        unfilled = [u for u in unfilled if u not in newly_filled]
        tau = max(0.14, tau * 0.965)

    if unfilled and len(pre_cands) > 0:
        for tid in list(unfilled):
            matched[tid] = pre_cands[tid % len(pre_cands)]

    prompts_out = [matched[i] for i in sorted(matched.keys())]
    return prompts_out[:n_total], {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "raw_rollouts": total_generated,
        "c99_pre_rejected": c99_rejected,
        "dpp_schur_rejected": dpp_rejected,
        "coord_textual_grad_steps": grad_steps,
    }


# ---------------------------------------------------------------------------
# Unified Objective Audit (Macro Manifold Fidelity + Micro DPP Diversity)
# ---------------------------------------------------------------------------

def evaluate_arm(
    name: str,
    prompts: list[str],
    coords_9d: np.ndarray,
    embs_19: np.ndarray,
    ref_test_coords: np.ndarray,
    kernel_comp: ComputeKernelMatrix,
    meta: dict,
) -> dict[str, Any]:
    n = len(prompts)
    # 1. Macro 9D & 6D Normalized Wasserstein-1 vs. locked-out LIMA-test (N=300)
    w1_per_dim = {}
    for j, dname in enumerate(PROMPT_DIM_NAMES):
        r_col = ref_test_coords[:, j]
        c_col = coords_9d[:, j]
        r_sd = max(1e-6, float(np.std(r_col)))
        w1_per_dim[dname] = round(float(wasserstein_distance(r_col, c_col) / r_sd), 4)

    mean_w1_9d = float(np.mean(list(w1_per_dim.values())))
    mean_w1_6d = float(np.mean([w1_per_dim[d] for d in PROMPT_DIM_NAMES[:6]]))

    corr_ref = np.corrcoef(ref_test_coords, rowvar=False)
    corr_c = np.corrcoef(coords_9d, rowvar=False)
    corr_mae = float(np.mean(np.abs(corr_ref - corr_c)))

    words = np.array([len(p.split()) for p in prompts], dtype=np.float64)
    scifi_hits = sum(1 for p in prompts if SCIFI_RE.search(p))

    # 2. Micro Topical Diversity (DataVOYAGER L19 RBF + Jaccard Kernel)
    K = kernel_comp.compute(prompts, embs_19)
    sign, logdet = np.linalg.slogdet(K + 1e-3 * np.eye(n))
    global_logdet_per_item = float(logdet / n)

    # Within-quadrant DPP logdet (split by z2 technical/lore x z3 algo/interpersonal so sci-fi scatter can't game it)
    quad_ids = (coords_9d[:, 1] >= 0).astype(int) * 2 + (coords_9d[:, 2] >= 0).astype(int)
    quad_logdets = []
    for q in range(4):
        idx = np.where(quad_ids == q)[0]
        if len(idx) >= 4:
            Kq = K[np.ix_(idx, idx)]
            _, ldq = np.linalg.slogdet(Kq + 1e-3 * np.eye(len(idx)))
            quad_logdets.append(float(ldq / len(idx)))
    within_quad_logdet = float(np.mean(quad_logdets)) if quad_logdets else global_logdet_per_item

    # Nearest-neighbor topical collision audit
    K_off = K.copy()
    np.fill_diagonal(K_off, -1.0)
    nn_k = np.max(K_off, axis=1)

    cos_mat = embs_19 @ embs_19.T
    np.fill_diagonal(cos_mat, -1.0)
    nn_cos = np.max(cos_mat, axis=1)

    # Content-word vocabulary & top repeated stems
    doc_freq: Counter[str] = Counter()
    all_vocab: set[str] = set()
    for p in prompts:
        toks = {w for w in re.findall(r"[a-z]{4,}", p.lower()) if w not in CONTENT_STOP}
        all_vocab.update(toks)
        for w in toks:
            doc_freq[w] += 1

    return {
        "arm": name,
        "n_prompts": n,
        "macro_fidelity_vs_lima_test_300": {
            "mean_w1_9d_stds": round(mean_w1_9d, 4),
            "mean_w1_6d_semantic_stds": round(mean_w1_6d, 4),
            "corr_mae_9x9": round(corr_mae, 4),
            "w1_by_dim": w1_per_dim,
            "mean_words": round(float(words.mean()), 2),
            "median_words": round(float(np.median(words)), 1),
            "pct_over_35_words": round(100.0 * float(np.mean(words > 35)), 1),
            "z1_mean": round(float(coords_9d[:, 0].mean()), 3),
            "pct_z1_above_1sigma": round(100.0 * float(np.mean(coords_9d[:, 0] > 1.0)), 1),
            "pct_scifi_fantasy_lexical": round(100.0 * scifi_hits / n, 1),
        },
        "micro_diversity_voyager_kernel": {
            "global_dpp_logdet_per_item": round(global_logdet_per_item, 4),
            "within_quadrant_dpp_logdet_per_item": round(within_quad_logdet, 4),
            "mean_nn_voyager_similarity": round(float(nn_k.mean()), 4),
            "mean_nn_l19_cosine": round(float(nn_cos.mean()), 4),
            "nn_collision_rate_cos_gt_0p78_pct": round(100.0 * float(np.mean(nn_cos > 0.78)), 1),
            "unique_content_words": len(all_vocab),
            "top_repeated_topic_words": doc_freq.most_common(8),
        },
        "runtime": meta,
        "sample_prompts": prompts[:8],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-target", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading Qwen/Qwen3.5-4B Layer10Engine + ZeroVRAMRouter81 (N={args.n_target} per arm)...", flush=True)
    engine = ds.Layer10Engine("Qwen/Qwen3.5-4B", device="cuda", dtype=torch.bfloat16)
    c99_router = ZeroVRAMRouter81(load_cards=False)
    kernel_comp = ComputeKernelMatrix(rbf_gamma=1.0, rbf_weight=0.7, lexical_weight=0.3)

    # Load LIMA-train (calibration target source) & locked-out LIMA-test (N=300 evaluation reference)
    with open(BASE_DIR / "exp1_lima_orthogonal_6d.tsv", "r", encoding="utf-8") as f:
        all_lima = list(csv.DictReader(f, delimiter="\t"))
    tr_prompts = [r["prompt"] for r in all_lima if r["split"] == "train"]
    te_prompts = [r["prompt"] for r in all_lima if r["split"] == "test"]

    print("Encoding locked-out LIMA-test (N=300) + LIMA-train empirical reference via L10+L19...", flush=True)
    te_coords9, te_embs19 = extract_l10_and_l19(engine, te_prompts, batch_size=24)

    prof = np.load(BASE_DIR / "lima_train_11d_profile.npz")
    tr_coords11 = prof["coords_11d"].astype(np.float64)
    tr_structs = prof["struct_counts"].astype(np.int32)
    target_Y11, _ = ds.sample_target_cloud(
        [(tr_coords11, tr_structs, 1.0)], n_target=args.n_target, jitter_scale=0.08, seed=args.seed
    )
    target_Y9 = target_Y11[:, :9]

    # Empirical 96-sample LIMA-train human reference (noise-floor benchmark against LIMA-test)
    rng = np.random.default_rng(args.seed)
    emp_idx = rng.choice(len(tr_prompts), size=args.n_target, replace=False)
    emp_prompts = [tr_prompts[i] for i in emp_idx]
    emp_coords9, emp_embs19 = extract_l10_and_l19(engine, emp_prompts, batch_size=24)

    arms_data: list[tuple[str, list[str], dict]] = [
        ("human_lima_train_96_floor", emp_prompts, {"wall_sec": 0.0, "raw_rollouts": args.n_target}),
    ]

    def _run_or_load(arm_name: str, fn) -> tuple[list[str], dict]:
        p_file = OUT_DIR / f"{arm_name}.jsonl"
        m_file = OUT_DIR / f"{arm_name}.meta.json"
        if p_file.exists() and m_file.exists():
            rows = [json.loads(ln)["prompt"] for ln in p_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(rows) > 0:
                print(f"  -> Loaded cached {arm_name} ({len(rows)} prompts)")
                return rows, json.loads(m_file.read_text(encoding="utf-8"))
        pr, mt = fn()
        p_file.write_text("\n".join(json.dumps({"idx": i, "prompt": p}) for i, p in enumerate(pr)) + "\n", encoding="utf-8")
        m_file.write_text(json.dumps(mt, indent=2), encoding="utf-8")
        return pr, mt

    print("\n[1/5] Loading/Running Arm 1: unsteered_llm...", flush=True)
    p1, m1 = _run_or_load("unsteered_llm", lambda: run_arm_unsteered(engine, args.n_target, batch_size=args.batch_size, seed=args.seed))
    arms_data.append(("unsteered_llm", p1, m1))

    print("[2/5] Loading/Running Arm 2: stock_voyager...", flush=True)
    p2, m2 = _run_or_load("stock_voyager", lambda: run_arm_stock_voyager(engine, args.n_target, batch_size=args.batch_size, seed=args.seed + 1000))
    arms_data.append(("stock_voyager", p2, m2))

    print("[3/5] Loading/Running Arm 3: l10_only_no_bank...", flush=True)
    p3, m3 = _run_or_load("l10_only_no_bank", lambda: run_arm_l10_only_no_bank(engine, target_Y9, batch_size=args.batch_size, seed=args.seed + 2000))
    arms_data.append(("l10_only_no_bank", p3, m3))

    if (OUT_DIR / "l10_voyager_v1.jsonl").exists():
        print("[4/5] Loading archived l10_voyager_v1...", flush=True)
        pv1, mv1 = _run_or_load("l10_voyager_v1", lambda: ([], {}))
        arms_data.append(("l10_voyager_v1", pv1, mv1))

    print("[5/5] Running Arm 4 (v2): l10_voyager...", flush=True)
    p4, m4 = _run_or_load("l10_voyager", lambda: run_arm_l10_voyager(engine, c99_router, target_Y9, batch_size=args.batch_size, seed=args.seed + 3000))
    arms_data.append(("l10_voyager", p4, m4))

    reports = []
    for arm_name, pr_list, meta in arms_data:
        if arm_name == "human_lima_train_96_floor":
            c9, e19 = emp_coords9, emp_embs19
        else:
            c9, e19 = extract_l10_and_l19(engine, pr_list, batch_size=24)
        rep = evaluate_arm(arm_name, pr_list, c9, e19, te_coords9, kernel_comp, meta)
        reports.append(rep)
        (OUT_DIR / f"{arm_name}.jsonl").write_text(
            "\n".join(json.dumps({"idx": i, "prompt": p}) for i, p in enumerate(pr_list)) + "\n",
            encoding="utf-8",
        )

    summary = {
        "n_target_per_arm": args.n_target,
        "locked_out_reference": "LIMA-test (N=300)",
        "lima_test_300_stats": {
            "mean_words": round(float(np.mean([len(p.split()) for p in te_prompts])), 2),
            "median_words": round(float(np.median([len(p.split()) for p in te_prompts])), 1),
            "pct_over_35_words": round(100.0 * float(np.mean([len(p.split()) > 35 for p in te_prompts])), 1),
            "z1_mean": round(float(te_coords9[:, 0].mean()), 3),
            "pct_z1_above_1sigma": round(100.0 * float(np.mean(te_coords9[:, 0] > 1.0)), 1),
            "pct_scifi_fantasy_lexical": round(
                100.0 * sum(1 for p in te_prompts if SCIFI_RE.search(p)) / len(te_prompts), 1
            ),
        },
        "arms": reports,
    }
    out_json = OUT_DIR / "l10_voyager_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 116)
    print(
        f"{'Arm (N=' + str(args.n_target) + ')':26s} | {'9D W1':>6s} | {'6D W1':>6s} | {'CorrMAE':>7s} | "
        f"{'MedW':>5s} | {'SciFi%':>6s} | {'DPP LogDet':>10s} | {'QuadLogDet':>10s} | {'Coll%':>6s} | {'Vocab':>5s}"
    )
    print("-" * 116)
    for r in reports:
        mf = r["macro_fidelity_vs_lima_test_300"]
        md = r["micro_diversity_voyager_kernel"]
        print(
            f"{r['arm']:26s} | {mf['mean_w1_9d_stds']:6.3f} | {mf['mean_w1_6d_semantic_stds']:6.3f} | "
            f"{mf['corr_mae_9x9']:7.3f} | {mf['median_words']:5.1f} | {mf['pct_scifi_fantasy_lexical']:5.1f}% | "
            f"{md['global_dpp_logdet_per_item']:10.4f} | {md['within_quadrant_dpp_logdet_per_item']:10.4f} | "
            f"{md['nn_collision_rate_cos_gt_0p78_pct']:5.1f}% | {md['unique_content_words']:5d}"
        )
    print("=" * 116)
    print(f"Saved full benchmark & prompt dumps to {OUT_DIR}")


if __name__ == "__main__":
    main()
