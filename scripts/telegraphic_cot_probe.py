#!/usr/bin/env python3
"""exp1_telegraphic_cot_probe.py — Empirical Test of Neuronopedia / Neuronary Telegraphic Quartet
on `Qwen/Qwen3.5-4B` Chain-of-Thought (`<think> ... </think>`) vs Final Answer Quality.

Tests the Neuronopedia / Neuronary recipe:
  - L17 N3740 : dose = -0.5
  - L17 N8345 : dose = -0.9  ("carries the terse voice; greedy decoding loops without repetition_penalty ~1.15")
  - L19 N1551 : dose = -0.6
  - L21 N6915 : dose = -0.7

Using the exact Neuronary residual-normalized MLP `down_proj` unit:
  amount[L, n] = (scale * dose) * median(||resid_post[L]||_2, tokens 1:) / ||W_down[L][:, n]||_2

Compares 7 steering regimes across 8 objectively verifiable reasoning/code/systems tasks:
  1. `unsteered`                  : Standard Qwen3.5-4B `<think>` + `<answer>` (`scale=0.0`, `rep_pen=1.05`)
  2. `always_on_s1.0`             : Quartet active across prefill + `<think>` + `<answer>` (`rep_pen=1.15`)
  3. `cot_decode_only_s0.70`      : Quartet active ONLY during `<think>` decoding (`scale=0.70`), OFF at `</think>`!
  4. `cot_decode_only_s1.00`      : Quartet active ONLY during `<think>` decoding (`scale=1.00`), OFF at `</think>`!
  5. `cot_prefill_and_cot_s1.00`  : Quartet active during prompt prefill + `<think>` (`scale=1.00`), OFF at `</think>`!
  6. `cot_solo_L17_N8345_s1.00`   : Solo `L17 N8345 (-0.9)` ONLY during `<think>` decoding, OFF at `</think>`!
  7. `cot_decode_only_s1.25`      : Stronger quartet (`scale=1.25`) ONLY during `<think>` decoding, OFF at `</think>`!

After generation, unloads Qwen3.5-4B and scores all 56 `(query, final_answer)` pairs with local
`Intern-Decision-4B` (`G1..G8` General Answer Quality Rubric) to measure whether `<think>`-gated
telegraphic CoT compresses reasoning tokens WITHOUT degrading final user-facing answer quality!
"""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import datasets
import numpy as np
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import safe_open
from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "exp1_telegraphic_cot_results.json"

TELEGRAPHIC_RECIPE: tuple[tuple[int, int, float], ...] = (
    (17, 3740, -0.5),
    (17, 8345, -0.9),
    (19, 1551, -0.6),
    (21, 6915, -0.7),
)

SOLO_N8345_RECIPE: tuple[tuple[int, int, float], ...] = (
    (17, 8345, -0.9),
)

FUNCTION_WORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "am", "that", "which", "who", "whom", "this", "these", "those",
        "let", "lets", "let's", "we", "i", "it", "its", "there", "therefore",
        "however", "furthermore", "moreover", "because", "since", "actually",
        "basically", "essentially", "simply", "very", "really", "just", "so",
        "of", "to", "in", "for", "with", "on", "at", "from", "by", "about",
    }
)


# ===========================================================================
# 1. Model Loader & Neuronary Residual-Median Calibration
# ===========================================================================

def load_qwen35_text_only(
    model_id: str = "Qwen/Qwen3.5-4B",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Qwen3_5ForCausalLM, Any, Path]:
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
    model = model.to(device).eval()
    return model, tokenizer, ckpt


def calibrate_layer_residual_medians(
    model: Qwen3_5ForCausalLM,
    tokenizer: Any,
    layers_to_measure: tuple[int, ...] = (17, 19, 21, 22),
) -> dict[int, float]:
    """Compute `median(||residual leaving layer L||_2, tokens 1:)` across diverse calibration passages."""
    ds = datasets.load_dataset(
        "GAIR/lima", split="train", download_mode="reuse_dataset_if_exists"
    )
    cal_texts: list[str] = []
    for i in range(0, 160, 10):
        conv = ds[i]["conversations"]
        cal_texts.append(f"{conv[0]}\n\n{conv[1][:900]}")

    norms_by_layer: dict[int, list[torch.Tensor]] = {L: [] for L in layers_to_measure}
    handles = []

    for L in layers_to_measure:
        def _make_hook(layer_idx: int):
            def _post_hook(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                # Skip position 0 (BOS / attention sink) per Neuronary calibration protocol
                if h.shape[1] > 1:
                    tok_norms = h[:, 1:, :].float().norm(dim=-1).reshape(-1).detach().cpu()
                    norms_by_layer[layer_idx].append(tok_norms)
            return _post_hook

        handles.append(model.model.layers[L].register_forward_hook(_make_hook(L)))

    try:
        with torch.inference_mode():
            for txt in cal_texts:
                ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=512).input_ids.to(model.device)
                model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    medians: dict[int, float] = {}
    for L in layers_to_measure:
        all_n = torch.cat(norms_by_layer[L], dim=0)
        medians[L] = float(torch.median(all_n).item())
    return medians


# ===========================================================================
# 2. Phase-Aware `down_proj` Neuron Steering Controller + `<think>` Gate Tracker
# ===========================================================================

class PhaseAwareSteeringController:
    """Applies Neuronary `down_proj` additive steering with per-batch-item dynamic `<think>` gating
    and phase-aware repetition penalty (e.g., `1.15` during telegraphic `<think>`, `1.03` during `<answer>`).
    """

    def __init__(
        self,
        model: Qwen3_5ForCausalLM,
        recipe: tuple[tuple[int, int, float], ...],
        resid_medians: dict[int, float],
        scale: float,
        batch_size: int,
        end_think_tid: int,
        active_on_prefill: bool,
        stop_at_end_think: bool,
    ):
        self.model = model
        self.scale = float(scale)
        self.batch_size = batch_size
        self.end_think_tid = int(end_think_tid)
        self.active_on_prefill = active_on_prefill
        self.stop_at_end_think = stop_at_end_think

        # Per-sequence mask in {0.0, 1.0}: starts 1.0 until `</think>` is emitted (when `stop_at_end_think=True`)
        self.in_think_phase = torch.ones(batch_size, dtype=torch.bool, device=model.device)
        self.handles: list[Any] = []
        self.neuron_specs_log: list[dict[str, Any]] = []

        if abs(self.scale) > 1e-9 and recipe:
            by_layer: dict[int, list[tuple[int, float]]] = {}
            for layer_idx, neuron_idx, base_dose in recipe:
                down_proj = model.model.layers[layer_idx].mlp.down_proj
                col_norm = float(down_proj.weight[:, neuron_idx].float().norm().item())
                med = resid_medians[layer_idx]
                eff_dose = self.scale * base_dose
                amount = eff_dose * med / col_norm
                by_layer.setdefault(layer_idx, []).append((neuron_idx, amount))
                self.neuron_specs_log.append(
                    {
                        "layer": layer_idx,
                        "neuron": neuron_idx,
                        "base_dose": base_dose,
                        "effective_dose": round(eff_dose, 4),
                        "resid_median": round(med, 4),
                        "down_col_l2": round(col_norm, 5),
                        "additive_amount": round(amount, 4),
                    }
                )

            for layer_idx, pairs in by_layer.items():
                down_proj = model.model.layers[layer_idx].mlp.down_proj
                self.handles.append(
                    down_proj.register_forward_pre_hook(self._make_pre_hook(pairs))
                )

    def _make_pre_hook(self, pairs: list[tuple[int, float]]):
        def _hook(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
            x = args[0]  # [B, seq_len, intermediate_size=9216]
            seq_len = x.shape[1]
            # Prefill has `seq_len > 1`; single-token autoregressive decoding has `seq_len == 1`
            if seq_len > 1 and not self.active_on_prefill:
                return args
            if not bool(self.in_think_phase.any()):
                return args

            x_mod = x.clone()
            mask = self.in_think_phase.to(dtype=x_mod.dtype).view(-1, 1)  # [B, 1]
            for n_idx, amt in pairs:
                x_mod[:, :, n_idx] = x_mod[:, :, n_idx] + mask * amt
            return (x_mod,) + args[1:]

        return _hook

    def update_from_input_ids(self, input_ids: torch.LongTensor) -> None:
        if self.stop_at_end_think:
            just_closed = input_ids[:, -1] == self.end_think_tid
            if bool(just_closed.any()):
                self.in_think_phase = self.in_think_phase & (~just_closed)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


class PhaseAwareRepetitionAndGateProcessor(LogitsProcessor):
    """Updates `<think>` phase state when `</think>` is emitted AND applies `cot_rep_penalty` (1.15)
    strictly to tokens generated inside `<think>`, switching to gentle `ans_rep_penalty` (1.03) after `</think>`!
    """

    def __init__(
        self,
        controller: PhaseAwareSteeringController,
        prompt_len: int,
        cot_rep_penalty: float = 1.15,
        ans_rep_penalty: float = 1.03,
    ):
        self.controller = controller
        self.prompt_len = prompt_len
        self.cot_rep_penalty = float(cot_rep_penalty)
        self.ans_rep_penalty = float(ans_rep_penalty)
        # Track where each sequence closed `</think>` so answer rep-penalty applies cleanly
        self.think_end_pos: dict[int, int] = {}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self.controller.update_from_input_ids(input_ids)
        cur_len = input_ids.shape[1]
        if cur_len <= self.prompt_len:
            return scores

        scores_out = scores.clone()
        for b in range(input_ids.shape[0]):
            in_cot = bool(self.controller.in_think_phase[b].item())
            if not in_cot and b not in self.think_end_pos:
                self.think_end_pos[b] = cur_len

            if in_cot:
                pen = self.cot_rep_penalty
                hist = input_ids[b, self.prompt_len :]
            else:
                pen = self.ans_rep_penalty
                start_idx = self.think_end_pos.get(b, self.prompt_len)
                hist = input_ids[b, start_idx:]

            if pen != 1.0 and hist.numel() > 0:
                uniq = torch.unique(hist)
                s_vals = scores_out[b, uniq]
                scores_out[b, uniq] = torch.where(s_vals < 0, s_vals * pen, s_vals / pen)

        return scores_out


# ===========================================================================
# 3. Verifiable 8-Task Reasoning & Coding Benchmark Suite
# ===========================================================================

def build_benchmark_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "math_catchup",
            "category": "algebra",
            "prompt": (
                "A freight train leaves Station A at 60 mph. Two hours later, an express train leaves "
                "Station A on a parallel track in the same direction at 85 mph. How many miles from "
                "Station A will the express train catch the freight train?"
            ),
            "check": lambda ans: bool(re.search(r"\b408\b", ans)),
            "expected": "408 miles",
        },
        {
            "id": "prob_dice16",
            "category": "probability",
            "prompt": (
                "Three fair six-sided dice are rolled simultaneously. What is the exact probability, "
                "expressed as a simplified fraction, that the sum of the three dice is 16?"
            ),
            "check": lambda ans: ("1/36" in ans.replace(" ", "")) or (r"\frac{1}{36}" in ans.replace(" ", "")),
            "expected": "1/36",
        },
        {
            "id": "logic_servers",
            "category": "logic",
            "prompt": (
                "Four servers (Alpha, Beta, Gamma, Delta) are patched one after another. "
                "Beta is patched sometime before Delta. Alpha is patched immediately after Gamma. "
                "Delta is NOT patched fourth, and Beta is patched first. "
                "Give the exact patching order from first to fourth."
            ),
            "check": lambda ans: bool(
                re.search(r"beta.{1,25}delta.{1,25}gamma.{1,25}alpha", ans, re.I | re.S)
            ),
            "expected": "Beta, Delta, Gamma, Alpha",
        },
        {
            "id": "py_bsearch_bug",
            "category": "coding",
            "prompt": (
                "Identify the infinite-loop bug in this Python function and show the exact one-line fix:\n"
                "```python\n"
                "def lower_bound(a, x):\n"
                "    lo, hi = 0, len(a)\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if a[mid] < x:\n"
                "            lo = mid\n"
                "        else:\n"
                "            hi = mid\n"
                "    return lo\n"
                "```"
            ),
            "check": lambda ans: bool(re.search(r"lo\s*=\s*mid\s*\+\s*1", ans)),
            "expected": "lo = mid + 1",
        },
        {
            "id": "sys_raft_commit",
            "category": "systems",
            "prompt": (
                "In the Raft consensus protocol, why can't a newly elected leader immediately commit "
                "a log entry from an earlier term solely by counting that it is stored on a majority of servers, "
                "and how does Raft safely commit those prior-term entries?"
            ),
            "check": lambda ans: (
                bool(re.search(r"current\s+term|own\s+term|new\s+term", ans, re.I))
                and bool(re.search(r"overwrite|overwritten|indirect|prior|previous", ans, re.I))
            ),
            "expected": "Commits an entry from its current term (indirectly committing prior entries)",
        },
        {
            "id": "phys_isothermal",
            "category": "physics",
            "prompt": (
                "One mole of an ideal monatomic gas undergoes a reversible isothermal expansion at 300 K "
                "that doubles its volume. What is the change in internal energy delta U, and is the heat Q "
                "absorbed by the gas positive, negative, or zero?"
            ),
            "check": lambda ans: (
                bool(re.search(r"(zero|0\s*J|=\s*0|no\s+change|remains\s+constant)", ans, re.I))
                and bool(re.search(r"positive|>\s*0", ans, re.I))
            ),
            "expected": "delta U = 0 and Q > 0 (positive)",
        },
        {
            "id": "sql_second_amount",
            "category": "sql",
            "prompt": (
                "Given a table `orders(id, user_id, amount, created_at)`, write a SQL query that returns "
                "each `user_id` whose second-highest distinct `amount` is at least 500."
            ),
            "check": lambda ans: (
                bool(re.search(r"dense_rank|limit\s+1\s+offset\s+1|count\s*\(\s*distinct", ans, re.I))
                and "500" in ans
            ),
            "expected": "DENSE_RANK() = 2 (or DISTINCT + OFFSET 1) >= 500",
        },
        {
            "id": "fin_compounding",
            "category": "finance_math",
            "prompt": (
                "A portfolio drops by 20% in Year 1, gains 25% in Year 2, and drops by 10% in Year 3. "
                "What is the exact net percentage change from the initial value?"
            ),
            "check": lambda ans: bool(
                re.search(r"(-10\s*%|10\s*%\s*(drop|loss|decrease|decline|lower|down)|decrease\s+of\s+10\s*%)", ans, re.I)
            ),
            "expected": "-10% (10% decrease)",
        },
    ]


# ===========================================================================
# 4. Linguistic Telegraphic Density Analyzer
# ===========================================================================

def compute_telegraphic_metrics(text: str, tokenizer: Any) -> dict[str, Any]:
    clean = text.strip()
    if not clean:
        return {
            "tokens": 0,
            "words": 0,
            "function_word_rate": 0.0,
            "articles_copulas_rate": 0.0,
            "mean_words_per_line_or_sent": 0.0,
        }
    toks = len(tokenizer.encode(clean, add_special_tokens=False))
    word_tokens = re.findall(r"[A-Za-z']+", clean.lower())
    n_w = max(1, len(word_tokens))
    fn_hits = sum(1 for w in word_tokens if w in FUNCTION_WORDS)
    ac_set = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "am"}
    ac_hits = sum(1 for w in word_tokens if w in ac_set)
    clauses = [s.strip() for s in re.split(r"[.!?\n;]+", clean) if s.strip()]
    mean_clause_w = len(clean.split()) / max(1, len(clauses))
    return {
        "tokens": toks,
        "words": len(clean.split()),
        "function_word_rate": round(fn_hits / n_w, 4),
        "articles_copulas_rate": round(ac_hits / n_w, 4),
        "mean_words_per_clause": round(mean_clause_w, 2),
    }


def split_think_and_answer(decoded_gen: str) -> tuple[str, str, bool]:
    """Split generated text (starting inside `<think>\n`) at `</think>`."""
    # Remove leading `<think>` if chat template didn't include it inside prompt
    s = re.sub(r"^\s*<think>\s*", "", decoded_gen)
    if "</think>" in s:
        cot, ans = s.split("</think>", 1)
        return cot.strip(), ans.strip(), True
    return s.strip(), "", False


# ===========================================================================
# 5. Experiment Runner
# ===========================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("[1/4] Loading Qwen/Qwen3.5-4B (text-only bf16)...", flush=True)
    model, tokenizer, _ = load_qwen35_text_only("Qwen/Qwen3.5-4B", device="cuda")

    end_think_ids = tokenizer.encode("</think>", add_special_tokens=False)
    assert len(end_think_ids) == 1, f"Expected single token for </think>, got {end_think_ids}"
    end_think_tid = int(end_think_ids[0])

    print("[2/4] Calibrating Neuronary residual stream medians across L17, L19, L21, L22...", flush=True)
    resid_medians = calibrate_layer_residual_medians(model, tokenizer, (17, 19, 21, 22))
    print(f"      Calibrated layer residual medians: {json.dumps({k: round(v, 3) for k, v in resid_medians.items()})}", flush=True)
    print("      (Neuronary published Qwen3.5-4B L22 reference: ~24.8 - 25.4)", flush=True)

    tasks = build_benchmark_tasks()
    rendered_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": t["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for t in tasks
    ]
    enc = tokenizer(rendered_prompts, return_tensors="pt", padding=True)
    input_ids = enc.input_ids.to(model.device)
    attn_mask = enc.attention_mask.to(model.device)
    prompt_len = input_ids.shape[1]

    regimes: list[dict[str, Any]] = [
        {
            "name": "unsteered_baseline",
            "recipe": (),
            "scale": 0.0,
            "active_on_prefill": False,
            "stop_at_end_think": True,
            "cot_rep_pen": 1.05,
            "ans_rep_pen": 1.03,
        },
        {
            "name": "always_on_s1.00",
            "recipe": TELEGRAPHIC_RECIPE,
            "scale": 1.00,
            "active_on_prefill": True,
            "stop_at_end_think": False,
            "cot_rep_pen": 1.15,
            "ans_rep_pen": 1.15,
        },
        {
            "name": "cot_decode_only_s0.70",
            "recipe": TELEGRAPHIC_RECIPE,
            "scale": 0.70,
            "active_on_prefill": False,
            "stop_at_end_think": True,
            "cot_rep_pen": 1.15,
            "ans_rep_pen": 1.03,
        },
        {
            "name": "cot_decode_only_s1.00",
            "recipe": TELEGRAPHIC_RECIPE,
            "scale": 1.00,
            "active_on_prefill": False,
            "stop_at_end_think": True,
            "cot_rep_pen": 1.15,
            "ans_rep_pen": 1.03,
        },
        {
            "name": "cot_prefill_plus_cot_s1.00",
            "recipe": TELEGRAPHIC_RECIPE,
            "scale": 1.00,
            "active_on_prefill": True,
            "stop_at_end_think": True,
            "cot_rep_pen": 1.15,
            "ans_rep_pen": 1.03,
        },
        {
            "name": "cot_solo_L17_N8345_s1.00",
            "recipe": SOLO_N8345_RECIPE,
            "scale": 1.00,
            "active_on_prefill": False,
            "stop_at_end_think": True,
            "cot_rep_pen": 1.15,
            "ans_rep_pen": 1.03,
        },
        {
            "name": "cot_decode_only_s1.25",
            "recipe": TELEGRAPHIC_RECIPE,
            "scale": 1.25,
            "active_on_prefill": False,
            "stop_at_end_think": True,
            "cot_rep_pen": 1.15,
            "ans_rep_pen": 1.03,
        },
    ]

    print(f"[3/4] Running {len(regimes)} steering regimes across {len(tasks)} verifiable tasks (greedy, max_new_tokens=1280)...", flush=True)
    regime_outputs: list[dict[str, Any]] = []

    for reg in regimes:
        rt0 = time.perf_counter()
        ctrl = PhaseAwareSteeringController(
            model=model,
            recipe=reg["recipe"],
            resid_medians=resid_medians,
            scale=reg["scale"],
            batch_size=len(tasks),
            end_think_tid=end_think_tid,
            active_on_prefill=reg["active_on_prefill"],
            stop_at_end_think=reg["stop_at_end_think"],
        )
        proc = PhaseAwareRepetitionAndGateProcessor(
            controller=ctrl,
            prompt_len=prompt_len,
            cot_rep_penalty=reg["cot_rep_pen"],
            ans_rep_penalty=reg["ans_rep_pen"],
        )
        try:
            with torch.inference_mode():
                gen_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=1280,
                    do_sample=False,
                    logits_processor=LogitsProcessorList([proc]),
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
        finally:
            ctrl.remove()

        per_task: list[dict[str, Any]] = []
        for bi, t in enumerate(tasks):
            new_toks = gen_ids[bi, prompt_len:]
            # Strip trailing pad/eos tokens cleanly
            dec = tokenizer.decode(new_toks, skip_special_tokens=False)
            dec = dec.split("<|im_end|>")[0].split("<|endoftext|>")[0]
            cot_txt, ans_txt, closed_think = split_think_and_answer(dec)

            cot_m = compute_telegraphic_metrics(cot_txt, tokenizer)
            ans_m = compute_telegraphic_metrics(ans_txt, tokenizer)
            passed_acc = bool(t["check"](ans_txt)) if ans_txt else False

            per_task.append(
                {
                    "task_id": t["id"],
                    "category": t["category"],
                    "expected": t["expected"],
                    "closed_think": closed_think,
                    "accuracy_pass": passed_acc,
                    "cot_metrics": cot_m,
                    "ans_metrics": ans_m,
                    "cot_text": cot_txt,
                    "answer_text": ans_txt,
                }
            )

        mean_cot_tok = float(np.mean([x["cot_metrics"]["tokens"] for x in per_task]))
        mean_ans_tok = float(np.mean([x["ans_metrics"]["tokens"] for x in per_task]))
        acc_rate = float(np.mean([1.0 if x["accuracy_pass"] else 0.0 for x in per_task]))
        cot_fn_rate = float(np.mean([x["cot_metrics"]["function_word_rate"] for x in per_task]))
        cot_ac_rate = float(np.mean([x["cot_metrics"]["articles_copulas_rate"] for x in per_task]))
        ans_ac_rate = float(np.mean([x["ans_metrics"]["articles_copulas_rate"] for x in per_task]))

        print(
            f"  [{reg['name']:28s}] acc={int(round(acc_rate*len(tasks)))}/{len(tasks)} | "
            f"mean_cot_tok={mean_cot_tok:6.1f} | mean_ans_tok={mean_ans_tok:5.1f} | "
            f"cot_art_cop={cot_ac_rate*100:4.1f}% | ans_art_cop={ans_ac_rate*100:4.1f}% "
            f"({time.perf_counter() - rt0:.1f}s)",
            flush=True,
        )
        regime_outputs.append(
            {
                "regime": reg["name"],
                "config": {k: v for k, v in reg.items() if k != "recipe"},
                "neuron_specs": ctrl.neuron_specs_log,
                "summary": {
                    "accuracy_count": f"{int(round(acc_rate * len(tasks)))}/{len(tasks)}",
                    "accuracy_rate": round(acc_rate, 4),
                    "closed_think_rate": round(float(np.mean([1.0 if x["closed_think"] else 0.0 for x in per_task])), 4),
                    "mean_cot_tokens": round(mean_cot_tok, 2),
                    "mean_answer_tokens": round(mean_ans_tok, 2),
                    "mean_total_tokens": round(mean_cot_tok + mean_ans_tok, 2),
                    "cot_function_word_rate": round(cot_fn_rate, 4),
                    "cot_articles_copulas_rate": round(cot_ac_rate, 4),
                    "ans_articles_copulas_rate": round(ans_ac_rate, 4),
                },
                "items": per_task,
            }
        )

    # Free Qwen3.5-4B and score all generated user-facing answers with Intern-Decision-4B (`G1..G8`)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[4/4] Scoring all user-facing `<answer>` outputs with Intern-Decision-4B (`G1..G8` General Rubric)...", flush=True)
    from datamix_steerer import InternDecisionQualityJudge

    q_judge = InternDecisionQualityJudge(device="cuda", micro_batch_size=16)
    flat_pairs: list[tuple[str, str]] = []
    flat_refs: list[tuple[int, int]] = []
    for ri, reg_out in enumerate(regime_outputs):
        for ti, item in enumerate(reg_out["items"]):
            q_str = tasks[ti]["prompt"]
            a_str = item["answer_text"] if item["answer_text"].strip() else "(empty answer)"
            flat_pairs.append((q_str, a_str))
            flat_refs.append((ri, ti))

    g_scores = q_judge.score_pairs(flat_pairs)
    for (ri, ti), gs in zip(flat_refs, g_scores):
        regime_outputs[ri]["items"][ti]["g1_g8"] = gs

    base_cot_tok = regime_outputs[0]["summary"]["mean_cot_tokens"]
    for reg_out in regime_outputs:
        items = reg_out["items"]
        reg_out["summary"]["cot_token_ratio_vs_baseline"] = round(
            reg_out["summary"]["mean_cot_tokens"] / max(1.0, base_cot_tok), 4
        )
        reg_out["summary"]["cot_token_savings_pct"] = round(
            (1.0 - reg_out["summary"]["mean_cot_tokens"] / max(1.0, base_cot_tok)) * 100.0, 2
        )
        reg_out["summary"]["mean_g1_g8_score"] = round(
            float(np.mean([it["g1_g8"]["q_score"] if it["answer_text"].strip() else 0.0 for it in items])), 4
        )
        reg_out["summary"]["g1_g4_g8_hard_pass_rate"] = round(
            float(np.mean([1.0 if (it["answer_text"].strip() and it["g1_g8"]["q_hard_pass"]) else 0.0 for it in items])), 4
        )

    payload = {
        "model": "Qwen/Qwen3.5-4B",
        "recipe": [
            {"layer": L, "neuron": N, "dose": d} for (L, N, d) in TELEGRAPHIC_RECIPE
        ],
        "calibrated_residual_medians": {str(k): round(v, 4) for k, v in resid_medians.items()},
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "regimes": regime_outputs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY TABLE ===")
    for reg_out in regime_outputs:
        s = reg_out["summary"]
        print(
            f"{reg_out['regime']:28s} | Acc={s['accuracy_count']} | "
            f"CoT={s['mean_cot_tokens']:6.1f} tok ({s['cot_token_savings_pct']:+5.1f}% saved) | "
            f"Ans={s['mean_answer_tokens']:5.1f} tok | "
            f"CoT art/cop={s['cot_articles_copulas_rate']*100:4.1f}% | "
            f"Ans art/cop={s['ans_articles_copulas_rate']*100:4.1f}% | "
            f"G1..G8={s['mean_g1_g8_score']:.4f} (hard_pass={s['g1_g4_g8_hard_pass_rate']*100:5.1f}%)"
        )


if __name__ == "__main__":
    main()
