#!/usr/bin/env python3
"""j2_lima_pipeline.py — High-Throughput Local Jinja2 Pipeline (`/home/essobi/exp1/definitions`),
`<=16`-Question Chunked `Intern-Decision-4B` Judge, Empirical `GAIR/lima` Profiler,
`cot_quartet_s0.40_uncomp_ans` Telegraphic CoT + Uncompressed Answer Generator,
and `<0.1%`-Deviation MILP Quota Engine.

Throughput Optimizations Built In:
  1. Pre-tokenized Static Schema Caching + Adaptive Large Micro-Batches (`bs=24/12/6`) in `ChunkedDecisionJudge`:
     Tokenizes the 750-token static rubric schema + `<decision>` assistant skeleton ONCE per stage/branch
     instead of per item, and gates Chunk 2 (`4` query / `3` answer conditioned heads) on Chunk 1 (`16` blind
     heads) passing hard gates so dead candidates never waste Chunk-2 forward passes.
  2. CUDAGraph-Compiled `vLLM` (`enforce_eager=False`, `max_num_seqs=256`, `max_num_batched_tokens=16384`,
     `enable_prefix_caching=True`) with In-Place Static Tensor Steering (`mlp._tele_active.copy_`):
     Zero Python branches inside forward hooks so CUDAGraphs stay 100% valid across `s=0.40` (`<think>`) and
     `s=0.00` (`<answer>`), calling `llm.reset_prefix_cache()` (`<1 ms`) only when changing `s`.
  3. Decoupled Query-First Funnel + Lazy Backup Answer Scoring:
     Verifies & MILP-balances short `query` candidates across all 8 LIMA query axes BEFORE spending `<think>`
     or `<answer>` compute, generates `n_answer=2` continuations sharing the cached `prompt + <think>` KV prefix,
     and evaluates `ans_1` on `Intern-Decision-4B` ONLY when `ans_0` fails a hard gate or misses target response
     structure/length (~45% fewer answer judge passes).
"""

from __future__ import annotations

import argparse
import ast
import copy
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import datasets
import jinja2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import safe_open
from scipy.optimize import Bounds, LinearConstraint, milp
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

# ---------------------------------------------------------------------------
# Local Workspace Paths (`/home/essobi/exp1/definitions`)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DEFINITIONS_DIR = BASE_DIR / "definitions"
STAGES_DIR = DEFINITIONS_DIR / "stages"
JUDGE_STATES_DIR = DEFINITIONS_DIR / "judge_states"
DEFAULT_PRIORS_JSON = DEFINITIONS_DIR / "lima_empirical_priors.json"

DECISION_TOKEN = "<decision>"
ANSWER_SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
DECISION_DEFAULT_TEMP = 1.99241824
MAX_DECISION_QUESTIONS = 16
DECISION_SYSTEM_PROMPT = (
    "You are a structured decision module. At each <|decision|> position, "
    "predict the single answer symbol that best matches the schema."
)

# Neuronopedia / Neuronary Telegraphic Quartet (`cot_quartet_s0.40_uncomp_ans`)
TELEGRAPHIC_RECIPE: tuple[tuple[int, int, float], ...] = (
    (17, 3740, -0.5),
    (17, 8345, -0.9),
    (19, 1551, -0.6),
    (21, 6915, -0.7),
)
CALIBRATED_RESID_MEDIANS: dict[int, float] = {
    17: 11.7780,
    19: 16.7260,
    21: 21.4780,
}
TELE_VEC_CACHE_PT = Path("/tmp/qwen35_telegraphic_quartet_vecs.pt")
TELE_SCALE_STATE_JSON = Path("/tmp/qwen35_tele_active_scale.json")
ARTICLES_COPULAS = frozenset({"the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "am"})

LIMA_QUERY_CHOICE_AXES: tuple[str, ...] = (
    "cognitive_process",
    "knowledge_dimension",
    "query_type_class",
    "complexity_class",
    "user_profile_class",
    "grounding_outcome",
    "query_style_class",
    "domain_class",
)

LIMA_ANSWER_CHOICE_AXES: tuple[str, ...] = (
    "response_length_class",
    "output_structure_class",
)

ALL_LIMA_AXES: tuple[str, ...] = LIMA_QUERY_CHOICE_AXES + LIMA_ANSWER_CHOICE_AXES

HEAD_TO_CONTEXT_VAR: dict[str, str] = {
    "cognitive_process": "cognitive_process",
    "knowledge_dimension": "knowledge_dimension",
    "query_type_class": "query_type",
    "complexity_class": "complexity",
    "user_profile_class": "user_profile",
    "grounding_outcome": "query_result_label",
    "query_style_class": "query_style",
    "domain_class": "domain",
    "response_length_class": "response_length_tier",
    "output_structure_class": "output_structure",
}

G_RUBRIC_WEIGHTS: dict[str, tuple[float, bool]] = {
    "G1_intent_alignment": (1.50, True),
    "G2_completeness": (1.25, False),
    "G3_constraint_compliance": (1.25, False),
    "G4_internal_consistency": (1.00, True),
    "G5_epistemic_calibration": (1.00, False),
    "G6_structural_organization": (0.75, False),
    "G7_actionable_clarity": (0.75, False),
    "G8_token_economy": (1.00, True),
}
TOTAL_G_WEIGHT = sum(w for w, _ in G_RUBRIC_WEIGHTS.values())  # 8.50


# ===========================================================================
# 1. YAML-Frontmatter + Jinja2 Stage & Dual Blind/Conditioned Judge Loader
# ===========================================================================

@dataclass
class J2StageDefinition:
    path: Path
    meta: dict[str, Any]
    prompt_template_src: str
    judge_state_path: Path
    judge_state_src: str
    blind_state_path: Path | None
    blind_state_src: str | None
    _prompt_tpl: jinja2.Template = field(init=False, repr=False)
    _judge_tpl: jinja2.Template = field(init=False, repr=False)
    _blind_tpl: jinja2.Template | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        strict_env = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=True)
        judge_env = jinja2.Environment(undefined=jinja2.Undefined, keep_trailing_newline=True)
        self._prompt_tpl = strict_env.from_string(self.prompt_template_src)
        self._judge_tpl = judge_env.from_string(self.judge_state_src)
        self._blind_tpl = judge_env.from_string(self.blind_state_src) if self.blind_state_src else None

    @classmethod
    def load(cls, stage_path: Path | str) -> J2StageDefinition:
        p = Path(stage_path).resolve()
        raw = p.read_text(encoding="utf-8")
        if not raw.startswith("---\n"):
            raise ValueError(f"Stage file {p} must start with YAML frontmatter '---'")
        parts = raw.split("\n---\n", 1)
        if len(parts) != 2:
            raise ValueError(f"Stage file {p} missing closing YAML frontmatter '---'")
        meta = yaml.safe_load(parts[0][4:]) or {}
        j_cfg = meta.get("judge") or {}
        rel_judge = j_cfg.get("state_template")
        if not rel_judge:
            raise ValueError(f"Stage file {p} missing judge.state_template")
        judge_path = (p.parent / rel_judge).resolve()
        judge_src = judge_path.read_text(encoding="utf-8")

        rel_blind = j_cfg.get("blind_state_template")
        blind_path = (p.parent / rel_blind).resolve() if rel_blind else None
        blind_src = blind_path.read_text(encoding="utf-8") if (blind_path and blind_path.exists()) else None
        return cls(
            path=p,
            meta=meta,
            prompt_template_src=parts[1],
            judge_state_path=judge_path,
            judge_state_src=judge_src,
            blind_state_path=blind_path,
            blind_state_src=blind_src,
        )

    @property
    def rubric(self) -> dict[str, dict[str, Any]]:
        return self.meta["rubric"]

    @property
    def max_questions_per_pass(self) -> int:
        return int(self.meta.get("judge", {}).get("max_questions_per_pass", MAX_DECISION_QUESTIONS))

    def resolve_rubric(
        self,
        branch_key: str | None = None,
        blind_only: bool = False,
        conditioned_only: bool = False,
    ) -> dict[str, dict[str, Any]]:
        base = copy.deepcopy(self.rubric)
        branches = self.meta.get("branch_rubrics") or {}
        if branch_key and branch_key in branches:
            for head_name, patch in branches[branch_key].items():
                if head_name in base:
                    for k, v in patch.items():
                        base[head_name][k] = copy.deepcopy(v)
        if blind_only:
            return {k: v for k, v in base.items() if bool(v.get("blind", True))}
        if conditioned_only:
            return {k: v for k, v in base.items() if not bool(v.get("blind", True))}
        return base

    def render_prompt(self, ctx: Mapping[str, Any]) -> str:
        return self._prompt_tpl.render(**ctx)

    def render_judge_state(self, ctx: Mapping[str, Any], blind: bool = False) -> str:
        if blind and self._blind_tpl is not None:
            return self._blind_tpl.render(**ctx).strip()
        return self._judge_tpl.render(**ctx).strip()

    def build_chunked_judge_jobs(
        self,
        ctx: Mapping[str, Any],
        branch_key: str | None = None,
        blind_only: bool = False,
        conditioned_only: bool = False,
    ) -> tuple[list[str], list[tuple[str, str, list[tuple[str, Mapping[str, Any]]]]]]:
        """Return `(ordered_keys, [(cache_tag, state_str, q_slice), ...])` chunked at `<= 16` questions."""
        full = self.resolve_rubric(
            branch_key=branch_key, blind_only=blind_only, conditioned_only=conditioned_only
        )
        ordered_keys = list(full.keys())
        max_q = self.max_questions_per_pass
        b_lbl = branch_key or "default"

        if self._blind_tpl is not None and not blind_only and not conditioned_only:
            blind_items = [(k, v) for k, v in full.items() if bool(v.get("blind", True))]
            cond_items = [(k, v) for k, v in full.items() if not bool(v.get("blind", True))]
            chunks: list[tuple[str, str, list[tuple[str, Mapping[str, Any]]]]] = []
            if blind_items:
                b_state = self.render_judge_state(ctx, blind=True)
                for ci, i in enumerate(range(0, len(blind_items), max_q)):
                    chunks.append((f"{self.path.name}:blind:{b_lbl}:{ci}", b_state, blind_items[i : i + max_q]))
            if cond_items:
                c_state = self.render_judge_state(ctx, blind=False)
                for ci, i in enumerate(range(0, len(cond_items), max_q)):
                    chunks.append((f"{self.path.name}:cond:{b_lbl}:{ci}", c_state, cond_items[i : i + max_q]))
            return ordered_keys, chunks

        mode_lbl = "blind" if blind_only else ("cond" if conditioned_only else "all")
        state_str = self.render_judge_state(ctx, blind=blind_only)
        items_all = list(full.items())
        chunks = [
            (f"{self.path.name}:{mode_lbl}:{b_lbl}:{ci}", state_str, items_all[i : i + max_q])
            for ci, i in enumerate(range(0, len(items_all), max_q))
        ]
        return ordered_keys, chunks


def _clean_utf8_str(val: str) -> str:
    """Strip any unpaired UTF-16 surrogates (e.g. lone `\\ud83d` from JSON escapes) that break Rust PyO3 tokenizers."""
    return val.encode("utf-8", errors="ignore").decode("utf-8")


def parse_prefilled_json_string(raw_completion: str, field_name: str = "query") -> str | None:
    if not raw_completion:
        return None
    s = re.sub(r"^\s*<think>.*?</think>\s*", "", raw_completion, flags=re.S)

    escaped = False
    end_quote_idx: int | None = None
    for idx, ch in enumerate(s):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            tail = s[idx + 1 :].lstrip()
            if not tail or tail.startswith("}") or tail.startswith(","):
                end_quote_idx = idx
                break

    if end_quote_idx is not None:
        candidate_json_lit = '"' + s[:end_quote_idx] + '"'
        sanitized = _escape_raw_control_chars_in_json_string(candidate_json_lit)
        try:
            val = json.loads(sanitized)
            if isinstance(val, str):
                val = _clean_utf8_str(val).strip()
                if val:
                    return val
        except json.JSONDecodeError:
            pass

    s_strip = s.strip()
    if s_strip.startswith("{"):
        try:
            obj = json.loads(s_strip)
            if isinstance(obj, Mapping) and isinstance(obj.get(field_name), str):
                val = _clean_utf8_str(obj[field_name]).strip()
                if val:
                    return val
        except json.JSONDecodeError:
            pass
    return None


def _escape_raw_control_chars_in_json_string(lit: str) -> str:
    inner = lit[1:-1]
    out: list[str] = ['"']
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "\\" and i + 1 < n:
            nxt = inner[i + 1]
            if nxt in ('"', "\\", "/", "b", "f", "n", "r", "t", "u"):
                out.append(ch)
                out.append(nxt)
                i += 2
                continue
            out.append("\\\\")
            i += 1
            continue
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
        i += 1
    out.append('"')
    return "".join(out)


# ===========================================================================
# 2. Deterministic Python Short-Circuit Filters (`<0.05 ms` per item)
# ===========================================================================

class DeterministicFilterSuite:
    def __init__(self, query_stage: J2StageDefinition, answer_stage: J2StageDefinition | None = None):
        meta_terms = [t for t in (query_stage.meta.get("meta_terms") or []) if str(t).upper() != "JSON"]
        bucket_tokens: set[str] = set()
        for qdef in query_stage.rubric.values():
            for k in qdef.get("criteria", {}).keys():
                if "_" in str(k):
                    bucket_tokens.add(str(k))
        if answer_stage is not None:
            for qdef in answer_stage.rubric.values():
                for k in qdef.get("criteria", {}).keys():
                    if "_" in str(k):
                        bucket_tokens.add(str(k))

        all_forbidden = sorted(set(meta_terms) | bucket_tokens | set(ALL_LIMA_AXES), key=len, reverse=True)
        escaped = "|".join(re.escape(x) for x in all_forbidden if x)
        self.meta_re = re.compile(rf"\b({escaped})\b", re.I)
        self.special_tok_re = re.compile(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<decision>|<think>|</think>)")
        self.dangling_deictic_re = re.compile(
            r"\b(in the (provided|above|following|given) (text|passage|article|excerpt|seed)|"
            r"according to the (passage|text|seed|article)|"
            r"(fix|debug|refactor|explain|summarize|translate) this (code|snippet|passage|paragraph|text))\b",
            re.I,
        )
        self.micro_length_cap_re = re.compile(
            r"\b(in\s+(?:only\s+|just\s+|at\s+most\s+|under\s+)?(?:[1-9]|1[0-9]|2[0-5]|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:words?|sentences?|lines?)|"
            r"one[- ]sentence|single\s+sentence|two\s+sentences|6[- ]word|five[- ]word)\b",
            re.I,
        )

    def check_query(
        self,
        query: str | None,
        constraints: Mapping[str, Any],
        grounded_src: bool = False,
    ) -> tuple[bool, str]:
        if not query or not query.strip():
            return False, "empty_query"
        q = query.strip()
        if "\ufffd" in q or "\x00" in q:
            return False, "mojibake_utf8"
        if self.special_tok_re.search(q):
            return False, "special_token_leak"
        m = self.meta_re.search(q)
        if m:
            return False, f"meta_term_leak:{m.group(0)}"
        if q.count("```") % 2 != 0:
            return False, "unclosed_code_fence"

        words = q.split()
        if len(words) < 3:
            return False, "too_short_lt3w"
        if len(words) > 450:
            return False, "too_long_gt450w"
        if constraints.get("complexity") == "simple" and len(words) > 20:
            return False, "simple_query_exceeds_20w"

        has_inline_payload = ("```" in q) or ('"' in q and len(words) >= 35) or ("\n" in q and len(words) >= 30)
        if not grounded_src and not has_inline_payload and self.dangling_deictic_re.search(q):
            return False, "dangling_deictic_without_inline_context"

        resp_tier = constraints.get("response_length_tier", "")
        if resp_tier in ("standard_1200_4096c", "longform_gt4096c") and self.micro_length_cap_re.search(q):
            return False, f"micro_length_cap_conflicts_with_{resp_tier}"

        return True, "ok"

    def check_answer(
        self,
        query: str,
        answer: str | None,
        constraints: Mapping[str, Any],
    ) -> tuple[bool, str]:
        if not answer or not answer.strip():
            return False, "empty_answer"
        a = answer.strip()
        if "\ufffd" in a or "\x00" in a:
            return False, "mojibake_utf8"
        if self.special_tok_re.search(a):
            return False, "special_token_leak"
        m = self.meta_re.search(a)
        if m:
            return False, f"meta_term_leak:{m.group(0)}"
        if a.count("```") % 2 != 0:
            return False, "unclosed_code_fence"

        for lang, body in re.findall(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", a, flags=re.S):
            lg = lang.strip().lower()
            if lg in ("python", "py") and len(body.strip()) > 0 and "..." not in body:
                try:
                    ast.parse(body)
                except SyntaxError:
                    return False, "invalid_python_ast_in_fence"
            elif lg == "json" and len(body.strip()) > 0:
                try:
                    json.loads(body)
                except json.JSONDecodeError:
                    return False, "invalid_json_in_fence"

        a_words = a.lower().split()
        if len(a_words) >= 50:
            grams = [tuple(a_words[i : i + 5]) for i in range(len(a_words) - 4)]
            rep_frac = 1.0 - (len(set(grams)) / len(grams))
            if rep_frac > 0.18:
                return False, f"repetitive_5gram_loop:{rep_frac:.2f}"

        return True, "ok"


# ===========================================================================
# 3. High-Throughput `ChunkedDecisionJudge` (Pre-Tokenized Schema Cache + Adaptive Batching)
# ===========================================================================

@dataclass
class CachedSchemaTemplate:
    prefix_ids: list[int]
    suffix_ids: list[int]
    fields: tuple[str, ...]
    symbols: dict[str, tuple[str, ...]]
    option_values: dict[str, list[str]]


def calibrate_decision_probs(
    raw_probs: Sequence[float],
    values: Sequence[str],
    temperature: float = DECISION_DEFAULT_TEMP,
) -> tuple[str, float, dict[str, float]]:
    probs = dict(zip(values, (float(x) for x in raw_probs)))
    if temperature != 1.0:
        logs = {k: (math.log(p) if p > 0.0 else -math.inf) for k, p in probs.items()}
        mx = max(logs.values())
        weights = {k: math.exp((lp - mx) / temperature) for k, lp in logs.items()}
        tot = sum(weights.values())
        probs = {k: w / tot for k, w in weights.items()}
    best = min(values, key=lambda k: (-probs[k], str(k)))
    return best, float(probs[best]), probs


class ChunkedDecisionJudge:
    """High-throughput `internlm/Intern-Decision-4B` backend:
      - Pre-tokenizes static header + 750-token rubric schema + `<decision>` skeleton ONCE per chunk tag.
      - Uses adaptive micro-batching (`bs=24` for `<=1400` tok, `12` for `<=2600` tok, `6` for `>2600` tok).
      - Supports Chunk-1-first short-circuit evaluation (`blind_only=True` then `conditioned_only=True`).
    """

    def __init__(
        self,
        model_id_or_path: str = "internlm/Intern-Decision-4B",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        temperature: float = DECISION_DEFAULT_TEMP,
        micro_batch_size: int = 24,
        max_length: int = 5120,
        init_on_cpu: bool = False,
    ):
        p = Path(model_id_or_path)
        if p.exists():
            ckpt = p.resolve()
        else:
            try:
                ckpt = Path(snapshot_download(model_id_or_path, local_files_only=True))
            except Exception:
                ckpt = Path(snapshot_download(model_id_or_path))

        self.checkpoint_dir = ckpt
        self.target_device = torch.device(device)
        self.dtype = dtype
        self.temperature = float(temperature)
        self.micro_batch_size = max(1, int(micro_batch_size))
        self.max_length = int(max_length)
        self._schema_cache: dict[str, CachedSchemaTemplate] = {}

        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
        self.tokenizer.padding_side = "left"
        if DECISION_TOKEN not in self.tokenizer.get_added_vocab():
            raise ValueError(f"Checkpoint {ckpt} missing {DECISION_TOKEN!r} token")
        self.marker_id = int(self.tokenizer.convert_tokens_to_ids(DECISION_TOKEN))
        self.pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0)

        self.symbol_to_tid: dict[str, int] = {}
        for sym in ANSWER_SYMBOLS:
            ids = self.tokenizer.encode(sym, add_special_tokens=False)
            if len(ids) == 1:
                self.symbol_to_tid[sym] = int(ids[0])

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
                    if t.is_floating_point() and t.dtype != torch.float32:
                        t = t.to(dtype)
                    elif t.dtype == torch.float32 and not new_k.endswith(("A_log", "dt_bias")):
                        t = t.to(dtype)
                    state_dict[new_k] = t
        model.load_state_dict(state_dict, strict=False, assign=True)
        model.tie_weights()
        del state_dict
        gc.collect()

        init_dev = torch.device("cpu") if init_on_cpu else self.target_device
        self.model = model.to(init_dev).eval()
        self._on_gpu = init_dev.type == "cuda"
        self.total_forward_chunks = 0
        self.total_items_scored = 0

    def offload_to_cpu(self) -> None:
        if self._on_gpu:
            self.model.to("cpu")
            self._on_gpu = False
            gc.collect()
            torch.cuda.empty_cache()

    def ensure_on_gpu(self) -> None:
        if not self._on_gpu and self.target_device.type == "cuda":
            self.model.to(self.target_device)
            self._on_gpu = True

    def _get_or_compile_schema_template(
        self,
        cache_tag: str,
        questions_slice: Sequence[tuple[str, Mapping[str, Any]]],
    ) -> CachedSchemaTemplate:
        cached = self._schema_cache.get(cache_tag)
        if cached is not None:
            return cached
        if not 1 <= len(questions_slice) <= MAX_DECISION_QUESTIONS:
            raise ValueError(f"Intern-Decision chunk requires 1..16 questions, got {len(questions_slice)}")

        sentinel = "__STATE_JSON_PLACEHOLDER_998877__"
        fields: list[str] = []
        symbols: dict[str, tuple[str, ...]] = {}
        option_values: dict[str, list[str]] = {}
        schema_lines: list[str] = []

        for fname, qdef in questions_slice:
            qtype = str(qdef.get("type", "choice")).lower()
            crit = qdef["criteria"]
            if qtype == "noul":
                no_desc = crit.get("no") if "no" in crit else crit.get("No", "NO")
                yes_desc = crit.get("yes") if "yes" in crit else crit.get("Yes", "YES")
                opts: list[tuple[str, Any]] = [("no", no_desc), ("yes", yes_desc)]
            else:
                opts = [(str(k), v) for k, v in crit.items()]

            fields.append(fname)
            fsyms = tuple(ANSWER_SYMBOLS[: len(opts)])
            symbols[fname] = fsyms
            option_values[fname] = [k for k, _ in opts]
            instr = str(qdef.get("instructions", "")).replace(DECISION_TOKEN, "<dec_tok>")
            schema_lines.append(f"{fname}: {instr}")
            for sym, (val, desc) in zip(fsyms, opts):
                clean_desc = str(desc).replace(DECISION_TOKEN, "<dec_tok>")
                schema_lines.append(f"    {sym} = {val}: {clean_desc}")

        user_text = (
            "Return one answer for every field using the supplied answer symbols.\n\n"
            f"## State\n{sentinel}\n## Decision schema\n" + "\n".join(schema_lines)
        )
        skeleton = json.dumps(dict.fromkeys(fields, DECISION_TOKEN), ensure_ascii=False, indent=4)
        messages = [
            {"role": "system", "content": DECISION_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": skeleton},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        head_str, tail_str = rendered.split(sentinel, 1)
        tpl = CachedSchemaTemplate(
            prefix_ids=self.tokenizer.encode(head_str, add_special_tokens=False),
            suffix_ids=self.tokenizer.encode(tail_str, add_special_tokens=False),
            fields=tuple(fields),
            symbols=symbols,
            option_values=option_values,
        )
        self._schema_cache[cache_tag] = tpl
        return tpl

    def score_stage_batch(
        self,
        stage: J2StageDefinition,
        contexts: Sequence[Mapping[str, Any]],
        branch_keys: Sequence[str | None] | None = None,
        blind_only: bool = False,
        conditioned_only: bool = False,
    ) -> list[dict[str, dict[str, Any]]]:
        if not contexts:
            return []
        self.ensure_on_gpu()

        b_keys = branch_keys if branch_keys is not None else [None] * len(contexts)
        sub_jobs: list[tuple[int, list[int], CachedSchemaTemplate]] = []
        merged_results: list[dict[str, dict[str, Any]]] = [{} for _ in contexts]
        item_key_orders: list[list[str]] = []

        # Batch-encode ONLY the dynamic state strings (the 750-token schema suffix is already pre-tokenized!)
        raw_state_jsons: list[str] = []
        job_meta: list[tuple[int, CachedSchemaTemplate]] = []

        for item_idx, (ctx, b_key) in enumerate(zip(contexts, b_keys)):
            ordered_keys, chunks = stage.build_chunked_judge_jobs(
                ctx, branch_key=b_key, blind_only=blind_only, conditioned_only=conditioned_only
            )
            item_key_orders.append(ordered_keys)
            for cache_tag, state_str, q_slice in chunks:
                tpl = self._get_or_compile_schema_template(cache_tag, q_slice)
                safe_state = state_str.replace(DECISION_TOKEN, "<dec_tok>")
                raw_state_jsons.append(json.dumps(safe_state, ensure_ascii=False, indent=2))
                job_meta.append((item_idx, tpl))

        # Fast Rust multi-threaded batch tokenization of dynamic state JSONs!
        encoded_states = self.tokenizer(raw_state_jsons, add_special_tokens=False).input_ids
        for (item_idx, tpl), s_ids in zip(job_meta, encoded_states):
            budget = self.max_length - len(tpl.prefix_ids) - len(tpl.suffix_ids)
            if len(s_ids) > budget:
                half = max(64, budget // 2)
                s_ids = s_ids[:half] + s_ids[-(budget - half) :]
            ids = tpl.prefix_ids + s_ids + tpl.suffix_ids
            sub_jobs.append((item_idx, ids, tpl))

        self.total_items_scored += len(contexts)
        self.total_forward_chunks += len(sub_jobs)

        order = sorted(range(len(sub_jobs)), key=lambda idx: len(sub_jobs[idx][1]))
        cursor = 0
        n_total = len(order)

        with torch.inference_mode():
            while cursor < n_total:
                peek_len = len(sub_jobs[order[cursor]][1])
                if peek_len <= 1350:
                    step_bs = self.micro_batch_size  # 24
                elif peek_len <= 2500:
                    step_bs = max(4, self.micro_batch_size // 2)  # 12
                else:
                    step_bs = max(2, self.micro_batch_size // 4)  # 6

                sub_ord = order[cursor : min(n_total, cursor + step_bs)]
                s_max_len = max(len(sub_jobs[idx][1]) for idx in sub_ord)
                # Re-clamp if the tail item of `sub_ord` jumped into a higher length bracket
                if s_max_len > 2500 and len(sub_ord) > 6:
                    sub_ord = sub_ord[:6]
                    s_max_len = max(len(sub_jobs[idx][1]) for idx in sub_ord)
                elif s_max_len > 1450 and len(sub_ord) > 12:
                    sub_ord = sub_ord[:12]
                    s_max_len = max(len(sub_jobs[idx][1]) for idx in sub_ord)

                cursor += len(sub_ord)

                input_rows: list[list[int]] = []
                mask_rows: list[list[int]] = []
                marker_positions: list[list[int]] = []
                min_marker_pos = s_max_len

                for idx in sub_ord:
                    _, ids, tpl = sub_jobs[idx]
                    pad_n = s_max_len - len(ids)
                    padded = [self.pad_id] * pad_n + ids
                    mask = [0] * pad_n + [1] * len(ids)
                    # Search ONLY inside the suffix span for `<decision>` markers (`O(suffix)` instead of `O(seq_len)`)!
                    suf_start = s_max_len - len(tpl.suffix_ids)
                    pos = [i for i in range(suf_start, s_max_len) if padded[i] == self.marker_id]
                    if len(pos) != len(tpl.fields):
                        raise RuntimeError(f"Expected {len(tpl.fields)} {DECISION_TOKEN!r} markers, got {len(pos)}")
                    if pos[0] - 1 < min_marker_pos:
                        min_marker_pos = pos[0] - 1
                    input_rows.append(padded)
                    mask_rows.append(mask)
                    marker_positions.append(pos)

                tail_keep = s_max_len - min_marker_pos
                tail_offset = s_max_len - tail_keep

                input_ids = torch.tensor(input_rows, dtype=torch.long, device=self.target_device)
                attn_mask = torch.tensor(mask_rows, dtype=torch.long, device=self.target_device)
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                    logits_to_keep=tail_keep,
                ).logits

                for bi, idx in enumerate(sub_ord):
                    item_idx, _, tpl = sub_jobs[idx]
                    pos = marker_positions[bi]
                    item_dict = merged_results[item_idx]
                    for fname, mpos in zip(tpl.fields, pos):
                        rel_idx = (mpos - 1) - tail_offset
                        step_logits = logits[bi, rel_idx]
                        cand_tids = [self.symbol_to_tid[sym] for sym in tpl.symbols[fname]]
                        cand_logits = step_logits[cand_tids].float()
                        raw_probs = torch.softmax(cand_logits, dim=-1).cpu().tolist()
                        best, conf, cal_probs = calibrate_decision_probs(
                            raw_probs, tpl.option_values[fname], self.temperature
                        )
                        item_dict[fname] = {
                            "decision": best,
                            "confidence": round(conf, 6),
                            "probabilities": {k: round(v, 6) for k, v in cal_probs.items()},
                        }

        return [{k: raw_dict[k] for k in key_ord} for key_ord, raw_dict in zip(item_key_orders, merged_results)]

    def score_stage_gated_two_chunk(
        self,
        stage: J2StageDefinition,
        contexts: Sequence[Mapping[str, Any]],
        branch_keys: Sequence[str | None] | None,
        chunk1_pass_predicate: Any,
    ) -> list[dict[str, dict[str, Any]]]:
        """Run Chunk 1 (`16` blind heads) on ALL items, then run Chunk 2 (`<=16` conditioned heads)
        ONLY on items that pass `chunk1_pass_predicate(idx, chunk1_dict)`!
        """
        if not contexts:
            return []
        chunk1_outs = self.score_stage_batch(
            stage, contexts, branch_keys=branch_keys, blind_only=True
        )
        cond_rubric = stage.resolve_rubric(conditioned_only=True)
        if not cond_rubric:
            return chunk1_outs

        pass_indices = [i for i, c1 in enumerate(chunk1_outs) if chunk1_pass_predicate(i, c1)]
        if not pass_indices:
            return chunk1_outs

        sub_ctxs = [contexts[i] for i in pass_indices]
        sub_bkeys = [branch_keys[i] for i in pass_indices] if branch_keys is not None else None
        chunk2_outs = self.score_stage_batch(
            stage, sub_ctxs, branch_keys=sub_bkeys, conditioned_only=True
        )
        for idx, c2 in zip(pass_indices, chunk2_outs):
            chunk1_outs[idx].update(c2)
        return chunk1_outs


# ===========================================================================
# 4. Scoring & Hard-Gate Evaluation across All Uncollapsed Heads
# ===========================================================================

def _canon_key(val: str) -> str:
    return val.strip().replace("-", "_").replace(" ", "_")


def evaluate_query_judgments(
    query: str,
    judge_out: Mapping[str, Mapping[str, Any]],
    constraints: Mapping[str, Any],
    meta_terms: Sequence[str] = (),
    min_gate_prob: float = 0.50,
) -> dict[str, Any]:
    p_auth = float(judge_out["assistant_authenticity"]["probabilities"].get("Authentic", 0.0))
    p_clar = float(judge_out["standalone_clarity"]["probabilities"].get("Pass", 0.0))
    p_rc = float(judge_out["reading_comprehension"]["probabilities"].get("Pass", 0.0))
    p_lang = float(judge_out["language_match"]["probabilities"].get("Pass", 0.0))
    p_meta = float(judge_out["meta_leak"]["probabilities"].get("Pass", 0.0))
    p_succ = float(judge_out["success"]["probabilities"].get("yes", 0.0))
    p_exp_yes = float(judge_out["has_explicit_answer"]["probabilities"].get("Yes", 0.0))
    p_fp_yes = float(judge_out["has_false_premise"]["probabilities"].get("Yes", 0.0))

    obs_ground = judge_out["grounding_outcome"]["decision"]
    if obs_ground == "positive":
        premise_ok = p_fp_yes < 0.55
    elif obs_ground == "absurd":
        premise_ok = p_fp_yes >= 0.40
    else:
        premise_ok = p_fp_yes < 0.65

    q_low = query.lower()
    has_lex_meta = any(t.lower() in q_low for t in meta_terms if str(t).upper() != "JSON")

    failed_gates: list[str] = []
    if p_auth < min_gate_prob:
        failed_gates.append("assistant_authenticity")
    if p_clar < min_gate_prob:
        failed_gates.append("standalone_clarity")
    if p_rc < min_gate_prob:
        failed_gates.append("reading_comprehension")
    if p_lang < min_gate_prob:
        failed_gates.append("language_match")
    if p_meta < min_gate_prob or has_lex_meta:
        failed_gates.append("meta_leak")
    if p_succ < min_gate_prob:
        failed_gates.append("success")
    if not premise_ok:
        failed_gates.append("premise_consistency")

    hard_pass = len(failed_gates) == 0
    gate_geom = (max(1e-6, p_auth * p_clar * p_rc * p_lang * p_meta * p_succ)) ** (1.0 / 6.0)

    observed_8: dict[str, str] = {}
    axis_probs: dict[str, float] = {}
    for ax in LIMA_QUERY_CHOICE_AXES:
        obs = str(judge_out[ax]["decision"])
        observed_8[ax] = obs
        ctx_var = HEAD_TO_CONTEXT_VAR[ax]
        raw_tgt = str(constraints.get(ctx_var, obs))
        tgt = raw_tgt if ax in ("cognitive_process", "knowledge_dimension") else _canon_key(raw_tgt)
        axis_probs[ax] = float(judge_out[ax]["probabilities"].get(tgt, 0.0))

    cond_bonus = 0.0
    if "bloom_cell_match" in judge_out:
        p_bcm = float(judge_out["bloom_cell_match"]["probabilities"].get("Pass", 0.0))
        p_cm = float(judge_out["complexity_match"]["probabilities"].get("Pass", 0.0))
        p_pm = float(judge_out["profile_match"]["probabilities"].get("Pass", 0.0))
        cond_bonus = (p_bcm + p_cm + p_pm) / 3.0

    dense_score = gate_geom * (0.75 * (sum(axis_probs.values()) / len(LIMA_QUERY_CHOICE_AXES)) + 0.25 * cond_bonus)
    return {
        "hard_pass": hard_pass,
        "failed_gates": failed_gates,
        "gate_geom": round(gate_geom, 5),
        "dense_score": round(dense_score, 5),
        "observed_query_classes": observed_8,
        "p_explicit_answer": round(p_exp_yes, 5),
        "p_false_premise": round(p_fp_yes, 5),
    }


def evaluate_answer_judgments(
    judge_out: Mapping[str, Mapping[str, Any]],
    constraints: Mapping[str, Any],
    hard_gate_threshold: float = 0.50,
    min_q_score: float = 0.64,
) -> dict[str, Any]:
    weighted_sum = 0.0
    failed_hard: list[str] = []
    failed_soft: list[str] = []
    g_probs: dict[str, float] = {}

    for g_key, (weight, is_hard) in G_RUBRIC_WEIGHTS.items():
        p_yes = float(judge_out[g_key]["probabilities"].get("yes", 0.0))
        g_probs[g_key] = round(p_yes, 5)
        weighted_sum += weight * p_yes
        if p_yes < hard_gate_threshold:
            if is_hard:
                failed_hard.append(g_key[:2])
            else:
                failed_soft.append(g_key[:2])

    p_nat = float(judge_out["natural_standalone_delivery"]["probabilities"].get("Pass", 0.0))
    p_flu = float(judge_out["language_fluency"]["probabilities"].get("Pass", 0.0))
    p_meta = float(judge_out["meta_leak"]["probabilities"].get("Pass", 0.0))
    p_succ = float(judge_out["success"]["probabilities"].get("yes", 0.0))
    p_faith = float(judge_out["factual_faithfulness"]["probabilities"].get("Pass", 0.0))

    if p_nat < hard_gate_threshold:
        failed_hard.append("natural_delivery")
    if p_flu < hard_gate_threshold:
        failed_hard.append("language_fluency")
    if p_meta < hard_gate_threshold:
        failed_hard.append("meta_leak")
    if p_succ < hard_gate_threshold:
        failed_hard.append("success")

    q_score = weighted_sum / TOTAL_G_WEIGHT
    if q_score < min_q_score:
        failed_hard.append(f"q_score<{min_q_score:.2f}")

    observed_ans: dict[str, str] = {
        ax: str(judge_out[ax]["decision"]) for ax in LIMA_ANSWER_CHOICE_AXES
    }
    hard_pass = len(failed_hard) == 0
    return {
        "hard_pass": hard_pass,
        "failed_hard_gates": failed_hard,
        "failed_soft_gates": failed_soft,
        "q_score": round(q_score, 5),
        "q_gated_score": round(q_score if hard_pass else 0.0, 5),
        "g_probs": g_probs,
        "p_factual_faithfulness": round(p_faith, 5),
        "p_natural_delivery": round(p_nat, 5),
        "p_language_fluency": round(p_flu, 5),
        "grounding_resolution": str(judge_out["grounding_resolution"]["decision"]),
        "observed_answer_classes": observed_ans,
    }


# ===========================================================================
# 5. Empirical `GAIR/lima` Profiler (`profile-lima`)
# ===========================================================================

def profile_lima_dataset(
    judge: ChunkedDecisionJudge,
    query_stage: J2StageDefinition,
    answer_stage: J2StageDefinition,
    priors_out: Path = DEFAULT_PRIORS_JSON,
    labeled_parquet_out: Path = BASE_DIR / "lima_j2_labeled.parquet",
    single_turn_only: bool = True,
    target_language: str = "English",
    batch_size: int = 256,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        ds = datasets.load_dataset("GAIR/lima", split="train", download_mode="reuse_dataset_if_exists")
    except Exception:
        ds = datasets.load_dataset("GAIR/lima", split="train")

    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(ds):
        convs = r["conversations"]
        if len(convs) < 2:
            continue
        if single_turn_only and len(convs) != 2:
            continue
        rows.append(
            {
                "lima_idx": idx,
                "source": str(r.get("source", "unknown")),
                "query": str(convs[0]).strip(),
                "answer": str(convs[1]).strip(),
            }
        )

    n_rows = len(rows)
    q_blind = query_stage.resolve_rubric(blind_only=True)
    a_blind = answer_stage.resolve_rubric(blind_only=True)

    all_q_judgments: list[dict[str, dict[str, Any]]] = []
    for start in range(0, n_rows, batch_size):
        chunk = rows[start : start + batch_size]
        ctxs = [
            {
                "source_text": "NONE (standalone assistant prompt)",
                "target_language": target_language,
                "query": r["query"],
            }
            for r in chunk
        ]
        all_q_judgments.extend(judge.score_stage_batch(query_stage, ctxs, blind_only=True))

    all_a_judgments: list[dict[str, dict[str, Any]]] = []
    for start in range(0, n_rows, batch_size):
        chunk = rows[start : start + batch_size]
        ctxs = [
            {
                "source_text": "NONE (standalone assistant reply)",
                "target_language": target_language,
                "query": r["query"],
                "answer": r["answer"],
            }
            for r in chunk
        ]
        all_a_judgments.extend(judge.score_stage_batch(answer_stage, ctxs, blind_only=True))

    axis_options: dict[str, list[str]] = {}
    for ax in LIMA_QUERY_CHOICE_AXES:
        axis_options[ax] = [str(k) for k in q_blind[ax]["criteria"].keys()]
    for ax in LIMA_ANSWER_CHOICE_AXES:
        axis_options[ax] = [str(k) for k in a_blind[ax]["criteria"].keys()]

    argmax_counts: dict[str, Counter[str]] = {ax: Counter() for ax in ALL_LIMA_AXES}
    soft_sums: dict[str, dict[str, float]] = {
        ax: {opt: 0.0 for opt in axis_options[ax]} for ax in ALL_LIMA_AXES
    }

    labeled_records: list[dict[str, Any]] = []
    exemplar_cells: list[dict[str, str]] = []
    lima_q_scores: list[float] = []
    lima_hard_passes = 0
    lima_q_gate_passes = 0

    for r, qj, aj in zip(rows, all_q_judgments, all_a_judgments):
        cell: dict[str, str] = {}
        rec: dict[str, Any] = {
            "lima_idx": r["lima_idx"],
            "source": r["source"],
            "query": r["query"],
            "answer": r["answer"],
            "query_words": len(r["query"].split()),
            "answer_chars": len(r["answer"]),
            "answer_words": len(r["answer"].split()),
        }
        for ax in LIMA_QUERY_CHOICE_AXES:
            dec = str(qj[ax]["decision"])
            cell[ax] = dec
            rec[ax] = dec
            argmax_counts[ax][dec] += 1
            for opt, pval in qj[ax]["probabilities"].items():
                soft_sums[ax][opt] += float(pval)

        for ax in LIMA_ANSWER_CHOICE_AXES:
            dec = str(aj[ax]["decision"])
            cell[ax] = dec
            rec[ax] = dec
            argmax_counts[ax][dec] += 1
            for opt, pval in aj[ax]["probabilities"].items():
                soft_sums[ax][opt] += float(pval)

        q_sum = evaluate_query_judgments(r["query"], qj, {}, min_gate_prob=0.50)
        a_sum = evaluate_answer_judgments(aj, {}, hard_gate_threshold=0.50, min_q_score=0.0)
        rec["query_hard_pass"] = q_sum["hard_pass"]
        rec["q_score"] = a_sum["q_score"]
        rec["g_hard_pass"] = len([x for x in a_sum["failed_hard_gates"] if x.startswith("G")]) == 0
        for gk, gp in a_sum["g_probs"].items():
            rec[gk] = gp

        if q_sum["hard_pass"]:
            lima_q_gate_passes += 1
        if rec["g_hard_pass"]:
            lima_hard_passes += 1
        lima_q_scores.append(a_sum["q_score"])
        exemplar_cells.append(cell)
        labeled_records.append(rec)

    labeled_parquet_out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(labeled_records), labeled_parquet_out, compression="zstd")

    cell_counter: Counter[tuple[str, ...]] = Counter(
        tuple(c[ax] for ax in ALL_LIMA_AXES) for c in exemplar_cells
    )
    joint_cells_payload = [
        {
            "cell": {ax: tup[i] for i, ax in enumerate(ALL_LIMA_AXES)},
            "count": int(cnt),
            "weight": cnt / n_rows,
        }
        for tup, cnt in sorted(cell_counter.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    empirical_marginals = {
        ax: {opt: argmax_counts[ax][opt] / n_rows for opt in axis_options[ax]}
        for ax in ALL_LIMA_AXES
    }
    soft_marginals = {
        ax: {opt: round(soft_sums[ax][opt] / n_rows, 6) for opt in axis_options[ax]}
        for ax in ALL_LIMA_AXES
    }

    priors_payload = {
        "schema_version": 1,
        "source_dataset": "GAIR/lima",
        "split": "train",
        "single_turn_only": single_turn_only,
        "n_reference_rows": n_rows,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "judge_model": str(judge.checkpoint_dir),
        "temperature": judge.temperature,
        "query_total_heads": len(query_stage.rubric),
        "answer_total_heads": len(answer_stage.rubric),
        "lima_baseline_quality": {
            "mean_g1_g8_score": round(float(np.mean(lima_q_scores)), 5),
            "median_g1_g8_score": round(float(np.median(lima_q_scores)), 5),
            "g1_g4_g8_hard_pass_rate": round(lima_hard_passes / n_rows, 5),
            "query_all_gates_pass_rate": round(lima_q_gate_passes / n_rows, 5),
        },
        "axis_options": axis_options,
        "empirical_counts": {
            ax: {opt: int(argmax_counts[ax][opt]) for opt in axis_options[ax]}
            for ax in ALL_LIMA_AXES
        },
        "empirical_marginals": empirical_marginals,
        "soft_marginals": soft_marginals,
        "n_unique_joint_cells": len(joint_cells_payload),
        "joint_cells": joint_cells_payload,
    }
    priors_out.parent.mkdir(parents=True, exist_ok=True)
    priors_out.write_text(json.dumps(priors_payload, indent=2), encoding="utf-8")
    return priors_payload


# ===========================================================================
# 6. MILP Quota Allocator & Realized-Distribution Subset Selector (`< 0.1%` Deviation)
# ===========================================================================

def hamilton_quotas(probs: Mapping[str, float], n: int) -> dict[str, int]:
    keys = list(probs.keys())
    raw = np.array([max(0.0, float(probs[k])) for k in keys], dtype=np.float64)
    raw /= raw.sum()
    exact = n * raw
    floors = np.floor(exact).astype(int)
    rem = n - int(floors.sum())
    if rem > 0:
        frac = exact - floors
        top_idx = np.argsort(-frac, kind="stable")[:rem]
        floors[top_idx] += 1
    return {k: int(floors[i]) for i, k in enumerate(keys)}


def allocate_joint_lima_schedule(
    priors: Mapping[str, Any],
    n_target: int,
    seed: int = 42,
) -> tuple[list[dict[str, str]], dict[str, dict[str, int]]]:
    rng = np.random.default_rng(seed)
    axis_options: dict[str, list[str]] = priors["axis_options"]
    emp_marginals: dict[str, dict[str, float]] = priors["empirical_marginals"]
    joint_cells: list[dict[str, Any]] = priors["joint_cells"]

    target_quotas: dict[str, dict[str, int]] = {
        ax: hamilton_quotas(emp_marginals[ax], n_target) for ax in ALL_LIMA_AXES
    }

    u_count = len(joint_cells)
    weights = np.array([float(c["weight"]) for c in joint_cells], dtype=np.float64)
    weights /= weights.sum()
    exact_u = n_target * weights
    base_counts = np.floor(exact_u).astype(int)
    rem_total = n_target - int(base_counts.sum())

    if rem_total > 0:
        frac = exact_u - base_counts
        marg_pairs: list[tuple[str, str]] = [
            (ax, opt) for ax in ALL_LIMA_AXES for opt in axis_options[ax]
        ]
        n_m = len(marg_pairs)
        n_vars = u_count + 2 * n_m
        c_obj = np.zeros(n_vars, dtype=np.float64)
        c_obj[:u_count] = -(frac + rng.uniform(0.0, 1e-6, size=u_count))
        c_obj[u_count:] = 1000.0

        rows_a: list[np.ndarray] = []
        lb_list: list[float] = []
        ub_list: list[float] = []

        row_sum = np.zeros(n_vars, dtype=np.float64)
        row_sum[:u_count] = 1.0
        rows_a.append(row_sum)
        lb_list.append(float(rem_total))
        ub_list.append(float(rem_total))

        for mi, (ax, opt) in enumerate(marg_pairs):
            row_m = np.zeros(n_vars, dtype=np.float64)
            base_m = 0
            for ui, jc in enumerate(joint_cells):
                if jc["cell"][ax] == opt:
                    row_m[ui] = 1.0
                    base_m += int(base_counts[ui])
            row_m[u_count + mi] = 1.0
            row_m[u_count + n_m + mi] = -1.0
            rhs = float(target_quotas[ax][opt] - base_m)
            rows_a.append(row_m)
            lb_list.append(rhs)
            ub_list.append(rhs)

        A_mat = np.vstack(rows_a)
        integrality = np.zeros(n_vars, dtype=int)
        integrality[:u_count] = 1
        ub_vars = np.full(n_vars, np.inf, dtype=np.float64)
        ub_vars[:u_count] = (frac > 1e-12).astype(np.float64)
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb=np.zeros(n_vars, dtype=np.float64), ub=ub_vars),
            constraints=LinearConstraint(A_mat, lb_list, ub_list),
        )
        if res.success and res.x is not None:
            final_counts = base_counts + np.rint(res.x[:u_count]).astype(int)
        else:
            final_counts = base_counts.copy()
            final_counts[np.argsort(-frac)[:rem_total]] += 1
    else:
        final_counts = base_counts

    schedule: list[dict[str, str]] = []
    for jc, cnt in zip(joint_cells, final_counts):
        for _ in range(int(cnt)):
            schedule.append(dict(jc["cell"]))
    rng.shuffle(schedule)
    return schedule, target_quotas


def select_quota_subset_generic_milp(
    pool: Sequence[dict[str, Any]],
    axes_to_match: Sequence[str],
    target_quotas: Mapping[str, Mapping[str, int]],
    axis_options: Mapping[str, Sequence[str]],
    n_select: int,
    class_field: str = "realized_classes",
    score_fn: Any = None,
) -> tuple[list[int], dict[str, dict[str, int]], float]:
    """Generic MILP subset selector used both for Phase-1 Query Funnel (`8` axes) and Final Dataset (`10` axes)."""
    m_pool = len(pool)
    by_seed: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(pool):
        by_seed[str(item["seed_id"])].append(i)

    if m_pool < n_select or len(by_seed) < n_select:
        # Pick best candidate per unique seed so far and compute exact bucket deficits for next wave
        best_per_seed: list[int] = []
        for idxs in by_seed.values():
            best_i = max(idxs, key=lambda idx: float(score_fn(pool[idx])) if score_fn is not None else 1.0)
            best_per_seed.append(best_i)
        cur: dict[str, Counter[str]] = {ax: Counter() for ax in axes_to_match}
        for i in best_per_seed:
            obs = pool[i][class_field]
            for ax in axes_to_match:
                cur[ax][obs[ax]] += 1
        deficits = {
            ax: {opt: max(0, target_quotas[ax][opt] - cur[ax][opt]) for opt in axis_options[ax]}
            for ax in axes_to_match
        }
        return best_per_seed, deficits, 1.0

    marg_pairs: list[tuple[str, str]] = [
        (ax, opt) for ax in axes_to_match for opt in axis_options[ax]
    ]
    n_m = len(marg_pairs)
    n_vars = m_pool + 2 * n_m
    c_obj = np.zeros(n_vars, dtype=np.float64)
    for i, item in enumerate(pool):
        c_obj[i] = -(float(score_fn(item)) if score_fn is not None else 1.0)
    c_obj[m_pool:] = 500.0

    rows_a: list[np.ndarray] = []
    lb_list: list[float] = []
    ub_list: list[float] = []

    row_tot = np.zeros(n_vars, dtype=np.float64)
    row_tot[:m_pool] = 1.0
    rows_a.append(row_tot)
    lb_list.append(float(n_select))
    ub_list.append(float(n_select))

    for mi, (ax, opt) in enumerate(marg_pairs):
        row_m = np.zeros(n_vars, dtype=np.float64)
        for i, item in enumerate(pool):
            if item[class_field][ax] == opt:
                row_m[i] = 1.0
        row_m[m_pool + mi] = 1.0
        row_m[m_pool + n_m + mi] = -1.0
        q_val = float(target_quotas[ax][opt])
        rows_a.append(row_m)
        lb_list.append(q_val)
        ub_list.append(q_val)

    for idxs in by_seed.values():
        if len(idxs) > 1:
            row_s = np.zeros(n_vars, dtype=np.float64)
            row_s[idxs] = 1.0
            rows_a.append(row_s)
            lb_list.append(0.0)
            ub_list.append(1.0)

    A_mat = np.vstack(rows_a)
    integrality = np.zeros(n_vars, dtype=int)
    integrality[:m_pool] = 1
    ub_vars = np.full(n_vars, np.inf, dtype=np.float64)
    ub_vars[:m_pool] = 1.0

    # Two-stage lexicographic MILP:
    #   Stage 1: Pure integer L1 slack minimization (0 float noise -> exact optimal slack S* in ~0.3s!)
    #   Stage 2: Maximize quality score subject to `sum(slack) <= round(S*) + 1e-4`
    c_slack = np.zeros(n_vars, dtype=np.float64)
    c_slack[m_pool:] = 1.0
    res_s1 = milp(
        c=c_slack,
        integrality=integrality,
        bounds=Bounds(lb=np.zeros(n_vars, dtype=np.float64), ub=ub_vars),
        constraints=LinearConstraint(A_mat, lb_list, ub_list),
        options={"time_limit": 15.0},
    )
    if res_s1.x is None:
        raise RuntimeError(f"MILP Stage-1 slack minimization failed: {res_s1.message}")

    opt_slack = float(np.rint(res_s1.x[m_pool:].sum()))
    row_slack_cap = np.zeros(n_vars, dtype=np.float64)
    row_slack_cap[m_pool:] = 1.0
    A_s2 = np.vstack([A_mat, row_slack_cap])
    lb_s2 = list(lb_list) + [0.0]
    ub_s2 = list(ub_list) + [opt_slack + 1e-4]

    c_qual = np.zeros(n_vars, dtype=np.float64)
    for i, item in enumerate(pool):
        c_qual[i] = -(float(score_fn(item)) if score_fn is not None else 1.0)
    c_qual[m_pool:] = 10.0

    res = milp(
        c=c_qual,
        integrality=integrality,
        bounds=Bounds(lb=np.zeros(n_vars, dtype=np.float64), ub=ub_vars),
        constraints=LinearConstraint(A_s2, lb_s2, ub_s2),
        options={"time_limit": 6.0, "mip_rel_gap": 1e-3},
    )
    best_x = res.x if res.x is not None else res_s1.x
    x_sol = np.rint(best_x[:m_pool]).astype(int)
    selected_indices = [i for i, v in enumerate(x_sol) if v == 1]

    realized_counts: dict[str, Counter[str]] = {ax: Counter() for ax in axes_to_match}
    for i in selected_indices:
        obs = pool[i][class_field]
        for ax in axes_to_match:
            realized_counts[ax][obs[ax]] += 1

    deficits: dict[str, dict[str, int]] = {}
    max_quota_dev = 0.0
    for ax in axes_to_match:
        deficits[ax] = {}
        for opt in axis_options[ax]:
            diff = int(target_quotas[ax][opt] - realized_counts[ax][opt])
            # Store signed diff (`>0` under-quota deficit, `<0` over-quota surplus) for joint swap targeting!
            deficits[ax][opt] = diff
            max_quota_dev = max(max_quota_dev, abs(diff) / float(n_select))

    return selected_indices, deficits, max_quota_dev


# ===========================================================================
# 7. High-Throughput CUDAGraph `vLLM` Engine + In-Place Telegraphic Steering
# ===========================================================================

def build_topic_seed_pool(min_seeds: int = 9000, seed: int = 42) -> list[dict[str, str]]:
    rng = np.random.default_rng(seed)
    seeds: list[dict[str, str]] = []
    try:
        ds = datasets.load_dataset(
            "HuggingFaceH4/no_robots",
            split="train",
            download_mode="reuse_dataset_if_exists",
        )
        indices = rng.permutation(len(ds))
        for idx in indices:
            r = ds[int(idx)]
            msgs = r.get("messages") or []
            cat = str(r.get("category") or "General")
            first_user = ""
            for m in msgs:
                if m.get("role") == "user" and m.get("content"):
                    first_user = str(m["content"]).strip()
                    break
            if len(first_user) >= 20:
                snippet = first_user[:420].replace("\n", " ").strip()
                seeds.append(
                    {
                        "seed_id": f"norobots_{int(idx)}",
                        "title": f"{cat} topic #{int(idx)}",
                        "paragraph": snippet,
                    }
                )
            if len(seeds) >= min_seeds:
                break
    except Exception:
        pass
    return seeds


def ensure_flash_attn_shim() -> None:
    shim_dir = Path("/tmp/cv6_no_ext_fa")
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim_file = shim_dir / "flash_attn.py"
    if not shim_file.exists():
        shim_file.write_text('raise ModuleNotFoundError("Disabled stale external flash_attn binary")\n', encoding="utf-8")
    cur_pp = os.environ.get("PYTHONPATH", "")
    for d in (str(shim_dir), str(BASE_DIR)):
        if d not in cur_pp.split(":"):
            cur_pp = f"{d}:{cur_pp}" if cur_pp else d
        if d not in sys.path:
            sys.path.insert(0, d)
    os.environ["PYTHONPATH"] = cur_pp
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"


def precompute_telegraphic_quartet_vectors(ckpt_dir: Path) -> None:
    idx_map = json.loads((ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in idx_map) else "model."
    by_layer: dict[int, torch.Tensor] = {}
    for L, n_idx, dose in TELEGRAPHIC_RECIPE:
        w_key = f"{prefix}layers.{L}.mlp.down_proj.weight"
        shard = idx_map[w_key]
        with safe_open(str(ckpt_dir / shard), framework="pt", device="cpu") as f:
            w = f.get_tensor(w_key).float()
            col = w[:, n_idx]
            unit_col = col / float(col.norm().item())
            vec = (dose * CALIBRATED_RESID_MEDIANS[L]) * unit_col
            by_layer[L] = by_layer.get(L, torch.zeros_like(vec)) + vec
    torch.save(by_layer, TELE_VEC_CACHE_PT)


def _resolve_vllm_layers(vllm_model: Any) -> Any:
    if hasattr(vllm_model, "language_model") and hasattr(vllm_model.language_model, "model"):
        return vllm_model.language_model.model.layers
    if hasattr(vllm_model, "model") and hasattr(vllm_model.model, "layers"):
        return vllm_model.model.layers
    raise RuntimeError(f"Cannot locate layers on {type(vllm_model)}")


def _vllm_rpc_install_tele_hooks(vllm_model: Any) -> str:
    """Install CUDAGraph-safe unconditional static-buffer addition hooks on layers 17, 19, 21."""
    layers = _resolve_vllm_layers(vllm_model)
    vecs: dict[int, torch.Tensor] = torch.load(str(TELE_VEC_CACHE_PT), map_location="cpu")
    for L in (17, 19, 21):
        mlp = layers[L].mlp
        p = next(mlp.parameters())
        mlp._tele_quartet_base = vecs[L].to(device=p.device, dtype=p.dtype)
        mlp._tele_active = torch.zeros_like(mlp._tele_quartet_base)
        if not getattr(mlp, "_tele_hook_installed", False):
            def _unconditional_add_hook(mod: Any, _inp: Any, out: Any) -> Any:
                if isinstance(out, tuple):
                    return (out[0] + mod._tele_active,) + out[1:]
                return out + mod._tele_active

            mlp.register_forward_hook(_unconditional_add_hook)
            mlp._tele_hook_installed = True
    return "installed"


def _vllm_rpc_sync_scale(vllm_model: Any) -> str:
    cfg = json.loads(TELE_SCALE_STATE_JSON.read_text(encoding="utf-8"))
    scale = float(cfg.get("scale", 0.0))
    layers = _resolve_vllm_layers(vllm_model)
    for L in (17, 19, 21):
        mlp = layers[L].mlp
        if abs(scale) < 1e-9:
            mlp._tele_active.zero_()
        else:
            mlp._tele_active.copy_(mlp._tele_quartet_base * scale)
    return f"scale={scale:.4f}"


def set_vllm_telegraphic_scale(llm: Any, scale: float, reset_cache: bool = True) -> None:
    if reset_cache and hasattr(llm, "reset_prefix_cache"):
        llm.reset_prefix_cache()
    TELE_SCALE_STATE_JSON.write_text(json.dumps({"scale": float(scale)}), encoding="utf-8")
    llm.apply_model(_vllm_rpc_sync_scale)


def articles_copulas_rate(text: str) -> float:
    words = re.findall(r"[A-Za-z']+", text.lower())
    if not words:
        return 0.0
    return sum(1 for w in words if w in ARTICLES_COPULAS) / len(words)


def clean_telegraphic_think(raw_cot: str) -> tuple[str, bool]:
    raw_cot = _clean_utf8_str(raw_cot)
    closed = "</think>" in raw_cot
    s = raw_cot[: raw_cot.rfind("</think>")].strip() if closed else raw_cot.strip()
    s = re.sub(r"^\s*<think>\s*", "", s).strip()
    if not closed and len(s) > 80:
        last_punct = max(s.rfind("."), s.rfind("\n"), s.rfind("!"), s.rfind("?"))
        if last_punct > len(s) // 2:
            s = s[: last_punct + 1].strip()
    return s, closed


def start_vllm_engine(
    model_id: str = "Qwen/Qwen3.5-4B",
    gpu_memory_utilization: float = 0.84,
    max_model_len: int = 5120,
    install_telegraphic_hooks: bool = True,
) -> Any:
    """Launch high-throughput compiled/CUDAGraph `vLLM` (`max_num_seqs=256`, `enable_prefix_caching=True`)."""
    ensure_flash_attn_shim()
    from vllm import LLM

    try:
        ckpt_path = Path(snapshot_download(model_id, local_files_only=True))
    except Exception:
        ckpt_path = Path(snapshot_download(model_id))

    if install_telegraphic_hooks:
        precompute_telegraphic_quartet_vectors(ckpt_path)

    llm = LLM(
        model=str(ckpt_path),
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=256,
        max_num_batched_tokens=16384,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        language_model_only=True,
    )
    if install_telegraphic_hooks:
        llm.apply_model(_vllm_rpc_install_tele_hooks)
        set_vllm_telegraphic_scale(llm, 0.0, reset_cache=False)
    return llm


def shutdown_vllm_engine(llm: Any) -> None:
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    try:
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

        cleanup_dist_env_and_memory()
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()
    for _ in range(20):
        free_b, _ = torch.cuda.mem_get_info()
        if free_b > 16 * (1024**3):
            break
        time.sleep(0.25)


# ===========================================================================
# 8. High-Throughput Decoupled Funnel Synthesis (`cot_quartet_s0.40_uncomp_ans`)
# ===========================================================================

def cell_to_template_context(
    cell: Mapping[str, str],
    seed_obj: Mapping[str, str],
    target_language_name: str = "English",
    query_text: str | None = None,
    answer_text: str | None = None,
) -> dict[str, Any]:
    constraints_obj = {HEAD_TO_CONTEXT_VAR[ax]: val for ax, val in cell.items()}
    constraints_obj["target_language"] = target_language_name
    ctx: dict[str, Any] = {
        "seed_title": seed_obj["title"],
        "seed_paragraph": seed_obj["paragraph"],
        "source_text": "NONE (standalone assistant prompt)",
        "target_language_name": target_language_name,
        "target_language": target_language_name,
        "constraints_json": json.dumps(constraints_obj, ensure_ascii=False),
        **constraints_obj,
    }
    if query_text is not None:
        ctx["query"] = query_text
    if answer_text is not None:
        ctx["answer"] = answer_text
    return ctx


def build_deficit_replacement_cells(
    deficits: Mapping[str, Mapping[str, int]],
    priors: Mapping[str, Any],
    oversample_factor: int = 3,
    min_wave_slots: int = 32,
    seed: int = 101,
) -> list[dict[str, str]]:
    rng = np.random.default_rng(seed)
    joint_cells = priors["joint_cells"]
    rem_def: dict[tuple[str, str], int] = {
        (ax, opt): int(cnt) * oversample_factor
        for ax, dmap in deficits.items()
        for opt, cnt in dmap.items()
        if cnt > 0
    }
    over_surplus: set[tuple[str, str]] = {
        (ax, opt)
        for ax, dmap in deficits.items()
        for opt, cnt in dmap.items()
        if cnt < 0
    }
    chosen: list[dict[str, str]] = []
    while any(v > 0 for v in rem_def.values()) and len(chosen) < 600:
        best_score = -1e9
        best_cell: dict[str, str] | None = None
        for jc in joint_cells:
            c = jc["cell"]
            hits = sum(1 for (ax, opt), rem in rem_def.items() if rem > 0 and c[ax] == opt)
            if hits > 0:
                pen = sum(0.85 for (ax, opt) in over_surplus if c.get(ax) == opt)
                score = (hits * 2.0) - pen + 0.05 * float(jc["weight"]) + rng.uniform(0.0, 0.03)
                if score > best_score:
                    best_score = score
                    best_cell = c
        if best_cell is None:
            break
        chosen.append(dict(best_cell))
        for ax, val in best_cell.items():
            key = (ax, val)
            if rem_def.get(key, 0) > 0:
                rem_def[key] -= 1

    # Pad up to `min_wave_slots` using deficit-hitting cells (not random non-deficit cells!)
    pos_keys = {(ax, opt) for ax, dmap in deficits.items() for opt, cnt in dmap.items() if cnt > 0}
    def_jcs = [jc for jc in joint_cells if any((ax, jc["cell"].get(ax)) in pos_keys for ax in deficits)] or joint_cells
    while len(chosen) < min_wave_slots:
        jc = def_jcs[int(rng.integers(0, len(def_jcs)))]
        chosen.append(dict(jc["cell"]))
    return chosen


def run_lima_synthesis(
    priors_path: Path,
    n_target: int,
    output_jsonl: Path,
    output_parquet: Path,
    report_json: Path,
    gen_model: str = "Qwen/Qwen3.5-4B",
    judge_model: str = "internlm/Intern-Decision-4B",
    n_query_rollouts: int = 4,
    max_queries_per_slot: int = 2,
    n_think_rollouts: int = 1,
    n_answer_rollouts: int = 2,
    telegraphic_cot_scale: float = 0.40,
    oversample_initial: float = 1.32,
    max_waves: int = 4,
    max_deviation_tol: float = 0.001,
    min_q_score: float = 0.64,
    seed: int = 42,
) -> dict[str, Any]:
    from vllm import SamplingParams

    t_start = time.perf_counter()
    priors = json.loads(priors_path.read_text(encoding="utf-8"))
    axis_options: dict[str, list[str]] = priors["axis_options"]
    emp_marginals: dict[str, dict[str, float]] = priors["empirical_marginals"]

    query_stage = J2StageDefinition.load(STAGES_DIR / "query.md.j2")
    answer_stage = J2StageDefinition.load(STAGES_DIR / "answer.md.j2")
    py_filters = DeterministicFilterSuite(query_stage, answer_stage)
    use_tele_cot = telegraphic_cot_scale is not None and telegraphic_cot_scale > 0.0

    base_schedule, target_quotas = allocate_joint_lima_schedule(priors, n_target=n_target, seed=seed)
    theoretical_max_dev = max(
        abs(target_quotas[ax][opt] / n_target - emp_marginals[ax][opt])
        for ax in ALL_LIMA_AXES
        for opt in axis_options[ax]
    )
    print(
        f"[synthesize] Target N={n_target} | Regime: cot_quartet_s{telegraphic_cot_scale:.2f}_uncomp_ans | "
        f"Local templates: `{STAGES_DIR}` (query=20 [16+4], answer=19 [16+3]) | "
        f"Theoretical quota floor = {theoretical_max_dev * 100:.4f}%",
        flush=True,
    )

    seed_pool = build_topic_seed_pool(min_seeds=max(9000, n_target * 9), seed=seed)
    seed_cursor = 0
    stats_counters: Counter[str] = Counter()

    def _load_judge() -> ChunkedDecisionJudge:
        return ChunkedDecisionJudge(
            model_id_or_path=judge_model, device="cuda", init_on_cpu=False, micro_batch_size=16
        )

    def _free_judge(j_obj: ChunkedDecisionJudge | None) -> None:
        if j_obj is not None:
            stats_counters["judge_forward_chunks"] += int(j_obj.total_forward_chunks)
            stats_counters["judge_items_scored"] += int(j_obj.total_items_scored)
            j_obj.offload_to_cpu()
            del j_obj
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    phase1_ckpt_path = output_jsonl.with_suffix(".phase1_pool.json")
    phase2_ckpt_path = output_jsonl.with_suffix(".phase2_pool.json")
    seed_by_id: dict[str, dict[str, str]] = {s["seed_id"]: s for s in seed_pool}

    # =========================================================================
    # PHASE 1: High-Speed Query Funnel (Short ~40t queries -> Judge -> MILP Quota Balance)
    #   Generates `~1.45 * n_query_pool_target` slots in Wave 1 so Phase 1 completes
    #   in ONE single vLLM launch, keeping host RAM completely free during vLLM init!
    # =========================================================================
    n_query_pool_target = max(n_target + 16, int(round(oversample_initial * n_target)))
    _, q_pool_quotas = allocate_joint_lima_schedule(
        priors, n_target=n_query_pool_target, seed=seed + 3
    )
    q_wave1_slots = max(n_query_pool_target + 64, int(round(n_query_pool_target * 1.45)))
    q_wave1_schedule, _ = allocate_joint_lima_schedule(
        priors, n_target=q_wave1_slots, seed=seed + 5
    )
    q_pending_cells: list[dict[str, str]] = list(q_wave1_schedule)
    verified_query_pool: list[dict[str, Any]] = []
    seen_global_queries: set[str] = set()

    if phase1_ckpt_path.exists():
        verified_query_pool = json.loads(phase1_ckpt_path.read_text(encoding="utf-8"))
        for x in verified_query_pool:
            seen_global_queries.add(re.sub(r"\s+", " ", str(x["query"]).lower()).strip())
        seed_cursor = len(verified_query_pool) + 500
        print(
            f"[Phase 1 Checkpoint] Reloaded {len(verified_query_pool)} verified hard-pass queries from `{phase1_ckpt_path}`",
            flush=True,
        )

    n_unique_q_seeds = len({str(x["seed_id"]) for x in verified_query_pool})
    run_phase1_waves = n_unique_q_seeds < n_query_pool_target

    for q_wave in range(1, 4 if run_phase1_waves else 1):
        qt0 = time.perf_counter()
        print(
            f"\n[Phase 1 Query Funnel — Wave {q_wave}] Generating {len(q_pending_cells)} slots x n={n_query_rollouts}...",
            flush=True,
        )
        llm_q = start_vllm_engine(
            model_id=gen_model, max_model_len=2048, install_telegraphic_hooks=False
        )

        slot_ctxs: list[tuple[dict[str, str], dict[str, str], dict[str, Any]]] = []
        q_prompts: list[str] = []
        q_sps: list[SamplingParams] = []
        for si, cell in enumerate(q_pending_cells):
            seed_obj = seed_pool[seed_cursor % len(seed_pool)]
            seed_cursor += 1
            ctx = cell_to_template_context(cell, seed_obj)
            slot_ctxs.append((cell, seed_obj, ctx))
            q_prompts.append(query_stage.render_prompt(ctx))
            q_sps.append(
                SamplingParams(
                    n=n_query_rollouts,
                    max_tokens=int(query_stage.meta.get("max_completion_tokens", 320)),
                    temperature=1.0,
                    top_p=1.00,
                    top_k=20,
                    min_p=0.0,
                    presence_penalty=2.0,
                    repetition_penalty=1.0,
                    stop=['"\n}', '"\r\n}'],
                    include_stop_str_in_output=True,
                    seed=seed + q_wave * 10000 + si,
                )
            )

        q_outs = llm_q.generate(q_prompts, sampling_params=q_sps, use_tqdm=False)
        raw_q_batches = [[s.text for s in o.outputs] for o in q_outs]
        del q_outs
        shutdown_vllm_engine(llm_q)
        llm_q = None

        py_valid_q: list[dict[str, Any]] = []
        for (cell, seed_obj, ctx), r_texts in zip(slot_ctxs, raw_q_batches):
            kept = 0
            for rt in r_texts:
                stats_counters["raw_query_rollouts"] += 1
                pq_str = parse_prefilled_json_string(rt, field_name="query")
                if not pq_str:
                    stats_counters["query_json_parse_fail"] += 1
                    continue
                norm_q = re.sub(r"\s+", " ", pq_str.lower()).strip()
                if norm_q in seen_global_queries:
                    continue
                ok_py, reason = py_filters.check_query(pq_str, ctx, grounded_src=False)
                if not ok_py:
                    stats_counters[f"query_py_reject:{reason}"] += 1
                    continue
                seen_global_queries.add(norm_q)
                q_ctx = dict(ctx)
                q_ctx["query"] = pq_str
                py_valid_q.append(
                    {
                        "seed_id": seed_obj["seed_id"],
                        "target_cell": cell,
                        "ctx": q_ctx,
                        "query": pq_str,
                    }
                )
                kept += 1
                if kept >= max_queries_per_slot:
                    break

        judge = _load_judge()
        q_ctxs = [x["ctx"] for x in py_valid_q]
        q_bkeys = [str(x["ctx"]["query_result_label"]) for x in py_valid_q]
        meta_terms_q = query_stage.meta.get("meta_terms") or []

        def _q_c1_pass(idx: int, c1_dict: Mapping[str, Any]) -> bool:
            ev = evaluate_query_judgments(py_valid_q[idx]["query"], c1_dict, py_valid_q[idx]["ctx"], meta_terms_q, 0.50)
            return bool(ev["hard_pass"])

        q_judged = judge.score_stage_gated_two_chunk(query_stage, q_ctxs, q_bkeys, _q_c1_pass)
        added_q = 0
        for item_q, j_out in zip(py_valid_q, q_judged):
            q_ev = evaluate_query_judgments(item_q["query"], j_out, item_q["ctx"], meta_terms_q, 0.50)
            if not q_ev["hard_pass"]:
                stats_counters["query_judge_hard_fail"] += 1
                continue
            verified_query_pool.append(
                {
                    **item_q,
                    "observed_query_classes": q_ev["observed_query_classes"],
                    "query_dense_score": q_ev["dense_score"],
                }
            )
            added_q += 1
        _free_judge(judge)
        judge = None

        phase1_ckpt_path.write_text(json.dumps(verified_query_pool, ensure_ascii=False), encoding="utf-8")

        n_unique_q_seeds = len({str(x["seed_id"]) for x in verified_query_pool})
        q_sel_idx, q_deficits, q_max_dev = select_quota_subset_generic_milp(
            verified_query_pool,
            axes_to_match=LIMA_QUERY_CHOICE_AXES,
            target_quotas=q_pool_quotas,
            axis_options=axis_options,
            n_select=min(n_unique_q_seeds, n_query_pool_target),
            class_field="observed_query_classes",
            score_fn=lambda x: x["query_dense_score"],
        )
        q_def_total = sum(max(0, v) for d in q_deficits.values() for v in d.values())
        print(
            f"  [Phase 1 Wave {q_wave}] +{added_q} hard-pass queries (unique_seeds={n_unique_q_seeds}/{n_query_pool_target}, "
            f"pool={len(verified_query_pool)}) | 8-axis query_deficit={q_def_total} ({time.perf_counter() - qt0:.1f}s)",
            flush=True,
        )
        if n_unique_q_seeds >= n_query_pool_target and q_def_total == 0:
            break
        if q_wave < 3:
            need_more = max(0, n_query_pool_target - n_unique_q_seeds)
            est_def_rows = max(1, (q_def_total + 7) // 8)
            q_pending_cells = build_deficit_replacement_cells(
                q_deficits,
                priors=priors,
                oversample_factor=3,
                min_wave_slots=max(48, int((need_more + est_def_rows * 3) * 1.3)),
                seed=seed + q_wave * 131,
            )

    # Pick the balanced `n_query_pool_target` verified queries to feed into Phase 2 (`<think>` + `<answer>`)
    n_unique_q_seeds = len({str(x["seed_id"]) for x in verified_query_pool})
    q_sel_idx, _, _ = select_quota_subset_generic_milp(
        verified_query_pool,
        axes_to_match=LIMA_QUERY_CHOICE_AXES,
        target_quotas=q_pool_quotas,
        axis_options=axis_options,
        n_select=min(n_unique_q_seeds, n_query_pool_target),
        class_field="observed_query_classes",
        score_fn=lambda x: x["query_dense_score"],
    )
    active_queries: list[dict[str, Any]] = [verified_query_pool[i] for i in q_sel_idx]
    used_phase2_seeds: set[str] = {str(x["seed_id"]) for x in active_queries}

    # =========================================================================
    # PHASE 2: Batched `cot_quartet_s0.40` `<think>` + Uncompressed `<answer>`
    #          + Lazy Backup Answer Scoring + Deficit Top-Up Loop
    # =========================================================================
    verified_pool: list[dict[str, Any]] = []
    if phase2_ckpt_path.exists():
        verified_pool = json.loads(phase2_ckpt_path.read_text(encoding="utf-8"))
        done_p2_seeds = {str(vp["seed_id"]) for vp in verified_pool}
        used_phase2_seeds.update(done_p2_seeds)
        active_queries = [q for q in active_queries if str(q["seed_id"]) not in done_p2_seeds]
        print(
            f"[Phase 2 Checkpoint] Reloaded {len(verified_pool)} verified pairs from `{phase2_ckpt_path}`",
            flush=True,
        )

    def _build_phase2_deficit_queries(
        cur_deficits: Mapping[str, Mapping[str, int]],
        cur_selected: Sequence[int],
        wave_seed: int,
    ) -> list[dict[str, Any]]:
        rng_sw = np.random.default_rng(wave_seed)
        rep_cells: list[dict[str, str]] = []

        # 1. Exact 1-for-1 swap cells cloned from over-quota rows in `cur_selected`!
        if cur_selected:
            for ax in ALL_LIMA_AXES:
                dmap = cur_deficits.get(ax, {})
                under_list = [opt for opt, cnt in dmap.items() for _ in range(max(0, int(cnt)))]
                over_opts = [opt for opt, cnt in dmap.items() if cnt < 0]
                if not under_list or not over_opts:
                    continue
                cand_donors = [
                    verified_pool[si]["realized_classes"]
                    for si in cur_selected
                    if verified_pool[si]["realized_classes"][ax] in over_opts
                ]
                if cand_donors:
                    for u_i, u_opt in enumerate(under_list):
                        for rep_k in range(7):
                            donor = dict(cand_donors[(u_i * 7 + rep_k) % len(cand_donors)])
                            donor[ax] = u_opt
                            rep_cells.append(donor)

        # 2. Supplement with joint-prior deficit cells
        tot_def = sum(max(0, v) for d in cur_deficits.values() for v in d.values())
        if len(rep_cells) < max(72, tot_def * 5):
            rep_cells.extend(
                build_deficit_replacement_cells(
                    cur_deficits,
                    priors=priors,
                    oversample_factor=5,
                    min_wave_slots=max(48, tot_def * 4),
                    seed=wave_seed + 13,
                )
            )

        nonlocal seed_cursor
        unused_vqs = [
            vq for vq in verified_query_pool if str(vq["seed_id"]) not in used_phase2_seeds
        ]
        out_qs: list[dict[str, Any]] = []
        reused_cnt = 0
        for rc in rep_cells:
            req_q_axes = [
                ax for ax in LIMA_QUERY_CHOICE_AXES if cur_deficits.get(ax, {}).get(rc[ax], 0) > 0
            ]
            best_vq_idx = -1
            best_vq_hits = -1e9
            for ui, vq in enumerate(unused_vqs):
                obs_qc = vq["observed_query_classes"]
                if any(obs_qc[ax] != rc[ax] for ax in req_q_axes):
                    continue
                if any(cur_deficits.get(ax, {}).get(obs_qc[ax], 0) < 0 for ax in LIMA_QUERY_CHOICE_AXES):
                    continue
                hits = float(sum(1 for ax in LIMA_QUERY_CHOICE_AXES if obs_qc[ax] == rc[ax]))
                if hits > best_vq_hits:
                    best_vq_hits = hits
                    best_vq_idx = ui
            # Require `best_vq_hits >= 6` (out of 8 query axes) so 1-for-1 swaps preserve coupled axes!
            if best_vq_idx >= 0 and best_vq_hits >= 6.0 and rng_sw.uniform() < 0.75:
                vq_pick = unused_vqs.pop(best_vq_idx)
                sid = str(vq_pick["seed_id"])
                used_phase2_seeds.add(sid)
                unused_vqs = [u for u in unused_vqs if str(u["seed_id"]) != sid]
                s_obj = seed_by_id.get(sid, seed_pool[0])
                new_ctx = cell_to_template_context(rc, s_obj, query_text=vq_pick["query"])
                out_qs.append(
                    {
                        "seed_id": sid,
                        "target_cell": rc,
                        "ctx": new_ctx,
                        "query": vq_pick["query"],
                        "observed_query_classes": vq_pick["observed_query_classes"],
                        "query_dense_score": vq_pick["query_dense_score"],
                    }
                )
                reused_cnt += 1
            else:
                while str(seed_pool[seed_cursor % len(seed_pool)]["seed_id"]) in used_phase2_seeds:
                    seed_cursor += 1
                s_obj = seed_pool[seed_cursor % len(seed_pool)]
                seed_cursor += 1
                used_phase2_seeds.add(str(s_obj["seed_id"]))
                out_qs.append(
                    {
                        "seed_id": s_obj["seed_id"],
                        "target_cell": rc,
                        "ctx": cell_to_template_context(rc, s_obj),
                        "observed_query_classes": None,
                        "query_dense_score": 0.5,
                    }
                )
        print(
            f"  [Phase 2 Deficit Prep] {len(out_qs)} 1-for-1 swap slots "
            f"({reused_cnt} high-match reused queries, {len(out_qs) - reused_cnt} fresh query stubs)",
            flush=True,
        )
        return out_qs

    selected_indices: list[int] = []
    deficits: dict[str, dict[str, int]] = {}
    max_quota_dev = 1.0

    if len(verified_pool) >= n_target:
        selected_indices, deficits, max_quota_dev = select_quota_subset_generic_milp(
            verified_pool,
            axes_to_match=ALL_LIMA_AXES,
            target_quotas=target_quotas,
            axis_options=axis_options,
            n_select=n_target,
            class_field="realized_classes",
            score_fn=lambda it: float(it["q_score"]) + 0.35 * float(it["query_dense_score"]) + 0.25 * float(it["backbone_match_frac"]),
        )
        if max_quota_dev >= max_deviation_tol:
            active_queries = _build_phase2_deficit_queries(deficits, selected_indices, seed + 777)
        else:
            active_queries = []

    for wave in range(1, max_waves + 1):
        w_t0 = time.perf_counter()
        print(
            f"\n[Phase 2 Wave {wave}/{max_waves}] Running `cot_quartet_s{telegraphic_cot_scale:.2f}` `<think>` + "
            f"uncompressed `<answer>` (n_ans={n_answer_rollouts}) on {len(active_queries)} slots...",
            flush=True,
        )
        llm = start_vllm_engine(
            model_id=gen_model, max_model_len=5120, install_telegraphic_hooks=use_tele_cot
        )

        # If Wave >= 2 has any raw stubs (`"query" not in x`), generate them while `llm` is live (`scale=0.0`)
        pre_verified_q = [x for x in active_queries if "query" in x]
        stub_q = [x for x in active_queries if "query" not in x]
        if stub_q:
            set_vllm_telegraphic_scale(llm, 0.0, reset_cache=False)
            rq_prompts = [query_stage.render_prompt(x["ctx"]) for x in stub_q]
            rq_sps = [
                SamplingParams(
                    n=n_query_rollouts,
                    max_tokens=320,
                    temperature=1.0,
                    top_p=1.00,
                    top_k=20,
                    min_p=0.0,
                    presence_penalty=2.0,
                    repetition_penalty=1.0,
                    stop=['"\n}', '"\r\n}'],
                    include_stop_str_in_output=True,
                    seed=seed + wave * 50000 + idx,
                )
                for idx in range(len(stub_q))
            ]
            rq_outs = llm.generate(rq_prompts, sampling_params=rq_sps, use_tqdm=False)
            realized_rq: list[dict[str, Any]] = []
            for stub, o in zip(stub_q, rq_outs):
                kept_rq = 0
                for s_out in o.outputs:
                    pq_s = parse_prefilled_json_string(s_out.text, field_name="query")
                    if not pq_s:
                        continue
                    norm_s = re.sub(r"\s+", " ", pq_s.lower()).strip()
                    if norm_s in seen_global_queries:
                        continue
                    ok_q, _ = py_filters.check_query(pq_s, stub["ctx"], grounded_src=False)
                    if ok_q:
                        seen_global_queries.add(norm_s)
                        c_new = dict(stub["ctx"])
                        c_new["query"] = pq_s
                        realized_rq.append({**stub, "ctx": c_new, "query": pq_s})
                        kept_rq += 1
                        if kept_rq >= max_queries_per_slot:
                            break
            del rq_outs
            active_queries = pre_verified_q + realized_rq

        # --- Stage 2A: Telegraphic `<think>` (`scale = 0.40`, Exact Model-Card Thinking Params) ---
        with_think: list[dict[str, Any]] = []
        if use_tele_cot and active_queries:
            set_vllm_telegraphic_scale(llm, float(telegraphic_cot_scale), reset_cache=True)
            t_prompts: list[str] = []
            t_sps: list[SamplingParams] = []
            for qi, q_ent in enumerate(active_queries):
                t_ctx = dict(q_ent["ctx"])
                t_ctx["query"] = q_ent["query"]
                t_prompts.append(answer_stage.render_prompt(t_ctx))
                obs_comp = (q_ent.get("observed_query_classes") or {}).get(
                    "complexity_class", t_ctx.get("complexity", "moderate")
                )
                # Tight complexity-matched `<think>` caps eliminate 2,200-token tail stragglers!
                max_t_tok = 448 if obs_comp == "simple" else (832 if obs_comp == "moderate" else 1216)
                t_sps.append(
                    SamplingParams(
                        n=max(1, n_think_rollouts),
                        max_tokens=max_t_tok,
                        temperature=1.0,
                        top_p=0.95,
                        top_k=20,
                        min_p=0.0,
                        presence_penalty=1.5,
                        repetition_penalty=1.0,
                        stop=["</think>"],
                        include_stop_str_in_output=True,
                        seed=seed + wave * 30000 + qi,
                    )
                )
            t_outs = llm.generate(t_prompts, sampling_params=t_sps, use_tqdm=False)
            for q_ent, t_out in zip(active_queries, t_outs):
                cands_t: list[tuple[bool, int, str]] = []
                for s_out in t_out.outputs:
                    stats_counters["raw_think_rollouts"] += 1
                    cot_c, closed = clean_telegraphic_think(s_out.text)
                    if not cot_c or "<think>" in cot_c or "</think>" in cot_c:
                        continue
                    if closed:
                        stats_counters["think_closed_naturally"] += 1
                    cands_t.append((closed, len(cot_c.split()), cot_c))
                if not cands_t:
                    continue
                cands_t.sort(key=lambda x: (not x[0], x[1] if x[1] >= 10 else 99999))
                b_closed, _, b_cot = cands_t[0]
                with_think.append({**q_ent, "think": b_cot, "think_closed_naturally": bool(b_closed)})
            del t_outs
            # Switch steering OFF (`scale = 0.0`) + reset prefix cache so Pass B prefills `<think>` cleanly!
            set_vllm_telegraphic_scale(llm, 0.0, reset_cache=True)
        else:
            with_think = [{**q_ent, "think": "", "think_closed_naturally": True} for q_ent in active_queries]

        # --- Stage 2B: Uncompressed `<answer>` Continuation (`n_answer=2` sharing `prompt + <think>` KV cache!) ---
        a_prompts: list[str] = []
        a_sps: list[SamplingParams] = []
        for qi, qt_ent in enumerate(with_think):
            a_ctx = dict(qt_ent["ctx"])
            a_ctx["query"] = qt_ent["query"]
            a_ctx["prefilled_think"] = qt_ent["think"]
            a_prompts.append(answer_stage.render_prompt(a_ctx))
            tier = a_ctx["response_length_tier"]
            max_tok = 450 if tier == "concise_lt1200c" else (1300 if tier == "standard_1200_4096c" else 2600)
            a_sps.append(
                SamplingParams(
                    n=max(1, n_answer_rollouts),
                    max_tokens=max_tok,
                    temperature=1.0,
                    top_p=1.00,
                    top_k=20,
                    min_p=0.0,
                    presence_penalty=2.0,
                    repetition_penalty=1.0,
                    stop=['"\n}', '"\r\n}'],
                    include_stop_str_in_output=True,
                    seed=seed + wave * 20000 + qi,
                )
            )

        a_outs = llm.generate(a_prompts, sampling_params=a_sps, use_tqdm=False) if a_prompts else []
        raw_a_batches = [[_clean_utf8_str(s.text) for s in o.outputs] for o in a_outs]
        del a_outs
        shutdown_vllm_engine(llm)
        llm = None
        gc.collect()

        gen_ckpt_dir = Path(snapshot_download(gen_model, local_files_only=True))
        tok_ref = AutoTokenizer.from_pretrained(str(gen_ckpt_dir), local_files_only=True)
        wave_raw_ckpt = output_jsonl.with_suffix(f".wave{wave}_raw.json")
        wave_raw_ckpt.write_text(
            json.dumps({"with_think": with_think, "raw_a_batches": raw_a_batches}, ensure_ascii=False),
            encoding="utf-8",
        )

        # Group Python-valid answers per query (`ans_0` primary + `ans_1..` lazy backups!)
        primary_cands: list[dict[str, Any]] = []
        backup_cands_by_pidx: dict[int, list[dict[str, Any]]] = defaultdict(list)

        for qt_ent, a_txts in zip(with_think, raw_a_batches):
            q_text = qt_ent["query"]
            t_text = qt_ent["think"]
            ctx = dict(qt_ent["ctx"])
            ctx["query"] = q_text
            valid_for_q: list[dict[str, Any]] = []
            for rt in a_txts:
                stats_counters["raw_answer_rollouts"] += 1
                pa_str = parse_prefilled_json_string(rt, field_name="answer")
                if not pa_str:
                    stats_counters["answer_json_parse_fail"] += 1
                    continue
                ok_a, reason_a = py_filters.check_answer(q_text, pa_str, ctx)
                if not ok_a:
                    stats_counters[f"answer_py_reject:{reason_a}"] += 1
                    continue
                valid_for_q.append(
                    {
                        "seed_id": qt_ent["seed_id"],
                        "target_cell": qt_ent["target_cell"],
                        "ctx": ctx,
                        "query": q_text,
                        "observed_query_classes": qt_ent.get("observed_query_classes"),
                        "query_dense_score": qt_ent.get("query_dense_score", 0.5),
                        "think": t_text,
                        "think_closed_naturally": qt_ent["think_closed_naturally"],
                        "think_tokens": len(tok_ref.encode(t_text, add_special_tokens=False)) if t_text else 0,
                        "answer_tokens": len(tok_ref.encode(pa_str, add_special_tokens=False)),
                        "think_ac_rate": round(articles_copulas_rate(t_text), 4),
                        "answer_ac_rate": round(articles_copulas_rate(pa_str), 4),
                        "answer": pa_str,
                    }
                )
            if valid_for_q:
                pidx = len(primary_cands)
                primary_cands.append(valid_for_q[0])
                for b_cand in valid_for_q[1:]:
                    backup_cands_by_pidx[pidx].append(b_cand)

        judge = _load_judge()

        # If Wave >= 2 created new queries without pre-scored `observed_query_classes`, score them first
        need_q_score = [c for c in primary_cands if c["observed_query_classes"] is None]
        if need_q_score:
            nq_ctxs = [c["ctx"] for c in need_q_score]
            nq_bkeys = [str(c["ctx"]["query_result_label"]) for c in need_q_score]
            mt_q = query_stage.meta.get("meta_terms") or []
            nq_outs = judge.score_stage_gated_two_chunk(
                query_stage,
                nq_ctxs,
                nq_bkeys,
                lambda idx, c1: evaluate_query_judgments(
                    need_q_score[idx]["query"], c1, need_q_score[idx]["ctx"], mt_q, 0.50
                )["hard_pass"],
            )
            q_map_wave: dict[str, dict[str, Any]] = {}
            for c_item, jo in zip(need_q_score, nq_outs):
                q_map_wave[c_item["query"]] = evaluate_query_judgments(
                    c_item["query"], jo, c_item["ctx"], mt_q, 0.50
                )
            filtered_prim: list[dict[str, Any]] = []
            new_backups: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for old_i, c_item in enumerate(primary_cands):
                qev = q_map_wave.get(c_item["query"])
                if qev is not None:
                    if not qev["hard_pass"]:
                        stats_counters["query_judge_hard_fail"] += 1
                        continue
                    c_item["observed_query_classes"] = qev["observed_query_classes"]
                    c_item["query_dense_score"] = qev["dense_score"]
                    for bk in backup_cands_by_pidx.get(old_i, []):
                        bk["observed_query_classes"] = qev["observed_query_classes"]
                        bk["query_dense_score"] = qev["dense_score"]
                new_i = len(filtered_prim)
                filtered_prim.append(c_item)
                if old_i in backup_cands_by_pidx:
                    new_backups[new_i] = backup_cands_by_pidx[old_i]
            primary_cands = filtered_prim
            backup_cands_by_pidx = new_backups

        def _score_answer_list(cand_list: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
            if not cand_list:
                return []
            ac_list = []
            ab_list = []
            for c in cand_list:
                ac = dict(c["ctx"])
                ac["source_text"] = "NONE (standalone assistant reply)"
                ac["answer"] = c["answer"]
                ac_list.append(ac)
                ab_list.append(str(ac["query_result_label"]))
            raw_outs = judge.score_stage_gated_two_chunk(
                answer_stage,
                ac_list,
                ab_list,
                lambda idx, c1: evaluate_answer_judgments(c1, cand_list[idx]["ctx"], 0.50, min_q_score)["hard_pass"],
            )
            return [evaluate_answer_judgments(ro, c["ctx"], 0.50, min_q_score) for c, ro in zip(cand_list, raw_outs)]

        print(
            f"  [Phase 2 Wave {wave} Judge] Scoring {len(primary_cands)} primary answers (19 heads [16+3], Chunk-2 gated)...",
            flush=True,
        )
        prim_evals = _score_answer_list(primary_cands)

        # Lazy Backup Scoring: ONLY score `ans_1` if `ans_0` failed hard gates OR missed target response class!
        need_backup_list: list[dict[str, Any]] = []
        for pidx, (cand, pev) in enumerate(zip(primary_cands, prim_evals)):
            obs_a = pev["observed_answer_classes"]
            exact_resp = (
                obs_a["response_length_class"] == cand["target_cell"]["response_length_class"]
                and obs_a["output_structure_class"] == cand["target_cell"]["output_structure_class"]
            )
            if (not pev["hard_pass"] or not exact_resp) and pidx in backup_cands_by_pidx:
                need_backup_list.extend(backup_cands_by_pidx[pidx])
            else:
                stats_counters["lazy_backup_answers_skipped"] += len(backup_cands_by_pidx.get(pidx, []))

        backup_evals = _score_answer_list(need_backup_list) if need_backup_list else []
        if need_backup_list:
            print(
                f"  [Phase 2 Wave {wave} Lazy Backup] Scored {len(need_backup_list)} backup answers "
                f"(skipped {stats_counters['lazy_backup_answers_skipped']} unnecessary backup passes!).",
                flush=True,
            )

        backbone_axes = (
            "domain_class",
            "cognitive_process",
            "knowledge_dimension",
            "query_type_class",
            "complexity_class",
            "response_length_class",
            "output_structure_class",
        )
        added_this_wave = 0
        for cand, a_eval in list(zip(primary_cands, prim_evals)) + list(zip(need_backup_list, backup_evals)):
            if not a_eval["hard_pass"]:
                stats_counters["answer_judge_hard_fail"] += 1
                for fg in a_eval["failed_hard_gates"]:
                    stats_counters[f"answer_hard_fail:{fg}"] += 1
                continue

            realized_all: dict[str, str] = {}
            realized_all.update(cand["observed_query_classes"])
            realized_all.update(a_eval["observed_answer_classes"])
            t_cell = cand["target_cell"]
            bb_matches = sum(1 for ax in backbone_axes if realized_all[ax] == t_cell[ax])

            verified_pool.append(
                {
                    "seed_id": cand["seed_id"],
                    "query": cand["query"],
                    "think": cand["think"],
                    "think_closed_naturally": cand["think_closed_naturally"],
                    "think_tokens": cand["think_tokens"],
                    "answer_tokens": cand["answer_tokens"],
                    "think_ac_rate": cand["think_ac_rate"],
                    "answer_ac_rate": cand["answer_ac_rate"],
                    "answer": cand["answer"],
                    "target_cell": t_cell,
                    "realized_classes": realized_all,
                    "q_score": a_eval["q_score"],
                    "g_probs": a_eval["g_probs"],
                    "grounding_resolution": a_eval["grounding_resolution"],
                    "query_dense_score": cand["query_dense_score"],
                    "backbone_match_frac": bb_matches / len(backbone_axes),
                }
            )
            added_this_wave += 1

        _free_judge(judge)
        judge = None

        phase2_ckpt_path.write_text(json.dumps(verified_pool, ensure_ascii=False), encoding="utf-8")

        selected_indices, deficits, max_quota_dev = select_quota_subset_generic_milp(
            verified_pool,
            axes_to_match=ALL_LIMA_AXES,
            target_quotas=target_quotas,
            axis_options=axis_options,
            n_select=n_target,
            class_field="realized_classes",
            score_fn=lambda it: float(it["q_score"]) + 0.35 * float(it["query_dense_score"]) + 0.25 * float(it["backbone_match_frac"]),
        )
        total_deficit_slots = sum(max(0, v) for d in deficits.values() for v in d.values())

        realized_cts: dict[str, Counter[str]] = {ax: Counter() for ax in ALL_LIMA_AXES}
        for idx in selected_indices:
            obs = verified_pool[idx]["realized_classes"]
            for ax in ALL_LIMA_AXES:
                realized_cts[ax][obs[ax]] += 1
        max_cont_dev = (
            max(
                abs(realized_cts[ax][opt] / n_target - emp_marginals[ax][opt])
                for ax in ALL_LIMA_AXES
                for opt in axis_options[ax]
            )
            if len(selected_indices) == n_target
            else 1.0
        )

        print(
            f"  [Phase 2 Wave {wave} Summary] +{added_this_wave} hard-gate-passing pairs (pool={len(verified_pool)}, "
            f"selected={len(selected_indices)}/{n_target}) | quota_L1_deficit={total_deficit_slots} | "
            f"max_quota_dev={max_quota_dev * 100:.4f}% | max_lima_dev={max_cont_dev * 100:.4f}% "
            f"({time.perf_counter() - w_t0:.1f}s)",
            flush=True,
        )

        effective_tol = max(max_deviation_tol, theoretical_max_dev + 1e-9)
        if len(selected_indices) == n_target and max_cont_dev < effective_tol and max_quota_dev < max_deviation_tol:
            break

        if wave < max_waves:
            active_queries = _build_phase2_deficit_queries(deficits, selected_indices, seed + wave * 97)

    if len(selected_indices) != n_target:
        raise RuntimeError(f"Filled {len(selected_indices)}/{n_target} hard-gate-passing items after {max_waves} waves")

    final_rows: list[dict[str, Any]] = []
    final_counts: dict[str, Counter[str]] = {ax: Counter() for ax in ALL_LIMA_AXES}
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as jf:
        for out_i, pool_idx in enumerate(selected_indices):
            item = verified_pool[pool_idx]
            obs = item["realized_classes"]
            for ax in ALL_LIMA_AXES:
                final_counts[ax][obs[ax]] += 1
            assistant_full = (
                f"<think>\n{item['think']}\n</think>\n\n{item['answer']}"
                if item["think"]
                else item["answer"]
            )
            row_out = {
                "id": f"lima_j2_{out_i:05d}",
                "seed_id": item["seed_id"],
                "messages": [
                    {"role": "user", "content": item["query"]},
                    {"role": "assistant", "content": assistant_full},
                ],
                "query": item["query"],
                "think": item["think"],
                "answer": item["answer"],
                "think_closed_naturally": item["think_closed_naturally"],
                "think_tokens": item["think_tokens"],
                "answer_tokens": item["answer_tokens"],
                "think_articles_copulas_rate": item["think_ac_rate"],
                "answer_articles_copulas_rate": item["answer_ac_rate"],
                "q_score": item["q_score"],
                "q_hard_pass": True,
                "query_dense_score": item["query_dense_score"],
                "grounding_resolution": item["grounding_resolution"],
                **item["g_probs"],
                **{f"obs_{ax}": obs[ax] for ax in ALL_LIMA_AXES},
                **{f"tgt_{ax}": item["target_cell"][ax] for ax in ALL_LIMA_AXES},
            }
            final_rows.append(row_out)
            jf.write(json.dumps(row_out, ensure_ascii=False) + "\n")

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(final_rows), output_parquet, compression="zstd")

    deviation_table: dict[str, dict[str, dict[str, float | int]]] = {}
    overall_max_lima_dev = 0.0
    overall_max_quota_dev = 0.0
    for ax in ALL_LIMA_AXES:
        deviation_table[ax] = {}
        for opt in axis_options[ax]:
            c_real = int(final_counts[ax][opt])
            c_quota = int(target_quotas[ax][opt])
            p_real = c_real / n_target
            p_lima = float(emp_marginals[ax][opt])
            dev_lima = abs(p_real - p_lima)
            dev_quota = abs(c_real - c_quota) / n_target
            overall_max_lima_dev = max(overall_max_lima_dev, dev_lima)
            overall_max_quota_dev = max(overall_max_quota_dev, dev_quota)
            deviation_table[ax][opt] = {
                "lima_prob": round(p_lima, 6),
                "target_quota": c_quota,
                "realized_count": c_real,
                "realized_prob": round(p_real, 6),
                "abs_dev_vs_lima": round(dev_lima, 6),
                "abs_dev_vs_quota": round(dev_quota, 6),
            }

    elapsed_s = time.perf_counter() - t_start
    report = {
        "regime": f"cot_quartet_s{telegraphic_cot_scale:.2f}_uncomp_ans",
        "telegraphic_cot_scale": telegraphic_cot_scale,
        "n_target": n_target,
        "n_written": len(final_rows),
        "hard_gate_pass_rate": 1.0,
        "mean_g1_g8_q_score": round(float(np.mean([r["q_score"] for r in final_rows])), 5),
        "min_g1_g8_q_score": round(float(np.min([r["q_score"] for r in final_rows])), 5),
        "mean_think_tokens": round(float(np.mean([r["think_tokens"] for r in final_rows])), 2),
        "mean_answer_tokens": round(float(np.mean([r["answer_tokens"] for r in final_rows])), 2),
        "think_closed_naturally_rate": round(
            float(np.mean([1.0 if r["think_closed_naturally"] else 0.0 for r in final_rows])), 4
        ),
        "mean_think_articles_copulas_rate": round(
            float(np.mean([r["think_articles_copulas_rate"] for r in final_rows])), 4
        ),
        "mean_answer_articles_copulas_rate": round(
            float(np.mean([r["answer_articles_copulas_rate"] for r in final_rows])), 4
        ),
        "max_abs_deviation_vs_lima": round(overall_max_lima_dev, 6),
        "max_abs_deviation_vs_lima_pct": round(overall_max_lima_dev * 100.0, 4),
        "max_abs_deviation_vs_integer_quota": round(overall_max_quota_dev, 6),
        "theoretical_integer_rounding_bound": round(theoretical_max_dev, 6),
        "judge_forward_chunks_executed": int(stats_counters["judge_forward_chunks"]),
        "judge_items_evaluated": int(stats_counters["judge_items_scored"]),
        "elapsed_seconds": round(elapsed_s, 2),
        "accepted_rows_per_minute": round(len(final_rows) / max(1e-6, elapsed_s / 60.0), 2),
        "pipeline_counters": dict(stats_counters),
        "per_axis_deviation": deviation_table,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ===========================================================================
# 9. Verification & CLI
# ===========================================================================

def verify_local_definitions(judge: ChunkedDecisionJudge) -> dict[str, Any]:
    q_stage = J2StageDefinition.load(STAGES_DIR / "query.md.j2")
    a_stage = J2StageDefinition.load(STAGES_DIR / "answer.md.j2")

    sample_src = (
        "The James Webb Space Telescope (JWST) launched on December 25, 2021 aboard an Ariane 5 rocket "
        "from Kourou, French Guiana, and orbits the Sun-Earth L2 Lagrange point roughly 1.5 million km from Earth."
    )
    sample_cell = {
        "domain_class": "science_health_eng",
        "cognitive_process": "Analyze",
        "knowledge_dimension": "Conceptual",
        "query_type_class": "analytical",
        "complexity_class": "moderate",
        "user_profile_class": "professional",
        "grounding_outcome": "positive",
        "query_style_class": "direct",
        "response_length_class": "standard_1200_4096c",
        "output_structure_class": "continuous_prose",
    }
    ctx = cell_to_template_context(
        sample_cell,
        {"title": "JWST", "paragraph": sample_src},
        query_text="Why is the Sun-Earth L2 Lagrange point advantageous for the James Webb Space Telescope's infrared observations?",
        answer_text="Orbiting the Sun-Earth L2 point ~1.5 million km from Earth keeps the Sun, Earth, and Moon on the same side of the spacecraft so JWST's sunshield can block their heat continuously.",
    )
    ctx["source_text"] = sample_src
    assert a_stage.render_prompt(ctx).endswith("<think>\n")
    ctx["prefilled_think"] = "Sun, Earth, Moon aligned behind L2 -> single sunshield blocks thermal radiation."
    assert '"answer": "' in a_stage.render_prompt(ctx)

    q_keys, q_chunks = q_stage.build_chunked_judge_jobs(ctx, branch_key="positive")
    a_keys, a_chunks = a_stage.build_chunked_judge_jobs(ctx, branch_key="positive")

    q_out = judge.score_stage_batch(q_stage, [ctx], branch_keys=["positive"])[0]
    a_out = judge.score_stage_batch(a_stage, [ctx], branch_keys=["positive"])[0]

    return {
        "local_definitions_dir": str(DEFINITIONS_DIR),
        "query_total_heads": len(q_keys),
        "query_chunk_sizes": [len(c[2]) for c in q_chunks],
        "answer_total_heads": len(a_keys),
        "answer_chunk_sizes": [len(c[2]) for c in a_chunks],
        "sample_query_decisions": {k: q_out[k]["decision"] for k in q_keys},
        "sample_answer_decisions": {k: a_out[k]["decision"] for k in a_keys},
    }


def build_cli() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="High-Throughput Local /home/essobi/exp1/definitions LIMA Pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Verify local copied templates and 16+4 / 16+3 Intern-Decision batching")
    p_ver.add_argument("--judge-model", default="internlm/Intern-Decision-4B")

    p_prof = sub.add_parser("profile-lima", help="Profile GAIR/lima empirical priors under blind local templates")
    p_prof.add_argument("--judge-model", default="internlm/Intern-Decision-4B")
    p_prof.add_argument("--priors-out", type=Path, default=DEFAULT_PRIORS_JSON)
    p_prof.add_argument("--parquet-out", type=Path, default=BASE_DIR / "lima_j2_labeled.parquet")
    p_prof.add_argument("--all-turns", action="store_true")
    p_prof.add_argument("--batch-size", type=int, default=256)
    p_prof.add_argument("--micro-batch-size", type=int, default=24)

    p_syn = sub.add_parser("synthesize", help="Run high-throughput J2 synthesis matching LIMA within <0.1% deviation")
    p_syn.add_argument("--priors", type=Path, default=DEFAULT_PRIORS_JSON)
    p_syn.add_argument("--n", type=int, default=1000)
    p_syn.add_argument("--gen-model", default="Qwen/Qwen3.5-4B")
    p_syn.add_argument("--judge-model", default="internlm/Intern-Decision-4B")
    p_syn.add_argument("--output-jsonl", type=Path, default=BASE_DIR / "lima_j2_1k_telecot_s040.jsonl")
    p_syn.add_argument("--output-parquet", type=Path, default=BASE_DIR / "lima_j2_1k_telecot_s040.parquet")
    p_syn.add_argument("--report-json", type=Path, default=BASE_DIR / "lima_j2_1k_telecot_s040_report.json")
    p_syn.add_argument("--n-query", type=int, default=4)
    p_syn.add_argument("--max-queries-per-slot", type=int, default=2)
    p_syn.add_argument("--n-think", type=int, default=1)
    p_syn.add_argument("--n-answer", type=int, default=2)
    p_syn.add_argument("--telegraphic-cot-scale", type=float, default=0.40)
    p_syn.add_argument("--oversample", type=float, default=1.32)
    p_syn.add_argument("--max-waves", type=int, default=4)
    p_syn.add_argument("--max-dev", type=float, default=0.001)
    p_syn.add_argument("--min-q-score", type=float, default=0.64)
    p_syn.add_argument("--seed", type=int, default=42)
    return ap


def main() -> None:
    args = build_cli().parse_args()
    if args.cmd == "verify":
        judge = ChunkedDecisionJudge(model_id_or_path=args.judge_model, micro_batch_size=24)
        print(json.dumps(verify_local_definitions(judge), indent=2))
    elif args.cmd == "profile-lima":
        judge = ChunkedDecisionJudge(
            model_id_or_path=args.judge_model, micro_batch_size=args.micro_batch_size
        )
        q_stage = J2StageDefinition.load(STAGES_DIR / "query.md.j2")
        a_stage = J2StageDefinition.load(STAGES_DIR / "answer.md.j2")
        priors = profile_lima_dataset(
            judge=judge,
            query_stage=q_stage,
            answer_stage=a_stage,
            priors_out=args.priors_out,
            labeled_parquet_out=args.parquet_out,
            single_turn_only=not args.all_turns,
            batch_size=args.batch_size,
        )
        print(
            json.dumps(
                {
                    "n_reference_rows": priors["n_reference_rows"],
                    "n_unique_joint_cells": priors["n_unique_joint_cells"],
                    "lima_baseline_quality": priors["lima_baseline_quality"],
                    "elapsed_seconds": priors["elapsed_seconds"],
                    "empirical_marginals": priors["empirical_marginals"],
                },
                indent=2,
            )
        )
    elif args.cmd == "synthesize":
        rep = run_lima_synthesis(
            priors_path=args.priors,
            n_target=args.n,
            output_jsonl=args.output_jsonl,
            output_parquet=args.output_parquet,
            report_json=args.report_json,
            gen_model=args.gen_model,
            judge_model=args.judge_model,
            n_query_rollouts=args.n_query,
            max_queries_per_slot=args.max_queries_per_slot,
            n_think_rollouts=args.n_think,
            n_answer_rollouts=args.n_answer,
            telegraphic_cot_scale=args.telegraphic_cot_scale,
            oversample_initial=args.oversample,
            max_waves=args.max_waves,
            max_deviation_tol=args.max_dev,
            min_q_score=args.min_q_score,
            seed=args.seed,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "per_axis_deviation"}, indent=2))


if __name__ == "__main__":
    main()
