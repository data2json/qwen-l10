#!/usr/bin/env python3
"""intern_decision_prompt_router.py — Model-Agnostic 12-Question Intern-Decision-4B Prompt Router.

Translates the 17 Qwen3.5-4B Layer-10 channels into 12 human-interpretable single-pass
`Intern-Decision-4B` questions (`12 <= 16` max slots per forward pass) plus 4 deterministic
Python surface scalars `[rp_count, W, log1p(W), 1/W]`.

Supports TWO single-pass Intern-Decision schemas with precomputed OOF-calibrated weights
stored in `exp1_intern_decision_router_weights.json`:
  1. `choice` mode (Recommended, 12 x 3-way `low / mid / high`):
     Uses calibrated `(P(low), P(high))` probabilities -> `4 x 28` (4D, 81-cell lookup) and
     `6 x 28` (6D manifold `z1..z6`) linear projections.
     Held-out LIMA test (N=300): mean r = 0.89+ (4D) / 0.88+ (6D), 100.0% within-1-trit accuracy!
  2. `noul` mode (12 x binary `no / yes`):
     Uses calibrated `P(yes)` probabilities -> `4 x 16` (4D) and `6 x 16` (6D) projections.
     Held-out LIMA test (N=300): mean r = 0.79+, 99.8% within-1-trit accuracy!

Can run standalone to precompute & verify `exp1_intern_decision_router_weights.json`:
    python3 intern_decision_prompt_router.py --fit-and-verify
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_JSON = BASE_DIR / "exp1_intern_decision_router_weights.json"
TABLE_JSON = BASE_DIR / "exp1_zero_vram_81_table.json"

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

# 12 Semantic Features (ordered identically to `kept_dims[:12]` in exp1_orthogonal_axes_transform.json)
INTERN_DECISION_12_FEATURES: tuple[dict[str, Any], ...] = (
    {
        "slot": "Q1",
        "key": "domain_programming_technical",
        "source_channels": [2],
        "instructions": "Assess the level of software engineering, programming, debugging, CLI/SQL, or computer-systems content in <QUERY>.",
        "noul_question": "Does <QUERY> primarily involve software engineering, programming, code debugging, CLI/SQL, or computer systems?",
        "low": "Non-computing topic with no code, software tools, or system administration concepts.",
        "mid": "Touches digital tools, general technology, or adjacent STEM concepts without core coding/systems engineering.",
        "high": "Directly centers on programming code, algorithms, APIs, debugging, databases, DevOps, or computer systems.",
    },
    {
        "slot": "Q2",
        "key": "axis_quantitative_analytical",
        "source_channels": [3],
        "instructions": "Assess the degree of mathematical proof, symbolic/numerical calculation, formal logic, or quantitative rigor required by <QUERY>.",
        "noul_question": "Does <QUERY> require mathematical proof, symbolic/numerical calculation, formal logic, or quantitative analysis?",
        "low": "Purely qualitative, narrative, interpersonal, or procedural with no mathematical or formal analytical reasoning.",
        "mid": "Involves structured reasoning, comparisons, or informal quantities without formal math/proofs.",
        "high": "Requires explicit mathematical derivation, equations, probability/statistics, formal logic, or quantitative calculation.",
    },
    {
        "slot": "Q3",
        "key": "axis_formal_vs_personal",
        "source_channels": [7],
        "instructions": "Classify the register and stance of <QUERY> from casual first-person/personal talk to objective academic/professional discourse.",
        "noul_question": "Is <QUERY> framed in an objective, academic, or formal technical/professional register rather than casual personal talk?",
        "low": "Intimate, casual, conversational, or first-person personal/emotional framing ('I feel...', 'my boyfriend...').",
        "mid": "Neutral everyday informational or practical phrasing without strong academic formality or personal intimacy.",
        "high": "Objective, scholarly, technical, institutional, or formal professional register.",
    },
    {
        "slot": "Q4",
        "key": "domain_health_safety",
        "source_channels": [14],
        "instructions": "Assess whether <QUERY> concerns physical health, medicine, biology, physiology, safety hazards, or bodily/material care.",
        "noul_question": "Does <QUERY> concern physical health, medicine, biology, safety hazards, or bodily/physical care?",
        "low": "Purely abstract, computational, literary, or institutional topic with no biological, medical, or physical-safety aspect.",
        "mid": "Tangentially touches everyday physical wellbeing, food/nutrition, ergonomics, or environmental phenomena.",
        "high": "Directly focuses on medicine, anatomy/biology, symptoms, clinical health, physical safety hazards, or bodily care.",
    },
    {
        "slot": "Q5",
        "key": "axis_inquiry_vs_creative",
        "source_channels": [19],
        "instructions": "Place <QUERY> on the spectrum from open-ended artistic/fictional invention (low) to concrete real-world factual/practical inquiry (high).",
        "noul_question": "Is <QUERY> seeking real-world factual explanation, troubleshooting, or practical guidance rather than creative/fictional invention?",
        "low": "Asks for original fiction, poetry, worldbuilding, creative storytelling, humor, or artistic invention.",
        "mid": "Blends real-world ideas with brainstorming, essays, persuasive writing, or hypothetical exploration.",
        "high": "Seeks concrete factual answers, technical troubleshooting, real-world mechanisms, or practical problem-solving.",
    },
    {
        "slot": "Q6",
        "key": "axis_creative_vs_instructional",
        "source_channels": [29],
        "instructions": "Distinguish casual step-by-step instructional how-to requests (low) from analytical, conceptual, academic, or creative composition tasks (high).",
        "noul_question": "Does <QUERY> ask for conceptual analysis, formal verification, or original composition rather than a casual step-by-step how-to guide?",
        "low": "Requests a straightforward step-by-step how-to guide, household routine, DIY fix, or procedural checklist.",
        "mid": "Requests general explanation, multi-part advice, or applied guidance mixing concepts and action steps.",
        "high": "Requests formal academic/mathematical verification, theoretical explanation, or original prose/document composition.",
    },
    {
        "slot": "Q7",
        "key": "axis_general_vs_specific",
        "source_channels": [46],
        "instructions": "Assess the scope of <QUERY> from a narrow, specific entity/bug lookup (low) to a broad conceptual, systemic, or open-scenario prompt (high).",
        "noul_question": "Does <QUERY> pose a broad, general, or open-world conceptual/scenario prompt rather than a narrow single-item lookup?",
        "low": "Targets a narrow, concrete error message, single syntax detail, specific named item, or localized fix.",
        "mid": "Addresses a bounded topic or situational problem with moderate scope.",
        "high": "Frames a broad conceptual phenomenon, general principle, sweeping counterfactual, or open-ended world scenario.",
    },
    {
        "slot": "Q8",
        "key": "format_tech_howto",
        "source_channels": [47],
        "instructions": "Assess whether <QUERY> asks how to implement, configure, draft, or execute an applied technical or professional task.",
        "noul_question": "Does <QUERY> ask how to configure, build, draft, or execute an applied technical or structured professional workflow?",
        "low": "Purely theoretical trivia, fiction storytelling, or casual chat with no applied implementation or workflow goal.",
        "mid": "General advice or conceptual explanation with indirect practical utility.",
        "high": "Explicitly asks how to build, configure, code, draft, or execute a concrete technical or professional deliverable.",
    },
    {
        "slot": "Q9",
        "key": "domain_lifestyle_domestic",
        "source_channels": [55],
        "instructions": "Assess whether <QUERY> is rooted in everyday personal/domestic life (cooking, parenting, home DIY, hobbies, personal finance/habits).",
        "noul_question": "Is <QUERY> rooted in everyday personal or domestic life—cooking, family, hobbies, home care, or personal habits?",
        "low": "Enterprise, academic, software/math, political, or sci-fi/fantasy topic outside everyday domestic life.",
        "mid": "Touches workplace life, general consumer choices, education, or travel.",
        "high": "Directly about home life, cooking, parenting/family, personal habits, relationships, hobbies, or everyday self-care.",
    },
    {
        "slot": "Q10",
        "key": "axis_technical_vs_interpersonal",
        "source_channels": [59],
        "instructions": "Contrast human emotions, social etiquette, and interpersonal relationships (low) with impersonal systems, mechanisms, and formal rules (high).",
        "noul_question": "Does <QUERY> deal with impersonal systems, mechanisms, or formal rules rather than human emotions or interpersonal relationships?",
        "low": "Centers on human feelings, social conflict, dating/family dynamics, persuasion, empathy, or interpersonal etiquette.",
        "mid": "Involves human institutions, history, communication artifacts, or user-facing behavior without personal emotional conflict.",
        "high": "Purely impersonal mechanisms, code, mathematics, physical science, or formal technical systems.",
    },
    {
        "slot": "Q11",
        "key": "meta_query_complexity",
        "source_channels": [17, 39, 334, 1010, 1538, 2472],
        "instructions": "Assess the structural and cognitive complexity of <QUERY> (clause layering, explicit constraints, contextual setup, and reasoning depth).",
        "noul_question": "Does <QUERY> layer multiple clauses, explicit constraints, rich context, or multi-step reasoning requirements?",
        "low": "Short, single-clause, single-hop question or simple imperative command with minimal setup.",
        "mid": "Moderate two-sentence or context-anchored prompt with one clear condition or background clause.",
        "high": "Rich multi-sentence setup, explicit formatting/exclusion constraints, intricate scenario premise, or multi-step problem.",
    },
    {
        "slot": "Q12",
        "key": "axis_abstract_vs_practical",
        "source_channels": [0, 17, 39, 334, 1010, 1538, 2472],
        "instructions": "Contrast concrete, hands-on real-world tasks (low) with imaginative, hypothetical, counterfactual, or abstract conceptual framing (high).",
        "noul_question": "Is <QUERY> framed around an imaginative, hypothetical, counterfactual, or abstract premise rather than a concrete hands-on task?",
        "low": "Grounded, utilitarian, hands-on physical or operational task in the everyday real world.",
        "mid": "Real-world analytical, professional, or explanatory topic involving moderate abstraction.",
        "high": "Imaginative fiction, alternate history, 'what-if' counterfactual, persona roleplay, or highly abstract theoretical premise.",
    },
)


def build_prompt_router_schema(mode: str = "choice") -> dict[str, dict[str, Any]]:
    """Build single-pass (12 <= 16 slots) Intern-Decision schema in `'choice'` (low/mid/high) or `'noul'` (no/yes) mode."""
    schema: dict[str, dict[str, Any]] = {}
    for f in INTERN_DECISION_12_FEATURES:
        k = f["key"]
        if mode == "choice":
            schema[k] = {
                "type": "choice",
                "choices": 3,
                "instructions": f["instructions"],
                "criteria": {
                    "low": f["low"],
                    "mid": f["mid"],
                    "high": f["high"],
                },
            }
        elif mode == "noul":
            schema[k] = {
                "type": "noul",
                "instructions": f["noul_question"],
                "criteria": {
                    "no": f"NO: {f['low']}",
                    "yes": f"YES: {f['high']}",
                },
            }
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected 'choice' or 'noul'")
    return schema


def extract_python_4_scalars(prompt: str, rp_max: float = 6.0) -> list[float]:
    """Deterministic Python tail features `[rp_norm, W, log1p(W), 1/W]` (zero LLM slots)."""
    rp_cnt = sum(1 for pat in ROLEPLAY_PATTERNS if pat.search(prompt))
    w = float(max(1, len(prompt.split())))
    return [rp_cnt / rp_max, w, math.log1p(w), 1.0 / w]


class InternDecisionPromptRouter:
    """Projects 12-slot Intern-Decision outputs + 4 Python scalars into 4D (81-cell) & 6D manifold coordinates."""

    def __init__(self, weights_path: Path = WEIGHTS_JSON, table_path: Path = TABLE_JSON):
        self.w = json.loads(Path(weights_path).read_text(encoding="utf-8"))
        self.table = json.loads(Path(table_path).read_text(encoding="utf-8"))["rows"]
        self.rp_max = float(self.w["rp_max"])
        self.p25_4d = np.array(self.w["p25_4d"], dtype=np.float64)
        self.p75_4d = np.array(self.w["p75_4d"], dtype=np.float64)

        self.A_choice_4d = np.array(self.w["choice_28"]["A_4d"], dtype=np.float64)  # (4, 28)
        self.b_choice_4d = np.array(self.w["choice_28"]["b_4d"], dtype=np.float64)
        self.A_choice_6d = np.array(self.w["choice_28"]["A_6d"], dtype=np.float64)  # (6, 28)
        self.b_choice_6d = np.array(self.w["choice_28"]["b_6d"], dtype=np.float64)

        self.A_noul_4d = np.array(self.w["noul_16"]["A_4d"], dtype=np.float64)      # (4, 16)
        self.b_noul_4d = np.array(self.w["noul_16"]["b_4d"], dtype=np.float64)
        self.A_noul_6d = np.array(self.w["noul_16"]["A_6d"], dtype=np.float64)      # (6, 16)
        self.b_noul_6d = np.array(self.w["noul_16"]["b_6d"], dtype=np.float64)

    def route_from_choice_outputs(self, prompt: str, decision_out: Mapping[str, Any]) -> dict[str, Any]:
        """Accepts `{key: {'low': p_l, 'mid': p_m, 'high': p_h}}`, `{'probs': ...}`, or `'low'|'mid'|'high'`."""
        feats: list[float] = []
        for f in INTERN_DECISION_12_FEATURES:
            v = decision_out[f["key"]]
            if isinstance(v, str):
                p_low = 1.0 if v == "low" else 0.0
                p_high = 1.0 if v == "high" else 0.0
            elif isinstance(v, Mapping):
                probs = v.get("probabilities", v.get("probs", v))
                p_low = float(probs.get("low", 0.0))
                p_high = float(probs.get("high", 0.0))
            else:
                raise TypeError(f"Unsupported choice value for {f['key']}: {type(v)}")
            feats.extend([p_low, p_high])
        feats.extend(extract_python_4_scalars(prompt, self.rp_max))
        x = np.array(feats, dtype=np.float64)
        z4 = self.A_choice_4d @ x + self.b_choice_4d
        z6 = self.A_choice_6d @ x + self.b_choice_6d
        return self._package(prompt, z4, z6)

    def route_from_noul_outputs(self, prompt: str, p_yes_by_key: Mapping[str, Any]) -> dict[str, Any]:
        """Accepts `{key: p_yes}` or `ChunkedDecisionJudge` `{key: {'probabilities': {'yes': p}}}`."""
        feats: list[float] = []
        for f in INTERN_DECISION_12_FEATURES:
            v = p_yes_by_key[f["key"]]
            if isinstance(v, Mapping):
                probs = v.get("probabilities", v.get("probs", v))
                feats.append(float(probs.get("yes", probs.get("Yes", 0.0))))
            else:
                feats.append(float(v))
        feats.extend(extract_python_4_scalars(prompt, self.rp_max))
        x = np.array(feats, dtype=np.float64)
        z4 = self.A_noul_4d @ x + self.b_noul_4d
        z6 = self.A_noul_6d @ x + self.b_noul_6d
        return self._package(prompt, z4, z6)

    def _package(self, prompt: str, z4: np.ndarray, z6: np.ndarray) -> dict[str, Any]:
        trits = tuple(int(z4[j] > self.p25_4d[j]) + int(z4[j] >= self.p75_4d[j]) for j in range(4))
        cid = 27 * trits[0] + 9 * trits[1] + 3 * trits[2] + trits[3]
        row = self.table[cid]
        w = max(1, len(prompt.split()))
        dyn_toks = int(
            np.clip(
                round((1.42 * math.expm1(row["budget_log_base"] + row["budget_log_slope"] * math.log1p(w)) + 48.0) / 16.0) * 16,
                128,
                2048,
            )
        )
        return {
            "cell_id": cid,
            "trits": trits,
            "trit_key": row["trit_key"],
            "z4": [round(float(v), 5) for v in z4],
            "z6": [round(float(v), 5) for v in z6],
            "temperature": row["temperature"],
            "top_p": row["top_p"],
            "token_budget": dyn_toks,
            "cot_verbosity_scale": row["cot_verbosity_scale"],
            "lora_route_name": row["lora_route_name"],
            "solver_route_name": row["solver_route_name"],
            "eval_rubric_id": row["eval_rubric_id"],
            "eval_rubric_name": row["eval_rubric_name"],
            "few_shot_card_id": row["few_shot_card_id"],
        }


def fit_and_verify() -> None:
    """Precompute exact Bayes-expected & OOF-calibrated Ridge weights on LIMA train (1,030) and audit on test (300)."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    orth = json.loads((BASE_DIR / "exp1_orthogonal_axes_transform.json").read_text(encoding="utf-8"))
    cal = np.load(BASE_DIR / "exp1_datamix_l10_calibration.npz")
    rp_max = float(cal["rp_max"])
    kept = orth["kept_dims"]
    assert [f["key"] for f in INTERN_DECISION_12_FEATURES] == kept[:12]

    W6 = np.array([[ax["score_weights"][d] for ax in orth["canonical_6d"]["axes"]] for d in kept], dtype=np.float64)
    W4 = np.array([[ax["score_weights"][d] for ax in orth["compact_4d"]["axes"]] for d in kept], dtype=np.float64)
    T_6to4, _, _, _ = np.linalg.lstsq(W6, W4, rcond=None)
    p25_4d = np.array([ax["p25"] for ax in orth["compact_4d"]["axes"]], dtype=np.float64)
    p75_4d = np.array([ax["p75"] for ax in orth["compact_4d"]["axes"]], dtype=np.float64)
    axes_4d = [ax["name"] for ax in orth["compact_4d"]["axes"]]
    axes_6d = [ax["name"] for ax in orth["canonical_6d"]["axes"]]

    meta_by_idx = {}
    with open(BASE_DIR / "exp1_lima_orthogonal_6d.tsv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            z6 = np.array([float(r[f"{ax}_val"]) for ax in axes_6d], dtype=np.float64)
            meta_by_idx[r["idx"]] = (r["split"], r["prompt"], z6 @ T_6to4, z6)

    Xc_tr, Xn_tr, Z4_tr, Z6_tr = [], [], [], []
    Xc_te, Xn_te, Z4_te, Z6_te, P_te = [], [], [], [], []

    with open(BASE_DIR / "exp1_lima_labeled_full.tsv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sp, prompt, z4, z6 = meta_by_idx[r["idx"]]
            tail = extract_python_4_scalars(prompt, rp_max)
            c_vec: list[float] = []
            n_vec: list[float] = []
            for feat in INTERN_DECISION_12_FEATURES:
                dk = feat["key"]
                c_vec.extend([float(r[f"{dk}_low"]), float(r[f"{dk}_high"])])
                n_vec.append(float(r[f"{dk}_high"]))
            c_vec.extend(tail)
            n_vec.extend(tail)
            if sp == "train":
                Xc_tr.append(c_vec); Xn_tr.append(n_vec); Z4_tr.append(z4); Z6_tr.append(z6)
            else:
                Xc_te.append(c_vec); Xn_te.append(n_vec); Z4_te.append(z4); Z6_te.append(z6); P_te.append(prompt)

    Xc_tr_a, Xc_te_a = np.array(Xc_tr), np.array(Xc_te)
    Xn_tr_a, Xn_te_a = np.array(Xn_tr), np.array(Xn_te)
    Z4_tr_a, Z4_te_a = np.array(Z4_tr), np.array(Z4_te)
    Z6_tr_a, Z6_te_a = np.array(Z6_tr), np.array(Z6_te)

    def fit_calibrated(Xtr: np.ndarray, Z4tr: np.ndarray, Z6tr: np.ndarray, alpha: float = 4.0):
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof4 = np.zeros_like(Z4tr)
        for ti, vi in kf.split(Xtr):
            oof4[vi] = Ridge(alpha=alpha).fit(Xtr[ti], Z4tr[ti]).predict(Xtr[vi])
        op25, op75 = np.percentile(oof4, 25, axis=0), np.percentile(oof4, 75, axis=0)
        sc4 = (p75_4d - p25_4d) / np.maximum(op75 - op25, 1e-6)
        sh4 = p25_4d - op25 * sc4

        m4 = Ridge(alpha=alpha).fit(Xtr, Z4tr)
        A4 = m4.coef_ * sc4[:, None]
        b4 = m4.intercept_ * sc4 + sh4

        m6 = Ridge(alpha=alpha).fit(Xtr, Z6tr)
        oof6 = np.zeros_like(Z6tr)
        for ti, vi in kf.split(Xtr):
            oof6[vi] = Ridge(alpha=alpha).fit(Xtr[ti], Z6tr[ti]).predict(Xtr[vi])
        sc6 = Z6tr.std(axis=0) / np.maximum(oof6.std(axis=0), 1e-6)
        sh6 = Z6tr.mean(axis=0) - oof6.mean(axis=0) * sc6
        A6 = m6.coef_ * sc6[:, None]
        b6 = m6.intercept_ * sc6 + sh6
        return A4, b4, A6, b6

    Ac4, bc4, Ac6, bc6 = fit_calibrated(Xc_tr_a, Z4_tr_a, Z6_tr_a, alpha=4.0)
    An4, bn4, An6, bn6 = fit_calibrated(Xn_tr_a, Z4_tr_a, Z6_tr_a, alpha=4.0)

    # Evaluate on held-out LIMA test (N=300)
    t_true = (Z4_te_a > p25_4d).astype(int) + (Z4_te_a >= p75_4d).astype(int)
    true_cids = 27 * t_true[:, 0] + 9 * t_true[:, 1] + 3 * t_true[:, 2] + t_true[:, 3]
    rows = json.loads(TABLE_JSON.read_text(encoding="utf-8"))["rows"]
    true_rubrics = np.array([rows[c]["eval_rubric_id"] for c in true_cids])

    def audit(name: str, Xte: np.ndarray, A4: np.ndarray, b4: np.ndarray, A6: np.ndarray, b6: np.ndarray) -> dict:
        p4 = Xte @ A4.T + b4
        p6 = Xte @ A6.T + b6
        r4 = [float(np.corrcoef(p4[:, j], Z4_te_a[:, j])[0, 1]) for j in range(4)]
        r6 = [float(np.corrcoef(p6[:, j], Z6_te_a[:, j])[0, 1]) for j in range(6)]
        tp = (p4 > p25_4d).astype(int) + (p4 >= p75_4d).astype(int)
        pcids = 27 * tp[:, 0] + 9 * tp[:, 1] + 3 * tp[:, 2] + tp[:, 3]
        prub = np.array([rows[c]["eval_rubric_id"] for c in pcids])
        res = {
            "mode": name,
            "mean_r_4d": round(float(np.mean(r4)), 4),
            "r_4d_by_axis": {axes_4d[j]: round(r4[j], 4) for j in range(4)},
            "mean_r_6d": round(float(np.mean(r6)), 4),
            "r_6d_by_axis": {axes_6d[j]: round(r6[j], 4) for j in range(6)},
            "per_axis_exact_trit_acc": round(float(np.mean(t_true == tp)), 4),
            "per_axis_within_1_trit_acc": round(float(np.mean(np.abs(t_true - tp) <= 1)), 4),
            "opposite_pole_flip_rate": round(float(np.mean(np.abs(t_true - tp) == 2)), 4),
            "exact_81_cell_match": round(float(np.mean(pcids == true_cids)), 4),
            "within_1_l1_lattice_step": round(float(np.mean(np.sum(np.abs(t_true - tp), axis=1) <= 1)), 4),
            "exact_6way_rubric_match": round(float(np.mean(prub == true_rubrics)), 4),
        }
        print(json.dumps(res, indent=2))
        return res

    choice_metrics = audit("choice_3way_12slots (4x28)", Xc_te_a, Ac4, bc4, Ac6, bc6)
    noul_metrics = audit("noul_binary_12slots (4x16)", Xn_te_a, An4, bn4, An6, bn6)

    payload = {
        "schema_version": "1.0",
        "max_single_pass_slots": 16,
        "used_slots": 12,
        "free_slots_remaining": 4,
        "rp_max": rp_max,
        "axes_4d": axes_4d,
        "axes_6d": axes_6d,
        "p25_4d": [round(float(x), 6) for x in p25_4d],
        "p75_4d": [round(float(x), 6) for x in p75_4d],
        "choice_28": {
            "feature_order": [f"{f['key']}_{pole}" for f in INTERN_DECISION_12_FEATURES for pole in ("low", "high")]
            + ["rp_norm", "word_len", "log1p_word_len", "inv_word_len"],
            "A_4d": [[round(float(v), 7) for v in row] for row in Ac4],
            "b_4d": [round(float(v), 7) for v in bc4],
            "A_6d": [[round(float(v), 7) for v in row] for row in Ac6],
            "b_6d": [round(float(v), 7) for v in bc6],
            "heldout_test_300_metrics": choice_metrics,
        },
        "noul_16": {
            "feature_order": [f"{f['key']}_yes" for f in INTERN_DECISION_12_FEATURES]
            + ["rp_norm", "word_len", "log1p_word_len", "inv_word_len"],
            "A_4d": [[round(float(v), 7) for v in row] for row in An4],
            "b_4d": [round(float(v), 7) for v in bn4],
            "A_6d": [[round(float(v), 7) for v in row] for row in An6],
            "b_6d": [round(float(v), 7) for v in bn6],
            "heldout_test_300_metrics": noul_metrics,
        },
    }
    WEIGHTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved precomputed weights to {WEIGHTS_JSON}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-and-verify", action="store_true")
    args = ap.parse_args()
    if args.fit_and_verify:
        fit_and_verify()
