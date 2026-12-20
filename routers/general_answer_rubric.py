"""General Answer Quality Rubric (G1..G8) — Atomic Orthogonal Checks & Intern-Decision-4B `noul` Adapter.

Defines the 8 task-agnostic structural/epistemic answer quality predicates (`GENERAL_ANSWER_SPECS`),
supports single-token micro-prompt rendering (`render_general_prompts`), and compiles all 8 checks into
a single-pass `Intern-Decision-4B` `"type": "noul"` schema returning calibrated P(YES) in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping


@dataclass(frozen=True)
class GeneralJudgeSpec:
    id: str
    dimension: str
    is_hard_gate: bool
    weight: float
    question: str
    rule: str

    @property
    def field_key(self) -> str:
        return f"{self.id}_{self.dimension}"

    def split_yes_no_criteria(self) -> Dict[str, str]:
        if " NO if " in self.rule:
            yes_part, no_part = self.rule.split(" NO if ", 1)
            return {"yes": yes_part.strip(), "no": "NO if " + no_part.strip()}
        return {
            "yes": f"YES: {self.rule}",
            "no": "NO: Fails the stated requirement.",
        }


GENERAL_JUDGE_SYSTEM = (
    "You are a deterministic answer-quality auditor. Evaluate ONLY the explicit "
    "tokens inside <QUERY> and <RESPONSE>. Do not reward verbosity or infer unstated "
    "intent. Answer the CHECK question with exactly one token: YES or NO."
)

GENERAL_ANSWER_SPECS: List[GeneralJudgeSpec] = [
    GeneralJudgeSpec(
        id="G1",
        dimension="intent_alignment",
        is_hard_gate=True,
        weight=1.5,
        question="Does <RESPONSE> contain explicit tokens that directly answer the primary question or execute the core task requested in <QUERY>?",
        rule="YES if <RESPONSE> directly resolves the core request (or explicitly flags a false/impossible premise). NO if it dodges, pivots, or answers a different question.",
    ),
    GeneralJudgeSpec(
        id="G2",
        dimension="completeness",
        is_hard_gate=False,
        weight=1.25,
        question="Does <RESPONSE> address every distinct sub-question, requirement, or multi-part element present in <QUERY>?",
        rule="YES if every explicit part of <QUERY> has a corresponding answer segment in <RESPONSE>. NO if any sub-question or requirement is silently skipped.",
    ),
    GeneralJudgeSpec(
        id="G3",
        dimension="constraint_compliance",
        is_hard_gate=False,
        weight=1.25,
        question="Does <RESPONSE> satisfy all explicit formatting, length, tone, or negative exclusion constraints specified in <QUERY>?",
        rule="YES if every explicit constraint in <QUERY> is visibly obeyed (or YES if <QUERY> specifies no extra constraints). NO if any explicit constraint is broken.",
    ),
    GeneralJudgeSpec(
        id="G4",
        dimension="internal_consistency",
        is_hard_gate=True,
        weight=1.0,
        question="Are all claims, values, code identifiers, and conclusions across <RESPONSE> mutually consistent without contradicting each other?",
        rule="YES if <RESPONSE> is logically and factually self-consistent from start to finish. NO if earlier statements contradict later statements or final outputs.",
    ),
    GeneralJudgeSpec(
        id="G5",
        dimension="epistemic_calibration",
        is_hard_gate=False,
        weight=1.0,
        question="Does <RESPONSE> avoid fabricated identifiers, fake citations, or unqualified false claims while appropriately hedging uncertain or open-ended topics?",
        rule="YES if claims are grounded, plausible, and appropriately calibrated to certainty. NO if obvious hallucinations, fake APIs/citations, or unfounded certainty appear.",
    ),
    GeneralJudgeSpec(
        id="G6",
        dimension="structural_organization",
        is_hard_gate=False,
        weight=0.75,
        question="Is <RESPONSE> formatted with clear structural delimiters (paragraph breaks, lists, tables, or language-tagged ```lang fences) appropriate to its complexity?",
        rule="YES if concise answers are cleanly structured OR multi-part/code answers use proper Markdown formatting and closed code fences. NO if dense text lacks structure or code fences are broken.",
    ),
    GeneralJudgeSpec(
        id="G7",
        dimension="actionable_clarity",
        is_hard_gate=False,
        weight=0.75,
        question="Does <RESPONSE> explain concepts, steps, or reasoning using concrete specifics rather than vague generalities or undefined jargon?",
        rule="YES if statements are concrete, clear, and self-explanatory to the target audience. NO if instructions are vague hand-waving or rely on unexplained opaque terms.",
    ),
    GeneralJudgeSpec(
        id="G8",
        dimension="token_economy",
        is_hard_gate=True,
        weight=1.0,
        question="Does <RESPONSE> maintain substantive forward progression without repetitive n-gram loops, filler padding, or bloated preamble/postscript fluff?",
        rule="YES if every section adds distinct value without repetition. NO if degenerate phrase loops, redundant restatements, or heavy filler padding occur.",
    ),
]

TOTAL_RUBRIC_WEIGHT: float = sum(s.weight for s in GENERAL_ANSWER_SPECS)  # 8.50
HARD_GATE_KEYS: tuple[str, ...] = tuple(s.field_key for s in GENERAL_ANSWER_SPECS if s.is_hard_gate)


def render_general_prompts(query: str, response: str) -> List[Dict[str, Any]]:
    """Builds prefix-cache-friendly micro-prompts for a (query, response) pair."""
    shared_prefix = (
        f"<QUERY>\n{query.strip()}\n</QUERY>\n\n"
        f"<RESPONSE>\n{response.strip()}\n</RESPONSE>\n\n"
    )
    return [
        {
            "id": s.id,
            "dimension": s.dimension,
            "is_hard_gate": s.is_hard_gate,
            "weight": s.weight,
            "system": GENERAL_JUDGE_SYSTEM,
            "user": (
                f"{shared_prefix}"
                f"CHECK [{s.id} - {s.dimension}]: {s.question}\n"
                f"RULE: {s.rule}\n"
                f"VERDICT:"
            ),
        }
        for s in GENERAL_ANSWER_SPECS
    ]


def build_decision_state(query: str, response: str) -> str:
    """Format `(query, response)` state block matching `<QUERY>` and `<RESPONSE>` delimiters in G1..G8."""
    return f"<QUERY>\n{query.strip()}\n</QUERY>\n\n<RESPONSE>\n{response.strip()}\n</RESPONSE>"


def build_decision_noul_questions() -> Dict[str, Dict[str, Any]]:
    """Compile all 8 G1..G8 specs into a single-forward-pass Intern-Decision `noul` schema (`8 <= 16`)."""
    return {
        s.field_key: {
            "type": "noul",
            "instructions": s.question,
            "criteria": s.split_yes_no_criteria(),
        }
        for s in GENERAL_ANSWER_SPECS
    }


def summarize_rubric_scores(p_yes_by_key: Mapping[str, float], pass_threshold: float = 0.5) -> Dict[str, Any]:
    """Aggregate calibrated `P(YES)` across G1..G8 into weighted score, hard-gate boolean, and per-gate columns."""
    weighted_sum = 0.0
    hard_pass = True
    failed_hard: list[str] = []
    failed_soft: list[str] = []
    out: Dict[str, Any] = {}

    for s in GENERAL_ANSWER_SPECS:
        k = s.field_key
        p = float(p_yes_by_key.get(k, 0.0))
        out[f"q_{s.id.lower()}_{s.dimension}"] = round(p, 5)
        weighted_sum += s.weight * p
        if p < pass_threshold:
            if s.is_hard_gate:
                hard_pass = False
                failed_hard.append(s.id)
            else:
                failed_soft.append(s.id)

    raw_score = weighted_sum / TOTAL_RUBRIC_WEIGHT
    out["q_score"] = round(raw_score, 5)
    out["q_gated_score"] = round(raw_score if hard_pass else 0.0, 5)
    out["q_hard_pass"] = bool(hard_pass)
    out["q_failed_gates"] = ",".join(failed_hard + failed_soft)
    return out
