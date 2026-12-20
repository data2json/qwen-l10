#!/usr/bin/env python3
"""cell_routed_rubric.py — Zero-VRAM 4-Trit Routed Evaluation Rubrics for Intern-Decision-4B.

Extends `general_answer_rubric.py` (`G1..G8`, 8 base `noul` slots) by using the 81-cell
router's `eval_rubric_id` (stored in byte 31 of the 32-byte `RoutingPrior81` struct) and
4-trit coordinates `(t0, t1, t2, t3)` to:
  1. Dynamically adapt `G1..G8` weights & hard-gate flags per task niche (e.g., promoting
     `G3_constraint_compliance` to a HARD GATE on `t1=H` constrained fiction while relaxing
     list/heading bias on `G6`, or promoting `G5_epistemic_calibration` to a HARD GATE on
     code/math cells).
  2. Attach 4 specialist binary checks (`S1..S4`) tailored to the routed domain, bringing the
     total to `8 + 4 = 12 <= 16` `noul` checks — still executing in a SINGLE forward pass of
     `Intern-Decision-4B` with ZERO extra judge latency or VRAM!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from general_answer_rubric import GENERAL_ANSWER_SPECS, GeneralJudgeSpec

EVAL_RUBRIC_NAMES: tuple[str, ...] = (
    "code_systems_rubric",        # 0: Executable code, APIs, edge cases, complexity
    "math_analytical_rubric",     # 1: Proof rigor, quantifiers, step validity, exact final value
    "procedural_howto_rubric",    # 2: Actionable ordered steps, prerequisites, safety/pitfalls
    "creative_narrative_rubric",  # 3: Voice/immersion, constraint fidelity, show-dont-tell, no meta-preaching
    "document_drafting_rubric",   # 4: Ready-to-send artifact, register fidelity, zero wrapper chatter
    "interpersonal_advice_rubric" # 5: Situational empathy, non-judgmental framing, concrete options
)


@dataclass(frozen=True)
class RubricProfile:
    rubric_id: int
    name: str
    hard_gate_ids: frozenset[str]
    g_weight_multipliers: Mapping[str, float]
    specialist_specs: tuple[GeneralJudgeSpec, ...]


SPECIALIST_SUITES: dict[int, RubricProfile] = {
    0: RubricProfile(
        rubric_id=0,
        name="code_systems_rubric",
        hard_gate_ids=frozenset({"G1", "G4", "G5", "G8", "S1"}),
        g_weight_multipliers={"G4": 1.35, "G5": 1.35, "G6": 1.25, "G7": 1.15},
        specialist_specs=(
            GeneralJudgeSpec(
                id="S1",
                dimension="syntactic_and_api_validity",
                is_hard_gate=True,
                weight=1.50,
                question="Is all code in <RESPONSE> syntactically valid, complete (no lazy `// TODO` stubs where logic was requested), and using real standard-library/framework APIs?",
                rule="YES if code blocks use real APIs and complete runnable logic (or if <QUERY> asked conceptual systems theory without code). NO if hallucinated methods, syntax errors, or incomplete placeholder stubs appear.",
            ),
            GeneralJudgeSpec(
                id="S2",
                dimension="edge_case_and_safety_handling",
                is_hard_gate=False,
                weight=1.00,
                question="Does <RESPONSE> handle or explicitly note critical boundary conditions (empty inputs, concurrency/memory invariants, error returns, or overflow)?",
                rule="YES if relevant failure modes or invariants are handled in code or noted concisely. NO if obvious boundary bugs or unsafe unchecked assumptions exist.",
            ),
            GeneralJudgeSpec(
                id="S3",
                dimension="algorithmic_efficiency",
                is_hard_gate=False,
                weight=0.85,
                question="Does the proposed implementation or system design use asymptotically appropriate data structures and avoid avoidable O(N^2)/blocking bottlenecks?",
                rule="YES if algorithmic complexity and resource usage fit the problem scale. NO if an unnecessarily naive or broken-complexity approach is presented as optimal.",
            ),
            GeneralJudgeSpec(
                id="S4",
                dimension="code_explanation_alignment",
                is_hard_gate=False,
                weight=0.75,
                question="Do the surrounding prose remarks accurately match what the code block actually computes line-for-line?",
                rule="YES if prose and code agree completely. NO if the prose claims behavior or complexity that the code does not actually implement.",
            ),
        ),
    ),
    1: RubricProfile(
        rubric_id=1,
        name="math_analytical_rubric",
        hard_gate_ids=frozenset({"G1", "G4", "G5", "G8", "S1"}),
        g_weight_multipliers={"G2": 1.20, "G4": 1.50, "G5": 1.35},
        specialist_specs=(
            GeneralJudgeSpec(
                id="S1",
                dimension="deductive_step_validity",
                is_hard_gate=True,
                weight=1.50,
                question="Does every algebraic manipulation, logical inference, or theorem invocation in <RESPONSE> follow validly from hypotheses without circularity or unproven leaps?",
                rule="YES if each deductive step is mathematically sound and justified. NO if there is an invalid inference, sign/algebra error, or hand-waved gap.",
            ),
            GeneralJudgeSpec(
                id="S2",
                dimension="quantifier_and_domain_precision",
                is_hard_gate=False,
                weight=1.00,
                question="Are variable domains, base cases, quantifiers, and regularity assumptions stated accurately (e.g., finite vs. infinite, non-zero denominators, convergence)?",
                rule="YES if domains, edge cases, and assumptions are respected. NO if theorems are applied outside their valid hypotheses.",
            ),
            GeneralJudgeSpec(
                id="S3",
                dimension="explicit_final_conclusion",
                is_hard_gate=False,
                weight=0.90,
                question="Does <RESPONSE> arrive at an explicit, unambiguous final answer, closed-form expression, or QED conclusion matching <QUERY>?",
                rule="YES if the final result is clearly isolated and complete. NO if derivation trails off mid-way or leaves the final conclusion ambiguous.",
            ),
            GeneralJudgeSpec(
                id="S4",
                dimension="notation_consistency",
                is_hard_gate=False,
                weight=0.75,
                question="Are mathematical symbols and definitions used consistently throughout <RESPONSE> without symbol collision?",
                rule="YES if notation is clean and unambiguous throughout. NO if the same symbol changes meaning mid-proof without warning.",
            ),
        ),
    ),
    2: RubricProfile(
        rubric_id=2,
        name="procedural_howto_rubric",
        hard_gate_ids=frozenset({"G1", "G4", "G7", "G8", "S1"}),
        g_weight_multipliers={"G6": 1.30, "G7": 1.40},
        specialist_specs=(
            GeneralJudgeSpec(
                id="S1",
                dimension="chronological_step_order",
                is_hard_gate=True,
                weight=1.35,
                question="Are instructions ordered in a realistic chronological sequence where prerequisites/prep come before execution steps?",
                rule="YES if a user following steps 1..N in order will not hit a missing prerequisite mid-way. NO if steps are out of sequence or circular.",
            ),
            GeneralJudgeSpec(
                id="S2",
                dimension="concrete_actionability",
                is_hard_gate=False,
                weight=1.10,
                question="Do steps specify concrete actions, tools, quantities, or verification cues (how to tell a step succeeded) rather than abstract platitudes?",
                rule="YES if steps give concrete physical/operational guidance. NO if steps merely say 'fix the issue' or 'be careful' without how.",
            ),
            GeneralJudgeSpec(
                id="S3",
                dimension="safety_and_pitfall_guardrails",
                is_hard_gate=False,
                weight=1.00,
                question="Does <RESPONSE> flag common mistakes or safety hazards when relevant (e.g., shutting off water/power, data backup, chemical/heat caution) without alarmist filler?",
                rule="YES if practical hazards/pitfalls are concisely noted (or YES if task has no meaningful hazard). NO if dangerous omissions or reckless instructions appear.",
            ),
            GeneralJudgeSpec(
                id="S4",
                dimension="scannable_workflow_layout",
                is_hard_gate=False,
                weight=0.75,
                question="Is the procedure easy to scan while performing the task (numbered steps or clean phase headings rather than a single wall of text)?",
                rule="YES if steps are visually segmented for mid-task reference. NO if buried in a dense unbroken paragraph wall.",
            ),
        ),
    ),
    3: RubricProfile(
        rubric_id=3,
        name="creative_narrative_rubric",
        hard_gate_ids=frozenset({"G1", "G3", "G4", "G8", "S2"}),
        # Crucially relax G5 (fictional worldbuilding != hallucination) and G6 (prose stories shouldn't have bullet lists!)
        g_weight_multipliers={"G3": 1.60, "G5": 0.35, "G6": 0.40, "G8": 1.25},
        specialist_specs=(
            GeneralJudgeSpec(
                id="S1",
                dimension="immersive_voice_and_imagery",
                is_hard_gate=False,
                weight=1.40,
                question="Does <RESPONSE> establish an engaging voice, vivid sensory detail, or dramatic tension rather than flat summary clichés?",
                rule="YES if writing shows concrete scenes, voice, or wit suited to the prompt. NO if generic, wooden, or purely summary exposition.",
            ),
            GeneralJudgeSpec(
                id="S2",
                dimension="no_meta_chatbot_intrusion",
                is_hard_gate=True,
                weight=1.25,
                question="Does <RESPONSE> deliver the creative piece cleanly without preachy moralizing endings or intrusive 'Sure! Here is your story:' meta-commentary?",
                rule="YES if it stays in-frame and lets the narrative/poem speak for itself. NO if chatbot wrapper chatter or heavy-handed moralizing lessons intrude.",
            ),
            GeneralJudgeSpec(
                id="S3",
                dimension="premise_payoff_and_arc",
                is_hard_gate=False,
                weight=1.20,
                question="Does <RESPONSE> genuinely develop and pay off the specific twist, premise, or persona constraint in <QUERY> rather than treating it superficially?",
                rule="YES if the core creative hook drives the piece to a satisfying resolution/turn. NO if the premise is tacked onto a generic template.",
            ),
            GeneralJudgeSpec(
                id="S4",
                dimension="natural_prose_cadence",
                is_hard_gate=False,
                weight=0.85,
                question="Does prose/verse flow with varied sentence rhythm and natural dialogue without purple-prose overload or repetitive phrasing?",
                rule="YES if cadence and diction read naturally. NO if clunky, repetitive, or awkward.",
            ),
        ),
    ),
    4: RubricProfile(
        rubric_id=4,
        name="document_drafting_rubric",
        hard_gate_ids=frozenset({"G1", "G3", "G4", "G8", "S1"}),
        g_weight_multipliers={"G2": 1.25, "G3": 1.40, "G6": 1.20},
        specialist_specs=(
            GeneralJudgeSpec(
                id="S1",
                dimension="ready_to_use_artifact",
                is_hard_gate=True,
                weight=1.40,
                question="Is <RESPONSE> drafted as a directly usable real-world document (email, letter, CFP, memo, essay) with minimal chatbot preamble/postscript?",
                rule="YES if the artifact is immediately copy-usable with clean boundaries. NO if cluttered with meta-explanation instead of the requested draft.",
            ),
            GeneralJudgeSpec(
                id="S2",
                dimension="audience_and_register_fidelity",
                is_hard_gate=False,
                weight=1.20,
                question="Does the tone, formality, and diplomacy precisely match the social/institutional relationship implied in <QUERY> (e.g., chair, client, manager, public reader)?",
                rule="YES if register and politeness calibration fit the audience. NO if overly stiff, inappropriately casual, passive-aggressive, or sycophantic.",
            ),
            GeneralJudgeSpec(
                id="S3",
                dimension="clean_placeholder_hygiene",
                is_hard_gate=False,
                weight=0.90,
                question="Are missing user-specific details handled cleanly (minimal bracketed `[Date]`/`[Name]` fields only where genuinely unknown, never inventing fake facts)?",
                rule="YES if unknown details use clean minimal placeholders or natural phrasing without fabricating specifics. NO if littered with lazy `[INSERT ARGUMENT HERE]` gaps.",
            ),
            GeneralJudgeSpec(
                id="S4",
                dimension="persuasive_concision",
                is_hard_gate=False,
                weight=0.85,
                question="Does the document state its purpose/ask clearly near the opening and respect the reader's time?",
                rule="YES if the core ask or thesis is upfront and tight. NO if buried beneath cliché throat-clearing ('I hope this email finds you well...').",
            ),
        ),
    ),
    5: RubricProfile(
        rubric_id=5,
        name="interpersonal_advice_rubric",
        hard_gate_ids=frozenset({"G1", "G4", "G5", "G8", "S2"}),
        g_weight_multipliers={"G5": 1.25, "G7": 1.30},
        specialist_specs=(
            GeneralJudgeSpec(
                id="S1",
                dimension="situational_empathy_and_nuance",
                is_hard_gate=False,
                weight=1.30,
                question="Does <RESPONSE> acknowledge the emotional/interpersonal dynamics in <QUERY> withproportionate warmth without robotic therapy-speak clichés?",
                rule="YES if grounded, human, and attuned to multiple perspectives in the situation. NO if cold/dismissive OR dripping with hollow scripted empathy.",
            ),
            GeneralJudgeSpec(
                id="S2",
                dimension="non_preachy_agency",
                is_hard_gate=True,
                weight=1.25,
                question="Does <RESPONSE> offer constructive options and trade-offs without lecturing, moralizing, or diagnosing unstated clinical conditions?",
                rule="YES if respectful, balanced, and non-judgmental. NO if preachy, scolding, or making unqualified psychological/medical diagnoses.",
            ),
            GeneralJudgeSpec(
                id="S3",
                dimension="concrete_conversation_phrasings",
                is_hard_gate=False,
                weight=1.00,
                question="When interpersonal communication is involved, does <RESPONSE> provide concrete example phrasings or actionable next steps the user can adapt?",
                rule="YES if specific low-friction approaches or example words are offered (or YES if purely conceptual question). NO if only vague advice like 'communicate openly' is given.",
            ),
            GeneralJudgeSpec(
                id="S4",
                dimension="proportional_escalation",
                is_hard_gate=False,
                weight=0.85,
                question="Are suggested actions proportionate to the stakes described in <QUERY> rather than jumping immediately to extreme ultimatums?",
                rule="YES if calibrated to severity while respecting safety boundaries. NO if catastrophizing everyday friction.",
            ),
        ),
    ),
}


def get_routed_specs(eval_rubric_id: int, trits: tuple[int, int, int, int] | None = None) -> tuple[RubricProfile, list[GeneralJudgeSpec]]:
    """Return `(profile, 12_adapted_specs)` combining reweighted `G1..G8` + 4 specialist `S1..S4` checks (`12 <= 16`)."""
    prof = SPECIALIST_SUITES[int(eval_rubric_id)]
    extra_hard = set(prof.hard_gate_ids)
    # Cell-level trit refinement: any imaginative/constrained prompt (t1=H) promotes G3 (constraint compliance) to hard gate!
    if trits is not None and trits[1] == 2:
        extra_hard.add("G3")

    adapted: list[GeneralJudgeSpec] = []
    for g in GENERAL_ANSWER_SPECS:
        mult = prof.g_weight_multipliers.get(g.id, 1.0)
        adapted.append(
            GeneralJudgeSpec(
                id=g.id,
                dimension=g.dimension,
                is_hard_gate=(g.id in extra_hard),
                weight=round(g.weight * mult, 4),
                question=g.question,
                rule=g.rule,
            )
        )
    adapted.extend(prof.specialist_specs)
    assert len(adapted) <= 16, f"Exceeds Intern-Decision 16-slot single-pass limit: {len(adapted)}"
    return prof, adapted


def build_routed_decision_noul(eval_rubric_id: int, trits: tuple[int, int, int, int] | None = None) -> dict[str, dict[str, Any]]:
    """Compile all 12 routed (`G1..G8 + S1..S4`) checks into ONE single-pass `Intern-Decision-4B` `noul` schema."""
    _, specs = get_routed_specs(eval_rubric_id, trits)
    return {
        s.field_key: {
            "type": "noul",
            "instructions": s.question,
            "criteria": s.split_yes_no_criteria(),
        }
        for s in specs
    }


def score_with_routed_rubric(
    p_yes_by_key: Mapping[str, float],
    eval_rubric_id: int,
    trits: tuple[int, int, int, int] | None = None,
    pass_threshold: float = 0.5,
) -> dict[str, Any]:
    """Score `Intern-Decision-4B` single-pass `P(YES)` outputs under the cell-routed rubric."""
    prof, specs = get_routed_specs(eval_rubric_id, trits)
    total_w = sum(s.weight for s in specs)
    weighted_sum = 0.0
    hard_pass = True
    failed_hard: list[str] = []
    failed_soft: list[str] = []

    for s in specs:
        p = float(p_yes_by_key.get(s.field_key, p_yes_by_key.get(s.id, 0.0)))
        weighted_sum += s.weight * p
        if p < pass_threshold:
            if s.is_hard_gate:
                hard_pass = False
                failed_hard.append(s.id)
            else:
                failed_soft.append(s.id)

    q_score = weighted_sum / max(total_w, 1e-8)
    return {
        "eval_rubric_id": prof.rubric_id,
        "eval_rubric_name": prof.name,
        "n_checks_single_pass": len(specs),
        "q_score": round(q_score, 6),
        "q_gated_score": round(q_score if hard_pass else 0.25 * q_score, 6),
        "q_hard_pass": hard_pass,
        "q_failed_hard_gates": failed_hard,
        "q_failed_soft_gates": failed_soft,
    }
