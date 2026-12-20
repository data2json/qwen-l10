#!/usr/bin/env python3
"""
qwen08b_cpu_router.py — Zero-VRAM Standalone CPU Pre-Prefill Router (~90%+ Exact Trit Accuracy).

Loads `qwen08b_sliced_int8_cpu.safetensors` + `exp1_zero_vram_81_table.json` directly onto CPU
using `safe_open` + native C++ FBGEMM AVX2 `qint8` dynamic quantization + chunked BLAS Gated-DeltaNet
(0 bytes GPU VRAM, no CUDA dependencies required at runtime) and returns the full 81-cell `RouteDecision`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from distill_qwen08b_cpu_router import (
    BASE_DIR,
    compute_surf_4,
    instantiate_cpu_int8_router,
)
from zero_vram_router import (
    DEFAULT_CARDS_JSON,
    DEFAULT_TABLE_JSON,
    EVAL_RUBRIC_NAMES,
    LORA_NAMES,
    SOLVER_NAMES,
    TRIT_CHARS,
    RouteDecision,
)

DEFAULT_08B_L10_SAFETENSORS = BASE_DIR / "qwen08b_l10_tokdistill_int8_cpu.safetensors"
DEFAULT_08B_L10_META_JSON = BASE_DIR / "qwen08b_l10_tokdistill_int8_meta.json"


class Qwen08BSlicedCPURouter81:
    """Zero-VRAM INT8 CPU pre-prefill router (`Qwen/Qwen3.5-0.8B` `layers[0..10]`, 11 layers)."""

    def __init__(
        self,
        safetensors_path: Path = DEFAULT_08B_L10_SAFETENSORS,
        meta_path: Path = DEFAULT_08B_L10_META_JSON,
        table_json_path: Path = DEFAULT_TABLE_JSON,
        load_cards: bool = False,
        num_threads: int = 4,
        quant_mode: str = "w8a32",
    ) -> None:
        torch.set_num_threads(num_threads)
        self.tok, self.model, self.meta, _ = instantiate_cpu_int8_router(
            safetensors_path, meta_path, quant_mode=quant_mode
        )
        self.p25 = np.array(self.meta["p25"], dtype=np.float32)
        self.p75 = np.array(self.meta["p75"], dtype=np.float32)
        self.table_meta = json.loads(table_json_path.read_text(encoding="utf-8"))
        self.rows = self.table_meta["rows"]
        self.cards = json.loads(DEFAULT_CARDS_JSON.read_text(encoding="utf-8")) if load_cards else None

    def route_prompt(self, prompt: str) -> RouteDecision:
        surf = compute_surf_4([prompt])
        with torch.inference_mode():
            eb = self.tok(prompt, return_tensors="pt", truncation=True, max_length=512)
            z = self.model(eb.input_ids, eb.attention_mask, torch.from_numpy(surf))[0].numpy()

        t0 = int(z[0] > self.p25[0]) + int(z[0] >= self.p75[0])
        t1 = int(z[1] > self.p25[1]) + int(z[1] >= self.p75[1])
        t2 = int(z[2] > self.p25[2]) + int(z[2] >= self.p75[2])
        t3 = int(z[3] > self.p25[3]) + int(z[3] >= self.p75[3])
        trits = (t0, t1, t2, t3)
        cid = 27 * t0 + 9 * t1 + 3 * t2 + t3
        r = self.rows[cid]

        nw = max(1, len(prompt.split()))
        raw_toks = 1.42 * math.expm1(float(r["budget_log_base"]) + float(r["budget_log_slope"]) * math.log1p(nw)) + 48.0
        dyn_bud = int(np.clip(round(raw_toks / 16.0) * 16, 128, 2048))

        lora_id = int(r["lora_route_id"])
        solv_id = int(r["solver_route_id"])
        rub_id = int(r["eval_rubric_id"])

        return RouteDecision(
            cell_id=cid,
            trits=trits,
            trit_key=",".join(TRIT_CHARS[t] for t in trits),
            z4=(float(z[0]), float(z[1]), float(z[2]), float(z[3])),
            temperature=round(float(r["temperature"]), 3),
            top_p=round(float(r["top_p"]), 3),
            token_budget=dyn_bud,
            token_budget_static_p90=int(r["token_budget_p90"]),
            cot_verbosity_scale=round(float(r["cot_verbosity_scale"]), 2),
            target_decomp_breadth=round(float(r["target_decomp_breadth"]), 4),
            lora_route_id=lora_id,
            lora_route_name=LORA_NAMES[lora_id],
            solver_route_id=solv_id,
            solver_route_name=SOLVER_NAMES[solv_id],
            eval_rubric_id=rub_id,
            eval_rubric_name=EVAL_RUBRIC_NAMES[rub_id],
            few_shot_card_id=int(r["few_shot_card_id"]),
        )

    def route_prompts_batch(self, prompts: list[str], batch_size: int = 32) -> list[RouteDecision]:
        if not prompts:
            return []
        surf = compute_surf_4(prompts)
        pad_id = int(self.tok.pad_token_id)
        ids_all = self.tok(prompts, truncation=True, max_length=512).input_ids
        order = np.argsort([len(x) for x in ids_all])
        zs = np.empty((len(prompts), 4), dtype=np.float32)

        with torch.inference_mode():
            for s in range(0, len(prompts), batch_size):
                bidx = order[s : s + batch_size]
                seqs = [ids_all[int(i)] for i in bidx]
                ml = max(len(x) for x in seqs)
                ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device="cpu")
                msk = torch.zeros((len(seqs), ml), dtype=torch.long, device="cpu")
                for ri, sq in enumerate(seqs):
                    ids[ri, : len(sq)] = torch.tensor(sq, dtype=torch.long, device="cpu")
                    msk[ri, : len(sq)] = 1
                zs[bidx] = self.model(ids, msk, torch.from_numpy(surf[bidx])).numpy()

        decisions: list[RouteDecision] = []
        for idx_p, prompt in enumerate(prompts):
            z = zs[idx_p]
            t0 = int(z[0] > self.p25[0]) + int(z[0] >= self.p75[0])
            t1 = int(z[1] > self.p25[1]) + int(z[1] >= self.p75[1])
            t2 = int(z[2] > self.p25[2]) + int(z[2] >= self.p75[2])
            t3 = int(z[3] > self.p25[3]) + int(z[3] >= self.p75[3])
            trits = (t0, t1, t2, t3)
            cid = 27 * t0 + 9 * t1 + 3 * t2 + t3
            r = self.rows[cid]
            nw = max(1, len(prompt.split()))
            raw_toks = 1.42 * math.expm1(float(r["budget_log_base"]) + float(r["budget_log_slope"]) * math.log1p(nw)) + 48.0
            dyn_bud = int(np.clip(round(raw_toks / 16.0) * 16, 128, 2048))
            lora_id = int(r["lora_route_id"])
            solv_id = int(r["solver_route_id"])
            rub_id = int(r["eval_rubric_id"])
            decisions.append(
                RouteDecision(
                    cell_id=cid,
                    trits=trits,
                    trit_key=",".join(TRIT_CHARS[t] for t in trits),
                    z4=(float(z[0]), float(z[1]), float(z[2]), float(z[3])),
                    temperature=round(float(r["temperature"]), 3),
                    top_p=round(float(r["top_p"]), 3),
                    token_budget=dyn_bud,
                    token_budget_static_p90=int(r["token_budget_p90"]),
                    cot_verbosity_scale=round(float(r["cot_verbosity_scale"]), 2),
                    target_decomp_breadth=round(float(r["target_decomp_breadth"]), 4),
                    lora_route_id=lora_id,
                    lora_route_name=LORA_NAMES[lora_id],
                    solver_route_id=solv_id,
                    solver_route_name=SOLVER_NAMES[solv_id],
                    eval_rubric_id=rub_id,
                    eval_rubric_name=EVAL_RUBRIC_NAMES[rub_id],
                    few_shot_card_id=int(r["few_shot_card_id"]),
                )
            )
        return decisions
