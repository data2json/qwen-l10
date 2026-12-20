#!/usr/bin/env python3
"""
qwen4b_l10_int8_cpu_router.py — Option 2: Direct `safe_open` INT8 CPU Slice of `Qwen/Qwen3.5-4B`
`layers[0..10]` (11 layers, 0 GPU VRAM) + Exact `A_4x21` (`tr81_route_exact_21`) Collapse.

No distillation required:
  1. Opens ONLY `model.language_model.embed_tokens` + `layers[0..10]` from `Qwen/Qwen3.5-4B` via
     `safe_open` (skipping `layers[11..31]`, `lm_head`, and `model.visual.*` completely).
  2. Exports compact per-channel INT8 weights (`qwen4b_l10_int8_cpu.safetensors`, ~1.3 GB) + metadata.
  3. Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`, 0 bytes GPU VRAM) with `encoder.norm = nn.Identity()`,
     pools exact `l10_channels` (17 dims) + `[rp_count, W, log1p(W), 1/W]`, and multiplies by exact
     `A_4x21` + `b_4` (`tr81_route_exact_21`).
  4. Evaluates exact-trit accuracy, 81-cell accuracy, Pearson `r`, and single-prompt CPU latency
     on `LIMA-test` (N=300) in both `w8a32` and `w8a8_per_channel` modes.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "/home/essobi/exp1")

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

import exp1_build_zero_vram_router as b
from distill_qwen08b_cpu_router import BASE_DIR, CACHE_DIR, install_dual_device_deltanet_patch, load_all_corpora
from zero_vram_router import (
    DEFAULT_CARDS_JSON,
    DEFAULT_TABLE_JSON,
    EVAL_RUBRIC_NAMES,
    LORA_NAMES,
    SOLVER_NAMES,
    TRIT_CHARS,
    RouteDecision,
)

OUT_4B_SAFETENSORS = BASE_DIR / "qwen4b_l10_int8_cpu.safetensors"
OUT_4B_META_JSON = BASE_DIR / "qwen4b_l10_int8_meta.json"
OUT_4B_EVAL_JSON = BASE_DIR / "qwen4b_l10_int8_cpu_eval.json"


class _CleavedLayer10Wrapper(nn.Module):
    """Picklable & `share_memory()`-safe wrapper for Layer 10 with `[17, 9216]` cleaved `down_proj`."""

    def __init__(self, base_layer: nn.Module, l10_idx: torch.Tensor) -> None:
        super().__init__()
        self.input_layernorm = base_layer.input_layernorm
        self.linear_attn = base_layer.linear_attn
        self.post_attention_layernorm = base_layer.post_attention_layernorm
        self.mlp = base_layer.mlp
        self.block_type = getattr(base_layer, "block_type", "linear_attention")
        self.register_buffer("l10_idx", l10_idx, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            **kwargs,
        )
        mid = residual + hidden_states
        normed = self.post_attention_layernorm(mid)
        mlp_17 = self.mlp(normed)
        return mid.index_select(-1, self.l10_idx) + mlp_17


class DirectQwen4BL10RouterCPU(nn.Module):
    """
    Exact 11-layer `Qwen/Qwen3.5-4B` (`layers[0..10]`, `norm = Identity`) + `A_4x21` (`tr81_route_exact_21`).
    """

    def __init__(
        self,
        encoder: nn.Module,
        l10_channels: list[int],
        A_4x21: np.ndarray,
        b_4: np.ndarray,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.encoder.norm = nn.Identity()
        l10_idx_t = torch.tensor(l10_channels, dtype=torch.long)
        self.register_buffer("l10_idx", l10_idx_t, persistent=False)
        self.register_buffer("A_4x21", torch.from_numpy(A_4x21.astype(np.float32)), persistent=False)
        self.register_buffer("b_4", torch.from_numpy(b_4.astype(np.float32)), persistent=False)
        self.encoder.layers[10] = _CleavedLayer10Wrapper(self.encoder.layers[10], l10_idx_t)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, surf_exact_4: torch.Tensor) -> torch.Tensor:
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            use_cache=False,
        )
        h17 = out.last_hidden_state.to(torch.float32)  # Already [B, T, 17]!
        mf = attention_mask.unsqueeze(-1).to(torch.float32)
        m17 = (h17 * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        x21 = torch.cat([m17, surf_exact_4.to(torch.float32)], dim=1)
        return x21 @ self.A_4x21.T + self.b_4


def compute_exact_surf_4(prompts: list[str]) -> np.ndarray:
    """Exact `[rp_count, W, log1p(W), 1/W]` matching `X21[17:]` in `fuse_exact_4x21`."""
    rp = np.array([sum(1 for pat in b.ROLEPLAY_PATTERNS if pat.search(p)) for p in prompts], dtype=np.float32)
    w = np.array([max(1, len(p.split())) for p in prompts], dtype=np.float32)
    return np.column_stack([rp, w, np.log1p(w), 1.0 / w]).astype(np.float32)


def build_and_export_4b_l10_int8(
    out_safetensors: Path = OUT_4B_SAFETENSORS,
    out_meta: Path = OUT_4B_META_JSON,
) -> dict:
    t0 = time.perf_counter()
    install_dual_device_deltanet_patch()
    orth = json.loads(b.ORTH_JSON.read_text(encoding="utf-8"))
    pca = json.loads(b.PCA_JSON.read_text(encoding="utf-8"))
    cal = np.load(b.CALIB_NPZ)
    exact = b.fuse_exact_4x21(orth, pca, cal)
    corpora = load_all_corpora(exact)

    snap = Path(snapshot_download("Qwen/Qwen3.5-4B", local_files_only=True))
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    if getattr(tok, "bos_token_id", None) is not None and hasattr(tok, "add_bos_token"):
        tok.add_bos_token = True
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    # Collect active token IDs across training + external corpora + ASCII/Latin-1 tokens (NEVER test!)
    obs_ids: set[int] = set()
    for p_list in (corpora["tr_p"], corpora["st_p"], corpora["tp_p"]):
        for seq in tok(p_list, truncation=True, max_length=512).input_ids:
            obs_ids.update(seq)

    prefix = "model.language_model."
    wm = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard_to_keys: dict[str, list[tuple[str, str]]] = {}
    for k, shard in wm.items():
        if not k.startswith(prefix):
            continue
        ck = k[len(prefix) :]
        if ck.startswith("embed_tokens.") or (ck.startswith("layers.") and int(ck.split(".")[1]) < 11):
            shard_to_keys.setdefault(shard, []).append((k, ck))

    export_tensors: dict[str, torch.Tensor] = {}
    vocab_sz, hid_sz, n_keep = 0, 0, 0
    n_fallback = 256

    for shard, pairs in sorted(shard_to_keys.items()):
        with safe_open(str(snap / shard), framework="pt", device="cpu") as f:
            for k, ck in pairs:
                t = f.get_tensor(k).to(torch.float32)
                if ck == "embed_tokens.weight":
                    vocab_sz, hid_sz = t.shape
                    keep_ids = set(obs_ids)
                    for tok_str, tid in tok.get_vocab().items():
                        if tid < vocab_sz:
                            s = tok.convert_tokens_to_string([tok_str])
                            if s and all(ord(c) < 256 for c in s):
                                keep_ids.add(int(tid))
                    sorted_keep = sorted(keep_ids)
                    n_keep = len(sorted_keep)
                    id_remap = torch.empty(vocab_sz, dtype=torch.int32)
                    for tid in range(vocab_sz):
                        id_remap[tid] = n_keep + ((tid * 2654435761) & 255)
                    for new_i, tid in enumerate(sorted_keep):
                        id_remap[tid] = new_i

                    emb_compact = torch.zeros((n_keep + n_fallback, hid_sz), dtype=torch.float32)
                    emb_compact[:n_keep] = t[torch.tensor(sorted_keep, dtype=torch.long)]
                    unkept = [u for u in range(vocab_sz) if u not in keep_ids]
                    if unkept:
                        ut = torch.tensor(unkept, dtype=torch.long)
                        fb_idx = (ut * 2654435761) & 255
                        counts = torch.bincount(fb_idx, minlength=n_fallback).clamp(min=1).unsqueeze(1).float()
                        fb_sum = torch.zeros((n_fallback, hid_sz), dtype=torch.float32)
                        fb_sum.index_add_(0, fb_idx, t[ut])
                        emb_compact[n_keep:] = fb_sum / counts

                    emb_sc = (emb_compact.abs().amax(dim=1).clamp(min=1e-7) / 127.0).to(torch.float16)
                    emb_q = torch.clamp(torch.round(emb_compact / emb_sc.float().unsqueeze(1)), -127, 127).to(torch.int8)
                    export_tensors["embed_q"] = emb_q.contiguous()
                    export_tensors["embed_scale"] = emb_sc.contiguous()
                    export_tensors["id_remap"] = id_remap.contiguous()
                elif ck == "layers.10.mlp.down_proj.weight":
                    # Exact backward cleave: only the 17 `l10_channels` rows of L10 down_proj are ever read!
                    t17 = t[torch.tensor(exact["l10_channels"], dtype=torch.long)]
                    w_sc = (t17.abs().amax(dim=1).clamp(min=1e-7) / 127.0).to(torch.float32)
                    w_q = torch.clamp(torch.round(t17 / w_sc.unsqueeze(1)), -127, 127).to(torch.int8)
                    export_tensors[f"encoder.{ck}.int8"] = w_q.contiguous()
                    export_tensors[f"encoder.{ck}.scale"] = w_sc.contiguous()
                elif ck.startswith("layers.") and ck.endswith(".weight") and t.ndim == 2 and t.shape[0] >= 16 and t.shape[1] >= 64:
                    w_sc = (t.abs().amax(dim=1).clamp(min=1e-7) / 127.0).to(torch.float32)
                    w_q = torch.clamp(torch.round(t / w_sc.unsqueeze(1)), -127, 127).to(torch.int8)
                    export_tensors[f"encoder.{ck}.int8"] = w_q.contiguous()
                    export_tensors[f"encoder.{ck}.scale"] = w_sc.contiguous()
                else:
                    export_tensors[f"encoder.{ck}"] = t.contiguous()

    export_tensors["A_4x21"] = torch.from_numpy(exact["A_4x21"].astype(np.float32)).contiguous()
    export_tensors["b_4"] = torch.from_numpy(exact["b_4"].astype(np.float32)).contiguous()

    save_file(export_tensors, str(out_safetensors))
    meta = {
        "model_id": "Qwen/Qwen3.5-4B",
        "num_layers": 11,
        "hidden_size": hid_sz,
        "kept_vocab_rows": n_keep,
        "fallback_rows": n_fallback,
        "l10_channels": [int(x) for x in exact["l10_channels"]],
        "p25": [float(x) for x in exact["p25"]],
        "p75": [float(x) for x in exact["p75"]],
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sz_mb = out_safetensors.stat().st_size / (1024 * 1024)
    print(f"Exported Option 2 INT8 Qwen3.5-4B L0..10 ({sz_mb:.2f} MB) in {time.perf_counter()-t0:.1f}s!", flush=True)
    return meta


def instantiate_4b_l10_cpu_router(
    out_safetensors: Path = OUT_4B_SAFETENSORS,
    out_meta: Path = OUT_4B_META_JSON,
    quant_mode: str = "w8a32",
    num_threads: int = 4,
) -> tuple[AutoTokenizer, DirectQwen4BL10RouterCPU, dict]:
    install_dual_device_deltanet_patch()
    torch.backends.quantized.engine = "fbgemm"
    torch.set_num_threads(num_threads)

    meta = json.loads(out_meta.read_text(encoding="utf-8"))
    snap = Path(snapshot_download(meta["model_id"], local_files_only=True))
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    if getattr(tok, "bos_token_id", None) is not None and hasattr(tok, "add_bos_token"):
        tok.add_bos_token = True
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cfg_full = AutoConfig.from_pretrained(str(snap), local_files_only=True)
    tcfg = copy.deepcopy(getattr(cfg_full, "text_config", cfg_full))
    tcfg.num_hidden_layers = int(meta["num_layers"])
    tcfg.layer_types = tcfg.layer_types[: int(meta["num_layers"])]
    tcfg._attn_implementation = "sdpa"

    # Build skeleton without allocating giant 248k x 2560 float32 embed_tokens in RAM!
    orig_vocab = tcfg.vocab_size
    tcfg.vocab_size = 8
    encoder = AutoModel.from_config(tcfg)
    tcfg.vocab_size = orig_vocab
    encoder.norm = nn.Identity()
    encoder.layers[10].mlp.down_proj = nn.Linear(tcfg.intermediate_size, len(meta["l10_channels"]), bias=False)

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(out_safetensors), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    class _CompactInt8EmbeddingCPU(nn.Module):
        def __init__(self, w_i8: torch.Tensor, w_sc: torch.Tensor, remap: torch.Tensor) -> None:
            super().__init__()
            self.w_i8 = nn.Buffer(w_i8)
            self.w_sc = nn.Buffer(w_sc)
            self.remap = nn.Buffer(remap)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            idx = self.remap[input_ids]
            return self.w_i8[idx].to(torch.float32) * self.w_sc[idx].to(torch.float32).unsqueeze(-1)

    encoder.embed_tokens = _CompactInt8EmbeddingCPU(
        tensors["embed_q"], tensors["embed_scale"], tensors["id_remap"].to(torch.long)
    )

    router_cpu = DirectQwen4BL10RouterCPU(
        encoder=encoder,
        l10_channels=meta["l10_channels"],
        A_4x21=tensors["A_4x21"].numpy(),
        b_4=tensors["b_4"].numpy(),
    ).to(dtype=torch.float32, device="cpu").eval()

    restored_sd: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        if k in ("embed_q", "embed_scale", "id_remap", "A_4x21", "b_4") or k.endswith(".scale"):
            continue
        if k.endswith(".int8"):
            orig_k = k[:-5]
            restored_sd[orig_k] = v.to(torch.float32) * tensors[f"{orig_k}.scale"].unsqueeze(1)
        else:
            restored_sd[k] = v.to(torch.float32)

    missing, unexpected = router_cpu.load_state_dict(restored_sd, strict=False)
    bad_missing = [m for m in missing if not m.startswith("encoder.embed_tokens.")]
    assert not bad_missing and not unexpected, f"4B CPU load mismatch: {bad_missing} / {unexpected}"

    del tensors, restored_sd
    if quant_mode == "w8a8_per_channel":
        qcfg = {nn.Linear: torch.ao.quantization.per_channel_dynamic_qconfig}
        for layer in router_cpu.encoder.layers:
            layer.mlp = torch.ao.quantization.quantize_dynamic(layer.mlp, qcfg, dtype=torch.qint8)
            if hasattr(layer, "self_attn"):
                layer.self_attn = torch.ao.quantization.quantize_dynamic(layer.self_attn, qcfg, dtype=torch.qint8)
            if hasattr(layer, "linear_attn"):
                la = layer.linear_attn
                for sub_name in ("in_proj_qkv", "in_proj_z", "out_proj"):
                    setattr(
                        la,
                        sub_name,
                        torch.ao.quantization.quantize_dynamic(nn.Sequential(getattr(la, sub_name)), qcfg, dtype=torch.qint8)[0],
                    )
    return tok, router_cpu, meta


class Qwen4BL10SlicedCPURouter81:
    """Zero-VRAM INT8 CPU SDK for Option 2 (`Qwen/Qwen3.5-4B` `layers[0..10]` + `tr81_route_exact_21`)."""

    def __init__(
        self,
        safetensors_path: Path = OUT_4B_SAFETENSORS,
        meta_path: Path = OUT_4B_META_JSON,
        table_json_path: Path = DEFAULT_TABLE_JSON,
        load_cards: bool = False,
        num_threads: int = 4,
        quant_mode: str = "w8a32",
    ) -> None:
        self.tok, self.model, self.meta = instantiate_4b_l10_cpu_router(
            safetensors_path, meta_path, quant_mode=quant_mode, num_threads=num_threads
        )
        self.p25 = np.array(self.meta["p25"], dtype=np.float32)
        self.p75 = np.array(self.meta["p75"], dtype=np.float32)
        self.table_meta = json.loads(table_json_path.read_text(encoding="utf-8"))
        self.rows = self.table_meta["rows"]
        self.cards = json.loads(DEFAULT_CARDS_JSON.read_text(encoding="utf-8")) if load_cards else None

    def route_prompt(self, prompt: str) -> RouteDecision:
        surf = compute_exact_surf_4([prompt])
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
        surf = compute_exact_surf_4(prompts)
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

    def get_few_shot_card(self, card_id: int) -> dict:
        if self.cards is None:
            self.cards = json.loads(DEFAULT_CARDS_JSON.read_text(encoding="utf-8"))
        return self.cards[card_id]


def eval_mode(quant_mode: str, te_p: list[str], te_z4: np.ndarray, te_surf: np.ndarray, p25: np.ndarray, p75: np.ndarray) -> dict:
    tok, router, _ = instantiate_4b_l10_cpu_router(OUT_4B_SAFETENSORS, OUT_4B_META_JSON, quant_mode=quant_mode, num_threads=4)
    preds = np.zeros((len(te_p), 4), dtype=np.float64)
    lats_ms: list[float] = []
    with torch.inference_mode():
        for p in te_p[:3]:
            eb = tok(p, return_tensors="pt", truncation=True, max_length=512)
            _ = router(eb.input_ids, eb.attention_mask, torch.from_numpy(te_surf[:1]))
        for i, p in enumerate(te_p):
            t0 = time.perf_counter()
            eb = tok(p, return_tensors="pt", truncation=True, max_length=512)
            zp = router(eb.input_ids, eb.attention_mask, torch.from_numpy(te_surf[i : i + 1]))
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
            preds[i] = zp[0].numpy()

    ls = sorted(lats_ms)
    t_true = (te_z4 > p25).astype(int) + (te_z4 >= p75).astype(int)
    t_pred = (preds > p25).astype(int) + (preds >= p75).astype(int)
    rs = [float(np.corrcoef(preds[:, j], te_z4[:, j])[0, 1]) for j in range(4)]
    del router
    return {
        "cpu_latency_ms": {
            "mean": round(float(np.mean(lats_ms)), 2),
            "p50": round(ls[len(ls) // 2], 2),
            "p95": round(ls[int(len(ls) * 0.95)], 2),
        },
        "exact_trit_acc": round(float(np.mean(t_true == t_pred)), 4),
        "cell81_acc": round(float(np.mean(np.all(t_true == t_pred, axis=1))), 4),
        "within_1_trit_acc": round(float(np.mean(np.abs(t_true - t_pred) <= 1)), 4),
        "opposite_pole_flip": round(float(np.mean(np.abs(t_true - t_pred) == 2)), 4),
        "mean_r": round(float(np.mean(rs)), 4),
        "axis_r": [round(x, 4) for x in rs],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    assert not torch.cuda.is_available(), "CUDA must be hidden (0 VRAM verification)!"
    if not args.skip_export or not OUT_4B_SAFETENSORS.exists():
        build_and_export_4b_l10_int8()

    orth = json.loads(b.ORTH_JSON.read_text(encoding="utf-8"))
    pca = json.loads(b.PCA_JSON.read_text(encoding="utf-8"))
    cal = np.load(b.CALIB_NPZ)
    exact = b.fuse_exact_4x21(orth, pca, cal)
    p25, p75 = exact["p25"], exact["p75"]
    corpora = load_all_corpora(exact)

    te_p = corpora["te_p"]
    te_z4 = corpora["te_z4"].astype(np.float64)
    te_surf = compute_exact_surf_4(te_p)

    print("Evaluating Option 2 (w8a8_per_channel) on LIMA-test (N=300)...", flush=True)
    res_w8a8 = eval_mode("w8a8_per_channel", te_p, te_z4, te_surf, p25, p75)
    print(f"  [Option 2 w8a8_per_channel] {res_w8a8}", flush=True)

    print("Evaluating Option 2 (w8a32) on LIMA-test (N=300)...", flush=True)
    res_w8a32 = eval_mode("w8a32", te_p, te_z4, te_surf, p25, p75)
    print(f"  [Option 2 w8a32] {res_w8a32}", flush=True)

    out = {
        "model": "Option 2: Direct safe_open INT8 Qwen3.5-4B L0..10 CPU Slice + tr81_route_exact_21",
        "safetensors_path": str(OUT_4B_SAFETENSORS),
        "safetensors_mb": round(OUT_4B_SAFETENSORS.stat().st_size / (1024 * 1024), 2),
        "gpu_vram_bytes": 0,
        "heldout_lima_test_300": {
            "w8a32": res_w8a32,
            "w8a8_per_channel": res_w8a8,
        },
    }
    OUT_4B_EVAL_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Option 2 evaluation -> {OUT_4B_EVAL_JSON}", flush=True)


if __name__ == "__main__":
    main()
