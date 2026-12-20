#!/usr/bin/env python3
"""
distill_qwen08b_l10_token_router.py — Option 1: Token-Level L3/L7/L10 Co-Distillation
of `Qwen/Qwen3.5-0.8B` (`layers[0..10]`, 11 layers) + Algebraically Foldable `1024x1024`
Embedding Subspace Adapter + Zero-VRAM INT8 CPU Export.

Mathematical & Stability Architecture:
  1. Exact 11-layer structural match (`layers[0..10]`: 3 DeltaNet -> L3 FullAttn -> 3 DeltaNet
     -> L7 FullAttn -> 3 DeltaNet L8..10) with `encoder.norm = nn.Identity()` and per-token
     unit-RMSNorm readout across `tap_layers = [1, 3, 5, 7, 8, 9, 10]` (7,168D).
  2. Foldable `1024 x 1024` linear embedding adapter (`W_emb = I_1024 + delta_emb`, frozen
     248,320-row `embed_tokens`) with muP `1/sqrt(d)` learning-rate scaling (`lr_emb = 3.5e-6`)
     so `sqrt(1024)*delta_emb` rotates smoothly without Step-1 embedding shock; algebraically
     folds `E' = E @ (I + delta_emb)^T` into `embed_q` at export (0 extra bytes, 0 extra FLOPs).
  3. Decoupled Multi-Granularity Teacher Supervision (Online RTX 4090 `Qwen/Qwen3.5-4B` `L0..10`):
     - Direct readout: `head_z4 (7168 -> 4)` + `head_surf (4 -> 4)` optimizing `z4` + smooth trit hit
     - Prompt-pooled exact Layer-10 head: `aux_pool23 (7168 -> 23)` matching `mean_17` + `z6`
     - Token-by-token Layer-10 head (`t >= 1`, masking `<bos>` sink): `aux_tok17 (7168 -> 17)`
       matching unit-RMSNormed `4B` `h10_rms[b, t, l10_channels]` standardized by true token stats
     - Token-by-token Full-Attention heads (`t >= 1`): `proj_l3 (1024 -> 2560)` & `proj_l7 (1024 -> 2560)`
  4. Strict Overfitting Guard: locks out `LIMA-test` (`N=300`) completely and logs train probe vs.
     unseen `val_lima` (`N=155`) and unseen `val_ext` (`N=2,000`) every half-epoch with early stopping.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from sklearn.model_selection import StratifiedShuffleSplit
from transformers import AutoConfig, AutoModel, AutoTokenizer

import exp1_build_zero_vram_router as b
from distill_qwen08b_cpu_router import (
    BASE_DIR,
    CACHE_DIR,
    compute_surf_4,
    install_dual_device_deltanet_patch,
    load_all_corpora,
    smooth_trit_hit_prob,
)

OUT_TOK_SAFETENSORS = BASE_DIR / "qwen08b_l10_tokdistill_int8_cpu.safetensors"
OUT_TOK_META_JSON = BASE_DIR / "qwen08b_l10_tokdistill_int8_meta.json"
OUT_TOK_REPORT_JSON = BASE_DIR / "qwen08b_l10_tokdistill_eval.json"

TAP_LAYERS_11 = [1, 3, 5, 7, 8, 9, 10]


# ---------------------------------------------------------------------------
# 1. Exact `safe_open` 11-Layer Slice Loaders (`encoder.norm = nn.Identity()`)
# ---------------------------------------------------------------------------

def extract_qwen35_slice_raw_norm(model_id: str, num_layers: int = 11) -> tuple[AutoTokenizer, nn.Module, dict]:
    install_dual_device_deltanet_patch()
    snap = Path(snapshot_download(model_id, local_files_only=True))
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    if getattr(tok, "bos_token_id", None) is not None and hasattr(tok, "add_bos_token"):
        tok.add_bos_token = True
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cfg_full = AutoConfig.from_pretrained(str(snap), local_files_only=True)
    tcfg = copy.deepcopy(getattr(cfg_full, "text_config", cfg_full))
    tcfg.num_hidden_layers = num_layers
    tcfg.layer_types = tcfg.layer_types[:num_layers]
    tcfg._attn_implementation = "sdpa"

    prefix = "model.language_model."
    idx_path = snap / "model.safetensors.index.json"
    sd: dict[str, torch.Tensor] = {}

    if idx_path.exists():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[tuple[str, str]]] = {}
        for k, shard in wm.items():
            if not k.startswith(prefix):
                continue
            ck = k[len(prefix) :]
            if ck.startswith("embed_tokens.") or (ck.startswith("layers.") and int(ck.split(".")[1]) < num_layers):
                shard_to_keys.setdefault(shard, []).append((k, ck))
        for shard, pairs in sorted(shard_to_keys.items()):
            with safe_open(str(snap / shard), framework="pt", device="cpu") as f:
                for k, ck in pairs:
                    sd[ck] = f.get_tensor(k)
    else:
        for sf in sorted(snap.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if not k.startswith(prefix):
                        continue
                    ck = k[len(prefix) :]
                    if ck.startswith("embed_tokens.") or (ck.startswith("layers.") and int(ck.split(".")[1]) < num_layers):
                        sd[ck] = f.get_tensor(k)

    encoder = AutoModel.from_config(tcfg)
    encoder.norm = nn.Identity()
    missing, unexpected = encoder.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, f"Slice load mismatch: {missing} / {unexpected}"
    return tok, encoder, {
        "snap": str(snap),
        "hidden_size": int(tcfg.hidden_size),
        "intermediate_size": int(tcfg.intermediate_size),
        "vocab_size": int(tcfg.vocab_size),
    }


# ---------------------------------------------------------------------------
# 2. Foldable Embedding Subspace Adapter + Decoupled Token/Prompt Student
# ---------------------------------------------------------------------------

class FoldableEmbeddingAdapter(nn.Module):
    def __init__(self, base_embed: nn.Embedding) -> None:
        super().__init__()
        self.weight = base_embed.weight
        self.weight.requires_grad_(False)
        d = self.weight.shape[1]
        self.delta_emb = nn.Parameter(torch.zeros(d, d, dtype=torch.float32))
        self.register_buffer("eye", torch.eye(d, dtype=torch.float32), persistent=False)

    def effective_matrix(self) -> torch.Tensor:
        return self.eye + self.delta_emb

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        raw = F.embedding(input_ids, self.weight)
        raw_f = raw.float()
        out_f = raw_f + F.linear(raw_f, self.delta_emb)
        return out_f.to(dtype=raw.dtype)


class TokenDistilledQwen08BRouter(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        tap_layers: list[int],
        hidden_size: int = 1024,
        teacher_hidden: int = 2560,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.encoder.embed_tokens = FoldableEmbeddingAdapter(self.encoder.embed_tokens)
        self.tap_layers = list(tap_layers)
        self.hidden_size = hidden_size
        self.feat_dim = len(self.tap_layers) * hidden_size
        self.idx_l3 = self.tap_layers.index(3)
        self.idx_l7 = self.tap_layers.index(7)

        # Runtime readout heads (exported to CPU INT8 safetensors)
        self.head_z4 = nn.Linear(self.feat_dim, 4, bias=True)
        self.head_surf = nn.Linear(4, 4, bias=False)

        # Training-only dense distillation heads (dropped at export -> 0 extra CPU FLOPs!)
        self.aux_pool23 = nn.Linear(self.feat_dim, 23, bias=True)
        self.aux_tok17 = nn.Linear(self.feat_dim, 17, bias=True)
        self.proj_l3 = nn.Linear(hidden_size, teacher_hidden, bias=False)
        self.proj_l7 = nn.Linear(hidden_size, teacher_hidden, bias=False)

        self.register_buffer("tok17_mean", torch.zeros(17, dtype=torch.float32))
        self.register_buffer("tok17_std", torch.ones(17, dtype=torch.float32))

    def forward_tokens(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hs = out.hidden_states
        parts = []
        for l_idx in self.tap_layers:
            hl = hs[l_idx + 1].to(torch.float32)
            parts.append(hl * torch.rsqrt(hl.pow(2).mean(dim=-1, keepdim=True) + 1e-6))
        u_tok = torch.cat(parts, dim=-1)  # [B, T, 7168]
        return u_tok, parts[self.idx_l3], parts[self.idx_l7]

    def forward_train(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, surf_4: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_tok, u_l3, u_l7 = self.forward_tokens(input_ids, attention_mask)
        mf = attention_mask.unsqueeze(-1).to(torch.float32)
        pooled_u = (u_tok * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

        pred_z4 = self.head_z4(pooled_u) + self.head_surf(surf_4)
        pred_pool23 = self.aux_pool23(pooled_u)
        pred_tok17 = self.aux_tok17(u_tok)
        p_l3 = self.proj_l3(u_l3)
        p_l7 = self.proj_l7(u_l7)
        return pred_z4, pred_pool23, pred_tok17, p_l3, p_l7

    @torch.no_grad()
    def pool_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        u_tok, _, _ = self.forward_tokens(input_ids, attention_mask)
        mf = attention_mask.unsqueeze(-1).to(torch.float32)
        return (u_tok * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

    @torch.no_grad()
    def forward_eval(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, surf_4: torch.Tensor
    ) -> torch.Tensor:
        pooled_u = self.pool_hidden(input_ids, attention_mask)
        return self.head_z4(pooled_u) + self.head_surf(surf_4)


def non_bos_token_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Masks out padding AND `t=0` `<bos>` attention-sink token whenever sequence length > 1."""
    tm = attention_mask.clone().to(torch.bool)
    if tm.shape[1] > 1:
        has_more = tm[:, 1:].any(dim=1)
        tm[has_more, 0] = False
    return tm


# ---------------------------------------------------------------------------
# 3. Closed-Form Streaming GPU Token + Prompt Ridge Warm-Start (Step 0)
# ---------------------------------------------------------------------------

@torch.no_grad()
def warmstart_all_heads_gpu(
    student: TokenDistilledQwen08BRouter,
    teacher_enc: nn.Module,
    l10_idx_gpu: torch.Tensor,
    lima_fit_ids: list[list[int]],
    lima_fit_surf: np.ndarray,
    lima_fit_z4: np.ndarray,
    st_ids: list[list[int]],
    st_surf: np.ndarray,
    st_z4: np.ndarray,
    tp_ids: list[list[int]],
    tp_surf: np.ndarray,
    tp_z4: np.ndarray,
    tp_aux23: np.ndarray,
    tp_sw: np.ndarray,
    pad_id: int,
    dev: torch.device,
    warmstart_token_heads: bool = True,
) -> None:
    student.eval()
    D = student.feat_dim
    H0 = student.hidden_size
    Ht = 2560
    rng = np.random.default_rng(42)

    if warmstart_token_heads:
        teacher_enc.eval()
        sub_ext = rng.choice(len(tp_ids), size=min(4200, len(tp_ids)), replace=False)
        tok_seqs = lima_fit_ids + [tp_ids[int(i)] for i in sub_ext]
        tok_seqs = [tok_seqs[int(i)] for i in np.argsort([len(x) for x in tok_seqs])]

        # Pass 1a: accumulate per-token mean/std of unit-RMSNormed teacher L10[l10_channels] on t >= 1
        sum_y = torch.zeros(17, dtype=torch.float64, device=dev)
        sum_y2 = torch.zeros(17, dtype=torch.float64, device=dev)
        cnt_tok = 0
        for s in range(0, min(1024, len(tok_seqs)), 32):
            seqs = tok_seqs[s : s + 32]
            ml = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
            msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
            for ri, sq in enumerate(seqs):
                ids[ri, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                msk[ri, : len(sq)] = 1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tout = teacher_enc(input_ids=ids, attention_mask=msk, output_hidden_states=False, use_cache=False)
            th = tout.last_hidden_state.float()
            th_rms17 = (th * torch.rsqrt(th.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).index_select(-1, l10_idx_gpu)
            tm = non_bos_token_mask(msk)
            yv = th_rms17[tm].to(torch.float64)
            sum_y += yv.sum(dim=0)
            sum_y2 += (yv * yv).sum(dim=0)
            cnt_tok += int(yv.shape[0])

        mu_tok = (sum_y / max(1, cnt_tok)).to(torch.float32)
        var_tok = (sum_y2 / max(1, cnt_tok) - (sum_y / max(1, cnt_tok)).pow(2)).clamp(min=1e-6)
        sd_tok = var_tok.sqrt().to(torch.float32)
        student.tok17_mean.copy_(mu_tok)
        student.tok17_std.copy_(sd_tok)

        # Pass 1b: solve `aux_tok17`, `proj_l3`, `proj_l7` on ~450,000 non-BOS tokens
        XtX_17 = torch.zeros((D + 1, D + 1), dtype=torch.float64, device=dev)
        XtY_17 = torch.zeros((D + 1, 17), dtype=torch.float64, device=dev)
        XtX_3 = torch.zeros((H0, H0), dtype=torch.float64, device=dev)
        XtY_3 = torch.zeros((H0, Ht), dtype=torch.float64, device=dev)
        XtX_7 = torch.zeros((H0, H0), dtype=torch.float64, device=dev)
        XtY_7 = torch.zeros((H0, Ht), dtype=torch.float64, device=dev)
        n_tok_solved = 0

        for s in range(0, len(tok_seqs), 32):
            seqs = tok_seqs[s : s + 32]
            ml = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
            msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
            for ri, sq in enumerate(seqs):
                ids[ri, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                msk[ri, : len(sq)] = 1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tout = teacher_enc(input_ids=ids, attention_mask=msk, output_hidden_states=True, use_cache=False)
                u_tok, u_l3, u_l7 = student.forward_tokens(ids, msk)

            th = tout.last_hidden_state.float()
            th_rms17 = (th * torch.rsqrt(th.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).index_select(-1, l10_idx_gpu)
            th17_std = ((th_rms17 - mu_tok.view(1, 1, 17)) / sd_tok.view(1, 1, 17)).clamp(-6.0, 6.0)

            th3 = tout.hidden_states[4].float()
            th3 = th3 * torch.rsqrt(th3.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            th7 = tout.hidden_states[8].float()
            th7 = th7 * torch.rsqrt(th7.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

            tm = non_bos_token_mask(msk)
            uv = u_tok[tm].to(torch.float64)
            ones = torch.ones((uv.shape[0], 1), dtype=torch.float64, device=dev)
            u_aug = torch.cat([uv, ones], dim=1)
            XtX_17.addmm_(u_aug.T, u_aug)
            XtY_17.addmm_(u_aug.T, th17_std[tm].to(torch.float64))

            u3v = u_l3[tm].to(torch.float64)
            XtX_3.addmm_(u3v.T, u3v)
            XtY_3.addmm_(u3v.T, th3[tm].to(torch.float64))

            u7v = u_l7[tm].to(torch.float64)
            XtX_7.addmm_(u7v.T, u7v)
            XtY_7.addmm_(u7v.T, th7[tm].to(torch.float64))
            n_tok_solved += int(uv.shape[0])

        reg17 = torch.eye(D + 1, dtype=torch.float64, device=dev) * 2500.0
        reg17[D, D] = 1.0
        W17 = torch.linalg.solve(XtX_17 + reg17, XtY_17).to(torch.float32)
        student.aux_tok17.weight.copy_(W17[:D].T)
        student.aux_tok17.bias.copy_(W17[D])

        regp = torch.eye(H0, dtype=torch.float64, device=dev) * 1500.0
        W3 = torch.linalg.solve(XtX_3 + regp, XtY_3).to(torch.float32)
        W7 = torch.linalg.solve(XtX_7 + regp, XtY_7).to(torch.float32)
        student.proj_l3.weight.copy_(W3.T)
        student.proj_l7.weight.copy_(W7.T)
        del XtX_17, XtY_17, XtX_3, XtY_3, XtX_7, XtY_7, W17, W3, W7
        torch.cuda.empty_cache()

    # Pass 2: Prompt-level Ridge on 34,000 prompts (4x lima_fit + steered_2k + 28,500 external)
    sub_tp = rng.choice(len(tp_ids), size=min(28500, len(tp_ids)), replace=False)
    p_ids = lima_fit_ids * 4 + st_ids + [tp_ids[int(i)] for i in sub_tp]
    p_surf = np.vstack([np.tile(lima_fit_surf, (4, 1)), st_surf, tp_surf[sub_tp]])
    p_z4 = np.vstack([np.tile(lima_fit_z4, (4, 1)), st_z4, tp_z4[sub_tp]])
    p_sw = np.concatenate([
        np.full(len(lima_fit_ids) * 4, 2.2, dtype=np.float32),
        np.full(len(st_ids), 0.70, dtype=np.float32),
        tp_sw[sub_tp] * 0.95,
    ])
    n_non_tp = len(lima_fit_ids) * 4 + len(st_ids)
    p_aux = np.vstack([np.zeros((n_non_tp, 23), dtype=np.float32), tp_aux23[sub_tp]])
    p_has_aux = np.concatenate([np.zeros(n_non_tp, dtype=np.float32), np.ones(len(sub_tp), dtype=np.float32)])

    order = np.argsort([len(x) for x in p_ids])
    H_cpu = np.empty((len(p_ids), D), dtype=np.float32)
    for s in range(0, len(p_ids), 64):
        bidx = order[s : s + 64]
        seqs = [p_ids[int(i)] for i in bidx]
        ml = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
        for ri, sq in enumerate(seqs):
            ids[ri, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
            msk[ri, : len(sq)] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hp = student.pool_hidden(ids, msk)
        H_cpu[bidx] = hp.cpu().numpy()

    H_g = torch.from_numpy(H_cpu).to(dev)
    S_g = torch.from_numpy(p_surf).to(dev)
    Y4_g = torch.from_numpy(p_z4).to(dev)
    sw_g = torch.from_numpy(p_sw).to(dev).unsqueeze(1)
    ones_g = torch.ones((len(p_ids), 1), dtype=torch.float32, device=dev)

    X4_g = torch.cat([H_g, S_g, ones_g], dim=1)
    reg4 = torch.eye(D + 5, dtype=torch.float32, device=dev) * 180.0
    reg4[D : D + 4, D : D + 4] = torch.eye(4, device=dev) * 6.0
    reg4[D + 4, D + 4] = 1e-3
    W4_aug = torch.linalg.solve(X4_g.T @ (sw_g * X4_g) + reg4, X4_g.T @ (sw_g * Y4_g))
    student.head_z4.weight.copy_(W4_aug[:D].T)
    student.head_surf.weight.copy_(W4_aug[D : D + 4].T)
    student.head_z4.bias.copy_(W4_aug[D + 4])

    if warmstart_token_heads:
        aux_m = torch.from_numpy(p_has_aux).to(dev).unsqueeze(1) * sw_g
        Yaux_g = torch.from_numpy(p_aux).to(dev)
        Xa_g = torch.cat([H_g, ones_g], dim=1)
        rega = torch.eye(D + 1, dtype=torch.float32, device=dev) * 180.0
        rega[D, D] = 1e-3
        Wa_aug = torch.linalg.solve(Xa_g.T @ (aux_m * Xa_g) + rega, Xa_g.T @ (aux_m * Yaux_g))
        student.aux_pool23.weight.copy_(Wa_aug[:D].T)
        student.aux_pool23.bias.copy_(Wa_aug[D])
        del Xa_g, Wa_aug, Yaux_g

    del H_g, S_g, Y4_g, X4_g, W4_aug
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 4. Evaluation Helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_student_gpu(
    student: TokenDistilledQwen08BRouter,
    tok_ids_list: list[list[int]],
    surf_arr: np.ndarray,
    z4_true: np.ndarray,
    p25: np.ndarray,
    p75: np.ndarray,
    pad_id: int,
    dev: torch.device,
) -> tuple[np.ndarray, dict]:
    student.eval()
    n = len(z4_true)
    preds = np.zeros((n, 4), dtype=np.float64)
    order = np.argsort([len(x) for x in tok_ids_list])
    for s in range(0, n, 48):
        bidx = order[s : s + 48]
        seqs = [tok_ids_list[int(i)] for i in bidx]
        ml = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
        for ri, sq in enumerate(seqs):
            ids[ri, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
            msk[ri, : len(sq)] = 1
        sf = torch.from_numpy(surf_arr[bidx]).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zp = student.forward_eval(ids, msk, sf)
        preds[bidx] = zp.float().cpu().numpy()

    t_true = (z4_true > p25).astype(int) + (z4_true >= p75).astype(int)
    t_pred = (preds > p25).astype(int) + (preds >= p75).astype(int)
    rs = [float(np.corrcoef(preds[:, j], z4_true[:, j])[0, 1]) for j in range(4)]
    huber = float(
        F.smooth_l1_loss(
            torch.from_numpy(preds.astype(np.float32)),
            torch.from_numpy(z4_true.astype(np.float32)),
            beta=0.06,
        ).item()
    )
    metrics = {
        "exact_trit_acc": round(float(np.mean(t_true == t_pred)), 4),
        "cell81_acc": round(float(np.mean(np.all(t_true == t_pred, axis=1))), 4),
        "within_1_trit_acc": round(float(np.mean(np.abs(t_true - t_pred) <= 1)), 4),
        "opposite_pole_flip": round(float(np.mean(np.abs(t_true - t_pred) == 2)), 4),
        "mean_r": round(float(np.mean(rs)), 4),
        "axis_r": [round(x, 4) for x in rs],
        "huber_z4": round(huber, 5),
    }
    return preds, metrics


# ---------------------------------------------------------------------------
# 5. Token-Level Online Co-Distillation Loop with Strict Overfitting Guard
# ---------------------------------------------------------------------------

def train_token_distilled_student(
    student: TokenDistilledQwen08BRouter,
    teacher_enc: nn.Module,
    l10_idx_gpu: torch.Tensor,
    lima_fit_ids: list[list[int]],
    lima_fit_surf: np.ndarray,
    lima_fit_z4: np.ndarray,
    st_ids: list[list[int]],
    st_surf: np.ndarray,
    st_z4: np.ndarray,
    tp_ids_tr: list[list[int]],
    tp_surf_tr: np.ndarray,
    tp_z4_tr: np.ndarray,
    tp_aux23_tr: np.ndarray,
    tp_sw_tr: np.ndarray,
    train_probe_ids: list[list[int]],
    train_probe_surf: np.ndarray,
    train_probe_z4: np.ndarray,
    val_lima_ids: list[list[int]],
    val_lima_surf: np.ndarray,
    val_lima_z4: np.ndarray,
    val_ext_ids: list[list[int]],
    val_ext_surf: np.ndarray,
    val_ext_z4: np.ndarray,
    p25: np.ndarray,
    p75: np.ndarray,
    pad_id: int,
    epochs: int = 4,
    ext_per_epoch: int = 45000,
    batch_size: int = 32,
    lr: float = 2.8e-5,
) -> tuple[dict, list[dict]]:
    dev = torch.device("cuda:0")
    student.to(dev)
    student.encoder.to(torch.bfloat16)
    student.encoder.embed_tokens.delta_emb.data = student.encoder.embed_tokens.delta_emb.data.float()
    teacher_enc.to(device=dev, dtype=torch.bfloat16).eval()
    for p in teacher_enc.parameters():
        p.requires_grad_(False)

    t_ws = time.perf_counter()
    warmstart_all_heads_gpu(
        student, teacher_enc, l10_idx_gpu,
        lima_fit_ids, lima_fit_surf, lima_fit_z4,
        st_ids, st_surf, st_z4,
        tp_ids_tr, tp_surf_tr, tp_z4_tr, tp_aux23_tr, tp_sw_tr,
        pad_id, dev, warmstart_token_heads=True,
    )

    _, tr0 = eval_student_gpu(student, train_probe_ids, train_probe_surf, train_probe_z4, p25, p75, pad_id, dev)
    _, vl0 = eval_student_gpu(student, val_lima_ids, val_lima_surf, val_lima_z4, p25, p75, pad_id, dev)
    _, ve0 = eval_student_gpu(student, val_ext_ids, val_ext_surf, val_ext_z4, p25, p75, pad_id, dev)

    def _comp_score(vl: dict, ve: dict) -> float:
        s_l = vl["exact_trit_acc"] + 0.45 * vl["mean_r"] - 0.15 * vl["huber_z4"]
        s_e = ve["exact_trit_acc"] + 0.45 * ve["mean_r"] - 0.15 * ve["huber_z4"]
        return 0.65 * s_l + 0.35 * s_e

    best_score = _comp_score(vl0, ve0)
    best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    best_summary = {"step_label": "step_0_warmstart", "train_probe": tr0, "val_lima": vl0, "val_ext": ve0}
    history: list[dict] = [copy.deepcopy(best_summary)]

    print(
        f"  [Step 0 Warmstart ({time.perf_counter()-t_ws:.1f}s)] "
        f"train={tr0['exact_trit_acc']:.4f}(r={tr0['mean_r']:.4f}) | "
        f"val_lima={vl0['exact_trit_acc']:.4f}(c81={vl0['cell81_acc']:.4f}, r={vl0['mean_r']:.4f}, hub={vl0['huber_z4']:.4f}) | "
        f"val_ext={ve0['exact_trit_acc']:.4f}(r={ve0['mean_r']:.4f}, hub={ve0['huber_z4']:.4f})",
        flush=True,
    )

    p25_g = torch.from_numpy(p25.astype(np.float32)).to(dev).unsqueeze(0)
    p75_g = torch.from_numpy(p75.astype(np.float32)).to(dev).unsqueeze(0)
    mu_tok = student.tok17_mean.view(1, 1, 17)
    sd_tok = student.tok17_std.view(1, 1, 17)

    emb_delta_params = [student.encoder.embed_tokens.delta_emb]
    enc_layer_params = [p for n, p in student.encoder.named_parameters() if p.requires_grad and "delta_emb" not in n]
    readout_params = list(student.head_z4.parameters()) + list(student.head_surf.parameters())
    aux_params = (
        list(student.aux_pool23.parameters())
        + list(student.aux_tok17.parameters())
        + list(student.proj_l3.parameters())
        + list(student.proj_l7.parameters())
    )

    n_ep_rows = len(lima_fit_ids) * 4 + len(st_ids) + min(ext_per_epoch, len(tp_ids_tr))
    grad_accum = 2
    n_micro_per_ep = (n_ep_rows + batch_size - 1) // batch_size
    n_steps_per_ep = (n_micro_per_ep + grad_accum - 1) // grad_accum
    total_steps = epochs * n_steps_per_ep
    warmup_steps = max(25, int(0.06 * total_steps))

    # muP 1/sqrt(1024) scaling on 1024x1024 `delta_emb` (`3.5e-6`) avoids embedding shock!
    opt = torch.optim.AdamW(
        [
            {"params": emb_delta_params, "lr": 3.5e-6, "weight_decay": 4e-2},
            {"params": enc_layer_params, "lr": lr, "weight_decay": 1.2e-2},
            {"params": readout_params, "lr": lr * 1.25, "weight_decay": 3e-3},
            {"params": aux_params, "lr": lr * 1.4, "weight_decay": 3e-3},
        ]
    )

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.20 + 0.80 * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    rng = np.random.default_rng(20261207)
    n_non_tp = len(lima_fit_ids) * 4 + len(st_ids)
    fixed_ids = lima_fit_ids * 4 + st_ids
    fixed_surf = np.vstack([np.tile(lima_fit_surf, (4, 1)), st_surf])
    fixed_z4 = np.vstack([np.tile(lima_fit_z4, (4, 1)), st_z4])
    fixed_aux = np.zeros((n_non_tp, 23), dtype=np.float32)
    fixed_has_aux = np.zeros(n_non_tp, dtype=np.float32)
    fixed_sw = np.concatenate([
        np.full(len(lima_fit_ids) * 4, 2.1, dtype=np.float32),
        np.full(len(st_ids), 0.70, dtype=np.float32),
    ])

    no_improve_count = 0
    stop_early = False

    for ep in range(epochs):
        if stop_early:
            break
        t_ep = time.perf_counter()
        student.train()

        # Draw a fresh 45k external subset each epoch -> covers ~95% of 102k pool while preventing memorization
        ext_draw = rng.choice(len(tp_ids_tr), size=min(ext_per_epoch, len(tp_ids_tr)), replace=False)
        ep_ids = fixed_ids + [tp_ids_tr[int(i)] for i in ext_draw]
        ep_surf = np.vstack([fixed_surf, tp_surf_tr[ext_draw]])
        ep_z4 = np.vstack([fixed_z4, tp_z4_tr[ext_draw]])
        ep_aux = np.vstack([fixed_aux, tp_aux23_tr[ext_draw]])
        ep_has_aux = np.concatenate([fixed_has_aux, np.ones(len(ext_draw), dtype=np.float32)])
        ep_sw_base = np.concatenate([fixed_sw, tp_sw_tr[ext_draw] * 0.95])

        d25 = np.abs(ep_z4 - p25[None, :]).min(axis=1)
        d75 = np.abs(ep_z4 - p75[None, :]).min(axis=1)
        eff_sw = ep_sw_base * np.where(np.minimum(d25, d75) < 0.22, 1.55, 1.0).astype(np.float32)

        ep_lens = np.array([len(x) for x in ep_ids], dtype=np.int32) + rng.integers(-12, 13, size=len(ep_ids))
        perm = np.argsort(ep_lens)
        batches = [perm[s : s + batch_size] for s in range(0, len(perm), batch_size)]
        rng.shuffle(batches)

        eval_every = max(1, len(batches) // 2)
        run_tot, run_tok17, run_l37, run_z4 = 0.0, 0.0, 0.0, 0.0
        opt.zero_grad(set_to_none=True)

        for step_i, bidx in enumerate(batches):
            max_b_len = max(len(ep_ids[int(i)]) for i in bidx)
            sub_chunks = [bidx[: len(bidx) // 2], bidx[len(bidx) // 2 :]] if (max_b_len > 300 and len(bidx) > 16) else [bidx]
            sw_batch_mean = float(eff_sw[bidx].mean())

            b_tot_val, b_tok17_val, b_l37_val, b_z4_val = 0.0, 0.0, 0.0, 0.0
            for sub_idx in sub_chunks:
                if len(sub_idx) == 0:
                    continue
                frac = len(sub_idx) / len(bidx)
                seqs = [ep_ids[int(i)] for i in sub_idx]
                ml = max(len(x) for x in seqs)
                ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
                msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
                for ri, sq in enumerate(seqs):
                    ids[ri, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                    msk[ri, : len(sq)] = 1

                sf = torch.from_numpy(ep_surf[sub_idx]).to(dev)
                yz4 = torch.from_numpy(ep_z4[sub_idx]).to(dev)
                yaux = torch.from_numpy(ep_aux[sub_idx]).to(dev)
                maux = torch.from_numpy(ep_has_aux[sub_idx]).to(dev).unsqueeze(1)
                sw_n = (torch.from_numpy(eff_sw[sub_idx]).to(dev) / sw_batch_mean).unsqueeze(1)
                t_true = (yz4 > p25_g).long() + (yz4 >= p75_g).long()

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    tout = teacher_enc(input_ids=ids, attention_mask=msk, output_hidden_states=True, use_cache=False)
                    th = tout.last_hidden_state.float()
                    th_rms17 = (th * torch.rsqrt(th.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).index_select(-1, l10_idx_gpu)
                    th17_std = ((th_rms17 - mu_tok) / sd_tok).clamp(-6.0, 6.0)
                    th3 = tout.hidden_states[4].float()
                    th3 = th3 * torch.rsqrt(th3.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    th7 = tout.hidden_states[8].float()
                    th7 = th7 * torch.rsqrt(th7.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred_z4, pred_pool23, pred_tok17, p_l3, p_l7 = student.forward_train(ids, msk, sf)

                pred_z4 = pred_z4.float()
                pred_pool23 = pred_pool23.float()
                pred_tok17 = pred_tok17.float()
                p_l3 = p_l3.float()
                p_l7 = p_l7.float()

                # 1. Token-by-token Layer-10 loss on non-BOS tokens (`t >= 1`)
                tm = non_bos_token_mask(msk).float().unsqueeze(-1) * sw_n.unsqueeze(-1)
                tok_denom = tm.sum().clamp(min=1.0)
                l_tok17 = (F.smooth_l1_loss(pred_tok17, th17_std, reduction="none", beta=0.12) * tm).sum() / (tok_denom * 17.0)

                # 2. Token-by-token Full-Attention L3 & L7 cosine alignment on non-BOS tokens
                cos_l3 = 1.0 - F.cosine_similarity(p_l3, th3, dim=-1, eps=1e-6)
                cos_l7 = 1.0 - F.cosine_similarity(p_l7, th7, dim=-1, eps=1e-6)
                l_l37 = (0.5 * (cos_l3 + cos_l7).unsqueeze(-1) * tm).sum() / tok_denom

                # 3. Prompt-pooled exact 23D Layer-10 (`mean_17` + `z6`) loss
                if float(maux.sum().item()) > 0:
                    l_p23 = (F.smooth_l1_loss(pred_pool23, yaux, reduction="none", beta=0.12) * maux * sw_n).sum() / (maux.sum() * 23.0 + 1e-6)
                else:
                    l_p23 = pred_z4.sum() * 0.0

                # 4. Direct prompt-level `z4` + smooth trit hit + ordinal threshold BCE
                l_hub = (F.smooth_l1_loss(pred_z4, yz4, reduction="none", beta=0.05) * sw_n).mean()
                l_hit = ((1.0 - smooth_trit_hit_prob(pred_z4, t_true, p25_g, p75_g, tau=10.5)) * sw_n).mean()
                b25 = F.binary_cross_entropy_with_logits(8.5 * (pred_z4 - p25_g), (yz4 > p25_g).float(), reduction="none")
                b75 = F.binary_cross_entropy_with_logits(8.5 * (pred_z4 - p75_g), (yz4 >= p75_g).float(), reduction="none")
                l_bce = (0.5 * (b25 + b75) * sw_n).mean()
                l_z4 = l_hub + 0.45 * l_hit + 0.20 * l_bce

                loss = l_z4 + 0.22 * l_p23 + 0.30 * l_tok17 + 0.20 * l_l37
                (loss * (frac / grad_accum)).backward()

                b_tot_val += float(loss.item()) * frac
                b_tok17_val += float(l_tok17.item()) * frac
                b_l37_val += float(l_l37.item()) * frac
                b_z4_val += float(l_z4.item()) * frac

            run_tot += b_tot_val
            run_tok17 += b_tok17_val
            run_l37 += b_l37_val
            run_z4 += b_z4_val

            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(batches):
                torch.nn.utils.clip_grad_norm_(enc_layer_params + emb_delta_params + readout_params + aux_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            if (step_i + 1) % eval_every == 0 or (step_i + 1) == len(batches):
                _, tr_m = eval_student_gpu(student, train_probe_ids, train_probe_surf, train_probe_z4, p25, p75, pad_id, dev)
                _, vl_m = eval_student_gpu(student, val_lima_ids, val_lima_surf, val_lima_z4, p25, p75, pad_id, dev)
                _, ve_m = eval_student_gpu(student, val_ext_ids, val_ext_surf, val_ext_z4, p25, p75, pad_id, dev)
                student.train()

                sc = _comp_score(vl_m, ve_m)
                delta_norm = float(student.encoder.embed_tokens.delta_emb.detach().norm().item())
                denom_s = step_i + 1
                lbl = f"ep{ep+1}_step{step_i+1}"
                tag = ""
                if sc > best_score + 1e-5:
                    best_score = sc
                    best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                    best_summary = {
                        "step_label": lbl,
                        "epoch": round(ep + (step_i + 1) / len(batches), 2),
                        "train_losses": {
                            "total": round(run_tot / denom_s, 4),
                            "tok17": round(run_tok17 / denom_s, 4),
                            "l3_l7": round(run_l37 / denom_s, 4),
                            "z4": round(run_z4 / denom_s, 4),
                        },
                        "emb_delta_frob": round(delta_norm, 4),
                        "train_probe": tr_m,
                        "val_lima": vl_m,
                        "val_ext": ve_m,
                    }
                    no_improve_count = 0
                    tag = " *BEST*"
                else:
                    no_improve_count += 1
                    tag = f" (no_imp={no_improve_count}/3)"

                rec = {
                    "step_label": lbl,
                    "epoch": round(ep + (step_i + 1) / len(batches), 2),
                    "train_losses": {
                        "total": round(run_tot / denom_s, 4),
                        "tok17": round(run_tok17 / denom_s, 4),
                        "l3_l7": round(run_l37 / denom_s, 4),
                        "z4": round(run_z4 / denom_s, 4),
                    },
                    "emb_delta_frob": round(delta_norm, 4),
                    "train_probe": tr_m,
                    "val_lima": vl_m,
                    "val_ext": ve_m,
                    "composite_val_score": round(sc, 5),
                }
                history.append(rec)

                gen_gap = tr_m["exact_trit_acc"] - vl_m["exact_trit_acc"]
                print(
                    f"  [Ep {ep+1}/{epochs} {step_i+1}/{len(batches)} ({time.perf_counter()-t_ep:.1f}s)] "
                    f"loss={run_tot/denom_s:.4f}(tok17={run_tok17/denom_s:.4f}, l37={run_l37/denom_s:.4f}) "
                    f"| train={tr_m['exact_trit_acc']:.4f}(r={tr_m['mean_r']:.4f}) "
                    f"| val_lima={vl_m['exact_trit_acc']:.4f}(c81={vl_m['cell81_acc']:.4f}, r={vl_m['mean_r']:.4f}, hub={vl_m['huber_z4']:.4f}) "
                    f"| val_ext={ve_m['exact_trit_acc']:.4f}(r={ve_m['mean_r']:.4f}, hub={ve_m['huber_z4']:.4f}) "
                    f"| gap={gen_gap:+.4f} | ||dE||={delta_norm:.3f}{tag}",
                    flush=True,
                )

                if no_improve_count >= 3:
                    print("  [Overfitting Guard] Validation plateaued for 3 checkpoints; restoring best checkpoint!", flush=True)
                    stop_early = True
                    break

    student.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})

    # Check if closed-form Ridge refit of `(head_z4, head_surf)` on the best distilled encoder improves unseen val!
    saved_w4 = student.head_z4.weight.detach().clone()
    saved_b4 = student.head_z4.bias.detach().clone()
    saved_ws = student.head_surf.weight.detach().clone()
    warmstart_all_heads_gpu(
        student, teacher_enc, l10_idx_gpu,
        lima_fit_ids, lima_fit_surf, lima_fit_z4,
        st_ids, st_surf, st_z4,
        tp_ids_tr, tp_surf_tr, tp_z4_tr, tp_aux23_tr, tp_sw_tr,
        pad_id, dev, warmstart_token_heads=False,
    )
    _, vl_ref = eval_student_gpu(student, val_lima_ids, val_lima_surf, val_lima_z4, p25, p75, pad_id, dev)
    _, ve_ref = eval_student_gpu(student, val_ext_ids, val_ext_surf, val_ext_z4, p25, p75, pad_id, dev)
    if _comp_score(vl_ref, ve_ref) > best_score + 1e-5:
        _, tr_ref = eval_student_gpu(student, train_probe_ids, train_probe_surf, train_probe_z4, p25, p75, pad_id, dev)
        best_summary["step_label"] += "+ridge_refit"
        best_summary["train_probe"] = tr_ref
        best_summary["val_lima"] = vl_ref
        best_summary["val_ext"] = ve_ref
        print(f"  [Post-Distill Ridge Refit] Improved unseen val -> val_lima={vl_ref['exact_trit_acc']:.4f}, val_ext={ve_ref['exact_trit_acc']:.4f}", flush=True)
    else:
        with torch.no_grad():
            student.head_z4.weight.copy_(saved_w4)
            student.head_z4.bias.copy_(saved_b4)
            student.head_surf.weight.copy_(saved_ws)

    return best_summary, history


# ---------------------------------------------------------------------------
# 6. Folded Embedding + Head INT8 Export
# ---------------------------------------------------------------------------

@torch.no_grad()
def export_folded_int8_safetensors(
    student: TokenDistilledQwen08BRouter,
    observed_token_ids: set[int],
    tok: AutoTokenizer,
    out_safetensors: Path,
    out_meta: Path,
    num_layers: int,
    p25: np.ndarray,
    p75: np.ndarray,
) -> int:
    dev = next(student.parameters()).device
    w_eff = student.encoder.embed_tokens.effective_matrix().to(device=dev, dtype=torch.float32)
    emb_raw = student.encoder.embed_tokens.weight.to(device=dev, dtype=torch.float32)
    emb_folded = (emb_raw @ w_eff.T).cpu()
    vocab_sz, hid_sz = emb_folded.shape

    keep_ids = set(observed_token_ids)
    for tok_str, tid in tok.get_vocab().items():
        if tid < vocab_sz:
            s = tok.convert_tokens_to_string([tok_str])
            if s and all(ord(c) < 256 for c in s):
                keep_ids.add(int(tid))

    sorted_keep = sorted(keep_ids)
    n_keep = len(sorted_keep)
    n_fallback = 256
    id_remap = torch.empty(vocab_sz, dtype=torch.int32)
    for tid in range(vocab_sz):
        id_remap[tid] = n_keep + ((tid * 2654435761) & 255)
    for new_i, tid in enumerate(sorted_keep):
        id_remap[tid] = new_i

    emb_compact = torch.zeros((n_keep + n_fallback, hid_sz), dtype=torch.float32)
    emb_compact[:n_keep] = emb_folded[torch.tensor(sorted_keep, dtype=torch.long)]
    unkept = [t for t in range(vocab_sz) if t not in keep_ids]
    if unkept:
        ut = torch.tensor(unkept, dtype=torch.long)
        fb_idx = (ut * 2654435761) & 255
        counts = torch.bincount(fb_idx, minlength=n_fallback).clamp(min=1).unsqueeze(1).float()
        fb_sum = torch.zeros((n_fallback, hid_sz), dtype=torch.float32)
        fb_sum.index_add_(0, fb_idx, emb_folded[ut])
        emb_compact[n_keep:] = fb_sum / counts

    emb_scale = (emb_compact.abs().amax(dim=1).clamp(min=1e-7) / 127.0).to(torch.float16)
    emb_q = torch.clamp(torch.round(emb_compact / emb_scale.float().unsqueeze(1)), -127, 127).to(torch.int8)

    export_tensors: dict[str, torch.Tensor] = {
        "embed_q": emb_q.contiguous(),
        "embed_scale": emb_scale.contiguous(),
        "id_remap": id_remap.contiguous(),
        "head_z4.weight": student.head_z4.weight.detach().cpu().float().contiguous(),
        "head_z4.bias": student.head_z4.bias.detach().cpu().float().contiguous(),
        "head_surf.weight": student.head_surf.weight.detach().cpu().float().contiguous(),
    }

    sd_cpu = {k: v.detach().cpu().to(torch.float32) for k, v in student.state_dict().items()}
    for k, v in sd_cpu.items():
        if not k.startswith("encoder.layers."):
            continue
        if k.endswith(".weight") and v.ndim == 2 and v.shape[0] >= 16 and v.shape[1] >= 64:
            w_sc = (v.abs().amax(dim=1).clamp(min=1e-7) / 127.0).to(torch.float32)
            w_q = torch.clamp(torch.round(v / w_sc.unsqueeze(1)), -127, 127).to(torch.int8)
            export_tensors[f"{k}.int8"] = w_q.contiguous()
            export_tensors[f"{k}.scale"] = w_sc.contiguous()
        else:
            export_tensors[k] = v.contiguous()

    save_file(export_tensors, str(out_safetensors))
    meta = {
        "model_id": "Qwen/Qwen3.5-0.8B",
        "num_layers": num_layers,
        "tap_layers": student.tap_layers,
        "hidden_size": hid_sz,
        "raw_norm_identity": True,
        "folded_embedding_adapter": True,
        "max_length": 512,
        "kept_vocab_rows": n_keep,
        "fallback_rows": n_fallback,
        "p25": [float(x) for x in p25],
        "p75": [float(x) for x in p75],
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_safetensors.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--ext-per-epoch", type=int, default=45000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.8e-5)
    args = ap.parse_args()

    t_all = time.perf_counter()
    orth = json.loads(b.ORTH_JSON.read_text(encoding="utf-8"))
    pca = json.loads(b.PCA_JSON.read_text(encoding="utf-8"))
    cal = np.load(b.CALIB_NPZ)
    exact = b.fuse_exact_4x21(orth, pca, cal)
    p25, p75 = exact["p25"], exact["p75"]
    corpora = load_all_corpora(exact)

    tr_p_all = corpora["tr_p"]
    tr_z4_all = corpora["tr_z4"]
    t_lima = (tr_z4_all > p25).astype(int) + (tr_z4_all >= p75).astype(int)
    strat_lbl = t_lima[:, 0] * 3 + t_lima[:, 1]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=155, random_state=42)
    lima_tr_idx, lima_val_idx = next(sss.split(tr_z4_all, strat_lbl))

    tmeta = json.loads((CACHE_DIR / "teacher_prompts_110k.json").read_text(encoding="utf-8"))
    tp_sources = np.array(tmeta["sources"])
    sss_ext = StratifiedShuffleSplit(n_splits=1, test_size=2000, random_state=42)
    ext_tr_idx, ext_val_idx = next(sss_ext.split(corpora["tp_z4"], tp_sources))

    print(
        f"Data splits ready: LIMA-train-fit={len(lima_tr_idx)} | val_lima={len(lima_val_idx)} (unseen) | "
        f"steered={len(corpora['st_p'])} | ext_train={len(ext_tr_idx)} | val_ext={len(ext_val_idx)} (unseen) | "
        f"LIMA-test={len(corpora['te_p'])} (LOCKED)",
        flush=True,
    )

    tok, student_enc, s_info = extract_qwen35_slice_raw_norm("Qwen/Qwen3.5-0.8B", num_layers=11)
    _, teacher_enc, t_info = extract_qwen35_slice_raw_norm("Qwen/Qwen3.5-4B", num_layers=11)
    pad_id = int(tok.pad_token_id)
    l10_idx_gpu = torch.tensor(exact["l10_channels"], dtype=torch.long, device="cuda:0")

    lima_ids_all = tok(tr_p_all, truncation=True, max_length=512).input_ids
    lima_surf_all = compute_surf_4(tr_p_all)
    st_ids = tok(corpora["st_p"], truncation=True, max_length=512).input_ids
    st_surf = compute_surf_4(corpora["st_p"])

    tp_p_tr = [corpora["tp_p"][int(i)] for i in ext_tr_idx]
    tp_p_val = [corpora["tp_p"][int(i)] for i in ext_val_idx]
    tp_ids_tr = tok(tp_p_tr, truncation=True, max_length=384).input_ids
    tp_surf_tr = compute_surf_4(tp_p_tr)
    tp_z4_tr = corpora["tp_z4"][ext_tr_idx]
    tp_aux23_tr = corpora["tp_aux23"][ext_tr_idx]
    tp_sw_tr = corpora["tp_sw"][ext_tr_idx]

    val_ext_ids = tok(tp_p_val, truncation=True, max_length=512).input_ids
    val_ext_surf = compute_surf_4(tp_p_val)
    val_ext_z4 = corpora["tp_z4"][ext_val_idx]

    val_lima_ids = [lima_ids_all[int(i)] for i in lima_val_idx]
    val_lima_surf = lima_surf_all[lima_val_idx]
    val_lima_z4 = tr_z4_all[lima_val_idx]

    lima_fit_ids = [lima_ids_all[int(i)] for i in lima_tr_idx]
    lima_fit_surf = lima_surf_all[lima_tr_idx]
    lima_fit_z4 = tr_z4_all[lima_tr_idx]

    train_probe_ids = lima_fit_ids[:250] + tp_ids_tr[:250]
    train_probe_surf = np.vstack([lima_fit_surf[:250], tp_surf_tr[:250]])
    train_probe_z4 = np.vstack([lima_fit_z4[:250], tp_z4_tr[:250]])

    student = TokenDistilledQwen08BRouter(
        student_enc,
        tap_layers=TAP_LAYERS_11,
        hidden_size=s_info["hidden_size"],
        teacher_hidden=t_info["hidden_size"],
    )

    best_summary, history = train_token_distilled_student(
        student=student,
        teacher_enc=teacher_enc,
        l10_idx_gpu=l10_idx_gpu,
        lima_fit_ids=lima_fit_ids,
        lima_fit_surf=lima_fit_surf,
        lima_fit_z4=lima_fit_z4,
        st_ids=st_ids,
        st_surf=st_surf,
        st_z4=corpora["st_z4"],
        tp_ids_tr=tp_ids_tr,
        tp_surf_tr=tp_surf_tr,
        tp_z4_tr=tp_z4_tr,
        tp_aux23_tr=tp_aux23_tr,
        tp_sw_tr=tp_sw_tr,
        train_probe_ids=train_probe_ids,
        train_probe_surf=train_probe_surf,
        train_probe_z4=train_probe_z4,
        val_lima_ids=val_lima_ids,
        val_lima_surf=val_lima_surf,
        val_lima_z4=val_lima_z4,
        val_ext_ids=val_ext_ids,
        val_ext_surf=val_ext_surf,
        val_ext_z4=val_ext_z4,
        p25=p25,
        p75=p75,
        pad_id=pad_id,
        epochs=args.epochs,
        ext_per_epoch=args.ext_per_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    del teacher_enc
    torch.cuda.empty_cache()

    obs_ids: set[int] = set()
    for seq in lima_ids_all + st_ids + tp_ids_tr + val_ext_ids:
        obs_ids.update(seq)

    n_bytes = export_folded_int8_safetensors(
        student=student,
        observed_token_ids=obs_ids,
        tok=tok,
        out_safetensors=OUT_TOK_SAFETENSORS,
        out_meta=OUT_TOK_META_JSON,
        num_layers=11,
        p25=p25,
        p75=p75,
    )

    train_report = {
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "exported_safetensors": str(OUT_TOK_SAFETENSORS),
        "safetensors_mb": round(n_bytes / (1024 * 1024), 2),
        "best_checkpoint": best_summary,
        "training_history": history,
        "lima_val_indices": [int(x) for x in lima_val_idx],
        "ext_val_indices": [int(x) for x in ext_val_idx],
    }
    OUT_TOK_REPORT_JSON.write_text(json.dumps(train_report, indent=2), encoding="utf-8")
    print(
        f"\nSaved folded INT8 model ({n_bytes/(1024*1024):.2f} MB) -> {OUT_TOK_SAFETENSORS}\n"
        f"Best GPU val_lima: {best_summary['val_lima']} | Best GPU val_ext: {best_summary['val_ext']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
