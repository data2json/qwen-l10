#!/usr/bin/env python3
"""
Strictly leak-free LIMA-train (N=1,030) 5-fold OOF ablation for Cycle 11.
NEVER reads split == 'test'. Tests:
  Base : Cycle 10 exact reproduction (0.7340)
  Exp1 : 5-fold inner bagged MLP (70->100->4) + Dual Doc+Lex Qwen-2560 prior + Direct Smooth Trit Accuracy Loss (1 - P_t)
  Exp2 : Exp1 + External-45k Prior-Anchored End-to-End QAT on W_14 (int8 STE + Smooth Trit Accuracy Loss, 0% LIMA overlap)
  Exp3 : Exp2 + 15-ch int8 (add explicit wrapper 4D + raw L10 complexity)
"""
from __future__ import annotations

import csv
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold
import exp1_build_zero_vram_router as b


def smooth_trit_hit_prob(pred: torch.Tensor, t_true: torch.Tensor, p25_g: torch.Tensor, p75_g: torch.Tensor, tau: float) -> torch.Tensor:
    s25 = torch.sigmoid(tau * (pred - p25_g))
    s75 = torch.sigmoid(tau * (pred - p75_g))
    p0 = 1.0 - s25
    p1 = torch.clamp(s25 - s75, min=0.0)
    p2 = s75
    probs = torch.stack([p0, p1, p2], dim=-1)  # [N, 4, 3]
    return probs.gather(-1, t_true.unsqueeze(-1)).squeeze(-1)  # [N, 4]


def fit_stage1_dual_prior(
    reg_dict: dict[str, np.ndarray],
    z4: np.ndarray,
    z6: np.ndarray,
    p25: np.ndarray,
    p75: np.ndarray,
    sw: np.ndarray,
    alpha_scale: float,
    dev: torch.device,
    return_float: bool = False,
):
    sw_g = torch.from_numpy(sw.astype(np.float32)).to(dev)
    sw_col = sw_g.unsqueeze(1)
    z4_g = torch.from_numpy(z4.astype(np.float32)).to(dev)
    z6_g = torch.from_numpy(z6.astype(np.float32)).to(dev)
    p25_g = torch.from_numpy(p25.astype(np.float32)).to(dev).unsqueeze(0)
    p75_g = torch.from_numpy(p75.astype(np.float32)).to(dev).unsqueeze(0)

    ord_8 = torch.cat([
        torch.tanh(2.4 * (z4_g - p25_g)),
        torch.tanh(2.4 * (z4_g - p75_g)),
    ], dim=1)

    Xb_g, Xtb_g, Xtsqb_g = b._gpu_build_csr_pair(reg_dict["ip_B"], reg_dict["ix_B"], reg_dict["vl_B"], b.N_BUCKETS, dev)
    Xl_g, Xtl_g, Xtsql_g = b._gpu_build_csr_pair(reg_dict["ip_L"], reg_dict["ix_L"], reg_dict["vl_L"], b.N_BUCKETS, dev)
    Xt_reg_g, Xtt_g, Xtsqt_g = b._gpu_build_csr_pair(reg_dict["ip_T"], reg_dict["ix_T"], reg_dict["vl_T"], b.N_BUCKETS, dev)

    Y_14 = torch.cat([z6_g, ord_8], dim=1)
    H_qwen = b._get_qwen_hashed_basis_gpu(dev)

    # First pass: empirical unanchored JPCG on X_body to extract clean frequent-word lexical targets
    Wb_emp = b._gpu_jpcg_solve(Xb_g, Xtb_g, Xtsqb_g, Y_14, sw_g, [1.8 * alpha_scale] * 14, max_iter=40)
    diag_b = (Xtsqb_g @ sw_col).squeeze(1)[:65536]  # unigram bucket support

    if H_qwen is not None:
        # 1. Document-level Qwen prior
        Zq_u = Xb_g @ H_qwen
        lam_doc = 28.0 * alpha_scale
        eye_q = torch.eye(H_qwen.size(1), dtype=torch.float32, device=dev)
        Pq_doc = torch.linalg.solve(Zq_u.T @ (sw_col * Zq_u) + lam_doc * eye_q, Zq_u.T @ (sw_col * Y_14))
        Wp_doc = H_qwen @ Pq_doc

        # 2. Lexical word-to-bucket Qwen prior: map H_qwen[:65536] -> Wb_emp[:65536] weighted by bucket support!
        Hq_u = H_qwen[:65536]
        has_q = (Hq_u.abs().sum(dim=1) > 0.1).float()
        lex_w = (diag_b / (diag_b + 3.5 * alpha_scale)) * has_q
        lex_w_col = lex_w.unsqueeze(1)
        Pq_lex = torch.linalg.solve(
            Hq_u.T @ (lex_w_col * Hq_u) + 12.0 * eye_q,
            Hq_u.T @ (lex_w_col * Wb_emp[:65536]),
        )
        Wp_lex = H_qwen @ Pq_lex
        W_prior_14 = 0.45 * Wp_doc + 0.55 * Wp_lex
    else:
        W_prior_14 = torch.zeros((b.N_BUCKETS, 14), dtype=torch.float32, device=dev)

    Yb_res6 = z6_g - (Xb_g @ W_prior_14[:, :6])
    Wb_6 = W_prior_14[:, :6] + b._gpu_jpcg_solve(
        Xb_g, Xtb_g, Xtsqb_g, Yb_res6, sw_g, [1.45 * alpha_scale] * 6, max_iter=48
    )

    D = b.N_BUCKETS
    w_lt = 0.48
    Wp_ord = W_prior_14[:, 6:14]
    Y_ord_res = ord_8 - (Xb_g @ Wp_ord + w_lt * (Xl_g @ Wp_ord) + w_lt * (Xt_reg_g @ Wp_ord))

    diag_c = (3.0 * (Xtsqb_g @ sw_col + (w_lt * w_lt) * (Xtsql_g @ sw_col + Xtsqt_g @ sw_col))).squeeze(1)
    diag_aug = torch.cat([diag_c, sw_g.sum().view(1)], dim=0).unsqueeze(1)
    pen_o = torch.full((D + 1, 8), 2.0 * alpha_scale, dtype=torch.float32, device=dev)
    pen_o[D, :] = 1e-4
    M_inv_o = 1.0 / torch.clamp(diag_aug + pen_o, min=1e-6)
    swY_o = sw_col * Y_ord_res
    B_o = torch.cat([
        Xtb_g @ swY_o + w_lt * (Xtl_g @ swY_o + Xtt_g @ swY_o),
        swY_o.sum(dim=0, keepdim=True),
    ], dim=0)

    W_o = torch.zeros((D + 1, 8), dtype=torch.float32, device=dev)
    R_o = B_o.clone()
    Z_o = M_inv_o * R_o
    P_o = Z_o.clone()
    rz_old = (R_o * Z_o).sum(dim=0)
    b_norm = torch.clamp((B_o * B_o).sum(dim=0), min=1e-12)
    for _ in range(48):
        pred_o = Xb_g @ P_o[:D] + w_lt * (Xl_g @ P_o[:D] + Xt_reg_g @ P_o[:D]) + P_o[D : D + 1]
        wp_o = sw_col * pred_o
        AP_o = torch.cat([
            Xtb_g @ wp_o + w_lt * (Xtl_g @ wp_o + Xtt_g @ wp_o),
            wp_o.sum(dim=0, keepdim=True),
        ], dim=0) + pen_o * P_o
        step_o = rz_old / torch.clamp((P_o * AP_o).sum(dim=0), min=1e-12)
        W_o = W_o + P_o * step_o.unsqueeze(0)
        R_o = R_o - AP_o * step_o.unsqueeze(0)
        if float(torch.max((R_o * R_o).sum(dim=0) / b_norm).item()) < 1e-10:
            break
        Z_o = M_inv_o * R_o
        rz_new = (R_o * Z_o).sum(dim=0)
        P_o = Z_o + P_o * (rz_new / torch.clamp(rz_old, min=1e-12)).unsqueeze(0)
        rz_old = rz_new

    W_14_g = torch.cat([Wb_6, Wp_ord + W_o[:D]], dim=1)
    W_q, esc, W_deq = b.quantize_emb_int8(W_14_g.cpu().numpy())
    if return_float:
        return W_q, esc, W_deq, W_14_g
    return W_q, esc, W_deq


def qat_refine_external_45k(
    W_14_init_g: torch.Tensor,
    esc_np: np.ndarray,
    reg_ext: dict[str, np.ndarray],
    z4_ext: np.ndarray,
    sw_ext: np.ndarray,
    p25: np.ndarray,
    p75: np.ndarray,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    End-to-end QAT refinement of W_14 on the 45,319 external exact-L10 prompts ONLY
    (0% LIMA_train overlap -> zero leakage into LIMA inner or outer folds!).
    Uses Straight-Through int8 quantization + Smooth Trit Hit Probability loss + strong L2 anchor to W_14_init.
    """
    n_ext = len(z4_ext)
    Xl_g = torch.sparse_csr_tensor(
        torch.from_numpy(reg_ext["ip_L"].astype(np.int64)).to(dev),
        torch.from_numpy(reg_ext["ix_L"].astype(np.int64)).to(dev),
        torch.from_numpy(reg_ext["vl_L"].astype(np.float32)).to(dev),
        size=(n_ext, b.N_BUCKETS), device=dev,
    )
    Xb_g = torch.sparse_csr_tensor(
        torch.from_numpy(reg_ext["ip_B"].astype(np.int64)).to(dev),
        torch.from_numpy(reg_ext["ix_B"].astype(np.int64)).to(dev),
        torch.from_numpy(reg_ext["vl_B"].astype(np.float32)).to(dev),
        size=(n_ext, b.N_BUCKETS), device=dev,
    )
    Xt_g = torch.sparse_csr_tensor(
        torch.from_numpy(reg_ext["ip_T"].astype(np.int64)).to(dev),
        torch.from_numpy(reg_ext["ix_T"].astype(np.int64)).to(dev),
        torch.from_numpy(reg_ext["vl_T"].astype(np.float32)).to(dev),
        size=(n_ext, b.N_BUCKETS), device=dev,
    )
    dense_g = torch.from_numpy(reg_ext["dense"].astype(np.float32)).to(dev)
    Y_g = torch.from_numpy(z4_ext.astype(np.float32)).to(dev)
    sw_g = torch.from_numpy(sw_ext.astype(np.float32)).to(dev)
    sw_norm = (sw_g / sw_g.mean()).unsqueeze(1)
    p25_g = torch.from_numpy(p25.astype(np.float32)).to(dev).unsqueeze(0)
    p75_g = torch.from_numpy(p75.astype(np.float32)).to(dev).unsqueeze(0)
    t_true = (Y_g > p25_g).long() + (Y_g >= p75_g).long()

    esc_g = torch.from_numpy(esc_np.astype(np.float32)).to(dev).unsqueeze(0)
    W_anchor = W_14_init_g.detach().clone()
    dW = nn.Parameter(torch.zeros_like(W_anchor))

    with torch.no_grad():
        q0 = torch.clamp(torch.round(W_anchor / esc_g), -127.0, 127.0) * esc_g
        X0 = torch.cat([Xl_g @ q0, Xb_g @ q0, Xt_g @ q0, dense_g], dim=1)
        m0 = X0.mean(dim=0, keepdim=True)
        istd0 = 1.0 / torch.clamp(X0.std(dim=0, keepdim=True), min=1e-4)

    head_skip = nn.Linear(b.MLP_IN_DIM, 4, bias=True).to(dev)
    head_fc1 = nn.Linear(b.MLP_IN_DIM, 32, bias=True).to(dev)
    head_fc2 = nn.Linear(32, 4, bias=False).to(dev)
    nn.init.zeros_(head_fc2.weight)

    # Warm-start head for 60 epochs with dW frozen first!
    with torch.no_grad():
        Xn0 = (X0 - m0) * istd0
    opt_h = torch.optim.AdamW(
        list(head_skip.parameters()) + list(head_fc1.parameters()) + list(head_fc2.parameters()),
        lr=4e-3, weight_decay=2e-2,
    )
    for _ in range(60):
        opt_h.zero_grad(set_to_none=True)
        u = head_fc1(Xn0)
        act = 0.5 * u * (1.0 + u / (1.0 + u.abs()))
        pred = head_skip(Xn0) + head_fc2(act)
        lh = (F.smooth_l1_loss(pred, Y_g, reduction="none", beta=0.25) * sw_norm).mean()
        lt = ((1.0 - smooth_trit_hit_prob(pred, t_true, p25_g, p75_g, 6.0)) * sw_norm).mean()
        (lh + 0.50 * lt).backward()
        opt_h.step()

    # Joint QAT fine-tuning of dW + head with strong anchor to W_anchor!
    opt_q = torch.optim.Adam([
        {"params": [dW], "lr": 1.2e-3},
        {"params": list(head_skip.parameters()) + list(head_fc1.parameters()) + list(head_fc2.parameters()), "lr": 1.0e-3},
    ])
    for _ in range(35):
        opt_q.zero_grad(set_to_none=True)
        W_cur = W_anchor + dW
        q_soft = W_cur / esc_g
        q_ste = (q_soft + (torch.clamp(torch.round(q_soft), -127.0, 127.0) - q_soft).detach()) * esc_g
        X_cur = torch.cat([Xl_g @ q_ste, Xb_g @ q_ste, Xt_g @ q_ste, dense_g], dim=1)
        Xn = (X_cur - m0) * istd0
        Xn_d = F.dropout(Xn, p=0.12, training=True)
        u = head_fc1(Xn_d)
        act = 0.5 * u * (1.0 + u / (1.0 + u.abs()))
        pred = head_skip(Xn) + head_fc2(act)

        lh = (F.smooth_l1_loss(pred, Y_g, reduction="none", beta=0.25) * sw_norm).mean()
        lt = ((1.0 - smooth_trit_hit_prob(pred, t_true, p25_g, p75_g, 7.5)) * sw_norm).mean()
        # Anchor penalty normalised by esc_g^2 so every channel has balanced anchor stiffness
        lanc = 0.08 * (((dW / esc_g) ** 2).mean())
        (lh + 0.65 * lt + lanc).backward()
        opt_q.step()

    W_final = (W_anchor + dW).detach().cpu().numpy()
    W_q, esc_new, _ = b.quantize_emb_int8(W_final)
    return W_q, esc_new


def run_oof_variant(
    use_qat: bool,
    n_bag: int,
    sub_hid: int,
    tr_z4: np.ndarray,
    tr_z6: np.ndarray,
    reg_tr: dict,
    st_z4: np.ndarray,
    st_z6: np.ndarray,
    reg_st: dict,
    tp: dict,
    p25: np.ndarray,
    p75: np.ndarray,
):
    dev = torch.device("cuda:0")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_z4 = np.zeros_like(tr_z4)

    reg_ext = b._concat_region_dicts([reg_st, tp["reg"]])
    z4_ext = np.vstack([st_z4.astype(np.float32), tp["z4"]])
    sw_ext_qat = np.concatenate([np.full(len(st_z4), 1.4, dtype=np.float32), tp["sw"]])

    for tri, vai in kf.split(tr_z4):
        reg_lima = b._slice_region_dict(reg_tr, tri)
        reg_val = b._slice_region_dict(reg_tr, vai)
        z4_lima, z6_lima = tr_z4[tri], tr_z6[tri]
        n_lima, n_st, n_te = len(z4_lima), len(st_z4), len(tp["z4"])
        n_tot = n_lima + n_st + n_te

        reg_all = b._concat_region_dicts([reg_lima, reg_st, tp["reg"]])
        z4_all = np.vstack([z4_lima.astype(np.float32), st_z4.astype(np.float32), tp["z4"]])
        z6_all = np.vstack([z6_lima.astype(np.float32), st_z6.astype(np.float32), tp["z6"]])
        sw_s1 = np.concatenate([
            np.full(n_lima, 4.5, dtype=np.float32),
            np.full(n_st, 1.25, dtype=np.float32),
            tp["sw"],
        ])

        W_q_full, esc_full, _, W_14_full_g = fit_stage1_dual_prior(
            reg_all, z4_all, z6_all, p25, p75, sw_s1, 1.0, dev, return_float=True
        )
        if use_qat:
            # Refine W_14 on external 45k ONLY -> 0% leakage onto LIMA!
            dW_q_before = W_q_full.astype(np.float32) * esc_full[None, :]
            W_q_full, esc_full = qat_refine_external_45k(
                W_14_full_g, esc_full, reg_ext, z4_ext, sw_ext_qat, p25, p75, dev
            )
            qat_delta = (W_q_full.astype(np.float32) * esc_full[None, :]) - dW_q_before
        else:
            qat_delta = None

        X70_oof = np.zeros((n_tot, b.MLP_IN_DIM), dtype=np.float32)
        cf_kf = KFold(n_splits=3, shuffle=True, random_state=101)
        tot_sw = float(np.sum(sw_s1))
        for c_tri, c_vai in cf_kf.split(z4_all):
            reg_tr_c = b._slice_region_dict(reg_all, c_tri)
            reg_va_c = b._slice_region_dict(reg_all, c_vai)
            Wq_c, esc_c, Wdeq_c = fit_stage1_dual_prior(
                reg_tr_c, z4_all[c_tri], z6_all[c_tri], p25, p75,
                sw_s1[c_tri], float(np.sum(sw_s1[c_tri])) / tot_sw, dev,
            )
            if qat_delta is not None:
                Wq_c, esc_c, _ = b.quantize_emb_int8(Wdeq_c + qat_delta)
            X70_oof[c_vai] = b._project_regions_100d_gpu(reg_va_c, Wq_c, esc_c, dev)

        in_mean = X70_oof.mean(axis=0).astype(np.float32)
        in_inv_std = (1.0 / np.maximum(X70_oof.std(axis=0), 1e-4)).astype(np.float32)
        Xn_all = ((X70_oof - in_mean[None, :]) * in_inv_std[None, :]).astype(np.float32)

        Xn_lima_g = torch.from_numpy(Xn_all[:n_lima]).to(dev)
        Y_lima_g = torch.from_numpy(z4_all[:n_lima]).to(dev)
        Xn_ext_g = torch.from_numpy(Xn_all[n_lima:]).to(dev)
        Y_ext_g = torch.from_numpy(z4_all[n_lima:]).to(dev)
        sw_ext_g = torch.from_numpy(
            np.concatenate([np.full(n_st, 1.35, dtype=np.float32), tp["sw"]])
        ).to(dev)
        p25_g = torch.from_numpy(p25.astype(np.float32)).to(dev).unsqueeze(0)
        p75_g = torch.from_numpy(p75.astype(np.float32)).to(dev).unsqueeze(0)

        sw_init = np.concatenate([np.full(n_lima, 6.0, dtype=np.float32), np.full(n_st, 1.35, dtype=np.float32), tp["sw"]])
        X_aug = np.hstack([Xn_all, np.ones((n_tot, 1), dtype=np.float32)])
        Xw = X_aug * sw_init[:, None]
        reg_m = np.eye(b.MLP_IN_DIM + 1, dtype=np.float32) * 180.0
        reg_m[-1, -1] = 1e-3
        w_init = np.linalg.solve(X_aug.T @ Xw + reg_m, Xw.T @ z4_all)
        W_skip_init, b_skip_init = w_init[:b.MLP_IN_DIM].T.copy(), w_init[b.MLP_IN_DIM].copy()

        class _SubMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.skip = nn.Linear(b.MLP_IN_DIM, 4, bias=True)
                self.fc1 = nn.Linear(b.MLP_IN_DIM, sub_hid, bias=True)
                self.fc2 = nn.Linear(sub_hid, 4, bias=False)
                nn.init.zeros_(self.fc2.weight)
            def forward(self, x, drop_p=0.0):
                xd = F.dropout(x, p=drop_p, training=True) if (drop_p > 0 and self.training) else x
                u = self.fc1(xd)
                act = 0.5 * u * (1.0 + u / (1.0 + torch.abs(u)))
                if drop_p > 0 and self.training:
                    act = F.dropout(act, p=drop_p, training=True)
                return self.skip(x) + self.fc2(act)

        lima_kf = KFold(n_splits=n_bag, shuffle=True, random_state=2026)
        inner_oof = np.zeros((n_lima, 4), dtype=np.float64)
        W_sk_l, b_o_l, W1_l, b1_l, W2_l = [], [], [], [], []

        for s_idx, (l_tri, l_vai) in enumerate(lima_kf.split(z4_lima)):
            torch.manual_seed(1337 + s_idx * 97)
            net = _SubMLP().to(dev)
            with torch.no_grad():
                net.skip.weight.copy_(torch.from_numpy(W_skip_init).to(dev))
                net.skip.bias.copy_(torch.from_numpy(b_skip_init).to(dev))

            lt_g = torch.from_numpy(l_tri.astype(np.int64)).to(dev)
            lv_g = torch.from_numpy(l_vai.astype(np.int64)).to(dev)
            X_tr_g = torch.cat([Xn_lima_g[lt_g], Xn_ext_g], dim=0)
            Y_tr_g = torch.cat([Y_lima_g[lt_g], Y_ext_g], dim=0)
            sw_tr_g = torch.cat([torch.full((len(l_tri),), 6.5, device=dev), sw_ext_g], dim=0)
            sw_norm = (sw_tr_g / sw_tr_g.mean()).unsqueeze(1)
            tr_t_true = (Y_tr_g > p25_g).long() + (Y_tr_g >= p75_g).long()

            X_va_g, Y_va_g = Xn_lima_g[lv_g], Y_lima_g[lv_g]
            va_t_true = (Y_va_g > p25_g).long() + (Y_va_g >= p75_g).long()

            opt = torch.optim.AdamW([
                {"params": [net.skip.weight], "weight_decay": 2e-2, "lr": 2.5e-3},
                {"params": [net.skip.bias, net.fc1.bias], "weight_decay": 0.0, "lr": 2.5e-3},
                {"params": [net.fc1.weight, net.fc2.weight], "weight_decay": 4e-2, "lr": 3.5e-3},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=2e-4)
            best_sc = -1e9
            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}

            for ep in range(220):
                net.train()
                opt.zero_grad(set_to_none=True)
                pred = net(X_tr_g, drop_p=0.18)
                l_hub = (F.smooth_l1_loss(pred, Y_tr_g, reduction="none", beta=0.25) * sw_norm).mean()
                pm = (pred * sw_norm).mean(dim=0, keepdim=True)
                ym = (Y_tr_g * sw_norm).mean(dim=0, keepdim=True)
                pc, yc = pred - pm, Y_tr_g - ym
                l_cor = (1.0 - (pc * yc * sw_norm).mean(0) / (torch.sqrt((pc*pc*sw_norm).mean(0)+1e-6)*torch.sqrt((yc*yc*sw_norm).mean(0)+1e-6))).mean()
                tau_ep = 5.0 + 3.0 * (ep / 220.0)
                l_hit = ((1.0 - smooth_trit_hit_prob(pred, tr_t_true, p25_g, p75_g, tau_ep)) * sw_norm).mean()
                (l_hub + 0.25 * l_cor + 0.55 * l_hit).backward()
                opt.step()
                sched.step()

                if (ep + 1) >= 40 and (ep + 1) % 10 == 0:
                    net.eval()
                    with torch.no_grad():
                        vp = net(X_va_g)
                        vhit = float(smooth_trit_hit_prob(vp, va_t_true, p25_g, p75_g, 14.0).mean().item())
                        vacc = float((((vp > p25_g).long() + (vp >= p75_g).long()) == va_t_true).float().mean().item())
                        sc_ep = 0.5 * vacc + 0.5 * vhit
                        if sc_ep > best_sc:
                            best_sc = sc_ep
                            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}

            net.load_state_dict(best_sd)
            net.eval()
            with torch.no_grad():
                inner_oof[l_vai] = net(X_va_g).cpu().numpy().astype(np.float64)
            W_sk_l.append(best_sd["skip.weight"].cpu().numpy().T)
            b_o_l.append(best_sd["skip.bias"].cpu().numpy())
            W1_l.append(best_sd["fc1.weight"].cpu().numpy())
            b1_l.append(best_sd["fc1.bias"].cpu().numpy())
            W2_l.append(best_sd["fc2.weight"].cpu().numpy().T / float(n_bag))

        W_skip = np.mean(W_sk_l, axis=0).astype(np.float32)
        b_out = np.mean(b_o_l, axis=0).astype(np.float32)
        W1 = np.vstack(W1_l).astype(np.float32)
        b1 = np.concatenate(b1_l).astype(np.float32)
        W2 = np.vstack(W2_l).astype(np.float32)

        cal_sc, cal_sh = np.ones(4), np.zeros(4)
        for j in range(4):
            t_tj = (z4_lima[:, j] > p25[j]).astype(int) + (z4_lima[:, j] >= p75[j]).astype(int)
            oof_j = inner_oof[:, j]
            q25, q75 = np.percentile(oof_j, [25, 75])
            q_sc = (p75[j] - p25[j]) / max(q75 - q25, 1e-6)
            mid_o, mid_t = 0.5 * (q25 + q75), 0.5 * (p25[j] + p75[j])
            best_v, best_p = -1e9, (1.0, 0.0)
            for m_sc in np.linspace(0.76, 1.06, 31):
                sc_c = q_sc * m_sc
                b_sh = mid_t - mid_o * sc_c
                for d_sh in np.linspace(-0.09, 0.09, 25):
                    sh_c = b_sh + d_sh
                    zc = oof_j * sc_c + sh_c
                    tp_j = (zc > p25[j]).astype(int) + (zc >= p75[j]).astype(int)
                    # Blend hard hit rate + smooth tau=16 hit rate to eliminate discrete threshold Ties/overfit
                    s25 = 1.0 / (1.0 + np.exp(-16.0 * (zc - p25[j])))
                    s75 = 1.0 / (1.0 + np.exp(-16.0 * (zc - p75[j])))
                    sm_p = np.where(t_tj == 0, 1.0 - s25, np.where(t_tj == 1, np.maximum(0.0, s25 - s75), s75))
                    pen = 0.0025 * ((m_sc - 0.88) ** 2 / 0.04 + (d_sh / 0.09) ** 2)
                    val = 0.55 * float(np.mean(t_tj == tp_j)) + 0.45 * float(np.mean(sm_p)) - pen
                    if val > best_v:
                        best_v, best_p = val, (sc_c, sh_c)
            cal_sc[j], cal_sh[j] = best_p

        pack = {
            "W_emb_q": W_q_full, "emb_scale": esc_full,
            "in_mean": in_mean, "in_inv_std": in_inv_std,
            "W_skip": (W_skip * cal_sc[None, :]).astype(np.float32),
            "W1": W1, "b1": b1,
            "W2": (W2 * cal_sc[None, :]).astype(np.float32),
            "b_out": (b_out * cal_sc + cal_sh).astype(np.float32),
        }
        oof_z4[vai] = b._predict_python_from_pack(reg_val, pack)

    t_true = (tr_z4 > p25).astype(int) + (tr_z4 >= p75).astype(int)
    t_pred = (oof_z4 > p25).astype(int) + (oof_z4 >= p75).astype(int)
    rs = [float(np.corrcoef(oof_z4[:, j], tr_z4[:, j])[0, 1]) for j in range(4)]
    return float(np.mean(t_true == t_pred)), float(np.mean(rs)), float(np.mean(np.all(t_true == t_pred, axis=1))), rs


def main() -> None:
    ex = b.fuse_exact_4x21(json.loads(b.ORTH_JSON.read_text()), json.loads(b.PCA_JSON.read_text()), np.load(b.CALIB_NPZ))
    T_6to4, p25, p75 = ex["T_6to4"], ex["p25"], ex["p75"]

    tr_p, tr_z6, tr_z4 = [], [], []
    with open(b.ORTH_TSV) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] == "train":
                z6 = np.array([float(r[k]) for k in [
                    "imaginative_vs_practical_val", "code_solving_vs_humanities_lore_val",
                    "algorithmic_vs_interpersonal_val", "everyday_personal_vs_institutional_rules_val",
                    "phenomena_curiosity_vs_document_drafting_val", "formal_math_verification_vs_informal_howto_val"
                ]])
                tr_p.append(r["prompt"])
                tr_z6.append(z6)
                tr_z4.append(z6 @ T_6to4)
    tr_z6, tr_z4 = np.array(tr_z6), np.array(tr_z4)

    st_p, st_z6, st_z4 = [], [], []
    with open(b.STEERED_JSONL) as f:
        for ln in f:
            j = json.loads(ln)
            z6 = np.array([
                j["z1_imaginative_vs_practical"], j["z2_code_solving_vs_humanities"],
                j["z3_algorithmic_vs_interpersonal"], j["z4_personal_vs_institutional"],
                j["z5_curiosity_vs_doc_drafting"], j["z6_formal_math_vs_howto"],
            ])
            st_p.append(j["prompt"])
            st_z6.append(z6)
            st_z4.append(z6 @ T_6to4)
    st_z6, st_z4 = np.array(st_z6), np.array(st_z4)

    tp = b._load_gpu_teacher_pool_regions(ex)
    reg_tr = b._extract_cached_regions("lima_tr", tr_p)
    reg_st = b._extract_cached_regions("steered_2k", st_p)

    t0 = time.perf_counter()
    acc1, r1, c1, rs1 = run_oof_variant(False, 5, 20, tr_z4, tr_z6, reg_tr, st_z4, st_z6, reg_st, tp, p25, p75)
    print(f"Exp1 (DualPrior + 5x20 Bag + SmoothHitLoss): acc={acc1:.6f} mean_r={r1:.4f} cell81={c1:.4f} rs={[round(x,4) for x in rs1]} ({time.perf_counter()-t0:.1f}s)", flush=True)

    t1 = time.perf_counter()
    acc2, r2, c2, rs2 = run_oof_variant(True, 5, 20, tr_z4, tr_z6, reg_tr, st_z4, st_z6, reg_st, tp, p25, p75)
    print(f"Exp2 (+ External-45k End-to-End QAT STE):    acc={acc2:.6f} mean_r={r2:.4f} cell81={c2:.4f} rs={[round(x,4) for x in rs2]} ({time.perf_counter()-t1:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
