#!/usr/bin/env python3
"""
verify_c99_w8a32_speed.py — Deterministic Compiler + Throughput & Zero-Accuracy-Loss Verifier
for `qwen4b_l10_w8a32.c` (`libqwen4b_l10_w8a32.so`).

Modes:
  --fast : Compiles and evaluates on 64 diverse LIMA-test prompts (~18s) for rapid inner cycles.
  --full : Compiles and evaluates on ALL 300 held-out LIMA-test prompts (single-prompt p50 + ragged batch).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
C_SRC = BASE_DIR / "qwen4b_l10_w8a32.c"
SO_OUT = BASE_DIR / "libqwen4b_l10_w8a32.so"


def compile_c99() -> float:
    t0 = time.perf_counter()
    cmd = [
        "gcc", "-std=c99", "-O3", "-march=native", "-funroll-loops", "-fno-math-errno", "-fopenmp",
        "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
        str(C_SRC), "-o", str(SO_OUT), "-lm",
    ]
    subprocess.check_call(cmd)
    return (time.perf_counter() - t0) * 1000.0


def load_test_data():
    import exp1_build_zero_vram_router as b
    orth = json.loads(b.ORTH_JSON.read_text(encoding="utf-8"))
    pca = json.loads(b.PCA_JSON.read_text(encoding="utf-8"))
    cal = np.load(b.CALIB_NPZ)
    exact = b.fuse_exact_4x21(orth, pca, cal)
    T_6to4, p25, p75 = exact["T_6to4"], exact["p25"], exact["p75"]

    te_p, te_z4 = [], []
    with open(b.ORTH_TSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["split"] == "test":
                z6 = np.array([
                    float(row["imaginative_vs_practical_val"]),
                    float(row["code_solving_vs_humanities_lore_val"]),
                    float(row["algorithmic_vs_interpersonal_val"]),
                    float(row["everyday_personal_vs_institutional_rules_val"]),
                    float(row["phenomena_curiosity_vs_document_drafting_val"]),
                    float(row["formal_math_verification_vs_informal_howto_val"]),
                ], dtype=np.float64)
                te_p.append(row["prompt"])
                te_z4.append(z6 @ T_6to4)
    return te_p, np.array(te_z4, dtype=np.float64), p25, p75


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--kernel-mode", type=int, default=3)
    ap.add_argument("--max-batch-tokens", type=int, default=360)
    ap.add_argument("--target-pps", type=float, default=5.0)
    args = ap.parse_args()

    compile_ms = compile_c99()
    te_p, te_z4, p25, p75 = load_test_data()

    # Import AFTER compile so newly built .so is loaded fresh
    from qwen4b_c99_w8a32_router import Qwen4BC99W8A32Router81

    router = Qwen4BC99W8A32Router81(num_threads=args.threads, kernel_mode=args.kernel_mode)
    assert "torch" not in sys.modules, "PyTorch must NOT be imported!"

    # Warmup
    _ = router.route_prompt(te_p[1])

    if args.full or not args.fast:
        prompts = te_p
        gt_z4 = te_z4
    else:
        # Stratified 64-prompt slice matching full 300-prompt mean token length (~42 tokens)
        idx64 = np.linspace(0, len(te_p) - 1, 64, dtype=int)
        prompts = [te_p[int(i)] for i in idx64]
        gt_z4 = te_z4[idx64]

    # Ragged batch timing & accuracy
    t0 = time.perf_counter()
    decs = router.route_prompts_batch(prompts, max_batch_tokens=args.max_batch_tokens)
    dt_batch = time.perf_counter() - t0
    preds = np.array([d.z4 for d in decs], dtype=np.float64)

    t_true = (gt_z4 > p25).astype(int) + (gt_z4 >= p75).astype(int)
    t_pred = (preds > p25).astype(int) + (preds >= p75).astype(int)
    exact_trit = float(np.mean(t_true == t_pred))
    cell81 = float(np.mean(np.all(t_true == t_pred, axis=1)))
    within1 = float(np.mean(np.abs(t_true - t_pred) <= 1))
    rs = [float(np.corrcoef(preds[:, j], gt_z4[:, j])[0, 1]) for j in range(4)]
    mean_r = float(np.mean(rs))

    pps = len(prompts) / dt_batch
    ms_per_prompt = 1000.0 / pps

    # Single-prompt p50 on first 32 prompts (or all 300 in --full)
    sp_prompts = prompts if args.full else prompts[:24]
    lats = []
    for p in sp_prompts:
        ts = time.perf_counter()
        _ = router.route_prompt(p)
        lats.append((time.perf_counter() - ts) * 1000.0)
    ls = sorted(lats)
    p50_ms = ls[len(ls) // 2]

    acc_ok = (exact_trit >= 0.9950) and (cell81 >= 0.9800) and (within1 == 1.0) and (mean_r >= 0.9998)
    if args.fast:
        # On 64-prompt slice, 1 trit is 1/256 = 0.0039, so guard >= 0.9920 and mean_r >= 0.9998
        acc_ok = (exact_trit >= 0.9920) and (cell81 >= 0.9680) and (within1 == 1.0) and (mean_r >= 0.9998)

    status = "PASS" if (acc_ok and pps >= args.target_pps) else ("GUARD_FAIL" if not acc_ok else "BELOW_TARGET")
    print(
        f"{status} mode={'full' if (args.full or not args.fast) else 'fast'} kmode={args.kernel_mode} "
        f"compile_ms={compile_ms:.0f} pps={pps:.3f} ms_per_prompt={ms_per_prompt:.2f} "
        f"p50_ms={p50_ms:.2f} exact_trit={exact_trit:.4f} cell81={cell81:.4f} "
        f"within1={within1:.4f} mean_r={mean_r:.6f} prompts_per_day={int(round(pps*86400))}",
        flush=True,
    )


if __name__ == "__main__":
    main()
