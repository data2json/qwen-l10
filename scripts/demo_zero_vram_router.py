#!/usr/bin/env python3
"""
demo_zero_vram_router.py — Live Timed Demonstration of the Default Zero-VRAM CPU Router
(`4b_w8fp32`: Direct `safe_open` INT8 `Qwen/Qwen3.5-4B` `L0..10` + Cleaved `L10.down_proj[17x9216]`).

Usage:
  python3 /home/essobi/exp1/demo_zero_vram_router.py
  python3 /home/essobi/exp1/demo_zero_vram_router.py --backend 4b_w8a8
  python3 /home/essobi/exp1/demo_zero_vram_router.py --backend 08b_w8fp32
  python3 /home/essobi/exp1/demo_zero_vram_router.py --backend c99
"""
from __future__ import annotations

import argparse
import sys
import time

from zero_vram_router import DEFAULT_PRE_PREFILL_BACKEND, create_pre_prefill_router

DEMO_PROMPTS: list[tuple[str, str]] = [
    (
        "Systems C++",
        "Implement a wait-free SPSC ring buffer in C++20 using std::atomic_ref and cache-line padding.",
    ),
    (
        "Formal Math",
        "Prove that every finite integral domain is a field without invoking Wedderburn's little theorem.",
    ),
    (
        "Creative Story",
        "Write an atmospheric opening scene from the POV of a deep-sea bioluminescent organism discovering a sunken probe.",
    ),
    (
        "Interpersonal",
        "How do I gently tell my longtime co-founder that I want to step back from day-to-day operations next quarter?",
    ),
    (
        "Policy Memo",
        "Draft an enterprise SOC-2 incident response escalation policy covering severity tiers, SLA windows, and audit retention.",
    ),
    (
        "Everyday How-To",
        "What is the quickest way to get burnt caramel off the bottom of an enameled cast-iron Dutch oven without scratching it?",
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Timed Zero-VRAM Pre-Prefill CPU Router Demo")
    ap.add_argument(
        "--backend",
        choices=["4b_c99_w8a32", "4b_w8fp32", "4b_torch_w8fp32", "4b_w8a8", "08b_w8fp32", "c99"],
        default=DEFAULT_PRE_PREFILL_BACKEND,
    )
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    router = create_pre_prefill_router(backend=args.backend, num_threads=args.threads)
    init_s = time.perf_counter() - t0
    torch_loaded = "torch" in sys.modules
    vram_b = (sys.modules["torch"].cuda.memory_allocated() if (torch_loaded and sys.modules["torch"].cuda.is_available()) else 0)

    # One warm-up call to initialize OpenMP / threadpool caches
    _ = router.route_prompt("Warmup prompt for threadpool.")

    print(
        f"Backend: {args.backend} (threads={args.threads}, torch_imported={torch_loaded}) | "
        f"Init: {init_s*1000.0:.1f} ms | GPU VRAM allocated: {vram_b} bytes\n"
    )
    hdr = (
        f"{'Domain':16s} | {'Toks':>4s} | {'Latency':>9s} | {'ms/tok':>7s} | "
        f"{'Trit':>7s} | {'Cell':>4s} | {'LoRA Route':26s} | {'Solver':19s} | {'Temp':>4s} | {'Bud':>4s}"
    )
    print(hdr)
    print("-" * len(hdr))

    lats: list[float] = []
    for label, prompt in DEMO_PROMPTS:
        if hasattr(router, "encode_ids"):
            ntok = len(router.encode_ids(prompt))
        elif hasattr(router, "tok"):
            ntok = len(router.tok(prompt, truncation=True, max_length=512).input_ids)
        else:
            ntok = len(prompt.split())
        ts = time.perf_counter()
        dec = router.route_prompt(prompt)
        ms = (time.perf_counter() - ts) * 1000.0
        lats.append(ms)
        print(
            f"{label:16s} | {ntok:4d} | {ms:7.2f}ms | {ms/max(1, ntok):5.2f}ms | "
            f"{dec.trit_key:7s} | {dec.cell_id:4d} | {dec.lora_route_name:26s} | "
            f"{dec.solver_route_name:19s} | {dec.temperature:4.2f} | {dec.token_budget:4d}"
        )

    tb0 = time.perf_counter()
    if hasattr(router, "route_prompts_batch"):
        _ = router.route_prompts_batch([p for _, p in DEMO_PROMPTS])
    else:
        for _, p in DEMO_PROMPTS:
            _ = router.route_prompt(p)
    batch_ms = (time.perf_counter() - tb0) * 1000.0
    vram_after = (sys.modules["torch"].cuda.memory_allocated() if ("torch" in sys.modules and sys.modules["torch"].cuda.is_available()) else 0)

    print("-" * len(hdr))
    print(f"Single-prompt mean: {sum(lats)/len(lats):.2f} ms (min {min(lats):.2f} ms, max {max(lats):.2f} ms)")
    print(f"Batched (N={len(DEMO_PROMPTS)}) total: {batch_ms:.2f} ms ({batch_ms/len(DEMO_PROMPTS):.2f} ms/prompt) | GPU VRAM after run: {vram_after} bytes")


if __name__ == "__main__":
    main()
