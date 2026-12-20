#!/usr/bin/env python3
"""
bench_cpu_scaling.py — Empirical Zero-VRAM CPU Batching, Thread & Shared-Memory Multi-Worker
Scaling Benchmark (`L0..10` 11-layer slices) on `Intel Core i7-4790K @ 4.00-4.40 GHz`
(4 physical cores / 8 threads, AVX2+FMA, DDR3, 0 GPU VRAM).
"""
from __future__ import annotations

import csv
import ctypes
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.multiprocessing as tmp

import exp1_build_zero_vram_router as b
from distill_qwen08b_cpu_router import install_dual_device_deltanet_patch
from qwen08b_cpu_router import Qwen08BSlicedCPURouter81
from qwen4b_l10_int8_cpu_router import Qwen4BL10SlicedCPURouter81
from zero_vram_router import DEFAULT_SO, DEFAULT_WEIGHTS, _CRoutingPrior81

OUT_SCALING_JSON = Path("/home/essobi/exp1/cpu_scaling_benchmark.json")


def load_lima_test_prompts() -> list[str]:
    prompts: list[str] = []
    with open(b.ORTH_TSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] == "test":
                prompts.append(r["prompt"])
    return prompts


def _rate_dict(pps: float, threads_or_workers: int, label: str = "") -> dict:
    d = {
        "threads_or_workers": threads_or_workers,
        "prompts_per_sec": round(pps, 2),
        "prompts_per_min": round(pps * 60.0, 1),
        "prompts_per_hour": int(round(pps * 3600.0)),
        "prompts_per_day": int(round(pps * 86400.0)),
        "ms_per_prompt_effective": round(1000.0 / pps, 4),
    }
    if label:
        d["topology"] = label
    return d


# ---------------------------------------------------------------------------
# 1. C99 Multi-Worker Scaling (`1, 2, 4, 8` OS Processes)
# ---------------------------------------------------------------------------

def _c99_worker(args: tuple[list[bytes], int]) -> int:
    encoded_prompts, iters = args
    lib = ctypes.CDLL(str(DEFAULT_SO))
    lib.tr81_create.argtypes = [ctypes.c_char_p]
    lib.tr81_create.restype = ctypes.c_void_p
    lib.tr81_free.argtypes = [ctypes.c_void_p]
    lib.tr81_route_pre_prefill.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(_CRoutingPrior81),
        ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.tr81_route_pre_prefill.restype = ctypes.c_int

    ctx = ctypes.c_void_p(lib.tr81_create(str(DEFAULT_WEIGHTS).encode("utf-8")))
    z_arr = (ctypes.c_float * 4)()
    pr = _CRoutingPrior81()
    dyn_bud = ctypes.c_uint16()
    lens = [len(p) for p in encoded_prompts]

    for pb, ln in zip(encoded_prompts[:32], lens[:32]):
        lib.tr81_route_pre_prefill(ctx, pb, ln, z_arr, ctypes.byref(pr), ctypes.byref(dyn_bud))

    acc = 0
    for _ in range(iters):
        for pb, ln in zip(encoded_prompts, lens):
            acc += lib.tr81_route_pre_prefill(ctx, pb, ln, z_arr, ctypes.byref(pr), ctypes.byref(dyn_bud))
    lib.tr81_free(ctx)
    return acc


def bench_c99_scaling(prompts: list[str]) -> dict:
    enc = [p.encode("utf-8", errors="ignore") for p in prompts]
    res = {}
    iters_per_worker = 80
    for nw in (1, 2, 4, 8):
        ctx_mp = mp.get_context("spawn")
        with ctx_mp.Pool(processes=nw) as pool:
            pool.map(_c99_worker, [(enc[:30], 2)] * nw)
            t0 = time.perf_counter()
            pool.map(_c99_worker, [(enc, iters_per_worker)] * nw)
            dt = time.perf_counter() - t0
        pps = (nw * len(enc) * iters_per_worker) / dt
        res[f"workers_{nw}"] = _rate_dict(pps, nw, f"{nw}x1t_processes")
        print(f"  [C99 | workers={nw}] {pps:,.1f} prompts/s ({pps*3600:,.0f}/hr, {pps*86400:,.0f}/day)", flush=True)
    return res


# ---------------------------------------------------------------------------
# 2. Spawn + POSIX Shared-Memory (`/dev/shm`) Multi-Worker Entrypoint
# ---------------------------------------------------------------------------

def _spawn_shm_worker(
    worker_id: int,
    shared_model,
    router_cls_name: str,
    chunk_prompts: list[str],
    num_threads: int,
    bs: int,
    ready_q,
    start_ev,
    done_q,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    install_dual_device_deltanet_patch()
    torch.set_num_threads(num_threads)

    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from distill_qwen08b_cpu_router import compute_surf_4
    from qwen4b_l10_int8_cpu_router import compute_exact_surf_4

    snap = snapshot_download("Qwen/Qwen3.5-0.8B" if "08B" in router_cls_name else "Qwen/Qwen3.5-4B", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    if getattr(tok, "bos_token_id", None) is not None and hasattr(tok, "add_bos_token"):
        tok.add_bos_token = True
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    pad_id = int(tok.pad_token_id)
    surf_fn = compute_surf_4 if "08B" in router_cls_name else compute_exact_surf_4

    def _run_batch(plist: list[str], bsz: int) -> int:
        sf = surf_fn(plist)
        ids_all = tok(plist, truncation=True, max_length=512).input_ids
        order = np.argsort([len(x) for x in ids_all])
        with torch.inference_mode():
            for s in range(0, len(plist), bsz):
                bidx = order[s : s + bsz]
                seqs = [ids_all[int(i)] for i in bidx]
                ml = max(len(x) for x in seqs)
                ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
                msk = torch.zeros((len(seqs), ml), dtype=torch.long)
                for ri, sq in enumerate(seqs):
                    ids[ri, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                    msk[ri, : len(sq)] = 1
                _ = shared_model(ids, msk, torch.from_numpy(sf[bidx]))
        return len(plist)

    # Warmup in clean OpenMP runtime!
    _run_batch(chunk_prompts[: min(4, len(chunk_prompts))], min(2, bs))
    ready_q.put(worker_id)
    start_ev.wait()
    n_done = _run_batch(chunk_prompts, bs)
    done_q.put(n_done)


def bench_neural_router(
    name: str,
    router_obj,
    prompts: list[str],
    test_shm_workers: bool = True,
    n_thread_sample: int = 24,
    n_batch_sample: int = 64,
) -> dict:
    t_sub = prompts[:n_thread_sample]
    b_sub = prompts[:n_batch_sample]

    torch.set_num_threads(4)
    _ = router_obj.route_prompts_batch(t_sub[:8], batch_size=4)

    # A. Thread sweep (1, 2, 4, 8) at B=4
    thread_scaling = {}
    for nt in (1, 2, 4, 8):
        torch.set_num_threads(nt)
        sample_cur = t_sub[:12] if nt == 8 else t_sub
        _ = router_obj.route_prompts_batch(sample_cur[:4], batch_size=4)
        t0 = time.perf_counter()
        _ = router_obj.route_prompts_batch(sample_cur, batch_size=4)
        dt = time.perf_counter() - t0
        pps = len(sample_cur) / dt
        thread_scaling[f"threads_{nt}"] = _rate_dict(pps, nt, f"1w_x_{nt}t")
        print(
            f"  [{name} | B=4 | threads={nt}] {pps:.2f} prompts/s "
            f"({1000.0/pps:.1f} ms/prompt | {pps*3600:,.0f}/hr | {pps*86400:,.0f}/day)",
            flush=True,
        )

    best_nt = max((1, 2, 4), key=lambda t: thread_scaling[f"threads_{t}"]["prompts_per_sec"])
    torch.set_num_threads(best_nt)

    # B. Batch-size sweep (B = 1, 2, 4, 8, 16, 32) at best physical threads
    batch_scaling = {}
    for bs in (1, 2, 4, 8, 16, 32):
        s_prompts = b_sub[:24] if bs == 1 else b_sub
        t0 = time.perf_counter()
        if bs == 1:
            for p in s_prompts:
                _ = router_obj.route_prompt(p)
        else:
            _ = router_obj.route_prompts_batch(s_prompts, batch_size=bs)
        dt = time.perf_counter() - t0
        pps = len(s_prompts) / dt
        batch_scaling[f"batch_{bs}"] = {
            "batch_size": bs,
            **_rate_dict(pps, best_nt, f"1w_x_{best_nt}t"),
        }
        print(
            f"  [{name} | threads={best_nt} | B={bs:2d}] {pps:.2f} prompts/s "
            f"({1000.0/pps:.1f} ms/prompt | {pps*3600:,.0f}/hr | {pps*86400:,.0f}/day)",
            flush=True,
        )

    best_bs_entry = max(batch_scaling.values(), key=lambda x: x["prompts_per_sec"])
    best_bs = int(best_bs_entry["batch_size"])
    worker_topologies = {"1w_x_4t": best_bs_entry}

    # C. Shared-memory (`spawn` + `/dev/shm` `share_memory()`) multi-worker scaling on W8FP32 models!
    if test_shm_workers:
        router_obj.model.share_memory()
        cls_name = type(router_obj).__name__
        ctx = tmp.get_context("spawn")
        for nw, nt_w in ((2, 2), (4, 1)):
            chunks = [b_sub[i::nw] for i in range(nw)]
            sub_bs = max(2, min(best_bs, 4))
            ready_q = ctx.Queue()
            done_q = ctx.Queue()
            start_ev = ctx.Event()
            procs = [
                ctx.Process(
                    target=_spawn_shm_worker,
                    args=(wi, router_obj.model, cls_name, chunks[wi], nt_w, sub_bs, ready_q, start_ev, done_q),
                )
                for wi in range(nw)
            ]
            for p in procs:
                p.start()
            for _ in range(nw):
                ready_q.get(timeout=90)
            t0 = time.perf_counter()
            start_ev.set()
            tot_done = sum(done_q.get(timeout=180) for _ in range(nw))
            dt = time.perf_counter() - t0
            for p in procs:
                p.join(timeout=10)
            pps = tot_done / dt
            topo_key = f"{nw}w_x_{nt_w}t_shm"
            worker_topologies[topo_key] = {"batch_size": sub_bs, **_rate_dict(pps, nw * nt_w, topo_key)}
            print(
                f"  [{name} | {topo_key} | B={sub_bs}] {pps:.2f} prompts/s "
                f"({1000.0/pps:.1f} ms/prompt | {pps*3600:,.0f}/hr | {pps*86400:,.0f}/day)",
                flush=True,
            )

    peak = max(worker_topologies.values(), key=lambda x: x["prompts_per_sec"])
    return {
        "peak": peak,
        "thread_scaling_at_b4": thread_scaling,
        "batch_scaling_at_4t": batch_scaling,
        "worker_topologies": worker_topologies,
    }


def main() -> None:
    assert not torch.cuda.is_available(), "CUDA must be hidden!"
    prompts = load_lima_test_prompts()
    print(f"Loaded {len(prompts)} held-out LIMA prompts (mean ~42 tokens, range 6..184).\n", flush=True)

    results: dict = {
        "cpu_hardware": {
            "model": "Intel(R) Core(TM) i7-4790K @ 4.00GHz (4.40GHz boost, 2014 Haswell)",
            "physical_cores": 4,
            "logical_threads": 8,
            "isa": "AVX2 + FMA (no AVX-512 / VNNI / AMX)",
            "l3_cache_mib": 8,
            "memory": "16 GiB DDR3",
            "gpu_vram_bytes": 0,
        },
        "tiers": {},
    }

    print("=== Tier 1: Standalone C99 INT8 Router (74.50% exact trit, 1.78 MB) ===", flush=True)
    c99_ws = bench_c99_scaling(prompts)
    results["tiers"]["c99_int8"] = {
        "exact_trit_acc": 0.7450,
        "size_mb": 1.78,
        "peak": c99_ws["workers_8"],
        "worker_scaling": c99_ws,
    }

    print("\n=== Tier 2a: Sliced Qwen3.5-0.8B L0..10 W8A8 (11 layers, 369 MB) ===", flush=True)
    r08_w8a8 = Qwen08BSlicedCPURouter81(num_threads=4, quant_mode="w8a8_per_channel")
    results["tiers"]["qwen08b_l0_10_w8a8"] = {
        "layers": "L0..10 (11 layers)",
        "exact_trit_acc": 0.8500,
        "size_mb": 369.00,
        **bench_neural_router("0.8B L0..10 W8A8", r08_w8a8, prompts, test_shm_workers=False, n_thread_sample=32, n_batch_sample=96),
    }
    del r08_w8a8
    gc.collect()

    print("\n=== Tier 2b: Sliced Qwen3.5-0.8B L0..10 W8FP32 (11 layers, 90.17% test / 91.65% ext, 369 MB) ===", flush=True)
    r08_fp32 = Qwen08BSlicedCPURouter81(num_threads=4, quant_mode="w8a32")
    results["tiers"]["qwen08b_l0_10_w8fp32"] = {
        "layers": "L0..10 (11 layers)",
        "exact_trit_acc": 0.9017,
        "val_ext_exact_trit_acc": 0.9165,
        "size_mb": 369.00,
        **bench_neural_router("0.8B L0..10 W8FP32", r08_fp32, prompts, test_shm_workers=True, n_thread_sample=32, n_batch_sample=96),
    }
    del r08_fp32
    gc.collect()

    print("\n=== Tier 3a: Cleaved Qwen3.5-4B L0..10 W8A8 (11 layers, 92.08% exact trit, 1.49 GiB) ===", flush=True)
    r4b_w8a8 = Qwen4BL10SlicedCPURouter81(num_threads=4, quant_mode="w8a8_per_channel")
    results["tiers"]["qwen4b_l0_10_w8a8"] = {
        "layers": "L0..10 (11 layers)",
        "exact_trit_acc": 0.9208,
        "size_mb": 1522.01,
        **bench_neural_router("4B L0..10 W8A8", r4b_w8a8, prompts, test_shm_workers=False, n_thread_sample=24, n_batch_sample=64),
    }
    del r4b_w8a8
    gc.collect()

    print("\n=== Tier 3b: Cleaved Qwen3.5-4B L0..10 W8FP32 (11 layers, 99.50% exact trit / 98.0% 81-cell, 1.49 GiB) ===", flush=True)
    r4b_fp32 = Qwen4BL10SlicedCPURouter81(num_threads=4, quant_mode="w8a32")
    results["tiers"]["qwen4b_l0_10_w8fp32"] = {
        "layers": "L0..10 (11 layers)",
        "exact_trit_acc": 0.9950,
        "cell81_acc": 0.9800,
        "size_mb": 1522.01,
        **bench_neural_router("4B L0..10 W8FP32", r4b_fp32, prompts, test_shm_workers=True, n_thread_sample=24, n_batch_sample=64),
    }
    del r4b_fp32
    gc.collect()

    proj = {}
    for k, v in results["tiers"].items():
        pps_4c = v["peak"]["prompts_per_sec"]
        proj[k] = {
            "measured_4core_haswell_i7_4790k": v["peak"],
            "conservative_16core_ryzen_4pods": _rate_dict(pps_4c * 4.0, 16, "4x_4core_pods"),
            "conservative_64core_epyc_16pods": _rate_dict(pps_4c * 16.0, 64, "16x_4core_pods"),
            "conservative_128core_dual_epyc_32pods": _rate_dict(pps_4c * 32.0, 128, "32x_4core_pods"),
        }
    results["multi_cpu_scaling_projections"] = proj

    OUT_SCALING_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved complete CPU scaling benchmark -> {OUT_SCALING_JSON}", flush=True)


if __name__ == "__main__":
    main()
