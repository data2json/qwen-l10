# `qwen-l10` — Layer-10 Prompt Manifold, Steering & Zero-VRAM C99 Routing (`Qwen/Qwen3.5-4B` & `0.8B`)

Code, C99 inference engines, calibration matrices, and experimental logs accompanying the 5-part **Layer-10 (`L10`)** series on [logprobs.top](https://logprobs.top).

- **Companion Hugging Face Dataset (`1,330` LIMA coords, `19.5K` OOD projections, `2k` inverse-Jacobian + `1k` MILP `j2` synthetic sets, `104.6K` exact L10 teacher corpus):** [huggingface.co/datasets/essobi/qwen35-4b-l10-manifold](https://huggingface.co/datasets/essobi/qwen35-4b-l10-manifold)
- **Series tags:** `blog-2026-12-20-part1` .. `blog-2026-12-20-part5`

---

## Build & Quickstart

### 1. Part 1 — Length-Sink Deconfounding & Whitened `6D` / `4D` Varimax Bases (`<1s` CPU)
```bash
python3 scripts/orthogonality_audit.py
python3 scripts/build_orthogonal_axes.py
```

### 2. Parts 3, 4 & 5 — Compile Zero-VRAM Pure-C99 Routers (`libc + libm [+ libgomp]` only)
```bash
# 20 ns mid-prefill 4x21 collapse + 4.1 us pre-prefill raw-UTF8 INT8 Region-MLP router (1.78 MB weights included)
gcc -O3 -mavx2 -mfma -fno-math-errno -shared -fPIC c99/trit_router_81.c -lm -o c99/libtrit_router_81.so

# 42 KB pure-C99 mmap W8A32 Qwen3.5-4B L0..10 + cleaved [17, 9216] L10.down_proj engine
gcc -O3 -mavx2 -mfma -mf16c -fopenmp -fno-math-errno -shared -fPIC c99/qwen4b_l10_w8a32.c -lm -o c99/libqwen4b_l10_w8a32.so
```

---

## Repository Layout

| Directory / File | Series Part | Description |
| :--- | :---: | :--- |
| `c99/trit_router_81.{h,c}` + `trit_router_weights.bin` | Parts 3 & 5 | `19.7 ns` `4x21` collapse, `2,592 B` `81`-row `RoutingPrior81` lookup table, and `4.13 µs` (`389K prompts/s`) `1.78 MB` INT8 pre-tokenizer router |
| `c99/qwen4b_l10_w8a32.{h,c}` | Part 4 | `42 KB` pure-C99 `mmap` `W8A32` `Qwen3.5-4B` `L0–10` engine (`99.34%` dead-channel cleave on `L10.down_proj`, `16x6` AVX2 FMA, register-blocked DeltaNet, ragged `cu_seqlens` batching) |
| `routers/` | Parts 4 & 5 | `zero_vram_router.py`, `qwen4b_c99_w8a32_router.py`, `qwen4b_l10_int8_cpu_router.py`, `qwen08b_cpu_router.py`, `intern_decision_prompt_router.py`, `cell_routed_rubric.py` |
| `scripts/build_orthogonal_axes.py`, `orthogonality_audit.py`, `regex_validation.py`, `position_layer_variance.py`, `ood_generalization.py` | Part 1 | `1,891` position-layer sweeps, regex validation, `[1, W, log(1+W), 1/W]` deconfounding, OOD tests |
| `scripts/l10_steering_probe.py`, `datamix_steerer.py`, `telegraphic_cot_probe.py`, `j2_lima_pipeline.py` | Part 2 | 11-layer early-exit parity, Löwdin `U_sem` steering, inverse-Jacobian `2k` synthesis, MILP `j2` + phase-gated `s=0.40` telegraphic CoT |
| `scripts/build_zero_vram_router.py`, `extract_qwen_vocab_prior.py`, `expand_gpu_teacher_110k.py`, `ablate_cycle11.py` | Part 3 | `104.6K` exact L10 teacher distillation, bit-16 partitioned `67.5K` `L0+L10` Qwen vocab prior, bagged `int8` Softsign-Swish MLP compiler |
| `scripts/distill_qwen08b_l10_token_router.py`, `distill_qwen08b_cpu_router.py`, `verify_c99_w8a32_speed.py`, `bench_cpu_scaling.py` | Part 4 | `Qwen3.5-0.8B` `L0–10` multi-tap unit-RMSNorm Ridge warmstart vs. token co-distillation & CPU Pareto benchmarks |
| `data/` | Parts 1–5 | `lima_15d_features.tsv`, `orthogonal_axes_transform.json`, `l10_steering_vectors.npz`, `zero_vram_81_table.json`, `intern_decision_router_weights.json` |
| `logs/` | Parts 1–5 | Raw JSON/TSV evaluation logs for every table in Parts 1–5 |

## License

Code, C99 sources, and numeric transforms are released under Apache-2.0.
