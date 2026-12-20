# Autoresearch Evaluation Summary: `tr81_route_pre_prefill` (C99 Standalone CPU Router)

- **Run ID:** `optimize-metric-261206-0733`
- **Archetype:** `optimize-metric` (`stop-at-verified`)
- **Final Orchestrator State:** `units = 0`, `next_hop = DONE`, `commit = b14bb84`

## 1. Before vs. After Metrics

| Split / Metric | Baseline (`fa68ae7`) | Verified Final (`b14bb84`) | Delta |
| :--- | :---: | :---: | :---: |
| **5-Fold OOF Exact Trit Accuracy (`LIMA-train`, N=1,030)** | `0.6466` | **`0.7432`** | **`+9.66%`** |
| **5-Fold OOF Mean Pearson `r` (4D)** | `0.7210` | **`0.8554`** | **`+0.1344`** |
| **5-Fold OOF Exact 81-Cell Match (`3^4`)** | `0.1971` | **`0.3165`** | **`+11.94%`** |
| **5-Fold OOF Within-1-Trit Accuracy** | `0.9869` | **`0.9995`** | **`+1.26%`** |
| **5-Fold OOF Opposite-Pole Flip (`L <-> H`)** | `0.0131` | **`0.0005` (`2/4120`)** | **`-96.3%` flips** |
| **Held-Out Test Exact Trit Accuracy (`LIMA-test`, N=300)** | `0.6550` | **`0.7450`** | **`+9.00%`** |
| **Held-Out Test Mean Pearson `r` (4D)** | `0.7004` | **`0.8733`** | **`+0.1729`** |
| **Held-Out Test Within-1-Trit Accuracy** | `0.9875` | **`0.9992`** | **`+1.17%`** |
| **Held-Out Test Opposite-Pole Flip (`L <-> H`)** | `0.0125` | **`0.0008` (`1/1200`)** | **`-93.6%` flips** |
| **Held-Out Test Mean L1 Lattice Distance** | `1.430` | **`1.023`** | **`-0.407` trits** |

## 2. Hard Runtime & Standalone C99 Guards

- **Binary Weights Footprint (`trit_router_weights.bin`):** `1,866,880` bytes (`1.78 MB <= 2.00 MB` limit; `0` bytes GPU VRAM).
- **Pre-Prefill Raw-String Latency (`tr81_route_pre_prefill`):** `4,128.44 ns` (`4.13 µs <= 5.00 µs` limit).
- **Mid-Prefill Exact 4x21 Latency (`tr81_route_exact_21`):** `20.90 ns` (`100.0%` exact cell parity, `2.51e-6` float32 max abs err).
- **C99 vs. Python Forward Parity:** `1.67e-6` max `|dz|` across all 300 test prompts (`2.15e-6` across 1,030 train prompts).
- **Dynamic Linking (`ldd libtrit_router_81.so`):** `libc.so.6` and `libm.so.6` only (`zero` heap allocations on hot path, `32B` / `2,592B` `RoutingPrior81` ABI preserved).

## 3. Cycle-by-Cycle Trajectory (`loop-results.tsv`)

| Cycle | Commit | OOF Trit Acc | OOF Mean `r` | Cell-81 Acc | Blob | C Latency (`ns`) | Decision | Key Change |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | `fa68ae7` | `0.646602` | `0.7210` | `0.1971` | `515 KB` | `1326.8` | `baseline` | Linear `32k` FNV-1a Ridge on `3k` prompts |
| 1 | `fa68ae7` | `0.637621` | `0.7025` | `0.1728` | `515 KB` | `1372.9` | `discard` | Unbounded IDF inflated singleton variance |
| 2 | `ce69118` | `0.665777` | `0.7648` | `0.2165` | `515 KB` | `1377.4` | `keep` | `+18.5k` offline L10 prompts (fold-local Ch3 imputation) |
| 3 | `ce69118` | `0.681796` | `0.7841` | `0.2379` | `516 KB` | `13642.3` | `guard_fail_discard` | `65k` buckets + `log1pf`-TF blew past `5 µs` |
| 4 | `ce69118` | `0.701699` | `0.7957` | `0.2515` | `516 KB` | `7260.9` | `guard_fail_discard` | `43k` RTX-4090 exact L10 teacher (`LexCollector` branch > `5 µs`) |
| 5 | `a26e7bc` | `0.701942` | `0.7934` | `0.2602` | `516 KB` | `2223.7` | `keep` | Macro-specialized register accum + `43k` GPU JPCG + Bayes-MAP |
| 6 | `a26e7bc` | `0.701942` | `0.7934` | `0.2602` | `516 KB` | `2223.7` | `discard` | Initial Region-MLP CSR buffer cap overflow (`cap_B`) |
| 7 | `a26e7bc` | `0.728398` | `0.8279` | `0.2990` | `1.54 MB` | `5286.1` | `guard_fail_discard` | `65k×24` `int8` Region-MLP (`+2.65%` acc, `286 ns` over `5 µs`) |
| 8 | `2f8cd11` | `0.725485` | `0.8270` | `0.3019` | `1.02 MB` | `4007.8` | `keep` | Per-channel `int8` + zero-multiply `int32` loop accum + `fp32` epilogue |
| 9 | `2f8cd11` | `0.724029` | `0.8272` | `0.3078` | `1.28 MB` | `2935.2` | `discard` | Unpartitioned `67.5k` Qwen word prior collided with n-gram buckets |
| 10 | `4c92d8f` | `0.733981` | `0.8384` | `0.3058` | `1.78 MB` | `3786.1` | `keep` | Bit-16 partitioned `131k` buckets (`0..65k` pure Qwen prior, `65k..131k` n-grams) + `8` `tanh` ordinal boundary channels |
| 11 | `b14bb84` | **`0.743204`** | **`0.8554`** | **`0.3165`** | **`1.78 MB`** | **`4165.6`** | **`keep` / `verified`** | `104.6k` exact L10 teacher + `67.5k` Layer-0+Layer-10 Qwen dual prior + `5×18=90` bagged Softsign-Swish MLP + smooth trit-hit loss |
