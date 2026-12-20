# `qwen-l10` — Layer-10 Prompt Manifold, Steering & Zero-VRAM Routing (`Qwen/Qwen3.5-4B`)

Code, calibration matrices, and experimental logs accompanying the **Layer-10 (`L10`)** series on [logprobs.top](https://logprobs.top).

- **Dataset & OOD feature projections:** [huggingface.co/datasets/essobi/qwen35-4b-l10-manifold](https://huggingface.co/datasets/essobi/qwen35-4b-l10-manifold)
- **Part 1 tag:** `blog-2026-12-20-part1` — *L10 Part 1: What Layer 10 Actually Encodes (and Three Ways Length Fools You)*

---

## Quickstart (Part 1 Reproduction, `<1s` CPU)

Reproduce the length-confound audit (`Ch 261` `r(1/W) = +0.959`, `R² = 0.923`), the `wikiHow` Voronoi self-purity collapse (`93.5% -> 61.0% -> 52.0% -> 43.5%`), and the whitened `K = 6` (`69.48%` variance) and `K = 4` (`52.99%` variance, `81 / 81` populated `3^4` cells) orthogonal Varimax bases from the numeric Layer-10 activation matrix (`N = 1,030` train + `N = 300` locked-out test):

```bash
python3 scripts/orthogonality_audit.py
python3 scripts/build_orthogonal_axes.py
```

Run the regex-vs-activation comparison against the Hugging Face dataset (`11 / 12` semantic channels fail regex replication; only `Ch 261` matches `"How to..."` at `r = 0.874`):

```bash
python3 scripts/regex_validation.py
```

Re-run full `Qwen/Qwen3.5-4B` hidden-state sweeps on GPU (optional):

```bash
python3 scripts/position_layer_variance.py --device cuda
python3 scripts/ood_generalization.py --device cuda
```

---

## Repository Layout (`blog-2026-12-20-part1`)

| Path | Description |
| :--- | :--- |
| `scripts/build_orthogonal_axes.py` | Regresses `[1, W, log(1+W), 1/W]` on train, drops `Ch 0` & `Ch 261`, fits `K=6` & `K=4` whitened Varimax bases, scores held-out `LIMA-test` (`N=300`) |
| `scripts/orthogonality_audit.py` | Computes `15 x 15` z-scored pairwise cosine matrix and flags `|cos| > 0.35` (`Ch 261` participates in `4 / 6` flagged pairs) |
| `scripts/regex_validation.py` | Tests keyword/pattern regex batteries against Layer-10 channels |
| `scripts/position_layer_variance.py` | Decomposes `36 positions x 31 layers` inter-source variance (`Pos 0` `0.227` vs. `Pos 4` `0.029`) |
| `scripts/ood_generalization.py` | Truncates `Qwen/Qwen3.5-4B` to `layers[0..10]` and evaluates KS `D` & Cohen's `d` on `UltraFeedback` (`test_sft`, `N=1,000`) |
| `data/lima_15d_features.tsv` | Numeric `1,330 x 15` Layer-10 features + `split`, `source`, `word_len`, `how_to_prefix` |
| `data/orthogonal_axes_transform.json` | Exact OLS length weights, eigenvalues, `6D` & `4D` Varimax loadings, score matrices, and `P25`/`P75` trit thresholds |
| `data/lima_orthogonal_6d_coords.tsv` | Deconfounded `6D` & `4D` continuous coordinates and ternary `L/M/H` cell assignments (`1,330` items) |
| `data/pca_weights.json` | Calibration weights for the 6 creative channels `[39, 1538, 2472, 334, 1010, 17]` |
| `logs/cache_inter_source.txt` | Raw `36 positions x 31 layers` inter-source variance log |
| `logs/cache_controlled_1891.txt` | Raw `61 positions x 31 layers = 1,891` `2560-dim` KMeans sweep log |
| `logs/regex_validation.json` | Archived August 2026 regex-vs-activation correlation audit |

## License

Code and numeric transforms are released under Apache-2.0. Underlying LIMA prompt splits follow [GAIR/lima](https://arxiv.org/abs/2305.11206).
