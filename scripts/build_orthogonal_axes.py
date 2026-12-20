#!/usr/bin/env python3
"""Deconfound 15D Layer-10 features against [1, W, log(1+W), 1/W] and fit K=6 & K=4 Varimax bases.

Reproduces every length-regression R^2, Voronoi self-purity drop (93.5% -> 52.0% -> 43.5%),
Kaiser eigenvalue, and held-out LIMA-test (N=300) orthogonality & cell-coverage statistic in Part 1.

Usage:
    python3 scripts/build_orthogonal_axes.py
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_TSV = REPO_ROOT / "data" / "lima_15d_features.tsv"
DEFAULT_OUT_JSON = REPO_ROOT / "data" / "orthogonal_axes_transform.json"
DEFAULT_OUT_TSV = REPO_ROOT / "data" / "lima_orthogonal_6d_coords.tsv"

DROPPED_DIMS = ("meta_prompt_length", "format_procedural_instructional")

AXIS_NAMES_6D = [
    "imaginative_vs_practical",
    "code_solving_vs_humanities_lore",
    "algorithmic_vs_interpersonal",
    "everyday_personal_vs_institutional_rules",
    "phenomena_curiosity_vs_document_drafting",
    "formal_math_verification_vs_informal_howto",
]

AXIS_NAMES_4D = [
    "technical_inquiry_vs_narrative_lore",
    "imaginative_roleplay_vs_practical_realworld",
    "analytical_curiosity_vs_formal_drafting",
    "algorithmic_systems_vs_personal_domestic",
]


def varimax(Phi: np.ndarray, gamma: float = 1.0, max_iter: int = 200, tol: float = 1e-9):
    """Orthogonal Varimax rotation returning (rotated_loadings, rotation_matrix R)."""
    p, k = Phi.shape
    R = np.eye(k)
    d = 0.0
    for _ in range(max_iter):
        d_old = d
        Lambda = Phi @ R
        u, s, vt = np.linalg.svd(
            Phi.T @ (Lambda**3 - (gamma / p) * Lambda @ np.diag(np.sum(Lambda**2, axis=0)))
        )
        R = u @ vt
        d = float(np.sum(s))
        if d_old != 0.0 and d / d_old < 1.0 + tol:
            break
    return Phi @ R, R


def manifold_metrics(scores: np.ndarray, sources: list[str]) -> dict:
    uniq = sorted(set(sources))
    centroids = {}
    intras = {}
    for s in uniq:
        pts = scores[[i for i, x in enumerate(sources) if x == s]]
        c = pts.mean(axis=0)
        centroids[s] = c
        intras[s] = float(np.linalg.norm(pts - c, axis=1).mean())

    voronoi_own = {}
    for s in uniq:
        pts = scores[[i for i, x in enumerate(sources) if x == s]]
        dists = np.stack([np.linalg.norm(pts - centroids[t], axis=1) for t in uniq], axis=1)
        pred = np.argmin(dists, axis=1)
        voronoi_own[s] = round(float(np.mean(pred == uniq.index(s))), 4)

    wh_ratios = {}
    if "wikihow" in centroids:
        for s in uniq:
            if s == "wikihow":
                continue
            inter = float(np.linalg.norm(centroids["wikihow"] - centroids[s]))
            avg_intra = 0.5 * (intras["wikihow"] + intras[s])
            wh_ratios[s] = round(inter / avg_intra, 3)

    return {"voronoi_own_region": voronoi_own, "wikihow_inter_intra": wh_ratios}


def fit_orthogonal_basis(
    Sz_tr: np.ndarray,
    Sz_te: np.ndarray,
    keep_dims: list[str],
    evals: np.ndarray,
    evecs: np.ndarray,
    k: int,
    axis_names: list[str],
    tr_sources: list[str],
):
    loadings_pca = evecs[:, :k] * np.sqrt(evals[:k])
    loadings_rot, R = varimax(loadings_pca)
    W = (evecs[:, :k] / np.sqrt(evals[:k])) @ R
    scores_tr = Sz_tr @ W
    scores_te = Sz_te @ W

    for j in range(k):
        if loadings_rot[np.argmax(np.abs(loadings_rot[:, j])), j] < 0:
            loadings_rot[:, j] *= -1.0
            W[:, j] *= -1.0
            scores_tr[:, j] *= -1.0
            scores_te[:, j] *= -1.0

    axis_var = np.sum(loadings_rot**2, axis=0)
    order = np.argsort(axis_var)[::-1]
    loadings_rot = loadings_rot[:, order]
    W = W[:, order]
    scores_tr = scores_tr[:, order]
    scores_te = scores_te[:, order]
    axis_var = axis_var[order]

    c_tr = np.corrcoef(scores_tr.T)
    c_te = np.corrcoef(scores_te.T)
    p25 = np.percentile(scores_tr, 25, axis=0)
    p75 = np.percentile(scores_tr, 75, axis=0)

    def bin_rows(S):
        return [
            tuple("L" if row[j] <= p25[j] else ("H" if row[j] >= p75[j] else "M") for j in range(k))
            for row in S
        ]

    bins_tr = bin_rows(scores_tr)
    bins_te = bin_rows(scores_te)
    counts_tr = Counter(bins_tr)
    counts_te = Counter(bins_te)

    axes_meta = []
    for j in range(k):
        src_means = {
            s: round(float(np.mean([scores_tr[i, j] for i, x in enumerate(tr_sources) if x == s])), 4)
            for s in sorted(set(tr_sources))
        }
        axes_meta.append({
            "index": j,
            "name": axis_names[j],
            "variance_explained_pct": round(float(axis_var[j] / len(keep_dims) * 100.0), 2),
            "p25": round(float(p25[j]), 6),
            "p75": round(float(p75[j]), 6),
            "test_mean": round(float(scores_te[:, j].mean()), 4),
            "test_std": round(float(scores_te[:, j].std()), 4),
            "source_means_train": src_means,
            "loadings": {keep_dims[i]: round(float(loadings_rot[i, j]), 4) for i in range(len(keep_dims))},
            "score_weights": {keep_dims[i]: round(float(W[i, j]), 6) for i in range(len(keep_dims))},
        })

    return {
        "k": k,
        "total_variance_explained_pct": round(float(evals[:k].sum() / evals.sum() * 100.0), 2),
        "max_off_diag_corr_train": round(float(np.max(np.abs(c_tr - np.eye(k)))), 6),
        "max_off_diag_corr_test": round(float(np.max(np.abs(c_te - np.eye(k)))), 4),
        "corr_matrix_test": [[round(float(c_te[a, b]), 4) for b in range(k)] for a in range(k)],
        "cell_coverage": {
            "total_possible_cells": 3**k,
            "train_populated_cells": len(counts_tr),
            "train_coverage_pct": round(len(counts_tr) / (3**k) * 100.0, 2),
            "test_populated_cells": len(counts_te),
            "test_samples_in_train_cells": sum(v for cell, v in counts_te.items() if cell in counts_tr),
            "test_total_samples": len(scores_te),
        },
        "manifold_train": manifold_metrics(scores_tr, tr_sources),
        "axes": axes_meta,
    }, scores_tr, scores_te, bins_tr, bins_te


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-tsv", type=Path, default=DEFAULT_INPUT_TSV)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-tsv", type=Path, default=DEFAULT_OUT_TSV)
    args = ap.parse_args()

    with open(args.input_tsv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    all_dims = [c[:-4] for c in rows[0].keys() if c.endswith("_val")]
    X = np.array([[float(r[d + "_val"]) for d in all_dims] for r in rows], dtype=np.float64)
    sources = [r["source"] for r in rows]
    idxs = [int(r["idx"]) for r in rows]

    if "word_len" in rows[0]:
        word_lens = np.array([float(r["word_len"]) for r in rows], dtype=np.float64)
    else:
        word_lens = np.array([len(r["prompt"].split()) for r in rows], dtype=np.float64)

    if "how_to_prefix" in rows[0]:
        how_to = np.array([float(r["how_to_prefix"]) for r in rows], dtype=np.float64)
    else:
        how_to = np.array(
            [1.0 if r["prompt"].strip().lower().startswith("how to") else 0.0 for r in rows],
            dtype=np.float64,
        )

    inv_w = 1.0 / np.maximum(word_lens, 1.0)
    log_w = np.log1p(word_lens)

    train_mask = np.array([i < 1030 for i in idxs])
    test_mask = ~train_mask
    tr_sources = [s for s, m in zip(sources, train_mask) if m]

    Xtr_raw = X[train_mask]
    raw_mu = Xtr_raw.mean(axis=0)
    raw_sd = Xtr_raw.std(axis=0) + 1e-12
    Xz_tr = (Xtr_raw - raw_mu) / raw_sd
    Xz_te = (X[test_mask] - raw_mu) / raw_sd

    Z_len_tr = np.column_stack([np.ones(train_mask.sum()), word_lens[train_mask], log_w[train_mask], inv_w[train_mask]])
    Z_len_te = np.column_stack([np.ones(test_mask.sum()), word_lens[test_mask], log_w[test_mask], inv_w[test_mask]])
    beta_len, *_ = np.linalg.lstsq(Z_len_tr, Xz_tr, rcond=None)

    confound_audit = {}
    for i, d in enumerate(all_dims):
        v = Xz_tr[:, i]
        pred = Z_len_tr @ beta_len[:, i]
        r2_len = 1.0 - np.var(v - pred) / (np.var(v) + 1e-12)
        confound_audit[d] = {
            "r_word_len": round(float(np.corrcoef(v, word_lens[train_mask])[0, 1]), 4),
            "r_log_word_len": round(float(np.corrcoef(v, log_w[train_mask])[0, 1]), 4),
            "r_inv_word_len": round(float(np.corrcoef(v, inv_w[train_mask])[0, 1]), 4),
            "r_how_to": round(float(np.corrcoef(v, how_to[train_mask])[0, 1]), 4),
            "r2_length_basis": round(float(r2_len), 4),
        }

    Xres_tr = Xz_tr - Z_len_tr @ beta_len
    Xres_te = Xz_te - Z_len_te @ beta_len

    keep_idx = [i for i, d in enumerate(all_dims) if d not in DROPPED_DIMS]
    keep_dims = [all_dims[i] for i in keep_idx]

    S_tr = Xres_tr[:, keep_idx]
    S_te = Xres_te[:, keep_idx]
    res_mu = S_tr.mean(axis=0)
    res_sd = S_tr.std(axis=0) + 1e-12
    Sz_tr = (S_tr - res_mu) / res_sd
    Sz_te = (S_te - res_mu) / res_sd

    cov_tr = np.cov(Sz_tr.T)
    evals, evecs = np.linalg.eigh(cov_tr)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    basis_6d, scores6_tr, scores6_te, bins6_tr, bins6_te = fit_orthogonal_basis(
        Sz_tr, Sz_te, keep_dims, evals, evecs, 6, AXIS_NAMES_6D, tr_sources
    )
    basis_4d, scores4_tr, scores4_te, bins4_tr, bins4_te = fit_orthogonal_basis(
        Sz_tr, Sz_te, keep_dims, evals, evecs, 4, AXIS_NAMES_4D, tr_sources
    )

    artifact = {
        "source_file": args.input_tsv.name,
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "all_input_dims": all_dims,
        "dropped_dims": list(DROPPED_DIMS),
        "kept_dims": keep_dims,
        "length_basis": ["intercept", "word_len", "log1p_word_len", "inv_word_len"],
        "confound_audit_train": confound_audit,
        "manifold_raw_15d_train": manifold_metrics(Xz_tr, tr_sources),
        "manifold_clean_13d_train": manifold_metrics(Sz_tr, tr_sources),
        "eigenvalues_clean_13d": [round(float(e), 4) for e in evals],
        "preprocessing": {
            "raw_mean": {all_dims[i]: round(float(raw_mu[i]), 6) for i in range(len(all_dims))},
            "raw_std": {all_dims[i]: round(float(raw_sd[i]), 6) for i in range(len(all_dims))},
            "length_beta": {
                all_dims[i]: [round(float(b), 6) for b in beta_len[:, i]] for i in range(len(all_dims))
            },
            "residual_mean": {keep_dims[i]: round(float(res_mu[i]), 6) for i in range(len(keep_dims))},
            "residual_std": {keep_dims[i]: round(float(res_sd[i]), 6) for i in range(len(keep_dims))},
        },
        "canonical_6d": basis_6d,
        "compact_4d": basis_4d,
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)

    scores6_all = np.zeros((len(rows), 6), dtype=np.float64)
    scores4_all = np.zeros((len(rows), 4), dtype=np.float64)
    bins6_all = [None] * len(rows)
    bins4_all = [None] * len(rows)
    tr_i = te_i = 0
    for i, is_tr in enumerate(train_mask):
        if is_tr:
            scores6_all[i] = scores6_tr[tr_i]
            scores4_all[i] = scores4_tr[tr_i]
            bins6_all[i] = bins6_tr[tr_i]
            bins4_all[i] = bins4_tr[tr_i]
            tr_i += 1
        else:
            scores6_all[i] = scores6_te[te_i]
            scores4_all[i] = scores4_te[te_i]
            bins6_all[i] = bins6_te[te_i]
            bins4_all[i] = bins4_te[te_i]
            te_i += 1

    header = (
        ["idx", "split", "source", "word_len", "combo_6d", "combo_4d"]
        + [f"{name}_val" for name in AXIS_NAMES_6D]
        + [f"{name}_bin" for name in AXIS_NAMES_6D]
        + [f"{name}_val" for name in AXIS_NAMES_4D]
    )
    with open(args.out_tsv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        for i in range(len(rows)):
            w.writerow(
                [
                    idxs[i],
                    "train" if train_mask[i] else "test",
                    sources[i],
                    int(word_lens[i]),
                    ",".join(bins6_all[i]),
                    ",".join(bins4_all[i]),
                ]
                + [f"{scores6_all[i, j]:.6f}" for j in range(6)]
                + list(bins6_all[i])
                + [f"{scores4_all[i, j]:.6f}" for j in range(4)]
            )

    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_tsv} ({len(rows)} rows)")
    print(f"  Ch 261 r(1/W)={confound_audit['format_procedural_instructional']['r_inv_word_len']:+.4f}, R^2_len={confound_audit['format_procedural_instructional']['r2_length_basis']:.4f}")
    print(f"  Raw 15D wikihow Voronoi:   {artifact['manifold_raw_15d_train']['voronoi_own_region']['wikihow']*100:.1f}%")
    print(f"  Clean 13D wikihow Voronoi: {artifact['manifold_clean_13d_train']['voronoi_own_region']['wikihow']*100:.1f}%")
    print(f"  6D orthogonal: var={basis_6d['total_variance_explained_pct']}%, max|r|_tr={basis_6d['max_off_diag_corr_train']}, max|r|_te={basis_6d['max_off_diag_corr_test']}, wikihow={basis_6d['manifold_train']['voronoi_own_region']['wikihow']*100:.1f}%")
    print(f"  4D compact:    var={basis_4d['total_variance_explained_pct']}%, max|r|_tr={basis_4d['max_off_diag_corr_train']}, max|r|_te={basis_4d['max_off_diag_corr_test']}, cells={basis_4d['cell_coverage']['train_populated_cells']}/{basis_4d['cell_coverage']['total_possible_cells']}")


if __name__ == "__main__":
    main()
