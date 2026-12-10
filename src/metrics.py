"""Screening metrics for a 0.6%-positive hit-finding task.

Accuracy is useless here (predicting all-inactive scores 99.4%), so we score the
way virtual screening is actually judged: ranking quality and early enrichment.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import rankdata


def enrichment_factor(y, score, frac: float) -> float:
    """How many x more hits sit in the top `frac` of the ranking than at random."""
    y = np.asarray(y); n = len(y)
    k = max(1, int(round(frac * n)))
    top = np.argsort(-np.asarray(score))[:k]
    base = y.mean()
    return float(y[top].mean() / base) if base > 0 else 0.0


def bedroc(y, score, alpha: float = 20.0) -> float:
    """Truchon & Bayly (2007) BEDROC in [0, 1]; weights early ranks heavily."""
    y = np.asarray(y); order = np.argsort(-np.asarray(score)); y = y[order]
    N = len(y); n = int(y.sum())
    if n == 0 or n == N:
        return 0.0
    ra = n / N
    ranks = np.where(y == 1)[0] + 1
    rie = np.sum(np.exp(-alpha * ranks / N)) / ((ra * (1 - np.exp(-alpha))) / (np.exp(alpha / N) - 1))
    fac = (ra * np.sinh(alpha / 2)) / (np.cosh(alpha / 2) - np.cosh(alpha / 2 - alpha * ra))
    return float(rie * fac + 1.0 / (1 - np.exp(alpha * (1 - ra))))


def hits_at_k(y, score, k: int = 30) -> int:
    """Count positive samples among the ``k`` highest-scored samples."""
    y = np.asarray(y)
    score = np.asarray(score)
    if y.ndim != 1 or score.ndim != 1 or len(y) != len(score):
        raise ValueError("y and score must be one-dimensional arrays of equal length")
    if k < 1:
        raise ValueError("k must be at least 1")
    top = np.argsort(-score)[:min(k, len(score))]
    return int(np.sum(y[top] == 1))


def pooled_oof_hits_at_k(y, score, fold_id, k: int = 30) -> dict:
    """Count hits in a global out-of-fold top-k ranking.

    Each fold's scores come from a separately fitted model and may have a
    different scale. Convert each fold's scores to percentile ranks first,
    then rank all held-out samples together.
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    fold_id = np.asarray(fold_id)
    if y.ndim != 1 or score.ndim != 1 or fold_id.ndim != 1:
        raise ValueError("y, score, and fold_id must be one-dimensional")
    if not (len(y) == len(score) == len(fold_id)):
        raise ValueError("y, score, and fold_id must have equal lengths")
    if k < 1:
        raise ValueError("k must be at least 1")
    if not np.isfinite(score).all():
        raise ValueError("score must contain one finite out-of-fold score per sample")

    normalized = np.empty(len(score), dtype=float)
    for fold in np.unique(fold_id):
        mask = fold_id == fold
        n = int(mask.sum())
        if n == 1:
            normalized[mask] = 1.0
        else:
            normalized[mask] = (rankdata(score[mask], method="average") - 1) / (n - 1)

    top_k = min(k, len(y))
    hits = hits_at_k(y, normalized, top_k)
    # The leaderboard contains 300 molecules and selects 30 (10%). Estimate
    # its expected hit count from the top 10% of the pooled OOF ranking.
    selection_fraction = 30 / 300
    selected_count = min(len(y), max(1, int(np.ceil(len(y) * selection_fraction))))
    selected_hits = hits_at_k(y, normalized, selected_count)
    return {
        "hits_top_30": int(hits),
        "precision_top_30": float(hits / top_k),
        "top_k": int(top_k),
        "oof_selection_fraction": float(selection_fraction),
        "hits_in_oof_top_fraction": int(selected_hits),
        "oof_selected_count": int(selected_count),
        "estimated_hits_top_30_of_300": float(selected_hits / selected_count * 30),
        "rank_normalization": "within_fold_percentile",
    }


def all_metrics(y, score, hit_top_k: int = 30) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "ef_1pct": enrichment_factor(y, score, 0.01),
        "ef_5pct": enrichment_factor(y, score, 0.05),
        "bedroc": float(np.clip(bedroc(y, score), 0, 1)),
        f"hits_top_{hit_top_k}": hits_at_k(y, score, hit_top_k),
    }
