"""Metric plots for saved classical, QNN, and QAOA experiment results."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_comparison(series, run_name: str, path: str, *, pooled_oof_hits=None):
    """Plot mean fold metrics and optionally show pooled OOF HIT@30 separately."""
    rank = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("bedroc", "BEDROC")]
    enr = [("ef_1pct", "EF@1%"), ("ef_5pct", "EF@5%")]
    hits = [("hits_top_30", "HIT@30")]
    n = len(series)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), gridspec_kw={"width_ratios": [3, 2, 1.5]})
    for ax, group, title in ((axes[0], rank, "Ranking quality (higher = better, max 1.0)"),
                             (axes[1], enr, "Enrichment (x over random)"),
                             (axes[2], hits, "Mean per-fold hits in top 30")):
        x = np.arange(len(group))
        w = 0.8 / n
        for i, (label, summ, color) in enumerate(series):
            vals = [summ[k][0] for k, _ in group]
            errs = [summ[k][1] for k, _ in group]
            off = (i - (n - 1) / 2) * w
            ax.bar(x + off, vals, w, yerr=errs, label=label, color=color,
                   capsize=3, error_kw=dict(lw=1))
        ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in group])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper center",
               bbox_to_anchor=(0.5, 0.925), ncol=min(n, 3))
    fig.suptitle(f"Model performance — {run_name}", fontweight="bold")
    bottom = 0.09 if pooled_oof_hits else 0.0
    if pooled_oof_hits:
        counts = " | ".join(f"{label}: {count}" for label, count in pooled_oof_hits.items())
        fig.text(0.5, 0.02,
                 f"Pooled OOF HIT@30 (global top 30; within-fold percentile ranking): {counts}",
                 ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=[0, bottom, 1, 0.84])
    fig.savefig(path, dpi=150)
    plt.close(fig)
