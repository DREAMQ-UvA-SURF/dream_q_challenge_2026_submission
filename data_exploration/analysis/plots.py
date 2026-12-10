"""Plot functions for the DREAM-Q retrospective data. Each returns a matplotlib Figure.

Colors follow one fixed assignment everywhere: positives orange, negatives blue,
unlabeled warm gray (context only), so a molecule set always looks the same across figures.
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

from . import features as F

SURFACE, INK, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#c3c2b7"
COLORS = {"positive": "#eb6834", "negative": "#2a78d6", "unlabeled": "#c3c2b7"}


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.titlesize": 11, "axes.titlelocation": "left", "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 2, "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    })


def _title(fig, title, subtitle=None, **layout):
    """Lay out the axes under a fixed-height header, then draw title and subtitle in it."""
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / h), **layout)
    fig.text(0.01, 1 - 0.12 / h, title, ha="left", va="top", fontsize=13, fontweight="bold")
    if subtitle:
        fig.text(0.01, 1 - 0.42 / h, subtitle, ha="left", va="top", fontsize=9, color=MUTED)


def _wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return p, c - h, c + h


def descriptor_distributions(df, cols=None):
    """Small multiples: negatives as a density histogram, positives as dots, with medians marked."""
    lab = df[df["set"] != "unlabeled"]
    cols = cols or [c for c in F.DESCRIPTORS if lab[c].nunique() > 1]  # drops Charge: all labeled molecules are neutral
    ncol = 4
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.5 * nrow))
    rng = np.random.default_rng(0)
    for ax, c in zip(axes.flat, cols):
        neg, pos = lab.loc[lab["set"] == "negative", c], lab.loc[lab["set"] == "positive", c]
        discrete = neg.nunique() <= 15
        bins = np.arange(neg.min() - 0.5, neg.max() + 1.5) if discrete else 40
        ax.hist(neg, bins=bins, density=True, color=COLORS["negative"], alpha=0.35, lw=0)
        y0 = ax.get_ylim()[1]
        ax.scatter(pos + (rng.uniform(-0.2, 0.2, len(pos)) if discrete else 0),
                   y0 * (1.05 + rng.uniform(0, 0.15, len(pos))), s=14, color=COLORS["positive"],
                   edgecolor=SURFACE, lw=0.8, zorder=3, clip_on=False)
        for s, v in (("negative", neg.median()), ("positive", pos.median())):
            ax.axvline(v, color=COLORS[s], lw=1.5, ls="--" if s == "negative" else "-")
        ax.set_title(c)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
    for ax in axes.flat[len(cols):]:
        ax.set_visible(False)
    fig.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color=COLORS["negative"], alpha=0.35, lw=0, label="negatives (density)"),
        plt.Line2D([], [], marker="o", ls="", color=COLORS["positive"], label="positives (each dot one molecule)"),
        plt.Line2D([], [], color=MUTED, ls="--", label="negative median"),
        plt.Line2D([], [], color=MUTED, label="positive median")],
        loc="upper right", ncol=4, bbox_to_anchor=(1, 1 - 0.1 / fig.get_figheight()))
    _title(fig, "Physicochemical descriptors: positives vs negatives",
           f"{len(neg):,} negatives, {len(pos)} positives (revealed labels)")
    return fig


def hit_rate_by_bin(df, cols=("sp2 fraction", "Fsp3", "RotB", "HBD", "aromatic NH", "AroRings"), n_bins=5):
    """Hit rate per bin with 95% Wilson intervals: where in descriptor space positives concentrate."""
    lab = df[df["set"] != "unlabeled"]
    base = lab["Label"].mean()
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True)
    for ax, c in zip(axes.flat, cols):
        v = lab[c]
        if v.nunique() <= 12:
            lo, hi = v.quantile(0.02), v.quantile(0.98)
            b = v.clip(lo, hi)
            g = lab.groupby(b).agg(k=("Label", "sum"), n=("Label", "size"))
            names = [f"≤{x:.0f}" if x == lo else f"≥{x:.0f}" if x == hi else f"{x:.0f}" for x in g.index]
        else:
            b = pd.qcut(v, n_bins, duplicates="drop")
            g = lab.groupby(b, observed=True).agg(k=("Label", "sum"), n=("Label", "size"))
            fmt = "{:.0f}" if v.abs().max() > 10 else "{:.2f}"
            names = [f"{fmt.format(max(i.left, v.min()))}–{fmt.format(i.right)}" for i in g.index]
        p, l, h = _wilson(g["k"].values, g["n"].values)
        x = np.arange(len(g))
        ax.bar(x, p * 100, width=0.6, color=COLORS["positive"], lw=0)
        ax.errorbar(x, p * 100, yerr=[(p - l) * 100, (h - p) * 100], fmt="none", ecolor=MUTED, lw=1, capsize=3)
        ax.axhline(base * 100, color=MUTED, ls="--", lw=1)
        ax.set_xticks(x, [f"{nm}\n{int(k)}/{n}" for nm, k, n in zip(names, g["k"], g["n"])], fontsize=7)
        ax.set_title(c)
    axes[0, 0].set_ylabel("hit rate (%)")
    axes[1, 0].set_ylabel("hit rate (%)")
    _title(fig, "Hit rate across descriptor bins",
           f"bars = positive rate per bin (95% Wilson CI), ticks show positives/molecules; dashed = overall rate {base:.2%}",
           h_pad=2.5)
    return fig


def similarity_profiles(df, n_unlabeled=2000, n_draws=50, seed=0):
    """Nearest-neighbour Tanimoto, always against reference sets of the SAME size."""
    rng = np.random.default_rng(seed)
    lab = df[df["set"] != "unlabeled"]
    fps = F.fingerprints(lab["SMILES"])
    pos_i = np.where(lab["set"] == "positive")[0]
    neg_i = np.where(lab["set"] == "negative")[0]
    pos_fps = [fps[i] for i in pos_i]
    unl_fps = F.fingerprints(df[df["set"] == "unlabeled"].sample(n_unlabeled, random_state=seed)["SMILES"])

    def matched_negatives(query, k):
        return np.concatenate([F.nearest_similarity(query, [fps[i] for i in rng.choice(neg_i, k, replace=False)])
                               for _ in range(n_draws)])

    panels = {
        f"A. Positive → nearest of {len(pos_i) - 1} references": {
            "other positives": F.nearest_similarity(pos_fps, pos_fps, exclude_self=True),
            "random negatives (size-matched)": matched_negatives(pos_fps, len(pos_i) - 1)},
        f"B. Unlabeled → nearest of {len(pos_i)} references": {
            "the positives": F.nearest_similarity(unl_fps, pos_fps),
            "random negatives (size-matched)": matched_negatives(unl_fps[:500], len(pos_i))},
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (title, curves) in zip(axes, panels.items()):
        for (name, v), col in zip(curves.items(), (COLORS["positive"], COLORS["negative"])):
            x = np.sort(v)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=col,
                    label=f"{name}  (median {np.median(v):.2f})")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Tanimoto similarity to nearest reference (Morgan r=2)")
        ax.legend(loc="lower right")
        ax.set_title(title)
    axes[0].set_ylabel("cumulative fraction")
    _title(fig, "Nearest-neighbour similarity, size-matched",
           f"curves further right = closer analogues; negative curves pool {n_draws} random draws")
    return fig, panels


def clusters(df, cutoff=0.6):
    """Butina clusters of the labeled set and where the positives fall.

    This mirrors how the organizers build the held-out set (clustering by similarity),
    so the returned table is the basis for the cluster-grouped CV split.
    """
    lab = df[df["set"] != "unlabeled"].reset_index(drop=True)
    cid = F.butina_clusters(F.fingerprints(lab["SMILES"]), cutoff)
    lab = lab.assign(cluster=cid)
    g = lab.groupby("cluster").agg(n=("Label", "size"), k=("Label", "sum"))
    pc = g[g["k"] > 0].sort_values(["k", "n"], ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(pc))
    ax.bar(x, pc["n"], width=0.7, color=COLORS["negative"], alpha=0.35, lw=0, label="molecules in cluster")
    ax.bar(x, pc["k"], width=0.7, color=COLORS["positive"], lw=0, label="positives in cluster")
    ax.set_xticks(x, pc.index, rotation=90, fontsize=7)
    ax.set_xlabel("cluster id (only clusters containing a positive)")
    ax.set_ylabel("molecules (log)")
    ax.set_yscale("log")
    ax.legend(loc="upper right")
    _title(fig, f"{len(pc)} of {len(g):,} Butina clusters hold the {int(g['k'].sum())} positives",
           f"Tanimoto distance ≤ {cutoff}; {(pc['k'] == 1).sum()} clusters hold a single positive, "
           f"{(pc['n'] == 1).sum()} positives have no neighbour at all")
    return fig, lab[["CatalogID", "Label", "cluster"]]


def roc_pr(y, scores, explain=None, threshold=None):
    """How AUC and AP arise: score distributions -> ROC curves -> precision-recall curves.

    `scores` maps a name to a 1-D score (higher = more likely positive; flip the sign of
    features that work in the other direction). `explain` names the score drawn in panel A,
    with `threshold` marked there and as the matching point on its ROC curve.
    """
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"]
    explain = explain or next(iter(scores))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.8))

    s = scores[explain]
    bins = np.linspace(s.min(), s.max(), 40)
    for lab_, name in ((0, "negative"), (1, "positive")):
        a1.hist(s[y == lab_], bins=bins, density=True, color=COLORS[name], alpha=0.45 if lab_ == 0 else 0.75,
                lw=0, label=f"{name}s ({(y == lab_).sum():,})")
    if threshold is not None:
        tpr_t, fpr_t = (s[y == 1] >= threshold).mean(), (s[y == 0] >= threshold).mean()
        a1.axvline(threshold, color=INK, lw=1.5)
        a1.text(threshold, a1.get_ylim()[1] * 0.97, f"  threshold {threshold:g}\n  {tpr_t:.0%} of positives above\n"
                f"  {fpr_t:.0%} of negatives above", va="top", fontsize=8, color=INK)
    a1.set_xlabel(explain)
    a1.set_yticks([])
    a1.legend(loc="upper left")
    a1.set_title(f"A. Score distributions: {explain}")

    a2.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", label="random (AUC 0.50)")
    for col, (name, sc) in zip(palette, scores.items()):
        fpr, tpr, _ = roc_curve(y, sc)
        auc = roc_auc_score(y, sc)
        a2.plot(fpr, tpr, color=col, label=f"{name}  (AUC {auc:.2f})")
        if name == explain:
            a2.fill_between(fpr, tpr, step="post", color=col, alpha=0.10, lw=0)
            if threshold is not None:
                a2.scatter([fpr_t], [tpr_t], s=60, color=col, edgecolor=SURFACE, lw=1.5, zorder=4)
                a2.annotate("threshold in A", (fpr_t, tpr_t), xytext=(12, -14), textcoords="offset points",
                            fontsize=8, color=INK)
    a2.set_xlabel("false-positive rate (negatives above threshold)")
    a2.set_ylabel("true-positive rate (positives above threshold)")
    a2.set_xlim(0, 1), a2.set_ylim(0, 1.01)
    a2.legend(loc="lower right")
    a2.set_title("B. ROC curves: AUC = shaded area")

    base = y.mean()
    a3.axhline(base * 100, color=AXIS, lw=1, ls="--", label=f"random (AP {base:.3f})")
    for col, (name, sc) in zip(palette, scores.items()):
        prec, rec, _ = precision_recall_curve(y, sc)
        prec, rec = prec[:-1], rec[:-1]  # drop sklearn's artificial (recall 0, precision 1) endpoint
        a3.step(rec, prec * 100, where="post", color=col, marker="o" if len(rec) < 5 else None, ms=5,
                label=f"{name}  (AP {average_precision_score(y, sc):.3f})")
    a3.set_yscale("log")
    a3.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    a3.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%" if v in (0.6, 2, 3, 5) else ""))
    a3.set_xlabel("recall (fraction of positives found)")
    a3.set_ylabel("precision (% of picks that are positive, log)")
    a3.set_xlim(0, 1)
    a3.legend(loc="upper right")
    a3.set_title("C. Precision-recall: what the top of the ranking looks like")
    _title(fig, "From a score to AUC and AP",
           f"{int(y.sum())} positives, {int((1 - y).sum()):,} negatives; each curve sweeps a threshold over one score")
    return fig


def positives_grid(df, cluster_table=None, highlight=("indazole", "anilide (aryl-NH-C=O)", "benzothiazole")):
    """All positives as 2D structures, highlighted by recurring motif, ordered by cluster if given."""
    pos = df[df["set"] == "positive"].copy()
    if cluster_table is not None:
        pos = pos.merge(cluster_table[["CatalogID", "cluster"]], on="CatalogID").sort_values("cluster")
    qs = [Chem.MolFromSmarts(F.MOTIFS[h]) for h in highlight]
    mols, atoms, legends = [], [], []
    for _, r in pos.iterrows():
        m = Chem.MolFromSmiles(r["SMILES"])
        hit = next((sorted(set().union(*m.GetSubstructMatches(q))) for q in qs if m.HasSubstructMatch(q)), [])
        mols.append(m)
        atoms.append(hit)
        legends.append(r["CatalogID"] + (f"  c{r['cluster']}" if "cluster" in r else ""))
    opts = Draw.MolDrawOptions()
    opts.setHighlightColour((0.92, 0.41, 0.20, 0.35))
    return Draw.MolsToGridImage(mols, molsPerRow=6, subImgSize=(260, 220), legends=legends,
                                highlightAtomLists=atoms, drawOptions=opts)


def mismatches_grid():
    """The IDs whose structure differs between the labeled and unlabeled files, side by side."""
    mm = F.structure_mismatches()
    mols, legends = [], []
    for _, r in mm.iterrows():
        for col, tag in (("SMILES_labeled", "labeled file"), ("SMILES_unlabeled", "unlabeled file")):
            mols.append(Chem.MolFromSmiles(r[col]))
            legends.append(f"{r['CatalogID']} ({tag}, label {r['Label']})")
    return Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(300, 220), legends=legends), mm


def feature_ranking(df, n_boot=200, seed=0):
    """Univariate signal of every candidate feature: AUC (with bootstrap 95% CI) and AP.

    Features that work in the low direction (e.g. Fsp3) are flipped and marked "(−)".
    Motifs that were picked by looking at the positives are hatched: their scores are optimistic.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    lab = df[df["set"] != "unlabeled"]
    y = lab["Label"].to_numpy(int)
    rng = np.random.default_rng(seed)
    boot = [rng.choice(len(y), len(y)) for _ in range(n_boot)]
    rows = []
    for c in F.candidate_features(df):
        v = lab[c].to_numpy(float)
        sign = 1 if roc_auc_score(y, v) >= 0.5 else -1
        s = sign * v
        aucs = [roc_auc_score(y[b], s[b]) for b in boot]
        name = c.removeprefix("motif:") + (" (−)" if sign < 0 else "")
        rows.append((name, c.removeprefix("motif:") in F.MINED, roc_auc_score(y, s),
                     *np.percentile(aucs, [2.5, 97.5]), average_precision_score(y, s)))
    t = pd.DataFrame(rows, columns=["feature", "mined", "AUC", "lo", "hi", "AP"]).sort_values("AUC")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 0.3 * len(t) + 1.6), sharey=True,
                                 gridspec_kw={"width_ratios": [1.4, 1]})
    yy = np.arange(len(t))
    for ax, col, xlab in ((a1, "AUC", "AUC (95% bootstrap CI)"), (a2, "AP", "average precision")):
        bars = ax.barh(yy, t[col] - (0.5 if col == "AUC" else 0), left=0.5 if col == "AUC" else 0,
                       height=0.65, color=COLORS["positive"], lw=0)
        for bar, mined in zip(bars, t["mined"]):
            if mined:
                bar.set(facecolor=SURFACE, edgecolor=COLORS["positive"], hatch="////", lw=1)
        ax.set_xlabel(xlab)
        ax.grid(axis="y", visible=False)
    a1.errorbar(t["AUC"], yy, xerr=[t["AUC"] - t["lo"], t["hi"] - t["AUC"]], fmt="none", ecolor=MUTED, lw=1, capsize=2)
    a1.axvline(0.5, color=MUTED, lw=1)
    a1.set_xlim(0.4, 1)
    a2.axvline(y.mean(), color=MUTED, ls="--", lw=1)
    a2.text(y.mean(), len(t) - 0.4, f" random {y.mean():.3f}", fontsize=7, color=MUTED, va="bottom")
    a1.set_yticks(yy, t["feature"])
    a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS["positive"], label="defined a priori"),
                       plt.Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor=COLORS["positive"], hatch="////",
                                     label="mined from the positives (optimistic)")], loc="lower right")
    _title(fig, "Which single features separate binders?",
           f"{int(y.sum())} positives, {int((1 - y).sum()):,} negatives; (−) = lower value means more likely a binder")
    return fig, t.iloc[::-1].reset_index(drop=True)


def feature_correlation(df, cols):
    """Spearman correlation between candidate features: redundant pairs waste a qubit each."""
    lab = df[df["set"] != "unlabeled"]
    C = lab[cols].astype(float).corr(method="spearman").to_numpy()
    names = [c.removeprefix("motif:") for c in cols]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    fig, ax = plt.subplots(figsize=(0.55 * len(cols) + 3, 0.5 * len(cols) + 1.8))
    ax.imshow(C, cmap=cmap, vmin=-1, vmax=1)
    for i in range(len(cols)):
        for j in range(len(cols)):
            if i != j:
                ax.text(j, i, f"{C[i, j]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=7,
                        color=INK if abs(C[i, j]) < 0.6 else SURFACE, fontweight="bold" if abs(C[i, j]) >= 0.6 else None)
    ax.set_xticks(range(len(cols)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), names)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _title(fig, "Feature redundancy (Spearman ρ)", "blue = rise together, red = opposite; |ρ| ≥ 0.6 in bold: keep one of the pair")
    return fig


def _top_enrichment(y, s, frac=0.05):
    """Enrichment factor in the top `frac` of the ranking, splitting ties at the cut fairly (binary features)."""
    n = max(1, int(round(frac * len(s))))
    t = np.sort(s)[-n]
    above, tied = s > t, s == t
    hits = y[above].sum() + y[tied].mean() * (n - above.sum())
    return hits / n / y.mean()


def feature_shortlist(df, cluster_table, k=8, max_rho=0.6, n_boot=300, seed=0):
    """A clear ranking of the k most useful single features, with cluster-bootstrap uncertainty.

    Shortlist rule: only features defined a priori (no motifs mined from the positives), ranked by
    AP; a feature is skipped if |Spearman rho| >= max_rho with one already on the list. Intervals
    come from resampling whole Butina clusters, which mimics the organizers' clustered test set.
    "Top-3 stability" is how often a feature lands in the top 3 by AP across those resamples.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    lab = df[df["set"] != "unlabeled"].merge(cluster_table[["CatalogID", "cluster"]], on="CatalogID")
    y = lab["Label"].to_numpy(int)
    cands = [c for c in F.candidate_features(df) if c.removeprefix("motif:") not in F.MINED]
    signed = {}
    for c in cands:
        v = lab[c].to_numpy(float)
        signed[c] = v if roc_auc_score(y, v) >= 0.5 else -v
    ap = {c: average_precision_score(y, s) for c, s in signed.items()}
    rho = lab[cands].astype(float).corr(method="spearman").abs()
    short, skipped = [], {}
    for c in sorted(cands, key=ap.get, reverse=True):
        clash = next((o for o in short if rho.loc[c, o] >= max_rho), None)
        if clash:
            skipped[c] = clash
        elif len(short) < k:
            short.append(c)

    groups = lab.groupby("cluster").indices
    keys = np.array(list(groups))
    rng = np.random.default_rng(seed)
    stats = {c: {"AUC": [], "AP": [], "EF5%": []} for c in short}
    top3 = {c: 0 for c in short}
    for _ in range(n_boot):
        idx = np.concatenate([groups[g] for g in rng.choice(keys, len(keys))])
        yb = y[idx]
        if yb.sum() < 2:
            continue
        aps = {}
        for c in short:
            sb = signed[c][idx]
            stats[c]["AUC"].append(roc_auc_score(yb, sb))
            stats[c]["AP"].append(aps.setdefault(c, average_precision_score(yb, sb)))
            stats[c]["EF5%"].append(_top_enrichment(yb, sb))
        for c in sorted(aps, key=aps.get, reverse=True)[:3]:
            top3[c] += 1
    n_ok = len(stats[short[0]]["AP"])
    point = {c: {"AUC": roc_auc_score(y, signed[c]), "AP": ap[c], "EF5%": _top_enrichment(y, signed[c])} for c in short}

    def label(c):
        neg = (signed[c] is not None) and roc_auc_score(y, lab[c].to_numpy(float)) < 0.5
        return f"{c.removeprefix('motif:')}{' (−)' if neg else ''}"

    cols = [("AUC", "AUC", 0.5), ("AP", "average precision", y.mean()), ("EF5%", "enrichment in top 5% (×)", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.48 * k + 2.0), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 0.7]})
    yy = np.arange(len(short))[::-1]
    for ax, (key, xlab, ref) in zip(axes, cols):
        for yi, c in zip(yy, short):
            lo, hi = np.percentile(stats[c][key], [2.5, 97.5])
            ax.plot([lo, hi], [yi, yi], color=COLORS["positive"], lw=2, solid_capstyle="round", alpha=0.45)
            ax.scatter([point[c][key]], [yi], s=60, color=COLORS["positive"], edgecolor=SURFACE, lw=1.5, zorder=3)
            ax.text(point[c][key], yi + 0.28, f"{point[c][key]:.3g}", ha="center", va="bottom", fontsize=7, color=MUTED)
        ax.axvline(ref, color=MUTED, ls="--", lw=1)
        ax.set_xlabel(xlab)
        ax.grid(axis="y", visible=False)
    axes[1].text(y.mean(), len(short) - 0.45, f" random {y.mean():.3f}", fontsize=7, color=MUTED)
    stab = np.array([top3[c] / n_ok * 100 for c in short])
    axes[3].barh(yy, stab, height=0.55, color=COLORS["positive"], lw=0)
    for yi, v in zip(yy, stab):
        axes[3].text(v + 2, yi, f"{v:.0f}%", va="center", fontsize=8, color=INK)
    axes[3].set_xlim(0, 115)
    axes[3].set_xlabel("in top 3 by AP (% of resamples)")
    axes[3].grid(axis="y", visible=False)
    n_robust = int((stab >= 50).sum())  # features that are in the top 3 in most resamples
    if 0 < n_robust < len(short):
        cut = yy[n_robust - 1] - 0.5
        for ax in axes:
            ax.axhline(cut, color=INK, lw=1, ls=":")
        axes[3].text(112, cut - 0.15, f"below: order is noise\n(top 3 in <50% of resamples)",
                     ha="right", va="top", fontsize=7, color=MUTED)
    axes[0].set_yticks(yy, [f"{i + 1}. {label(c)}" for i, c in enumerate(short)])
    skip_txt = "; ".join(f"{c.removeprefix('motif:')} (≈ {o.removeprefix('motif:')})" for c, o in skipped.items()
                         if ap[c] >= ap[short[-1]])
    _title(fig, f"Feature shortlist: the {k} most useful single features",
           f"ranked by AP · a priori features only, no pair with |ρ| ≥ {max_rho} · dots = full data, bars = 95% "
           f"interval over {n_ok} cluster resamples" + (f" · skipped as redundant: {skip_txt}" if skip_txt else ""))
    table = pd.DataFrame([{"rank": i + 1, "feature": label(c), **{k_: point[c][k_] for k_ in ("AUC", "AP", "EF5%")},
                           "top3_stability_%": top3[c] / n_ok * 100} for i, c in enumerate(short)])
    return fig, table
