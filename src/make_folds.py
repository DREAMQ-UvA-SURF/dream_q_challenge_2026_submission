"""Generate the shared cluster-grouped CV folds (data/fold_assignments.csv).

Run once; commit the output. Everyone reads the file instead of re-splitting,
so all models are evaluated on identical folds.

    python src/make_folds.py \
        --labels data/retrospective_revealed_labels.csv \
        --clusters data_exploration/clusters.csv \
        --out data/fold_assignments.csv --folds 4 --seed 42
"""
import argparse, hashlib
import pandas as pd, numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/retrospective_revealed_labels.csv")
    ap.add_argument("--clusters", default="data_exploration/clusters.csv")
    ap.add_argument("--out", default="data/fold_assignments.csv")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    labels = pd.read_csv(a.labels)
    clus = pd.read_csv(a.clusters)[["CatalogID", "cluster"]]
    df = labels.merge(clus, on="CatalogID", how="left")
    if df["cluster"].isna().any():
        raise SystemExit(f"{int(df['cluster'].isna().sum())} molecules have no cluster")
    df["Label"] = df["Label"].astype(int)

    sgkf = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    df["fold"] = -1
    for f, (_, te) in enumerate(sgkf.split(df, df["Label"], groups=df["cluster"])):
        df.loc[te, "fold"] = f
    assert (df["fold"] >= 0).all()
    assert (df.groupby("cluster")["fold"].nunique() == 1).all(), "a cluster spans folds"

    out = df[["CatalogID", "cluster", "Label", "fold"]]
    out.to_csv(a.out, index=False)
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()[:16]
    print(f"wrote {a.out}  ({len(out)} molecules, {out['Label'].sum()} hits, "
          f"{a.folds} folds, seed {a.seed})  sha256:{h}")
    print(out.groupby("fold").agg(mols=("CatalogID", "size"), hits=("Label", "sum")).to_string())


if __name__ == "__main__":
    main()
