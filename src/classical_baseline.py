"""Classical baseline — refactored from the smiles_label_baseline notebook.

Two reusable pieces the pipeline imports:

1. `canonicalize_and_dedup` — the notebook's data hygiene: drop unparseable
   SMILES, remove structures whose copies disagree on the label, and collapse
   exact duplicate structures. All models then train on the same clean rows.

2. `make_classifier` — the classifier factory. Default is **XGBoost** (the
   state-of-the-art classical model for this fingerprint + bioactivity setting);
   logistic regression (the notebook's original) and random forest stay available.
   Class imbalance is handled per model: XGBoost via `scale_pos_weight`, the
   others via `class_weight="balanced"`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

RDLogger.DisableLog("rdApp.*")


def canonicalize_and_dedup(df: pd.DataFrame, smiles_col: str, label_col: str):
    """Return (clean_df, stats). clean_df has a 'canonical' SMILES column;
    use that column downstream so every model sees identical molecules."""
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in df[smiles_col]]
    valid = np.array([m is not None for m in mols])
    out = df.loc[valid].copy()
    out["canonical"] = [Chem.MolToSmiles(m, isomericSmiles=True) for m in mols if m is not None]

    nunique = out.groupby("canonical")[label_col].nunique()
    conflicting = set(nunique[nunique > 1].index)
    conflict_rows = int(out["canonical"].isin(conflicting).sum())
    out = out.loc[~out["canonical"].isin(conflicting)].copy()

    dupes = int(out["canonical"].duplicated().sum())
    out = out.drop_duplicates("canonical").reset_index(drop=True)

    stats = {
        "invalid_smiles": int((~valid).sum()),
        "conflict_rows_removed": conflict_rows,
        "duplicate_structures_removed": dupes,
        "usable_rows": len(out),
    }
    return out, stats


def make_classifier(name: str, seed: int = 42, pos_weight: float | None = None,
                    parameters: dict | None = None):
    """Build a classifier. `pos_weight` (= n_neg / n_pos) is used by XGBoost."""
    name = name.lower()
    if name == "xgboost":
        from xgboost import XGBClassifier
        params = dict(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=1.0,
            eval_metric="aucpr", tree_method="hist",
            scale_pos_weight=float(pos_weight) if pos_weight else 1.0,
            random_state=seed, n_jobs=-1,
        )
        if parameters:
            params.update(parameters)
        return XGBClassifier(**params)
    if name == "svm":
        from sklearn.svm import SVC
        # Margin-based ranker; allow config overrides so ranking quality can be
        # tuned for early hit retrieval as well as the default classification.
        params = dict(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                      random_state=seed)
        if parameters:
            params.update(parameters)
        return SVC(**params)
    if name == "logistic":
        return LogisticRegression(C=1.0, class_weight="balanced",
                                  solver="liblinear", max_iter=2000, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(300, class_weight="balanced",
                                      random_state=seed, n_jobs=-1)
    raise SystemExit(f"unknown classifier '{name}' (use xgboost | svm | logistic | random_forest)")
