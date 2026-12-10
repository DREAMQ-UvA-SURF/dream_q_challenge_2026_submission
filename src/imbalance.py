"""Hard-negative mining for the QNN's training set.

With 39 positives and ~6,500 negatives, training a QNN on everything is wasteful
and unbalanced. Instead we let a selector model score the negatives and keep only
the most informative ones:

  * hardness="hard"  -> the negatives the selector rates most hit-like. These sit
                        near the decision boundary and teach the QNN the most.
  * hardness="easy"  -> the most clearly-negative molecules.

selector = xgboost | svm | random_forest. Selection happens inside each CV fold on
training data only, so the held-out test fold is never touched.
"""
from __future__ import annotations

import numpy as np
from classical_baseline import make_classifier


def _hitlike_scores(clf, X):
    """'How hit-like' per row. Probabilities if available (XGBoost/RF),
    otherwise the signed margin (SVM decision_function)."""
    try:
        return clf.predict_proba(X)[:, 1]
    except (AttributeError, Exception):
        return clf.decision_function(X)


def select_training_subset(Xtr, ytr, n_negatives: int, hardness: str = "hard",
                           selector: str = "xgboost", seed: int = 42):
    """Return indices (into the train fold) of all positives + the chosen negatives."""
    ytr = np.asarray(ytr)
    pos = np.where(ytr == 1)[0]
    neg = np.where(ytr == 0)[0]

    pos_weight = len(neg) / max(len(pos), 1)
    clf = make_classifier(selector, seed, pos_weight)
    clf.fit(Xtr, ytr)
    neg_scores = _hitlike_scores(clf, Xtr[neg])

    order = np.argsort(-neg_scores) if hardness == "hard" else np.argsort(neg_scores)
    chosen = neg[order[:min(n_negatives, len(neg))]]

    idx = np.concatenate([pos, chosen])
    np.random.default_rng(seed).shuffle(idx)
    return idx
