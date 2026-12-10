"""Fold-local QAOA feature selection for a small candidate set.

Candidate prefiltering is classical ANOVA (training fold only); QAOA then
minimizes the paper's correlation QUBO with a fixed-cardinality penalty.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
from scipy.optimize import minimize
from sklearn.feature_selection import SelectKBest, f_classif


def select_qaoa_features(Xtr, ytr, Xte, cfg, seed=42):
    if Xtr.ndim != 2 or Xte.ndim != 2 or Xtr.shape[1] == 0:
        raise ValueError("QAOA selection needs non-empty 2D train and test feature matrices")
    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError("train and test matrices must have the same number of features")
    requested_candidates = int(cfg.get("candidate_features", 12))
    requested_selected = int(cfg.get("n_selected", 6))
    if requested_candidates < 1 or requested_selected < 1:
        raise ValueError("candidate_features and n_selected must both be positive")
    # A constant training-fold bit has no ANOVA score and triggers divide-by-zero
    # warnings in sklearn. Remove such columns before fitting the shortlist, using
    # training data only; apply the same mask to the corresponding test columns.
    varying = np.ptp(Xtr, axis=0) > 0
    Xtr_varying, Xte_varying = Xtr[:, varying], Xte[:, varying]
    if Xtr_varying.shape[1] == 0:
        raise ValueError("QAOA selection has no features that vary in the training fold")
    n_candidates = min(requested_candidates, Xtr_varying.shape[1])
    n_selected = min(requested_selected, n_candidates)
    pre = SelectKBest(f_classif, k=n_candidates).fit(Xtr_varying, ytr)
    A, B = pre.transform(Xtr_varying), pre.transform(Xte_varying)
    # Standardize correlations robustly; constants have zero relevance.
    yc = np.asarray(ytr, dtype=float)
    Q = np.zeros((n_candidates, n_candidates), dtype=float)
    for i in range(n_candidates):
        ai = A[:, i]
        Q[i, i] = -np.corrcoef(ai, yc)[0, 1] if np.std(ai) > 0 else 0.0
        if not np.isfinite(Q[i, i]):
            Q[i, i] = 0.0
        for j in range(i + 1, n_candidates):
            corr = np.corrcoef(ai, A[:, j])[0, 1] if np.std(ai) > 0 and np.std(A[:, j]) > 0 else 0.0
            Q[i, j] = Q[j, i] = 0.0 if not np.isfinite(corr) else corr

    # QUBO: x'Qx + penalty*(sum(x)-k)^2; convert x_i=(1-Z_i)/2.
    penalty = float(cfg.get("cardinality_penalty", 2.0))
    h = qml.Identity(0) * 0.0
    for i in range(n_candidates):
        linear = Q[i, i] + penalty * (1 - 2 * n_selected)
        h = h + (linear / 2) * qml.Identity(0) - (linear / 2) * qml.PauliZ(i)
        for j in range(i + 1, n_candidates):
            quadratic = 2 * Q[i, j] + 2 * penalty
            h = h + (quadratic / 4) * qml.Identity(0)
            h = h - (quadratic / 4) * qml.PauliZ(i)
            h = h - (quadratic / 4) * qml.PauliZ(j)
            h = h + (quadratic / 4) * (qml.PauliZ(i) @ qml.PauliZ(j))
    h = h + (penalty * n_selected**2) * qml.Identity(0)

    depth = int(cfg.get("depth", 1))
    shots = int(cfg.get("shots", 100))
    dev = qml.device("default.qubit", wires=n_candidates, seed=seed)
    wires = list(range(n_candidates))
    mixer = qml.qaoa.x_mixer(wires)

    @qml.qnode(dev)
    def cost_circuit(params):
        for w in wires:
            qml.Hadamard(wires=w)
        for layer in range(depth):
            qml.qaoa.cost_layer(params[layer, 0], h)
            qml.qaoa.mixer_layer(params[layer, 1], mixer)
        return qml.expval(h)
    cost_circuit = qml.set_shots(cost_circuit, shots=shots)

    opt = minimize(lambda p: float(cost_circuit(p.reshape(depth, 2))),
                   np.full((depth, 2), 0.1).ravel(), method="COBYLA",
                   options={"maxiter": max(int(cfg.get("maxiter", 40)), 2 * depth + 2), "rhobeg": 0.5})

    @qml.qnode(dev)
    def sample_circuit(params):
        for w in wires:
            qml.Hadamard(wires=w)
        for layer in range(depth):
            qml.qaoa.cost_layer(params[layer, 0], h)
            qml.qaoa.mixer_layer(params[layer, 1], mixer)
        return qml.sample(wires=wires)
    sample_circuit = qml.set_shots(sample_circuit, shots=shots)

    samples = np.asarray(sample_circuit(opt.x.reshape(depth, 2))).reshape(-1, n_candidates).astype(int)
    # Choose the lowest-cost sampled bitstring satisfying the cardinality target.
    def energy(bits):
        return float(bits @ Q @ bits + penalty * (bits.sum() - n_selected) ** 2)
    valid = []
    for sample in samples:
        bits = sample.copy()
        while bits.sum() > n_selected:
            active = np.flatnonzero(bits)
            costs = []
            for i in active:
                candidate = bits.copy(); candidate[i] = 0
                costs.append(energy(candidate))
            bits[active[int(np.argmin(costs))]] = 0
        while bits.sum() < n_selected:
            inactive = np.flatnonzero(1 - bits)
            costs = []
            for i in inactive:
                candidate = bits.copy(); candidate[i] = 1
                costs.append(energy(candidate))
            bits[inactive[int(np.argmin(costs))]] = 1
        valid.append(bits)
    chosen = valid[int(np.argmin([energy(s) for s in valid]))].nonzero()[0]
    varying_indices = np.flatnonzero(varying)
    support = varying_indices[pre.get_support(indices=True)[chosen]]
    print(f"QAOA_SELECTED_FEATURE_INDICES (seed={seed}, target={n_selected}, "
+          f"count={len(support)}): {support.tolist()}")
    info = {"candidate_features": n_candidates, "selected_features": len(support),
            "qaoa_depth": depth, "qaoa_shots": shots, "qaoa_optimizer_success": bool(opt.success)}

    qaoa_train, qaoa_test = A[:, chosen], B[:, chosen]
    append_original = bool(cfg.get("append_original_features", False))
    selected_copies = int(cfg.get("selected_feature_copies", 1))
    if append_original and selected_copies < 1:
        raise ValueError("qaoa.selected_feature_copies must be at least 1 when appending is enabled")

    def assemble(raw, selected):
        if not append_original:
            return selected
        return np.concatenate([raw, *([selected] * selected_copies)], axis=1)

    qaoa_train = assemble(Xtr, qaoa_train)
    qaoa_test = assemble(Xte, qaoa_test)

    if cfg.get("anova_baseline", False):
        # Optional classical control: select the n_selected highest-scoring
        # ANOVA bits from the same training-fold shortlist used by QAOA.
        candidate_indices = pre.get_support(indices=True)
        candidate_scores = np.nan_to_num(
            pre.scores_[candidate_indices], nan=-np.inf, posinf=-np.inf, neginf=-np.inf
        )
        anova_chosen = np.argsort(-candidate_scores, kind="stable")[:n_selected]
        anova_support = varying_indices[candidate_indices[anova_chosen]]
        info["anova_selected_features"] = len(anova_support)
        info["anova_selected_input_feature_indices"] = anova_support.tolist()
        anova_train = assemble(Xtr, A[:, anova_chosen])
        anova_test = assemble(Xte, B[:, anova_chosen])
        return qaoa_train, qaoa_test, info, anova_train, anova_test
    return qaoa_train, qaoa_test, info