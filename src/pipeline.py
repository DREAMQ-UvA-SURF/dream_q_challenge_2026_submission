"""Config-driven workflow: reduction -> encoding -> model, with honest CV.

One entry point for every combination in config.yaml. Reductions and the QNN are
fit on the TRAIN fold only (no leakage), unlike the standalone *_reduction scripts
which fit on the whole file for inspection. Results are averaged over folds and
saved to results/<run_name>.json.

With `features.table` set, reduction pca/none (and the classical baseline of a
QNN run) use the chosen groups of the per-molecule feature table
(E = ECFP, P = pharmacophore, R = RDKit descriptors, O = OPERA) instead of
computing ECFP here. Blanks are filled and R/O standardized per fold, fitted on
the train fold only (src/feature_preprocessing.py).

    python src/pipeline.py --config config.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.preprocessing import MinMaxScaler

from classical_encoding import ClassicalEncoder
from classical_baseline import canonicalize_and_dedup, make_classifier
from imbalance import select_training_subset
from pca_reduction import PCAReducer
from metrics import all_metrics, pooled_oof_hits_at_k
from feature_preprocessing import FoldPreprocessor, feature_columns


# ---- feature building (fit on train, apply to test) -----------------------
def table_features(features, tr, te):
    """Fill + scale the chosen feature-table groups, fitted on the train fold only."""
    table, cols = features
    prep = FoldPreprocessor(cols).fit(table.iloc[tr])
    return prep.transform(table.iloc[tr]), prep.transform(table.iloc[te])


def build_reducer_features(method, cfg, smiles, y, tr, te, seed, features=None):
    """Return (X_train, X_test) feature matrices for a fold.

    features = (table, columns) switches pca/none from computed ECFP to the
    feature-table groups: none -> all chosen columns; pca -> PCA of them.
    """
    if features is not None and method in ("pca", "none"):
        Xtr, Xte = table_features(features, tr, te)
        if method == "none":
            return Xtr, Xte
        if cfg["pca"]["n_components"] > Xtr.shape[1]:
            raise SystemExit(f"pca.n_components ({cfg['pca']['n_components']}) is larger than the "
                             f"{Xtr.shape[1]} feature columns of the chosen groups; lower it or add groups")
        red = PCAReducer(n_components=cfg["pca"]["n_components"], seed=seed).fit(Xtr)
        return red.transform(Xtr), red.transform(Xte)

    if method == "pca" or method == "none":
        enc = ClassicalEncoder(n_bits=2048, radius=2)
        M, ok = enc.encode_many(smiles)          # stateless -> no leakage
        if len(ok) != len(smiles):
            raise SystemExit("some SMILES failed to parse; pre-filter the CSV so rows align")
        if method == "none":
            return M[tr], M[te]
        red = PCAReducer(n_components=cfg["pca"]["n_components"], seed=seed).fit(M[tr])
        return red.transform(M[tr]), red.transform(M[te])

    if method == "qaoa":
        if features is None:
            raise SystemExit("reduction.method=qaoa requires features.table and feature groups")
        # QAOA settings live under reduction.qaoa in the project configs.
        qcfg = cfg["qaoa"]
        from qaoa_reduction import select_qaoa_features
        # Optional fold-local PCA stage lets QAOA choose among components that
        # summarize the full fingerprint, instead of selecting only raw bits.
        # This is useful when the downstream QNN expects a compact, dense input.
        if qcfg.get("candidate_source") == "pca_per_group":
            from group_pca import GroupPCAReducer
            gcfg = cfg.get("pca_per_group", {}) or {}
            budget = gcfg.get("budget")
            if not budget:
                raise SystemExit("qaoa.candidate_source=pca_per_group requires "
                                 "reduction.pca_per_group.budget")
            table, _ = features
            group_reducer = GroupPCAReducer(
                budget=budget,
                standardize=gcfg.get("standardize", True),
                seed=seed,
            ).fit(table.iloc[tr])
            Xtr = group_reducer.transform(table.iloc[tr])
            Xte = group_reducer.transform(table.iloc[te])
        else:
            Xtr, Xte = table_features(features, tr, te)
            if qcfg.get("candidate_source") == "pca":
                n_components = int(qcfg.get("pca_components", 24))
                if n_components > Xtr.shape[1]:
                    raise SystemExit(f"qaoa.pca_components ({n_components}) is larger than the "
                                     f"{Xtr.shape[1]} input feature columns; lower it or add groups")
                red = PCAReducer(n_components=n_components, seed=seed).fit(Xtr)
                Xtr, Xte = red.transform(Xtr), red.transform(Xte)
        selected = select_qaoa_features(Xtr, y[tr], Xte, qcfg, seed)
        if qcfg.get("anova_baseline", False):
            selected_tr, selected_te, info, anova_tr, anova_te = selected
            return selected_tr, selected_te, info, anova_tr, anova_te
        selected_tr, selected_te, info = selected
        return selected_tr, selected_te, info

    if method == "graph":
        # Import torch-backed graph code only when graph reduction is selected.
        from graph_embedding import GraphEmbedder, mol_to_graph
        graphs = [mol_to_graph(s) for s in smiles]
        gcfg = cfg["graph"]
        emb = GraphEmbedder(embed_dim=gcfg["embed_dim"], epochs=gcfg["epochs"],
                            batch_size=gcfg["batch_size"], seed=seed)
        emb.fit([graphs[i] for i in tr])         # train the GNN on train fold only
        Ztr = emb.transform([graphs[i] for i in tr])
        Zte = emb.transform([graphs[i] for i in te])
        return Ztr, Zte

    if method in ("physchem", "physchem_qm"):
        from physchem import compute_descriptors, DescriptorReducer
        M, _ = compute_descriptors(smiles, method)
        rc = cfg.get(method, {})
        red = DescriptorReducer(n_components=rc.get("n_components", 64),
                                select=rc.get("select", "anova"), seed=seed).fit(M[tr], y[tr])
        return red.transform(M[tr]), red.transform(M[te])

    raise SystemExit(f"unknown reduction.method '{method}'")


def adapt_for_encoding(Xtr, Xte, encoding, n_qubits):
    """Shape features to the quantum feature map (scaler fit on train)."""
    from qnn import feature_dim
    if encoding == "amplitude":
        dim = feature_dim("amplitude", n_qubits)        # 2^q; AmplitudeEmbedding pads/normalizes
        return Xtr[:, :dim], Xte[:, :dim]
    else:  # angle: q features scaled into [0, pi]
        q = n_qubits
        sc = MinMaxScaler((0, np.pi)).fit(Xtr[:, :q])
        return sc.transform(Xtr[:, :q]), sc.transform(Xte[:, :q])


# ---- models ---------------------------------------------------------------
def run_classical(Xtr, ytr, Xte, classifier, seed, parameters=None):
    pos_weight = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    clf = make_classifier(classifier, seed, float(pos_weight), parameters)
    clf.fit(Xtr, ytr)
    if hasattr(clf, "decision_function"):
        return clf.decision_function(Xte)
    return clf.predict_proba(Xte)[:, 1]


def run_qnn(Xtr, ytr, Xte, qcfg, seed):
    # PyTorch-backed QNN implementation is needed only for model.type=qnn.
    from qnn import QNNClassifier, train_qnn, predict_scores
    Xtr, Xte = adapt_for_encoding(Xtr, Xte, qcfg["encoding"], qcfg["n_qubits"])
    pos_weight = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    model = QNNClassifier(qcfg["n_qubits"], qcfg["n_layers"], qcfg["encoding"],
                          qcfg.get("reuploading", False), seed=seed)
    train_qnn(model, Xtr, ytr, qcfg["epochs"], qcfg["lr"], qcfg["batch_size"],
              float(pos_weight), seed=seed)
    return predict_scores(model, Xte)


# ---- feature table --------------------------------------------------------
def load_feature_table(fcfg, dcfg, df, table_path=None, source_csv=None, smiles_col=None):
    """Rows of the feature table for the cleaned df, in df order, + a provenance record.

    Safety: the table's .meta.json must record the same input file checksum as
    data.csv, every CatalogID must be present once, and the table's SMILES must
    equal the data file's SMILES for that ID.
    """
    import hashlib
    import pandas as pd

    path = Path(table_path or fcfg["table"])
    if not path.is_file():
        raise SystemExit(f"features.table not found: {path}. Build it with "
                         "`python src/build_feature_table.py`, or set features.table: null")
    meta_path = path.with_name(path.stem + ".meta.json")
    if not meta_path.is_file():
        raise SystemExit(f"{meta_path} is missing; it records which input file the table was built from")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    source_csv = source_csv or dcfg["csv"]
    digest = hashlib.sha256(Path(source_csv).read_bytes()).hexdigest()
    if meta.get("input_sha256") != digest:
        raise SystemExit(f"{path} was built from a different file than data.csv "
                         f"({source_csv}); rebuild it with src/build_feature_table.py")

    if meta.get("parquet_sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != meta["parquet_sha256"]:
        raise SystemExit(f"{path} does not match the checksum in {meta_path.name}; "
                         "the table and its meta file are out of sync, rebuild them together")
    table = pd.read_parquet(path)
    id_col = fcfg.get("id_col", "CatalogID")
    if table[id_col].duplicated().any():
        raise SystemExit(f"duplicate {id_col} values in {path}")
    table = table.set_index(id_col, drop=False)
    ids = df[id_col].astype(str).tolist()
    absent = [i for i in ids if i not in table.index]
    if absent:
        raise SystemExit(f"{len(absent)} molecules are missing from {path}, e.g. {absent[:5]}")
    table = table.loc[ids].reset_index(drop=True)
    smiles_col = smiles_col or dcfg["smiles_col"]
    if not (table[smiles_col].to_numpy() == df[smiles_col].astype(str).to_numpy()).all():
        raise SystemExit(f"{smiles_col} differs between {path} and {dcfg['csv']} for some IDs")

    if "descriptor_status" in table.columns:
        bad = table.loc[table["descriptor_status"] == "invalid_smiles", id_col].tolist()
        if bad:
            raise SystemExit(f"{len(bad)} molecules have no table features (invalid_smiles), e.g. {bad[:5]}")

    groups = list(fcfg.get("groups", ["E", "P", "R", "O"]))
    cols = feature_columns(table, groups)
    n_flags = len(FoldPreprocessor(cols).flag_columns)
    info = {"table": str(path), "table_meta": meta_path.name, "groups": groups,
            "n_columns": len(cols), "n_flags": n_flags, "rows": len(table),
            "parquet_sha256": meta.get("parquet_sha256")}
    return (table, cols), info


# ---- driver ---------------------------------------------------------------
def load_fold_assignments(cfg, df):
    """Shared cluster-grouped CV folds (data/fold_assignments.csv), looked up by CatalogID."""
    import numpy as np, pandas as pd
    path = (cfg.get("data") or {}).get("folds", "data/fold_assignments.csv")
    fa = pd.read_csv(path).set_index("CatalogID")["fold"]
    ids = df["CatalogID"]
    missing = ids[~ids.isin(fa.index)]
    if len(missing):
        raise SystemExit(f"{len(missing)} molecules missing from {path} (e.g. {missing.iloc[0]}).")
    fold_of = ids.map(fa).to_numpy()
    uniq = sorted(np.unique(fold_of))
    if len(uniq) != cfg["n_folds"]:
        raise SystemExit(f"{path} has {len(uniq)} folds but n_folds={cfg['n_folds']}.")
    return [(np.where(fold_of != f)[0], np.where(fold_of == f)[0]) for f in uniq]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config, encoding="utf-8-sig"))
    seed = cfg["seed"]
    label_col = cfg["data"]["label_col"]
    df = __import__("pandas").read_csv(cfg["data"]["csv"])

    # Data hygiene (from the baseline notebook): canonicalize, drop label-
    # conflicting structures, collapse exact duplicates. On by default so every
    # model trains on identical, clean molecules. Downstream uses canonical SMILES.
    if cfg["data"].get("clean", True):
        df, stats = canonicalize_and_dedup(df, cfg["data"]["smiles_col"], label_col)
        smiles = df["canonical"].tolist()
        print(f"clean      : {stats}")
    else:
        smiles = df[cfg["data"]["smiles_col"]].tolist()
    y = df[label_col].to_numpy().astype(int)

    # Optional per-molecule feature table, aligned to the cleaned rows by CatalogID.
    fcfg = cfg.get("features") or {}
    features, feature_info = None, None
    if fcfg.get("table"):
        features, feature_info = load_feature_table(fcfg, cfg["data"], df)
        print(f"features   : {fcfg['table']}  groups {feature_info['groups']}  "
              f"-> {feature_info['n_columns']} columns (+ {feature_info['n_flags']} OPERA no-site flags)")

    # Final-fit inference mode: train the configured QAOA selector and model on
    # all labelled rows, then score an unlabeled CSV in one pass.
    if cfg.get("task", "cv") == "predict":
        if cfg["reduction"]["method"] != "qaoa" or cfg["model"]["type"] != "classical":
            raise SystemExit("task=predict currently supports reduction.method=qaoa and model.type=classical")
        if features is None:
            raise SystemExit("prediction requires the labeled training feature table")
        import pandas as pd
        pcfg = cfg["prediction"]
        pred_csv = pcfg["csv"]
        pred_df = pd.read_csv(pred_csv, dtype={pcfg.get("id_col", "CatalogID"): str})
        pred_smiles_col = pcfg.get("smiles_col", "SMILES")
        pred_id_col = pcfg.get("id_col", "CatalogID")
        missing = [c for c in (pred_id_col, pred_smiles_col) if c not in pred_df]
        if missing:
            raise SystemExit(f"prediction CSV lacks required columns {missing}")
        if pred_df[pred_id_col].astype(str).duplicated().any():
            raise SystemExit(f"prediction IDs in {pred_id_col} must be unique")
        y = df[label_col].to_numpy().astype(int)
        # Build the inference matrix with the exact same fitted preprocessing and
        # selected candidate indices. For E-only prediction, encode ECFP from the
        # supplied SMILES directly; a separate unlabeled feature table is optional.
        qcfg = cfg["reduction"]["qaoa"]
        from qaoa_reduction import select_qaoa_features
        train_x, train_cols = features
        train_prep = FoldPreprocessor(train_cols).fit(train_x)
        X_train_raw = train_prep.transform(train_x)
        candidate_source = qcfg.get("candidate_source", "raw")
        if candidate_source != "raw":
            raise SystemExit("prediction mode currently requires qaoa.candidate_source=raw")
        if list(fcfg.get("groups", ["E"])) != ["E"]:
            raise SystemExit("direct prediction from SMILES currently supports features.groups: [E] only")
        if pcfg.get("features_table"):
            pred_features, _ = load_feature_table(
                fcfg, cfg["data"], pred_df, table_path=pcfg["features_table"],
                source_csv=pred_csv, smiles_col=pred_smiles_col)
            pred_table, pred_cols = pred_features
            if list(train_cols) != list(pred_cols):
                raise SystemExit("training and prediction feature groups/columns differ")
            X_pred_raw = train_prep.transform(pred_table)
        else:
            encoder = ClassicalEncoder(n_bits=2048, radius=2, include_chirality=True)
            X_pred_raw, valid_rows = encoder.encode_many(pred_df[pred_smiles_col].astype(str))
            if len(valid_rows) != len(pred_df):
                invalid = sorted(set(range(len(pred_df))) - set(valid_rows))
                raise SystemExit(f"{len(invalid)} prediction SMILES could not be parsed; rows include {invalid[:10]}")
        selected_train, selected_pred, _ = select_qaoa_features(
            X_train_raw, y, X_pred_raw, qcfg, seed)
        # The selector applies append_original_features and
        # selected_feature_copies itself. Reusing its matrices here avoids
        # appending the original features a second time during prediction.
        X_train, X_pred = selected_train, selected_pred
        classifier = cfg["model"]["classical"]["classifier"]
        clf = make_classifier(classifier, seed,
                              float((y == 0).sum() / max((y == 1).sum(), 1)),
                              cfg["model"]["classical"].get("parameters"))
        clf.fit(X_train, y)
        if hasattr(clf, "decision_function"):
            scores = clf.decision_function(X_pred)
        else:
            scores = clf.predict_proba(X_pred)[:, 1]
        out = pred_df.copy()
        out["qaoa_svm_score"] = np.asarray(scores, dtype=float)
        out["qaoa_svm_rank"] = out["qaoa_svm_score"].rank(method="first", ascending=False).astype(int)
        out_path = Path(pcfg.get("output_csv", f"results/{cfg['run_name']}_predictions.csv"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.sort_values("qaoa_svm_rank").to_csv(out_path, index=False)
        print(f"predictions: {len(out)} molecules scored; saved ranked list -> {out_path}")
        return

    method = cfg["reduction"]["method"]
    mtype = cfg["model"]["type"]
    baseline_clf = cfg["model"].get("classical", {}).get("classifier", "xgboost")
    print(f"run '{cfg['run_name']}': reduction={method}  model={mtype}"
          + (f"/{cfg['model']['qnn']['encoding']}  baseline={baseline_clf}" if mtype == "qnn"
             else f"/{cfg['model']['classical']['classifier']}"))

    is_quantum = mtype == "qnn"
    # Whenever we run a QNN, we also run the classical baseline (full 2048-bit
    # ECFP + the configured classifier, XGBoost by default) on the SAME folds,
    # so every quantum result is plotted against the state-of-the-art classical.
    ecfp_matrix = None
    if is_quantum and features is None:
        ecfp_matrix, ok = ClassicalEncoder(2048, 2).encode_many(smiles)
        if len(ok) != len(smiles):
            raise SystemExit("some SMILES failed to parse; pre-filter the CSV so rows align")
    if features is not None and method in ("graph", "physchem", "physchem_qm"):
        print(f"note       : reduction '{method}' does not use features.table; "
              + ("the classical baseline still uses the table groups"
                 if is_quantum else "features.table is not used by this run"))

    def show(tag, m):
        print(f"  {tag:9s}: ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  "
              f"EF@1% {m['ef_1pct']:.1f}  BEDROC {m['bedroc']:.3f}  "
              f"HIT@30 {m['hits_top_30']}")

    folds = load_fold_assignments(cfg, df)
    rows, base_rows, full_rows, qaoa_rows, xgb_rows, anova_rows = [], [], [], [], [], []
    oof_scores = np.full(len(y), np.nan, dtype=float)
    oof_fold = np.full(len(y), -1, dtype=int)
    baseline_oof_scores = np.full(len(y), np.nan, dtype=float)
    anova_oof_scores = np.full(len(y), np.nan, dtype=float)
    xgb_oof_scores = np.full(len(y), np.nan, dtype=float)
    for fold, (tr, te) in enumerate(folds):
        print(f"fold {fold + 1}/{cfg['n_folds']}  (train {len(tr)}, test {len(te)})")
        built = build_reducer_features(method, cfg["reduction"], smiles, y, tr, te, seed, features)
        qaoa_info = None
        anova_features = None
        if method == "qaoa":
            # The selector returns a fifth and sixth value when the optional
            # ANOVA control is enabled. Keep the ordinary three-value contract
            # when it is disabled.
            if len(built) == 5:
                Xtr, Xte, qaoa_info, anova_tr, anova_te = built
                anova_features = (anova_tr, anova_te)
            else:
                Xtr, Xte, qaoa_info = built
        else:
            Xtr, Xte = built
        if qaoa_info:
            print(f"  QAOA    : selected {qaoa_info['selected_features']} of "
                  f"{qaoa_info['candidate_features']} shortlisted features")
            qaoa_rows.append(qaoa_info)
        if mtype == "classical":
            scores = np.asarray(run_classical(
                Xtr, y[tr], Xte,
                cfg["model"]["classical"]["classifier"], seed,
                cfg["model"]["classical"].get("parameters"),
            )).ravel()
            oof_scores[te] = scores
            oof_fold[te] = fold
            m = all_metrics(y[te], scores)
            rows.append(m); show("classical", m)
            if anova_features is not None:
                anova_scores = np.asarray(run_classical(
                    anova_features[0], y[tr], anova_features[1],
                    cfg["model"]["classical"]["classifier"], seed,
                    cfg["model"]["classical"].get("parameters"),
                )).ravel()
                anova_oof_scores[te] = anova_scores
                anova_m = all_metrics(y[te], anova_scores)
                anova_rows.append(anova_m); show("ANOVA control", anova_m)
            if method == "qaoa" and features is not None:
                Btr, Bte = table_features(features, tr, te)
                baseline_scores = np.asarray(run_classical(
                    Btr, y[tr], Bte, cfg["model"]["classical"]["classifier"], seed,
                    cfg["model"]["classical"].get("parameters"),
                )).ravel()
                baseline_oof_scores[te] = baseline_scores
                bm = all_metrics(y[te], baseline_scores)
                base_rows.append(bm); show("full-feature baseline", bm)
                # Add a full-feature XGBoost reference on the same fold split.
                # This is separate from the configured classifier baseline.
                xgb_scores = np.asarray(run_classical(
                    Btr, y[tr], Bte, "xgboost", seed,
                )).ravel()
                xgb_oof_scores[te] = xgb_scores
                xm = all_metrics(y[te], xgb_scores)
                xgb_rows.append(xm); show("XGBoost", xm)
        else:
            if method == "none":
                raise SystemExit("QNN needs a reduction (pca or graph); set reduction.method")
            imb = cfg.get("imbalance", {}) or {}
            mining = imb.get("method") == "hard_negative_mining"
            if mining:
                sel = select_training_subset(Xtr, y[tr], imb.get("n_negatives", 200),
                                             imb.get("hardness", "hard"),
                                             imb.get("selector", "xgboost"), seed)
                Xq, yq = Xtr[sel], y[tr][sel]
                print(f"  mined   : {len(sel)} rows ({int(yq.sum())} pos + {len(sel) - int(yq.sum())} negs, "
                      f"{imb.get('selector','xgboost')}/{imb.get('hardness','hard')})")
            else:
                Xq, yq = Xtr, y[tr]
            scores = np.asarray(run_qnn(Xq, yq, Xte, cfg["model"]["qnn"], seed)).ravel()
            oof_scores[te] = scores
            oof_fold[te] = fold
            m = all_metrics(y[te], scores)
            rows.append(m); show("qnn/mined" if mining else "qnn/full", m)
            if mining:
                fm = all_metrics(y[te], run_qnn(Xtr, y[tr], Xte, cfg["model"]["qnn"], seed))
                full_rows.append(fm); show("qnn/full", fm)
            if features is not None:              # same groups as the QNN, no reduction
                Btr, Bte = table_features(features, tr, te)
            else:
                Btr, Bte = ecfp_matrix[tr], ecfp_matrix[te]
            baseline_scores = np.asarray(run_classical(
                Btr, y[tr], Bte, baseline_clf, seed,
                cfg["model"].get("classical", {}).get("parameters"),
            )).ravel()
            baseline_oof_scores[te] = baseline_scores
            bm = all_metrics(y[te], baseline_scores)
            base_rows.append(bm); show("classic", bm)

    def summarize(rs):
        return {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))]
                for k in rs[0]}

    summary = summarize(rows)
    oof_summary = pooled_oof_hits_at_k(y, oof_scores, oof_fold)
    Path("results").mkdir(exist_ok=True)
    out = {"config": cfg, "folds": rows, "summary": summary,
           "oof_summary": oof_summary}
    if feature_info is not None:
        out["features"] = feature_info
    if qaoa_rows:
        out["qaoa_folds"] = qaoa_rows
    if is_quantum:
        out["baseline_summary"] = summarize(base_rows)
        out["baseline_folds"] = base_rows
        out["baseline_oof_summary"] = pooled_oof_hits_at_k(y, baseline_oof_scores, oof_fold)
        if full_rows:
            out["qnn_full_summary"] = summarize(full_rows)
            out["qnn_full_folds"] = full_rows
    elif method == "qaoa" and base_rows:
        out["baseline_summary"] = summarize(base_rows)
        out["baseline_folds"] = base_rows
        out["baseline_oof_summary"] = pooled_oof_hits_at_k(y, baseline_oof_scores, oof_fold)
        out["xgboost_summary"] = summarize(xgb_rows)
        out["xgboost_folds"] = xgb_rows
        out["xgboost_oof_summary"] = pooled_oof_hits_at_k(y, xgb_oof_scores, oof_fold)
        if anova_rows:
            out["anova_summary"] = summarize(anova_rows)
            out["anova_folds"] = anova_rows
            out["anova_oof_summary"] = pooled_oof_hits_at_k(y, anova_oof_scores, oof_fold)
    json.dump(out, open(f"results/{cfg['run_name']}.json", "w"), indent=2)

    print("\n=== summary (mean +/- std over folds) ===")
    for k, (mu, sd) in summary.items():
        print(f"  {k:9s} {mu:.3f} +/- {sd:.3f}")
    print(f"  leaderboard-like OOF (top {oof_summary['oof_selection_fraction']:.0%}): "
          f"{oof_summary['hits_in_oof_top_fraction']}/"
          f"{oof_summary['oof_selected_count']} hits; estimated "
          f"{oof_summary['estimated_hits_top_30_of_300']:.1f}/30")
    if out.get("baseline_oof_summary"):
        if method == "qaoa":
            classifier = cfg["model"]["classical"]["classifier"]
            baseline_name = "full-feature SVM" if classifier == "svm" else f"full-feature {classifier}"
            baseline_oof = out["baseline_oof_summary"]
            print(f"  {baseline_name} estimate: "
                  f"{baseline_oof['estimated_hits_top_30_of_300']:.1f}/30")
        else:
            baseline_oof = out["baseline_oof_summary"]
            print(f"  baseline estimate: "
                  f"{baseline_oof['estimated_hits_top_30_of_300']:.1f}/30")
    if out.get("xgboost_oof_summary"):
        xgb_oof = out["xgboost_oof_summary"]
        print(f"  XGBoost estimate: "
              f"{xgb_oof['estimated_hits_top_30_of_300']:.1f}/30")

    if is_quantum or method == "qaoa":
        from plotting import plot_comparison
        pooled_hits = {}
        if is_quantum:
            mined = bool(full_rows)
            base_feats = "+".join(feature_info["groups"]) if feature_info else "ECFP"
            baseline_label = f"Classical ({base_feats} + {baseline_clf})"
            series = [(baseline_label, out["baseline_summary"], "#94a3b8")]
            pooled_hits[baseline_label] = out["baseline_oof_summary"]["hits_top_30"]
            if mined:
                qnn_label = f"QNN ({cfg['imbalance']['n_negatives']} mined negs)"
                series.append((qnn_label, summary, "#6d4be0"))
                pooled_hits[qnn_label] = out["oof_summary"]["hits_top_30"]
                series.append(("QNN (all data)", out["qnn_full_summary"], "#d97706"))
            else:
                qnn_label = "QNN (all data)"
                series.append((qnn_label, summary, "#6d4be0"))
                pooled_hits[qnn_label] = out["oof_summary"]["hits_top_30"]
        else:
            classifier = cfg["model"]["classical"]["classifier"]
            series = []
            if out.get("baseline_summary"):
                groups = "+".join(feature_info["groups"]) if feature_info else "original features"
                baseline_label = f"{classifier} baseline ({groups})"
                series.append((baseline_label, out["baseline_summary"], "#94a3b8"))
                pooled_hits[baseline_label] = out["baseline_oof_summary"]["hits_top_30"]
            qaoa_label = f"QAOA + {classifier}"
            series.append((qaoa_label, summary, "#0f766e"))
            pooled_hits[qaoa_label] = out["oof_summary"]["hits_top_30"]
            if out.get("xgboost_summary"):
                xgboost_label = f"XGBoost baseline ({groups})"
                series.append((xgboost_label, out["xgboost_summary"], "#d97706"))
                pooled_hits[xgboost_label] = out["xgboost_oof_summary"]["hits_top_30"]
        png = f"results/{cfg['run_name']}.png"
        plot_comparison(series, cfg["run_name"], png, pooled_oof_hits=pooled_hits)
        print(f"plot      -> {png}")
    print(f"saved -> results/{cfg['run_name']}.json")


if __name__ == "__main__":
    main()
