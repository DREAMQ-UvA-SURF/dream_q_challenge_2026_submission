"""Generate metric charts for saved classical QAOA result JSON files."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from classical_baseline import canonicalize_and_dedup
from metrics import all_metrics
from pipeline import load_feature_table, run_classical, table_features
from plotting import plot_comparison


def add_matched_baseline(data: dict) -> None:
    """Compute an original-feature XGBoost baseline on the result's exact folds."""
    if data.get("baseline_summary"):
        return
    config = data["config"]
    feature_config = config.get("features")
    if not feature_config or not feature_config.get("table"):
        return
    # Reuse an already-saved full-ECFP baseline when it has the exact same CV
    # split and default XGBoost settings; this is identical to the E table input.
    groups = feature_config.get("groups", [])
    classical = config["model"]["classical"]
    if groups == ["E"] and not classical.get("parameters"):
        for candidate in Path("results").glob("*.json"):
            if candidate == Path("results") / config["run_name"]:
                continue
            try:
                other = json.loads(candidate.read_text(encoding="utf-8"))
                other_config = other.get("config", {})
                other_features = other_config.get("features")
                other_classical = other_config.get("model", {}).get("classical", {})
                if (other.get("baseline_summary")
                        and other_config.get("seed") == config.get("seed")
                        and other_config.get("n_folds") == config.get("n_folds")
                        and not other_features
                        and other_classical.get("classifier") == classical.get("classifier")
                        and not other_classical.get("parameters")):
                    data["baseline_summary"] = other["baseline_summary"]
                    data["baseline_folds"] = other["baseline_folds"]
                    return
            except (json.JSONDecodeError, KeyError):
                continue
    frame = pd.read_csv(config["data"]["csv"])
    if config["data"].get("clean", True):
        frame, _ = canonicalize_and_dedup(
            frame, config["data"]["smiles_col"], config["data"]["label_col"])
    y = frame[config["data"]["label_col"]].to_numpy().astype(int)
    features, _ = load_feature_table(feature_config, config["data"], frame)
    folds = []
    splitter = StratifiedKFold(config["n_folds"], shuffle=True, random_state=config["seed"])
    classical = config["model"]["classical"]
    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y):
        train_x, test_x = table_features(features, train_idx, test_idx)
        scores = run_classical(train_x, y[train_idx], test_x,
                               classical["classifier"], config["seed"],
                               classical.get("parameters"))
        folds.append(all_metrics(y[test_idx], scores))
    data["baseline_folds"] = folds
    data["baseline_summary"] = {
        key: [float(np.mean([fold[key] for fold in folds])),
              float(np.std([fold[key] for fold in folds]))]
        for key in folds[0]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", help="process one result JSON filename; defaults to all QAOA classical runs")
    args = parser.parse_args()
    results_dir = Path("results")
    paths = [results_dir / args.result] if args.result else sorted(results_dir.glob("*.json"))
    for result_path in paths:
        data = json.loads(result_path.read_text(encoding="utf-8"))
        config = data.get("config", {})
        if (config.get("reduction", {}).get("method") != "qaoa"
                or config.get("model", {}).get("type") != "classical"):
            continue
        add_matched_baseline(data)
        if data.get("baseline_summary"):
            result_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        classifier = config.get("model", {}).get("classical", {}).get("classifier", "classical")
        series = []
        if data.get("baseline_summary"):
            groups = "+".join(config.get("features", {}).get("groups", [])) or "original features"
            series.append((f"{classifier} baseline ({groups})", data["baseline_summary"], "#94a3b8"))
        series.append((f"QAOA + {classifier}", data["summary"], "#0f766e"))
        png_path = result_path.with_suffix(".png")
        plot_comparison(series, config["run_name"], str(png_path))
        print(f"plot -> {png_path}")


if __name__ == "__main__":
    main()
