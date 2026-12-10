"""Convert ranked SVM predictions into the leaderboard submission template.

Default usage from the project root:
    python src/make_submission.py

The output preserves the leaderboard input order and contains the template's
columns: CatalogID, binding, SEL_30, score.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/retrospective_leaderboard_set.csv",
                        help="Leaderboard molecules; must contain CatalogID.")
    parser.add_argument("--ranked", default=(
        "results/retrospective_leaderboard_qaoa_gamma001_ranked.csv"),
        help="Pipeline ranking; must contain CatalogID, qaoa_svm_score, qaoa_svm_rank.")
    parser.add_argument("--template", default="docs/template_final_submission.csv",
                        help="Submission template; its header defines output columns.")
    parser.add_argument("--output", default="results/retrospective_leaderboard_final_submission.csv",
                        help="Path for the formatted submission CSV.")
    parser.add_argument("--top-k", type=int, default=30,
                        help="Number of highest-ranked rows marked SEL_30=1 (default: 30).")
    parser.add_argument("--expected-rows", type=int, default=300,
                        help="Expected leaderboard row count (default: 300).")
    args = parser.parse_args()

    input_df = pd.read_csv(args.input, dtype={"CatalogID": str})
    ranked = pd.read_csv(args.ranked, dtype={"CatalogID": str})
    template_columns = list(pd.read_csv(args.template, nrows=0).columns)
    required_columns = ["CatalogID", "binding", "SEL_30", "score"]

    if template_columns != required_columns:
        raise SystemExit(f"Unexpected template columns: {template_columns}; expected {required_columns}")
    if "CatalogID" not in input_df.columns:
        raise SystemExit(f"{args.input} is missing CatalogID")
    required_rank_columns = {"CatalogID", "qaoa_svm_score", "qaoa_svm_rank"}
    if not required_rank_columns.issubset(ranked.columns):
        raise SystemExit(f"{args.ranked} must contain {sorted(required_rank_columns)}")
    if args.top_k < 1 or args.expected_rows < 1:
        raise SystemExit("--top-k and --expected-rows must be positive")
    if len(input_df) != args.expected_rows:
        raise SystemExit(f"Expected {args.expected_rows} input rows, found {len(input_df)}")
    if input_df["CatalogID"].isna().any() or input_df["CatalogID"].duplicated().any():
        raise SystemExit("Input CatalogID values must be present and unique")
    if ranked["CatalogID"].isna().any() or ranked["CatalogID"].duplicated().any():
        raise SystemExit("Ranked CatalogID values must be present and unique")
    if set(input_df["CatalogID"]) != set(ranked["CatalogID"]):
        raise SystemExit("Input and ranked files do not contain the same CatalogID set")
    if len(ranked) != len(input_df):
        raise SystemExit(f"Expected {len(input_df)} ranked rows, found {len(ranked)}")

    # Align scores to the original input order by ID, not by the order of the
    # ranked file. This keeps the final rows easy to match to the supplied set.
    aligned = input_df[["CatalogID"]].merge(
        ranked[["CatalogID", "qaoa_svm_score", "qaoa_svm_rank"]],
        on="CatalogID", how="left", validate="one_to_one", sort=False,
    )
    raw_score = pd.to_numeric(aligned["qaoa_svm_score"], errors="coerce")
    rank = pd.to_numeric(aligned["qaoa_svm_rank"], errors="coerce")
    if raw_score.isna().any() or rank.isna().any() or not raw_score.map(lambda x: abs(x) != float("inf")).all():
        raise SystemExit("Ranked scores and ranks must be finite numeric values")

    min_score, max_score = float(raw_score.min()), float(raw_score.max())
    if max_score <= min_score:
        raise SystemExit("Cannot normalize constant SVM scores")

    submission = pd.DataFrame({
        "CatalogID": aligned["CatalogID"],
        # sklearn SVC's default binary decision boundary is zero.
        "binding": (raw_score >= 0).astype(int),
        "SEL_30": (rank <= args.top_k).astype(int),
        # Min-max scaled ranking score, not a calibrated binding probability.
        "score": (raw_score - min_score) / (max_score - min_score),
    })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False, columns=template_columns, float_format="%.4f")

    # Verify the written artifact against the template and requested row count.
    written = pd.read_csv(output, dtype={"CatalogID": str})
    if (list(written.columns) != template_columns or len(written) != args.expected_rows
            or written["CatalogID"].duplicated().any()
            or int(written["SEL_30"].sum()) != min(args.top_k, args.expected_rows)
            or not written["score"].between(0, 1).all()):
        raise SystemExit(f"Output validation failed: {output}")

    print(f"Wrote {len(written)} rows -> {output}")
    print(f"Columns: {', '.join(template_columns)}")
    print(f"SEL_30 flags: {int(written['SEL_30'].sum())}; binding predictions: "
          f"{written['binding'].value_counts().to_dict()}; score range: "
          f"{written['score'].min():.4f} to {written['score'].max():.4f}")


if __name__ == "__main__":
    main()