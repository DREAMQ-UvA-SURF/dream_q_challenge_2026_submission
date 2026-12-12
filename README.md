# QAOA feature selection for molecular hit ranking

This repository evaluates a hybrid workflow for retrospective molecular hit finding: a QAOA selector chooses fingerprint features, then a classical model classifies and ranks molecules. QAOA is the feature selector; this is not a quantum SVM or a QNN. Because confirmed hits are rare, the main screening result is pooled out-of-fold (OOF) **HIT@30**: the number of confirmed hits among the 30 highest-ranked molecules.

The workflow uses the official DREAM-Q retrospective data and a shared four-fold cluster-grouped, label-stratified evaluation protocol.

## Environment and run

Python dependencies are declared in `pyproject.toml` and `uv.lock`. From the repository root, install and run:

```powershell
uv sync
uv run python src/pipeline.py --config config.yaml
```

The QAOA/SVM path uses PennyLane and SciPy. PyTorch is only needed for graph-based runs. If the environment is already installed, `uv run python --version` checks the interpreter.

The paper's reported cross-validation experiment uses cleaned labeled data and ECFP features (`features.groups: [E]`). ANOVA shortlists 20 features, QAOA selects 9, and the selected bits are appended once to the full ECFP matrix, giving 2,057 input columns. The RBF SVM uses `C=4` and `gamma=0.01`. Results use four shared folds and QAOA seed 53; the reported mean and standard deviation are across folds, not repeated runs with different seeds. `config_leaderboard_submission_1.yaml` carries these model settings for final prediction; its `task: predict` run writes a ranked leaderboard CSV rather than cross-validation metrics.

The pipeline reads `data/fold_assignments.csv` by default; `data.folds` can also be set explicitly. Keep the shared fold file fixed across comparisons. The config seed affects QAOA/model randomness, not fold assignments. Give each experiment a unique `run_name`: output JSON is `results/<run_name>.json`, and QAOA runs also save a comparison plot. Existing files with the same name can be overwritten.

## Features and fold assignments

The feature table contains E (2,048 ECFP bits), P (2,048 folded 2D pharmacophore bits), and R (113 RDKit descriptors). Choose groups in `features.groups`, for example `[E, P, R]`.

To build separate labeled and unlabeled feature tables from the supplied data, run these commands from the project root:

```powershell
uv run python src/build_feature_table.py --input data/retrospective_revealed_labels.csv --out data/feature_table --id-col CatalogID --smiles-col RDKit_SMILES --label-col Label
uv run python src/build_feature_table.py --input data/retrospective_split_nolabels.csv --out data/retrospective_split_nolabels_features --id-col CatalogID --smiles-col SMILES --label-col=
```

The labeled input has a `Label` column. The unlabeled input does not, so pass an empty `--label-col=`. The builder writes parquet, CSV, and metadata files and refuses to overwrite existing outputs. Choose a new `--out` prefix for another build.

The shared folds are grouped by molecule cluster and stratified by label, so related molecules stay together and hit prevalence is balanced as far as possible. Generate the file once for a fresh checkout if it is absent; do not regenerate it for individual comparisons:

```powershell
uv run python src/make_folds.py --labels data/retrospective_revealed_labels.csv --clusters data_exploration/clusters.csv --out data/fold_assignments.csv --folds 4 --seed 42
```

Comparable evaluations use the same four assignments. Each molecule is held out once across the four folds.

## Pipeline and comparisons

The pipeline is config-driven. For each fold it cleans and aligns molecules, fits preprocessing and selection on training rows only, trains the configured model, scores held-out rows, and records fold metrics and OOF scores.

```text
SMILES and labels
  → canonicalize, clean, and align feature table
  → load shared cluster-grouped, label-stratified folds
  → impute and scale using training-fold statistics
  → ANOVA shortlist → QAOA feature selection
  → SVM classification and hit scoring
  → fold metrics and pooled OOF ranking → JSON and plot
```

For `candidate_source: raw`, ANOVA ranks the preprocessed original feature columns without PCA projection. With E-only features, the candidates are ECFP bits. For each fold, the top `candidate_features` (20 in the current config) from the training rows go to QAOA; held-out labels do not influence this shortlist. The QAOA objective combines feature-to-label relevance, pairwise feature correlations to discourage redundancy, and a cardinality penalty that encourages selecting `n_selected` (9) features. PennyLane maps the QUBO to a Pauli-Z cost Hamiltonian, alternates cost and X-mixer layers, and SciPy COBYLA tunes circuit angles from sampled cost estimates. The circuit samples bitstrings and retains a low-energy selection with the requested cardinality.

With `append_original_features: true`, selected columns are appended to the full preprocessed feature matrix. `selected_feature_copies` controls how many selected-column copies are appended; the original columns remain, so a value of 2 gives three total appearances of each selected bit. With appending disabled, only selected features are passed to the classifier.

For QAOA + classical runs, the pipeline also evaluates a full-feature model using the configured classifier (full-feature SVM in the current setup) and a full-feature XGBoost reference on the same folds. The optional ANOVA control is enabled with `reduction.qaoa.anova_baseline: true`; it picks the top `n_selected` ANOVA features from the same training-fold shortlist and uses the same feature assembly, classifier, and folds. The current config does not enable this option by default. Comparisons against ECFP-only SVM, classical sampling, or classical QUBO optimization require separate configurations/implementations and result files; they are not generated by the optional ANOVA control. Report selection time alongside predictive metrics when comparing selection methods.

Pooled OOF HIT@30 normalizes held-out scores to percentiles within each fold before pooling, since separately fitted fold models may have different score scales. This is distinct from summing or averaging each fold's top-30 count.

## Metrics and result files

The JSON at `results/<run_name>.json` contains per-fold metrics, mean/std fold summaries, and pooled OOF summaries. QAOA comparison plots are written beside it. Metrics include ROC-AUC, PR-AUC, BEDROC, EF@1%, EF@5%, and HIT@30.

- `summary.hits_top_30`: mean and standard deviation of per-fold top-30 hit counts.
- `oof_summary.hits_top_30`: pooled top-30 count over the full held-out dataset; use this for the overall OOF result.
- `oof_summary.estimated_hits_top_30_of_300`: leaderboard-like estimate. The pipeline counts hits in the top 10% of the pooled OOF ranking, then scales that hit rate to 30 selections from 300 molecules. The console reports the top-10% count, its denominator, and this estimate for QAOA, full-feature SVM, and XGBoost.
- `baseline_oof_summary.hits_top_30`: pooled result for the full-feature configured-classifier baseline.
- `xgboost_oof_summary.hits_top_30`: pooled result for the full-feature XGBoost baseline.
- When the ANOVA control is enabled, `anova_summary`, `anova_folds`, and `anova_oof_summary` contain its fold and pooled results.
- PR-AUC measures precision-recall ranking quality and is useful with rare positives. BEDROC rewards placing hits early. EF@1% and EF@5% measure enrichment over random selection in the top 1% and 5%.

## Tuning settings and trade-offs

Compare settings on the same shared folds, changing one setting at a time where practical. Effects are not guaranteed: a change that helps one run may hurt another.

| Setting | Increasing it may do | Decreasing it may do |
|---|---|---|
| `candidate_features` | Expose more possible candidates, with a larger QUBO and more runtime/memory. | Reduce QAOA cost, but ANOVA may discard useful features before joint selection. |
| `n_selected` | Add selected signals; with append enabled, add more duplicated columns. Too many may add noise or redundancy. | Reduce model width; too few may omit useful candidates. |
| `depth` | Increase circuit expressivity and optimized angles, usually with more runtime/memory; deeper circuits need not improve HIT@30. | Reduce search cost, with less ability to represent a good selection distribution. |
| `shots` | Reduce sampling noise at higher runtime. | Speed up runs but increase noise in cost estimates and selected bitstrings. |
| `maxiter` | Give COBYLA more optimization steps, at higher runtime; gains may plateau or overfit the fold objective. | Speed up runs but may stop optimization early. |
| `cardinality_penalty` | Enforce the requested selection size more strongly; too much can overwhelm relevance/redundancy terms. | Give other objective terms more influence; too little may yield bitstrings with the wrong size before repair. |
| SVM `C` | Penalize training errors less and fit training data more tightly; generalization may improve or worsen. | Strengthen regularization; this can reduce overfitting or cause underfitting. |
| `candidate_source` / feature groups | PCA candidates can summarize correlated groups; P/R/O may add complementary information. The representation and cost change. | Raw ECFP keeps interpretable fingerprint bits; fewer groups reduce feature diversity and computation. |
| `append_original_features` / `selected_feature_copies` | Preserve broad original signals and increase the weight of selected columns through duplication; this may also add redundancy. | Disable appending to use only selected columns, or reduce copies to lessen their repeated weight. |
| `seed` | Changes QAOA and classifier randomness while shared folds remain fixed; it does not guarantee improvement. | Reusing a seed makes runs easier to compare, though device/simulator behavior may still be stochastic. |

Because hits are rare, report pooled OOF HIT@30 with PR-AUC/BEDROC and the full-feature references. Do not select settings based on one favorable metric alone.

## Leaderboard prediction and submission

To score unlabeled molecules, configure `task: predict` and `prediction` in the YAML: provide the unlabeled CSV, ID and SMILES columns, and an output path. For example, the leaderboard settings can use `data/retrospective_leaderboard_set.csv`, `CatalogID`, and `RDKit_SMILES`. Run the pipeline with that config; it fits on all labeled rows and writes a ranked CSV. Build any required feature table separately with `src/build_feature_table.py`.

Create the final submission from the ranked predictions:

```powershell
uv run python src/make_submission.py --ranked results/retrospective_leaderboard_qaoa_gamma001_ranked.csv
```

The script reads IDs from `data/retrospective_leaderboard_set.csv`, output columns from `docs/template_final_submission.csv`, and predictions from the ranked file. The ranked file must contain the same 300 unique `CatalogID` values plus `qaoa_svm_score` and `qaoa_svm_rank`. Results are matched by ID and written in original input order to `results/retrospective_leaderboard_final_submission.csv`.

- `binding` is 1 when the SVM decision score is at least zero, otherwise 0.
- `SEL_30` is 1 when the saved rank is at most 30, otherwise 0; the input ranking is used.
- `score` is the SVM score rescaled to 0–1 and rounded to four decimal places. It is a ranking score, not a calibrated probability.

If `--ranked` is omitted, the script uses `results/retrospective_leaderboard_qaoa_gamma001_ranked.csv`. Pass a different ranked file after `--ranked` to format another run for the same 300 molecules.

## Main implementation files

- [`src/build_feature_table.py`](src/build_feature_table.py): feature generation and table output.
- [`src/make_folds.py`](src/make_folds.py): shared cluster-grouped fold generation.
- [`src/pipeline.py`](src/pipeline.py): cleaning/alignment, fold-local flow, model comparisons, OOF metrics, and result writing.
- [`src/qaoa_reduction.py`](src/qaoa_reduction.py): ANOVA shortlist, QUBO objective, QAOA circuit, optimization, and selected-feature assembly.
- [`src/feature_preprocessing.py`](src/feature_preprocessing.py): training-fold-only imputation and scaling.
- [`src/classical_baseline.py`](src/classical_baseline.py): classical feature and classifier helpers.
- [`src/metrics.py`](src/metrics.py): fold metrics and pooled OOF HIT@K calculations.
- [`src/plotting.py`](src/plotting.py): QAOA comparison plots.

The feature-selection approach is related to Turati, Ferrari Dacrema, and Cremonesi, who formulate QAOA feature selection as a QUBO and map it to an Ising Hamiltonian: [arXiv:2211.02861](https://arxiv.org/abs/2211.02861). The objective and molecular screening evaluation here are project-specific; this repository does not reproduce that paper's experiments.

## Contributors

Kanlaya Berger¹, Weijie Bian¹, Shayaan Elahi¹, Barbara Plebanowicz¹
Ceaser Aguma², David Maier², Nicolas Renaud², Ariana Torres²
Samuel van Beek¹, Aalt-Jan van Dijk¹, Anna Heintz-Buschart¹, Szymon Szrajer¹

¹ University of Amsterdam, Faculty of Science, Amsterdam, The Netherlands
² SURF, Utrecht, The Netherlands
