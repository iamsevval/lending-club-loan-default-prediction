# Lending Club Loan Default Prediction

## Project Overview

This project aims to predict whether a Lending Club loan will be fully repaid or charged off using historical loan and borrower information.

Developed as part of the **FET445 Data Mining course**, the project covers data exploration, leakage-free data cleaning, feature engineering, imbalanced classification, hyperparameter tuning, final test evaluation, and a temporal sensitivity analysis.

- **Presentation Video (YouTube):** [Watch on YouTube](https://youtu.be/BmeojmK_PKM?si=-wUD0nG68RG-0C2v)
- **Final Report:** `reports/LendingClub_Report.pdf`
- **Presentation Slides:** `reports/LendingClub_Presentation.pptx`

## Dataset

- **Source:** [Lending Club Accepted Loans – Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **Original period:** 2007–2018 (2,260,701 rows, 151 columns)
- **Selected period:** 2013–2015 resolved loans (733,453 rows, 76 columns)
- **Working sample:** 300,000 rows (`data/processed/lending_club_sampled.csv.gz`, stratified by `issue_year` and `target`, `random_state=42`)
- **Modeling features:** 72 raw features (after dropping `target`, `issue_year`, `issue_d`, `earliest_cr_line`, `policy_code`, `disbursement_method`, `funded_amnt`, `zip_code`, and adding `issue_month`, `credit_history_months`, and `loan_to_income` via shared `src/modeling_pipelines.prepare_features`) -> **198 encoded features** (`EMP_LENGTH_ORDER` ordinal encoding for `emp_length`, `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)` for other categoricals, median imputation with `add_indicator=True` for numerics)
- **License:** CC0 1.0 Public Domain

## Target Variable

| Value | Meaning | Share (300k sample) |
|---|---|---:|
| 0 | Fully Paid | 81.19% |
| 1 | Charged Off / Default (positive class) | 18.81% |

## Data Splits

### 1. Primary Split (`data/split_idx.npz`)
Stratified random split (80% / 10% / 10%, stratified on `issue_year + target`, `seed=42`):

| Split | Records | Default Rate |
|---|---:|---:|
| Train | 240,000 | 18.81% |
| Validation | 30,000 | 18.81% |
| Test (held-out) | 30,000 | 18.81% |
| KNN subset (from train) | 50,000 | 18.71% |

### 2. Temporal Sensitivity Split (`data/split_idx_temporal.npz`)
Used **only** for sensitivity analysis — selected configurations (fixed hyperparameters) are retrained from scratch on 2013–Sep 2014 and evaluated once on 2015 (never reusing models trained on the random split, since 122,887 of the 2015 records overlap with random `train_idx`):

| Split | Period | Records | Default Rate |
|---|---|---:|---:|
| Train | Jan 2013 – Sep 2014 | 118,452 | 16.98% |
| Test | Jan 2015 – Dec 2015 | 153,608 | 20.19% |

*(Oct–Dec 2014, 27,940 rows, excluded from temporal sensitivity split.)*

## Class Imbalance Strategy

All preprocessing and resampling happen inside `sklearn` / `imblearn` pipelines fitted strictly on training / fold-training data:

| Model | Team Member | Imbalance Strategy |
|---|---|---|
| DummyClassifier (`strategy="prior"` / `"most_frequent"`) | Both | Reference baseline |
| Logistic Regression | Zeynep Ekinci | `class_weight="balanced"` (`solver="newton-cholesky"`) |
| HistGradientBoosting | Zeynep Ekinci | `class_weight="balanced"` |
| Gaussian Naive Bayes | Zeynep Ekinci | `RandomUnderSampler` inside `imblearn.pipeline.Pipeline` |
| AdaBoost | Zeynep Ekinci | `RandomUnderSampler` inside `imblearn.pipeline.Pipeline` |
| Decision Tree | Şevval Arslan | `class_weight="balanced"` |
| Random Forest | Şevval Arslan | `class_weight="balanced_subsample"` |
| Extra Trees | Şevval Arslan | `class_weight="balanced_subsample"` |
| KNN (50k subset) | Şevval Arslan | `RandomUnderSampler` inside `imblearn.pipeline.Pipeline` |

## Common Evaluation Metrics

Positive class = **Charged Off / Default (1)**. All CV comparison tables report strictly:
- **PR-AUC** (primary metric)
- **ROC-AUC**
- **F1-score**
- **Recall**

Additional metrics (accuracy, balanced accuracy, precision, confusion matrices, Brier score, calibration) are reserved for extended analysis of top models.

## Project Structure

```text
LendingClub_DataMining/
│
├── data/
│   ├── raw/
│   ├── processed/
│   │   ├── lending_club_cleaned.csv.gz
│   │   └── lending_club_sampled.csv.gz
│   ├── split_idx.npz
│   └── split_idx_temporal.npz
│
├── src/
│   ├── config.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── preprocess.py
│   ├── evaluation.py
│   ├── split_legacy.py
│   └── modeling_pipelines.py
│
├── notebooks/
│   ├── ZeynepEkinci_23040301108_LendingClub_FET445/
│   │   ├── ZeynepEkinci_23040301108_LendingClub_FET445_1.ipynb
│   │   ├── ZeynepEkinci_23040301108_LendingClub_FET445_2.ipynb
│   │   └── ZeynepEkinci_23040301108_LendingClub_FET445_3.ipynb
│   └── SevvalArslan_22040301030_LendingClub_FET445/
│       ├── SevvalArslan_22040301030_LendingClub_FET445_1.ipynb
│       └── SevvalArslan_22040301030_LendingClub_FET445_2.ipynb
│
├── results/
│   ├── baseline_before_tuning/
│   ├── tuning/
│   └── final_evaluation/
│
├── reports/
│   ├── LendingClub_Report.pdf
│   ├── LendingClub_Presentation.pptx
│   ├── LendingClub_Presentation.mp4
│   └── data_notes.md
│
├── create_sample.py
├── create_split.py
├── create_temporal_split.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Reproducibility

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the raw dataset (`accepted_2007_to_2018Q4.csv.gz`) from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and place it in `data/raw/`. **Notebook 1 (`ZeynepEkinci_23040301108_LendingClub_FET445_1.ipynb`) requires this raw file** and produces `data/processed/lending_club_cleaned.csv.gz`. All modeling/EDA notebooks (`Sevval_1/2`, `Zeynep_2/3`) can run directly from the committed sample `data/processed/lending_club_sampled.csv.gz` and split files `data/split_idx*.npz`.
3. *(Optional — only if rebuilding from raw after running `ZeynepEkinci_23040301108_LendingClub_FET445_1.ipynb`)* Recreate the sample and splits (already saved in `data/`):
   - `python create_sample.py`
   - `python create_split.py`
   - `python create_temporal_split.py`
4. Run notebooks in order:
   - Zeynep's notebooks:
     - `ZeynepEkinci_23040301108_LendingClub_FET445_1.ipynb` (Data exploration and schema audit — **requires** `data/raw/accepted_2007_to_2018Q4.csv.gz` from Kaggle)
     - `ZeynepEkinci_23040301108_LendingClub_FET445_2.ipynb` (Modeling, aligned preprocessing, `SelectKBest(f_classif)` filter selection, full list of selected features, `GridSearchCV` tuning, 5-fold CV with `train_pr_auc − cv_pr_auc` overfit gap, dual OOF thresholds; creates missing `results/` folders/files automatically, with `RUN_TUNING` and `RUN_TRAINING` flags to force re-runs)
     - `ZeynepEkinci_23040301108_LendingClub_FET445_3.ipynb` (Final Train+Val 270k refit test evaluation, cost sensitivity, temporal sensitivity, validation-set HGB permutation importance, and closing summary table; creates missing `results/final_evaluation/` files automatically, with `RUN_EVAL` and `RUN_PERM_IMPORTANCE` flags to force re-runs)
   - Şevval's notebooks:
     1. `SevvalArslan_22040301030_LendingClub_FET445_1.ipynb` (Train-only 240k EDA, single-feature AUC & missingness-target leakage audit, correlation & distribution analysis)
     2. `SevvalArslan_22040301030_LendingClub_FET445_2.ipynb` (Shared preprocessing via `src/modeling_pipelines.py`, `SelectFromModel` embedded feature selection + 10-fold stability test, `999` missingness experiment, 5-fold CV with `train_pr_auc − cv_pr_auc` overfit gap, dual OOF thresholds & cost sensitivity, Train+Val 270k refit test evaluation, 1,000 bootstrap CIs, permutation importance, typical errors, income/state fairness, and temporal sensitivity)
        - Note: `RUN_SEARCH = False` loads precomputed outputs/predictions; set `RUN_SEARCH = True` to re-run `RandomizedSearchCV` from scratch.

## Status

Code and notebooks for both team members have been updated and executed on the revised 80/10/10 stratified random split (`300k` sample), temporal sensitivity protocol (`split_idx_temporal.npz`), `imbalanced-learn` pipelines, common 4 metrics, dual OOF thresholds (`f1_opt` and `cost_opt` at `COST_FN=5, COST_FP=1`), and Dummy baseline row.
