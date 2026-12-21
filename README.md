# Lending Club Loan Default Prediction

## Project Overview

This project aims to predict whether a Lending Club loan will be fully repaid or charged off using historical loan and borrower information.

Developed as part of the **FET445 Data Mining course**, the project covers data exploration, leakage-free data cleaning, feature engineering, imbalanced classification, hyperparameter tuning, final test evaluation, and a temporal sensitivity analysis.

## Dataset

- **Source:** [Lending Club Accepted Loans – Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **Original period:** 2007–2018 (2,260,701 rows, 151 columns)
- **Selected period:** 2013–2015 resolved loans (733,453 rows, 76 columns)
- **Working sample:** 300,000 rows (`data/processed/lending_club_sampled.csv.gz`, stratified by `issue_year` and `target`, `random_state=42`)
- **Modeling features:** 71 (after dropping `target`, `issue_year`, `issue_d`, `earliest_cr_line`, `policy_code`, `disbursement_method`, `funded_amnt`, `zip_code`, and adding `issue_month`, `credit_history_months`)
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
| Logistic Regression | Zeynep Ekinci | `class_weight="balanced"` (`solver="lbfgs"`) |
| HistGradientBoosting | Zeynep Ekinci | `class_weight="balanced"` |
| Gaussian Naive Bayes | Zeynep Ekinci | `RandomUnderSampler` inside `imblearn.pipeline.Pipeline` |
| AdaBoost | Zeynep Ekinci | `RandomUnderSampler` inside `imblearn.pipeline.Pipeline` |
| Decision Tree, Random Forest, Extra Trees | Şevval Arslan | `class_weight="balanced"` / `"balanced_subsample"` |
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
│   ├── Zeynep_Ekinci_23040301108_LendingClub_FET445/
│   │   ├── 01_data_exploration.ipynb
│   │   ├── 02_modeling.ipynb
│   │   └── 03_final_evaluation.ipynb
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
│   └── data_notes.md
│
├── create_sample.py
├── create_split.py
├── create_temporal_split.py
├── audit_train_missing.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Reproducibility

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place `accepted_2007_to_2018Q4.csv.gz` in `data/raw/` (or start from `data/processed/lending_club_sampled.csv.gz`).
3. Create sample and splits (already saved locally under `data/`):
   - `python create_sample.py`
   - `python create_split.py`
   - `python create_temporal_split.py`
4. Optional train-only pre-split audit:
   - `python audit_train_missing.py`
5. Run notebooks in order:
   - Zeynep's notebooks:
     - `01_data_exploration.ipynb`
     - `02_modeling.ipynb`
     - `03_final_evaluation.ipynb`
   - Şevval's notebooks:
     1. `SevvalArslan_22040301030_LendingClub_FET445_1.ipynb` (EDA and data leakage audit)
     2. `SevvalArslan_22040301030_LendingClub_FET445_2.ipynb` (Modeling, curves, threshold/cost analysis, final evaluation, and temporal sensitivity)
        - Note: `RUN_SEARCH = False` loads precomputed outputs/predictions; set `RUN_SEARCH = True` to re-run `RandomizedSearchCV` from scratch.

## Status

Code and notebooks for both team members have been updated and executed on the revised 80/10/10 stratified random split (`300k` sample), temporal sensitivity protocol (`split_idx_temporal.npz`), `imbalanced-learn` pipelines, common 4 metrics, dual OOF thresholds (`f1_opt` and `cost_opt` at `COST_FN=5, COST_FP=1`), and Dummy baseline row.
