# Lending Club Loan Default Prediction

## Project Overview

This project aims to predict whether a Lending Club loan will be fully repaid or charged off using historical loan and borrower information.

Developed as part of the **FET445 Data Mining course**, the project focuses on data exploration, data cleaning, feature engineering, classification, and model evaluation.

## Dataset

- **Source:** [Lending Club Accepted Loans – Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **Original period:** 2007–2018
- **Selected period:** 2013–2015
- **Processed records:** 733,453
- **Features:** 75
- **Target variable:** 1 (`target`)
- **Total columns:** 76
- **License:** CC0 1.0 Public Domain

The processed dataset is provided as a compressed CSV file
(`data/processed/lending_club_cleaned.csv.gz`) so that team members
can work with the same cleaned data.

## Project Objective

The target variable is `target`:

| Value | Meaning |
|---|---|
| 0 | Fully Paid |
| 1 | Charged Off / Default |

The objective is to compare different classification algorithms and identify models that can predict loan default risk effectively.

## Project Structure

```text
LendingClub_DataMining/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── lending_club_cleaned.csv.gz
│
├── src/
│   ├── config.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── preprocess.py
│   └── evaluation.py
│
├── notebooks/
│   └── Zeynep_Ekinci_23040301108_LendingClub_FET445/
│       ├── 01_data_exploration.ipynb
│       └── 02_modeling.ipynb
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── models/
│
├── reports/
│   └── data_notes.md
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Data Preparation

The following steps have been completed:

1. Explored the original dataset and examined missing values.
2. Selected loans issued between 2013 and 2015.
3. Retained resolved loan statuses.
4. Created a binary target variable.
5. Removed identifiers, irrelevant columns, highly incomplete variables, and post-origination information that could cause data leakage.
6. Created date-based features:
   - `issue_year`
   - `issue_month`
   - `credit_history_months`
7. Split the dataset chronologically into training, validation, and test sets.
8. Built a preprocessing pipeline for missing-value imputation, categorical encoding, and numerical scaling.

## Data Split

| Dataset | Period | Records |
|---|---|---:|
| Training | January 2013 – September 2014 | 289,511 |
| Validation | October 2014 – December 2014 | 68,396 |
| Test | January 2015 – December 2015 | 375,546 |

The chronological split simulates predicting future loan outcomes using historical data.

## Overall Target Distribution

| Class | Description | Percentage |
|---|---|---:|
| 0 | Fully Paid | 81.19% |
| 1 | Charged Off / Default | 18.81% |

The target variable is imbalanced. Therefore, model evaluation will consider precision, recall, F1-score, ROC-AUC, and PR-AUC in addition to accuracy.

## Classification Models

Eight classification algorithms will be implemented and compared.

| Team Member | Models |
|---|---|
| Zeynep Ekinci | Naive Bayes, AdaBoost, HistGradientBoosting, Logistic Regression |
| Şevval Arslan | K-Nearest Neighbors (KNN), Extra Trees, Random Forest, Decision Tree |

The models will be evaluated using consistent training, validation, and test datasets.

## Model Evaluation

The evaluation process will include:

- Confusion matrices
- Accuracy, precision, recall, and F1-score
- ROC curves and ROC-AUC
- Precision-Recall curves and PR-AUC
- Training and validation performance comparison
- Learning curves
- Hyperparameter tuning
- Decision threshold analysis

Model selection and threshold optimization will use training and validation data. The test set will be reserved for final evaluation.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- Jupyter Notebook
- Git and GitHub

## Reproducibility

To reproduce the project:

1. Clone the repository.
2. Install the required dependencies from `requirements.txt`.
3. Download the original Lending Club dataset from Kaggle.
4. Place the raw dataset in `data/raw/`.
5. Run the data cleaning and preprocessing steps.
6. Run the notebooks in the appropriate order:
   - `01_data_exploration.ipynb`
   - `02_modeling.ipynb`
7. Compare the classification models using the evaluation metrics.

The processed dataset is also available in `data/processed/` as a compressed CSV file.

## Project Status

**Current stage:** Data preparation and preprocessing completed. Classification model development and evaluation are in progress.
