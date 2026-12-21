"""
Şevval Arslan — Ön işleme, öznitelik mühendisliği ve gömülü seçim pipeline'ları.
Ortak src/config.py ve src/feature_engineering.py ile tam uyumludur.
"""

from typing import Literal, Optional

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import PROCESSED_DIR, RANDOM_STATE, SAMPLED_DATA_PATH
from src.feature_engineering import transform_features

EMP_LENGTH_ORDER = [
    "< 1 year",
    "1 year",
    "2 years",
    "3 years",
    "4 years",
    "5 years",
    "6 years",
    "7 years",
    "8 years",
    "9 years",
    "10+ years",
]


def prepare_features(
    df: pd.DataFrame,
    drop_cols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Ortak transform_features() üzerine ek olarak:
    - loan_to_income türetir,
    - zamansal sızıntı/görülmemiş yıl olan issue_year ve hedef sütunu çıkarır.
    """
    out = transform_features(df)

    if "loan_amnt" in out.columns and "annual_inc" in out.columns:
        denom = out["annual_inc"].replace(0, np.nan)
        out["loan_to_income"] = out["loan_amnt"] / denom

    cols_to_drop = ["target", "issue_year"]
    if drop_cols:
        cols_to_drop.extend(drop_cols)

    return out.drop(columns=cols_to_drop, errors="ignore")


def build_sevval_preprocessor(
    X: pd.DataFrame,
    kind: Literal["knn", "tree_median", "tree_999"] = "tree_median",
    min_frequency: int = 50,
) -> ColumnTransformer:
    """
    Şevval'in modelleri için ColumnTransformer oluşturur.

    Parametreler
    ------------
    kind : {"knn", "tree_median", "tree_999"}
        - "knn": Tüm sayısallarda medyan + add_indicator=True + StandardScaler;
                 kategoriklerde emp_length sıralı, diğerleri OneHotEncoder.
        - "tree_median": Tüm sayısallarda medyan + add_indicator=True (ölçekleme yok).
        - "tree_999": Yalnızca mths_since_* sütunlarında sabit 999 + add_indicator=True,
                      diğer sayısallarda medyan + add_indicator=True.
    """
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    mths_cols = [c for c in numeric_cols if c.startswith("mths_since_")]
    other_num_cols = [c for c in numeric_cols if c not in mths_cols]

    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()
    emp_col = ["emp_length"] if "emp_length" in cat_cols else []
    other_cat_cols = [c for c in cat_cols if c != "emp_length"]

    emp_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[EMP_LENGTH_ORDER],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    ohe_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
            sparse_output=(kind != "knn"),
        )),
    ])

    transformers = []

    if kind == "knn":
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ])
        if numeric_cols:
            transformers.append(("num", num_pipe, numeric_cols))
        if emp_col:
            emp_knn_pipe = Pipeline([
                ("emp", emp_pipe),
                ("scaler", StandardScaler()),
            ])
            transformers.append(("emp", emp_knn_pipe, emp_col))
        if other_cat_cols:
            transformers.append(("cat", ohe_pipe, other_cat_cols))
        return ColumnTransformer(
            transformers=transformers, remainder="drop", sparse_threshold=0.0
        )

    if kind == "tree_999":
        if mths_cols:
            mths_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value=999, add_indicator=True)),
            ])
            transformers.append(("mths_999", mths_pipe, mths_cols))
        if other_num_cols:
            other_num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ])
            transformers.append(("num", other_num_pipe, other_num_cols))
    elif kind == "tree_median":
        if numeric_cols:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ])
            transformers.append(("num", num_pipe, numeric_cols))
    else:
        raise ValueError(f"Bilinmeyen kind değeri: {kind}")

    if emp_col:
        transformers.append(("emp", emp_pipe, emp_col))
    if other_cat_cols:
        transformers.append(("cat", ohe_pipe, other_cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_selector(
    threshold: str | float = "median",
    random_state: int = RANDOM_STATE,
) -> SelectFromModel:
    """Gömülü ağaç önemi tabanlı öznitelik seçici (Adım 5)."""
    rf_selector = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    return SelectFromModel(rf_selector, threshold=threshold)


def resolve_sampled_data_path():
    """Örneklenmiş veri dosyasını (.csv veya .csv.gz) döndürür."""
    if SAMPLED_DATA_PATH.exists():
        return SAMPLED_DATA_PATH
    gz_path = PROCESSED_DIR / "lending_club_sampled.csv.gz"
    if gz_path.exists():
        return gz_path
    raise FileNotFoundError(
        f"Örneklenmiş veri bulunamadı: {SAMPLED_DATA_PATH} veya {gz_path}"
    )


def build_model_pipeline(
    X: pd.DataFrame,
    model,
    kind: Literal["knn", "tree_median", "tree_999"] = "tree_median",
    use_selector: bool = False,
    selector_threshold: str | float = "median",
    use_sampler: bool = False,
    min_frequency: int = 50,
    random_state: int = RANDOM_STATE,
):
    """
    Ön işleme (+ isteğe bağlı SelectFromModel + isteğe bağlı RandomUnderSampler)
    ve modeli tek Pipeline'da birleştirir.
    """
    prep = build_sevval_preprocessor(X, kind=kind, min_frequency=min_frequency)
    steps = [("prep", prep)]
    if use_selector:
        steps.append(("select", build_selector(threshold=selector_threshold, random_state=random_state)))
    if use_sampler:
        steps.append(("sampler", RandomUnderSampler(random_state=random_state)))
        steps.append(("model", model))
        return ImbPipeline(steps)
    steps.append(("model", model))
    return Pipeline(steps)
