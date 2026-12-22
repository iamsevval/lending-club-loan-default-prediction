from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler

from src.modeling_pipelines import EMP_LENGTH_ORDER


def build_preprocessor(X, scaler="standard", fill_value=None, min_frequency=50):
    """
    Ortak ön işleyici (src/modeling_pipelines.py ile birebir hizalı):
    - emp_length: en sık değerle doldurma + EMP_LENGTH_ORDER sıralı kodlama
    - diğer kategorikler: en sık değerle doldurma + OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)
    - scaler="standard": Logistic Regression (StandardScaler(with_mean=False))
    - scaler="minmax"  : Naive Bayes (negatif değer üretmez)
    - scaler=None      : Ölçekleme yapılmaz (ağaç tabanlı modeller için)
    - fill_value=None  : sayısal eksikler medyanla doldurulur
    - fill_value=999   : sayısal eksikler sabitle doldurulur (ağaç modelleri denemesi)
    Her iki durumda add_indicator=True.
    """
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    emp_col = ["emp_length"] if "emp_length" in categorical_features else []
    other_cat_features = [c for c in categorical_features if c != "emp_length"]

    if fill_value is None:
        num_imputer = SimpleImputer(strategy="median", add_indicator=True)
    else:
        num_imputer = SimpleImputer(strategy="constant", fill_value=fill_value,
                                    add_indicator=True)

    num_steps = [("imputer", num_imputer)]
    if scaler == "minmax":
        num_steps.append(("scaler", MinMaxScaler(clip=True)))
    elif scaler == "standard":
        num_steps.append(("scaler", StandardScaler(with_mean=False)))
    elif scaler is None:
        pass
    else:
        raise ValueError(
            f"Geçersiz scaler seçeneği: {scaler!r}. "
            "'standard', 'minmax' veya None bekleniyor."
        )

    numeric_pipeline = Pipeline(num_steps)

    emp_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[EMP_LENGTH_ORDER],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ]
    if scaler == "minmax":
        emp_steps.append(("scaler", MinMaxScaler(clip=True)))
    elif scaler == "standard":
        emp_steps.append(("scaler", StandardScaler(with_mean=False)))
    emp_pipeline = Pipeline(emp_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
            sparse_output=True,
        )),
    ])

    transformers = [("num", numeric_pipeline, numeric_features)]
    if emp_col:
        transformers.append(("emp", emp_pipeline, emp_col))
    if other_cat_features:
        transformers.append(("cat", categorical_pipeline, other_cat_features))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )


def build_hgb_preprocessor(X, min_frequency=50):
    """
    HistGradientBoostingClassifier için ön işleyici (ortak ayarlarla hizalı).
    Sayısal eksikler NaN olarak korunur (HGB eksik değerleri doğal olarak işler),
    emp_length sıralı kodlanır, diğer kategorikler en sık değerle doldurulup yoğun one-hot kodlanır.
    """
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    emp_col = ["emp_length"] if "emp_length" in categorical_features else []
    other_cat_features = [c for c in categorical_features if c != "emp_length"]

    emp_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[EMP_LENGTH_ORDER],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
            sparse_output=False,
        )),
    ])

    transformers = [("num", "passthrough", numeric_features)]
    if emp_col:
        transformers.append(("emp", emp_pipeline, emp_col))
    if other_cat_features:
        transformers.append(("cat", categorical_pipeline, other_cat_features))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def to_dense(X):
    """Sparse matrisi yoğun NumPy dizisine dönüştürür (GaussianNB ve HGB için)."""
    return X.toarray() if hasattr(X, "toarray") else X