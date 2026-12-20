from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler


def build_preprocessor(X, scaler="standard", fill_value=None):
    """
    scaler="standard": Logistic Regression, AdaBoost
    scaler="minmax"  : Naive Bayes (negatif değer üretmez)
    fill_value=None  : sayısal eksikler medyanla doldurulur
    fill_value=999   : sayısal eksikler sabitle doldurulur (ağaç modelleri denemesi)
    Her iki durumda add_indicator=True.
    """
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    if scaler == "minmax":
        scaler_step = MinMaxScaler(clip=True)
    else:
        scaler_step = StandardScaler(with_mean=False)

    if fill_value is None:
        num_imputer = SimpleImputer(strategy="median", add_indicator=True)
    else:
        num_imputer = SimpleImputer(strategy="constant", fill_value=fill_value,
                                    add_indicator=True)

    numeric_pipeline = Pipeline([
        ("imputer", num_imputer),
        ("scaler", scaler_step),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=20,
            sparse_output=True,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def build_hgb_preprocessor(X):
    """
    HistGradientBoostingClassifier için ön işleyici.
    Sayısal eksikler NaN olarak korunur (HGB eksik değerleri doğal olarak işler),
    kategorik eksikler en sık değerle doldurulup yoğun one-hot kodlanır.
    """
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=20,
            sparse_output=False,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def to_dense(X):
    """Sparse matrisi yoğun NumPy dizisine dönüştürür (GaussianNB için)."""
    return X.toarray() if hasattr(X, "toarray") else X