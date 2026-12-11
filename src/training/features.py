"""Feature engineering pipeline via sklearn ColumnTransformer."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlpipe.config import get_settings


def build_preprocessor() -> ColumnTransformer:
    """Numeric: median impute + standardise. Categorical: mode impute + dense one-hot."""
    cfg = get_settings().data
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(cfg.numeric_features)),
            ("categorical", categorical, list(cfg.categorical_features)),
        ],
        remainder="drop",
    )
