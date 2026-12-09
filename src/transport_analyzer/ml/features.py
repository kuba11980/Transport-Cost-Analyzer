from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


MODEL_INPUT_COLUMNS = (
    "distance_km",
    "origin_country",
    "destination_country",
    "transport_type",
    "vehicle_type",
    "weight_kg",
    "transport_date",
)

NUMERIC_FEATURES = (
    "distance_km",
    "weight_kg",
    "transport_month",
    "transport_year",
)

CATEGORICAL_FEATURES = (
    "origin_country",
    "destination_country",
    "transport_type",
    "vehicle_type",
)

MODEL_FEATURE_COLUMNS = (
    *NUMERIC_FEATURES,
    *CATEGORICAL_FEATURES,
)

FORBIDDEN_FEATURE_COLUMNS = (
    "transport_cost_eur",
    "cost_per_km",
    "is_anomaly",
    "order_id",
)


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Creates model inputs and drops identifiers, target, and leakage columns."""
    missing_columns = [
        column for column in MODEL_INPUT_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Brak wymaganych kolumn wejściowych: " + ", ".join(missing_columns)
        )

    features = pd.DataFrame(index=data.index)
    for column in ("distance_km", "weight_kg"):
        numeric_values = pd.to_numeric(data[column], errors="coerce")
        invalid_values = data[column].notna() & numeric_values.isna()
        if invalid_values.any():
            raise ValueError(f"Kolumna {column} zawiera nieliczbowe wartości.")
        if (numeric_values.dropna() <= 0).any():
            raise ValueError(f"Kolumna {column} musi zawierać wartości dodatnie.")
        features[column] = numeric_values.astype(float)

    raw_dates = data["transport_date"]
    dates = pd.to_datetime(raw_dates, errors="coerce")
    invalid_dates = raw_dates.notna() & dates.isna()
    if invalid_dates.any():
        raise ValueError("Kolumna transport_date zawiera nieprawidłowe daty.")
    features["transport_month"] = dates.dt.month.astype(float)
    features["transport_year"] = dates.dt.year.astype(float)

    for column in CATEGORICAL_FEATURES:
        features[column] = data[column].where(data[column].notna(), np.nan).astype(
            object
        )

    return features.loc[:, MODEL_FEATURE_COLUMNS]


def build_preprocessor() -> ColumnTransformer:
    """Builds training-only imputers and one-hot encoding for model pipelines."""
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            )
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True,
                ),
            ),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )
