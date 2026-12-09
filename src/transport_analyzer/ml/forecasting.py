from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

from src.transport_analyzer.data.schemas import (
    COUNTRY_CITIES,
    VEHICLE_SPECIFICATIONS,
)
from src.transport_analyzer.ml.features import (
    MODEL_FEATURE_COLUMNS,
    MODEL_INPUT_COLUMNS,
    build_preprocessor,
    prepare_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_ARTIFACT_PATH = PROJECT_ROOT / ".artifacts" / "forecasting_model.joblib"
ARTIFACT_VERSION = 1
RANDOM_STATE = 42
TARGET_COLUMN = "transport_cost_eur"
ANOMALY_COLUMN = "is_anomaly"


@dataclass(frozen=True)
class TemporalSplit:
    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series
    test_dates: pd.Series
    test_anomaly_flags: pd.Series
    training_rows_before_anomaly_filter: int
    training_anomalies_excluded: int
    test_anomaly_count: int
    train_start_date: pd.Timestamp
    train_end_date: pd.Timestamp
    test_start_date: pd.Timestamp
    test_end_date: pd.Timestamp


def _validate_source_data(data: pd.DataFrame) -> pd.DataFrame:
    required = (*MODEL_INPUT_COLUMNS, TARGET_COLUMN, ANOMALY_COLUMN)
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "Brak wymaganych kolumn: " + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("Nie można trenować modelu na pustym zbiorze danych.")
    if not pd.api.types.is_bool_dtype(data[ANOMALY_COLUMN]):
        raise ValueError("Kolumna is_anomaly musi mieć typ logiczny.")
    if data[ANOMALY_COLUMN].isna().any():
        raise ValueError("Kolumna is_anomaly zawiera brakujące wartości.")

    for column in ("origin_country", "destination_country"):
        invalid_countries = data[column].notna() & ~data[column].isin(COUNTRY_CITIES)
        if invalid_countries.any():
            raise ValueError(f"Kolumna {column} zawiera nieobsługiwany kraj.")
    valid_transport_types = {"FTL", "LTL"}
    invalid_transport_types = data["transport_type"].notna() & ~data[
        "transport_type"
    ].isin(valid_transport_types)
    if invalid_transport_types.any():
        raise ValueError("transport_type może przyjmować tylko wartości FTL lub LTL.")
    invalid_vehicles = data["vehicle_type"].notna() & ~data["vehicle_type"].isin(
        VEHICLE_SPECIFICATIONS
    )
    if invalid_vehicles.any():
        raise ValueError("Dane zawierają nieobsługiwany typ pojazdu.")
    complete_vehicle_rows = data["transport_type"].notna() & data[
        "vehicle_type"
    ].notna()
    expected_transport_types = data.loc[
        complete_vehicle_rows, "vehicle_type"
    ].map(lambda vehicle: VEHICLE_SPECIFICATIONS[vehicle][0])
    if (
        expected_transport_types
        != data.loc[complete_vehicle_rows, "transport_type"]
    ).any():
        raise ValueError("Typ pojazdu nie odpowiada rodzajowi transportu.")

    dates = pd.to_datetime(data["transport_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Każdy rekord musi mieć prawidłową datę transportu.")

    target = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    if target.isna().any() or not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError("Koszty docelowe muszą być liczbami skończonymi.")
    if (target <= 0).any():
        raise ValueError("Koszty docelowe muszą być dodatnie.")

    validated = data.copy()
    validated["transport_date"] = dates
    validated[TARGET_COLUMN] = target.astype(float)
    return validated


def chronological_split(
    data: pd.DataFrame,
    train_fraction: float = 0.8,
) -> TemporalSplit:
    """Splits by date before excluding only flagged training anomalies."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction musi być większe od 0 i mniejsze od 1.")

    validated = _validate_source_data(data)
    ordered = validated.sort_values("transport_date", kind="mergesort").reset_index(
        drop=True
    )
    split_position = int(np.floor(len(ordered) * train_fraction))
    if split_position <= 0 or split_position >= len(ordered):
        raise ValueError("Zbiór jest zbyt mały do podziału trening/test.")

    split_date = ordered.loc[split_position, "transport_date"]
    training_all = ordered.loc[ordered["transport_date"] < split_date].copy()
    testing = ordered.loc[ordered["transport_date"] >= split_date].copy()
    if training_all.empty or testing.empty:
        raise ValueError("Nie udało się utworzyć chronologicznego podziału danych.")

    training_anomalies = training_all[ANOMALY_COLUMN].astype(bool)
    training = training_all.loc[~training_anomalies].copy()
    if len(training) < 2 or len(testing) < 2:
        raise ValueError(
            "Po podziale wymagane są co najmniej 2 rekordy treningowe "
            "i 2 testowe."
        )

    return TemporalSplit(
        x_train=training.loc[:, MODEL_INPUT_COLUMNS].reset_index(drop=True),
        y_train=training[TARGET_COLUMN].reset_index(drop=True),
        x_test=testing.loc[:, MODEL_INPUT_COLUMNS].reset_index(drop=True),
        y_test=testing[TARGET_COLUMN].reset_index(drop=True),
        test_dates=testing["transport_date"].reset_index(drop=True),
        test_anomaly_flags=testing[ANOMALY_COLUMN].reset_index(drop=True),
        training_rows_before_anomaly_filter=len(training_all),
        training_anomalies_excluded=int(training_anomalies.sum()),
        test_anomaly_count=int(testing[ANOMALY_COLUMN].sum()),
        train_start_date=training["transport_date"].min(),
        train_end_date=training["transport_date"].max(),
        test_start_date=testing["transport_date"].min(),
        test_end_date=testing["transport_date"].max(),
    )


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict[str, float | None]:
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(actual) != len(predicted) or len(actual) < 2:
        raise ValueError("Do obliczenia metryk potrzeba co najmniej 2 par wyników.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metryki wymagają skończonych wartości.")

    mape = None
    if np.all(actual != 0):
        mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "MAPE_pct": mape,
    }


def _make_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", estimator),
        ]
    )


def dataset_fingerprint(data: pd.DataFrame) -> str:
    """Hashes model inputs and labels to avoid reusing a stale local artifact."""
    columns = [*MODEL_INPUT_COLUMNS, TARGET_COLUMN, ANOMALY_COLUMN]
    missing_columns = [column for column in columns if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "Brak kolumn potrzebnych do identyfikacji zbioru: "
            + ", ".join(missing_columns)
        )
    hashed_rows = pd.util.hash_pandas_object(
        data.loc[:, columns], index=False
    ).to_numpy()
    return hashlib.sha256(hashed_rows.tobytes()).hexdigest()


def train_and_evaluate_model(
    data: pd.DataFrame,
    *,
    train_fraction: float = 0.8,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    split = chronological_split(data, train_fraction=train_fraction)
    x_train = prepare_features(split.x_train)
    x_test = prepare_features(split.x_test)

    baseline = _make_pipeline(DummyRegressor(strategy="median"))
    forest = _make_pipeline(
        RandomForestRegressor(
            n_estimators=160,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=random_state,
            n_jobs=-1,
        )
    )
    baseline.fit(x_train, split.y_train)
    forest.fit(x_train, split.y_train)

    baseline_predictions = baseline.predict(x_test)
    predictions = forest.predict(x_test)
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("Model wygenerował nieprawidłową prognozę kosztu.")

    importance_result = permutation_importance(
        forest,
        x_test,
        split.y_test,
        n_repeats=5,
        random_state=random_state,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )
    importance = pd.DataFrame(
        {
            "cecha": x_test.columns,
            "sredni_spadek_wyniku": importance_result.importances_mean,
            "odchylenie": importance_result.importances_std,
        }
    ).sort_values("sredni_spadek_wyniku", ascending=False, ignore_index=True)

    residuals = split.y_test.to_numpy(dtype=float) - predictions
    residual_quantiles = np.quantile(residuals, [0.1, 0.9])

    return {
        "artifact_version": ARTIFACT_VERSION,
        "feature_schema": tuple(MODEL_FEATURE_COLUMNS),
        "data_fingerprint": dataset_fingerprint(data),
        "sklearn_version": sklearn.__version__,
        "model": forest,
        "baseline_model": baseline,
        "metrics": {
            "Random Forest": calculate_metrics(split.y_test, predictions),
            "Model bazowy": calculate_metrics(split.y_test, baseline_predictions),
        },
        "test_actual": split.y_test.to_numpy(dtype=float),
        "test_predictions": np.asarray(predictions, dtype=float),
        "baseline_predictions": np.asarray(baseline_predictions, dtype=float),
        "test_dates": split.test_dates.astype(str).to_numpy(),
        "test_anomaly_flags": split.test_anomaly_flags.to_numpy(dtype=bool),
        "permutation_importance": importance,
        "training_rows_before_anomaly_filter": (
            split.training_rows_before_anomaly_filter
        ),
        "training_rows": len(split.y_train),
        "test_rows": len(split.y_test),
        "training_anomalies_excluded": split.training_anomalies_excluded,
        "test_anomaly_count": split.test_anomaly_count,
        "train_start_date": split.train_start_date.isoformat(),
        "train_end_date": split.train_end_date.isoformat(),
        "test_start_date": split.test_start_date.isoformat(),
        "test_end_date": split.test_end_date.isoformat(),
        "residual_lower_quantile": float(residual_quantiles[0]),
        "residual_upper_quantile": float(residual_quantiles[1]),
    }


def _manifest_path(artifact_path: Path) -> Path:
    return artifact_path.with_suffix(artifact_path.suffix + ".manifest.json")


def _read_manifest(artifact_path: Path) -> dict[str, Any]:
    manifest_path = _manifest_path(artifact_path)
    if not manifest_path.is_file():
        raise FileNotFoundError("Brak manifestu modelu.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("Manifest modelu ma nieprawidłowy format.") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Manifest modelu ma nieprawidłowy format.")
    return manifest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact_file:
        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model(
    result: dict[str, Any],
    path: str | Path = MODEL_ARTIFACT_PATH,
) -> Path:
    """Persists an application-trained model with a local integrity manifest."""
    artifact_path = Path(path)
    manifest_path = _manifest_path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_artifact = artifact_path.with_name(artifact_path.name + ".tmp")
    temporary_manifest = manifest_path.with_name(manifest_path.name + ".tmp")

    payload = dict(result)
    payload["artifact_version"] = ARTIFACT_VERSION
    payload["feature_schema"] = tuple(MODEL_FEATURE_COLUMNS)
    payload["sklearn_version"] = sklearn.__version__

    try:
        joblib.dump(payload, temporary_artifact)
        manifest = {
            "sha256": _sha256_file(temporary_artifact),
            "artifact_version": ARTIFACT_VERSION,
            "feature_schema": list(MODEL_FEATURE_COLUMNS),
            "sklearn_version": sklearn.__version__,
        }
        temporary_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary_artifact, artifact_path)
        os.replace(temporary_manifest, manifest_path)
    finally:
        if temporary_artifact.exists():
            temporary_artifact.unlink()
        if temporary_manifest.exists():
            temporary_manifest.unlink()
    return artifact_path


def load_model(path: str | Path = MODEL_ARTIFACT_PATH) -> dict[str, Any]:
    """Loads only an application artifact whose manifest and checksum validate."""
    artifact_path = Path(path)
    manifest_path = _manifest_path(artifact_path)
    if not artifact_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            "Brak modelu lub manifestu. Wygeneruj model w aplikacji."
        )
    manifest = _read_manifest(artifact_path)
    if manifest.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError("Nieobsługiwana wersja artefaktu modelu.")
    if manifest.get("feature_schema") != list(MODEL_FEATURE_COLUMNS):
        raise ValueError("Schemat cech zapisany w modelu jest niezgodny.")
    if manifest.get("sklearn_version") != sklearn.__version__:
        raise ValueError(
            "Wersja scikit-learn różni się od wersji użytej do zapisu modelu. "
            "Wygeneruj model ponownie."
        )

    expected_digest = manifest.get("sha256")
    if not isinstance(expected_digest, str) or not hmac.compare_digest(
        expected_digest, _sha256_file(artifact_path)
    ):
        raise ValueError(
            "Suma kontrolna modelu jest nieprawidłowa; plik nie zostanie wczytany."
        )

    payload = joblib.load(artifact_path)
    if (
        not isinstance(payload, dict)
        or payload.get("artifact_version") != ARTIFACT_VERSION
        or tuple(payload.get("feature_schema", ())) != MODEL_FEATURE_COLUMNS
        or payload.get("sklearn_version") != sklearn.__version__
        or not isinstance(payload.get("model"), Pipeline)
    ):
        raise ValueError("Artefakt modelu ma niezgodny format lub schemat.")
    return payload


def load_or_train_model(
    data: pd.DataFrame,
    path: str | Path = MODEL_ARTIFACT_PATH,
) -> dict[str, Any]:
    """Reuses a matching local artifact or trains and saves a fresh one."""
    artifact_path = Path(path)
    manifest_path = _manifest_path(artifact_path)
    if artifact_path.exists() or manifest_path.exists():
        manifest = _read_manifest(artifact_path)
        compatible = (
            manifest.get("artifact_version") == ARTIFACT_VERSION
            and manifest.get("feature_schema") == list(MODEL_FEATURE_COLUMNS)
            and manifest.get("sklearn_version") == sklearn.__version__
        )
        if not compatible:
            trained = train_and_evaluate_model(data)
            save_model(trained, artifact_path)
            return {**trained, "loaded_from_disk": False}
        existing = load_model(artifact_path)
        if existing.get("data_fingerprint") == dataset_fingerprint(data):
            return {**existing, "loaded_from_disk": True}

    trained = train_and_evaluate_model(data)
    save_model(trained, artifact_path)
    return {**trained, "loaded_from_disk": False}


def predict_cost(
    model_or_result: Pipeline | dict[str, Any],
    orders: pd.DataFrame,
) -> np.ndarray:
    model = (
        model_or_result["model"]
        if isinstance(model_or_result, dict)
        else model_or_result
    )
    features = prepare_features(orders)
    if features.empty:
        raise ValueError("Brak zleceń do prognozowania.")
    predictions = np.asarray(model.predict(features), dtype=float).reshape(-1)
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("Prognoza musi być dodatnią, skończoną wartością.")
    return predictions


def assess_prediction_coverage(
    orders: pd.DataFrame,
    forecasting_result: dict[str, Any],
    values: dict[str, Any],
    *,
    min_similar_observations: int = 5,
) -> dict[str, Any]:
    """Checks a request against training-only ranges, categories, and local peers."""
    if min_similar_observations < 1:
        raise ValueError("Minimalna liczba podobnych obserwacji musi być dodatnia.")
    if dataset_fingerprint(orders) != forecasting_result.get("data_fingerprint"):
        raise ValueError("Model i dane transportowe nie są zgodne.")

    split = chronological_split(orders)
    if pd.Timestamp(forecasting_result.get("test_start_date")) != split.test_start_date:
        raise ValueError("Granica danych testowych modelu jest niezgodna z danymi.")

    request = pd.DataFrame([values])
    request_features = prepare_features(request).iloc[0]
    training = split.x_train.copy()
    training_dates = pd.to_datetime(training["transport_date"])

    out_of_range: list[str] = []
    numeric_ranges: dict[str, tuple[float, float]] = {}
    for column in ("distance_km", "weight_kg"):
        training_values = pd.to_numeric(training[column], errors="coerce").dropna()
        minimum = float(training_values.min())
        maximum = float(training_values.max())
        numeric_ranges[column] = (minimum, maximum)
        value = float(request_features[column])
        if value < minimum or value > maximum:
            out_of_range.append(column)

    transport_date = pd.Timestamp(values["transport_date"])
    date_range = (training_dates.min(), training_dates.max())
    if transport_date < date_range[0] or transport_date > date_range[1]:
        out_of_range.append("transport_date")

    unrepresented_categories = []
    for column in (
        "origin_country",
        "destination_country",
        "transport_type",
        "vehicle_type",
    ):
        if request_features[column] not in set(training[column].dropna()):
            unrepresented_categories.append(column)

    direction = (
        request_features["origin_country"],
        request_features["destination_country"],
    )
    training_directions = set(
        zip(training["origin_country"], training["destination_country"])
    )
    if direction not in training_directions:
        unrepresented_categories.append("direction")

    distance = float(request_features["distance_km"])
    weight = float(request_features["weight_kg"])
    similar = training.loc[
        training["origin_country"].eq(direction[0])
        & training["destination_country"].eq(direction[1])
        & training["transport_type"].eq(request_features["transport_type"])
        & training["vehicle_type"].eq(request_features["vehicle_type"])
        & training["distance_km"].between(
            distance * 0.8,
            distance * 1.2,
            inclusive="both",
        )
        & training["weight_kg"].between(
            weight * 0.75,
            weight * 1.25,
            inclusive="both",
        )
    ]

    return {
        "out_of_range_features": tuple(out_of_range),
        "numeric_training_ranges": numeric_ranges,
        "training_date_range": (date_range[0], date_range[1]),
        "unrepresented_categories": tuple(unrepresented_categories),
        "similar_observation_count": int(len(similar)),
        "minimum_similar_observations": min_similar_observations,
        "has_few_similar_observations": len(similar) < min_similar_observations,
        "is_out_of_range": bool(out_of_range),
        "has_unrepresented_categories": bool(unrepresented_categories),
    }


def prediction_interval(
    result: dict[str, Any],
    predictions: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(predictions, dtype=float)
    if points.size == 0 or not np.isfinite(points).all() or (points <= 0).any():
        raise ValueError("Zakres prognozy wymaga dodatnich, skończonych kosztów.")
    lower = np.maximum(0.0, points + result["residual_lower_quantile"])
    upper = np.maximum(lower, points + result["residual_upper_quantile"])
    return lower, upper
