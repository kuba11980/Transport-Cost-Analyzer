from __future__ import annotations

from datetime import date, datetime
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.transport_analyzer.ml.forecasting import (
    ANOMALY_COLUMN,
    TARGET_COLUMN,
    chronological_split,
    dataset_fingerprint,
)


DEFAULT_WARNING_THRESHOLD_PCT = 15.0
DEFAULT_HIGH_THRESHOLD_PCT = 30.0
WARNING_LEVELS = (
    "Brak ostrzeżenia",
    "Umiarkowane ostrzeżenie",
    "Wysokie ostrzeżenie",
)

DETECTION_COLUMNS = (
    "predicted_cost_eur",
    "deviation_eur",
    "deviation_pct",
    "warning_level",
    "is_detected",
)


def _validate_thresholds(
    warning_threshold_pct: float,
    high_threshold_pct: float,
) -> None:
    thresholds = np.asarray(
        [warning_threshold_pct, high_threshold_pct],
        dtype=float,
    )
    if not np.isfinite(thresholds).all():
        raise ValueError("Progi ostrzegawcze muszą być skończonymi liczbami.")
    if warning_threshold_pct < 0 or high_threshold_pct <= warning_threshold_pct:
        raise ValueError(
            "Próg ostrzegawczy musi być nieujemny, a wysoki musi być od niego większy."
        )


def analyze_transport_costs(
    data: pd.DataFrame,
    predictions: Iterable[float] | np.ndarray,
    *,
    warning_threshold_pct: float = DEFAULT_WARNING_THRESHOLD_PCT,
    high_threshold_pct: float = DEFAULT_HIGH_THRESHOLD_PCT,
) -> pd.DataFrame:
    """Adds residuals and warning levels without consulting generator labels."""
    _validate_thresholds(warning_threshold_pct, high_threshold_pct)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Brak wymaganej kolumny {TARGET_COLUMN}.")

    result = data.copy()
    predicted = np.asarray(predictions, dtype=float).reshape(-1)
    if len(predicted) != len(result):
        raise ValueError("Liczba prognoz musi odpowiadać liczbie zleceń.")

    if result.empty:
        for column, dtype in (
            ("predicted_cost_eur", float),
            ("deviation_eur", float),
            ("deviation_pct", float),
            ("warning_level", object),
            ("is_detected", bool),
        ):
            result[column] = pd.Series(index=result.index, dtype=dtype)
        return result

    actual = pd.to_numeric(result[TARGET_COLUMN], errors="coerce").to_numpy(
        dtype=float
    )
    if (
        not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
        or (actual <= 0).any()
        or (predicted <= 0).any()
    ):
        raise ValueError(
            "Koszty rzeczywiste i prognozowane muszą być dodatnimi, "
            "skończonymi wartościami."
        )

    deviation_eur = actual - predicted
    deviation_pct = deviation_eur / predicted * 100
    warning_level = np.select(
        [
            deviation_pct > high_threshold_pct,
            deviation_pct > warning_threshold_pct,
        ],
        [
            "Wysokie ostrzeżenie",
            "Umiarkowane ostrzeżenie",
        ],
        default="Brak ostrzeżenia",
    )

    result["predicted_cost_eur"] = predicted
    result["deviation_eur"] = deviation_eur
    result["deviation_pct"] = deviation_pct
    result["warning_level"] = warning_level
    result["is_detected"] = deviation_pct > warning_threshold_pct
    return result


def evaluate_detection(data: pd.DataFrame) -> dict[str, Any]:
    """Evaluates warnings against generator labels; labels are not model inputs."""
    required = (ANOMALY_COLUMN, "is_detected")
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "Brak kolumn potrzebnych do oceny: " + ", ".join(missing_columns)
        )
    if not pd.api.types.is_bool_dtype(data[ANOMALY_COLUMN]):
        raise ValueError("Etykiety is_anomaly muszą mieć typ logiczny.")
    if not pd.api.types.is_bool_dtype(data["is_detected"]):
        raise ValueError("Etykiety is_detected muszą mieć typ logiczny.")
    if data.loc[:, required].isna().any().any():
        raise ValueError("Etykiety oceny nie mogą zawierać braków.")

    actual = data[ANOMALY_COLUMN].to_numpy(dtype=bool)
    detected = data["is_detected"].to_numpy(dtype=bool)
    matrix = (
        confusion_matrix(actual, detected, labels=[False, True])
        if len(data)
        else np.zeros((2, 2), dtype=int)
    )
    true_negatives, false_positives, false_negatives, true_positives = (
        int(value) for value in matrix.ravel()
    )
    if len(data):
        precision = float(precision_score(actual, detected, zero_division=0))
        recall = float(recall_score(actual, detected, zero_division=0))
        f1 = float(f1_score(actual, detected, zero_division=0))
    else:
        precision = recall = f1 = 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": matrix,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
        "support": len(data),
        "generator_anomalies": int(actual.sum()),
        "detected_anomalies": int(detected.sum()),
    }


def confusion_matrix_frame(metrics: dict[str, Any]) -> pd.DataFrame:
    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    if matrix.shape != (2, 2):
        raise ValueError("Macierz pomyłek musi mieć wymiar 2 × 2.")
    return pd.DataFrame(
        matrix,
        index=("Normalne według generatora", "Anomalie generatora"),
        columns=("Brak ostrzeżenia AI", "Ostrzeżenie AI"),
    )


def build_test_detection_results(
    orders: pd.DataFrame,
    forecasting_result: dict[str, Any],
    *,
    warning_threshold_pct: float = DEFAULT_WARNING_THRESHOLD_PCT,
    high_threshold_pct: float = DEFAULT_HIGH_THRESHOLD_PCT,
) -> pd.DataFrame:
    """Scores only the existing forecaster's untouched chronological test rows."""
    current_fingerprint = dataset_fingerprint(orders)
    if current_fingerprint != forecasting_result.get("data_fingerprint"):
        raise ValueError(
            "Model i dane nie są zgodne. Najpierw odśwież model prognostyczny."
        )

    split = chronological_split(orders)
    if pd.Timestamp(forecasting_result.get("test_start_date")) != split.test_start_date:
        raise ValueError("Granica zbioru testowego modelu jest niezgodna z danymi.")

    dated_orders = orders.copy()
    dated_orders["transport_date"] = pd.to_datetime(
        dated_orders["transport_date"], errors="coerce"
    )
    ordered = dated_orders.sort_values("transport_date", kind="mergesort")
    test_orders = ordered.loc[
        ordered["transport_date"] >= split.test_start_date
    ].reset_index(drop=True)

    expected_dates = pd.to_datetime(forecasting_result.get("test_dates"))
    expected_actual = np.asarray(
        forecasting_result.get("test_actual"), dtype=float
    ).reshape(-1)
    predictions = np.asarray(
        forecasting_result.get("test_predictions"), dtype=float
    ).reshape(-1)
    if (
        len(test_orders) != int(forecasting_result.get("test_rows", -1))
        or not np.array_equal(
            test_orders["transport_date"].to_numpy(),
            expected_dates.to_numpy(),
        )
        or not np.allclose(
            test_orders[TARGET_COLUMN].to_numpy(dtype=float),
            expected_actual,
            rtol=0,
            atol=1e-8,
        )
    ):
        raise ValueError(
            "Wiersze testowe nie odpowiadają ewaluacji zapisanej z modelem."
        )

    return analyze_transport_costs(
        test_orders,
        predictions,
        warning_threshold_pct=warning_threshold_pct,
        high_threshold_pct=high_threshold_pct,
    )


def filter_detection_results(
    data: pd.DataFrame,
    *,
    date_range: tuple[date | datetime, date | datetime] | None = None,
    carrier_names: Iterable[str] | None = None,
    origin_countries: Iterable[str] | None = None,
    destination_countries: Iterable[str] | None = None,
    transport_types: Iterable[str] | None = None,
    warning_levels: Iterable[str] | None = None,
    minimum_deviation_pct: float = 0.0,
) -> pd.DataFrame:
    """Applies the page filters together without changing evaluation metrics."""
    try:
        minimum_deviation = float(minimum_deviation_pct)
    except (TypeError, ValueError) as exc:
        raise ValueError("Minimalne odchylenie musi być liczbą.") from exc
    if not np.isfinite(minimum_deviation):
        raise ValueError("Minimalne odchylenie musi być liczbą skończoną.")
    if "deviation_pct" not in data.columns:
        raise ValueError("Brak kolumny deviation_pct do filtrowania.")

    mask = pd.Series(True, index=data.index)
    filter_columns = (
        (carrier_names, "carrier_name"),
        (origin_countries, "origin_country"),
        (destination_countries, "destination_country"),
        (transport_types, "transport_type"),
        (warning_levels, "warning_level"),
    )
    for selected_values, column in filter_columns:
        if selected_values is not None:
            if column not in data.columns:
                raise ValueError(f"Brak kolumny {column} do filtrowania.")
            mask &= data[column].isin(tuple(selected_values))

    if date_range is not None:
        if len(date_range) != 2:
            raise ValueError("Zakres dat musi zawierać datę początkową i końcową.")
        if "transport_date" not in data.columns:
            raise ValueError("Brak kolumny transport_date do filtrowania.")
        start, end = (pd.Timestamp(value).date() for value in date_range)
        if start > end:
            raise ValueError("Początek zakresu dat jest późniejszy niż koniec.")
        dates = pd.to_datetime(data["transport_date"], errors="coerce").dt.date
        mask &= dates.ge(start) & dates.le(end)

    mask &= pd.to_numeric(data["deviation_pct"], errors="coerce").ge(
        minimum_deviation
    )
    return data.loc[mask].copy()


def aggregate_warning_counts_by_carrier(data: pd.DataFrame) -> pd.DataFrame:
    required = (
        "carrier_name",
        "warning_level",
        "is_detected",
        "deviation_eur",
    )
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "Brak kolumn do agregacji przewoźników: " + ", ".join(missing_columns)
        )
    result_columns = (
        "carrier_name",
        "warning_count",
        "moderate_warning_count",
        "high_warning_count",
        "positive_deviation_eur",
    )
    if data.empty:
        return pd.DataFrame(columns=result_columns)

    summaries = []
    for carrier_name, group in data.groupby("carrier_name", dropna=False):
        deviations = pd.to_numeric(group["deviation_eur"], errors="coerce")
        summaries.append(
            {
                "carrier_name": carrier_name,
                "warning_count": int(group["is_detected"].sum()),
                "moderate_warning_count": int(
                    (group["warning_level"] == "Umiarkowane ostrzeżenie").sum()
                ),
                "high_warning_count": int(
                    (group["warning_level"] == "Wysokie ostrzeżenie").sum()
                ),
                "positive_deviation_eur": float(deviations.clip(lower=0).sum()),
            }
        )
    return pd.DataFrame(summaries, columns=result_columns).sort_values(
        "warning_count", ascending=False, ignore_index=True
    )
