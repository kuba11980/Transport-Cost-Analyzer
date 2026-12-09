from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.transport_analyzer.ml.anomaly_detection import (
    DEFAULT_HIGH_THRESHOLD_PCT,
    DEFAULT_WARNING_THRESHOLD_PCT,
    aggregate_warning_counts_by_carrier,
    analyze_transport_costs,
    build_test_detection_results,
    confusion_matrix_frame,
    evaluate_detection,
    filter_detection_results,
)
from src.transport_analyzer.ml.forecasting import (
    chronological_split,
    dataset_fingerprint,
)


@pytest.fixture
def scored_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["ORD-1", "ORD-2", "ORD-3", "ORD-4"],
            "carrier_name": ["Przewoźnik A", "Przewoźnik A", "Przewoźnik B", "Przewoźnik B"],
            "origin_country": ["Polska"] * 4,
            "destination_country": ["Niemcy"] * 4,
            "transport_type": ["FTL"] * 4,
            "transport_date": pd.date_range("2026-01-01", periods=4, freq="D"),
            "distance_km": [500] * 4,
            "transport_cost_eur": [100.0, 100.0, 100.0, 100.0],
            "is_anomaly": [True, False, True, False],
        }
    )


@pytest.fixture
def small_training_data() -> pd.DataFrame:
    count = 20
    indexes = np.arange(count)
    transport_types = np.where(indexes % 2 == 0, "FTL", "LTL")
    costs = 200.0 + indexes * 5
    return pd.DataFrame(
        {
            "order_id": [f"ORD-{index:03d}" for index in indexes],
            "carrier_id": [f"CAR-{index % 2 + 1:03d}" for index in indexes],
            "carrier_name": np.where(indexes % 2 == 0, "Carrier A", "Carrier B"),
            "origin_country": np.where(indexes % 2 == 0, "Polska", "Niemcy"),
            "destination_country": np.where(indexes % 2 == 0, "Niemcy", "Polska"),
            "distance_km": 100 + indexes * 10,
            "transport_type": transport_types,
            "vehicle_type": np.where(
                transport_types == "FTL", "Zestaw plandeka 24 t", "Bus do 3,5 t"
            ),
            "weight_kg": np.where(transport_types == "FTL", 10_000, 900),
            "transport_date": pd.date_range("2026-01-01", periods=count, freq="D"),
            "transport_cost_eur": costs,
            "cost_per_km": costs / (100 + indexes * 10),
            "is_anomaly": indexes % 9 == 0,
        }
    )


def test_deviations_and_warning_boundaries(
    scored_rows: pd.DataFrame,
) -> None:
    scored_rows["transport_cost_eur"] = [115.0, 130.0, 99.0, 130.01]
    result = analyze_transport_costs(
        scored_rows,
        [100.0, 100.0, 100.0, 100.0],
    )

    assert result["deviation_eur"].tolist() == pytest.approx(
        [15.0, 30.0, -1.0, 30.01]
    )
    assert result["deviation_pct"].tolist() == pytest.approx(
        [15.0, 30.0, -1.0, 30.01]
    )
    assert result["warning_level"].tolist() == [
        "Brak ostrzeżenia",
        "Umiarkowane ostrzeżenie",
        "Brak ostrzeżenia",
        "Wysokie ostrzeżenie",
    ]
    assert result["is_detected"].tolist() == [False, True, False, True]


def test_custom_thresholds_are_validated_and_applied(
    scored_rows: pd.DataFrame,
) -> None:
    result = analyze_transport_costs(
        scored_rows,
        [100.0] * len(scored_rows),
        warning_threshold_pct=20,
        high_threshold_pct=40,
    )
    assert result.loc[0, "warning_level"] == "Brak ostrzeżenia"
    assert DEFAULT_WARNING_THRESHOLD_PCT == 15
    assert DEFAULT_HIGH_THRESHOLD_PCT == 30

    with pytest.raises(ValueError, match="musi być nieujemny"):
        analyze_transport_costs(
            scored_rows,
            [100.0] * len(scored_rows),
            warning_threshold_pct=30,
            high_threshold_pct=20,
        )


def test_zero_or_invalid_predictions_are_rejected(
    scored_rows: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="dodatnimi"):
        analyze_transport_costs(scored_rows, [100.0, 0.0, 100.0, 100.0])

    with pytest.raises(ValueError, match="dodatnimi"):
        analyze_transport_costs(scored_rows, [100.0, np.inf, 100.0, 100.0])


def test_classification_metrics_and_confusion_matrix(
    scored_rows: pd.DataFrame,
) -> None:
    scored_rows["transport_cost_eur"] = [125.0, 125.0, 100.0, 100.0]
    result = analyze_transport_costs(scored_rows, [100.0] * 4)
    metrics = evaluate_detection(result)

    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1_score"] == pytest.approx(0.5)
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_negatives"] == 1
    np.testing.assert_array_equal(
        metrics["confusion_matrix"],
        np.array([[1, 1], [1, 1]]),
    )
    assert confusion_matrix_frame(metrics).shape == (2, 2)


def test_empty_analysis_and_evaluation_are_safe() -> None:
    empty = pd.DataFrame(
        {
            "transport_cost_eur": pd.Series(dtype=float),
            "is_anomaly": pd.Series(dtype=bool),
        }
    )
    results = analyze_transport_costs(empty, np.array([]))
    metrics = evaluate_detection(results)

    assert results.empty
    assert metrics["precision"] == 0
    assert metrics["recall"] == 0
    assert metrics["f1_score"] == 0
    assert metrics["support"] == 0
    assert metrics["confusion_matrix"].tolist() == [[0, 0], [0, 0]]


def test_generator_label_does_not_change_detection_decision(
    scored_rows: pd.DataFrame,
) -> None:
    first = analyze_transport_costs(scored_rows, [80.0] * 4)
    relabelled = scored_rows.assign(is_anomaly=False)
    second = analyze_transport_costs(relabelled, [80.0] * 4)

    assert first["is_detected"].tolist() == second["is_detected"].tolist()
    assert first["deviation_pct"].tolist() == second["deviation_pct"].tolist()


def test_filters_are_combined_and_do_not_mutate_input(
    scored_rows: pd.DataFrame,
) -> None:
    scored_rows["transport_cost_eur"] = [120.0, 140.0, 100.0, 160.0]
    scored = analyze_transport_costs(scored_rows, [100.0] * 4)
    filtered = filter_detection_results(
        scored,
        date_range=(pd.Timestamp("2026-01-02").date(), pd.Timestamp("2026-01-04").date()),
        carrier_names=["Przewoźnik B"],
        destination_countries=["Niemcy"],
        transport_types=["FTL"],
        warning_levels=["Wysokie ostrzeżenie"],
        minimum_deviation_pct=30,
    )

    assert filtered["order_id"].tolist() == ["ORD-4"]
    assert len(scored) == 4
    negative_cutoff = filter_detection_results(scored, minimum_deviation_pct=-1)
    assert len(negative_cutoff) == 4
    with pytest.raises(ValueError, match="skończoną"):
        filter_detection_results(scored, minimum_deviation_pct=np.inf)


def test_carrier_warning_aggregation_counts_levels(
    scored_rows: pd.DataFrame,
) -> None:
    scored_rows["transport_cost_eur"] = [120.0, 140.0, 160.0, 100.0]
    scored = analyze_transport_costs(scored_rows, [100.0] * 4)
    ranking = aggregate_warning_counts_by_carrier(scored)

    assert ranking.iloc[0]["carrier_name"] == "Przewoźnik A"
    assert ranking.iloc[0]["warning_count"] == 2
    assert ranking.iloc[1]["high_warning_count"] == 1
    assert ranking["positive_deviation_eur"].sum() == pytest.approx(120.0)


def test_only_independent_chronological_test_rows_are_scored(
    small_training_data: pd.DataFrame,
) -> None:
    split = chronological_split(small_training_data)
    ordered = small_training_data.sort_values(
        "transport_date", kind="mergesort"
    ).reset_index(drop=True)
    test_orders = ordered.loc[
        ordered["transport_date"] >= split.test_start_date
    ].reset_index(drop=True)
    expected_predictions = test_orders["transport_cost_eur"].to_numpy() * 0.8
    forecasting_result = {
        "data_fingerprint": dataset_fingerprint(small_training_data),
        "test_start_date": split.test_start_date.isoformat(),
        "test_rows": len(test_orders),
        "test_dates": test_orders["transport_date"].astype(str).to_numpy(),
        "test_actual": test_orders["transport_cost_eur"].to_numpy(),
        "test_predictions": expected_predictions,
    }

    result = build_test_detection_results(small_training_data, forecasting_result)

    assert len(result) == len(split.y_test)
    assert result["transport_date"].min() == split.test_start_date
    assert result["is_anomaly"].sum() == split.test_anomaly_count
    assert result["is_detected"].all()

    mismatched_result = dict(forecasting_result, data_fingerprint="stale")
    with pytest.raises(ValueError, match="nie są zgodne"):
        build_test_detection_results(small_training_data, mismatched_result)
