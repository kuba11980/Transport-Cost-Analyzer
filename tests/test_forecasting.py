from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor

from src.transport_analyzer.ml.features import (
    FORBIDDEN_FEATURE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    prepare_features,
)
from src.transport_analyzer.ml.forecasting import (
    assess_prediction_coverage,
    calculate_metrics,
    chronological_split,
    load_model,
    load_or_train_model,
    prediction_interval,
    predict_cost,
    save_model,
    train_and_evaluate_model,
)


@pytest.fixture(scope="module")
def forecasting_data() -> pd.DataFrame:
    count = 120
    indexes = np.arange(count)
    distances = 120 + indexes * 13
    weights = 900 + (indexes % 9) * 250
    transport_types = np.where(indexes % 2 == 0, "FTL", "LTL")
    costs = 125 + distances * 0.63 + weights * 0.017
    anomalies = indexes % 20 == 0
    costs[anomalies] *= 1.55

    data = pd.DataFrame(
        {
            "order_id": [f"ORD-{index:05d}" for index in indexes],
            "transport_date": pd.date_range("2025-01-01", periods=count, freq="D"),
            "distance_km": distances.astype(float),
            "origin_country": np.where(indexes % 2 == 0, "Polska", "Niemcy"),
            "destination_country": np.where(indexes % 2 == 0, "Niemcy", "Polska"),
            "transport_type": transport_types,
            "vehicle_type": np.where(
                transport_types == "FTL", "Zestaw plandeka 24 t", "Bus do 3,5 t"
            ),
            "weight_kg": weights.astype(float),
            "transport_cost_eur": costs,
            "cost_per_km": costs / distances,
            "is_anomaly": anomalies,
        }
    )
    data.loc[5, "weight_kg"] = np.nan
    data.loc[7, "origin_country"] = None
    data.loc[115, "origin_country"] = "Szwecja"
    return data


@pytest.fixture(scope="module")
def evaluated_model(
    forecasting_data: pd.DataFrame,
) -> dict:
    return train_and_evaluate_model(forecasting_data)


def test_feature_preparation_extracts_date_and_excludes_leakage(
    forecasting_data: pd.DataFrame,
) -> None:
    features = prepare_features(forecasting_data.iloc[[1]])

    assert tuple(features.columns) == MODEL_FEATURE_COLUMNS
    assert features.iloc[0]["transport_month"] == 1
    assert features.iloc[0]["transport_year"] == 2025
    assert not set(FORBIDDEN_FEATURE_COLUMNS).intersection(features.columns)
    assert "carrier_id" not in features.columns


def test_feature_preparation_preserves_missing_values_for_pipeline_imputation(
    forecasting_data: pd.DataFrame,
) -> None:
    features = prepare_features(forecasting_data.iloc[[5]])

    assert pd.isna(features.iloc[0]["weight_kg"])


def test_temporal_split_keeps_test_anomalies_and_filters_training_only(
    forecasting_data: pd.DataFrame,
) -> None:
    split = chronological_split(forecasting_data)

    assert split.train_end_date < split.test_start_date
    assert split.training_anomalies_excluded > 0
    assert len(split.y_train) == (
        split.training_rows_before_anomaly_filter
        - split.training_anomalies_excluded
    )
    assert split.test_anomaly_count == int(
        forecasting_data.loc[
            pd.to_datetime(forecasting_data["transport_date"])
            >= split.test_start_date,
            "is_anomaly",
        ].sum()
    )
    assert len(split.y_test) >= int(len(forecasting_data) * 0.19)
    assert len(split.y_test) <= int(len(forecasting_data) * 0.21)


def test_temporal_split_rejects_missing_dates_and_invalid_split_size(
    forecasting_data: pd.DataFrame,
) -> None:
    invalid_dates = forecasting_data.copy()
    invalid_dates.loc[0, "transport_date"] = None
    with pytest.raises(ValueError, match="prawidłową datę"):
        chronological_split(invalid_dates)

    with pytest.raises(ValueError, match="train_fraction"):
        chronological_split(forecasting_data, train_fraction=1.0)


def test_model_training_and_evaluation_use_real_estimators(
    evaluated_model: dict,
) -> None:
    result = evaluated_model

    assert isinstance(
        result["model"].named_steps["regressor"], RandomForestRegressor
    )
    assert isinstance(
        result["baseline_model"].named_steps["regressor"], DummyRegressor
    )
    assert result["training_anomalies_excluded"] > 0
    assert result["test_anomaly_count"] > 0
    assert len(result["test_predictions"]) == result["test_rows"]
    assert (result["test_predictions"] > 0).all()
    assert set(result["metrics"]) == {"Random Forest", "Model bazowy"}
    assert set(result["metrics"]["Random Forest"]) == {
        "MAE",
        "RMSE",
        "R2",
        "MAPE_pct",
    }
    assert set(result["permutation_importance"]["cecha"]) == set(MODEL_FEATURE_COLUMNS)
    assert not set(FORBIDDEN_FEATURE_COLUMNS).intersection(
        result["model"].feature_names_in_
    )


def test_preprocessor_is_fitted_on_training_partition_only(
    forecasting_data: pd.DataFrame,
    evaluated_model: dict,
) -> None:
    split = chronological_split(forecasting_data)
    training_features = prepare_features(split.x_train)
    imputer = (
        evaluated_model["model"]
        .named_steps["preprocessor"]
        .named_transformers_["numeric"]
        .named_steps["imputer"]
    )

    assert imputer.statistics_[0] == pytest.approx(
        training_features["distance_km"].median()
    )
    assert training_features["distance_km"].max() < (
        prepare_features(split.x_test)["distance_km"].max()
    )


def test_metrics_are_calculated_from_supplied_predictions() -> None:
    metrics = calculate_metrics(
        np.array([100.0, 200.0, 300.0]),
        np.array([110.0, 190.0, 330.0]),
    )

    assert metrics["MAE"] == pytest.approx(50.0 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(1100.0 / 3))
    assert metrics["MAPE_pct"] == pytest.approx(
        (0.1 + 0.05 + 0.1) / 3 * 100
    )
    assert metrics["R2"] < 1


def test_prediction_and_empirical_interval_are_positive(
    forecasting_data: pd.DataFrame,
    evaluated_model: dict,
) -> None:
    order = forecasting_data.iloc[[1]].copy()
    prediction = predict_cost(evaluated_model, order)
    lower, upper = prediction_interval(evaluated_model, prediction)

    assert prediction.shape == (1,)
    assert prediction[0] > 0
    assert lower[0] >= 0
    assert upper[0] >= lower[0]
    with pytest.raises(ValueError, match="Brak zleceń"):
        predict_cost(evaluated_model, forecasting_data.iloc[0:0])


def test_coverage_accepts_represented_training_request_and_counts_similar_rows(
    forecasting_data: pd.DataFrame,
    evaluated_model: dict,
) -> None:
    request = forecasting_data.iloc[4].to_dict()
    coverage = assess_prediction_coverage(
        forecasting_data,
        evaluated_model,
        request,
        min_similar_observations=1,
    )

    assert coverage["out_of_range_features"] == ()
    assert coverage["unrepresented_categories"] == ()
    assert coverage["similar_observation_count"] >= 1
    assert not coverage["has_few_similar_observations"]


def test_coverage_distinguishes_numeric_date_and_category_extrapolation(
    forecasting_data: pd.DataFrame,
    evaluated_model: dict,
) -> None:
    request = forecasting_data.iloc[4].to_dict()
    request.update(
        distance_km=100_000,
        weight_kg=30_000,
        transport_date=pd.Timestamp("2035-01-01"),
        origin_country="Szwecja",
    )
    coverage = assess_prediction_coverage(
        forecasting_data,
        evaluated_model,
        request,
        min_similar_observations=5,
    )

    assert set(coverage["out_of_range_features"]) == {
        "distance_km",
        "weight_kg",
        "transport_date",
    }
    assert {"origin_country", "direction"}.issubset(
        coverage["unrepresented_categories"]
    )
    assert coverage["has_few_similar_observations"]
    assert coverage["similar_observation_count"] == 0


def test_coverage_rejects_stale_data_and_invalid_observation_threshold(
    forecasting_data: pd.DataFrame,
    evaluated_model: dict,
) -> None:
    with pytest.raises(ValueError, match="Minimalna liczba"):
        assess_prediction_coverage(
            forecasting_data,
            evaluated_model,
            forecasting_data.iloc[4].to_dict(),
            min_similar_observations=0,
        )

    modified = forecasting_data.copy()
    modified.loc[0, "distance_km"] += 1
    with pytest.raises(ValueError, match="nie są zgodne"):
        assess_prediction_coverage(
            modified,
            evaluated_model,
            forecasting_data.iloc[4].to_dict(),
        )


def test_model_round_trip_integrity_and_cached_loading(
    forecasting_data: pd.DataFrame,
    evaluated_model: dict,
    tmp_path,
) -> None:
    artifact_path = tmp_path / "forecast.joblib"
    save_model(evaluated_model, artifact_path)

    loaded = load_model(artifact_path)
    cached = load_or_train_model(forecasting_data, artifact_path)
    assert cached["loaded_from_disk"] is True
    np.testing.assert_allclose(
        predict_cost(loaded, forecasting_data.iloc[[1]]),
        predict_cost(evaluated_model, forecasting_data.iloc[[1]]),
    )

    with artifact_path.open("ab") as artifact_file:
        artifact_file.write(b"tampered")
    with pytest.raises(ValueError, match="Suma kontrolna"):
        load_model(artifact_path)


def test_empty_or_invalid_training_data_fails_explicitly(
    forecasting_data: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="pustym"):
        train_and_evaluate_model(forecasting_data.iloc[0:0])

    invalid_cost = forecasting_data.copy()
    invalid_cost.loc[0, "transport_cost_eur"] = 0
    with pytest.raises(ValueError, match="dodatnie"):
        chronological_split(invalid_cost)

    invalid_transport = forecasting_data.copy()
    invalid_transport.loc[0, "transport_type"] = "LTL"
    with pytest.raises(ValueError, match="nie odpowiada"):
        chronological_split(invalid_transport)

    invalid_distance = forecasting_data.iloc[[1]].copy()
    invalid_distance.loc[:, "distance_km"] = 0
    with pytest.raises(ValueError, match="wartości dodatnie"):
        prepare_features(invalid_distance)
