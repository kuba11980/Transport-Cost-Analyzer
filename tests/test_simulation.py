from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.transport_analyzer.ml.forecasting import (
    chronological_split,
    dataset_fingerprint,
)
from src.transport_analyzer.services.simulation import (
    compare_offer,
    get_carrier_reference_cost,
    simulate_transport,
    validate_simulation_input,
)


class ConstantForecastModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.value, dtype=float)


@pytest.fixture
def simulation_input() -> dict:
    return {
        "origin_country": "Polska",
        "origin_city": "Warszawa",
        "destination_country": "Niemcy",
        "destination_city": "Berlin",
        "distance_km": 360,
        "transport_type": "FTL",
        "vehicle_type": "Zestaw plandeka 24 t",
        "weight_kg": 10_000,
        "transport_date": pd.Timestamp("2025-01-31"),
    }


@pytest.fixture
def simulation_orders() -> pd.DataFrame:
    rows = []
    carrier_prices = {
        "CAR-001": ("Przewoźnik A", 300.0),
        "CAR-002": ("Przewoźnik B", 350.0),
        "CAR-003": ("Przewoźnik C", 400.0),
    }
    for index in range(30):
        carrier_id = f"CAR-{index % 3 + 1:03d}"
        carrier_name, base_cost = carrier_prices[carrier_id]
        distance = 350
        cost = base_cost + (index // 3) * 2
        rows.append(
            {
                "order_id": f"ORD-{index:04d}",
                "carrier_id": carrier_id,
                "carrier_name": carrier_name,
                "origin_country": "Polska",
                "origin_city": "Warszawa",
                "destination_country": "Niemcy",
                "destination_city": "Berlin",
                "distance_km": distance,
                "transport_type": "FTL",
                "vehicle_type": "Zestaw plandeka 24 t",
                "weight_kg": 10_000,
                "transport_date": pd.Timestamp("2025-01-01")
                + pd.Timedelta(days=index),
                "transport_cost_eur": cost,
                "cost_per_km": cost / distance,
                "is_anomaly": index % 10 == 0,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def forecasting_result(simulation_orders: pd.DataFrame) -> dict:
    split = chronological_split(simulation_orders)
    return {
        "model": ConstantForecastModel(350.0),
        "data_fingerprint": dataset_fingerprint(simulation_orders),
        "test_start_date": split.test_start_date.isoformat(),
        "test_rows": len(split.y_test),
        "test_dates": split.test_dates.astype(str).to_numpy(),
        "test_actual": split.y_test.to_numpy(),
        "test_predictions": np.full(len(split.y_test), 350.0),
        "residual_lower_quantile": -35.0,
        "residual_upper_quantile": 45.0,
    }


def test_input_validation_accepts_valid_request_and_rejects_missing_fields(
    simulation_input: dict,
) -> None:
    validated = validate_simulation_input(simulation_input)
    assert validated["distance_km"] == 360
    assert validated["weight_kg"] == 10_000
    assert validated["transport_date"] == pd.Timestamp("2025-01-31")

    incomplete = {**simulation_input, "origin_city": ""}
    with pytest.raises(ValueError, match="Uzupełnij wymagane pola"):
        validate_simulation_input(incomplete)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("distance_km", 0, "Odległość musi być dodatnia"),
        ("weight_kg", -1, "Masa ładunku musi być dodatnia"),
        ("vehicle_type", "Bus do 3,5 t", "nie odpowiada"),
        ("weight_kg", 25_000, "musi mieścić się"),
        ("origin_city", "Berlin", "nie odpowiada wybranemu krajowi"),
        ("transport_date", "nie-data", "nieprawidłową datę"),
    ],
)
def test_invalid_simulation_inputs_are_rejected(
    simulation_input: dict,
    field: str,
    value: object,
    message: str,
) -> None:
    invalid_input = {**simulation_input, field: value}
    with pytest.raises(ValueError, match=message):
        validate_simulation_input(invalid_input)


def test_prediction_cost_per_km_interval_and_historical_ranking(
    simulation_orders: pd.DataFrame,
    forecasting_result: dict,
    simulation_input: dict,
) -> None:
    result = simulate_transport(
        simulation_orders,
        forecasting_result,
        simulation_input,
    )

    assert result["predicted_cost_eur"] == 350
    assert result["predicted_cost_per_km_eur"] == pytest.approx(350 / 360)
    assert result["interval_lower_eur"] == 315
    assert result["interval_upper_eur"] == 395
    assert result["coverage"]["is_sufficient"]
    assert result["coverage"]["similar_order_count"] == 21
    assert result["coverage"]["similar_carrier_count"] == 3
    assert len(result["carrier_ranking"]) == 3
    assert result["carrier_ranking"]["comparable_order_count"].min() >= 3
    assert result["carrier_ranking"]["rank_position"].is_monotonic_increasing


def test_unknown_historical_direction_returns_no_artificial_ranking(
    simulation_orders: pd.DataFrame,
    forecasting_result: dict,
    simulation_input: dict,
) -> None:
    unfamiliar_route = {
        **simulation_input,
        "origin_country": "Włochy",
        "origin_city": "Rzym",
        "destination_country": "Szwecja",
        "destination_city": "Sztokholm",
    }
    result = simulate_transport(
        simulation_orders,
        forecasting_result,
        unfamiliar_route,
    )

    assert result["predicted_cost_eur"] == 350
    assert result["coverage"]["similar_order_count"] == 0
    assert result["carrier_ranking"].empty
    assert result["coverage"]["message"] == (
        "Prognoza opiera się na ograniczonej liczbie podobnych transportów."
    )
    assert get_carrier_reference_cost(result, "CAR-001") is None


def test_insufficient_carrier_history_suppresses_simulation_ranking(
    simulation_orders: pd.DataFrame,
    forecasting_result: dict,
    simulation_input: dict,
) -> None:
    result = simulate_transport(
        simulation_orders,
        forecasting_result,
        simulation_input,
        min_orders_per_carrier=100,
    )

    assert result["coverage"]["is_sufficient"]
    assert result["coverage"]["similar_order_count"] == 21
    assert result["coverage"]["qualified_carrier_count"] == 0
    assert result["carrier_ranking"].empty
    assert "w 1 grupie" in result["coverage"]["message"]


def test_simulation_exposes_training_range_and_similarity_diagnostics(
    simulation_orders: pd.DataFrame,
    forecasting_result: dict,
    simulation_input: dict,
) -> None:
    result = simulate_transport(
        simulation_orders,
        forecasting_result,
        simulation_input,
        min_similar_observations=22,
    )
    coverage = result["prediction_coverage"]

    assert coverage["out_of_range_features"] == ("distance_km", "transport_date")
    assert coverage["similar_observation_count"] == 21
    assert coverage["has_few_similar_observations"]
    assert result["coverage"]["comparison_group_count"] == 1


def test_carrier_estimates_exclude_the_regression_test_partition(
    simulation_orders: pd.DataFrame,
    forecasting_result: dict,
    simulation_input: dict,
) -> None:
    baseline = simulate_transport(
        simulation_orders,
        forecasting_result,
        simulation_input,
    )["carrier_ranking"]

    modified = simulation_orders.copy()
    test_start = pd.Timestamp(forecasting_result["test_start_date"])
    test_mask = pd.to_datetime(modified["transport_date"]) >= test_start
    modified.loc[test_mask, "transport_cost_eur"] *= 100
    modified.loc[test_mask, "cost_per_km"] = (
        modified.loc[test_mask, "transport_cost_eur"]
        / modified.loc[test_mask, "distance_km"]
    )
    changed_forecast = {
        **forecasting_result,
        "data_fingerprint": dataset_fingerprint(modified),
    }
    changed_ranking = simulate_transport(
        modified,
        changed_forecast,
        simulation_input,
    )["carrier_ranking"]

    pd.testing.assert_frame_equal(
        baseline.reset_index(drop=True),
        changed_ranking.reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_offer_comparison_uses_warning_module_and_savings_reference() -> None:
    competitive = compare_offer(
        offered_cost_eur=280,
        predicted_cost_eur=350,
        carrier_reference_cost_eur=300,
    )
    near_forecast = compare_offer(
        offered_cost_eur=340,
        predicted_cost_eur=350,
        carrier_reference_cost_eur=300,
    )
    review = compare_offer(
        offered_cost_eur=500,
        predicted_cost_eur=350,
        carrier_reference_cost_eur=300,
    )
    no_reference = compare_offer(
        offered_cost_eur=360,
        predicted_cost_eur=350,
    )

    assert competitive["recommendation"] == "Oferta konkurencyjna"
    assert competitive["potential_savings_eur"] == 0
    assert near_forecast["recommendation"] == "Oferta zbliżona do prognozy"
    assert near_forecast["difference_from_ai_eur"] == -10
    assert near_forecast["potential_savings_eur"] == 40
    assert review["recommendation"] == "Oferta wymagająca weryfikacji"
    assert review["warning_level"] == "Wysokie ostrzeżenie"
    assert no_reference["recommendation"] == "Brak wystarczających danych"
    assert no_reference["potential_savings_eur"] is None

    with pytest.raises(ValueError, match="muszą być dodatnie"):
        compare_offer(0, 350, 300)


def test_simulation_rejects_model_artifact_for_different_data(
    simulation_orders: pd.DataFrame,
    forecasting_result: dict,
    simulation_input: dict,
) -> None:
    changed_orders = simulation_orders.copy()
    changed_orders.loc[0, "weight_kg"] += 1

    with pytest.raises(ValueError, match="nie są zgodne"):
        simulate_transport(changed_orders, forecasting_result, simulation_input)
