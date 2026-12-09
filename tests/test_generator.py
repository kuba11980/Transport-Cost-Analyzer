import numpy as np
import pandas as pd
import pytest

from src.transport_analyzer.data.generator import generate_transport_orders
from src.transport_analyzer.data.schemas import (
    ANOMALY_COUNT,
    CARRIER_NAMES,
    COUNTRY_CITIES,
    DEFAULT_RECORD_COUNT,
    REQUIRED_COLUMNS,
    VEHICLE_SPECIFICATIONS,
    validate_transport_data,
)


@pytest.fixture(scope="module")
def orders() -> pd.DataFrame:
    return generate_transport_orders()


def test_generates_expected_order_and_carrier_counts(orders: pd.DataFrame) -> None:
    assert len(orders) == DEFAULT_RECORD_COUNT == 5_000
    assert orders["carrier_id"].nunique() == len(CARRIER_NAMES) == 15
    assert orders["carrier_name"].nunique() == 15


def test_generates_required_columns_and_valid_values(orders: pd.DataFrame) -> None:
    assert tuple(orders.columns) == REQUIRED_COLUMNS
    assert orders["order_id"].is_unique
    assert (orders["distance_km"] > 0).all()
    assert (orders["weight_kg"] > 0).all()
    assert (orders["transport_cost_eur"] > 0).all()
    assert orders["transport_type"].isin(("FTL", "LTL")).all()
    assert orders["transport_date"].between("2025-01-01", "2026-12-31").all()
    assert set(orders["transport_type"]) == {"FTL", "LTL"}
    assert set(orders["origin_country"]) | set(orders["destination_country"]) == set(
        COUNTRY_CITIES
    )
    assert (orders["origin_country"] == orders["destination_country"]).any()
    assert (orders["origin_country"] != orders["destination_country"]).any()
    assert orders["distance_km"].corr(orders["transport_cost_eur"]) > 0.3


def test_anomalies_are_flagged_and_have_controlled_rate(
    orders: pd.DataFrame,
) -> None:
    assert orders["is_anomaly"].dtype == bool
    assert int(orders["is_anomaly"].sum()) == ANOMALY_COUNT


def test_generation_is_reproducible() -> None:
    assert generate_transport_orders().equals(generate_transport_orders())


def test_cities_match_countries_and_vehicle_payloads(orders: pd.DataFrame) -> None:
    for row in orders.itertuples(index=False):
        assert row.origin_city in COUNTRY_CITIES[row.origin_country]
        assert row.destination_city in COUNTRY_CITIES[row.destination_country]
        expected_type, capacity_kg, minimum_weight_kg = VEHICLE_SPECIFICATIONS[
            row.vehicle_type
        ]
        assert row.transport_type == expected_type
        assert minimum_weight_kg <= row.weight_kg <= capacity_kg


def test_cost_per_kilometer_matches_cost_and_distance(
    orders: pd.DataFrame,
) -> None:
    expected = orders["transport_cost_eur"] / orders["distance_km"]
    assert np.allclose(orders["cost_per_km"], expected, atol=0.000051, rtol=0)


def test_schema_validation_rejects_duplicate_order_ids(
    orders: pd.DataFrame,
) -> None:
    invalid_orders = orders.copy()
    invalid_orders.loc[1, "order_id"] = invalid_orders.loc[0, "order_id"]

    with pytest.raises(ValueError, match="zduplikowane"):
        validate_transport_data(invalid_orders)
