from __future__ import annotations

import pandas as pd
import pytest

from src.transport_analyzer.analytics.aggregations import (
    aggregate_cost_by_carrier,
    aggregate_cost_by_destination,
    aggregate_monthly_transport,
    aggregate_transport_mix,
    aggregate_weighted_cost_per_km_by_route,
)
from src.transport_analyzer.analytics.filters import filter_transport_data
from src.transport_analyzer.analytics.kpi import calculate_kpis
from src.transport_analyzer.data.schemas import REQUIRED_COLUMNS


@pytest.fixture
def sample_orders() -> pd.DataFrame:
    rows = [
        {
            "order_id": "ORD-00001",
            "transport_date": pd.Timestamp("2025-01-15"),
            "carrier_id": "CAR-001",
            "carrier_name": "Fikcyjny Przewoźnik 01",
            "origin_country": "Polska",
            "origin_city": "Warszawa",
            "destination_country": "Niemcy",
            "destination_city": "Berlin",
            "distance_km": 100,
            "transport_type": "FTL",
            "vehicle_type": "Zestaw plandeka 24 t",
            "weight_kg": 10_000,
            "transport_cost_eur": 100.0,
            "cost_per_km": 1.0,
            "is_anomaly": False,
        },
        {
            "order_id": "ORD-00002",
            "transport_date": pd.Timestamp("2025-02-15"),
            "carrier_id": "CAR-001",
            "carrier_name": "Fikcyjny Przewoźnik 01",
            "origin_country": "Polska",
            "origin_city": "Kraków",
            "destination_country": "Francja",
            "destination_city": "Paryż",
            "distance_km": 300,
            "transport_type": "LTL",
            "vehicle_type": "Bus do 3,5 t",
            "weight_kg": 1_000,
            "transport_cost_eur": 900.0,
            "cost_per_km": 3.0,
            "is_anomaly": True,
        },
        {
            "order_id": "ORD-00003",
            "transport_date": pd.Timestamp("2025-03-15"),
            "carrier_id": "CAR-002",
            "carrier_name": "Fikcyjny Przewoźnik 02",
            "origin_country": "Niemcy",
            "origin_city": "Berlin",
            "destination_country": "Polska",
            "destination_city": "Warszawa",
            "distance_km": 300,
            "transport_type": "FTL",
            "vehicle_type": "Zestaw plandeka 24 t",
            "weight_kg": 15_000,
            "transport_cost_eur": 600.0,
            "cost_per_km": 2.0,
            "is_anomaly": False,
        },
    ]
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def test_kpis_use_weighted_cost_per_kilometer(sample_orders: pd.DataFrame) -> None:
    kpis = calculate_kpis(sample_orders)

    assert kpis["transport_count"] == 3
    assert kpis["total_cost_eur"] == 1_600.0
    assert kpis["average_cost_eur"] == pytest.approx(1_600 / 3)
    assert kpis["average_cost_per_km_eur"] == pytest.approx(1_600 / 700)
    assert kpis["average_cost_per_km_eur"] != pytest.approx(2.0)
    assert kpis["carrier_count"] == 2
    assert kpis["anomaly_count"] == 1


def test_empty_data_returns_zero_counts_and_unavailable_averages(
    sample_orders: pd.DataFrame,
) -> None:
    empty_orders = sample_orders.iloc[0:0]
    kpis = calculate_kpis(empty_orders)

    assert kpis == {
        "transport_count": 0,
        "total_cost_eur": 0.0,
        "average_cost_eur": None,
        "average_cost_per_km_eur": None,
        "carrier_count": 0,
        "anomaly_count": 0,
    }
    assert aggregate_monthly_transport(empty_orders).empty
    assert aggregate_cost_by_destination(empty_orders).empty
    assert aggregate_transport_mix(empty_orders).empty
    assert aggregate_cost_by_carrier(empty_orders).empty
    assert aggregate_weighted_cost_per_km_by_route(empty_orders).empty


def test_all_filters_are_applied_together(sample_orders: pd.DataFrame) -> None:
    filtered = filter_transport_data(
        sample_orders,
        date_range=(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-28")),
        origin_countries=["Polska"],
        destination_countries=["Niemcy"],
        carrier_ids=["CAR-001"],
        transport_types=["FTL"],
    )

    assert filtered["order_id"].tolist() == ["ORD-00001"]


def test_empty_selection_returns_empty_dataframe(
    sample_orders: pd.DataFrame,
) -> None:
    filtered = filter_transport_data(sample_orders, carrier_ids=[])

    assert filtered.empty
    assert tuple(filtered.columns) == REQUIRED_COLUMNS


def test_vehicle_and_distance_filters_and_invalid_distance_range(
    sample_orders: pd.DataFrame,
) -> None:
    filtered = filter_transport_data(
        sample_orders,
        vehicle_types=["Bus do 3,5 t"],
        distance_range_km=(100, 300),
    )

    assert filtered["order_id"].tolist() == ["ORD-00002"]
    with pytest.raises(ValueError, match="nieujemnymi"):
        filter_transport_data(sample_orders, distance_range_km=(-1, 200))


def test_invalid_date_range_is_reported(sample_orders: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="późniejsza"):
        filter_transport_data(
            sample_orders,
            date_range=(pd.Timestamp("2025-03-01"), pd.Timestamp("2025-01-01")),
        )


def test_destination_mix_carrier_and_month_aggregations(
    sample_orders: pd.DataFrame,
) -> None:
    monthly = aggregate_monthly_transport(sample_orders)
    destinations = aggregate_cost_by_destination(sample_orders)
    mix = aggregate_transport_mix(sample_orders)
    carriers = aggregate_cost_by_carrier(sample_orders)

    assert monthly["transport_count"].tolist() == [1, 1, 1]
    assert monthly["total_cost_eur"].tolist() == [100.0, 900.0, 600.0]
    destination_costs = destinations.set_index("destination_country")[
        "total_cost_eur"
    ]
    assert destination_costs.to_dict() == {"Francja": 900.0, "Niemcy": 100.0, "Polska": 600.0}
    transport_counts = mix.set_index("transport_type")["transport_count"]
    assert transport_counts.to_dict() == {"FTL": 2, "LTL": 1}
    carrier_costs = carriers.set_index("carrier_id")["total_cost_eur"]
    assert carrier_costs.to_dict() == {"CAR-001": 1_000.0, "CAR-002": 600.0}


def test_route_cost_per_kilometer_is_weighted_and_split_by_transport_type(
    sample_orders: pd.DataFrame,
) -> None:
    data = sample_orders.copy()
    data.loc[2, "origin_country"] = "Polska"
    data.loc[2, "origin_city"] = "Kraków"
    data.loc[2, "destination_country"] = "Niemcy"
    data.loc[2, "destination_city"] = "Berlin"

    route_costs = aggregate_weighted_cost_per_km_by_route(data)
    ftl_route = route_costs.loc[
        (route_costs["route"] == "Polska -> Niemcy")
        & (route_costs["transport_type"] == "FTL")
    ].iloc[0]

    assert ftl_route["transport_count"] == 2
    assert ftl_route["weighted_cost_per_km_eur"] == pytest.approx(700 / 400)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("distance_km", 0, "dodatnie"),
        ("transport_cost_eur", float("nan"), "braki"),
    ],
)
def test_invalid_or_missing_data_is_reported(
    sample_orders: pd.DataFrame,
    column: str,
    value: float,
    message: str,
) -> None:
    invalid_data = sample_orders.copy()
    invalid_data.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        calculate_kpis(invalid_data)
