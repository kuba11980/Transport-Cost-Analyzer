from __future__ import annotations

import pandas as pd
import pytest

from src.transport_analyzer.analytics.cost_analysis import (
    aggregate_cost_by_country,
    aggregate_cost_by_distance_band,
    aggregate_cost_by_route,
    aggregate_cost_by_transport_type,
    aggregate_total_cost_by_direction,
    compare_selected_periods,
)
from src.transport_analyzer.analytics.filters import filter_transport_data
from src.transport_analyzer.analytics.kpi import calculate_kpis
from src.transport_analyzer.data.schemas import REQUIRED_COLUMNS


@pytest.fixture
def cost_orders() -> pd.DataFrame:
    rows = []
    values = (
        ("ORD-1", "2025-01-01", "Polska", "Niemcy", 100, "FTL", 100.0),
        ("ORD-2", "2025-01-02", "Niemcy", "Polska", 200, "LTL", 200.0),
        ("ORD-3", "2025-01-03", "Polska", "Niemcy", 300, "FTL", 900.0),
        ("ORD-4", "2025-01-04", "Polska", "Niemcy", 400, "LTL", 800.0),
    )
    for index, (order_id, date, origin, destination, distance, kind, cost) in enumerate(values):
        vehicle = (
            "Zestaw plandeka 24 t"
            if kind == "FTL"
            else "Bus do 3,5 t"
        )
        rows.append(
            {
                "order_id": order_id,
                "transport_date": pd.Timestamp(date),
                "carrier_id": f"CAR-{index % 2 + 1}",
                "carrier_name": f"Przewoźnik {index % 2 + 1}",
                "origin_country": origin,
                "origin_city": "Warszawa" if origin == "Polska" else "Berlin",
                "destination_country": destination,
                "destination_city": "Berlin" if destination == "Niemcy" else "Warszawa",
                "distance_km": distance,
                "transport_type": kind,
                "vehicle_type": vehicle,
                "weight_kg": 10_000 if kind == "FTL" else 1_000,
                "transport_cost_eur": cost,
                "cost_per_km": cost / distance,
                "is_anomaly": False,
            }
        )
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def test_cost_aggregations_separate_direction_total_from_unit_rate(
    cost_orders: pd.DataFrame,
) -> None:
    route_rates = aggregate_cost_by_route(cost_orders)
    direction_totals = aggregate_total_cost_by_direction(cost_orders)

    expensive_rate = route_rates.loc[
        route_rates["weighted_cost_per_km_eur"].idxmax()
    ]
    highest_total = direction_totals.iloc[0]
    assert expensive_rate["weighted_cost_per_km_eur"] == pytest.approx(2.5)
    assert highest_total["route"] == "Polska -> Niemcy"
    assert highest_total["route_total_cost_eur"] == pytest.approx(1_800.0)
    assert highest_total["route_total_cost_eur"] != expensive_rate[
        "total_cost_eur"
    ]


def test_filter_and_cost_mix_respect_combined_parameters(
    cost_orders: pd.DataFrame,
) -> None:
    filtered = filter_transport_data(
        cost_orders,
        date_range=(pd.Timestamp("2025-01-03"), pd.Timestamp("2025-01-04")),
        origin_countries=["Polska"],
        destination_countries=["Niemcy"],
        transport_types=["FTL", "LTL"],
        vehicle_types=["Zestaw plandeka 24 t", "Bus do 3,5 t"],
        distance_range_km=(250, 500),
    )
    kpis = calculate_kpis(filtered)
    by_type = aggregate_cost_by_transport_type(filtered).set_index("transport_type")

    assert filtered["order_id"].tolist() == ["ORD-3", "ORD-4"]
    assert kpis["total_cost_eur"] == pytest.approx(1_700.0)
    assert kpis["average_cost_per_km_eur"] == pytest.approx(1_700 / 700)
    assert by_type.loc["FTL", "cost_share"] == pytest.approx(900 / 1_700)
    assert by_type.loc["LTL", "cost_share"] == pytest.approx(800 / 1_700)


def test_country_and_distance_aggregations_handle_data_and_empty_frames(
    cost_orders: pd.DataFrame,
) -> None:
    origins = aggregate_cost_by_country(cost_orders, "origin_country")
    distance_bands = aggregate_cost_by_distance_band(cost_orders)
    empty = cost_orders.iloc[0:0]

    assert origins.iloc[0]["origin_country"] == "Polska"
    assert int(distance_bands["transport_count"].sum()) == len(cost_orders)
    assert aggregate_cost_by_country(empty, "origin_country").empty
    assert aggregate_cost_by_distance_band(empty).empty
    with pytest.raises(ValueError, match="origin_country lub destination_country"):
        aggregate_cost_by_country(cost_orders, "carrier_name")


def test_period_comparison_uses_equal_previous_period_and_shared_filters(
    cost_orders: pd.DataFrame,
) -> None:
    result = compare_selected_periods(
        cost_orders,
        date_range=(pd.Timestamp("2025-01-03"), pd.Timestamp("2025-01-04")),
        filters={
            "origin_countries": ["Polska"],
            "destination_countries": ["Niemcy"],
        },
    )

    assert result["current"]["transport_count"] == 2
    assert result["current"]["total_cost_eur"] == pytest.approx(1_700.0)
    assert result["previous"]["transport_count"] == 1
    assert result["previous"]["total_cost_eur"] == pytest.approx(100.0)
    assert result["previous_range"] == (
        pd.Timestamp("2025-01-01").date(),
        pd.Timestamp("2025-01-02").date(),
    )
    assert result["total_cost_change_pct"] == pytest.approx(1_600.0)


def test_period_comparison_reports_no_percentage_for_zero_baseline(
    cost_orders: pd.DataFrame,
) -> None:
    result = compare_selected_periods(
        cost_orders,
        date_range=(pd.Timestamp("2025-02-01"), pd.Timestamp("2025-02-02")),
    )

    assert result["current"]["transport_count"] == 0
    assert result["total_cost_change_pct"] is None
