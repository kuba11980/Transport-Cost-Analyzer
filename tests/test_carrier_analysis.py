from __future__ import annotations

import pandas as pd
import pytest

from src.transport_analyzer.analytics.carrier_analysis import (
    analyze_rate_deviations,
    calculate_comparable_statistics,
    create_comparison_groups,
    estimate_potential_savings,
    rank_carriers,
)
from src.transport_analyzer.data.schemas import REQUIRED_COLUMNS


@pytest.fixture
def comparison_data() -> pd.DataFrame:
    rows = []
    carrier_prices = {
        "CAR-001": (120, 130, 140),
        "CAR-002": (100, 110, 120),
        "CAR-003": (140, 150, 160),
    }
    carriers = {
        "CAR-001": "Fikcyjny Przewoźnik 01",
        "CAR-002": "Fikcyjny Przewoźnik 02",
        "CAR-003": "Fikcyjny Przewoźnik 03",
    }

    for route_index, (destination_country, destination_city) in enumerate(
        (("Niemcy", "Berlin"), ("Francja", "Paryż"))
    ):
        for carrier_id, prices in carrier_prices.items():
            for observation, base_cost in enumerate(prices):
                distance = (
                    (100, 110, 120)[observation]
                    if route_index == 0
                    else (300, 310, 320)[observation]
                )
                cost = float(base_cost * (route_index + 1))
                rows.append(
                    {
                        "order_id": f"ORD-{len(rows) + 1:05d}",
                        "transport_date": pd.Timestamp(
                            2025, observation + 1, 15
                        ),
                        "carrier_id": carrier_id,
                        "carrier_name": carriers[carrier_id],
                        "origin_country": "Polska",
                        "origin_city": "Warszawa",
                        "destination_country": destination_country,
                        "destination_city": destination_city,
                        "distance_km": distance,
                        "transport_type": "FTL",
                        "vehicle_type": "Zestaw plandeka 24 t",
                        "weight_kg": 10_000,
                        "transport_cost_eur": cost,
                        "cost_per_km": round(cost / distance, 4),
                        "is_anomaly": (
                            route_index == 1
                            and carrier_id == "CAR-003"
                            and observation == 2
                        ),
                    }
                )

    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def test_comparison_groups_match_direction_service_distance_load_and_year(
    comparison_data: pd.DataFrame,
) -> None:
    groups = create_comparison_groups(comparison_data)

    assert groups["is_comparable"].all()
    assert groups["comparison_group"].nunique() == 2
    assert set(groups["distance_band"]) == {"0-249 km", "250-499 km"}
    assert set(groups["load_utilization_band"]) == {"do 50% ładowności"}
    assert set(groups["period_year"]) == {2025}
    assert groups.groupby("comparison_group")["carrier_id"].nunique().eq(3).all()


def test_synthetic_anomalies_can_be_excluded_or_included(
    comparison_data: pd.DataFrame,
) -> None:
    excluded = create_comparison_groups(comparison_data)
    included = create_comparison_groups(comparison_data, include_anomalies=True)

    assert len(excluded) == len(comparison_data) - 1
    assert len(included) == len(comparison_data)
    assert not excluded["is_anomaly"].any()
    assert included["is_anomaly"].sum() == 1


def test_comparable_statistics_calculate_medians_weighted_rate_and_deviations(
    comparison_data: pd.DataFrame,
) -> None:
    groups = create_comparison_groups(comparison_data)
    statistics = calculate_comparable_statistics(groups)
    row = statistics.loc[
        (statistics["carrier_id"] == "CAR-002")
        & (statistics["destination_country"] == "Niemcy")
    ].iloc[0]

    assert row["median_cost_eur"] == 110.0
    assert row["average_cost_eur"] == pytest.approx(110.0)
    assert row["minimum_cost_eur"] == 100.0
    assert row["maximum_cost_eur"] == 120.0
    assert row["weighted_cost_per_km_eur"] == pytest.approx(1.0)
    assert row["reference_median_cost_eur"] == 140.0
    assert row["median_deviation_pct"] == pytest.approx(-21.428571)
    assert row["weighted_cost_per_km_deviation_pct"] < 0
    assert row["observation_count"] == 3


def test_ranking_only_assigns_positions_to_supported_carriers(
    comparison_data: pd.DataFrame,
) -> None:
    groups = create_comparison_groups(comparison_data)
    statistics = calculate_comparable_statistics(groups)
    ranking = rank_carriers(groups, statistics)

    assert ranking.loc[0, "carrier_id"] == "CAR-002"
    assert ranking.loc[0, "rank_position"] == 1
    assert ranking["is_reliable"].all()
    assert ranking["comparable_group_count"].eq(2).all()


def test_rate_deviation_analysis_orders_cheaper_carriers_first(
    comparison_data: pd.DataFrame,
) -> None:
    statistics = calculate_comparable_statistics(
        create_comparison_groups(comparison_data)
    )
    deviations = analyze_rate_deviations(statistics)

    assert deviations.iloc[0]["weighted_cost_per_km_deviation_pct"] < 0
    assert deviations.iloc[-1]["weighted_cost_per_km_deviation_pct"] > 0


def test_savings_are_estimated_only_for_comparable_orders(
    comparison_data: pd.DataFrame,
) -> None:
    groups = create_comparison_groups(comparison_data)
    savings = estimate_potential_savings(groups)
    carrier_savings = savings.loc[savings["carrier_id"] == "CAR-003"]
    first_group_saving = carrier_savings.loc[
        carrier_savings["destination_country"] == "Niemcy"
    ].iloc[0]
    assert len(savings) == int(groups["is_comparable"].sum())
    assert first_group_saving["reference_cost_eur"] == 120.0
    assert first_group_saving["potential_savings_eur"] == 20.0
    assert carrier_savings["potential_savings_eur"].sum() > 0
    assert first_group_saving["potential_savings_pct"] == pytest.approx(
        first_group_saving["potential_savings_eur"]
        / first_group_saving["transport_cost_eur"]
        * 100
    )


def test_small_groups_do_not_produce_reliable_ranks_or_savings(
    comparison_data: pd.DataFrame,
) -> None:
    groups = create_comparison_groups(comparison_data.iloc[:4])
    statistics = calculate_comparable_statistics(groups)
    ranking = rank_carriers(groups, statistics)
    savings = estimate_potential_savings(groups)

    assert not groups["is_comparable"].any()
    assert statistics.empty
    assert not ranking["is_reliable"].any()
    assert ranking["rank_position"].isna().all()
    assert savings.empty


def test_configured_group_and_carrier_thresholds_are_applied(
    comparison_data: pd.DataFrame,
) -> None:
    groups = create_comparison_groups(
        comparison_data,
        min_group_observations=10,
        min_group_carriers=3,
    )
    statistics = calculate_comparable_statistics(groups)
    ranking = rank_carriers(
        groups,
        statistics,
        min_orders_per_carrier=100,
        min_comparable_groups=1,
    )

    assert not groups["is_comparable"].any()
    assert statistics.empty
    assert not ranking["is_reliable"].any()
    assert ranking["rank_position"].isna().all()


def test_empty_data_is_handled_without_calculating_rates(
    comparison_data: pd.DataFrame,
) -> None:
    groups = create_comparison_groups(comparison_data.iloc[0:0])
    statistics = calculate_comparable_statistics(groups)

    assert groups.empty
    assert statistics.empty
    assert rank_carriers(groups, statistics).empty
    assert estimate_potential_savings(groups).empty


def test_carrier_filtering_and_distance_range_are_combined(
    comparison_data: pd.DataFrame,
) -> None:
    from src.transport_analyzer.analytics.filters import filter_transport_data

    filtered = filter_transport_data(
        comparison_data,
        origin_countries=["Polska"],
        destination_countries=["Niemcy"],
        transport_types=["FTL"],
        vehicle_types=["Zestaw plandeka 24 t"],
        distance_range_km=(100, 115),
        carrier_ids=["CAR-002"],
    )

    assert len(filtered) == 2
    assert set(filtered["carrier_id"]) == {"CAR-002"}
    assert set(filtered["destination_country"]) == {"Niemcy"}
