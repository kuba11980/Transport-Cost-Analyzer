from __future__ import annotations

import numpy as np
import pandas as pd

from src.transport_analyzer.analytics._validation import validate_analytics_data
from src.transport_analyzer.data.schemas import VEHICLE_SPECIFICATIONS


MIN_GROUP_OBSERVATIONS = 5
MIN_GROUP_CARRIERS = 2
MIN_RELIABLE_ORDERS_PER_CARRIER = 3
MIN_RELIABLE_GROUPS_PER_CARRIER = 2

GROUP_COLUMNS = (
    "comparison_group",
    "origin_country",
    "destination_country",
    "transport_type",
    "vehicle_type",
    "distance_band",
    "load_utilization_band",
    "period_year",
)

COMPARISON_GROUP_COLUMNS = (
    "comparison_group",
    "origin_country",
    "destination_country",
    "transport_type",
    "vehicle_type",
    "distance_band",
    "load_utilization_band",
    "period_year",
    "group_order_count",
    "group_carrier_count",
    "is_comparable",
)

COMPARABLE_STAT_COLUMNS = (
    *GROUP_COLUMNS,
    "carrier_id",
    "carrier_name",
    "observation_count",
    "synthetic_anomaly_count",
    "group_order_count",
    "group_carrier_count",
    "total_cost_eur",
    "median_cost_eur",
    "average_cost_eur",
    "weighted_cost_per_km_eur",
    "minimum_cost_eur",
    "maximum_cost_eur",
    "total_distance_km",
    "reference_median_cost_eur",
    "reference_weighted_cost_per_km_eur",
    "median_deviation_pct",
    "weighted_cost_per_km_deviation_pct",
)

SAVINGS_COLUMNS = (
    "order_id",
    "comparison_group",
    "origin_country",
    "destination_country",
    "transport_type",
    "vehicle_type",
    "distance_band",
    "load_utilization_band",
    "period_year",
    "carrier_id",
    "carrier_name",
    "transport_cost_eur",
    "reference_cost_eur",
    "potential_savings_eur",
    "potential_savings_pct",
    "is_anomaly",
    "peer_carrier_count",
    "group_order_count",
)

RANKING_SORT_COLUMNS = (
    "weighted_cost_per_km_deviation_pct",
    "median_deviation_pct",
    "comparable_order_count",
)


def create_comparison_groups(
    data: pd.DataFrame,
    *,
    include_anomalies: bool = False,
    min_group_observations: int = MIN_GROUP_OBSERVATIONS,
    min_group_carriers: int = MIN_GROUP_CARRIERS,
) -> pd.DataFrame:
    """Adds exact route/service and coarsened distance, load, and year cohorts."""
    validate_analytics_data(data)
    if min_group_observations < 1 or min_group_carriers < 2:
        raise ValueError("Grupa musi wymagać co najmniej 1 zlecenia i 2 przewoźników.")

    grouped = data.copy()
    if not include_anomalies:
        grouped = grouped.loc[~grouped["is_anomaly"]].copy()

    if grouped.empty:
        grouped["distance_band"] = pd.Series(dtype="object")
        grouped["load_utilization_band"] = pd.Series(dtype="object")
        grouped["period_year"] = pd.Series(dtype="int64")
        grouped["comparison_group"] = pd.Series(dtype="object")
        grouped["group_order_count"] = pd.Series(dtype="int64")
        grouped["group_carrier_count"] = pd.Series(dtype="int64")
        grouped["is_comparable"] = pd.Series(dtype="bool")
        return grouped

    distance_bins = (0, 250, 500, 1_000, 2_000, np.inf)
    distance_labels = (
        "0-249 km",
        "250-499 km",
        "500-999 km",
        "1000-1999 km",
        "2000+ km",
    )
    grouped["distance_band"] = pd.cut(
        grouped["distance_km"],
        bins=distance_bins,
        labels=distance_labels,
        right=False,
    ).astype(str)

    vehicle_capacities = {
        vehicle: specification[1]
        for vehicle, specification in VEHICLE_SPECIFICATIONS.items()
    }
    load_utilization = grouped["weight_kg"] / grouped["vehicle_type"].map(
        vehicle_capacities
    )
    grouped["load_utilization_band"] = pd.cut(
        load_utilization,
        bins=(0, 0.5, 1.000001),
        labels=("do 50% ładowności", "powyżej 50% ładowności"),
        include_lowest=True,
    ).astype(str)
    grouped["period_year"] = pd.to_datetime(grouped["transport_date"]).dt.year

    group_values = grouped.loc[:, GROUP_COLUMNS[1:]].astype(str)
    grouped["comparison_group"] = group_values.agg(" | ".join, axis=1)

    group_sizes = (
        grouped.groupby(list(GROUP_COLUMNS), observed=True, as_index=False)
        .agg(
            group_order_count=("order_id", "count"),
            group_carrier_count=("carrier_id", "nunique"),
        )
    )
    grouped = grouped.merge(group_sizes, on=list(GROUP_COLUMNS), how="left")
    grouped["is_comparable"] = (
        grouped["group_order_count"].ge(min_group_observations)
        & grouped["group_carrier_count"].ge(min_group_carriers)
    )
    return grouped


def calculate_comparable_statistics(
    comparison_groups: pd.DataFrame,
) -> pd.DataFrame:
    """Calculates carrier and peer-reference statistics for eligible cohorts."""
    validate_analytics_data(comparison_groups)
    missing_columns = [
        column
        for column in COMPARISON_GROUP_COLUMNS
        if column not in comparison_groups.columns
    ]
    if missing_columns:
        raise ValueError(
            "Brak kolumn grup porównawczych: " + ", ".join(missing_columns)
        )

    eligible = comparison_groups.loc[comparison_groups["is_comparable"]].copy()
    if eligible.empty:
        return pd.DataFrame(columns=COMPARABLE_STAT_COLUMNS)

    carrier_groups = (
        eligible.groupby(
            [*GROUP_COLUMNS, "carrier_id", "carrier_name"],
            observed=True,
            as_index=False,
        )
        .agg(
            observation_count=("order_id", "count"),
            synthetic_anomaly_count=("is_anomaly", "sum"),
            group_order_count=("group_order_count", "first"),
            group_carrier_count=("group_carrier_count", "first"),
            total_cost_eur=("transport_cost_eur", "sum"),
            median_cost_eur=("transport_cost_eur", "median"),
            average_cost_eur=("transport_cost_eur", "mean"),
            minimum_cost_eur=("transport_cost_eur", "min"),
            maximum_cost_eur=("transport_cost_eur", "max"),
            total_distance_km=("distance_km", "sum"),
        )
    )
    carrier_groups["weighted_cost_per_km_eur"] = (
        carrier_groups["total_cost_eur"] / carrier_groups["total_distance_km"]
    )

    reference_rows: list[dict[str, object]] = []
    for comparison_group, group in carrier_groups.groupby(
        "comparison_group", sort=False
    ):
        for carrier in group.itertuples(index=False):
            peers = group.loc[group["carrier_id"] != carrier.carrier_id]
            reference_median = float(peers["median_cost_eur"].median())
            peer_total_cost = float(peers["total_cost_eur"].sum())
            peer_total_distance = float(peers["total_distance_km"].sum())
            reference_weighted_rate = peer_total_cost / peer_total_distance
            reference_rows.append(
                {
                    "comparison_group": comparison_group,
                    "carrier_id": carrier.carrier_id,
                    "reference_median_cost_eur": reference_median,
                    "reference_weighted_cost_per_km_eur": reference_weighted_rate,
                    "median_deviation_pct": (
                        carrier.median_cost_eur - reference_median
                    )
                    / reference_median
                    * 100,
                    "weighted_cost_per_km_deviation_pct": (
                        carrier.weighted_cost_per_km_eur - reference_weighted_rate
                    )
                    / reference_weighted_rate
                    * 100,
                }
            )

    references = pd.DataFrame.from_records(reference_rows)
    statistics = carrier_groups.merge(
        references,
        on=("comparison_group", "carrier_id"),
        how="left",
        validate="one_to_one",
    )
    return statistics.loc[:, COMPARABLE_STAT_COLUMNS]


def analyze_rate_deviations(comparable_statistics: pd.DataFrame) -> pd.DataFrame:
    """Sorts comparable carrier observations by deviation from peer benchmarks."""
    required_columns = (
        "comparison_group",
        "carrier_id",
        "median_deviation_pct",
        "weighted_cost_per_km_deviation_pct",
    )
    missing_columns = [
        column for column in required_columns if column not in comparable_statistics
    ]
    if missing_columns:
        raise ValueError("Brak kolumn odchyleń: " + ", ".join(missing_columns))
    if comparable_statistics.empty:
        return comparable_statistics.copy()
    return comparable_statistics.sort_values(
        ["weighted_cost_per_km_deviation_pct", "comparison_group", "carrier_id"]
    ).reset_index(drop=True)


def rank_carriers(
    comparison_groups: pd.DataFrame,
    comparable_statistics: pd.DataFrame,
    *,
    sort_by: str = "weighted_cost_per_km_deviation_pct",
    ascending: bool = True,
    min_orders_per_carrier: int = MIN_RELIABLE_ORDERS_PER_CARRIER,
    min_comparable_groups: int = MIN_RELIABLE_GROUPS_PER_CARRIER,
) -> pd.DataFrame:
    """Ranks carriers only when their comparable sample clears support thresholds."""
    validate_analytics_data(comparison_groups)
    if "is_comparable" not in comparison_groups:
        raise ValueError("Brak informacji o porównywalności grup.")
    if sort_by not in RANKING_SORT_COLUMNS:
        raise ValueError(f"Nieobsługiwane kryterium rankingu: {sort_by}")
    if min_orders_per_carrier < 1 or min_comparable_groups < 1:
        raise ValueError("Progi wiarygodności muszą być dodatnie.")

    ranking_columns = (
        "carrier_id",
        "carrier_name",
        "comparable_order_count",
        "comparable_group_count",
        "total_cost_eur",
        "average_cost_eur",
        "median_cost_eur",
        "weighted_cost_per_km_eur",
        "minimum_cost_eur",
        "maximum_cost_eur",
        "included_synthetic_anomaly_count",
        "median_deviation_pct",
        "weighted_cost_per_km_deviation_pct",
        "is_reliable",
        "rank_position",
    )
    carrier_catalog = comparison_groups.loc[
        :, ["carrier_id", "carrier_name"]
    ].drop_duplicates()
    if carrier_catalog.empty:
        return pd.DataFrame(columns=ranking_columns)

    eligible = comparison_groups.loc[comparison_groups["is_comparable"]]
    if eligible.empty:
        metrics = pd.DataFrame(columns=ranking_columns[:-2])
    else:
        metrics = (
            eligible.groupby(["carrier_id", "carrier_name"], as_index=False)
            .agg(
                comparable_order_count=("order_id", "count"),
                comparable_group_count=("comparison_group", "nunique"),
                included_synthetic_anomaly_count=("is_anomaly", "sum"),
                total_cost_eur=("transport_cost_eur", "sum"),
                average_cost_eur=("transport_cost_eur", "mean"),
                median_cost_eur=("transport_cost_eur", "median"),
                minimum_cost_eur=("transport_cost_eur", "min"),
                maximum_cost_eur=("transport_cost_eur", "max"),
                total_distance_km=("distance_km", "sum"),
            )
        )
        metrics["weighted_cost_per_km_eur"] = (
            metrics["total_cost_eur"] / metrics["total_distance_km"]
        )
        metrics = metrics.drop(columns="total_distance_km")

    ranking = carrier_catalog.merge(
        metrics,
        on=["carrier_id", "carrier_name"],
        how="left",
        validate="one_to_one",
    )
    zero_columns = (
        "comparable_order_count",
        "comparable_group_count",
        "included_synthetic_anomaly_count",
        "total_cost_eur",
    )
    for column in zero_columns:
        ranking[column] = ranking[column].fillna(0)

    if not comparable_statistics.empty:
        weighted_deviations = comparable_statistics.assign(
            _median_deviation_weighted=(
                comparable_statistics["median_deviation_pct"]
                * comparable_statistics["observation_count"]
            ),
            _rate_deviation_weighted=(
                comparable_statistics["weighted_cost_per_km_deviation_pct"]
                * comparable_statistics["observation_count"]
            ),
        )
        deviations = (
            weighted_deviations.groupby(
                ["carrier_id", "carrier_name"], as_index=False
            )
            .agg(
                _median_deviation_total=("_median_deviation_weighted", "sum"),
                _rate_deviation_total=("_rate_deviation_weighted", "sum"),
                _deviation_observations=("observation_count", "sum"),
            )
        )
        deviations["median_deviation_pct"] = (
            deviations["_median_deviation_total"]
            / deviations["_deviation_observations"]
        )
        deviations["weighted_cost_per_km_deviation_pct"] = (
            deviations["_rate_deviation_total"]
            / deviations["_deviation_observations"]
        )
        ranking = ranking.merge(
            deviations[
                [
                    "carrier_id",
                    "carrier_name",
                    "median_deviation_pct",
                    "weighted_cost_per_km_deviation_pct",
                ]
            ],
            on=["carrier_id", "carrier_name"],
            how="left",
            suffixes=("", "_deviation"),
            validate="one_to_one",
        )

    for column in ("median_deviation_pct", "weighted_cost_per_km_deviation_pct"):
        if column not in ranking:
            ranking[column] = np.nan

    ranking["is_reliable"] = (
        ranking["comparable_order_count"].ge(min_orders_per_carrier)
        & ranking["comparable_group_count"].ge(min_comparable_groups)
    )
    ranking["rank_position"] = pd.Series(
        pd.NA, index=ranking.index, dtype="Int64"
    )
    reliable_mask = ranking["is_reliable"]
    if reliable_mask.any():
        ranking.loc[reliable_mask, "rank_position"] = (
            ranking.loc[reliable_mask, sort_by]
            .rank(method="min", ascending=ascending)
            .astype("Int64")
        )

    return ranking.loc[:, ranking_columns].sort_values(
        ["is_reliable", "rank_position", sort_by],
        ascending=[False, True, ascending],
        na_position="last",
    ).reset_index(drop=True)


def estimate_potential_savings(
    comparison_groups: pd.DataFrame,
) -> pd.DataFrame:
    """Estimates positive order-level savings against other carriers in the cohort."""
    validate_analytics_data(comparison_groups)
    if "is_comparable" not in comparison_groups:
        raise ValueError("Brak informacji o porównywalności grup.")

    eligible = comparison_groups.loc[comparison_groups["is_comparable"]]
    if eligible.empty:
        return pd.DataFrame(columns=SAVINGS_COLUMNS)

    savings_rows: list[dict[str, object]] = []
    for comparison_group, group in eligible.groupby(
        "comparison_group", sort=False
    ):
        carrier_medians = group.groupby("carrier_id")["transport_cost_eur"].median()
        for carrier_id, orders in group.groupby("carrier_id", sort=False):
            peer_medians = carrier_medians.drop(index=carrier_id, errors="ignore")
            if peer_medians.empty:
                continue
            reference_cost = float(peer_medians.median())
            for order in orders.itertuples(index=False):
                potential_savings = max(
                    float(order.transport_cost_eur) - reference_cost,
                    0.0,
                )
                savings_rows.append(
                    {
                        "order_id": order.order_id,
                        "comparison_group": comparison_group,
                        "origin_country": order.origin_country,
                        "destination_country": order.destination_country,
                        "transport_type": order.transport_type,
                        "vehicle_type": order.vehicle_type,
                        "distance_band": order.distance_band,
                        "load_utilization_band": order.load_utilization_band,
                        "period_year": order.period_year,
                        "carrier_id": carrier_id,
                        "carrier_name": order.carrier_name,
                        "transport_cost_eur": float(order.transport_cost_eur),
                        "reference_cost_eur": reference_cost,
                        "potential_savings_eur": potential_savings,
                        "potential_savings_pct": (
                            potential_savings
                            / float(order.transport_cost_eur)
                            * 100
                        ),
                        "is_anomaly": bool(order.is_anomaly),
                        "peer_carrier_count": int(group["carrier_id"].nunique() - 1),
                        "group_order_count": int(len(group)),
                    }
                )

    return pd.DataFrame.from_records(savings_rows, columns=SAVINGS_COLUMNS)
