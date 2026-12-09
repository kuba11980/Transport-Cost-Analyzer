from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.transport_analyzer.analytics.aggregations import (
    aggregate_weighted_cost_per_km_by_route,
)
from src.transport_analyzer.analytics.filters import filter_transport_data
from src.transport_analyzer.analytics.kpi import calculate_kpis
from src.transport_analyzer.analytics._validation import validate_analytics_data


DISTANCE_BINS = (0, 250, 500, 1_000, 2_000, np.inf)
DISTANCE_LABELS = (
    "0–249 km",
    "250–499 km",
    "500–999 km",
    "1 000–1 999 km",
    "2 000+ km",
)


def aggregate_cost_by_route(data: pd.DataFrame) -> pd.DataFrame:
    """Aggregates route costs while keeping total cost and unit rate distinct."""
    route_rates = aggregate_weighted_cost_per_km_by_route(data)
    if route_rates.empty:
        return route_rates.assign(route_total_cost_eur=pd.Series(dtype=float))
    totals = (
        data.assign(route=data["origin_country"] + " -> " + data["destination_country"])
        .groupby(["route", "origin_country", "destination_country"], as_index=False)
        .agg(route_total_cost_eur=("transport_cost_eur", "sum"))
    )
    return route_rates.merge(
        totals,
        on=("route", "origin_country", "destination_country"),
        how="left",
        validate="many_to_one",
    )


def aggregate_total_cost_by_direction(data: pd.DataFrame) -> pd.DataFrame:
    validate_analytics_data(data)
    columns = (
        "route",
        "origin_country",
        "destination_country",
        "route_total_cost_eur",
        "transport_count",
    )
    if data.empty:
        return pd.DataFrame(columns=columns)
    return (
        data.assign(route=data["origin_country"] + " -> " + data["destination_country"])
        .groupby(
            ["route", "origin_country", "destination_country"],
            as_index=False,
        )
        .agg(
            route_total_cost_eur=("transport_cost_eur", "sum"),
            transport_count=("order_id", "count"),
        )
        .sort_values("route_total_cost_eur", ascending=False, ignore_index=True)
    )


def aggregate_cost_by_transport_type(data: pd.DataFrame) -> pd.DataFrame:
    validate_analytics_data(data)
    columns = ("transport_type", "total_cost_eur", "transport_count", "cost_share")
    if data.empty:
        return pd.DataFrame(columns=columns)
    result = (
        data.groupby("transport_type", as_index=False)
        .agg(
            total_cost_eur=("transport_cost_eur", "sum"),
            transport_count=("order_id", "count"),
        )
        .sort_values("transport_type")
        .reset_index(drop=True)
    )
    total_cost = float(result["total_cost_eur"].sum())
    result["cost_share"] = (
        result["total_cost_eur"] / total_cost if total_cost > 0 else 0.0
    )
    return result.loc[:, columns]


def aggregate_cost_by_country(
    data: pd.DataFrame,
    country_column: str,
) -> pd.DataFrame:
    if country_column not in {"origin_country", "destination_country"}:
        raise ValueError(
            "country_column musi być origin_country lub destination_country."
        )
    validate_analytics_data(data)
    columns = (country_column, "total_cost_eur", "transport_count")
    if data.empty:
        return pd.DataFrame(columns=columns)
    return (
        data.groupby(country_column, as_index=False)
        .agg(
            total_cost_eur=("transport_cost_eur", "sum"),
            transport_count=("order_id", "count"),
        )
        .sort_values("total_cost_eur", ascending=False, ignore_index=True)
    )


def aggregate_cost_by_distance_band(data: pd.DataFrame) -> pd.DataFrame:
    validate_analytics_data(data)
    columns = ("distance_band", "total_cost_eur", "transport_count")
    if data.empty:
        return pd.DataFrame(columns=columns)
    grouped = data.assign(
        distance_band=pd.cut(
            data["distance_km"],
            bins=DISTANCE_BINS,
            labels=DISTANCE_LABELS,
            right=False,
        )
    )
    return (
        grouped.groupby("distance_band", observed=False, as_index=False)
        .agg(
            total_cost_eur=("transport_cost_eur", "sum"),
            transport_count=("order_id", "count"),
        )
        .loc[:, columns]
    )


def compare_selected_periods(
    data: pd.DataFrame,
    *,
    date_range: Sequence[date | datetime | pd.Timestamp],
    filters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compares the chosen period with the immediately preceding equal period."""
    validate_analytics_data(data)
    if len(date_range) != 2:
        raise ValueError("Porównanie okresów wymaga daty początkowej i końcowej.")
    start, end = (pd.Timestamp(value).normalize() for value in date_range)
    if start > end:
        raise ValueError("Początek okresu nie może być późniejszy od końca.")

    base_filters = dict(filters or {})
    if "date_range" in base_filters:
        raise ValueError("Filtry porównania nie mogą zawierać date_range.")
    duration_days = (end - start).days + 1
    previous_end = start - pd.Timedelta(days=1)
    previous_start = previous_end - pd.Timedelta(days=duration_days - 1)

    current = filter_transport_data(
        data,
        **base_filters,
        date_range=(start, end),
    )
    previous = filter_transport_data(
        data,
        **base_filters,
        date_range=(previous_start, previous_end),
    )
    current_kpis = calculate_kpis(current)
    previous_kpis = calculate_kpis(previous)

    def relative_change(current_value: float | None, previous_value: float | None):
        if current_value is None or previous_value in (None, 0):
            return None
        return float((current_value - previous_value) / abs(previous_value) * 100)

    return {
        "current": current_kpis,
        "previous": previous_kpis,
        "current_range": (start.date(), end.date()),
        "previous_range": (previous_start.date(), previous_end.date()),
        "total_cost_change_eur": (
            current_kpis["total_cost_eur"] - previous_kpis["total_cost_eur"]
        ),
        "total_cost_change_pct": relative_change(
            current_kpis["total_cost_eur"],
            previous_kpis["total_cost_eur"],
        ),
        "weighted_cost_per_km_change_pct": relative_change(
            current_kpis["average_cost_per_km_eur"],
            previous_kpis["average_cost_per_km_eur"],
        ),
    }
