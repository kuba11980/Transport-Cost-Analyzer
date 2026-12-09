from __future__ import annotations

import pandas as pd

from src.transport_analyzer.analytics._validation import validate_analytics_data


def aggregate_monthly_transport(data: pd.DataFrame) -> pd.DataFrame:
    """Zwraca miesięczny koszt łączny i liczbę zleceń."""
    validate_analytics_data(data)
    columns = ("transport_date", "total_cost_eur", "transport_count")
    if data.empty:
        return pd.DataFrame(columns=columns)

    monthly = (
        data.assign(transport_date=pd.to_datetime(data["transport_date"]))
        .groupby(pd.Grouper(key="transport_date", freq="MS"))
        .agg(
            total_cost_eur=("transport_cost_eur", "sum"),
            transport_count=("order_id", "count"),
        )
        .reset_index()
    )
    return monthly.loc[:, columns]


def aggregate_cost_by_destination(data: pd.DataFrame) -> pd.DataFrame:
    """Sumuje koszt zleceń dla każdego kraju dostawy."""
    validate_analytics_data(data)
    columns = ("destination_country", "total_cost_eur", "transport_count")
    if data.empty:
        return pd.DataFrame(columns=columns)

    return (
        data.groupby("destination_country", as_index=False)
        .agg(
            total_cost_eur=("transport_cost_eur", "sum"),
            transport_count=("order_id", "count"),
        )
        .sort_values("total_cost_eur", ascending=False)
        .reset_index(drop=True)
    )


def aggregate_transport_mix(data: pd.DataFrame) -> pd.DataFrame:
    """Zlicza zlecenia FTL i LTL."""
    validate_analytics_data(data)
    columns = ("transport_type", "transport_count")
    if data.empty:
        return pd.DataFrame(columns=columns)

    return (
        data.groupby("transport_type", as_index=False)
        .agg(transport_count=("order_id", "count"))
        .sort_values("transport_type")
        .reset_index(drop=True)
    )


def aggregate_cost_by_carrier(data: pd.DataFrame) -> pd.DataFrame:
    """Sumuje wartość zleceń dla każdego przewoźnika."""
    validate_analytics_data(data)
    columns = ("carrier_id", "carrier_name", "total_cost_eur", "transport_count")
    if data.empty:
        return pd.DataFrame(columns=columns)

    return (
        data.groupby(["carrier_id", "carrier_name"], as_index=False)
        .agg(
            total_cost_eur=("transport_cost_eur", "sum"),
            transport_count=("order_id", "count"),
        )
        .sort_values("total_cost_eur", ascending=False)
        .reset_index(drop=True)
    )


def aggregate_weighted_cost_per_km_by_route(data: pd.DataFrame) -> pd.DataFrame:
    """Agreguje koszt/km jako sumę kosztów / sumę km, osobno dla FTL i LTL."""
    validate_analytics_data(data)
    columns = (
        "route",
        "origin_country",
        "destination_country",
        "transport_type",
        "total_cost_eur",
        "total_distance_km",
        "transport_count",
        "weighted_cost_per_km_eur",
    )
    if data.empty:
        return pd.DataFrame(columns=columns)

    route_data = data.assign(
        route=data["origin_country"] + " -> " + data["destination_country"]
    )
    grouped = (
        route_data.groupby(
            ["route", "origin_country", "destination_country", "transport_type"],
            as_index=False,
        )
        .agg(
            total_cost_eur=("transport_cost_eur", "sum"),
            total_distance_km=("distance_km", "sum"),
            transport_count=("order_id", "count"),
        )
    )
    grouped["weighted_cost_per_km_eur"] = (
        grouped["total_cost_eur"] / grouped["total_distance_km"]
    )
    return grouped.loc[:, columns].sort_values(
        ["route", "transport_type"]
    ).reset_index(drop=True)
