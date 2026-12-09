from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from math import isfinite

import pandas as pd

from src.transport_analyzer.analytics._validation import validate_analytics_data


DateValue = date | datetime | pd.Timestamp


def filter_transport_data(
    data: pd.DataFrame,
    *,
    date_range: Sequence[DateValue | None] | None = None,
    origin_countries: Sequence[str] | None = None,
    destination_countries: Sequence[str] | None = None,
    carrier_ids: Sequence[str] | None = None,
    transport_types: Sequence[str] | None = None,
    vehicle_types: Sequence[str] | None = None,
    distance_range_km: Sequence[float | None] | None = None,
) -> pd.DataFrame:
    """Stosuje przekazane filtry łącznie; pusta lista oznacza brak wyników."""
    validate_analytics_data(data)
    filtered = data

    if date_range is not None:
        if len(date_range) not in (1, 2):
            raise ValueError("Zakres dat musi zawierać jedną lub dwie daty.")
        start = pd.Timestamp(date_range[0]).normalize() if date_range[0] else None
        end_value = date_range[-1]
        end = pd.Timestamp(end_value).normalize() if end_value else None
        if start is not None and end is not None and start > end:
            raise ValueError("Data początkowa nie może być późniejsza od końcowej.")

        dates = pd.to_datetime(filtered["transport_date"])
        if start is not None:
            filtered = filtered.loc[dates >= start]
        if end is not None:
            filtered = filtered.loc[dates < end + pd.Timedelta(days=1)]

    if distance_range_km is not None:
        if len(distance_range_km) != 2:
            raise ValueError("Zakres odległości musi zawierać dwie wartości.")
        minimum_distance, maximum_distance = distance_range_km
        distance_bounds = []
        for value in (minimum_distance, maximum_distance):
            if value is None:
                distance_bounds.append(None)
                continue
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError("Odległości muszą być wartościami liczbowymi.") from error
            if not isfinite(numeric_value) or numeric_value < 0:
                raise ValueError("Odległości muszą być skończonymi wartościami nieujemnymi.")
            distance_bounds.append(numeric_value)
        minimum_distance, maximum_distance = distance_bounds
        if (
            minimum_distance is not None
            and maximum_distance is not None
            and minimum_distance > maximum_distance
        ):
            raise ValueError(
                "Minimalna odległość nie może być większa od maksymalnej."
            )
        if minimum_distance is not None:
            filtered = filtered.loc[filtered["distance_km"] >= minimum_distance]
        if maximum_distance is not None:
            filtered = filtered.loc[filtered["distance_km"] <= maximum_distance]

    for column, selected_values in (
        ("origin_country", origin_countries),
        ("destination_country", destination_countries),
        ("carrier_id", carrier_ids),
        ("transport_type", transport_types),
        ("vehicle_type", vehicle_types),
    ):
        if selected_values is not None:
            filtered = filtered.loc[filtered[column].isin(selected_values)]

    return filtered.copy()
