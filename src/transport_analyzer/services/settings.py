from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from math import isfinite
from numbers import Real
from typing import Any

from src.transport_analyzer.data.schemas import COUNTRY_CITIES
from src.transport_analyzer.ml.anomaly_detection import (
    DEFAULT_HIGH_THRESHOLD_PCT,
    DEFAULT_WARNING_THRESHOLD_PCT,
)
from src.transport_analyzer.analytics.carrier_analysis import (
    MIN_GROUP_CARRIERS,
    MIN_GROUP_OBSERVATIONS,
    MIN_RELIABLE_GROUPS_PER_CARRIER,
    MIN_RELIABLE_ORDERS_PER_CARRIER,
)


APP_VERSION = "0.1.0"
ALL_FILTER_VALUE = "Wszystkie"

DEFAULT_SETTINGS: dict[str, Any] = {
    "warning_threshold_pct": DEFAULT_WARNING_THRESHOLD_PCT,
    "high_threshold_pct": DEFAULT_HIGH_THRESHOLD_PCT,
    "min_group_observations": MIN_GROUP_OBSERVATIONS,
    "min_group_carriers": MIN_GROUP_CARRIERS,
    "min_orders_per_carrier": MIN_RELIABLE_ORDERS_PER_CARRIER,
    "min_groups_per_carrier": MIN_RELIABLE_GROUPS_PER_CARRIER,
    "table_rows": 100,
    "default_origin_country": ALL_FILTER_VALUE,
    "default_destination_country": ALL_FILTER_VALUE,
    "default_transport_type": ALL_FILTER_VALUE,
    "currency_decimals": 2,
    "rate_decimals": 4,
}


def validate_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    unknown_keys = set(settings) - set(DEFAULT_SETTINGS)
    if unknown_keys:
        raise ValueError("Nieznane ustawienia: " + ", ".join(sorted(unknown_keys)))

    values = {**DEFAULT_SETTINGS, **settings}
    threshold_ranges = {
        "warning_threshold_pct": 100.0,
        "high_threshold_pct": 200.0,
    }
    for key, maximum in threshold_ranges.items():
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{key} musi być liczbą.")
        if (
            not isfinite(float(value))
            or float(value) < 0
            or float(value) > maximum
        ):
            raise ValueError(
                f"{key} musi być skończoną wartością od 0 do {maximum:g}."
            )
        values[key] = float(value)
    if values["high_threshold_pct"] <= values["warning_threshold_pct"]:
        raise ValueError("Próg wysoki musi być większy od progu umiarkowanego.")

    integer_ranges = {
        "min_group_observations": (1, 100_000),
        "min_group_carriers": (2, 15),
        "min_orders_per_carrier": (1, 100_000),
        "min_groups_per_carrier": (1, 100_000),
        "table_rows": (10, 5_000),
        "currency_decimals": (0, 4),
        "rate_decimals": (0, 6),
    }
    for key, (minimum, maximum) in integer_ranges.items():
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{key} musi być liczbą całkowitą.")
        if not minimum <= value <= maximum:
            raise ValueError(
                f"{key} musi mieścić się w zakresie {minimum}–{maximum}."
            )

    country_values = {ALL_FILTER_VALUE, *COUNTRY_CITIES}
    for key in ("default_origin_country", "default_destination_country"):
        if values[key] not in country_values:
            raise ValueError(f"{key} zawiera nieobsługiwany kraj.")
    if values["default_transport_type"] not in {
        ALL_FILTER_VALUE,
        "FTL",
        "LTL",
    }:
        raise ValueError("default_transport_type musi być Wszystkie, FTL lub LTL.")

    return values


def get_session_settings(state: MutableMapping[str, Any]) -> dict[str, Any]:
    for key, value in DEFAULT_SETTINGS.items():
        if key not in state:
            state[key] = value
    return validate_settings(
        {key: state[key] for key in DEFAULT_SETTINGS}
    )


def default_filter_values(settings: Mapping[str, Any]) -> dict[str, list[str]]:
    validated = validate_settings(settings)
    return {
        "origin_countries": (
            list(COUNTRY_CITIES)
            if validated["default_origin_country"] == ALL_FILTER_VALUE
            else [validated["default_origin_country"]]
        ),
        "destination_countries": (
            list(COUNTRY_CITIES)
            if validated["default_destination_country"] == ALL_FILTER_VALUE
            else [validated["default_destination_country"]]
        ),
        "transport_types": (
            ["FTL", "LTL"]
            if validated["default_transport_type"] == ALL_FILTER_VALUE
            else [validated["default_transport_type"]]
        ),
    }
