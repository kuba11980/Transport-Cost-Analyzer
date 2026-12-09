from __future__ import annotations

import numpy as np
import pandas as pd

from src.transport_analyzer.data.schemas import (
    COUNTRY_CITIES,
    REQUIRED_COLUMNS,
    VEHICLE_SPECIFICATIONS,
)


NUMERIC_COLUMNS = (
    "distance_km",
    "weight_kg",
    "transport_cost_eur",
    "cost_per_km",
)


def validate_analytics_data(data: pd.DataFrame) -> None:
    """Sprawdza kolumny i wartości potrzebne do obliczeń pulpitu."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data]
    if missing_columns:
        raise ValueError(f"Brak wymaganych kolumn: {', '.join(missing_columns)}")

    if data.empty:
        return

    if data.loc[:, REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Dane zawierają braki w wymaganych kolumnach.")

    for column in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise ValueError(f"Kolumna {column} musi zawierać wartości liczbowe.")
        values = data[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Kolumna {column} zawiera nieprawidłową wartość.")
        if (values <= 0).any():
            raise ValueError(f"Kolumna {column} musi zawierać wartości dodatnie.")

    dates = pd.to_datetime(data["transport_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Kolumna transport_date zawiera nieprawidłową datę.")

    if not pd.api.types.is_bool_dtype(data["is_anomaly"]):
        raise ValueError("Kolumna is_anomaly musi mieć typ logiczny.")

    if not data["transport_type"].isin(("FTL", "LTL")).all():
        raise ValueError("Dane zawierają nieprawidłowy rodzaj transportu.")

    expected_transport_types = data["vehicle_type"].map(
        {name: specification[0] for name, specification in VEHICLE_SPECIFICATIONS.items()}
    )
    if expected_transport_types.isna().any():
        raise ValueError("Dane zawierają nieprawidłowy typ pojazdu.")
    if (expected_transport_types != data["transport_type"]).any():
        raise ValueError("Typ pojazdu nie odpowiada rodzajowi transportu.")

    if not (
        (data["transport_cost_eur"] / data["distance_km"] - data["cost_per_km"])
        .abs()
        .le(0.000051)
        .all()
    ):
        raise ValueError("Kolumna cost_per_km nie odpowiada kosztowi i odległości.")

    for country, cities in COUNTRY_CITIES.items():
        origin_mask = data["origin_country"] == country
        destination_mask = data["destination_country"] == country
        if (
            origin_mask.any()
            and not data.loc[origin_mask, "origin_city"].isin(cities).all()
        ):
            raise ValueError("Miasto załadunku nie odpowiada wskazanemu krajowi.")
        if (
            destination_mask.any()
            and not data.loc[destination_mask, "destination_city"].isin(cities).all()
        ):
            raise ValueError("Miasto dostawy nie odpowiada wskazanemu krajowi.")

    if not data["origin_country"].isin(COUNTRY_CITIES).all():
        raise ValueError("Dane zawierają nieobsługiwany kraj załadunku.")
    if not data["destination_country"].isin(COUNTRY_CITIES).all():
        raise ValueError("Dane zawierają nieobsługiwany kraj dostawy.")
