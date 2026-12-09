from __future__ import annotations

import pandas as pd


DEFAULT_RECORD_COUNT = 5_000
DEFAULT_RANDOM_SEED = 42
ANOMALY_RATE = 0.05
ANOMALY_COUNT = int(DEFAULT_RECORD_COUNT * ANOMALY_RATE)

COUNTRY_CITIES: dict[str, dict[str, tuple[float, float]]] = {
    "Polska": {
        "Warszawa": (52.23, 21.01),
        "Kraków": (50.06, 19.94),
        "Gdańsk": (54.35, 18.65),
        "Wrocław": (51.11, 17.04),
        "Poznań": (52.41, 16.93),
    },
    "Niemcy": {
        "Berlin": (52.52, 13.40),
        "Hamburg": (53.55, 10.00),
        "Monachium": (48.14, 11.58),
        "Frankfurt nad Menem": (50.11, 8.68),
        "Lipsk": (51.34, 12.37),
    },
    "Czechy": {
        "Praga": (50.08, 14.44),
        "Brno": (49.20, 16.61),
        "Ostrawa": (49.82, 18.26),
    },
    "Słowacja": {
        "Bratysława": (48.15, 17.11),
        "Koszyce": (48.72, 21.26),
        "Żylina": (49.22, 18.74),
    },
    "Austria": {
        "Wiedeń": (48.21, 16.37),
        "Graz": (47.07, 15.44),
        "Linz": (48.31, 14.29),
    },
    "Francja": {
        "Paryż": (48.86, 2.35),
        "Lyon": (45.76, 4.84),
        "Lille": (50.63, 3.06),
    },
    "Holandia": {
        "Amsterdam": (52.37, 4.90),
        "Rotterdam": (51.92, 4.48),
        "Eindhoven": (51.44, 5.48),
    },
    "Belgia": {
        "Bruksela": (50.85, 4.35),
        "Antwerpia": (51.22, 4.40),
        "Liège": (50.63, 5.57),
    },
    "Szwecja": {
        "Sztokholm": (59.33, 18.07),
        "Malmö": (55.60, 13.00),
        "Göteborg": (57.71, 11.97),
    },
    "Włochy": {
        "Mediolan": (45.46, 9.19),
        "Rzym": (41.90, 12.50),
        "Bolonia": (44.49, 11.34),
    },
}

CARRIER_NAMES = tuple(
    f"Fikcyjny Przewoźnik {number:02d}" for number in range(1, 16)
)

# Typ transportu, maksymalna ładowność [kg], minimalna masa ładunku [kg].
VEHICLE_SPECIFICATIONS: dict[str, tuple[str, int, int]] = {
    "Zestaw plandeka 24 t": ("FTL", 24_000, 8_000),
    "Chłodnia 22 t": ("FTL", 22_000, 8_000),
    "Zestaw Mega 24 t": ("FTL", 24_000, 8_000),
    "Bus do 3,5 t": ("LTL", 1_200, 80),
    "Solówka do 7,5 t": ("LTL", 5_000, 300),
    "Ciężarówka do 12 t": ("LTL", 8_500, 500),
}

REQUIRED_COLUMNS = (
    "order_id",
    "transport_date",
    "carrier_id",
    "carrier_name",
    "origin_country",
    "origin_city",
    "destination_country",
    "destination_city",
    "distance_km",
    "transport_type",
    "vehicle_type",
    "weight_kg",
    "transport_cost_eur",
    "cost_per_km",
    "is_anomaly",
)


def validate_transport_data(
    data: pd.DataFrame,
    expected_rows: int | None = DEFAULT_RECORD_COUNT,
) -> None:
    """Sprawdza schemat i podstawowe reguły danych transportowych."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data]
    if missing_columns:
        raise ValueError(f"Brak wymaganych kolumn: {', '.join(missing_columns)}")

    if expected_rows is not None and len(data) != expected_rows:
        raise ValueError(
            f"Oczekiwano {expected_rows} rekordów, otrzymano {len(data)}."
        )

    if data.loc[:, REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Dane zawierają puste wartości w wymaganych kolumnach.")

    if data["order_id"].duplicated().any():
        raise ValueError("Kolumna order_id zawiera zduplikowane identyfikatory.")

    for column in ("distance_km", "weight_kg", "transport_cost_eur", "cost_per_km"):
        if (data[column] <= 0).any():
            raise ValueError(f"Kolumna {column} musi zawierać wartości dodatnie.")

    if not pd.api.types.is_bool_dtype(data["is_anomaly"]):
        raise ValueError("Kolumna is_anomaly musi mieć typ logiczny.")

    invalid_countries = (
        ~data["origin_country"].isin(COUNTRY_CITIES)
        | ~data["destination_country"].isin(COUNTRY_CITIES)
    )
    if invalid_countries.any():
        raise ValueError("Dane zawierają nieobsługiwany kraj.")

    invalid_cities = data.apply(
        lambda row: (
            row["origin_city"] not in COUNTRY_CITIES[row["origin_country"]]
            or row["destination_city"]
            not in COUNTRY_CITIES[row["destination_country"]]
        ),
        axis=1,
    )
    if invalid_cities.any():
        raise ValueError("Miasto nie odpowiada przypisanemu krajowi.")

    if not data["transport_type"].isin(("FTL", "LTL")).all():
        raise ValueError("transport_type może przyjmować tylko wartości FTL lub LTL.")

    unknown_vehicles = ~data["vehicle_type"].isin(VEHICLE_SPECIFICATIONS)
    if unknown_vehicles.any():
        raise ValueError("Dane zawierają nieobsługiwany typ pojazdu.")

    for row in data.loc[:, ["transport_type", "vehicle_type", "weight_kg"]].itertuples(
        index=False
    ):
        vehicle_transport_type, capacity_kg, minimum_weight_kg = (
            VEHICLE_SPECIFICATIONS[row.vehicle_type]
        )
        if row.transport_type != vehicle_transport_type:
            raise ValueError("Typ pojazdu nie odpowiada rodzajowi transportu.")
        if not minimum_weight_kg <= row.weight_kg <= capacity_kg:
            raise ValueError("Masa ładunku jest niezgodna z ładownością pojazdu.")

    expected_cost_per_km = data["transport_cost_eur"] / data["distance_km"]
    if not (
        (expected_cost_per_km - data["cost_per_km"]).abs() <= 0.000051
    ).all():
        raise ValueError("Wartości cost_per_km nie odpowiadają kosztowi i odległości.")
