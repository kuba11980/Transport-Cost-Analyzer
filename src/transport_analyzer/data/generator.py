from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.transport_analyzer.data.schemas import (
    ANOMALY_COUNT,
    CARRIER_NAMES,
    COUNTRY_CITIES,
    DEFAULT_RANDOM_SEED,
    DEFAULT_RECORD_COUNT,
    REQUIRED_COLUMNS,
    VEHICLE_SPECIFICATIONS,
    validate_transport_data,
)


COUNTRY_COST_INDEX = {
    "Polska": 0.94,
    "Niemcy": 1.08,
    "Czechy": 0.98,
    "Słowacja": 0.96,
    "Austria": 1.06,
    "Francja": 1.07,
    "Holandia": 1.08,
    "Belgia": 1.04,
    "Szwecja": 1.16,
    "Włochy": 1.03,
}

VEHICLE_COST_FACTOR = {
    "Zestaw plandeka 24 t": 1.00,
    "Chłodnia 22 t": 1.24,
    "Zestaw Mega 24 t": 1.08,
    "Bus do 3,5 t": 0.86,
    "Solówka do 7,5 t": 1.00,
    "Ciężarówka do 12 t": 1.12,
}

SEASONAL_COST_FACTOR = {
    1: 1.06,
    2: 0.98,
    3: 1.00,
    4: 1.00,
    5: 1.02,
    6: 1.04,
    7: 1.07,
    8: 1.07,
    9: 1.03,
    10: 1.04,
    11: 1.08,
    12: 1.16,
}


def _approximate_distance_km(
    origin: tuple[float, float],
    destination: tuple[float, float],
    rng: np.random.Generator,
) -> int:
    """Szacuje syntetyczną długość drogową z odległości między miastami."""
    latitude_1, longitude_1 = map(math.radians, origin)
    latitude_2, longitude_2 = map(math.radians, destination)
    latitude_delta = latitude_2 - latitude_1
    longitude_delta = longitude_2 - longitude_1

    haversine = (
        math.sin(latitude_delta / 2) ** 2
        + math.cos(latitude_1)
        * math.cos(latitude_2)
        * math.sin(longitude_delta / 2) ** 2
    )
    straight_line_km = 6_371 * 2 * math.asin(math.sqrt(haversine))
    synthetic_road_factor = rng.uniform(1.16, 1.38)
    distance_noise = rng.normal(1.0, 0.025)
    return max(45, int(round(straight_line_km * synthetic_road_factor * distance_noise)))


def _choose_route(
    rng: np.random.Generator,
) -> tuple[str, str, str, str]:
    countries = tuple(COUNTRY_CITIES)
    origin_country = str(rng.choice(countries))

    if rng.random() < 0.35:
        destination_country = origin_country
        origin_city, destination_city = rng.choice(
            tuple(COUNTRY_CITIES[origin_country]), size=2, replace=False
        )
    else:
        destination_country = str(
            rng.choice(tuple(country for country in countries if country != origin_country))
        )
        origin_city = str(rng.choice(tuple(COUNTRY_CITIES[origin_country])))
        destination_city = str(rng.choice(tuple(COUNTRY_CITIES[destination_country])))

    return (
        origin_country,
        str(origin_city),
        destination_country,
        str(destination_city),
    )


def _choose_vehicle_and_weight(
    transport_type: str,
    rng: np.random.Generator,
) -> tuple[str, int]:
    if transport_type == "FTL":
        vehicle_options = tuple(
            vehicle
            for vehicle, specification in VEHICLE_SPECIFICATIONS.items()
            if specification[0] == "FTL"
        )
        vehicle_type = str(rng.choice(vehicle_options))
        _, capacity_kg, minimum_weight_kg = VEHICLE_SPECIFICATIONS[vehicle_type]
        weight_kg = int(rng.integers(minimum_weight_kg, capacity_kg + 1))
        return vehicle_type, weight_kg

    vehicle_options = (
        "Bus do 3,5 t",
        "Solówka do 7,5 t",
        "Ciężarówka do 12 t",
    )
    vehicle_type = str(rng.choice(vehicle_options, p=(0.45, 0.35, 0.20)))
    _, capacity_kg, minimum_weight_kg = VEHICLE_SPECIFICATIONS[vehicle_type]
    load_share = rng.beta(1.7, 2.2)
    weight_kg = int(
        round(minimum_weight_kg + load_share * (capacity_kg - minimum_weight_kg), -1)
    )
    weight_kg = min(capacity_kg, max(minimum_weight_kg, weight_kg))
    return vehicle_type, weight_kg


def _estimate_base_cost(
    *,
    distance_km: int,
    transport_type: str,
    vehicle_type: str,
    weight_kg: int,
    transport_month: int,
    origin_country: str,
    destination_country: str,
    carrier_factor: float,
    rng: np.random.Generator,
) -> float:
    _, capacity_kg, _ = VEHICLE_SPECIFICATIONS[vehicle_type]
    vehicle_factor = VEHICLE_COST_FACTOR[vehicle_type]
    route_country_factor = (
        COUNTRY_COST_INDEX[origin_country] + COUNTRY_COST_INDEX[destination_country]
    ) / 2
    direction_factor = 1 + 0.06 * (
        COUNTRY_COST_INDEX[destination_country] - COUNTRY_COST_INDEX[origin_country]
    )
    seasonal_factor = SEASONAL_COST_FACTOR[transport_month]
    market_noise = rng.normal(1.0, 0.045)

    if transport_type == "FTL":
        load_factor = 0.90 + 0.20 * (weight_kg / capacity_kg)
        base_cost = 145 + distance_km * 1.14 * load_factor * vehicle_factor
        minimum_cost = 240 * vehicle_factor
    else:
        weight_tonnes = weight_kg / 1_000
        load_factor = max(0.25, weight_tonnes) ** 0.72
        base_cost = 52 + distance_km * 0.52 * load_factor * vehicle_factor
        minimum_cost = 85 * vehicle_factor

    estimated_cost = (
        base_cost
        * route_country_factor
        * direction_factor
        * seasonal_factor
        * carrier_factor
        * market_noise
    )
    return max(minimum_cost, estimated_cost)


def generate_transport_orders(
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """Generuje deterministyczny zestaw 5000 syntetycznych zleceń."""
    rng = np.random.default_rng(random_seed)
    carrier_ids = tuple(f"CAR-{number:03d}" for number in range(1, 16))
    carrier_price_factors = rng.uniform(0.91, 1.12, size=len(CARRIER_NAMES))
    carrier_indexes = np.concatenate(
        (
            np.arange(len(CARRIER_NAMES)),
            rng.integers(
                0,
                len(CARRIER_NAMES),
                size=DEFAULT_RECORD_COUNT - len(CARRIER_NAMES),
            ),
        )
    )
    rng.shuffle(carrier_indexes)

    transport_dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 730, size=DEFAULT_RECORD_COUNT),
        unit="D",
    )

    records: list[dict[str, object]] = []
    for index in range(DEFAULT_RECORD_COUNT):
        (
            origin_country,
            origin_city,
            destination_country,
            destination_city,
        ) = _choose_route(rng)
        distance_km = _approximate_distance_km(
            COUNTRY_CITIES[origin_country][origin_city],
            COUNTRY_CITIES[destination_country][destination_city],
            rng,
        )

        probability_of_ftl = 0.55 + (0.08 if distance_km > 600 else 0)
        transport_type = "FTL" if rng.random() < probability_of_ftl else "LTL"
        vehicle_type, weight_kg = _choose_vehicle_and_weight(transport_type, rng)

        carrier_index = int(carrier_indexes[index])
        carrier_factor = float(carrier_price_factors[carrier_index])
        base_cost = _estimate_base_cost(
            distance_km=distance_km,
            transport_type=transport_type,
            vehicle_type=vehicle_type,
            weight_kg=weight_kg,
            transport_month=transport_dates[index].month,
            origin_country=origin_country,
            destination_country=destination_country,
            carrier_factor=carrier_factor,
            rng=rng,
        )

        records.append(
            {
                "order_id": f"ORD-{index + 1:05d}",
                "transport_date": transport_dates[index],
                "carrier_id": carrier_ids[carrier_index],
                "carrier_name": CARRIER_NAMES[carrier_index],
                "origin_country": origin_country,
                "origin_city": origin_city,
                "destination_country": destination_country,
                "destination_city": destination_city,
                "distance_km": distance_km,
                "transport_type": transport_type,
                "vehicle_type": vehicle_type,
                "weight_kg": weight_kg,
                "transport_cost_eur": base_cost,
                "is_anomaly": False,
            }
        )

    data = pd.DataFrame.from_records(records)
    anomaly_indexes = rng.choice(
        DEFAULT_RECORD_COUNT,
        size=ANOMALY_COUNT,
        replace=False,
    )
    anomaly_multipliers = rng.uniform(1.30, 1.80, size=ANOMALY_COUNT)
    data.loc[anomaly_indexes, "transport_cost_eur"] *= anomaly_multipliers
    data.loc[anomaly_indexes, "is_anomaly"] = True
    data["transport_cost_eur"] = data["transport_cost_eur"].round(2)
    data["cost_per_km"] = (
        data["transport_cost_eur"] / data["distance_km"]
    ).round(4)
    data = data.loc[:, REQUIRED_COLUMNS]

    validate_transport_data(data)
    return data
