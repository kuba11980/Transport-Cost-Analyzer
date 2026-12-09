from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.transport_analyzer.analytics.carrier_analysis import (
    MIN_GROUP_CARRIERS,
    MIN_GROUP_OBSERVATIONS,
    MIN_RELIABLE_ORDERS_PER_CARRIER,
    calculate_comparable_statistics,
    create_comparison_groups,
    rank_carriers,
)
from src.transport_analyzer.data.schemas import (
    COUNTRY_CITIES,
    VEHICLE_SPECIFICATIONS,
)
from src.transport_analyzer.ml.anomaly_detection import (
    DEFAULT_HIGH_THRESHOLD_PCT,
    DEFAULT_WARNING_THRESHOLD_PCT,
    analyze_transport_costs,
)
from src.transport_analyzer.ml.features import MODEL_INPUT_COLUMNS
from src.transport_analyzer.ml.forecasting import (
    TARGET_COLUMN,
    assess_prediction_coverage,
    chronological_split,
    dataset_fingerprint,
    predict_cost,
    prediction_interval,
)


SIMULATION_INPUT_FIELDS = (
    "origin_country",
    "origin_city",
    "destination_country",
    "destination_city",
    "distance_km",
    "transport_type",
    "vehicle_type",
    "weight_kg",
    "transport_date",
)

SIMULATION_RANKING_COLUMNS = (
    "rank_position",
    "carrier_id",
    "carrier_name",
    "comparable_order_count",
    "median_deviation_pct",
    "weighted_cost_per_km_deviation_pct",
    "median_cost_eur",
    "reference_median_cost_eur",
    "estimated_cost_eur",
    "estimated_cost_per_km_eur",
)


def validate_simulation_input(
    values: Mapping[str, Any],
) -> dict[str, Any]:
    missing = []
    for field in SIMULATION_INPUT_FIELDS:
        value = values.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(field)
        elif pd.api.types.is_scalar(value) and pd.isna(value):
            missing.append(field)
    if missing:
        raise ValueError("Uzupełnij wymagane pola: " + ", ".join(missing))

    origin_country = str(values["origin_country"])
    origin_city = str(values["origin_city"])
    destination_country = str(values["destination_country"])
    destination_city = str(values["destination_city"])
    if origin_country not in COUNTRY_CITIES:
        raise ValueError("Nieobsługiwany kraj załadunku.")
    if destination_country not in COUNTRY_CITIES:
        raise ValueError("Nieobsługiwany kraj dostawy.")
    if origin_city not in COUNTRY_CITIES[origin_country]:
        raise ValueError("Miejscowość załadunku nie odpowiada wybranemu krajowi.")
    if destination_city not in COUNTRY_CITIES[destination_country]:
        raise ValueError("Miejscowość dostawy nie odpowiada wybranemu krajowi.")

    try:
        distance_km = float(values["distance_km"])
        weight_kg = float(values["weight_kg"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Odległość i masa muszą być wartościami liczbowymi.") from exc
    if not np.isfinite([distance_km, weight_kg]).all():
        raise ValueError("Odległość i masa muszą być skończonymi wartościami.")
    if distance_km <= 0:
        raise ValueError("Odległość musi być dodatnia.")
    if weight_kg <= 0:
        raise ValueError("Masa ładunku musi być dodatnia.")

    transport_type = str(values["transport_type"])
    vehicle_type = str(values["vehicle_type"])
    if transport_type not in ("FTL", "LTL"):
        raise ValueError("Rodzaj transportu musi być równy FTL lub LTL.")
    if vehicle_type not in VEHICLE_SPECIFICATIONS:
        raise ValueError("Nieobsługiwany typ pojazdu.")
    expected_type, capacity_kg, minimum_weight_kg = VEHICLE_SPECIFICATIONS[
        vehicle_type
    ]
    if transport_type != expected_type:
        raise ValueError("Typ pojazdu nie odpowiada rodzajowi transportu.")
    if not minimum_weight_kg <= weight_kg <= capacity_kg:
        raise ValueError(
            f"Masa ładunku dla pojazdu {vehicle_type} musi mieścić się "
            f"w zakresie {minimum_weight_kg}–{capacity_kg} kg."
        )

    try:
        transport_date = pd.Timestamp(values["transport_date"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Podano nieprawidłową datę transportu.") from exc
    if pd.isna(transport_date):
        raise ValueError("Podano nieprawidłową datę transportu.")

    return {
        "origin_country": origin_country,
        "origin_city": origin_city,
        "destination_country": destination_country,
        "destination_city": destination_city,
        "distance_km": distance_km,
        "transport_type": transport_type,
        "vehicle_type": vehicle_type,
        "weight_kg": weight_kg,
        "transport_date": transport_date,
    }


def _query_group(
    simulation_input: dict[str, Any],
    predicted_cost_eur: float,
    *,
    min_group_observations: int = MIN_GROUP_OBSERVATIONS,
    min_group_carriers: int = MIN_GROUP_CARRIERS,
) -> str:
    distance = simulation_input["distance_km"]
    query = pd.DataFrame(
        [
            {
                "order_id": "SIMULATION-QUERY",
                "transport_date": simulation_input["transport_date"],
                "carrier_id": "SIMULATION-QUERY",
                "carrier_name": "Zlecenie symulowane",
                "origin_country": simulation_input["origin_country"],
                "origin_city": simulation_input["origin_city"],
                "destination_country": simulation_input["destination_country"],
                "destination_city": simulation_input["destination_city"],
                "distance_km": distance,
                "transport_type": simulation_input["transport_type"],
                "vehicle_type": simulation_input["vehicle_type"],
                "weight_kg": simulation_input["weight_kg"],
                "transport_cost_eur": predicted_cost_eur,
                "cost_per_km": predicted_cost_eur / distance,
                "is_anomaly": False,
            }
        ]
    )
    return str(
        create_comparison_groups(
            query,
            min_group_observations=min_group_observations,
            min_group_carriers=min_group_carriers,
        ).iloc[0]["comparison_group"]
    )


def _carrier_estimates_for_simulation(
    orders: pd.DataFrame,
    forecasting_result: dict[str, Any],
    simulation_input: dict[str, Any],
    predicted_cost_eur: float,
    *,
    min_group_observations: int = MIN_GROUP_OBSERVATIONS,
    min_group_carriers: int = MIN_GROUP_CARRIERS,
    min_orders_per_carrier: int = MIN_RELIABLE_ORDERS_PER_CARRIER,
    min_comparable_groups: int = 1,
) -> dict[str, Any]:
    if dataset_fingerprint(orders) != forecasting_result.get("data_fingerprint"):
        raise ValueError(
            "Model i dane transportowe nie są zgodne. Odśwież model przed symulacją."
        )

    split = chronological_split(orders)
    if pd.Timestamp(forecasting_result.get("test_start_date")) != split.test_start_date:
        raise ValueError("Granica danych testowych modelu jest niezgodna z danymi.")

    dated_orders = orders.copy()
    dated_orders["transport_date"] = pd.to_datetime(
        dated_orders["transport_date"], errors="coerce"
    )
    historical_orders = dated_orders.loc[
        dated_orders["transport_date"] < split.test_start_date
    ].copy()

    history_groups = create_comparison_groups(
        historical_orders,
        include_anomalies=False,
        min_group_observations=min_group_observations,
        min_group_carriers=min_group_carriers,
    )
    query_group = _query_group(
        simulation_input,
        predicted_cost_eur,
        min_group_observations=min_group_observations,
        min_group_carriers=min_group_carriers,
    )
    comparable_group = history_groups.loc[
        history_groups["comparison_group"] == query_group
    ].copy()

    if comparable_group.empty:
        similar_order_count = 0
        similar_carrier_count = 0
        group_is_comparable = False
    else:
        similar_order_count = int(comparable_group["order_id"].nunique())
        similar_carrier_count = int(comparable_group["carrier_id"].nunique())
        group_is_comparable = bool(
            comparable_group["is_comparable"].all()
            and similar_order_count >= min_group_observations
            and similar_carrier_count >= min_group_carriers
        )

    ranking = pd.DataFrame(columns=SIMULATION_RANKING_COLUMNS)
    peer_reference_cost = None
    if group_is_comparable:
        statistics = calculate_comparable_statistics(comparable_group)
        all_ranked = rank_carriers(
            comparable_group,
            statistics,
            sort_by="median_deviation_pct",
            ascending=True,
            min_orders_per_carrier=min_orders_per_carrier,
            min_comparable_groups=min_comparable_groups,
        )
        reliable = all_ranked.loc[all_ranked["is_reliable"]].copy()
        if not reliable.empty:
            statistic_columns = (
                "carrier_id",
                "reference_median_cost_eur",
            )
            ranking = reliable.merge(
                statistics.loc[:, statistic_columns],
                on="carrier_id",
                how="left",
                validate="one_to_one",
            )
            ranking["estimated_cost_eur"] = predicted_cost_eur * (
                1 + ranking["median_deviation_pct"] / 100
            )
            if (
                not np.isfinite(ranking["estimated_cost_eur"]).all()
                or (ranking["estimated_cost_eur"] <= 0).any()
            ):
                raise ValueError(
                    "Historyczne korekty przewoźników dały nieprawidłowy koszt."
                )
            ranking["estimated_cost_per_km_eur"] = (
                ranking["estimated_cost_eur"] / simulation_input["distance_km"]
            )
            ranking = ranking.rename(
                columns={"observation_count": "comparable_order_count"}
            ).loc[:, SIMULATION_RANKING_COLUMNS]
            peer_reference_cost = float(
                statistics["reference_median_cost_eur"].median()
            )

    if not group_is_comparable:
        coverage_message = (
            "Prognoza opiera się na ograniczonej liczbie podobnych transportów."
        )
    elif ranking.empty:
        group_requirement = (
            "1 grupie"
            if min_comparable_groups == 1
            else f"{min_comparable_groups} grupach"
        )
        coverage_message = (
            "Grupa jest porównywalna, ale żaden przewoźnik nie spełnia "
            f"wymogu co najmniej {min_orders_per_carrier} obserwacji "
            f"w {group_requirement}."
        )
    else:
        coverage_message = (
            f"Porównywalna grupa obejmuje {similar_order_count} zleceń "
            f"i {similar_carrier_count} przewoźników."
        )

    return {
        "comparison_group": query_group,
        "similar_order_count": similar_order_count,
        "similar_carrier_count": similar_carrier_count,
        "comparison_group_count": int(group_is_comparable),
        "is_sufficient": group_is_comparable,
        "ranking_available": not ranking.empty,
        "qualified_carrier_count": len(ranking),
        "peer_reference_cost_eur": peer_reference_cost,
        "message": coverage_message,
        "carrier_ranking": ranking,
    }


def compare_offer(
    offered_cost_eur: float,
    predicted_cost_eur: float,
    carrier_reference_cost_eur: float | None = None,
    *,
    warning_threshold_pct: float = DEFAULT_WARNING_THRESHOLD_PCT,
    high_threshold_pct: float = DEFAULT_HIGH_THRESHOLD_PCT,
) -> dict[str, Any]:
    try:
        offered_cost = float(offered_cost_eur)
        predicted_cost = float(predicted_cost_eur)
        reference_cost = (
            None
            if carrier_reference_cost_eur is None
            else float(carrier_reference_cost_eur)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Oferta i koszty referencyjne muszą być liczbami.") from exc

    cost_values = [offered_cost, predicted_cost]
    if reference_cost is not None:
        cost_values.append(reference_cost)
    if not np.isfinite(cost_values).all() or any(value <= 0 for value in cost_values):
        raise ValueError("Oferta i koszty referencyjne muszą być dodatnie.")

    warning = analyze_transport_costs(
        pd.DataFrame({TARGET_COLUMN: [offered_cost]}),
        [predicted_cost],
        warning_threshold_pct=warning_threshold_pct,
        high_threshold_pct=high_threshold_pct,
    ).iloc[0]

    if reference_cost is None:
        reference_difference = None
        reference_deviation_pct = None
        potential_savings = None
    else:
        reference_difference = offered_cost - reference_cost
        reference_deviation_pct = reference_difference / reference_cost * 100
        potential_savings = max(reference_difference, 0.0)

    if warning["warning_level"] != "Brak ostrzeżenia":
        recommendation = "Oferta wymagająca weryfikacji"
    elif reference_cost is None:
        recommendation = "Brak wystarczających danych"
    elif offered_cost <= reference_cost:
        recommendation = "Oferta konkurencyjna"
    else:
        recommendation = "Oferta zbliżona do prognozy"

    return {
        "offered_cost_eur": offered_cost,
        "predicted_cost_eur": predicted_cost,
        "difference_from_ai_eur": float(warning["deviation_eur"]),
        "deviation_from_ai_pct": float(warning["deviation_pct"]),
        "warning_level": str(warning["warning_level"]),
        "carrier_reference_cost_eur": reference_cost,
        "difference_from_reference_eur": reference_difference,
        "deviation_from_reference_pct": reference_deviation_pct,
        "potential_savings_eur": potential_savings,
        "recommendation": recommendation,
    }


def get_carrier_reference_cost(
    simulation_result: dict[str, Any],
    carrier_id: str,
) -> float | None:
    ranking = simulation_result["carrier_ranking"]
    if ranking.empty:
        return None
    carrier_row = ranking.loc[ranking["carrier_id"] == carrier_id]
    if carrier_row.empty:
        return None
    return float(carrier_row.iloc[0]["estimated_cost_eur"])


def simulate_transport(
    orders: pd.DataFrame,
    forecasting_result: dict[str, Any],
    values: Mapping[str, Any],
    *,
    min_group_observations: int = MIN_GROUP_OBSERVATIONS,
    min_group_carriers: int = MIN_GROUP_CARRIERS,
    min_orders_per_carrier: int = MIN_RELIABLE_ORDERS_PER_CARRIER,
    min_comparable_groups: int = 1,
    min_similar_observations: int | None = None,
) -> dict[str, Any]:
    simulation_input = validate_simulation_input(values)
    model_input = pd.DataFrame(
        [
            {
                column: simulation_input[column]
                for column in MODEL_INPUT_COLUMNS
            }
        ]
    )
    predicted_cost = float(predict_cost(forecasting_result, model_input)[0])
    lower_bound, upper_bound = prediction_interval(
        forecasting_result,
        np.asarray([predicted_cost]),
    )
    predicted_cost_per_km = predicted_cost / simulation_input["distance_km"]

    prediction_coverage = assess_prediction_coverage(
        orders,
        forecasting_result,
        simulation_input,
        min_similar_observations=(
            min_group_observations
            if min_similar_observations is None
            else min_similar_observations
        ),
    )
    carrier_data = _carrier_estimates_for_simulation(
        orders,
        forecasting_result,
        simulation_input,
        predicted_cost,
        min_group_observations=min_group_observations,
        min_group_carriers=min_group_carriers,
        min_orders_per_carrier=min_orders_per_carrier,
        min_comparable_groups=min_comparable_groups,
    )
    return {
        "input": simulation_input,
        "predicted_cost_eur": predicted_cost,
        "predicted_cost_per_km_eur": predicted_cost_per_km,
        "interval_lower_eur": float(lower_bound[0]),
        "interval_upper_eur": float(upper_bound[0]),
        "coverage": {
            "similar_order_count": carrier_data["similar_order_count"],
            "similar_carrier_count": carrier_data["similar_carrier_count"],
            "is_sufficient": carrier_data["is_sufficient"],
            "ranking_available": carrier_data["ranking_available"],
            "qualified_carrier_count": carrier_data["qualified_carrier_count"],
            "peer_reference_cost_eur": carrier_data["peer_reference_cost_eur"],
            "message": carrier_data["message"],
            "comparison_group": carrier_data["comparison_group"],
            "comparison_group_count": carrier_data["comparison_group_count"],
            "min_group_observations": min_group_observations,
            "min_group_carriers": min_group_carriers,
            "min_orders_per_carrier": min_orders_per_carrier,
            "min_comparable_groups": min_comparable_groups,
        },
        "prediction_coverage": prediction_coverage,
        "carrier_ranking": carrier_data["carrier_ranking"],
    }
