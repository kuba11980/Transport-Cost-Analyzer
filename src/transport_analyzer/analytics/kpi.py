from __future__ import annotations

import pandas as pd

from src.transport_analyzer.analytics._validation import validate_analytics_data


def calculate_kpis(data: pd.DataFrame) -> dict[str, int | float | None]:
    """Oblicza KPI, w tym ważony koszt/km: suma kosztów / suma kilometrów."""
    validate_analytics_data(data)

    if data.empty:
        return {
            "transport_count": 0,
            "total_cost_eur": 0.0,
            "average_cost_eur": None,
            "average_cost_per_km_eur": None,
            "carrier_count": 0,
            "anomaly_count": 0,
        }

    transport_count = len(data)
    total_cost = float(data["transport_cost_eur"].sum())
    total_distance = float(data["distance_km"].sum())

    return {
        "transport_count": transport_count,
        "total_cost_eur": total_cost,
        "average_cost_eur": total_cost / transport_count,
        "average_cost_per_km_eur": total_cost / total_distance,
        "carrier_count": int(data["carrier_id"].nunique()),
        "anomaly_count": int(data["is_anomaly"].sum()),
    }
