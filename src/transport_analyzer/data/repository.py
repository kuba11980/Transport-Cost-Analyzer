from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.transport_analyzer.data.generator import generate_transport_orders
from src.transport_analyzer.data.schemas import (
    DEFAULT_RANDOM_SEED,
    REQUIRED_COLUMNS,
    validate_transport_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "generated" / "transport_orders.csv"


def save_transport_data(
    data: pd.DataFrame,
    path: str | Path = DEFAULT_DATA_PATH,
) -> Path:
    """Waliduje i zapisuje zlecenia do pliku CSV."""
    validate_transport_data(data)
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(csv_path, index=False, date_format="%Y-%m-%d", float_format="%.8f")
    return csv_path


def load_transport_data(
    path: str | Path = DEFAULT_DATA_PATH,
    *,
    regenerate: bool = False,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """Wczytuje poprawny CSV lub generuje i zapisuje nowy zestaw danych."""
    csv_path = Path(path)
    if csv_path.is_file() and not regenerate:
        data = pd.read_csv(csv_path, parse_dates=["transport_date"])
        validate_transport_data(data)
        return data.loc[:, REQUIRED_COLUMNS]

    data = generate_transport_orders(random_seed=random_seed)
    save_transport_data(data, csv_path)
    return data
